"""Local HTTP server powering the RF Jamming Detection & Classification Analyzer."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
from scipy.signal import find_peaks

from jam_detect.classifiers.analytical import AnalyticalJammingClassifier
from jam_detect.classifiers.ml_models import StatisticalMLClassifier, build_training_dataset
from jam_detect.config import CLASS_DISPLAY_NAMES, CLASS_NAMES, DEFAULT_CONFIG, HOST_TYPES
from jam_detect.dsp.detectors import calibrate_h0_thresholds
from jam_detect.dsp.features import (
    FEATURE_NAMES,
    compute_spectrogram_data,
    compute_welch_psd,
    extract_features,
)
from jam_detect.hardware.esp32_serial import (
    ESP32SerialReader,
    analyze_real_adc_frame,
    list_serial_ports,
)
from jam_detect.signals.jammers import compute_ber, simulate_frame


class AnalyzerContext:
    """Holds calibrated analytical classifier and fitted ML models."""

    def __init__(self, output_dir: Path = Path("outputs")) -> None:
        self.output_dir = output_dir
        self.cfg = DEFAULT_CONFIG
        self.models: Dict[str, StatisticalMLClassifier] = {}
        self.calibration: Optional[Dict[str, Any]] = None
        self._init_models()
        self.analytical = AnalyticalJammingClassifier(
            fs=self.cfg.fs, calibration=self.calibration
        )

    def _init_models(self) -> None:
        bench_file = self.output_dir / "benchmark_results.json"
        if bench_file.exists():
            with open(bench_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.calibration = data.get("calibration")

        if self.calibration is None:
            rng = np.random.default_rng(42)
            h0 = [
                simulate_frame(HOST_TYPES[i % 3], "clean", snr_db=15.0, cfg=self.cfg, rng=rng)["rx"]
                for i in range(60)
            ]
            self.calibration = calibrate_h0_thresholds(h0, fs=self.cfg.fs, p_fa=0.05)

        models_dir = self.output_dir / "models"
        all_loaded = True
        for m in ("lda", "gnb", "svm", "rf"):
            p = models_dir / f"{m}.pkl"
            if p.exists():
                self.models[m] = StatisticalMLClassifier.load(p)
            else:
                all_loaded = False

        if not all_loaded:
            X, y = build_training_dataset(samples_per_class=60, cfg=self.cfg, seed=42)
            for m in ("lda", "gnb", "svm", "rf"):
                if m not in self.models:
                    self.models[m] = StatisticalMLClassifier(model_type=m).fit(X, y)


def _downsample_1d(arr: np.ndarray, max_points: int = 400) -> list:
    if len(arr) <= max_points:
        return [round(float(v), 5) for v in arr]
    idx = np.linspace(0, len(arr) - 1, max_points, dtype=int)
    return [round(float(arr[i]), 5) for i in idx]


def _build_payload(
    rx: np.ndarray,
    fs: float,
    ana_pred: str,
    details: Dict[str, Any],
    ml_probs: Dict[str, float],
    ber: Optional[float],
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    freqs, psd = compute_welch_psd(rx - np.mean(rx), fs=fs, nperseg=256)
    psd_db = 10.0 * np.log10(psd)
    psd_med = max(float(np.median(psd)), 1e-18)
    psd_floor_db = float(10.0 * np.log10(max(float(np.percentile(psd, 25)), 1e-18)))

    peak_height = max(6.0 * psd_med, 0.08 * float(np.max(psd)))
    min_dist = max(4, len(psd) // 48)
    peaks, _ = find_peaks(
        psd,
        height=peak_height,
        distance=min_dist,
        prominence=max(4.0 * psd_med, 0.18 * float(np.max(psd))),
    )

    sf, st, spec = compute_spectrogram_data(rx - np.mean(rx), fs=fs, nperseg=128, noverlap=80)
    spec_db = 10.0 * np.log10(spec)

    t_ms = np.arange(len(rx)) / fs * 1e3
    ml_pred = max(ml_probs.items(), key=lambda kv: kv[1])[0]

    # Sample up to 450 IQ points for the constellation / phase-plane diagram
    iq_idx = np.linspace(0, len(rx) - 1, min(450, len(rx)), dtype=int)

    return {
        "status": "ok",
        "class_names": CLASS_NAMES,
        "class_display_names": CLASS_DISPLAY_NAMES,
        "analytical_prediction": ana_pred,
        "analytical_display": CLASS_DISPLAY_NAMES.get(ana_pred, ana_pred),
        "ml_prediction": ml_pred,
        "ml_display": CLASS_DISPLAY_NAMES.get(ml_pred, ml_pred),
        "ml_probabilities": ml_probs,
        "detection": details["detection"],
        "trace": details["trace"],
        "features": {k: round(float(v), 4) for k, v in details["features"].items()},
        "feature_order": FEATURE_NAMES,
        "ber": None if ber is None else round(float(ber), 5),
        "waveform": {
            "t_ms": _downsample_1d(t_ms, 380),
            "env": _downsample_1d(np.abs(rx), 380),
            "i_comp": _downsample_1d(np.real(rx), 380),
        },
        "iq_scatter": {
            "re": [round(float(np.real(rx[i])), 4) for i in iq_idx],
            "im": [round(float(np.imag(rx[i])), 4) for i in iq_idx],
        },
        "psd": {
            "freq_khz": [round(float(v / 1e3), 2) for v in freqs],
            "power_db": [round(float(v), 2) for v in psd_db],
            "floor_db": round(psd_floor_db, 2),
            "peak_freqs_khz": [round(float(freqs[p] / 1e3), 2) for p in peaks],
            "peak_powers_db": [round(float(psd_db[p]), 2) for p in peaks],
        },
        "spectrogram": {
            "t_ms": [round(float(v * 1e3), 3) for v in st],
            "freq_khz": [round(float(v / 1e3), 2) for v in sf[::2]],
            "db": np.round(spec_db[::2, :], 2).tolist(),
        },
        **extra,
    }


def make_handler(ctx: AnalyzerContext):
    static_dir = Path(__file__).parent / "static"

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/" or self.path == "/index.html":
                html = (static_dir / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path == "/api/status":
                self._send_json(
                    {
                        "classes": CLASS_NAMES,
                        "display_names": CLASS_DISPLAY_NAMES,
                        "hosts": HOST_TYPES,
                        "models": list(ctx.models.keys()),
                        "serial_ports": list_serial_ports(),
                    }
                )
                return

            self._send_json({"error": "Not found"}, 404)

        def do_POST(self) -> None:
            if self.path != "/api/analyze":
                self._send_json({"error": "Not found"}, 404)
                return
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))

            mode = req.get("mode", "sim")
            model_name = req.get("model", "svm").lower()
            ml_clf = ctx.models.get(model_name, ctx.models["lda"])

            try:
                if mode == "esp32":
                    port = req.get("port", "")
                    baud = int(req.get("baudrate", 921600))
                    if not port:
                        self._send_json({"status": "error", "message": "Select a COM port first."}, 400)
                        return
                    with ESP32SerialReader(port=port, baudrate=baud) as reader:
                        fs_hz, samples = reader.read_frame()
                    res = analyze_real_adc_frame(
                        samples,
                        fs_hz,
                        analytical_clf=AnalyticalJammingClassifier(fs=fs_hz, ref_power=1.0),
                        ml_clf=ml_clf,
                    )
                    payload = _build_payload(
                        rx=res["iq"],
                        fs=fs_hz,
                        ana_pred=res["analytical_prediction"],
                        details={"detection": res["detection"], "features": res["features"], "trace": res["trace"]},
                        ml_probs=res.get("ml_probabilities", {}),
                        ber=None,
                        extra={"mode": "esp32", "port": port},
                    )
                    self._send_json(payload)
                    return

                host = req.get("host", "qpsk")
                jammer = req.get("jammer", "sweep")
                snr_db = float(req.get("snr_db", 15.0))
                jsr_db = float(req.get("jsr_db", 10.0))

                sim = simulate_frame(
                    host_type=host,
                    jammer_type=jammer,
                    snr_db=snr_db,
                    jsr_db=jsr_db,
                    cfg=ctx.cfg,
                )
                rx = sim["rx"]
                feats = extract_features(
                    rx, fs=ctx.cfg.fs, ref_power=ctx.calibration["ref_power"]
                )
                ana_pred, details = ctx.analytical.predict_one(rx, features=feats)
                ml_probs = ml_clf.predict_proba_dict(feats)
                ber = compute_ber(rx, sim["host_meta"])

                payload = _build_payload(
                    rx=rx,
                    fs=ctx.cfg.fs,
                    ana_pred=ana_pred,
                    details=details,
                    ml_probs=ml_probs,
                    ber=ber,
                    extra={
                        "mode": "sim",
                        "true_class": jammer,
                        "true_display": CLASS_DISPLAY_NAMES.get(jammer, jammer),
                        "host": host,
                        "snr_db": snr_db,
                        "jsr_db": jsr_db,
                    },
                )
                self._send_json(payload)
            except Exception as exc:
                self._send_json({"status": "error", "message": str(exc)}, 500)

    return Handler


def run_server(host: str = "127.0.0.1", port: int = 8050, output_dir: Path = Path("outputs")) -> None:
    """Start the local interactive RF Jamming Analyzer server."""
    ctx = AnalyzerContext(output_dir=output_dir)
    server = ThreadingHTTPServer((host, port), make_handler(ctx))
    print(f"RF Jamming Analyzer running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()
