"""Serial ADC receiver for ESP32 Hardware-in-the-Loop (HIL) jamming classification."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from jam_detect.classifiers.analytical import AnalyticalJammingClassifier
from jam_detect.classifiers.ml_models import StatisticalMLClassifier
from jam_detect.dsp.features import extract_features, real_to_analytic_iq

try:
    import serial
    import serial.tools.list_ports
    HAS_PYSERIAL = True
except ImportError:
    HAS_PYSERIAL = False


def list_serial_ports() -> List[Dict[str, str]]:
    """List available COM/USB serial ports for ESP32 connection."""
    if not HAS_PYSERIAL:
        return []
    return [
        {"device": p.device, "description": p.description or ""}
        for p in serial.tools.list_ports.comports()
    ]


def parse_adc_frame_line(line: str) -> Optional[Tuple[float, np.ndarray]]:
    """Parse an ESP32 frame line formatted as: FRAME,<fs_hz>,<s0>,<s1>,...,<sN-1>."""
    text = line.strip()
    if not text.startswith("FRAME,"):
        return None
    parts = text.split(",")
    if len(parts) < 66:  # Expect fs + at least 64 samples
        return None
    try:
        fs_hz = float(parts[1])
        samples = np.array([float(v) for v in parts[2:] if v != ""], dtype=np.float64)
        if fs_hz <= 0 or len(samples) < 64:
            return None
        return fs_hz, samples
    except ValueError:
        return None


def analyze_real_adc_frame(
    samples: np.ndarray,
    fs_hz: float,
    analytical_clf: Optional[AnalyticalJammingClassifier] = None,
    ml_clf: Optional[StatisticalMLClassifier] = None,
) -> Dict[str, Any]:
    """Convert real ESP32 ADC samples to analytic IQ and run detection + classification."""
    iq = real_to_analytic_iq(samples)
    ana = analytical_clf or AnalyticalJammingClassifier(fs=fs_hz, ref_power=1.0)
    feats = extract_features(iq, fs=fs_hz, ref_power=1.0)
    pred_ana, details = ana.predict_one(iq, features=feats)

    result: Dict[str, Any] = {
        "fs_hz": float(fs_hz),
        "num_samples": int(len(samples)),
        "iq": iq,
        "analytical_prediction": pred_ana,
        "detection": details["detection"],
        "features": feats,
        "trace": details["trace"],
    }
    if ml_clf is not None and ml_clf.is_fitted:
        probs = ml_clf.predict_proba_dict(feats)
        result["ml_prediction"] = max(probs.items(), key=lambda kv: kv[1])[0]
        result["ml_probabilities"] = probs
    return result


class ESP32SerialReader:
    """Blocking frame reader for ESP32 RX ADC firmware over USB UART."""

    def __init__(self, port: str, baudrate: int = 921600, timeout: float = 2.5) -> None:
        if not HAS_PYSERIAL:
            raise RuntimeError("pyserial is not installed. Run: pip install pyserial")
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self._ser = None

    def __enter__(self) -> "ESP32SerialReader":
        self._ser = serial.Serial(self.port, baudrate=self.baudrate, timeout=self.timeout)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._ser is not None and self._ser.is_open:
            self._ser.close()

    def read_frame(self, max_lines: int = 10) -> Tuple[float, np.ndarray]:
        """Read until a valid FRAME line arrives or raise TimeoutError."""
        if self._ser is None or not self._ser.is_open:
            raise RuntimeError("Serial port is not open.")
        for _ in range(max_lines):
            raw = self._ser.readline().decode("utf-8", errors="ignore")
            parsed = parse_adc_frame_line(raw)
            if parsed is not None:
                return parsed
        raise TimeoutError(f"No valid FRAME received from {self.port} within {max_lines} lines.")
