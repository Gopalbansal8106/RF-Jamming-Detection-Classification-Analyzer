"""Unit tests for analytical decision tree, ML classifiers, and ESP32 frame parser."""

import numpy as np

from jam_detect.classifiers.analytical import AnalyticalJammingClassifier
from jam_detect.classifiers.ml_models import StatisticalMLClassifier, build_training_dataset
from jam_detect.config import CLASS_NAMES, DEFAULT_CONFIG
from jam_detect.dsp.detectors import calibrate_h0_thresholds
from jam_detect.dsp.features import extract_features_batch
from jam_detect.hardware.esp32_serial import analyze_real_adc_frame, parse_adc_frame_line
from jam_detect.signals.jammers import simulate_frame


def test_analytical_classifier_on_clear_signatures() -> None:
    rng = np.random.default_rng(77)
    h0 = [simulate_frame("qpsk", "clean", snr_db=15.0, rng=rng)["rx"] for _ in range(60)]
    cal = calibrate_h0_thresholds(h0, fs=DEFAULT_CONFIG.fs, p_fa=0.05)
    clf = AnalyticalJammingClassifier(fs=DEFAULT_CONFIG.fs, calibration=cal)

    for expected in ["barrage", "single_tone", "sweep", "pulsed"]:
        rx = simulate_frame("qpsk", expected, snr_db=16.0, jsr_db=12.0, rng=rng)["rx"]
        pred, info = clf.predict_one(rx)
        assert pred == expected, f"Expected {expected}, got {pred} (trace={info['trace']})"


def test_ml_classifiers_train_and_accuracy() -> None:
    X_tr, y_tr = build_training_dataset(samples_per_class=25, jsr_range=(4.0, 18.0), seed=5)
    rng = np.random.default_rng(6)
    test_frames, test_labels = [], []
    for cls_name in CLASS_NAMES:
        for _ in range(8):
            test_frames.append(
                simulate_frame("qpsk", cls_name, snr_db=15.0, jsr_db=12.0, rng=rng)["rx"]
            )
            test_labels.append(cls_name)
    X_te = extract_features_batch(test_frames, fs=DEFAULT_CONFIG.fs)

    for mtype in ("lda", "svm"):
        clf = StatisticalMLClassifier(model_type=mtype, random_state=5).fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        acc = float(np.mean([p == t for p, t in zip(preds, test_labels)]))
        assert acc >= 0.78, f"{mtype} accuracy unexpectedly low: {acc:.2f}"


def test_esp32_frame_parsing_and_analysis() -> None:
    fs = 20000.0
    n = 1024
    t = np.arange(n) / fs
    adc = np.clip(np.round(2048.0 + 1200.0 * np.cos(2.0 * np.pi * 6200.0 * t)), 0, 4095).astype(int)
    line = "FRAME,20000," + ",".join(str(v) for v in adc)

    parsed = parse_adc_frame_line(line)
    assert parsed is not None
    fs_out, samples = parsed
    assert fs_out == 20000.0
    assert len(samples) == n

    res = analyze_real_adc_frame(samples, fs_out)
    assert res["detection"]["jammed"] is True
    assert res["analytical_prediction"] in ("single_tone", "multi_tone")
