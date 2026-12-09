"""Unit tests for DSP detectors, spectral/STFT features, cumulants, and cyclostationarity."""

import numpy as np

from jam_detect.config import CLASS_NAMES, DEFAULT_CONFIG
from jam_detect.dsp.detectors import calibrate_h0_thresholds, detect_jamming
from jam_detect.dsp.features import FEATURE_NAMES, extract_features, real_to_analytic_iq
from jam_detect.signals.jammers import simulate_frame


def test_feature_vector_completeness_and_finiteness() -> None:
    rng = np.random.default_rng(7)
    for cls_name in CLASS_NAMES:
        sim = simulate_frame("qpsk", cls_name, snr_db=15.0, jsr_db=10.0, cfg=DEFAULT_CONFIG, rng=rng)
        feats = extract_features(sim["rx"], fs=DEFAULT_CONFIG.fs)
        assert list(feats.keys()) == FEATURE_NAMES
        assert all(np.isfinite(v) for v in feats.values())


def test_physical_feature_separation_properties() -> None:
    rng = np.random.default_rng(11)
    f_barrage = extract_features(
        simulate_frame("qpsk", "barrage", snr_db=18.0, jsr_db=15.0, rng=rng)["rx"]
    )
    f_tone = extract_features(
        simulate_frame("qpsk", "single_tone", snr_db=18.0, jsr_db=15.0, rng=rng)["rx"]
    )
    f_sweep = extract_features(
        simulate_frame("qpsk", "sweep", snr_db=18.0, jsr_db=15.0, rng=rng)["rx"]
    )
    f_pulsed = extract_features(
        simulate_frame("qpsk", "pulsed", snr_db=18.0, jsr_db=15.0, rng=rng)["rx"]
    )
    f_part = extract_features(
        simulate_frame("qpsk", "partial_band", snr_db=18.0, jsr_db=15.0, rng=rng)["rx"]
    )
    f_mod = extract_features(
        simulate_frame("qpsk", "modulated", snr_db=18.0, jsr_db=15.0, rng=rng)["rx"]
    )

    # Barrage is flat wideband; single-tone has low flatness and high peak/median
    assert f_barrage["sfm_global"] > 0.65
    assert f_tone["sfm_global"] < 0.10
    assert f_tone["peak_to_median_psd_db"] > 20.0

    # Sweep has higher global SFM than per-frame STFT SFM and wide frequency span
    assert f_sweep["sfm_stft_mean"] < 0.20
    assert f_sweep["inst_freq_span"] > 0.30

    # Pulsed has positive excess kurtosis and high block burst ratio
    assert f_pulsed["excess_kurtosis"] > 1.5
    assert f_pulsed["block_peak_to_median_db"] > 7.0

    # Modulated has higher 4th-order cumulant magnitude than Gaussian partial-band noise
    assert max(f_mod["cumulant_c40_mag"], f_mod["cumulant_c42_mag"]) > max(
        f_part["cumulant_c40_mag"], f_part["cumulant_c42_mag"]
    )


def test_h0_calibration_and_composite_detection() -> None:
    rng = np.random.default_rng(21)
    h0 = [simulate_frame("ofdm", "clean", snr_db=15.0, rng=rng)["rx"] for _ in range(80)]
    cal = calibrate_h0_thresholds(h0, fs=DEFAULT_CONFIG.fs, p_fa=0.05)

    clean_res = detect_jamming(
        simulate_frame("ofdm", "clean", snr_db=15.0, rng=rng)["rx"],
        calibration=cal,
    )
    tone_res = detect_jamming(
        simulate_frame("ofdm", "single_tone", snr_db=15.0, jsr_db=8.0, rng=rng)["rx"],
        calibration=cal,
    )
    assert tone_res["jammed"] is True
    assert tone_res["composite_score"] > clean_res["composite_score"]


def test_real_to_analytic_iq_conversion() -> None:
    fs = 20000.0
    t = np.arange(1024) / fs
    x_real = 2048.0 + 900.0 * np.cos(2.0 * np.pi * 4000.0 * t)
    iq = real_to_analytic_iq(x_real)
    assert np.iscomplexobj(iq)
    assert len(iq) == 1024
    feats = extract_features(iq, fs=fs, ref_power=1.0)
    assert feats["peak_to_median_psd_db"] > 20.0
