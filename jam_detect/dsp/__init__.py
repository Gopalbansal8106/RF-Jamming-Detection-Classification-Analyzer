"""DSP and statistical detection + feature extraction modules."""

from jam_detect.dsp.detectors import (
    calibrate_h0_thresholds,
    composite_detection_score,
    detect_jamming,
    energy_statistic,
    jarque_bera_statistic,
    spectral_peak_statistic,
)
from jam_detect.dsp.features import (
    FEATURE_NAMES,
    compute_spectrogram_data,
    compute_welch_psd,
    extract_features,
    extract_features_batch,
    real_to_analytic_iq,
)

__all__ = [
    "energy_statistic",
    "spectral_peak_statistic",
    "jarque_bera_statistic",
    "composite_detection_score",
    "calibrate_h0_thresholds",
    "detect_jamming",
    "FEATURE_NAMES",
    "real_to_analytic_iq",
    "compute_welch_psd",
    "compute_spectrogram_data",
    "extract_features",
    "extract_features_batch",
]
