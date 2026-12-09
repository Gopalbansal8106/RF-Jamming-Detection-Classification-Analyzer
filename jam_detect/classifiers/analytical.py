"""Theory-grounded hierarchical statistical decision tree for jamming classification."""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from jam_detect.config import DEFAULT_CONFIG
from jam_detect.dsp.detectors import detect_jamming
from jam_detect.dsp.features import extract_features


class AnalyticalJammingClassifier:
    """White-box hierarchical classifier using DSP & statistical hypothesis rules."""

    def __init__(
        self,
        fs: float = DEFAULT_CONFIG.fs,
        calibration: Optional[Dict[str, Any]] = None,
        p_fa: float = 0.05,
        ref_power: float = 1.03,
    ) -> None:
        self.fs = fs
        self.calibration = calibration
        self.p_fa = p_fa
        self.ref_power = calibration["ref_power"] if calibration else ref_power

    def predict_one(
        self, rx: np.ndarray, features: Optional[Dict[str, float]] = None
    ) -> Tuple[str, Dict[str, Any]]:
        """Classify a single frame and return (predicted_class, explanation_dict)."""
        det = detect_jamming(
            rx, fs=self.fs, calibration=self.calibration, p_fa=self.p_fa
        )
        feats = (
            features
            if features is not None
            else extract_features(rx, fs=self.fs, ref_power=self.ref_power)
        )
        trace: List[str] = []

        # Stage 1: H0 vs H1 Detection Gate
        if not det["jammed"]:
            trace.append(
                f"H0 accepted (composite={det['composite_score']:.2f} <= {det['gamma_composite']:.2f})"
            )
            return "clean", {"detection": det, "features": feats, "trace": trace}

        trace.append(
            f"H1 triggered (composite={det['composite_score']:.2f} > {det['gamma_composite']:.2f})"
        )

        # Stage 2: Temporal Burstiness -> Pulsed Jamming
        if (
            feats["block_peak_to_median_db"] > 6.5
            and (feats["excess_kurtosis"] > 0.7 or feats["active_duty_ratio"] < 0.45)
        ) or (feats["excess_kurtosis"] > 1.8 and feats["envelope_cv"] > 0.75):
            trace.append(
                f"Bursty envelope (block_pk/med={feats['block_peak_to_median_db']:.1f} dB, "
                f"kurt={feats['excess_kurtosis']:.2f}) -> Pulsed"
            )
            return "pulsed", {"detection": det, "features": feats, "trace": trace}

        # Stage 3: Time-Frequency Chirp Tracking -> Sweep Jamming
        if (
            feats["sfm_stft_mean"] < 0.15
            and feats["inst_freq_span"] > 0.28
            and feats["sweep_consistency"] >= 0.65
        ):
            trace.append(
                f"Narrowband per-frame STFT (sfm_stft={feats['sfm_stft_mean']:.2f}) + "
                f"drifting peak (span={feats['inst_freq_span']:.2f}, "
                f"cons={feats['sweep_consistency']:.2f}) -> Sweep"
            )
            return "sweep", {"detection": det, "features": feats, "trace": trace}

        # Stage 4: Discrete Spectral Spikes -> Multi-Tone vs Single-Tone
        if (
            feats["cfar_peak_count"] >= 2
            and feats["occupied_bw_ratio"] < 0.13
            and feats["peak_to_median_psd_db"] > 24.0
        ):
            trace.append(
                f"Multiple isolated PSD peaks (peaks={int(feats['cfar_peak_count'])}, "
                f"OBR={feats['occupied_bw_ratio']:.2f}) -> Multi-Tone"
            )
            return "multi_tone", {"detection": det, "features": feats, "trace": trace}

        if (
            feats["cfar_peak_count"] == 1 and feats["occupied_bw_ratio"] < 0.14
        ) or (
            feats["peak_to_median_psd_db"] > 18.0
            and feats["occupied_bw_ratio"] < 0.10
            and feats["sfm_stft_mean"] < 0.10
        ):
            trace.append(
                f"Single sharp PSD peak (pk/med={feats['peak_to_median_psd_db']:.1f} dB, "
                f"OBR={feats['occupied_bw_ratio']:.2f}) -> Single-Tone"
            )
            return "single_tone", {"detection": det, "features": feats, "trace": trace}

        # Stage 5: Wideband Flatness -> Barrage Noise
        if (
            feats["sfm_global"] > 0.50
            and feats["subband_var_norm"] < 0.40
            and feats["occupied_bw_ratio"] > 0.55
        ):
            trace.append(
                f"Flat wideband spectrum (SFM={feats['sfm_global']:.2f}, "
                f"subband_cv={feats['subband_var_norm']:.2f}) -> Barrage"
            )
            return "barrage", {"detection": det, "features": feats, "trace": trace}

        # Stage 6: Band-Limited Gaussian vs Non-Gaussian/Cyclostationary -> Modulated vs Partial-Band
        hos_score = max(feats["cumulant_c40_mag"], feats["cumulant_c42_mag"])
        if feats["cumulant_c42_mag"] > 0.28 or (
            feats["cyclic_peak_ratio"] > 1.45 and hos_score > 0.18
        ):
            trace.append(
                f"Non-Gaussian HOS/Cyclic signature (|C40|={feats['cumulant_c40_mag']:.2f}, "
                f"|C42|={feats['cumulant_c42_mag']:.2f}, cyclic={feats['cyclic_peak_ratio']:.2f}) -> Modulated"
            )
            return "modulated", {"detection": det, "features": feats, "trace": trace}

        # Fallback: Partial-band vs Barrage based on sub-band concentration
        if feats["subband_var_norm"] >= 0.30 or feats["occupied_bw_ratio"] <= 0.65:
            trace.append(
                f"Band-limited Gaussian energy (subband_cv={feats['subband_var_norm']:.2f}, "
                f"|C42|={feats['cumulant_c42_mag']:.2f}) -> Partial-Band"
            )
            return "partial_band", {"detection": det, "features": feats, "trace": trace}

        trace.append(
            f"Diffuse wideband fallback (SFM={feats['sfm_global']:.2f}) -> Barrage"
        )
        return "barrage", {"detection": det, "features": feats, "trace": trace}

    def predict(self, frames: List[np.ndarray]) -> List[str]:
        """Classify a list of frames."""
        return [self.predict_one(rx)[0] for rx in frames]
