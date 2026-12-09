"""Interpretable DSP & statistical feature extraction across Time, PSD, STFT, HOS, and Cyclic domains."""

from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
from scipy.signal import find_peaks, hilbert, stft, welch

from jam_detect.config import DEFAULT_CONFIG

FEATURE_NAMES: List[str] = [
    "log_power_ratio",
    "excess_kurtosis",
    "envelope_cv",
    "papr_db",
    "active_duty_ratio",
    "block_peak_to_median_db",
    "sfm_global",
    "spectral_entropy",
    "occupied_bw_ratio",
    "subband_var_norm",
    "cfar_peak_count",
    "peak_to_median_psd_db",
    "sfm_stft_mean",
    "inst_freq_span",
    "sweep_consistency",
    "cumulant_c40_mag",
    "cumulant_c42_mag",
    "cyclic_peak_ratio",
]


def real_to_analytic_iq(x_real: np.ndarray) -> np.ndarray:
    """Convert real ADC samples (e.g., from ESP32) into zero-mean analytic complex IQ."""
    x = np.asarray(x_real, dtype=np.float64)
    x = x - np.mean(x)
    std = float(np.std(x))
    if std > 1e-12:
        x = x / std
    return hilbert(x)


def compute_welch_psd(
    rx: np.ndarray, fs: float = DEFAULT_CONFIG.fs, nperseg: int = 256
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute fftshifted two-sided Welch PSD (frequencies in Hz, linear PSD)."""
    nfft = min(nperseg, len(rx))
    freqs, psd = welch(
        rx,
        fs=fs,
        nperseg=nfft,
        noverlap=nfft // 2,
        return_onesided=False,
        scaling="density",
    )
    freqs_s = np.fft.fftshift(freqs)
    psd_s = np.fft.fftshift(np.maximum(psd, 1e-18))
    return freqs_s, psd_s


def compute_spectrogram_data(
    rx: np.ndarray,
    fs: float = DEFAULT_CONFIG.fs,
    nperseg: int = 128,
    noverlap: int = 80,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute fftshifted STFT power spectrogram S[freq_idx, time_idx]."""
    nseg = min(nperseg, len(rx))
    nov = min(noverlap, nseg - 1)
    freqs, times, zxx = stft(
        rx,
        fs=fs,
        nperseg=nseg,
        noverlap=nov,
        return_onesided=False,
        boundary=None,
        padded=False,
    )
    freqs_s = np.fft.fftshift(freqs)
    mag_sq = np.fft.fftshift(np.abs(zxx) ** 2, axes=0)
    return freqs_s, times, np.maximum(mag_sq, 1e-18)


def _spectral_flatness(psd_1d: np.ndarray) -> float:
    p = np.maximum(psd_1d, 1e-18)
    geom = float(np.exp(np.mean(np.log(p))))
    arith = float(np.mean(p))
    return float(np.clip(geom / max(arith, 1e-18), 0.0, 1.0))


def extract_features(
    rx: np.ndarray,
    fs: float = DEFAULT_CONFIG.fs,
    ref_power: float = 1.03,
) -> Dict[str, float]:
    """Extract 18 DSP & statistical features from a single baseband IQ frame."""
    rx = np.asarray(rx, dtype=np.complex128)
    n = len(rx)
    r0 = rx - np.mean(rx)
    m2 = float(np.mean(np.abs(r0) ** 2))
    m2_safe = max(m2, 1e-18)

    # --- 1. Time-Domain & Block Burst Features ---
    log_power_ratio = float(np.log10(max(m2 / max(ref_power, 1e-18), 1e-6)))
    amp = np.abs(rx)
    amp_sq = amp ** 2
    mean_amp = float(np.mean(amp))
    envelope_cv = float(np.std(amp) / max(mean_amp, 1e-18))
    papr_db = float(10.0 * np.log10(np.max(amp_sq) / max(float(np.mean(amp_sq)), 1e-18)))

    # Complex excess kurtosis: E[|r0|^4]/(E[|r0|^2])^2 - 2 (0 for complex Gaussian, -1 for CW)
    m4 = float(np.mean(np.abs(r0) ** 4))
    excess_kurtosis = float(m4 / (m2_safe ** 2) - 2.0)

    num_blocks = 32
    block_len = max(8, n // num_blocks)
    usable = (n // block_len) * block_len
    block_powers = np.mean(np.abs(rx[:usable].reshape(-1, block_len)) ** 2, axis=1)
    med_bp = max(float(np.median(block_powers)), 1e-18)
    active_duty_ratio = float(np.mean(block_powers > 2.5 * med_bp))
    block_peak_to_median_db = float(10.0 * np.log10(np.max(block_powers) / med_bp))

    # --- 2. Frequency-Domain Features (Welch PSD) ---
    freqs_s, psd_s = compute_welch_psd(r0, fs=fs, nperseg=256)
    sfm_global = _spectral_flatness(psd_s)

    p_prob = psd_s / np.sum(psd_s)
    spectral_entropy = float(
        -np.sum(p_prob * np.log(p_prob + 1e-18)) / np.log(len(psd_s))
    )

    psd_mean = max(float(np.mean(psd_s)), 1e-18)
    occupied_bw_ratio = float(np.mean(psd_s > 0.35 * psd_mean))

    # Sub-band energy variance across 8 equal bands
    n_sub = 8
    sub_len = len(psd_s) // n_sub
    sub_energies = np.mean(psd_s[: n_sub * sub_len].reshape(n_sub, sub_len), axis=1)
    subband_var_norm = float(np.std(sub_energies) / max(float(np.mean(sub_energies)), 1e-18))

    psd_med = max(float(np.median(psd_s)), 1e-18)
    peak_to_median_psd_db = float(10.0 * np.log10(np.max(psd_s) / psd_med))

    # Count isolated spectral lines separated by deep valleys (ignores continuous plateau ripples)
    peak_height = max(6.0 * psd_med, 0.08 * float(np.max(psd_s)))
    min_dist = max(4, len(psd_s) // 48)
    peaks, _ = find_peaks(
        psd_s,
        height=peak_height,
        distance=min_dist,
        prominence=max(4.0 * psd_med, 0.18 * float(np.max(psd_s))),
    )
    cfar_peak_count = float(len(peaks))

    # --- 3. Time-Frequency Features (STFT Spectrogram) ---
    stft_freqs, _, spec = compute_spectrogram_data(r0, fs=fs, nperseg=128, noverlap=80)
    frame_energies = np.mean(spec, axis=0)
    active_frames = frame_energies > 0.25 * np.median(frame_energies)
    if not np.any(active_frames):
        active_frames = np.ones(spec.shape[1], dtype=bool)

    frame_sfms = [_spectral_flatness(spec[:, m]) for m in np.where(active_frames)[0]]
    sfm_stft_mean = float(np.mean(frame_sfms))

    # Instantaneous peak frequency tracking across time frames
    peak_bins = np.argmax(spec, axis=0)
    peak_freqs = stft_freqs[peak_bins] / fs  # Normalized in [-0.5, 0.5]
    if len(peak_freqs) >= 4:
        inst_freq_span = float(np.percentile(peak_freqs, 92) - np.percentile(peak_freqs, 8))
        df = np.diff(peak_freqs)
        # Keep non-trivial smooth steps (ignore tiny 1-bin jitter or wrap-around jumps)
        valid_df = df[np.abs(df) < 0.20]
        if len(valid_df) >= 3:
            dominant_sign = np.sign(np.mean(valid_df))
            moving_steps = np.abs(valid_df) > 0.004
            consistent = np.sum((np.sign(valid_df) == dominant_sign) & moving_steps)
            sweep_consistency = float(consistent / max(len(valid_df), 1))
        else:
            sweep_consistency = 0.0
    else:
        inst_freq_span = 0.0
        sweep_consistency = 0.0

    # --- 4. Higher-Order Cumulants & Cyclostationary Features ---
    c20 = complex(np.mean(r0 ** 2))
    c40 = complex(np.mean(r0 ** 4) - 3.0 * (c20 ** 2))
    c42 = float(m4 - (abs(c20) ** 2) - 2.0 * (m2_safe ** 2))
    cumulant_c40_mag = float(abs(c40) / (m2_safe ** 2))
    cumulant_c42_mag = float(abs(c42) / (m2_safe ** 2))

    # Cyclostationary check: FFT of squared signal (carrier/2f0 line) & centered |r|^2 (symbol rate)
    sq_fft = np.abs(np.fft.fft(r0 ** 2))
    sq_fft[0] = np.median(sq_fft)
    sq_ratio = float(np.max(sq_fft) / max(float(np.median(sq_fft)), 1e-18))

    env_centered = (np.abs(r0) ** 2) - m2
    env_fft = np.abs(np.fft.fft(env_centered))
    env_fft[0] = np.median(env_fft)
    env_ratio = float(np.max(env_fft) / max(float(np.median(env_fft)), 1e-18))

    # Exclude pulsed burst harmonics when evaluating pure cyclic modulated structure via log scaling
    cyclic_peak_ratio = float(np.log10(max(sq_ratio, env_ratio, 1.0)))

    return {
        "log_power_ratio": log_power_ratio,
        "excess_kurtosis": excess_kurtosis,
        "envelope_cv": envelope_cv,
        "papr_db": papr_db,
        "active_duty_ratio": active_duty_ratio,
        "block_peak_to_median_db": block_peak_to_median_db,
        "sfm_global": sfm_global,
        "spectral_entropy": spectral_entropy,
        "occupied_bw_ratio": occupied_bw_ratio,
        "subband_var_norm": subband_var_norm,
        "cfar_peak_count": cfar_peak_count,
        "peak_to_median_psd_db": peak_to_median_psd_db,
        "sfm_stft_mean": sfm_stft_mean,
        "inst_freq_span": inst_freq_span,
        "sweep_consistency": sweep_consistency,
        "cumulant_c40_mag": cumulant_c40_mag,
        "cumulant_c42_mag": cumulant_c42_mag,
        "cyclic_peak_ratio": cyclic_peak_ratio,
    }


def extract_features_batch(
    frames: Iterable[np.ndarray],
    fs: float = DEFAULT_CONFIG.fs,
    ref_power: float = 1.03,
) -> np.ndarray:
    """Convert an iterable of frames into a (N_frames, N_features) float64 matrix."""
    rows = []
    for rx in frames:
        feats = extract_features(rx, fs=fs, ref_power=ref_power)
        rows.append([feats[name] for name in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float64)
