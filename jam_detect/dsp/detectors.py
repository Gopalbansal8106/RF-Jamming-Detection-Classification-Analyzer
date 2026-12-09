"""Statistical jamming detection tests (H0 vs H1): CFAR Energy, Spectral GLRT, HOS."""

from typing import Any, Dict, Iterable, Optional, Tuple
import numpy as np
from scipy.signal import welch
from scipy.stats import norm

from jam_detect.config import DEFAULT_CONFIG


def energy_statistic(rx: np.ndarray, ref_power: float = 1.0) -> float:
    """Normalized frame energy test statistic T_E = E[|r|^2] / P_ref."""
    p_rx = float(np.mean(np.abs(rx) ** 2))
    return p_rx / max(ref_power, 1e-18)


def spectral_peak_statistic(
    rx: np.ndarray, fs: float = DEFAULT_CONFIG.fs, nperseg: int = 256
) -> float:
    """Spectral-Max to lower-quartile PSD floor ratio (dB), catching narrowband tones."""
    nfft = min(nperseg, len(rx))
    _, psd = welch(
        rx,
        fs=fs,
        nperseg=nfft,
        noverlap=nfft // 2,
        return_onesided=False,
        scaling="density",
    )
    psd = np.maximum(psd, 1e-18)
    floor = float(np.percentile(psd, 25))
    return float(10.0 * np.log10(np.max(psd) / max(floor, 1e-18)))


def jarque_bera_statistic(rx: np.ndarray) -> float:
    """Combined real/imag Jarque-Bera normality statistic for deviation from Gaussianity."""
    scores = []
    for comp in (np.real(rx), np.imag(rx)):
        c = comp - np.mean(comp)
        var = float(np.mean(c ** 2))
        if var <= 1e-18:
            scores.append(0.0)
            continue
        std = np.sqrt(var)
        z = c / std
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))
        jb = (len(z) / 6.0) * (skew ** 2 + 0.25 * ((kurt - 3.0) ** 2))
        scores.append(jb)
    return float(max(scores))


def block_burst_statistic(rx: np.ndarray, num_blocks: int = 32) -> float:
    """Max-to-median sub-block power ratio (dB) for catching low-duty pulsed jammers."""
    block_len = max(8, len(rx) // num_blocks)
    usable = (len(rx) // block_len) * block_len
    blocks = rx[:usable].reshape(-1, block_len)
    powers = np.mean(np.abs(blocks) ** 2, axis=1)
    med = float(np.median(powers))
    return float(10.0 * np.log10(np.max(powers) / max(med, 1e-18)))


def composite_detection_score(
    rx: np.ndarray,
    fs: float = DEFAULT_CONFIG.fs,
    ref_power: float = 1.0,
    h0_stats: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, float]:
    """Compute individual and composite H0-vs-H1 detection test statistics."""
    t_energy = energy_statistic(rx, ref_power=ref_power)
    t_spec = spectral_peak_statistic(rx, fs=fs)
    t_burst = block_burst_statistic(rx)
    t_jb = jarque_bera_statistic(rx)

    if h0_stats is None:
        # Reasonable defaults calibrated for QPSK/OFDM/DSSS at SNR ~ 5-25 dB
        z_energy = (t_energy - 1.05) / 0.12
        z_spec = (t_spec - 11.0) / 2.2
        z_burst = (t_burst - 3.8) / 1.1
    else:
        mu_e, sd_e = h0_stats["energy"]
        mu_s, sd_s = h0_stats["spectral_peak"]
        mu_b, sd_b = h0_stats["burst"]
        z_energy = (t_energy - mu_e) / max(sd_e, 1e-6)
        z_spec = (t_spec - mu_s) / max(sd_s, 1e-6)
        z_burst = (t_burst - mu_b) / max(sd_b, 1e-6)

    # Max-z composite test catches wideband (energy), narrowband (spec), and pulsed (burst)
    t_composite = float(max(z_energy, 0.85 * z_spec, 0.90 * z_burst))
    return {
        "energy_ratio": float(t_energy),
        "spectral_peak_db": float(t_spec),
        "burst_ratio_db": float(t_burst),
        "jarque_bera": float(t_jb),
        "composite_score": t_composite,
    }


def calibrate_h0_thresholds(
    clean_frames: Iterable[np.ndarray],
    fs: float = DEFAULT_CONFIG.fs,
    p_fa: float = 0.05,
    ref_power: float = 1.0,
) -> Dict[str, Any]:
    """Empirically calibrate CFAR thresholds on H0 frames for a target false-alarm rate."""
    energies, specs, bursts = [], [], []
    frames_list = list(clean_frames)
    for rx in frames_list:
        energies.append(energy_statistic(rx, ref_power=ref_power))
        specs.append(spectral_peak_statistic(rx, fs=fs))
        bursts.append(block_burst_statistic(rx))

    h0_stats = {
        "energy": (float(np.mean(energies)), float(np.std(energies) + 1e-6)),
        "spectral_peak": (float(np.mean(specs)), float(np.std(specs) + 1e-6)),
        "burst": (float(np.mean(bursts)), float(np.std(bursts) + 1e-6)),
    }
    composites = [
        composite_detection_score(rx, fs=fs, ref_power=ref_power, h0_stats=h0_stats)[
            "composite_score"
        ]
        for rx in frames_list
    ]
    q = 100.0 * (1.0 - p_fa)
    return {
        "p_fa": float(p_fa),
        "ref_power": float(ref_power),
        "h0_stats": h0_stats,
        "gamma_energy": float(np.percentile(energies, q)),
        "gamma_spectral": float(np.percentile(specs, q)),
        "gamma_composite": float(np.percentile(composites, q)),
    }


def detect_jamming(
    rx: np.ndarray,
    fs: float = DEFAULT_CONFIG.fs,
    calibration: Optional[Dict[str, Any]] = None,
    p_fa: float = 0.05,
) -> Dict[str, Any]:
    """Run H0 vs H1 jamming detection and return decisions + test statistics."""
    if calibration is not None:
        ref_power = calibration["ref_power"]
        h0_stats = calibration["h0_stats"]
        gamma_e = calibration["gamma_energy"]
        gamma_c = calibration["gamma_composite"]
    else:
        ref_power = 1.03  # Nominal unit signal + ~15 dB SNR noise
        h0_stats = None
        # Analytical CFAR threshold approximation from normal tail
        z_thr = float(norm.ppf(1.0 - p_fa))
        gamma_e = ref_power + z_thr * 0.12
        gamma_c = float(norm.ppf(1.0 - p_fa / 2.5))

    stats = composite_detection_score(rx, fs=fs, ref_power=ref_power, h0_stats=h0_stats)
    jammed_energy = bool(stats["energy_ratio"] > gamma_e)
    jammed_composite = bool(stats["composite_score"] > gamma_c)
    return {
        "jammed": jammed_composite,
        "jammed_energy_only": jammed_energy,
        "jammed_composite": jammed_composite,
        "gamma_energy": float(gamma_e),
        "gamma_composite": float(gamma_c),
        **stats,
    }
