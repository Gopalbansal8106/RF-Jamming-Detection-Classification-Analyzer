"""Jamming waveform generators, AWGN channel, and end-to-end frame simulator."""

from typing import Any, Dict, Optional
import numpy as np
from scipy.signal import butter, filtfilt

from jam_detect.config import CLASS_NAMES, DEFAULT_CONFIG, SignalConfig
from jam_detect.signals.hosts import demodulate_host, generate_host, rrc_filter


def _scale_to_power(sig: np.ndarray, target_power: float) -> np.ndarray:
    p = float(np.mean(np.abs(sig) ** 2))
    if p <= 1e-18:
        return sig
    return sig * np.sqrt(target_power / p)


def add_awgn(
    signal: np.ndarray,
    snr_db: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate complex circular AWGN calibrated to the input signal power."""
    rng = rng or np.random.default_rng()
    sig_power = float(np.mean(np.abs(signal) ** 2))
    noise_power = sig_power * (10.0 ** (-snr_db / 10.0))
    std = np.sqrt(noise_power / 2.0)
    return std * (rng.standard_normal(len(signal)) + 1j * rng.standard_normal(len(signal)))


def generate_jammer(
    jammer_type: str,
    num_samples: int = DEFAULT_CONFIG.num_samples,
    fs: float = DEFAULT_CONFIG.fs,
    jsr_db: float = 10.0,
    signal_power: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a complex baseband jammer calibrated to target average JSR (dB)."""
    rng = rng or np.random.default_rng()
    jt = jammer_type.lower()
    if jt not in CLASS_NAMES:
        raise ValueError(f"Unknown jammer_type '{jammer_type}'. Expected one of {CLASS_NAMES}.")

    if jt == "clean":
        return np.zeros(num_samples, dtype=np.complex128)

    target_power = signal_power * (10.0 ** (jsr_db / 10.0))
    n = np.arange(num_samples, dtype=np.float64)
    t = n / fs

    if jt == "barrage":
        j = rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)
        return _scale_to_power(j, target_power)

    if jt == "partial_band":
        # Complex Gaussian noise band-limited to fraction rho of Nyquist band, shifted to f_off
        rho = float(rng.uniform(0.15, 0.40))
        b, a = butter(5, min(0.9, rho), btype="low")
        raw = rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)
        lp = filtfilt(b, a, raw)
        max_off = 0.5 * (1.0 - rho) * fs * 0.85
        f_off = float(rng.uniform(-max_off, max_off))
        j = lp * np.exp(1j * 2.0 * np.pi * f_off * t)
        return _scale_to_power(j, target_power)

    if jt == "single_tone":
        f_tone = float(rng.uniform(-0.42 * fs, 0.42 * fs))
        if abs(f_tone) < 0.02 * fs:
            f_tone = 0.15 * fs * (1.0 if f_tone >= 0 else -1.0)
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        j = np.exp(1j * (2.0 * np.pi * f_tone * t + phi))
        return _scale_to_power(j, target_power)

    if jt == "multi_tone":
        num_tones = int(rng.integers(3, 7))
        # Pick well-separated frequencies across the band
        grid = np.linspace(-0.42 * fs, 0.42 * fs, 24)
        chosen = rng.choice(grid, size=num_tones, replace=False)
        j = np.zeros(num_samples, dtype=np.complex128)
        for fk in chosen:
            phi = float(rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(0.75, 1.25))
            j += amp * np.exp(1j * (2.0 * np.pi * fk * t + phi))
        return _scale_to_power(j, target_power)

    if jt == "sweep":
        # Linear FM chirp sweeping across a wide portion of the band
        direction = 1.0 if rng.random() < 0.5 else -1.0
        f0 = direction * float(rng.uniform(-0.42 * fs, -0.22 * fs))
        f1 = direction * float(rng.uniform(0.22 * fs, 0.42 * fs))
        T = num_samples / fs
        mu = (f1 - f0) / T
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        phase = 2.0 * np.pi * (f0 * t + 0.5 * mu * (t ** 2)) + phi
        j = np.exp(1j * phase)
        return _scale_to_power(j, target_power)

    if jt == "pulsed":
        # Periodic or bursty high-power pulses with duty cycle D in [0.12, 0.32]
        duty = float(rng.uniform(0.12, 0.32))
        num_pulses = int(rng.integers(2, 6))
        period = num_samples / num_pulses
        pulse_width = max(16, int(round(duty * period)))
        phase_offset = int(rng.integers(0, max(1, int(period))))
        envelope = np.zeros(num_samples, dtype=np.float64)
        for p_idx in range(-1, num_pulses + 1):
            start = int(round(p_idx * period)) + phase_offset
            end = start + pulse_width
            s_clip = max(0, start)
            e_clip = min(num_samples, end)
            if s_clip < e_clip:
                envelope[s_clip:e_clip] = 1.0
        carrier = rng.standard_normal(num_samples) + 1j * rng.standard_normal(num_samples)
        j = envelope * carrier
        return _scale_to_power(j, target_power)

    if jt == "modulated":
        # Band-limited BPSK/QPSK-like interferer (non-Gaussian, cyclostationary)
        j_sps = int(rng.choice([6, 8, 10]))
        taps = rrc_filter(beta=0.3, sps=j_sps, span=4)
        n_syms = int(np.ceil(num_samples / j_sps)) + 10
        use_bpsk = bool(rng.random() < 0.7)
        if use_bpsk:
            syms = rng.choice([-1.0, 1.0], size=n_syms).astype(np.complex128)
        else:
            syms = (
                rng.choice([-1.0, 1.0], size=n_syms)
                + 1j * rng.choice([-1.0, 1.0], size=n_syms)
            ) / np.sqrt(2.0)
        up = np.zeros(n_syms * j_sps, dtype=np.complex128)
        up[::j_sps] = syms
        base = np.convolve(up, taps, mode="full")
        half = (len(taps) - 1) // 2 + 4 * j_sps
        bb = base[half : half + num_samples]
        f_off = float(rng.uniform(-0.28 * fs, 0.28 * fs))
        phi = float(rng.uniform(0.0, 2.0 * np.pi))
        j = bb * np.exp(1j * (2.0 * np.pi * f_off * t + phi))
        return _scale_to_power(j, target_power)

    raise RuntimeError(f"Unhandled jammer_type: {jammer_type}")


def compute_ber(rx: np.ndarray, host_meta: Dict[str, Any]) -> float:
    """Demodulate host signal from received frame and return Bit Error Rate."""
    tx_bits = host_meta["tx_bits"]
    if len(tx_bits) == 0:
        return 0.0
    rx_bits = demodulate_host(rx, host_meta)
    n = min(len(tx_bits), len(rx_bits))
    return float(np.mean(tx_bits[:n] != rx_bits[:n]))


def simulate_frame(
    host_type: str = "qpsk",
    jammer_type: str = "clean",
    snr_db: float = 15.0,
    jsr_db: float = 10.0,
    cfg: SignalConfig = DEFAULT_CONFIG,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """Generate a full received frame r = s + w + j with ground-truth metadata."""
    rng = rng or np.random.default_rng()
    s, host_meta = generate_host(host_type=host_type, cfg=cfg, rng=rng)
    p_s = float(np.mean(np.abs(s) ** 2))
    w = add_awgn(s, snr_db=snr_db, rng=rng)
    j = generate_jammer(
        jammer_type=jammer_type,
        num_samples=cfg.num_samples,
        fs=cfg.fs,
        jsr_db=jsr_db,
        signal_power=p_s,
        rng=rng,
    )
    rx = s + w + j
    p_w = float(np.mean(np.abs(w) ** 2))
    p_j = float(np.mean(np.abs(j) ** 2))

    return {
        "rx": rx,
        "signal": s,
        "noise": w,
        "jammer": j,
        "host_type": host_type,
        "jammer_type": jammer_type,
        "host_meta": host_meta,
        "fs": cfg.fs,
        "snr_db_actual": 10.0 * np.log10(p_s / max(p_w, 1e-18)),
        "jsr_db_actual": 10.0 * np.log10(p_j / p_s) if p_j > 0 else -np.inf,
    }
