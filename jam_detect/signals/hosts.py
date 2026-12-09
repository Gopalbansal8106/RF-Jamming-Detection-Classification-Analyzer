"""Host communication signal generators and demodulators (QPSK, OFDM, DSSS)."""

from typing import Any, Dict, Optional, Tuple
import numpy as np

from jam_detect.config import DEFAULT_CONFIG, SignalConfig


def rrc_filter(beta: float = 0.35, sps: int = 4, span: int = 4) -> np.ndarray:
    """Create a unit-energy Root-Raised-Cosine (RRC) FIR filter."""
    n = np.arange(-span * sps, span * sps + 1, dtype=np.float64)
    t = n / float(sps)
    h = np.zeros_like(t)

    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 + beta * (4.0 / np.pi - 1.0)
        elif beta > 0 and abs(abs(4.0 * beta * ti) - 1.0) < 1e-8:
            h[idx] = (beta / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - beta)) + 4.0 * beta * ti * np.cos(
                np.pi * ti * (1.0 + beta)
            )
            den = np.pi * ti * (1.0 - (4.0 * beta * ti) ** 2)
            h[idx] = num / den

    h /= np.sqrt(np.sum(h ** 2))
    return h


def _normalize_power(sig: np.ndarray, target_power: float = 1.0) -> np.ndarray:
    p = float(np.mean(np.abs(sig) ** 2))
    if p <= 1e-15:
        return sig
    return sig * np.sqrt(target_power / p)


def generate_qpsk(
    num_samples: int = DEFAULT_CONFIG.num_samples,
    sps: int = DEFAULT_CONFIG.sps,
    beta: float = DEFAULT_CONFIG.rrc_beta,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate unit-power RRC-shaped complex baseband QPSK frame."""
    rng = rng or np.random.default_rng()
    span = 4
    taps = rrc_filter(beta=beta, sps=sps, span=span)
    half = (len(taps) - 1) // 2

    num_payload_syms = int(np.ceil(num_samples / sps))
    guard_syms = span + 2
    total_syms = num_payload_syms + 2 * guard_syms

    bits = rng.integers(0, 2, size=total_syms * 2, dtype=np.int32)
    b_i = 1.0 - 2.0 * bits[0::2]
    b_q = 1.0 - 2.0 * bits[1::2]
    syms = (b_i + 1j * b_q) / np.sqrt(2.0)

    up = np.zeros(total_syms * sps, dtype=np.complex128)
    up[::sps] = syms
    shaped = np.convolve(up, taps, mode="full")

    start = guard_syms * sps + half
    sig = shaped[start : start + num_samples]
    sig = _normalize_power(sig, 1.0)

    payload_bits = bits[guard_syms * 2 : (guard_syms + num_payload_syms) * 2]
    # Only evaluate complete symbols whose sample index lies inside num_samples
    valid_syms = min(num_payload_syms, (num_samples - 1) // sps + 1)
    meta = {
        "host_type": "qpsk",
        "tx_bits": payload_bits[: valid_syms * 2],
        "valid_syms": valid_syms,
        "sps": sps,
        "rrc_taps": taps,
    }
    return sig, meta


def demodulate_qpsk(rx: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Matched-filter and hard-decide QPSK bits."""
    taps = meta["rrc_taps"]
    sps = meta["sps"]
    valid_syms = meta["valid_syms"]

    mf = np.convolve(rx, taps, mode="same")
    sample_idx = np.arange(valid_syms) * sps
    rx_syms = mf[sample_idx]

    bits_out = np.empty(valid_syms * 2, dtype=np.int32)
    bits_out[0::2] = (np.real(rx_syms) < 0).astype(np.int32)
    bits_out[1::2] = (np.imag(rx_syms) < 0).astype(np.int32)
    return bits_out


def generate_ofdm(
    num_samples: int = DEFAULT_CONFIG.num_samples,
    nfft: int = DEFAULT_CONFIG.ofdm_nfft,
    cp: int = DEFAULT_CONFIG.ofdm_cp,
    active_subcarriers: int = DEFAULT_CONFIG.ofdm_active_subcarriers,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate unit-power QPSK-OFDM baseband signal with spectral guard bands."""
    rng = rng or np.random.default_rng()
    sym_len = nfft + cp
    num_ofdm_syms = int(np.ceil(num_samples / sym_len))

    half_active = active_subcarriers // 2
    pos_bins = np.arange(1, half_active + 1)
    neg_bins = np.arange(nfft - half_active, nfft)
    active_idx = np.concatenate([pos_bins, neg_bins])
    n_sub = len(active_idx)

    bits = rng.integers(0, 2, size=(num_ofdm_syms, n_sub * 2), dtype=np.int32)
    b_i = 1.0 - 2.0 * bits[:, 0::2]
    b_q = 1.0 - 2.0 * bits[:, 1::2]
    qpsk_grid = (b_i + 1j * b_q) / np.sqrt(2.0)

    freq_grid = np.zeros((num_ofdm_syms, nfft), dtype=np.complex128)
    freq_grid[:, active_idx] = qpsk_grid

    time_syms = np.fft.ifft(freq_grid, axis=1) * np.sqrt(nfft)
    cp_syms = np.concatenate([time_syms[:, -cp:], time_syms], axis=1)
    sig = cp_syms.reshape(-1)[:num_samples]
    sig = _normalize_power(sig, 1.0)

    complete_syms = num_samples // sym_len
    meta = {
        "host_type": "ofdm",
        "tx_bits": bits[:complete_syms].reshape(-1),
        "complete_syms": complete_syms,
        "nfft": nfft,
        "cp": cp,
        "active_idx": active_idx,
    }
    return sig, meta


def demodulate_ofdm(rx: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Strip CP, FFT, and hard-decide QPSK-OFDM bits."""
    nfft = meta["nfft"]
    cp = meta["cp"]
    complete_syms = meta["complete_syms"]
    active_idx = meta["active_idx"]

    sym_len = nfft + cp
    blocks = rx[: complete_syms * sym_len].reshape(complete_syms, sym_len)
    no_cp = blocks[:, cp:]
    freq = np.fft.fft(no_cp, axis=1) / np.sqrt(nfft)
    sub_rx = freq[:, active_idx]

    bits_out = np.empty((complete_syms, len(active_idx) * 2), dtype=np.int32)
    bits_out[:, 0::2] = (np.real(sub_rx) < 0).astype(np.int32)
    bits_out[:, 1::2] = (np.imag(sub_rx) < 0).astype(np.int32)
    return bits_out.reshape(-1)


def generate_dsss(
    num_samples: int = DEFAULT_CONFIG.num_samples,
    sps: int = DEFAULT_CONFIG.sps,
    sf: int = DEFAULT_CONFIG.dsss_sf,
    beta: float = DEFAULT_CONFIG.rrc_beta,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate unit-power DSSS (BPSK + Barker/PN spreading) signal."""
    rng = rng or np.random.default_rng()
    span = 4
    taps = rrc_filter(beta=beta, sps=sps, span=span)
    half = (len(taps) - 1) // 2

    # 7-chip Barker sequence when sf==7, else deterministic +/-1 PN sequence
    if sf == 7:
        pn = np.array([1, 1, 1, -1, -1, 1, -1], dtype=np.float64)
    else:
        pn = rng.choice([-1.0, 1.0], size=sf)

    samples_per_bit = sf * sps
    num_payload_bits = num_samples // samples_per_bit
    guard_bits = 2
    total_bits = num_payload_bits + 2 * guard_bits + 1

    bits = rng.integers(0, 2, size=total_bits, dtype=np.int32)
    bpsk_syms = 1.0 - 2.0 * bits
    chips = np.outer(bpsk_syms, pn).reshape(-1)

    up = np.zeros(len(chips) * sps, dtype=np.complex128)
    up[::sps] = chips
    shaped = np.convolve(up, taps, mode="full")

    start = guard_bits * samples_per_bit + half
    sig = shaped[start : start + num_samples]
    sig = _normalize_power(sig, 1.0)

    payload_bits = bits[guard_bits : guard_bits + num_payload_bits]
    meta = {
        "host_type": "dsss",
        "tx_bits": payload_bits,
        "num_bits": num_payload_bits,
        "pn": pn,
        "sf": sf,
        "sps": sps,
        "rrc_taps": taps,
    }
    return sig, meta


def demodulate_dsss(rx: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Matched-filter, despread with PN code, and hard-decide DSSS bits."""
    taps = meta["rrc_taps"]
    sps = meta["sps"]
    sf = meta["sf"]
    pn = meta["pn"]
    num_bits = meta["num_bits"]

    mf = np.convolve(rx, taps, mode="same")
    total_chips = num_bits * sf
    chip_samples = mf[np.arange(total_chips) * sps].reshape(num_bits, sf)
    despread = np.real(chip_samples @ pn)
    return (despread < 0).astype(np.int32)


def generate_host(
    host_type: str = "qpsk",
    cfg: SignalConfig = DEFAULT_CONFIG,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Dispatch host signal generator by name ('qpsk', 'ofdm', 'dsss')."""
    ht = host_type.lower()
    if ht == "qpsk":
        return generate_qpsk(cfg.num_samples, cfg.sps, cfg.rrc_beta, rng=rng)
    if ht == "ofdm":
        return generate_ofdm(
            cfg.num_samples,
            cfg.ofdm_nfft,
            cfg.ofdm_cp,
            cfg.ofdm_active_subcarriers,
            rng=rng,
        )
    if ht == "dsss":
        return generate_dsss(
            cfg.num_samples, cfg.sps, cfg.dsss_sf, cfg.rrc_beta, rng=rng
        )
    raise ValueError(f"Unknown host_type '{host_type}'. Choose from qpsk, ofdm, dsss.")


def demodulate_host(rx: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """Dispatch host demodulator using metadata."""
    ht = meta["host_type"]
    if ht == "qpsk":
        return demodulate_qpsk(rx, meta)
    if ht == "ofdm":
        return demodulate_ofdm(rx, meta)
    if ht == "dsss":
        return demodulate_dsss(rx, meta)
    raise ValueError(f"Unknown host_type '{ht}' in metadata.")
