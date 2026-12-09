"""Central configuration, class taxonomy, and default simulation parameters."""

from dataclasses import dataclass

# 8-class taxonomy: Clean (H0) + 7 distinct jamming types
CLASS_NAMES = [
    "clean",
    "barrage",
    "partial_band",
    "single_tone",
    "multi_tone",
    "sweep",
    "pulsed",
    "modulated",
]

CLASS_DISPLAY_NAMES = {
    "clean": "Clean (No Jamming)",
    "barrage": "Barrage Noise",
    "partial_band": "Partial-Band Noise",
    "single_tone": "Single-Tone (CW)",
    "multi_tone": "Multi-Tone (Comb)",
    "sweep": "Sweep (Chirp)",
    "pulsed": "Pulsed Burst",
    "modulated": "Modulated (BPSK/QPSK)",
}

CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

HOST_TYPES = ["qpsk", "ofdm", "dsss"]


@dataclass(frozen=True)
class SignalConfig:
    """Default physical/discrete-time signal parameters."""

    fs: float = 1_000_000.0  # 1 MHz baseband sample rate
    num_samples: int = 2048  # Samples per observation frame (~2.048 ms)
    sps: int = 4             # Samples per symbol for QPSK / DSSS
    rrc_beta: float = 0.35   # Root-Raised-Cosine roll-off factor
    ofdm_nfft: int = 64      # OFDM FFT size
    ofdm_cp: int = 16        # OFDM cyclic prefix length
    ofdm_active_subcarriers: int = 44  # Active subcarriers (leaves spectral guard)
    dsss_sf: int = 7         # DSSS spreading factor (chips per bit)


DEFAULT_CONFIG = SignalConfig()
