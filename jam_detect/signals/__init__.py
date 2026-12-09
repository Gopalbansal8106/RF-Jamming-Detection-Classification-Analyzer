"""Signal generation for host communications and jamming waveforms."""

from jam_detect.signals.hosts import (
    demodulate_dsss,
    demodulate_host,
    demodulate_ofdm,
    demodulate_qpsk,
    generate_dsss,
    generate_host,
    generate_ofdm,
    generate_qpsk,
    rrc_filter,
)
from jam_detect.signals.jammers import (
    add_awgn,
    compute_ber,
    generate_jammer,
    simulate_frame,
)

__all__ = [
    "rrc_filter",
    "generate_qpsk",
    "demodulate_qpsk",
    "generate_ofdm",
    "demodulate_ofdm",
    "generate_dsss",
    "demodulate_dsss",
    "generate_host",
    "demodulate_host",
    "add_awgn",
    "generate_jammer",
    "simulate_frame",
    "compute_ber",
]
