"""Unit tests for host communication links (QPSK, OFDM, DSSS) and jamming generators."""

import numpy as np
import pytest

from jam_detect.config import CLASS_NAMES, DEFAULT_CONFIG, HOST_TYPES
from jam_detect.signals.hosts import generate_host
from jam_detect.signals.jammers import compute_ber, generate_jammer, simulate_frame


@pytest.mark.parametrize("host_type", HOST_TYPES)
def test_host_signals_unit_power_and_zero_ber_high_snr(host_type: str) -> None:
    rng = np.random.default_rng(123)
    sig, meta = generate_host(host_type=host_type, cfg=DEFAULT_CONFIG, rng=rng)
    assert len(sig) == DEFAULT_CONFIG.num_samples
    assert np.isclose(np.mean(np.abs(sig) ** 2), 1.0, atol=1e-6)

    sim = simulate_frame(
        host_type=host_type,
        jammer_type="clean",
        snr_db=35.0,
        cfg=DEFAULT_CONFIG,
        rng=rng,
    )
    ber = compute_ber(sim["rx"], sim["host_meta"])
    assert ber == 0.0


@pytest.mark.parametrize("jammer_type", CLASS_NAMES)
def test_jammer_power_calibration_matches_jsr(jammer_type: str) -> None:
    rng = np.random.default_rng(456)
    jsr_db = 12.0
    j = generate_jammer(
        jammer_type=jammer_type,
        num_samples=DEFAULT_CONFIG.num_samples,
        fs=DEFAULT_CONFIG.fs,
        jsr_db=jsr_db,
        signal_power=1.0,
        rng=rng,
    )
    assert len(j) == DEFAULT_CONFIG.num_samples
    p_j = float(np.mean(np.abs(j) ** 2))
    if jammer_type == "clean":
        assert p_j == 0.0
    else:
        expected = 10.0 ** (jsr_db / 10.0)
        assert np.isclose(p_j, expected, rtol=1e-4)


def test_dsss_outperforms_qpsk_under_single_tone_jamming() -> None:
    rng = np.random.default_rng(99)
    qpsk_bers, dsss_bers = [], []
    for _ in range(15):
        s_q = simulate_frame("qpsk", "single_tone", snr_db=20.0, jsr_db=4.0, rng=rng)
        s_d = simulate_frame("dsss", "single_tone", snr_db=20.0, jsr_db=4.0, rng=rng)
        qpsk_bers.append(compute_ber(s_q["rx"], s_q["host_meta"]))
        dsss_bers.append(compute_ber(s_d["rx"], s_d["host_meta"]))
    assert np.mean(dsss_bers) < np.mean(qpsk_bers)
