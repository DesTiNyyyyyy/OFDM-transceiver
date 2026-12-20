import numpy as np
from src.channel import AWGNChannel


def test_awgn_snr():
    signal = np.ones(10000, dtype=complex)
    noisy = AWGNChannel(snr_db=10).apply(signal)
    measured_snr = 10 * np.log10(np.mean(np.abs(signal)**2) / np.mean(np.abs(noisy - signal)**2))
    assert abs(measured_snr - 10) < 1.0  # допуск на статистику