# tests/test_end_to_end.py
import numpy as np
from src.modulation import Modulator
from src.resource_grid import ResourceGrid
from src.ofdm_core import OFDMCore
from src.channel import AWGNChannel
from src.channel_estimation import ChannelEstimator
from src.equalizers import Equalizer
from src.ber import calculate_ber


def _run_chain(config, snr_db, channel_type="AWGN"):
    """Вспомогательная функция для интеграционных тестов."""
    np.random.seed(config.random_seed)
    mod = Modulator(config.modulation)
    rg = ResourceGrid(config)
    ofdm = OFDMCore(config)
    est = ChannelEstimator(config, rg)
    eq = Equalizer(config)

    bits = np.random.randint(0, 2, config.num_bits)
    symbols = mod.modulate(bits)
    data_symbols = symbols[:len(rg.data_positions)]
    pilot_symbols = np.ones(len(rg.pilot_positions), dtype=complex)

    grid = rg.map(data_symbols, pilot_symbols)
    signal = ofdm.modulate(grid)

    if channel_type == "AWGN":
        rx_signal = AWGNChannel(snr_db).apply(signal)
    else:
        rx_signal = signal  # идеальный канал

    rx_grid = ofdm.demodulate(rx_signal)
    rx_pilots = rg.extract_pilots(rx_grid)
    H_pilots = est.ls_estimate(rx_pilots, pilot_symbols)
    H_hat = est.interpolate(H_pilots)
    noise_var = 1.0 / (10 ** (snr_db / 10))
    eq_grid = eq.mmse(rx_grid, H_hat, noise_var)
    rx_data = rg.extract_data(eq_grid)
    rx_bits = mod.demodulate(rx_data)

    return calculate_ber(bits, rx_bits)


def test_end_to_end_no_channel(config):
    """Без канала BER должен быть 0 — проверка стыковки всех модулей."""
    ber = _run_chain(config, snr_db=100, channel_type="ideal")
    assert ber == 0.0


def test_end_to_end_awgn_high_snr(config):
    """В AWGN при SNR=20 дБ BER для QPSK должен быть < 1e-4."""
    ber = _run_chain(config, snr_db=20, channel_type="AWGN")
    assert ber < 1e-4