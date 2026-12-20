import numpy as np
import matplotlib.pyplot as plt

from config.system_config import SystemConfig
from src.modulation import Modulator
from src.resource_grid import ResourceGrid
from src.ofdm_core import OFDMCore
from src.channel import AWGNChannel, TDLChannel
from src.channel_estimation import ChannelEstimator
from src.equalizers import Equalizer
from src.ber import calculate_ber, theoretical_ber_qpsk


def run_simulation(config: SystemConfig, snr_db: float,
                   channel_type: str = "AWGN",
                   equalizer_type: str = "MMSE") -> float:
    np.random.seed(config.random_seed)

    # --- Инициализация модулей ---
    mod = Modulator(config.modulation)
    rg = ResourceGrid(config)
    ofdm = OFDMCore(config)
    est = ChannelEstimator(config, rg)
    eq = Equalizer(config)

    # --- TX ---
    bits = np.random.randint(0, 2, config.num_bits)
    symbols = mod.modulate(bits)

    n_data = len(rg.data_positions)
    data_symbols = symbols[:n_data]
    pilot_symbols = np.ones(len(rg.pilot_positions), dtype=complex)

    grid = rg.map(data_symbols, pilot_symbols)
    signal = ofdm.modulate(grid)

    # --- Channel ---
    if channel_type == "AWGN":
        rx_signal = AWGNChannel(snr_db).apply(signal)
    elif channel_type == "TDL-A":
        rx_signal = TDLChannel(config).apply(signal, snr_db)
    else:
        raise ValueError(f"Unknown channel: {channel_type}")

    # --- RX ---
    rx_grid = ofdm.demodulate(rx_signal)
    rx_pilots = rg.extract_pilots(rx_grid)
    H_pilots = est.ls_estimate(rx_pilots, pilot_symbols)
    H_hat = est.interpolate(H_pilots)

    noise_var = 1.0 / (10 ** (snr_db / 10))
    if equalizer_type == "ZF":
        eq_grid = eq.zf(rx_grid, H_hat)
    else:
        eq_grid = eq.mmse(rx_grid, H_hat, noise_var)

    rx_data = rg.extract_data(eq_grid)
    rx_bits = mod.demodulate(rx_data)

    return calculate_ber(bits, rx_bits)


def plot_ber_curves(config: SystemConfig):
    snr_db_list = np.arange(config.snr_db_range[0],
                            config.snr_db_range[1] + 1,
                            config.snr_db_range[2])

    ber_awgn_sim = [run_simulation(config, snr, "AWGN") for snr in snr_db_list]
    ber_awgn_theory = [theoretical_ber_qpsk(snr) for snr in snr_db_list]
    ber_tdl_zf = [run_simulation(config, snr, "TDL-A", "ZF") for snr in snr_db_list]
    ber_tdl_mmse = [run_simulation(config, snr, "TDL-A", "MMSE") for snr in snr_db_list]

    plt.figure(figsize=(10, 6))
    plt.semilogy(snr_db_list, ber_awgn_sim, 'o-', label='AWGN (sim)')
    plt.semilogy(snr_db_list, ber_awgn_theory, '--', label='AWGN (theory)')
    plt.semilogy(snr_db_list, ber_tdl_zf, 's-', label='TDL-A, ZF')
    plt.semilogy(snr_db_list, ber_tdl_mmse, '^-', label='TDL-A, MMSE')
    plt.xlabel('SNR (dB)')
    plt.ylabel('BER')
    plt.title(f'BER vs SNR ({config.modulation})')
    plt.grid(True, which='both')
    plt.legend()
    plt.tight_layout()
    plt.savefig('results/ber_curves.png', dpi=150)
    plt.show()


if __name__ == "__main__":
    config = SystemConfig()
    plot_ber_curves(config)