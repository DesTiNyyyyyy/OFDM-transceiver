import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from config.system_config import SystemConfig
from src.modulation import Modulator
from src.resource_grid import ResourceGrid
from src.ofdm_core import OFDMCore
from src.channel import AWGNChannel, TDLChannel
from src.channel_estimation import ChannelEstimator
from src.equalizers import Equalizer
from src.ber import calculate_ber, theoretical_ber_qpsk

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_chain(config: SystemConfig, snr_db: float,
              channel_type: str = "AWGN",
              equalizer_type: str = "MMSE",
              return_symbols: bool = False):
    """Прогон цепочки TX -> канал -> RX. Возвращает BER (и опционально символы)."""
    np.random.seed(config.random_seed)

    mod = Modulator(config.modulation)
    rg = ResourceGrid(config)
    ofdm = OFDMCore(config)
    est = ChannelEstimator(config, rg)   # важно: передаём rg вторым аргументом
    eq = Equalizer(config)
    num_bits = len(rg.data_positions) * mod.bits_per_symbol 
    bits = np.random.randint(0, 2, num_bits)

    # TX
    bits = np.random.randint(0, 2, config.num_bits)
    symbols = mod.modulate(bits)
    data_symbols = symbols[:len(rg.data_positions)]
    pilot_symbols = np.ones(len(rg.pilot_positions), dtype=complex)

    grid = rg.map(data_symbols, pilot_symbols)
    signal = ofdm.modulate(grid)

    # Channel
    if channel_type == "AWGN":
        rx_signal = AWGNChannel(snr_db).apply(signal)
    elif channel_type == "TDL-A":
        rx_signal = TDLChannel(config).apply(signal, snr_db)
    else:
        raise ValueError(f"Unknown channel: {channel_type}")

    # RX
    rx_grid = ofdm.demodulate(rx_signal)
    rx_pilots = rg.extract_pilots(rx_grid)
    H_pilots = est.ls_estimate(rx_pilots, pilot_symbols)
    H_hat = est.interpolate(H_pilots)

    noise_var = 1.0 / (10 ** (snr_db / 10))
    if equalizer_type == "ZF":
        eq_grid = eq.zf(rx_grid, H_hat)
    else:
        eq_grid = eq.mmse(rx_grid, H_hat, noise_var)

    rx_data_before_eq = rg.extract_data(rx_grid)  # без компенсации канала
    rx_data_after_eq = rg.extract_data(eq_grid)   # после эквалайзера

    rx_bits = mod.demodulate(rx_data_after_eq)
    ber = calculate_ber(bits, rx_bits)

    if return_symbols:
        return ber, data_symbols, rx_data_before_eq, rx_data_after_eq
    return ber


def save_ber_plot(config: SystemConfig):
    snrs = np.arange(
        config.snr_db_range[0],
        config.snr_db_range[1] + 1,
        config.snr_db_range[2],
    )

    ber_awgn_sim = [run_chain(config, s, "AWGN", "MMSE") for s in snrs]
    ber_awgn_theory = [theoretical_ber_qpsk(s) for s in snrs]
    ber_tdl_zf = [run_chain(config, s, "TDL-A", "ZF") for s in snrs]
    ber_tdl_mmse = [run_chain(config, s, "TDL-A", "MMSE") for s in snrs]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.semilogy(snrs, ber_awgn_sim, "o-", label="AWGN (sim)")
    ax.semilogy(snrs, ber_awgn_theory, "--", label="AWGN (theory)")
    ax.semilogy(snrs, ber_tdl_zf, "s-", label="TDL-A, ZF")
    ax.semilogy(snrs, ber_tdl_mmse, "^-", label="TDL-A, MMSE")

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("BER")
    ax.set_title(f"BER vs SNR ({config.modulation})")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.set_ylim(1e-5, 1.0)
    ax.legend()

    out = RESULTS_DIR / "ber_curves.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def save_constellation_plots(config: SystemConfig, snr_db: float = 15.0):
    _, tx_syms, rx_before, rx_after = run_chain(
        config, snr_db, "TDL-A", "MMSE", return_symbols=True
    )

    for data, filename, title in [
        (rx_before, "constellation_before_eq.png", "Constellation before equalizer (TDL-A)"),
        (rx_after, "constellation_after_eq.png", "Constellation after MMSE equalizer (TDL-A)"),
    ]:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(data.real, data.imag, s=6, alpha=0.5)
        ax.set_xlabel("In-phase (I)")
        ax.set_ylabel("Quadrature (Q)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_aspect("equal")
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.8, 1.8)
        

        out = RESULTS_DIR / filename
        fig.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out}")


if __name__ == "__main__":
    config = SystemConfig()
    save_ber_plot(config)
    save_constellation_plots(config, snr_db=30)