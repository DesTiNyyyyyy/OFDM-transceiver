# src/channel_estimation.py
import numpy as np
from scipy.interpolate import CubicSpline

class ChannelEstimator:
    def __init__(self, config, resource_grid):
        self.config = config
        self.rg = resource_grid

    def ls_estimate(self, rx_pilots: np.ndarray, tx_pilots: np.ndarray) -> np.ndarray:
        """LS на пилотах: H = Y / X."""
        return rx_pilots / tx_pilots

    def interpolate(self, pilot_estimates: np.ndarray, method: str = "linear") -> np.ndarray:
        """Интерполяция на все поднесущие. Возвращает H_hat (num_symbols, num_subcarriers)."""
        num_symbols = self.config.num_symbols
        num_subcarriers = self.config.num_subcarriers
        pilot_freqs = self.rg.pilot_freq_indices
        all_freqs = np.arange(num_subcarriers)
        H_hat = np.zeros((num_symbols, num_subcarriers), dtype=complex)

        # pilot_estimates: (num_symbols * num_pilots_per_symbol,)
        per_symbol = len(pilot_freqs)
        for t in range(num_symbols):
            est = pilot_estimates[t * per_symbol:(t + 1) * per_symbol]
            if method == "linear":
                H_hat[t] = np.interp(all_freqs, pilot_freqs, est.real) + \
                           1j * np.interp(all_freqs, pilot_freqs, est.imag)
            elif method == "spline":
                cs_re = CubicSpline(pilot_freqs, est.real)
                cs_im = CubicSpline(pilot_freqs, est.imag)
                H_hat[t] = cs_re(all_freqs) + 1j * cs_im(all_freqs)
        return H_hat