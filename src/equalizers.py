import numpy as np


class Equalizer:
    def __init__(self, config):
        self.config = config

    def zf(self, rx_grid: np.ndarray, H_hat: np.ndarray) -> np.ndarray:
        """Zero-Forcing: X_hat = Y / H_hat."""
        return rx_grid / H_hat

    def mmse(self, rx_grid: np.ndarray, H_hat: np.ndarray, noise_var: float) -> np.ndarray:
        """MMSE: X_hat = Y * conj(H) / (|H|^2 + noise_var)."""
        return rx_grid * np.conj(H_hat) / (np.abs(H_hat) ** 2 + noise_var)