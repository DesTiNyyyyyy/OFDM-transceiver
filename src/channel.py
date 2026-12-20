import numpy as np


class AWGNChannel:
    def __init__(self, snr_db: float):
        self.snr_db = snr_db

    def apply(self, signal: np.ndarray) -> np.ndarray:
        signal_power = np.mean(np.abs(signal) ** 2)
        snr_linear = 10 ** (self.snr_db / 10)
        noise_power = signal_power / snr_linear
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
        )
        return signal + noise 

class TDLChannel:
    def __init__(self, config, delay_spread_ns: float = 100):
        self.config = config
        self.taps = self._get_tdl_a_taps(delay_spread_ns)

    def _get_tdl_a_taps(self, delay_spread_ns: float) -> list:
        """Упрощённый TDL-A: список (delay_samples, power_linear)."""
        # Задержки в нс
        delays_ns = np.array([0, 10, 20, 30, 50, 80, 110, 150, 200])
        powers_db = np.array([-13.4, 0, -2.2, -4, -6, -8.2, -9.9, -10.5, -12])
        powers_linear = 10 ** (powers_db / 10)
        powers_linear /= powers_linear.sum()  # нормировка на единичную мощность
        # Переводим задержки в отсчёты: τ_samples = τ_ns * fs / 1e9
        fs = self.config.fft_size * self.config.subcarrier_spacing  # частота дискретизации
        delays_samples = np.round(delays_ns * fs / 1e9).astype(int)
        return list(zip(delays_samples, powers_linear))

    def apply(self, signal: np.ndarray, snr_db: float) -> np.ndarray:
        # Свёртка с taps (упрощённо: сумма задержанных копий)
        y = np.zeros(len(signal), dtype=complex)
        for delay, power in self.taps:
            if delay == 0:
                y += np.sqrt(power) * signal
            else:
                y[delay:] += np.sqrt(power) * signal[:-delay]
        # Добавляем AWGN
        return AWGNChannel(snr_db).apply(y)

    