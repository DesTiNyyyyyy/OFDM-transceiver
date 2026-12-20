import numpy as np 


class OFDMCore:
    def __init__(self, config):
        self.config = config
        self.fft_size = config.fft_size
        self.cp_length = config.cp_length
        self.num_subcarriers = config.num_subcarriers
        self.subcarrier_offset = (self.fft_size - self.num_subcarriers) // 2 #смещение активных поднесущих


    def modulate(self, grid: np.ndarray) -> np.ndarray:
        """Grid (num_symbols, num_subcarriers) к временному сигналу """
        num_symbols = grid.shape[0]
        signal = []
        for t in range(num_symbols):
            # Вставляем активные поднесущие в массив fft_size
            freq_domain = np.zeros(self.fft_size, dtype=complex)
            freq_domain[self.subcarrier_offset:self.subcarrier_offset + self.num_subcarriers] = grid[t]
            # IFFT с ортонормировкой
            time_symbol = np.fft.ifft(freq_domain, norm='ortho')
            # Добавляем CP
            cp = time_symbol[-self.cp_length:]
            signal.append(np.concatenate([cp, time_symbol]))
        return np.concatenate(signal)

    def demodulate(self, signal: np.ndarray) -> np.ndarray:
        symbol_len = self.fft_size + self.cp_length
        num_symbols = len(signal) // symbol_len
        grid = np.zeros((num_symbols, self.num_subcarriers), dtype=complex)
        for t in range(num_symbols):
            symbol = signal[t * symbol_len:(t + 1) * symbol_len]
            # Удаляем CP
            symbol_no_cp = symbol[self.cp_length:]
            # FFT
            freq_domain = np.fft.fft(symbol_no_cp, norm='ortho')
            # Извлекаем активные поднесущие
            grid[t] = freq_domain[self.subcarrier_offset:self.subcarrier_offset + self.num_subcarriers]
        return grid
    