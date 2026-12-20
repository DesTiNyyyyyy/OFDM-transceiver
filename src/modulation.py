import numpy as np


class Modulator:
    def __init__(self, scheme: str = "QPSK"):
        self.scheme = scheme
        self.bits_per_symbol = {"QPSK": 2, "16QAM": 4, "64QAM": 6}[scheme]
        self.constellation = self._build_constellation()


    def _build_constellation(self) -> np.ndarray:
        if self.scheme == "QPSK":
            points = np.array([-1-1j, -1+1j, 1+1j,1-1j])
            return points / np.sqrt(2) # нормировка мощности по уровню 0.707
        elif self.scheme == "16PSK":
            levels = np.array([-3, -1, 1, 3])
            points = np.array([l_i + 1j * l_q for l_i in levels for l_q in levels])
            return points / np.sqrt(10)
        else: 
            raise ValueError(f" Неподдерживаемый тип модуляции при создании данных: {self.scheme}")


    def modulate(self, bits:np.ndarray) -> np.ndarray:
            # группировка битов по символам
            n_symbols = len(bits) // self.bits_per_symbol
            bits = bits[:n_symbols * self.bits_per_symbol].reshape(n_symbols, self.bits_per_symbol)

            indecies = bits @ (2 **np.arange(self.bits_per_symbol -1, -1, -1))
            return self.constellation[indecies]


    def demodulate(self, symbols: np.ndarray) -> np.ndarray:
        # Ближайшая точка созвездия по евклидову расстоянию
        distances = np.abs(symbols[:, None] - self.constellation[None, :])
        indecies = np.argmin(distances, axis=1)
        # Перенос индексов в биты
        bits = ((indecies[:, None] >> np.arange(self.bits_per_symbol -1, -1, -1)) & 1)
        return bits.flatten()