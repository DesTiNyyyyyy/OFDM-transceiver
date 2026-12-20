import numpy as np

class ResourceGrid:
    def __init__(self, config):
        self.config = config
        self.grid = np.zeros(
            (config.num_symbols, config.num_subcarriers), dtype=complex
            )
        # Каждая pilot_spacing-я поднесущая во всех символах
        self.pilot_freq_indices = np.arange(0, config.num_subcarriers, config.pilot_spacing)
        self.pilot_positions = [
            (t, f) for t in range(config.num_symbols) for f in self.pilot_freq_indices
        ]
        # Позиции данных: все остальные клетки
        self.data_positions = [
            (t, f) for t in range(config.num_symbols) for f in range(config.num_subcarriers)
            if f not in self.pilot_freq_indices
        ]


    def map(self, data_symbols: np.ndarray, pilot_symbols: np.ndarray) -> np.ndarray:
    
        grid = np.zeros_like(self.grid)
        # Данные
        for (t, f), sym in zip(self.data_positions, data_symbols):
            grid[t, f] = sym
        # Пилоты (известные символы)
        for (t, f), sym in zip(self.pilot_positions, pilot_symbols):
            grid[t, f] = sym
        self.grid = grid
        return grid


    def extract_pilots(self, rx_grid: np.ndarray) -> np.ndarray:
        #извлекаем принятые пилоты из сетки
        return np.array([rx_grid[t, f] for t, f in self.pilot_positions])


    def extract_data(self, rx_grid: np.ndarray) -> np.ndarray:
        #извлекаем данные из сетки
        return np.array([rx_grid[t, f] for t, f in self.data_positions])
    