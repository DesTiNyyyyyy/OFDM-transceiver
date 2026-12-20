import numpy as np
from src.resource_grid import ResourceGrid
from config.system_config import SystemConfig

def test_grid_pilot_count():
    config = SystemConfig()
    grid = ResourceGrid(config)
    total = config.num_symbols * config.num_subcarriers
    assert len(grid.data_positions) + len(grid.pilot_positions) == total

def test_grid_roundtrip():
    config = SystemConfig()
    grid = ResourceGrid(config)
    data = np.random.randn(len(grid.data_positions)) + 1j * np.random.randn(len(grid.data_positions))
    pilots = np.ones(len(grid.pilot_positions))
    mapped = grid.map(data, pilots)
    extracted = grid.extract_data(mapped)
    assert np.allclose(data, extracted)