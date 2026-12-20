from src.ofdm_core import OFDMCore
from config.system_config import SystemConfig
import numpy as np


def test_ofdm_roundtrip():
    config = SystemConfig()
    core = OFDMCore(config)
    grid = np.random.randn(config.num_symbols, config.num_subcarriers) + \
           1j * np.random.randn(config.num_symbols, config.num_subcarriers)
    signal = core.modulate(grid)
    recovered = core.demodulate(signal)
    assert np.allclose(grid, recovered, atol=1e-10)