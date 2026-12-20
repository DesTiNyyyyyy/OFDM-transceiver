import numpy as np
from src.equalizers import Equalizer
from config.system_config import SystemConfig

def test_zf_perfect_channel():
    config = SystemConfig()
    rx = np.array([1+1j, 2+2j])
    H = np.array([1+0j, 1+0j])
    eq = Equalizer(config).zf(rx, H)
    assert np.allclose(eq, rx)  # канал = 1, ZF ничего не меняет