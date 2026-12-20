import numpy as np
from src.channel_estimation import ChannelEstimator
from tests.conftest import config, rg


def test_ls_estimate_perfect_channel():
    # Если канал = 1 (без искажений), LS должен вернуть 1
    tx = np.ones(100)
    rx = np.ones(100)
    est = ChannelEstimator(config, rg).ls_estimate(rx, tx)
    assert np.allclose(est, 1.0)