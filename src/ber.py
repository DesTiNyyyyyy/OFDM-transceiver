import numpy as np
from scipy.special import erfc

def calculate_ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    n = min(len(tx_bits), len(rx_bits))
    return float(np.mean(tx_bits[:n] != rx_bits[:n]))

def theoretical_ber_qpsk(snr_db: float) -> float:
    snr_linear = 10 ** (snr_db / 10)
    eb_n0 = snr_linear / 2  # QPSK
    return 0.5 * erfc(np.sqrt(eb_n0))