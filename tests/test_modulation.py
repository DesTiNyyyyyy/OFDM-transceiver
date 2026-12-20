import numpy as np
from src.modulation import Modulator


#тест на восстановление битов. Если канала нет то биты восстанавливаются идеально
def test_qpsk_roundtrip():
    mod = Modulator("QPSK") 
    bits = np.random.randint(0, 2, 1000) 
    symbols = mod.modulate(bits) 
    recovered = mod.demodulate(symbols) 
    assert np.array_equal(bits[:len(recovered)], recovered)


#проверка на нормировку мощности 
def test_qpsk_power():
    mod = Modulator("QPSK")
    assert np.isclose(np.mean(np.abs(mod.constellation)**2), 1.0)