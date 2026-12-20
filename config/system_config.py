from dataclasses import dataclass

@dataclass
class SystemConfig:
    # OFDM параметры
    fft_size: int = 2048          # кол-во поднесущих в полосе сигнала (размер БПФ)
    cp_length: int = 144          # длина копии последних символов CP для 15 кГц
    subcarrier_spacing: float = 15e3  # Расстояние между соседними поднесущими в Гц
    
    # Resource grid 14 символов на 1200 полнесущих
    num_symbols: int = 14 # кол-во OFDM символов в одном слоте         
    num_subcarriers: int = 1200   # кол-во активных поднесущих в сетке 100 RB * 12
    
    # Пилоты
    pilot_spacing: int = 6        # Comb-type: размещение пилота с шагом 6
    
    # Модуляция
    modulation: str = "QPSK"      
    
    # Канал
    channel_type: str = "TDL-A"   # TDL типа А
    snr_db_range: tuple = (0, 20, 2) # Диапазон SNR для BER-кривой
    
    # Симуляция
    num_bits: int = 100_000       # Количество бит статистики BER
    random_seed: int = 86         