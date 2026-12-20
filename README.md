# OFDM Transceiver Model

Симуляция физического уровня OFDM-трансивера: сквозная обработка сигнала от бит до расчёта BER в каналах AWGN и многолучевом канале TDL-A.

## Как работает

Тракт разделён на независимые модули:

1. **TX**: биты → модуляция QPSK/16QAM (Gray) → раскладка данных и comb-пилотов на Resource Grid (`14 × 1200`) → IFFT (`2048`) + Cyclic Prefix (`144`).
2. **Канал**: добавление белого шума (AWGN) либо многолучевого затухания (упрощённый 3GPP TDL-A) с заданным SNR.
3. **RX**: удаление CP → FFT → извлечение пилотов → LS-оценка канала и интерполяция на все поднесущие → эквалайзер ZF или MMSE → демодуляция → расчёт BER.

Основные параметры (LTE-подобная конфигурация, 20 МГц): `FFT = 2048`, активных поднесущих `1200`, `SCS = 15 кГц`, `CP = 144`, шаг пилотов `6`, `seed = 86`.

## Вывод графиков

Запуск `python main.py` сохраняет графики в папку `results/`:

### BER vs SNR
![BER vs SNR](results/ber_curves.png?v=2)

### Созвездие до эквалайзера
![Constellation before equalizer](results/constellation_before_eq.png?v=2)
![Constellation after equalizer](results/constellation_after_eq.png?v=2)

### Созвездие после эквалайзера
![Constellation after equalizer](results/constellation_after_eq.png?v=2)
