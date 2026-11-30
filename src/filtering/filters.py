"""
Módulo de Filtrado Digital y Estimación de SNR (Signal-to-Noise Ratio).
Implementación de filtros IIR Butterworth y Notch para bioseñales.
"""

import numpy as np
from scipy import signal
from typing import Tuple, Union


def butter_bandpass_filter(
    data: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float = 250.0,
    order: int = 4
) -> np.ndarray:
    """
    Aplica un filtro IIR Butterworth pasa-banda de orden N hacia adelante y hacia atrás (filtfilt)
    para garantizar fase cero (cero retardo de fase espectral).
    
    Parámetros:
        data: Señal temporal 1D o 2D (muestras x canales)
        lowcut: Frecuencia de corte inferior en Hz
        highcut: Frecuencia de corte superior en Hz
        fs: Frecuencia de muestreo en Hz (250 Hz)
        order: Orden del filtro Butterworth (4)
        
    Retorna:
        Señal filtrada con la misma dimensión que la entrada.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    
    if low <= 0 or high >= 1.0 or low >= high:
        raise ValueError(f"Frecuencias de corte inválidas para Nyquist={nyq}: [{lowcut}, {highcut}]")
        
    b, a = signal.butter(order, [low, high], btype='bandpass')
    axis = 0 if data.ndim > 1 else -1
    filtered_data = signal.filtfilt(b, a, data, axis=axis)
    return np.asarray(filtered_data, dtype=np.float32)


def notch_filter(
    data: np.ndarray,
    notch_freq: float = 60.0,
    fs: float = 250.0,
    quality_factor: float = 30.0
) -> np.ndarray:
    """
    Filtro Notch IIR para suprimir la interferencia de la línea eléctrica (60 Hz en Perú).
    
    Parámetros:
        data: Señal temporal 1D o 2D
        notch_freq: Frecuencia a eliminar (60.0 Hz)
        fs: Frecuencia de muestreo (250 Hz)
        quality_factor: Factor de calidad Q (típicamente 30.0)
    """
    b, a = signal.iirnotch(notch_freq, quality_factor, fs)
    axis = 0 if data.ndim > 1 else -1
    filtered = signal.filtfilt(b, a, data, axis=axis)
    return np.asarray(filtered, dtype=np.float32)


def calculate_snr_db(signal_clean: np.ndarray, signal_noisy: np.ndarray) -> float:
    """
    Calcula la Relación Señal-Ruido (SNR) en decibelios (dB).
    Formula: SNR_dB = 10 * log10(P_señal / P_ruido)
    
    Donde:
        P_señal = Potencia de la señal limpia o estimada = mean(signal_clean^2)
        P_ruido = Potencia del ruido residual = mean((signal_noisy - signal_clean)^2)
    """
    p_signal = np.mean(np.square(signal_clean))
    noise = signal_noisy - signal_clean
    p_noise = np.mean(np.square(noise))
    
    if p_noise < 1e-12:
        return 100.0  # SNR teóricamente libre de ruido
    if p_signal < 1e-12:
        return -100.0
        
    snr_db = 10.0 * np.log10(p_signal / p_noise)
    return float(snr_db)


def process_multichannel_signals(
    raw_signals: np.ndarray,
    fs: float = 250.0
) -> Tuple[np.ndarray, float]:
    """
    Aplica el pipeline DSP integrado:
    - Canal 0 (ECG): Notch 60 Hz + Butterworth Pasa-Banda 0.5 - 50.0 Hz
    - Canales 1, 2, 3 (ACC X/Y/Z): Butterworth Pasa-Banda 0.1 - 20.0 Hz
    
    Calcula además la ganancia de SNR lograda en el canal ECG.
    """
    processed = np.zeros_like(raw_signals, dtype=np.float32)
    raw_ecg = raw_signals[:, 0]
    
    # 1. Procesar ECG
    ecg_notch = notch_filter(raw_ecg, notch_freq=60.0, fs=fs, quality_factor=30.0)
    ecg_filtered = butter_bandpass_filter(ecg_notch, lowcut=0.5, highcut=50.0, fs=fs, order=4)
    processed[:, 0] = ecg_filtered
    
    # 2. Procesar Canales de Acelerometría (ACC X, Y, Z)
    for c in range(1, raw_signals.shape[1]):
        acc_channel = raw_signals[:, c]
        processed[:, c] = butter_bandpass_filter(acc_channel, lowcut=0.1, highcut=20.0, fs=fs, order=4)
        
    # 3. Calcular Ganancia de SNR sobre el canal de ECG
    # Estimación de ganancia: SNR después del filtrado vs señal bruta con ruido
    snr_gain = calculate_snr_db(signal_clean=ecg_filtered, signal_noisy=raw_ecg)
    return processed, snr_gain
