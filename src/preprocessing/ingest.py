"""
Módulo de Ingesta y Preprocesamiento de Señales Biomédicas Multimodales.
Compatible con señales ECG (PhysioNet / MIT-BIH) y Acelerometría triaxial (ACC).
"""

import numpy as np
from typing import Tuple, Optional


def load_synthetic_or_mitbih_record(
    duration_seconds: int = 60,
    fs: int = 250,
    random_seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Genera o simula un registro multicanal de señales biomédicas (ECG + ACC X/Y/Z)
    con características morfológicas análogas al MIT-BIH Arrhythmia Database a 250 Hz.
    
    Canales:
        0: ECG (mV)
        1: ACC_X (g)
        2: ACC_Y (g)
        3: ACC_Z (g)
        
    Retorna:
        signals: ndarray de tamaño (N, 4) con canales [ECG, ACC_X, ACC_Y, ACC_Z]
        labels: ndarray de tamaño (N,) con 0 (Normal) o 1 (Anomalía/Arritmia)
    """
    np.random.seed(random_seed)
    n_samples = duration_seconds * fs
    t = np.linspace(0, duration_seconds, n_samples, endpoint=False)
    
    # Simulación de ritmo cardíaco base a 75 bpm (1.25 Hz)
    heart_rate_hz = 1.25
    ecg = np.zeros(n_samples)
    labels = np.zeros(n_samples, dtype=np.int32)
    
    # Generador analítico de complejo ECG (P-Q-R-S-T)
    for beat_time in np.arange(0.2, duration_seconds, 1.0 / heart_rate_hz):
        idx = int(beat_time * fs)
        if idx + 40 < n_samples:
            # Onda P
            ecg[idx - 20:idx - 10] += 0.15 * np.sin(np.linspace(0, np.pi, 10))
            # Onda Q
            ecg[idx - 5:idx] -= 0.15 * np.sin(np.linspace(0, np.pi, 5))
            # Onda R (Pico agudo)
            ecg[idx:idx + 8] += 1.2 * np.sin(np.linspace(0, np.pi, 8))
            # Onda S
            ecg[idx + 8:idx + 15] -= 0.25 * np.sin(np.linspace(0, np.pi, 7))
            # Onda T
            ecg[idx + 20:idx + 38] += 0.3 * np.sin(np.linspace(0, np.pi, 18))
            
    # Inyectar anomalías / complejos ventriculares prematuros (PVC) esporádicos
    anomaly_indices = [int(15 * fs), int(32 * fs), int(48 * fs)]
    for idx in anomaly_indices:
        if idx + 50 < n_samples:
            # Complejo ancho y aberrante (PVC)
            ecg[idx:idx + 35] += 1.8 * np.sin(np.linspace(0, np.pi, 35))
            labels[idx - 30:idx + 70] = 1

    # Simulación de señal triaxial de acelerometría (gravedad estática + temblor)
    acc_x = 0.05 * np.sin(2 * np.pi * 0.5 * t) + np.random.normal(0, 0.02, n_samples)
    acc_y = 0.98 + 0.03 * np.cos(2 * np.pi * 0.3 * t) + np.random.normal(0, 0.02, n_samples)
    acc_z = 0.12 * np.sin(2 * np.pi * 0.8 * t) + np.random.normal(0, 0.02, n_samples)
    
    # Ruido fisiológico y electromiográfico residual en ECG
    ecg += np.random.normal(0, 0.05, n_samples)
    
    signals = np.column_stack([ecg, acc_x, acc_y, acc_z])
    return signals, labels


def zscore_normalize(signal: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """
    Normalización Z-Score estándar por canal (Media=0, Varianza=1).
    Robusta ante desfases continuos de electrodos.
    """
    mean = np.mean(signal, axis=0, keepdims=True)
    std = np.std(signal, axis=0, keepdims=True)
    return (signal - mean) / (std + epsilon)


def minmax_normalize(signal: np.ndarray, feature_range: Tuple[float, float] = (-1.0, 1.0)) -> np.ndarray:
    """
    Normalización Min-Max para escalar los canales al rango objetivo (por defecto [-1, 1]).
    """
    min_val = np.min(signal, axis=0, keepdims=True)
    max_val = np.max(signal, axis=0, keepdims=True)
    scale = (max_val - min_val)
    scale[scale == 0] = 1.0
    norm_0_1 = (signal - min_val) / scale
    return norm_0_1 * (feature_range[1] - feature_range[0]) + feature_range[0]


def create_sliding_windows(
    data: np.ndarray,
    labels: Optional[np.ndarray] = None,
    window_size: int = 300,
    step_size: int = 150
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Segmenta las secuencias continuas en ventanas deslizantes para la entrada del modelo CNN-LSTM.
    
    Parámetros:
        data: Matriz de dimensión (N_muestras, N_canales) o (N_muestras,)
        labels: Vector de etiquetas continuas (opcional)
        window_size: Longitud de ventana (300 puntos a 250 Hz = 1.2 segundos)
        step_size: Salto entre ventanas (150 puntos = 50% solapamiento)
        
    Retorna:
        X: Tensor de forma (N_ventanas, window_size, N_canales)
        y: Tensor de forma (N_ventanas,) con la etiqueta modal o binaria de la ventana
    """
    if data.ndim == 1:
        data = data[:, np.newaxis]
        
    n_samples, n_channels = data.shape
    if n_samples < window_size:
        raise ValueError(f"Longitud de datos ({n_samples}) menor que la ventana ({window_size}).")
        
    windows_x = []
    windows_y = []
    
    for start_idx in range(0, n_samples - window_size + 1, step_size):
        end_idx = start_idx + window_size
        window_segment = data[start_idx:end_idx, :]
        windows_x.append(window_segment)
        
        if labels is not None:
            # Si hay al menos un 10% de muestras anormales en la ventana, se clasifica como anormal (1)
            window_lbl = labels[start_idx:end_idx]
            label_val = 1 if np.mean(window_lbl == 1) >= 0.10 else 0
            windows_y.append(label_val)
            
    X = np.array(windows_x, dtype=np.float32)
    y = np.array(windows_y, dtype=np.int32) if labels is not None else None
    return X, y
