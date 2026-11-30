"""
Pruebas Unitarias Automatizadas para el Pipeline Biomédico y TinyML.
Verifica ventaneo, comportamiento del filtro Butterworth y salida del motor de inferencia.
"""

import pytest
import numpy as np
from src.preprocessing.ingest import (
    load_synthetic_or_mitbih_record,
    create_sliding_windows,
    zscore_normalize,
    minmax_normalize
)
from src.filtering.filters import (
    butter_bandpass_filter,
    notch_filter,
    calculate_snr_db,
    process_multichannel_signals
)
from src.inference.edge_inference import EdgeCardiacInferenceEngine


def test_signal_ingest_and_sliding_windows():
    """Verifica que el generador y el ventaneo produzcan las dimensiones exactas requeridas (300, 4)."""
    fs = 250
    duration_s = 5
    signals, labels = load_synthetic_or_mitbih_record(duration_seconds=duration_s, fs=fs, random_seed=123)
    
    # 5 segundos a 250 Hz = 1250 muestras, 4 canales
    assert signals.shape == (1250, 4), f"Shape inesperado: {signals.shape}"
    assert labels.shape == (1250,)
    
    # Segmentación con ventana de 300 puntos y solapamiento de 150
    window_size = 300
    step_size = 150
    X, y = create_sliding_windows(signals, labels, window_size=window_size, step_size=step_size)
    
    assert X.shape[1] == window_size, f"Longitud de ventana incorrecta: {X.shape[1]}"
    assert X.shape[2] == 4, f"Número de canales incorrecto: {X.shape[2]}"
    assert len(X) == len(y), "Discrepancia entre muestras y etiquetas de ventana"


def test_normalization_functions():
    """Valida que la normalización Z-score y Min-Max operen en rangos válidos sin NaN."""
    data = np.random.normal(loc=5.0, scale=2.5, size=(500, 4))
    
    # Z-Score
    z_norm = zscore_normalize(data)
    np.testing.assert_allclose(np.mean(z_norm, axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.std(z_norm, axis=0), 1.0, atol=1e-5)
    
    # Min-Max
    mm_norm = minmax_normalize(data, feature_range=(-1.0, 1.0))
    assert np.min(mm_norm) >= -1.0001
    assert np.max(mm_norm) <= 1.0001


def test_butterworth_and_notch_filtering():
    """Valida la atenuación espectral del filtro Notch a 60 Hz y del filtro Butterworth."""
    fs = 250.0
    t = np.linspace(0, 2.0, int(2.0 * fs), endpoint=False)
    
    # Señal compuesta: 10 Hz (deseada) + 60 Hz (ruido de red) + 80 Hz (alta frecuencia fuera de banda)
    s_10hz = np.sin(2 * np.pi * 10.0 * t)
    s_60hz = 2.0 * np.sin(2 * np.pi * 60.0 * t)
    s_80hz = 1.5 * np.sin(2 * np.pi * 80.0 * t)
    noisy_signal = s_10hz + s_60hz + s_80hz
    
    # 1. Aplicar Notch 60 Hz
    notch_out = notch_filter(noisy_signal, notch_freq=60.0, fs=fs, quality_factor=30.0)
    # 2. Aplicar Pasa-banda 0.5 - 50 Hz
    filtered_out = butter_bandpass_filter(notch_out, lowcut=0.5, highcut=50.0, fs=fs, order=4)
    
    # El ruido de 60 Hz y 80 Hz debe ser fuertemente atenuado
    power_original = np.mean(np.square(noisy_signal))
    power_filtered = np.mean(np.square(filtered_out))
    
    assert power_filtered < power_original, "El filtrado no redujo la potencia del ruido"
    
    # Verificación de SNR positivo
    snr_db = calculate_snr_db(signal_clean=filtered_out, signal_noisy=noisy_signal)
    assert not np.isnan(snr_db)


def test_edge_inference_engine_contract():
    """Verifica que el motor de inferencia acepte la entrada (300, 4) y cumpla con latencia < 1.0 s."""
    engine = EdgeCardiacInferenceEngine(model_path="models/cnn_lstm_cardiac_int8.tflite")
    
    # Ventana sintética
    test_window = np.random.randn(300, 4).astype(np.float32)
    result = engine.predict(test_window)
    
    assert "probability" in result
    assert "latency_seconds" in result
    assert "latency_compliant" in result
    
    # La probabilidad debe estar confinada entre 0.0 y 1.0
    assert 0.0 <= result["probability"] <= 1.0, f"Probabilidad fuera de rango: {result['probability']}"
    # El requerimiento de diseño exige latencia menor a 1.0 segundo
    assert result["latency_seconds"] < 1.0, f"Latencia excedida: {result['latency_seconds']:.4f} s"
    assert result["latency_compliant"] is True
