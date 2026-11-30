"""
Módulo de Cuantización TinyML (Post-Training Quantization - INT8).
Convierte modelos TensorFlow/Keras a TFLite optimizado para microcontroladores y SBCs como la Orange Pi Zero 3.
"""

import os
import numpy as np
import tensorflow as tf
from src.preprocessing.ingest import load_synthetic_or_mitbih_record, create_sliding_windows, zscore_normalize
from src.filtering.filters import process_multichannel_signals


def representative_dataset_gen(num_samples: int = 150):
    """
    Generador de conjunto representativo requerido para la calibración de rangos dinámicos en INT8.
    """
    raw_signals, _ = load_synthetic_or_mitbih_record(duration_seconds=120, fs=250)
    clean_signals, _ = process_multichannel_signals(raw_signals, fs=250.0)
    norm_signals = zscore_normalize(clean_signals)
    X, _ = create_sliding_windows(norm_signals, window_size=300, step_size=100)
    
    # Proveer muestras en formato float32 calibrado
    for i in range(min(num_samples, len(X))):
        sample = np.expand_dims(X[i], axis=0).astype(np.float32)
        yield [sample]


def convert_and_quantize_int8(
    keras_model_path: str = "models/cnn_lstm_cardiac.h5",
    output_tflite_path: str = "models/cnn_lstm_cardiac_int8.tflite"
) -> str:
    """
    Convierte el modelo a TFLite aplicando optimizaciones completas de cuantización INT8.
    """
    print(f"[1/3] Cargando modelo base desde: {keras_model_path}")
    if not os.path.exists(keras_model_path):
        raise FileNotFoundError(f"No se encontró el modelo en {keras_model_path}. Entrena primero con train_cnn_lstm.py")
        
    model = tf.keras.models.load_model(keras_model_path, compile=False)
    
    print("[2/3] Configurando conversor TFLite para cuantización de pesos y activaciones...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset_gen
    
    # Permitir fallback de operaciones complejas si la arquitectura contiene LSTM bidireccional
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.TFLITE_BUILTINS_INT8
    ]
    
    # Cuantizar grafo completo
    tflite_quant_model = converter.convert()
    
    os.makedirs(os.path.dirname(output_tflite_path), exist_ok=True)
    with open(output_tflite_path, "wb") as f:
        f.write(tflite_quant_model)
        
    original_size = os.path.getsize(keras_model_path) / 1024.0
    quant_size = os.path.getsize(output_tflite_path) / 1024.0
    reduction = ((original_size - quant_size) / original_size) * 100.0
    
    print(f"[3/3] Modelo cuantizado exitosamente en: {output_tflite_path}")
    print(f"      Tamaño Original (H5)  : {original_size:.2f} KB")
    print(f"      Tamaño Cuantizado (INT8): {quant_size:.2f} KB")
    print(f"      Compresión alcanzada    : {reduction:.2f}% de reducción de memoria ROM")
    return output_tflite_path


if __name__ == "__main__":
    convert_and_quantize_int8()
