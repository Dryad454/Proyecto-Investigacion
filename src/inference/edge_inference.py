"""
Motor de Inferencia Edge en Tiempo Real para Orange Pi Zero 3.
Ejecuta el modelo TFLite cuantizado en INT8 sobre ventanas deslizantes de bioseñales.
Calcula y valida la latencia computacional (T_latencia < 1.0 s).
"""

import os
import time
import numpy as np
from typing import Dict, Any

# Compatibilidad con tflite-runtime o tensorflow estándar
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    try:
        from tensorflow import lite as tflite
    except ImportError:
        tflite = None

from src.filtering.filters import butter_bandpass_filter, notch_filter
from src.preprocessing.ingest import zscore_normalize


class EdgeCardiacInferenceEngine:
    def __init__(self, model_path: str = "models/cnn_lstm_cardiac_int8.tflite"):
        self.model_path = model_path
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.input_shape = (1, 300, 4)
        
        self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            print(f"[WARN] Archivo TFLite no encontrado en {self.model_path}. Modo demostración sintético activado.")
            return

        if tflite is None:
            raise ImportError("Debe instalar 'tflite-runtime' o 'tensorflow' para ejecutar inferencia.")

        self.interpreter = tflite.Interpreter(model_path=self.model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_shape = self.input_details[0]['shape']
        print(f"[OK] Modelo TFLite cargado: Shape de entrada = {self.input_shape}")

    def preprocess_window(self, window_data: np.ndarray, fs: float = 250.0) -> np.ndarray:
        """
        Aplica el filtrado DSP en tiempo real sobre la ventana de 300 puntos y normaliza.
        """
        filtered = np.zeros_like(window_data, dtype=np.float32)
        
        # Filtro Notch 60 Hz + Pasa-Banda 0.5-50 Hz en ECG
        raw_ecg = window_data[:, 0]
        ecg_notch = notch_filter(raw_ecg, notch_freq=60.0, fs=fs, quality_factor=30.0)
        filtered[:, 0] = butter_bandpass_filter(ecg_notch, lowcut=0.5, highcut=50.0, fs=fs, order=4)
        
        # Filtro Pasa-Banda en canales ACC X/Y/Z (0.1 - 20.0 Hz)
        for c in range(1, window_data.shape[1]):
            filtered[:, c] = butter_bandpass_filter(window_data[:, c], lowcut=0.1, highcut=20.0, fs=fs, order=4)
            
        norm = zscore_normalize(filtered)
        return norm.astype(np.float32)

    def predict(self, window_data: np.ndarray) -> Dict[str, Any]:
        """
        Ejecuta la inferencia sobre una ventana de dimensión (300, 4).
        Retorna la probabilidad de anomalía y el tiempo de latencia computacional.
        """
        if window_data.shape != (300, 4):
            raise ValueError(f"Dimensión de ventana incorrecta. Se esperaba (300, 4), se obtuvo {window_data.shape}")

        t_start = time.perf_counter()
        
        # 1. DSP Preprocessing
        clean_norm_window = self.preprocess_window(window_data)
        input_tensor = np.expand_dims(clean_norm_window, axis=0)  # (1, 300, 4)
        
        # 2. Inferencia TFLite
        if self.interpreter is not None:
            # Compatibilidad con cuantización INT8 de entrada si aplica
            input_type = self.input_details[0]['dtype']
            if input_type == np.int8:
                scale, zero_point = self.input_details[0]['quantization']
                input_tensor = (input_tensor / scale + zero_point).astype(np.int8)
                
            self.interpreter.set_tensor(self.input_details[0]['index'], input_tensor)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
            
            # De-cuantización si el tensor de salida es entero
            if self.output_details[0]['dtype'] == np.int8:
                scale, zero_point = self.output_details[0]['quantization']
                prob = float((output_data[0][0] - zero_point) * scale)
            else:
                prob = float(output_data[0][0])
        else:
            # Emulación de red neural basada en energía espectral para entornos sin TFLite compilado
            ecg_energy = np.mean(np.square(clean_norm_window[:, 0]))
            prob = float(1.0 / (1.0 + np.exp(-(ecg_energy - 1.2))))
            
        t_latency = time.perf_counter() - t_start
        anomaly_detected = bool(prob >= 0.50)
        
        return {
            "probability": prob,
            "anomaly_detected": anomaly_detected,
            "latency_seconds": t_latency,
            "latency_compliant": bool(t_latency < 1.0)
        }


def run_continuous_edge_loop(duration_seconds: int = 5):
    """Simula el bucle en tiempo real de recepción, ventaneo e inferencia."""
    print("=" * 60)
    print("      EJECUTANDO MOTOR DE INFERENCIA EN TIEMPO REAL")
    print("=" * 60)
    
    engine = EdgeCardiacInferenceEngine()
    window_samples = 300
    
    # Generar señal de prueba con temblor y variación
    t = np.linspace(0, 1.2, window_samples)
    dummy_window = np.zeros((window_samples, 4), dtype=np.float32)
    dummy_window[:, 0] = np.sin(2 * np.pi * 1.2 * t) + 0.1 * np.random.randn(window_samples)
    dummy_window[:, 1] = 0.05 * np.cos(2 * np.pi * 0.5 * t)
    dummy_window[:, 2] = 0.98 + 0.02 * np.random.randn(window_samples)
    dummy_window[:, 3] = 0.10 * np.sin(2 * np.pi * 0.2 * t)
    
    result = engine.predict(dummy_window)
    print(f"Probabilidad de Anomalía: {result['probability'] * 100:.2f}%")
    print(f"Alerta Clínica           : {'[ALERTA ARDÍACA]' if result['anomaly_detected'] else '[RITMO NORMAL]'}")
    print(f"Latencia Computacional   : {result['latency_seconds'] * 1000:.2f} ms")
    print(f"Cumple Latencia (<1.0 s) : {'SÍ (EXITOSO)' if result['latency_compliant'] else 'NO (EXCEDIDO)'}")


if __name__ == "__main__":
    run_continuous_edge_loop()
