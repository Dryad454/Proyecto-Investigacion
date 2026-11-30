"""
Entrenamiento y Evaluación de la Arquitectura Híbrida 1D-CNN + LSTM para ECG y ACC.
Incluye función de pérdida Binary Focal Loss para desbalance de clases clínicas.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from src.preprocessing.ingest import (
    load_synthetic_or_mitbih_record,
    create_sliding_windows,
    zscore_normalize
)
from src.filtering.filters import process_multichannel_signals


def binary_focal_loss(gamma: float = 2.0, alpha: float = 0.25):
    """
    Función de pérdida Focal Loss para clasificación binaria desbalanceada.
    FL(p_t) = -alpha * (1 - p_t)^gamma * log(p_t)
    """
    def focal_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        epsilon = K.epsilon()
        y_pred = K.clip(y_pred, epsilon, 1.0 - epsilon)
        
        # Probabilidades para clase positiva y negativa
        p_t = tf.where(K.equal(y_true, 1.0), y_pred, 1.0 - y_pred)
        alpha_t = tf.where(K.equal(y_true, 1.0), alpha, 1.0 - alpha)
        
        # Modulating factor
        modulating_factor = K.pow(1.0 - p_t, gamma)
        loss = -alpha_t * modulating_factor * K.log(p_t)
        return K.mean(loss, axis=-1)
        
    return focal_loss_fn


def build_cnn_lstm_model(input_shape=(300, 4), num_classes=1) -> tf.keras.Model:
    """
    Construye la arquitectura híbrida 1D-CNN + LSTM:
    - Convoluciones 1D para extracción morfológica de alta resolución (38 filtros en bloque central)
    - Max Pooling 1D para reducción dimensional y robustez traslacional
    - Capas LSTM para modelar dependencias temporales inter-latidos
    - Clasificador Denso con activación Sigmoid para detección de anomalías
    """
    inputs = layers.Input(shape=input_shape, name="input_biosignals")
    
    # Bloque Convolucional 1 (Extracción morfológica de ondas P-QRS-T)
    x = layers.Conv1D(filters=32, kernel_size=7, strides=1, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.2)(x)
    
    # Bloque Convolucional 2 (Extracción profunda de 38 características morfológicas)
    x = layers.Conv1D(filters=38, kernel_size=5, strides=1, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.2)(x)
    
    # Bloque Recurrente LSTM (Modelado de ritmo y variabilidad de frecuencia cardíaca)
    x = layers.Bidirectional(layers.LSTM(units=32, return_sequences=False))(x)
    x = layers.Dropout(0.3)(x)
    
    # Bloque Denso de Decisión
    x = layers.Dense(32, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    
    outputs = layers.Dense(num_classes, activation='sigmoid', name="anomaly_probability")(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="Hybrid_CNN_LSTM_Cardiac")
    return model


def train_and_evaluate(
    epochs: int = 15,
    batch_size: int = 32,
    model_save_path: str = "models/cnn_lstm_cardiac.h5"
):
    """
    Pipeline completo de entrenamiento, evaluación clínica y exportación de pesos.
    """
    print("[1/5] Generando e ingiriendo señales multimodales...")
    raw_signals, raw_labels = load_synthetic_or_mitbih_record(duration_seconds=300, fs=250)
    
    print("[2/5] Aplicando DSP (Notch 60 Hz + Butterworth Pasa-Banda)...")
    clean_signals, snr_gain = process_multichannel_signals(raw_signals, fs=250.0)
    print(f"      Ganancia SNR estimada en canal ECG: {snr_gain:.2f} dB")
    
    # Normalización Z-score
    norm_signals = zscore_normalize(clean_signals)
    
    print("[3/5] Generando ventanas deslizantes de 300 puntos (1.2 s)...")
    X, y = create_sliding_windows(norm_signals, raw_labels, window_size=300, step_size=75)
    print(f"      Tensores creados: X={X.shape}, y={y.shape}. Tasa de anomalías: {np.mean(y)*100:.2f}%")
    
    # Partición estratificada Train / Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    print("[4/5] Compilando y entrenando arquitectura 1D-CNN + LSTM...")
    model = build_cnn_lstm_model(input_shape=(300, 4), num_classes=1)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=binary_focal_loss(gamma=2.0, alpha=0.30),
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    
    model.summary()
    
    model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=1
    )
    
    print("[5/5] Evaluación clínica sobre conjunto de prueba independiente...")
    y_pred_probs = model.predict(X_test)
    y_pred = (y_pred_probs >= 0.5).astype(np.int32).flatten()
    
    f1 = f1_score(y_test, y_pred, average='binary', zero_division=0)
    prec = precision_score(y_test, y_pred, average='binary', zero_division=0)
    rec = recall_score(y_test, y_pred, average='binary', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*50)
    print("           REPORTE DE EVALUACIÓN CLÍNICA")
    print("="*50)
    print(f"Precisión (Precision) : {prec * 100:.2f}%")
    print(f"Sensibilidad (Recall) : {rec * 100:.2f}%")
    print(f"F1-Score              : {f1 * 100:.2f}%  (Meta: > 80.0%)")
    print("\nMatriz de Confusión:")
    print(cm)
    print("\nReporte Detallado:")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Anomalía/Arritmia"], zero_division=0))
    
    # Guardar modelo entrenado
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    model.save(model_save_path)
    print(f"[OK] Modelo guardado con éxito en: {model_save_path}")
    return model, f1


if __name__ == "__main__":
    train_and_evaluate(epochs=5, batch_size=32)
