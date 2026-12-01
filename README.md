# Modelo Híbrido CNN-LSTM con Filtrado de Movimiento para Detección de Anomalías Cardíacas en Edge Computing ((TinyML))

Repositorio oficial del proyecto de investigación aplicada en Inteligencia Artificial Biomédica, Procesamiento Digital de Señales (DSP) y TinyML:
> **"Modelo híbrido CNN-LSTM con filtrado de movimiento para la detección temprana de anomalías en signos vitales en pacientes con riesgo cardíaco en el Centro de Salud Atusparia, Chiclayo"**

---

## 1. Resumen Ejecutivo y Arquitectura

El presente desarrollo aborda la monitorización ambulatoria continua de pacientes con riesgo cardiovascular en centros de salud de atención primaria. Los artefactos por movimiento (Motion Artifacts - MA) inducidos por la actividad física del paciente constituyen la causa principal de falsas alarmas en electrocardiógrafos de un solo canal (AD8232).

Para mitigar esta limitación, el sistema implementa un esquema sinérgico:
1. **Adquisición multimodal:** Señal de ECG acoplada con acelerometría triaxial ($ACC_X, ACC_Y, ACC_Z$) mediante ADS1115 (16 bits) y MPU-6050 vía I2C.
2. **DSP de 2 fases:** Filtro Notch 60 Hz y bancos de filtros Butterworth orden 4 acoplados a umbralización adaptativa por artefactos de movimiento.
3. **Red Híbrida 1D-CNN + LSTM:** Extracción espacial-morfológica de complejos QRS y dependencias temporales inter-latido.
4. **Cuantización TinyML INT8:** Despliegue en la SBC Orange Pi Zero 3 (Allwinner H618, 2 GB RAM) con latencia menor a 1 segundo.

```
+---------------------------------------------------------------------------------+
|                                 HARDWARE LAYER                                  |
|  [AD8232 ECG Sensor]       [MPU-6050 3-Axis ACC]                                |
|          |                           |                                          |
|          v                           |                                          |
|  [ADS1115 ADC (16-bit)] (I2C: 0x48)  | (I2C: 0x68)                              |
|          \                          /                                           |
|           v                        v                                            |
|       [Orange Pi Zero 3 (Allwinner H618, Linux Armbian / Debian)]               |
+---------------------------------------------------------------------------------+
                                       |
                                       v
+---------------------------------------------------------------------------------+
|                           DIGITAL SIGNAL PROCESSING (DSP)                       |
|  - Filtro Notch IIR (60 Hz, Q=30) -> Supresión de Red Eléctrica                 |
|  - Filtro Butterworth Pasa-Banda (ECG: 0.5-50 Hz / ACC: 0.1-20 Hz, Orden 4)    |
|  - Normalización Robusta Multivariable (Z-score / Min-Max)                      |
|  - Ventaneo Deslizante: Ventanas de 300 muestras @ 250 Hz (1.2 s)               |
+---------------------------------------------------------------------------------+
                                       |
                                       v
+---------------------------------------------------------------------------------+
|                        INFERENCIA EDGE (TFLITE INT8)                            |
|  - 1D-CNN (Filtros convolucionales para morfología del complejo QRS)            |
|  - LSTM Recurrente (Análisis rítmico y variabilidad temporal R-R)               |
|  - Dense + Softmax / Sigmoid -> Clasificación de Anomalía / Arritmia            |
+---------------------------------------------------------------------------------+
```

---

## 2. Matriz de Métricas de Ingeniería y Desempeño Clínico

| Parámetro / Métrica | Valor Meta | Método de Validación |
| :--- | :--- | :--- |
| **F1-Score Ponderado** | **> 80.0%** | Validación cruzada estratificada sobre PhysioNet MIT-BIH |
| **Ganancia SNR ($\Delta SNR$)** | **$\ge$ +15.0 dB** | $SNR = 10 \cdot \log_{10}(P_{signal} / P_{noise})$ antes y después de DSP |
| **Latencia de Inferencia ($T_{latencia}$)** | **< 1.0 s** | Tiempo de ejecución por ventana de 300 muestras en Orange Pi Zero 3 |
| **Huella de Memoria Flash (ROM)** | **< 2.5 MB** | Tamaño final del modelo cuantizado `.tflite` (INT8) |
| **Consumo RAM en Edge** | **< 120 MB** | Monitor de procesos Linux durante inferencia continua |

---

## 3. Estructura del Repositorio

```text
├── requirements.txt
├── README.md
├── src/
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── ingest.py
│   ├── filtering/
│   │   ├── __init__.py
│   │   └── filters.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── train_cnn_lstm.py
│   ├── quantization/
│   │   ├── __init__.py
│   │   └── quantize_tflite.py
│   ├── hardware/
│   │   ├── __init__.py
│   │   └── test_hardware.py
│   └── inference/
│       ├── __init__.py
│       └── edge_inference.py
└── tests/
    ├── __init__.py
    └── test_pipeline.py
```

---

## 4. Guía de Instalación y Ejecución

### 4.1 Entorno Virtual y Dependencias
```bash
# Clonar repositorio
git clone <URL_REPOSITORIO>
cd Proyecto-Investigacion

# Crear entorno virtual
python3 -m venv venv
source venv/bin/activate  # En Linux / Orange Pi
# .\venv\Scripts\activate # En Windows

# Instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt
```

### 4.2 Ejecución de Pruebas Unitarias
```bash
pytest tests/ -v
```

### 4.3 Entrenamiento y Cuantización
```bash
# 1. Entrenar modelo base 1D-CNN + LSTM
python src/models/train_cnn_lstm.py

# 2. Cuantizar a TensorFlow Lite INT8
python src/quantization/quantize_tflite.py
```

### 4.4 Diagnóstico Hardware e Inferencia Edge (Orange Pi Zero 3)
```bash
# Verificar lectura de sensores en bus I2C (ADS1115: 0x48, MPU-6050: 0x68)
python src/hardware/test_hardware.py

# Ejecutar motor de inferencia en tiempo real
python src/inference/edge_inference.py
```

---

## 5. Licencia y Créditos
Investigación desarrollada para el Centro de Salud Atusparia, Chiclayo, Perú.
Uso académico y científico bajo licencia MIT.
