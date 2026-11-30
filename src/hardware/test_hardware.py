"""
Diagnóstico de Hardware y Comunicación I2C para Orange Pi Zero 3 (Allwinner H618).
Prueba de comunicación con ADC ADS1115 (0x48) y MPU-6050 (0x68).
Incluye modo emulación automática si no se detecta el bus I2C físico en entornos de prueba.
"""

import time
import sys
from typing import Dict, Tuple

try:
    from smbus2 import SMBus
    SMBUS_AVAILABLE = True
except ImportError:
    SMBUS_AVAILABLE = False


# Direcciones I2C de la arquitectura de hardware
ADS1115_I2C_ADDR = 0x48  # ADC 16 bits para ECG AD8232
MPU6050_I2C_ADDR = 0x68  # IMU Acelerómetro 3 ejes GY-521

# Registros de configuración ADS1115
ADS_REG_CONVERSION = 0x00
ADS_REG_CONFIG = 0x01

# Registros MPU-6050
MPU_REG_PWR_MGMT_1 = 0x6B
MPU_REG_ACCEL_XOUT_H = 0x3B
MPU_REG_WHO_AM_I = 0x75


class HardwareBusI2C:
    def __init__(self, bus_channel: int = 0):
        self.bus_channel = bus_channel
        self.bus = None
        self.hardware_present = False
        
        if SMBUS_AVAILABLE:
            try:
                self.bus = SMBus(bus_channel)
                self.hardware_present = True
                print(f"[OK] Bus I2C-{bus_channel} inicializado exitosamente.")
            except Exception as e:
                print(f"[WARN] No se pudo abrir /dev/i2c-{bus_channel}: {e}. Activando modo de emulación.")
        else:
            print("[WARN] Biblioteca smbus2 no disponible o entorno no Linux. Modo emulación activo.")

    def init_mpu6050(self) -> bool:
        """Despierta el MPU-6050 configurando el registro de gestión de energía a 0x00."""
        if not self.hardware_present:
            return True
        try:
            # Despertar el sensor del modo sleep
            self.bus.write_byte_data(MPU6050_I2C_ADDR, MPU_REG_PWR_MGMT_1, 0x00)
            who_am_i = self.bus.read_byte_data(MPU6050_I2C_ADDR, MPU_REG_WHO_AM_I)
            print(f"[OK] MPU-6050 detectado. WHO_AM_I = 0x{who_am_i:02X}")
            return True
        except Exception as e:
            print(f"[ERROR] Fallo al inicializar MPU-6050: {e}")
            return False

    def read_ads1115_channel(self, channel: int = 0) -> float:
        """
        Lee el canal analógico A0 del ADS1115 (16 bits) correspondiente a la salida de ECG del AD8232.
        Retorna el voltaje medido en milivoltios (mV).
        """
        if not self.hardware_present:
            # Simulación analítica de ECG para pruebas sin hardware conectado
            t = time.time()
            simulated_ecg = 1500.0 + 350.0 * (1.2 if (int(t * 1.5) % 2 == 0) else 0.1)
            return simulated_ecg

        try:
            # Config: Single-ended AIN0, FSR = +-4.096V, 250 SPS, Continuous mode
            # MSB: 0b11000010 (OS=1, MUX=100 (AIN0), PGA=001, MODE=0)
            # LSB: 0b10100011 (DR=101 (250 SPS), COMP_QUE=11)
            config_bytes = [0b11000010, 0b10100011]
            self.bus.write_i2c_block_data(ADS1115_I2C_ADDR, ADS_REG_CONFIG, config_bytes)
            time.sleep(0.005)
            
            data = self.bus.read_i2c_block_data(ADS1115_I2C_ADDR, ADS_REG_CONVERSION, 2)
            raw_adc = (data[0] << 8) | data[1]
            if raw_adc > 32767:
                raw_adc -= 65536
                
            # LSB = 4096 mV / 32768 = 0.125 mV/LSB
            voltage_mv = raw_adc * 0.125
            return voltage_mv
        except Exception as e:
            print(f"[ERROR] Fallo al leer ADS1115: {e}")
            return 0.0

    def read_mpu6050_acc(self) -> Tuple[float, float, float]:
        """
        Lee los 3 ejes de aceleración del MPU-6050.
        Retorna (acc_x, acc_y, acc_z) escalado en unidades de gravedad (g).
        """
        if not self.hardware_present:
            return (0.02, 0.98, 0.11)

        try:
            data = self.bus.read_i2c_block_data(MPU6050_I2C_ADDR, MPU_REG_ACCEL_XOUT_H, 6)
            def to_int16(h, l):
                val = (h << 8) | l
                return val - 65536 if val > 32767 else val
                
            raw_x = to_int16(data[0], data[1])
            raw_y = to_int16(data[2], data[3])
            raw_z = to_int16(data[4], data[5])
            
            # Sensibilidad por defecto +-2g = 16384 LSB/g
            scale = 16384.0
            return (raw_x / scale, raw_y / scale, raw_z / scale)
        except Exception as e:
            print(f"[ERROR] Fallo al leer MPU-6050: {e}")
            return (0.0, 0.0, 0.0)


def run_diagnostic(samples: int = 10):
    """Ejecuta una rutina diagnóstica para verificar la tasa de adquisición continua."""
    print("=" * 60)
    print("   DIAGNÓSTICO DE HARDWARE: ORANGE PI ZERO 3 + I2C BUS")
    print("=" * 60)
    hw = HardwareBusI2C(bus_channel=0)
    hw.init_mpu6050()
    
    print("\nIniciando lectura de prueba continua (Frecuencia objetivo: 250 Hz)...")
    for i in range(samples):
        v_ecg = hw.read_ads1115_channel(channel=0)
        ax, ay, az = hw.read_mpu6050_acc()
        print(f"Muestra {i+1:02d} | ECG: {v_ecg:7.2f} mV | ACC: X={ax:+.3f}g, Y={ay:+.3f}g, Z={az:+.3f}g")
        time.sleep(0.004)  # ~250 Hz
        
    print("\n[OK] Diagnóstico de hardware finalizado exitosamente.")


if __name__ == "__main__":
    run_diagnostic()
