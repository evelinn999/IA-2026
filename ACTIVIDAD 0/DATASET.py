import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ==========================================
# 1. GENERACIÓN DE DATOS (DATASET SINTÉTICO)
# ==========================================
np.random.seed(42)
# Creamos un rango de tiempo para el 2026
tiempo = pd.date_range(start='2026-04-15', periods=500, freq='T')

# Señal base: Tendencia + Estacionalidad + Ruido
valores = (np.linspace(10, 50, 500) + 
           np.sin(np.linspace(0, 20, 500)) * 5 + 
           np.random.normal(0, 2, 500))

df = pd.DataFrame({'Timestamp': tiempo, 'Lectura': valores})
df.set_index('Timestamp', inplace=True)

# ==========================================
# 2. INYECCIÓN DE ANOMALÍAS (ESTRÉS DEL DATASET)
# ==========================================
# Simulamos interferencia electromagnética (Outliers)
df.iloc[120:125] = df.iloc[120:125] * 3  # Picos positivos
df.iloc[400:405] = -25                  # Caída súbita

# Simulamos pérdida de conexión (Valores Nulos)
df.iloc[250:280] = np.nan

# ==========================================
# 3. ANÁLISIS EXPLORATORIO (EDA)
# ==========================================

# Gráfica 1: Inspección Temporal
plt.figure(figsize=(12, 5))
plt.plot(df.index, df['Lectura'], label='Lectura del Sensor (con ruido/fallas)', color='#2ca02c')
plt.title("Fase 2: Inspección Visual de la Serie de Tiempo")
plt.xlabel("Tiempo")
plt.ylabel("Amplitud (Ej. Temperatura °C)")
plt.axvspan(df.index[250], df.index[280], color='red', alpha=0.2, label='Falla de Sensor (NaN)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()

# Gráfica 2: Distribución de los datos
plt.figure(figsize=(8, 5))
sns.histplot(df['Lectura'].dropna(), kde=True, color='blue', bins=40)
plt.title("Análisis de Distribución (Detección de Sesgo)")
plt.show()

# ==========================================
# 4. MÉTRICAS Y "SANITY CHECK"
# ==========================================
print("--- PERFIL ESTADÍSTICO DEL DATASET ---")
print(df.describe())

print("\n--- CONTEO DE VALORES NULOS (MISSING DATA) ---")
missing = df.isnull().sum()
print(missing)

# Verificación de Estacionariedad simple (Media por bloques)
print("\n--- PRUEBA DE ESTACIONARIEDAD (MEDIA POR SEGMENTOS) ---")
print(f"Media primera mitad: {df.iloc[:250]['Lectura'].mean():.2f}")
print(f"Media segunda mitad: {df.iloc[250:]['Lectura'].mean():.2f}")


'''
El valor máximo subió a 120 y el mínimo bajó a -20, distorsionando la desviación 
estándar ($\sigma$). Si intentas normalizar estos datos para una red neuronal sin limpiar
 esos 120, el resto de tu señal útil (que está entre 10 y 50) se "aplastará" y perderá 
 resolución, haciendo que la red sea incapaz de distinguir los cambios sutiles en la temperatura.'''