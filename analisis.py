import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# UNIDAD 2: ESTADISTICA DESCRIPTIVA
# ==========================================

# Rutas de los archivos
ruta = Path(__file__).resolve().parent
carpeta_graficas = ruta / "graficas"
carpeta_graficas.mkdir(exist_ok=True)

# 1. Cargar el conjunto de datos
df = pd.read_csv(ruta / "datos" / "usuarios_gimnasio.csv")

print("======================================")
print("GYM ANALYTICS - UNIDAD 2")
print("======================================")

print("\nTotal de usuarios:", len(df))

# 2. Seleccionar variables numéricas
variables = [
    "edad",
    "dias_semana",
    "duracion_minutos",
    "meses_experiencia",
    "satisfaccion"
]

# 3. Estadística descriptiva
estadisticas = pd.DataFrame({
    "Media": df[variables].mean(),
    "Mediana": df[variables].median(),
    "Desviacion_estandar": df[variables].std(),
    "Minimo": df[variables].min(),
    "Maximo": df[variables].max(),
    "Rango": df[variables].max() - df[variables].min()
})

print("\nESTADISTICA DESCRIPTIVA")
print(estadisticas.round(2))

# Guardar estadísticas
estadisticas.round(2).to_csv(
    ruta / "datos" / "estadisticas_descriptivas.csv"
)

# Estilo de las gráficas
sns.set_theme(style="whitegrid")

# 4. Histograma de duración del entrenamiento
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="duracion_minutos",
    bins=20,
    kde=True,
    color="#639B68"
)

plt.title("Distribución de la duración del entrenamiento")
plt.xlabel("Duración del entrenamiento (minutos)")
plt.ylabel("Cantidad de usuarios")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "histograma_duracion.png",
    dpi=150
)

plt.close()

# 5. Histograma de días de entrenamiento
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="dias_semana",
    discrete=True,
    color="#4682B4"
)

plt.title("Frecuencia de entrenamiento semanal")
plt.xlabel("Días de entrenamiento por semana")
plt.ylabel("Cantidad de usuarios")
plt.xticks(range(1, 8))
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "histograma_asistencia.png",
    dpi=150
)

plt.close()

# 6. Diagrama de caja
plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="duracion_minutos",
    color="#85B98A"
)

plt.title("Diagrama de caja de la duración del entrenamiento")
plt.xlabel("Duración del entrenamiento (minutos)")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "boxplot_duracion.png",
    dpi=150
)

plt.close()

# ==========================================
# 7. DETECCION DE ANOMALIAS MEDIANTE IQR
# ==========================================

Q1 = df["duracion_minutos"].quantile(0.25)
Q3 = df["duracion_minutos"].quantile(0.75)

IQR = Q3 - Q1

limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

print("\nDETECCION DE VALORES ATIPICOS")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Limite inferior:", limite_inferior)
print("Limite superior:", limite_superior)

# Identificar registros fuera de los límites
anomalias = df[
    (df["duracion_minutos"] < limite_inferior) |
    (df["duracion_minutos"] > limite_superior)
]

print("\nCantidad de valores atipicos:", len(anomalias))

print("\nUSUARIOS CON VALORES ATIPICOS")
print(
    anomalias[
        ["id_usuario", "nivel", "duracion_minutos"]
    ].to_string(index=False)
)

# Guardar anomalías detectadas
anomalias.to_csv(
    ruta / "datos" / "anomalias.csv",
    index=False
)

# ==========================================
# 8. COMPARACION ENTRE NIVELES DE EXPERIENCIA
# ==========================================

orden = ["Principiante", "Intermedio", "Avanzado"]

comparacion = df.groupby("nivel").agg(
    usuarios=("id_usuario", "count"),
    dias_promedio=("dias_semana", "mean"),
    duracion_promedio=("duracion_minutos", "mean"),
    duracion_mediana=("duracion_minutos", "median"),
    desviacion=("duracion_minutos", "std")
).reindex(orden)

print("\nCOMPARACION POR NIVEL DE EXPERIENCIA")
print(comparacion.round(2))

comparacion.round(2).to_csv(
    ruta / "datos" / "comparacion_niveles.csv"
)

# 9. Diagrama de caja por nivel
plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="nivel",
    y="duracion_minutos",
    order=orden,
    color="#85B98A"
)

plt.title("Duración del entrenamiento por nivel")
plt.xlabel("Nivel de experiencia")
plt.ylabel("Duración del entrenamiento (minutos)")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "boxplot_niveles.png",
    dpi=150
)

plt.close()

# 10. Comparación de asistencia semanal
plt.figure(figsize=(10, 6))

sns.barplot(
    data=df,
    x="nivel",
    y="dias_semana",
    order=orden,
    color="#4682B4",
    errorbar=None
)

plt.title("Asistencia semanal promedio por nivel")
plt.xlabel("Nivel de experiencia")
plt.ylabel("Promedio de días por semana")
plt.ylim(0, 7)
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "asistencia_por_nivel.png",
    dpi=150
)

plt.close()

print("\n======================================")
print("ANALISIS FINALIZADO CORRECTAMENTE")
print("Graficas guardadas en la carpeta graficas")
print("Resultados guardados en la carpeta datos")
print("======================================")
