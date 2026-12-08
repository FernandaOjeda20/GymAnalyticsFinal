import pandas as pd
import numpy as np
from pathlib import Path

# Semilla para obtener los mismos datos en cada ejecución
np.random.seed(42)

# Cantidad de usuarios
n = 150

# Generación de variables numéricas
edad = np.random.randint(18, 61, n)
meses_experiencia = np.random.randint(1, 37, n)

# Nivel de experiencia según los meses en el gimnasio
nivel = np.where(
    meses_experiencia <= 6, "Principiante",
    np.where(meses_experiencia <= 18, "Intermedio", "Avanzado")
)

# Días de entrenamiento por semana
dias_semana = np.clip(
    np.round(2 + meses_experiencia * 0.10
             + np.random.normal(0, 1, n)),
    1, 7
).astype(int)

# Duración promedio del entrenamiento
duracion_minutos = np.clip(
    np.round(35 + meses_experiencia * 1.3
             + np.random.normal(0, 12, n)),
    20, 120
).astype(float)

# Tipo de entrenamiento
tipo_entrenamiento = np.random.choice(
    ["Pesas", "Cardio", "Mixto"],
    size=n,
    p=[0.50, 0.25, 0.25]
)

# Horario de asistencia
horario = np.random.choice(
    ["Matutino", "Vespertino", "Nocturno"],
    size=n,
    p=[0.35, 0.40, 0.25]
)

# Satisfacción del usuario
satisfaccion = np.random.randint(5, 11, n)

# Creación del DataFrame
df = pd.DataFrame({
    "id_usuario": [f"GYM{i:03d}" for i in range(1, n + 1)],
    "edad": edad,
    "dias_semana": dias_semana,
    "duracion_minutos": duracion_minutos,
    "tipo_entrenamiento": tipo_entrenamiento,
    "nivel": nivel,
    "horario": horario,
    "meses_experiencia": meses_experiencia,
    "satisfaccion": satisfaccion
})

# Introducción de valores faltantes intencionales
df.loc[[5, 18, 34, 62, 89, 120], "duracion_minutos"] = np.nan

# Introducción de valores atípicos intencionales
df.loc[10, "duracion_minutos"] = 250
df.loc[45, "duracion_minutos"] = 300
df.loc[100, "duracion_minutos"] = 280

# Crear la carpeta de datos si no existe
carpeta = Path(__file__).resolve().parent / "datos"
carpeta.mkdir(exist_ok=True)

# Guardar los datos en un archivo CSV
df.to_csv(carpeta / "usuarios_gimnasio.csv", index=False)

# Mostrar resultados
print("DATASET GENERADO CORRECTAMENTE")
print("--------------------------------")
print("Total de usuarios:", len(df))
print("Total de columnas:", len(df.columns))

print("\nPrimeros 10 registros:")
print(df.head(10).to_string(index=False))

print("\nValores faltantes por columna:")
print(df.isnull().sum())

print("\nArchivo guardado en:")
print(carpeta / "usuarios_gimnasio.csv")
