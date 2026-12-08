import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# ==========================================
# UNIDAD 3: PREPARACION Y LIMPIEZA DE DATOS
# ==========================================

# Rutas de los archivos
ruta = Path(__file__).resolve().parent

carpeta_datos = ruta / "datos"
carpeta_graficas = ruta / "graficas"

carpeta_graficas.mkdir(exist_ok=True)

# 1. Cargar los datos originales
df_original = pd.read_csv(
    carpeta_datos / "usuarios_gimnasio.csv"
)

# Crear una copia para no modificar los datos originales
df = df_original.copy()

print("======================================")
print("GYM ANALYTICS - UNIDAD 3")
print("======================================")

# ==========================================
# 2. IDENTIFICACION DE VALORES FALTANTES
# ==========================================

print("\nVALORES FALTANTES ANTES DE LA LIMPIEZA")
print(df.isnull().sum())

# ==========================================
# 3. IMPUTACION POR MEDIANA
# ==========================================

mediana = df["duracion_minutos"].median()

print("\nIMPUTACION POR MEDIANA")
print("Mediana utilizada:", mediana)

df["duracion_minutos"] = (
    df["duracion_minutos"].fillna(mediana)
)

print("\nVALORES FALTANTES DESPUES DE LA IMPUTACION")
print(df.isnull().sum())

# ==========================================
# 4. WINSORIZACION O CAPPING
# ==========================================

# Utilizar los límites de los datos originales
Q1 = df_original["duracion_minutos"].quantile(0.25)
Q3 = df_original["duracion_minutos"].quantile(0.75)

IQR = Q3 - Q1

limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

print("\nWINSORIZACION")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Limite inferior:", limite_inferior)
print("Limite superior:", limite_superior)

# Identificar los valores que serán modificados
atipicos = (
    (df["duracion_minutos"] < limite_inferior) |
    (df["duracion_minutos"] > limite_superior)
)

print("Valores que serán modificados:", atipicos.sum())

# Aplicar capping
df["duracion_minutos"] = df["duracion_minutos"].clip(
    lower=limite_inferior,
    upper=limite_superior
)

# Mostrar valores antes y después
cambios = pd.DataFrame({
    "id_usuario": df.loc[atipicos, "id_usuario"],
    "duracion_original": df_original.loc[
        atipicos, "duracion_minutos"
    ],
    "duracion_corregida": df.loc[
        atipicos, "duracion_minutos"
    ]
})

print("\nREGISTROS MODIFICADOS")
print(cambios.to_string(index=False))

cambios.to_csv(
    carpeta_datos / "valores_corregidos.csv",
    index=False
)

# ==========================================
# 5. ESTANDARIZACION Z-SCORE
# ==========================================

variables = [
    "edad",
    "dias_semana",
    "duracion_minutos",
    "meses_experiencia"
]

# Crear una copia para estandarizar
df_estandarizado = df.copy()

# Crear el objeto StandardScaler
scaler = StandardScaler()

# Aplicar la estandarización
df_estandarizado[variables] = scaler.fit_transform(
    df[variables]
)

print("\nDATOS ESTANDARIZADOS")
print(df_estandarizado[variables].head(10).round(3))

print("\nMEDIA DESPUES DE ESTANDARIZAR")
print(df_estandarizado[variables].mean().round(4))

print("\nDESVIACION ESTANDAR DESPUES DE ESTANDARIZAR")
print(
    df_estandarizado[variables].std(ddof=0).round(4)
)

# ==========================================
# 6. COMPARACION ANTES Y DESPUES
# ==========================================

def obtener_estadisticas(serie):
    return pd.Series({
        "Registros_validos": serie.count(),
        "Valores_faltantes": serie.isnull().sum(),
        "Media": serie.mean(),
        "Mediana": serie.median(),
        "Desviacion_estandar": serie.std(),
        "Minimo": serie.min(),
        "Maximo": serie.max(),
        "Rango": serie.max() - serie.min()
    })

comparacion = pd.DataFrame({
    "Antes": obtener_estadisticas(
        df_original["duracion_minutos"]
    ),
    "Despues": obtener_estadisticas(
        df["duracion_minutos"]
    )
})

print("\nCOMPARACION ANTES Y DESPUES")
print(comparacion.round(2))

comparacion.round(2).to_csv(
    carpeta_datos / "comparacion_limpieza.csv"
)

# ==========================================
# 7. GRAFICA DE VALORES FALTANTES
# ==========================================

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))

plt.bar(
    ["Antes", "Después"],
    [
        df_original["duracion_minutos"].isnull().sum(),
        df["duracion_minutos"].isnull().sum()
    ],
    color=["#D96C6C", "#639B68"]
)

plt.title("Valores faltantes antes y después")
plt.ylabel("Cantidad de valores faltantes")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "comparacion_faltantes.png",
    dpi=150
)

plt.close()

# ==========================================
# 8. DIAGRAMAS DE CAJA ANTES Y DESPUES
# ==========================================

datos_comparacion = pd.DataFrame({
    "Antes": df_original["duracion_minutos"],
    "Después": df["duracion_minutos"]
})

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=datos_comparacion,
    color="#85B98A"
)

plt.title("Duración del entrenamiento antes y después")
plt.ylabel("Duración del entrenamiento (minutos)")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "boxplot_limpieza.png",
    dpi=150
)

plt.close()

# ==========================================
# 9. HISTOGRAMAS ANTES Y DESPUES
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5),
    sharex=True,
    sharey=True
)

intervalos = np.linspace(
    df_original["duracion_minutos"].min(),
    df_original["duracion_minutos"].max(),
    21
)

sns.histplot(
    df_original["duracion_minutos"],
    bins=intervalos,
    color="#D96C6C",
    ax=axes[0]
)

axes[0].set_title("Antes de la limpieza")
axes[0].set_xlabel("Minutos")
axes[0].set_ylabel("Usuarios")

sns.histplot(
    df["duracion_minutos"],
    bins=intervalos,
    color="#639B68",
    ax=axes[1]
)

axes[1].set_title("Después de la limpieza")
axes[1].set_xlabel("Minutos")
axes[1].set_ylabel("Usuarios")

plt.tight_layout()

plt.savefig(
    carpeta_graficas / "histogramas_limpieza.png",
    dpi=150
)

plt.close()

# ==========================================
# 10. GRAFICA DE ESTANDARIZACION
# ==========================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df_estandarizado[variables],
    color="#4682B4"
)

plt.axhline(0, color="black", linestyle="--")
plt.title("Variables después de la estandarización")
plt.ylabel("Valor z-score")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "variables_estandarizadas.png",
    dpi=150
)

plt.close()

# ==========================================
# 11. GUARDAR LOS RESULTADOS
# ==========================================

df.to_csv(
    carpeta_datos / "usuarios_gimnasio_limpio.csv",
    index=False
)

df_estandarizado.to_csv(
    carpeta_datos / "usuarios_estandarizados.csv",
    index=False
)

print("\n======================================")
print("LIMPIEZA FINALIZADA CORRECTAMENTE")
print("Total de usuarios:", len(df))
print("Total de valores faltantes:", df.isnull().sum().sum())
print("Archivos guardados en la carpeta datos")
print("Graficas guardadas en la carpeta graficas")
print("======================================")
