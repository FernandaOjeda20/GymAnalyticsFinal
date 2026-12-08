import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from pathlib import Path

# ==========================================
# UNIDAD 5: AGRUPAMIENTO K-MEANS
# ==========================================

# Rutas de los archivos
ruta = Path(__file__).resolve().parent
carpeta_datos = ruta / "datos"
carpeta_graficas = ruta / "graficas"

carpeta_graficas.mkdir(exist_ok=True)

# ==========================================
# PASO 1. CARGAR LOS DATOS
# ==========================================

df = pd.read_csv(
    carpeta_datos / "usuarios_gimnasio_limpio.csv"
)

df_estandarizado = pd.read_csv(
    carpeta_datos / "usuarios_estandarizados.csv"
)

print("======================================")
print("GYM ANALYTICS - UNIDAD 5")
print("======================================")

print("\nTotal de usuarios:", len(df))

# Alinear los datos mediante el identificador
df_estandarizado = (
    df_estandarizado
    .set_index("id_usuario")
    .loc[df["id_usuario"]]
    .reset_index()
)

# ==========================================
# PASO 2. SELECCIONAR LAS VARIABLES
# ==========================================

variables = [
    "dias_semana",
    "duracion_minutos",
    "meses_experiencia"
]

X = df_estandarizado[variables]

print("\nVARIABLES SELECCIONADAS")
print(X.head(10).round(3))

# ==========================================
# PASO 3. DETERMINAR EL NUMERO OPTIMO DE K
# ==========================================

resultados = []
modelos = {}

# Evaluar desde 2 hasta 8 grupos
for k in range(2, 9):

    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=20
    )

    etiquetas = modelo.fit_predict(X)

    silueta = silhouette_score(X, etiquetas)

    resultados.append({
        "K": k,
        "Silueta": silueta,
        "Inercia": modelo.inertia_
    })

    modelos[k] = modelo

# Crear tabla de resultados
evaluacion = pd.DataFrame(resultados)

print("\nEVALUACION DEL NUMERO DE GRUPOS")
print(evaluacion.round(4).to_string(index=False))

# Seleccionar el mayor coeficiente de silueta
mejor_k = int(
    evaluacion.loc[
        evaluacion["Silueta"].idxmax(),
        "K"
    ]
)

mejor_silueta = evaluacion["Silueta"].max()

print("\nNumero optimo de grupos:", mejor_k)
print("Mejor coeficiente de silueta:", mejor_silueta)

evaluacion.to_csv(
    carpeta_datos / "evaluacion_kmeans.csv",
    index=False
)

# ==========================================
# PASO 4. APLICAR EL MODELO K-MEANS
# ==========================================

modelo_final = modelos[mejor_k]

df["cluster"] = modelo_final.labels_

# Ordenar los grupos según su asistencia promedio
orden = (
    df.groupby("cluster")["dias_semana"]
    .mean()
    .sort_values()
    .index
)

# Numerar los grupos a partir de 1
mapa = {
    grupo: numero
    for numero, grupo in enumerate(orden, start=1)
}

df["cluster"] = df["cluster"].map(mapa)

print("\nUSUARIOS POR GRUPO")
print(df["cluster"].value_counts().sort_index())

# ==========================================
# PASO 5. INTERPRETAR LOS GRUPOS
# ==========================================

perfil = df.groupby("cluster").agg(
    usuarios=("id_usuario", "count"),
    edad_promedio=("edad", "mean"),
    dias_promedio=("dias_semana", "mean"),
    duracion_promedio=("duracion_minutos", "mean"),
    experiencia_promedio=("meses_experiencia", "mean"),
    satisfaccion_promedio=("satisfaccion", "mean")
)

perfil["porcentaje"] = (
    perfil["usuarios"] / len(df) * 100
)

# Asignar nombres y recomendaciones
nombres = {}
recomendaciones = {}

for grupo in perfil.index:

    if grupo == 1:

        nombres[grupo] = "Usuarios de menor frecuencia"

        recomendaciones[grupo] = (
            "Ofrecer orientación inicial, actividades "
            "guiadas y opciones de horarios flexibles."
        )

    elif grupo == mejor_k:

        nombres[grupo] = "Usuarios de mayor frecuencia"

        recomendaciones[grupo] = (
            "Planificar la disponibilidad de equipos "
            "y ofrecer variedad de actividades."
        )

    else:

        nombres[grupo] = f"Usuarios de frecuencia intermedia {grupo}"

        recomendaciones[grupo] = (
            f"Revisar los hábitos del grupo {grupo} "
            "para ofrecer seguimiento personalizado."
        )

df["segmento"] = df["cluster"].map(nombres)

perfil["segmento"] = perfil.index.map(nombres)

perfil["recomendacion"] = (
    perfil.index.map(recomendaciones)
)

print("\nPERFIL DE LOS GRUPOS")
print(perfil.round(2).to_string())

print("\nRECOMENDACIONES POR GRUPO")

for grupo in perfil.index:

    print("\nGrupo", grupo)
    print("Nombre:", nombres[grupo])
    print("Usuarios:", perfil.loc[grupo, "usuarios"])
    print("Recomendacion:", recomendaciones[grupo])

# ==========================================
# PASO 6. VISUALIZAR Y GUARDAR RESULTADOS
# ==========================================

sns.set_theme(style="whitegrid")

# GRAFICA 1: Coeficiente de silueta

plt.figure(figsize=(10, 6))

colores = [
    "#639B68" if k == mejor_k else "#B8C4CE"
    for k in evaluacion["K"]
]

plt.bar(
    evaluacion["K"],
    evaluacion["Silueta"],
    color=colores
)

plt.axvline(
    mejor_k,
    color="green",
    linestyle="--",
    label=f"Mejor K = {mejor_k}"
)

plt.title("Selección de K mediante coeficiente de silueta")
plt.xlabel("Número de grupos (K)")
plt.ylabel("Coeficiente de silueta")
plt.xticks(range(2, 9))
plt.legend()
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "coeficiente_silueta.png",
    dpi=150
)

plt.close()

# GRAFICA 2: Metodo del codo

plt.figure(figsize=(10, 6))

plt.plot(
    evaluacion["K"],
    evaluacion["Inercia"],
    marker="o",
    color="#4682B4"
)

plt.title("Método del codo")
plt.xlabel("Número de grupos (K)")
plt.ylabel("Inercia")
plt.xticks(range(2, 9))
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "metodo_codo.png",
    dpi=150
)

plt.close()

# GRAFICA 3: Segmentos de usuarios

plt.figure(figsize=(11, 7))

sns.scatterplot(
    data=df,
    x="dias_semana",
    y="duracion_minutos",
    hue="segmento",
    size="meses_experiencia",
    sizes=(30, 180),
    palette="Set2",
    alpha=0.8
)

plt.title("Agrupamiento de usuarios mediante K-means")
plt.xlabel("Días de entrenamiento por semana")
plt.ylabel("Duración del entrenamiento (minutos)")
plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.tight_layout()

plt.savefig(
    carpeta_graficas / "agrupamiento_kmeans.png",
    dpi=150
)

plt.close()

# GRAFICA 4: Cantidad de usuarios por segmento

plt.figure(figsize=(10, 6))

sns.barplot(
    data=perfil.reset_index(),
    x="segmento",
    y="usuarios",
    hue="segmento",
    palette="Set2",
    legend=False
)

plt.title("Cantidad de usuarios por segmento")
plt.xlabel("Segmento")
plt.ylabel("Cantidad de usuarios")
plt.xticks(rotation=10)
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "usuarios_por_segmento.png",
    dpi=150
)

plt.close()

# GRAFICA 5: Perfil estandarizado de los grupos

datos_perfil = X.copy()
datos_perfil["segmento"] = df["segmento"].values

perfil_z = datos_perfil.groupby("segmento").mean()

plt.figure(figsize=(10, 5))

sns.heatmap(
    perfil_z,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn",
    center=0,
    linewidths=0.5
)

plt.title("Características de los segmentos")
plt.xlabel("Variables estandarizadas")
plt.ylabel("Segmento")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "perfil_segmentos.png",
    dpi=150
)

plt.close()

# Guardar usuarios clasificados
df.to_csv(
    carpeta_datos / "usuarios_segmentados.csv",
    index=False
)

# Guardar resumen de los grupos
perfil.round(2).to_csv(
    carpeta_datos / "perfil_segmentos.csv"
)

print("\n======================================")
print("AGRUPAMIENTO FINALIZADO CORRECTAMENTE")
print("Total de usuarios:", len(df))
print("Grupos identificados:", mejor_k)
print("Coeficiente de silueta:", round(mejor_silueta, 4))
print("Archivos guardados en la carpeta datos")
print("Graficas guardadas en la carpeta graficas")
print("======================================")
