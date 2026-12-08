import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

# ==========================================
# UNIDAD 4: ANALISIS INFERENCIAL
# ==========================================

# Rutas de los archivos
ruta = Path(__file__).resolve().parent
carpeta_datos = ruta / "datos"
carpeta_graficas = ruta / "graficas"

carpeta_graficas.mkdir(exist_ok=True)

# 1. Cargar los datos limpios
df = pd.read_csv(
    carpeta_datos / "usuarios_gimnasio_limpio.csv"
)

print("======================================")
print("GYM ANALYTICS - UNIDAD 4")
print("======================================")

# Nivel de significancia
alpha = 0.05

# ==========================================
# 2. FORMULACION DE HIPOTESIS
# ==========================================

print("\nHIPOTESIS DE LA PRUEBA T")
print("H0: Los principiantes e intermedios tienen")
print("la misma duracion promedio de entrenamiento.")

print("H1: Existe una diferencia entre sus")
print("duraciones promedio de entrenamiento.")

# Seleccionar grupos
principiantes = df.loc[
    df["nivel"] == "Principiante",
    "duracion_minutos"
]

intermedios = df.loc[
    df["nivel"] == "Intermedio",
    "duracion_minutos"
]

print("\nESTADISTICAS DE LOS GRUPOS")

print("Cantidad de principiantes:", len(principiantes))
print("Cantidad de intermedios:", len(intermedios))

print(
    "Promedio principiantes:",
    round(principiantes.mean(), 2)
)

print(
    "Promedio intermedios:",
    round(intermedios.mean(), 2)
)

# ==========================================
# 3. VERIFICACION DE SUPUESTOS
# ==========================================

# Prueba de normalidad Shapiro-Wilk
shapiro_p = stats.shapiro(principiantes)
shapiro_i = stats.shapiro(intermedios)

print("\nPRUEBA DE NORMALIDAD SHAPIRO-WILK")
print("Principiantes, valor p:", shapiro_p.pvalue)
print("Intermedios, valor p:", shapiro_i.pvalue)

# Prueba de igualdad de varianzas
levene = stats.levene(principiantes, intermedios)

print("\nPRUEBA DE LEVENE")
print("Valor p:", levene.pvalue)

# Seleccionar la prueba según las varianzas
varianzas_iguales = bool(levene.pvalue >= alpha)

# ==========================================
# 4. PRUEBA T DE STUDENT
# ==========================================

resultado_t = stats.ttest_ind(
    principiantes,
    intermedios,
    equal_var=varianzas_iguales
)

if varianzas_iguales:
    nombre_prueba = "t de Student"
else:
    nombre_prueba = "t de Welch"

print("\nPRUEBA T PARA MUESTRAS INDEPENDIENTES")
print("Prueba utilizada:", nombre_prueba)
print("Estadistico t:", resultado_t.statistic)
print("Valor p:", resultado_t.pvalue)

if resultado_t.pvalue < alpha:
    conclusion_t = "Se rechaza la hipotesis nula."
else:
    conclusion_t = "No se rechaza la hipotesis nula."

print(conclusion_t)

# ==========================================
# 5. INTERVALO DE CONFIANZA DEL 95%
# ==========================================

intervalo = resultado_t.confidence_interval(
    confidence_level=0.95
)

diferencia = (
    principiantes.mean() - intermedios.mean()
)

print("\nINTERVALO DE CONFIANZA DEL 95%")
print("Diferencia de medias:", round(diferencia, 2))
print("Limite inferior:", round(intervalo.low, 2))
print("Limite superior:", round(intervalo.high, 2))

# Guardar resultados de la prueba t
resultados_t = pd.DataFrame({
    "Prueba": [nombre_prueba],
    "Cantidad_principiantes": [len(principiantes)],
    "Cantidad_intermedios": [len(intermedios)],
    "Media_principiantes": [principiantes.mean()],
    "Media_intermedios": [intermedios.mean()],
    "Estadistico_t": [resultado_t.statistic],
    "Valor_p": [resultado_t.pvalue],
    "Diferencia_medias": [diferencia],
    "IC_inferior": [intervalo.low],
    "IC_superior": [intervalo.high],
    "Shapiro_principiantes": [shapiro_p.pvalue],
    "Shapiro_intermedios": [shapiro_i.pvalue],
    "Levene_p": [levene.pvalue],
    "Conclusion": [conclusion_t]
})

resultados_t.to_csv(
    carpeta_datos / "resultados_prueba_t.csv",
    index=False
)

# ==========================================
# 6. GRAFICA DE COMPARACION DE GRUPOS
# ==========================================

sns.set_theme(style="whitegrid")

df_grupos = df[
    df["nivel"].isin(["Principiante", "Intermedio"])
]

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df_grupos,
    x="nivel",
    y="duracion_minutos",
    order=["Principiante", "Intermedio"],
    color="#85B98A"
)

plt.title("Comparación de duración del entrenamiento")
plt.xlabel("Nivel de experiencia")
plt.ylabel("Duración del entrenamiento (minutos)")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "comparacion_prueba_t.png",
    dpi=150
)

plt.close()

# ==========================================
# 7. GRAFICA DEL INTERVALO DE CONFIANZA
# ==========================================

plt.figure(figsize=(9, 4))

plt.errorbar(
    diferencia,
    0,
    xerr=[[
        diferencia - intervalo.low
    ], [
        intervalo.high - diferencia
    ]],
    fmt="o",
    color="#639B68",
    capsize=8
)

plt.axvline(
    0,
    color="red",
    linestyle="--",
    label="Sin diferencia"
)

plt.title("Intervalo de confianza del 95%")
plt.xlabel("Diferencia de medias (minutos)")
plt.yticks([])
plt.legend()
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "intervalo_confianza.png",
    dpi=150
)

plt.close()

# ==========================================
# 8. REGRESION LINEAL SIMPLE
# ==========================================

# Variable independiente
x = df["meses_experiencia"]

# Variable dependiente
y = df["duracion_minutos"]

regresion = stats.linregress(x, y)

pendiente = regresion.slope
intercepto = regresion.intercept

# Coeficiente de determinación
r2 = regresion.rvalue ** 2

print("\nREGRESION LINEAL SIMPLE")
print("Pendiente:", round(pendiente, 4))
print("Intercepto:", round(intercepto, 4))
print("Coeficiente R2:", round(r2, 4))
print("Valor p:", regresion.pvalue)

print(
    f"Ecuacion: y = {intercepto:.2f}"
    f" + {pendiente:.2f}x"
)

# ==========================================
# 9. CORRELACION DE PEARSON
# ==========================================

pearson = stats.pearsonr(x, y)

print("\nCORRELACION DE PEARSON")
print("Coeficiente r:", round(pearson.statistic, 4))
print("Valor p:", pearson.pvalue)

if pearson.pvalue < alpha:
    print("Se detecta una correlacion significativa.")
else:
    print("No se detecta una correlacion significativa.")

# ==========================================
# 10. VERIFICACION DE LA REGRESION
# ==========================================

# Calcular valores predichos
predicciones = intercepto + pendiente * x

# Calcular residuos
residuos = y - predicciones

# Normalidad de los residuos
normalidad_residuos = stats.shapiro(residuos)

print("\nSUPUESTOS DE LA REGRESION")
print(
    "Shapiro-Wilk de residuos:",
    normalidad_residuos.pvalue
)

# Diagnóstico complementario de dispersión
dispersion = stats.spearmanr(
    predicciones,
    np.abs(residuos)
)

print(
    "Relacion entre predicciones y residuos absolutos:",
    dispersion.statistic
)

print("Valor p:", dispersion.pvalue)

# Guardar los resultados
resultados_regresion = pd.DataFrame({
    "Pendiente": [pendiente],
    "Intercepto": [intercepto],
    "Pearson_r": [pearson.statistic],
    "Pearson_p": [pearson.pvalue],
    "R_cuadrado": [r2],
    "Regresion_p": [regresion.pvalue],
    "Shapiro_residuos_p": [
        normalidad_residuos.pvalue
    ],
    "Dispersion_p": [dispersion.pvalue]
})

resultados_regresion.to_csv(
    carpeta_datos / "resultados_regresion.csv",
    index=False
)

# ==========================================
# 11. GRAFICA DE REGRESION LINEAL
# ==========================================

plt.figure(figsize=(10, 6))

sns.regplot(
    data=df,
    x="meses_experiencia",
    y="duracion_minutos",
    scatter_kws={"alpha": 0.6},
    line_kws={"color": "red"},
    color="#639B68"
)

plt.title("Experiencia y duración del entrenamiento")
plt.xlabel("Meses de experiencia")
plt.ylabel("Duración del entrenamiento (minutos)")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "regresion_lineal.png",
    dpi=150
)

plt.close()

# ==========================================
# 12. GRAFICA DE RESIDUOS
# ==========================================

plt.figure(figsize=(10, 6))

plt.scatter(
    predicciones,
    residuos,
    alpha=0.6,
    color="#4682B4"
)

plt.axhline(
    0,
    color="red",
    linestyle="--"
)

plt.title("Residuos de la regresión lineal")
plt.xlabel("Valores predichos")
plt.ylabel("Residuos")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "residuos_regresion.png",
    dpi=150
)

plt.close()

# ==========================================
# 13. GRAFICA Q-Q DE LOS RESIDUOS
# ==========================================

plt.figure(figsize=(8, 6))

stats.probplot(
    residuos,
    dist="norm",
    plot=plt
)

plt.title("Gráfica Q-Q de los residuos")
plt.tight_layout()

plt.savefig(
    carpeta_graficas / "normalidad_residuos.png",
    dpi=150
)

plt.close()

# ==========================================
# 14. ANALISIS DE SENSIBILIDAD
# ==========================================

# Comprobar si los resultados cambian al excluir
# los registros con duraciones imputadas o limitadas

original = pd.read_csv(
    carpeta_datos / "usuarios_gimnasio.csv"
)

ids_validos = original.loc[
    original["duracion_minutos"].notna(),
    "id_usuario"
]

corregidos = pd.read_csv(
    carpeta_datos / "valores_corregidos.csv"
)

df_revision = df[
    df["id_usuario"].isin(ids_validos)
    & ~df["id_usuario"].isin(corregidos["id_usuario"])
]

p_revision = df_revision.loc[
    df_revision["nivel"] == "Principiante",
    "duracion_minutos"
]

i_revision = df_revision.loc[
    df_revision["nivel"] == "Intermedio",
    "duracion_minutos"
]

t_revision = stats.ttest_ind(
    p_revision,
    i_revision,
    equal_var=False
)

r_revision = stats.pearsonr(
    df_revision["meses_experiencia"],
    df_revision["duracion_minutos"]
)

print("\nANALISIS DE SENSIBILIDAD")
print("Registros sin modificaciones:", len(df_revision))
print("Valor p de Welch:", t_revision.pvalue)
print("Pearson sin modificaciones:", r_revision.statistic)

pd.DataFrame({
    "Registros": [len(df_revision)],
    "Valor_p_Welch": [t_revision.pvalue],
    "Pearson_r": [r_revision.statistic]
}).to_csv(
    carpeta_datos / "resultados_sensibilidad.csv",
    index=False
)

print("\n======================================")
print("ANALISIS INFERENCIAL FINALIZADO")
print("Resultados guardados en la carpeta datos")
print("Graficas guardadas en la carpeta graficas")
print("======================================")
