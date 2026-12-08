import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ==========================================
# CONFIGURACION DE LA APLICACION
# ==========================================

st.set_page_config(
    page_title="Gym Analytics",
    page_icon="💪",
    layout="wide"
)

# Rutas de los archivos
ruta = Path(__file__).resolve().parent
datos = ruta / "datos"
graficas = ruta / "graficas"

VERDE = "#B8EA59"
AZUL = "#7199D4"
COLORES = [VERDE, AZUL, "#E9B65C", "#B69CE5"]

# ==========================================
# CARGAR LOS CONJUNTOS DE DATOS
# ==========================================

@st.cache_data
def cargar_datos():
    original = pd.read_csv(
        datos / "usuarios_gimnasio.csv"
    )

    limpio = pd.read_csv(
        datos / "usuarios_gimnasio_limpio.csv"
    )

    estandarizado = pd.read_csv(
        datos / "usuarios_estandarizados.csv"
    )

    segmentado = pd.read_csv(
        datos / "usuarios_segmentados.csv"
    )

    return original, limpio, estandarizado, segmentado


df_original, df, df_z, df_segmentado = cargar_datos()


# Funcion para mostrar graficas guardadas
def mostrar_grafica(nombre):
    archivo = graficas / nombre

    if archivo.exists():
        st.image(str(archivo))
    else:
        st.warning(f"No se encontró {nombre}")


# ==========================================
# MENU LATERAL
# ==========================================

st.sidebar.title("💪 GYM ANALYTICS")

st.sidebar.caption(
    "Análisis y exploración de datos"
)

pagina = st.sidebar.radio(
    "Menú de navegación",
    [
        "Inicio",
        "U1. Situación y datos",
        "U2. Estadística descriptiva",
        "U3. Limpieza de datos",
        "U4. Análisis inferencial",
        "U5. K-means",
        "Conclusiones"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### Información del proyecto")

st.sidebar.write("Proyecto integrador")
st.sidebar.write("Ingeniería en Sistemas Computacionales")


st.sidebar.divider()

st.sidebar.caption("Gym Analytics | 2026")


# ==========================================
# PAGINA DE INICIO
# ==========================================

if pagina == "Inicio":

    st.title("💪 GYM ANALYTICS")

    st.subheader(
        "Análisis de hábitos de entrenamiento"
    )

    st.write(
        "Explora los hábitos, preferencias y perfiles "
        "de los usuarios de un gimnasio mediante "
        "diferentes técnicas de análisis de datos."
    )

    st.write(   
        "Gym Analytics es una plataforma interactiva diseñada "
        "para analizar los hábitos de entrenamiento, la frecuencia "
        "de asistencia y las preferencias de los usuarios de un "
        "gimnasio. Mediante herramientas estadísticas y "
        "visualizaciones dinámicas, permite identificar patrones "
        "de comportamiento y generar estrategias para mejorar "
        "la organización de las instalaciones y los servicios."
    )

    # Filtros interactivos
    st.subheader("Filtros de usuarios")

    f1, f2, f3 = st.columns(3)

    with f1:
        niveles = st.multiselect(
            "Nivel de experiencia",
            options=sorted(df["nivel"].unique()),
            default=sorted(df["nivel"].unique())
        )

    with f2:
        tipos = st.multiselect(
            "Tipo de entrenamiento",
            options=sorted(df["tipo_entrenamiento"].unique()),
            default=sorted(df["tipo_entrenamiento"].unique())
        )

    with f3:
        horarios = st.multiselect(
            "Horario",
            options=sorted(df["horario"].unique()),
            default=sorted(df["horario"].unique())
        )

    filtrado = df[
        df["nivel"].isin(niveles)
        & df["tipo_entrenamiento"].isin(tipos)
        & df["horario"].isin(horarios)
    ]

    if filtrado.empty:

        st.warning(
            "No existen usuarios con los filtros seleccionados."
        )

    else:

        st.divider()

        # Indicadores principales
        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Usuarios",
            len(filtrado)
        )

        c2.metric(
            "Asistencia semanal",
            f"{filtrado['dias_semana'].mean():.1f} días"
        )

        c3.metric(
            "Duración promedio",
            f"{filtrado['duracion_minutos'].mean():.1f} min"
        )

        c4.metric(
            "Experiencia promedio",
            f"{filtrado['meses_experiencia'].mean():.1f} meses"
        )

        st.divider()

        # Graficas interactivas
        g1, g2 = st.columns(2)

        with g1:

            preferencia = (
                filtrado["tipo_entrenamiento"]
                .value_counts()
                .rename_axis("Entrenamiento")
                .reset_index(name="Usuarios")
            )

            fig = px.pie(
                preferencia,
                names="Entrenamiento",
                values="Usuarios",
                title="Preferencias de entrenamiento",
                hole=0.45,
                color_discrete_sequence=COLORES
            )

            st.plotly_chart(fig)

        with g2:

            asistencia = (
                filtrado["dias_semana"]
                .value_counts()
                .sort_index()
                .rename_axis("Días")
                .reset_index(name="Usuarios")
            )

            fig = px.bar(
                asistencia,
                x="Días",
                y="Usuarios",
                title="Frecuencia de entrenamiento semanal",
                color_discrete_sequence=[VERDE]
            )

            st.plotly_chart(fig)

        g3, g4 = st.columns(2)

        with g3:

            fig = px.histogram(
                filtrado,
                x="duracion_minutos",
                nbins=15,
                title="Duración del entrenamiento",
                labels={
                    "duracion_minutos": "Minutos"
                },
                color_discrete_sequence=[AZUL]
            )

            st.plotly_chart(fig)

        with g4:

            cantidad_horarios = (
                filtrado["horario"]
                .value_counts()
                .rename_axis("Horario")
                .reset_index(name="Usuarios")
            )

            fig = px.bar(
                cantidad_horarios,
                x="Horario",
                y="Usuarios",
                title="Horarios preferidos",
                color_discrete_sequence=[VERDE]
            )

            st.plotly_chart(fig)

        st.subheader("¿Qué nos dicen los datos?")

        actividad = (
            filtrado["tipo_entrenamiento"]
            .value_counts().idxmax()
        )

        horario_popular = (
            filtrado["horario"]
            .value_counts().idxmax()
        )

        st.write(
            f"En la selección actual, la actividad más "
            f"popular es {actividad} y el horario con "
            f"mayor preferencia es {horario_popular}. "
            f"Esta información puede servir como ejemplo "
            f"para planificar los servicios del gimnasio."
        )

        st.subheader("Usuarios seleccionados")

        st.dataframe(filtrado, hide_index=True)

        st.download_button(
            "Descargar datos seleccionados",
            data=filtrado.to_csv(index=False).encode("utf-8"),
            file_name="usuarios_filtrados.csv",
            mime="text/csv"
        )


# ==========================================
# UNIDAD 1. SITUACION Y DATOS
# ==========================================

elif pagina == "U1. Situación y datos":

    st.title("Unidad 1. Situación y datos")

    st.subheader("Planteamiento del problema")

    st.write(
        "Un gimnasio necesita conocer los hábitos de "
        "entrenamiento de sus usuarios para mejorar la "
        "organización de sus instalaciones, actividades "
        "y servicios."
    )

    st.subheader("Pregunta de investigación")

    st.write(
        "¿Qué patrones de entrenamiento presentan los "
        "usuarios de un gimnasio y cómo se pueden "
        "aprovechar para mejorar sus servicios?"
    )

    st.subheader("Objetivo general")

    st.write(
        "Analizar los hábitos de entrenamiento mediante "
        "técnicas estadísticas y herramientas de "
        "exploración de datos para identificar patrones "
        "y generar recomendaciones."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Usuarios", len(df_original))
    c2.metric("Variables", len(df_original.columns))
    c3.metric(
        "Datos faltantes",
        int(df_original.isna().sum().sum())
    )

    st.subheader("Conjunto de datos original")

    st.dataframe(df_original, hide_index=True)

    st.subheader("Diccionario de datos")

    diccionario = pd.DataFrame({
        "Variable": [
            "id_usuario",
            "edad",
            "dias_semana",
            "duracion_minutos",
            "tipo_entrenamiento",
            "nivel",
            "horario",
            "meses_experiencia",
            "satisfaccion"
        ],
        "Tipo": [
            "Identificador",
            "Cuantitativo discreto",
            "Cuantitativo discreto",
            "Cuantitativo continuo",
            "Cualitativo nominal",
            "Cualitativo ordinal",
            "Cualitativo nominal",
            "Cuantitativo discreto",
            "Ordinal"
        ],
        "Descripción": [
            "Identificador ficticio",
            "Edad en años",
            "Asistencia semanal",
            "Tiempo de entrenamiento en minutos",
            "Pesas, cardio o mixto",
            "Nivel de experiencia",
            "Horario preferido",
            "Antigüedad en meses",
            "Calificación del servicio"
        ]
    })

    st.dataframe(diccionario, hide_index=True)

    st.subheader("Fuente de los datos")

    st.write(
        "Dataset de elaboración propia generado mediante "
        "Python, NumPy y Pandas, utilizando la semilla 42 "
        "para reproducir los resultados."
    )

    st.write(
        "Las variables seleccionadas permiten estudiar "
        "la asistencia, duración, preferencias y experiencia "
        "de los usuarios."
    )

    st.subheader("Ética y privacidad")

    st.markdown("""
    - No se utilizan datos personales de personas reales.
    - Los identificadores fueron generados artificialmente.
    - Los valores faltantes y extremos fueron introducidos
      intencionalmente.
    - Se conserva el dataset original para garantizar
      la transparencia de los procedimientos.
    - Se identifica claramente el origen simulado
      de los resultados.
    - Los resultados no pueden generalizarse a un gimnasio real.
    """)


# ==========================================
# UNIDAD 2. ESTADISTICA DESCRIPTIVA
# ==========================================

elif pagina == "U2. Estadística descriptiva":

    st.title("Unidad 2. Estadística descriptiva")

    st.write(
        "En esta sección analizamos la distribución, "
        "tendencia central y dispersión de los datos originales."
    )

    estadisticas = pd.read_csv(
        datos / "estadisticas_descriptivas.csv",
        index_col=0
    )

    st.subheader("Medidas estadísticas")

    st.dataframe(estadisticas.round(2))

    st.markdown("""
    - **Media:** promedio de los valores.
    - **Mediana:** valor central de los datos ordenados.
    - **Desviación estándar:** dispersión respecto a la media.
    - **Rango:** diferencia entre el máximo y el mínimo.
    """)

    st.subheader("Exploración interactiva")

    variable = st.selectbox(
        "Selecciona una variable numérica",
        [
            "edad",
            "dias_semana",
            "duracion_minutos",
            "meses_experiencia",
            "satisfaccion"
        ]
    )

    c1, c2, c3, c4 = st.columns(4)

    serie = df_original[variable]

    c1.metric("Media", f"{serie.mean():.2f}")
    c2.metric("Mediana", f"{serie.median():.2f}")
    c3.metric("Desviación", f"{serie.std():.2f}")
    c4.metric("Rango", f"{serie.max() - serie.min():.2f}")

    g1, g2 = st.columns(2)

    with g1:

        fig = px.histogram(
            df_original,
            x=variable,
            title="Histograma",
            color_discrete_sequence=[VERDE]
        )

        st.plotly_chart(fig)

    with g2:

        fig = px.box(
            df_original,
            y=variable,
            title="Diagrama de caja",
            color_discrete_sequence=[AZUL],
            points="outliers"
        )

        st.plotly_chart(fig)

    st.divider()

    st.subheader("Detección de anomalías mediante IQR")

    q1 = df_original["duracion_minutos"].quantile(0.25)
    q3 = df_original["duracion_minutos"].quantile(0.75)

    iqr = q3 - q1
    li = q1 - 1.5 * iqr
    ls = q3 + 1.5 * iqr

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Q1", f"{q1:.2f}")
    c2.metric("Q3", f"{q3:.2f}")
    c3.metric("IQR", f"{iqr:.2f}")
    c4.metric("Límite inferior", f"{li:.2f}")
    c5.metric("Límite superior", f"{ls:.2f}")

    anomalias = pd.read_csv(
        datos / "anomalias.csv"
    )

    st.write(
        f"Se identificaron {len(anomalias)} "
        "registros potencialmente atípicos."
    )

    st.dataframe(anomalias, hide_index=True)

    mostrar_grafica("boxplot_duracion.png")

    st.write(
        "Los valores extremos pueden afectar la media "
        "y aumentar la dispersión. Por ello, serán "
        "tratados en la unidad de limpieza."
    )

    st.subheader("Comparación por nivel de experiencia")

    comparacion = pd.read_csv(
        datos / "comparacion_niveles.csv",
        index_col=0
    )

    st.dataframe(comparacion.round(2))

    g1, g2 = st.columns(2)

    with g1:
        mostrar_grafica("boxplot_niveles.png")

    with g2:
        mostrar_grafica("asistencia_por_nivel.png")

    nivel_mayor = comparacion["duracion_mediana"].idxmax()

    st.write(
        f"El nivel {nivel_mayor} presenta la mayor "
        "mediana de duración del entrenamiento. "
        "Estas diferencias pueden servir para explorar "
        "la organización de los equipos y actividades."
    )


# ==========================================
# UNIDAD 3. LIMPIEZA DE DATOS
# ==========================================

elif pagina == "U3. Limpieza de datos":

    st.title("Unidad 3. Preparación y limpieza")

    st.write(
        "Se aplicaron técnicas para mejorar la calidad "
        "de los datos y preparar las variables para "
        "los análisis posteriores."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Faltantes antes",
        int(df_original.isna().sum().sum())
    )

    c2.metric(
        "Faltantes después",
        int(df.isna().sum().sum())
    )

    c3.metric("Usuarios conservados", len(df))

    t1, t2, t3, t4 = st.tabs([
        "Imputación",
        "Winsorización",
        "Z-score",
        "Antes y después"
    ])

    with t1:

        st.subheader("Imputación por mediana")

        st.write(
            "Se utilizó la mediana porque es menos "
            "sensible a los valores extremos que la media."
        )

        st.metric(
            "Mediana utilizada",
            f"{df_original['duracion_minutos'].median():.2f} min"
        )

        mostrar_grafica("comparacion_faltantes.png")

        ids_faltantes = df_original.loc[
            df_original["duracion_minutos"].isna(),
            "id_usuario"
        ]

        st.dataframe(
            df.loc[
                df["id_usuario"].isin(ids_faltantes),
                ["id_usuario", "duracion_minutos"]
            ],
            hide_index=True
        )

    with t2:

        st.subheader("Winsorización o capping")

        st.write(
            "Se limitaron los valores extremos utilizando "
            "los límites de Tukey, sin eliminar registros."
        )

        corregidos = pd.read_csv(
            datos / "valores_corregidos.csv"
        )

        st.dataframe(corregidos, hide_index=True)

        mostrar_grafica("boxplot_limpieza.png")

    with t3:

        st.subheader("Estandarización mediante z-score")

        st.latex(r"z=\frac{x-\mu}{\sigma}")

        st.write(
            "La estandarización permite comparar variables "
            "que tienen diferentes unidades de medida."
        )

        variables = [
            "edad",
            "dias_semana",
            "duracion_minutos",
            "meses_experiencia"
        ]

        comprobacion = pd.DataFrame({
            "Media": df_z[variables].mean(),
            "Desviación poblacional": df_z[variables].std(ddof=0)
        })

        st.dataframe(comprobacion.round(4))

        st.dataframe(
            df_z[variables].head(15).round(3)
        )

        mostrar_grafica("variables_estandarizadas.png")

    with t4:

        st.subheader("Comparación de resultados")

        comparacion = pd.read_csv(
            datos / "comparacion_limpieza.csv",
            index_col=0
        )

        st.dataframe(comparacion.round(2))

        mostrar_grafica("histogramas_limpieza.png")

        st.write(
            "La limpieza reduce la influencia de los "
            "registros extremos y conserva la información "
            "de los usuarios."
        )

    st.subheader("Dataset limpio")

    st.dataframe(df, hide_index=True)


# ==========================================
# UNIDAD 4. ANALISIS INFERENCIAL
# ==========================================

elif pagina == "U4. Análisis inferencial":

    st.title("Unidad 4. Análisis inferencial")

    prueba = pd.read_csv(
        datos / "resultados_prueba_t.csv"
    ).iloc[0]

    reg = pd.read_csv(
        datos / "resultados_regresion.csv"
    ).iloc[0]

    t1, t2, t3 = st.tabs([
        "Prueba t",
        "Regresión y Pearson",
        "Supuestos y limitaciones"
    ])

    with t1:

        st.subheader("Comparación de dos grupos")

        st.write(
            "Se compara la duración promedio del entrenamiento "
            "de usuarios principiantes e intermedios."
        )

        st.markdown("""
        **Hipótesis nula (H₀):** las medias son iguales.

        **Hipótesis alternativa (H₁):** las medias son diferentes.

        **Nivel de significancia:** 0.05.
        """)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Principiantes",
            f"{prueba['Media_principiantes']:.2f} min"
        )

        c2.metric(
            "Intermedios",
            f"{prueba['Media_intermedios']:.2f} min"
        )

        c3.metric(
            "Valor p",
            f"{prueba['Valor_p']:.3e}"
        )

        st.write("Prueba utilizada:", prueba["Prueba"])

        st.write(
            "Estadístico t:",
            round(prueba["Estadistico_t"], 4)
        )

        st.subheader("Intervalo de confianza del 95 %")

        st.write(
            f"[{prueba['IC_inferior']:.2f}, "
            f"{prueba['IC_superior']:.2f}] minutos"
        )

        if prueba["Valor_p"] < 0.05:

            st.write(
                "Se rechaza la hipótesis nula. Existe "
                "evidencia estadística de una diferencia "
                "entre las medias de ambos grupos simulados."
            )

        else:

            st.write(
                "No existe evidencia suficiente "
                "para rechazar la hipótesis nula."
            )

        g1, g2 = st.columns(2)

        with g1:
            mostrar_grafica("comparacion_prueba_t.png")

        with g2:
            mostrar_grafica("intervalo_confianza.png")

    with t2:

        st.subheader("Regresión lineal simple")

        st.write(
            "Se analiza la relación entre los meses "
            "de experiencia y la duración del entrenamiento."
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Pearson",
            f"{reg['Pearson_r']:.4f}"
        )

        c2.metric(
            "R²",
            f"{reg['R_cuadrado']:.4f}"
        )

        c3.metric(
            "Pendiente",
            f"{reg['Pendiente']:.4f}"
        )

        st.write(
            f"Ecuación: y = {reg['Intercepto']:.2f} "
            f"+ ({reg['Pendiente']:.2f})x"
        )

        st.write(
            f"Valor p de Pearson: {reg['Pearson_p']:.3e}"
        )

        mostrar_grafica("regresion_lineal.png")

        st.subheader("Estimación interactiva")

        meses = st.slider(
            "Meses de experiencia",
            min_value=1,
            max_value=36,
            value=12
        )

        estimacion = (
            reg["Intercepto"]
            + reg["Pendiente"] * meses
        )

        st.metric(
            "Duración estimada",
            f"{estimacion:.2f} minutos"
        )

        st.write(
            "El resultado es una estimación estadística, "
            "no una recomendación de ejercicio."
        )

        st.write(
            f"El modelo explica aproximadamente el "
            f"{reg['R_cuadrado'] * 100:.2f}% de la variabilidad "
            "observada en la duración del entrenamiento."
        )

        st.warning(
            "Correlación no implica causalidad."
        )

    with t3:

        st.subheader("Verificación de supuestos")

        supuestos = pd.DataFrame({
            "Prueba": [
                "Shapiro - principiantes",
                "Shapiro - intermedios",
                "Levene",
                "Shapiro - residuos",
                "Diagnóstico de dispersión"
            ],
            "Valor p": [
                prueba["Shapiro_principiantes"],
                prueba["Shapiro_intermedios"],
                prueba["Levene_p"],
                reg["Shapiro_residuos_p"],
                reg["Dispersion_p"]
            ]
        })

        st.dataframe(supuestos, hide_index=True)

        st.write(
            "Para las pruebas de Shapiro-Wilk y Levene, "
            "un valor p inferior a 0.05 indica evidencia "
            "contra el supuesto evaluado. Un valor mayor "
            "no demuestra que el supuesto se cumpla."
        )

        if reg["Shapiro_residuos_p"] < 0.05:

            st.warning(
                "Existe evidencia contra la normalidad "
                "de los residuos de la regresión."
            )

        g1, g2 = st.columns(2)

        with g1:
            mostrar_grafica("residuos_regresion.png")

        with g2:
            mostrar_grafica("normalidad_residuos.png")

        st.subheader("Análisis de sensibilidad")

        sensibilidad = pd.read_csv(
            datos / "resultados_sensibilidad.csv"
        )

        st.dataframe(sensibilidad, hide_index=True)

        st.write(
            "Se revisaron los resultados excluyendo "
            "los registros imputados o limitados."
        )

        st.subheader("Limitaciones")

        st.markdown("""
        - Los datos fueron generados artificialmente.
        - Las relaciones entre algunas variables fueron
          incorporadas durante la simulación.
        - La limpieza puede modificar los resultados.
        - Las conclusiones no representan a todos
          los usuarios de gimnasios reales.
        """)


# ==========================================
# UNIDAD 5. AGRUPAMIENTO K-MEANS
# ==========================================

elif pagina == "U5. K-means":

    st.title("Unidad 5. Agrupamiento K-means")

    st.write(
        "Se agruparon los usuarios mediante su asistencia "
        "semanal, duración del entrenamiento y meses "
        "de experiencia."
    )

    evaluacion = pd.read_csv(
        datos / "evaluacion_kmeans.csv"
    )

    perfil = pd.read_csv(
        datos / "perfil_segmentos.csv"
    )

    mejor = evaluacion.loc[
        evaluacion["Silueta"].idxmax()
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Número óptimo de grupos",
        int(mejor["K"])
    )

    c2.metric(
        "Coeficiente de silueta",
        f"{mejor['Silueta']:.4f}"
    )

    c3.metric("Usuarios agrupados", len(df_segmentado))

    st.subheader("Selección del número de grupos")

    fig = px.bar(
        evaluacion,
        x="K",
        y="Silueta",
        title="Evaluación mediante coeficiente de silueta",
        color_discrete_sequence=[VERDE]
    )

    st.plotly_chart(fig)

    st.write(
        f"Se seleccionó K = {int(mejor['K'])} porque "
        "obtuvo el coeficiente de silueta más alto "
        "entre los valores evaluados."
    )

    mostrar_grafica("metodo_codo.png")

    st.subheader("Segmentación interactiva")

    segmentos = st.multiselect(
        "Seleccionar segmentos",
        options=df_segmentado["segmento"].unique().tolist(),
        default=df_segmentado["segmento"].unique().tolist()
    )

    seleccion = df_segmentado[
        df_segmentado["segmento"].isin(segmentos)
    ]

    if seleccion.empty:

        st.info("Selecciona al menos un segmento.")

    else:

        fig = px.scatter(
            seleccion,
            x="dias_semana",
            y="duracion_minutos",
            color="segmento",
            size="meses_experiencia",
            hover_data=[
                "id_usuario",
                "nivel",
                "tipo_entrenamiento"
            ],
            title="Agrupamiento de usuarios",
            labels={
                "dias_semana": "Días por semana",
                "duracion_minutos": "Duración (minutos)",
                "segmento": "Segmento"
            },
            color_discrete_sequence=COLORES
        )

        st.plotly_chart(fig)

    st.subheader("Perfil de los segmentos")

    st.dataframe(perfil, hide_index=True)

    g1, g2 = st.columns(2)

    with g1:
        mostrar_grafica("usuarios_por_segmento.png")

    with g2:
        mostrar_grafica("perfil_segmentos.png")

    st.subheader("Recomendaciones por segmento")

    for _, grupo in perfil.iterrows():

        with st.expander(
            grupo["segmento"],
            expanded=True
        ):

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Usuarios",
                int(grupo["usuarios"])
            )

            c2.metric(
                "Asistencia promedio",
                f"{grupo['dias_promedio']:.2f} días"
            )

            c3.metric(
                "Duración promedio",
                f"{grupo['duracion_promedio']:.2f} min"
            )

            st.write(
                f"Experiencia promedio: "
                f"{grupo['experiencia_promedio']:.2f} meses."
            )

            st.write(
                "**Recomendación:**",
                grupo["recomendacion"]
            )

    st.subheader("Usuarios clasificados")

    st.dataframe(seleccion, hide_index=True)


# ==========================================
# CONCLUSIONES Y RECOMENDACIONES
# ==========================================

elif pagina == "Conclusiones":

    st.title("Conclusiones y recomendaciones")

    perfil = pd.read_csv(
        datos / "perfil_segmentos.csv"
    )

    prueba = pd.read_csv(
        datos / "resultados_prueba_t.csv"
    ).iloc[0]

    reg = pd.read_csv(
        datos / "resultados_regresion.csv"
    ).iloc[0]

    actividad = df["tipo_entrenamiento"].value_counts().idxmax()
    horario = df["horario"].value_counts().idxmax()

    st.subheader("Principales hallazgos")

    st.markdown(f"""
    **1. Comportamiento general**

    Se analizaron {len(df)} usuarios ficticios.
    La actividad más frecuente fue {actividad}
    y el horario más elegido fue {horario}.

    **2. Calidad de los datos**

    Se aplicaron técnicas de imputación, winsorización
    y estandarización para preparar la información.

    **3. Análisis inferencial**

    La prueba de comparación de medias obtuvo un valor p
    de {prueba['Valor_p']:.3e}. El coeficiente de Pearson
    fue de {reg['Pearson_r']:.4f}.

    **4. Segmentación**

    Mediante K-means se identificaron {len(perfil)}
    grupos de usuarios con diferentes características.
    """)

    st.subheader("Propuestas de mejora")

    st.markdown(f"""
    - Revisar la disponibilidad de equipos destinados a {actividad}.
    - Considerar una mayor disponibilidad de personal
      durante el horario {horario}.
    - Ofrecer actividades y servicios adaptados
      a los segmentos identificados.
    - Mejorar el registro de información para evitar
      valores faltantes y errores de captura.
    """)

    for _, grupo in perfil.iterrows():

        st.write(
            f"**{grupo['segmento']}:** "
            f"{grupo['recomendacion']}"
        )

    st.subheader("Conclusión general")

    st.write(
        "El proyecto Gym Analytics permitió integrar "
        "diferentes técnicas de análisis y exploración "
        "de datos en una aplicación interactiva. "
        "Los resultados muestran cómo la información "
        "puede utilizarse para identificar patrones, "
        "comparar grupos y apoyar la toma de decisiones."
    )

    st.warning(
        "Las recomendaciones son propuestas académicas. "
        "Para aplicarlas en un gimnasio real sería necesario "
        "recolectar y validar información de usuarios reales."
    )


# ==========================================
# PIE DE PAGINA
# ==========================================

st.divider()

st.caption(
    "GYM ANALYTICS | Proyecto integrador de "
    "Análisis y Exploración de Datos | 2026"
)
