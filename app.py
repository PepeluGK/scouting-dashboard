import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import euclidean

import plotly.graph_objects as go
import plotly.express as px


# Configuración general de la página
st.set_page_config(
    page_title="Centro de Inteligencia",
    layout="wide"
)

st.title("Centro de Inteligencia de la Alianza")
st.write("Sistema de búsqueda de perfiles similares")


# Carga del dataset con caché
@st.cache_data
def cargar_datos():
    df = pd.read_csv("players_data.csv")
    return df


df = cargar_datos()


# Métricas usadas para comparar jugadores
metricas = [
    "Goles",
    "Asistencias",
    "Pases_%",
    "Regates",
    "xG",
    "Recuperaciones"
]


# Convertimos columnas a numéricas
for columna in metricas:
    df[columna] = pd.to_numeric(df[columna], errors="coerce")


# Eliminamos filas vacías
df = df.dropna(subset=metricas)


# Normalización de estadísticas
scaler = MinMaxScaler()

df_normalizado = df.copy()

df_normalizado[metricas] = scaler.fit_transform(
    df[metricas]
)


# ---------------- PANEL LATERAL ---------------- #

st.sidebar.header("Filtros")

jugador_objetivo = st.sidebar.selectbox(
    "Selecciona un jugador",
    df["Nombre"].unique()
)

edad_maxima = st.sidebar.slider(
    "Edad máxima",
    16,
    40,
    30
)

valor_maximo = st.sidebar.slider(
    "Valor máximo de mercado",
    0,
    int(df["Valor_Mercado"].max()),
    int(df["Valor_Mercado"].max())
)


# Datos del jugador seleccionado
jugador_data = df_normalizado[
    df_normalizado["Nombre"] == jugador_objetivo
].iloc[0]


# ---------------- SIMILITUD ---------------- #

distancias = []

# Calculamos distancia euclidiana entre jugadores
for index, row in df_normalizado.iterrows():

    if row["Nombre"] != jugador_objetivo:

        distancia = euclidean(
            jugador_data[metricas],
            row[metricas]
        )

        distancias.append({
            "Nombre": row["Nombre"],
            "Equipo": row["Equipo"],
            "Edad": row["Edad"],
            "Valor_Mercado": row["Valor_Mercado"],
            "Distancia": round(distancia, 4)
        })


df_similares = pd.DataFrame(distancias)


# Aplicamos filtros
df_similares = df_similares[
    (df_similares["Edad"] <= edad_maxima)
    &
    (df_similares["Valor_Mercado"] <= valor_maximo)
]


# Ordenamos por similitud
df_similares = df_similares.sort_values(
    by="Distancia"
).head(5)


# ---------------- RESULTADOS ---------------- #

st.subheader("Jugadores más similares")

st.dataframe(
    df_similares,
    use_container_width=True
)


# ---------------- GRÁFICO RADAR ---------------- #

st.subheader("Perfil estadístico")

valores = jugador_data[metricas].values.tolist()

# Cerramos el gráfico repitiendo el primer valor
valores += valores[:1]

categorias = metricas + [metricas[0]]

fig_radar = go.Figure()

fig_radar.add_trace(go.Scatterpolar(
    r=valores,
    theta=categorias,
    fill="toself",
    name=jugador_objetivo
))

fig_radar.update_layout(
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 1]
        )
    ),
    showlegend=False
)

st.plotly_chart(
    fig_radar,
    use_container_width=True
)


# ---------------- RASTREO DE CANTERA ---------------- #

st.subheader("Rastreo de cantera")

promesas = df[
    df["Edad"] <= 21
].sort_values(
    by="Potencial",
    ascending=False
).head(10)

st.dataframe(
    promesas[
        ["Nombre", "Edad", "Equipo", "Potencial"]
    ],
    use_container_width=True
)


# ---------------- MAPA DE INFLUENCIA ---------------- #

st.subheader("Mapa de influencia")

fig_mapa = px.density_heatmap(
    df,
    x="Coord_X_Media",
    y="Coord_Y_Media",
    nbinsx=20,
    nbinsy=20
)

st.plotly_chart(
    fig_mapa,
    use_container_width=True
)


# ---------------- CLUSTERING ---------------- #

st.subheader("Agrupamiento táctico")

kmeans = KMeans(
    n_clusters=4,
    random_state=42
)

df["Cluster"] = kmeans.fit_predict(
    df_normalizado[metricas]
)

fig_cluster = px.scatter(
    df,
    x="Goles",
    y="Asistencias",
    color=df["Cluster"].astype(str),
    hover_data=["Nombre", "Equipo"]
)

st.plotly_chart(
    fig_cluster,
    use_container_width=True
)


# ---------------- DATASET COMPLETO ---------------- #

st.subheader("Dataset completo")

st.dataframe(
    df,
    use_container_width=True
)