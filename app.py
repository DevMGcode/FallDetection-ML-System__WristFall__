"""Demo interactiva del Sistema de Detección de Caídas (WristFall).

Permite explorar, sin instalar nada, cómo el Random Forest optimizado decide
si una grabación del acelerómetro de muñeca corresponde a una caída.

La extracción de características y el preprocesamiento reproducen exactamente
los scripts del repositorio:
  - scripts/two_WEDAFALL_Extract_features.py  (ventana y 42 características)
  - scripts/three_preprocesamiento_combinado.py (StandardScaler sobre 45 columnas)
  - scripts/six_optimizacion_modelo_randomforest.py (modelo y partición train/test)

Ejecutar en local:  streamlit run app.py
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).parent
RESULTS = BASE / "scripts" / "results"
WEDA_DIR = BASE / "datasets" / "weda_fall_grouped"
UMA_CSV = BASE / "unified_UMAFALL_dataset" / "UMAFall_window_1.5s_all.csv"
WEDA_CSV = BASE / "unified_WEDAFALL_dataset" / "WEDAFall_window_1.5s_all.csv"

SF = 50  # frecuencia asumida en los scripts
WINDOW_S = 1.5
WS = int(WINDOW_S * SF)  # 75 muestras

EXCLUDE = ["FileName", "Fall_ADL", "Fall_ADL2", "Type_of_Movement",
           "Description_of_movement", "Gender", "label"]

ACTIVIDADES = {
    "forwardFall": "Caída hacia adelante",
    "backwardFall": "Caída hacia atrás",
    "lateralFall": "Caída lateral",
    "Walking": "Caminar",
    "Jogging": "Trotar",
    "GoUpstairs": "Subir escaleras",
    "Sitting": "Sentarse",
    "Bending": "Agacharse",
    "Hopping": "Saltar",
    "Aplausing": "Aplaudir",
    "OpeningDoor": "Abrir una puerta",
}

NOMBRES_FEATURES = {
    "var": "Varianza", "mean": "Media", "std": "Desv. estándar",
    "max": "Máximo", "min": "Mínimo", "range": "Rango", "corr": "Correlación",
}
NOMBRES_SENALES = {
    "X": "eje X", "Y": "eje Y", "Z": "eje Z", "N_XYZ": "norma euclidiana",
    "N_HOR": "norma horizontal", "N_VER": "norma vertical",
    "XY": "X-Y", "XZ": "X-Z", "YZ": "Y-Z", "NV": "norma-vertical",
    "NH": "norma-horizontal", "HV": "horizontal-vertical",
}

COLORES = {"X": "#4C78A8", "Y": "#F58518", "Z": "#54A24B", "N_XYZ": "#7F3C8D"}


def nombre_legible(feat: str) -> str:
    if feat in ("Age", "Height", "Weight"):
        return {"Age": "Edad", "Height": "Altura", "Weight": "Peso"}[feat]
    stat, _, senal = feat.partition("_")
    return f"{NOMBRES_FEATURES.get(stat, stat)} · {NOMBRES_SENALES.get(senal, senal)}"


# --------------------------------------------------------------------------
# Lógica copiada de los scripts del proyecto
# --------------------------------------------------------------------------
def safe_correlation(x, y):
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return x.corr(y)


def calculate_features(df):
    features = {}
    for col in ["X", "Y", "Z", "N_XYZ", "N_HOR", "N_VER"]:
        features[f"var_{col}"] = df[col].var()
        features[f"mean_{col}"] = df[col].mean()
        features[f"std_{col}"] = df[col].std()
        features[f"max_{col}"] = df[col].max()
        features[f"min_{col}"] = df[col].min()
        features[f"range_{col}"] = features[f"max_{col}"] - features[f"min_{col}"]
    features["corr_XY"] = safe_correlation(df["X"], df["Y"])
    features["corr_XZ"] = safe_correlation(df["X"], df["Z"])
    features["corr_YZ"] = safe_correlation(df["Y"], df["Z"])
    features["corr_NV"] = safe_correlation(df["N_XYZ"], df["N_VER"])
    features["corr_NH"] = safe_correlation(df["N_XYZ"], df["N_HOR"])
    features["corr_HV"] = safe_correlation(df["N_HOR"], df["N_VER"])
    return {k: (0 if pd.isna(v) else v) for k, v in features.items()}


def ventana_entrenamiento(n_xyz: pd.Series) -> int:
    """Inicio de la ventana usada al entrenar: centrada en el pico de N_XYZ."""
    return max(0, int(n_xyz.idxmax()) - WS // 2)


# --------------------------------------------------------------------------
# Carga de datos y modelo (en caché)
# --------------------------------------------------------------------------
@st.cache_resource
def cargar_modelo():
    return joblib.load(RESULTS / "optimized_random_forest.pkl")


@st.cache_data
def cargar_catalogo():
    """Reproduce three_preprocesamiento_combinado.py para obtener el escalador
    y la partición train/test, y devuelve el catálogo de grabaciones WEDA-Fall."""
    uma = pd.read_csv(UMA_CSV)
    weda = pd.read_csv(WEDA_CSV)
    df = pd.concat([uma, weda], ignore_index=True).dropna()
    df["label"] = df["Type_of_Movement"].str.upper().eq("FALL").astype(int)
    feature_cols = [c for c in df.columns if c not in EXCLUDE]

    scaler = StandardScaler().fit(df[feature_cols])
    _, test_df = train_test_split(df, stratify=df["label"], test_size=0.2,
                                  random_state=42)
    test_files = set(test_df["FileName"])

    # Promedios por clase solo de WEDA-Fall (misma escala que las grabaciones de la demo)
    es_weda = df["FileName"].str.contains("\\", regex=False)
    medias_clase = df[es_weda].groupby("label")[feature_cols].mean()

    cat = weda.copy()
    cat["ruta"] = cat["FileName"].str.replace("\\", "/", regex=False)
    cat = cat[cat["ruta"].map(lambda r: (WEDA_DIR / r).exists())]
    cat["es_caida"] = cat["Type_of_Movement"].str.upper().eq("FALL")
    cat["actividad"] = cat["Description_of_movement"].map(ACTIVIDADES).fillna(
        cat["Description_of_movement"])
    cat["en_prueba"] = cat["FileName"].isin(test_files)
    partes = cat["ruta"].str.split("/").str[-1].str.split("_")
    cat["sujeto"] = partes.str[1]
    cat["repeticion"] = partes.str[2]
    return cat.reset_index(drop=True), scaler, feature_cols, medias_clase


@st.cache_data
def cargar_senal(ruta: str) -> pd.DataFrame:
    d = pd.read_csv(WEDA_DIR / ruta)[["accel_x_list", "accel_y_list", "accel_z_list"]]
    d.columns = ["X", "Y", "Z"]
    d["N_XYZ"] = np.sqrt(d["X"] ** 2 + d["Y"] ** 2 + d["Z"] ** 2)
    return d


def predecir(senal, inicio, persona, modelo, scaler, feature_cols):
    w = senal.iloc[inicio:min(len(senal), inicio + WS)].copy()
    w["N_HOR"] = np.sqrt(w["Y"] ** 2 + w["Z"] ** 2)
    w["N_VER"] = np.sqrt(w["X"] ** 2 + w["Z"] ** 2)
    feats = calculate_features(w)
    fila = {"Age": persona["Age"], "Height": persona["Height"],
            "Weight": persona["Weight"], **feats}
    X = pd.DataFrame([fila])[feature_cols]
    Xs = pd.DataFrame(scaler.transform(X), columns=feature_cols)
    prob = float(modelo.predict_proba(Xs)[0, 1])
    return prob, X.iloc[0]


# --------------------------------------------------------------------------
# Interfaz
# --------------------------------------------------------------------------
st.set_page_config(page_title="Detección de Caídas · WristFall", page_icon="⌚",
                   layout="wide")

modelo = cargar_modelo()
catalogo, scaler, feature_cols, medias_clase = cargar_catalogo()
importancias = pd.Series(modelo.named_steps["model"].feature_importances_,
                         index=feature_cols).sort_values(ascending=False)

st.title("⌚ Sistema de Detección de Caídas con Machine Learning")
st.markdown(
    "Un reloj o pulsera con acelerómetro mide cómo se mueve la muñeca. "
    "Este sistema analiza **1,5 segundos** de esa señal y decide si la persona "
    "**se cayó** o estaba haciendo una **actividad normal**. "
    "Elige una grabación real y mira cómo decide el modelo."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Exactitud", "92,55 %")
c2.metric("ROC-AUC", "97,41 %")
c3.metric("Algoritmo", "Random Forest")
c4.metric("Variables por ventana", "45")

tab_probar, tab_como, tab_resultados = st.tabs(
    ["🔬 Probar el modelo", "⚙️ Cómo funciona", "📊 Resultados"])

# ---------------------------------------------------------------- Probar
with tab_probar:
    izq, der = st.columns([1, 2.4], gap="large")

    with izq:
        st.subheader("1. Elige una grabación")
        tipo = st.radio("Tipo de movimiento", ["Caídas", "Actividades normales"],
                        horizontal=True)
        solo_prueba = st.toggle(
            "Solo grabaciones que el modelo nunca vio", value=True,
            help="El 20 % de los datos se reservó como conjunto de prueba y no se "
                 "usó para entrenar. Así la prueba es justa.")
        sub = catalogo[catalogo["es_caida"] == (tipo == "Caídas")]
        if solo_prueba:
            sub = sub[sub["en_prueba"]]
        actividad = st.selectbox("Actividad", sorted(sub["actividad"].unique()))
        sub = sub[sub["actividad"] == actividad].sort_values(["sujeto", "repeticion"])
        etiquetas = {i: f"Persona {r.sujeto[1:]} · intento {r.repeticion[1:]}"
                     for i, r in sub.iterrows()}
        opciones = list(etiquetas)
        if st.session_state.get("grabacion") not in opciones:
            st.session_state["grabacion"] = opciones[0]

        def elegir_al_azar():
            st.session_state["grabacion"] = int(np.random.choice(opciones))

        idx = st.selectbox("Grabación", opciones, format_func=etiquetas.get,
                           key="grabacion")
        st.button("🎲 Otra grabación al azar", on_click=elegir_al_azar,
                  width="stretch")

        reg = catalogo.loc[idx]
        st.caption(
            f"Persona: {int(reg.Age)} años · {int(reg.Height)} cm · "
            f"{reg.Weight:g} kg · sexo {reg.Gender}  \n"
            f"Archivo: `{reg.ruta}`  \n"
            + ("✅ No se usó para entrenar" if reg.en_prueba
               else "⚠️ Se usó para entrenar el modelo"))

    senal = cargar_senal(reg.ruta)
    inicio_default = ventana_entrenamiento(senal["N_XYZ"])
    max_inicio = max(0, len(senal) - WS)

    with der:
        st.subheader("2. Mira la señal y la ventana analizada")
        if max_inicio > 0:
            inicio = st.slider(
                "Mueve la ventana de 1,5 s por la señal", 0, max_inicio,
                min(inicio_default, max_inicio), key=f"ventana_{idx}",
                help="Por defecto la ventana se centra en el pico de aceleración, "
                     "igual que al entrenar. Muévela para ver qué pasa en otros "
                     "momentos de la grabación.")
        else:
            inicio = 0
            st.caption("La grabación dura justo una ventana: se analiza completa.")

        fig = go.Figure()
        for col, nombre in [("X", "Eje X"), ("Y", "Eje Y"), ("Z", "Eje Z"),
                            ("N_XYZ", "Norma (intensidad total)")]:
            fig.add_scatter(y=senal[col], name=nombre, mode="lines",
                            line=dict(color=COLORES[col],
                                      width=2.5 if col == "N_XYZ" else 1.4))
        fig.add_vrect(x0=inicio, x1=min(len(senal), inicio + WS) - 1,
                      fillcolor="#FFD166", opacity=0.25, line_width=0,
                      annotation_text="ventana analizada",
                      annotation_position="top left")
        fig.add_vline(x=int(senal["N_XYZ"].idxmax()), line_dash="dot",
                      line_color="#7F3C8D", annotation_text="pico",
                      annotation_position="bottom right")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10),
                          xaxis_title="Muestra", yaxis_title="Aceleración (m/s²)",
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")

        st.subheader("3. Decisión del modelo")
        prob, valores = predecir(senal, inicio, reg, modelo, scaler, feature_cols)
        pred_caida = prob >= 0.5
        acierto = pred_caida == bool(reg.es_caida)

        r1, r2, r3 = st.columns(3)
        r1.metric("El modelo dice", "🚨 CAÍDA" if pred_caida else "🙂 Actividad normal")
        r2.metric("Probabilidad de caída", f"{prob:.0%}")
        r3.metric("En realidad era", "Caída" if reg.es_caida else "Actividad normal")
        st.progress(prob)
        if acierto:
            st.success("El modelo acertó.")
        else:
            st.error("El modelo se equivocó en este caso. Ningún modelo es perfecto: "
                     "en la pestaña Resultados puedes ver con qué frecuencia falla.")
        if inicio != min(inicio_default, max_inicio):
            st.info("Moviste la ventana: el modelo se entrenó con ventanas centradas "
                    "en el pico, así que lejos de él suele ver una actividad normal.")

    st.divider()
    st.subheader("4. ¿En qué se fijó el modelo?")
    st.markdown(
        "Estas son las características que más pesan en la decisión del Random "
        "Forest. Compara el valor de esta ventana con el promedio de las caídas y "
        "de las actividades normales de WEDA-Fall.")
    top = [f for f in importancias.index if f not in ("Age", "Height", "Weight")][:8]
    tabla = pd.DataFrame({
        "Característica": [nombre_legible(f) for f in top],
        "Importancia": [importancias[f] for f in top],
        "Esta ventana": [valores[f] for f in top],
        "Promedio caídas": [medias_clase.loc[1, f] for f in top],
        "Promedio actividades": [medias_clase.loc[0, f] for f in top],
    })
    st.dataframe(
        tabla, hide_index=True, width="stretch",
        column_config={
            "Importancia": st.column_config.ProgressColumn(
                format="%.3f", min_value=0, max_value=float(importancias.max())),
            "Esta ventana": st.column_config.NumberColumn(format="%.2f"),
            "Promedio caídas": st.column_config.NumberColumn(format="%.2f"),
            "Promedio actividades": st.column_config.NumberColumn(format="%.2f"),
        })
    with st.expander("Ver las 45 variables que recibe el modelo"):
        st.dataframe(
            pd.DataFrame({"Variable": [nombre_legible(f) for f in feature_cols],
                          "Código": feature_cols,
                          "Valor": valores.values}),
            hide_index=True, width="stretch")

# ---------------------------------------------------------------- Cómo funciona
with tab_como:
    st.subheader("Del movimiento a la decisión")
    pasos = st.columns(5)
    pasos[0].markdown("**1. Sensor**\n\nAcelerómetro de muñeca: aceleración en "
                      "los ejes X, Y y Z.")
    pasos[1].markdown("**2. Ventana**\n\nSe toman 1,5 s (75 muestras) centrados en "
                      "el pico de aceleración.")
    pasos[2].markdown("**3. Características**\n\n42 estadísticas: varianza, media, "
                      "máximo, mínimo, rango y correlaciones.")
    pasos[3].markdown("**4. Normalización**\n\nSe escalan junto con edad, altura y "
                      "peso (StandardScaler).")
    pasos[4].markdown("**5. Random Forest**\n\nUn conjunto de árboles de decisión "
                      "vota: caída o actividad normal.")

    st.subheader("Las señales que se calculan")
    st.markdown(
        "- **X, Y, Z**: aceleración en cada eje.\n"
        "- **Norma euclidiana** √(X²+Y²+Z²): intensidad total del movimiento. "
        "Una caída produce un pico fuerte al impactar.\n"
        "- **Norma horizontal** √(Y²+Z²) y **norma vertical** √(X²+Z²).\n\n"
        "Para cada una se calculan varianza, media, desviación estándar, máximo, "
        "mínimo y rango (6 × 6 = 36), más 6 correlaciones entre ellas: "
        "**42 características**.")

    st.subheader("Entrenamiento")
    st.markdown(
        "- Datos de **UMAFall** y **WEDA-Fall** combinados.\n"
        "- **SMOTE** para equilibrar caídas y actividades normales.\n"
        "- 5 algoritmos comparados con validación cruzada estratificada.\n"
        "- Random Forest optimizado con **GridSearchCV** "
        "(300 combinaciones de hiperparámetros).")

    st.subheader("Importancia de todas las características")
    imp = importancias.head(15)[::-1]
    fig_imp = go.Figure(go.Bar(x=imp.values, y=[nombre_legible(f) for f in imp.index],
                               orientation="h", marker_color="#4C78A8"))
    fig_imp.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Importancia")
    st.plotly_chart(fig_imp, width="stretch")

# ---------------------------------------------------------------- Resultados
with tab_resultados:
    st.subheader("Comparación de algoritmos (F1-score)")
    comp = pd.DataFrame({
        "Algoritmo": ["Random Forest", "Decision Tree", "KNN", "Neural Network", "SVM"],
        "F1-score": [0.8909, 0.8307, 0.7739, 0.7226, 0.6793],
    })
    fig_comp = go.Figure(go.Bar(
        x=comp["F1-score"], y=comp["Algoritmo"], orientation="h",
        marker_color=["#54A24B"] + ["#BAB0AC"] * 4,
        text=comp["F1-score"].map("{:.3f}".format), textposition="outside"))
    fig_comp.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_range=[0, 1], yaxis_autorange="reversed")
    st.plotly_chart(fig_comp, width="stretch")

    imagenes = [
        ("confusion_matrix_final.png", "Matriz de confusión (validación cruzada)"),
        ("roc_curve.png", "Curva ROC"),
        ("precision_recall_curve.png", "Curva precisión-recall"),
        ("model_comparison.png", "Distribución del F1 por algoritmo"),
        ("confusion_matrix_optimized.png", "Matriz de confusión (conjunto de prueba)"),
        ("fall_types_distribution.png", "Tipos de caída en los datos"),
    ]
    for i in range(0, len(imagenes), 2):
        cols = st.columns(2)
        for col, (archivo, titulo) in zip(cols, imagenes[i:i + 2]):
            ruta = RESULTS / archivo
            if ruta.exists():
                col.markdown(f"**{titulo}**")
                col.image(str(ruta), width="stretch")

st.divider()
st.caption("Proyecto de Melissa García · Facultad de Ingeniería, Universidad EAN · "
           "Datos: UMAFall y WEDA-Fall · "
           "[Código en GitHub](https://github.com/DevMGcode/FallDetection-ML-System__WristFall__)")
