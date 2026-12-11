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
from plotly.subplots import make_subplots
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


def features_por_ventana(senal: pd.DataFrame, paso: int) -> tuple[np.ndarray, pd.DataFrame]:
    """Las mismas 42 características de calculate_features, pero calculadas para
    muchas ventanas a la vez (versión vectorizada, mismos resultados)."""
    n = len(senal)
    if n <= WS:
        return np.array([0]), pd.DataFrame([calculate_features(senal.assign(
            N_HOR=np.sqrt(senal.Y ** 2 + senal.Z ** 2),
            N_VER=np.sqrt(senal.X ** 2 + senal.Z ** 2)))])
    inicios = np.arange(0, n - WS + 1, paso)
    X, Y, Z = (senal[c].to_numpy(float) for c in ("X", "Y", "Z"))
    señales = {"X": X, "Y": Y, "Z": Z, "N_XYZ": np.sqrt(X**2 + Y**2 + Z**2),
               "N_HOR": np.sqrt(Y**2 + Z**2), "N_VER": np.sqrt(X**2 + Z**2)}
    vent = {k: np.lib.stride_tricks.sliding_window_view(v, WS)[inicios]
            for k, v in señales.items()}
    f = {}
    for c, w in vent.items():
        f[f"var_{c}"] = w.var(axis=1, ddof=1)
        f[f"mean_{c}"] = w.mean(axis=1)
        f[f"std_{c}"] = w.std(axis=1, ddof=1)
        f[f"max_{c}"] = w.max(axis=1)
        f[f"min_{c}"] = w.min(axis=1)
        f[f"range_{c}"] = f[f"max_{c}"] - f[f"min_{c}"]

    def corr(a, b):
        a = a - a.mean(axis=1, keepdims=True)
        b = b - b.mean(axis=1, keepdims=True)
        den = np.sqrt((a**2).sum(axis=1) * (b**2).sum(axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (a * b).sum(axis=1) / den
        return np.where(den == 0, 0.0, r)

    f["corr_XY"] = corr(vent["X"], vent["Y"])
    f["corr_XZ"] = corr(vent["X"], vent["Z"])
    f["corr_YZ"] = corr(vent["Y"], vent["Z"])
    f["corr_NV"] = corr(vent["N_XYZ"], vent["N_VER"])
    f["corr_NH"] = corr(vent["N_XYZ"], vent["N_HOR"])
    f["corr_HV"] = corr(vent["N_HOR"], vent["N_VER"])
    return inicios, pd.DataFrame(f).fillna(0)


@st.cache_data(max_entries=200)
def curva_alarma(ruta: str, edad: float, altura: float, peso: float):
    """Probabilidad de caída al deslizar la ventana por toda la grabación."""
    senal = cargar_senal(ruta)
    paso = max(1, (len(senal) - WS) // 250)
    inicios, feats = features_por_ventana(senal, paso)
    feats.insert(0, "Weight", peso)
    feats.insert(0, "Height", altura)
    feats.insert(0, "Age", edad)
    Xs = pd.DataFrame(scaler.transform(feats[feature_cols]), columns=feature_cols)
    return inicios, modelo.predict_proba(Xs)[:, 1]


@st.cache_data
def probabilidades_prueba() -> pd.DataFrame:
    """Probabilidad del modelo para cada grabación WEDA-Fall del conjunto de prueba."""
    prueba = catalogo[catalogo["en_prueba"]].copy()
    probs = []
    for _, r in prueba.iterrows():
        s = cargar_senal(r.ruta)
        probs.append(predecir(s, ventana_entrenamiento(s["N_XYZ"]), r, modelo,
                              scaler, feature_cols)[0])
    prueba["prob"] = probs
    return prueba


def grafica_senal(senal, inicio, inicios_curva=None, probs=None, umbral=None,
                  mostrar_pico=True, alto=360):
    filas = 2 if probs is not None else 1
    fig = make_subplots(rows=filas, cols=1, shared_xaxes=True,
                        row_heights=[0.62, 0.38][:filas] if filas == 2 else [1],
                        vertical_spacing=0.08)
    for col, nombre in [("X", "Eje X"), ("Y", "Eje Y"), ("Z", "Eje Z"),
                        ("N_XYZ", "Norma (intensidad total)")]:
        fig.add_scatter(y=senal[col], name=nombre, mode="lines", row=1, col=1,
                        line=dict(color=COLORES[col],
                                  width=2.5 if col == "N_XYZ" else 1.4))
    if inicio is not None:
        fig.add_vrect(x0=inicio, x1=min(len(senal), inicio + WS) - 1,
                      fillcolor="#FFD166", opacity=0.25, line_width=0,
                      row=1, col=1)
    if mostrar_pico:
        fig.add_vline(x=int(senal["N_XYZ"].idxmax()), line_dash="dot",
                      line_color="#7F3C8D", row=1, col=1)
    fig.update_yaxes(title_text="Aceleración (m/s²)", row=1, col=1)

    if probs is not None:
        centros = inicios_curva + WS // 2
        alarma = np.where(probs >= umbral, probs, np.nan)
        fig.add_scatter(x=centros, y=probs, mode="lines", name="Probabilidad de caída",
                        line=dict(color="#555", width=2), row=2, col=1)
        fig.add_scatter(x=centros, y=alarma, mode="lines", name="Alarma activada",
                        line=dict(color="#E45756", width=4), fill="tozeroy",
                        fillcolor="rgba(228,87,86,0.25)", row=2, col=1)
        fig.add_hline(y=umbral, line_dash="dash", line_color="#E45756", row=2, col=1,
                      annotation_text=f"umbral {umbral:.0%}",
                      annotation_position="top left")
        if inicio is not None:
            fig.add_vline(x=inicio + WS // 2, line_color="#FFB000", line_width=2,
                          row=2, col=1)
        fig.update_yaxes(title_text="P(caída)", range=[0, 1.05], tickformat=".0%",
                         row=2, col=1)
    fig.update_xaxes(title_text="Muestra", row=filas, col=1)
    fig.update_layout(height=alto, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.1))
    return fig


# --------------------------------------------------------------------------
# Interfaz
# --------------------------------------------------------------------------
st.set_page_config(page_title="Detección de Caídas · WristFall", page_icon="⌚",
                   layout="wide")

modelo = cargar_modelo()
catalogo, scaler, feature_cols, medias_clase = cargar_catalogo()
importancias = pd.Series(modelo.named_steps["model"].feature_importances_,
                         index=feature_cols).sort_values(ascending=False)

with st.sidebar:
    st.header("🎚️ Umbral de alarma")
    umbral = st.slider(
        "¿Desde qué probabilidad suena la alarma?", 0.05, 0.95, 0.50, 0.05,
        format="%.2f",
        help="El modelo da una probabilidad de caída. Si supera este umbral, el "
             "reloj avisaría. Un umbral bajo detecta más caídas pero da más falsas "
             "alarmas; uno alto, al revés.")
    st.caption(f"Alarma si P(caída) ≥ **{umbral:.0%}**. Afecta a todas las pestañas.")
    st.divider()
    st.markdown("**Cómo usar esta demo**\n\n"
                "1. 🔬 Prueba el modelo con grabaciones reales.\n"
                "2. 🎮 Compite contra el modelo.\n"
                "3. ⚖️ Ajusta el umbral y mira los errores.")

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

tab_probar, tab_reto, tab_umbral, tab_como, tab_resultados = st.tabs(
    ["🔬 Probar el modelo", "🎮 Reto: tú vs el modelo", "⚖️ Umbral y errores",
     "⚙️ Cómo funciona", "📊 Resultados"])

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
            f"Archivo: `{reg.ruta}`  \n"
            + ("✅ No se usó para entrenar" if reg.en_prueba
               else "⚠️ Se usó para entrenar el modelo"))

        with st.expander("🧓 Cambia los datos de la persona", expanded=False):
            st.caption("El modelo también recibe edad, altura y peso. Cámbialos y "
                       "mira si la decisión cambia con la misma señal.")
            edad = st.slider("Edad (años)", 18, 95, int(reg.Age), key=f"edad_{idx}")
            altura = st.slider("Altura (cm)", 140, 200, int(reg.Height),
                               key=f"altura_{idx}")
            peso = st.slider("Peso (kg)", 40.0, 130.0, float(reg.Weight), 0.5,
                             key=f"peso_{idx}")
            cambiado = (edad, altura, peso) != (int(reg.Age), int(reg.Height),
                                               float(reg.Weight))
            st.caption(f"Valores reales: {int(reg.Age)} años · {int(reg.Height)} cm · "
                       f"{reg.Weight:g} kg · sexo {reg.Gender}")
        persona = {"Age": edad, "Height": altura, "Weight": peso}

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

        modo_continuo = st.toggle(
            "📡 Modo reloj: analizar toda la grabación", value=True,
            help="Simula un reloj que revisa la señal continuamente: calcula la "
                 "probabilidad de caída para cada posición de la ventana.")
        if modo_continuo and max_inicio > 0:
            inicios_c, probs_c = curva_alarma(reg.ruta, edad, altura, peso)
            st.plotly_chart(grafica_senal(senal, inicio, inicios_c, probs_c, umbral,
                                          alto=520), width="stretch")
            n_alarma = int((probs_c >= umbral).sum())
            if n_alarma:
                st.caption(f"🔴 La alarma se activaría en {n_alarma / len(probs_c):.0%} "
                           "de las posiciones de la ventana (zona roja). La línea "
                           "naranja es la ventana que elegiste arriba.")
            else:
                st.caption("🟢 Con este umbral, la alarma no se activaría en ningún "
                           "momento de la grabación.")
        else:
            st.plotly_chart(grafica_senal(senal, inicio), width="stretch")
            st.caption("Zona amarilla: ventana analizada · línea punteada: pico de "
                       "aceleración.")

        st.subheader("3. Decisión del modelo")
        prob, valores = predecir(senal, inicio, persona, modelo, scaler, feature_cols)
        pred_caida = prob >= umbral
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
                     "en la pestaña ⚖️ Umbral y errores puedes ver con qué frecuencia "
                     "falla.")
        if inicio != min(inicio_default, max_inicio):
            st.info("Moviste la ventana: el modelo se entrenó con ventanas centradas "
                    "en el pico, así que lejos de él suele ver una actividad normal.")
        if cambiado:
            prob_real, _ = predecir(senal, inicio, reg, modelo, scaler, feature_cols)
            st.info(f"Con los datos reales de la persona la probabilidad era "
                    f"**{prob_real:.0%}**; con los que pusiste es **{prob:.0%}**.")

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
    tabla["Se parece más a"] = np.where(
        (tabla["Esta ventana"] - tabla["Promedio caídas"]).abs()
        < (tabla["Esta ventana"] - tabla["Promedio actividades"]).abs(),
        "🚨 caída", "🙂 actividad")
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

# ---------------------------------------------------------------- Reto
with tab_reto:
    st.subheader("🎮 ¿Puedes reconocer una caída mejor que el modelo?")
    st.markdown(
        "Te mostramos la señal de una grabación que el modelo **nunca vio**, sin "
        "decirte qué actividad es. Decide si fue una caída y compara tu respuesta "
        "con la del modelo.")

    prueba_df = probabilidades_prueba()
    ss = st.session_state
    ss.setdefault("reto_puntos", {"tu": 0, "modelo": 0, "rondas": 0})
    if "reto_idx" not in ss:
        ss["reto_idx"] = int(np.random.choice(prueba_df.index))
        ss["reto_respuesta"] = None

    def nueva_ronda():
        ss["reto_idx"] = int(np.random.choice(prueba_df.index))
        ss["reto_respuesta"] = None

    def responder(es_caida: bool):
        r = prueba_df.loc[ss["reto_idx"]]
        ss["reto_respuesta"] = es_caida
        ss["reto_puntos"]["rondas"] += 1
        ss["reto_puntos"]["tu"] += int(es_caida == bool(r.es_caida))
        ss["reto_puntos"]["modelo"] += int((r.prob >= umbral) == bool(r.es_caida))

    def reiniciar():
        ss["reto_puntos"] = {"tu": 0, "modelo": 0, "rondas": 0}
        nueva_ronda()

    pts = ss["reto_puntos"]
    m1, m2, m3 = st.columns(3)
    m1.metric("🧑 Tus aciertos", f"{pts['tu']} / {pts['rondas']}")
    m2.metric("🤖 Aciertos del modelo", f"{pts['modelo']} / {pts['rondas']}")
    m3.metric("Rondas", pts["rondas"])

    r = prueba_df.loc[ss["reto_idx"]]
    senal_reto = cargar_senal(r.ruta)
    respondido = ss["reto_respuesta"] is not None
    st.plotly_chart(grafica_senal(senal_reto, None, mostrar_pico=False, alto=320),
                    width="stretch", key="grafica_reto")
    st.caption("Pista: en una caída suele haber un pico fuerte de intensidad "
               "(línea morada) seguido de poco movimiento.")

    if not respondido:
        b1, b2 = st.columns(2)
        b1.button("🚨 Fue una caída", on_click=responder, args=(True,),
                  width="stretch", type="primary")
        b2.button("🙂 Fue una actividad normal", on_click=responder, args=(False,),
                  width="stretch")
    else:
        tu_ok = ss["reto_respuesta"] == bool(r.es_caida)
        mod_caida = r.prob >= umbral
        mod_ok = mod_caida == bool(r.es_caida)
        a, b, c = st.columns(3)
        a.metric("Era", f"{'🚨 Caída' if r.es_caida else '🙂 Normal'}", r.actividad,
                 delta_color="off")
        b.metric("Tú dijiste", "Caída" if ss["reto_respuesta"] else "Normal",
                 "✔ acierto" if tu_ok else "✘ fallo",
                 delta_color="normal" if tu_ok else "inverse")
        c.metric("El modelo dijo", f"{'Caída' if mod_caida else 'Normal'} ({r.prob:.0%})",
                 "✔ acierto" if mod_ok else "✘ fallo",
                 delta_color="normal" if mod_ok else "inverse")
        st.button("➡️ Siguiente grabación", on_click=nueva_ronda, type="primary")
    st.button("↺ Reiniciar marcador", on_click=reiniciar)

# ---------------------------------------------------------------- Umbral
with tab_umbral:
    st.subheader("⚖️ Falsas alarmas vs. caídas no detectadas")
    st.markdown(
        "Un detector de caídas puede equivocarse de dos formas: **avisar sin que "
        "haya caída** (falsa alarma) o **no avisar cuando sí la hubo** (caída "
        "perdida). Mueve el **umbral** en la barra lateral y mira cómo cambian los "
        f"errores sobre las **{len(probabilidades_prueba())} grabaciones de "
        "WEDA-Fall** que el modelo nunca vio.")
    pdf = probabilidades_prueba()
    y = pdf["es_caida"].to_numpy()
    p = pdf["prob"].to_numpy()
    pred = p >= umbral
    vp, fn = int((pred & y).sum()), int((~pred & y).sum())
    fp, vn = int((pred & ~y).sum()), int((~pred & ~y).sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exactitud", f"{(vp + vn) / len(y):.0%}")
    k2.metric("Caídas detectadas", f"{vp / max(1, vp + fn):.0%}",
              help="Sensibilidad: de todas las caídas reales, cuántas detectó.")
    k3.metric("Caídas perdidas", fn, help="Caídas reales que el modelo no detectó.")
    k4.metric("Falsas alarmas", fp, help="Actividades normales que marcó como caída.")

    izq_u, der_u = st.columns(2, gap="large")
    with izq_u:
        st.markdown(f"**Matriz de confusión con umbral {umbral:.0%}**")
        cm = go.Figure(go.Heatmap(
            z=[[vn, fp], [fn, vp]],
            x=["Dijo: normal", "Dijo: caída"], y=["Era: normal", "Era: caída"],
            text=[[f"{vn}<br>bien", f"{fp}<br>falsas alarmas"],
                  [f"{fn}<br>caídas perdidas", f"{vp}<br>bien"]],
            texttemplate="%{text}", textfont=dict(size=16),
            colorscale=[[0, "#F2F2F2"], [1, "#4C78A8"]], showscale=False))
        cm.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                         yaxis_autorange="reversed")
        st.plotly_chart(cm, width="stretch")
    with der_u:
        st.markdown("**Cómo cambia todo con el umbral**")
        umbrales = np.linspace(0.05, 0.95, 19)
        sens = [((p >= t) & y).sum() / max(1, y.sum()) for t in umbrales]
        fa = [((p >= t) & ~y).sum() for t in umbrales]
        cu = make_subplots(specs=[[{"secondary_y": True}]])
        cu.add_scatter(x=umbrales, y=sens, name="Caídas detectadas (%)",
                       line=dict(color="#54A24B", width=3))
        cu.add_scatter(x=umbrales, y=fa, name="Falsas alarmas (n.º)",
                       line=dict(color="#E45756", width=3), secondary_y=True)
        cu.add_vline(x=umbral, line_dash="dash", line_color="#333")
        cu.update_xaxes(title_text="Umbral", tickformat=".0%")
        cu.update_yaxes(title_text="Caídas detectadas", tickformat=".0%",
                        range=[0, 1.05], secondary_y=False)
        cu.update_yaxes(title_text="Falsas alarmas", secondary_y=True)
        cu.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                         legend=dict(orientation="h", y=1.15))
        st.plotly_chart(cu, width="stretch")

    st.info("Para personas mayores que viven solas suele preferirse un umbral bajo: "
            "es mejor una falsa alarma que una caída sin atender.")
    st.caption("Esta pestaña usa solo las grabaciones de prueba de WEDA-Fall, por eso "
               "la exactitud puede diferir un poco del 92,55 % del proyecto completo.")
    with st.expander("Ver las grabaciones en las que se equivoca"):
        err = pdf[pred != y][["actividad", "sujeto", "repeticion", "prob", "es_caida"]]
        err = err.rename(columns={"actividad": "Actividad", "sujeto": "Persona",
                                  "repeticion": "Intento", "prob": "P(caída)",
                                  "es_caida": "Era caída"})
        st.dataframe(err.sort_values("P(caída)"), hide_index=True, width="stretch",
                     column_config={"P(caída)": st.column_config.ProgressColumn(
                         format="%.2f", min_value=0, max_value=1)})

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

    st.subheader("Compara dos actividades")
    st.caption("Elige dos actividades y mira cómo se diferencia su señal en la "
               "ventana que analiza el modelo.")
    acts = sorted(catalogo["actividad"].unique())
    ca, cb = st.columns(2)
    act_a = ca.selectbox("Actividad A", acts, index=acts.index("Caída hacia adelante"))
    act_b = cb.selectbox("Actividad B", acts, index=acts.index("Caminar"))
    comp_fig = go.Figure()
    for act, color in [(act_a, "#E45756"), (act_b, "#4C78A8")]:
        muestras = catalogo[catalogo["actividad"] == act].head(12)
        for j, (_, rr) in enumerate(muestras.iterrows()):
            s = cargar_senal(rr.ruta)
            i0 = ventana_entrenamiento(s["N_XYZ"])
            comp_fig.add_scatter(
                y=s["N_XYZ"].iloc[i0:i0 + WS].to_numpy(), mode="lines",
                line=dict(color=color, width=1.2), opacity=0.55,
                name=act, legendgroup=act, showlegend=j == 0)
    comp_fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                           xaxis_title="Muestra dentro de la ventana",
                           yaxis_title="Intensidad total (m/s²)",
                           legend=dict(orientation="h", y=1.1))
    st.plotly_chart(comp_fig, width="stretch")

    st.subheader("Importancia de las características")
    imp = importancias.head(15)[::-1]
    fig_imp = go.Figure(go.Bar(x=imp.values, y=[nombre_legible(f) for f in imp.index],
                               orientation="h", marker_color="#4C78A8"))
    fig_imp.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Importancia")
    st.plotly_chart(fig_imp, width="stretch")

    st.subheader("Entrenamiento")
    st.markdown(
        "- Datos de **UMAFall** y **WEDA-Fall** combinados.\n"
        "- **SMOTE** para equilibrar caídas y actividades normales.\n"
        "- 5 algoritmos comparados con validación cruzada estratificada.\n"
        "- Random Forest optimizado con **GridSearchCV** "
        "(108 combinaciones de hiperparámetros × 5 particiones).")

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
