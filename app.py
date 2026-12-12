"""Demo interactiva del Sistema de Detección de Caídas (WristFall).

Recorrido guiado, pensado para personas sin experiencia en Machine Learning,
que permite usar el Random Forest optimizado del proyecto sin instalar nada.

La extracción de características y el preprocesamiento reproducen exactamente
los scripts del repositorio (que no se modifican):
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
from plotly.subplots import make_subplots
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
    "forwardFall": ("Caída hacia adelante", "🤸"),
    "backwardFall": ("Caída hacia atrás", "🔙"),
    "lateralFall": ("Caída lateral", "↔️"),
    "Walking": ("Caminar", "🚶"),
    "Jogging": ("Trotar", "🏃"),
    "GoUpstairs": ("Subir escaleras", "🪜"),
    "Sitting": ("Sentarse", "🪑"),
    "Bending": ("Agacharse", "🙇"),
    "Hopping": ("Saltar", "🦘"),
    "Aplausing": ("Aplaudir", "👏"),
    "OpeningDoor": ("Abrir una puerta", "🚪"),
}

NOMBRES_FEATURES = {
    "var": "Varianza", "mean": "Media", "std": "Desv. estándar",
    "max": "Máximo", "min": "Mínimo", "range": "Rango", "corr": "Correlación",
}
NOMBRES_SENALES = {
    "X": "eje X", "Y": "eje Y", "Z": "eje Z", "N_XYZ": "intensidad total",
    "N_HOR": "norma horizontal", "N_VER": "norma vertical",
    "XY": "X-Y", "XZ": "X-Z", "YZ": "Y-Z", "NV": "intensidad-vertical",
    "NH": "intensidad-horizontal", "HV": "horizontal-vertical",
}

# Características explicadas con palabras sencillas (paso 3 de "Cómo decide")
FEATURES_SENCILLAS = [
    ("max_N_XYZ", "💥 Golpe más fuerte",
     "La intensidad máxima del movimiento. Una caída termina en un impacto."),
    ("range_N_XYZ", "📈 Cambio brusco",
     "Diferencia entre el momento más suave y el más fuerte."),
    ("std_Z", "〰️ Agitación del eje Z",
     "Cuánto varía la aceleración en el eje Z. Es la variable más importante "
     "para el modelo."),
    ("range_Z", "↕️ Recorrido del eje Z",
     "Distancia entre el valor más alto y el más bajo del eje Z."),
    ("var_Y", "〰️ Agitación del eje Y",
     "Cuánto varía la aceleración en el eje Y."),
]

AZUL, AZUL_OSCURO = "#1F6FB2", "#0F2A4A"
ROJO, VERDE, AMBAR = "#E4572E", "#2E9E6B", "#F2A541"
COLORES = {"X": "#5B8FF9", "Y": "#F6903D", "Z": "#61C9A8", "N_XYZ": "#6C3FC5"}

CSS = f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1250px;}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
.hero {{
  background: linear-gradient(120deg, {AZUL_OSCURO} 0%, {AZUL} 60%, #3FA7D6 100%);
  color: white; padding: 2.2rem 2.4rem; border-radius: 22px; margin-bottom: 1.2rem;
  box-shadow: 0 12px 30px rgba(15,42,74,.18);
}}
.hero h1 {{color: white; font-size: 2.3rem; margin: 0 0 .4rem 0; padding: 0;}}
.hero p {{font-size: 1.12rem; opacity: .93; margin: 0; max-width: 820px;}}
.hero .chips {{margin-top: 1.1rem;}}
.chip {{display: inline-block; background: rgba(255,255,255,.16);
  border: 1px solid rgba(255,255,255,.28); padding: .32rem .8rem;
  border-radius: 999px; margin: .2rem .35rem .2rem 0; font-size: .92rem;}}
.card {{background: white; border: 1px solid #E5EAF2; border-radius: 18px;
  padding: 1.2rem 1.3rem; height: 100%; box-shadow: 0 4px 14px rgba(15,42,74,.05);}}
.card h4 {{margin: .2rem 0 .45rem 0; font-size: 1.08rem; color: {AZUL_OSCURO};}}
.card p {{margin: 0; color: #4A5B6E; font-size: .96rem; line-height: 1.45;}}
.card .icono {{font-size: 1.9rem;}}
.paso {{display: inline-flex; align-items: center; gap: .55rem; font-weight: 700;
  color: {AZUL_OSCURO}; font-size: 1.18rem; margin: .4rem 0 .5rem 0;}}
.paso .num {{background: {AZUL}; color: white; border-radius: 999px; width: 1.8rem;
  height: 1.8rem; display: inline-flex; align-items: center; justify-content: center;
  font-size: .95rem;}}
.tip {{background: #F1F6FD; border-left: 4px solid {AZUL}; border-radius: 10px;
  padding: .75rem 1rem; color: #2B3D52; font-size: .95rem; margin: .5rem 0 .8rem 0;}}
.resultado {{border-radius: 20px; padding: 1.3rem 1.5rem; color: white;
  box-shadow: 0 10px 24px rgba(0,0,0,.12);}}
.resultado.caida {{background: linear-gradient(135deg, #C0392B, {ROJO});}}
.resultado.normal {{background: linear-gradient(135deg, #1E7F55, {VERDE});}}
.resultado .etq {{font-size: .85rem; text-transform: uppercase; letter-spacing: .08em;
  opacity: .85;}}
.resultado .valor {{font-size: 2rem; font-weight: 800; margin: .15rem 0 .35rem 0;}}
.resultado .detalle {{font-size: 1rem; opacity: .95;}}
.veredicto {{border-radius: 14px; padding: .7rem 1rem; font-weight: 600;
  margin-top: .7rem;}}
.veredicto.ok {{background: #E7F6EF; color: #1E7F55;}}
.veredicto.mal {{background: #FDECE8; color: #B03A22;}}
.persona {{background: #F7F9FC; border-radius: 14px; padding: .8rem 1rem;
  font-size: .93rem; color: #3A4B5E; border: 1px solid #E5EAF2;}}
.glosario dt {{font-weight: 700; color: {AZUL_OSCURO}; margin-top: .8rem;}}
.glosario dd {{margin: .15rem 0 0 0; color: #4A5B6E;}}
div[data-testid="stMetric"] {{background: #F7F9FC; border: 1px solid #E5EAF2;
  border-radius: 14px; padding: .7rem .9rem;}}
button[data-baseweb="tab"] p {{font-size: 1.02rem; font-weight: 600;}}
.pie {{text-align: center; color: #7A8899; font-size: .88rem; margin-top: 1rem;}}
</style>
"""


def nombre_legible(feat: str) -> str:
    if feat in ("Age", "Height", "Weight"):
        return {"Age": "Edad", "Height": "Altura", "Weight": "Peso"}[feat]
    stat, _, senal = feat.partition("_")
    return f"{NOMBRES_FEATURES.get(stat, stat)} · {NOMBRES_SENALES.get(senal, senal)}"


def paso(num, texto):
    st.markdown(f'<div class="paso"><span class="num">{num}</span>{texto}</div>',
                unsafe_allow_html=True)


def tip(texto):
    st.markdown(f'<div class="tip">💡 {texto}</div>', unsafe_allow_html=True)


def tarjeta(icono, titulo, texto):
    st.markdown(f'<div class="card"><div class="icono">{icono}</div>'
                f'<h4>{titulo}</h4><p>{texto}</p></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Lógica copiada de los scripts del proyecto (sin cambios)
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
    info = cat["Description_of_movement"].map(ACTIVIDADES)
    cat["actividad"] = info.str[0].fillna(cat["Description_of_movement"])
    cat["emoji"] = info.str[1].fillna("•")
    cat["en_prueba"] = cat["FileName"].isin(test_files)
    partes = cat["ruta"].str.split("/").str[-1].str.split("_")
    cat["sujeto"] = partes.str[1]
    cat["repeticion"] = partes.str[2]
    return (cat.reset_index(drop=True), scaler, feature_cols, medias_clase,
            {"uma": len(uma), "weda": len(weda), "total": len(df)})


@st.cache_data
def cargar_senal(ruta: str) -> pd.DataFrame:
    d = pd.read_csv(WEDA_DIR / ruta)[["accel_x_list", "accel_y_list", "accel_z_list"]]
    d.columns = ["X", "Y", "Z"]
    d["N_XYZ"] = np.sqrt(d["X"] ** 2 + d["Y"] ** 2 + d["Z"] ** 2)
    return d


def preparar(senal, inicio, persona):
    """Ventana -> 42 características + edad, altura, peso -> fila escalada."""
    w = senal.iloc[inicio:min(len(senal), inicio + WS)].copy()
    w["N_HOR"] = np.sqrt(w["Y"] ** 2 + w["Z"] ** 2)
    w["N_VER"] = np.sqrt(w["X"] ** 2 + w["Z"] ** 2)
    feats = calculate_features(w)
    fila = {"Age": persona["Age"], "Height": persona["Height"],
            "Weight": persona["Weight"], **feats}
    X = pd.DataFrame([fila])[feature_cols]
    Xs = pd.DataFrame(scaler.transform(X), columns=feature_cols)
    return X.iloc[0], Xs


def predecir(senal, inicio, persona):
    valores, Xs = preparar(senal, inicio, persona)
    return float(modelo.predict_proba(Xs)[0, 1]), valores


def votos_arboles(senal, inicio, persona) -> np.ndarray:
    """Probabilidad de caída que da cada árbol del bosque por separado."""
    _, Xs = preparar(senal, inicio, persona)
    arboles = modelo.named_steps["model"].estimators_
    return np.array([a.predict_proba(Xs.to_numpy())[0, 1] for a in arboles])


def features_por_ventana(senal: pd.DataFrame, paso_: int):
    """Las mismas 42 características de calculate_features, calculadas para
    muchas ventanas a la vez (versión vectorizada, mismos resultados)."""
    n = len(senal)
    inicios = np.arange(0, n - WS + 1, paso_)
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
    paso_ = max(1, (len(senal) - WS) // 250)
    inicios, feats = features_por_ventana(senal, paso_)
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
        probs.append(predecir(s, ventana_entrenamiento(s["N_XYZ"]), r)[0])
    prueba["prob"] = probs
    return prueba


# --------------------------------------------------------------------------
# Gráficas
# --------------------------------------------------------------------------
def layout_base(fig, alto, **kw):
    fig.update_layout(height=alto, margin=dict(l=10, r=10, t=36, b=10),
                      plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family="Source Sans Pro, sans-serif", size=13),
                      legend=dict(orientation="h", y=1.12, x=0), **kw)
    fig.update_xaxes(showgrid=True, gridcolor="#EEF2F7", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#EEF2F7", zeroline=False)
    return fig


def grafica_senal(senal, inicio=None, ejes=False, marcar_golpe=True, alto=340,
                  curva=None, umbral=0.5):
    filas = 2 if curva is not None else 1
    fig = make_subplots(rows=filas, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.4] if filas == 2 else [1],
                        vertical_spacing=0.1)
    if ejes:
        for col, nombre in [("X", "Eje X"), ("Y", "Eje Y"), ("Z", "Eje Z")]:
            fig.add_scatter(y=senal[col], name=nombre, mode="lines", row=1, col=1,
                            line=dict(color=COLORES[col], width=1.3))
    fig.add_scatter(y=senal["N_XYZ"], name="Intensidad total del movimiento",
                    mode="lines", row=1, col=1,
                    line=dict(color=COLORES["N_XYZ"], width=2.6))
    if inicio is not None:
        fin = min(len(senal), inicio + WS) - 1
        fig.add_vrect(x0=inicio, x1=fin, fillcolor=AMBAR, opacity=0.18,
                      line_width=0, row=1, col=1)
        fig.add_annotation(x=(inicio + fin) / 2, y=0.02, yref="y domain",
                           text="🟨 lo que analiza el modelo (1,5 s)",
                           showarrow=False, font=dict(color="#A86A00", size=12),
                           yanchor="bottom", bgcolor="rgba(255,255,255,.8)")
    if marcar_golpe:
        pico = int(senal["N_XYZ"].idxmax())
        fig.add_annotation(x=pico, y=float(senal["N_XYZ"].max()), xref="x", yref="y",
                           text="💥 movimiento más fuerte", showarrow=True,
                           arrowhead=2, ax=60, ay=-30, font=dict(size=12),
                           bgcolor="rgba(255,255,255,.85)")
    fig.update_yaxes(title_text="Aceleración (m/s²)", row=1, col=1)

    if curva is not None:
        inicios_c, probs = curva
        centros = inicios_c + WS // 2
        fig.add_scatter(x=centros, y=probs, mode="lines", name="Probabilidad de caída",
                        line=dict(color="#56657A", width=2), row=2, col=1)
        fig.add_scatter(x=centros, y=np.where(probs >= umbral, probs, np.nan),
                        mode="lines", name="🔔 Alarma sonando",
                        line=dict(color=ROJO, width=4), fill="tozeroy",
                        fillcolor="rgba(228,87,46,.2)", row=2, col=1)
        fig.add_hline(y=umbral, line_dash="dash", line_color=ROJO, row=2, col=1)
        if inicio is not None:
            fig.add_vline(x=inicio + WS // 2, line_color=AMBAR, line_width=2,
                          row=2, col=1)
        fig.update_yaxes(title_text="¿Caída?", range=[0, 1.05], tickformat=".0%",
                         row=2, col=1)
    fig.update_xaxes(title_text="Tiempo (muestras)", row=filas, col=1)
    return layout_base(fig, alto)


def medidor(prob, umbral):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100,
        number=dict(suffix=" %", valueformat=".0f", font=dict(size=40)),
        title=dict(text="Probabilidad de caída", font=dict(size=15)),
        gauge=dict(
            axis=dict(range=[0, 100], ticksuffix="%"),
            bar=dict(color=ROJO if prob >= umbral else VERDE, thickness=0.3),
            steps=[dict(range=[0, umbral * 100], color="#E7F6EF"),
                   dict(range=[umbral * 100, 100], color="#FDECE8")],
            threshold=dict(line=dict(color="#333", width=3), thickness=0.85,
                           value=umbral * 100))))
    fig.update_layout(height=230, margin=dict(l=25, r=25, t=50, b=5))
    return fig


def grafica_votos(votos):
    n = len(votos)
    cols = 20
    orden = np.argsort(-votos)
    xs = np.arange(n) % cols
    ys = -(np.arange(n) // cols)
    colores = [ROJO if votos[i] >= 0.5 else VERDE for i in orden]
    texto = [f"Árbol {i + 1}: {votos[i]:.0%} caída" for i in orden]
    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode="text+markers", text=["🌳"] * n,
        textfont=dict(size=16), marker=dict(size=30, color=colores, opacity=.3,
                                            symbol="square"),
        hovertext=texto, hoverinfo="text"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=60 + 38 * int(np.ceil(n / cols)),
                      margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="white",
                      showlegend=False)
    return fig


# --------------------------------------------------------------------------
# Página
# --------------------------------------------------------------------------
st.set_page_config(page_title="Detección de Caídas con IA · WristFall",
                   page_icon="⌚", layout="wide", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

modelo = cargar_modelo()
catalogo, scaler, feature_cols, medias_clase, conteos = cargar_catalogo()
importancias = pd.Series(modelo.named_steps["model"].feature_importances_,
                         index=feature_cols).sort_values(ascending=False)
N_ARBOLES = len(modelo.named_steps["model"].estimators_)
ss = st.session_state
ss.setdefault("umbral", 0.5)
umbral = ss["umbral"]

st.markdown(f"""
<div class="hero">
  <h1>⌚ ¿Se cayó o solo se movió?</h1>
  <p>Un sistema de <b>inteligencia artificial</b> que reconoce caídas usando solo el
  movimiento de la muñeca, como lo mediría un reloj inteligente. Aquí puedes probarlo
  con grabaciones reales, sin instalar nada y sin saber programar.</p>
  <div class="chips">
    <span class="chip">🎯 Exactitud 92,55 %</span>
    <span class="chip">📊 ROC-AUC 97,41 %</span>
    <span class="chip">🌳 Random Forest ({N_ARBOLES} árboles)</span>
    <span class="chip">🗂️ {conteos['total']} grabaciones en total</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab_inicio, tab_probar, tab_como, tab_reto, tab_calidad, tab_glosario = st.tabs([
    "🏠 Empieza aquí", "🔬 Pruébalo tú", "🧠 Cómo decide", "🎮 Reto",
    "📈 ¿Qué tan bueno es?", "📖 Glosario"])

# ======================================================================== INICIO
with tab_inicio:
    st.markdown("### ¿De qué trata este proyecto?")
    a, b, c = st.columns(3, gap="medium")
    with a:
        tarjeta("🧓", "El problema",
                "Las caídas son una de las principales causas de lesiones en adultos "
                "mayores. Si nadie se entera a tiempo, las consecuencias empeoran.")
    with b:
        tarjeta("⌚", "La idea",
                "Un reloj o pulsera tiene un <b>acelerómetro</b>: un sensor que mide "
                "cómo se mueve la muñeca en tres direcciones (X, Y y Z).")
    with c:
        tarjeta("🤖", "La solución",
                "Un modelo de <b>Machine Learning</b> aprendió, con cientos de "
                "ejemplos, a distinguir una caída de actividades normales como "
                "caminar o sentarse.")

    st.markdown("### ¿Cómo funciona, en 4 pasos?")
    p1, p2, p3, p4 = st.columns(4, gap="medium")
    with p1:
        tarjeta("📡", "1 · Medir",
                "El sensor registra la aceleración de la muñeca muchas veces por "
                "segundo.")
    with p2:
        tarjeta("✂️", "2 · Recortar",
                "Se toman 1,5 segundos alrededor del movimiento más fuerte.")
    with p3:
        tarjeta("🧮", "3 · Resumir",
                "Esos datos se resumen en 42 números: qué tan fuerte, qué tan "
                "brusco, qué tan agitado fue el movimiento…")
    with p4:
        tarjeta("🌳", "4 · Decidir",
                f"{N_ARBOLES} árboles de decisión votan. Si la mayoría dice "
                "«caída», suena la alarma.")

    st.markdown("### ¿Qué puedes hacer en esta página?")
    g1, g2, g3, g4 = st.columns(4, gap="medium")
    with g1:
        tarjeta("🔬", "Pruébalo tú",
                "Elige un movimiento real y mira qué responde el sistema.")
    with g2:
        tarjeta("🧠", "Cómo decide",
                "Recorre paso a paso lo que pasa dentro del modelo.")
    with g3:
        tarjeta("🎮", "Reto",
                "Intenta reconocer caídas tú mismo y compite contra la IA.")
    with g4:
        tarjeta("📈", "¿Qué tan bueno es?",
                "Descubre cuándo acierta, cuándo falla y por qué.")
    st.write("")
    tip("Empieza por la pestaña <b>🔬 Pruébalo tú</b>, arriba. Si encuentras una "
        "palabra que no conoces, búscala en el <b>📖 Glosario</b>.")

    with st.expander("🗂️ ¿De dónde salen los datos?"):
        st.markdown(
            f"- **UMAFall** (Universidad de Málaga): {conteos['uma']} grabaciones.\n"
            f"- **WEDA-Fall**: {conteos['weda']} grabaciones de un reloj en la "
            "muñeca, de personas entre 20 y 95 años.\n\n"
            "Voluntarios simularon caídas (hacia adelante, hacia atrás y de lado) "
            "y realizaron actividades cotidianas. Las grabaciones que puedes probar "
            "en esta página son las de WEDA-Fall.")

# ======================================================================== PROBAR
with tab_probar:
    izq, der = st.columns([1, 1.9], gap="large")

    with izq:
        paso(1, "Elige un movimiento")
        tipo = st.segmented_control(
            "¿Qué quieres probar?", ["🚨 Caídas", "🚶 Actividades cotidianas"],
            default="🚨 Caídas", key="tipo") or "🚨 Caídas"
        es_caida_sel = tipo.startswith("🚨")
        base = catalogo[catalogo["es_caida"] == es_caida_sel]
        solo_prueba = st.toggle(
            "Usar solo grabaciones que el modelo nunca vio", value=True,
            help="El 20 % de los datos se guardó aparte y no se usó para entrenar. "
                 "Así la prueba es justa, como un examen con preguntas nuevas.")
        if solo_prueba:
            base = base[base["en_prueba"]]
        acts = (base.drop_duplicates("actividad").sort_values("actividad")
                [["actividad", "emoji"]])
        etq_act = {r.actividad: f"{r.emoji} {r.actividad}" for r in acts.itertuples()}
        if ss.get("actividad") not in etq_act:
            ss["actividad"] = next(iter(etq_act))
        actividad = st.pills("Movimiento", list(etq_act), format_func=etq_act.get,
                             key="actividad") or next(iter(etq_act))
        sub = base[base["actividad"] == actividad].sort_values(["sujeto", "repeticion"])
        etiquetas = {i: f"Persona {r.sujeto[1:]} · intento {r.repeticion[1:]}"
                     for i, r in sub.iterrows()}
        opciones = list(etiquetas)
        if ss.get("grabacion") not in opciones:
            ss["grabacion"] = opciones[0]

        def elegir_al_azar():
            ss["grabacion"] = int(np.random.choice(opciones))

        idx = st.selectbox(f"Grabación ({len(opciones)} disponibles)", opciones,
                           format_func=etiquetas.get, key="grabacion")
        st.button("🎲 Probar otra al azar", on_click=elegir_al_azar, width="stretch")
        reg = catalogo.loc[idx]
        ss["reg_idx"] = idx

        edad = int(ss.get(f"edad_{idx}", int(reg.Age)))
        altura = int(ss.get(f"altura_{idx}", int(reg.Height)))
        peso = float(ss.get(f"peso_{idx}", float(reg.Weight)))
        persona = {"Age": edad, "Height": altura, "Weight": peso}
        st.markdown(
            f'<div class="persona">👤 <b>Persona de la grabación</b><br>'
            f'{int(reg.Age)} años · {int(reg.Height)} cm · {reg.Weight:g} kg · '
            f'{"hombre" if reg.Gender == "M" else "mujer"}<br>'
            + ("✅ El modelo nunca vio esta grabación" if reg.en_prueba
               else "⚠️ El modelo usó esta grabación para aprender")
            + "</div>", unsafe_allow_html=True)

    senal = cargar_senal(reg.ruta)
    max_inicio = max(0, len(senal) - WS)
    inicio_default = min(ventana_entrenamiento(senal["N_XYZ"]), max_inicio)
    inicio = int(ss.get(f"ventana_{idx}", inicio_default))
    prob, valores = predecir(senal, inicio, persona)
    pred_caida = prob >= umbral

    with der:
        paso(2, "Esto responde el sistema")
        r1, r2 = st.columns([1.15, 1])
        with r1:
            clase = "caida" if pred_caida else "normal"
            titulo = "🚨 ¡Caída detectada!" if pred_caida else "🙂 Todo normal"
            detalle = ("El reloj enviaría una alerta." if pred_caida
                       else "El reloj no haría nada.")
            st.markdown(
                f'<div class="resultado {clase}"><div class="etq">El sistema dice</div>'
                f'<div class="valor">{titulo}</div><div class="detalle">{detalle}<br>'
                f'Lo que pasó en realidad: <b>{reg.emoji} {reg.actividad}</b></div></div>',
                unsafe_allow_html=True)
            if pred_caida == bool(reg.es_caida):
                st.markdown('<div class="veredicto ok">✔ El sistema acertó</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="veredicto mal">✘ El sistema se equivocó. Ningún modelo '
                    'es perfecto: mira cuánto falla en «📈 ¿Qué tan bueno es?».</div>',
                    unsafe_allow_html=True)
        with r2:
            st.plotly_chart(medidor(prob, umbral), width="stretch",
                            config={"displayModeBar": False})
            st.caption(f"La aguja negra es el umbral ({umbral:.0%}): por encima, "
                       "suena la alarma.")

        paso(3, "Mira el movimiento")
        ver_ejes = st.toggle("Mostrar también los ejes X, Y, Z", value=False)
        st.plotly_chart(grafica_senal(senal, inicio, ejes=ver_ejes), width="stretch")
        tip("La línea morada es la <b>intensidad total</b> del movimiento. En una caída "
            "suele verse un pico alto (el golpe) seguido de calma. La zona amarilla "
            "son los 1,5 segundos que el modelo analiza.")

    st.divider()
    paso(4, "🧪 Experimenta: cambia algo y mira qué pasa")
    st.caption("Cada experimento responde una pregunta. El resultado se actualiza aquí "
               "y en el paso 2.")
    st.markdown(
        f'<div class="veredicto {"mal" if pred_caida else "ok"}" style="display:inline-block">'
        f'Ahora el sistema dice: {"🚨 caída" if pred_caida else "🙂 normal"} · '
        f'{prob:.0%} de probabilidad</div>', unsafe_allow_html=True)
    e1, e2, e3 = st.tabs(["⏱️ ¿Y si miro otro momento?", "📡 ¿Cuándo sonaría la alarma?",
                          "👤 ¿Importa quién es la persona?"])
    with e1:
        if max_inicio > 0:
            clave_v = f"ventana_{idx}"
            ss.setdefault(clave_v, inicio_default)
            st.slider("Mueve la zona amarilla por la grabación", 0, max_inicio,
                      key=clave_v,
                      help="El modelo se entrenó con la ventana centrada en el "
                           "movimiento más fuerte.")
            st.button("↺ Volver al movimiento más fuerte",
                      on_click=lambda k=clave_v, v=inicio_default: ss.__setitem__(k, v))
            if inicio != inicio_default:
                if pred_caida:
                    tip(f"El modelo mira otro momento y todavía dice <b>{prob:.0%}</b>: "
                        "la zona amarilla aún incluye parte del movimiento fuerte. "
                        "Aléjala más del golpe si la grabación lo permite.")
                else:
                    tip(f"El modelo mira otro momento y ahora dice <b>{prob:.0%}</b>. "
                        "Lejos del golpe, una caída se parece a estar quieto, así que "
                        "el modelo dice «normal». Por eso se analiza el momento más "
                        "fuerte.")
            else:
                tip("Mueve la zona amarilla lejos del golpe y mira cómo cambia la "
                    "probabilidad arriba.")
        else:
            st.info("Esta grabación dura justo 1,5 segundos: no hay otro momento que "
                    "mirar. Prueba con otra grabación.")
    with e2:
        st.markdown("Un reloj real no sabe cuándo ocurre el golpe: revisa la señal "
                    "**todo el tiempo**. Aquí simulamos eso.")
        if max_inicio > 0:
            curva = curva_alarma(reg.ruta, edad, altura, peso)
            st.plotly_chart(grafica_senal(senal, inicio, alto=470, curva=curva,
                                          umbral=umbral), width="stretch")
            frac = float((curva[1] >= umbral).mean())
            if frac:
                tip(f"🔔 La alarma sonaría durante el <b>{frac:.0%}</b> de la grabación "
                    "(zona roja abajo): justo cuando la ventana pasa por el golpe.")
            else:
                tip("🟢 La alarma no sonaría en ningún momento de esta grabación.")
        else:
            st.info("Esta grabación es demasiado corta para simular el reloj.")
    with e3:
        st.markdown("El modelo también recibe **edad, altura y peso**. Cámbialos con la "
                    "misma señal y mira si cambia la decisión.")
        for clave, val in [(f"edad_{idx}", int(reg.Age)),
                           (f"altura_{idx}", int(reg.Height)),
                           (f"peso_{idx}", float(reg.Weight))]:
            ss.setdefault(clave, val)
        q1, q2, q3 = st.columns(3)
        q1.slider("Edad (años)", 18, 95, key=f"edad_{idx}")
        q2.slider("Altura (cm)", 140, 200, key=f"altura_{idx}")
        q3.slider("Peso (kg)", 40.0, 130.0, step=0.5, key=f"peso_{idx}")
        if (edad, altura, peso) != (int(reg.Age), int(reg.Height), float(reg.Weight)):
            prob_real, _ = predecir(senal, inicio, reg)
            tip(f"Con los datos reales: <b>{prob_real:.0%}</b>. Con los tuyos: "
                f"<b>{prob:.0%}</b>.")

# ======================================================================== CÓMO DECIDE
with tab_como:
    reg_c = catalogo.loc[ss.get("reg_idx", 0)]
    senal_c = cargar_senal(reg_c.ruta)
    persona_c = {"Age": int(ss.get(f"edad_{reg_c.name}", int(reg_c.Age))),
                 "Height": int(ss.get(f"altura_{reg_c.name}", int(reg_c.Height))),
                 "Weight": float(ss.get(f"peso_{reg_c.name}", float(reg_c.Weight)))}
    ini_c = int(ss.get(f"ventana_{reg_c.name}",
                       min(ventana_entrenamiento(senal_c["N_XYZ"]),
                           max(0, len(senal_c) - WS))))
    prob_c, valores_c = predecir(senal_c, ini_c, persona_c)

    st.markdown("### Así decide el modelo, paso a paso")
    st.markdown(f"Usamos la grabación que elegiste en «🔬 Pruébalo tú»: "
                f"**{reg_c.emoji} {reg_c.actividad}**. Avanza por los pasos.")
    etapa = st.segmented_control(
        "Paso", ["1 · La señal", "2 · El recorte", "3 · Los números",
                 "4 · La votación"], default="1 · La señal",
        key="etapa") or "1 · La señal"

    if etapa.startswith("1"):
        izq_c, der_c = st.columns([2, 1], gap="large")
        with izq_c:
            st.plotly_chart(grafica_senal(senal_c, None, ejes=True), width="stretch")
        with der_c:
            tarjeta("📡", "Lo que mide el reloj",
                    "El acelerómetro da tres valores en cada instante: aceleración "
                    "hacia los lados (X), hacia adelante y atrás (Y) y hacia arriba y "
                    "abajo (Z).<br><br>Con ellos se calcula la <b>intensidad total</b> "
                    "(línea morada): √(X² + Y² + Z²). Quieto vale unos 9,8 m/s², que es "
                    "la gravedad.")
    elif etapa.startswith("2"):
        izq_c, der_c = st.columns([2, 1], gap="large")
        with izq_c:
            st.plotly_chart(grafica_senal(senal_c, ini_c, ejes=True), width="stretch")
            w = senal_c.iloc[ini_c:ini_c + WS].reset_index(drop=True)
            fig_zoom = go.Figure([
                go.Scatter(y=w[c], name=n, line=dict(
                    color=COLORES[c], width=2.6 if c == "N_XYZ" else 1.4))
                for c, n in [("X", "Eje X"), ("Y", "Eje Y"), ("Z", "Eje Z"),
                             ("N_XYZ", "Intensidad total")]])
            st.plotly_chart(layout_base(fig_zoom, 260, title=dict(
                text="Zoom: los 75 datos que se analizan", font=dict(size=14))),
                width="stretch")
        with der_c:
            tarjeta("✂️", "Recortar 1,5 segundos",
                    "No hace falta analizar toda la grabación. Se busca el instante "
                    "con el movimiento más fuerte y se toman <b>75 datos</b> a su "
                    "alrededor (1,5 s).<br><br>Es como fijarse solo en el momento "
                    "importante de un video.")
    elif etapa.startswith("3"):
        st.markdown("De esos 75 datos se calculan **42 números** que resumen el "
                    "movimiento. Estos son 5 de los más útiles, comparados con una "
                    "caída típica y una actividad típica:")
        fig_f = make_subplots(rows=len(FEATURES_SENCILLAS), cols=1,
                              vertical_spacing=0.11,
                              subplot_titles=[t for _, t, _ in FEATURES_SENCILLAS])
        for i, (f, _, _) in enumerate(FEATURES_SENCILLAS, start=1):
            puntos = [(medias_clase.loc[0, f], "Actividad típica", VERDE, "circle"),
                      (medias_clase.loc[1, f], "Caída típica", ROJO, "circle"),
                      (valores_c[f], "Esta grabación", AZUL_OSCURO, "diamond")]
            xs = [pt[0] for pt in puntos]
            fig_f.add_scatter(x=[min(xs), max(xs)], y=[0, 0], mode="lines",
                              line=dict(color="#D5DDE8", width=6), showlegend=False,
                              hoverinfo="skip", row=i, col=1)
            for x, n, col, sym in puntos:
                fig_f.add_scatter(x=[x], y=[0], mode="markers", name=n,
                                  marker=dict(size=18 if sym == "diamond" else 14,
                                              color=col, symbol=sym,
                                              line=dict(color="white", width=2)),
                                  showlegend=i == 1, legendgroup=n,
                                  hovertemplate=f"{n}: %{{x:.2f}}<extra></extra>",
                                  row=i, col=1)
        layout_base(fig_f, 105 * len(FEATURES_SENCILLAS) + 60)
        fig_f.update_yaxes(visible=False)
        c_f1, c_f2 = st.columns([2, 1], gap="large")
        with c_f1:
            st.plotly_chart(fig_f, width="stretch")
        with c_f2:
            for _, t, d in FEATURES_SENCILLAS:
                st.markdown(f"**{t}**: {d}")
            tip("Si el rombo azul oscuro está cerca del punto rojo, ese número «se "
                "parece» a una caída.")
        with st.expander("Ver los 45 números que recibe el modelo"):
            st.dataframe(pd.DataFrame({
                "Qué mide": [nombre_legible(f) for f in feature_cols],
                "Nombre técnico": feature_cols, "Valor": valores_c.values}),
                hide_index=True, width="stretch")
    else:
        votos = votos_arboles(senal_c, ini_c, persona_c)
        n_caida = int((votos >= 0.5).sum())
        v1, v2 = st.columns([2, 1], gap="large")
        with v1:
            st.markdown(f"**{N_ARBOLES} árboles de decisión** miran los números y "
                        "cada uno da su opinión. Pasa el ratón por un árbol para ver "
                        "su voto.")
            st.plotly_chart(grafica_votos(votos), width="stretch",
                            config={"displayModeBar": False})
            st.markdown(f"<span style='color:{ROJO};font-weight:700'>■ {n_caida} "
                        f"dicen caída</span> &nbsp;&nbsp; "
                        f"<span style='color:{VERDE};font-weight:700'>■ "
                        f"{N_ARBOLES - n_caida} dicen normal</span>",
                        unsafe_allow_html=True)
        with v2:
            tarjeta("🌳", "Un bosque que vota",
                    "Un <b>árbol de decisión</b> es una serie de preguntas tipo «¿el "
                    "golpe fue mayor que X?». Un <b>Random Forest</b> junta muchos "
                    "árboles distintos y combina sus opiniones: así se equivoca menos "
                    "que un solo árbol.<br><br>Promediando las opiniones, la "
                    f"probabilidad de caída es <b>{prob_c:.0%}</b>. "
                    + ("Supera el umbral: 🚨 <b>caída</b>." if prob_c >= umbral
                       else "No supera el umbral: 🙂 <b>normal</b>."))

    st.divider()
    st.markdown("#### ¿Qué números mira más el modelo en general?")
    imp = importancias.head(10)[::-1]
    fig_imp = go.Figure(go.Bar(x=imp.values, y=[nombre_legible(f) for f in imp.index],
                               orientation="h", marker_color=AZUL,
                               hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    st.plotly_chart(layout_base(fig_imp, 380, xaxis_title="Importancia"),
                    width="stretch")
    tip("Lo que más pesa es cómo se mueve el <b>eje Z</b>: al caer, la muñeca cambia "
        "de golpe en esa dirección.")

    with st.expander("🔍 Compara dos movimientos"):
        acts_all = sorted(catalogo["actividad"].unique())
        ca, cb = st.columns(2)
        act_a = ca.selectbox("Movimiento A", acts_all,
                             index=acts_all.index("Caída hacia adelante"))
        act_b = cb.selectbox("Movimiento B", acts_all, index=acts_all.index("Caminar"))
        comp_fig = go.Figure()
        for act, color in [(act_a, ROJO), (act_b, AZUL)]:
            for j, (_, rr) in enumerate(catalogo[catalogo["actividad"] == act]
                                        .head(12).iterrows()):
                s = cargar_senal(rr.ruta)
                i0 = ventana_entrenamiento(s["N_XYZ"])
                comp_fig.add_scatter(y=s["N_XYZ"].iloc[i0:i0 + WS].to_numpy(),
                                     mode="lines", line=dict(color=color, width=1.3),
                                     opacity=0.5, name=act, legendgroup=act,
                                     showlegend=j == 0)
        st.plotly_chart(layout_base(comp_fig, 320,
                                    xaxis_title="Dentro de la ventana (muestras)",
                                    yaxis_title="Intensidad total (m/s²)"),
                        width="stretch")
        st.caption("Cada línea es una persona distinta. Fíjate en la altura de los "
                   "picos y en cuánto se agitan las líneas.")

# ======================================================================== RETO
with tab_reto:
    st.markdown("### 🎮 ¿Reconoces una caída mejor que la IA?")
    st.markdown("Te mostramos el movimiento de una grabación que el modelo **nunca "
                "vio**, sin decirte qué es. Decide tú y luego compara con el modelo.")

    prueba_df = probabilidades_prueba()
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
        ss["reto_puntos"]["modelo"] += int((r.prob >= ss["umbral"]) == bool(r.es_caida))

    def reiniciar():
        ss["reto_puntos"] = {"tu": 0, "modelo": 0, "rondas": 0}
        nueva_ronda()

    pts = ss["reto_puntos"]
    m1, m2, m3 = st.columns(3)
    m1.metric("🧑 Tú", f"{pts['tu']} de {pts['rondas']}")
    m2.metric("🤖 La IA", f"{pts['modelo']} de {pts['rondas']}")
    m3.metric("Rondas jugadas", pts["rondas"])

    r = prueba_df.loc[ss["reto_idx"]]
    senal_reto = cargar_senal(r.ruta)
    st.plotly_chart(grafica_senal(senal_reto, None, marcar_golpe=False, alto=300),
                    width="stretch", key="grafica_reto")

    if ss["reto_respuesta"] is None:
        tip("Pista: en una caída suele haber un pico muy alto (el golpe) y después poca "
            "agitación. Caminar o trotar se ven como ondas que se repiten.")
        b1, b2 = st.columns(2)
        b1.button("🚨 Fue una caída", on_click=responder, args=(True,),
                  width="stretch", type="primary")
        b2.button("🚶 Fue una actividad cotidiana", on_click=responder, args=(False,),
                  width="stretch")
    else:
        tu_ok = ss["reto_respuesta"] == bool(r.es_caida)
        mod_caida = r.prob >= umbral
        mod_ok = mod_caida == bool(r.es_caida)
        a, b, c = st.columns(3, gap="medium")
        with a:
            tarjeta(r.emoji, "En realidad era", f"<b>{r.actividad}</b>")
        with b:
            tarjeta("✅" if tu_ok else "❌", "Tú dijiste",
                    ("Caída" if ss["reto_respuesta"] else "Actividad cotidiana")
                    + (": ¡bien!" if tu_ok else ": fallaste"))
        with c:
            tarjeta("✅" if mod_ok else "❌", "La IA dijo",
                    f"{'Caída' if mod_caida else 'Actividad cotidiana'} "
                    f"({r.prob:.0%} de probabilidad)"
                    + (": acertó" if mod_ok else ": falló"))
        st.write("")
        st.button("➡️ Siguiente movimiento", on_click=nueva_ronda, type="primary")
    st.button("↺ Reiniciar marcador", on_click=reiniciar)

# ======================================================================== CALIDAD
with tab_calidad:
    st.markdown("### 📈 ¿Qué tan bueno es el sistema?")
    q1, q2, q3 = st.columns(3, gap="medium")
    with q1:
        tarjeta("🎯", "92,55 % de exactitud",
                "De cada 100 grabaciones, clasifica bien unas 93 (validación cruzada "
                "con todos los datos del proyecto).")
    with q2:
        tarjeta("📊", "97,41 % de ROC-AUC",
                "Mide qué tan bien separa caídas de actividades. 50 % sería adivinar "
                "al azar; 100 % sería perfecto.")
    with q3:
        tarjeta("🏆", "El mejor de 5 algoritmos",
                "Se compararon cinco técnicas distintas y Random Forest fue la que "
                "mejor equilibró aciertos y errores.")

    st.markdown("#### ⚖️ El dilema del umbral: ¿falsas alarmas o caídas perdidas?")
    pdf = probabilidades_prueba()
    st.markdown(
        "El sistema puede equivocarse de dos formas: **avisar sin que haya caída** "
        "(falsa alarma) o **no avisar cuando sí la hubo** (caída perdida). El "
        "**umbral** decide desde qué probabilidad suena la alarma. Muévelo y mira qué "
        f"pasa con las **{len(pdf)} grabaciones de prueba**.")
    st.slider("Umbral de alarma: suena si la probabilidad de caída supera…",
              0.05, 0.95, step=0.05, key="umbral", format="%.2f")
    umbral = ss["umbral"]
    y = pdf["es_caida"].to_numpy()
    p = pdf["prob"].to_numpy()
    pred = p >= umbral
    vp, fn = int((pred & y).sum()), int((~pred & y).sum())
    fp, vn = int((pred & ~y).sum()), int((~pred & ~y).sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("✔ Aciertos", f"{(vp + vn) / len(y):.0%}")
    k2.metric("🚨 Caídas detectadas", f"{vp} de {vp + fn}")
    k3.metric("😟 Caídas perdidas", fn)
    k4.metric("🔔 Falsas alarmas", fp)

    izq_u, der_u = st.columns(2, gap="large")
    with izq_u:
        cm = go.Figure(go.Heatmap(
            z=[[vn, fp], [fn, vp]],
            x=["El sistema dijo: normal", "El sistema dijo: caída"],
            y=["Era: actividad", "Era: caída"],
            text=[[f"✔ {vn}<br>bien", f"🔔 {fp}<br>falsas alarmas"],
                  [f"😟 {fn}<br>caídas perdidas", f"✔ {vp}<br>bien"]],
            texttemplate="%{text}", textfont=dict(size=17),
            colorscale=[[0, "#F4F7FB"], [1, "#9CC3E8"]], showscale=False,
            hoverinfo="skip"))
        cm.update_layout(height=330, margin=dict(l=10, r=10, t=40, b=10),
                         yaxis_autorange="reversed",
                         title=dict(text="¿En qué acierta y en qué falla?",
                                    font=dict(size=14)))
        st.plotly_chart(cm, width="stretch", config={"displayModeBar": False})
    with der_u:
        umbrales = np.linspace(0.05, 0.95, 19)
        cu = make_subplots(specs=[[{"secondary_y": True}]])
        cu.add_scatter(x=umbrales, y=[((p >= t) & y).sum() / max(1, y.sum())
                                      for t in umbrales],
                       name="Caídas detectadas", line=dict(color=VERDE, width=3))
        cu.add_scatter(x=umbrales, y=[((p >= t) & ~y).sum() for t in umbrales],
                       name="Falsas alarmas", line=dict(color=ROJO, width=3),
                       secondary_y=True)
        cu.add_vline(x=umbral, line_dash="dash", line_color="#333",
                     annotation_text="tu umbral")
        layout_base(cu, 330, title=dict(text="Subir el umbral: menos alarmas, pero "
                                             "más caídas perdidas", font=dict(size=14)))
        cu.update_xaxes(title_text="Umbral", tickformat=".0%")
        cu.update_yaxes(title_text="Caídas detectadas", tickformat=".0%",
                        range=[0, 1.05], secondary_y=False)
        cu.update_yaxes(title_text="Falsas alarmas", secondary_y=True, showgrid=False,
                        rangemode="tozero")
        cu.update_layout(legend=dict(orientation="h", y=-0.3, x=0),
                         margin=dict(l=10, r=10, t=36, b=80), height=360)
        st.plotly_chart(cu, width="stretch")
    tip("Para una persona mayor que vive sola suele preferirse un umbral bajo: es mejor "
        "una falsa alarma que una caída sin atender. Este umbral también se usa en "
        "«Pruébalo tú» y en el «Reto».")

    with st.expander("😕 ¿En qué grabaciones se equivoca?"):
        err = pdf[pred != y]
        if err.empty:
            st.success("Con este umbral no se equivoca en ninguna grabación de prueba.")
        else:
            st.dataframe(pd.DataFrame({
                "Movimiento": err["emoji"] + " " + err["actividad"],
                "Persona": err["sujeto"].str[1:], "Intento": err["repeticion"].str[1:],
                "Probabilidad de caída": err["prob"]}).sort_values(
                    "Probabilidad de caída"),
                hide_index=True, width="stretch",
                column_config={"Probabilidad de caída": st.column_config.ProgressColumn(
                    format="%.2f", min_value=0, max_value=1)})
            st.caption("Puedes buscar estas grabaciones en «🔬 Pruébalo tú» para ver "
                       "por qué confunden al modelo.")

    st.markdown("#### 🏆 Comparación de los 5 algoritmos")
    comp = pd.DataFrame({
        "Algoritmo": ["Random Forest", "Árbol de decisión", "KNN (vecinos cercanos)",
                      "Red neuronal", "SVM"],
        "F1": [0.8909, 0.8307, 0.7739, 0.7226, 0.6793],
    })
    fig_comp = go.Figure(go.Bar(
        x=comp["F1"], y=comp["Algoritmo"], orientation="h",
        marker_color=[VERDE] + ["#C5CFDB"] * 4,
        text=comp["F1"].map("{:.3f}".format), textposition="outside"))
    st.plotly_chart(layout_base(fig_comp, 290, xaxis_range=[0, 1],
                                yaxis_autorange="reversed",
                                xaxis_title="F1-score (más alto es mejor)"),
                    width="stretch")
    st.caption("El F1-score combina en un solo número cuántas caídas detecta y cuántas "
               "falsas alarmas da.")

    with st.expander("🖼️ Gráficas originales del proyecto"):
        imagenes = [
            ("confusion_matrix_final.png", "Matriz de confusión (validación cruzada)"),
            ("roc_curve.png", "Curva ROC"),
            ("precision_recall_curve.png", "Curva precisión-recall"),
            ("model_comparison.png", "Distribución del F1 por algoritmo"),
            ("confusion_matrix_optimized.png", "Matriz de confusión (conjunto de prueba)"),
            ("feature_importance.png", "Características más importantes"),
        ]
        for i in range(0, len(imagenes), 2):
            cols = st.columns(2)
            for col, (archivo, titulo) in zip(cols, imagenes[i:i + 2]):
                ruta = RESULTS / archivo
                if ruta.exists():
                    col.markdown(f"**{titulo}**")
                    col.image(str(ruta), width="stretch")

# ======================================================================== GLOSARIO
with tab_glosario:
    st.markdown("### 📖 Glosario: las palabras clave, sin tecnicismos")
    terminos = [
        ("Acelerómetro", "Sensor que mide cómo cambia la velocidad de un objeto. Está en "
         "los celulares y relojes inteligentes."),
        ("Ejes X, Y, Z", "Las tres direcciones en las que se mide el movimiento: a los "
         "lados, adelante-atrás y arriba-abajo."),
        ("Intensidad total (norma)", "Un solo número que junta los tres ejes: "
         "√(X² + Y² + Z²). Indica qué tan fuerte es el movimiento."),
        ("Ventana", "El trozo de señal que se analiza: 1,5 segundos (75 datos)."),
        ("Característica", "Un número que resume la ventana, como el valor máximo o "
         "cuánto varía. El modelo usa 42, más edad, altura y peso."),
        ("Machine Learning", "Técnica en la que el computador aprende patrones a partir "
         "de ejemplos, en lugar de seguir reglas escritas a mano."),
        ("Árbol de decisión", "Un modelo que decide haciendo preguntas encadenadas, "
         "como «¿el golpe fue mayor que 30?»."),
        ("Random Forest", "Un «bosque» de muchos árboles de decisión que votan. La "
         "decisión final combina todas sus opiniones."),
        ("Entrenamiento", "La etapa en la que el modelo aprende con ejemplos de los que "
         "ya se sabe la respuesta."),
        ("Conjunto de prueba", "Ejemplos que se guardan aparte y el modelo nunca ve al "
         "aprender. Sirven para evaluarlo de forma justa."),
        ("Umbral", "La probabilidad a partir de la cual el sistema decide «caída»."),
        ("Falsa alarma", "El sistema avisa de una caída que no ocurrió."),
        ("Caída perdida", "Ocurrió una caída y el sistema no avisó."),
        ("Exactitud", "Porcentaje de casos que el sistema clasifica bien."),
        ("ROC-AUC", "Mide qué tan bien separa el modelo las dos clases: 50 % es azar, "
         "100 % es perfecto."),
        ("F1-score", "Combina en un número la capacidad de detectar caídas y de evitar "
         "falsas alarmas."),
        ("SMOTE", "Técnica que crea ejemplos sintéticos de la clase con menos datos para "
         "que el modelo aprenda de forma equilibrada."),
        ("Normalización", "Poner todos los números en una escala comparable antes de "
         "dárselos al modelo."),
    ]
    g1, g2 = st.columns(2, gap="large")
    mitad = (len(terminos) + 1) // 2
    for col, parte in [(g1, terminos[:mitad]), (g2, terminos[mitad:])]:
        col.markdown('<dl class="glosario">' + "".join(
            f"<dt>{t}</dt><dd>{d}</dd>" for t, d in parte) + "</dl>",
            unsafe_allow_html=True)

st.markdown(
    '<div class="pie">Proyecto de <b>Melissa García</b> · Facultad de Ingeniería, '
    'Universidad EAN · Datos: UMAFall y WEDA-Fall · '
    '<a href="https://github.com/DevMGcode/FallDetection-ML-System__WristFall__" '
    'target="_blank">Ver el código en GitHub</a></div>', unsafe_allow_html=True)
