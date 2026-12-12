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
    ("max_N_XYZ", "Golpe más fuerte",
     "La intensidad máxima del movimiento. Una caída termina en un impacto."),
    ("range_N_XYZ", "Cambio brusco",
     "Diferencia entre el momento más suave y el más fuerte."),
    ("std_Z", "Agitación del eje Z",
     "Cuánto varía la aceleración en el eje Z. Es la variable más importante "
     "para el modelo."),
    ("range_Z", "Recorrido del eje Z",
     "Distancia entre el valor más alto y el más bajo del eje Z."),
    ("var_Y", "Agitación del eje Y",
     "Cuánto varía la aceleración en el eje Y."),
]

# Paleta
TINTA, TINTA_2 = "#0B1B33", "#51607A"
AZUL, VIOLETA, CIAN = "#2563EB", "#7C3AED", "#06B6D4"
ROJO, VERDE, AMBAR = "#E11D48", "#059669", "#F59E0B"
BORDE, FONDO_SUAVE = "#E6EAF2", "#F6F8FC"
COLORES = {"X": "#3B82F6", "Y": "#F59E0B", "Z": "#10B981", "N_XYZ": VIOLETA}
FUENTE = "Inter, 'Segoe UI', system-ui, sans-serif"

# Iconos de línea (trazos estilo Lucide, licencia ISC)
_ICONOS = {
    "pulso": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "reloj": '<circle cx="12" cy="12" r="6"/><polyline points="12 10 12 12 13 13"/>'
             '<path d="m16.13 7.66-.81-4.05a2 2 0 0 0-2-1.61h-2.68a2 2 0 0 0-2 1.61l-.78 4.05"/>'
             '<path d="m7.88 16.36.8 4a2 2 0 0 0 2 1.61h2.72a2 2 0 0 0 2-1.61l.81-4.05"/>',
    "alerta": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
              '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "chip": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
            '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "tijera": '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/>'
              '<line x1="20" y1="4" x2="8.12" y2="15.88"/><line x1="14.47" y1="14.48" x2="20" y2="20"/>'
              '<line x1="8.12" y1="8.12" x2="12" y2="12"/>',
    "sigma": '<path d="M18 7V4H6l6 8-6 8h12v-3"/>',
    "arbol": '<path d="M12 22v-6"/><path d="M12 2 5 12h4l-3 4h12l-3-4h4z"/>',
    "objetivo": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/>'
                '<circle cx="12" cy="12" r="2"/>',
    "barras": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "premio": '<circle cx="12" cy="8" r="6"/><path d="M15.48 12.89 17 22l-5-3-5 3 1.52-9.11"/>',
    "libro": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>'
             '<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "persona": '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "base": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/>'
            '<path d="M3 12a9 3 0 0 0 18 0"/>',
    "juego": '<line x1="6" x2="10" y1="12" y2="12"/><line x1="8" x2="8" y1="10" y2="14"/>'
             '<line x1="15" x2="15.01" y1="13" y2="13"/><line x1="18" x2="18.01" y1="11" y2="11"/>'
             '<rect width="20" height="12" x="2" y="6" rx="2"/>',
    "lupa": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "x": '<path d="M18 6 6 18M6 6l12 12"/>',
    "campana": '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/>'
               '<path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>',
    "ajustes": '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/>'
               '<line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/>'
               '<line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/>'
               '<line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/>'
               '<line x1="18" x2="22" y1="16" y2="16"/>',
    "escudo": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 '
              '1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
}


def icono(nombre, tam=22, color="currentColor", grosor=2):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{tam}" height="{tam}" '
            f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{grosor}" '
            f'stroke-linecap="round" stroke-linejoin="round">{_ICONOS[nombre]}</svg>')


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea, select {{
  font-family: {FUENTE} !important;}}
.material-symbols-rounded, [data-testid="stIconMaterial"] {{
  font-family: 'Material Symbols Rounded' !important;}}
header[data-testid="stHeader"], [data-testid="stToolbar"], footer, #MainMenu {{
  display: none !important;}}
.block-container {{padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1240px;}}
h1, h2, h3, h4 {{color: {TINTA}; letter-spacing: -0.02em;}}
@keyframes subir {{from {{opacity: 0; transform: translateY(14px);}}
                   to {{opacity: 1; transform: none;}}}}
@keyframes trazo {{to {{stroke-dashoffset: 0;}}}}
@keyframes brillo {{0%,100% {{opacity: .55;}} 50% {{opacity: 1;}}}}

/* ---------- Encabezado ---------- */
.hero {{position: relative; overflow: hidden; border-radius: 28px; color: #fff;
  padding: 2.6rem 2.8rem 2.3rem; margin-bottom: 1.6rem;
  background: radial-gradient(1200px 400px at 85% -10%, rgba(124,58,237,.55), transparent 60%),
              radial-gradient(900px 380px at -10% 110%, rgba(6,182,212,.45), transparent 60%),
              linear-gradient(135deg, #0B1B33 0%, #13284F 55%, #1D3A78 100%);
  box-shadow: 0 24px 60px rgba(11,27,51,.28); animation: subir .7s ease both;}}
.hero::before {{content: ""; position: absolute; inset: 0; opacity: .35;
  background-image: linear-gradient(rgba(255,255,255,.06) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,.06) 1px, transparent 1px);
  background-size: 34px 34px;
  mask-image: linear-gradient(180deg, #000 0%, transparent 85%);}}
.hero-grid {{position: relative; display: grid; grid-template-columns: 1.5fr 1fr;
  gap: 2.4rem; align-items: center;}}
.ceja {{display: inline-flex; align-items: center; gap: .5rem; font-size: .78rem;
  font-weight: 600; letter-spacing: .14em; text-transform: uppercase;
  color: #A5B4FC; background: rgba(165,180,252,.12); border: 1px solid rgba(165,180,252,.3);
  padding: .38rem .8rem; border-radius: 999px;}}
.ceja .punto {{width: 7px; height: 7px; border-radius: 50%; background: #34D399;
  box-shadow: 0 0 0 4px rgba(52,211,153,.2); animation: brillo 1.8s infinite;}}
.hero h1 {{color: #fff; font-size: 2.85rem; line-height: 1.08; font-weight: 800;
  margin: 1rem 0 .8rem; padding: 0;}}
.hero h1 .grad {{background: linear-gradient(90deg, #67E8F9, #A78BFA 55%, #F0ABFC);
  -webkit-background-clip: text; background-clip: text; color: transparent;}}
.hero p.lead {{font-size: 1.1rem; line-height: 1.6; color: #CBD5E1; margin: 0;
  max-width: 600px;}}
.hero .senal {{margin-top: 1.4rem; width: 100%; max-width: 560px; height: 54px;}}
.hero .senal path {{stroke-dasharray: 1400; stroke-dashoffset: 1400;
  animation: trazo 2.6s ease-out .3s forwards;}}
.kpis {{display: grid; grid-template-columns: 1fr 1fr; gap: .9rem;}}
.kpi {{background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.14);
  border-radius: 18px; padding: 1.05rem 1.15rem; backdrop-filter: blur(6px);
  transition: transform .25s ease, background .25s ease;}}
.kpi:hover {{transform: translateY(-3px); background: rgba(255,255,255,.11);}}
.kpi .v {{font-size: 2rem; font-weight: 800; letter-spacing: -.02em;
  background: linear-gradient(90deg, #fff, #C7D2FE); -webkit-background-clip: text;
  background-clip: text; color: transparent;}}
.kpi .l {{font-size: .84rem; color: #A9B6CC; margin-top: .1rem;}}
@media (max-width: 900px) {{
  .hero-grid {{grid-template-columns: 1fr;}} .hero h1 {{font-size: 2.1rem;}}
  .hero {{padding: 1.8rem 1.5rem;}}}}

/* ---------- Pestañas ---------- */
.stTabs [role="tablist"] {{gap: .35rem; background: {FONDO_SUAVE}; border: 1px solid {BORDE};
  border-radius: 16px; padding: .35rem; width: fit-content; max-width: 100%;
  overflow-x: auto; border-bottom: 1px solid {BORDE} !important;}}
.stTabs [role="tab"] {{border-radius: 12px !important; padding: .55rem 1.05rem !important;
  height: auto !important; transition: background .2s ease, box-shadow .2s ease;
  border: none !important;}}
.stTabs [role="tab"] p {{font-size: .98rem; font-weight: 600; color: {TINTA_2};}}
.stTabs [role="tab"]:hover {{background: rgba(37,99,235,.06);}}
.stTabs [role="tab"][aria-selected="true"] {{background: #fff !important;
  box-shadow: 0 2px 12px rgba(11,27,51,.10);}}
.stTabs [role="tab"][aria-selected="true"] p,
.stTabs [role="tab"][aria-selected="true"] span {{color: {AZUL} !important;}}
.stTabs [role="tablist"] > div:not([role="tab"]),
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {{display: none;}}

/* ---------- Secciones y tarjetas ---------- */
.seccion {{margin: 1.6rem 0 1rem; animation: subir .5s ease both;}}
.seccion .eyebrow {{font-size: .76rem; font-weight: 700; letter-spacing: .14em;
  text-transform: uppercase; color: {AZUL};}}
.seccion h2 {{font-size: 1.75rem; font-weight: 800; margin: .25rem 0 .35rem; padding: 0;}}
.seccion p {{color: {TINTA_2}; font-size: 1.02rem; margin: 0; max-width: 760px;}}
.card {{background: #fff; border: 1px solid {BORDE}; border-radius: 20px;
  padding: 1.35rem 1.4rem; height: 100%; position: relative;
  box-shadow: 0 1px 2px rgba(11,27,51,.04), 0 8px 24px rgba(11,27,51,.05);
  transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
  animation: subir .55s ease both;}}
.card:hover {{transform: translateY(-4px); border-color: #C9D5F5;
  box-shadow: 0 2px 4px rgba(11,27,51,.05), 0 18px 40px rgba(37,99,235,.12);}}
.card .badge {{width: 46px; height: 46px; border-radius: 14px; display: flex;
  align-items: center; justify-content: center; margin-bottom: .9rem;}}
.card .num {{position: absolute; top: 1.1rem; right: 1.3rem; font-size: 2.4rem;
  font-weight: 800; color: #EEF2FA; line-height: 1;}}
.card h4 {{margin: 0 0 .4rem; font-size: 1.06rem; font-weight: 700; color: {TINTA}; padding: 0;}}
.card p {{margin: 0; color: {TINTA_2}; font-size: .95rem; line-height: 1.55;}}
.paso {{display: flex; align-items: center; gap: .7rem; margin: .3rem 0 .7rem;}}
.paso .n {{width: 32px; height: 32px; border-radius: 10px; color: #fff; font-weight: 700;
  display: flex; align-items: center; justify-content: center; font-size: .92rem;
  background: linear-gradient(135deg, {AZUL}, {VIOLETA});
  box-shadow: 0 6px 14px rgba(37,99,235,.3);}}
.paso .t {{font-size: 1.15rem; font-weight: 700; color: {TINTA};}}
.nota {{display: flex; gap: .75rem; align-items: flex-start; background: #F3F6FF;
  border: 1px solid #DCE4FB; border-radius: 14px; padding: .85rem 1rem; color: #24324A;
  font-size: .94rem; line-height: 1.55; margin: .6rem 0 .9rem;}}
.nota svg {{flex: none; margin-top: 2px;}}

/* ---------- Resultado ---------- */
.resultado {{border-radius: 22px; padding: 1.4rem 1.5rem; color: #fff; position: relative;
  overflow: hidden; animation: subir .45s ease both;}}
.resultado::after {{content: ""; position: absolute; right: -40px; top: -40px; width: 180px;
  height: 180px; border-radius: 50%; background: rgba(255,255,255,.12);}}
.resultado.caida {{background: linear-gradient(135deg, #9F1239 0%, {ROJO} 60%, #FB7185 100%);
  box-shadow: 0 16px 36px rgba(225,29,72,.3);}}
.resultado.normal {{background: linear-gradient(135deg, #065F46 0%, {VERDE} 60%, #34D399 100%);
  box-shadow: 0 16px 36px rgba(5,150,105,.28);}}
.resultado .etq {{font-size: .74rem; font-weight: 700; letter-spacing: .14em;
  text-transform: uppercase; opacity: .85;}}
.resultado .valor {{display: flex; align-items: center; gap: .6rem; font-size: 1.9rem;
  font-weight: 800; margin: .35rem 0 .5rem;}}
.resultado .detalle {{font-size: .98rem; opacity: .95; line-height: 1.5;}}
.estado {{display: inline-flex; align-items: center; gap: .45rem; border-radius: 999px;
  padding: .45rem .9rem; font-weight: 600; font-size: .92rem; margin-top: .8rem;}}
.estado.ok {{background: #E8F7F1; color: #047857;}}
.estado.mal {{background: #FDECEF; color: #BE123C;}}
.persona {{display: flex; gap: .8rem; align-items: center; background: {FONDO_SUAVE};
  border: 1px solid {BORDE}; border-radius: 16px; padding: .85rem 1rem; font-size: .92rem;
  color: #33425A; margin-top: .4rem;}}
.persona .av {{width: 40px; height: 40px; border-radius: 12px; flex: none; display: flex;
  align-items: center; justify-content: center;
  background: linear-gradient(135deg, #DBEAFE, #EDE9FE); color: {AZUL};}}

/* ---------- Glosario y pie ---------- */
.termino {{border-bottom: 1px solid {BORDE}; padding: .85rem 0;}}
.termino b {{color: {TINTA}; font-size: 1rem;}}
.termino span {{display: block; color: {TINTA_2}; font-size: .94rem; margin-top: .2rem;}}
div[data-testid="stMetric"] {{background: #fff; border: 1px solid {BORDE}; border-radius: 16px;
  padding: .85rem 1rem; box-shadow: 0 6px 18px rgba(11,27,51,.04);}}
div[data-testid="stMetricValue"] {{font-weight: 800; color: {TINTA};}}
.stButton button[kind="primary"] {{background: linear-gradient(135deg, {AZUL}, {VIOLETA});
  border: none; box-shadow: 0 8px 20px rgba(37,99,235,.28);}}
.stButton button {{border-radius: 12px; font-weight: 600;}}
.pie {{margin-top: 2.5rem; padding: 1.6rem; border-radius: 22px; background: {FONDO_SUAVE};
  border: 1px solid {BORDE}; display: flex; justify-content: space-between; flex-wrap: wrap;
  gap: 1rem; align-items: center; color: {TINTA_2}; font-size: .92rem;}}
.pie b {{color: {TINTA};}}
.pie a {{color: {AZUL}; font-weight: 600; text-decoration: none;}}
/* ---------- Reloj animado del encabezado ---------- */
.reloj-wrap {{display: flex; justify-content: center; align-items: center; position: relative;}}
.reloj-wrap::before {{content: ""; position: absolute; width: 320px; height: 320px;
  border-radius: 50%; background: radial-gradient(circle, rgba(124,58,237,.45), transparent 65%);
  filter: blur(10px); animation: brillo 3s infinite;}}
.correa {{position: absolute; width: 120px; height: 330px; border-radius: 40px;
  background: linear-gradient(180deg, #1E293B, #0F172A 45%, #0F172A 55%, #1E293B);
  box-shadow: inset 0 0 0 1px rgba(255,255,255,.06);}}
.caja {{position: relative; width: 210px; height: 236px; border-radius: 58px; padding: 12px;
  background: linear-gradient(145deg, #3B4A63, #111827);
  box-shadow: 0 30px 60px rgba(0,0,0,.55), inset 0 2px 2px rgba(255,255,255,.18);}}
.corona {{position: absolute; right: -9px; top: 70px; width: 12px; height: 40px;
  border-radius: 6px; background: linear-gradient(90deg, #64748B, #334155);}}
.pantalla {{width: 100%; height: 100%; border-radius: 46px; background: #000; overflow: hidden;
  position: relative; display: flex; flex-direction: column; align-items: center;
  justify-content: center; animation: fondoAlerta 6s infinite;}}
.pantalla .hora {{font-size: .78rem; color: #94A3B8; letter-spacing: .08em; font-weight: 600;}}
.pantalla svg {{width: 160px; height: 70px; margin: .3rem 0 .2rem;}}
.pantalla svg path {{stroke-dasharray: 520; stroke-dashoffset: 520;
  animation: trazoLoop 6s linear infinite;}}
.estado-reloj {{position: relative; height: 40px; width: 100%; text-align: center;}}
.estado-reloj span {{position: absolute; left: 0; right: 0; font-weight: 800; font-size: .95rem;}}
.estado-reloj .mon {{color: #34D399; animation: verMon 6s infinite;}}
.estado-reloj .ale {{color: #FB7185; animation: verAle 6s infinite;}}
.estado-reloj small {{display: block; font-weight: 500; font-size: .7rem; color: #CBD5E1;}}
@keyframes trazoLoop {{0% {{stroke-dashoffset: 520;}} 70% {{stroke-dashoffset: 0;}}
  100% {{stroke-dashoffset: 0;}}}}
@keyframes verMon {{0%, 52% {{opacity: 1;}} 56%, 96% {{opacity: 0;}} 100% {{opacity: 1;}}}}
@keyframes verAle {{0%, 52% {{opacity: 0; transform: scale(.9);}}
  56% {{opacity: 1; transform: scale(1.08);}} 62%, 96% {{opacity: 1; transform: scale(1);}}
  100% {{opacity: 0;}}}}
@keyframes fondoAlerta {{0%, 52% {{box-shadow: inset 0 0 0 0 rgba(225,29,72,0);}}
  58% {{box-shadow: inset 0 0 40px 6px rgba(225,29,72,.75);}}
  70% {{box-shadow: inset 0 0 26px 2px rgba(225,29,72,.45);}}
  82% {{box-shadow: inset 0 0 40px 6px rgba(225,29,72,.7);}}
  100% {{box-shadow: inset 0 0 0 0 rgba(225,29,72,0);}}}}
@media (max-width: 900px) {{.reloj-wrap {{display: none;}}}}

/* ---------- Franja de cifras con contador animado ---------- */
@property --n {{syntax: "<integer>"; initial-value: 0; inherits: false;}}
.cifras {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem;
  margin: -.4rem 0 1.4rem;}}
.cifra {{background: #fff; border: 1px solid {BORDE}; border-radius: 20px; padding: 1.1rem 1.3rem;
  box-shadow: 0 10px 30px rgba(11,27,51,.06); animation: subir .6s ease both;
  position: relative; overflow: hidden;}}
.cifra::before {{content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
  background: linear-gradient(180deg, {AZUL}, {VIOLETA});}}
.cifra .v {{font-size: 2.1rem; font-weight: 800; letter-spacing: -.03em; color: {TINTA};}}
.cifra .l {{color: {TINTA_2}; font-size: .9rem;}}
.cnt {{--n: 0; animation: contar 2.2s cubic-bezier(.2,.8,.2,1) .2s forwards;
  counter-reset: n var(--n);}}
.cnt::after {{content: counter(n);}}
@keyframes contar {{to {{--n: var(--fin);}}}}
@media (max-width: 900px) {{.cifras {{grid-template-columns: 1fr 1fr;}}}}
</style>
"""

ONDA_HERO = (
    '<svg class="senal" viewBox="0 0 560 54" preserveAspectRatio="none">'
    '<defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="#22D3EE"/>'
    '<stop offset=".6" stop-color="#A78BFA"/><stop offset="1" stop-color="#F472B6"/>'
    '</linearGradient></defs>'
    '<path d="M0 30 L60 30 L75 26 L90 33 L105 28 L120 30 L190 30 L205 24 L215 34 L225 29 '
    'L250 30 L300 30 L312 22 L322 4 L332 50 L342 14 L352 38 L362 26 L372 32 L385 29 '
    'L400 30 L470 30 L482 27 L494 32 L506 29 L560 30" fill="none" stroke="url(#g)" '
    'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/></svg>')


def nombre_legible(feat: str) -> str:
    if feat in ("Age", "Height", "Weight"):
        return {"Age": "Edad", "Height": "Altura", "Weight": "Peso"}[feat]
    stat, _, senal = feat.partition("_")
    return f"{NOMBRES_FEATURES.get(stat, stat)} · {NOMBRES_SENALES.get(senal, senal)}"


def html(texto):
    st.markdown(texto, unsafe_allow_html=True)


def seccion(eyebrow, titulo, texto=""):
    html(f'<div class="seccion"><div class="eyebrow">{eyebrow}</div><h2>{titulo}</h2>'
         + (f"<p>{texto}</p>" if texto else "") + "</div>")


def paso(num, texto):
    html(f'<div class="paso"><span class="n">{num}</span><span class="t">{texto}</span></div>')


def nota(texto, ic="info"):
    html(f'<div class="nota">{icono(ic, 18, AZUL)}<div>{texto}</div></div>')


_TONOS = {"azul": ("#E8EFFE", AZUL), "violeta": ("#F1EAFE", VIOLETA),
          "cian": ("#E3F7FB", "#0891B2"), "rojo": ("#FDE8EC", ROJO),
          "verde": ("#E5F6EF", VERDE), "ambar": ("#FEF3E2", "#D97706")}


def tarjeta(ic, titulo, texto, tono="azul", num=None):
    fondo, color = _TONOS[tono]
    html(f'<div class="card">' + (f'<div class="num">{num}</div>' if num else "")
         + f'<div class="badge" style="background:{fondo}">{icono(ic, 22, color)}</div>'
         f'<h4>{titulo}</h4><p>{texto}</p></div>')



RELOJ_HTML = (
    '<div class="reloj-wrap"><div class="correa"></div><div class="caja">'
    '<div class="corona"></div><div class="pantalla"><div class="hora">ACELERÓMETRO</div>'
    '<svg viewBox="0 0 160 70"><path d="M0 40 L30 40 L38 36 L46 43 L54 38 L70 40 L80 40 '
    'L86 30 L92 4 L98 66 L104 18 L110 52 L116 34 L122 44 L130 39 L160 40" fill="none" '
    'stroke="#22D3EE" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    '<div class="estado-reloj"><span class="mon">● Monitoreando<small>movimiento normal</small>'
    '</span><span class="ale">▲ Caída detectada<small>avisando a un familiar…</small></span>'
    '</div></div></div></div>')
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
    fig.update_layout(height=alto, margin=dict(l=8, r=8, t=40, b=8),
                      plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family=FUENTE, size=13, color=TINTA_2),
                      hoverlabel=dict(font_family=FUENTE, bgcolor="white"),
                      legend=dict(orientation="h", y=1.13, x=0,
                                  font=dict(size=12, color=TINTA)), **kw)
    fig.update_xaxes(showgrid=True, gridcolor="#EEF1F6", zeroline=False,
                     linecolor=BORDE, tickfont=dict(color="#7A879C"))
    fig.update_yaxes(showgrid=True, gridcolor="#EEF1F6", zeroline=False,
                     linecolor=BORDE, tickfont=dict(color="#7A879C"))
    return fig


SIN_BARRA = {"displayModeBar": False}


def grafica_senal(senal, inicio=None, ejes=False, marcar_golpe=True, alto=340,
                  curva=None, umbral=0.5):
    filas = 2 if curva is not None else 1
    fig = make_subplots(rows=filas, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.4] if filas == 2 else [1],
                        vertical_spacing=0.1)
    if ejes:
        for col, nombre in [("X", "Eje X"), ("Y", "Eje Y"), ("Z", "Eje Z")]:
            fig.add_scatter(y=senal[col], name=nombre, mode="lines", row=1, col=1,
                            line=dict(color=COLORES[col], width=1.4))
    fig.add_scatter(y=senal["N_XYZ"], name="Intensidad total", mode="lines",
                    row=1, col=1, line=dict(color=VIOLETA, width=2.8, shape="spline",
                                            smoothing=0.4),
                    fill="tozeroy" if not ejes else None,
                    fillcolor="rgba(124,58,237,.07)")
    if inicio is not None:
        fin = min(len(senal), inicio + WS) - 1
        fig.add_vrect(x0=inicio, x1=fin, fillcolor=AMBAR, opacity=0.14,
                      line=dict(color=AMBAR, width=1.5, dash="dot"), row=1, col=1)
        fig.add_annotation(x=(inicio + fin) / 2, y=0.03, yref="y domain",
                           text="ventana analizada · 1,5 s", showarrow=False,
                           font=dict(color="#B45309", size=12), yanchor="bottom",
                           bgcolor="rgba(255,255,255,.9)", borderpad=3)
    if marcar_golpe:
        pico = int(senal["N_XYZ"].idxmax())
        fig.add_scatter(x=[pico], y=[float(senal["N_XYZ"].max())], mode="markers",
                        marker=dict(size=11, color=ROJO, line=dict(color="white", width=2)),
                        showlegend=False, hovertemplate="Movimiento más fuerte<extra></extra>",
                        row=1, col=1)
        fig.add_annotation(x=pico, y=float(senal["N_XYZ"].max()), xref="x", yref="y",
                           text="<b>movimiento más fuerte</b>", showarrow=True,
                           arrowhead=0, arrowcolor=ROJO, ax=70, ay=-26,
                           font=dict(size=12, color=ROJO), bgcolor="white",
                           bordercolor="#FBCFD8", borderpad=4)
    fig.update_yaxes(title_text="Aceleración (m/s²)", row=1, col=1)

    if curva is not None:
        inicios_c, probs = curva
        centros = inicios_c + WS // 2
        fig.add_scatter(x=centros, y=probs, mode="lines", name="Probabilidad de caída",
                        line=dict(color="#64748B", width=2), row=2, col=1)
        fig.add_scatter(x=centros, y=np.where(probs >= umbral, probs, np.nan),
                        mode="lines", name="Alarma activada",
                        line=dict(color=ROJO, width=4), fill="tozeroy",
                        fillcolor="rgba(225,29,72,.16)", row=2, col=1)
        fig.add_hline(y=umbral, line_dash="dash", line_color=ROJO, line_width=1.2,
                      row=2, col=1)
        if inicio is not None:
            fig.add_vline(x=inicio + WS // 2, line_color=AMBAR, line_width=2,
                          row=2, col=1)
        fig.update_yaxes(title_text="P(caída)", range=[0, 1.05], tickformat=".0%",
                         row=2, col=1)
    fig.update_xaxes(title_text="Tiempo (muestras)", row=filas, col=1)
    return layout_base(fig, alto)


def medidor(prob, umbral):
    color = ROJO if prob >= umbral else VERDE
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100,
        number=dict(suffix="%", valueformat=".0f",
                    font=dict(size=46, color=TINTA, family=FUENTE)),
        title=dict(text="Probabilidad de caída",
                   font=dict(size=14, color=TINTA_2, family=FUENTE)),
        gauge=dict(
            shape="angular",
            axis=dict(range=[0, 100], ticksuffix="%", tickwidth=1,
                      tickcolor="#CBD5E1", tickfont=dict(size=11, color="#94A3B8")),
            bar=dict(color=color, thickness=0.32),
            bgcolor="white", borderwidth=0,
            steps=[dict(range=[0, umbral * 100], color="#ECFDF5"),
                   dict(range=[umbral * 100, 100], color="#FFF1F3")],
            threshold=dict(line=dict(color=TINTA, width=3), thickness=0.9,
                           value=umbral * 100))))
    fig.update_layout(height=240, margin=dict(l=28, r=28, t=52, b=4),
                      paper_bgcolor="white", font=dict(family=FUENTE))
    return fig


def grafica_votos(votos):
    n, cols = len(votos), 20
    orden = np.argsort(-votos)
    fig = go.Figure(go.Scatter(
        x=np.arange(n) % cols, y=-(np.arange(n) // cols), mode="markers",
        marker=dict(size=24, symbol="square", line=dict(color="white", width=2),
                    color=[votos[i] for i in orden],
                    colorscale=[[0, VERDE], [0.499, "#6EE7B7"], [0.5, "#FDA4AF"],
                                [1, ROJO]], cmin=0, cmax=1),
        hovertext=[f"Árbol {i + 1}: {votos[i]:.0%} caída" for i in orden],
        hoverinfo="text"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    fig.update_layout(height=40 + 34 * int(np.ceil(n / cols)),
                      margin=dict(l=0, r=0, t=0, b=0), plot_bgcolor="white",
                      paper_bgcolor="white", showlegend=False)
    return fig



def grafica_en_vivo(senal, curva, umbral):
    """Animación: la señal se dibuja como la vería el reloj en tiempo real y la
    alarma se activa en el instante en que la probabilidad supera el umbral."""
    n = len(senal)
    inicios_c, probs = curva
    x_prob = inicios_c + WS - 1  # el reloj decide al terminar cada ventana
    y_max = float(senal["N_XYZ"].max()) * 1.15
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                        vertical_spacing=0.09)
    fig.add_scatter(x=[0], y=[senal["N_XYZ"].iloc[0]], mode="lines",
                    name="Intensidad total", line=dict(color=VIOLETA, width=2.8),
                    fill="tozeroy", fillcolor="rgba(124,58,237,.08)", row=1, col=1)
    fig.add_scatter(x=[], y=[], mode="lines", name="Probabilidad de caída",
                    line=dict(color="#64748B", width=2), row=2, col=1)
    fig.add_scatter(x=[], y=[], mode="lines", name="Alarma activada",
                    line=dict(color=ROJO, width=4), fill="tozeroy",
                    fillcolor="rgba(225,29,72,.18)", row=2, col=1)

    def decorado(t, alarma):
        formas = [dict(type="line", xref="x2 domain", x0=0, x1=1, yref="y2",
                       y0=umbral, y1=umbral, line=dict(color=ROJO, width=1.2, dash="dash")),
                  dict(type="rect", xref="x", x0=max(0, t - WS + 1), x1=t, yref="y domain",
                       y0=0, y1=1, fillcolor=AMBAR, opacity=.14, line_width=0),
                  dict(type="line", xref="x", x0=t, x1=t, yref="paper", y0=0, y1=1,
                       line=dict(color=ROJO if alarma else "#94A3B8", width=1.5))]
        texto = ("<b>▲ CAÍDA DETECTADA · enviando alerta</b>" if alarma
                 else "<b>● MONITOREANDO</b>")
        notas = [dict(xref="paper", yref="paper", x=1, y=1.13, xanchor="right",
                      showarrow=False, text=texto, borderpad=6,
                      font=dict(size=13, color="white", family=FUENTE),
                      bgcolor=ROJO if alarma else VERDE)]
        return formas, notas

    pasos = np.unique(np.linspace(min(WS, n - 1), n - 1, min(70, n)).astype(int))
    frames, alarma = [], False
    for t in pasos:
        vis = x_prob <= t
        alarma = alarma or bool((probs[vis] >= umbral).any())
        formas, notas = decorado(int(t), alarma)
        frames.append(go.Frame(
            data=[go.Scatter(x=np.arange(t + 1), y=senal["N_XYZ"].iloc[:t + 1]),
                  go.Scatter(x=x_prob[vis], y=probs[vis]),
                  go.Scatter(x=x_prob[vis], y=np.where(probs[vis] >= umbral,
                                                       probs[vis], np.nan))],
            traces=[0, 1, 2], name=str(t),
            layout=dict(shapes=formas, annotations=notas)))
    fig.frames = frames
    formas, notas = decorado(0, False)
    fig.update_layout(shapes=formas, annotations=notas)
    fig.update_xaxes(range=[0, n - 1])
    fig.update_xaxes(title_text="Tiempo (muestras)", row=2, col=1)
    fig.update_yaxes(range=[0, y_max], title_text="Aceleración (m/s²)", row=1, col=1)
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%", title_text="P(caída)",
                     row=2, col=1)
    layout_base(fig, 520)
    fig.update_layout(
        margin=dict(l=8, r=8, t=70, b=8), legend=dict(y=1.2),
        updatemenus=[dict(
            type="buttons", direction="left", x=0, y=1.24, xanchor="left",
            yanchor="bottom", showactive=False, bgcolor="#EEF3FF", bordercolor=AZUL,
            borderwidth=1.5, font=dict(color=AZUL, size=13, family=FUENTE),
            pad=dict(r=6, t=4, b=4),
            buttons=[
                dict(label="▶  Reproducir en vivo", method="animate",
                     args=[None, dict(frame=dict(duration=70, redraw=True),
                                      transition=dict(duration=0), fromcurrent=False,
                                      mode="immediate")]),
                dict(label="❚❚  Pausa", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                                        mode="immediate")])])])
    return fig


# --------------------------------------------------------------------------
# Página
# --------------------------------------------------------------------------
st.set_page_config(page_title="WristFall · Detección de caídas con IA",
                   page_icon="⌚", layout="wide", initial_sidebar_state="collapsed")
html(CSS)

modelo = cargar_modelo()
catalogo, scaler, feature_cols, medias_clase, conteos = cargar_catalogo()
importancias = pd.Series(modelo.named_steps["model"].feature_importances_,
                         index=feature_cols).sort_values(ascending=False)
N_ARBOLES = len(modelo.named_steps["model"].estimators_)
ss = st.session_state
ss.setdefault("umbral", 0.5)
umbral = ss["umbral"]

html(f"""
<div class="hero"><div class="hero-grid">
  <div>
    <span class="ceja"><span class="punto"></span>Machine Learning · Sensores vestibles</span>
    <h1>¿Se cayó o solo <span class="grad">se movió?</span></h1>
    <p class="lead">Un sistema de inteligencia artificial que reconoce caídas usando
    únicamente el movimiento de la muñeca, como lo mediría un reloj inteligente.
    Pruébalo con grabaciones reales, sin instalar nada y sin saber programar.</p>
    {ONDA_HERO}
  </div>
  {RELOJ_HTML}
</div></div>
<div class="cifras">
  <div class="cifra"><div class="v"><span class="cnt" style="--fin:92"></span>,55%</div>
    <div class="l">de exactitud</div></div>
  <div class="cifra"><div class="v"><span class="cnt" style="--fin:97"></span>,41%</div>
    <div class="l">ROC-AUC</div></div>
  <div class="cifra"><div class="v"><span class="cnt" style="--fin:{N_ARBOLES}"></span></div>
    <div class="l">árboles de decisión</div></div>
  <div class="cifra"><div class="v"><span class="cnt" style="--fin:{conteos['total']}"></span></div>
    <div class="l">grabaciones analizadas</div></div>
</div>
""")

tab_inicio, tab_probar, tab_como, tab_reto, tab_calidad, tab_glosario = st.tabs([
    ":material/home: Inicio", ":material/science: Pruébalo",
    ":material/psychology: Cómo decide", ":material/sports_esports: Reto",
    ":material/monitoring: Rendimiento", ":material/menu_book: Glosario"])

# ======================================================================== INICIO
with tab_inicio:
    seccion("El proyecto", "Detectar una caída a tiempo puede cambiarlo todo",
            "Un reloj puede avisar a familiares o cuidadores en el momento en que "
            "alguien se cae. Este proyecto enseña a una computadora a reconocerlo.")
    a, b, c = st.columns(3, gap="medium")
    with a:
        tarjeta("alerta", "El problema",
                "Las caídas son una de las principales causas de lesiones en adultos "
                "mayores. Si nadie se entera a tiempo, las consecuencias empeoran.",
                "rojo")
    with b:
        tarjeta("reloj", "La idea",
                "Un reloj o pulsera tiene un <b>acelerómetro</b>: un sensor que mide "
                "cómo se mueve la muñeca en tres direcciones (X, Y y Z).", "cian")
    with c:
        tarjeta("chip", "La solución",
                "Un modelo de <b>Machine Learning</b> aprendió, con cientos de "
                "ejemplos, a distinguir una caída de actividades como caminar o "
                "sentarse.", "violeta")

    seccion("Cómo funciona", "Del movimiento a la decisión, en cuatro pasos")
    p1, p2, p3, p4 = st.columns(4, gap="medium")
    with p1:
        tarjeta("pulso", "Medir", "El sensor registra la aceleración de la muñeca "
                "muchas veces por segundo.", "azul", "01")
    with p2:
        tarjeta("tijera", "Recortar", "Se toman 1,5 segundos alrededor del "
                "movimiento más fuerte.", "ambar", "02")
    with p3:
        tarjeta("sigma", "Resumir", "Esos datos se convierten en 42 números: qué tan "
                "fuerte, brusco y agitado fue el movimiento.", "cian", "03")
    with p4:
        tarjeta("arbol", "Decidir", f"{N_ARBOLES} árboles de decisión votan. Si la "
                "probabilidad supera el umbral, suena la alarma.", "verde", "04")

    seccion("Explora", "¿Qué puedes hacer en esta página?")
    g1, g2, g3, g4 = st.columns(4, gap="medium")
    with g1:
        tarjeta("objetivo", "Pruébalo", "Elige un movimiento real y mira qué responde "
                "el sistema.", "azul")
    with g2:
        tarjeta("lupa", "Cómo decide", "Recorre paso a paso lo que ocurre dentro del "
                "modelo.", "violeta")
    with g3:
        tarjeta("juego", "Reto", "Intenta reconocer caídas y compite contra la IA.",
                "ambar")
    with g4:
        tarjeta("barras", "Rendimiento", "Descubre cuándo acierta, cuándo falla y por "
                "qué.", "verde")
    st.write("")
    nota("Empieza por la pestaña <b>Pruébalo</b>. Si encuentras una palabra que no "
         "conoces, búscala en el <b>Glosario</b>.")
    with st.expander("¿De dónde salen los datos?", icon=":material/database:"):
        st.markdown(
            f"- **UMAFall** (Universidad de Málaga): {conteos['uma']} grabaciones.\n"
            f"- **WEDA-Fall**: {conteos['weda']} grabaciones de un reloj en la "
            "muñeca, de personas entre 20 y 95 años.\n\n"
            "Voluntarios simularon caídas (hacia adelante, hacia atrás y de lado) y "
            "realizaron actividades cotidianas. Las grabaciones que puedes probar en "
            "esta página son las de WEDA-Fall.")

# ======================================================================== PROBAR
with tab_probar:
    seccion("Laboratorio", "Pruébalo con grabaciones reales",
            "Elige un movimiento, mira la respuesta del sistema y experimenta con él.")
    izq, der = st.columns([1, 1.9], gap="large")

    with izq:
        paso(1, "Elige un movimiento")
        tipo = st.segmented_control(
            "Tipo de movimiento", ["Caídas", "Actividades cotidianas"],
            default="Caídas", key="tipo") or "Caídas"
        base = catalogo[catalogo["es_caida"] == (tipo == "Caídas")]
        solo_prueba = st.toggle(
            "Solo grabaciones que el modelo nunca vio", value=True,
            help="El 20 % de los datos se guardó aparte y no se usó para entrenar. "
                 "Así la prueba es justa, como un examen con preguntas nuevas.")
        if solo_prueba:
            base = base[base["en_prueba"]]
        acts = sorted(base["actividad"].unique())
        if ss.get("actividad") not in acts:
            ss["actividad"] = acts[0]
        actividad = st.pills("Movimiento", acts, key="actividad") or acts[0]
        sub = base[base["actividad"] == actividad].sort_values(["sujeto", "repeticion"])
        etiquetas = {i: f"Persona {r.sujeto[1:]} · intento {r.repeticion[1:]}"
                     for i, r in sub.iterrows()}
        opciones = list(etiquetas)
        if ss.get("grabacion") not in opciones:
            ss["grabacion"] = opciones[0]

        def elegir_al_azar():
            ss["grabacion"] = int(np.random.choice(opciones))

        idx = st.selectbox(f"Grabación · {len(opciones)} disponibles", opciones,
                           format_func=etiquetas.get, key="grabacion")
        st.button("Probar otra al azar", icon=":material/shuffle:",
                  on_click=elegir_al_azar, width="stretch")
        reg = catalogo.loc[idx]
        ss["reg_idx"] = idx

        edad = int(ss.get(f"edad_{idx}", int(reg.Age)))
        altura = int(ss.get(f"altura_{idx}", int(reg.Height)))
        peso = float(ss.get(f"peso_{idx}", float(reg.Weight)))
        persona = {"Age": edad, "Height": altura, "Weight": peso}
        html(f'<div class="persona"><div class="av">{icono("persona", 20, AZUL)}</div>'
             f'<div><b>Persona de la grabación</b><br>{int(reg.Age)} años · '
             f'{int(reg.Height)} cm · {reg.Weight:g} kg · '
             f'{"hombre" if reg.Gender == "M" else "mujer"}<br>'
             + ('<span style="color:#047857">● Nunca vista por el modelo</span>'
                if reg.en_prueba else
                '<span style="color:#B45309">● Usada para entrenar</span>')
             + "</div></div>")

    senal = cargar_senal(reg.ruta)
    max_inicio = max(0, len(senal) - WS)
    inicio_default = min(ventana_entrenamiento(senal["N_XYZ"]), max_inicio)
    inicio = int(ss.get(f"ventana_{idx}", inicio_default))
    prob, valores = predecir(senal, inicio, persona)
    pred_caida = prob >= umbral

    with der:
        paso(2, "Respuesta del sistema")
        r1, r2 = st.columns([1.1, 1], gap="medium")
        with r1:
            clase = "caida" if pred_caida else "normal"
            ic = icono("campana" if pred_caida else "escudo", 30, "#fff", 2.2)
            titulo = "Caída detectada" if pred_caida else "Sin caída"
            detalle = ("El reloj enviaría una alerta a un familiar o cuidador."
                       if pred_caida else "Movimiento normal: el reloj no haría nada.")
            html(f'<div class="resultado {clase}"><div class="etq">El sistema dice</div>'
                 f'<div class="valor">{ic}{titulo}</div><div class="detalle">{detalle}'
                 f'<br><br>Lo que ocurrió en realidad: <b>{reg.actividad}</b></div></div>')
            if pred_caida == bool(reg.es_caida):
                html(f'<span class="estado ok">{icono("check", 16, "#047857", 2.6)}'
                     "El sistema acertó</span>")
            else:
                html(f'<span class="estado mal">{icono("x", 16, "#BE123C", 2.6)}'
                     "El sistema se equivocó en este caso</span>")
        with r2:
            st.plotly_chart(medidor(prob, umbral), width="stretch", config=SIN_BARRA)
            st.caption(f"La línea oscura marca el umbral ({umbral:.0%}). Por encima, "
                       "suena la alarma.")

        paso(3, "El movimiento registrado")
        vista = st.segmented_control(
            "Vista", [":material/play_circle: En vivo", ":material/show_chart: Completa"],
            default=":material/play_circle: En vivo", key="vista",
            label_visibility="collapsed") or ":material/play_circle: En vivo"
        if "En vivo" in vista and max_inicio > 0:
            st.plotly_chart(grafica_en_vivo(senal, curva_alarma(reg.ruta, edad, altura,
                                                                 peso), umbral),
                            width="stretch", config=SIN_BARRA,
                            key=f"vivo_{idx}_{umbral}_{edad}_{altura}_{peso}")
            nota("Pulsa <b>Reproducir en vivo</b>: verás la señal como la recibe el reloj, "
                 "instante a instante. La franja ámbar es lo que el modelo está analizando "
                 "y la alarma salta en cuanto la probabilidad supera el umbral.", "campana")
        else:
            ver_ejes = st.toggle("Mostrar los ejes X, Y, Z", value=False)
            st.plotly_chart(grafica_senal(senal, inicio, ejes=ver_ejes), width="stretch",
                            config=SIN_BARRA)
        nota("La línea violeta es la <b>intensidad total</b> del movimiento. En una "
             "caída suele verse un pico alto (el golpe) seguido de calma. La franja "
             "ámbar son los 1,5 segundos que analiza el modelo.", "pulso")

    st.divider()
    paso(4, "Experimenta: cambia algo y observa")
    html(f'<span class="estado {"mal" if pred_caida else "ok"}">'
         f'{icono("campana" if pred_caida else "escudo", 16, "#BE123C" if pred_caida else "#047857")}'
         f'Ahora el sistema dice: {"caída" if pred_caida else "sin caída"} · '
         f'{prob:.0%} de probabilidad</span>')
    st.write("")
    e1, e2, e3 = st.tabs([":material/timer: ¿Y si miro otro momento?",
                          ":material/notifications_active: ¿Cuándo sonaría la alarma?",
                          ":material/person: ¿Importa quién es la persona?"])
    with e1:
        if max_inicio > 0:
            clave_v = f"ventana_{idx}"
            ss.setdefault(clave_v, inicio_default)
            st.slider("Mueve la ventana analizada por la grabación", 0, max_inicio,
                      key=clave_v, help="El modelo se entrenó con la ventana centrada "
                                        "en el movimiento más fuerte.")
            st.button("Volver al movimiento más fuerte", icon=":material/restart_alt:",
                      on_click=lambda k=clave_v, v=inicio_default: ss.__setitem__(k, v))
            if inicio == inicio_default:
                nota("Mueve la ventana lejos del golpe y observa cómo cambia la "
                     "probabilidad.", "ajustes")
            elif pred_caida:
                nota(f"El modelo mira otro momento y todavía dice <b>{prob:.0%}</b>: la "
                     "ventana aún incluye parte del movimiento fuerte.", "ajustes")
            else:
                nota(f"Lejos del golpe la probabilidad baja a <b>{prob:.0%}</b>: una "
                     "caída se parece a estar quieto. Por eso se analiza el momento más "
                     "fuerte.", "ajustes")
        else:
            st.info("Esta grabación dura justo 1,5 segundos. Prueba con otra.")
    with e2:
        st.markdown("Un reloj real no sabe cuándo ocurrirá el golpe: revisa la señal "
                    "**todo el tiempo**. Aquí simulamos ese funcionamiento.")
        if max_inicio > 0:
            curva = curva_alarma(reg.ruta, edad, altura, peso)
            st.plotly_chart(grafica_senal(senal, inicio, alto=480, curva=curva,
                                          umbral=umbral), width="stretch",
                            config=SIN_BARRA)
            frac = float((curva[1] >= umbral).mean())
            nota(f"La alarma estaría activa durante el <b>{frac:.0%}</b> de la "
                 "grabación (zona roja), justo cuando la ventana pasa por el golpe."
                 if frac else "La alarma no se activaría en ningún momento de esta "
                 "grabación.", "campana")
        else:
            st.info("Esta grabación es demasiado corta para simular el reloj.")
    with e3:
        st.markdown("El modelo también recibe **edad, altura y peso**. Cámbialos con la "
                    "misma señal y observa si cambia la decisión.")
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
            nota(f"Con los datos reales: <b>{prob_real:.0%}</b>. Con los tuyos: "
                 f"<b>{prob:.0%}</b>.", "persona")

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

    seccion("Dentro del modelo", "Así decide, paso a paso",
            f"Usamos la grabación que elegiste en «Pruébalo»: <b>{reg_c.actividad}</b>. "
            "Avanza por los pasos.")
    etapa = st.segmented_control(
        "Paso", ["1 · La señal", "2 · El recorte", "3 · Los números",
                 "4 · La votación"], default="1 · La señal",
        key="etapa") or "1 · La señal"

    if etapa.startswith("1"):
        izq_c, der_c = st.columns([2, 1], gap="large")
        with izq_c:
            st.plotly_chart(grafica_senal(senal_c, None, ejes=True), width="stretch",
                            config=SIN_BARRA)
        with der_c:
            tarjeta("pulso", "Lo que mide el reloj",
                    "El acelerómetro da tres valores en cada instante: hacia los lados "
                    "(X), adelante y atrás (Y), y arriba y abajo (Z).<br><br>Con ellos se "
                    "calcula la <b>intensidad total</b>: √(X² + Y² + Z²). En reposo vale "
                    "unos 9,8 m/s², que es la gravedad.", "violeta")
    elif etapa.startswith("2"):
        izq_c, der_c = st.columns([2, 1], gap="large")
        with izq_c:
            st.plotly_chart(grafica_senal(senal_c, ini_c, ejes=True), width="stretch",
                            config=SIN_BARRA)
            w = senal_c.iloc[ini_c:ini_c + WS].reset_index(drop=True)
            fig_zoom = go.Figure([
                go.Scatter(y=w[c], name=n, line=dict(
                    color=COLORES[c], width=2.8 if c == "N_XYZ" else 1.4))
                for c, n in [("X", "Eje X"), ("Y", "Eje Y"), ("Z", "Eje Z"),
                             ("N_XYZ", "Intensidad total")]])
            st.plotly_chart(layout_base(fig_zoom, 260, title=dict(
                text="Zoom: los 75 datos que se analizan",
                font=dict(size=14, color=TINTA))), width="stretch", config=SIN_BARRA)
        with der_c:
            tarjeta("tijera", "Recortar 1,5 segundos",
                    "No hace falta analizar toda la grabación. Se busca el instante con "
                    "el movimiento más fuerte y se toman <b>75 datos</b> a su alrededor."
                    "<br><br>Es como fijarse solo en el momento importante de un video.",
                    "ambar")
    elif etapa.startswith("3"):
        nota("De esos 75 datos se calculan <b>42 números</b> que resumen el movimiento. "
             "Aquí ves 5 de los más útiles, comparados con una caída típica y una "
             "actividad típica.", "sigma")
        fig_f = make_subplots(rows=len(FEATURES_SENCILLAS), cols=1,
                              vertical_spacing=0.12,
                              subplot_titles=[t for _, t, _ in FEATURES_SENCILLAS])
        for i, (f, _, _) in enumerate(FEATURES_SENCILLAS, start=1):
            puntos = [(medias_clase.loc[0, f], "Actividad típica", VERDE, "circle", 15),
                      (medias_clase.loc[1, f], "Caída típica", ROJO, "circle", 15),
                      (valores_c[f], "Esta grabación", TINTA, "diamond", 19)]
            xs = [pt[0] for pt in puntos]
            fig_f.add_scatter(x=[min(xs), max(xs)], y=[0, 0], mode="lines",
                              line=dict(color="#E2E8F0", width=8), showlegend=False,
                              hoverinfo="skip", row=i, col=1)
            for x, n, col, sym, tam in puntos:
                fig_f.add_scatter(x=[x], y=[0], mode="markers", name=n,
                                  marker=dict(size=tam, color=col, symbol=sym,
                                              line=dict(color="white", width=2)),
                                  showlegend=i == 1, legendgroup=n,
                                  hovertemplate=f"{n}: %{{x:.2f}}<extra></extra>",
                                  row=i, col=1)
        layout_base(fig_f, 105 * len(FEATURES_SENCILLAS) + 70)
        fig_f.update_yaxes(visible=False)
        fig_f.update_annotations(font=dict(size=13, color=TINTA, family=FUENTE))
        c_f1, c_f2 = st.columns([2, 1], gap="large")
        with c_f1:
            st.plotly_chart(fig_f, width="stretch", config=SIN_BARRA)
        with c_f2:
            for _, t, d in FEATURES_SENCILLAS:
                st.markdown(f"**{t}.** {d}")
            nota("Si el rombo oscuro está cerca del punto rojo, ese número se parece al "
                 "de una caída.")
        with st.expander("Ver los 45 números que recibe el modelo", icon=":material/table:"):
            st.dataframe(pd.DataFrame({
                "Qué mide": [nombre_legible(f) for f in feature_cols],
                "Nombre técnico": feature_cols, "Valor": valores_c.values}),
                hide_index=True, width="stretch")
    else:
        votos = votos_arboles(senal_c, ini_c, persona_c)
        n_caida = int((votos >= 0.5).sum())
        v1, v2 = st.columns([2, 1], gap="large")
        with v1:
            st.markdown(f"Cada cuadro es uno de los **{N_ARBOLES} árboles de decisión** "
                        "del modelo, coloreado según su voto. Pasa el cursor para ver su "
                        "opinión.")
            st.plotly_chart(grafica_votos(votos), width="stretch", config=SIN_BARRA)
            k1, k2 = st.columns(2)
            k1.metric("Votan «caída»", n_caida)
            k2.metric("Votan «sin caída»", N_ARBOLES - n_caida)
        with v2:
            tarjeta("arbol", "Un bosque que vota",
                    "Un <b>árbol de decisión</b> es una serie de preguntas como «¿el golpe "
                    "fue mayor que X?». Un <b>Random Forest</b> combina muchos árboles "
                    "distintos, y así se equivoca menos que uno solo.<br><br>Promediando "
                    f"sus opiniones, la probabilidad de caída es <b>{prob_c:.0%}</b>: "
                    + ("supera el umbral, así que el sistema dice <b>caída</b>."
                       if prob_c >= umbral else
                       "no supera el umbral, así que el sistema dice <b>sin caída</b>."),
                    "verde")

    seccion("En general", "¿Qué números mira más el modelo?")
    imp = importancias.head(10)[::-1]
    fig_imp = go.Figure(go.Bar(
        x=imp.values, y=[nombre_legible(f) for f in imp.index], orientation="h",
        marker=dict(color=imp.values, colorscale=[[0, "#BFDBFE"], [1, AZUL]],
                    line=dict(width=0)),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    st.plotly_chart(layout_base(fig_imp, 380, xaxis_title="Importancia"),
                    width="stretch", config=SIN_BARRA)
    nota("Lo que más pesa es cómo se mueve el <b>eje Z</b>: al caer, la muñeca cambia "
         "bruscamente en esa dirección.")

    with st.expander("Compara dos movimientos", icon=":material/compare_arrows:"):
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
                                     mode="lines", line=dict(color=color, width=1.4),
                                     opacity=0.5, name=act, legendgroup=act,
                                     showlegend=j == 0)
        st.plotly_chart(layout_base(comp_fig, 320,
                                    xaxis_title="Dentro de la ventana (muestras)",
                                    yaxis_title="Intensidad total (m/s²)"),
                        width="stretch", config=SIN_BARRA)
        st.caption("Cada línea es una persona distinta. Observa la altura de los picos y "
                   "cuánto se agitan las líneas.")

# ======================================================================== RETO
with tab_reto:
    seccion("Desafío", "¿Reconoces una caída mejor que la IA?",
            "Te mostramos el movimiento de una grabación que el modelo nunca vio, sin "
            "decirte qué es. Decide tú y compara tu respuesta con la del modelo.")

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
    m1.metric("Tus aciertos", f"{pts['tu']} / {pts['rondas']}")
    m2.metric("Aciertos de la IA", f"{pts['modelo']} / {pts['rondas']}")
    m3.metric("Rondas jugadas", pts["rondas"])

    r = prueba_df.loc[ss["reto_idx"]]
    senal_reto = cargar_senal(r.ruta)
    st.plotly_chart(grafica_senal(senal_reto, None, marcar_golpe=False, alto=300),
                    width="stretch", key="grafica_reto", config=SIN_BARRA)

    if ss["reto_respuesta"] is None:
        nota("Pista: en una caída suele haber un pico muy alto (el golpe) y después poca "
             "agitación. Caminar o trotar se ven como ondas que se repiten.")
        b1, b2 = st.columns(2)
        b1.button("Fue una caída", icon=":material/warning:", on_click=responder,
                  args=(True,), width="stretch", type="primary")
        b2.button("Fue una actividad cotidiana", icon=":material/directions_walk:",
                  on_click=responder, args=(False,), width="stretch")
    else:
        tu_ok = ss["reto_respuesta"] == bool(r.es_caida)
        mod_caida = r.prob >= umbral
        mod_ok = mod_caida == bool(r.es_caida)
        a, b, c = st.columns(3, gap="medium")
        with a:
            tarjeta("objetivo", "En realidad era", f"<b>{r.actividad}</b>",
                    "rojo" if r.es_caida else "verde")
        with b:
            tarjeta("check" if tu_ok else "x", "Tu respuesta",
                    ("Caída" if ss["reto_respuesta"] else "Actividad cotidiana")
                    + (" · acertaste" if tu_ok else " · fallaste"),
                    "verde" if tu_ok else "rojo")
        with c:
            tarjeta("chip", "Respuesta de la IA",
                    f"{'Caída' if mod_caida else 'Actividad cotidiana'} "
                    f"({r.prob:.0%}) · {'acertó' if mod_ok else 'falló'}",
                    "verde" if mod_ok else "rojo")
        st.write("")
        st.button("Siguiente movimiento", icon=":material/arrow_forward:",
                  on_click=nueva_ronda, type="primary")
    st.button("Reiniciar marcador", icon=":material/restart_alt:", on_click=reiniciar)

# ======================================================================== RENDIMIENTO
with tab_calidad:
    seccion("Resultados", "¿Qué tan bueno es el sistema?")
    q1, q2, q3 = st.columns(3, gap="medium")
    with q1:
        tarjeta("objetivo", "92,55 % de exactitud",
                "De cada 100 grabaciones, clasifica bien unas 93 (validación cruzada con "
                "todos los datos del proyecto).", "azul")
    with q2:
        tarjeta("barras", "97,41 % de ROC-AUC",
                "Mide qué tan bien separa caídas de actividades. 50 % sería adivinar al "
                "azar; 100 % sería perfecto.", "violeta")
    with q3:
        tarjeta("premio", "El mejor de 5 algoritmos",
                "Se compararon cinco técnicas y Random Forest fue la que mejor equilibró "
                "aciertos y errores.", "ambar")

    pdf = probabilidades_prueba()
    seccion("El dilema del umbral", "¿Falsas alarmas o caídas perdidas?",
            "El sistema puede equivocarse de dos formas: avisar sin que haya caída "
            "(falsa alarma) o no avisar cuando sí la hubo (caída perdida). El umbral "
            "decide desde qué probabilidad suena la alarma. Muévelo y observa qué pasa "
            f"con las {len(pdf)} grabaciones de prueba.")
    st.slider("Umbral de alarma: suena si la probabilidad de caída supera…",
              0.05, 0.95, step=0.05, key="umbral", format="%.2f")
    umbral = ss["umbral"]
    y = pdf["es_caida"].to_numpy()
    p = pdf["prob"].to_numpy()
    pred = p >= umbral
    vp, fn = int((pred & y).sum()), int((~pred & y).sum())
    fp, vn = int((pred & ~y).sum()), int((~pred & ~y).sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Aciertos", f"{(vp + vn) / len(y):.0%}")
    k2.metric("Caídas detectadas", f"{vp} de {vp + fn}")
    k3.metric("Caídas perdidas", fn)
    k4.metric("Falsas alarmas", fp)

    izq_u, der_u = st.columns(2, gap="large")
    with izq_u:
        cm = go.Figure(go.Heatmap(
            z=[[vn, fp], [fn, vp]],
            x=["Dijo: sin caída", "Dijo: caída"], y=["Era: actividad", "Era: caída"],
            text=[[f"<b>{vn}</b><br>correctas", f"<b>{fp}</b><br>falsas alarmas"],
                  [f"<b>{fn}</b><br>caídas perdidas", f"<b>{vp}</b><br>correctas"]],
            texttemplate="%{text}", textfont=dict(size=16, family=FUENTE),
            colorscale=[[0, "#F5F8FF"], [1, "#93B4F5"]], showscale=False,
            hoverinfo="skip", xgap=4, ygap=4))
        layout_base(cm, 340, title=dict(text="Aciertos y errores",
                                        font=dict(size=14, color=TINTA)))
        cm.update_layout(yaxis_autorange="reversed")
        cm.update_xaxes(showgrid=False)
        cm.update_yaxes(showgrid=False)
        st.plotly_chart(cm, width="stretch", config=SIN_BARRA)
    with der_u:
        umbrales = np.linspace(0.05, 0.95, 19)
        cu = make_subplots(specs=[[{"secondary_y": True}]])
        cu.add_scatter(x=umbrales, y=[((p >= t) & y).sum() / max(1, y.sum())
                                      for t in umbrales],
                       name="Caídas detectadas", line=dict(color=VERDE, width=3))
        cu.add_scatter(x=umbrales, y=[((p >= t) & ~y).sum() for t in umbrales],
                       name="Falsas alarmas", line=dict(color=ROJO, width=3),
                       secondary_y=True)
        cu.add_vline(x=umbral, line_dash="dash", line_color=TINTA,
                     annotation_text="tu umbral")
        layout_base(cu, 360, title=dict(text="Más umbral: menos alarmas, más caídas "
                                             "perdidas", font=dict(size=14, color=TINTA)))
        cu.update_layout(legend=dict(orientation="h", y=-0.3, x=0),
                         margin=dict(l=8, r=8, t=40, b=80))
        cu.update_xaxes(title_text="Umbral", tickformat=".0%")
        cu.update_yaxes(title_text="Caídas detectadas", tickformat=".0%",
                        range=[0, 1.05], secondary_y=False)
        cu.update_yaxes(title_text="Falsas alarmas", secondary_y=True, showgrid=False,
                        rangemode="tozero")
        st.plotly_chart(cu, width="stretch", config=SIN_BARRA)
    nota("Para una persona mayor que vive sola suele preferirse un umbral bajo: es mejor "
         "una falsa alarma que una caída sin atender. Este umbral también se usa en "
         "«Pruébalo» y en el «Reto».", "escudo")

    with st.expander("¿En qué grabaciones se equivoca?", icon=":material/error:"):
        err = pdf[pred != y]
        if err.empty:
            st.success("Con este umbral no se equivoca en ninguna grabación de prueba.")
        else:
            st.dataframe(pd.DataFrame({
                "Movimiento": err["actividad"], "Persona": err["sujeto"].str[1:],
                "Intento": err["repeticion"].str[1:],
                "Probabilidad de caída": err["prob"]}).sort_values(
                    "Probabilidad de caída"),
                hide_index=True, width="stretch",
                column_config={"Probabilidad de caída": st.column_config.ProgressColumn(
                    format="%.2f", min_value=0, max_value=1)})
            st.caption("Puedes buscar estas grabaciones en «Pruébalo» para ver por qué "
                       "confunden al modelo.")

    seccion("Comparativa", "Cinco algoritmos, un ganador",
            "El F1-score combina en un solo número cuántas caídas detecta y cuántas "
            "falsas alarmas da. Más alto es mejor.")
    comp = pd.DataFrame({
        "Algoritmo": ["Random Forest", "Árbol de decisión", "KNN (vecinos cercanos)",
                      "Red neuronal", "SVM"],
        "F1": [0.8909, 0.8307, 0.7739, 0.7226, 0.6793],
    })
    fig_comp = go.Figure(go.Bar(
        x=comp["F1"], y=comp["Algoritmo"], orientation="h",
        marker=dict(color=[AZUL] + ["#CBD5E1"] * 4, line=dict(width=0)),
        text=comp["F1"].map("{:.3f}".format), textposition="outside",
        textfont=dict(color=TINTA, size=13)))
    st.plotly_chart(layout_base(fig_comp, 290, xaxis_range=[0, 1],
                                yaxis_autorange="reversed", xaxis_title="F1-score"),
                    width="stretch", config=SIN_BARRA)

    with st.expander("Gráficas originales del proyecto", icon=":material/image:"):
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
    seccion("Glosario", "Las palabras clave, sin tecnicismos")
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
        ("Machine Learning", "Técnica en la que la computadora aprende patrones a partir "
         "de ejemplos, en lugar de seguir reglas escritas a mano."),
        ("Árbol de decisión", "Un modelo que decide haciendo preguntas encadenadas, como "
         "«¿el golpe fue mayor que 30?»."),
        ("Random Forest", "Un «bosque» de muchos árboles de decisión que votan. La "
         "decisión final combina todas sus opiniones."),
        ("Entrenamiento", "La etapa en la que el modelo aprende con ejemplos de los que "
         "ya se conoce la respuesta."),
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
        with col:
            html("".join(f'<div class="termino"><b>{t}</b><span>{d}</span></div>'
                         for t, d in parte))

html(f"""
<div class="pie">
  <div><b>WristFall</b> · Sistema de detección de caídas con Machine Learning<br>
  Melissa García · Facultad de Ingeniería, Universidad EAN</div>
  <div>Datos: UMAFall y WEDA-Fall · <a
  href="https://github.com/DevMGcode/FallDetection-ML-System__WristFall__"
  target="_blank">Ver el código en GitHub →</a></div>
</div>
""")
