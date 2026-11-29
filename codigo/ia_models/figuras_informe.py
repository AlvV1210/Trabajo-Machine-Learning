"""Figuras explicativas del Hito 3 para el informe (no entrena nada: usa los resultados guardados).

Uso: python codigo/ia_models/figuras_informe.py
Salidas en docs/reportes/hito3/: informe_f2_antes_despues.png, informe_f1_niveles.png, informe_f1_resumen.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import rutas  # noqa: E402
import inferencia as inf  # noqa: E402

DATA, REP = rutas.DATOS, rutas.REP_H3
COLOR = {"Bajo": "#7fbf7b", "Moderado": "#f2c94c", "Alto": "#f2994a", "Crítico": "#d64545"}
NIVELES = list(COLOR)


def frente2_antes_despues() -> None:
    """Mismo mes de datos: telemetría del Hito 1 (puntos al azar) frente a la red de sensores del Hito 3."""
    h1 = pd.read_csv(DATA / "dataset_frente2_hito1_final.csv")
    h3 = pd.read_csv(DATA / "dataset_frente2_hito3_realista.csv", parse_dates=["fecha_hora"])
    est = pd.read_csv(DATA / "estaciones_sensores.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True, sharey=True)
    g = h1[h1["Nivel_Riesgo"] >= 2]
    ax[0].scatter(h1["longitud"], h1["latitud"], s=2, color="#c9d3c9")
    ax[0].scatter(g["longitud"], g["latitud"], s=5, color=COLOR["Crítico"], alpha=0.6)
    ax[0].set_title(f"Hito 1: {len(h1):,} puntos repartidos al azar, sin fecha\n{len(g):,} amenazas altas o críticas a la vez", fontsize=11)
    ult = h3[h3["fecha_hora"] >= h3["fecha_hora"].max() - pd.Timedelta(days=30)]
    gu = ult[ult["Nivel_Riesgo"] >= 2]
    ax[1].scatter(est["longitud"], est["latitud"], s=38, marker="D", color="#37474f", label=f"{len(est)} cámaras y sensores")
    ax[1].scatter(gu["longitud"], gu["latitud"], s=110, color=COLOR["Crítico"], edgecolor="black", label=f"{len(gu)} incursiones graves en 30 días")
    ax[1].set_title(f"Hito 3: red de {len(est)} estaciones con fecha y hora\n{len(ult)} eventos en el último mes, la mayoría fauna", fontsize=11)
    ax[1].legend(loc="lower left", fontsize=9)
    for a in ax:
        a.set_xlabel("longitud"); a.grid(alpha=0.2)
    ax[0].set_ylabel("latitud")
    plt.tight_layout(); plt.savefig(REP / "informe_f2_antes_despues.png", dpi=170); plt.close()


def frente1_niveles() -> None:
    """¿Se cumplió lo que anunciaba cada nivel de atención? (prueba 2025-2026)."""
    m = json.loads((REP / "metricas_hito3.json").read_text(encoding="utf-8"))["frente_1"]["perdida_30d"]
    wf = pd.read_csv(DATA / "walkforward_perdida_30d.csv")
    nv = inf.nivel_deforestacion(wf["prob_evento"], wf["Hurdle LightGBM"], m["deteccion"]["umbral"]).to_numpy()
    t = wf.assign(n=nv).groupby("n").agg(pct=("evento_30d", "mean"), ha=("perdida_30d", "mean"), casos=("n", "size")).reindex(range(4))
    sem = wf["semana_inicio"].nunique()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    b = ax.bar(NIVELES, t["pct"] * 100, color=list(COLOR.values()))
    ax.bar_label(b, [f"{v:.0%}" for v in t["pct"]], padding=3, fontsize=12)
    ax.set_ylim(0, 115); ax.set_ylabel("% de casos en que sí se perdió bosque")
    ax.set_title("De cada 100 cuadrantes puestos en un nivel,\n¿cuántos perdieron bosque el mes siguiente?", fontsize=11)
    ax.set_xticks(range(4), [f"{n}\n({c / sem:.0f} por semana)" if c / sem >= 3 else f"{n}\n({c / sem:.1f} por semana)" for n, c in zip(NIVELES, t["casos"])])
    ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(REP / "informe_f1_niveles.png", dpi=170); plt.close()
    (REP / "niveles_atencion.json").write_text(json.dumps({
        NIVELES[k]: {"acierto": float(t.at[k, "pct"]), "ha_promedio": float(t.at[k, "ha"]), "cuadrantes_por_semana": float(t.at[k, "casos"] / sem)}
        for k in range(4)}, indent=2, ensure_ascii=False), encoding="utf-8")


def frente1_resumen() -> None:
    """Comparación sencilla: error en hectáreas y bosque cubierto patrullando 1 de cada 5 cuadrantes."""
    m = json.loads((REP / "metricas_hito3.json").read_text(encoding="utf-8"))["frente_1"]["perdida_30d"]["comparativa"]
    nombres = {"Persistencia": "Repetir el mes\nanterior", "Árbol baseline (Hito 2)": "Árbol\n(Hito 2)", "Random Forest": "Random\nForest",
               "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Hurdle LightGBM": "Modelo elegido\n(dos etapas)"}
    col = ["#1b5e3b" if k == "Hurdle LightGBM" else "#b9c7bd" for k in nombres]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
    b = ax[0].bar(list(nombres.values()), [m[k]["MAE"] for k in nombres], color=col)
    ax[0].bar_label(b, [f"{m[k]['MAE']:.2f}" for k in nombres], padding=3)
    ax[0].set_title("Error promedio al estimar hectáreas (menos es mejor)", fontsize=11); ax[0].set_ylabel("hectáreas por cuadrante")
    b = ax[1].bar(list(nombres.values()), [m[k]["Captura_top20"] * 100 for k in nombres], color=col)
    ax[1].bar_label(b, [f"{m[k]['Captura_top20']:.0%}" for k in nombres], padding=3)
    ax[1].axhline(20, color="#888", ls="--", lw=1); ax[1].text(-0.4, 22, "eligiendo al azar: 20 %", ha="left", fontsize=9, color="#555")
    ax[1].set_title("Bosque perdido que se habría cubierto patrullando\n1 de cada 5 cuadrantes (más es mejor)", fontsize=11); ax[1].set_ylabel("% de la pérdida real")
    ax[1].set_ylim(0, 100)
    for a in ax:
        a.grid(axis="y", alpha=0.25); a.spines[["top", "right"]].set_visible(False); a.tick_params(axis="x", labelsize=8.5)
    plt.tight_layout(); plt.savefig(REP / "informe_f1_resumen.png", dpi=170); plt.close()


NOMBRES = {
    "perdida_ewm_4": "Pérdida reciente del cuadrante (promedio de 4 semanas)", "perdida_ewm_12": "Pérdida reciente (promedio de 12 semanas)",
    "presion_antropica": "Minería + agricultura + caminos en el cuadrante", "perdida_suma_8s": "Pérdida en las últimas 8 semanas",
    "tasa_deforestacion_ha_anio": "Deforestación histórica 2001-2022", "perdida_suma_26s": "Pérdida en los últimos 6 meses",
    "perdida_media_hist": "Pérdida media histórica del cuadrante", "perdida_biomasa_t": "Biomasa perdida históricamente",
    "perdida_suma_52s": "Pérdida en el último año", "perdida_suma_12s": "Pérdida en las últimas 12 semanas", "perdida_suma_4s": "Pérdida en el último mes",
    "semanas_activas_52s": "Semanas con pérdida en el último año", "semanas_activas_12s": "Semanas con pérdida en 12 semanas",
    "region_perdida_12s": "Pérdida en toda la zona (12 semanas)", "region_perdida_4s": "Pérdida en toda la zona (4 semanas)",
    "cuota_celda_52s": "Parte de la pérdida anual que aporta el cuadrante", "mb_mineria": "Fracción del cuadrante con minería",
    "mb_agropecuario": "Fracción con uso agropecuario", "mb_bosque": "Fracción con bosque", "cobertura_anp": "Fracción dentro de la reserva",
    "semanas_desde_ultima": "Semanas desde la última pérdida", "perdida_max_12s": "Mayor pérdida semanal en 12 semanas",
    "precip_suma_12s": "Lluvia acumulada en 12 semanas", "precip_suma_4s": "Lluvia acumulada en 4 semanas", "mb_bosque_inundable": "Fracción de bosque inundable",
    "temperatura_media_mm3": "Temperatura (media de 3 semanas)", "humedad_media_mm3": "Humedad (media de 3 semanas)", "mb_expansion_agro": "Expansión agropecuaria 2001-2022",
    "es_amenaza": "Es una amenaza (no fauna)", "clase": "Qué se detectó (clase)", "es_noche": "Ocurrió de noche", "en_zona_amortiguamiento": "Está en la zona de amortiguamiento",
    "distancia_limite_m": "Distancia al límite de la reserva", "amenazas_7d_estacion": "Reincidencia en la estación (7 días)", "densidad_telemetria": "Confianza / distancia al límite",
    "distancia_a_carretera_m": "Distancia a una carretera", "en_zona_intangible": "Está dentro de la reserva", "confidence_score": "Certeza del detector",
}


def importancia() -> None:
    """Variables que más pesan en cada modelo, con nombres comprensibles."""
    m = json.loads((REP / "metricas_hito3.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.6))
    for a, datos, tit, col in [(ax[0], m["frente_1"]["importancia_permutacion"][:8], "Frente 1 · ¿perderá bosque el cuadrante?", "#1b5e3b"),
                               (ax[1], m["frente_2"]["importancia_permutacion"][:8], "Frente 2 · ¿qué nivel de riesgo tiene la detección?", "#f2994a")]:
        t = pd.DataFrame(datos).iloc[::-1]
        a.barh([NOMBRES.get(v, v) for v in t["variable"]], t["importancia"], color=col)
        a.set_title(tit, fontsize=11); a.set_xlabel("cuánto empeora el modelo si se desordena la variable")
        a.spines[["top", "right"]].set_visible(False); a.tick_params(axis="y", labelsize=8.5); a.locator_params(axis="x", nbins=5)
    plt.tight_layout(); plt.savefig(rutas.REP_H4 / "h4_importancia.png", dpi=170); plt.close()


def arquitectura() -> None:
    """Diagrama del flujo de datos desde las fuentes hasta la decisión."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(12.5, 6.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    def caja(x, y, w, h, titulo, texto, color, tc="#1f2d24"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=color, ec="#1b5e3b", lw=1.2))
        ax.text(x + w / 2, y + h - 2.6, titulo, ha="center", va="top", fontsize=9.5, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h - 6.8, texto, ha="center", va="top", fontsize=8, color=tc, linespacing=1.35)

    def flecha(x0, y0, x1, y1, estilo="-|>", color="#1b5e3b", ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle=estilo, color=color, lw=1.4, ls=ls))

    fuentes = [("Geobosques", "alertas satelitales\nsemanales"), ("SENAMHI", "clima semanal"), ("MapBiomas · SERNANP", "uso del suelo\ny límites"),
               ("Módulo de IA", "cámaras y audio\n(simulado)"), ("Guardaparques", "reportes, fotos,\nimágenes de dron")]
    for k, (t, d) in enumerate(fuentes):
        caja(2 + k * 19.6, 82, 17.5, 15, t, d, "#eef5ee")
        flecha(10.7 + k * 19.6, 81.5, 10.7 + k * 19.6, 76.5)
    caja(2, 61, 96, 15, "Base de datos común (SQLite, trasladable a PostgreSQL)",
         "detecciones (estado «nueva» → «procesada») · semanas de alertas · pronósticos · alertas · validaciones de campo", "#dfeee2")
    flecha(30, 60.5, 30, 55.5); flecha(70, 60.5, 70, 55.5)
    caja(8, 39, 40, 16, "Frente 1 · Pronóstico de pérdida de bosque", "54 variables por cuadrante y semana\nmodelo en dos etapas (LightGBM) · 7 y 30 días", "#1b5e3b", "white")
    caja(52, 39, 40, 16, "Frente 2 · Riesgo de incursión", "zona, hora, reincidencia y tipo de objeto\nLightGBM · Bajo, Moderado, Alto, Crítico", "#1b5e3b", "white")
    flecha(28, 38.5, 40, 33.5); flecha(72, 38.5, 60, 33.5)
    caja(14, 19, 72, 14, "Dashboard (Streamlit)", "Inicio · Mapa por cuadrantes · Plan de patrullaje y estrategias · Alertas · Impacto ODS · Estado del sistema", "#f2c94c")
    flecha(50, 18.5, 50, 13.5)
    caja(26, 1, 48, 12, "Decisión y verificación en campo", "la jefatura decide · el guardaparque confirma o corrige cada alerta", "#eef5ee")
    ax.annotate("", xy=(98, 68), xytext=(74.5, 7), arrowprops=dict(arrowstyle="-|>", color="#d64545", lw=1.4, ls="--", connectionstyle="arc3,rad=0.35"))
    ax.text(88, 3, "validaciones y\nsemanas nuevas", fontsize=8, color="#d64545", ha="center")
    ax.annotate("", xy=(8, 47), xytext=(2, 61), arrowprops=dict(arrowstyle="-|>", color="#d64545", lw=1.4, ls="--", connectionstyle="arc3,rad=0.4"))
    ax.text(0.5, 21, "monitoreo y\nreentrenamiento\ncon puerta\nde calidad", fontsize=8, color="#d64545", ha="left")
    plt.savefig(rutas.REP_H4 / "h4_arquitectura.png", dpi=170, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    rutas.REP_H4.mkdir(parents=True, exist_ok=True)
    frente2_antes_despues(); frente1_niveles(); frente1_resumen(); importancia(); arquitectura()
    print("Figuras guardadas en", REP)
