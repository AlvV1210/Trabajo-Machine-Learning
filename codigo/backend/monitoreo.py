"""Monitoreo de los modelos en operación (MLOps · Hito 4).

Responde, sin entrenar nada, tres preguntas que la jefatura o el equipo técnico deben poder contestar:
    1. ¿Qué modelos están en uso y con qué datos se entrenaron?          -> estado_modelos()
    2. ¿Los datos que llegan se parecen a los del entrenamiento?          -> deriva_frente1(), deriva_frente2()
    3. ¿El pronóstico sigue acertando con las semanas nuevas?             -> seguimiento()
y resume todo en una recomendación: seguir igual o reentrenar           -> recomendacion()

La deriva de la pérdida se mide con el Índice de Estabilidad Poblacional (PSI): compara cómo se reparten los valores
en dos periodos (menos de 0,10 = estable; 0,10 a 0,25 = vigilar; más de 0,25 = cambió). El clima, que es un solo valor por
semana, se compara por la diferencia de promedios medida en desviaciones estándar (0,5 = vigilar; 1,0 = cambió).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base_datos_comun as bd  # noqa: E402
import rutas  # noqa: E402
from features import AMENAZAS  # noqa: E402

SEMANAS_RECIENTES = 12
UMBRAL_REENTRENAR = {"semanas_nuevas": 8, "recall_minimo": 0.60, "psi": 0.25, "correcciones": 30}


def psi(ref: np.ndarray, act: np.ndarray, cortes: list[float]) -> float:
    b = [-np.inf, *cortes, np.inf]
    p = np.histogram(ref, b)[0] / max(len(ref), 1) + 1e-4
    q = np.histogram(act, b)[0] / max(len(act), 1) + 1e-4
    return float(np.sum((q - p) * np.log(q / p)))


def semaforo_psi(v: float) -> str:
    return "🟢 Estable" if v < 0.10 else "🟡 Vigilar" if v < 0.25 else "🔴 Cambió"


def estado_modelos() -> list[dict]:
    out = []
    for nombre, archivo, uso in [("Frente 1 · pérdida de bosque", "frente1_meta.json", "Pronóstico a 7 y 30 días por cuadrante (dos etapas, LightGBM)"),
                                 ("Frente 2 · riesgo de incursión", "frente2_meta.json", "Nivel de riesgo de cada detección (LightGBM)")]:
        m = json.loads((rutas.MODELOS / archivo).read_text(encoding="utf-8"))
        out.append({"Modelo": nombre, "Versión": str(m.get("version", "1.0")), "Entrenado el": m.get("entrenado", "—"),
                    "Datos hasta": m.get("datos_hasta", "—"), "Registros de entrenamiento": m.get("registros", "—"), "Para qué se usa": uso})
    return out


def deriva_frente1() -> pd.DataFrame:
    """Compara las últimas 12 semanas del panel (incluidas las cargadas desde el dashboard) con los mismos meses de años anteriores."""
    panel = bd.panel_frente1()
    semanas = np.sort(panel["semana_inicio"].unique())
    rec = panel[panel["semana_inicio"].isin(semanas[-SEMANAS_RECIENTES:])]
    ref = panel[panel["semana_inicio"].isin(semanas[:-SEMANAS_RECIENTES])]
    # se compara con los mismos meses de años anteriores, para no confundir la estación del año con un cambio real
    ref = ref[ref["semana_inicio"].dt.month.isin(rec["semana_inicio"].dt.month.unique())]
    v = psi(ref["perdida_ha"].to_numpy(), rec["perdida_ha"].to_numpy(), [0.001, 1, 5])
    filas = [{"Variable": "Pérdida de bosque por cuadrante y semana (ha)", "Mismos meses, años anteriores": round(float(ref["perdida_ha"].mean()), 2),
              "Últimas 12 semanas": round(float(rec["perdida_ha"].mean()), 2), "Medida del cambio": f"PSI {v:.2f}", "Estado": semaforo_psi(v)}]
    # el clima es un solo valor por semana (una estación): se compara el promedio semanal en desviaciones estándar
    rs, fs = rec.groupby("semana_inicio").first(), ref.groupby("semana_inicio").first()
    for col, nombre in [("precipitacion_suma", "Lluvia semanal (mm)"), ("temperatura_media", "Temperatura media (°C)"), ("humedad_media", "Humedad media (%)")]:
        z = abs(rs[col].mean() - fs[col].mean()) / max(fs[col].std(), 1e-9)
        filas.append({"Variable": nombre, "Mismos meses, años anteriores": round(float(fs[col].mean()), 2),
                      "Últimas 12 semanas": round(float(rs[col].mean()), 2), "Medida del cambio": f"{z:.1f} desv. estándar",
                      "Estado": "🟢 Estable" if z < 0.5 else "🟡 Vigilar" if z < 1.0 else "🔴 Cambió"})
    return pd.DataFrame(filas)


def deriva_frente2() -> pd.DataFrame:
    ev = bd.leer("""SELECT d.fecha_hora, d.origen, d.confidence_score, p.clase, p.nivel FROM detecciones d
                    JOIN predicciones_riesgo p USING(evento_id)""")
    ev["fecha_hora"] = pd.to_datetime(ev["fecha_hora"])
    corte = ev["fecha_hora"].max()
    rec, ref = ev[ev["fecha_hora"] > corte - pd.Timedelta(days=30)], ev[ev["fecha_hora"] <= corte - pd.Timedelta(days=30)]
    filas = []
    for nombre, f in [("Detecciones por semana", lambda d, dias: len(d) / (dias / 7)),
                      ("Amenazas entre las detecciones (%)", lambda d, dias: 100 * d["clase"].isin(AMENAZAS).mean()),
                      ("Detecciones de nivel Alto o Crítico (%)", lambda d, dias: 100 * (d["nivel"] >= 2).mean()),
                      ("Certeza media del detector (%)", lambda d, dias: 100 * d["confidence_score"].mean())]:
        a = f(ref, max((ref["fecha_hora"].max() - ref["fecha_hora"].min()).days, 1)); b = f(rec, 30)
        cambio = (b - a) / a if a else 0.0
        filas.append({"Indicador": nombre, "Histórico": round(float(a), 1), "Últimos 30 días": round(float(b), 1),
                      "Estado": "🟢 Similar" if abs(cambio) < 0.25 else "🟡 Vigilar" if abs(cambio) < 0.6 else "🔴 Cambió"})
    return pd.DataFrame(filas)


def seguimiento() -> pd.DataFrame:
    """Acierto del pronóstico a 7 días en cada semana cargada desde que el sistema está en operación."""
    t = bd.leer("SELECT * FROM seguimiento_modelo ORDER BY semana")
    if t.empty:
        return t
    t["avisadas_pct"] = np.where(t["cuadrantes_con_perdida"] > 0, t["avisados"] / t["cuadrantes_con_perdida"].clip(lower=1), np.nan)
    t["confirmados_pct"] = np.where(t["avisos"] > 0, t["avisos_confirmados"] / t["avisos"].clip(lower=1), np.nan)
    t["cubierto_top20_pct"] = np.where(t["ha_reales"] > 0, t["ha_en_top20"] / t["ha_reales"].clip(lower=1e-9), np.nan)
    return t


def validaciones() -> dict:
    v = bd.leer("SELECT * FROM validaciones")
    if v.empty:
        return {"total": 0, "confirmadas": 0, "falsas": 0, "corregidas": 0}
    return {"total": len(v), "confirmadas": int((v["resultado"] == "Confirmada").sum()),
            "falsas": int((v["resultado"] == "Falsa alarma").sum()), "corregidas": int((v["resultado"] == "Otro nivel").sum())}


def recomendacion() -> dict:
    """Regla simple y explícita para decidir si conviene reentrenar."""
    motivos = []
    nuevas = int(bd.leer("SELECT COUNT(DISTINCT semana) n FROM semanas_extra")["n"].iloc[0])
    if nuevas >= UMBRAL_REENTRENAR["semanas_nuevas"]:
        motivos.append(f"hay {nuevas} semanas nuevas que el modelo de deforestación no conoce")
    seg = seguimiento()
    if len(seg) >= 4:
        ult = seg.tail(4)
        r = ult["avisados"].sum() / max(ult["cuadrantes_con_perdida"].sum(), 1)
        if r < UMBRAL_REENTRENAR["recall_minimo"]:
            motivos.append(f"en las últimas 4 semanas solo se avisó el {r:.0%} de las pérdidas")
    v = validaciones()
    if v["falsas"] + v["corregidas"] >= UMBRAL_REENTRENAR["correcciones"]:
        motivos.append(f"los guardaparques corrigieron {v['falsas'] + v['corregidas']} alertas")
    return {"reentrenar": bool(motivos), "motivos": motivos, "semanas_nuevas": nuevas,
            "comando": "python codigo/ia_models/reentrenar.py"}
