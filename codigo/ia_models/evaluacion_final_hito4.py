"""Hito 4 · Evaluación final, impacto ODS y análisis de sesgos.

No cambia los modelos: usa los pronósticos fuera de muestra del Hito 3 (walk-forward) y responde
las preguntas del informe final:

  1. ¿Qué aporta cada grupo de variables? (ablación: historia, presión regional, clima, territorio).
     Responde también al «modelado según variables agrometeorológicas».
  2. ¿El desempeño se mantiene en el tiempo? (estabilidad bloque a bloque).
  3. ¿El sistema trata igual a todos los sectores del bosque? (sesgos por zona, causa, tipo de bosque,
     temporada, semanas sin dato climático y focos nuevos).
  4. ¿Cuánto bosque y CO2 se podría evitar? (escenarios de impacto ODS 13) y qué aporta al ODS 15.
  5. Frente 2: desempeño por tipo de sensor, zona y horario; alertas que dependen solo de la presencia
     de personas (riesgo ético de afectar a usuarios legítimos del bosque).

Uso:  python codigo/ia_models/evaluacion_final_hito4.py            (≈ 6 min; con --rapido omite la ablación)
Salidas: docs/reportes/hito4/metricas_hito4.json y figuras h4_*.png
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import rutas  # noqa: E402
from features import (AMENAZAS, CATEGORICAS, CLIMA, CO2_POR_C, ESTATICAS, FAUNA, MOVILES, NIVELES, T_C_POR_HA,  # noqa: E402
                      cargar_frente1, cargar_frente2, construir_features_frente1, matriz_frente2)
from modelado_avanzado_hito3 import INICIO_TEST, PASO_SEMANAS, HurdleRegressor  # noqa: E402

warnings.filterwarnings("ignore")
DATA, REP3, REP = rutas.DATOS, rutas.REP_H3, rutas.REP_H4
REP.mkdir(parents=True, exist_ok=True)
VERDE, GRIS = "#1b5e3b", "#b9c7bd"
COLOR = {"Bajo": "#7fbf7b", "Moderado": "#f2c94c", "Alto": "#f2994a", "Crítico": "#d64545"}
FRACCION_CARBONO = 0.47                       # IPCC: fracción de carbono de la biomasa seca
BIOMASA_POR_HA = T_C_POR_HA / FRACCION_CARBONO  # ≈ 295.5 t de biomasa por hectárea
CO2_POR_HA = T_C_POR_HA * CO2_POR_C             # ≈ 509.3 t de CO2 por hectárea


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def captura(R: pd.DataFrame, tgt: str, col: str, frac: float = 0.20) -> float:
    sem = [g for _, g in R.groupby("semana_inicio") if g[tgt].sum() > 0]
    return float(np.mean([g.nlargest(max(1, int(len(g) * frac)), col)[tgt].sum() / g[tgt].sum() for g in sem]))


# --------------------------------------------------------------------------- #
# 1. Ablación por grupos de variables
# --------------------------------------------------------------------------- #
def grupos_de_variables(F: list[str]) -> dict[str, list[str]]:
    clima = [f for f in F if any(f.startswith(c) for c in CLIMA) or f.startswith(("precip_", "deficit_", "mes_", "temporada"))]
    region = [f for f in F if f.startswith(("region_", "cuota_"))]
    territorio = [f for f in F if f in ESTATICAS + CATEGORICAS + ["presion_antropica", "en_reserva"]]
    historia = [f for f in F if f not in clima + region + territorio]
    return {"Historia de pérdida del cuadrante": historia, "Presión en toda la zona": region,
            "Clima y calendario (agrometeorología)": clima, "Territorio (uso del suelo, protección)": territorio}


def ablacion(df: pd.DataFrame, F: list[str], params: dict) -> dict:
    """Walk-forward del modelo elegido (30 días) quitando un grupo de variables cada vez."""
    semanas = np.sort(df["semana_inicio"].unique())
    tgt, h = "perdida_30d", 4
    D = df.dropna(subset=[tgt])
    grupos = grupos_de_variables(F)
    variantes = {"Todas las variables": F, **{f"Sin: {g}": [f for f in F if f not in cols] for g, cols in grupos.items()},
                 "Solo clima y calendario": grupos["Clima y calendario (agrometeorología)"]}
    out = {}
    for nombre, cols in variantes.items():
        partes = []
        for i in range(int(len(semanas) * INICIO_TEST), len(semanas) - h, PASO_SEMANAS):
            tr = D[D["semana_inicio"] <= semanas[i - h]]
            te = D[D["semana_inicio"].isin(semanas[i:i + PASO_SEMANAS])]
            m = HurdleRegressor(params, params).fit(tr[cols], tr[tgt])
            partes.append(te[["semana_inicio", tgt]].assign(p=m.predict_proba(te[cols]), ha=m.predict(te[cols])))
        R = pd.concat(partes)
        out[nombre] = {"n_variables": len(cols), "ROC_AUC": float(roc_auc_score(R[tgt] > 0, R["p"])),
                       "PR_AUC": float(average_precision_score(R[tgt] > 0, R["p"])),
                       "MAE": float(mean_absolute_error(R[tgt], R["ha"])), "Captura_top20": captura(R, tgt, "ha")}
        log(f"   {nombre}: AUC {out[nombre]['ROC_AUC']:.3f} · captura {out[nombre]['Captura_top20']:.1%} · MAE {out[nombre]['MAE']:.3f}")
    res = {"grupos": {g: len(c) for g, c in grupos.items()}, "resultados": out}
    figura_ablacion(res)
    return res


def figura_ablacion(res: dict) -> None:
    out = res["resultados"]
    nombres = {"Todas las variables": "Todas las variables (modelo final)", "Sin: Historia de pérdida del cuadrante": "Sin la historia del cuadrante",
               "Sin: Presión en toda la zona": "Sin la presión de toda la zona", "Sin: Clima y calendario (agrometeorología)": "Sin clima ni calendario",
               "Sin: Territorio (uso del suelo, protección)": "Sin datos del territorio", "Solo clima y calendario": "Solo clima y calendario"}
    orden = list(nombres)
    col = [VERDE if k == orden[0] else "#d64545" if k == orden[-1] else GRIS for k in orden]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
    for a, clave, tit, fmt in [(ax[0], "Captura_top20", "Pérdida real cubierta con 1 de cada 5 cuadrantes (%)", lambda v: f"{v:.0%}"),
                               (ax[1], "MAE", "Error al estimar hectáreas (menos es mejor)", lambda v: f"{v:.2f}")]:
        vals = [out[k][clave] * (100 if clave != "MAE" else 1) for k in orden]
        b = a.barh([nombres[k] for k in orden], vals, color=col)
        a.bar_label(b, [fmt(out[k][clave]) for k in orden], padding=3)
        a.set_title(tit, fontsize=10.5); a.invert_yaxis(); a.spines[["top", "right"]].set_visible(False); a.set_xlim(0, max(vals) * 1.15)
    ax[0].axvline(20, color="#555", ls="--", lw=1); ax[0].text(21, 5.45, "al azar", fontsize=8.5, color="#555")
    ax[1].set_yticklabels([])
    fig.suptitle("¿Qué pasa con el pronóstico a 30 días si se quita cada grupo de variables?", fontsize=11.5)
    plt.tight_layout(); plt.savefig(REP / "h4_ablacion.png", dpi=170); plt.close()


# --------------------------------------------------------------------------- #
# 2. Estabilidad en el tiempo
# --------------------------------------------------------------------------- #
def estabilidad(wf30: pd.DataFrame, umbral: float) -> dict:
    wf30 = wf30.assign(bloque=(wf30["semana_inicio"].rank(method="dense").astype(int) - 1) // PASO_SEMANAS)
    filas = []
    for b, g in wf30.groupby("bloque"):
        y, p = g["evento_30d"], g["prob_evento"]
        filas.append({"desde": str(g["semana_inicio"].min().date()), "hasta": str(g["semana_inicio"].max().date()),
                      "ha_reales": float(g["perdida_30d"].sum() / 4), "ROC_AUC": float(roc_auc_score(y, p)),
                      "Recall": float(recall_score(y, p >= umbral)), "Precision": float(precision_score(y, p >= umbral)),
                      "Captura_top20": captura(g, "perdida_30d", "Hurdle LightGBM")})
    t = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    x = np.arange(len(t))
    ax.plot(x, t["Recall"] * 100, "o-", color=VERDE, lw=2, label="Pérdidas avisadas a tiempo")
    ax.plot(x, t["Captura_top20"] * 100, "s-", color="#d64545", lw=2, label="Pérdida cubierta con 1 de cada 5 cuadrantes")
    ax.plot(x, t["Precision"] * 100, "^--", color="#1f4e79", lw=1.5, label="Avisos que se confirmaron")
    ax.axhline(80, color="#777", ls=":", lw=1)
    ax.set_ylim(0, 105); ax.set_ylabel("%")
    ax.set_xticks(x, [f"{pd.Timestamp(d).strftime('%b %Y')}\n({h:,.0f} ha perdidas)" for d, h in zip(t["desde"], t["ha_reales"])], fontsize=8.5)
    ax.legend(loc="lower right", fontsize=9); ax.grid(axis="y", alpha=0.25); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Desempeño del pronóstico a 30 días en cada bloque de 8 semanas (datos no vistos)", fontsize=11)
    plt.tight_layout(); plt.savefig(REP / "h4_estabilidad.png", dpi=170); plt.close()
    return {"bloques": filas, "recall_min": float(t["Recall"].min()), "recall_max": float(t["Recall"].max()),
            "captura_min": float(t["Captura_top20"].min()), "captura_max": float(t["Captura_top20"].max()),
            "auc_min": float(t["ROC_AUC"].min()), "auc_max": float(t["ROC_AUC"].max())}


# --------------------------------------------------------------------------- #
# 3. Sesgos del Frente 1
# --------------------------------------------------------------------------- #
def sesgos_frente1(wf30: pd.DataFrame, df: pd.DataFrame, crudo: pd.DataFrame, umbral: float) -> dict:
    extra = df[["cuadrante_id", "semana_inicio", "perdida_suma_52s", "mb_bosque_inundable", "causa_principal", "temporada_seca"]]
    R = wf30.merge(extra, on=["cuadrante_id", "semana_inicio"], how="left")
    sin_clima = crudo.groupby("semana_inicio")["temperatura_media"].apply(lambda s: s.isna().all())
    R["clima"] = np.where(R["semana_inicio"].map(sin_clima), "Semanas sin dato de clima (imputado)", "Semanas con clima medido")
    R["zona"] = np.where(R["cuadrante_id"].str[1:].astype(int) <= 167, "Dentro de la reserva", "Zona de amortiguamiento")
    R["bosque"] = np.where(R["mb_bosque_inundable"] >= 0.30, "Bosque inundable (≥ 30 % del cuadrante)", "Bosque de tierra firme")
    R["temporada"] = np.where(R["temporada_seca"] == 1, "Temporada seca (may–oct)", "Temporada de lluvias (nov–abr)")
    R["historial"] = np.where(R["perdida_suma_52s"] > 0, "Cuadrantes con pérdida en el último año", "Focos nuevos (sin pérdida en un año)")
    R["causa"] = R["causa_principal"].astype(str).map({"mineria": "Presión: minería", "agropecuario": "Presión: agropecuaria",
                                                       "ninguna": "Sin presión dominante", "infraestructura": "Presión: caminos"})
    filas = []
    for dim in ["zona", "causa", "bosque", "temporada", "clima", "historial"]:
        for valor, g in R.groupby(dim):
            y, p = g["evento_30d"], g["prob_evento"]
            if y.sum() < 20:
                continue
            filas.append({"dimension": dim, "grupo": valor, "casos": int(len(g)), "con_perdida": int(y.sum()),
                          "tasa_base": float(y.mean()), "Recall": float(recall_score(y, p >= umbral)),
                          "Precision": float(precision_score(y, p >= umbral, zero_division=0)),
                          "ROC_AUC": float(roc_auc_score(y, p)) if y.nunique() > 1 else None,
                          "ha_reales": float(g["perdida_30d"].sum() / 4),
                          "ha_no_avisadas_pct": float(g.loc[p < umbral, "perdida_30d"].sum() / max(g["perdida_30d"].sum(), 1e-9))})
    t = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    y = np.arange(len(t))[::-1]
    col = ["#d64545" if r < 0.70 else VERDE for r in t["Recall"]]
    b = ax.barh(y, t["Recall"] * 100, color=col)
    ax.bar_label(b, [f"{r:.0%}  ({n:,} pérdidas)" for r, n in zip(t["Recall"], t["con_perdida"])], padding=3, fontsize=8.5)
    ax.set_yticks(y, t["grupo"], fontsize=9); ax.axvline(80, color="#555", ls="--", lw=1)
    ax.text(80.5, -0.9, "meta 80 %", fontsize=8.5, color="#555")
    ax.set_xlim(0, 118); ax.set_xlabel("% de pérdidas de bosque que el sistema avisó un mes antes")
    ax.set_title("¿El sistema avisa igual de bien en todos los sectores del bosque?", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(REP / "h4_sesgos_frente1.png", dpi=170); plt.close()
    return {"umbral": umbral, "grupos": filas}


# --------------------------------------------------------------------------- #
# 4. Impacto ODS
# --------------------------------------------------------------------------- #
def impacto(wf7: pd.DataFrame, df: pd.DataFrame, f2: pd.DataFrame) -> dict:
    """Escenarios con el pronóstico a 7 días (semanas sin solaparse): cada semana se patrullan K cuadrantes.
    Bosque evitado = pérdida real dentro de los K cuadrantes × efectividad de la intervención."""
    rng = np.random.default_rng(42)
    nuevos = df[["cuadrante_id", "semana_inicio", "perdida_suma_52s"]]
    R = wf7.merge(nuevos, on=["cuadrante_id", "semana_inicio"], how="left")
    total = float(R["perdida_7d"].sum()); semanas = int(R["semana_inicio"].nunique()); n_q = int(R["cuadrante_id"].nunique())
    anual = 52 / semanas
    filas = []
    for k in [10, 20, 30, 55]:
        cub = {"modelo": 0.0, "persistencia": 0.0, "exploracion": 0.0}
        for _, g in R.groupby("semana_inicio"):
            cub["modelo"] += g.nlargest(k, "Hurdle LightGBM")["perdida_7d"].sum()
            cub["persistencia"] += g.sample(frac=1, random_state=int(rng.integers(1e9))).nlargest(k, "Persistencia")["perdida_7d"].sum()
            fijo = g.nlargest(k - max(1, k // 5), "Hurdle LightGBM")       # 80 % por prioridad
            resto = g.drop(fijo.index)
            cub["exploracion"] += fijo["perdida_7d"].sum() + resto["perdida_7d"].mean() * max(1, k // 5)  # 20 % rotativo (valor esperado)
        filas.append({"cuadrantes_por_semana": k, "pct_territorio": k / n_q, "cobertura_modelo": cub["modelo"] / total,
                      "cobertura_persistencia": cub["persistencia"] / total, "cobertura_azar": k / n_q,
                      "cobertura_con_exploracion": cub["exploracion"] / total,
                      **{f"ha_evitadas_anual_e{int(e * 100)}": cub["modelo"] * e * anual for e in (0.3, 0.5)},
                      **{f"reduccion_pct_e{int(e * 100)}": cub["modelo"] * e / total for e in (0.3, 0.5)},
                      **{f"co2_evitado_anual_t_e{int(e * 100)}": cub["modelo"] * e * anual * CO2_POR_HA for e in (0.3, 0.5)},
                      "reduccion_pct_azar_e50": 0.5 * k / n_q})
    t = pd.DataFrame(filas)
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    x = np.arange(len(t)); w = 0.27
    for j, (c, lab, colr) in enumerate([("cobertura_azar", "Eligiendo al azar", "#cfcfcf"), ("cobertura_persistencia", "Donde hubo pérdida la semana anterior", GRIS),
                                        ("cobertura_modelo", "Con el orden del sistema", VERDE)]):
        b = ax.bar(x + (j - 1) * w, t[c] * 100, w, label=lab, color=colr)
        ax.bar_label(b, [f"{v:.0%}" for v in t[c]], padding=2, fontsize=8.5)
    ax.set_xticks(x, [f"{k} cuadrantes\n({p:.0%} del territorio)" for k, p in zip(t["cuadrantes_por_semana"], t["pct_territorio"])])
    ax.set_ylabel("% del bosque realmente perdido que queda cubierto"); ax.set_ylim(0, 100); ax.legend(fontsize=9, loc="upper left")
    ax.set_title("Bosque perdido que habría quedado dentro de los cuadrantes patrullados cada semana", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(REP / "h4_impacto.png", dpi=170); plt.close()

    # ODS 15: fauna registrada y amenazas junto a su hábitat
    fauna = f2[f2["clase"].isin(FAUNA)]
    graves = f2[f2["Nivel_Riesgo_v2"] >= 2]
    est_fauna = set(fauna.groupby("estacion_id").size()[lambda s: s >= 20].index)
    ods15 = {"registros_fauna": int(len(fauna)), "especies": fauna["clase"].value_counts().to_dict(),
             "estaciones_con_fauna_frecuente": len(est_fauna), "estaciones": int(f2["estacion_id"].nunique()),
             "incursiones_graves": int(len(graves)),
             "graves_en_estaciones_con_fauna_frecuente_pct": float(graves["estacion_id"].isin(est_fauna).mean()),
             "amenazas_directas_a_fauna": int(f2["clase"].isin(["trampa_caza", "cazador", "arma_fuego"]).sum())}
    return {"periodo": {"semanas": semanas, "desde": str(R["semana_inicio"].min().date()), "hasta": str(R["semana_inicio"].max().date()),
                        "ha_perdidas": total, "ha_perdidas_anual": total * anual, "co2_emitido_anual_t": total * anual * CO2_POR_HA,
                        "biomasa_perdida_anual_t": total * anual * BIOMASA_POR_HA},
            "factores": {"t_C_por_ha": T_C_POR_HA, "t_biomasa_por_ha": BIOMASA_POR_HA, "t_CO2_por_ha": CO2_POR_HA},
            "escenarios": filas, "ods15": ods15,
            "focos_nuevos": {"pct_de_eventos": float(((R["perdida_7d"] > 0) & (R["perdida_suma_52s"] == 0)).sum() / (R["perdida_7d"] > 0).sum()),
                             "pct_de_hectareas": float(R.loc[R["perdida_suma_52s"] == 0, "perdida_7d"].sum() / total)}}


# --------------------------------------------------------------------------- #
# 5. Frente 2: desempeño por grupo y alertas basadas solo en personas
# --------------------------------------------------------------------------- #
def sesgos_frente2(f2: pd.DataFrame, params: dict) -> dict:
    y, X = f2["Nivel_Riesgo_v2"], matriz_frente2(f2)
    pred = np.zeros(len(y), dtype=int)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, f2["estacion_id"].astype(str)):
        pred[te] = lgb.LGBMClassifier(**params).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    f2 = f2.assign(pred=pred, zona=np.where(f2["en_zona_intangible"] == 1, "Dentro de la reserva",
                                            np.where(f2["en_zona_amortiguamiento"] == 1, "Zona de amortiguamiento", "Fuera de las zonas protegidas")),
                   horario=np.where(f2["es_noche"] == 1, "De noche", "De día"),
                   sensor=f2["tipo_sensor"].map({"camara": "Cámara trampa", "acustico": "Sensor acústico"}),
                   confianza=np.where(f2["confidence_score"] < 0.75, "Detección con confianza baja (< 0,75)", "Detección con confianza alta"))
    filas = []
    for dim in ["sensor", "zona", "horario", "confianza"]:
        for valor, g in f2.groupby(dim):
            grave, grave_p = g["Nivel_Riesgo_v2"] >= 2, g["pred"] >= 2
            filas.append({"dimension": dim, "grupo": valor, "eventos": int(len(g)), "graves": int(grave.sum()),
                          "acierto_nivel": float((g["pred"] == g["Nivel_Riesgo_v2"]).mean()),
                          "graves_detectadas": float(recall_score(grave, grave_p)) if grave.sum() else None,
                          "falsas_alarmas_por_1000": float(1000 * (grave_p & ~grave).sum() / len(g))})
    graves = f2[f2["Nivel_Riesgo_v2"] >= 2]
    solo_presencia = graves["clase"].isin(MOVILES - {"cazador"})
    zafra = graves["fecha_hora"].dt.month.isin([12, 1, 2, 3])
    return {"grupos": filas, "F1_macro": float(f1_score(y, pred, average="macro")),
            "alertas_graves": int(len(graves)),
            "graves_solo_presencia_pct": float(solo_presencia.mean()),
            "graves_solo_presencia": int(solo_presencia.sum()),
            "graves_solo_presencia_en_reserva": int((solo_presencia & (graves["en_zona_intangible"] == 1)).sum()),
            "graves_solo_presencia_en_zafra_castana": int((solo_presencia & zafra & (graves["en_zona_intangible"] == 1)).sum()),
            "graves_con_herramienta_o_arma_pct": float((~solo_presencia).mean())}


def main() -> None:
    rapido = "--rapido" in sys.argv
    t0 = time.time()
    m3 = json.loads((REP3 / "metricas_hito3.json").read_text(encoding="utf-8"))
    ruta = REP / "metricas_hito4.json"
    salida = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {}
    log("Cargando datos y pronósticos fuera de muestra")
    crudo = cargar_frente1()
    sin_imputar = pd.read_csv(rutas.DATOS / "dataset_frente1_hito1_final.csv", usecols=["semana", "temperatura_media"])
    sin_imputar["semana_inicio"] = pd.to_datetime(sin_imputar["semana"].str[:10])
    df, F = construir_features_frente1(crudo)
    wf30 = pd.read_csv(DATA / "walkforward_perdida_30d.csv", parse_dates=["semana_inicio"])
    wf7 = pd.read_csv(DATA / "walkforward_perdida_7d.csv", parse_dates=["semana_inicio"])
    f2 = cargar_frente2()
    umbral = m3["frente_1"]["perdida_30d"]["deteccion"]["umbral"]
    if not rapido:
        log("1/5 · Ablación por grupos de variables (walk-forward, 30 días)")
        salida["ablacion"] = ablacion(df, F, m3["frente_1"]["perdida_30d"]["mejores_parametros"])
    elif "ablacion" in salida:
        figura_ablacion(salida["ablacion"])
    log("2/5 · Estabilidad en el tiempo"); salida["estabilidad"] = estabilidad(wf30, umbral)
    log("3/5 · Sesgos del Frente 1"); salida["sesgos_frente1"] = sesgos_frente1(wf30, df, sin_imputar, umbral)
    log("4/5 · Escenarios de impacto ODS"); salida["impacto"] = impacto(wf7, df, f2)
    log("5/5 · Frente 2 por grupos")
    salida["sesgos_frente2"] = sesgos_frente2(f2, {**json.loads((rutas.MODELOS / "frente2_meta.json").read_text(encoding="utf-8"))["parametros"]})
    salida["generado"] = time.strftime("%Y-%m-%d %H:%M"); salida["segundos"] = round(time.time() - t0, 1)
    ruta.write_text(json.dumps(salida, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"Listo: {ruta}")


if __name__ == "__main__":
    main()
