"""Reentrenamiento con puerta de calidad (MLOps · Hito 4).

Cuándo usarlo: cuando la página «Estado del sistema» del dashboard lo recomiende (hay 8 o más semanas nuevas,
el pronóstico acierta menos o los guardaparques corrigieron muchas alertas). No hace falta para usar el sistema.

Qué hace:
  Frente 1  usa el histórico del proyecto MÁS las semanas cargadas desde el dashboard (tabla semanas_extra).
  Frente 2  usa la telemetría histórica MÁS las detecciones recibidas en la base de datos común, y respeta las
            correcciones de los guardaparques (tabla validaciones): si alguien confirmó otro nivel, ese es el que se aprende.
  Puerta de calidad: antes de reemplazar un modelo, entrena una copia sin las últimas 12 semanas (Frente 1) o con
            validación por estaciones (Frente 2) y exige los criterios de éxito del proyecto. Si no los cumple,
            NO reemplaza nada. Si los cumple, guarda la versión anterior en modelos/historial/ y publica la nueva.

Uso:
    python codigo/ia_models/reentrenar.py --probar          # solo evalúa, no cambia nada
    python codigo/ia_models/reentrenar.py                   # reentrena ambos frentes
    python codigo/ia_models/reentrenar.py --frente 2
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import rutas  # noqa: E402
import base_datos_comun as bd  # noqa: E402
import inferencia as inf  # noqa: E402
from features import NIVELES, asignar_riesgo, cargar_frente2, construir_features_frente1, matriz_frente2  # noqa: E402
from modelado_avanzado_hito3 import HurdleRegressor, aplicar_calibracion, calibrar_hurdle, guardar_frente1_portable  # noqa: E402

warnings.filterwarnings("ignore")
PUERTA_F1 = {"ROC_AUC": 0.80, "Captura_top20": 0.70}       # sobre las últimas 12 semanas, que la copia de prueba no vio
PUERTA_F2 = {"F1_macro": 0.90, "Recall_Critico": 0.88}      # criterios de éxito del proyecto
SEMANAS_PRUEBA = 12


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def nueva_version(archivo: str) -> str:
    v = str(json.loads((rutas.MODELOS / archivo).read_text(encoding="utf-8")).get("version", "1.0"))
    mayor, menor = (v.split(".") + ["0"])[:2]
    return f"{mayor}.{int(menor) + 1}"


def archivar(prefijo: str, version: str) -> None:
    destino = rutas.MODELOS / "historial" / f"v{version}"
    destino.mkdir(parents=True, exist_ok=True)
    for f in rutas.MODELOS.glob(f"{prefijo}*"):
        shutil.copy2(f, destino / f.name)


def sellar(archivo: str, **campos) -> None:
    ruta = rutas.MODELOS / archivo
    m = json.loads(ruta.read_text(encoding="utf-8")); m.update(campos)
    ruta.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


# --------------------------------------------------------------------------- #
def frente1(probar: bool) -> dict:
    panel = bd.panel_frente1()
    df, F = construir_features_frente1(panel)
    meta = json.loads((rutas.MODELOS / "frente1_meta.json").read_text(encoding="utf-8"))
    m3 = json.loads((rutas.REP_H3 / "metricas_hito3.json").read_text(encoding="utf-8"))["frente_1"]
    extra = int(bd.leer("SELECT COUNT(DISTINCT semana) n FROM semanas_extra")["n"].iloc[0])
    log(f"Frente 1 · {panel['semana_inicio'].nunique()} semanas ({extra} nuevas desde el dashboard), {len(panel):,} registros")
    finales, puerta, ok = {}, {}, True
    for tgt, ev, h, suf in [("perdida_7d", "evento_7d", 1, "7d"), ("perdida_30d", "evento_30d", 4, "30d")]:
        params = m3[tgt]["mejores_parametros"]
        D = df.dropna(subset=[tgt])
        sem = np.sort(D["semana_inicio"].unique())
        tr, te = D[D["semana_inicio"] <= sem[-SEMANAS_PRUEBA - h]], D[D["semana_inicio"] >= sem[-SEMANAS_PRUEBA]]
        copia = HurdleRegressor(params, params).fit(tr[F], tr[tgt])
        p = aplicar_calibracion(copia.predict_proba(te[F]), calibrar_hurdle(tr, F, tgt, h, params))
        ha = copia.predict(te[F])
        con = [g for _, g in te.assign(ha=ha).groupby("semana_inicio") if g[tgt].sum() > 0]
        cap = float(np.mean([g.nlargest(int(len(g) * 0.2), "ha")[tgt].sum() / g[tgt].sum() for g in con]))
        puerta[suf] = {"ROC_AUC": float(roc_auc_score(te[ev], p)), "Captura_top20": cap,
                       "Recall": float(recall_score(te[ev], p >= meta["horizontes"][suf]["umbral"]))}
        pasa = suf == "7d" or all(puerta[suf][k] >= v for k, v in PUERTA_F1.items())   # la puerta se exige al horizonte de 30 días
        ok &= pasa
        log(f"   {suf}: ROC-AUC {puerta[suf]['ROC_AUC']:.3f} · cobertura {cap:.0%} · avisadas {puerta[suf]['Recall']:.0%}  "
            + ("[OK]" if pasa else "[ERROR] no pasa la puerta de calidad"))
        if ok and not probar:
            finales[tgt] = HurdleRegressor(params, params).fit(D[F], D[tgt])
            finales[tgt].umbral = meta["horizontes"][suf]["umbral"]
            finales[tgt].cal = calibrar_hurdle(D, F, tgt, h, params)
    res = {"puerta": puerta, "aprobado": bool(ok), "semanas": int(panel["semana_inicio"].nunique()), "semanas_nuevas": extra}
    if ok and not probar:
        version = nueva_version("frente1_meta.json")
        archivar("frente1_", meta.get("version", "1.0"))
        guardar_frente1_portable(finales, F, df)
        sellar("frente1_meta.json", version=version, entrenado=time.strftime("%Y-%m-%d"),
               datos_hasta=str(panel["semana_inicio"].max().date() + pd.Timedelta(days=6)), registros=int(len(panel)), puerta_de_calidad=puerta)
        inf.modelo_frente1.cache_clear()
        with bd.conectar() as c:
            bd._guardar_pronostico(c, inf.pronosticar_frente1(panel))
        res["version"] = version
        log(f"   Frente 1 publicado como versión {version}; pronóstico actualizado en la base de datos")
    return res


# --------------------------------------------------------------------------- #
def datos_frente2() -> tuple[pd.DataFrame, dict]:
    """Telemetría histórica + detecciones recibidas en la BD común, con las correcciones de los guardaparques."""
    base = cargar_frente2()
    base["y"], base["grupo"] = base["Nivel_Riesgo_v2"].astype(int), base["estacion_id"].astype(str)
    nuevas = bd.leer("SELECT * FROM detecciones WHERE origen <> 'Red de sensores' AND estado = 'procesada'")
    info = {"historicas": len(base), "recibidas_bd": len(nuevas), "correcciones": 0, "acuerdo_modelo_regla": None}
    partes = [base]
    if len(nuevas):
        n = inf.clasificar_detecciones(nuevas.assign(clase=nuevas["clase_detectada"]), None)
        n["y"], n["grupo"] = asignar_riesgo(n).to_numpy(), n["sensor_id"].astype(str)
        info["acuerdo_modelo_regla"] = float((n["nivel_predicho"] == n["y"]).mean())   # validación con datos de la BD común
        partes.append(n)
    todo = pd.concat(partes, ignore_index=True)
    val = bd.leer("SELECT evento_id, nivel_confirmado FROM validaciones WHERE evento_id IS NOT NULL")
    if len(val):
        mapa = dict(zip(val["evento_id"], val["nivel_confirmado"].map({n: i for i, n in enumerate(NIVELES)})))
        corr = todo["evento_id"].map(mapa)
        info["correcciones"] = int((corr.notna() & (corr != todo["y"])).sum())
        todo["y"] = corr.fillna(todo["y"]).astype(int)
    return todo, info


def frente2(probar: bool) -> dict:
    todo, info = datos_frente2()
    meta = json.loads((rutas.MODELOS / "frente2_meta.json").read_text(encoding="utf-8"))
    log(f"Frente 2 · {info['historicas']:,} eventos históricos + {info['recibidas_bd']} recibidos en la BD · "
        f"{info['correcciones']} corregidos por guardaparques")
    if info["acuerdo_modelo_regla"] is not None:
        log(f"   Validación con los datos de la BD: el modelo actual coincide con la regla en el {info['acuerdo_modelo_regla']:.1%}")
    X, y = matriz_frente2(todo), todo["y"]
    pred = np.zeros(len(y), dtype=int)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, todo["grupo"]):
        pred[te] = lgb.LGBMClassifier(**meta["parametros"]).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    puerta = {"F1_macro": float(f1_score(y, pred, average="macro")),
              "Recall_Critico": float(recall_score(y, pred, labels=[3], average="macro"))}
    ok = all(puerta[k] >= v for k, v in PUERTA_F2.items())
    log(f"   F1 macro {puerta['F1_macro']:.3f} · críticos detectados {puerta['Recall_Critico']:.0%}  "
        + ("[OK]" if ok else "[ERROR] no pasa la puerta de calidad"))
    res = {"puerta": puerta, "aprobado": bool(ok), **info}
    if ok and not probar:
        version = nueva_version("frente2_meta.json")
        archivar("frente2_", meta.get("version", "1.0"))
        final = lgb.LGBMClassifier(**meta["parametros"]).fit(X, y)
        final.booster_.save_model(str(rutas.MODELOS / "frente2_clasificador.txt"))
        sellar("frente2_meta.json", version=version, entrenado=time.strftime("%Y-%m-%d"), registros=int(len(todo)),
               datos_hasta=str(pd.to_datetime(todo["fecha_hora"]).max().date()), puerta_de_calidad=puerta)
        inf.modelo_frente2.cache_clear()
        res["version"] = version
        log(f"   Frente 2 publicado como versión {version}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Reentrena los modelos con los datos nuevos, solo si pasan la puerta de calidad")
    ap.add_argument("--frente", choices=["1", "2", "todo"], default="todo")
    ap.add_argument("--probar", action="store_true", help="evalúa sin reemplazar los modelos")
    a = ap.parse_args()
    bd.asegurar()
    salida = {"fecha": time.strftime("%Y-%m-%d %H:%M"), "modo": "prueba" if a.probar else "publicación"}
    if a.frente in ("1", "todo"):
        salida["frente_1"] = frente1(a.probar)
    if a.frente in ("2", "todo"):
        salida["frente_2"] = frente2(a.probar)
    rutas.REP_H4.mkdir(parents=True, exist_ok=True)
    (rutas.REP_H4 / "ultimo_reentrenamiento.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nResultado guardado en docs/reportes/hito4/ultimo_reentrenamiento.json" + ("  (modo prueba: no se cambió ningún modelo)" if a.probar else ""))


if __name__ == "__main__":
    main()
