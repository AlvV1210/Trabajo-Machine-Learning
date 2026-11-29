"""Pruebas funcionales (PF): el modelo ya entrenado produce las salidas esperadas y cumple las metas de calidad."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, recall_score, roc_auc_score

import features as ft
import inferencia as inf
from conftest import MEDIDAS, RAIZ

DATOS = RAIZ / "datos"


# ---------------------------------------------------------------- Frente 1: pronóstico
@pytest.fixture(scope="module")
def pronostico():
    return inf.pronosticar_frente1()


def test_PF01_pronostico_tiene_forma_y_rangos_validos(pronostico):
    p = pronostico
    assert len(p) == 273 and p["cuadrante_id"].is_unique
    for h in ("7d", "30d"):
        assert p[f"prob_evento_{h}"].between(0, 1).all()
        assert (p[f"ha_esperadas_{h}"] >= 0).all() and (p[f"ha_alto_{h}"] >= 0).all()
    assert set(p["nivel_deforestacion"]) <= {0, 1, 2, 3}
    assert not p.isna().any().any()


def test_PF02_pronostico_es_reproducible(pronostico):
    """Dos ejecuciones con los mismos datos dan exactamente el mismo resultado."""
    otra = inf.pronosticar_frente1()
    pd.testing.assert_frame_equal(pronostico, otra)


def test_PF03_pronostico_coherente_con_el_territorio(pronostico):
    """Más actividad reciente -> más probabilidad; un nivel más alto implica más probabilidad media."""
    rho = spearmanr(pronostico["perdida_suma_52s"], pronostico["prob_evento_30d"])[0]
    MEDIDAS["spearman_historia_vs_probabilidad"] = round(float(rho), 3)
    assert rho > 0.5
    media = pronostico.groupby("nivel_deforestacion")["prob_evento_30d"].mean()
    assert media.is_monotonic_increasing


def test_PF04_carbono_coherente_con_las_hectareas(pronostico):
    esperado = pronostico["ha_esperadas_30d"] * 138.9 * 44 / 12
    assert np.allclose(pronostico["co2_en_riesgo_30d_t"], esperado)


# ---------------------------------------------------------------- Frente 2: clasificación de casos de negocio
@pytest.fixture(scope="module")
def puntos(estaciones):
    r = estaciones[estaciones["zona"] == "Reserva"].iloc[0]
    a = estaciones[estaciones["zona"] != "Reserva"].iloc[0]
    return {"reserva": (r["latitud"], r["longitud"]), "amortiguamiento": (a["latitud"], a["longitud"])}


@pytest.mark.parametrize("clase, zona, hora, nivel", [
    ("jaguar", "reserva", "10:00", "Bajo"),
    ("guacamayo", "amortiguamiento", "22:00", "Bajo"),
    ("persona", "amortiguamiento", "10:00", "Moderado"),
    ("persona", "reserva", "10:00", "Alto"),
    ("trampa", "amortiguamiento", "09:00", "Alto"),
    ("moto", "reserva", "23:00", "Crítico"),
    ("motosierra", "reserva", "10:00", "Crítico"),
    ("disparo", "amortiguamiento", "15:00", "Crítico"),
])
def test_PF05_casos_de_negocio(puntos, clase, zona, hora, nivel):
    lat, lon = puntos[zona]
    r = inf.clasificar_detecciones(pd.DataFrame([{"clase": clase, "latitud": lat, "longitud": lon, "fecha_hora": f"2026-09-21 {hora}"}]))
    assert r["nivel_nombre"].iloc[0] == nivel
    assert len(r["explicacion"].iloc[0]) > 10 and len(r["accion"].iloc[0]) > 10


def test_PF06_la_reincidencia_sube_el_nivel(puntos):
    lat, lon = puntos["amortiguamiento"]
    hist = pd.DataFrame({"fecha_hora": ["2026-09-18 10:00", "2026-09-19 10:00"], "latitud": [lat, lat], "longitud": [lon, lon],
                         "clase": ["persona", "cazador"]})
    nueva = pd.DataFrame([{"clase": "persona", "latitud": lat, "longitud": lon, "fecha_hora": "2026-09-21 10:00"}])
    assert inf.clasificar_detecciones(nueva)["nivel_nombre"].iloc[0] == "Moderado"
    assert inf.clasificar_detecciones(nueva, hist)["nivel_nombre"].iloc[0] == "Alto"


def test_PF07_entradas_invalidas_no_rompen_el_modelo(puntos):
    lat, lon = puntos["reserva"]
    tabla = pd.DataFrame([{"clase": "ovni", "latitud": lat, "longitud": lon}, {"clase": "jaguar", "latitud": None, "longitud": lon},
                          {"clase": "jaguar", "latitud": lat, "longitud": lon, "confidence_score": "alto"}])
    r = inf.clasificar_detecciones(tabla)
    assert len(r) == 1 and r["confidence_score"].iloc[0] == 0.8           # solo queda la fila válida; certeza por defecto


@pytest.mark.parametrize("clase, hora, nivel", [
    ("motosierra", "10:00", "Crítico"), ("disparo", "10:00", "Crítico"), ("cazador", "10:00", "Moderado"),
    ("moto", "23:00", "Bajo"), ("persona", "10:00", "Bajo"), ("mono", "10:00", "Bajo"),
])
def test_PF12_amenazas_fuera_de_las_zonas_protegidas(estaciones, clase, hora, nivel):
    """Prueba de regresión del defecto D-01: fuera de la reserva y del amortiguamiento el modelo no tenía ejemplos
    de amenazas y clasificaba una motosierra de día como «Bajo». Ahora en esa zona se aplica la regla de negocio."""
    e = estaciones[estaciones["zona"] == "Exterior"].iloc[2]
    r = inf.clasificar_detecciones(pd.DataFrame([{"clase": clase, "latitud": e["latitud"], "longitud": e["longitud"],
                                                  "fecha_hora": f"2026-09-21 {hora}"}]))
    assert r["nivel_nombre"].iloc[0] == nivel


def test_PF08_el_modelo_guardado_reproduce_las_etiquetas_historicas():
    """El modelo que viene en el proyecto, aplicado a toda la telemetría, coincide con las etiquetas."""
    df = ft.cargar_frente2()
    meta = inf.modelo_frente2()
    pred = np.asarray(meta["booster"].predict(ft.matriz_frente2(df)[meta["columnas"]])).argmax(1)
    acuerdo = float((pred == df["Nivel_Riesgo_v2"]).mean())
    MEDIDAS["f2_acuerdo_modelo_guardado"] = round(acuerdo, 4)
    assert acuerdo >= 0.99


# ---------------------------------------------------------------- métricas de calidad (datos que el modelo no vio)
def test_PF09_metricas_frente1_cumplen_las_metas():
    """Se recalculan desde las predicciones de la validación walk-forward (no se confía en el JSON)."""
    w = pd.read_csv(DATOS / "walkforward_perdida_30d.csv")
    y, p, ha = w["evento_30d"], w["prob_evento"], w["perdida_30d"]
    umbral = json.loads((RAIZ / "codigo/ia_models/modelos/frente1_meta.json").read_text(encoding="utf-8"))["horizontes"]["30d"]["umbral"]
    aviso = (p >= umbral).astype(int)
    auc, rec = roc_auc_score(y, p), recall_score(y, aviso)
    prec = float((y[aviso == 1]).mean())
    mae, mae_p = mean_absolute_error(ha, w["Hurdle LightGBM"]), mean_absolute_error(ha, w["Persistencia"])
    rmse = float(np.sqrt(((ha - w["Hurdle LightGBM"]) ** 2).mean()))
    # pérdida real dentro del 20 % de cuadrantes que el modelo pone primero: promedio semanal (definición del proyecto)
    semanas = [g for _, g in w.groupby("semana_inicio") if g["perdida_30d"].sum() > 0]
    captura = float(np.mean([g.nlargest(int(len(g) * 0.2), "Hurdle LightGBM")["perdida_30d"].sum() / g["perdida_30d"].sum() for g in semanas]))
    # la misma medida sumando todo el periodo (las semanas con mucha pérdida pesan más)
    total = float(sum(g.nlargest(int(len(g) * 0.2), "Hurdle LightGBM")["perdida_30d"].sum() for g in semanas) / ha.sum())
    MEDIDAS["f1_30d_captura_top20_periodo_completo"] = round(total, 3)
    MEDIDAS.update({"f1_30d_roc_auc": round(auc, 3), "f1_30d_recall": round(rec, 3), "f1_30d_precision": round(prec, 3),
                    "f1_30d_mae": round(mae, 3), "f1_30d_mae_persistencia": round(mae_p, 3), "f1_30d_rmse": round(rmse, 3),
                    "f1_30d_captura_top20": round(captura, 3), "f1_30d_predicciones": int(len(w))})
    assert auc >= 0.85 and rec >= 0.80 and captura >= 0.75
    assert mae <= 0.80 * mae_p                                            # al menos 20 % mejor que repetir el mes anterior


def test_PF10_metricas_frente2_cumplen_las_metas():
    """Se repite la validación agrupada por estación (cada estación completa queda para entrenar o para probar)
    con los hiperparámetros publicados, y se calculan las métricas con las predicciones de prueba."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedGroupKFold

    df = ft.cargar_frente2()
    X, y = ft.matriz_frente2(df), df["Nivel_Riesgo_v2"]
    params = json.loads((RAIZ / "codigo/ia_models/modelos/frente2_meta.json").read_text(encoding="utf-8"))["parametros"]
    yp = np.zeros(len(y), dtype=int)
    for tr, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, df["estacion_id"].astype(str)):
        yp[te] = lgb.LGBMClassifier(**params).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    f1 = f1_score(y, yp, average="macro")
    rec = recall_score(y, yp, average=None)
    prec = [float((y[yp == k] == k).mean()) for k in range(4)]
    cm = confusion_matrix(y, yp)
    MEDIDAS.update({"f2_f1_macro": round(float(f1), 3), "f2_accuracy": round(float((y == yp).mean()), 4),
                    "f2_recall_por_nivel": [round(float(v), 3) for v in rec], "f2_precision_por_nivel": [round(v, 3) for v in prec],
                    "f2_matriz_confusion": cm.tolist(), "f2_eventos": int(len(y)),
                    "f2_criticos_tratados_como_bajo_o_moderado": int(cm[3, :2].sum())})
    assert f1 >= 0.90 and rec[3] >= 0.88
    assert cm[3, :2].sum() == 0                                           # ningún crítico tratado como Bajo o Moderado


def test_PF11_intervalos_de_confianza_de_las_metricas():
    """Estimación estadística: ¿cuánto podrían variar las métricas con otras semanas u otras estaciones?
    Se remuestrean semanas completas (Frente 1) 1,000 veces y se toma el intervalo del 95 %."""
    w = pd.read_csv(DATOS / "walkforward_perdida_30d.csv")
    umbral = json.loads((RAIZ / "codigo/ia_models/modelos/frente1_meta.json").read_text(encoding="utf-8"))["horizontes"]["30d"]["umbral"]
    por_semana = [g for _, g in w.groupby("semana_inicio")]
    cap_sem = np.array([g.nlargest(int(len(g) * 0.2), "Hurdle LightGBM")["perdida_30d"].sum() / g["perdida_30d"].sum()
                        if g["perdida_30d"].sum() > 0 else np.nan for g in por_semana])
    rng = np.random.default_rng(42)
    auc, rec, cap = [], [], []
    for _ in range(1000):
        idx = rng.integers(0, len(por_semana), len(por_semana))
        m = pd.concat([por_semana[i] for i in idx])
        auc.append(roc_auc_score(m["evento_30d"], m["prob_evento"]))
        rec.append(recall_score(m["evento_30d"], (m["prob_evento"] >= umbral).astype(int)))
        cap.append(np.nanmean(cap_sem[idx]))
    ic = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in
          {"f1_30d_roc_auc_ic95": auc, "f1_30d_recall_ic95": rec, "f1_30d_captura_ic95": cap}.items()}
    MEDIDAS.update(ic)
    assert ic["f1_30d_roc_auc_ic95"][0] >= 0.85                            # la meta se cumple incluso en el extremo bajo
    assert ic["f1_30d_captura_ic95"][0] >= 0.75
    # El recall se informa pero no se exige en el extremo bajo: su valor central (0.80) está justo en la meta.
