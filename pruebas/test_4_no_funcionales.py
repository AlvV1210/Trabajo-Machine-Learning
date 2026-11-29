"""Pruebas no funcionales (PN): tiempo de respuesta, portabilidad y robustez. Cada límite sale del plan de pruebas."""
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

import inferencia as inf
from conftest import MEDIDAS, RAIZ

MODELOS = RAIZ / "codigo/ia_models/modelos"


def test_PN01_pronostico_semanal_en_menos_de_10_s(medir):
    with medir("pronostico_273_cuadrantes_s") as c:
        inf.pronosticar_frente1()
    assert c.s < 10


def test_PN02_clasificar_1000_detecciones_en_menos_de_5_s(estaciones, medir):
    rng = np.random.default_rng(7)
    e = estaciones.sample(1000, replace=True, random_state=7)
    lote = pd.DataFrame({"clase": rng.choice(["mono", "persona", "motosierra", "jaguar", "moto", "trampa"], 1000),
                         "latitud": e["latitud"].to_numpy(), "longitud": e["longitud"].to_numpy(),
                         "fecha_hora": pd.Timestamp("2026-09-21") + pd.to_timedelta(rng.integers(0, 7 * 24 * 60, 1000), unit="m")})
    with medir("clasificar_1000_detecciones_s") as c:
        r = inf.clasificar_detecciones(lote)
    assert len(r) == 1000 and c.s < 5
    MEDIDAS["ms_por_deteccion"] = round(1000 * c.s / 1000, 2)


def test_PN03_bandeja_se_procesa_dentro_del_ciclo_del_dashboard():
    """El dashboard revisa la base cada 4 s; procesar el lote de la demostración debe tardar menos (medido en PI02)."""
    assert MEDIDAS["procesar_9_detecciones_s"] < 4


def test_PN04_base_de_datos_se_crea_en_menos_de_30_s(bd):
    assert MEDIDAS["crear_base_de_datos_s"] < 30


def test_PN05_modelos_portables_y_livianos(medir):
    """Los modelos son archivos de texto (sin pickle), pesan poco y cargan rápido."""
    archivos = sorted(MODELOS.glob("*.txt"))
    assert len(archivos) == 5
    for a in archivos:
        assert a.read_text(encoding="utf-8").startswith("tree")           # formato de texto de LightGBM
    mb = sum(a.stat().st_size for a in archivos) / 1e6
    with medir("cargar_los_5_modelos_s") as c:
        inf.modelo_frente1(); inf.modelo_frente2()
    MEDIDAS["tamano_modelos_mb"] = round(mb, 2)
    assert mb < 20 and c.s < 5
    assert not list(MODELOS.glob("*.pkl")) and not list(MODELOS.glob("*.joblib"))


def test_PN06_robustez_ante_fallas_de_sensores():
    """Con 10 % de detecciones alteradas (GPS, reloj, clase) el Frente 2 sigue sobre la meta (evaluación del Hito 3)."""
    e = json.loads((RAIZ / "docs/reportes/hito3/metricas_hito3.json").read_text(encoding="utf-8"))["frente_2"]["prueba_estres"]
    MEDIDAS["f2_estres_10pct_f1"] = round(e["10%"]["F1_macro"], 3); MEDIDAS["f2_estres_20pct_f1"] = round(e["20%"]["F1_macro"], 3)
    assert e["10%"]["F1_macro"] >= 0.90 and e["10%"]["Recall_Critico"] >= 0.88


def test_PN07_comprobacion_de_instalacion():
    """`python iniciar.py --revisar` termina bien: librerías, archivos y modelos en orden."""
    r = subprocess.run([sys.executable, str(RAIZ / "iniciar.py"), "--revisar"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "Todo en orden" in r.stdout


@pytest.mark.lento
def test_PN08_reentrenamiento_en_menos_de_3_minutos():
    """Reentrena en modo prueba (no reemplaza los modelos) y verifica que el candidato supera la puerta de calidad."""
    t = time.perf_counter()
    r = subprocess.run([sys.executable, str(RAIZ / "codigo/ia_models/reentrenar.py"), "--probar"], capture_output=True, text=True, timeout=600)
    s = time.perf_counter() - t
    MEDIDAS["reentrenar_modo_prueba_s"] = round(s, 1)
    assert r.returncode == 0, r.stderr[-500:]
    res = json.loads((RAIZ / "docs/reportes/hito4/ultimo_reentrenamiento.json").read_text(encoding="utf-8"))
    assert res["frente_1"]["aprobado"] and res["frente_2"]["aprobado"] and s < 180
