"""Pruebas de integración (PI): los componentes funcionan juntos: módulo de IA -> base de datos -> modelos -> alertas -> dashboard."""
import sqlite3

import pandas as pd
import pytest

from conftest import MEDIDAS, RAIZ


def test_PI01_base_de_datos_inicial(bd):
    tablas = set(bd.leer("SELECT name FROM sqlite_master WHERE type='table'")["name"])
    assert {"cuadrantes", "detecciones", "predicciones_riesgo", "predicciones_deforestacion", "semanas_extra",
            "reportes_satelitales", "alertas", "validaciones", "seguimiento_modelo"} <= tablas
    assert bd.leer("SELECT COUNT(*) n FROM cuadrantes")["n"].iloc[0] == 273
    assert bd.leer("SELECT COUNT(*) n FROM predicciones_deforestacion")["n"].iloc[0] == 273
    assert bd.leer("SELECT COUNT(*) n FROM detecciones")["n"].iloc[0] == 5277


def test_PI02_flujo_modulo_ia_a_alerta(bd, medir):
    """El caso de la demostración: 9 detecciones del módulo de IA terminan en alertas con su nivel."""
    import modulo_ia_simulado as ia

    sql = "SELECT COUNT(*) n FROM alertas WHERE origen='Incursión'"
    antes = bd.leer(sql)["n"].iloc[0]
    assert bd.recibir_del_modulo_ia(ia._escenario()) == 9
    assert bd.pendientes() == 9                                           # llegaron como «nueva» y sin nivel
    with medir("procesar_9_detecciones_s"):
        res = bd.procesar_pendientes()
    assert bd.pendientes() == 0 and len(res) == 9
    niveles = res.set_index("clase")["nivel_nombre"].to_dict()
    assert niveles["motosierra"] == "Crítico" and niveles["arma_fuego"] == "Crítico" and niveles["vehiculo_ligero"] == "Crítico"
    assert niveles["jaguar"] == "Bajo" and niveles["persona"] == "Moderado" and niveles["trampa_caza"] == "Alto"
    guardadas = bd.leer("SELECT d.estado, p.nivel_nombre FROM detecciones d JOIN predicciones_riesgo p USING(evento_id) WHERE d.origen='Módulo IA'")
    assert len(guardadas) == 9 and (guardadas["estado"] == "procesada").all()
    despues = bd.leer(sql)["n"].iloc[0]
    assert despues - antes == 4                                           # 3 críticas + 1 alta; fauna y Moderado no abren alerta
    criticas = bd.leer("SELECT cuadrante_id FROM alertas WHERE origen='Incursión' AND nivel='Crítico' ORDER BY fecha DESC LIMIT 3")
    assert criticas["cuadrante_id"].nunique() == 1                        # las tres en el mismo cuadrante (misma estación)


def test_PI03_deteccion_que_no_cumple_el_contrato_se_rechaza(bd):
    malas = pd.DataFrame([{"clase_detectada": "objeto_desconocido", "latitud": -12.9, "longitud": -69.3}])
    bd.recibir_del_modulo_ia(malas)
    alertas = bd.leer("SELECT COUNT(*) n FROM alertas")["n"].iloc[0]
    assert len(bd.procesar_pendientes()) == 0
    assert bd.leer("SELECT COUNT(*) n FROM detecciones WHERE estado='rechazada'")["n"].iloc[0] == 1
    assert bd.leer("SELECT COUNT(*) n FROM alertas")["n"].iloc[0] == alertas and bd.pendientes() == 0


def test_PI04_carga_de_archivo_de_detecciones(bd, estaciones):
    archivo = pd.read_csv(RAIZ / "datos/ejemplos/detecciones_ejemplo.csv")
    antes = bd.leer("SELECT COUNT(*) n FROM detecciones")["n"].iloc[0]
    res = bd.registrar_detecciones(archivo, "Archivo")
    assert len(res) == len(archivo)
    assert bd.leer("SELECT COUNT(*) n FROM detecciones")["n"].iloc[0] == antes + len(archivo)
    assert res["nivel_nombre"].isin(["Bajo", "Moderado", "Alto", "Crítico"]).all()
    # Las estaciones «Exterior» están fuera de la cuadrícula vigilada: se guardan y clasifican, pero sin cuadrante.
    exterior = set(estaciones.loc[estaciones["zona"] == "Exterior", "estacion_id"])
    fuera = res["sensor_id"].isin(exterior)
    assert res.loc[~fuera, "cuadrante_id"].notna().all() and res.loc[fuera, "cuadrante_id"].isna().all()
    MEDIDAS["archivo_detecciones_sin_cuadrante"] = int(fuera.sum())


def test_PI05_semana_nueva_recalcula_el_pronostico(bd, medir):
    semana = pd.read_csv(RAIZ / "datos/ejemplos/semana_ejemplo.csv")
    antes = bd.leer("SELECT semana FROM predicciones_deforestacion LIMIT 1")["semana"].iloc[0]
    with medir("cargar_semana_y_repronosticar_s"):
        r = bd.registrar_semana_frente1(semana)
    despues = bd.leer("SELECT semana, COUNT(*) n FROM predicciones_deforestacion GROUP BY semana")
    assert len(despues) == 1 and despues["n"].iloc[0] == 273 and despues["semana"].iloc[0] != antes
    assert bd.leer("SELECT COUNT(*) n FROM semanas_extra")["n"].iloc[0] == r["cuadrantes"] == 273
    seg = bd.leer("SELECT * FROM seguimiento_modelo")                      # se comparó el pronóstico anterior con lo ocurrido
    assert len(seg) == 1 and seg["avisados"].iloc[0] <= seg["cuadrantes_con_perdida"].iloc[0]


def test_PI06_cierre_de_alerta_registra_la_verificacion(bd):
    a = bd.leer("SELECT alerta_id, nivel FROM alertas WHERE estado='abierta' AND origen='Incursión' LIMIT 1").iloc[0]
    bd.marcar_alerta(a["alerta_id"], "atendida", resultado="Falsa alarma", comentario="castañeros con contrato")
    fila = bd.leer("SELECT estado, atendida_fecha FROM alertas WHERE alerta_id=?", (a["alerta_id"],)).iloc[0]
    assert fila["estado"] == "atendida" and fila["atendida_fecha"]
    v = bd.leer("SELECT * FROM validaciones WHERE alerta_id=?", (a["alerta_id"],)).iloc[0]
    assert v["resultado"] == "Falsa alarma" and v["nivel_sistema"] == a["nivel"] and v["nivel_confirmado"] == "Bajo"


def test_PI07_monitoreo_lee_el_estado_del_sistema(bd):
    import monitoreo as mon

    modelos = mon.estado_modelos()
    assert len(modelos) == 2 and all(m["Versión"] for m in modelos)
    assert len(mon.deriva_frente1()) >= 3 and len(mon.deriva_frente2()) >= 3
    assert mon.validaciones()["falsas"] >= 1                              # la falsa alarma de PI06 ya cuenta
    rec = mon.recomendacion()
    assert isinstance(rec["reentrenar"], bool) and rec["comando"].endswith("reentrenar.py")


def test_PI08_reporte_satelital_abre_alerta(bd):
    r = bd.registrar_reporte_satelital("Q089", area_ha=40.0, fraccion=0.25, nota="prueba")
    assert r["ha"] == pytest.approx(10.0) and r["nivel"] == "Crítico"
    assert bd.leer("SELECT COUNT(*) n FROM alertas WHERE origen='Imagen satelital' AND cuadrante_id='Q089'")["n"].iloc[0] == 1


def test_PI09_integridad_de_la_base(bd):
    """Toda predicción y toda alerta apuntan a registros que existen."""
    with sqlite3.connect(bd.DB_PATH) as con:
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert bd.leer("SELECT COUNT(*) n FROM predicciones_riesgo p LEFT JOIN detecciones d USING(evento_id) WHERE d.evento_id IS NULL")["n"].iloc[0] == 0
    assert bd.leer("SELECT COUNT(*) n FROM alertas a LEFT JOIN cuadrantes c USING(cuadrante_id) WHERE c.cuadrante_id IS NULL")["n"].iloc[0] == 0


def test_PI10_dashboard_abre_sin_errores(bd, medir):
    """La página de inicio del dashboard se ejecuta sobre la base de pruebas sin lanzar excepciones."""
    from streamlit.testing.v1 import AppTest

    with medir("abrir_dashboard_s"):
        at = AppTest.from_file(str(RAIZ / "codigo/frontend/dashboard.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.value for t in at.title] == ["Situación de la Reserva Nacional Tambopata"]
    tarjetas = [m for m in at.markdown if 'class="tarjeta"' in m.value]
    assert len(tarjetas) >= 4                                             # las cuatro cifras de la página de inicio
