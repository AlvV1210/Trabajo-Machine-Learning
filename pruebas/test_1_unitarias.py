"""Pruebas unitarias (PU): cada función del pipeline por separado, con entradas pequeñas y resultado conocido."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

import features as ft
import inferencia as inf
import monitoreo as mon


# ---------------------------------------------------------------- limpieza del Frente 1
@pytest.fixture(scope="module")
def panel():
    return ft.cargar_frente1()


def test_PU01_limpieza_frente1_sin_nulos(panel):
    """Después de la limpieza no quedan nulos en clima, alertas ni pérdida, y están los 273 cuadrantes."""
    assert panel[ft.CLIMA + ["n_alertas", "perdida_ha"]].isna().sum().sum() == 0
    assert panel["cuadrante_id"].nunique() == 273
    assert len(panel) == 273 * panel["semana_inicio"].nunique()
    assert (panel["perdida_ha"] >= 0).all()


def test_PU02_semana_sin_alerta_no_es_dato_faltante(panel):
    """Una semana sin conteo de alertas se guarda como 0 alertas y queda marcada como «no observada»."""
    crudo = pd.read_csv(ft.FR1_PATH)
    assert panel.loc[panel["alerta_observada"] == 0, "n_alertas"].eq(0).all()
    assert (panel["alerta_observada"] == 0).sum() == crudo["n_alertas"].isna().sum()


# ---------------------------------------------------------------- variables del Frente 1
def test_PU03_variables_frente1_son_54_y_numericas(panel):
    df, F = ft.construir_features_frente1(panel)
    assert len(F) == 54 and len(set(F)) == 54
    numericas = [c for c in F if c not in ft.CATEGORICAS]
    assert df[numericas].isna().sum().sum() == 0


def test_PU04_suma_movil_coincide_con_calculo_manual(panel):
    """`perdida_suma_4s` debe ser la suma de la semana actual y las tres anteriores del mismo cuadrante."""
    df, _ = ft.construir_features_frente1(panel)
    q = df.groupby("cuadrante_id")["perdida_ha"].sum().idxmax()          # el cuadrante con más pérdida
    s = df[df["cuadrante_id"] == q].reset_index(drop=True)
    for i in (10, 60, 120):
        assert s.loc[i, "perdida_suma_4s"] == pytest.approx(s.loc[i - 3:i, "perdida_ha"].sum())


def test_PU05_las_variables_no_miran_el_futuro(panel):
    """Fuga de datos: si se cambia la pérdida de la última semana, las variables de las semanas anteriores
    no deben cambiar (salvo `deficit_hidrico_4s`, que no usa la pérdida)."""
    _, F = ft.construir_features_frente1(panel)
    alterado = panel.copy()
    ultima = alterado["semana_inicio"].max()
    alterado.loc[alterado["semana_inicio"] == ultima, "perdida_ha"] += 50
    a, _ = ft.construir_features_frente1(panel)
    b, _ = ft.construir_features_frente1(alterado)
    antes = a["semana_inicio"] < ultima
    numericas = [c for c in F if c not in ft.CATEGORICAS]
    pd.testing.assert_frame_equal(a.loc[antes, numericas], b.loc[antes, numericas])


def test_PU06_objetivo_30d_es_la_suma_de_las_4_semanas_siguientes(panel):
    df, _ = ft.construir_features_frente1(panel)
    s = df[df["cuadrante_id"] == "Q001"].reset_index(drop=True)
    assert s.loc[20, "perdida_30d"] == pytest.approx(s.loc[21:24, "perdida_ha"].sum())
    assert np.isnan(s["perdida_30d"].iloc[-1])                           # la última semana no tiene futuro conocido


# ---------------------------------------------------------------- limpieza y regla del Frente 2
def test_PU07_normalizacion_de_clases_y_descarte_de_texto():
    crudo = pd.DataFrame({"clase_detectada": ["Person", "cutting-tree", "jaguar", "This dataset was exported via roboflow.com"],
                          "en_zona_intangible": ["True", "1", "False", "0"], "en_zona_amortiguamiento": [0, 0, 1, 0]})
    limpio = ft.normalizar_frente2(crudo)
    assert limpio["clase"].tolist() == ["persona", "motosierra", "jaguar"]
    assert limpio["en_zona_intangible"].tolist() == [1, 1, 0]


@pytest.mark.parametrize("clase, intangible, amortiguamiento, noche, reincidencia, esperado", [
    ("jaguar", 1, 0, 1, 5, 0),            # la fauna siempre es nivel Bajo, aunque sea de noche
    ("motosierra", 0, 0, 0, 0, 3),        # motosierra: Crítico en cualquier zona
    ("arma_fuego", 0, 1, 0, 0, 3),
    ("persona", 0, 0, 0, 0, 0),           # persona fuera de las zonas protegidas: Bajo
    ("persona", 0, 1, 0, 0, 1),           # persona de día en el amortiguamiento: Moderado
    ("persona", 1, 0, 0, 0, 2),           # persona de día dentro de la reserva: Alto
    ("persona", 1, 0, 1, 0, 3),           # ... de noche sube un nivel: Crítico
    ("persona", 0, 1, 0, 2, 2),           # reincidencia (2 amenazas en 7 días) sube un nivel
    ("trampa_caza", 0, 1, 1, 0, 2),       # la noche no agrava un objeto que no se mueve
    ("cazador", 1, 0, 1, 3, 3),           # nunca pasa de Crítico
])
def test_PU08_regla_de_riesgo(clase, intangible, amortiguamiento, noche, reincidencia, esperado):
    fila = pd.DataFrame([{"clase": clase, "en_zona_intangible": intangible, "en_zona_amortiguamiento": amortiguamiento,
                          "es_noche": noche, "amenazas_7d_estacion": reincidencia}])
    assert ft.asignar_riesgo(fila).iloc[0] == esperado


def test_PU09_variables_frente2_e_imputacion():
    crudo = pd.DataFrame({"clase": ["persona", "mono", "motosierra"], "confidence_score": [0.9, None, 0.7],
                          "distancia_limite_m": [0.0, 500.0, None], "distancia_a_carretera_m": [100.0, 6000.0, 3000.0],
                          "distancia_a_rio_m": [1500.0, None, 2500.0], "hora": [23, 12, 4],
                          "en_zona_intangible": [1, 0, 1], "en_zona_amortiguamiento": [0, 1, 0]})
    df = ft.construir_features_frente2(crudo)
    assert df[ft.F2_NUM + ft.F2_BOOL].isna().sum().sum() == 0
    assert df["es_noche"].tolist() == [1, 0, 1]
    assert df["distancia_a_rio_m"].iloc[1] == 2000.0                      # nulo -> mediana
    assert df["indice_estres_hidrico"].iloc[0] == pytest.approx(1.5)
    assert df["es_amenaza"].tolist() == [1, 0, 1]
    assert ft.matriz_frente2(df).shape[1] == len(ft.F2_COLUMNAS)


# ---------------------------------------------------------------- utilidades de la predicción
def test_PU10_niveles_de_deforestacion():
    prob = pd.Series([0.10, 0.30, 0.85, 0.85, 0.97, 0.97])
    ha = pd.Series([0.0, 0.5, 2.0, 4.0, 4.0, 8.0])
    assert inf.nivel_deforestacion(prob, ha, umbral=0.27).tolist() == [0, 1, 1, 2, 2, 3]


def test_PU11_sinonimos_de_clases():
    entrada = pd.Series(["Motosierra", "DISPARO", "camión", "Lobo de Río", "person", "ovni"])
    assert inf.normalizar_clase(entrada).tolist()[:5] == ["motosierra", "arma_fuego", "vehiculo_maderero", "lobo_de_rio", "persona"]
    assert pd.isna(inf.normalizar_clase(entrada).iloc[5])                 # clase desconocida


def test_PU12_coordenadas_a_cuadrante(estaciones):
    e = estaciones.iloc[:10]
    assert inf.cuadrante_de(e["latitud"], e["longitud"]) == e["cuadrante_id"].tolist()
    assert inf.cuadrante_de([-12.05], [-77.04]) == [None]                 # Lima: fuera de la zona vigilada


def test_PU13_semana_nueva_se_agrega_bien(panel):
    nueva = pd.DataFrame({"cuadrante_id": ["Q001", "Q002", "Q003"], "n_alertas": [10, -4, None]})
    p2 = inf.agregar_semana(panel, nueva)
    fila = p2[p2["semana_inicio"] == p2["semana_inicio"].max()].set_index("cuadrante_id")
    assert len(fila) == 273
    assert (p2["semana_inicio"].max() - panel["semana_inicio"].max()).days == 7
    assert fila.loc["Q001", "perdida_ha"] == pytest.approx(0.9)           # 10 alertas x 0.09 ha
    assert fila.loc["Q002", "n_alertas"] == 0 and fila.loc["Q003", "n_alertas"] == 0   # negativo o vacío -> 0


def test_PU14_imagen_satelital():
    bosque = Image.new("RGB", (200, 200), (40, 120, 45))
    suelo = Image.new("RGB", (200, 200), (170, 130, 90))
    assert inf.analizar_imagen_satelital(bosque)["fraccion_sin_cobertura"] < 0.01
    assert inf.analizar_imagen_satelital(suelo)["fraccion_sin_cobertura"] > 0.99
    mitad = bosque.copy(); mitad.paste(suelo.crop((0, 0, 100, 200)), (0, 0))
    assert inf.analizar_imagen_satelital(mitad)["fraccion_sin_cobertura"] == pytest.approx(0.5, abs=0.02)


# ---------------------------------------------------------------- monitoreo
def test_PU15_indice_de_cambio_en_los_datos():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    cortes = [-1, 0, 1]
    assert mon.psi(ref, rng.normal(0, 1, 5000), cortes) < 0.10            # misma distribución: estable
    assert mon.psi(ref, rng.normal(1.5, 1, 5000), cortes) > 0.25          # distribución desplazada: cambió
    assert "Estable" in mon.semaforo_psi(0.05) and "Cambió" in mon.semaforo_psi(0.40)
