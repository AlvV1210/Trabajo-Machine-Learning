"""Configuración común de las pruebas.

Las pruebas no tocan la base de datos real: cada sesión crea una base temporal con `bd.init()`.
Los tiempos medidos por las pruebas no funcionales se guardan en `pruebas/resultados/medidas.json`.
"""
import json
import sys
import time
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "codigo" / "backend"))
sys.path.insert(0, str(RAIZ / "codigo" / "ia_models"))

RESULTADOS = Path(__file__).resolve().parent / "resultados"
MEDIDAS: dict[str, float] = {}


@pytest.fixture(scope="session")
def bd(tmp_path_factory):
    """Base de datos común temporal, ya inicializada (273 cuadrantes, 5,277 detecciones históricas)."""
    import base_datos_comun as modulo

    modulo.DB_PATH = tmp_path_factory.mktemp("bd") / "pruebas.db"
    t = time.perf_counter()
    modulo.init()
    MEDIDAS["crear_base_de_datos_s"] = round(time.perf_counter() - t, 2)
    return modulo


@pytest.fixture(scope="session")
def estaciones():
    import pandas as pd

    return pd.read_csv(RAIZ / "datos" / "estaciones_sensores.csv")


@pytest.fixture
def medir():
    """Uso: `with medir("nombre"): ...` guarda los segundos transcurridos."""
    class _Cron:
        def __init__(self, nombre): self.nombre = nombre
        def __enter__(self): self.t = time.perf_counter(); return self
        def __exit__(self, *a): self.s = time.perf_counter() - self.t; MEDIDAS[self.nombre] = round(self.s, 3)
    return _Cron


def pytest_sessionfinish(session, exitstatus):
    RESULTADOS.mkdir(exist_ok=True)
    archivo = RESULTADOS / "medidas.json"
    if archivo.exists():                                      # una ejecución parcial conserva las medidas anteriores
        MEDIDAS.update({k: v for k, v in json.loads(archivo.read_text(encoding="utf-8")).items() if k not in MEDIDAS})
    archivo.write_text(json.dumps(MEDIDAS, indent=2, ensure_ascii=False), encoding="utf-8")
