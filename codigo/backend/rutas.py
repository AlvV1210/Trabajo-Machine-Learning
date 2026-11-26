"""Rutas del proyecto en un solo lugar.

Estructura de entrega pedida en el enunciado:
    codigo/frontend   -> dashboard (Streamlit)
    codigo/backend    -> base de datos común, inferencia, monitoreo, ingesta
    codigo/ia_models  -> entrenamiento, evaluación y modelos entrenados (modelos/)
    datos/            -> datasets y ejemplos
    docs/             -> informe, manual y reportes (figuras y métricas)
"""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
CODIGO = BACKEND.parent
RAIZ = CODIGO.parent
FRONTEND, IA_MODELS = CODIGO / "frontend", CODIGO / "ia_models"
DATOS = RAIZ / "datos"
MODELOS = IA_MODELS / "modelos"
DOCS = RAIZ / "docs"
REPORTES = DOCS / "reportes"
REP_EDA, REP_H2, REP_H3, REP_H4 = REPORTES / "eda", REPORTES / "hito2", REPORTES / "hito3", REPORTES / "hito4"
BD = DATOS / "biodiversity_guard.db"

for _p in (BACKEND, IA_MODELS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
