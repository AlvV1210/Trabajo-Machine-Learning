"""Módulo de IA simulado (visión / audio) · BIODIVERSITY-GUARD Core AI.

El módulo real pertenece al curso hermano (1ASI0404) y es referencial para este proyecto. Este programa ocupa su
lugar en la demostración: corre como un proceso aparte y lo único que hace es ESCRIBIR detecciones en la base de
datos común, con los campos del contrato de interfaz y estado «nueva». No calcula niveles de riesgo: eso lo hace
el motor de ML (base_datos_comun.procesar_pendientes), que el dashboard ejecuta automáticamente.

Demostración de extremo a extremo (dos terminales):
    Terminal 1:  python iniciar.py
    Terminal 2:  python codigo/backend/modulo_ia_simulado.py --escenario incursion --cada 4

Otras formas de uso:
    python codigo/backend/modulo_ia_simulado.py --n 20 --cada 2      # 20 detecciones al azar, una cada 2 segundos
    python codigo/backend/modulo_ia_simulado.py --n 5 --cada 0       # 5 detecciones de inmediato
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base_datos_comun as bd  # noqa: E402
import rutas  # noqa: E402

# (clase, zona de la estación, tipo de sensor, hora del día) — una tarde y noche con una incursión que escala
ESCENARIO_INCURSION = [
    ("guacamayo", "Reserva", "camara", 16), ("mono", "Reserva", "camara", 17), ("persona", "Amortiguamiento", "camara", 17),
    ("jaguar", "Reserva", "camara", 20), ("vehiculo_ligero", "Reserva", "camara", 22), ("motosierra", "Reserva", "acustico", 23),
    ("arma_fuego", "Reserva", "acustico", 23), ("capibara", "Reserva", "camara", 5), ("trampa_caza", "Amortiguamiento", "camara", 7),
]


def _escenario() -> pd.DataFrame:
    est = pd.read_csv(rutas.DATOS / "estaciones_sensores.csv")
    dia = (bd.fecha_corte() + pd.Timedelta(days=1)).normalize()
    foco = est[est["zona"] == "Reserva"].sort_values("presion", ascending=False).iloc[0]   # estación de la reserva con más presión
    filas = []
    for i, (clase, zona, tipo, hora) in enumerate(ESCENARIO_INCURSION):
        cand = est[(est["zona"] == zona) & (est["tipo_sensor"] == tipo)]
        e = foco if (zona == "Reserva" and clase in ("vehiculo_ligero", "motosierra", "arma_fuego")) else cand.iloc[i % len(cand)]
        fecha = dia + pd.Timedelta(hours=hora, minutes=7 * i) + (pd.Timedelta(days=1) if hora < 12 else pd.Timedelta(0))
        filas.append({"clase_detectada": clase, "confidence_score": round(0.78 + 0.02 * (i % 9), 2), "latitud": e["latitud"],
                      "longitud": e["longitud"], "fecha_hora": fecha, "sensor_id": e["estacion_id"],
                      "tipo_sensor": "acustico" if tipo == "acustico" else e["tipo_sensor"]})
    return pd.DataFrame(filas)


def main() -> None:
    ap = argparse.ArgumentParser(description="Simula al módulo de IA escribiendo detecciones en la base de datos común")
    ap.add_argument("--n", type=int, default=10, help="número de detecciones al azar")
    ap.add_argument("--cada", type=float, default=3, help="segundos entre detecciones")
    ap.add_argument("--escenario", choices=["incursion"], help="secuencia fija para la demostración")
    a = ap.parse_args()
    bd.asegurar()
    tabla = _escenario() if a.escenario else bd.generar_detecciones_simuladas(a.n)
    print(f"Módulo IA conectado a {rutas.BD.name}. Enviando {len(tabla)} detecciones…\n")
    for _, f in tabla.iterrows():
        bd.recibir_del_modulo_ia(pd.DataFrame([f]))
        print(f"  [{f['sensor_id']} · {f['tipo_sensor']}] {pd.Timestamp(f['fecha_hora']):%d/%m %H:%M}  detectó «{f['clase_detectada']}» "
              f"(certeza {f['confidence_score']:.0%})  ->  tabla detecciones, estado «nueva»", flush=True)
        time.sleep(a.cada)
    print(f"\nListo. Quedan {bd.pendientes()} detecciones por procesar (el dashboard las clasifica solo; "
          "o ejecute: python codigo/backend/base_datos_comun.py procesar).")


if __name__ == "__main__":
    main()
