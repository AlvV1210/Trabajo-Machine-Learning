# BIODIVERSITY-GUARD Predict · Reserva Nacional Tambopata

Trabajo Final de **1ACC0057 Machine Learning** (UPC, sección 16623, Grupo 2).

El sistema ayuda a la jefatura de la reserva y a sus guardaparques a decidir **dónde patrullar primero**:

- **Frente 1 – Deforestación:** identifica qué cuadrantes de 5 × 5 km tienen mayor riesgo de pérdida de bosque en los próximos 7 y 30 días.
- **Frente 2 – Incursiones:** asigna un nivel de riesgo (Bajo, Moderado, Alto, Crítico) a cada detección de cámaras trampa, sensores acústicos o reportes de campo.

**El foco del Frente 1 es dónde podría ocurrir la deforestación, no cuándo ocurrirá exactamente.** Los horizontes de 7 y 30 días sirven para priorizar zonas; el sistema no predice un día ni una hora precisos.

| Integrante | Código | Rol |
|---|---|---|
| Fabian Marcelo Rojas Cuadros | U202218498 | Data Scientist |
| Jersson Aldair Aguilar Dominguez | U20231E612 | ML Engineer |
| Aaron Alvaro Felices Vallejos | U202315164 | Data Architect |

## Abrir el dashboard (2 pasos, no hay que entrenar nada)

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
python iniciar.py
```

`iniciar.py` comprueba las librerías y los archivos, crea la base de datos de demostración (unos segundos) y abre el dashboard en `http://localhost:8501`. Los modelos ya entrenados están en `codigo/ia_models/modelos/`.

Para comprobar el entorno sin abrir nada: `python iniciar.py --revisar`.

## Demostración del flujo completo (IA → base de datos → dashboard)

Con el dashboard abierto, en **otra terminal**:

```bash
python codigo/backend/modulo_ia_simulado.py --escenario incursion
```

El programa hace el papel del módulo de IA: escribe nueve detecciones en la base de datos común con estado «nueva» (fauna, una persona, y una secuencia nocturna de vehículo, motosierra y disparo en la estación EST-18). En unos segundos el dashboard las recoge, las clasifica y muestra las alertas en *Inicio* y *Alertas* sin recargar la página. Otras opciones: `--n 20` (detecciones al azar) y `--cada 1` (segundos entre detecciones).

Para volver al estado inicial de la demostración: `python codigo/backend/base_datos_comun.py init`.

## Base de datos y flujo de datos

La aplicación usa una base **SQLite local** (`datos/biodiversity_guard.db`) como punto común entre la interfaz, el módulo de IA y los modelos. Allí se conservan las detecciones recibidas, sus clasificaciones y alertas, los datos semanales cargados, los pronósticos vigentes y las validaciones de los guardaparques. Esto permite que los módulos compartan resultados y que el dashboard conserve el estado entre ejecuciones. SQLite no requiere un servidor aparte; para un despliegue multiusuario se podría migrar a PostgreSQL.

El flujo de datos funciona así:

1. Los datasets históricos y los modelos ya entrenados se cargan desde `datos/` y `codigo/ia_models/modelos/`.
2. En **Ingresar datos**, se pueden registrar detecciones manualmente o subir un CSV/Excel con `clase_detectada`, `latitud` y `longitud`. El sistema valida clases y coordenadas dentro del ámbito de Tambopata antes de analizarlas.
3. Las detecciones válidas se clasifican con el modelo del Frente 2 y se guardan en la base de datos; las de riesgo alto o crítico generan alertas que aparecen en el dashboard. También se puede subir una foto, confirmar manualmente qué muestra y guardar el registro.
4. Para actualizar el Frente 1, se sube un CSV/Excel semanal con `cuadrante_id` y `n_alertas` (el clima es opcional). La semana se guarda en la base de datos y el modelo ya entrenado recalcula los riesgos por cuadrante a 7 y 30 días; no se reentrena automáticamente.
5. Una imagen satelital o de dron se analiza en la interfaz y, al guardar el reporte, sus resultados y la alerta correspondiente quedan en la base de datos.

La carga ocurre en la instancia que ejecuta la aplicación: no se envían automáticamente los archivos a un servicio externo. El archivo de SQLite es local y se crea/prepara al iniciar; por eso no se incluye en Git. Las plantillas y ejemplos están en `datos/ejemplos/`.

## Carpetas

| Carpeta | Contenido |
|---|---|
| `codigo/frontend/` | `dashboard.py`: el dashboard (Streamlit). |
| `codigo/backend/` | Base de datos común, inferencia con los modelos guardados, monitoreo y el simulador del módulo de IA. |
| `codigo/ia_models/` | Entrenamiento, evaluación y reentrenamiento; `modelos/` contiene los modelos entrenados. |
| `datos/` | Datasets finales de ambos frentes, estaciones, cuadrantes y archivos de ejemplo para probar la carga de datos. |
| `pruebas/` | Plan de pruebas implementado con pytest y resultados de la última ejecución. |
| `docs/` | Informe final (PDF), manual de usuario (PDF), guion del video y `reportes/` con las figuras y métricas de cada hito. |

## Páginas del dashboard

| Página | Para qué sirve |
|---|---|
| Inicio | Situación del día, zonas más urgentes y lo último que llegó de los sensores. |
| Mapa | Los 273 cuadrantes: alerta de deforestación, riesgo de incursión en el sector, minería, agricultura. |
| Plan de patrullaje | Hoja de ruta semanal con el motivo y la estrategia sugerida para cada zona. |
| Alertas | Lista de alertas; al cerrarlas el guardaparque indica si se confirmó o fue falsa alarma. |
| Ingresar datos | Archivo CSV/Excel, registro manual, foto, imagen satelital, alertas de la semana, simulador. |
| Indicadores | KPI de respuesta, presión, planificación y monitoreo con semáforo. |
| Impacto | Bosque, biomasa y CO₂ que se pueden proteger (ODS 13) y fauna y amenazas registradas (ODS 15). |
| Estado del sistema | Flujo de datos, modelos en uso, cambios en los datos y recomendación de reentrenar. |
| Ayuda | Significado de los niveles, estrategias y uso responsable. |

## Comandos opcionales (para quien quiera reproducir los resultados)

```bash
python codigo/ia_models/reentrenar.py --probar          # evalúa un reentrenamiento sin reemplazar los modelos (~20 s)
python codigo/ia_models/reentrenar.py                   # reentrena y publica solo si supera la puerta de calidad
python codigo/ia_models/evaluacion_final_hito4.py       # estabilidad, variables, sesgos e impacto (unos 6 min)
python codigo/ia_models/modelado_avanzado_hito3.py      # entrenamiento completo con comparación de modelos (tarda varios minutos)
python codigo/ia_models/figuras_informe.py              # figuras del informe
```

## Qué es real y qué es simulado

- **Real:** alertas de deforestación (Geobosques), clima (SENAMHI), uso del suelo (MapBiomas), límites (SERNANP) y las anotaciones de imágenes (Roboflow).
- **Simulado:** la ubicación, la fecha y el sensor de cada detección del Frente 2 (no existe aún una red de sensores instalada) y el módulo de IA que las envía. Los niveles de riesgo provienen de una regla definida por el equipo, pendiente de validación en campo.
- Los cuadrantes del mapa son una aproximación de 5 × 5 km; la geometría oficial debe cargarse antes de un uso operativo.

Repositorio: https://github.com/AlvV1210/Trabajo-Machine-Learning.git

## Pruebas automáticas

```bash
python -m pytest                              # 66 pruebas en alrededor de un minuto
python -m pytest --cov=codigo/backend -v      # con detalle y cobertura
python -m pytest -m "not lento"               # omite la prueba de reentrenamiento
```

Las pruebas están en `pruebas/`, un archivo por nivel: unitarias, funcionales, de integración y no funcionales. Usan una base de datos temporal, así que no modifican la del dashboard. Los resultados (tiempos, métricas recalculadas, cobertura) quedan en `pruebas/resultados/`.
