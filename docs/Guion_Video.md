# Guion del video de impacto

Archivo: `Video_Demo_BiodiversityGuard_Predict.mp4` (97 segundos, 1920 × 1080, sin audio).
El video muestra el flujo completo: el módulo de IA captura, la base de datos guarda y el dashboard muestra la predicción.
Las pantallas son capturas reales del dashboard. **El video no tiene narración grabada**: este guion contiene el texto sugerido para que el equipo lo grabe encima o lo use al presentarlo en vivo.

| Tiempo | Pantalla | Narración sugerida |
|---|---|---|
| 0:00 – 0:05 | Título | BIODIVERSITY-GUARD Predict: alerta temprana de deforestación e incursiones en la Reserva Nacional Tambopata. |
| 0:05 – 0:12 | Inicio | La jefatura abre el dashboard y ve la situación del día: zonas que requieren atención, bosque en riesgo y alertas pendientes. |
| 0:12 – 0:19 | Terminal del módulo de IA | En otro proceso, el módulo de IA envía nueve detecciones a la base de datos común, con estado «nueva». |
| 0:19 – 0:26 | Estado del sistema | El sistema las recoge solo: completa su cuadrante y su zona, y el modelo del Frente 2 les asigna un nivel de riesgo. |
| 0:26 – 0:33 | Alertas | Aparecen tres alertas críticas en el cuadrante Q089: vehículo de noche, motosierra y disparo dentro de la reserva. |
| 0:33 – 0:40 | Mapa: riesgo de incursión | El mapa muestra el nivel de riesgo de amenaza en cada sector durante los últimos 30 días. |
| 0:40 – 0:47 | Carga de la semana | Al cargar las alertas de deforestación de la semana, el Frente 1 recalcula el pronóstico a 7 y 30 días. |
| 0:47 – 0:54 | Mapa: deforestación | Cada cuadrante de 5 × 5 km recibe su nivel de alerta de deforestación para el próximo mes. |
| 0:54 – 1:01 | Plan de patrullaje | Con 20 cuadrantes por semana, el sistema arma la hoja de ruta y reserva visitas de exploración. |
| 1:01 – 1:08 | Estrategias | Para cada tipo de amenaza propone una estrategia: desde la observación hasta la interdicción coordinada. |
| 1:08 – 1:15 | Verificación | El guardaparque cierra la alerta indicando si se confirmó o fue falsa alarma. Si solo hay personas, el sistema pide verificar. |
| 1:15 – 1:22 | Impacto | El pronóstico se traduce en bosque, biomasa y CO₂ protegidos, y en fauna registrada: ODS 13 y 15. |
| 1:22 – 1:29 | Monitoreo | El sistema vigila sus propios modelos y avisa cuándo conviene reentrenarlos. |
| 1:29 – 1:37 | Cierre | Con datos que los modelos no conocían: 8 de cada 10 pérdidas avisadas un mes antes, 99 % de incursiones críticas reconocidas y entre 17 % y 28 % menos deforestación en el escenario de 20 cuadrantes por semana. |

## Cómo repetir la demostración en vivo (sustentación)

1. Terminal 1: `python codigo/backend/base_datos_comun.py init` y luego `python iniciar.py`.
2. Mostrar *Inicio* y *Alertas*.
3. Terminal 2: `python codigo/backend/modulo_ia_simulado.py --escenario incursion`.
4. Sin recargar, mostrar los avisos, *Alertas* (tres críticas en Q089) y *Mapa → Riesgo de incursión en el sector*.
5. *Ingresar datos → Alertas de deforestación de la semana*: cargar `datos/ejemplos/semana_ejemplo.csv` y mostrar *Mapa → Alerta de deforestación*.
6. *Plan de patrullaje* (estrategias), cerrar una alerta en *Alertas*, y terminar en *Impacto* y *Estado del sistema*.
