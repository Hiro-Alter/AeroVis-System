# Evidencia experimental de AeroVis System

La [matriz de trazabilidad](matriz_trazabilidad.md) vincula los requerimientos con su método, evidencia y resultado. Este índice permite localizar los resultados experimentales citados en la tesis y distingue los registros de una ejecución conservada de los resúmenes derivados.

| Evaluación | Evidencia disponible |
| --- | --- |
| Prueba 1. Clasificación sobre el conjunto reservado | Los historiales, las métricas y las matrices de confusión de la evaluación de modelos pertenecen al [repositorio de entrenamiento](https://github.com/Hiro-Alter/tg-ml-rocm). |
| Prueba 1. CLAHE antes de MediaPipe | [Conteos pareados de localización y aciertos](evidencia/prueba_1_detector_rgb_clahe.json) sobre 50 000 fotografías originales. El RGB localizó la mano objetivo en 42 308 imágenes y CLAHE en 40 898. La exactitud del flujo incluye las omisiones. |
| Prueba 1. Fotografías de gestos ajenos | [Resumen por clase y comando](evidencia/gestos_ajenos_fotografias.json). Hubo 1 832 predicciones elegibles en 3 000 fotografías con el umbral de 0,95, incluidas las omisiones en el denominador. Se evaluó la elegibilidad por imagen. |
| Prueba 2. Capturas propias | [Registros de la ejecución conservada](../logs/prueba_2_capturas_repeticion_01/) y [guía de evaluación](../tests_future/README.md). Se evaluaron 240 fotografías sin oclusión añadida y 40 con oclusión parcial. |
| Prueba 2. Margen y umbral | [Cuadrícula sobre 160 fotografías de selección](evidencia/prueba_2_margen_umbral.csv). La comparación con 80 fotografías reservadas sustentó mantener el margen de 0,30 y el umbral de 0,95. |
| Prueba 2. Medición por etapa | [Resumen de tiempos](evidencia/prueba_2_tiempos_por_etapa.csv) de la repetición con ambos modelos sobre 280 fotografías. Incluye el mejoramiento medido por separado, el dibujo y el total con y sin dibujo. |
| Prueba 3. Navegación en AirSim | [Indicadores por recorrido](evidencia/prueba_3_recorridos.csv) y [recuentos por tipo de comando](evidencia/prueba_3_comandos.csv). En los cuatro recorridos se contabilizaron 167 solicitudes programadas y 216 ignoradas por el controlador. Una programación registra una decisión del controlador. |
| Prueba 3. Sesiones guiadas | [Resumen de las sesiones A y B](evidencia/sesiones_guiadas.csv). Con AirSim desconectado, dos de las cuatro posturas ajenas dieron lugar a solicitudes falsas durante los 24,101 s de consigna. La señal de teléfono generó cinco de avanzar y la de cuatro dedos, cinco de aterrizar. Se contó aparte una solicitud de aterrizaje al retirar la mano. En las cuatro transiciones entre gestos válidos no se identificaron solicitudes de una tercera etiqueta. |
| Prueba complementaria de adquisición | [Protocolo y resultados](../tests_future/evidencia/prueba_camara/README.md), [captura aislada](../tests_future/evidencia/prueba_camara/formatos_20261217_092322/resumen.json), [ciclos YUY2 y reproducción en memoria](../tests_future/evidencia/prueba_camara/20261217_091048/ciclos.csv) y [ciclos MJPEG](../tests_future/evidencia/prueba_camara/mjpeg_20261217_092426/ciclos.csv). |

La [comparación de ResNet18 con entrada RGB y con mejoramiento](../tests_future/evidencia/oe2_resnet18/README.md) corresponde a un ensayo separado de las [pruebas de CLAHE](../tests_future/evidencia/oe2_detector/README.md) y de la comparación entre arquitecturas. Esa variante experimental queda fuera del manifiesto de modelos seleccionables de la aplicación.

El [material complementario en Zenodo](https://doi.org/10.5281/zenodo.25107013) incluye los cuatro videos de recorrido, las 280 fotografías propias con sus anotaciones y los registros de navegación, sesiones guiadas y análisis por imagen.

## Frecuencia de adquisición y tiempo de decisión

En los cuatro recorridos se registraron 16,62 ciclos/s. Las cinco predicciones consecutivas exigidas para programar una orden abarcan cuatro intervalos. Con el periodo medio de 60,15 ms, esos intervalos suman unos 241 ms, próximos a los 239 ms medidos en las 50 órdenes nuevas. El tiempo de decisión termina al programar la orden y excluye la respuesta del simulador.

En una prueba posterior a 640 × 480 píxeles se solicitaron 30 cuadros/s y la captura aislada entregó 16,62 cuadros/s tanto en YUY2 como en MJPEG. Con ResNet18 y AirSim desconectado, al retirar la pausa de 10 ms en MJPEG, la lectura pasó de 32,28 a 42,24 ms y la frecuencia se mantuvo en unos 16,6 ciclos/s. Al procesar en memoria los mismos 300 fotogramas medidos de la sesión YUY2 con el seguimiento de MediaPipe activo, se alcanzaron 55,84 ciclos/s.

Los resultados indican que la adquisición limitó la frecuencia en el equipo ensayado. El ensayo no aisló el aporte del sensor, la exposición o el controlador. Para [recalcular las medidas](../tests_future/recalcular_camara.py) desde la raíz, ejecute `python -m tests_future.recalcular_camara`.
