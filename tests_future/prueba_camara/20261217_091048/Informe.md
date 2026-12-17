# AeroVis · Prueba complementaria de adquisición y reconocimiento

17 de diciembre de 2026 · Evaluación posterior a la Prueba 3.

En la configuración ensayada, la entrega de imágenes por la cámara y el controlador limitó la frecuencia. La llamada a MediaPipe fue la operación de procesamiento más costosa. Al retirar la pausa, la lectura ocupó casi todo el tiempo liberado y la frecuencia se mantuvo en 16,62 ciclos/s.

## Mediciones

Tiempos medios por ciclo en milisegundos. La columna de trabajo incluye MediaPipe, espejo, dibujo, extracción de la ROI, clasificación cuando procedía, estabilidad, señales, registro y demás tareas del ciclo, excluidas lectura y pausa. La frecuencia se calculó como el inverso del periodo medio.

| Condición | Ciclos | Ciclos/s | Periodo | Lectura | MediaPipe | Trabajo | Pausa real |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cámara sola | 200 | 16,62 | 60,16 | 59,85 | — | — | — |
| En vivo, 10 ms | 150 | 16,62 | 60,17 | 32,00 | 13,26 | 18,24 | 9,93 |
| En vivo, 0 ms | 150 | 16,62 | 60,16 | 41,66 | 13,50 | 18,51 | 0,00 |
| En memoria, 0 ms | 300 | 55,84 | 17,91 | 0,00 | 13,06 | 17,90 | 0,00 |

La pausa configurada de 10 ms duró 9,93 ms en promedio. Al retirarla, la lectura se prolongó en 9,65 ms y el periodo medio cambió menos de 0,01 ms. La duración de la lectura incluye la espera de un fotograma, la transferencia y la entrega por OpenCV. El control de cámara sola incluyó una comprobación de igualdad por CRC32 y no registró fotogramas consecutivos idénticos en las muestras medidas.

## Método y alcance

- USB Camera, índice 0, DirectShow, YUY2, 640 × 480. Se empleó el hilo de reconocimiento de AeroVis mediante la ejecución directa de su método run, con ResNet18, DirectML y MediaPipe Hands en modo de video. Se mantuvieron el reflejo horizontal, el dibujo, la estabilización y el registro por ciclo. Las señales se emitieron sin interfaz gráfica conectada y se simuló el estado desconectado de AirSim. El registro se limitó a eventos y medidas, con los campos de gesto, comando y confianza vacíos.
- Dos controles de cámara sola, antes y después del reconocimiento, de 100 intervalos cada uno tras 20 lecturas de calentamiento. En vivo se alternaron pausas de 10, 0, 0 y 10 ms en cuatro bloques de 75 ciclos medidos, cada uno precedido por 15 ciclos de adaptación. El registro empezó tras detectar ocho ROI consecutivas. Las dos repeticiones centrales fueron contiguas.
- Se midió la lectura directa de VideoCapture.read y la llamada a Hands.process. Esta última incluye la detección o seguimiento y estimación de puntos, según el estado del detector. La columna de trabajo incluye la clasificación de las ROI válidas. Los registros de ciclo proceden de un reloj monotónico de alta resolución.
- Se conservaron temporalmente en memoria los fotogramas de cada bloque, incluido el calentamiento, para repetirlos en el mismo orden sin espera de cámara y con el detector reiniciado por bloque. Se obtuvo una ROI válida en 147 de 150 ciclos con pausa y 146 de 150 sin pausa. Las 293 detecciones y las siete omisiones coincidieron por posición en la repetición. No se guardaron imágenes ni video. Los registros de eventos también contienen calentamiento. Para recalcular las cifras debe utilizarse ciclos.csv.
- El resultado describe el modo de cámara negociado en esta prueba. La contribución del sensor, la exposición y el controlador queda sin desagregar. La reproducción mide capacidad de procesamiento sobre esa secuencia. Los recorridos originales incluyeron AirSim y la interfaz y carecen de cronometraje independiente de captura. La prueba posterior respalda una explicación de su frecuencia, sin demostrar el reparto histórico de tiempos.
