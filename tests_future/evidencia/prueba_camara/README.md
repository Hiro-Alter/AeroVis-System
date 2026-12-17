# Comprobación de la frecuencia de captura con YUY2 y MJPEG

La cámara USB entregó unos 16,62 cuadros/s con ambos formatos a 640 × 480, aunque OpenCV informó una frecuencia nominal de 30 cuadros/s. En la prueba con reconocimiento se mantuvo esa cadencia al retirar la pausa del ciclo. El límite observado corresponde a la adquisición en este equipo y en estas condiciones.

## Captura aislada

Se solicitó 640 × 480 a 30 cuadros/s por DirectShow y se fijó el formato al final, ya que solicitar la frecuencia después del formato podía devolver la captura a YUY2. Se comprobó el código de formato devuelto por OpenCV. En cuatro aperturas independientes, en orden YUY2, MJPEG, MJPEG y YUY2, se descartaron 25 lecturas iniciales por serie y se midieron 100 intervalos entre entregas consecutivas. Los 400 pares consecutivos presentaron diferencias en su CRC32. Se pidió al participante aumentar la iluminación antes de estas series. La iluminancia y el tiempo efectivo de exposición no se midieron. El valor de exposición consultado fue −5 y el control automático devolvió −1. Estos valores por sí solos no identifican la causa.

| Formato informado | Intervalos | Periodo medio (ms) | Cuadros/s |
|---|---:|---:|---:|
| YUY2 | 200 | 60,16 | 16,62 |
| MJPG | 200 | 60,16 | 16,62 |

## Reconocimiento

La medición con MJPEG siguió el mismo protocolo temporal del [ensayo anterior](20261217_091048/Informe.md), con ResNet18, DirectML y MediaPipe en video, ejecutando el reconocimiento sin interfaz gráfica conectada y con AirSim desconectado. Se verificó el modo MJPG al principio y al final. Se midieron cuatro bloques de 75 ciclos, tras 15 ciclos de adaptación por bloque, con pausas de 10, 0, 0 y 10 ms. Se inició el primer bloque tras ocho detecciones consecutivas. Los datos de reconocimiento YUY2 proceden de la sesión anterior con iluminación distinta. Se comparan las pausas dentro de cada sesión. La comparación controlada de formatos corresponde a la captura aislada.

Medias en ms, salvo el recuento de ROI y la frecuencia. Trabajo incluye MediaPipe y todas las tareas ajenas a la lectura y a la pausa. La columna MediaPipe corresponde a Hands.process. La lectura incluye la espera y entrega del fotograma mediante OpenCV.

| Formato | Pausa solicitada | ROI | Lectura | MediaPipe | Trabajo | Pausa medida | Periodo | Ciclos/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YUY2 | 10 | 147/150 | 32,00 | 13,26 | 18,24 | 9,93 | 60,17 | 16,62 |
| YUY2 | 0 | 146/150 | 41,66 | 13,50 | 18,51 | 0,00 | 60,16 | 16,62 |
| MJPEG | 10 | 150/150 | 32,28 | 12,72 | 17,94 | 9,91 | 60,13 | 16,63 |
| MJPEG | 0 | 150/150 | 42,24 | 12,77 | 17,92 | 0,00 | 60,16 | 16,62 |

La reproducción de la primera sesión alcanzó 55,84 ciclos/s en memoria con los mismos 300 fotogramas medidos y las mismas siete omisiones. En la segunda sesión se detectó la mano en los 300 ciclos. El cambio de formato por sí solo resultó insuficiente para alcanzar 30 cuadros/s. Queda abierta la contribución específica de la cámara, la exposición, el controlador y la ruta de captura. El cronometraje posterior no desagrega retroactivamente la duración de las etapas de los recorridos originales.

[Captura aislada](formatos_20261217_092322/resumen.json) · [Datos en vivo](mjpeg_20261217_092426/ciclos.csv) · [Configuración efectiva](mjpeg_20261217_092426/entorno.json) · [Medidas por bloque](mjpeg_20261217_092426/medidas.json) · [Script de formatos](../../formatos_camara.py) · [Script de reconocimiento](../../medir_camara_mjpeg.py)

## Reproducir el análisis

Desde la raíz del repositorio, con Python 3.10, se pueden recalcular las frecuencias de los CSV sin cámara ni dependencias externas.

```powershell
python -m tests_future.recalcular_camara
```

Los archivos `ciclos.csv` contienen los bloques medidos. Los registros `gesture_session_*.csv` incluyen el calentamiento y se conservan como evidencia de la ejecución. Cada `medidas.json` presenta la media, la mediana y el percentil 95 de los tiempos en milisegundos. En los dos archivos `entorno.json` se sustituyó el directorio local de salida por una ruta relativa al repositorio. Las mediciones corresponden a la revisión `bed21a0687775f53b2c1d74e6b143d4f7604ce77` de AeroVis.

## Repetir las mediciones

En Windows, con el entorno de AeroVis activado, ResNet18 disponible y la cámara 0 libre, ejecutar por separado desde la raíz del repositorio.

```powershell
python -m tests_future.medir_camara
python -m tests_future.formatos_camara
python -m tests_future.medir_camara_mjpeg
```

Mantener una mano visible durante las dos ejecuciones de reconocimiento. El [primer script](../../medir_camara.py) usa el formato predeterminado de la cámara, que fue YUY2 en el equipo ensayado. Antes de comparar resultados en otros equipos conviene comprobar el formato en el registro. Cada ejecución crea una carpeta con fecha y hora en `logs/prueba_camara/`. La reproducción en memoria usa los fotogramas de esa misma ejecución. Los registros publicados permiten recalcular los tiempos, pero no reconstruir las imágenes originales.
