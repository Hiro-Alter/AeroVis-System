# Evaluaciones experimentales de AeroVis

La [guía de adquisición](evidencia/prueba_camara/README.md) describe la comparación de YUY2 y MJPEG y la reproducción en memoria. Desde la raíz, `python -m tests_future.recalcular_camara` resume los registros sin abrir la cámara. Para repetir las mediciones se usan [medir_camara](medir_camara.py), [formatos_camara](formatos_camara.py) y [medir_camara_mjpeg](medir_camara_mjpeg.py).

Las comparaciones de [CLAHE antes de MediaPipe](evidencia/oe2_detector/README.md) y de [ResNet18 con y sin mejoramiento](evidencia/oe2_resnet18/README.md) se documentan por separado.

## Capturas experimentales de la Prueba 2

La [ejecución conservada](../logs/prueba_2_capturas_repeticion_01/) contiene los CSV, el resumen de resultados y `run_info.json`, que documenta el entorno, el protocolo y las huellas de los archivos. Las imágenes y sus anotaciones se encuentran en el Anexo D del trabajo de grado.

Desde la raíz del repositorio, con las dependencias del aplicativo instaladas, indica la carpeta que contiene `annotations.json` y elige una carpeta nueva para la salida:

```powershell
python -m tests_future.evaluate_captures --dataset "ruta/al/dataset" --output "logs/prueba_2_nueva"
```

El evaluador procesa las 280 fotografías con ambos modelos y reutiliza los módulos de detección e inferencia del aplicativo. Los tiempos corresponden al reconocimiento a partir de una imagen en memoria, hasta obtener la etiqueta y su confianza.

## Evaluación de margen y umbral

```powershell
python -m tests_future.evaluate_margin_threshold --dataset "ruta/al/dataset" --output "logs/calibracion_margen_umbral_02"
```

El ensayo compara los márgenes 0,00, 0,15, 0,30 y 0,45 con umbrales desde 0,80 hasta 0,99 en la cuadrícula que registra el script. El margen 0,00 usa el cuadrado base definido por los puntos de referencia, sin ampliación. Se mantienen fijos ResNet18, el espejo y la preparación de la entrada. En cada foto se comparte una detección de MediaPipe entre los recortes. Se prueban los umbrales sobre las etiquetas y confianzas guardadas para cada margen.

La referencia es 0,30 / 0,95. Sobre las 160 capturas base de las repeticiones 1 y 2 se elige la pareja con más aciertos elegibles entre las que no aumentan los errores elegibles de la referencia. En empate se prefieren menos errores, luego el margen más próximo al de referencia y después el umbral más próximo al de referencia. Si el empate persiste se eligen los valores menores. El script guarda la selección antes de evaluar la repetición 3. Se recomienda la candidata solo si, entre esas 80 capturas, vuelve a aumentar los aciertos elegibles sin aumentar los errores elegibles. Las 40 imágenes bajo oclusión se reportan aparte y quedan fuera de la decisión.

La salida registra la cuadrícula, las predicciones por imagen y margen, la pareja seleccionada antes de la reserva, la comprobación de la rama histórica y las huellas de las imágenes, los pesos, la configuración y el código. La cobertura usa todas las fotografías de cada bloque como denominador. La exactitud entre las elegibles usa solo las predicciones con confianza igual o superior al umbral. Esta evaluación retrospectiva se realiza con fotografías de un único participante. Los recorridos históricos aportan evidencia independiente sobre el funcionamiento de la configuración original en simulación.

La corrida 02 amplía la calibración de la corrida 01 con el margen 0,00. Ambas usan las mismas repeticiones. La segunda corrida comprueba la sensibilidad de la selección a la cuadrícula de márgenes y vuelve a evaluar la misma reserva.

Para regenerar la figura de exactitud y cobertura de los dos modelos a partir de la Prueba 2 histórica:

```powershell
python -m tests_future.plot_prueba2_coverage --predictions logs/prueba_2_capturas_repeticion_01/predictions.csv --output cobertura_exactitud_prueba2.png
```

La figura requiere Matplotlib. Cada marcador representa un umbral de la cuadrícula. El aro negro señala 0,95. Las imágenes sin ROI se incluyen en el denominador de la cobertura y quedan fuera del denominador de la exactitud entre elegibles.
