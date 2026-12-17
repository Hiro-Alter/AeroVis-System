# Comparación de ResNet18 con ROI mejorada y ROI RGB

Esta carpeta conserva el contraste del OE2 sobre 50 000 recortes de prueba de HaGRIDv2. Los archivos proceden de la [revisión de entrenamiento 2616406](https://github.com/Hiro-Alter/tg-ml-rocm/tree/2616406568ab052e00cc2b018ee796ba557f16df). [Procedencia y SHA-256](procedencia.json) identifica cada copia y la ruta original. Las huellas corresponden a los bytes del origen.

| Variante | Aciertos | Exactitud |
| --- | ---: | ---: |
| ResNet18 histórico con ROI mejorada | 49 857 / 50 000 | 99,714 % |
| ResNet18 con ROI RGB sin mejoramiento | 49 893 / 50 000 | 99,786 % |

Se verificaron 49 803 aciertos comunes, 54 aciertos exclusivos del modelo histórico, 90 del modelo RGB y 53 errores comunes. El aumento observado fue de **36 aciertos netos**, equivalente a **0,072 puntos porcentuales**. La prueba bilateral exacta de McNemar por imagen dio **p = 0,00339**. El intervalo del 95 % de la diferencia obtenido por remuestreo de **1 587 participantes** fue de **+0,023 a +0,119 puntos porcentuales**. El primer cálculo usa los pares de imágenes y el segundo conserva juntas las observaciones de cada participante. [Resumen](runs/resnet18_roi_raw/mcnemar/mcnemar.json) · [Predicciones pareadas por imagen](runs/resnet18_roi_raw/mcnemar/paired_predictions.csv)

## Evidencia archivada

- Los dos YAML documentan el protocolo de entrenamiento. Las carpetas de ambas corridas conservan métricas, historial, matrices de confusión y métricas por clase en formatos tabulares.
- El [TorchScript RGB experimental](../../../models/resnet18_roi_raw/model_torchscript.pt) se acompaña de sus etiquetas y metadatos. Su entrada es RGB de 224 × 224 con normalización ImageNet. Para evaluarlo en AeroVis, se usará el recorte en color sin la rutina posterior al recorte, con la misma ROI que reciba el modelo histórico antes del mejoramiento.
- La referencia histórica es el [TorchScript de ResNet18](../../../models/resnet18/model_torchscript.pt) que ya utiliza AeroVis. Su huella coincide con la del artefacto del repositorio de entrenamiento. El catálogo operativo conserva su configuración vigente.

## Alcance y reproducción

El contraste compara dos corridas a escala completa sobre los mismos IDs de test en su representación correspondiente. La diferencia recoge las dos rutas de preparación tal como se usaron, que incluyen color frente a gris, realce y diferencias de compresión JPEG.

El repositorio de entrenamiento conserva el [evaluador pareado](https://github.com/Hiro-Alter/tg-ml-rocm/blob/2616406568ab052e00cc2b018ee796ba557f16df/scripts/compare_mcnemar.py) y el [organizador de ImageFolder](https://github.com/Hiro-Alter/tg-ml-rocm/blob/2616406568ab052e00cc2b018ee796ba557f16df/scripts/prepare_imagefolder.py). El primero comprueba rutas y etiquetas del test antes de comparar. El segundo reconstruye las carpetas por anotación y admite verificar su contenido contra un directorio de referencia. La evidencia archivada identifica las muestras del test pareado. La identidad exacta de los archivos de entrenamiento y validación que leyó la corrida histórica sigue pendiente de demostración mediante un manifiesto de aquella ejecución.

## Capturas propias de la Prueba 2

Se evaluaron 240 fotos sin oclusión añadida y 40 con oclusión parcial de un solo participante. Se ejecutó MediaPipe una vez por fotografía con margen 0,30. Ambos modelos recibieron el mismo recorte en memoria, redimensionado a 224 × 224 con la interpolación de AeroVis. La rama RGB conservó el color y la histórica aplicó la rutina posterior al recorte. En DirectML se reprodujeron las ROI, etiquetas y confianzas históricas. Las 5 omisiones bajo oclusión preceden al clasificador.

| Grupo | ROI válidas | Aciertos mejorada | Aciertos RGB | Aciertos elegibles mejorada | Aciertos elegibles RGB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sin oclusión añadida | 240/240 | 239/240 | 239/240 | 237/240 | 239/240 |
| Luz directa, sin oclusión añadida | 120/120 | 120/120 | 120/120 | 119/120 | 120/120 |
| Luz indirecta, sin oclusión añadida | 120/120 | 119/120 | 119/120 | 118/120 | 119/120 |
| Oclusión parcial, fondo complejo y luz directa | 35/40 | 31/40 | 32/40 | 30/40 | 31/40 |

Un acierto elegible coincide con la anotación y alcanza confianza de 0,95. Los cocientes de la tabla usan todas las fotos del grupo. Sin oclusión añadida, ambas variantes fallaron en la misma imagen, aunque la clasificaron en clases incorrectas distintas. RGB conservó dos predicciones correctas que la variante histórica dejó por debajo del umbral. Bajo oclusión, RGB acertó una imagen que la histórica había clasificado mal, con una confianza de 0,842 que dejó el acierto fuera del umbral operativo. En otra imagen, ambas acertaron y solo RGB alcanzó el umbral. El McNemar bilateral exacto por imagen se conserva como descripción de las discordancias. Con oclusión parcial hubo un solo par discordante en acierto, con `p = 1`. Sin oclusión, hubo dos pares discordantes en acierto elegible, con `p = 0,50`. La repetición de gestos y condiciones de un mismo participante limita la extrapolación.

[Resultados por grupo](capturas_propias/comparacion_por_condicion.csv) · [Predicciones pareadas](capturas_propias/predicciones_pareadas.csv) · [Huellas de ejecución](capturas_propias/ejecucion.json)

Para reproducir el ensayo, usar el dataset anotado original y un directorio de salida nuevo.

```powershell
python -m tests_future.evaluate_rgb_ablation --dataset RUTA_DATASET --output RUTA_RESULTADOS_NUEVA
```
