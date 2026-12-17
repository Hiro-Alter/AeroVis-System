# OE2 · Piloto de realce antes de MediaPipe

El [evaluador](../../evaluate_detector_ablation.py) aplica una pasada estática por condición. Ambas ROI se obtienen del mismo fotograma antes de CLAHE. El clasificador opera con la ResNet18 histórica y los parámetros de AeroVis. Se registra el acierto sobre todas las fotos y el acierto con confianza de al menos 0,95. Cada ejecución guarda el protocolo, los pares por imagen y un resumen.

## Validación

Se obtuvieron 24 JPEG originales de la partición de validación, ocho por clase (`fist`, `like` y `palm`) de ocho sujetos distintos dentro de cada clase. Se tomó el primer ID de cada sujeto en orden lexicográfico y se muestrearon ocho IDs con `random.Random(f'42:{clase}')`. Las imágenes se extrajeron por rangos de los ZIP oficiales y se cotejaron con su CRC. Los IDs y las referencias se conservan en `pairs.jsonl`.

| Condición | RGB | CLAHE | Solo RGB | Solo CLAHE |
| --- | ---: | ---: | ---: | ---: |
| [Originales](piloto_val/summary.json) | 22/24 | 23/24 | 0 | 1 |
| [Las mismas imágenes oscurecidas con gamma 2](piloto_val_gamma2/summary.json) | 20/24 | 20/24 | 1 | 1 |

La variable de la tabla es la detección de la mano gesticulante. El CLAHE se aplicó sobre L de Lab con límite 2,0 y cuadrícula 8 × 8. Se cotejó la caja ajustada de puntos contra la mano anotada de mayor IoU, con mínimo 0,10 y registro de ambigüedad si las dos mejores coincidencias difieren en 0,05 o menos. La ROI cuadrada histórica se reconstruye con origen normalizado por eje y lado normalizado por la mayor dimensión de la imagen. Es la codificación del generador histórico. Se conservan por separado la referencia cuadrada, la caja anotada original y la ROI final. Para contrastar la clasificación, `--historical-predictions` recupera la predicción histórica real del modelo A por ID. La entrada `reference_reconstructed` registra una inferencia separada con el recorte reconstruido desde el JPEG original.

El tiempo medio de procesamiento de las dos ramas sobre los originales fue 77,61 ms por imagen, que proyecta aproximadamente 65 min para 50 000 imágenes antes de sumar lectura, decodificación, reconstrucción de la referencia y escritura. El coste de la corrida formal depende de las dimensiones, del disco y de la proporción de imágenes con ROI. Las dos corridas de validación son un piloto técnico de tres clases. La clave de comparación es el archivo y su etiqueta, y se comprobó que el manifiesto de descarga del vocabulario cubre los mismos 50 000 archivos de la Prueba 1, con 49 857 aciertos históricos.

### Sensibilidad al límite de contraste

Se repitió el piloto de 24 imágenes de validación con `--clip-limit 1.0` y `--clip-limit 1.5`, conservando L de Lab y la cuadrícula de 8 × 8. En cada condición, los tres límites (1,0, 1,5 y 2,0) devolvieron las mismas decisiones de detección de la mano objetivo y corrección de la clase para cada ID. En originales, RGB detectó 22/24 y CLAHE 23/24. Con gamma 2, ambas ramas detectaron 20/24. Esta comprobación describe el piloto de tres clases. [Originales, límite 1,0](piloto_sensibilidad_original_clip_1.0/summary.json) · [Originales, límite 1,5](piloto_sensibilidad_original_clip_1.5/summary.json) · [Gamma 2, límite 1,0](piloto_sensibilidad_gamma2_clip_1.0/summary.json) · [Gamma 2, límite 1,5](piloto_sensibilidad_gamma2_clip_1.5/summary.json).

## Capturas propias

Los 280 PNG coincidieron por SHA-256 con el registro histórico. Se conservó su captura original y se reprodujo el volteo de la configuración de AeroVis.

| Condición | Aciertos RGB | Aciertos CLAHE |
| --- | ---: | ---: |
| Total | 270/280 | 264/280 |
| Luz directa sin oclusión añadida | 120/120 | 120/120 |
| Luz indirecta sin oclusión añadida | 119/120 | 114/120 |
| Oclusión parcial | 31/40 | 30/40 |

[Resumen por condición](capturas_propias/summary.json). Ambos recortes RGB de la Figura 22 coinciden con las cajas históricas. En `right_busy_dim_dislike_02_none.png`, RGB predijo `dislike` con 0,872 y CLAHE predijo `fist` con 0,967. En `right_busy_dim_like_02_none.png`, RGB predijo `fist` con 0,987 y CLAHE omitió la detección. Los puntos y los contornos por condición se conservan en el registro para el cotejo visual. Estas capturas corresponden a un participante.

## Comparación exploratoria con aumento del brillo

Se sumaron 30 o 60 unidades a V de HSV, con saturación a 255, antes de MediaPipe. El recorte para ResNet18 siempre salió del fotograma original. Con las salidas estáticas se reconstruyó la política de [GRLib](https://arxiv.org/html/2310.14919#S4.SS1.SSS1) que acepta la primera detección en la secuencia RGB, +30 y +60. La política reintenta después de una omisión del detector. Las huellas, cajas y predicciones RGB coincidieron por archivo con la corrida anterior.

| Variante | Aciertos en luz indirecta | Aciertos con confianza ≥ 0,95 en luz indirecta | Aciertos en las 280 fotos | Aciertos con confianza ≥ 0,95 en las 280 fotos |
| --- | ---: | ---: | ---: | ---: |
| RGB | 119/120 | 118/120 | 270/280 | 267/280 |
| CLAHE | 114/120 | 113/120 | 264/280 | 261/280 |
| Brillo +30 en todas | 119/120 | 119/120 | 268/280 | 265/280 |
| Brillo +60 en todas | 119/120 | 119/120 | 265/280 | 264/280 |
| Reintento condicionado | 119/120 | 118/120 | 271/280 | 267/280 |

Con +30 y +60 se corrigió el `like` del panel (b), con confianza 1,000 en ambos casos. +30 pasó a clasificar mal el `dislike` del panel (a), mientras que +60 lo conservó con confianza 0,988 y perdió otro acierto bajo luz indirecta. El reintento no se activó en la condición de luz indirecta porque RGB detectó mano en las 120 imágenes. Entre las cinco omisiones bajo oclusión parcial, +30 recuperó un `two_up` correcto con confianza 0,621. Aunque +60 alcanzó 0,995 en esa imagen, el reintento conserva la detección anterior por su regla de selección. [Resumen](capturas_brillo/summary.json) · [Registros por imagen](capturas_brillo/pairs.jsonl).

## Corrida formal sobre HaGRIDv2 original

Los [50 000 registros por imagen](test_formal_clahe/pairs.jsonl.gz) se distribuyen comprimidos con gzip. El campo `pairs_sha256` de [analysis.json](test_formal_clahe/analysis.json) corresponde al contenido descomprimido. Los scripts de [resumen](../../summarize_detector_ablation.py) y [comparación](../../compare_detector_gamma.py) leen directamente la copia comprimida si falta el archivo `pairs.jsonl`. En los protocolos publicados, `images` identifica el conjunto de datos mediante una ruta relativa en lugar del directorio personal de la ejecución.

Se verificaron 50 000 pares únicos de las diez clases del vocabulario, correspondientes a 1 587 sujetos. Cada archivo, clase y sujeto coincide con el manifiesto de descarga. La corrida registró 102,6 minutos hasta la última imagen. [Protocolo](test_formal_clahe/protocol.json) · [Resumen de ejecución](test_formal_clahe/summary.json) · [Análisis verificado](test_formal_clahe/analysis.json).

| Indicador | RGB | CLAHE |
| --- | ---: | ---: |
| Fotogramas con alguna mano detectada | 46 289/50 000 | 45 004/50 000 |
| Coincidencia con la mano objetivo | 42 308/50 000 | 40 898/50 000 |
| Aciertos de la tubería sobre todas las imágenes | 42 564/50 000 | 41 186/50 000 |
| Aciertos con coincidencia de la mano objetivo | 42 107/50 000 | 40 696/50 000 |
| Aciertos con confianza ≥ 0,95 sobre todas las imágenes | 42 107/50 000 | 40 723/50 000 |
| ROI ajustadas al borde, entre las ROI generadas | 1 302/46 289 | 1 275/45 004 |
| ROI finales rectangulares, entre las ROI generadas | 691/46 289 | 697/45 004 |
| Mediana de procesamiento en memoria | 35,05 ms | 45,47 ms |

CLAHE recuperó 900 coincidencias de la mano objetivo y perdió 2 310. El saldo fue de −2,82 puntos porcentuales (IC del 95 % por remuestreo de sujetos, −3,16 a −2,49). La exactitud cambió −2,756 puntos (IC del 95 %, −3,09 a −2,44). El resumen ampliado conserva McNemar y Wilcoxon por imagen como referencia complementaria y la incertidumbre agrupada por sujeto como comparación principal.

En las 39 998 coincidencias comunes, la mediana del IoU frente a la ROI histórica fue 0,8292 con RGB y 0,8317 con CLAHE. El cambio medio pareado fue +0,00017 (IC del 95 %, −0,00037 a +0,00070). La mediana de cobertura de la caja anotada fue 1 en ambas ramas. El instrumento de tiempo abarca desde el fotograma en memoria hasta obtener la predicción o registrar la omisión. La mediana de la etapa de realce fue de 10,48 ms.

La referencia de clasificación de Prueba 1 obtuvo 49 857/50 000 y la tubería operativa RGB alcanzó 42 564/50 000, una diferencia de −14,586 puntos porcentuales. La inferencia sobre recortes reconstruidos produjo 49 862 aciertos. Se conserva como cotejo independiente de la predicción histórica. El contraste combina las diferencias de detección, geometría y preparación de entrada de ambas rutas.

## Subconjunto con oscurecimiento sintético

Se compararon 1 000 imágenes de 665 sujetos en dos condiciones, original y oscurecida con gamma 2. Se reutilizaron los resultados originales de los mismos archivos y se verificaron sus huellas, anotaciones y parámetros de inferencia. CLAHE en L de Lab se mantuvo en 2,0 y 8 × 8.

| Condición | Localizaciones de la mano objetivo, RGB | Localizaciones, CLAHE | Diferencia CLAHE − RGB, pp (IC del 95 %) |
| --- | ---: | ---: | ---: |
| Original | 858/1 000 | 812/1 000 | −4,6 (−6,28 a −2,94) |
| Gamma 2 | 839/1 000 | 808/1 000 | −3,1 (−4,61 a −1,63) |

El cambio del efecto de CLAHE entre condiciones fue de +1,5 puntos porcentuales (IC del 95 % por remuestreo de sujetos, −0,49 a +3,52). El oscurecimiento modifica digitalmente la intensidad en la misma escena. La evidencia corresponde a esa perturbación controlada. [Protocolo](test_gamma2/protocol.json) · [Comparación pareada](test_gamma2/comparison.json).

## Piloto de encuadre antes de MediaPipe

Se reutilizaron 24 fotos RGB originales de validación, ocho por clase en `fist`, `like` y `palm`. MediaPipe recibió el fotograma completo, el recorte centrado de lado igual al menor o ese mismo cuadrado reducido a 300 × 300 con `INTER_AREA`. Las coordenadas de MediaPipe se llevaron al fotograma original, del cual se extrajo la ROI del clasificador.

| Entrada | Mano objetivo localizada | Aciertos | Aciertos con confianza ≥ 0,95 | Mediana del procesamiento en memoria |
| --- | ---: | ---: | ---: | ---: |
| RGB completo | 22/24 | 22/24 | 22/24 | 37,28 ms |
| Cuadrado a resolución nativa | 20/24 | 20/24 | 20/24 | 36,05 ms |
| Cuadrado reducido a 300 × 300 | 23/24 | 23/24 | 23/24 | 36,90 ms |

Respecto al fotograma completo, el cuadrado reducido recuperó dos localizaciones y perdió una. Esta última fue la única foto cuya caja anotada quedó cortada por el cuadrado, con el 49,36 % del área dentro del encuadre. La muestra pequeña y la escasez de casos periféricos limitan la interpretación de los recuentos y las diferencias de tiempo. [Protocolo](piloto_encuadre/protocol.json) · [Resultados](piloto_encuadre/summary.json) · [Registros por imagen](piloto_encuadre/pairs.jsonl).

## Reproducción

```powershell
python -m tests_future.evaluate_detector_ablation --split val --images RUTA_VAL_ORIGINAL --annotations RAIZ_HAGRID --output RUTA_RESULTADOS_NUEVA
python -m tests_future.evaluate_detector_ablation --split val --images RUTA_VAL_ORIGINAL --annotations RAIZ_HAGRID --framing-check --output RUTA_PILOTO_ENCUADRE
python -m tests_future.evaluate_detector_ablation --split own --images RUTA_CAPTURAS --output RUTA_RESULTADOS_NUEVA
python -m tests_future.evaluate_detector_ablation --split own --images RUTA_CAPTURAS --brightness-check --output RUTA_RESULTADOS_NUEVA
python -m tests_future.summarize_detector_ablation --run RUTA_CORRIDA_FORMAL --manifest RUTA_MANIFIESTO
python -m tests_future.evaluate_detector_ablation --split test --images RUTA_TEST_ORIGINAL --annotations RAIZ_HAGRID --ids RUTA_LISTA_UUID --dark-gamma 2 --output RUTA_CORRIDA_GAMMA
python -m tests_future.compare_detector_gamma --original RUTA_CORRIDA_FORMAL --dark RUTA_CORRIDA_GAMMA --ids RUTA_LISTA_UUID
```

Cada comando requiere un destino nuevo. Para el subconjunto oscurecido, [la lista de 1 000 UUID](subconjunto_gamma2_ids.txt) fija 100 imágenes por clase y un sujeto distinto por imagen dentro de cada clase. A partir del manifiesto del test se ordenan los sujetos, se eligen 100 con `random.Random(f'42:gamma2:{clase}')`, se toma un UUID al azar de la lista ordenada de cada sujeto con el mismo generador y se ordenan los UUID dentro de cada clase. La lista se definió antes de evaluar el test. `--ids` carga esta lista y `--dark-gamma 2` aplica el mismo exponente a las dos ramas. El test original contiene una foto con dos manos etiquetadas `rock`. La primera es la referencia geométrica por la regla histórica del recorte y se registra el número de etiquetas coincidentes.
