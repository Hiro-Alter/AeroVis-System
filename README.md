# AeroVis System

Aplicación de escritorio para Windows orientada al control de un dron virtual en AirSim mediante reconocimiento de gestos estáticos de la mano.

![Demostración de la interfaz de AeroVis System y del reconocimiento de gestos](docs/figures/Demo.gif)

La demostración muestra el reconocimiento en la interfaz con AirSim desconectado.

El flujo principal es:

```text
Cámara RGB -> MediaPipe -> ROI -> mejoramiento -> PyTorch -> gesto -> comando -> AirSim
```

## Estado Actual

- Interfaz gráfica en PySide6.
- Interfaz por pestañas: Operación, Configuración, AirSim, Logs y Pruebas.
- Predicciones visibles en tarjetas de alto contraste y sobre la imagen de cámara.
- Captura de cámara con OpenCV.
- Detección de la mano y sus puntos de referencia con MediaPipe.
- Extracción de ROI de la mano.
- Mejoramiento de imagen migrado desde los scripts previos.
- Inferencia con modelos TorchScript de PyTorch.
- ResNet18 como modelo por defecto.
- MobileNetV3-Small como modelo alternativo.
- DirectML como dispositivo preferido y CPU como respaldo.
- Estabilidad configurable de predicción.
- Mapeo gesto-comando desde `config/gesture_commands.json`.
- Cliente AirSim encapsulado con envío de comandos en segundo plano.
- Logs CSV por sesión.

## Estructura Principal

```text
src/
  main.py
  ui/
  runtime/
  vision/
  inference/
  commands/
  airsim_client/
  utils/
config/
models/
docs/
tests/
tests_future/
```

## Modelos

La fuente canónica de modelos es [`models/manifest.json`](models/manifest.json). Las comparaciones experimentales de preparación RGB se describen en el [índice de evidencia](docs/evidencia_experimental.md).

Modelos disponibles:

- `resnet18`
- `mobilenetv3_small`

Cada modelo conserva:

- `model_torchscript.pt`
- `model_state_dict.pth`
- `model.onnx`
- `metadata.json`
- `labels.txt`

## Instalación

Usar Python 3.10 en Windows.

```powershell
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

AirSim se instala aparte cuando el simulador ya esté listo. El paquete requiere desactivar build isolation en algunas instalaciones:

```powershell
pip install -r requirements-airsim-prereqs.txt
pip install --no-build-isolation -r requirements-airsim.txt
```

`requirements-airsim-prereqs.txt` fija `msgpack==0.6.2` porque `msgpack-rpc-python`, usado por AirSim, no es compatible con `msgpack` 1.x.

La configuración de AirSim usa `127.0.0.1:41451` por defecto. La aplicación envía los comandos en segundo plano. `commands.repeat_same_command_s` limita con qué frecuencia se solicita el mismo comando y `airsim.motion_refresh_s` fija el intervalo mínimo para que el controlador admita renovar un movimiento activo. Los desplazamientos usan marco del cuerpo del dron (`use_body_frame=true`), por lo que `avanzar` respeta el frente actual después de girar.

Velocidades configurables principales:

- `airsim.forward_speed_mps`: velocidad para avanzar y retroceder.
- `airsim.lateral_speed_mps`: velocidad para moverse a izquierda y derecha.
- `airsim.vertical_speed_mps`: velocidad para subir y bajar.
- `airsim.yaw_rate_deg_s`: velocidad de giro, 45 °/s por defecto.

## Ejecución

```powershell
python -m src.main
```

También se puede usar:

```powershell
start_gesture_system.bat
```

## Pruebas Locales

Estas pruebas no requieren AirSim ni Unity:

```powershell
python tests\smoke_test_core.py
python tests\smoke_test_pipeline.py
```

Diagnóstico general del entorno:

```powershell
python -m src.diagnostics
```

Las pruebas funcionales con AirSim requieren tener Unity ejecutando el proyecto `DroneDemo`.

Los registros y el protocolo de la Prueba 2 están en [la ejecución conservada](logs/prueba_2_capturas_repeticion_01/) y [la guía de evaluación](tests_future/README.md). El [índice de evidencia experimental](docs/evidencia_experimental.md) localiza los resultados de las demás pruebas y explica qué material acompaña el trabajo de grado.

## Gestos Y Comandos

El mapeo vigente está en `config/gesture_commands.json`:

- `fist`: despegar
- `palm`: aterrizar
- `stop`: detener
- `like`: avanzar
- `dislike`: retroceder
- `peace`: mover izquierda
- `peace_inverted`: mover derecha
- `two_up`: subir
- `two_up_inverted`: bajar
- `rock`: girar

## Documentación

- [Esquema de control](ESQUEMA_CONTROL_DRON.md), con la máquina de estados y los criterios de admisión de órdenes.
- [Matriz de trazabilidad](docs/matriz_trazabilidad.md), con los requerimientos, métodos, evidencias y resultados de verificación.
- [Evidencia experimental](docs/evidencia_experimental.md), con los resultados de apoyo para las pruebas documentadas.
