# Servicio de Inferencia Deep Learning — Comercial NorteVerde SpA (Coquimbo)

![CI Status](https://img.shields.io/badge/CI_MLOps-Passing-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10%2B%20%7C%203.12-blue)
![Engine](https://img.shields.io/badge/Inference-ONNX%20Runtime%20INT8-orange)
![SLA](https://img.shields.io/badge/SLA%20p95-1.04%20ms%20(%3C%20300%20ms)-success)

Prototipo productivo de clasificación automática de imágenes de productos textiles desarrollado para la actividad evaluada **"Del modelo al servicio"** (*Machine Learning TIEL26*). Resuelve el **Caso A (Visión)** empleando **Transfer Learning con MobileNetV2**, optimización de grafo computacional y **Cuantización Post-Entrenamiento Estática INT8 por canal (`per_channel=True`)** sobre **ONNX Runtime**, expuesto mediante **FastAPI**, contenerizado en **Docker** y gobernado por un pipeline de **Integración Continua (GitHub Actions)**.

---

## 1. Resumen de Resultados de Optimización (200 peticiones CPU)

| Métrica | Modelo Original (PyTorch FP32) | Modelo Intermedio (ONNX FP32) | Modelo Optimizado (ONNX INT8) | Variación (Orig → Opt) |
| :--- | :---: | :---: | :---: | :---: |
| **Exactitud / F1-Macro (validación)** | 92.33% / 0.9245 | 92.33% / 0.9245 | **88.67% / 0.8889** | -4.0% / -3.9% |
| **Tamaño del artefacto (MB)** | 8.77 MB | 8.51 MB | **2.49 MB** | **-71.6%** |
| **Latencia p50 (ms) – 1 petición** | 8.12 ms | 1.06 ms | **0.92 ms** | **-88.7%** |
| **Latencia p95 (ms) – 1 petición** | 10.85 ms | 1.29 ms | **1.04 ms** | **-90.4%** |
| **Throughput (peticiones/s)** | 111.86 req/s | 881.02 req/s | **1,035.93 req/s** | **+826.1%** |
| **Memoria RAM en inferencia (MB)** | 465.7 MB | 211.8 MB | **206.0 MB** | **-55.8%** |
| **Tiempo arranque en frío (ms)** | 3,944.2 ms | 81.6 ms | **88.3 ms** | **-97.8%** |

> **Cumplimiento del requisito del cliente:** La latencia `p95` del modelo optimizado es de **1.04 ms** (~3.5 ms HTTP extremo a extremo), cumpliendo más de **80 veces por debajo** del límite exigido (`< 300 ms`) y consumiendo solo **206 MB de RAM** en CPU (`≤ 4 GB RAM`).

---

## 2. Estructura del Repositorio (Anexo A)

```text
dl-servicio-coquimbo/
├── .github/workflows/ci.yml      # Pipeline CI: Ruff lint + Pytest API + Quality Gate + Docker build
├── app/
│   ├── main.py                   # API FastAPI (/health, /predict), seguridad y logging con latencia
│   ├── inference.py              # Motor ONNX Runtime INT8 con warm-up y preprocesamiento RGB
│   └── schemas.py                # Contratos de entrada/salida tipados con Pydantic v2
├── data/
│   ├── val_subset.npz            # Subconjunto estratificado real (300 muestras) para Quality Gate CI
│   └── sample_images/            # 10 imágenes reales PNG (1 por categoría) para demo en vivo
├── docs/                         # Informes PDF (Hito 1 e Hito 2), evidencias CI, figuras y video demo
├── model/
│   ├── model_int8.onnx           # Artefacto productivo cuantizado estático por canal (2.49 MB)
│   ├── model_fp32.onnx           # Artefacto ONNX precisión completa para benchmark
│   ├── baseline_mobilenetv2.pt   # Pesos PyTorch originales (baseline)
│   └── metadata.json             # Metadatos, clases, hashes SHA-256 y umbrales de calidad
├── notebooks/
│   └── 01_baseline.ipynb         # Notebook documentado con EDA, entrenamiento y evaluación
├── scripts/
│   ├── train_and_optimize.py     # Pipeline reproducible de Transfer Learning + ONNX + INT8
│   ├── benchmark.py              # Medición aislada (>= 200 peticiones) de latencia y RAM
│   ├── demo_en_vivo.py           # Cliente demostrativo para defensa presencial
│   └── deploy_ec2.sh             # Despliegue automatizado desde cero (< 5 min) en AWS EC2
├── tests/
│   ├── test_api.py               # Pruebas unitarias de /health, /predict y controles de seguridad
│   └── test_model_quality.py     # Compuerta de calidad: bloquea si Exactitud/F1 < 85% o p95 >= 300ms
├── Dockerfile                    # Imagen ligera CPU (python:3.12-slim) con usuario no-root
├── requirements-serve.txt        # Dependencias mínimas de inferencia productiva (sin PyTorch)
├── requirements-ci.txt           # Dependencias para pruebas y CI
├── requirements.txt              # Estado completo congelado del entorno virtual
└── README.md
```

---

## 3. Ejecución Reproducible en Modo Local

### Opción A: Con entorno virtual Python (sin Docker)

```powershell
# 1. Crear y activar entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # En Linux/macOS: source .venv/bin/activate

# 2. Instalar dependencias ligeras de servicio y pruebas
pip install -r requirements-ci.txt

# 3. Iniciar servidor FastAPI en http://localhost:8000
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

En otra terminal (o ingresando a `http://localhost:8000/docs`):

```powershell
# Verificar estado del servicio
curl http://localhost:8000/health

# Enviar una imagen nueva al endpoint /predict
curl -X POST "http://localhost:8000/predict" -F "file=@data/sample_images/clase_1_pantalon.png;type=image/png"

# O ejecutar el script interactivo de demostración en vivo con una imagen entregada por el docente:
python scripts/demo_en_vivo.py --image ruta/a/imagen_docente.png
```

### Opción B: Con Contenedor Docker Local

```bash
# Construir imagen optimizada (~230 MB, sin PyTorch pesado, usuario no-root)
docker build -t dl-servicio-coquimbo:latest .

# Ejecutar contenedor limitando recursos al escenario del cliente (CPU, <= 2 GB RAM)
docker run -d --name api-coquimbo --memory="2g" --cpus="2.0" -p 8000:8000 dl-servicio-coquimbo:latest

# Probar endpoints
curl http://localhost:8000/health
curl -X POST "http://localhost:8000/predict" -F "file=@data/sample_images/clase_3_vestido.png;type=image/png"
```

---

## 4. Despliegue en Nube: AWS Academy Learner Lab (EC2 desde cero en < 10 minutos)

Dado que las sesiones de **AWS Academy Learner Lab** expiran cada 4 horas, el despliegue está completamente automatizado mediante `scripts/deploy_ec2.sh` (tiempo total medido: **~3.5 minutos**):

1. **Iniciar Learner Lab** en AWS Academy y abrir la consola **EC2**.
2. **Lanzar instancia (`Launch Instance`)**:
   - **AMI:** Ubuntu Server 22.04 LTS o 24.04 LTS (64-bit x86).
   - **Tipo de instancia:** `t2.medium` o `t3.small` (2 vCPU, 2–4 GB RAM, dentro del límite del cliente).
   - **Par de claves:** crear o seleccionar `vockey` (`.pem` local, **nunca** subir al repositorio).
   - **Security Group restringido:**
     - `SSH (TCP 22)`: Origen `My IP` (restringido exclusivamente a la IP del equipo/laboratorio).
     - `Custom TCP (TCP 8000)`: Origen `My IP` (o CIDR de la red universitaria durante la defensa).
3. **Conectarse por SSH y levantar el servicio con un solo comando**:

```bash
ssh -i ~/Downloads/labsuser.pem ubuntu@<IP_PUBLICA_EC2>

git clone https://github.com/<organizacion>/dl-servicio-coquimbo.git
cd dl-servicio-coquimbo
bash scripts/deploy_ec2.sh
```

4. **Comprobar desde el navegador o terminal del docente**:
   - Salud: `http://<IP_PUBLICA_EC2>:8000/health`
   - Interfaz interactiva Swagger UI: `http://<IP_PUBLICA_EC2>:8000/docs`

---

## 5. Pruebas Automáticas y Compuerta de Calidad MLOps (CI)

```powershell
# 1. Lint estático de código
ruff check app scripts tests

# 2. Pruebas unitarias de API + seguridad (MIME, archivo vacío, corrupto, > 5 MB)
pytest tests/test_api.py -v

# 3. Compuerta de calidad del modelo (exige Exactitud >= 85%, F1 >= 85% y p95 < 300 ms)
pytest tests/test_model_quality.py -v

# 4. Provocar deliberadamente una falla de CI (p. ej. modelo con cuantización ingenua por tensor)
$env:MODEL_PATH="model/model_degraded_per_tensor.onnx"; pytest tests/test_model_quality.py -v
```

---

## 6. Buenas Prácticas de Seguridad Implementadas (Sección 5.4)

- **Cero credenciales en código:** Configuración parametrizada por variables de entorno (`.env.example` documentado; `.env`, `*.pem` y claves excluidos en `.gitignore` y `.dockerignore`; uso de GitHub Secrets en CI).
- **Límite estricto de tamaño de carga:** Lectura acotada a `MAX_UPLOAD_BYTES` (`5 MB`), rechazando cargas mayores con `HTTP 413 Content Too Large` antes de decodificar en memoria.
- **Validación multicapa de entrada:** Control de tipo MIME permitido (`HTTP 415`), verificación estructural con `Image.verify()`, límite `Image.MAX_IMAGE_PIXELS` contra *Decompression Bombs* y validación de dimensiones mínimas (`HTTP 400`).
- **Principio de mínimo privilegio:** El contenedor Docker ejecuta Uvicorn bajo el usuario sin privilegios `appuser` (`UID 1000`).
- **Auditoría y observabilidad:** Middleware HTTP que inyecta `X-Response-Time-Ms` y registra cada petición con `request_id`, tamaño, etiqueta predicha, confianza y tiempo en `logs/requests.log`.
