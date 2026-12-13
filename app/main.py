"""Servicio REST de Inferencia Deep Learning (FastAPI) - Comercial NorteVerde SpA."""

from __future__ import annotations

import io
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from PIL import Image, UnidentifiedImageError

from app import __version__
from app.inference import ONNXImageClassifier
from app.schemas import HealthResponse, PredictionResponse

# Protección contra ataques de descompresión de imágenes (Decompression Bomb)
Image.MAX_IMAGE_PIXELS = 16_777_216  # Máx 4096 x 4096 px

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "model_int8.onnx"
DEFAULT_METADATA_PATH = BASE_DIR / "model" / "metadata.json"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))  # 5 MB por defecto
SLA_THRESHOLD_MS = float(os.getenv("SLA_THRESHOLD_MS", "300.0"))

ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/bmp",
}

# Configuración de logging estructurado (consola + archivo persistente)
logger = logging.getLogger("dl_servicio_coquimbo")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%dT%H:%M:%S")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(LOG_DIR / "requests.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Carga el modelo optimizado una sola vez al iniciar el proceso."""
    model_path = os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))
    metadata_path = os.getenv("METADATA_PATH", str(DEFAULT_METADATA_PATH))
    t_start = time.perf_counter()
    try:
        application.state.classifier = ONNXImageClassifier(model_path=model_path, metadata_path=metadata_path)
        startup_ms = (time.perf_counter() - t_start) * 1000.0
        logger.info(
            "STARTUP | model_loaded=True | path=%s | startup_ms=%.2f",
            model_path,
            startup_ms,
        )
    except Exception as exc:  # pragma: no cover - registrado para diagnóstico
        application.state.classifier = None
        logger.error("STARTUP_ERROR | model_loaded=False | detail=%s", exc)
    yield


app = FastAPI(
    title="API de Clasificación Visual - Comercial NorteVerde SpA (Coquimbo)",
    description=(
        "Servicio de inferencia Deep Learning basado en MobileNetV2 cuantizado a INT8 "
        "sobre ONNX Runtime para clasificación rápida de prendas en hardware CPU modesto (< 300 ms)."
    ),
    version=__version__,
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests_middleware(request: Request, call_next):
    """Registra cada petición HTTP junto con su tiempo total de respuesta en ms."""
    t0 = time.perf_counter()
    response = await call_next(request)
    total_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Response-Time-Ms"] = f"{total_ms:.2f}"
    client_host = request.client.host if request.client else "local"
    logger.info(
        "HTTP_REQUEST | method=%s | path=%s | status=%d | client=%s | response_time_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        client_host,
        total_ms,
    )
    return response


@app.get("/", tags=["General"])
async def root() -> dict[str, str]:
    """Ruta informativa raíz."""
    return {
        "service": "Servicio de Inferencia DL - Comercial NorteVerde SpA",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoreo"])
async def health_check(request: Request) -> HealthResponse:
    """Verifica disponibilidad del servicio y carga efectiva del modelo ONNX."""
    classifier: ONNXImageClassifier | None = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo de inferencia no se encuentra cargado.",
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=classifier.model_name,
        engine="ONNX Runtime (CPUExecutionProvider)",
        version=__version__,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Inferencia"])
async def predict_image(
    request: Request,
    file: UploadFile = File(..., description="Imagen del producto (PNG, JPEG, WEBP o BMP, máx. 5 MB)"),
) -> PredictionResponse:
    """Valida una imagen recibida y retorna la categoría predicha junto al tiempo de inferencia."""
    classifier: ONNXImageClassifier | None = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo de inferencia no está disponible.",
        )

    # 1. Validar tipo MIME declarado
    content_type = (file.content_type or "").lower().strip()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Tipo de archivo no permitido ('{content_type}'). "
                f"Formatos aceptados: {sorted(ALLOWED_CONTENT_TYPES)}"
            ),
        )

    # 2. Leer contenido limitando estrictamente el tamaño máximo recibido (MAX_UPLOAD_BYTES + 1)
    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="El archivo enviado está vacío.",
        )
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"El archivo excede el límite máximo permitido de {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    # 3. Verificar integridad real de los bytes como imagen válida
    try:
        probe = Image.open(io.BytesIO(raw_bytes))
        probe.verify()
        image = Image.open(io.BytesIO(raw_bytes))
        width, height = image.size
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Archivo de imagen inválido o corrupto: {exc}",
        ) from exc

    if width < 8 or height < 8:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Dimensiones de imagen demasiado pequeñas ({width}x{height}). Mínimo 8x8 px.",
        )

    # 4. Ejecutar inferencia
    request_id = str(uuid.uuid4())
    result = classifier.predict(image)
    sla_ok = result["inference_time_ms"] < SLA_THRESHOLD_MS

    logger.info(
        "PREDICT | request_id=%s | file=%s | bytes=%d | label=%s | conf=%.4f | inference_ms=%.3f | sla_ok=%s",
        request_id,
        file.filename or "unnamed",
        len(raw_bytes),
        result["predicted_label"],
        result["confidence"],
        result["inference_time_ms"],
        sla_ok,
    )

    return PredictionResponse(
        request_id=request_id,
        predicted_class_id=result["predicted_class_id"],
        predicted_label=result["predicted_label"],
        confidence=result["confidence"],
        top_3=result["top_3"],
        inference_time_ms=result["inference_time_ms"],
        sla_compliant=sla_ok,
        metadata={
            "filename": file.filename or "unnamed",
            "original_dimensions": f"{width}x{height}",
            "size_bytes": str(len(raw_bytes)),
            "model_artifact": classifier.model_path.name,
        },
    )
