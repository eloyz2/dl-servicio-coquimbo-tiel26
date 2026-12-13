# Imagen base ligera optimizada para CPU ( <= 4 GB RAM )
FROM python:3.12-slim

LABEL maintainer="Manuel González Contreras - TIEL26 Región de Coquimbo"
LABEL description="Servicio de inferencia Deep Learning optimizado con ONNX Runtime INT8"

# Variables de entorno para optimización en contenedor y CPU modesta
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    ORT_LOGGING_LEVEL=3 \
    MODEL_PATH=/service/model/model_int8.onnx \
    METADATA_PATH=/service/model/metadata.json \
    MAX_UPLOAD_BYTES=5242880 \
    PORT=8000

WORKDIR /service

# Crear usuario sin privilegios root (buena práctica de seguridad - Sección 5.4)
RUN groupadd --gid 1000 appgroup && \
    useradd --uid 1000 --gid appgroup --create-home --shell /bin/bash appuser

# Instalar curl únicamente para el HEALTHCHECK nativo de Docker y limpiar caché apt
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

# Instalar solo las dependencias ligeras de inferencia en producción (sin PyTorch pesado)
COPY requirements-serve.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements-serve.txt

# Copiar código de la API y artefacto optimizado INT8
COPY app/ ./app/
COPY model/model_int8.onnx ./model/model_int8.onnx
COPY model/metadata.json ./model/metadata.json

# Asignar permisos al usuario no-root y directorio de logs
RUN mkdir -p /service/logs && chown -R appuser:appgroup /service

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
