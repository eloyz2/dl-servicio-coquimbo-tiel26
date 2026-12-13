#!/usr/bin/env bash
# ==============================================================================
# Script de despliegue rápido (< 5 minutos) desde cero para AWS Academy Learner Lab
# Instancia objetivo: EC2 Ubuntu 22.04 / 24.04 LTS (t2.medium o t3.small, <= 4 GB RAM)
# Uso: bash scripts/deploy_ec2.sh
# ==============================================================================
set -euo pipefail

APP_NAME="dl-servicio-coquimbo"
IMAGE_TAG="dl-servicio-coquimbo:latest"
HOST_PORT="${PORT:-8000}"

echo "[1/5] Verificando instalación de Docker..."
if ! command -v docker &> /dev/null; then
    echo "Instalando Docker Engine..."
    sudo apt-get update -y
    sudo apt-get install -y ca-certificates curl gnupg docker.io
    sudo systemctl enable --now docker
    sudo usermod -aG docker "$USER" || true
fi

echo "[2/5] Deteniendo contenedor previo si existe..."
sudo docker rm -f "$APP_NAME" 2>/dev/null || true

echo "[3/5] Construyendo imagen optimizada CPU ($IMAGE_TAG)..."
sudo docker build -t "$IMAGE_TAG" .

echo "[4/5] Iniciando contenedor con límite de recursos (CPU y <= 2 GB RAM)..."
mkdir -p logs
sudo docker run -d \
    --name "$APP_NAME" \
    --restart unless-stopped \
    --memory="2g" \
    --cpus="2.0" \
    -p "${HOST_PORT}:8000" \
    "$IMAGE_TAG"

echo "[5/5] Verificando endpoint /health..."
for i in {1..15}; do
    if curl -fsS "http://localhost:${HOST_PORT}/health"; then
        echo ""
        echo "=============================================================="
        echo " Servicio desplegado con éxito en el puerto ${HOST_PORT}"
        echo " Swagger UI disponible en: http://<IP_PUBLICA_EC2>:${HOST_PORT}/docs"
        echo "=============================================================="
        exit 0
    fi
    sleep 1
done

echo "ERROR: El servicio no respondió a tiempo. Revisando logs:"
sudo docker logs "$APP_NAME"
exit 1
