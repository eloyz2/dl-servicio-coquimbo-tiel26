"""Pruebas unitarias de los endpoints /health y /predict y controles de seguridad."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import MAX_UPLOAD_BYTES, app

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "data" / "sample_images"


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (96, 96)) -> bytes:
    """Genera una imagen sintética válida en memoria para pruebas HTTP."""
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    """Cliente de pruebas con ciclo de vida completo (carga de modelo ONNX)."""
    with TestClient(app) as test_client:
        yield test_client


def test_root_endpoint(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["health"] == "/health"
    assert body["predict"] == "/predict"


def test_health_endpoint_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert "x-response-time-ms" in response.headers
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert "ONNX Runtime" in data["engine"]


def test_predict_valid_png_and_jpeg(client: TestClient) -> None:
    for fmt, mime in [("PNG", "image/png"), ("JPEG", "image/jpeg")]:
        img_bytes = _make_image_bytes(fmt=fmt, size=(128, 128))
        response = client.post(
            "/predict",
            files={"file": (f"prenda_test.{fmt.lower()}", img_bytes, mime)},
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert 0 <= data["predicted_class_id"] <= 9
        assert isinstance(data["predicted_label"], str) and len(data["predicted_label"]) > 0
        assert 0.0 <= data["confidence"] <= 1.0
        assert len(data["top_3"]) == 3
        assert data["inference_time_ms"] < 300.0
        assert data["sla_compliant"] is True


def test_predict_real_sample_image_if_available(client: TestClient) -> None:
    samples = sorted(SAMPLE_DIR.glob("*.png"))
    if not samples:
        pytest.skip("No hay imágenes de muestra en data/sample_images")
    sample_bytes = samples[0].read_bytes()
    response = client.post(
        "/predict",
        files={"file": (samples[0].name, sample_bytes, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["sla_compliant"] is True
    assert data["confidence"] > 0.3


def test_predict_rejects_invalid_mime_type(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("malicioso.txt", b"contenido de texto plano", "text/plain")},
    )
    assert response.status_code == 415


def test_predict_rejects_empty_file(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("vacio.png", b"", "image/png")},
    )
    assert response.status_code == 400


def test_predict_rejects_corrupted_bytes(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("corrupto.png", b"\x89PNG\r\n\x1a\ndatos_rotos_12345", "image/png")},
    )
    assert response.status_code == 400


def test_predict_rejects_oversized_file(client: TestClient) -> None:
    oversized_payload = b"0" * (MAX_UPLOAD_BYTES + 2048)
    response = client.post(
        "/predict",
        files={"file": ("gigante.png", oversized_payload, "image/png")},
    )
    assert response.status_code == 413


def test_predict_rejects_tiny_dimensions(client: TestClient) -> None:
    tiny_bytes = _make_image_bytes(fmt="PNG", size=(4, 4))
    response = client.post(
        "/predict",
        files={"file": ("diminuta.png", tiny_bytes, "image/png")},
    )
    assert response.status_code == 400
