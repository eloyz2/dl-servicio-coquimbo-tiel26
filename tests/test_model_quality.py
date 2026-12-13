"""Compuerta de calidad automática del modelo para Integración Continua (AE3).

Falla el pipeline si la exactitud, el F1-macro o la latencia p95 en el set de
validación incumplen los umbrales definidos en el Plan de Acción.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

from app.inference import ONNXImageClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "model_int8.onnx"
DEFAULT_METADATA_PATH = BASE_DIR / "model" / "metadata.json"
VAL_SUBSET_PATH = BASE_DIR / "data" / "val_subset.npz"


def test_model_quality_and_sla_gate() -> None:
    """Verifica que el modelo cumpla Exactitud >= umbral, F1 >= umbral y p95 < 300 ms."""
    model_path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    metadata_path = Path(os.getenv("METADATA_PATH", str(DEFAULT_METADATA_PATH)))

    assert model_path.exists(), f"Artefacto del modelo no encontrado: {model_path}"
    assert VAL_SUBSET_PATH.exists(), f"Set de validación no encontrado: {VAL_SUBSET_PATH}"

    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    # Permite sobreescribir el umbral por variable de entorno (útil para evidenciar fallas en CI)
    default_min_acc = float(metadata.get("quality_gate", {}).get("min_accuracy", 0.85))
    default_min_f1 = float(metadata.get("quality_gate", {}).get("min_f1_macro", 0.85))
    default_max_p95 = float(metadata.get("quality_gate", {}).get("max_latency_p95_ms", 300.0))

    min_accuracy = float(os.getenv("MODEL_MIN_ACCURACY", str(default_min_acc)))
    min_f1_macro = float(os.getenv("MODEL_MIN_F1", str(default_min_f1)))
    max_p95_ms = float(os.getenv("MODEL_MAX_P95_MS", str(default_max_p95)))

    classifier = ONNXImageClassifier(model_path=model_path, metadata_path=metadata_path)

    archive = np.load(VAL_SUBSET_PATH)
    images_uint8 = archive["images"]  # Forma (N, 28, 28) uint8
    y_true = archive["labels"].astype(int)

    y_pred = []
    latencies_ms = []

    for img_arr in images_uint8:
        pil_img = Image.fromarray(img_arr, mode="L")
        out = classifier.predict(pil_img)
        y_pred.append(out["predicted_class_id"])
        latencies_ms.append(out["inference_time_ms"])

    acc = float(accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, average="macro"))
    p95_ms = float(np.percentile(latencies_ms, 95))

    print(
        f"\n[QUALITY GATE] muestras={len(y_true)} | accuracy={acc:.4f} (min={min_accuracy:.4f}) | "
        f"f1_macro={f1_mac:.4f} (min={min_f1_macro:.4f}) | p95_ms={p95_ms:.2f} (max={max_p95_ms:.1f})"
    )

    assert acc >= min_accuracy, (
        f"FALLO DE CALIDAD DEL MODELO: Exactitud obtenida ({acc:.4f}) es inferior "
        f"al umbral mínimo exigido ({min_accuracy:.4f}). Despliegue bloqueado."
    )
    assert f1_mac >= min_f1_macro, (
        f"FALLO DE CALIDAD DEL MODELO: F1-Macro obtenido ({f1_mac:.4f}) es inferior "
        f"al umbral mínimo exigido ({min_f1_macro:.4f}). Despliegue bloqueado."
    )
    assert p95_ms < max_p95_ms, (
        f"INCUMPLIMIENTO DE SLA: Latencia p95 ({p95_ms:.2f} ms) supera el máximo "
        f"permitido por el cliente ({max_p95_ms:.1f} ms)."
    )
