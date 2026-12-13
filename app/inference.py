"""Motor de inferencia optimizado con ONNX Runtime para clasificación de imágenes."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

DEFAULT_CLASSES: list[str] = [
    "Camiseta / Top",
    "Pantalón",
    "Suéter / Polerón",
    "Vestido",
    "Abrigo / Chaqueta",
    "Sandalia",
    "Camisa",
    "Zapatilla",
    "Bolso / Cartera",
    "Botín",
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Calcula probabilidades Softmax de forma numéricamente estable."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)


class ONNXImageClassifier:
    """Encapsula la sesión de ONNX Runtime y el preprocesamiento determinista."""

    def __init__(self, model_path: str | Path, metadata_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"No se encontró el artefacto del modelo en: {self.model_path}")

        self.metadata: dict[str, Any] = {}
        if metadata_path and Path(metadata_path).exists():
            with open(metadata_path, encoding="utf-8") as f:
                self.metadata = json.load(f)

        self.classes: list[str] = self.metadata.get("classes_es", DEFAULT_CLASSES)
        self.input_size: int = int(self.metadata.get("input_size", 96))
        self.model_name: str = self.metadata.get("model_name", "MobileNetV2-FashionMNIST-INT8")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        intra_threads = int(os.getenv("OMP_NUM_THREADS", "2"))
        sess_options.intra_op_num_threads = intra_threads
        sess_options.inter_op_num_threads = 1

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name: str = self.session.get_inputs()[0].name
        self.output_name: str = self.session.get_outputs()[0].name

        # Calentamiento inicial (warm-up) para evitar penalización en la primera petición real
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self.session.run([self.output_name], {self.input_name: dummy})

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Convierte una imagen PIL a tensor NCHW float32 normalizado (ImageNet)."""
        img_rgb = image.convert("RGB").resize((self.input_size, self.input_size), Image.Resampling.BILINEAR)
        arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        normalized = (chw - IMAGENET_MEAN) / IMAGENET_STD
        return np.expand_dims(normalized, axis=0).astype(np.float32)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Ejecuta preprocesamiento + inferencia ONNX y retorna probabilidades Top-3."""
        t0 = time.perf_counter()
        input_tensor = self.preprocess(image)
        logits = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
        probs = softmax(logits)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        top_indices = np.argsort(probs)[::-1][:3]
        best_idx = int(top_indices[0])

        top_3 = [
            {
                "class_id": int(idx),
                "label": self.classes[int(idx)],
                "confidence": round(float(probs[int(idx)]), 4),
            }
            for idx in top_indices
        ]

        return {
            "predicted_class_id": best_idx,
            "predicted_label": self.classes[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "top_3": top_3,
            "inference_time_ms": round(elapsed_ms, 3),
        }
