"""Entrenamiento Transfer Learning (MobileNetV2), exportación ONNX y cuantización INT8.

Ejecuta el flujo completo reproducible:
1. Descarga e inspección de calidad de datos sobre Fashion-MNIST.
2. División estratificada estricta Train / Validación / Test antes de cualquier ajuste.
3. Adaptación (Transfer Learning) de MobileNetV2 preentrenada en ImageNet.
4. Exportación a grafo ONNX FP32 autocontenido.
5. Cuantización Post-Entrenamiento Estática INT8 (calibrada solo con datos de Train).
6. Generación de set de validación ligero para CI, muestras PNG y gráficos analíticos.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import seaborn as sns
import torch
import torch.nn as nn
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_dynamic,
    quantize_static,
)
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models

SEED = 42
INPUT_SIZE = 96
BATCH_SIZE = 64

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
SAMPLE_IMG_DIR = BASE_DIR / "data" / "sample_images"
VAL_NPZ_PATH = BASE_DIR / "data" / "val_subset.npz"
MODEL_DIR = BASE_DIR / "model"
FIGURES_DIR = BASE_DIR / "docs" / "figures"

CLASSES_ES: list[str] = [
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

CLASSES_SHORT: list[str] = [
    "Camiseta",
    "Pantalón",
    "Suéter",
    "Vestido",
    "Abrigo",
    "Sandalia",
    "Camisa",
    "Zapatilla",
    "Bolso",
    "Botín",
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def preprocess_uint8_gray(
    img_2d: np.ndarray, augment: bool = False, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Convierte arreglo 28x28 uint8 en tensor (3, INPUT_SIZE, INPUT_SIZE) float32 normalizado."""
    pil_img = Image.fromarray(img_2d, mode="L")
    if augment and rng is not None and rng.random() < 0.5:
        pil_img = pil_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    pil_rgb = pil_img.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_rgb, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)


class GarmentDataset(Dataset):
    """Dataset PyTorch sobre arreglos en memoria previamente divididos sin fuga de datos."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.images = images
        self.labels = labels.astype(np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(SEED)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = preprocess_uint8_gray(self.images[idx], augment=self.augment, rng=self.rng)
        return torch.from_numpy(x), torch.tensor(self.labels[idx], dtype=torch.long)


class TrainCalibrationReader(CalibrationDataReader):
    """Lector de calibración INT8 alimentado exclusivamente con muestras de entrenamiento."""

    def __init__(self, train_images: np.ndarray, input_name: str = "input") -> None:
        self.samples = [
            {input_name: np.expand_dims(preprocess_uint8_gray(img, augment=False), axis=0)} for img in train_images
        ]
        self._iter = iter(self.samples)

    def get_next(self):
        return next(self._iter, None)


def build_mobilenet_v2(num_classes: int = 10) -> nn.Module:
    """Adapta MobileNetV2 preentrenada en ImageNet para 10 categorías de vestuario."""
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
    model = models.mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


@torch.no_grad()
def evaluate_pytorch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []
    for x_batch, y_batch in loader:
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        total_loss += float(loss.item()) * len(y_batch)
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_targets.extend(y_batch.cpu().numpy().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    avg_loss = total_loss / len(y_true)
    acc = float(accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, average="macro"))
    return avg_loss, acc, f1_mac, y_true, y_pred


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def save_eda_and_training_figures(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    history: dict[str, list[float]],
    y_true_int8: np.ndarray,
    y_pred_int8: np.ndarray,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Figura 1: Distribución de clases y muestras reales
    fig = plt.figure(figsize=(13, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    ax1 = fig.add_subplot(gs[0])
    unique, counts = np.unique(train_labels, return_counts=True)
    palette = sns.color_palette("viridis", len(unique))
    bars = ax1.bar([CLASSES_SHORT[i] for i in unique], counts, color=palette, edgecolor="#222")
    ax1.set_title("Distribución Estratificada del Conjunto de Entrenamiento", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Número de imágenes")
    ax1.tick_params(axis="x", rotation=35)
    for b in bars:
        ax1.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 20, f"{int(b.get_height())}", ha="center", fontsize=8
        )

    sub_gs = gs[1].subgridspec(2, 5, wspace=0.15, hspace=0.35)
    for cls_idx in range(10):
        ax_img = fig.add_subplot(sub_gs[cls_idx // 5, cls_idx % 5])
        sample_idx = int(np.where(train_labels == cls_idx)[0][0])
        ax_img.imshow(train_images[sample_idx], cmap="gray")
        ax_img.set_title(CLASSES_SHORT[cls_idx], fontsize=8.5, fontweight="bold")
        ax_img.axis("off")

    fig.suptitle(
        "Exploración del Dataset de Productos (Comercial NorteVerde SpA)", fontsize=13, fontweight="bold", y=1.01
    )
    fig.savefig(FIGURES_DIR / "01_class_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figura 2: Curvas de entrenamiento y validación
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax_l, ax_a) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_l.plot(epochs, history["train_loss"], marker="o", linewidth=2, color="#1f77b4", label="Train Loss")
    ax_l.plot(epochs, history["val_loss"], marker="s", linewidth=2, color="#ff7f0e", label="Validación Loss")
    ax_l.set_title("Evolución de Pérdida (Cross-Entropy)", fontweight="bold")
    ax_l.set_xlabel("Época")
    ax_l.set_ylabel("Loss")
    ax_l.set_xticks(epochs)
    ax_l.legend()

    ax_a.plot(
        epochs,
        [v * 100 for v in history["train_acc"]],
        marker="o",
        linewidth=2,
        color="#2ca02c",
        label="Train Exactitud (%)",
    )
    ax_a.plot(
        epochs,
        [v * 100 for v in history["val_acc"]],
        marker="s",
        linewidth=2,
        color="#d62728",
        label="Validación Exactitud (%)",
    )
    ax_a.plot(
        epochs,
        [v * 100 for v in history["val_f1"]],
        marker="^",
        linestyle="--",
        linewidth=2,
        color="#9467bd",
        label="Validación F1-Macro (%)",
    )
    ax_a.axhline(85.0, color="#555", linestyle=":", label="Umbral mínimo CI (85%)")
    ax_a.set_title("Exactitud y F1-Macro por Época (MobileNetV2)", fontweight="bold")
    ax_a.set_xlabel("Época")
    ax_a.set_ylabel("Porcentaje (%)")
    ax_a.set_xticks(epochs)
    ax_a.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figura 3: Matriz de confusión del modelo cuantizado INT8
    cm = confusion_matrix(y_true_int8, y_pred_int8)
    fig, ax = plt.subplots(figsize=(8.8, 7.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES_SHORT,
        yticklabels=CLASSES_SHORT,
        ax=ax,
    )
    ax.set_title("Matriz de Confusión en Test - Modelo Optimizado ONNX INT8", fontsize=12, fontweight="bold")
    ax.set_xlabel("Categoría Predicha")
    ax.set_ylabel("Categoría Real")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    set_seed(SEED)
    torch.set_num_threads(max(1, min(4, (torch.get_num_threads() or 2))))
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_IMG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Descargando y verificando integridad de Fashion-MNIST...")
    ds_train_full = datasets.FashionMNIST(root=str(RAW_DATA_DIR), train=True, download=True)
    ds_test_full = datasets.FashionMNIST(root=str(RAW_DATA_DIR), train=False, download=True)

    x_full = ds_train_full.data.numpy()
    y_full = ds_train_full.targets.numpy()
    x_test_raw = ds_test_full.data.numpy()
    y_test_raw = ds_test_full.targets.numpy()

    # Verificación explícita de valores nulos / corruptos (ML Best Practices)
    nan_count = int(np.isnan(x_full).sum() + np.isnan(x_test_raw).sum())
    print(f"      Registros totales train={len(x_full)}, test={len(x_test_raw)}, NaNs={nan_count}")
    assert nan_count == 0, "Se detectaron valores NaN inesperados."

    # División estratificada estricta ANTES de cualquier preprocesamiento
    x_train, x_val, y_train, y_val = train_test_split(
        x_full,
        y_full,
        train_size=12000,
        test_size=2000,
        stratify=y_full,
        random_state=SEED,
    )
    x_test, _, y_test, _ = train_test_split(
        x_test_raw,
        y_test_raw,
        train_size=2000,
        stratify=y_test_raw,
        random_state=SEED,
    )

    # Guardar subconjunto estratificado compacto (300 muestras) para pruebas rápidas de CI
    x_ci, _, y_ci, _ = train_test_split(
        x_val,
        y_val,
        train_size=300,
        stratify=y_val,
        random_state=SEED,
    )
    np.savez_compressed(VAL_NPZ_PATH, images=x_ci, labels=y_ci)
    print(f"      Guardado set de validación CI en {VAL_NPZ_PATH} ({len(y_ci)} muestras).")

    # Exportar 1 imagen real PNG por cada categoría para demostración en vivo
    for cls_id, short_name in enumerate(CLASSES_SHORT):
        idx = int(np.where(y_test == cls_id)[0][0])
        safe_slug = (
            short_name.lower()
            .replace("á", "a")
            .replace("é", "e")
            .replace("í", "i")
            .replace("ó", "o")
            .replace("ú", "u")
        )
        img_out = Image.fromarray(x_test[idx], mode="L").resize((192, 192), Image.Resampling.NEAREST)
        img_out.save(SAMPLE_IMG_DIR / f"clase_{cls_id}_{safe_slug}.png")

    train_loader = DataLoader(GarmentDataset(x_train, y_train, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    train_eval_loader = DataLoader(
        GarmentDataset(x_train[:2000], y_train[:2000], augment=False), batch_size=128, shuffle=False
    )
    val_loader = DataLoader(GarmentDataset(x_val, y_val, augment=False), batch_size=128, shuffle=False)
    test_loader = DataLoader(GarmentDataset(x_test, y_test, augment=False), batch_size=128, shuffle=False)

    print("[2/6] Inicializando MobileNetV2 con Transfer Learning (ImageNet1K_V1)...")
    model = build_mobilenet_v2(num_classes=10)
    criterion = nn.CrossEntropyLoss()

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_f1": [],
    }

    # Etapa 1: entrenar clasificador + últimos bloques invertidos (1 época rápida)
    for name, param in model.features.named_parameters():
        block_idx = int(name.split(".")[0])
        param.requires_grad = block_idx >= 15

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=2.5e-3, weight_decay=1e-4
    )

    total_epochs = 4
    t_train_start = time.perf_counter()

    for epoch in range(1, total_epochs + 1):
        if epoch == 2:
            # Etapa 2: descongelar capas intermedias-altas para ajuste fino con LR menor
            for name, param in model.features.named_parameters():
                block_idx = int(name.split(".")[0])
                param.requires_grad = block_idx >= 10
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=9e-4,
                weight_decay=1e-4,
            )
        elif epoch == 3:
            for g in optimizer.param_groups:
                g["lr"] = 4e-4
        elif epoch == 4:
            for g in optimizer.param_groups:
                g["lr"] = 1.5e-4

        model.train()
        t_ep = time.perf_counter()
        for x_b, y_b in train_loader:
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

        tr_loss, tr_acc, _, _, _ = evaluate_pytorch(model, train_eval_loader, criterion)
        va_loss, va_acc, va_f1, _, _ = evaluate_pytorch(model, val_loader, criterion)

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(va_acc, 4))
        history["val_f1"].append(round(va_f1, 4))

        print(
            f"      Época {epoch}/{total_epochs} ({time.perf_counter() - t_ep:.1f}s) | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f} val_f1={va_f1:.4f}"
        )

    train_duration_s = time.perf_counter() - t_train_start
    _, test_acc_pt, test_f1_pt, y_true_pt, y_pred_pt = evaluate_pytorch(model, test_loader, criterion)
    print(f"      [PyTorch FP32 Test] accuracy={test_acc_pt:.4f} | f1_macro={test_f1_pt:.4f}")

    pt_path = MODEL_DIR / "baseline_mobilenetv2.pt"
    torch.save({"model_state_dict": model.state_dict(), "input_size": INPUT_SIZE, "classes": CLASSES_ES}, pt_path)

    print("[3/6] Exportando modelo a formato ONNX FP32 autocontenido...")
    model.eval()
    dummy_input = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
    onnx_fp32_path = MODEL_DIR / "model_fp32.onnx"
    export_kwargs = {
        "input_names": ["input"],
        "output_names": ["logits"],
        "dynamic_axes": {"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        "opset_version": 17,
    }
    try:
        torch.onnx.export(model, dummy_input, str(onnx_fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, str(onnx_fp32_path), **export_kwargs)

    # Garantizar archivo ONNX único (sin archivo externo .data separado)
    onnx_proto = onnx.load(str(onnx_fp32_path), load_external_data=True)
    onnx.save_model(onnx_proto, str(onnx_fp32_path), save_as_external_data=False)
    data_sidecar = Path(str(onnx_fp32_path) + ".data")
    if data_sidecar.exists():
        data_sidecar.unlink()
    onnx.checker.check_model(str(onnx_fp32_path))

    print("[4/6] Aplicando Cuantización Post-Entrenamiento INT8 sobre grafo ONNX...")
    onnx_prep_path = MODEL_DIR / "_model_prep.onnx"
    onnx_int8_path = MODEL_DIR / "model_int8.onnx"
    quantization_method = "static_qdq_int8"
    try:
        quant_pre_process(
            input_model_path=str(onnx_fp32_path),
            output_model_path=str(onnx_prep_path),
            skip_symbolic_shape=False,
        )
        calib_reader = TrainCalibrationReader(x_train[:160], input_name="input")
        quantize_static(
            model_input=str(onnx_prep_path),
            model_output=str(onnx_int8_path),
            calibration_data_reader=calib_reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=True,
        )
    except Exception as quant_err:
        print(f"      Aviso en quantize_static ({quant_err}); aplicando cuantización dinámica INT8...")
        quantization_method = "dynamic_uint8"
        quantize_dynamic(
            model_input=str(onnx_fp32_path),
            model_output=str(onnx_int8_path),
            weight_type=QuantType.QUInt8,
        )
    finally:
        if onnx_prep_path.exists():
            onnx_prep_path.unlink()

    print("[5/6] Evaluando modelo cuantizado ONNX INT8 en conjunto Test retenido...")
    from app.inference import ONNXImageClassifier

    temp_meta = {
        "model_name": "MobileNetV2-FashionMNIST-INT8",
        "input_size": INPUT_SIZE,
        "classes_es": CLASSES_ES,
    }
    meta_path = MODEL_DIR / "metadata.json"
    meta_path.write_text(json.dumps(temp_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    ort_clf = ONNXImageClassifier(model_path=onnx_int8_path, metadata_path=meta_path)
    preds_int8: list[int] = []
    for img_u8 in x_test:
        res = ort_clf.predict(Image.fromarray(img_u8, mode="L"))
        preds_int8.append(res["predicted_class_id"])

    y_pred_int8 = np.array(preds_int8)
    test_acc_int8 = float(accuracy_score(y_test, y_pred_int8))
    test_f1_int8 = float(f1_score(y_test, y_pred_int8, average="macro"))
    cls_report = classification_report(y_test, y_pred_int8, target_names=CLASSES_SHORT, output_dict=True)

    pt_mb = round(pt_path.stat().st_size / (1024 * 1024), 3)
    fp32_mb = round(onnx_fp32_path.stat().st_size / (1024 * 1024), 3)
    int8_mb = round(onnx_int8_path.stat().st_size / (1024 * 1024), 3)

    print(
        f"      [ONNX INT8 Test] accuracy={test_acc_int8:.4f} | f1_macro={test_f1_int8:.4f} | "
        f"tamaño: {pt_mb:.2f} MB (PT) -> {int8_mb:.2f} MB (INT8)"
    )

    print("[6/6] Guardando metadatos auditables y gráficos analíticos...")
    save_eda_and_training_figures(x_train, y_train, history, y_test, y_pred_int8)

    final_metadata = {
        "model_name": "MobileNetV2-FashionMNIST-INT8",
        "base_architecture": "MobileNetV2 (Transfer Learning ImageNet1K_V1)",
        "dataset": "Fashion-MNIST (10 clases de productos textiles)",
        "input_size": INPUT_SIZE,
        "quantization_method": quantization_method,
        "training_seconds": round(train_duration_s, 2),
        "splits": {
            "train": int(len(x_train)),
            "validation": int(len(x_val)),
            "test": int(len(x_test)),
            "ci_validation_subset": int(len(x_ci)),
        },
        "classes_es": CLASSES_ES,
        "classes_short": CLASSES_SHORT,
        "metrics_test": {
            "pytorch_fp32_accuracy": round(test_acc_pt, 4),
            "pytorch_fp32_f1_macro": round(test_f1_pt, 4),
            "onnx_int8_accuracy": round(test_acc_int8, 4),
            "onnx_int8_f1_macro": round(test_f1_int8, 4),
        },
        "artifact_sizes_mb": {
            "pytorch_fp32": pt_mb,
            "onnx_fp32": fp32_mb,
            "onnx_int8": int8_mb,
        },
        "artifact_sha256_short": {
            "pytorch_fp32": sha256_of_file(pt_path),
            "onnx_fp32": sha256_of_file(onnx_fp32_path),
            "onnx_int8": sha256_of_file(onnx_int8_path),
        },
        "quality_gate": {
            "min_accuracy": 0.85,
            "min_f1_macro": 0.85,
            "max_latency_p95_ms": 300.0,
        },
        "history": history,
        "per_class_report_int8": cls_report,
    }
    meta_path.write_text(json.dumps(final_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Entrenamiento, exportación y cuantización finalizados exitosamente.")


if __name__ == "__main__":
    main()
