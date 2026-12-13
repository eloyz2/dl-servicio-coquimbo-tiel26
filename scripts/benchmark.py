"""Benchmark riguroso de modelos (Sección 5.1 y Plantilla Sección 8).

Mide en procesos aislados (para capturar el uso real de RAM RSS sin contaminación cruzada)
sobre el mismo hardware y con >= 200 peticiones individuales:
  1. Modelo Original: PyTorch MobileNetV2 FP32 (baseline_mobilenetv2.pt)
  2. Modelo Exportado: ONNX Runtime FP32 (model_fp32.onnx)
  3. Modelo Optimizado: ONNX Runtime Cuantizado INT8 (model_int8.onnx)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
DATA_NPZ = BASE_DIR / "data" / "val_subset.npz"
DOCS_DIR = BASE_DIR / "docs"
FIGURES_DIR = DOCS_DIR / "figures"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_pil(img: Image.Image, input_size: int = 96) -> np.ndarray:
    rgb = img.convert("RGB").resize((input_size, input_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    norm = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(norm, axis=0).astype(np.float32)


def run_worker(mode: str, num_requests: int = 200) -> dict[str, Any]:
    """Ejecuta la medición aislada para un motor específico y retorna métricas JSON."""
    proc = psutil.Process(os.getpid())
    archive = np.load(DATA_NPZ)
    images_u8 = archive["images"]
    labels = archive["labels"].astype(int)

    with open(MODEL_DIR / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    input_size = int(meta.get("input_size", 96))

    t_load_start = time.perf_counter()

    if mode == "pytorch_fp32":
        import torch
        import torch.nn as nn
        from torchvision import models

        torch.set_num_threads(2)
        artifact_path = MODEL_DIR / "baseline_mobilenetv2.pt"
        ckpt = torch.load(artifact_path, map_location="cpu", weights_only=False)
        model = models.mobilenet_v2(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(in_features, 10))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        cold_start_ms = (time.perf_counter() - t_load_start) * 1000.0

        # Warm-up (10 iteraciones)
        dummy_img = Image.fromarray(images_u8[0], mode="L")
        with torch.no_grad():
            for _ in range(10):
                t_in = torch.from_numpy(preprocess_pil(dummy_img, input_size))
                _ = model(t_in)

        # Evaluación completa en set de validación (300 muestras) + latencia sobre num_requests
        preds: list[int] = []
        latencies_ms: list[float] = []
        peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

        with torch.no_grad():
            t_batch_total = time.perf_counter()
            for idx in range(max(len(images_u8), num_requests)):
                pil_im = Image.fromarray(images_u8[idx % len(images_u8)], mode="L")
                t0 = time.perf_counter()
                x = torch.from_numpy(preprocess_pil(pil_im, input_size))
                logits = model(x)
                pred_cls = int(torch.argmax(logits, dim=1).item())
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if idx < num_requests:
                    latencies_ms.append(dt_ms)
                if idx < len(images_u8):
                    preds.append(pred_cls)
                if idx % 50 == 0:
                    peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
            total_wall_s = time.perf_counter() - t_batch_total
            n_total = max(len(images_u8), num_requests)

    elif mode in ("onnx_fp32", "onnx_int8"):
        import onnxruntime as ort

        artifact_path = MODEL_DIR / ("model_fp32.onnx" if mode == "onnx_fp32" else "model_int8.onnx")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(artifact_path), sess_options=opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        cold_start_ms = (time.perf_counter() - t_load_start) * 1000.0

        dummy_img = Image.fromarray(images_u8[0], mode="L")
        for _ in range(10):
            _ = sess.run([out_name], {in_name: preprocess_pil(dummy_img, input_size)})

        preds = []
        latencies_ms = []
        peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

        t_batch_total = time.perf_counter()
        n_total = max(len(images_u8), num_requests)
        for idx in range(n_total):
            pil_im = Image.fromarray(images_u8[idx % len(images_u8)], mode="L")
            t0 = time.perf_counter()
            x = preprocess_pil(pil_im, input_size)
            logits = sess.run([out_name], {in_name: x})[0]
            pred_cls = int(np.argmax(logits, axis=1)[0])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if idx < num_requests:
                latencies_ms.append(dt_ms)
            if idx < len(images_u8):
                preds.append(pred_cls)
            if idx % 50 == 0:
                peak_rss_mb = max(peak_rss_mb, proc.memory_info().rss / (1024 * 1024))
        total_wall_s = time.perf_counter() - t_batch_total
    else:
        raise ValueError(f"Modo desconocido: {mode}")

    acc = float(accuracy_score(labels, preds))
    f1_mac = float(f1_score(labels, preds, average="macro"))
    size_mb = artifact_path.stat().st_size / (1024 * 1024)
    throughput = n_total / total_wall_s

    return {
        "mode": mode,
        "artifact": artifact_path.name,
        "num_latency_requests": len(latencies_ms),
        "accuracy": round(acc, 4),
        "f1_macro": round(f1_mac, 4),
        "size_mb": round(size_mb, 2),
        "latency_mean_ms": round(float(np.mean(latencies_ms)), 2),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(latencies_ms, 99)), 2),
        "throughput_rps": round(float(throughput), 2),
        "ram_rss_mb": round(float(peak_rss_mb), 1),
        "cold_start_ms": round(float(cold_start_ms), 1),
    }


def pct_change(orig: float, opt: float) -> str:
    if orig == 0:
        return "0.0%"
    delta = ((opt - orig) / orig) * 100.0
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1f}%"


def plot_benchmark(results: dict[str, dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = ["Original\n(PyTorch FP32)", "Exportado\n(ONNX FP32)", "Optimizado\n(ONNX INT8)"]
    keys = ["pytorch_fp32", "onnx_fp32", "onnx_int8"]
    colors = ["#4c72b0", "#55a868", "#dd8452"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # 1. Latencia p50 y p95
    ax = axes[0, 0]
    x = np.arange(len(keys))
    w = 0.35
    p50s = [results[k]["latency_p50_ms"] for k in keys]
    p95s = [results[k]["latency_p95_ms"] for k in keys]
    b1 = ax.bar(x - w / 2, p50s, w, label="Latencia p50 (ms)", color="#2b5c8f")
    b2 = ax.bar(x + w / 2, p95s, w, label="Latencia p95 (ms)", color="#e07b39")
    ax.axhline(300, color="#c0392b", linestyle="--", linewidth=1.4, label="SLA Máximo Cliente (300 ms)")
    ax.set_title("Latencia por Petición (menor es mejor)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Milisegundos (ms)")
    ax.set_ylim(0, max(max(p95s) * 1.45, 60))
    ax.legend(fontsize=8.5)
    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{bar.get_height():.1f}",
            ha="center",
            fontsize=8.5,
        )

    # 2. Tamaño del artefacto
    ax = axes[0, 1]
    sizes = [results[k]["size_mb"] for k in keys]
    bars = ax.bar(labels, sizes, color=colors, width=0.52)
    ax.set_title("Tamaño del Artefacto en Disco (MB)", fontweight="bold")
    ax.set_ylabel("Megabytes (MB)")
    ax.set_ylim(0, max(sizes) * 1.25)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{bar.get_height():.2f} MB",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    # 3. Throughput
    ax = axes[1, 0]
    tps = [results[k]["throughput_rps"] for k in keys]
    bars = ax.bar(labels, tps, color=colors, width=0.52)
    ax.set_title("Throughput Sostenido (mayor es mejor)", fontweight="bold")
    ax.set_ylabel("Peticiones / segundo")
    ax.set_ylim(0, max(tps) * 1.25)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(tps) * 0.03,
            f"{bar.get_height():.1f} req/s",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    # 4. Memoria RAM RSS en inferencia
    ax = axes[1, 1]
    rams = [results[k]["ram_rss_mb"] for k in keys]
    bars = ax.bar(labels, rams, color=colors, width=0.52)
    ax.set_title("Consumo de Memoria RAM en Inferencia (MB)", fontweight="bold")
    ax.set_ylabel("RAM RSS (MB)")
    ax.set_ylim(0, max(rams) * 1.25)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(rams) * 0.03,
            f"{bar.get_height():.0f} MB",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )

    fig.suptitle(
        "Comparativa Experimental de Optimización - MobileNetV2 (200 peticiones CPU)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def get_hardware_summary() -> str:
    cpu_name = platform.processor() or platform.machine()
    phys_cores = psutil.cpu_count(logical=False) or 1
    log_cores = psutil.cpu_count(logical=True) or 1
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    return f"CPU ({phys_cores}C/{log_cores}T, {cpu_name}), {ram_gb} GB RAM total (limitado a 2 hilos CPU), {platform.system()} {platform.release()}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark comparativo de inferencia DL")
    parser.add_argument("--worker", choices=["pytorch_fp32", "onnx_fp32", "onnx_int8"], default=None)
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()

    if args.worker:
        out = run_worker(args.worker, num_requests=args.requests)
        print(json.dumps(out))
        return

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    modes = ["pytorch_fp32", "onnx_fp32", "onnx_int8"]
    results: dict[str, dict[str, Any]] = {}

    for m in modes:
        print(f"Ejecutando medición aislada para '{m}' ({args.requests} peticiones)...")
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", m, "--requests", str(args.requests)],
            capture_output=True,
            text=True,
            check=True,
        )
        last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
        results[m] = json.loads(last_line)
        print("   ->", results[m])

    hw_desc = get_hardware_summary()
    orig = results["pytorch_fp32"]
    opt = results["onnx_int8"]

    summary = {
        "hardware": hw_desc,
        "num_requests": args.requests,
        "sla_limit_ms": 300.0,
        "sla_compliant": opt["latency_p95_ms"] < 300.0,
        "models": results,
        "variations_orig_vs_int8": {
            "accuracy": pct_change(orig["accuracy"], opt["accuracy"]),
            "f1_macro": pct_change(orig["f1_macro"], opt["f1_macro"]),
            "size_mb": pct_change(orig["size_mb"], opt["size_mb"]),
            "latency_p50_ms": pct_change(orig["latency_p50_ms"], opt["latency_p50_ms"]),
            "latency_p95_ms": pct_change(orig["latency_p95_ms"], opt["latency_p95_ms"]),
            "throughput_rps": pct_change(orig["throughput_rps"], opt["throughput_rps"]),
            "ram_rss_mb": pct_change(orig["ram_rss_mb"], opt["ram_rss_mb"]),
        },
    }

    (DOCS_DIR / "benchmark_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_table = f"""# Plantilla Oficial de Métricas (Sección 8)

Medición realizada con **{args.requests} peticiones secuenciales individuales** (tras 10 iteraciones de calentamiento) en procesos aislados sobre el mismo hardware.

| Métrica | Modelo original (PyTorch FP32) | Modelo intermedio (ONNX FP32) | Modelo optimizado (ONNX INT8) | Variación (Orig → Opt %) |
| :--- | :---: | :---: | :---: | :---: |
| **Exactitud / F1-Macro en validación** | {orig["accuracy"] * 100:.2f}% / {orig["f1_macro"]:.4f} | {results["onnx_fp32"]["accuracy"] * 100:.2f}% / {results["onnx_fp32"]["f1_macro"]:.4f} | {opt["accuracy"] * 100:.2f}% / {opt["f1_macro"]:.4f} | {summary["variations_orig_vs_int8"]["accuracy"]} / {summary["variations_orig_vs_int8"]["f1_macro"]} |
| **Tamaño del artefacto (MB)** | {orig["size_mb"]:.2f} MB | {results["onnx_fp32"]["size_mb"]:.2f} MB | {opt["size_mb"]:.2f} MB | {summary["variations_orig_vs_int8"]["size_mb"]} |
| **Latencia p50 (ms) – 1 petición** | {orig["latency_p50_ms"]:.2f} ms | {results["onnx_fp32"]["latency_p50_ms"]:.2f} ms | {opt["latency_p50_ms"]:.2f} ms | {summary["variations_orig_vs_int8"]["latency_p50_ms"]} |
| **Latencia p95 (ms) – 1 petición** | {orig["latency_p95_ms"]:.2f} ms | {results["onnx_fp32"]["latency_p95_ms"]:.2f} ms | {opt["latency_p95_ms"]:.2f} ms | {summary["variations_orig_vs_int8"]["latency_p95_ms"]} |
| **Throughput (peticiones/s)** | {orig["throughput_rps"]:.2f} req/s | {results["onnx_fp32"]["throughput_rps"]:.2f} req/s | {opt["throughput_rps"]:.2f} req/s | {summary["variations_orig_vs_int8"]["throughput_rps"]} |
| **RAM en inferencia (MB)** | {orig["ram_rss_mb"]:.1f} MB | {results["onnx_fp32"]["ram_rss_mb"]:.1f} MB | {opt["ram_rss_mb"]:.1f} MB | {summary["variations_orig_vs_int8"]["ram_rss_mb"]} |
| **Tiempo arranque en frío (ms)** | {orig["cold_start_ms"]:.1f} ms | {results["onnx_fp32"]["cold_start_ms"]:.1f} ms | {opt["cold_start_ms"]:.1f} ms | {pct_change(orig["cold_start_ms"], opt["cold_start_ms"])} |
| **Hardware de prueba** | {hw_desc} | Mismo hardware | Mismo hardware | — |
"""
    (DOCS_DIR / "tabla_metricas.md").write_text(md_table, encoding="utf-8")
    plot_benchmark(results, FIGURES_DIR / "04_benchmark_comparison.png")
    print("\nBenchmark completado y guardado en docs/benchmark_results.json y docs/tabla_metricas.md")


if __name__ == "__main__":
    main()
