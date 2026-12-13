"""Script de demostración en vivo para la Defensa Final (Sección 7 / Criterio C8).

Permite probar el servicio REST (/health y /predict) con cualquier imagen nueva
entregada por el docente o con las imágenes de muestra del repositorio, mostrando
en pantalla la predicción Top-3, el tiempo de respuesta frente al SLA (< 300 ms)
y el registro de auditoría en logs/requests.log.

Uso:
  python scripts/demo_en_vivo.py
  python scripts/demo_en_vivo.py --image ruta/a/imagen_docente.png
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import httpx
import uvicorn

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.main import app  # noqa: E402


def _ensure_server_running(base_url: str, port: int) -> bool:
    """Verifica si ya hay un servidor activo; si no, levanta Uvicorn en segundo plano."""
    try:
        r = httpx.get(f"{base_url}/health", timeout=1.5)
        if r.status_code == 200:
            return False
    except httpx.HTTPError:
        pass

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(30):
        try:
            r = httpx.get(f"{base_url}/health", timeout=1.0)
            if r.status_code == 200:
                return True
        except httpx.HTTPError:
            time.sleep(0.2)
    raise RuntimeError("No fue posible levantar el servidor FastAPI local para la demo.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demostración en vivo del Servicio de Inferencia DL")
    parser.add_argument(
        "--image", type=str, default=None, help="Ruta a una imagen nueva (entregada por el docente)"
    )
    parser.add_argument("--port", type=int, default=8000, help="Puerto local del servicio")
    args = parser.parse_args()

    base_url = f"http://127.0.0.1:{args.port}"
    started_internal = _ensure_server_running(base_url, args.port)

    print("=" * 74)
    print(" DEMOSTRACIÓN EN VIVO - SERVICIO DE INFERENCIA DL (REGIÓN DE COQUIMBO)")
    print("=" * 74)
    if started_internal:
        print(f"[INFO] Servidor Uvicorn iniciado automáticamente en {base_url}")
    else:
        print(f"[INFO] Conectado a instancia activa en {base_url}")

    # 1. Prueba de /health
    r_health = httpx.get(f"{base_url}/health", timeout=5.0)
    print("\n1) Verificación de estado GET /health:")
    print(
        f"   HTTP {r_health.status_code} | Header X-Response-Time-Ms={r_health.headers.get('x-response-time-ms')} ms"
    )
    print(f"   Payload: {r_health.json()}")

    # 2. Selección de imágenes a consultar
    if args.image:
        target_files = [Path(args.image)]
    else:
        sample_dir = BASE_DIR / "data" / "sample_images"
        target_files = sorted(sample_dir.glob("*.png"))[:4]

    print("\n2) Inferencia en tiempo real POST /predict:")
    for img_path in target_files:
        if not img_path.exists():
            print(f"   [ERROR] No existe el archivo: {img_path}")
            continue
        mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        with open(img_path, "rb") as f:
            r_pred = httpx.post(
                f"{base_url}/predict",
                files={"file": (img_path.name, f.read(), mime)},
                timeout=10.0,
            )
        body = r_pred.json()
        http_ms = r_pred.headers.get("x-response-time-ms", "?")
        print("-" * 74)
        print(f"   Archivo enviado       : {img_path.name} ({body['metadata']['original_dimensions']})")
        print(f"   Categoría predicha    : {body['predicted_label']} (ID={body['predicted_class_id']})")
        print(f"   Confianza             : {body['confidence'] * 100:.2f}%")
        print(
            f"   Tiempo motor ONNX     : {body['inference_time_ms']:.2f} ms  (SLA < 300 ms: {'CUMPLE' if body['sla_compliant'] else 'NO CUMPLE'})"
        )
        print(f"   Tiempo HTTP extremo   : {http_ms} ms")
        top_str = ", ".join(f"{t['label']} ({t['confidence'] * 100:.1f}%)" for t in body["top_3"])
        print(f"   Ranking Top-3         : {top_str}")

    log_file = BASE_DIR / "logs" / "requests.log"
    if log_file.exists():
        lines = log_file.read_text(encoding="utf-8").strip().splitlines()[-5:]
        print("\n3) Últimas entradas registradas en logs/requests.log:")
        for ln in lines:
            print(f"   {ln}")
    print("=" * 74)


if __name__ == "__main__":
    main()
