# Plantilla Oficial de Métricas (Sección 8)

Medición realizada con **200 peticiones secuenciales individuales** (tras 10 iteraciones de calentamiento) en procesos aislados sobre el mismo hardware.

| Métrica | Modelo original (PyTorch FP32) | Modelo intermedio (ONNX FP32) | Modelo optimizado (ONNX INT8) | Variación (Orig → Opt %) |
| :--- | :---: | :---: | :---: | :---: |
| **Exactitud / F1-Macro en validación** | 92.33% / 0.9245 | 92.33% / 0.9245 | 88.67% / 0.8889 | -4.0% / -3.9% |
| **Tamaño del artefacto (MB)** | 8.77 MB | 8.51 MB | 2.49 MB | -71.6% |
| **Latencia p50 (ms) – 1 petición** | 8.12 ms | 1.06 ms | 0.92 ms | -88.7% |
| **Latencia p95 (ms) – 1 petición** | 10.85 ms | 1.29 ms | 1.04 ms | -90.4% |
| **Throughput (peticiones/s)** | 111.86 req/s | 881.02 req/s | 1035.93 req/s | +826.1% |
| **RAM en inferencia (MB)** | 465.7 MB | 211.8 MB | 206.0 MB | -55.8% |
| **Tiempo arranque en frío (ms)** | 3944.2 ms | 81.6 ms | 88.3 ms | -97.8% |
| **Hardware de prueba** | CPU (6C/12T, AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD), 15.9 GB RAM total (limitado a 2 hilos CPU), Windows 11 | Mismo hardware | Mismo hardware | — |
