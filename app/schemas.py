"""Esquemas Pydantic para validación estricta de entrada y salida de la API."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Respuesta del endpoint de salud /health."""

    status: str = Field(..., examples=["ok"], description="Estado operativo del servicio")
    model_loaded: bool = Field(
        ..., examples=[True], description="Indica si el modelo ONNX está cargado en memoria"
    )
    model_name: str = Field(
        ..., examples=["MobileNetV2-FashionMNIST-INT8"], description="Identificador del artefacto"
    )
    engine: str = Field(
        ..., examples=["ONNX Runtime (CPUExecutionProvider)"], description="Motor de inferencia activo"
    )
    version: str = Field(..., examples=["1.0.0"], description="Versión de la API")


class TopPrediction(BaseModel):
    """Elemento del ranking Top-K de predicciones."""

    class_id: int = Field(..., ge=0, le=9, description="Índice numérico de la clase (0-9)")
    label: str = Field(..., description="Nombre legible en español de la categoría")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Probabilidad estimada (Softmax)")


class PredictionResponse(BaseModel):
    """Respuesta estructurada del endpoint de inferencia /predict."""

    request_id: str = Field(..., description="Identificador único de trazabilidad de la petición")
    predicted_class_id: int = Field(..., ge=0, le=9, description="ID de la categoría predicha")
    predicted_label: str = Field(..., description="Categoría de producto predicha")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Nivel de confianza de la predicción principal")
    top_3: list[TopPrediction] = Field(..., description="Las 3 categorías más probables")
    inference_time_ms: float = Field(
        ..., ge=0.0, description="Tiempo total de preprocesamiento + inferencia en ms"
    )
    sla_compliant: bool = Field(..., description="True si el tiempo de respuesta cumple el SLA (< 300 ms)")
    metadata: dict[str, str] = Field(..., description="Metadatos del archivo procesado y artefacto utilizado")
