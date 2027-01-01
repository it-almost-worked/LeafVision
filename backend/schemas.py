from enum import Enum

from pydantic import BaseModel, Field

class ModelMode(str, Enum):

    fast = 'fast'
    accurate = 'accurate'

class Prediction(BaseModel):

    class_idx: int = Field(ge=0)
    class_name: str
    plant: str
    disease: str
    confidence: float = Field(ge=0, le=1)

class PredictionResponse(BaseModel):

    model: str
    prediction: Prediction
    top_k: list[Prediction] = Field(min_length=1)
    inference_time_ms: float = Field(ge=0)

class CompareResponse(BaseModel):

    fast: PredictionResponse
    accurate: PredictionResponse

class ModelMetrics(BaseModel):

    orig_loss: float = Field(ge=0)
    orig_acc: float = Field(ge=0, le=1)
    orig_f1: float = Field(ge=0, le=1)

    aug_loss: float = Field(ge=0)
    aug_acc: float = Field(ge=0, le=1)
    aug_f1: float = Field(ge=0, le=1)

    combined_f1: float = Field(ge=0, le=1)

class ModelInfo(BaseModel):

    architecture: str
    version: str

    num_classes: int = Field(gt=0)
    parameters: int = Field(gt=0)

    image_size: tuple[int, int]

    background_augmentation: bool

    metrics: ModelMetrics

class ModelsResponse(BaseModel):

    fast: ModelInfo
    accurate: ModelInfo

class HealthResponse(BaseModel):

    status: str
    device: str
    models_loaded: int = Field(ge=0)

