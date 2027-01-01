from contextlib import asynccontextmanager
from io import BytesIO
from threading import Lock

from fastapi import (
    FastAPI,
    Request,
    Response,
    UploadFile,
    File,
    Form,
    HTTPException
)

from PIL import Image, UnidentifiedImageError

from .models import get_device, load_models
from .inference import predict_image, compare_models
from .gradcam import create_gradcam

from .schemas import (
    HealthResponse,
    ModelsResponse,
    ModelMode,
    PredictionResponse,
    CompareResponse
)

from fastapi.middleware.cors import CORSMiddleware

@asynccontextmanager
async def lifespan(app: FastAPI):

    device = get_device()

    print('loading models...')
    print('device:', device)

    app.state.device = device
    app.state.models = load_models(device)

    print('models loaded:', len(app.state.models))

    yield

    app.state.models.clear()

    print('models unloaded')


app = FastAPI(
    title='Plant Disease Classification API',
    description='plant disease classification using LeafCNN and ResNet18',
    version='1.0.0',
    lifespan=lifespan
)

origins = [
    'http://localhost:5173',
    'http://127.0.0.1:5173'
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=['GET', 'POST'],
    allow_headers=['Content-Type']
)

@app.get('/health', response_model=HealthResponse)
def health(request: Request):

    return HealthResponse(
        status='ok',
        device=str(request.app.state.device),
        models_loaded=len(request.app.state.models)
    )


@app.get('/models', response_model=ModelsResponse)
def get_models(request: Request):

    models = request.app.state.models

    return ModelsResponse(
        fast=models['fast']['metadata'],
        accurate=models['accurate']['metadata']
    )


MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_PIXELS = 25_000_000

model_lock = Lock()

def read_image(file: UploadFile) -> Image.Image:

    if file.size is not None and file.size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail='file exceeds 10 MiB'
        )

    try:
        with Image.open(file.file) as image:

            if image.format not in {'JPEG', 'PNG', 'WEBP'}:
                raise HTTPException(
                    status_code=415,
                    detail='expected JPEG, PNG or WebP'
                )

            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail='image exceeds 25 megapixels'
                )

            image.load()

            return image.copy()

    except Image.DecompressionBombError:
        raise HTTPException(
            status_code=413,
            detail='image is too large'
        )

    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(
            status_code=400,
            detail='invalid or damaged image'
        )

@app.post('/predict', response_model=PredictionResponse)
def predict(
    request: Request,
    file: UploadFile = File(...),
    mode: ModelMode = Form(ModelMode.accurate),
    top_k: int = Form(3, ge=1, le=38)
):

    data = request.app.state.models[mode.value]

    with model_lock, read_image(file) as image:

        return predict_image(
            image=image,
            model=data['model'],
            metadata=data['metadata'],
            top_k=top_k
        )

@app.post('/compare', response_model=CompareResponse)
def compare(
    request: Request,
    file: UploadFile = File(...),
    top_k: int = Form(3, ge=1, le=38)
):

    with model_lock, read_image(file) as image:

        return compare_models(
            image=image,
            models=request.app.state.models,
            top_k=top_k
        )

@app.post(
    '/gradcam',
    response_class=Response,
    responses={
        200: {
            'content': {
                'image/png': {}
            }
        }
    }
)
def gradcam(
    request: Request,
    file: UploadFile = File(...),
    mode: ModelMode = Form(ModelMode.accurate),
    class_idx: int | None = Form(None, ge=0, le=37),
    alpha: float = Form(0.4, ge=0, le=1)
):

    data = request.app.state.models[mode.value]

    with model_lock, read_image(file) as image:

        try:
            overlay = create_gradcam(
                image=image,
                model=data['model'],
                metadata=data['metadata'],
                class_idx=class_idx,
                alpha=alpha
            )

        except ValueError as error:

            if str(error) != 'Grad-CAM has no usable activation':
                raise

            raise HTTPException(
                status_code=422,
                detail=str(error)
            ) from error

    with overlay, BytesIO() as buffer:

        overlay.save(buffer, format='PNG')

        return Response(
            content=buffer.getvalue(),
            media_type='image/png'
        )
