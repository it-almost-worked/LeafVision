import pytest

from PIL import Image
from pydantic import ValidationError

from backend.models import get_device, load_models
from backend.inference import compare_models

from backend.schemas import (
    Prediction,
    CompareResponse,
    ModelsResponse
)


@pytest.fixture(scope='module')
def models():

    device = get_device()

    return load_models(device)


def test_model_metadata(models):

    response = ModelsResponse(
        fast=models['fast']['metadata'],
        accurate=models['accurate']['metadata']
    )

    assert response.fast.architecture == 'LeafCNN'
    assert response.accurate.architecture == 'ResNet18'

    assert response.fast.num_classes == 38
    assert response.accurate.num_classes == 38


def test_prediction_response(models):

    image = Image.new('RGB', (128, 128), 'green')

    results = compare_models(image, models)

    response = CompareResponse.model_validate(results)

    assert len(response.fast.top_k) == 3
    assert len(response.accurate.top_k) == 3

    assert response.fast.prediction == response.fast.top_k[0]
    assert response.accurate.prediction == response.accurate.top_k[0]


def test_invalid_confidence():

    with pytest.raises(ValidationError):

        Prediction(
            class_idx=29,
            class_name='Tomato___Late_blight',
            plant='Tomato',
            disease='Late blight',
            confidence=1.5
        )