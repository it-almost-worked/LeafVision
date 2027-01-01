from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.main import app

@pytest.fixture(scope='module')
def client():

    with TestClient(app) as test_client:
        yield test_client

@pytest.fixture(scope='module')
def photo():

    image = Image.new('RGB', (160, 120), 'gray')

    draw = ImageDraw.Draw(image)

    draw.ellipse(
        (25, 10, 135, 110),
        fill='green'
    )

    draw.line(
        (80, 10, 80, 110),
        fill='yellow',
        width=3
    )

    with BytesIO() as buffer:

        image.save(buffer, format='PNG')

        return {
            'file': ('leaf.png', buffer.getvalue(), 'image/png')
        }

def test_health(client):

    response = client.get('/health')

    assert response.status_code == 200

    data = response.json()

    assert data['status'] == 'ok'
    assert data['models_loaded'] == 2

    assert data['device'] in {'cpu', 'mps', 'cuda'}

def test_models(client):

    response = client.get('/models')

    assert response.status_code == 200

    data = response.json()

    assert data['fast']['architecture'] == 'LeafCNN'
    assert data['accurate']['architecture'] == 'ResNet18'

    for info in data.values():

        assert info['num_classes'] == 38
        assert info['image_size'] == [128, 128]
        assert 'model_state_dict' not in info

def check_prediction(data, architecture, k):

    assert data['model'] == architecture
    assert len(data['top_k']) == k

    assert data['prediction'] == data['top_k'][0]

    assert data['inference_time_ms'] >= 0

    scores = [
        item['confidence']
        for item in data['top_k']
    ]

    assert scores == sorted(scores, reverse=True)

    assert all(
        0 <= score <= 1
        for score in scores
    )

    indices = {
        item['class_idx']
        for item in data['top_k']
    }

    assert len(indices) == k

    assert all(
        0 <= idx < 38
        for idx in indices
    )

@pytest.mark.parametrize('fields, architecture, k', [
    ({}, 'ResNet18', 3),
    ({'mode': 'fast', 'top_k': 5}, 'LeafCNN', 5)
])
def test_predict(client, photo, fields, architecture, k):

    response = client.post(
        '/predict',
        files=photo,
        data=fields
    )

    assert response.status_code == 200, response.text

    check_prediction(
        response.json(),
        architecture,
        k
    )

def test_compare(client, photo):

    response = client.post(
        '/compare',
        files=photo,
        data={'top_k': 2}
    )

    assert response.status_code == 200, response.text

    data = response.json()

    check_prediction(data['fast'], 'LeafCNN', 2)

    check_prediction(data['accurate'], 'ResNet18', 2)

@pytest.mark.parametrize('mode', ['fast', 'accurate'])
def test_gradcam(client, photo, mode):

    response = client.post(
        '/gradcam',
        files=photo,
        data={'mode': mode}
    )

    assert response.status_code == 200, response.text

    assert response.headers['content-type'] == 'image/png'

    with Image.open(BytesIO(response.content)) as image:

        image.load()

        assert image.format == 'PNG'
        assert image.size == (160, 120)
        assert image.mode == 'RGB'

@pytest.mark.parametrize('path, fields', [
    ('/predict', {'mode': 'unknown'}),
    ('/predict', {'top_k': 0}),
    ('/compare', {'top_k': 39}),
    ('/gradcam', {'class_idx': 38}),
    ('/gradcam', {'alpha': 1.5})
])
def test_invalid_fields(client, photo, path, fields):

    response = client.post(
        path,
        files=photo,
        data=fields
    )

    assert response.status_code == 422

@pytest.mark.parametrize(
    'path',
    ['/predict', '/compare', '/gradcam']
)
def test_missing_file(client, path):

    response = client.post(path)

    assert response.status_code == 422

def test_invalid_image(client):

    files = {
        'file': ('leaf.jpg', b'not an image', 'image/jpeg')
    }

    response = client.post(
        '/predict',
        files=files
    )

    assert response.status_code == 400

def test_unsupported_format(client):

    with BytesIO() as buffer:

        Image.new('RGB', (16, 16)).save(
            buffer,
            format='BMP'
        )

        files = {
            'file': ('leaf.bmp', buffer.getvalue(), 'image/bmp')
        }

    response = client.post(
        '/predict',
        files=files
    )

    assert response.status_code == 415

@pytest.mark.parametrize('limit', [
    'MAX_FILE_SIZE',
    'MAX_PIXELS'
])
def test_image_limits(client, photo, monkeypatch, limit):

    monkeypatch.setattr(
        'backend.main.' + limit,
        10
    )

    response = client.post(
        '/predict',
        files=photo
    )

    assert response.status_code == 413

@pytest.mark.parametrize('origin', [
    'http://localhost:5173',
    'http://127.0.0.1:5173'
])
def test_cors_allowed(client, origin):
    response = client.get(
        '/health',
        headers={'Origin': origin}
    )

    assert response.status_code == 200
    assert response.headers['access-control-allow-origin'] == origin

@pytest.mark.parametrize('origin, expected', [
    ('http://localhost:5173', 200),
    ('http://localhost:9999', 400)
])
def test_cors_preflight(client, origin, expected):
    response = client.options(
        '/predict',
        headers={
            'Origin': origin,
            'Access-Control-Request-Method': 'POST',
            'Access-Control-Request-Headers': 'Content-Type'
        }
    )

    assert response.status_code == expected

    if expected == 200:
        assert response.headers['access-control-allow-origin'] == origin
        assert 'POST' in response.headers['access-control-allow-methods']
    else:
        assert 'access-control-allow-origin' not in response.headers