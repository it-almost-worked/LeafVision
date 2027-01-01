from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / 'models'

MODEL_PATHS = {
    'fast': MODELS_DIR / 'leafcnn.pt',
    'accurate': MODELS_DIR / 'resnet18.pt'
}

def get_device() -> torch.device:

    if torch.cuda.is_available():
        return torch.device('cuda')

    if torch.backends.mps.is_available():
        return torch.device('mps')

    return torch.device('cpu')

class LeafCNN(nn.Module):

    def __init__(self, num_classes: int):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:

        features = self.features(images)

        return self.classifier(features)

def create_model(
    architecture: str,
    num_classes: int
) -> nn.Module:

    if architecture == 'LeafCNN':

        return LeafCNN(
            num_classes=num_classes
        )

    if architecture == 'ResNet18':

        return resnet18(
            weights=None,
            num_classes=num_classes
        )

    raise ValueError(f'unknown architecture: {architecture}')

def load_model(
    model_name: str,
    device: torch.device
) -> tuple[nn.Module, dict]:

    if model_name not in MODEL_PATHS:
        raise ValueError(f'unknown model: {model_name}')

    path = MODEL_PATHS[model_name]

    if not path.is_file():
        raise FileNotFoundError(f'model file not found: {path}')

    checkpoint = torch.load(
        path,
        map_location='cpu',
        weights_only=True
    )

    architecture = checkpoint['architecture']
    num_classes = checkpoint['num_classes']

    if len(checkpoint['class_names']) != num_classes:
        raise ValueError('invalid number of class names')

    model = create_model(
        architecture=architecture,
        num_classes=num_classes
    )

    model.load_state_dict(
        checkpoint['model_state_dict']
    )

    model = model.to(device)
    model.eval()

    metadata = {
        key: value
        for key, value in checkpoint.items()
        if key != 'model_state_dict'
    }

    return model, metadata

def load_models(device: torch.device) -> dict:

    models = {}

    for name in MODEL_PATHS:

        model, metadata = load_model(name, device)

        models[name] = {
            'model': model,
            'metadata': metadata
        }

    if (
        models['fast']['metadata']['class_names']
        != models['accurate']['metadata']['class_names']
    ):
        raise ValueError('model class names do not match')

    return models

if __name__ == '__main__':

    device = get_device()

    print('device:', device)

    models = load_models(device)

    images = torch.randn(1, 3, 128, 128, device=device)

    for name, data in models.items():

        model = data['model']
        metadata = data['metadata']

        with torch.inference_mode():
            outputs = model(images)

        assert outputs.shape == (1, metadata['num_classes'])
        assert torch.isfinite(outputs).all()
        assert not model.training

        print()
        print('mode:', name)
        print('architecture:', metadata['architecture'])
        print('parameters:', metadata['parameters'])
        print('classes:', metadata['num_classes'])
        print('epoch:', metadata['epoch'])
        print('output shape:', outputs.shape)
        print('combined F1:', round(metadata['metrics']['combined_f1'], 4))
