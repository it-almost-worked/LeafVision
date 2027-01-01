from time import perf_counter

import torch
from torch import nn
from torchvision import transforms
from PIL import Image, ImageOps

from .models import get_device, load_models

def get_transform(metadata: dict) -> transforms.Compose:

    image_size = metadata['image_size']
    normalization = metadata['normalization']

    operations = [
        transforms.Resize(tuple(image_size)),
        transforms.ToTensor()
    ]

    if normalization is not None:

        operations.append(
            transforms.Normalize(
                mean=normalization['mean'],
                std=normalization['std']
            )
        )

    return transforms.Compose(operations)

def preprocess_image(
    image: Image.Image,
    metadata: dict,
    device: torch.device
) -> torch.Tensor:

    image = ImageOps.exif_transpose(image)

    image = image.convert(metadata['color_mode'])

    transform = get_transform(metadata)

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor.to(device)

def parse_class_name(class_name: str) -> tuple[str, str]:

    plant, disease = class_name.split('___', 1)

    plant = plant.replace('_', ' ')
    disease = disease.replace('_', ' ')

    return plant, disease

@torch.inference_mode()
def predict_image(
    image: Image.Image,
    model: nn.Module,
    metadata: dict,
    top_k: int = 3
) -> dict:

    class_names = metadata['class_names']

    if type(top_k) is not int or not 1 <= top_k <= len(class_names):
        raise ValueError(f'top_k must be between 1 and {len(class_names)}')

    device = next(model.parameters()).device

    image_tensor = preprocess_image(
        image,
        metadata,
        device
    )

    if device.type == 'mps':
        torch.mps.synchronize()

    elif device.type == 'cuda':
        torch.cuda.synchronize(device)

    start = perf_counter()

    logits = model(image_tensor)

    probabilities = torch.softmax(logits, dim=1)

    top_probs, top_indices = torch.topk(
        probabilities,
        k=top_k,
        dim=1
    )

    if device.type == 'mps':
        torch.mps.synchronize()

    elif device.type == 'cuda':
        torch.cuda.synchronize(device)

    inference_time = (perf_counter() - start) * 1000

    predictions = []

    for prob, idx in zip(
        top_probs[0].cpu().tolist(),
        top_indices[0].cpu().tolist()
    ):

        class_name = class_names[idx]

        plant, disease = parse_class_name(class_name)

        predictions.append({
            'class_idx': idx,
            'class_name': class_name,
            'plant': plant,
            'disease': disease,
            'confidence': round(prob, 6)
        })

    return {
        'model': metadata['architecture'],
        'prediction': predictions[0],
        'top_k': predictions,
        'inference_time_ms': round(inference_time, 3)
    }

def compare_models(
    image: Image.Image,
    models: dict,
    top_k: int = 3
) -> dict:

    results = {}

    for name, data in models.items():

        results[name] = predict_image(
            image=image,
            model=data['model'],
            metadata=data['metadata'],
            top_k=top_k
        )

    return results

if __name__ == '__main__':

    from .models import BASE_DIR

    device = get_device()

    models = load_models(device)

    image_dir = (
        BASE_DIR
        / 'data'
        / 'plantvillage'
        / 'raw'
        / 'color'
        / 'Apple___healthy'
    )

    image_path = next(
        path for path in sorted(image_dir.iterdir())
        if path.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    )

    with Image.open(image_path) as image:

        results = compare_models(
            image=image,
            models=models,
            top_k=3
        )

    print('device:', device)
    print('true class:', image_path.parent.name)

    for name, result in results.items():

        print()
        print('mode:', name)
        print('model:', result['model'])
        print('time:', result['inference_time_ms'], 'ms')

        for i, pred in enumerate(result['top_k'], start=1):

            plant = pred['plant']
            disease = pred['disease']
            confidence = pred['confidence']

            print(
                f'{i}. {plant} — {disease}: {confidence:.2%}'
            )
