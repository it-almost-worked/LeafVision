import cv2
import numpy as np
import torch
import torch.nn.functional as F

from torch import nn
from PIL import Image, ImageOps

from .models import get_device, load_models
from .inference import preprocess_image

def get_target_layer(
    model: nn.Module,
    architecture: str
) -> nn.Module:

    if architecture == 'LeafCNN':
        return model.features[-2]

    if architecture == 'ResNet18':
        return model.layer4[-1]

    raise ValueError(f'unknown architecture: {architecture}')

@torch.inference_mode(False)
@torch.enable_grad()
def generate_gradcam(
    model: nn.Module,
    layer: nn.Module,
    image_tensor: torch.Tensor,
    class_idx: int | None = None
) -> np.ndarray:

    features = None

    def capture_features(module, inputs, output):
        nonlocal features
        features = output

    handle = layer.register_forward_hook(capture_features)

    try:
        device = next(model.parameters()).device

        x = image_tensor.detach().clone().to(device)
        x.requires_grad_(True)

        logits = model(x)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        if not 0 <= class_idx < logits.shape[1]:
            raise ValueError('invalid class index')

        if features is None:
            raise RuntimeError('failed to capture feature maps')

        score = logits[0, class_idx]

        gradients, = torch.autograd.grad(
            score,
            features
        )

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * features).sum(
            dim=1,
            keepdim=True
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=x.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu().numpy()

        cam = cam - cam.min()

        cam = cam / (cam.max() + 1e-8)

        return cam

    finally:
        handle.remove()

def overlay_heatmap(
    image: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.4
) -> Image.Image:

    if not 0 <= alpha <= 1:
        raise ValueError('alpha must be between 0 and 1')

    image = ImageOps.exif_transpose(image).convert('RGB')

    original = np.array(image)

    width, height = image.size

    cam = cv2.resize(
        cam,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    if not np.isfinite(cam).all() or cam.max() <= 1e-8:
        raise ValueError('Grad-CAM has no usable activation')

    cam = np.uint8(255 * cam.clip(0, 1))

    heatmap = cv2.applyColorMap(
        cam,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.addWeighted(
        original,
        1 - alpha,
        heatmap,
        alpha,
        0
    )

    return Image.fromarray(overlay)

def create_gradcam(
    image: Image.Image,
    model: nn.Module,
    metadata: dict,
    class_idx: int | None = None,
    alpha: float = 0.4
) -> Image.Image:

    device = next(model.parameters()).device

    image_tensor = preprocess_image(
        image,
        metadata,
        device
    )

    layer = get_target_layer(
        model,
        metadata['architecture']
    )

    cam = generate_gradcam(
        model,
        layer,
        image_tensor,
        class_idx
    )

    result = overlay_heatmap(
        image,
        cam,
        alpha
    )

    return result

if __name__ == '__main__':

    from .models import BASE_DIR
    from .inference import predict_image

    device = get_device()

    models = load_models(device)

    image_dir = (
        BASE_DIR
        / 'data'
        / 'plantvillage'
        / 'raw'
        / 'color'
        / 'Tomato___Early_blight'
    )

    image_path = next(
        path for path in sorted(image_dir.iterdir())
        if path.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    )

    output_dir = BASE_DIR / 'results' / 'gradcam'

    output_dir.mkdir(parents=True, exist_ok=True)

    print('device:', device)
    print('true class:', image_path.parent.name)

    with Image.open(image_path) as image:

        original = ImageOps.exif_transpose(image).convert('RGB')

        original.save(output_dir / 'original.png')

        for name, data in models.items():

            model = data['model']
            metadata = data['metadata']

            result = predict_image(
                image,
                model,
                metadata
            )

            prediction = result['prediction']

            overlay = create_gradcam(
                image=image,
                model=model,
                metadata=metadata,
                class_idx=prediction['class_idx']
            )

            save_path = output_dir / f'{name}_gradcam.png'

            overlay.save(save_path)

            assert overlay.size == original.size
            assert overlay.mode == 'RGB'

            print()
            print('mode:', name)
            print('model:', metadata['architecture'])
            print('prediction:', prediction['class_name'])
            print('confidence:', round(prediction['confidence'], 4))
            print('saved to:', save_path)
