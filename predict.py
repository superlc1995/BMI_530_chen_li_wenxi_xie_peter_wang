"""Patch-level single-image inference and overlay; whole-slide tiling is future work."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from model import ResNet18UNet
from labels import CLASS_NAMES, NUM_CLASSES, PALETTE
from preprocessing import image_to_tensor

# Prediction is inference-only: no gradients or model updates.
@torch.no_grad()
def run(image_path, checkpoint, out):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Read only trusted local checkpoints created by this application.
    ckpt = torch.load(checkpoint, map_location='cpu')
    if ckpt.get('class_names') != CLASS_NAMES:
        raise ValueError('Unexpected checkpoint label mapping')
    if ckpt.get('architecture') not in (None, 'ResNet18UNet'):
        raise ValueError('Incompatible checkpoint architecture; expected ResNet18UNet')
    model = ResNet18UNet(num_classes=NUM_CLASSES)
    # Populate the ResNet18 U-Net using the saved learned parameters.
    model.load_state_dict(ckpt['model'])
    model.eval().to(device)
    img = np.asarray(Image.open(image_path).convert('RGB'), dtype=np.uint8)
    if max(img.shape[:2]) > 1536:
        raise ValueError('Inference script accepts patches only (<=1536 px); WSI tiling is later')
    # Reuse exactly the same normalization used for training.
    t = image_to_tensor(img)[None].to(device)
    # For each pixel, select the class with the highest model logit.
    pred = model(t).argmax(1)[0].cpu().numpy().astype(np.uint8)
    # Convert discrete class IDs to RGB colors for visual inspection.
    colored = PALETTE[pred]
    overlay = np.round(0.60 * img.astype(np.float32) + 0.40 * colored).clip(0,255).astype(np.uint8)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    # L mode preserves integer class codes and is safe for upload/evaluation.
    # Store class indices unchanged for downstream quantitative evaluation.
    Image.fromarray(pred, mode='L').save(out / 'predicted_mask.png')
    Image.fromarray(colored, mode='RGB').save(out / 'colored_mask.png')
    Image.fromarray(overlay, mode='RGB').save(out / 'overlay.png')
    print('Wrote:', out / 'predicted_mask.png', out / 'colored_mask.png', out / 'overlay.png')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('outputs/sample'))
    a=p.parse_args()
    run(a.image, a.checkpoint, a.out)
