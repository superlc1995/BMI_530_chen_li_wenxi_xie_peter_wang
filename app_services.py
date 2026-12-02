"""Reusable inference, evaluation, results and checkpoint utilities for Streamlit GUI."""
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import PatchDataset
from labels import CLASS_NAMES, NUM_CLASSES, PALETTE
from metrics import compute_metrics, update_confusion
from model import ResNet18UNet
from preprocessing import image_to_tensor

# Anchor paths at the project directory, independent of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parent


# Discover locally created training checkpoints for dropdown selection.
def get_checkpoints():
    paths = list((PROJECT_ROOT/'runs').glob('**/best.pt'))
    paths += list((PROJECT_ROOT/'runs').glob('**/last.pt'))
    paths += list((PROJECT_ROOT/'app_data'/'jobs').glob('*/best.pt'))
    paths += list((PROJECT_ROOT/'app_data'/'jobs').glob('*/last.pt'))
    result = {}
    for path in paths:
        if path.is_file():
            result[str(path.relative_to(PROJECT_ROOT))] = path
    return dict(sorted(result.items()))


# Use an NVIDIA GPU when available; CPU remains a fallback.
def device_for_run(force_cpu=False):
    return torch.device('cuda' if torch.cuda.is_available() and not force_cpu else 'cpu')


# Construct a model with the exact class mapping recorded in its checkpoint.
def load_model(checkpoint_path, device):
    # Only load locally generated checkpoint files. torch.load uses pickle
    chk = torch.load(str(checkpoint_path), map_location='cpu')
    if not isinstance(chk, dict) or 'model' not in chk:
        raise ValueError('Checkpoint is not a PathoSeg model-state dictionary')
    # Class order must match or a valid-looking mask would have the wrong meanings.
    if chk.get('class_names') != CLASS_NAMES:
        raise ValueError('Checkpoint uses different tissue classes')
    # Avoid silently loading weights from an incompatible model architecture.
    if chk.get('architecture') not in (None, 'ResNet18UNet'):
        raise ValueError('Checkpoint was not trained with ResNet18 U-Net')
    model = ResNet18UNet(num_classes=NUM_CLASSES, imagenet_pretrained=False)
    model.load_state_dict(chk['model'])
    return model.to(device).eval()


# The shared inference function used by single-image and batch GUI pages.
def predict_array(model, rgb, device):
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0]*rgb.shape[1] > 1536*1536:
        raise ValueError('Provide a standard RGB pathology patch <=1536x1536 pixels')
    # Add the batch dimension: C x H x W -> 1 x C x H x W.
    inp = image_to_tensor(rgb)[None].to(device)
    # Inference uses no optimizer or gradients; argmax yields integer class IDs.
    with torch.no_grad():
        logits = model(inp)
        pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    # Apply the five-class RGB palette only after predicting class IDs.
    colored = PALETTE[pred]
    # Blend 60% original histology and 40% colored prediction for inspection.
    overlay = np.round(rgb * .60 + colored * .40).clip(0,255).astype(np.uint8)
    return {'pred':pred, 'colored':colored, 'overlay':overlay, 'rgb':rgb}


# Encode an array in memory so Streamlit can offer it as a download.
def png_bytes(arr):
    arr=np.asarray(arr, dtype=np.uint8)
    im=Image.fromarray(arr, mode='L' if arr.ndim == 2 else 'RGB')
    buf=io.BytesIO(); im.save(buf, format='PNG'); return buf.getvalue()


# Accumulate a confusion matrix across an entire held-out labeled dataset.
def evaluate_checkpoint(model, data_root, split, device, batch_size=2):
    loader = DataLoader(PatchDataset(data_root, split), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    # Use one shared confusion matrix, not an unweighted average of patch scores.
    confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
    # Inference uses no optimizer or gradients; argmax yields integer class IDs.
    with torch.no_grad():
        for images, target in loader:
            pred = model(images.to(device)).argmax(1)
            update_confusion(confusion, pred, target.to(device))
    return compute_metrics(confusion)


# Convert metrics into table/CSV rows for the browser.
def result_rows(scores):
    return [{'tissue':name,
             'dice': scores[name]['dice'], 'iou': scores[name]['iou'],
             'support_pixels':scores[name]['support_pixels']}
            for name in CLASS_NAMES]


# Create downloadable CSV content without a temporary file.
def csv_bytes(rows):
    if not rows:
        return b''
    buf=io.StringIO()
    writer=csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    return buf.getvalue().encode('utf-8')


# Return a ZIP of class-ID masks, color masks, and overlays for many patches.
def batch_segmentation_zip(images, model, device):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf, mode='w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name,rgb in images:
            result=predict_array(model,rgb,device)
            for label,key in (('predicted_mask','pred'), ('colored_mask','colored'), ('overlay','overlay')):
                archive.writestr('{}/{}.png'.format(label,name), png_bytes(result[key]))
        archive.writestr('README.txt',
            'PathoSeg 5-class mask IDs: 0 tumor, 1 stroma, 2 immune, 3 necrosis, 4 other.\n'
            'These are predictions, not ground truth. Research demonstration only.\n')
    return buf.getvalue()
