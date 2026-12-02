"""Identical RGB preprocessing for training and inference."""
import numpy as np
import torch

# ResNet18 pretrained on ImageNet expects normalized RGB channels.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def image_to_tensor(rgb):
    """uint8 RGB HxWx3 -> ImageNet-normalized float tensor 3xHxW."""
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
        raise ValueError(f'Expected uint8 RGB HxWx3, got {arr.shape}/{arr.dtype}')
    # Transform H x W x 3 uint8 (0..255) into C x H x W float (0..1).
    tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div(255.0)
    # Apply the same mean/std at train time and inference time.
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD
