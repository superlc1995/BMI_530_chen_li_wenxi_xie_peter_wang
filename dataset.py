from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from preprocessing import image_to_tensor

# PyTorch dataset: every input PNG must have a same-named pixel-label PNG.
class PatchDataset(Dataset):
    def __init__(self, root, split):
        self.root = Path(root) / split
        # A stable file order keeps data loading reproducible during evaluation.
        self.samples = sorted((self.root / 'images').glob('*.png'))
        if not self.samples:
            raise ValueError(f'No patches found under {self.root / "images"}. Run prepare_bcss.py first.')
        for path in self.samples:
            if not (self.root / 'masks' / path.name).exists():
                raise FileNotFoundError(f'Label missing for {path.name}')

    # PyTorch DataLoader queries this to determine the number of patches.
    def __len__(self):
        return len(self.samples)

    # Return an ImageNet-normalized RGB tensor and a 2D integer mask.
    def __getitem__(self, index):
        path = self.samples[index]
        # Convert source image to standard three-channel RGB (shape H x W x 3).
        rgb = np.asarray(Image.open(path).convert('RGB'), dtype=np.uint8).copy()
        # Mask values are tissue class IDs, not RGB colors.
        mask = np.asarray(Image.open(self.root / 'masks' / path.name), dtype=np.uint8).copy()
        # Reject mislabeled or mismatched image/mask pairs before training.
        if mask.shape != rgb.shape[:2]:
            raise ValueError(f'Shape mismatch for {path}')
        # Use identical preprocessing here and in single-image inference.
        x = image_to_tensor(rgb)
        y = torch.from_numpy(mask.astype(np.int64))
        return x, y
