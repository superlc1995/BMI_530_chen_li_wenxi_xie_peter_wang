"""Evaluate two ResNet18 U-Net checkpoints on exactly the same held-out patches."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from dataset import PatchDataset
from labels import CLASS_NAMES, NUM_CLASSES
from model import ResNet18UNet
from train import evaluate


# Load each checkpoint with its class/architecture checks before scoring.
def score_checkpoint(path: Path, loader, device):
    checkpoint = torch.load(path, map_location='cpu')
    if checkpoint.get('class_names') != CLASS_NAMES:
        raise ValueError(f'Class mapping mismatch: {path}')
    if checkpoint.get('architecture') != 'ResNet18UNet':
        raise ValueError(f'Architecture mismatch: {path}')
    model = ResNet18UNet(num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint['model'])
    return evaluate(model.to(device), loader, device)


# Report after-minus-before Dice and IoU; positive means a higher score.
def compare(before, after):
    """Report changes only when both values are defined."""
    keys = ['mean_dice', 'mean_iou']
    delta = {}
    for key in keys:
        a, b = before[key], after[key]
        delta[key] = None if a is None or b is None else round(b - a, 6)
    for name in CLASS_NAMES:
        delta[name] = {
            metric: (None if before[name][metric] is None or after[name][metric] is None
                     else round(after[name][metric] - before[name][metric], 6))
            for metric in ('dice', 'iou')
        }
    return delta


# Reuse the *same* test DataLoader for both models to ensure a fair comparison.
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--before', type=Path, required=True)
    p.add_argument('--after', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('runs/comparison.json'))
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--cpu', action='store_true')
    args = p.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    # No shuffle or training; the held-out test examples stay fixed.
    loader = DataLoader(PatchDataset(args.data, 'test'), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.num_workers)
    before = score_checkpoint(args.before, loader, device)
    after = score_checkpoint(args.after, loader, device)
    # Include checkpoint paths and metrics for a reproducible comparison report.
    result = {'test_images': len(loader.dataset), 'before_checkpoint': str(args.before),
              'after_checkpoint': str(args.after), 'before': before, 'after': after,
              'delta_after_minus_before': compare(before, after)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f'Test patches: {len(loader.dataset)}')
    print('Before mean Dice / IoU:', before['mean_dice'], before['mean_iou'])
    print('After mean Dice / IoU:', after['mean_dice'], after['mean_iou'])
    print('Change:', result['delta_after_minus_before']['mean_dice'],
          result['delta_after_minus_before']['mean_iou'])
    print('Details:', args.out)


if __name__ == '__main__':
    main()
