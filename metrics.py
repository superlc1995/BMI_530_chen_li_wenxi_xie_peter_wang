"""Pixel-wise multiclass metrics excluding ignore pixels."""
import numpy as np
import torch
from labels import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES

# Evaluation and confusion accumulation need no gradient tracking.
@torch.no_grad()
def update_confusion(confusion, pred, target):
    # Ignore unlabeled/excluded pixels so metrics reflect valid BCSS annotations.
    valid = (target != IGNORE_INDEX)
    t = target[valid].to(torch.int64)
    p = pred[valid].to(torch.int64)
    if t.numel():
        # Encode ground-truth/predicted pairs into the 5 x 5 confusion matrix.
        bins = torch.bincount(t * NUM_CLASSES + p, minlength=NUM_CLASSES**2)
        confusion += bins.reshape(NUM_CLASSES, NUM_CLASSES).cpu()
    return confusion


def compute_metrics(confusion):
    # Work in floating point for Dice and IoU divisions.
    mat = confusion.detach().cpu().numpy().astype(np.float64)
    # Rows count ground-truth pixels; columns count predicted pixels.
    true_count = mat.sum(axis=1)
    pred_count = mat.sum(axis=0)
    tp = mat.diagonal()
    out = {}
    dice_values, iou_values = [], []
    for k, name in enumerate(CLASS_NAMES):
        # Do not penalize a class that is entirely absent from ground truth.
        if true_count[k] == 0:  # absent from GT; omit from macro-average
            d = iou = None
        else:
            # Dice = 2TP / (GT positives + predicted positives).
            d = float((2 * tp[k]) / (true_count[k] + pred_count[k]))
            # IoU = TP / (TP + FP + FN) for this tissue class.
            iou = float(tp[k] / (true_count[k] + pred_count[k] - tp[k]))
            dice_values.append(d)
            iou_values.append(iou)
        out[name] = {'dice': d, 'iou': iou, 'support_pixels': int(true_count[k])}
    # Macro-average over classes present in the test ground truth.
    out['mean_dice'] = float(np.mean(dice_values)) if dice_values else None
    out['mean_iou'] = float(np.mean(iou_values)) if iou_values else None
    return out
