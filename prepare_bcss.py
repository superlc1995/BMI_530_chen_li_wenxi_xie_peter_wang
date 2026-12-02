"""Download BCSS HF mirror and make leak-resistant 512x512 training patches.

Usage: python prepare_bcss.py --out data/bcss --patch-size 512 --seed 42
The source dataset is ~4.9 GB and downloads separately on the user's machine.
"""
from __future__ import annotations
import argparse
import csv
import json
import random
import shutil
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from labels import IGNORE_INDEX, group_bcss_mask, CLASS_NAMES


# Split by patient BEFORE extracting patches to avoid train/test patient leakage.
def split_patients(patient_ids, seed=42, val_frac=0.15, test_frac=0.15):
    patients = sorted(set(str(p) for p in patient_ids))
    if len(patients) < 3:
        raise ValueError("Need at least 3 patients for train/val/test patient-disjoint splits")
    rng = random.Random(seed)
    # Shuffling with a fixed seed makes the split reproducible.
    rng.shuffle(patients)
    n_val = max(1, round(len(patients) * val_frac))
    n_test = max(1, round(len(patients) * test_frac))
    if n_val + n_test >= len(patients):
        raise ValueError("Too few patients for requested splits")
    out = {p: 'val' for p in patients[:n_val]}
    out.update({p: 'test' for p in patients[n_val:n_val + n_test]})
    out.update({p: 'train' for p in patients[n_val + n_test:]})
    return out


# Tile a variable-size annotated region into fixed-size image/mask pairs.
def roi_to_patches(rgb, labels, patch_size, stride, min_valid_fraction):
    """Return (x,y,image,mask) patches; pad edge patches; never interpolate IDs."""
    h, w = labels.shape
    if rgb.shape[:2] != (h, w):
        raise ValueError(f"Image/mask size mismatch: {rgb.shape} vs {labels.shape}")
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            image_crop = rgb[y:y + patch_size, x:x + patch_size]
            mask_crop = labels[y:y + patch_size, x:x + patch_size]
            # Skip patches with too few annotated (non-ignore) pixels.
            valid = np.mean(mask_crop != IGNORE_INDEX)
            if valid < min_valid_fraction:
                continue
            # Pad edge tiles with white RGB pixels; the corresponding mask uses ignore=255.
            image_patch = np.full((patch_size, patch_size, 3), 255, dtype=np.uint8)
            mask_patch = np.full((patch_size, patch_size), IGNORE_INDEX, dtype=np.uint8)
            ch, cw = mask_crop.shape
            image_patch[:ch, :cw] = image_crop
            mask_patch[:ch, :cw] = mask_crop
            yield x, y, image_patch, mask_patch


# Create reproducible patch subsets and a manifest for the class demonstration.
def prepare_rows(rows, out: Path, patch_size=512, stride=512, seed=42,
                 min_valid_fraction=0.10, max_train_patches=None,
                 max_val_patches=None, max_test_patches=None,
                 init_patches=None):
    """Create a patient-disjoint demo. If capped, sample patches over all ROIs.

    The initial training subset is copied from the capped training split:
    init/images and init/masks contain a *subset* of train, never validation/test.
    """
    out = Path(out)
    # Optional caps keep training to 100 patches, validation to 20, and test to 50.
    caps = {'train': max_train_patches, 'val': max_val_patches,
            'test': max_test_patches}
    if any(c is not None and c < 1 for c in caps.values()):
        raise ValueError('Patch caps must be positive integers')
    if init_patches is not None and (init_patches < 1 or max_train_patches is None):
        raise ValueError('init_patches requires max_train_patches and must be >=1')
    if init_patches is not None and init_patches > max_train_patches:
        raise ValueError('Initial subset cannot exceed max_train_patches')
    # Do not mix a new patch subset with stale files from a previous run.
    # Fail rather than overwrite a previously prepared dataset.
    if (out / 'manifest.csv').exists() or any(out.glob('*/images/*.png')):
        raise FileExistsError(f'{out} already contains prepared patches; choose a new --out directory')
    out.mkdir(parents=True, exist_ok=True)

    # Metadata must be read before tiling to prevent train/test leakage.
    # On Hugging Face Dataset objects, request metadata columns directly;
    # iterating rows here would decode every large image twice.
    # Use image metadata to assign patient-disjoint splits without decoding whole images.
    if hasattr(rows, 'column_names') and {'patient_id', 'image_id'} <= set(rows.column_names):
        metadata = list(zip(map(str, rows['patient_id']), map(str, rows['image_id'])))
    else:
        metadata = [(str(row['patient_id']), str(row['image_id'])) for row in rows]
    mapping = split_patients([patient for patient, _ in metadata], seed=seed)
    eligible = Counter()
    counts = Counter()
    records = []
    sampled = {split: [] for split in caps}
    rng = {split: random.Random(seed + {'train': 11, 'val': 13, 'test': 17}[split])
           for split in caps}

    # Write both images and grouped label-ID masks using identical filenames.
    def write_patch(item):
        rec, rgb_patch, mask_patch = item
        split, patch_id = rec['split'], rec['patch_id']
        image_dir = out / split / 'images'
        mask_dir = out / split / 'masks'
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb_patch, mode='RGB').save(image_dir / (patch_id + '.png'))
        Image.fromarray(mask_patch, mode='L').save(mask_dir / (patch_id + '.png'))
        records.append(rec)
        counts[split] += 1

    # Read each source region, convert its mask, and tile it into patches.
    for idx, row in enumerate(rows):
        patient, image_id = metadata[idx]
        split = mapping[patient]
        image = np.asarray(row['image'].convert('RGB'), dtype=np.uint8)
        raw_mask = row['mask']
        if raw_mask.mode not in ('L', 'P', 'I', 'I;16'):
            raise ValueError(f'Expected indexed mask, got {raw_mask.mode} for {image_id}')
        # Replace original BCSS codes with our five project classes.
        grouped_mask = group_bcss_mask(np.asarray(raw_mask))
        for x, y, image_patch, mask_patch in roi_to_patches(
            image, grouped_mask, patch_size, stride, min_valid_fraction
        ):
            patch_id = f'roi{idx:04d}_x{x:05d}_y{y:05d}'
            rec = {'patch_id': patch_id, 'split': split, 'patient_id': patient,
                   'image_id': image_id, 'x': x, 'y': y}
            item = (rec, image_patch, mask_patch)
            eligible[split] += 1
            cap = caps[split]
            if cap is None:
                write_patch(item)
            # Keep at most the requested number of patches per data partition.
            elif len(sampled[split]) < cap:
                sampled[split].append(item)
            else:
                # Reservoir sampling: unlike taking the first N tiles, this
                # gives every eligible tile a chance to be selected.
                j = rng[split].randrange(eligible[split])
                if j < cap:
                    sampled[split][j] = item
        if (idx + 1) % 10 == 0:
            print(f'Processed {idx+1}/{len(rows)} ROIs, eligible: {dict(eligible)}', flush=True)

    # Flush sampled patches to disk after visiting all source regions.
    for split, cap in caps.items():
        if cap is not None:
            for item in sorted(sampled[split], key=lambda v: v[0]['patch_id']):
                write_patch(item)
    if any(counts[s] == 0 for s in caps):
        raise ValueError(f'Some partition has no valid patches: {dict(counts)}')
    if any(caps[s] is not None and counts[s] < caps[s] for s in caps):
        raise ValueError(f'Not enough eligible patches for requested caps: {dict(counts)}')

    init_ids = []
    # Make the 20-patch initialization set a subset of the original train set.
    if init_patches is not None:
        initial_rng = random.Random(seed + 23)
        train_records = [r for r in records if r['split'] == 'train']
        init_ids = sorted(r['patch_id'] for r in initial_rng.sample(train_records, init_patches))
        for patch_id in init_ids:
            name = patch_id + '.png'
            for kind in ('images', 'masks'):
                dest = out / 'init' / kind
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(out / 'train' / kind / name, dest / name)
        (out / 'init_patch_ids.txt').write_text('\n'.join(init_ids) + '\n')

    fieldnames = ['patch_id', 'split', 'patient_id', 'image_id', 'x', 'y']
    with (out / 'manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(records, key=lambda r: (r['split'], r['patch_id'])))
    summary = {
        'source': 'MedOtter/BCSS', 'seed': seed, 'patch_size': patch_size,
        'stride': stride, 'min_valid_fraction': min_valid_fraction,
        'counts': {s: counts[s] for s in caps},
        'eligible_patches': {s: eligible[s] for s in caps},
        'initial_training_patches': len(init_ids),
        'initial_training_is_subset_of_train': bool(init_ids),
        'num_patients': len(mapping),
        'patients_per_split': dict(Counter(mapping.values())),
        'classes': CLASS_NAMES, 'ignore_id': IGNORE_INDEX,
        'label_mapping': 'See labels.py; project-specific grouping, not original benchmark',
    }
    # Summarize patient counts, class mapping, and subset sizes.
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    return summary

# Download the BCSS mirror and convert it into the file structure expected by the app.
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('data/bcss'))
    p.add_argument('--patch-size', type=int, default=512)
    p.add_argument('--stride', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--min-valid-fraction', type=float, default=0.10)
    p.add_argument('--max-train-patches', type=int, default=None)
    p.add_argument('--max-val-patches', type=int, default=None)
    p.add_argument('--max-test-patches', type=int, default=None)
    p.add_argument('--init-patches', type=int, default=None)
    args = p.parse_args()
    if args.patch_size <= 0 or not (1 <= args.stride <= args.patch_size):
        p.error('Need patch-size>0 and 1<=stride<=patch-size')
    if not 0.0 <= args.min_valid_fraction <= 1.0:
        p.error('min-valid-fraction must be in [0,1]')
    from datasets import load_dataset
    print('Loading ~4.9 GB BCSS mirror. This may take a while on first use...', flush=True)
    ds = load_dataset('MedOtter/BCSS', split='train')
    result = prepare_rows(ds, args.out, args.patch_size, args.stride,
                          args.seed, args.min_valid_fraction,
                          args.max_train_patches, args.max_val_patches,
                          args.max_test_patches, args.init_patches)
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
