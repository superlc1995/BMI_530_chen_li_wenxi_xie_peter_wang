"""Validated ZIP ingestion for PathoSeg. Never extract ZIP members by their paths."""
import io
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, UnidentifiedImageError

from labels import IGNORE_INDEX, NUM_CLASSES, group_bcss_mask

# Images can be JPEG/PNG/TIFF; masks must remain lossless integer IDs.
IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.tif', '.tiff'}
MASK_SUFFIXES = {'.png', '.tif', '.tiff'}  # no lossy JPEG masks
MAX_FILES = 500
MAX_UNCOMPRESSED = 600 * 1024 * 1024
MAX_SINGLE_FILE = 30 * 1024 * 1024
MAX_PIXELS = 1536 * 1536


# Decode a ZIP member only after validating file-size and image-size limits.
def _read_image_bytes(data, kind):
    if len(data) > MAX_SINGLE_FILE:
        raise ValueError('{} file exceeds 30 MB'.format(kind))
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            if im.width * im.height > MAX_PIXELS:
                raise ValueError('{} image exceeds the 1536x1536 safety limit'.format(kind))
            # Do not accept colorized mask previews as training labels.
            if kind == 'mask':
                if im.mode not in ('L', 'P', '1', 'I', 'I;16', 'I;16B'):
                    raise ValueError('Masks must be single-channel integer IDs, not RGB/color overlays')
                arr = np.array(im)
            else:
                arr = np.array(im.convert('RGB'), dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('Invalid {} image file: {}'.format(kind, exc))
    return arr


# Accept either original BCSS IDs or our grouped five-class IDs.
def normalize_mask(mask, encoding):
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError('Expected single-channel integer mask')
    # Only original BCSS masks need remapping via labels.py.
    if encoding == 'bcss':
        return group_bcss_mask(mask)
    if encoding != 'grouped':
        raise ValueError('Unknown label format: {}'.format(encoding))
    if mask.size == 0:
        raise ValueError('Empty mask')
    values = set(np.unique(mask).tolist())
    valid = set(range(NUM_CLASSES)) | {IGNORE_INDEX}
    if not values <= valid:
        raise ValueError('Grouped masks must contain only class IDs 0..4 or ignore=255; got {}'.format(sorted(values)[:12]))
    return mask.astype(np.uint8)


# Inspect ZIP metadata without extracting arbitrary paths to disk.
def _zip_entries(archive, paired):
    by_type = {'images': {}, 'masks': {}}
    total = 0
    files = 0
    # Reject oversized archives and suspicious paths before opening image bytes.
    for item in archive.infolist():
        if item.is_dir():
            continue
        files += 1
        if files > MAX_FILES:
            raise ValueError('ZIP contains too many files (limit {})'.format(MAX_FILES))
        total += item.file_size
        if total > MAX_UNCOMPRESSED or item.file_size > MAX_SINGLE_FILE:
            raise ValueError('ZIP expands beyond the upload limit')
        # Reject path traversal, absolute paths, and symlinks; never trust ZIP names.
        path = PurePosixPath(item.filename.replace('\\', '/'))
        if path.is_absolute() or '..' in path.parts or not path.parts:
            raise ValueError('Unsafe ZIP path: {}'.format(item.filename))
        # Reject symlinks that could point outside the application dataset folder.
        if item.create_system == 3 and (item.external_attr >> 16) & 0o170000 == 0o120000:
            raise ValueError('Symlinks are not allowed in ZIP uploads')
        suffix = path.suffix.lower()
        if '__MACOSX' in path.parts or path.name.startswith('.'):
            continue
        if paired:
            kind = next((x for x in ('images', 'masks') if x in path.parts[:-1]), None)
            if kind is None:
                continue
            allowed = IMAGE_SUFFIXES if kind == 'images' else MASK_SUFFIXES
        else:
            kind = 'images'
            allowed = IMAGE_SUFFIXES
        if suffix not in allowed:
            continue
        stem = path.stem
        if not re.match(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,110}$', stem):
            raise ValueError('Unsafe or overly long filename: {}'.format(path.name))
        # Each image/mask ID must be unique within its folder.
        if stem in by_type[kind]:
            raise ValueError('Duplicate {} identifier {}'.format(kind, stem))
        by_type[kind][stem] = item
    return by_type


# Validate and normalize paired images/masks, then save a standard train/test split.
def ingest_paired_zip(content, root, split='train', encoding='grouped', exact_size=512):
    """Write validated image/mask pairs as PNG into root/split/{images,masks}.

    Uses app-controlled filenames and an atomic directory replacement. Returns count.
    Default training/test patch size is 512x512 to enable standard batching.
    """
    root = Path(root)
    destination = root / split
    if destination.exists():
        raise FileExistsError('Dataset directory already exists: {}'.format(destination))
    root.mkdir(parents=True, exist_ok=True)
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except (zipfile.BadZipFile, TypeError) as exc:
        raise ValueError('Expected a valid ZIP archive: {}'.format(exc))
    with archive:
        entries = _zip_entries(archive, paired=True)
        image_ids = set(entries['images'])
        mask_ids = set(entries['masks'])
        if not image_ids:
            raise ValueError('ZIP must include images/ and masks/ directories')
        if image_ids != mask_ids:
            raise ValueError('Image/mask identifiers do not match: missing masks {}, missing images {}'.format(
                sorted(image_ids-mask_ids)[:8], sorted(mask_ids-image_ids)[:8]))
        # Write into a temporary folder first; a failed upload leaves no half-ready dataset.
        with tempfile.TemporaryDirectory(prefix='.incoming_', dir=str(root)) as folder:
            base = Path(folder) / 'split'
            (base/'images').mkdir(parents=True)
            (base/'masks').mkdir()
            # Match image to mask by filename stem and verify dimensions and label IDs.
            for stem in sorted(image_ids):
                rgb = _read_image_bytes(archive.read(entries['images'][stem]), 'image')
                mask = _read_image_bytes(archive.read(entries['masks'][stem]), 'mask')
                if rgb.shape[:2] != mask.shape:
                    raise ValueError('Image/mask dimension mismatch: {}'.format(stem))
                if exact_size is not None and rgb.shape[:2] != (exact_size, exact_size):
                    raise ValueError('Expected {}x{} patches; {} has shape {}'.format(
                        exact_size, exact_size, stem, rgb.shape[:2]))
                mask = normalize_mask(mask, encoding)
                if not np.any(mask != IGNORE_INDEX):
                    raise ValueError('Mask for {} contains no valid labeled pixels'.format(stem))
                Image.fromarray(rgb, mode='RGB').save(base/'images'/(stem+'.png'))
                Image.fromarray(mask, mode='L').save(base/'masks'/(stem+'.png'))
            # Publish the fully validated dataset to the final location in one operation.
            os.replace(str(base), str(destination))
    return len(image_ids)


# Batch inference accepts images only—no masks are required.
def load_image_zip(content, max_images=100):
    """Decode an inference-only ZIP in memory. No writes or untrusted filenames."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except (zipfile.BadZipFile, TypeError) as exc:
        raise ValueError('Expected ZIP: {}'.format(exc))
    images = []
    with archive:
        entries = _zip_entries(archive, paired=False)['images']
        if not entries:
            raise ValueError('ZIP must contain PNG/JPEG/TIFF images')
        if len(entries) > max_images:
            raise ValueError('Batch limit: {} images'.format(max_images))
        for name, info in sorted(entries.items()):
            images.append((name, _read_image_bytes(archive.read(info), 'image')))
    return images


# Hash image bytes to catch exact duplication across train/validation/test uploads.
def exact_image_overlap(dir_a, dir_b):
    """Detect identical input images between sets; does NOT prove patient-level separation."""
    import hashlib
    def digests(folder):
        result = set()
        for path in (Path(folder)/'images').glob('*.png'):
            result.add(hashlib.sha256(path.read_bytes()).digest())
        return result
    return len(digests(dir_a) & digests(dir_b))


# Show the number of paired PNG patches on the GUI.
def pairs_count(data_root, split):
    return len(list((Path(data_root)/split/'images').glob('*.png')))
