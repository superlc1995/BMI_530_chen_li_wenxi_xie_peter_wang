"""Preloaded BCSS demo data and train/test separation checks."""
from pathlib import Path

from upload_utils import exact_image_overlap, pairs_count
from pathoseg_ui.config import DEMO_ROOT, JOBS


# Allow the GUI to reuse locally prepared BCSS patches when present.
def local_split_valid(split):
    return (DEMO_ROOT / split / 'images').is_dir() and \
           (DEMO_ROOT / split / 'masks').is_dir() and pairs_count(DEMO_ROOT, split) > 0


# Include both the prepared demo train split and training ZIPs from prior jobs.
def known_training_folders():
    """Find local demonstration training data and training ZIPs from past jobs."""
    folders = []
    if local_split_valid('train'):
        folders.append(DEMO_ROOT / 'train')
    for train_folder in JOBS.glob('*/dataset/train'):
        if (train_folder / 'images').is_dir():
            folders.append(train_folder)
    return folders


# Block a test upload if an identical PNG has already appeared in known training data.
def check_test_overlap(test_folder):
    """Reject byte-identical test/train images; this is not a patient ID check."""
    # This is an exact file check, not a substitute for patient-level split metadata.
    number = sum(exact_image_overlap(folder, test_folder)
                 for folder in known_training_folders())
    if number:
        raise ValueError('TEST DATA LEAKAGE: {} matching train/test images'.format(number))
    return 0
