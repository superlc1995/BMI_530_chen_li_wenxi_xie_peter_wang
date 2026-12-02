"""Explicit five-class tissue grouping for original BCSS masks.

Output IDs: 0=tumor, 1=stroma, 2=immune, 3=necrosis, 4=other.
255 means ignore (outside ROI, excluded, or undetermined).
This is a project-specific grouping, NOT the original benchmark label taxonomy.
"""
import numpy as np

# Class index is consistent across training, evaluation, and display.
CLASS_NAMES = ["tumor", "stroma", "immune", "necrosis", "other"]
# Pixels with this value do not contribute to the segmentation loss or metrics.
IGNORE_INDEX = 255
NUM_CLASSES = len(CLASS_NAMES)
# Indexed by original BCSS label 0..21.
# Map 22 original BCSS codes into five project classes; 255 means ignore.
BCSS_TO_GROUP = np.array([
    255, #  0 outside_roi
      0, #  1 tumor
      1, #  2 stroma
      2, #  3 lymphocytic_infiltrate
      3, #  4 necrosis_or_debris
      4, #  5 glandular_secretions
      4, #  6 blood
    255, #  7 exclude
      4, #  8 metaplasia_NOS
      4, #  9 fat
      2, # 10 plasma_cells
      2, # 11 other_immune_infiltrate
      4, # 12 mucoid_material
      4, # 13 normal_acinus_or_duct
      4, # 14 lymphatics
    255, # 15 undetermined
      4, # 16 nerve
      4, # 17 skin_adnexa
      4, # 18 blood_vessel
      4, # 19 angioinvasion
      0, # 20 dcis (project decision: grouped with tumor)
      4, # 21 other
], dtype=np.uint8)
# RGB visualization palette: tumor, stroma, immune, necrosis, other.
# Colors are only for visualization; saved class-ID masks remain single-channel.
PALETTE = np.array([
    [230,  57,  70], [ 65, 133, 191], [ 44, 172, 112],
    [243, 155,  55], [156, 115, 197],
], dtype=np.uint8)


def group_bcss_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a *single-channel integer class-ID mask* to grouped IDs."""
    # Input must be a 2D map of original BCSS class IDs, not a colored overlay.
    arr = np.asarray(mask)
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"Expected HxW integer class-ID mask, got {arr.shape}/{arr.dtype}")
    if arr.size == 0 or int(arr.min()) < 0 or int(arr.max()) > 21:
        raise ValueError("BCSS mask contains invalid codes (expected 0..21)")
    # Vectorized lookup converts every original pixel to a grouped class index.
    return BCSS_TO_GROUP[arr]
