"""Reusable small Streamlit widgets and display helpers.

No dataset is changed in this module; it handles GUI input and visualization.
"""
import io
import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from app_services import get_checkpoints, load_model
from labels import CLASS_NAMES, PALETTE


# Show checkpoints saved in runs/ or app_data/jobs/.
def checkpoint_selector(key, multiple=False):
    """Return selected trusted local checkpoint path(s)."""
    checkpoints = get_checkpoints()
    if not checkpoints:
        st.warning('No checkpoint found. Copy your checkpoints into runs/initial20/best.pt or runs/live100/best.pt.')
        return [] if multiple else None
    names = list(checkpoints)
    if multiple:
        selected = st.multiselect('Select checkpoint(s)', names,
                                  default=names[:min(2, len(names))], key=key)
        return [checkpoints[name] for name in selected]
    selected = st.selectbox('Model checkpoint', names, key=key)
    return checkpoints[selected]


# Cache loaded model weights to avoid reloading the GPU checkpoint on every rerun.
@st.cache_resource(show_spinner=False)
def _cached_model(filename, modified_at, device_name):
    """Cache checkpoint loads; modification time invalidates stale models."""
    return load_model(Path(filename), torch.device(device_name))


# Use the checkpoint modification time to invalidate stale cached weights.
def get_model(checkpoint, device):
    return _cached_model(str(checkpoint), os.path.getmtime(str(checkpoint)), str(device))


# Decode a browser-uploaded H&E image into RGB while enforcing size limits.
def read_uploaded_image(upload):
    """Decode one RGB patch and enforce the GUI safety limits."""
    raw = upload.getvalue()
    if len(raw) > 30 * 1024 * 1024:
        raise ValueError('Image upload exceeds 30 MB')
    with Image.open(io.BytesIO(raw)) as im:
        if im.width * im.height > 1536 * 1536:
            raise ValueError('Only patches up to 1536×1536 are supported (not whole-slide images)')
        im.load()
        return np.array(im.convert('RGB'), dtype=np.uint8)


# Use one color legend across inference, overlays, and batch outputs.
def tissue_legend():
    """Five tissue labels with colors shared with labels.py."""
    html = ''.join(
        '<span class="tissue-chip"><span style="color:rgb({},{},{});font-weight:bold">●</span> {}</span>'.format(
            int(color[0]), int(color[1]), int(color[2]), label.title())
        for label, color in zip(CLASS_NAMES, PALETTE)
    )
    st.markdown(html, unsafe_allow_html=True)


# Three parallel columns show the input, class-color mask, and blended overlay.
def display_segmentation(result):
    """Show RGB input, predicted mask and overlay in a single row."""
    col1, col2, col3 = st.columns(3)
    col1.image(result['rgb'], caption='Original H&E image', use_column_width=True)
    col2.image(result['colored'], caption='Predicted tissue mask', use_column_width=True)
    col3.image(result['overlay'], caption='Predicted mask overlay', use_column_width=True)
    tissue_legend()


# Display undefined metrics as N/A rather than an incorrect zero.
def format_score(value):
    return 'N/A' if value is None else '{:.4f}'.format(value)
