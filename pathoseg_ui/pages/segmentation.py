"""Page 1: Segment one pathology patch and download prediction images."""
import numpy as np
import streamlit as st

from app_services import device_for_run, png_bytes, predict_array
from labels import CLASS_NAMES
from pathoseg_ui.widgets import (checkpoint_selector, display_segmentation,
                                 get_model, read_uploaded_image)


# Streamlit page 1: predict a tissue-class mask for one uploaded image.
def render():
    st.header('Single-image segmentation')
    st.write('Upload an H&E patch, run ResNet18 U-Net, and view the colored mask and overlay.')

    # The researcher chooses which previously trained model to use.
    checkpoint = checkpoint_selector('single_checkpoint')
    upload = st.file_uploader('Upload RGB pathology patch',
                              type=['png', 'jpg', 'jpeg', 'tif', 'tiff'], key='single_image')

    # Inference runs only when the button is clicked and required inputs exist.
    if st.button('Run segmentation', disabled=(upload is None or checkpoint is None),
                 type='primary'):
        try:
            with st.spinner('Running model inference...'):
                rgb = read_uploaded_image(upload)
                device = device_for_run()
                model = get_model(checkpoint, device)
                # Save the prediction so Streamlit reruns do not lose the displayed images.
                st.session_state.single_result = predict_array(model, rgb, device)
                st.session_state.single_checkpoint_name = str(checkpoint)
        except Exception as exc:
            st.error('Inference failed: {}'.format(exc))

    # Only render results after a successful inference.
    result = st.session_state.get('single_result')
    if result is None:
        return

    st.caption('Displayed prediction from checkpoint: {}'.format(
        st.session_state.get('single_checkpoint_name', 'unknown')))
    display_segmentation(result)
    # These are proportions of *predicted* pixels, not segmentation accuracy.
    counts = np.bincount(result['pred'].ravel(), minlength=len(CLASS_NAMES))
    st.table([{'Class': label.title(), 'Pixels': int(counts[index]),
               'Fraction': '{:.1f}%'.format(100 * counts[index] / max(1, counts.sum()))}
              for index, label in enumerate(CLASS_NAMES)])
    # Provide lossless IDs for analysis, and an RGB overlay for visualization.
    st.download_button('Download class-ID mask (.png)', png_bytes(result['pred']),
                       'predicted_mask.png', 'image/png')
    st.download_button('Download overlay (.png)', png_bytes(result['overlay']),
                       'overlay.png', 'image/png')
