"""Page 4: Segment an unlabeled ZIP and download predicted masks/overlays."""
import streamlit as st

from app_services import batch_segmentation_zip, device_for_run
from pathoseg_ui.widgets import checkpoint_selector, get_model
from upload_utils import load_image_zip


# Streamlit page 4: run inference on an unlabeled collection of images.
def render():
    st.header('Batch segmentation and export')
    st.write('Upload up to 100 pathology patches; download a ZIP of predictions.')
    checkpoint = checkpoint_selector('batch_checkpoint')
    # Batch ZIP contains image files only; training masks are unnecessary.
    upload = st.file_uploader('ZIP of PNG/JPEG/TIFF images', type='zip', key='batch_zip')

    # All images use the same checkpoint for a consistent batch.
    if st.button('Run batch segmentation',
                 disabled=(checkpoint is None or upload is None), type='primary'):
        try:
            with st.spinner('Generating segmentation masks and overlays...'):
                images = load_image_zip(upload.getvalue())
                device = device_for_run()
                model = get_model(checkpoint, device)
                # Keep the resulting ZIP in browser session state for later download.
                st.session_state.batch_result = batch_segmentation_zip(images, model, device)
                st.session_state.batch_count = len(images)
        except Exception as exc:
            st.error('Batch segmentation failed: {}'.format(exc))

    if st.session_state.get('batch_result') is not None:
        st.success('Processed {} image(s)'.format(st.session_state.batch_count))
        st.download_button('Download ZIP: masks and overlays',
                           st.session_state.batch_result,
                           'PathoSeg_batch_results.zip', 'application/zip')
