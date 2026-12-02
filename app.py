"""PathoSeg web application entry point.

Run with: streamlit run app.py

This file intentionally only manages navigation. Each page lives in
pathoseg_ui/pages; the ML model, training worker and metrics remain independent
Python modules. This separation is the main point of the BMI 530 design.
"""
import streamlit as st

from pathoseg_ui.config import ensure_directories
from pathoseg_ui.pages import batch_processing, evaluation, fine_tuning, segmentation

# Configure the browser tab and use a wide layout for side-by-side image previews.
st.set_page_config(page_title='PathoSeg | Biomedical Segmentation',
                   page_icon='🔬', layout='wide')
# Create only the application output directories; this does not touch BCSS data.
ensure_directories()

# Shared, minimal styling for all four pages.
st.markdown('''<style>
.block-container {padding-top: 1.7rem; max-width: 1320px}
h1, h2, h3 {color: #153854}
.hero {padding: 16px 22px; background: #edf5fa; border-left: 5px solid #21658c;
       border-radius: 9px; margin-bottom: 1rem}
.tissue-chip {display:inline-block;padding:5px 10px;border-radius:8px;
              background:#f4f7fa;margin-right:7px;margin-bottom:7px;font-size:0.9rem}
</style>''', unsafe_allow_html=True)

# A small route table keeps the entry point independent of each page implementation.
PAGES = {
    'Segmentation': segmentation.render,
    'Fine-Tuning': fine_tuning.render,
    'Evaluation': evaluation.render,
    'Batch Processing': batch_processing.render,
}

st.sidebar.markdown('## 🔬 PathoSeg')
st.sidebar.caption('BCSS multiclass tissue segmentation')
# Changing this radio button selects one of the four workflows below.
page_name = st.sidebar.radio('Workflows', list(PAGES))
st.sidebar.divider()
st.sidebar.caption('ResNet18 U-Net · 5 tissue classes')
st.sidebar.caption('Teaching/research prototype — not for clinical decisions')

st.markdown('<div class="hero"><h2 style="margin:0">PathoSeg</h2>'
            '<div style="color:#365b72">Upload · Segment · Fine-tune · Evaluate · Export</div>'
            '</div>', unsafe_allow_html=True)
# Run only the selected workflow; page-level errors are displayed for debugging.
try:
    PAGES[page_name]()
except Exception as exc:
    # Keep a problem on one page from bringing down the entire demonstration.
    st.error('Page error: {}'.format(exc))
    with st.expander('Technical details'):
        import traceback
        st.code(traceback.format_exc())
