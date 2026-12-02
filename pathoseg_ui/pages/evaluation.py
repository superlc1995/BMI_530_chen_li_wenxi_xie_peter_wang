"""Page 3: Evaluate checkpoints on an independent labeled test set."""
import json
from pathlib import Path

import streamlit as st

from app_services import (PROJECT_ROOT, csv_bytes, device_for_run,
                          evaluate_checkpoint, result_rows)
from labels import CLASS_NAMES
from pathoseg_ui.config import DEMO_ROOT, EVALS, new_id
from pathoseg_ui.data_sources import check_test_overlap, local_split_valid
from pathoseg_ui.widgets import checkpoint_selector, format_score, get_model
from upload_utils import ingest_paired_zip, pairs_count


# Evaluate all selected models against exactly the same held-out examples.
def _run_evaluation(checkpoints, data_source, uploaded, encoding, batch):
    """Persist results for two models evaluated on exactly the same examples."""
    # Persist every evaluation as its own reproducible results folder.
    output_dir = EVALS / new_id('test')
    output_dir.mkdir(parents=True, exist_ok=False)
    test_root = DEMO_ROOT
    # Uploaded test masks are ingested separately from the train dataset.
    if data_source == 'upload':
        test_root = output_dir / 'dataset'
        ingest_paired_zip(uploaded.getvalue(), test_root, 'test', encoding)

    # Block exact image overlap with known training sets before computing test scores.
    check_test_overlap(test_root / 'test')
    device = device_for_run()
    scores = {}
    # Do not update weights: this page only performs segmentation and scoring.
    for checkpoint in checkpoints:
        model = get_model(checkpoint, device)
        scores[str(checkpoint.relative_to(PROJECT_ROOT))] = evaluate_checkpoint(
            model, test_root, 'test', device, batch)

    # Save exact checkpoint keys and source dataset with results.
    report = {'test_count': pairs_count(test_root, 'test'),
              'checkpoints': scores, 'test_source': str(test_root),
              'note': 'Held-out test set. PathoSeg-specific five-class mapping.'}
    (output_dir / 'results.json').write_text(json.dumps(report, indent=2))
    rows = []
    for checkpoint_name, metrics in scores.items():
        rows.append({'checkpoint': checkpoint_name, 'class': 'MEAN',
                     'dice': metrics.get('mean_dice'), 'iou': metrics.get('mean_iou'),
                     'support_pixels': ''})
        for item in result_rows(metrics):
            rows.append({'checkpoint': checkpoint_name, 'class': item['tissue'],
                         'dice': item['dice'], 'iou': item['iou'],
                         'support_pixels': item['support_pixels']})
    (output_dir / 'metrics.csv').write_bytes(csv_bytes(rows))
    return output_dir


# Display macro Dice/IoU, per-class scores, and downloadable CSV/JSON.
def _show_results(folder):
    report_file = folder / 'results.json'
    if not report_file.exists():
        return
    report = json.loads(report_file.read_text())
    st.subheader('Results for {} test patches'.format(report['test_count']))
    summary = []
    for name, metrics in report['checkpoints'].items():
        summary.append({'Checkpoint': name, 'Mean Dice': format_score(metrics['mean_dice']),
                        'Mean IoU': format_score(metrics['mean_iou'])})
    st.table(summary)

    with st.expander('Per-class results'):
        st.table([{'Checkpoint': name, 'Tissue': label.title(),
                   'Dice': format_score(metrics[label]['dice']),
                   'IoU': format_score(metrics[label]['iou']),
                   'GT pixels': metrics[label]['support_pixels']}
                  for name, metrics in report['checkpoints'].items()
                  for label in CLASS_NAMES])

    # Show the score difference only when exactly two models were selected.
    if len(summary) == 2:
        before, after = list(report['checkpoints'].values())
        if before.get('mean_dice') is not None and after.get('mean_dice') is not None:
            st.metric('Mean Dice change (second minus first)',
                      '{:+.4f}'.format(after['mean_dice'] - before['mean_dice']))
    st.download_button('Download metrics CSV', (folder / 'metrics.csv').read_bytes(),
                       'pathoseg_test_metrics.csv', 'text/csv')
    st.download_button('Download complete JSON', report_file.read_bytes(),
                       'pathoseg_test_results.json', 'application/json')


# Streamlit page 3: evaluate models using uploaded or prepared test labels.
def render():
    st.header('Quantitative evaluation')
    st.write('Compare checkpoints on the **same independent test images and masks**.')
    checkpoints = checkpoint_selector('eval_checkpoints', multiple=True)

    have_local = local_split_valid('test')
    # An uploaded test ZIP must contain paired images/ and masks/ subfolders.
    choice = st.radio('Test dataset', ['Upload labeled test ZIP', 'Use prepared BCSS test set'],
                      index=1 if have_local else 0)
    uploaded, encoding, source = None, 'grouped', 'local'
    if choice.startswith('Upload'):
        source = 'upload'
        uploaded = st.file_uploader('Testing ZIP with images/ and masks/',
                                    type='zip', key='test_zip')
        encoding = st.selectbox('Test mask format', ['grouped', 'bcss'],
            format_func=lambda value: 'Grouped IDs (0–4, 255)' if value == 'grouped'
                else 'Original BCSS codes (0–21)', key='test_format')
    elif have_local:
        st.success('Prepared BCSS test images: {}'.format(pairs_count(DEMO_ROOT, 'test')))
    else:
        st.error('Local test dataset not found.')

    batch = int(st.selectbox('Evaluation batch size', [1, 2, 4], index=1))
    source_ok = uploaded is not None if source == 'upload' else have_local
    # The comparison is triggered by an explicit user action, not by page rerenders.
    if st.button('Run model comparison',
                 disabled=(not checkpoints or not source_ok), type='primary'):
        try:
            with st.spinner('Running model evaluation...'):
                output_dir = _run_evaluation(checkpoints, source, uploaded, encoding, batch)
                st.session_state.last_eval = str(output_dir)
        except Exception as exc:
            st.error('Evaluation failed: {}'.format(exc))

    last = st.session_state.get('last_eval')
    if last:
        _show_results(Path(last))
    st.caption('This small 50-patch teaching subset is not an official BCSS benchmark score. '
               'Classes missing from the ground truth are excluded from macro-averages.')
