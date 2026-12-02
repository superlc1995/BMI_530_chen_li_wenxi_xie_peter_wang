"""Page 2: Upload labeled data, fine-tune, observe worker status."""
import shutil

import streamlit as st

from pathoseg_ui.config import DEMO_ROOT, JOBS, new_id
from pathoseg_ui.data_sources import local_split_valid
from pathoseg_ui.jobs import (active_training_job, is_process_running, launch_training,
                              read_status, worker_pid)
from pathoseg_ui.widgets import checkpoint_selector, format_score
from upload_utils import exact_image_overlap, ingest_paired_zip, pairs_count


# Collect all user settings without launching training during a Streamlit rerun.
def _training_controls():
    """Return upload selections and hyperparameters; do not start a job."""
    checkpoint = checkpoint_selector('train_checkpoint')
    local_available = local_split_valid('train')
    # Users can reuse local BCSS demo patches or upload their own paired ZIP.
    use_local = st.checkbox('Use prepared BCSS 100-patch training set',
                            value=local_available, disabled=not local_available)
    upload, encoding = None, 'grouped'
    if use_local:
        st.success('Local training patches: {}'.format(pairs_count(DEMO_ROOT, 'train')))
    else:
        upload = st.file_uploader('Training ZIP with images/ and masks/ folders',
                                  type='zip', key='train_zip')
        encoding = st.selectbox('Training mask format', ['grouped', 'bcss'],
            format_func=lambda name: 'Grouped PathoSeg IDs (0–4, 255)' if name == 'grouped'
                else 'Original BCSS IDs (0–21)', key='train_format')

    # Validation is optional; never use the held-out test set to pick a checkpoint.
    val_mode = st.radio('Validation set (optional; never the test set)',
        ['None — save last checkpoint', 'Use local BCSS validation',
         'Upload a validation ZIP'], index=1 if local_split_valid('val') else 0)
    val_upload = None
    if val_mode == 'Upload a validation ZIP':
        val_upload = st.file_uploader('Validation ZIP with images/ and masks/',
                                      type='zip', key='val_zip')
    if val_mode == 'Use local BCSS validation' and not local_split_valid('val'):
        st.warning('Local validation images are not available')

    a, b, c = st.columns(3)
    # Keep classroom hyperparameters small enough for a short live demonstration.
    epochs = int(a.number_input('Epochs', min_value=1, max_value=50, value=1))
    batch = int(b.selectbox('Batch size', [1, 2, 4], index=1))
    rate = float(c.selectbox('Learning rate', [1e-3, 1e-4, 1e-5, 1e-6], index=2,
                             format_func=lambda value: '{:.0e}'.format(value)))
    st.caption('Class demo: 100 training patches · 1 epoch · batch size 2 · LR 1e-5')
    return checkpoint, use_local, upload, encoding, val_mode, val_upload, epochs, batch, rate


# Validate uploaded images and masks before creating a background worker.
def _start_fine_tuning(checkpoint, use_local, upload, encoding, val_mode,
                       val_upload, epochs, batch, rate):
    """Validate user ZIPs first; start independent GPU worker only on success."""
    # Give every new fine-tuning experiment its own output folder.
    job_dir = JOBS / new_id('finetune')
    job_dir.mkdir(parents=True, exist_ok=False)
    try:
        train_root = DEMO_ROOT if use_local else job_dir / 'dataset'
        # Convert the uploaded ZIP into a standardized on-disk paired dataset.
        if not use_local:
            count = ingest_paired_zip(upload.getvalue(), train_root, 'train', encoding)
            st.info('Validated {} training image–mask pairs'.format(count))

        val_root = None
        if val_mode == 'Use local BCSS validation':
            val_root = DEMO_ROOT
        elif val_mode == 'Upload a validation ZIP':
            # Separate validation masks; labels have the same uploaded encoding.
            val_root = job_dir / 'validation_dataset'
            ingest_paired_zip(val_upload.getvalue(), val_root, 'val', encoding)

        # Reject identical train and validation images (a basic leakage safeguard).
        if val_root is not None:
            overlap = exact_image_overlap(train_root / 'train', val_root / 'val')
            if overlap:
                raise ValueError('Training and validation share {} identical images'.format(overlap))

        # Start an independent subprocess and report its PID to the GUI.
        pid = launch_training(job_dir, train_root, checkpoint,
                              epochs, batch, rate, val_root)
        st.success('Started fine-tuning worker (PID {}). Progress is recorded below.'.format(pid))
    except Exception:
        # A dataset that did not pass validation must not become a selectable job.
        shutil.rmtree(str(job_dir), ignore_errors=True)
        raise


# Render persisted job progress and checkpoints even after browser refreshes.
def _show_job_history():
    folders = sorted((p for p in JOBS.iterdir() if p.is_dir()),
                     key=lambda item: item.name, reverse=True)
    if not folders:
        st.info('No GUI training jobs. You can still choose checkpoints trained by CLI.')
        return
    selected = st.selectbox('Training job history', [folder.name for folder in folders])
    folder = JOBS / selected
    status = read_status(folder)
    if status is None:
        st.info('Job status unavailable; check the worker log.')
        return
    # Display completed, failed, and active worker states differently.
    state = status.get('state', 'unknown')
    if state == 'completed':
        st.success('Fine-tuning completed; select its checkpoint on other pages.')
    elif state == 'failed':
        st.error('Training failed: {}'.format(status.get('error', 'Unknown error')))
    elif state in ('running', 'queued') and not is_process_running(worker_pid(folder)):
        st.warning('Worker is no longer running; check its log.')
    else:
        st.info('Job state: {}'.format(state))

    step, total = int(status.get('step') or 0), int(status.get('total_steps') or 0)
    # Read progress from the worker status JSON, not from Streamlit session state.
    if total:
        st.progress(min(1.0, step / total))
        st.caption('Step {} / {} · Epoch {} · Mean loss {}'.format(
            step, total, status.get('epoch', '—'), status.get('train_loss', '—')))
    if 'validation' in status:
        a, b = st.columns(2)
        a.metric('Validation Dice', format_score(status['validation'].get('mean_dice')))
        b.metric('Validation IoU', format_score(status['validation'].get('mean_iou')))
    # Only show files that have actually been saved by the training worker.
    for name in ('best.pt', 'last.pt'):
        if (folder / name).exists():
            st.caption('Checkpoint: app_data/jobs/{}/{}'.format(selected, name))
    log = folder / 'worker.log'
    if log.exists():
        with st.expander('Worker log'):
            st.code(log.read_text(errors='replace')[-5000:])
    if st.button('Refresh job status'):
        st.rerun()


# Streamlit page 2: upload labeled training data and launch one-epoch fine-tuning.
def render():
    st.header('Model fine-tuning')
    st.write('Upload a labeled **training set** to update model weights; testing is separate.')
    settings = _training_controls()
    checkpoint, use_local, upload, _, val_mode, val_upload, _, _, _ = settings
    # Prevent two users or clicks from scheduling simultaneous training jobs.
    active = active_training_job()
    if active:
        st.warning('A GPU training job is active: {}. Wait until it finishes.'.format(active))
    can_start = checkpoint is not None and (use_local or upload is not None) and not active
    if val_mode == 'Upload a validation ZIP' and val_upload is None:
        can_start = False
    if val_mode == 'Use local BCSS validation' and not local_split_valid('val'):
        can_start = False
    # Only launch when checkpoint, data, validation choice, and GPU state are valid.
    if st.button('Start fine-tuning', disabled=not can_start, type='primary'):
        try:
            _start_fine_tuning(*settings)
        except Exception as exc:
            st.error('Cannot start fine-tuning: {}'.format(exc))

    st.divider()
    st.subheader('Training progress and checkpoints')
    _show_job_history()
    st.info('Training ZIPs require paired 512×512 images and integer-ID masks. '
            'Exact duplicate images are checked; for patient-level separation '
            'you must also split by patient ID before uploading.')
