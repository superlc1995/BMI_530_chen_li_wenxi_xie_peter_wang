# Commented PathoSeg: Code Tour for BMI 530

This edition adds explanatory **Python comments only**. It does not refactor or
change the working application's behavior, model architecture, training settings,
or checkpoint format.

## Explain the code in this order (about 5 minutes)

1. **`app.py`** (30 seconds): This is the Streamlit entry point. The `PAGES`
   dictionary dispatches navigation to four independent `render()` functions.
2. **`pathoseg_ui/pages/segmentation.py`** (45 seconds): An uploaded H&E image is
   validated, a checkpoint is selected, and `predict_array()` returns the mask,
   colored mask, and overlay.
3. **`model.py`** (60 seconds): `ResNet18UNet` uses a ResNet18 encoder, four decoder
   upsampling blocks, skip connections, and a five-channel pixel-wise output.
4. **`dataset.py`, `labels.py`, and `metrics.py`** (60 seconds): Images are paired
   with integer masks. Original BCSS codes are grouped into five tissue classes,
   and the ignored ID `255` is excluded from loss and metrics. The confusion
   matrix produces per-class Dice and IoU scores.
5. **`pathoseg_ui/pages/fine_tuning.py` -> `pathoseg_ui/jobs.py` -> `train_worker.py`**
   (75 seconds): The GUI validates an uploaded training ZIP and launches a
   separate Python process. The worker runs loss/backpropagation, writes progress
   JSON, and saves `last.pt` (or validation-selected `best.pt`).
6. **`pathoseg_ui/pages/evaluation.py` and `pathoseg_ui/pages/batch_processing.py`**
   (30 seconds): Evaluation uses a separate labeled test set, while batch mode
   segments unlabeled images and packages predictions for download.

## Three points to emphasize to the professor

- **Separation of concerns:** GUI pages are independent of the PyTorch core.
- **Data integrity:** Training uses paired images/masks; evaluation uses an
  independent test set. Exact-image checks help but do not establish patient
  separation; that must be handled when creating data splits.
- **Reproducibility:** Checkpoints, job status, and exported metrics are saved
  under project-specific directories.

## Practical files for your live demo

- `runs/initial20/best.pt`: checkpoint trained on the initial 20 patches.
- `demo_uploads/finetune80.zip`: 80 non-overlapping training patches prepared
  separately from the initial 20 (if already generated on your server).
- `demo_uploads/val.zip` and `demo_uploads/test.zip`: labeled validation and test sets.
- `demo_uploads/batch20.zip`: images-only ZIP for batch inference.

These datasets and checkpoints are **not bundled** in this code-only ZIP; keep
using the ones already on your GPU server.

## Quick verification

```bash
python -m pytest -q
CUDA_VISIBLE_DEVICES=6 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

The protobuf environment variable is a compatibility workaround for the older
Conda environment you used; remove it if your local packages no longer require it.
