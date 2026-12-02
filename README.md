# PathoSeg — Refactored Streamlit App (BMI 530)

This is a **presentation-friendly refactor** of the previous PathoSeg web app. Its research objective and behavior are the same: five-class histopathology tissue segmentation on BCSS patches with a **ResNet18 U-Net**, user-provided image/mask ZIPs, fine-tuning, held-out testing, and downloadable predictions.

**What changed:** the old ~420-line `app.py` has been replaced with a ~52-line entry point. Four small page modules now implement each user workflow. Shared GUI components, background-job management, and local-data checks are separate files. There is a companion [classroom walkthrough](CLASSROOM_CODE_WALKTHROUGH.md).

**What did not change:** `model.py`, `dataset.py`, `labels.py`, `metrics.py`, `preprocessing.py`, `train.py`, `train_worker.py`, `app_services.py`, `upload_utils.py`, `predict.py`, `compare_checkpoints.py`, and `prepare_bcss.py` are byte-for-byte copies from the working previous project. This preserves **checkpoint architecture, mask labels, training behavior, CLI entry points, and exported result formats**.

## 1. Understand the files

```text
PathoSeg_Refactored/
├── app.py                         # 52 lines: the main Streamlit navigation
├── pathoseg_ui/
│   ├── config.py                  # paths for datasets, GUI jobs, test outputs
│   ├── widgets.py                 # model dropdown, image display, helpers
│   ├── jobs.py                    # launch/monitor training worker
│   ├── data_sources.py            # local demo split and duplicate checks
│   └── pages/
│       ├── segmentation.py        # upload ONE image → predict → show mask
│       ├── fine_tuning.py         # upload labeled TRAIN set → train
│       ├── evaluation.py          # upload held-out TEST set → Dice/IoU
│       └── batch_processing.py    # upload image ZIP → export mask ZIP
├── model.py                       # unchanged ResNet18 U-Net
├── dataset.py                     # unchanged PatchDataset
├── labels.py                      # unchanged five-class BCSS mapping
├── preprocessing.py               # unchanged input normalization
├── metrics.py                     # unchanged Dice/IoU via confusion matrix
├── app_services.py                # unchanged model inference and results
├── upload_utils.py                # unchanged safe ZIP + mask validation
├── train_worker.py                # unchanged separate training process
├── train.py, predict.py, ...      # unchanged CLI commands
├── scripts/make_demo_zips.py      # generate GUI uploads from prepared BCSS
└── tests/                         # original 17 + 4 refactor regression tests
```

The nested `pathoseg_ui/pages/` folder is intentional: Streamlit automatically discovers a **top-level** `pages/` folder, which would otherwise create a second navigation menu. `app.py` is our single place for routing.

## 2. Install without losing existing trained models

**Your original work lives in** `data/bcss_demo/`, `runs/initial20/best.pt`, and `runs/live100/best.pt`. **Do not delete or overwrite these directories.** Neither dataset patches nor checkpoints are included in this ZIP.

If the ZIP file is in `/data/superlc/BMI530`, on your server:

```bash
cd /data/superlc/BMI530
unzip PathoSeg_Refactored.zip
cd pathoseg_bcss_two_stage_demo
cp app.py app_before_refactor.py       # optional backup
cp -a ../PathoSeg_Refactored/. ./     # merge source files; preserves data/ and runs/

conda activate segmentation
python -m pip install 'streamlit==1.40.1'  # skip if already installed
python -m pytest -q
CUDA_VISIBLE_DEVICES=6 python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Run **`python -m pytest -q`** in the environment and check for failures before class. The code was syntactically compiled and 21 tests passed in the packaging environment, but **the complete Streamlit GUI was not launched there** because Streamlit was unavailable. Your GPU/legacy-PyTorch environment also needs a real run.

On a laptop connected to the GPU server, use SSH port forwarding to `http://localhost:8501`. The app binds to loopback intentionally. Do not expose this prototype publicly: it has no user authentication and supports file uploads and training jobs.

If you prefer to keep a separate folder, copy or link your `data/` and `runs/` directories into this project root and launch from the new root. A merge into the existing folder is simplest.

## 3. Class demonstration flow

1. **Segmentation:** choose `runs/initial20/best.pt`; upload one held-out pathology image; inspect original, mask, and overlay; download its mask.
2. **Fine-Tuning:** upload a ZIP with `images/` and `masks/` folders (or select local BCSS training set); fine-tune from the initial checkpoint on **100 patches for 1 epoch**. Optional validation images can select a `best.pt`. Without validation, use `last.pt`.
3. **Evaluation:** upload a *different* held-out test ZIP (e.g. 50 patches); select both checkpoints; compare mean and per-class Dice/IoU and download CSV or JSON.
4. **Batch Processing:** upload a ZIP of unlabeled H&E patches; download masks and overlays in one ZIP.

To prepare classroom ZIPs from existing local images:

```bash
python scripts/make_demo_zips.py --data data/bcss_demo --out demo_uploads
```

**Dataset ZIP structure** (training/validation/test):

```text
training.zip
  images/patch001.png
  images/patch002.png
  masks/patch001.png
  masks/patch002.png
```

- Images and their masks must have matching stems and shape 512×512.
- Masks must contain **single-channel integer IDs**, not RGB colored overlays.
- Select **Grouped IDs** if masks already contain PathoSeg classes `0..4` and `255` for ignored pixels. Select **Original BCSS** for raw codes `0..21`, which are mapped according to `labels.py`.
- Test data must never update model weights; we test image-byte overlap against known training folders. This is not a substitute for patient-level separation when using new datasets.
- With local prepared BCSS data, the initial 20 training patches are a subset of the 100 training patches, and validation/test patients were separated by `prepare_bcss.py`.
- One epoch on 100 patches might **not** improve Dice/IoU. Show measured results, not guaranteed improvement.

## 4. Design decisions for the course

- **UI layer**: Streamlit handles widgets and displays results; it is not responsible for ML calculations.
- **Application service layer**: `app_services.py` handles checkpoint loading, inference, metrics, export; `upload_utils.py` validates incoming datasets.
- **Model layer**: `model.py` defines ResNet18 U-Net. `train_worker.py` owns GPU weight updates and checkpoints.
- **Data layer**: `dataset.py`, PNG masks, checkpoint `.pt` files, and JSON/CSV artifacts.
- **Job process**: a worker runs outside the Streamlit rerun cycle; `pathoseg_ui/jobs.py` records its PID in `worker.pid` and monitors the existing `status.json` format. Old GUI jobs storing `pid` in `status.json` remain readable.

This design corresponds to the UML software architecture, class responsibilities, and sequence diagrams prepared for BMI 530. **Some planned classes in the UML are implemented as small Python modules/functions**, which is a deliberate simplification for an educational Python application.

## 5. Testing and limitations

```bash
python -m pytest -q
```

Tests cover five-class label mapping, patient-level prepared splits, segmentation output dimensions, Dice/IoU, safe ZIP validation, duplicate image detection, mask export, refactored module imports, and the training-worker launch/status contract.

Limitations: teaching prototype; no authentication, no whole-slide tiling, no interactive mask editing, no distributed job scheduler; uploads stored under `app_data/`. Segmentation results are research/demo only, not for clinical decision making. Only load locally generated, trusted checkpoints (`torch.load` on old PyTorch uses pickle).

For **how to explain the code** in class, read [CLASSROOM_CODE_WALKTHROUGH.md](CLASSROOM_CODE_WALKTHROUGH.md).
