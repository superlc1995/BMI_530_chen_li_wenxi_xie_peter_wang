# PathoSeg

**Interactive histopathology tissue segmentation, fine-tuning, and evaluation**  
*BMI 530 · Software Development in Biomedical Informatics · Stony Brook University*  
**Project team:** Chen Li, Wenxi Xie, Peter Wang

PathoSeg is a browser-based application for **multiclass semantic segmentation of breast cancer histopathology images**. It combines a **ResNet18 U-Net** model with a **Streamlit** interface so researchers can upload pathology patches, generate tissue masks, fine-tune a model on their own labeled images, compare checkpoints on held-out test data, and export the results—without editing training scripts.

> **Research/education prototype.** PathoSeg is not validated for diagnosis or clinical decision-making. It operates on image **patches**, not entire whole-slide images (WSIs).

## Features

| Workflow | What you can do | Input | Output |
| --- | --- | --- | --- |
| **Segmentation** | Select a checkpoint and segment a single H&E patch | PNG/JPG/TIFF | Class-ID mask, color mask, overlay |
| **Fine-Tuning** | Continue training from an existing checkpoint | Paired image + mask ZIP; optional validation ZIP | New checkpoint, training progress and validation metrics |
| **Evaluation** | Compare one or more checkpoints on the same labeled test data | Test image + mask ZIP | Mean/per-class Dice and IoU; CSV/JSON report |
| **Batch Processing** | Segment multiple unlabeled patches | Image-only ZIP, up to 100 images | ZIP of predictions and overlays |

The interface supports both **browser uploads** and optional **locally prepared BCSS splits**. The original image, colored prediction, and overlay can be inspected side by side.

## How it works

```mermaid
flowchart TD
    U[Researcher in browser] --> S[Streamlit interface]
    S --> D[Data upload and validation]
    D --> I[Inference service]
    D --> T[Fine-tuning worker]
    D --> E[Evaluation service]
    I --> M[ResNet18 U-Net]
    T --> M
    E --> M
    I --> O[Mask and overlay export]
    T --> C[Saved checkpoints and progress]
    E --> R[Dice / IoU reports]
```

The UI and model code are separate: `app.py` handles navigation; `pathoseg_ui/pages/` contains the four user workflows; `app_services.py` handles inference and evaluation; `train_worker.py` performs training in a separate process so Streamlit page reruns do not restart it.

## Quick start

### 1. Get the source code

The repository currently stores the application in a `PathoSeg_Refactored/` subdirectory. From the **repository root**:

```bash
cd PathoSeg_Refactored
```

If you already have the project folder on your GPU server, simply `cd` into that folder instead. Run all commands below from the directory containing `app.py`.

### 2. Activate the Python environment

The project was developed with a **Python 3.8 Conda environment** and a compatible existing PyTorch/torchvision installation. It requires PyTorch, torchvision, NumPy, Pillow, Streamlit, and other dependencies listed in `requirements.txt`.

On the original GPU server:

```bash
conda activate segmentation
python -m pip install -r requirements_gui.txt
```

For a new environment, install a **matching PyTorch + torchvision pair** for your hardware first, then install dependencies from `requirements.txt`. The repository does not pin the CUDA-specific PyTorch build. Python 3.8 also requires compatible package versions (see requirements files).

### 3. Check model files

Place locally trained, trusted checkpoints under `runs/`, for example:

```text
runs/
├── initial20/
│   └── best.pt
```

Existing `.pt` files appear automatically in the application's checkpoint selector. They must use the **ResNet18UNet** architecture and the same five-class ordering defined in `labels.py`.

### 4. Launch the app

On the GPU server, use the protobuf compatibility setting required by the original environment:

```bash
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
CUDA_VISIBLE_DEVICES=6 \
python -m streamlit run app.py \
  --server.address 127.0.0.1 \
  --server.port 8501
```

Open **http://localhost:8501** in the browser running on the same machine.

If Streamlit runs on a remote server named `topox`, open a second terminal **on your laptop**:

```bash
ssh -N -L 8501:127.0.0.1:8501 superlc117@topox
```

Then open **http://localhost:8501** on your laptop. 

## Prepare demonstration data

The application accepts custom uploaded ZIPs, so the full BCSS dataset is **not required just to use the GUI**. For the existing classroom experiment, the prepared BCSS patches can be placed under:

```text
data/bcss_demo/
├── init/images/       # 20 initialization patches
├── init/masks/
├── train/images/      # 100 training patches (includes the original 20)
├── train/masks/
├── val/images/        # 20 validation patches
├── val/masks/
├── test/images/       # 50 held-out test patches
└── test/masks/
```



### Accepted ZIP layout

Training, validation, and evaluation datasets require **matching image/mask filenames**:

```text
labeled_dataset.zip
├── images/
│   ├── sample001.png
│   └── sample002.png
└── masks/
    ├── sample001.png
    └── sample002.png
```

- Labeled uploads require **512 × 512** image/mask pairs.
- Masks must be **single-channel integer class IDs**, not colored RGB mask previews. Lossless PNG or TIFF masks are accepted.
- Select **Grouped PathoSeg IDs** for masks with values `0..4` and ignored pixels `255`.
- Select **Original BCSS IDs** for masks with codes `0..21`; the application maps them using `labels.py`.
- The app validates image/mask pairing, formats, sizes, and label values before training or evaluation.
- Image-only ZIPs (PNG/JPEG/TIFF) are accepted for batch inference (up to 100 images).

## Tissue classes

The model predicts a **five-class, pixel-level mask**. These are **PathoSeg-specific groupings** of the original BCSS annotations, not the complete original 22-code taxonomy.

| Predicted ID | Tissue class | Original BCSS code(s) | Display color |
| --- | --- | --- | --- |
| `0` | Tumor | `1`, `20` (including DCIS) | Red |
| `1` | Stroma | `2` | Blue |
| `2` | Immune / inflammatory | `3`, `10`, `11` | Green |
| `3` | Necrosis / debris | `4` | Orange |
| `4` | Other tissue | `5`, `6`, `8`, `9`, `12`–`14`, `16`–`19`, `21` | Purple |
| `255` | Ignored / not evaluated | `0`, `7`, `15` | Not a predicted class |

The complete mapping is in [`labels.py`](PathoSeg_Refactored/labels.py). **Important:** `255` is excluded from the loss and segmentation metrics; it is not a sixth tissue category.

## Inital model training

To reproduce the initial checkpoint from prepared data using the command line:

```bash
python train.py \
  --data data/bcss_demo \
  --train-split init \
  --output runs/initial20 \
  --epochs 10 \
  --batch-size 2 \
  --pretrained \
  --skip-test
```

## Classroom experiment: fine-tuning → evaluation





The GUI lets user upload a custom fine-tuning ZIP (such as `finetune80.zip`) and optionally a validation ZIP; it saves new checkpoints under `app_data/jobs/`.


## Project organization

From inside `PathoSeg_Refactored/`:

```text
app.py                          Streamlit entry point / navigation
pathoseg_ui/pages/             Four GUI workflows
pathoseg_ui/widgets.py         Reusable UI and model selection
pathoseg_ui/jobs.py            Background training-process management
pathoseg_ui/config.py          Local app output paths
model.py                       ResNet18 U-Net network
labels.py                      Five-class mapping and color palette
dataset.py                     Image/mask PyTorch dataset
preprocessing.py               Image normalization
train.py                       CLI initial training and fine-tuning
train_worker.py                Background fine-tuning worker
app_services.py                Checkpoint inference, evaluation, exports
upload_utils.py                Safe ZIP validation and ingestion
metrics.py                     Dice/IoU calculations
prepare_bcss.py                Optional source BCSS preparation
scripts/make_demo_zips.py       Build uploadable demo ZIPs
tests/                         Automated checks
app_data/                      GUI-generated jobs and evaluation artifacts
runs/                          CLI-trained checkpoints
data/                          Prepared dataset patches (if present)
```

For the 5-minute class code explanation, see [`CLASSROOM_CODE_WALKTHROUGH.md`](PathoSeg_Refactored/CLASSROOM_CODE_WALKTHROUGH.md) and [`COMMENTED_CODE_TOUR.md`](PathoSeg_Refactored/COMMENTED_CODE_TOUR.md). These are located in the application folder.

## Tests

From the application directory:

```bash
python -m pytest -q
```

The tests cover label mapping, U-Net output shape, dataset preparation, Dice/IoU, upload validation, file-export behavior, modular page imports, and training-job handling. The tests do not replace real GPU and browser verification on the intended machine.



## References

- Amgad et al. (2019), *Structured crowdsourcing enables convolutional segmentation of histology images*. [BCSS dataset repository](https://github.com/PathologyDataScience/BCSS)
- Ronneberger, Fischer & Brox (2015), *U-Net: Convolutional Networks for Biomedical Image Segmentation*. [arXiv](https://arxiv.org/abs/1505.04597)
- He et al. (2016), *Deep Residual Learning for Image Recognition*. [arXiv](https://arxiv.org/abs/1512.03385)
- [Streamlit documentation](https://docs.streamlit.io/)

---


