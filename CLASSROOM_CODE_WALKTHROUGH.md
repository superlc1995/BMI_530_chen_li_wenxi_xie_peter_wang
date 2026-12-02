# PathoSeg — 5-minute code walkthrough for BMI 530

This handout is designed to help you **introduce the implementation**, not read every line of the application. Open files in this exact order and explain one responsibility per file.

## Minute 0–1: overall code organization — `app.py`

Find the dictionary:

```python
PAGES = {
    'Segmentation': segmentation.render,
    'Fine-Tuning': fine_tuning.render,
    'Evaluation': evaluation.render,
    'Batch Processing': batch_processing.render,
}
```

Say: *"Streamlit acts as the user interface. The main program only chooses the appropriate page. Each page has one responsibility, so the project is easy to modify and test."*

## Minute 1–2: model architecture — `model.py`

Show `ResNet18UNet.__init__()` and `forward()`.

Say: *"The ResNet18 encoder extracts multi-scale features. The U-Net decoder upsamples features and uses skip connections to preserve spatial information. For an RGB input patch, the output contains five class logits per pixel."*

Useful detail: a 512×512 input produces logits shaped `[batch, 5, 512, 512]`; `argmax` converts these to integer masks. `labels.py` defines the tumor, stroma, immune, necrosis, and other classes.

## Minute 2–3: how uploaded data enters the model — `dataset.py`, `upload_utils.py`

Show `PatchDataset.__getitem__()` in `dataset.py`:

```python
x = image_to_tensor(rgb)
y = torch.from_numpy(mask.astype(np.int64))
return x, y
```

Say: *"The interface accepts a ZIP of corresponding images and segmentation masks. The validator ensures they match and have valid label IDs. The dataset loader produces PyTorch image tensors and pixel-level targets."*

Do **not** walk through the detailed ZIP security code. Explain the validation rules and show the example ZIP structure from README.

## Minute 3–4: model fine-tuning — `train_worker.py`, `pathoseg_ui/jobs.py`

Find the training loop in `train_worker.py`:

```python
optimizer.zero_grad()
logits = model(images)
loss = loss_fn(logits, target)
loss.backward()
optimizer.step()
```

Say: *"When a user clicks Fine-Tune, a separate Python process loads the selected checkpoint and updates its parameters using uploaded labeled patches. It writes progress to a status file and saves the resulting checkpoint. Separating training from the Streamlit page allows the UI to rerun without restarting training."*

The classroom example: initial model trained on 20 patches; continue from that checkpoint with 100 training patches for 1 epoch. The initial 20 are inside the 100-patch training subset.

## Minute 4–5: evaluation and results — `pathoseg_ui/pages/evaluation.py`, `metrics.py`

Show `_run_evaluation()` and `compute_metrics()`.

Say: *"The user separately uploads test images and reference masks. Both model checkpoints run on the same test dataset. We calculate Dice and IoU for each tissue class and average across classes that appear in the ground truth. The evaluation step never updates weights."*

Finish by opening the live Streamlit interface and demonstrating one image plus the before/after metric table.

---

## Questions the professor may ask

**Why not put all functions into `app.py`?**  A large app becomes difficult to read. Each page now has one job; shared numerical code can be tested independently.

**Why Streamlit instead of FastAPI + React?**  Streamlit allows this small Python-first team to build a browser-based research GUI quickly while reusing PyTorch directly. A production multi-user service would require more controls.

**Why does the model use ResNet18?**  It is a compact encoder compatible with the 12 GB GPU training setup; the decoder converts encoder features into a dense segmentation mask.

**What makes this segmentation rather than classification?**  The model predicts a class for *each pixel*, producing a 512×512 tissue mask, rather than one class per image.

**Is the initial model pretrained?**  The encoder starts from ImageNet pretrained weights; the segmentation decoder must be trained with BCSS masks. The 20-image checkpoint is already a segmentation model, not raw ImageNet ResNet18.

**What prevents evaluation leakage?**  The prepared BCSS split is patient-disjoint; uploaded datasets are kept separate and exact duplicate images are checked. Users must independently guarantee patient-disjoint uploaded datasets.

**Does one epoch always improve segmentation?**  No. It demonstrates functionality. Score changes must be taken from the actual evaluation, not assumed.

**What is not finished?**  This is a teaching/research application, not a clinical tool. No WSI support or multi-user access control. It is not intended for diagnosis.
