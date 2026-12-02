# PathoSeg final presentation — 5-minute live demonstration

## Pre-class checks (do not leave these to the final day)

- [ ] Activate the same `segmentation` conda environment used to train the model.
- [ ] Confirm `runs/initial20/best.pt`, `runs/live100/best.pt` are present.
- [ ] Confirm the original `data/bcss_demo` prepared train/val/test splits exist.
- [ ] Run `python -m pytest -q`.
- [ ] Start Streamlit locally, then open the browser over SSH tunneling if on a server.
- [ ] Use the CLI packaging script to create `train.zip`, `val.zip`, and `test.zip` from prepared data if you plan to **demonstrate actual browser uploads**.
- [ ] Dry-run the full one-epoch fine-tuning before class, and record realistic GPU runtime.
- [ ] Verify that the resulting checkpoint is present and evaluate both checkpoints on 50 test patches.
- [ ] Keep a backup of the before/after comparison made using real checkpoints; don't claim improvement if it isn't observed.

## Suggested live sequence

1. **Segmentation page (40 s):** Select `runs/initial20/best.pt`, upload one pathology patch, click Run Segmentation, show 5-class mask and overlay.
2. **Fine-Tuning page (60–90 s):** Select same initial checkpoint, upload `train.zip` (or select the 100 preloaded patches), choose 1 epoch, batch size 2, LR 1e-5. Optionally upload `val.zip`. Start job; explain progress bar while training runs.
3. **Evaluation page (50 s):** Upload `test.zip` (50 held-out pairs), select existing before/after checkpoints, compare mean/per-class Dice and IoU; show results and CSV export.
4. **Batch Processing page (40 s):** Upload a ZIP containing only pathology images, select a model, download the ZIP of all predicted masks and overlays.
5. **Explain the software design (40 s):** Browser GUI → Python application services → ResNet18 U-Net → saved model/dataset artifacts. Emphasize patient separation and lack of test-set training.

**Important:** If the one-epoch live training is not finished when your presentation reaches Evaluation, clearly say that you are comparing checkpoints from an earlier *real* run, not claiming those metrics came from the still-running session.

## Evidence for the final report

- One screenshot of each of the four GUI pages.
- A screenshot of a prediction overlay and ground-truth comparison.
- A screenshot of real before/after Dice/IoU (do not fabricate numerical improvements).
- UML class and sequence diagrams from your previously prepared homework.
- Git commit history, version information, and successful automated test output.
- Limitations: 50-patch evaluation, 5 grouped BCSS classes, patch-only inference, no patient authentication, not a clinical product.
