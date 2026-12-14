# Chest X-Ray Classifier — MIMIC-CXR-JPG

ResNet-based binary classifier (anomaly / no-anomaly) trained on the
MIMIC-CXR-JPG dataset.

## Results

Out-of-fold predictions from 5-fold patient-grouped stratified cross-validation on 176,279 frontal chest X-rays (MIMIC-CXR-JPG v2.1.0).

### Overall performance (threshold-independent)

| Metric | Value |
|---|---|
| ROC AUC | 0.843 (95% CI: 0.841–0.844) |
| Average precision | 0.898 |
| Brier score | 0.159 |

### Operating points

| Metric | Threshold 0.50 (rule-in) | Threshold 0.20 (rule-out) |
|---|---|---|
| Sensitivity | 0.780 (0.777–0.782) | **0.917** (0.915–0.918) |
| Specificity | **0.768** (0.765–0.772) | 0.519 (0.515–0.523) |
| PPV | **0.870** (0.868–0.872) | 0.791 (0.789–0.793) |
| NPV | 0.637 (0.633–0.640) | **0.758** (0.753–0.762) |

*Values are means with 95% confidence intervals. Bold marks the better value at each threshold.*

**Reading the operating points.** At 0.50, the model favors precision: a positive call is correct 87% of the time, suited to flagging studies likely to contain a finding. Lowering the threshold to 0.20 raises sensitivity to 0.917, so fewer abnormal studies are missed, at the cost of specificity (0.519). That suits a screening or worklist-triage setting where missing an abnormal study costs more than an extra review. AUC is the same at both thresholds because it doesn't depend on the threshold chosen.

### Figures from full run
![ROC by fold](docs/roc_by_fold_resnet50.png)
![PR by fold](docs/pr_by_fold_resnet50.png)

## Prerequisites

- Python 3.13
- NVIDIA GPU with CUDA 13.0 drivers (CPU works but training will be very slow)
- A credentialed PhysioNet account (see below)

Create the venv and install dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` already pins the PyTorch cu130 wheel index, so no extra
flags are needed.

## Source data

This project trains on **MIMIC-CXR-JPG v2.1.0** from PhysioNet
(<https://physionet.org/content/mimic-cxr-jpg/2.1.0/>). The data is **not**
committed to this repo — PhysioNet's Data Use Agreement prohibits
redistribution. Note that MIMIC-CXR-JPG is distinct from MIMIC-III, which
contains EHR/clinical data and no images.

### Getting access

1. Create an account at <https://physionet.org/>.
2. Complete the CITI **"Data or Specimens Only Research"** training and add
   the completion report to your PhysioNet profile.
3. Sign the **PhysioNet Credentialed Health Data Use Agreement** on the
   MIMIC-CXR-JPG project page.

### Required files

Place these under `raw_data/` at the repo root (the directory is gitignored):

| File / folder                             | Purpose                                                        |
| ----------------------------------------- | -------------------------------------------------------------- |
| `mimic-cxr-2.1.0-metadata.csv.gz`         | Per-image metadata (subject_id, study_id, dicom_id, …)         |
| `mimic-cxr-2.0.0-chexpert.csv.gz`         | Per-study CheXpert labels (incl. "No Finding")                 |
| `mimic-cxr-jpg/2.1.0/files/p10/…/*.jpg`   | The chest X-ray JPGs themselves                                |

Optional but useful:

- `mimic-cxr-2.0.0-split.csv.gz` — PhysioNet's recommended train/val/test split.
- `IMAGE_FILENAMES` — master image list (needed for subset downloads).

### Downloading with wget

The dataset is large (~377,110 images). To download the full set:

```bash
wget -r -N -c -np -nH --cut-dirs=1 \
     --user YOUR_PHYSIONET_USERNAME --ask-password \
     -i FILES \
     --base=https://physionet.org/files/mimic-cxr-jpg/2.1.0/
```

To pull just one patient as a smoke test:

```bash
grep "p10000032" IMAGE_FILENAMES | wget -r -N -c -np -nH --cut-dirs=1 \
     --user YOUR_PHYSIONET_USERNAME --ask-password \
     -i - \
     --base=https://physionet.org/files/mimic-cxr-jpg/2.1.0/
```

## Step 1 — build the training CSV

[build_dataset_csv.py](build_dataset_csv.py) merges the metadata and label
CSVs, computes `has_anomaly` from "No Finding", verifies each image exists on
disk, and writes a model-ready CSV under `data/`.

PowerShell:

```powershell
python build_dataset_csv.py `
    --raw-data-dir raw_data `
    --metadata-file mimic-cxr-2.1.0-metadata.csv.gz `
    --chexpert-file mimic-cxr-2.0.0-chexpert.csv.gz `
    --img-root <path-to-mimic-cxr-jpg-images> `
    --out-dir data `
    --out-filename MIMIC-CXR_Study_Data.csv
```

`--img-root` points at the directory that *contains* the `mimic-cxr-jpg/`
folder. If you downloaded everything into `raw_data/mimic-cxr-jpg/`, pass
`--img-root raw_data`. Full argument help: `python build_dataset_csv.py -h`.

## Step 2 — train the model

[train_model.py](train_model.py) runs a ResNet50 5-fold cross-validation with
optional plateau scheduling, freeze/unfreeze, and early stopping.

PowerShell:

```powershell
python train_model.py `
    --csv data/MIMIC-CXR_Study_Data.csv `
    --img-root <path-to-mimic-cxr-jpg-images> `
    --no-onecycle `
    --epochs 40 `
    --bs 192 `
    --folds 5 `
    --plateau 1 `
    --plateau_patience 2 `
    --plateau_factor 0.2 `
    --plateau_min_lr 1e-6 `
    --trial-n 100 `
    --out-dir output
```

Use `--trial-n 0` for the full dataset; any positive value caps total rows
for a quick trial run. Full argument help: `python train_model.py -h`.

## Project layout

```
src/cxr_classify/   # core training / eval / model / data modules
build_dataset_csv.py
train_model.py
raw_data/           # MIMIC-CXR-JPG raw files (gitignored)
data/               # model-ready CSV output
output/             # metrics, plots, predictions (gitignored)
checkpoints*/       # per-fold model weights (gitignored)
```

## License

Project code: see [LICENSE]. The MIMIC-CXR-JPG data carries its own
license (PhysioNet Credentialed Health Data License 1.5.0) — see
[raw_data/LICENSE.txt](raw_data/LICENSE.txt) once you've downloaded the data.

## Acknowledgments

Developed as a project with Joseph Oduro-Gyan, who co-authored the project report and presentation. All code in this repository was written by Douglas Tedder.