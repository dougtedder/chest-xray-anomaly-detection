"""
build_dataset_csv.py

This script builds the model-ready CSV we train on.

Steps:
 1. Load raw metadata and CheXpert labels from --raw-data-dir.
 2. Compute has_anomaly from "No Finding":
        No Finding == 1  -> has_anomaly = 0
        else             -> has_anomaly = 1
 3. Build filename and jpg_path:
        mimic-cxr-jpg/2.1.0/files/p10/p10001234/s12345678_1.jpg
 4. Mark have_image = 1 if that file exists under --img-root.
 5. Write final CSV to --out-dir/--out-filename with columns:
        subject_id, study_id, No Finding, has_anomaly,
        dicom_id, filename, jpg_path, have_image

Example (PowerShell):
    python build_dataset_csv.py `
        --raw-data-dir raw_data `
        --metadata-file mimic-cxr-2.1.0-metadata.csv.gz `
        --chexpert-file mimic-cxr-2.0.0-chexpert.csv.gz `
        --img-root "<path to images>" `
        --out-dir data `
        --out-filename MIMIC-CXR_Study_Data.csv

You can also override the metadata/chexpert filenames if yours differ:
    --metadata-file mimic-cxr-2.1.0-metadata.csv.gz
    --chexpert-file mimic-cxr-2.0.0-chexpert.csv.gz        
"""

import os
import sys
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# (Optional) allow future imports from src/ if we ever want shared helpers
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(THIS_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


def parse_args():
    p = argparse.ArgumentParser("Build model-ready CSV from MIMIC-CXR-JPG raw tables")

    # where the raw downloaded CSVs live (not committed to git)
    p.add_argument(
        "--raw-data-dir",
        type=str,
        required=True,
        help=(
            "Directory containing the raw MIMIC-CXR CSVs you downloaded, e.g. "
            "mimic-cxr-2.1.0-metadata.csv.gz and mimic-cxr-2.0.0-chexpert.csv.gz"
        ),
    )

    # filenames inside that dir (you can override if you renamed them)
    p.add_argument(
        "--metadata-file",
        type=str,
        default="mimic-cxr-2.1.0-metadata.csv.gz",
        help=(
            "Metadata file with per-image rows. Must have columns: "
            "subject_id, study_id, dicom_id, filename, (or enough to build filename), etc. "
            "Default: mimic-cxr-2.1.0-metadata.csv.gz"
        ),
    )
    p.add_argument(
        "--chexpert-file",
        type=str,
        default="mimic-cxr-2.0.0-chexpert.csv.gz",
        help=(
            "CheXpert-style per-study labels file. Must include: "
            "subject_id, study_id, No Finding. "
            "Default: mimic-cxr-2.0.0-chexpert.csv.gz"
        ),
    )

    # where your actual .jpg images live locally
    p.add_argument(
        "--img-root",
        type=str,
        required=True,
        help=(
            "Top folder where the chest X-ray JPGs live. "
            "Example: C:\\mimic-cxr-jpg\\2.1.0\\files\n"
            "We will check for each relative jpg_path under this root."
        ),
    )

    # where to write the model-ready CSV
    p.add_argument(
        "--out-dir",
        type=str,
        default="data",
        help=(
            "Directory to write the final training CSV (this repo's data/ folder). "
            "Will be created if missing."
        ),
    )
    p.add_argument(
        "--out-filename",
        type=str,
        default="MIMIC-CXR_Study_Data.csv",
        help="Name of the output CSV file. Default: MIMIC-CXR_Study_Data.csv",
    )

    return p.parse_args()


def main():
    args = parse_args()

    raw_dir = Path(args.raw_data_dir)
    img_root = Path(args.img_root)
    out_dir = Path(args.out_dir)
    out_csv_path = out_dir / args.out_filename

    # -------------------------------------------------
    # Load raw metadata (per-image)
    # -------------------------------------------------
    # We expect this file to have at least:
    #   subject_id, study_id, dicom_id
    # Some versions also include the filename and/or relative path. If not,
    # we'll construct filename and jpg_path ourselves.
    metadata_path = raw_dir / args.metadata_file
    print(f"[INFO] Loading metadata from: {metadata_path}")
    df_meta = pd.read_csv(metadata_path)

    required_meta_cols = ["subject_id", "study_id", "dicom_id"]
    for col in required_meta_cols:
        if col not in df_meta.columns:
            raise ValueError(f"Column '{col}' missing from metadata file {metadata_path}")

    # If filename isn't provided in metadata, create it from dicom_id later.
    # We'll normalize dicom_id so ".jpg" isn't duplicated.
    df_meta = df_meta.copy()
    df_meta["dicom_id"] = (
        df_meta["dicom_id"].astype(str).str.replace(".jpg", "", regex=False)
    )

    if "filename" not in df_meta.columns:
        df_meta["filename"] = df_meta["dicom_id"].astype(str) + ".jpg"
    else:
        # make sure filename is consistent with cleaned dicom_id
        df_meta["filename"] = (
            df_meta["dicom_id"].astype(str) + ".jpg"
        )

    # -------------------------------------------------
    # Load CheXpert labels (per-study)
    # -------------------------------------------------
    # We expect this file to have at least:
    #   subject_id, study_id, No Finding
    chexpert_path = raw_dir / args.chexpert_file
    print(f"[INFO] Loading CheXpert labels from: {chexpert_path}")
    df_chex = pd.read_csv(chexpert_path)

    required_chex_cols = ["subject_id", "study_id", "No Finding"]
    for col in required_chex_cols:
        if col not in df_chex.columns:
            raise ValueError(f"Column '{col}' missing from CheXpert file {chexpert_path}")

    # Keep only what we need from chexpert: subject_id, study_id, No Finding
    df_chex = df_chex[required_chex_cols].copy()

    # -------------------------------------------------
    # Normalize dtypes so merge keys match (int64 is safe)
    # -------------------------------------------------
    for _df in (df_meta, df_chex):
        _df["subject_id"] = _df["subject_id"].astype("int64")
        _df["study_id"] = _df["study_id"].astype("int64")

    # -------------------------------------------------
    # Merge study-level labels -> image-level rows
    #    This expands rows: one study_id can have many dicom_id images.
    # -------------------------------------------------
    df_merged = pd.merge(
        df_chex,
        df_meta[["subject_id", "study_id", "dicom_id", "filename"]],
        on=["subject_id", "study_id"],
        how="left",
        validate="one_to_many"  # each (subject_id, study_id) -> many images
    )

    # -------------------------------------------------
    # Compute has_anomaly from "No Finding"
    #    Rule: if No Finding == 1  -> has_anomaly = 0
    #          else                -> has_anomaly = 1
    # We'll coerce "No Finding" to numeric first.
    # -------------------------------------------------
    df_merged["No Finding"] = pd.to_numeric(
        df_merged["No Finding"], errors="coerce"
    ).fillna(0).astype(float)

    df_merged["has_anomaly"] = np.where(
        df_merged["No Finding"] == 1.0,
        0,
        1
    ).astype("int8")

    # -------------------------------------------------
    # Build jpg_path (relative path under img_root)
    #    MIMIC-CXR-JPG convention:
    #       files/p10/p10001234/s12345678_1.jpg
    #    We'll generate:
    #       p{first_two_digits_of_subject_id}/p{subject_id}/s{study_id}/{filename}
    #
    #    NOTE: this is RELATIVE. Training code will do cfg.img_root + jpg_path.
    # -------------------------------------------------
    sid_str = df_merged["subject_id"].astype(str)
    stid_str = df_merged["study_id"].astype(str)
    p2 = sid_str.str.slice(0, 2)
    prefix = "mimic-cxr-jpg/2.1.0/files"

    # final jpg_path looks like:
    # mimic-cxr-jpg/2.1.0/files/p10/p10001234/s12345678_1.jpg
    df_merged["jpg_path"] = (
        prefix
        + "/p" + p2
        + "/p" + sid_str
        + "/s" + stid_str
        + "/" + df_merged["filename"].astype(str)
    )

    # -------------------------------------------------
    # Check if each file actually exists on this machine
    #    have_image = 1 if img_root / jpg_path exists
    # -------------------------------------------------
    def _exists_local(rel_path: str) -> int:
        abs_path = img_root / rel_path
        return 1 if abs_path.is_file() else 0

    df_merged["have_image"] = df_merged["jpg_path"].apply(_exists_local).astype("int8")

    # -------------------------------------------------
    # Reorder and select final columns for training/eval
    # -------------------------------------------------
    final_cols = [
        "subject_id",
        "study_id",
        "No Finding",
        "has_anomaly",
        "dicom_id",
        "filename",
        "jpg_path",
        "have_image",
    ]

    missing_cols = [c for c in final_cols if c not in df_merged.columns]
    if missing_cols:
        raise RuntimeError(f"Missing expected columns in merged data: {missing_cols}")

    out_df = df_merged[final_cols].copy()

    # -------------------------------------------------
    # Save to disk
    # -------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv_path, index=False)

    print(f"[DONE] wrote {out_csv_path} with {len(out_df)} rows")
    print(out_df.head())


if __name__ == "__main__":
    main()
