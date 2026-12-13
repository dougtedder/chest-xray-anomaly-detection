# src/eval.py
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
import sklearn.metrics as skm
import sklearn.calibration as skc
import matplotlib.pyplot as plt

from cxr_classify.utils import (
    Cfg,
    _now_str,
    ensure_dir,
)
from cxr_classify.data import (
    CXRDataset,
    _loader_kwargs,
    CudaPrefetcher,
)
from cxr_classify.model import build_model


@torch.inference_mode()
def evaluate(model, val_loader: DataLoader, device: str):
    """
    Runs validation and returns summary metrics for one epoch.
    """
    model.eval()

    y_true_chunks = []
    y_prob_chunks = []

    for images, targets in val_loader:
        images = images.to(device, non_blocking=True)

        logits = model(images)
        probs = torch.sigmoid(logits).squeeze(1)

        y_prob_chunks.append(probs.detach().cpu())
        y_true_chunks.append(targets.cpu())

    y_true = torch.cat(y_true_chunks).numpy()
    y_prob = torch.cat(y_prob_chunks).numpy()

    auc = skm.roc_auc_score(y_true, y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    acc = skm.accuracy_score(y_true, y_pred)
    f1 = skm.f1_score(y_true, y_pred)

    return {"auc": auc, "acc": acc, "f1": f1}


@torch.inference_mode()
def predict_proba(model, loader: DataLoader, cfg: Cfg):
    """
    Run a model over a loader and return (y_true, y_prob).
    """
    model.eval()
    device = cfg.device

    ys, ps = [], []
    it = CudaPrefetcher(loader, device)

    for x, y, *_ in it:
        if hasattr(x, "device") and (x.device.type != device):
            x = x.to(device, non_blocking=True)
        if hasattr(y, "device") and (y.device.type != device):
            y = y.to(device, non_blocking=True)

        x = x.contiguous(memory_format=torch.channels_last)

        with torch.amp.autocast(device_type="cuda",
                                 enabled=(cfg.use_fp16 and device == "cuda")):
            logits = model(x).squeeze(1)
            probs = torch.sigmoid(logits)

        ys.append(y.detach().cpu())
        ps.append(probs.detach().cpu())

    if not ys:
        return np.array([]), np.array([])

    y_true = torch.cat(ys).numpy()
    y_prob = torch.cat(ps).numpy()
    return y_true, y_prob


def plot_and_save_roc(y_true, y_prob, out_path: str, title: str):
    fpr, tpr, _ = skm.roc_curve(y_true, y_prob)
    auc = skm.roc_auc_score(y_true, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_and_save_pr(y_true, y_prob, out_path: str, title: str):
    precision, recall, _ = skm.precision_recall_curve(y_true, y_prob)
    ap = skm.average_precision_score(y_true, y_prob)
    plt.figure()
    plt.plot(recall, precision, label=f"AP = {ap:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_and_save_calibration(y_true, y_prob, out_path: str, title: str, n_bins: int = 10):
    frac_pos, mean_pred = skc.calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="uniform"
    )
    bs = skm.brier_score_loss(y_true, y_prob)

    plt.figure()
    plt.plot(mean_pred, frac_pos, marker="o", label=f"Brier = {bs:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title(title)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

    return bs


def plot_and_save_confusion(y_true, y_prob, out_path: str, title: str, thresh: float = 0.5):
    y_pred = (y_prob >= thresh).astype(int)
    cm = skm.confusion_matrix(y_true, y_pred, labels=[0, 1])

    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title + f"\n(thresh={thresh:.2f})")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["0", "1"])
    plt.yticks(tick_marks, ["0", "1"])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _glob_ckpts(ckpt_dir: str, weights_path: str | None) -> list[str]:
    """
    Return a list of checkpoint paths to use in demo mode.
    """
    if weights_path and os.path.isfile(weights_path):
        return [weights_path]

    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt_dir}")

    pts = sorted(
        [str(p) for p in Path(ckpt_dir).glob("*.pt")],
        key=os.path.getmtime,
        reverse=True,
    )
    if not pts:
        raise FileNotFoundError(f"No .pt files in {ckpt_dir}")

    return pts


def _load_model_from_ckpt(ckpt_path: str, cfg: Cfg) -> torch.nn.Module:
    """
    Rebuild model and load state_dict from a checkpoint saved in train_one_fold().
    """
    m = build_model(cfg).to(cfg.device)
    state = torch.load(ckpt_path, map_location=cfg.device)

    # training saved: {"state_dict": ..., "cfg": ..., ...}
    sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    m.load_state_dict(sd, strict=True)
    m.eval()
    m = m.to(memory_format=torch.channels_last)
    return m


@torch.inference_mode()
def _predict_proba_ensemble(models: list[torch.nn.Module], loader: DataLoader, cfg: Cfg):
    """
    Run an ensemble (avg logits across N checkpoints).
    """
    device = cfg.device
    ys, ps = [], []

    it = CudaPrefetcher(loader, device)

    for x, y, *_ in it:
        if hasattr(x, "device") and (x.device.type != device):
            x = x.to(device, non_blocking=True)

        x = x.contiguous(memory_format=torch.channels_last)

        logits_sum = None
        for m in models:
            with torch.amp.autocast(
                device_type="cuda",
                enabled=(cfg.use_fp16 and device == "cuda")
            ):
                logit = m(x).squeeze(1)

            logits_sum = logit if logits_sum is None else (logits_sum + logit)

        mean_logit = logits_sum / float(len(models))
        prob = torch.sigmoid(mean_logit)

        ys.append(y.detach().cpu())
        ps.append(prob.detach().cpu())

    if not ys:
        return np.array([]), np.array([])

    y_true = torch.cat(ys).numpy()
    y_prob = torch.cat(ps).numpy()
    return y_true, y_prob


def run_weights_and_trial(cfg: Cfg):
    """
    "Demo mode":
    - Load checkpoints (either ensemble or single)
    - Sample N images from CSV
    - Score them
    - Write demo_predictions_*.csv
    - Print quick metrics
    """

    print(f"[DEMO] start {_now_str()} | using checkpoints from '{cfg.ckpt_dir}'")

    # Load CSV and basic checks
    df = pd.read_csv(os.path.join(os.getcwd(), cfg.csv_path))
    for col in [cfg.subject_col, cfg.path_col, cfg.label_col]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df[cfg.label_col] = df[cfg.label_col].astype(int)

    if cfg.require_have_image and "have_image" in df.columns:
        df = df[df["have_image"] == 1].reset_index(drop=True)

    # Sample N rows (trial_n or fallback 32)
    N = cfg.trial_n if cfg.trial_n > 0 else 32
    if len(df) > N:
        # try stratified by label, else fallback to random sample
        try:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=N, random_state=cfg.seed)
            idx, _ = next(sss.split(
                np.zeros((len(df), 1)),
                df[cfg.label_col].values
            ))
            df_demo = df.iloc[idx].copy()
        except Exception:
            df_demo = df.sample(n=N, random_state=cfg.seed).copy()
    else:
        df_demo = df.copy()

    print(f"[DEMO] scoring {len(df_demo)} image(s)")
    demo_ds = CXRDataset(df_demo, cfg, mode="val")
    demo_loader = DataLoader(
        demo_ds,
        batch_size=max(1, cfg.batch_size * 2),
        shuffle=False,
        **_loader_kwargs(cfg),
    )

    # Load checkpoints
    ckpts = _glob_ckpts(cfg.ckpt_dir, cfg.weights_path)
    if not cfg.ensemble_all_ckpts:
        ckpts = ckpts[:1]

    print(f"[DEMO] loading {len(ckpts)} checkpoint(s):")
    for p in ckpts:
        print("       -", p)

    models = [_load_model_from_ckpt(p, cfg) for p in ckpts]

    # Predict with ensemble
    y_true, y_prob = _predict_proba_ensemble(models, demo_loader, cfg)

    # Save CSV
    out_dir = ensure_dir(cfg.out_dir)
    out_csv = os.path.join(out_dir, f"demo_predictions_{cfg.model_name}.csv")

    out_df = df_demo[[cfg.subject_col, cfg.study_col, cfg.path_col, cfg.label_col]].copy()
    out_df["y_prob"] = y_prob
    out_df["y_pred"] = (y_prob >= 0.5).astype(int)
    out_df.to_csv(out_csv, index=False)

    print(f"[DEMO] saved predictions -> {out_csv}")

    # Quick metrics
    try:
        auc = skm.roc_auc_score(y_true, y_prob)
        ap = skm.average_precision_score(y_true, y_prob)
        acc = skm.accuracy_score(y_true, (y_prob >= 0.5).astype(int))
        print(f"[DEMO] AUC={auc:.4f}  AP={ap:.4f}  ACC={acc:.4f}")
    except Exception:
        pass

    print(out_df.head(min(5, len(out_df))))
    print(f"[DEMO] end   {_now_str()}")
