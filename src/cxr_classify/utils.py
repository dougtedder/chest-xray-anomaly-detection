# src/utils.py
import os
import platform
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


@dataclass
class Cfg:
    # Data / paths
    csv_path: str = "MIMIC-CXR_Study_Data.csv"
    img_root: str | None = None
    label_col: str = "has_anomaly"
    path_col: str = "jpg_path"
    subject_col: str = "subject_id"
    study_col: str = "study_id"
    require_have_image: bool = True

    # CV / training
    n_folds: int = 5
    seed: int = 42
    epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    balance_mode: str = "pos_weight"  # or "sampler"
    trial_n: int = 0  # 0 = full dataset

    # Model
    model_name: str = "resnet50"
    img_size: int = 224
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16: bool = True

    # Scheduler / LR control
    plateau: bool = True
    plateau_patience: int = 2
    plateau_factor: float = 0.2
    plateau_min_lr: float = 1e-6
    es_patience: int = 4
    es_min_delta: float = 1e-4
    es_warmup: int = 0

    onecycle: bool = False
    pct_start: float = 0.1
    div_factor: float = 25.0
    final_div_factor: float = 1e3

    # Freeze / unfreeze strategy
    freeze_epochs: int = 2
    head_lr1: float = 1e-3
    backbone_lr2: float = 1e-5
    head_lr2: float = 1e-4

    # Output/checkpoints
    ckpt_dir: str = "checkpoints_resnet_trial"
    out_dir: str = "Model Output"

    # Demo / inference-only mode
    load_weights_and_trial: bool = False
    weights_path: str | None = None
    ensemble_all_ckpts: bool = True


def set_seed(seed: int = 42, strict: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if strict:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _fmt_dur(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _with_win_long_prefix(p: Path) -> str:
    """
    Add \\?\\ prefix for Windows paths > 240 chars to bypass MAX_PATH.
    No-op on non-Windows.
    """
    s = str(p)
    if platform.system() == "Windows":
        if not s.startswith("\\\\?\\") and len(s) > 240:
            return "\\\\?\\" + s
    return s


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)
    return path
