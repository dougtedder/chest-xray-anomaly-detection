# src/data.py
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from cxr_classify.utils import Cfg, _with_win_long_prefix

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _load_image_rgb(img_path: str):
    """
    Returns a 3-channel RGB PIL.Image for torchvision transforms.
    Tolerates truncated JPEGs.
    """
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        return im


class CXRDataset(Dataset):
    """
    Wraps your CSV rows into something PyTorch can batch.
    mode="train" applies RandomAffine + ColorJitter.
    mode="val" is deterministic.
    """

    def __init__(self, df: pd.DataFrame, cfg: Cfg, mode: str = "train"):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg

        if mode == "train":
            self.tfms = transforms.Compose([
                transforms.Resize((cfg.img_size, cfg.img_size)),
                transforms.RandomApply([
                    transforms.RandomAffine(
                        degrees=5, translate=(0.02, 0.02), scale=(0.95, 1.05)
                    )
                ], p=0.5),
                transforms.RandomApply([
                    transforms.ColorJitter(brightness=0.1, contrast=0.1)
                ], p=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])
        else:
            self.tfms = transforms.Compose([
                transforms.Resize((cfg.img_size, cfg.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ])

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, rel_or_abs_path: str):
        """
        Handles relative paths (prepends cfg.img_root),
        resolves to absolute, and adds Windows \\?\\ prefix for long paths.
        """
        pth = Path(rel_or_abs_path)

        if self.cfg.img_root is not None:
            pth = Path(self.cfg.img_root) / pth

        if not pth.is_absolute():
            pth = (Path.cwd() / pth)

        pth = pth.resolve()
        return _with_win_long_prefix(pth)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self._resolve_path(row[self.cfg.path_col])
        y = int(row[self.cfg.label_col])

        try:
            im = _load_image_rgb(img_path)
            x = self.tfms(im)
        except Exception as e:
            raise RuntimeError(f"Failed to load image: {img_path}") from e

        return x, y


def _loader_kwargs(cfg: Cfg):
    """
    Central place to decide num_workers, pin_memory, etc.
    Helps avoid thrash on Windows.
    """
    auto_workers = min(4, max(2, (os.cpu_count() or 4) // 4))

    kw = dict(
        num_workers=auto_workers,
        pin_memory=True,
        persistent_workers=(auto_workers > 0),
    )
    if auto_workers > 0:
        kw["prefetch_factor"] = 2

    return kw


def get_weighted_sampler(train_df: pd.DataFrame, cfg: Cfg) -> WeightedRandomSampler:
    """
    Returns a WeightedRandomSampler for class balancing (if you choose that mode).
    """
    labels = train_df[cfg.label_col].values
    counts = train_df[cfg.label_col].value_counts().to_dict()
    w_per_class = {
        0: 1.0 / max(counts.get(0, 1), 1),
        1: 1.0 / max(counts.get(1, 1), 1),
    }
    weights = np.array([w_per_class[int(y)] for y in labels], dtype=np.float64)

    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(weights),
        replacement=True,
    )


class CudaPrefetcher:
    """
    Moves next batch to GPU on a background CUDA stream (when using CUDA) to hide transfer latency.
    Falls back to plain iteration on CPU.
    """

    def __init__(self, loader: DataLoader, device: str):
        self.loader = iter(loader)
        self.device = device
        self.stream = torch.cuda.Stream() if device.startswith("cuda") else None
        self.next_batch = None
        if self.stream:
            self._preload()

    def _to(self, batch):
        x, y, *rest = batch

        if isinstance(x, torch.Tensor):
            x = x.to(self.device, non_blocking=True)
        else:
            x = torch.as_tensor(x).to(self.device, non_blocking=True)

        y = torch.as_tensor(y, dtype=torch.float32).to(self.device, non_blocking=True)

        return (x, y, *rest)

    def _preload(self):
        try:
            batch = next(self.loader)
        except StopIteration:
            self.next_batch = None
            return
        with torch.cuda.stream(self.stream):
            self.next_batch = self._to(batch)

    def __iter__(self):
        return self

    def __next__(self):
        if self.stream is None:
            # CPU-only path
            return next(self.loader)

        torch.cuda.current_stream().wait_stream(self.stream)
        if self.next_batch is None:
            raise StopIteration
        batch = self.next_batch
        self._preload()
        return batch
