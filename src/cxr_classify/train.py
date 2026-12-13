# src/train.py
import os
import time
import json
import gc
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import sklearn.metrics as skm
from sklearn.model_selection import (
    StratifiedGroupKFold,
    GroupShuffleSplit,
    StratifiedShuffleSplit,
)

from cxr_classify.utils import (
    Cfg,
    set_seed,
    _now_str,
    _fmt_dur,
    ensure_dir,
)
from cxr_classify.data import (
    CXRDataset,
    _loader_kwargs,
    get_weighted_sampler,
    CudaPrefetcher,
)
from cxr_classify.model import build_model
from cxr_classify.eval import (
    evaluate,
    predict_proba,
    plot_and_save_roc,
    plot_and_save_pr,
    plot_and_save_calibration,
    plot_and_save_confusion,
)


def _current_lr(opt):
    return [g["lr"] for g in opt.param_groups]


def train_one_fold(fold: int, train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: Cfg):
    fold_t0 = time.time()
    print(f"[Fold {fold}] start {_now_str()}")

    try:
        model = build_model(cfg).to(cfg.device)
        model = model.to(memory_format=torch.channels_last)

        train_ds = CXRDataset(train_df, cfg, mode="train")
        val_ds = CXRDataset(val_df, cfg, mode="val")

        # imbalance handling
        if cfg.balance_mode == "sampler":
            sampler = get_weighted_sampler(train_df, cfg)
            train_loader = DataLoader(
                train_ds,
                batch_size=cfg.batch_size,
                sampler=sampler,
                drop_last=True,
                **_loader_kwargs(cfg),
            )
            criterion = nn.BCEWithLogitsLoss()
        else:
            train_loader = DataLoader(
                train_ds,
                batch_size=cfg.batch_size,
                shuffle=True,
                **_loader_kwargs(cfg),
            )
            counts = train_df[cfg.label_col].value_counts()
            n0, n1 = int(counts.get(0, 1)), int(counts.get(1, 1))
            pos_w = torch.tensor([n0 / max(n1, 1)], device=cfg.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.batch_size * 2,
            shuffle=False,
            **_loader_kwargs(cfg),
        )

        # helpers to split params into backbone vs head
        def _is_backbone_name(n: str) -> bool:
            return n.startswith(("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"))

        def _split_head_backbone(named_params):
            bb, head = [], []
            for n, p in named_params:
                (bb if _is_backbone_name(n) else head).append((n, p))
            return bb, head

        def _split_decay(named_params):
            decay, no_decay = [], []
            for n, p in named_params:
                if not p.requires_grad:
                    continue
                if n.endswith("bias") or ("bn" in n.lower()):
                    no_decay.append(p)
                else:
                    decay.append(p)
            return decay, no_decay

        # Phase 1: freeze backbone, train head only
        for n, p in model.named_parameters():
            if _is_backbone_name(n):
                p.requires_grad = False
            else:
                p.requires_grad = True

        freeze_epochs = max(1, int(getattr(cfg, "freeze_epochs", 2)))
        did_unfreeze = False
        print(f"[Freeze] Training head-only for {freeze_epochs} epoch(s) before unfreezing.")

        # Phase 1 optimizer (head only)
        _, head_named = _split_head_backbone(model.named_parameters())
        decay_h, no_decay_h = _split_decay(head_named)
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": decay_h,
                    "lr": getattr(cfg, "head_lr1", 1e-3),
                    "weight_decay": max(cfg.weight_decay, 5e-4),
                },
                {
                    "params": no_decay_h,
                    "lr": getattr(cfg, "head_lr1", 1e-3),
                    "weight_decay": 0.0,
                },
            ]
        )

        # Scheduler setup
        if cfg.onecycle:
            steps_per_epoch = len(train_loader)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=cfg.head_lr1,
                epochs=cfg.epochs,
                steps_per_epoch=steps_per_epoch,
                pct_start=cfg.pct_start,
                div_factor=cfg.div_factor,
                final_div_factor=cfg.final_div_factor,
                anneal_strategy="cos",
            )
        elif getattr(cfg, "plateau", True):
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=cfg.plateau_factor,
                patience=cfg.plateau_patience,
                threshold=1e-4,
                cooldown=0,
                min_lr=cfg.plateau_min_lr,
            )
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=cfg.epochs
            )

        scaler = torch.amp.GradScaler(
            "cuda", enabled=(cfg.use_fp16 and cfg.device == "cuda")
        )

        # tracking best
        best_auc = -1.0
        best_epoch = -1
        es_wait = 0

        # make checkpoint dir
        os.makedirs(cfg.ckpt_dir, exist_ok=True)
        best_path = os.path.join(cfg.ckpt_dir, f"{cfg.model_name}_fold{fold}.pt")

        # log dataloader config
        print(
            f"[DataLoader] fold={fold} train: bs={cfg.batch_size}, "
            f"workers={train_loader.num_workers}, "
            f"pin={train_loader.pin_memory}, "
            f"persistent={train_loader.persistent_workers}"
        )
        print(
            f"[DataLoader] fold={fold} val:   bs={val_loader.batch_size}, "
            f"workers={val_loader.num_workers}, "
            f"pin={val_loader.pin_memory}, "
            f"persistent={val_loader.persistent_workers}"
        )

        history = []

        for epoch in range(1, cfg.epochs + 1):
            # one-time unfreeze boundary
            if (not did_unfreeze) and (epoch == freeze_epochs + 1):
                for n, p in model.named_parameters():
                    if _is_backbone_name(n):
                        p.requires_grad = True

                bb_named, head_named = _split_head_backbone(model.named_parameters())
                decay_b, no_decay_b = _split_decay(bb_named)
                decay_h, no_decay_h = _split_decay(head_named)

                optimizer = torch.optim.AdamW(
                    [
                        {
                            "params": decay_b,
                            "lr": getattr(cfg, "backbone_lr2", 1e-5),
                            "weight_decay": max(cfg.weight_decay, 5e-4),
                        },
                        {
                            "params": no_decay_b,
                            "lr": getattr(cfg, "backbone_lr2", 1e-5),
                            "weight_decay": 0.0,
                        },
                        {
                            "params": decay_h,
                            "lr": getattr(cfg, "head_lr2", 1e-4),
                            "weight_decay": max(cfg.weight_decay, 5e-4),
                        },
                        {
                            "params": no_decay_h,
                            "lr": getattr(cfg, "head_lr2", 1e-4),
                            "weight_decay": 0.0,
                        },
                    ]
                )

                if cfg.onecycle:
                    steps_per_epoch = len(train_loader)
                    scheduler = torch.optim.lr_scheduler.OneCycleLR(
                        optimizer,
                        max_lr=max(
                            getattr(cfg, "head_lr2", 1e-4),
                            getattr(cfg, "backbone_lr2", 1e-5),
                        ),
                        epochs=max(1, cfg.epochs - cfg.freeze_epochs),
                        steps_per_epoch=steps_per_epoch,
                        pct_start=cfg.pct_start,
                        div_factor=cfg.div_factor,
                        final_div_factor=cfg.final_div_factor,
                        anneal_strategy="cos",
                    )
                elif getattr(cfg, "plateau", True):
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer,
                        mode="max",
                        factor=cfg.plateau_factor,
                        patience=cfg.plateau_patience,
                        threshold=1e-4,
                        cooldown=0,
                        min_lr=cfg.plateau_min_lr,
                    )
                else:
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer, T_max=max(1, cfg.epochs - cfg.freeze_epochs)
                    )

                scaler = torch.amp.GradScaler(
                    "cuda", enabled=(cfg.use_fp16 and cfg.device == "cuda")
                )

                did_unfreeze = True
                print(
                    f"[Unfreeze] Epoch {epoch}: backbone unfrozen; "
                    f"LRs -> backbone {getattr(cfg,'backbone_lr2',1e-5):g}, "
                    f"head {getattr(cfg,'head_lr2',1e-4):g}"
                )

            # -----------------
            # TRAIN
            # -----------------
            model.train()
            running_loss = 0.0
            t0 = time.time()

            for x, y, *_ in CudaPrefetcher(train_loader, cfg.device):
                x = x.contiguous(memory_format=torch.channels_last)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type="cuda",
                    enabled=(cfg.use_fp16 and cfg.device == "cuda"),
                ):
                    logits = model(x).squeeze(1)
                    loss = criterion(logits, y)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                if cfg.onecycle and getattr(optimizer, "_step_count", 0) >= 1:
                    scheduler.step()

                running_loss += loss.item() * x.size(0)

            train_loss = running_loss / len(train_loader.dataset)

            # -----------------
            # VALIDATE
            # -----------------
            metrics = evaluate(model, val_loader, cfg.device)
            auc, acc, f1 = (
                float(metrics["auc"]),
                float(metrics["acc"]),
                float(metrics["f1"]),
            )
            dt = time.time() - t0

            history.append(
                {"epoch": int(epoch), "auc": auc, "acc": acc, "f1": f1}
            )

            print(
                f"[Fold {fold}] Epoch {epoch:02d}/{cfg.epochs} "
                f"| loss {train_loss:.4f} | val AUC {auc:.4f} "
                f"| ACC {acc:.4f} | F1 {f1:.4f} | {dt:.1f}s"
            )

            # clean up to avoid memory creep
            del metrics
            if cfg.device == "cuda":
                torch.cuda.empty_cache()
                if (epoch % 5) == 0:
                    gc.collect()

            # -----------------
            # SCHEDULER STEP (epoch-level)
            # -----------------
            if not cfg.onecycle:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    prev_lrs = _current_lr(optimizer)
                    scheduler.step(float(auc))
                    new_lrs = _current_lr(optimizer)

                    if any(n < p for p, n in zip(prev_lrs, new_lrs)):
                        print(
                            f"[LR][Plateau] Reduced: {prev_lrs} -> {new_lrs} "
                            f"(factor={cfg.plateau_factor}, "
                            f"min_lr={cfg.plateau_min_lr})"
                        )
                else:
                    scheduler.step()

            # -----------------
            # EARLY STOPPING (manual patience on AUC)
            # -----------------
            improved = (not np.isnan(auc)) and (auc > best_auc + cfg.es_min_delta)
            if improved:
                best_auc = auc
                best_epoch = epoch
                es_wait = 0

                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "cfg": asdict(cfg),
                        "fold": fold,
                        "epoch": epoch,
                        "metrics": {"auc": auc, "acc": acc, "f1": f1},
                    },
                    best_path,
                )
            else:
                es_wait += 1

            if epoch >= cfg.es_warmup and es_wait >= cfg.es_patience:
                print(
                    f"[EarlyStop] No improvement in {es_wait} epochs "
                    f"(best AUC={best_auc:.4f} at epoch {best_epoch}). Stopping."
                )
                break

        print(
            f"[Fold {fold}] best AUC: {best_auc:.4f} "
            f"(epoch {best_epoch}) -> saved {best_path}"
        )
        return best_path

    finally:
        fold_elapsed = time.time() - fold_t0
        print(f"[Fold {fold}] end   {_now_str()} | elapsed {_fmt_dur(fold_elapsed)}")


def run_cv(cfg: Cfg):
    """
    Full training driver:
    - load CSV
    - filter images / trial subset
    - StratifiedGroupKFold CV
    - train_one_fold() per fold
    - collect metrics
    - save OOF predictions, plots, summary json
    """

    run_t0 = time.time()
    print(f"[RUN] start {_now_str()}")

    # perf toggles
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    set_seed(cfg.seed, strict=False)

    print(
        f"[CONFIG] model={cfg.model_name} img_size={cfg.img_size} "
        f"epochs={cfg.epochs} bs={cfg.batch_size} balance={cfg.balance_mode} "
        f"onecycle={cfg.onecycle} device={cfg.device} "
        f"csv={cfg.csv_path} img_root={cfg.img_root}"
    )

    # --- load CSV
    print(os.getcwd())
    print(cfg.csv_path)

    df = pd.read_csv(os.path.join(os.getcwd(), cfg.csv_path))

    # sanity checks
    for col in [cfg.subject_col, cfg.path_col, cfg.label_col]:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    df[cfg.label_col] = df[cfg.label_col].astype(int)

    # filter rows where we actually have the image
    if cfg.require_have_image and "have_image" in df.columns:
        df = df[df["have_image"] == 1].reset_index(drop=True)

    # trial subset support
    n_total = len(df)
    if cfg.trial_n and n_total > cfg.trial_n:
        frac = max(cfg.trial_n / n_total, 1.0 / n_total)

        gss = GroupShuffleSplit(
            n_splits=1, train_size=frac, random_state=cfg.seed
        )
        idx, _ = next(
            gss.split(
                np.zeros((n_total, 1)),
                df[cfg.label_col].values,
                groups=df[cfg.subject_col].values,
            )
        )
        df_small = df.iloc[idx].copy()

        if len(df_small) > cfg.trial_n:
            df_small = df_small.sample(n=cfg.trial_n, random_state=cfg.seed)

        if (
            df_small[cfg.label_col].nunique() < 2
            and df[cfg.label_col].nunique() >= 2
        ):
            sss = StratifiedShuffleSplit(
                n_splits=1,
                train_size=min(cfg.trial_n, n_total),
                random_state=cfg.seed,
            )
            idx2, _ = next(
                sss.split(
                    np.zeros((n_total, 1)),
                    df[cfg.label_col].values,
                )
            )
            df_small = df.iloc[idx2].copy()
            if len(df_small) > cfg.trial_n:
                df_small = df_small.sample(
                    n=cfg.trial_n, random_state=cfg.seed
                )

        df = df_small.reset_index(drop=True)
        print(
            f"Trial run: using {len(df)} rows (from {n_total}). "
            f"Class balance ->\n{df[cfg.label_col].value_counts().sort_index()}"
        )

    # StratifiedGroupKFold split (group=subject_id so patient doesn't leak)
    X = np.zeros((len(df), 1))
    y = df[cfg.label_col].values
    groups = df[cfg.subject_col].values

    sgkf = StratifiedGroupKFold(
        n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed
    )

    ensure_dir(cfg.out_dir)

    per_fold_csv_rows = []
    fold_ckpts, fold_metrics = [], []

    for fold, (tr_idx, va_idx) in enumerate(
        sgkf.split(X, y, groups=groups), start=1
    ):
        train_df = df.iloc[tr_idx].reset_index(drop=True)
        val_df = df.iloc[va_idx].reset_index(drop=True)

        print(f"\n===== Fold {fold}/{cfg.n_folds} =====")
        print(train_df[cfg.label_col].value_counts().rename("train label counts"))
        print(val_df[cfg.label_col].value_counts().rename("val label counts"))

        ckpt_path = train_one_fold(fold, train_df, val_df, cfg)
        fold_ckpts.append(ckpt_path)

        # Evaluate best checkpoint on this fold's val data
        model = build_model(cfg).to(cfg.device)
        state = torch.load(ckpt_path, map_location=cfg.device)
        model.load_state_dict(state["state_dict"])
        val_loader = DataLoader(
            CXRDataset(val_df, cfg, mode="val"),
            batch_size=cfg.batch_size * 2,
            shuffle=False,
            **_loader_kwargs(cfg),
        )

        y_true, y_prob = predict_proba(model, val_loader, cfg)

        y_pred = (y_prob >= 0.5).astype(int)
        metrics = {
            "auc": skm.roc_auc_score(y_true, y_prob),
            "acc": skm.accuracy_score(y_true, y_pred),
            "f1": skm.f1_score(y_true, y_pred),
            "brier": skm.brier_score_loss(y_true, y_prob),
            "fold": fold,
        }
        fold_metrics.append(metrics)

        # Save per-fold predictions for OOF aggregation
        val_ids = val_df[[cfg.subject_col, cfg.study_col]].copy()
        val_ids["y_true"] = y_true
        val_ids["y_prob"] = y_prob
        val_ids["y_pred"] = y_pred
        val_ids["fold"] = fold
        per_fold_csv_rows.append(val_ids)

        # Fold-level plots
        fold_dir = ensure_dir(os.path.join(cfg.out_dir, f"fold_{fold}"))
        plot_and_save_roc(
            y_true,
            y_prob,
            os.path.join(fold_dir, "roc.png"),
            f"ROC (Fold {fold})",
        )
        plot_and_save_pr(
            y_true,
            y_prob,
            os.path.join(fold_dir, "pr.png"),
            f"PR (Fold {fold})",
        )
        brier = plot_and_save_calibration(
            y_true,
            y_prob,
            os.path.join(fold_dir, "calibration.png"),
            f"Calibration (Fold {fold})",
        )
        plot_and_save_confusion(
            y_true,
            y_prob,
            os.path.join(fold_dir, "confusion.png"),
            f"Confusion Matrix (Fold {fold})",
            thresh=0.5,
        )
        metrics["brier"] = float(brier)

    # ----- aggregate OOF predictions across folds -----
    if per_fold_csv_rows:
        all_preds = pd.concat(per_fold_csv_rows, axis=0).reset_index(drop=True)

        all_csv_path = os.path.join(
            cfg.out_dir, f"oof_predictions_{cfg.model_name}.csv"
        )
        all_preds.to_csv(all_csv_path, index=False)
        print(f"Saved OOF predictions to {all_csv_path}")

        # overlay ROC/PR by fold
        try:
            plt.figure()
            for m, (fold, rows) in enumerate(
                all_preds.groupby("fold"), start=1
            ):
                y_t = rows["y_true"].values
                y_p = rows["y_prob"].values
                fpr, tpr, _ = skm.roc_curve(y_t, y_p)
                auc_f = skm.roc_auc_score(y_t, y_p)
                plt.plot(fpr, tpr, label=f"Fold {fold} (AUC {auc_f:.3f})")
            plt.plot([0, 1], [0, 1], "--", color="gray")
            plt.xlabel("FPR")
            plt.ylabel("TPR")
            plt.title("ROC by Fold")
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(
                os.path.join(
                    cfg.out_dir, f"roc_by_fold_{cfg.model_name}.png"
                ),
                dpi=150,
            )
            plt.close()

            plt.figure()
            for m, (fold, rows) in enumerate(
                all_preds.groupby("fold"), start=1
            ):
                p, r, _ = skm.precision_recall_curve(
                    rows["y_true"].values,
                    rows["y_prob"].values,
                )
                ap = skm.average_precision_score(
                    rows["y_true"].values,
                    rows["y_prob"].values,
                )
                plt.plot(r, p, label=f"Fold {fold} (AP {ap:.3f})")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("PR by Fold")
            plt.legend(loc="lower left")
            plt.tight_layout()
            plt.savefig(
                os.path.join(
                    cfg.out_dir, f"pr_by_fold_{cfg.model_name}.png"
                ),
                dpi=150,
            )
            plt.close()
        except Exception as e:
            print(f"Could not create overlay ROC/PR: {e}")

        # pooled (OOF) calibration + confusion
        y_true_all = all_preds["y_true"].values
        y_prob_all = all_preds["y_prob"].values

        overall_dir = ensure_dir(os.path.join(cfg.out_dir, "overall"))

        brier_overall = plot_and_save_calibration(
            y_true_all,
            y_prob_all,
            os.path.join(overall_dir, "calibration_overall.png"),
            "Calibration (Overall OOF)",
        )

        plot_and_save_confusion(
            y_true_all,
            y_prob_all,
            os.path.join(
                overall_dir,
                "confusion_overall_thr05.png",
            ),
            "Confusion Matrix (Overall OOF)",
            thresh=0.5,
        )

        try:
            overall_auc = skm.roc_auc_score(y_true_all, y_prob_all)
            overall_ap = skm.average_precision_score(
                y_true_all, y_prob_all
            )
        except Exception:
            overall_auc, overall_ap = float("nan"), float("nan")

        with open(
            os.path.join(overall_dir, "overall_oof_metrics.json"), "w"
        ) as f:
            json.dump(
                {
                    "auc": float(overall_auc),
                    "average_precision": float(overall_ap),
                    "brier": float(brier_overall),
                },
                f,
                indent=2,
            )

    # summary across folds
    aucs = [m["auc"] for m in fold_metrics]
    accs = [m["acc"] for m in fold_metrics]
    f1s = [m["f1"] for m in fold_metrics]

    summary = {
        "model": cfg.model_name,
        "n_folds": cfg.n_folds,
        "auc_mean": float(np.nanmean(aucs)),
        "auc_std": float(np.nanstd(aucs)),
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)),
        "f1_std": float(np.std(f1s)),
        "fold_metrics": fold_metrics,
        "checkpoints": fold_ckpts,
    }

    os.makedirs(cfg.ckpt_dir, exist_ok=True)
    print("\nCV Summary:", json.dumps(summary, indent=2))
    with open(
        os.path.join(cfg.ckpt_dir, f"cv_summary_{cfg.model_name}.json"), "w"
    ) as f:
        json.dump(summary, f, indent=2)

    run_elapsed = time.time() - run_t0
    print(f"[RUN] end   {_now_str()} | elapsed {_fmt_dur(run_elapsed)}")
