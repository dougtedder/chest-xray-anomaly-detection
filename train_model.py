# train_model.py
"""
Usage example:
   python train_model.py `
     --csv data/MIMIC-CXR_Study_Data.csv `
     --img-root <path that contains root mimic-cxr-jpg> `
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

    python train_model.py --csv data/MIMIC-CXR_Study_Data.csv `
        --img-root "raw_data" `
        --no-onecycle --epochs 40 --bs 192 --plateau 1 --plateau_patience 2 `
        --plateau_factor 0.2 --plateau_min_lr 1e-6 --trial-n 100 --out-dir output
"""


import os
import sys
import argparse
import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(THIS_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cxr_classify.utils import Cfg, set_seed
from cxr_classify.train import run_cv
#from cxr_classify.eval import run_weights_and_trial


def parse_args():
    p = argparse.ArgumentParser("ResNet CV on MIMIC-CXR-JPG")

    # data / IO
    p.add_argument("--csv", type=str, default=None,
                   help="CSV with columns: subject_id, study_id, jpg_path, has_anomaly[, have_image]")
    p.add_argument("--img-root", type=str, default=None,
                   help="Base dir to prepend to jpg_path (if paths are relative)")
    p.add_argument("--ckpt-dir", type=str, default="checkpoints_resnet_trial")
    p.add_argument("--out-dir", type=str, default="Model Output")

    # model / training shape
    p.add_argument("--model", type=str, default="resnet50",
                   choices=["resnet34", "resnet50", "resnet101"])
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--bs", type=int, default=32, help="Batch size")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--folds", type=int, default=5)

    # dataset limiting / balance
    p.add_argument("--trial-n", type=int, default=0,
                   help="0 = full dataset; else cap total rows to this")
    p.add_argument("--balance", type=str, default="pos_weight",
                   choices=["pos_weight", "sampler"],
                   help="Class imbalance handling")
    p.add_argument("--no-have-image-filter", action="store_true",
                   help="Do not require have_image==1")

    # LR / schedulers / early stop
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--plateau", type=int, default=1,
                   help="1 to enable ReduceLROnPlateau; 0 to disable")
    p.add_argument("--plateau_patience", type=int, default=2)
    p.add_argument("--plateau_factor", type=float, default=0.2)
    p.add_argument("--plateau_min_lr", type=float, default=1e-6)
    p.add_argument("--es-patience", type=int, default=4)
    p.add_argument("--es-min-delta", type=float, default=1e-4)
    p.add_argument("--es-warmup", type=int, default=0)

    # OneCycle / alt schedulers
    p.add_argument("--no-onecycle", action="store_true",
                   help="Disable OneCycleLR; use CosineAnnealingLR or Plateau instead")

    # freeze/unfreeze config
    p.add_argument("--freeze-epochs", type=int, default=2,
                   help="Train head only for this many epochs, then unfreeze backbone")
    p.add_argument("--head-lr1", type=float, default=1e-3,
                   help="LR for head during the frozen phase")
    p.add_argument("--backbone-lr2", type=float, default=1e-5,
                   help="LR for backbone after unfreezing")
    p.add_argument("--head-lr2", type=float, default=1e-4,
                   help="LR for head after unfreezing")

    # reproducibility / performance toggles
    p.add_argument("--strict-determinism", action="store_true",
                   help="Deterministic (slower; good for debugging)")

    # ===== Demo / weights run =====
    #p.add_argument("--load-weights-and-trial", action="store_true",
    #               help="Load saved weights and score N=trial-n images from the CSV (no training).")
    #p.add_argument("--weights-path", type=str, default=None,
    #               help="Optional explicit path to a checkpoint .pt. If omitted, use newest/all in --ckpt-dir.")
    #p.add_argument("--no-ensemble", action="store_true",
    #               help="Disable ensembling; use only the newest single checkpoint.")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    cfg = Cfg()
    if args.csv:
        cfg.csv_path = args.csv
    if args.img_root:
        cfg.img_root = args.img_root

    cfg.model_name = args.model
    cfg.img_size = args.img_size
    cfg.epochs = args.epochs
    cfg.batch_size = args.bs
    cfg.lr = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.n_folds = args.folds
    cfg.trial_n = args.trial_n
    cfg.balance_mode = args.balance
    cfg.onecycle = (not args.no_onecycle)
    cfg.require_have_image = (not args.no_have_image_filter)
    cfg.ckpt_dir = args.ckpt_dir
    cfg.out_dir = args.out_dir

    # plateau / patience
    cfg.plateau = bool(args.plateau)
    cfg.plateau_patience = args.plateau_patience
    cfg.plateau_factor = args.plateau_factor
    cfg.plateau_min_lr = args.plateau_min_lr
    cfg.es_patience = args.es_patience
    cfg.es_min_delta = args.es_min_delta
    cfg.es_warmup = args.es_warmup

    # freeze/unfreeze
    cfg.freeze_epochs = args.freeze_epochs
    cfg.head_lr1 = args.head_lr1
    cfg.backbone_lr2 = args.backbone_lr2
    cfg.head_lr2 = args.head_lr2

    # demo / weights mode
    #cfg.load_weights_and_trial = bool(args.load_weights_and_trial)
    #cfg.weights_path = args.weights_path
    #cfg.ensemble_all_ckpts = (not args.no_ensemble)

    print(
        f"[Config] scheduler: onecycle={cfg.onecycle} "
        f"plateau={cfg.plateau} lr={cfg.lr} "
        f"patience={cfg.plateau_patience} "
        f"factor={cfg.plateau_factor} "
        f"min_lr={cfg.plateau_min_lr}"
    )

    if args.strict_determinism:
        set_seed(cfg.seed, strict=True)
        torch.backends.cudnn.benchmark = False
    else:
        set_seed(cfg.seed, strict=False)
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    # branch: demo vs full CV
#    if cfg.load_weights_and_trial:
#        run_weights_and_trial(cfg)
#    else:
    run_cv(cfg)
