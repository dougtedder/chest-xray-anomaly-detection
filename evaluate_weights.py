# eval_weights.py
#
# eval_weights.py
#
# Example usage:
#
# 1) Score a handful of images with the newest checkpoint(s), ensemble all folds:
#
#    python evaluate_weights.py \
#       --csv data/MIMIC-CXR_Study_Data.csv \
#       --img-root <path that contains root mimic-cxr-jpg> \
#       --model resnet50 \
#       --img-size 224 \
#       --bs 192 \
#       --trial-n 20 \
#       --ckpt-dir checkpoints \
#       --out-dir output
# python evaluate_weights.py --csv data/MIMIC-CXR_Study_Data.csv --img-root "<path to images>" --trial-n 20 --ckpt-dir ".\checkpoints_resnet_trial" --out-dir output
#
# 2) Same thing, but ONLY use one specific checkpoint file instead of ensembling:
#
#    python evaluate_weights.py \
#       --csv data/MIMIC-CXR_Study_Data.csv \
#       --img-root <path that contains root mimic-cxr-jpg> \
#       --model resnet50 \
#       --bs 192 \
#       --trial-n 20 \
#       --weights-path checkpoints/resnet50_fold3.pt \
#       --no-ensemble \
#       --out-dir output
#
# What this script does:
#   - Loads your CSV of studies / images / labels.
#   - Filters to rows that actually have images (unless you pass --no-have-image-filter).
#   - Samples N rows (N = --trial-n; default 32). Tries to keep class balance.
#   - Builds a CXRDataset + DataLoader with the right transforms and batch size.
#   - Loads checkpoint(s):
#       * If --weights-path is given, use that file.
#       * Otherwise, glob *.pt in --ckpt-dir (e.g. per-fold checkpoints).
#       * If you do NOT pass --no-ensemble, it ensembles them by averaging logits.
#   - Runs inference (no training).
#   - Writes CSV predictions to --out-dir/demo_predictions_<model>.csv
#       Columns include subject_id, study_id, path, label, y_prob, y_pred.
#   - Prints quick metrics on that sample (AUC, AP, ACC).

import os
import sys
import argparse
import torch

# Make sure we can import cxr_classify (which lives in ./src/cxr_classify)
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(THIS_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cxr_classify.utils import Cfg, set_seed
from cxr_classify.eval import run_weights_and_trial


def parse_args():
    p = argparse.ArgumentParser("Evaluate saved checkpoints on a sample of images")

    # Data paths
    p.add_argument(
        "--csv",
        type=str,
        default=None,
        help="CSV with columns: subject_id, study_id, jpg_path, has_anomaly[, have_image]",
    )
    p.add_argument(
        "--img-root",
        type=str,
        default=None,
        help="Base dir to prepend to jpg_path (if paths are relative)",
    )

    # Model / arch / image size
    # NOTE: --model is optional because it has default='resnet50'
    p.add_argument(
        "--model",
        type=str,
        default="resnet50",
        choices=["resnet34", "resnet50", "resnet101"],
        help="Backbone architecture to rebuild before loading weights (default: resnet50)",
    )
    p.add_argument(
        "--img-size",
        type=int,
        default=224,
        help="Resize square dimension fed to the backbone (default: 224)",
    )

    # Batch / sampling
    p.add_argument(
        "--bs",
        type=int,
        default=32,
        help="Batch size for inference (internally we often use up to bs*2)",
    )
    p.add_argument(
        "--trial-n",
        type=int,
        default=32,
        help=(
            "How many rows/images to score. "
            "If 0, fallback is 32. If dataset is smaller than that, we just use all."
        ),
    )
    p.add_argument(
        "--no-have-image-filter",
        action="store_true",
        help="Do NOT require have_image==1 in the CSV (by default we filter to have_image==1)",
    )

    # Checkpoint / output
    p.add_argument(
        "--ckpt-dir",
        type=str,
        default="checkpoints",
        help="Directory that holds checkpoint .pt files (e.g. fold checkpoints)",
    )
    p.add_argument(
        "--weights-path",
        type=str,
        default=None,
        help=(
            "Path to a single checkpoint .pt. "
            "If provided, we evaluate ONLY that checkpoint. "
            "If not provided, we'll glob *.pt in --ckpt-dir."
        ),
    )
    p.add_argument(
        "--no-ensemble",
        action="store_true",
        help="Don't ensemble. Use only the newest (or the provided --weights-path).",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="output",
        help="Where to save demo_predictions_<model>.csv and plots/metrics",
    )

    # Repro / determinism
    p.add_argument(
        "--strict-determinism",
        action="store_true",
        help=(
            "Force deterministic runs (slower; good for debugging). "
            "If not set, we'll leave cudnn.benchmark=True for throughput."
        ),
    )

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Build config using our shared Cfg dataclass
    cfg = Cfg()

    # ----- data / model setup -----
    if args.csv:
        cfg.csv_path = args.csv
    if args.img_root:
        cfg.img_root = args.img_root

    # model & preprocessing details
    cfg.model_name = args.model          # optional flag, defaults to "resnet50"
    cfg.img_size = args.img_size

    # ----- batching / sampling behavior -----
    cfg.batch_size = args.bs
    cfg.trial_n = args.trial_n
    cfg.require_have_image = (not args.no_have_image_filter)

    # ----- checkpoint / output behavior -----
    cfg.ckpt_dir = args.ckpt_dir
    cfg.weights_path = args.weights_path
    cfg.ensemble_all_ckpts = (not args.no_ensemble)
    cfg.out_dir = args.out_dir

    # this mode means "just evaluate checkpoints on N samples"
    cfg.load_weights_and_trial = True

    # ----- reproducibility / perf knobs -----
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

    # ----- run the actual evaluation / scoring -----
    run_weights_and_trial(cfg)