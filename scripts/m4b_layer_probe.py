"""M4.5 diagnostic — per-layer linear-probe controls (representation layers).

Answers "which depth carries the strongest burn-scar information?" using ONLY the
already-cached frozen representations. Trains a single 1x1 conv probe on ONE frozen
layer (1024 channels) at a time — layer 5, 11, 17, 23 — under the IDENTICAL folds,
supervised pixel budget (<=2048 px/chip), inner threshold policy (maximize burned
Dice on a 99-point grid), and optimization budget (AdamW lr=1e-3, wd=1e-4, max 50
epochs, patience 5, BCE + pos_weight) as the M4b multi-layer concatenation probe.

This is a diagnostic control only: no layer-combination search, no decoder, no
fine-tuning, no outer-test tuning.

Usage (from repo root):
  python scripts/m4b_layer_probe.py --layers 5,11,17,23
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.paths import METADATA_ROOT, RESULTS_ROOT  # noqa: E402
from src.data.splits import SPLITS_DIR  # noqa: E402
from src.evaluation.bootstrap import summarize_events  # noqa: E402
from src.evaluation.metrics import per_chip_metrics  # noqa: E402
from src.models import prithvi  # noqa: E402
from m4b_linear_probe import LinearProbe  # noqa: E402
from _m5_common import (  # noqa: E402
    SEED, CAP, OPT, METRIC_COLS, _frozen_features, _sigmoid, eval_chip_logits,
    fold_val_dice, load_mask, train_model,
)

OUT_ROOT = os.path.join(RESULTS_ROOT, "m4_5_layers")


def make_load_features(layer):
    idx = prithvi.SELECTED_LAYERS.index(layer)

    def load_features(image_id, split_dir):
        return _frozen_features(image_id)[idx].unsqueeze(0).float()
    return load_features


def run_layer(layer):
    load_features = make_load_features(layer)
    out_dir = os.path.join(OUT_ROOT, f"layer{layer}")
    os.makedirs(out_dir, exist_ok=True)

    attrs = pd.read_csv(os.path.join(METADATA_ROOT, "event_attributes.csv"))
    primary = attrs[attrs["incid_type"] == "Wildfire"].copy()
    img_split = dict(zip(primary["image_id"], primary["split"]))
    inner = pd.read_csv(os.path.join(SPLITS_DIR, "split_k5_event_inner_seed42.csv"))
    assert set(inner["event_id"]) == set(primary["event_id"])

    oof_all, fold_rows = [], []
    for f in sorted(inner["outer_fold"].unique()):
        grp = inner[inner["outer_fold"] == f]
        train_rows = grp[grp["role"] == "train"]
        val_rows = grp[grp["role"] == "val"]
        test_rows = grp[grp["role"] == "test"]

        n_pos = n_neg = 0
        for image_id in train_rows["image_id"]:
            m = load_mask(image_id, img_split[image_id])
            n_pos += int((m == 1).sum()); n_neg += int((m == 0).sum())
        pos_weight = n_neg / n_pos if n_pos else 1.0

        torch.manual_seed(SEED)
        probe, best = train_model(LinearProbe(in_ch=1024), load_features,
                                  train_rows, val_rows, img_split, pos_weight)
        val_dice, thr = fold_val_dice(probe, load_features, val_rows, img_split)

        for image_id, event_id in zip(test_rows["image_id"],
                                      test_rows["event_id"]):
            lv, yv = eval_chip_logits(probe, load_features, image_id, img_split[image_id])
            yp = _sigmoid(lv)
            m = per_chip_metrics(yv, yp, thr)
            oof_all.append({"event_id": event_id, "image_id": image_id,
                            "fold": f, "threshold": thr, **m})

        fold_rows.append({"fold": f, "threshold": thr, "inner_val_dice": val_dice,
                          "best_epoch": best["epoch"], "train_loss": best["loss"]})
        print(f"[layer{layer}] fold {f}: thr={thr:.4f} val_dice={val_dice:.4f} "
              f"best_epoch={best['epoch']} loss={best['loss']:.4f}")

    oof = pd.DataFrame(oof_all)
    assert oof["event_id"].is_unique and len(oof) == len(primary)
    oof = oof.sort_values("event_id").reset_index(drop=True)
    oof.to_csv(os.path.join(out_dir, "oof_predictions.csv"), index=False)
    pd.DataFrame(fold_rows).to_csv(os.path.join(out_dir, "fold_summary.csv"),
                                   index=False)
    summary = summarize_events(oof, METRIC_COLS)
    summary.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({"layer": layer, "frozen_features": prithvi.cache_metadata(),
                   "in_channels": 1024, "seed": SEED,
                   "cap_pixels_per_train_chip": CAP, "opt": OPT,
                   "n_primary_events": int(len(primary))}, fh, indent=2)
    print(f"[layer{layer}] done. IoU mean={summary.loc[summary.metric=='iou','mean'].iloc[0]:.4f} "
          f"Dice mean={summary.loc[summary.metric=='dice','mean'].iloc[0]:.4f} "
          f"AUROC mean={summary.loc[summary.metric=='auroc','mean'].iloc[0]:.4f}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="5,11,17,23",
                    help="comma-separated Prithvi layer numbers")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",")]
    os.makedirs(OUT_ROOT, exist_ok=True)
    for layer in layers:
        run_layer(layer)


if __name__ == "__main__":
    main()
