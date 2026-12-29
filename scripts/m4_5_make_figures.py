"""M4.5 figures — boundary-resolution error curve and diagnostic examples.

Consumes the M4.5 CSVs and the per-event binary maps (RF + Prithvi-linear). No
training. Outputs to results/m4_5/.

Usage (from repo root):
  python scripts/m4_5_make_figures.py
"""
import os
import sys

import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.paths import HLS_BURN_SCARS_DIR, METADATA_ROOT, RESULTS_ROOT  # noqa: E402

OUT = os.path.join(RESULTS_ROOT, "m4_5")
RF_OOF = os.path.join(RESULTS_ROOT, "m2", "event", "m2_event_oof_predictions.csv")
PR_OOF = os.path.join(RESULTS_ROOT, "m4_linear_probe", "m4_event_oof_predictions.csv")
RF_PRED = os.path.join(RESULTS_ROOT, "m2", "event", "preds")
PR_PRED = os.path.join(RESULTS_ROOT, "m4_linear_probe", "preds")

RF_COL = "#2c7fb8"
PR_COL = "#d7191c"
GT_COLORS = {1: "#d7191c", 0: "#bdbdbd", -1: "#000000"}


def _load_rgb_mask(image_id, split_dir):
    mp = os.path.join(HLS_BURN_SCARS_DIR, split_dir, image_id + "_merged.tif")
    with rasterio.open(mp) as ds:
        img = ds.read().astype(np.float32)
    with rasterio.open(mp.replace("_merged.tif", ".mask.tif")) as ds:
        mask = ds.read(1)
    rgb = np.stack([img[2], img[1], img[0]], axis=-1)
    lo = np.percentile(rgb, 2, axis=(0, 1))
    hi = np.percentile(rgb, 98, axis=(0, 1))
    disp = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    return disp, mask


def _mask_rgb(mask):
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=float)
    for val, col in GT_COLORS.items():
        c = np.array([int(col[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])
        out[mask == val] = c
    return out


def _pred_map(event_id, pred_dir, mask):
    p = np.full(mask.shape, -1, np.int8)
    p[mask >= 0] = np.load(os.path.join(pred_dir, f"{event_id}.npy"))
    return p


def fig_boundary(out):
    b = pd.read_csv(os.path.join(out, "m4_5_boundary_error.csv"))
    x = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, b["rf_err_rate"], "-o", color=RF_COL, lw=1.8, ms=5,
            label="spectral RF")
    ax.plot(x, b["pr_err_rate"], "--s", color=PR_COL, lw=1.8, ms=5,
            label="Prithvi linear")
    ax.set_xticks(x)
    ax.set_xticklabels(b["dist_bin"], rotation=45, fontsize=8)
    ax.set_xlabel("distance from ground-truth burn boundary (px)")
    ax.set_ylabel("pixel error rate")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#636363", alpha=0.2, lw=0.5)
    fig.suptitle("Error rate vs distance from burn boundary — RF vs Prithvi linear")
    fig.tight_layout()
    p = os.path.join(out, "fig_m4_5_boundary_error.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def _categories(m):
    strong, fail = 0.5, 0.1
    m["cat"] = "RF_better"
    m.loc[(m.iou_rf >= strong) & (m.iou_pr < strong), "cat"] = "RF_wins"
    m.loc[(m.iou_pr >= strong) & (m.iou_rf < strong), "cat"] = "Prithvi_wins"
    m.loc[(m.iou_rf >= strong) & (m.iou_pr >= strong), "cat"] = "both_good"
    m.loc[(m.iou_rf < fail) & (m.iou_pr < fail), "cat"] = "both_fail"
    m.loc[(m.iou_pr >= m.iou_rf) & (m.cat == "RF_better"), "cat"] = "Prithvi_better"
    return m


def fig_panels(m, img_split, out, k=2):
    mm = _categories(m.dropna(subset=["iou_rf", "iou_pr"]).copy())
    rules = [
        ("Only RF ≥ 0.5\nLowest linear IoU", mm.cat == "RF_wins", "iou_pr", True),
        ("Linear ≥ RF*\nLowest RF IoU", mm.cat.isin(["Prithvi_wins", "Prithvi_better"]),
         "iou_rf", True),
        ("Both ≥ 0.5\nHighest linear IoU", mm.cat == "both_good", "iou_pr", False),
        ("Both < 0.1\nLowest RF IoU", mm.cat == "both_fail", "iou_rf", True),
        ("All events\nLeast area burned", mm.true_burn_fraction_rf.notna(),
         "true_burn_fraction_rf", True),
    ]
    picks = []
    for label, keep, col, ascending in rules:
        subset = mm.loc[keep].sort_values([col, "event_id"], ascending=[ascending, True])
        if not subset.empty:
            picks.append((label, subset.head(k)))
    n_rows = len(picks)
    fig, axes = plt.subplots(n_rows, 4 * k, figsize=(4 * k * 1.6 + 2, n_rows * 1.9 + 1.3),
                             squeeze=False)
    fig.subplots_adjust(left=0.145, right=0.99, bottom=0.10, top=0.90, wspace=0.05, hspace=0.23)
    for ax in axes.flat:
        ax.set_axis_off()
    for ri, (label, sub) in enumerate(picks):
        axes[ri, 0].text(-0.1, 0.5, label, transform=axes[ri, 0].transAxes,
                         ha="right", va="center", weight="bold", fontsize=9)
        for j, (_, row) in enumerate(sub.iterrows()):
            image_id = row["image_id_rf"]
            disp, mask = _load_rgb_mask(image_id, img_split[image_id])
            p_rf = _pred_map(row["event_id"], RF_PRED, mask)
            p_pr = _pred_map(row["event_id"], PR_PRED, mask)
            axs = [axes[ri, 4 * j], axes[ri, 4 * j + 1],
                   axes[ri, 4 * j + 2], axes[ri, 4 * j + 3]]
            panels = [disp, _mask_rgb(mask), _mask_rgb(p_rf), _mask_rgb(p_pr)]
            titles = ["RGB", f"Burned {row['true_burn_fraction_rf']:.1%}",
                      f"RF {row['iou_rf']:.3f}", f"Linear {row['iou_pr']:.3f}"]
            for ax, im, title in zip(axs, panels, titles):
                ax.imshow(im, interpolation="nearest")
                ax.set_title(title, fontsize=9)
    fig.suptitle("Spectral RF and frozen Prithvi linear probe by event IoU", y=0.98)
    fig.text(0.5, 0.055, "*Linear ≥ RF excludes pairs with both IoUs ≥ 0.5 or both < 0.1. "
             "Rows show up to two events each, with ties resolved by event ID.",
             ha="center", fontsize=9)
    fig.text(0.5, 0.03, "Each group shows RGB, the reference mask and both predictions. "
             "Red = burned     ·     Gray = unburned     ·     Black = excluded",
             ha="center", fontsize=9, color="#636363")
    p = os.path.join(out, "fig_m4_5_failure_panels.png")
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def main():
    os.makedirs(OUT, exist_ok=True)
    m = pd.read_csv(RF_OOF).merge(pd.read_csv(PR_OOF), on="event_id",
                                  suffixes=("_rf", "_pr"), validate="one_to_one")
    attrs = pd.read_csv(os.path.join(METADATA_ROOT, "event_attributes.csv"))
    img_split = dict(zip(attrs["image_id"], attrs["split"]))
    figs = [fig_boundary(OUT), fig_panels(m, img_split, OUT)]
    print("figures written:")
    for f in figs:
        print(" ", f)


if __name__ == "__main__":
    main()
