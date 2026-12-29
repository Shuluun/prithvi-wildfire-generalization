"""M6 final figure set for the wildfire cross-event representation study.

Reads the comparison CSVs, local HLS images and masks, and the matching
out-of-fold prediction maps from the same run. No training.

  fig1  study design / evaluation schematic
  fig2  five-model primary performance (event-level distributions + mean/CI)
  fig3  paired decoder-vs-spectral (scatter + per-event delta)
  fig4  performance vs burned fraction
  fig5  diagnostic examples selected by event rank
  fig6  diagnostic summary: linear -> MLP -> spatial decoder

Usage (from repo root):  python scripts/m6_make_figures.py
"""
import os
import sys

import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.paths import HLS_BURN_SCARS_DIR, METADATA_ROOT, RESULTS_ROOT  # noqa: E402
from src.evaluation.bootstrap import bootstrap_ci  # noqa: E402

OUT_DIR = os.path.join(RESULTS_ROOT, "figures", "final")
CMP = os.path.join(RESULTS_ROOT, "m5_compare")

# model registry: key -> (display name, color). Spectral family = cool hues,
# Prithvi readouts = warm hues. Colors chosen for pairwise distinctness + direct
# labels (color is never the sole encoding).
MODELS = {
    "rf":        ("Spectral RF",      "#396790"),
    "spectral":  ("Spectral CNN",     "#00867E"),
    "linear":    ("Prithvi linear",   "#DEA225"),
    "mlp":       ("Prithvi MLP",      "#CF632D"),
    "decoder":   ("Prithvi decoder",  "#AB3865"),
}
ORDER = ["rf", "spectral", "linear", "mlp", "decoder"]
MUTED = "#636363"
GT_COLORS = {1: "#d7191c", 0: "#bdbdbd", -1: "#000000"}


def _col(key, metric):
    return metric if key == "rf" else f"{metric}_{key}"


def load_matrix():
    return pd.read_csv(os.path.join(CMP, "m5_model_matrix.csv"))


def load_attrs():
    a = pd.read_csv(os.path.join(METADATA_ROOT, "event_attributes.csv"))
    return a[a["incid_type"] == "Wildfire"].copy()


def _style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(color=MUTED)
    ax.grid(color=MUTED, alpha=0.18, lw=0.5, axis="y")


def _save(fig, name):
    p = os.path.join(OUT_DIR, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Figure 1 — study design schematic
# ----------------------------------------------------------------------------
def fig1_study_design(n_events):
    fig, ax = plt.subplots(figsize=(12, 3.7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.7)
    ax.axis("off")

    def box(x, y, w, title, detail, fc="#EDF2F6"):
        ax.add_patch(FancyBboxPatch((x, y - 0.55), w, 1.1,
                                    boxstyle="round,pad=0.02,rounding_size=0.12",
                                    edgecolor="none", facecolor=fc))
        ax.text(x + w / 2, y + 0.17, title, ha="center", va="center",
                fontsize=10, weight="bold", color="#183349")
        ax.text(x + w / 2, y - 0.17, detail, ha="center", va="center",
                fontsize=9, color="#253F52")

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=13, lw=1.3, color="#4d4d4d"))

    box(0.05, 2.05, 2.15, "HLS BurnScars", "512 × 512 pixels")
    box(2.65, 2.05, 2.35, f"{n_events} wildfires", "Matched to MTBS")
    box(5.45, 2.05, 2.55, "Five shared folds", "Split by event, seed 42")
    box(8.85, 2.8, 3.1, "Spectral features", "Random forest and CNN", "#DBF2EC")
    box(8.85, 1.3, 3.1, "Frozen Prithvi features", "Linear, MLP and decoder", "#FDEAD8")
    arrow(2.2, 2.05, 2.65, 2.05)
    arrow(5, 2.05, 5.45, 2.05)
    for y in (2.8, 1.3):
        arrow(8, 2.05, 8.85, y)
    ax.text(6, 0.17, "Each model predicts each held-out event once. Scores are paired by event.",
            ha="center", fontsize=10, color="#253F52")
    return _save(fig, "fig1_study_design.png")


# ----------------------------------------------------------------------------
# Figure 2 — five-model primary performance (distributions + mean/CI)
# ----------------------------------------------------------------------------
def fig2_performance(matrix):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric in [(axes[0], "iou"), (axes[1], "auroc")]:
        data, colors, means, los, his = [], [], [], [], []
        for key in ORDER:
            vals = matrix[_col(key, metric)].astype(float)
            finite = vals[np.isfinite(vals)]
            data.append(finite.to_numpy())
            colors.append(MODELS[key][1])
            lo, hi = bootstrap_ci(finite, seed=42)
            means.append(finite.mean())
            los.append(lo)
            his.append(hi)
        bp = ax.boxplot(data, positions=range(len(ORDER)), widths=0.55,
                        showfliers=False, patch_artist=True, medianprops=dict(color="black"))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        for i, d in enumerate(data):
            x = np.random.default_rng(i).uniform(i - 0.22, i + 0.22, len(d))
            ax.scatter(x, d, s=6, color=colors[i], alpha=0.28, linewidths=0, zorder=2)
        xs = np.arange(len(ORDER))
        ax.errorbar(xs, means, yerr=[np.array(means) - np.array(los),
                                     np.array(his) - np.array(means)],
                    fmt="o", color="black", ms=5, lw=1.4, capsize=3, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels([MODELS[k][0].replace(" ", "\n") for k in ORDER], fontsize=9)
        ax.set_ylim(-0.02, 1.02)
        _style_ax(ax)
    axes[0].set_title("Burned-area IoU")
    axes[1].set_title("AUROC")
    fig.suptitle(f"Out-of-fold performance on {len(matrix)} wildfires")
    fig.text(0.5, 0.025, "Colored dots show events. Boxes show the middle 50% and median. "
             "Black dots and bars show means and 95% bootstrap intervals.",
             ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return _save(fig, "fig2_performance.png")


# ----------------------------------------------------------------------------
# Figure 3 — paired decoder vs spectral
# ----------------------------------------------------------------------------
def fig3_paired(matrix):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    s = matrix["iou_spectral"].astype(float)
    d = matrix["iou_decoder"].astype(float)
    ax = axes[0]
    ax.scatter(s, d, s=16, color=MODELS["decoder"][1], alpha=0.5, linewidths=0)
    lim = (0, 1)
    ax.plot(lim, lim, color="black", lw=1.0, ls="--")
    ax.set_xlabel("spectral CNN event IoU")
    ax.set_ylabel("Prithvi decoder event IoU")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_title(f"Decoder IoU higher in {(d > s).sum()} of {len(d)} events", fontsize=11)
    _style_ax(ax)

    delta = (d - s).to_numpy()
    ax = axes[1]
    ax.hist(delta, bins=50, color=MODELS["decoder"][1], edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="black", lw=1.0)
    ax.axvline(delta.mean(), color="#d7191c", lw=1.3, ls="--")
    lo, hi = bootstrap_ci(delta, seed=42)
    ax.set_title(f"Mean Δ = {delta.mean():+.3f}   ·   95% CI [{lo:+.3f}, {hi:+.3f}]",
                 fontsize=11)
    ax.set_xlabel("Δ event IoU (decoder − spectral CNN)")
    ax.set_ylabel("events")
    _style_ax(ax)
    fig.suptitle("Paired event IoU for the Prithvi decoder and spectral CNN")
    fig.tight_layout()
    return _save(fig, "fig3_paired_decoder_vs_spectral.png")


# ----------------------------------------------------------------------------
# Figure 4 — performance vs burned fraction
# ----------------------------------------------------------------------------
def fig4_burnfraction(matrix):
    burn = pd.read_csv(os.path.join(CMP, "m5_burnfraction.csv"))
    bins = ["<0.01", "0.01-0.05", "0.05-0.20", ">=0.20"]
    burn = burn.set_index("burn_bin").reindex(bins)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    # left: binned mean IoU (grouped bars)
    ax = axes[0]
    x = np.arange(len(bins))
    w = 0.16
    for i, key in enumerate(ORDER):
        vals = burn[f"{key}_iou"]
        ax.bar(x + (i - 2) * w, vals, w, color=MODELS[key][1],
               alpha=0.85, label=MODELS[key][0])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={int(n)})" for b, n in burn["n"].fillna(0).items()],
                       fontsize=9)
    ax.set_ylabel("mean event IoU")
    ax.set_ylim(0, 1.02)
    ax.set_title("Mean IoU by burned fraction")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, frameon=False, loc="lower center", ncol=5)
    _style_ax(ax)

    # right: per-event scatter, spectral CNN vs decoder, log-x
    ax = axes[1]
    bf = matrix["true_burn_fraction"].astype(float)
    ax.scatter(bf, matrix["iou_spectral"], s=12, color=MODELS["spectral"][1],
               alpha=0.45, linewidths=0, label="spectral CNN")
    ax.scatter(bf, matrix["iou_decoder"], s=12, color=MODELS["decoder"][1],
               alpha=0.45, linewidths=0, label="Prithvi decoder")
    ax.set_xscale("log")
    ax.set_xlabel("true burned fraction (log)")
    ax.set_ylabel("event IoU")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Spectral CNN and Prithvi decoder by event")
    _style_ax(ax)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, "fig4_burn_fraction.png")


# ----------------------------------------------------------------------------
# Figure 5 — diagnostic cases from the out-of-fold results
# ----------------------------------------------------------------------------
def _load_rgb_mask(image_id, split_dir):
    mp = os.path.join(HLS_BURN_SCARS_DIR, split_dir, image_id + "_merged.tif")
    with rasterio.open(mp) as ds:
        img = ds.read().astype(np.float32)
    with rasterio.open(mp.replace("_merged.tif", ".mask.tif")) as mds:
        mask = mds.read(1)
    rgb = np.stack([img[2], img[1], img[0]], axis=-1)
    lo = np.percentile(rgb, 2, axis=(0, 1))
    hi = np.percentile(rgb, 98, axis=(0, 1))
    disp = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
    return disp, mask


def _mask_rgb(mask):
    out = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=float)
    for val, col in GT_COLORS.items():
        c = np.array([int(col[i:i + 2], 16) / 255.0 for i in (1, 3, 5)])
        out[mask == val] = c
    return out


def _load_pred(pred_dir, event_id, mask):
    pred = np.full(mask.shape, -1, dtype=np.int8)
    pred[mask >= 0] = np.load(os.path.join(pred_dir, f"{event_id}.npy"))
    return pred


def _diagnostic_cases(matrix):
    """Pick the nearest unused event to each target rank, breaking ties by ID."""
    s, d = matrix["iou_spectral"], matrix["iou_decoder"]
    m = matrix.assign(delta=d - s, mean_iou=(d + s) / 2)
    rules = [
        ("ΔIoU", "delta", 0.10),
        ("ΔIoU", "delta", 0.90),
        ("Mean of both IoUs", "mean_iou", 0.10),
        ("Burned fraction", "true_burn_fraction", 0.10),
    ]
    selected = set()
    for label, col, quantile in rules:
        ranked = m.dropna(subset=[col]).sort_values([col, "event_id"])
        distance = np.abs(np.arange(len(ranked)) - quantile * (len(ranked) - 1))
        candidates = ranked.assign(distance=distance).sort_values(["distance", "event_id"])
        row = candidates[~candidates["event_id"].isin(selected)].iloc[0]
        selected.add(row["event_id"])
        yield f"{label} · P{100 * quantile:.0f}", row


def fig5_qualitative(matrix, attrs):
    img_split = dict(zip(attrs["image_id"], attrs["split"]))
    pred_spectral = os.path.join(RESULTS_ROOT, "m5_spectral_cnn", "preds")
    pred_decoder = os.path.join(RESULTS_ROOT, "m5b_spatial_decoder", "preds")

    cases = list(_diagnostic_cases(matrix))
    fig, axes = plt.subplots(len(cases), 5, figsize=(11, 9.7),
                             gridspec_kw={"width_ratios": [1.32, 1, 1, 1, 1]})
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.085, top=0.89,
                        wspace=0.04, hspace=0.06)
    for ri, (label, row) in enumerate(cases):
        event_id, image_id = row["event_id"], row["image_id"]
        disp, mask = _load_rgb_mask(image_id, img_split[image_id])
        p_sp = _load_pred(pred_spectral, event_id, mask)
        p_dc = _load_pred(pred_decoder, event_id, mask)
        panels = [disp, _mask_rgb(mask), _mask_rgb(p_sp), _mask_rgb(p_dc)]
        info = axes[ri, 0]
        info.set_axis_off()
        info.text(0, 0.8, label, weight="bold", fontsize=10, color="#183349")
        info.text(0, 0.66, event_id, fontsize=8, color=MUTED)
        info.text(0, 0.49, f"Burned area  {row['true_burn_fraction']:.1%}", fontsize=9)
        for y, model in [(0.32, "spectral"), (0.18, "decoder")]:
            name, color = MODELS[model]
            info.text(0, y, f"{name}  {row['iou_' + model]:.3f}", color=color, fontsize=9)
        for ci, im in enumerate(panels, 1):
            ax = axes[ri, ci]
            ax.imshow(im, interpolation="nearest")
            ax.set_axis_off()
    for ax, title in zip(axes[0], ["Selection and IoU", "RGB", "Reference mask",
                                  "Spectral CNN", "Prithvi decoder"]):
        ax.set_title(title, fontsize=10, pad=9)
    fig.suptitle("Diagnostic examples from held-out wildfire events", y=0.975, fontsize=14)
    fig.text(0.5, 0.048, "Rows use the nearest unused event to each target percentile. "
             "ΔIoU = Prithvi decoder − spectral CNN.", ha="center", fontsize=9)
    fig.text(0.5, 0.025, "Red = burned     ·     Gray = unburned     ·     Black = excluded",
             ha="center", fontsize=9, color=MUTED)
    return _save(fig, "fig5_qualitative_cases.png")


# ----------------------------------------------------------------------------
# Figure 6 — diagnostic comparison of readouts
# ----------------------------------------------------------------------------
def fig6_diagnostic(matrix):
    keys = ["linear", "mlp", "decoder", "spectral"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, metric in [(axes[0], "iou"), (axes[1], "auroc")]:
        means, los, his = [], [], []
        for key in keys:
            vals = matrix[_col(key, metric)].astype(float)
            finite = vals[np.isfinite(vals)]
            lo, hi = bootstrap_ci(finite, seed=42)
            means.append(finite.mean())
            los.append(lo)
            his.append(hi)
        xs = np.arange(len(keys))
        cols = [MODELS[k][1] for k in keys]
        ax.bar(xs, means, 0.6, color=cols, alpha=0.85)
        ax.errorbar(xs, means, yerr=[np.array(means) - np.array(los),
                                     np.array(his) - np.array(means)],
                    fmt="none", ecolor="black", lw=1.2, capsize=4)
        for x, m, hi in zip(xs, means, his):
            ax.text(x, hi + 0.025, f"{m:.3f}", ha="center", fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels([MODELS[k][0].replace(" ", "\n") for k in keys], fontsize=9)
        ax.set_ylim(0, 1.12)
        _style_ax(ax)
    axes[0].set_title("Burned-area IoU")
    axes[1].set_title("AUROC")
    fig.suptitle("Mean event scores with 95% bootstrap intervals")
    fig.tight_layout()
    return _save(fig, "fig6_diagnostic_readout.png")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    matrix = load_matrix()
    attrs = load_attrs()
    figs = [
        fig1_study_design(len(matrix)),
        fig2_performance(matrix),
        fig3_paired(matrix),
        fig4_burnfraction(matrix),
        fig5_qualitative(matrix, attrs),
        fig6_diagnostic(matrix),
    ]
    print("figures written:")
    for f in figs:
        print(f"  {f}")


if __name__ == "__main__":
    main()
