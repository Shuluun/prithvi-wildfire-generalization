"""M4b — linear spatial probe on frozen Prithvi features (representation control).

Deliberately weak probe: frozen layers [5,11,17,23] -> concatenate channels
(4096) -> single learned 1x1 convolution to a burned logit -> bilinear upsample
to the native 512x512 grid. No spatial conv, no UNet, no morphology, no
augmentation.

Reuses the M2 frozen inner-split manifests and the M2 deterministic training-pixel
rule (max 2048 valid pixels/train chip, same global seed + image_id sampling).
The encoder is frozen and was run ONCE during M4a caching; the probe trains only
on cached features. Threshold selection matches M2 (maximize burned Dice on inner
validation over the same grid). Outer test is touched once per fold.

Usage (from repo root):
  python scripts/m4b_linear_probe.py
"""
import os
import sys

import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _m5_common import (  # noqa: E402
    RESULTS_ROOT, load_prithvi_concat, paired_delta, run_experiment,
)

OUT_ROOT = os.path.join(RESULTS_ROOT, "m4_linear_probe")


class LinearProbe(nn.Module):
    def __init__(self, in_ch=4096):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 1, kernel_size=1)
        # small init for a stable linear probe
        nn.init.normal_(self.conv.weight, std=0.01)
        nn.init.zeros_(self.conv.bias)

    def forward(self, feat32):  # feat32: (1, 4096, 32, 32) -> (1, 1, 512, 512) logits
        logits = self.conv(feat32)
        return F.interpolate(logits, size=(512, 512), mode="bilinear",
                             align_corners=False)

    @property
    def n_trainable(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def main():
    oof, _ = run_experiment(
        LinearProbe, load_prithvi_concat, OUT_ROOT, "m4",
        "linear 1x1 conv (4096->1) + bilinear upsample")
    paired_delta(
        oof, os.path.join(RESULTS_ROOT, "m2", "event", "m2_event_oof_predictions.csv"),
        "rf", "prithvi", metric_cols=["iou", "dice", "auprc", "auroc"],
        out_path=os.path.join(OUT_ROOT, "m4_paired_vs_rf.csv"))


if __name__ == "__main__":
    main()
