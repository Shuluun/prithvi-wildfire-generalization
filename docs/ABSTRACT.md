# Frozen Prithvi features for cross-event wildfire mapping

We evaluated single-date burned-area segmentation on 576 wildfire events matched to
MTBS perimeters. Five pipelines shared the same event-disjoint folds, training pixel
samples and inner-validation threshold rule. Two models used six HLS bands plus NDVI
and NBR. Three learned readouts used a frozen Prithvi-EO-2.0-300M encoder. The Prithvi pointwise MLP had the highest mean burned-area IoU (0.720) across 576 held-out wildfire events. The spectral CNN averaged 0.577 and the spectral random forest averaged 0.564.
The mean paired IoU difference between the Prithvi pointwise MLP and the spectral CNN was
+0.143 [+0.126, +0.161] (95% event-bootstrap interval). The linear probe alone reached
0.699 IoU. Spatial overlap across some event folds limits inference about
transfer to new regions. Architectures differed between pipelines, and encoder
fine-tuning was outside the scope of the comparison.

This analysis supersedes the [earlier misaligned results](CORRECTION.md).
