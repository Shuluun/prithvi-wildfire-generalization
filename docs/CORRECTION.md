# Correction to the Prithvi wildfire results

**The original Prithvi estimates and the negative conclusion based on them are withdrawn.**
Use the event tables marked `patch_row_major_chw_v2`, the [recomputed comparisons](../results/m5_compare/)
and the [revised summary](RESEARCH_SUMMARY.md). The original spectral model scores remain
the reference baselines.

| Frozen readout | Withdrawn mean IoU | Corrected mean IoU |
|---|---:|---:|
| Linear probe | 0.131 | 0.699 |
| Pointwise MLP | 0.129 | 0.720 |
| Spatial decoder | 0.155 | 0.683 |

The corrected comparison uses exactly the same 576 out-of-fold events. For example,
the spatial decoder minus spectral CNN difference is now **+0.106** with a paired
95% bootstrap interval of **[+0.086, +0.126]**. The earlier negative difference
is invalid.

## How the error arose

For a 512 × 512 image, each of the four selected encoder blocks produces one class token
and 1,024 patch tokens. Each token has 1,024 channels. The old extractor dropped the class
token and reshaped the remaining `[B, N, C]` array directly to `[B, C, 32, 32]`.
This scattered a single patch's channels over the map and mixed distant patches at each
location. Both dimensions were 1,024, so shape checks and the constant-valued test passed.

The corrected extractor moves the channel axis before splitting the patch axis into rows
and columns. For each layer and each batch item the following equality must hold.

```python
feature[b, :, r, c] == tokens[b, 1 + r * 32 + c, :]
```

The change is in [the encoder wrapper](../src/models/prithvi.py). Both concatenated
readouts and the four-layer spatial decoder use the same aligned cache.

## Checks on the correction

- The regression test assigns a unique value to each batch, layer, patch and channel
  and a separate sentinel to the class token. It checks every position, including the
  production case where patch count equals channel count.
- All 576 arrays were extracted again from raw HLS chips. Each differed from its old
  array. Returning the corrected array to token order reproduced the old raw buffer
  bit for bit in all 576 cases, across all four layers.
- On eight chips sampled with seed 0, all four maps matched the pinned TerraTorch
  `prepare_features_for_image_model` output element by element after conversion to
  float16. The reference bypasses the project's reshape function.
- The cache has a new directory and a manifest recording layout, preprocessing,
  checkpoint, layer order, precision and event count. Extraction publishes the manifest
  only at completion. The comparison rejects unversioned Prithvi predictions and
  mismatched test assignments.

## Scope of the rerun

We preserved the original 576 events, masks, five outer folds, inner splits, sampling
budget, architectures, optimization budget and validation grid. The corrected training
code also seeds PyTorch at the start of each fold. The old code seeded the pixel sample
but left neural initialization unspecified. The before/after change therefore includes
possible training variation.

The original single-layer diagnostic reversed the validation Dice and threshold values.
All four single-layer probes now share the primary validation routine. The threshold
is selected on the inner validation set. The best epoch is selected by the corresponding
Dice score. These probes are descriptive and do not select the primary layers.

A separate check found that some legacy random forest maps compared float32 probabilities
against a rounded float32 cutoff, while the saved event metrics compared them in float64.
The map writer now uses the same precision as the metrics. We kept the archived validation
cutoffs and scores. Where the float32 cutoff rounded down, we refit the original seeded
forest and rechecked every originally positive pixel at the stored cutoff. A stricter
cutoff cannot add positives. This corrected 51,869 pixel decisions on 459 maps without
changing the RF score table. For the final two affected folds we evaluated trees in
batches of 30 and checked all 300 tree seeds per fold. The original spectral CNN maps
already matched its scores.

## Verification of the release

All 2,880 binary maps were checked against the original valid-pixel masks, one per
fire for each of five pipelines. The event and image IDs, test folds, thresholds,
valid counts, burned fractions, IoU, Dice, precision and recall agreed with the
corresponding event tables. The probability-based AUPRC and AUROC cannot be recovered
from binary masks. Their summaries were checked against the event tables. A second
calculation reproduced all 20 model/metric summaries and all 40 paired contrasts,
including the bootstrap bounds.

This is a correction on the original sample. The same fires were used in the previous
release, and the comparison does not establish performance on new regions or future
years. See [reproduction instructions](REPRODUCIBILITY.md) for commands and limitations.
