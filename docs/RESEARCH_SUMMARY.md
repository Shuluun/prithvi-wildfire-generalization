# Cross-event wildfire burn-scar segmentation

**Correction.** The first release misaligned patch positions and feature channels. Its Prithvi scores and negative conclusion are withdrawn. The [correction record](CORRECTION.md) describes the fix, validation and rerun.

## Main result

The Prithvi pointwise MLP had the highest mean burned-area IoU (0.720) across 576 held-out wildfire events. The spectral CNN averaged 0.577 and the spectral random forest averaged 0.564. The paired difference between the Prithvi pointwise MLP and the spectral CNN was **+0.143 [+0.126, +0.161]** in mean event IoU. The Prithvi pointwise MLP scored higher on 451 of 576 fires.

| Model | IoU [95% CI] | Dice | AUPRC | AUROC |
| --- | ---: | ---: | ---: | ---: |
| Spectral random forest | 0.564 [0.543, 0.584] | 0.682 | 0.770 | 0.930 |
| Spectral CNN | 0.577 [0.554, 0.601] | 0.679 | 0.796 | 0.935 |
| Prithvi linear probe | 0.699 [0.682, 0.715] | 0.802 | 0.923 | 0.988 |
| Prithvi pointwise MLP | 0.720 [0.704, 0.737] | 0.817 | 0.928 | 0.988 |
| Prithvi spatial decoder | 0.683 [0.665, 0.701] | 0.786 | 0.903 | 0.983 |

The primary outcomes are burned-class intersection over union (IoU) and Dice.
Each row averages 576 out-of-fold event scores with equal weights. AUPRC uses
average precision. The ROC and precision–recall metrics use pixel probabilities
within each event before aggregation.

![Performance across five pipelines](../results/figures/final/fig2_performance.png)

## What changed

The original extractor placed channel values from each patch at different spatial
locations. Once each vector returned to its own patch, even a single 1 × 1 convolution
on frozen features reached 0.699 mean IoU. Its paired difference from the
random forest was +0.135 [+0.120, +0.151]. The earlier inference that the features
lacked transferable burn information depended on the broken mapping.

The pointwise MLP improved mean IoU over the linear probe by +0.022 [+0.015, +0.029].
The spatial decoder trailed the MLP, with a decoder-minus-MLP difference of
−0.037 [−0.049, −0.026]. More spatial processing in this decoder did not improve the
average score.

## Comparison design

The HLS BurnScars data contain 804 single-date images. Matching images to MTBS
perimeters yielded 756 event links. Of those, 576 were classified as wildfire,
177 as prescribed fire and three as unknown. The primary cohort excludes the last
two categories as well as 24 ambiguous and 24 unmatched images. Each retained fire
has a single image. The MTBS perimeters also underlie the burn labels, so the
matching check does not independently verify the labels.

All five pipelines use the [same event folds](../data/metadata/splits/split_k5_event_seed42.csv)
stratified by year and burned-fraction quartile. For each fold, training uses 367 or
368 fires with at most 2,048 sampled pixels per chip. The 93 validation fires determine
the burned-Dice threshold and the stopping epoch for neural models. Testing uses every
valid pixel in 115 or 116 remaining fires. The test sets together cover each event once.

| Pipeline | Inputs and head | Trainable parameters |
|---|---|---:|
| Random forest | Six bands plus NDVI and NBR, 300 trees | — |
| Spectral CNN | Eight channels, stride-2 contractions and bilinear upsampling | 523,809 |
| Linear probe | Frozen blocks 5, 11, 17 and 23, a 1 × 1 convolution and bilinear upsampling | 4,097 |
| Pointwise MLP | Same blocks, per-patch nonlinear mapping and bilinear upsampling | 1,065,345 |
| Spatial decoder | Separate projections, local 3 × 3 convolutions and progressive upsampling | 655,553 |

## Paired effects

The last column counts strict wins for the first model over the second. Brackets are
95% percentile bootstrap intervals from 10,000 resamples of the 576 paired differences.
The intervals describe sampling variation conditional on these fits. The ten contrasts
are descriptive and have no multiplicity adjustment.

| Comparison | Mean ΔIoU [95% CI] | Mean ΔDice [95% CI] | Higher IoU |
| --- | ---: | ---: | ---: |
| Prithvi pointwise MLP − Prithvi linear probe | +0.022 [+0.015, +0.029] | +0.015 [+0.008, +0.022] | 398 |
| Prithvi pointwise MLP − Spectral random forest | +0.157 [+0.142, +0.172] | +0.135 [+0.121, +0.149] | 479 |
| Prithvi spatial decoder − Spectral random forest | +0.119 [+0.103, +0.136] | +0.103 [+0.089, +0.119] | 436 |
| Prithvi spatial decoder − Prithvi linear probe | −0.016 [−0.027, −0.005] | −0.016 [−0.027, −0.006] | 273 |
| Prithvi spatial decoder − Spectral CNN | +0.106 [+0.086, +0.126] | +0.107 [+0.087, +0.128] | 397 |
| Prithvi pointwise MLP − Spectral CNN | +0.143 [+0.126, +0.161] | +0.139 [+0.120, +0.158] | 451 |
| Prithvi linear probe − Spectral random forest | +0.135 [+0.120, +0.151] | +0.120 [+0.105, +0.134] | 443 |
| Prithvi linear probe − Spectral CNN | +0.122 [+0.103, +0.140] | +0.123 [+0.104, +0.143] | 412 |
| Prithvi spatial decoder − Prithvi pointwise MLP | −0.037 [−0.049, −0.026] | −0.031 [−0.042, −0.021] | 204 |
| Spectral CNN − Spectral random forest | +0.013 [−0.001, +0.027] | −0.004 [−0.019, +0.011] | 331 |

![Decoder and spectral CNN paired IoU](../results/figures/final/fig3_paired_decoder_vs_spectral.png)

## How scores vary with burned area

The table groups events by the fraction of valid pixels labeled burned. Values are
mean event IoU. Only one image has less than 1% burned area. Its score cannot
characterize performance on small burns in general.

| Burned fraction | Events | RF | CNN | Linear | MLP | Decoder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| <1% | 1 | 0.015 | 0.046 | 0.059 | 0.013 | 0.025 |
| 1% to <5% | 283 | 0.497 | 0.489 | 0.653 | 0.679 | 0.625 |
| 5% to <20% | 179 | 0.591 | 0.605 | 0.716 | 0.738 | 0.709 |
| ≥20% | 113 | 0.694 | 0.759 | 0.791 | 0.802 | 0.792 |

In the largest subgroup, 283 fires covering 1% to less than 5% of the chip,
the pointwise MLP averaged 0.679 IoU and the spectral CNN averaged 0.489.
For the 113 fires covering at least 20%, these means were 0.802 and 0.759.

![IoU by burned fraction](../results/figures/final/fig4_burn_fraction.png)

## Where the errors occurred

The random forest made fewer errors than the MLP on the boundary ring defined by
one dilation minus one erosion of the burn mask (40.9% versus 45.9%).
At distances of 48 to less than 64 pixels from that ring, the error rates
were 6.3% and 3.1%, respectively. These are pooled pixel error rates on either side
of the boundary. Both burned and unburned pixels contribute. They describe a
different aspect of performance from the event-weighted IoU above.

[Boundary profile](../results/m5_compare/m5_boundary_error.csv)

## Depth diagnostics

Each row below is a separate linear probe fit to a single 1,024-channel block.
All four use the same folds, validation rule and training budget. The combined
readouts use the original four blocks regardless of this diagnostic.

| Encoder block | IoU | Dice | AUPRC | AUROC |
| --- | ---: | ---: | ---: | ---: |
| 5 | 0.694 | 0.797 | 0.923 | 0.988 |
| 11 | 0.682 | 0.788 | 0.917 | 0.987 |
| 17 | 0.673 | 0.780 | 0.913 | 0.987 |
| 23 | 0.668 | 0.773 | 0.914 | 0.986 |

## Limits of interpretation

The folds separate fire identities. Of 109 pairs of overlapping chip footprints, 81 fall in different folds. Results describe transfer to held-out events in this sample. Performance in geographically separate regions and later years remains untested.

This comparison includes one foundation checkpoint, one post-fire acquisition per event
and no fine-tuning. Encoder pretraining could have included these locations. Differences
between the spectral and Prithvi pipelines include spatial resolution, input processing,
readout architecture and capacity. Any lead in this table belongs to the tested pipeline.
The corrected runs use the same benchmark as the first release. They supply no independent
replication.

[Data and commands](REPRODUCIBILITY.md) · [Event-level results](../results/m5_compare/m5_model_matrix.csv)
· [All contrasts](../results/m5_compare/m5_paired_deltas.csv)
