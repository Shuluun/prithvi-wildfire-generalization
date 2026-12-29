# Wildfire burn-scar segmentation across events

**Question.** How well do frozen Prithvi features predict burned pixels in a held-out fire?

**Finding.** The Prithvi pointwise MLP had the highest mean burned-area IoU (0.720) across 576 held-out wildfire events. The spectral CNN averaged 0.577 and the spectral random forest averaged 0.564.

| Model | IoU [95% CI] | Dice | AUPRC | AUROC |
| --- | ---: | ---: | ---: | ---: |
| Spectral random forest | 0.564 [0.543, 0.584] | 0.682 | 0.770 | 0.930 |
| Spectral CNN | 0.577 [0.554, 0.601] | 0.679 | 0.796 | 0.935 |
| Prithvi linear probe | 0.699 [0.682, 0.715] | 0.802 | 0.923 | 0.988 |
| Prithvi pointwise MLP | 0.720 [0.704, 0.737] | 0.817 | 0.928 | 0.988 |
| Prithvi spatial decoder | 0.683 [0.665, 0.701] | 0.786 | 0.903 | 0.983 |

The paired difference between the Prithvi pointwise MLP and the spectral CNN was **+0.143 [+0.126, +0.161]** in mean event IoU. The Prithvi pointwise MLP scored higher on 451 of 576 fires. Brackets give 95% percentile intervals from 10,000 event bootstrap resamples.

**Design.** Each fire has one post-fire HLS chip. Training uses at most 2,048 valid
pixels per chip. Each fold reserves 93 validation events for threshold selection and
115 or 116 separate events for testing. Event scores give equal weight to small and
large fires.

**Interpretation.** Even a linear projection of aligned features achieved 0.699
IoU. The comparison covers one frozen checkpoint and three readouts. It does not
determine which architectural difference explains the observed gaps.

The folds separate fire identities. Of 109 pairs of overlapping chip footprints, 81 fall in different folds. Results describe transfer to held-out events in this sample. Performance in geographically separate regions and later years remains untested.

[Correction and checks](CORRECTION.md) · [Full results](RESEARCH_SUMMARY.md) ·
[Reproduction guide](REPRODUCIBILITY.md)
