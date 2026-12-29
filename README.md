# Cross-event wildfire burn-scar segmentation

Shulun Gao · Beijing Normal University

How well do frozen satellite features map burned areas on fires held out of training?

The Prithvi pointwise MLP had the highest mean burned-area IoU (0.720) across 576 held-out wildfire events. The spectral CNN averaged 0.577 and the spectral random forest averaged 0.564.

**Correction.** The first release misaligned patch positions and feature channels. Its Prithvi scores and negative conclusion are withdrawn. The [correction record](docs/CORRECTION.md) describes the fix, validation and rerun.

## Results

| Model | IoU [95% CI] | Dice | AUPRC | AUROC |
| --- | ---: | ---: | ---: | ---: |
| Spectral random forest | 0.564 [0.543, 0.584] | 0.682 | 0.770 | 0.930 |
| Spectral CNN | 0.577 [0.554, 0.601] | 0.679 | 0.796 | 0.935 |
| Prithvi linear probe | 0.699 [0.682, 0.715] | 0.802 | 0.923 | 0.988 |
| Prithvi pointwise MLP | 0.720 [0.704, 0.737] | 0.817 | 0.928 | 0.988 |
| Prithvi spatial decoder | 0.683 [0.665, 0.701] | 0.786 | 0.903 | 0.983 |

Each value is the mean of one out-of-fold score per fire. Brackets give 95% event-bootstrap
intervals. The paired difference between the Prithvi pointwise MLP and the spectral CNN was **+0.143 [+0.126, +0.161]** in mean event IoU. The Prithvi pointwise MLP scored higher on 451 of 576 fires.

![Event-level IoU and AUROC for all five models](results/figures/final/fig2_performance.png)

## Study design

Each example is one post-fire 512 × 512 HLS image from the contiguous United States
(2018–2021). We linked images to MTBS fire perimeters and retained 576 wildfires.
All five models use the same event-disjoint five-fold split, the same sampled training
pixels and the same validation rule for selecting a burned-area threshold.

![Cohort and shared test folds](results/figures/final/fig1_study_design.png)

The two spectral models use six HLS bands, NDVI and NBR. Three readouts use frozen
Prithvi-EO-2.0-300M features from blocks 5, 11, 17 and 23. Their architectures differ.
The comparison estimates performance of each complete pipeline. It cannot isolate
the effect of pretraining, architecture or token resolution.

The folds separate fire identities. Of 109 pairs of overlapping chip footprints, 81 fall in different folds. Results describe transfer to held-out events in this sample. Performance in geographically separate regions and later years remains untested.

![Diagnostic examples with masks and predicted burned areas](results/figures/final/fig5_qualitative_cases.png)

## Check the results

In the [project environment](docs/REPRODUCIBILITY.md), run

```bash
python -m pytest tests -q
python scripts/m5_compare.py --skip-boundary
```

The [event matrix](results/m5_compare/m5_model_matrix.csv),
[model summaries](results/m5_compare/m5_ranking.csv) and
[paired comparisons](results/m5_compare/m5_paired_deltas.csv) are included.
Regenerating the boundary profile and qualitative panels requires the local imagery
and prediction arrays. Weights, arrays and raw rasters stay outside Git.

## Research notes

- [Abstract](docs/ABSTRACT.md) and [one-page summary](docs/ONE_PAGE_RESEARCH_SUMMARY.md)
- [Research summary, subgroup scores and limitations](docs/RESEARCH_SUMMARY.md)
- [Reproduction guide](docs/REPRODUCIBILITY.md) and [encoder notes](docs/prithvi_notes.md)
