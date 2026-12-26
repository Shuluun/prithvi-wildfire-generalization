# Cross-event wildfire burn-scar segmentation

Shulun Gao · Beijing Normal University

Do frozen features from a satellite foundation model transfer better to unseen wildfires than ordinary spectral bands?

**Not with the readouts tested here.** I compared five models on 576 wildfires (CONUS, 2018–2021), with each fire held out in one of five folds. Models using spectral bands reached a mean IoU of 0.56–0.58. Models reading frozen Prithvi-EO-2.0-300M features reached 0.13–0.16.

| Model | Input representation | Trainable params | IoU | Dice | AUROC |
|---|---|---|---|---|---|
| Spectral Random Forest | 8 spectral features | — | 0.564 | 0.682 | 0.930 |
| Spectral CNN (matched control) | 8 spectral channels | 523,809 | 0.577 | 0.679 | 0.935 |
| Prithvi linear probe | frozen 4096-d features | 4,097 | 0.131 | 0.197 | 0.578 |
| Prithvi pointwise MLP | frozen 4096-d features | 1,065,345 | 0.129 | 0.218 | 0.652 |
| Prithvi spatial decoder | frozen 4×1024-d features | 655,553 | 0.155 | 0.233 | 0.578 |

*Event-level out-of-fold means over 576 events. All models share the same folds.*

- **The two spectral models performed similarly.** Mean IoU was 0.577 [0.554, 0.601] for the CNN and 0.564 [0.543, 0.584] for the random forest. The 95% intervals overlap, and I did not run a paired test between them.
- **The gap follows the input.** The same type of spatial decoder scored 0.422 IoU lower [0.397, 0.447] with frozen Prithvi features than with the eight spectral channels (paired bootstrap 95% interval). Tokenization and normalization also differ, so this does not isolate a single cause.

![Study design](results/figures/final/fig1_study_design.png)

![Five-model performance](results/figures/final/fig2_performance.png)

![Paired decoder-vs-spectral comparison](results/figures/final/fig3_paired_decoder_vs_spectral.png)

![Qualitative cases](results/figures/final/fig5_qualitative_cases.png)

## What this does and does not show

Frozen Prithvi-EO-2.0 features transferred poorly to single-date burn-scar mapping with the readouts I tried. Spectral bands did much better under the same evaluation.

This does not mean that Prithvi is a poor model in general or that foundation models cannot map burn scars. I did not test fine-tuning, and I tried only a few decoders. The [full summary](docs/RESEARCH_SUMMARY.md) lists every claim and limitation.

## Why event-level testing matters

A deployed model has to map new fires in new places. Random train/test splits can overstate performance because training and test pixels share the same scene. Here no fire appears in both training and test data.

## Approach

**Dataset.** `ibm-nasa-geospatial/hls_burn_scars` — 512×512 HLS chips (6 bands: B02, B03, B04,
B8A, B11, B12), CONUS 2018–2021, MTBS-derived burn-scar labels. The dataset ships no explicit
event identity, so events were reconstructed by matching chip geometry (CRS, affine transform,
bounds, acquisition date) to MTBS fire perimeters, yielding 576 reliably matched wildfire
events (one post-fire chip each). Prescribed-fire, unknown, ambiguous, and unmatched events are
excluded from the primary benchmark.

**Protocol.** A shared, deterministic event-disjoint 5-fold cross-validation (seed 42), stratified
by fire year × burned-fraction quantile. Data are never split by pixel, and pixels are
never treated as independent samples. All models train under an identical supervision
budget (≤ 2048 sampled valid pixels per chip, BCE + AdamW, inner-validation burned-Dice threshold),
and the held-out test set is touched once per fold. Statistics are event-level (IoU, Dice,
precision, recall, AUPRC, AUROC) with percentile-bootstrap 95% CIs (10,000 resamples, seed 42) and
paired per-event deltas.

**Models.** A spectral Random Forest baseline; a matched-capacity spectral CNN control; and three
frozen-Prithvi readouts (linear probe, pointwise MLP, lightweight spatial decoder). The Prithvi
encoder is the foundation checkpoint only — 303,886,336 parameters, fully frozen, layers
`[5, 11, 17, 23]` concatenated.

## Repository layout

```text
data/metadata/   tracked events, attributes, and split manifests (small CSVs)
docs/            abstract, one-page summary, full research summary, reproducibility, notes
src/             data, features, evaluation, model-head, and Prithvi-encoder code
scripts/         data prep, baselines, frozen-feature, readout, and figure scripts
results/         final comparison CSVs and figures (large predictions/embeddings gitignored)
tests/           splitting / leakage / head-architecture tests
```

## Reproducing the results

```bash
# 1. Create the environment (Python 3.11):
conda env create -f environment.yml
conda activate prithvi-wf

# 2. Run the test suite (works from committed metadata + results alone):
python -m pytest tests/ -q

# 3. Regenerate the comparison tables from the committed per-event out-of-fold results:
python scripts/m5_compare.py
```

The final figures (`results/figures/final/*.png`) and comparison tables
(`results/m5_compare/*.csv`) are committed. The per-event out-of-fold predictions behind them are
also committed, so most of `m5_compare.py` runs from a clean checkout — the boundary-error table
additionally needs raw HLS imagery and regenerated `.npy` prediction maps. Raw HLS/MTBS data,
model weights, and the frozen feature cache are large and not committed; the full pipeline
(data preparation, event reconstruction, feature extraction, and every experiment) is documented
step-by-step in [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Documents

- [Abstract](docs/ABSTRACT.md)
- [One-page summary](docs/ONE_PAGE_RESEARCH_SUMMARY.md)
- [Full research summary](docs/RESEARCH_SUMMARY.md)
- [Reproducibility guide](docs/REPRODUCIBILITY.md)
- [Prithvi-EO-2.0 technical notes](docs/prithvi_notes.md)

## Limitations

- Each event is one 512×512 chip from a single post-fire date, with no pre-fire comparison.
- "Unseen" refers to downstream training. The foundation model may have seen these areas during pretraining.
- Only frozen features from one checkpoint were tested, with a small set of decoders.
- All models struggle most with fires that cover a small part of the scene.
