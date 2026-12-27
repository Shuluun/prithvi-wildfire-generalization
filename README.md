# Cross-event wildfire burn-scar segmentation

Shulun Gao · Beijing Normal University

**Status · Model comparison withdrawn pending a clean rerun.** The original feature conversion
reshaped a patch-by-channel tensor directly into a channel-first grid. This interleaved positions
and channels. The original cache did not identify the conversion or verify the encoder state.
No corrected performance estimates are available yet. Do not cite the archived scores, differences,
intervals, figures or rankings. The bug directly affects the frozen-feature path. The spectral
controls are being recomputed for a consistent comparison.

## Research question

How well do frozen Prithvi-EO-2.0 features and spectral inputs support single-date burn-scar
mapping on held-out fires? The comparison includes a random forest, a spectral CNN, and three
readouts of the frozen encoder (linear, pointwise MLP and spatial decoder).

## What is verified

- The [cohort](data/metadata/event_attributes.csv) contains 576 primary wildfire events matched
  to 576 HLS image chips. Each chip has six bands and an MTBS-derived mask.
- In the [five-fold manifest](data/metadata/splits/split_k5_event_seed42.csv), the test folds
  contain 116, 115, 115, 115 and 115 fires. Each fire is tested once. The
  [inner manifest](data/metadata/splits/split_k5_event_inner_seed42.csv) preserves these assignments.
- Event separation alone does not guarantee spatial independence. Overlapping footprints can
  cross folds. The spatial and tile-disjoint manifests address different generalization questions.
- These checks concern metadata and indexing. They do not establish the effect of the fix on IoU.

## Spatial mapping and provenance

After dropping the CLS token, patch `row * width + col` must retain its entire channel vector.
The [encoder](src/models/prithvi.py) transposes B×N×C to B×C×N before reshaping to B×C×H×W.
For native inputs both N and C equal 1024, so shapes alone cannot detect the error.
[Value-based tests](tests/test_m4a.py) use unique entries and a negative control.

The [cache reader](src/models/feature_cache.py) checks the layout, encoder code, preprocessing,
versions, split manifests and index. It validates each chip, mask and feature shard against
recorded hashes. A separate re-extraction check compares the loaded weights and numerical
outputs before training. Legacy caches and result tables are excluded from the active paths.

## Rebuild

Use the Python 3.11 environment in [environment.yml](environment.yml). Raw HLS image/mask
pairs and foundation model weights are external. The [reproduction guide](docs/REPRODUCIBILITY.md)
lists inputs, expected outputs, and limitations.

```bash
python -m pytest tests/test_m4a.py tests/test_feature_cache.py -q
python scripts/rebuild_wildfire.py --run review01 --check-only
python scripts/rebuild_wildfire.py --run review01
```

A fresh run stores outputs under `results/layout-v2/review01/` and stops on any failed stage.
No corrected results are bundled with this revision. Archived artifacts under `results/`
remain for traceability. Use the data split audits under `results/reports/` only for split checks.
