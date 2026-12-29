# Reproducing the corrected wildfire comparison

## Check the published tables

Run these commands from the repository root in the project environment. The comparison reads
one out-of-fold row per model and wildfire, checks image IDs and fold assignments against the
test manifest, and rejects old or mixed Prithvi layouts.

```bash
python -m pytest tests -q
python scripts/m5_compare.py --skip-boundary
```

The second command rebuilds the matrix, rankings, paired differences, burned-fraction
strata, threshold diagnostics and extreme-event table in `results/m5_compare/`. The committed
boundary table stays untouched. Tests requiring local imagery or feature arrays skip when
those inputs are absent.

## Environment and inputs

The correction used Python 3.11.16, PyTorch 2.5.0+cu124, TerraTorch 0.99.7 and CUDA.
See [environment.yml](../environment.yml) and [requirements-lock.txt](../requirements-lock.txt)
for the original Windows environment and package versions.

```bash
conda env create -f environment.yml
conda activate prithvi-wf
```

The default storage root is the **parent of the checkout**. Set `PRITHVI_WF_ROOT` to override
it. Unpack `ibm-nasa-geospatial/hls_burn_scars` under
`<root>/data/raw/hls_burn_scars/{training,validation}/` with each
`<image_id>_merged.tif` next to `<image_id>.mask.tif`. The folder names indicate source
locations. Actual training, validation and test roles come from the committed manifests.
MTBS perimeters in `<root>/data/raw/mtbs/mtbs_perims_DD/` are needed only for rebuilding the
links between chips and events.

The frozen encoder is the foundation checkpoint `Prithvi_EO_V2_300M.pt` from
`ibm-nasa-geospatial/Prithvi-EO-2.0-300M`, snapshot
`9eb1b1102806593963daa333bcc491b1c6f8562f`. To use an existing local snapshot, set
`HF_HUB_CACHE` to the directory containing the model cache and `HF_HUB_OFFLINE=1`.
The run used six reflectance bands in the order BLUE, GREEN, RED, NIR_NARROW, SWIR_1,
SWIR_2 and the normalization constants in [prithvi.py](../src/models/prithvi.py).
All 303,886,336 encoder parameters stay frozen.

## Rebuild the models

Start from the committed metadata in `data/metadata/`. For a full reproduction use a fresh
checkout so that regenerated predictions, thresholds and figures stay together.
The spectral runs are independent of the Prithvi cache.

```bash
python scripts/m2_spectral_baseline.py --protocol event
python scripts/m5_spectral_cnn_control.py

python scripts/m4a_prithvi_feasibility.py verify
python scripts/m4a_prithvi_feasibility.py smoke
python scripts/m4a_prithvi_feasibility.py extract
python scripts/m4a_prithvi_feasibility.py sanity --n 8
python scripts/m4b_linear_probe.py
python scripts/m5a_pointwise_mlp.py
python scripts/m5b_spatial_decoder.py
python scripts/m4b_layer_probe.py --layers 5,11,17,23
```

- The extractor writes 576 float16 arrays of shape `[4,1024,32,32]` into
  `results/m4a/patch_row_major_chw_v2/features/`. It writes a completion manifest last.
  The old `prithvi_cache` directory cannot be used. The sanity check compares a seeded
  sample against TerraTorch's own map conversion after rounding to the cache dtype.
- Optional `PRITHVI_CACHE_FEATURES=1` keeps the 4.5 GiB frozen arrays on the GPU
  for the lifetime of a CUDA process. The correction used this option. Each head
  still takes float32 inputs.
- The primary split is `split_k5_event_seed42.csv`. Inside each outer fold,
  `split_k5_event_inner_seed42.csv` selects 367 or 368 train events, 93 validation
  events and 115 or 116 test events. Each train chip supplies up to 2,048 valid pixels,
  sampled without replacement using `chip_rng(42, image_id)`. The same sample is used
  across epochs. Pixels labeled −1 are omitted from loss and scoring.
- The forest uses 300 trees and seed 42. Neural heads use AdamW (learning rate 0.001,
  weight decay 0.0001), weighted binary cross-entropy, at most 50 epochs and early
  stopping after five epochs without improvement. The corrected runs set
  `torch.manual_seed(42)` before every fold. The original spectral CNN archive did
  not fix its initialization, so a new training run can differ. CUDA kernels may also
  introduce small differences.
- Each fold selects the first threshold maximizing pooled validation Dice on
  `linspace(0.01, 0.99, 99)`. Neural validation accumulates counts by label and number
  of thresholds passed. The tests compare this with direct threshold scans. No test
  labels select a model, epoch or threshold.
- Paired intervals resample event-level differences 10,000 times with seed 42. Every
  event has equal weight, regardless of valid area. Intervals condition on these
  folds and fits. They do not account for spatial dependence or training variability.

## Regenerate diagnostics and figures

These commands also require the local rasters and matching binary predictions for all
five models. The full comparison checks each map's IoU and predicted burned fraction
against its out-of-fold row before computing the boundary profile.

```bash
python scripts/m4_make_figures.py
python scripts/m4_5_diagnostics.py
python scripts/m4_5_make_figures.py
python scripts/m5_compare.py
python scripts/m6_make_figures.py
python -m pytest tests -q
```

The six final figures are under `results/figures/final/`. Figure 5 selects the nearest
unused event at the 10th and 90th percentiles of decoder minus spectral CNN IoU, the
10th percentile of their average IoU, and the 10th percentile of burned fraction.
Event ID resolves ties. These cases illustrate variation within the test set.

## Optional reconstruction of metadata and baseline sensitivities

For the corrected run we reused the original manifests. To reconstruct them from raw
inputs, run the following sequence separately **before** fitting any models.

```bash
python scripts/m1_chip_inventory.py
python scripts/m1_reconstruct_events.py --pilot 100
python scripts/m1_reconstruct_events.py --full --min-confidence 0.4 --min-inter-ratio 0.01
python scripts/m1_analyze_events.py
python scripts/m1_5_qc.py
python scripts/m1_5_visual_qc.py
python scripts/m1_5_make_splits.py
python scripts/m1_6_make_protocol.py
python scripts/m1_6_ambiguous_qc.py
python scripts/m2_make_inner_split.py
```

The optional RF spatial sensitivity needs its own fit after the primary RF run.

```bash
python scripts/m2_spectral_baseline.py --protocol spatial
python scripts/m2_paired_sensitivity.py
python scripts/m2_make_figures.py
```

Raw rasters, model weights, arrays, binary maps and logs are excluded from Git.
The [correction record](CORRECTION.md) describes which original artifacts remain valid.
