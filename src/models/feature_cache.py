"""Immutable, run-scoped Prithvi cache. Only sanity-checked caches feed training."""
import hashlib
import json
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.paths import HLS_BURN_SCARS_DIR, METADATA_ROOT, REPO_ROOT, RUN_ROOT
from src.models import prithvi

ROOT = Path(RUN_ROOT) / "m4a" / "prithvi_cache"
INDEX = "m4a_cache_index.csv"
META = "m4a_cache_metadata.json"
CHECK = "sanity.json"
SHAPE = (4, 1024, 32, 32)
LAYOUT = "v2:drop-cls/BNC->BCN->BCHW/row-major"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_digest(model):
    """Fingerprint the actual encoder tensors, independent of the checkpoint filename."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        data = tensor.detach().cpu().contiguous().numpy()
        h.update(json.dumps([name, data.dtype.str, data.shape]).encode())
        h.update(data.tobytes())
    return h.hexdigest()


def identity():
    metadata = Path(METADATA_ROOT)
    return {
        "layout": LAYOUT,
        "model_id": prithvi.MODEL_ID,
        "backbone": prithvi.BACKBONE_NAME,
        "checkpoint": prithvi.CHECKPOINT_FILE,
        "selected_layers": prithvi.SELECTED_LAYERS,
        "input_band_order": prithvi.BAND_ORDER,
        "preprocessing_version": prithvi.preprocessing_version(),
        "feature_dtype": "float16",
        "feature_shape": list(SHAPE),
        "num_frames": 1,
        "n_events": 576,
        "versions": {k: version(k) for k in ("torch", "terratorch", "numpy", "rasterio")},
        "encoder_source_sha256": digest(prithvi.__file__),
        "extraction_source_sha256": digest(Path(REPO_ROOT) / "scripts" / "m4a_prithvi_feasibility.py"),
        "cache_source_sha256": digest(__file__),
        "attributes_sha256": digest(metadata / "event_attributes.csv"),
        "splits_sha256": {name: digest(metadata / "splits" / name) for name in
                          ("split_k5_event_seed42.csv", "split_k5_event_inner_seed42.csv")},
    }


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)


def validate_array(a):
    if a.shape != SHAPE or a.dtype != np.float16 or not np.isfinite(a).all():
        raise ValueError(f"Invalid Prithvi feature array: {a.shape}, {a.dtype}")


def read_index(root, *, model=None):
    """Only a fresh encoder check can open an unverified completed extraction."""
    meta = json.loads((root / META).read_text(encoding="utf-8"))
    for key, expected in identity().items():
        if meta.get(key) != expected:
            raise ValueError(f"Stale Prithvi cache: {key}. Extract into a new run.")
    if digest(root / INDEX) != meta["index_sha256"]:
        raise ValueError("Cache index changed after extraction")
    if model is not None:
        if meta["encoder_sha256"] != model_digest(model):
            raise ValueError("Loaded encoder differs from extraction")
    else:
        if not (root / CHECK).exists():
            raise ValueError("Run m4a_prithvi_feasibility.py sanity before training")
        receipt = json.loads((root / CHECK).read_text(encoding="utf-8"))
        if receipt.get("metadata_sha256") != digest(root / META) or receipt.get("n", 0) < 4:
            raise ValueError("Missing or stale numerical sanity check")

    idx = pd.read_csv(root / INDEX, dtype=str).set_index("image_id", verify_integrity=True)
    attrs = pd.read_csv(Path(METADATA_ROOT) / "event_attributes.csv", dtype=str)
    expected = attrs[attrs.incid_type == "Wildfire"].set_index("image_id", verify_integrity=True)
    if (len(idx) != meta["n_events"] or not idx.event_id.is_unique
            or not idx.event_id.sort_index().equals(expected.event_id.sort_index())):
        raise ValueError("Cache index does not match the wildfire cohort")
    return idx.join(expected[["split"]]).to_dict("index")


@lru_cache(maxsize=4096)
def _checked(path, expected_digest, size, mtime_ns, ctime_ns):
    # Check each file once per process, then again on a change of file stats.
    if digest(path) != expected_digest:
        raise ValueError(f"Cache or input checksum mismatch: {path.name}")


def check_file(path, expected_digest):
    st = path.stat()
    _checked(path, expected_digest, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def read_array(root, index, image_id):
    row = index[image_id]
    source = Path(HLS_BURN_SCARS_DIR) / row["split"] / image_id
    check_file(Path(str(source) + "_merged.tif"), row["image_sha256"])
    check_file(Path(str(source) + ".mask.tif"), row["mask_sha256"])
    path = root / "features" / f"{image_id}.npy"
    check_file(path, row["feature_sha256"])
    a = np.load(path, allow_pickle=False)
    if a.shape != SHAPE or a.dtype != np.float16:
        raise ValueError(f"Invalid feature layout for {image_id}")
    return a


@lru_cache(maxsize=1)
def _training_index():
    return read_index(ROOT)


def load_features(image_id):
    return read_array(ROOT, _training_index(), image_id)


def cache_id():
    _training_index()
    return digest(ROOT / META)
