"""Small provenance tests. Never download the encoder or touch research outputs."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import feature_cache as cache  # noqa: E402


@pytest.fixture
def fake_cache(tmp_path, monkeypatch):
    # Same public interface, one tiny feature shard and a mock state dict.
    monkeypatch.setattr(cache, "SHAPE", (4, 3, 2, 2))
    monkeypatch.setattr(cache, "METADATA_ROOT", tmp_path)
    monkeypatch.setattr(cache, "HLS_BURN_SCARS_DIR", tmp_path)
    monkeypatch.setattr(cache, "identity", lambda: {"layout": cache.LAYOUT, "n_events": 1})
    (tmp_path / "event_attributes.csv").write_text(
        "image_id,event_id,incid_type,split\nchip,event,Wildfire,training\n")
    src = tmp_path / "training"
    src.mkdir()
    image = src / "chip_merged.tif"
    image.write_bytes(b"image")
    mask = src / "chip.mask.tif"
    mask.write_bytes(b"mask")
    (tmp_path / "features").mkdir()
    path = tmp_path / "features" / "chip.npy"
    np.save(path, np.ones(cache.SHAPE, dtype=np.float16))
    idx = tmp_path / cache.INDEX
    idx.write_text(
        "image_id,event_id,image_sha256,mask_sha256,feature_sha256\n"
        f"chip,event,{cache.digest(image)},{cache.digest(mask)},{cache.digest(path)}\n")
    model = torch.nn.Linear(2, 1)
    cache.write_json(tmp_path / cache.META, {
        **cache.identity(), "index_sha256": cache.digest(idx),
        "encoder_sha256": cache.model_digest(model)})
    return tmp_path, model


def test_stale_or_unverified_cache_fails_closed(fake_cache):
    root, model = fake_cache
    with pytest.raises(ValueError, match="sanity"):
        cache.read_index(root)
    index = cache.read_index(root, model=model)
    assert cache.read_array(root, index, "chip").shape == cache.SHAPE
    with torch.no_grad():
        model.weight.add_(1)
    with pytest.raises(ValueError, match="encoder"):
        cache.read_index(root, model=model)
    meta = json.loads((root / cache.META).read_text())
    del meta["layout"]
    cache.write_json(root / cache.META, meta)
    with pytest.raises(ValueError, match="layout"):
        cache.read_index(root)


def test_invalid_receipt_and_modified_index(fake_cache):
    root, _ = fake_cache
    cache.write_json(root / cache.CHECK, {"metadata_sha256": "stale", "n": 4})
    with pytest.raises(ValueError, match="sanity"):
        cache.read_index(root)
    cache.write_json(root / cache.CHECK, {
        "metadata_sha256": cache.digest(root / cache.META), "n": 4})
    assert set(cache.read_index(root)) == {"chip"}
    (root / cache.INDEX).write_text("other run")
    with pytest.raises(ValueError, match="index"):
        cache.read_index(root)


@pytest.mark.parametrize("filename", [
    "training/chip_merged.tif", "training/chip.mask.tif", "features/chip.npy"])
def test_reject_swapped_input_or_feature(fake_cache, filename):
    root, model = fake_cache
    index = cache.read_index(root, model=model)
    cache.read_array(root, index, "chip")
    (root / filename).write_bytes(b"changed after extraction")
    with pytest.raises(ValueError, match="checksum"):
        cache.read_array(root, index, "chip")


def test_nonfinite_features_are_never_saved(monkeypatch):
    monkeypatch.setattr(cache, "SHAPE", (1,))
    with pytest.raises(ValueError, match="Invalid"):
        cache.validate_array(np.array([np.inf], dtype=np.float16))
