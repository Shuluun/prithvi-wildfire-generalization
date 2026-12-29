"""Compare streaming validation with the original pooled Dice grid search."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _m5_common as common
from _m5_common import THRESHOLD_GRID, paired_delta, pooled_dice_threshold, threshold_counts
import m2_spectral_baseline as rf
import m5_compare
from src.evaluation.metrics import select_threshold


def test_readouts_join_layers_without_moving_patches(monkeypatch):
    layers = torch.arange(4 * 3 * 4 * 4).reshape(4, 3, 4, 4).half()
    monkeypatch.setattr(common, "_frozen_features", lambda _: layers)
    separate = common.load_prithvi_layers("chip")
    joined = common.load_prithvi_concat("chip")
    assert separate.shape == (1, 4, 3, 4, 4)
    assert joined.shape == (1, 12, 4, 4)
    for i in range(4):
        assert torch.equal(separate[0, i], layers[i].float())
        assert torch.equal(joined[0, 3*i:3*i+3], layers[i].float())


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_pooled_dice_matches_direct_search(device):
    rng = np.random.default_rng(42)
    grid = torch.tensor(THRESHOLD_GRID, device=device)
    labels = rng.integers(-1, 2, (3, 512), dtype=np.int8)
    scores = rng.uniform(size=labels.shape)
    scores[0, :len(grid)] = THRESHOLD_GRID
    counts = sum(threshold_counts(torch.tensor(y, device=device),
                                 torch.tensor(p, device=device), grid)
                 for y, p in zip(labels, scores))
    valid = labels >= 0
    thr, dice = select_threshold(labels[valid], scores[valid], THRESHOLD_GRID)
    assert pooled_dice_threshold(counts.cpu().numpy(), THRESHOLD_GRID) == (dice, thr)


def test_tied_dice_picks_first_threshold():
    grid = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
    counts = threshold_counts(torch.tensor([-1, 0, 1]), torch.tensor([1., 0., 0.5]), grid)
    assert pooled_dice_threshold(counts.numpy(), grid.numpy()) == (1., 0.25)


def test_float32_threshold_boundary_matches_metric_precision():
    grid = torch.tensor([0.45, 0.5], dtype=torch.float64)
    scores = torch.tensor([0.45, 0.5], dtype=torch.float32)
    assert scores[0].item() < 0.45
    counts = threshold_counts(torch.tensor([0, 1]), scores, grid)
    assert pooled_dice_threshold(counts.numpy(), grid.numpy()) == (1., 0.45)


def test_mlp_comparison_rejects_legacy_linear_baseline(tmp_path):
    path = tmp_path / "linear.csv"
    pd.DataFrame([{"event_id": "old"}]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="linear baseline"):
        paired_delta(pd.DataFrame(), path, "linear", "mlp")


def test_rf_map_and_metrics_agree_at_rounded_cutoff(tmp_path, monkeypatch):
    class Model:
        def predict_proba(self, x):
            p = np.array([0.45, 0.75], dtype=np.float32)
            return np.column_stack([1 - p, p])

    monkeypatch.setattr(rf, "load_features",
                        lambda _: (np.zeros((3, 8)), np.array([0, -1, 1])))
    row = pd.DataFrame([{"event_id": "event", "image_id": "chip"}])
    out = rf.predict_test(Model(), row, {"chip": "training"}, 0.45, tmp_path)
    assert out[0]["iou"] == 1
    np.testing.assert_array_equal(np.load(tmp_path / "event.npy"), [0, 1])


def test_committed_matrix_matches_corrected_folds_and_metrics():
    rebuilt = m5_compare.load_model_matrix()
    committed = pd.read_csv(Path(m5_compare.OUT) / "m5_model_matrix.csv")
    pd.testing.assert_frame_equal(rebuilt, committed, rtol=1e-12, atol=1e-12)
    for key, (path, _, _) in m5_compare.MODELS.items():
        oof = pd.read_csv(path)
        thresholds = pd.read_csv(Path(path).with_name(
            m5_compare._tag_of(path) + "_thresholds.csv")).set_index("fold")
        assert set(thresholds.index) == set(range(1, 6))
        assert oof.threshold.eq(oof.fold.map(thresholds.threshold)).all(), key
        np.testing.assert_allclose(oof.dice, 2 * oof.iou / (1 + oof.iou), atol=1e-12)


@pytest.mark.parametrize("damage", ["missing_layout", "legacy_layout", "wrong_fold"])
def test_comparison_rejects_incompatible_results(damage, monkeypatch, tmp_path):
    path, preds, name = m5_compare.MODELS["linear"]
    df = pd.read_csv(path)
    if damage == "missing_layout":
        df = df.drop(columns="feature_layout")
    elif damage == "legacy_layout":
        df.loc[0, "feature_layout"] = "legacy"
    else:
        df.loc[0, "fold"] = 0
    csv = tmp_path / "changed.csv"
    df.to_csv(csv, index=False)
    monkeypatch.setitem(m5_compare.MODELS, "linear", (csv, preds, name))
    with pytest.raises(ValueError, match="linear:"):
        m5_compare.load_model_matrix()


@pytest.mark.parametrize("layer", [5, 11, 17, 23])
def test_single_layer_reports_threshold_in_correct_column(layer):
    root = Path(m5_compare.RESULTS_ROOT) / "m4_5_layers" / f"layer{layer}"
    folds = pd.read_csv(root / "fold_summary.csv").set_index("fold")
    events = pd.read_csv(root / "oof_predictions.csv")
    assert len(events) == events.event_id.nunique() == 576
    assert set(folds.index) == set(range(1, 6))
    assert events.threshold.eq(events.fold.map(folds.threshold)).all()
    for t in folds.threshold:
        assert np.isclose(THRESHOLD_GRID, t, rtol=0, atol=1e-12).any()
    assert folds.inner_val_dice.between(0, 1).all()
