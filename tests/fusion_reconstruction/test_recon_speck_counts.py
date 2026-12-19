"""What "Remove specks smaller than" removed, recorded by the reconstruction.

u-Segment3D cleans the joined 3D mask with skimage's
``remove_small_objects`` (the "Remove specks smaller than" knob, in voxels)
inside its own aggregation.  ``run_real`` counts the mask's voxels before
and after that one call and records them (``speck_filter``) in the result's
stats, in its return dict and in ``manifest.json`` (an additive key), so
Steps 3 and 4 can say when the step emptied a result.

Qt-free: u-Segment3D is a fake whose aggregation calls skimage the way the
real one does.
"""
from __future__ import annotations

import json
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
import skimage.morphology as skmorph

from packages.epicycle_reconstruction import logic as L
from packages.epicycle_reconstruction.config import ReconstructionConfig


def _blobs():
    """Two separate blobs: 8 voxels and 64 voxels."""
    m = np.zeros((10, 10, 10), bool)
    m[0:2, 0:2, 0:2] = True                       # 8
    m[5:9, 5:9, 5:9] = True                       # 64
    return m


# ---------------------------------------------------------------- the counter

def test_the_counter_records_the_call_made_inside_it():
    with L._speck_counter() as calls:
        out = skmorph.remove_small_objects(_blobs(), min_size=20,
                                           connectivity=2)
    assert int(out.sum()) == 64
    assert calls == [{"min_size": 20, "voxels_before": 72,
                      "voxels_after": 64}]


def test_the_counter_puts_skimage_back():
    original = skmorph.remove_small_objects
    with L._speck_counter():
        assert skmorph.remove_small_objects is not original
        with L._speck_counter():
            pass
        assert skmorph.remove_small_objects is not original   # still nested
    assert skmorph.remove_small_objects is original


def test_another_thread_is_never_counted():
    seen = {}

    def other():
        seen["out"] = int(skmorph.remove_small_objects(
            _blobs(), min_size=20).sum())

    with L._speck_counter() as calls:
        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert seen["out"] == 64          # the call itself still works
    assert calls == []


def test_the_record_takes_the_call_with_the_knobs_value():
    calls = [{"min_size": 5, "voxels_before": 9, "voxels_after": 9},
             {"min_size": 10000, "voxels_before": 900, "voxels_after": 0},
             {"min_size": 10000, "voxels_before": 1, "voxels_after": 1}]
    assert L._speck_record(calls, 10000) == {
        "min_size": 10000, "voxels_before": 900, "voxels_after": 0,
        "voxels_removed": 900}
    assert L._speck_record(calls, 0) is None        # the step did not run
    assert L._speck_record([], 10000) is None       # nothing seen: no record


# ---------------------------------------------------------------- the rule

def _rec(before, after, n=10000):
    return {"min_size": n, "voxels_before": before, "voxels_after": after,
            "voxels_removed": before - after}


def test_every_object_removed_is_said():
    loss = L.speck_loss(_rec(5000, 0), 0)
    assert loss == {"min_size": 10000, "removed": 5000, "before": 5000,
                    "pct": 100}


def test_more_than_half_removed_is_said_even_with_objects_left():
    loss = L.speck_loss(_rec(1000, 300), 4)
    assert loss["pct"] == 70 and loss["removed"] == 700


def test_a_normal_result_says_nothing():
    assert L.speck_loss(_rec(1000, 900), 12) is None
    assert L.speck_loss(_rec(1000, 500), 12) is None      # half is not more
    assert L.speck_loss(None, 0) is None                  # no record
    assert L.speck_loss(_rec(0, 0), 0) is None            # nothing predicted


def test_zero_objects_the_specks_did_not_cause_say_nothing():
    """0 objects but the specks step removed nothing: another step emptied
    it, so the knob is not named."""
    assert L.speck_loss(_rec(1000, 1000), 0) is None


def test_the_percentage_never_reads_0_or_a_false_100():
    assert L.speck_loss(_rec(100000, 1), 3)["pct"] == 99
    assert L.speck_loss(_rec(1000, 999), 0)["pct"] == 1


# ---------------------------------------------------------------- run_real

@pytest.fixture
def fake_useg3d(monkeypatch):
    """u-Segment3D whose aggregation cleans a two-blob mask with skimage's
    ``remove_small_objects`` read from the module, as the real one does."""
    groups = ("combine_cell_gradients", "combine_cell_probs",
              "postprocess_binary", "gradient_descent", "connected_component",
              "indirect_method")
    params = types.ModuleType("segment3D.parameters")
    params.get_2D_to_3D_aggregation_params = lambda: {g: {} for g in groups}
    params.get_postprocess_segmentation_params = lambda: {
        "flow_consistency": {}, "size_filters": {}}
    useg = types.ModuleType("segment3D.usegment3d")

    def aggregate(probs, gradients, params):
        import skimage.morphology as sk
        n = params["postprocess_binary"]["remove_small_objects"]
        mask = _blobs()
        if n > 0:
            mask = sk.remove_small_objects(mask, min_size=n, connectivity=2)
        from scipy.ndimage import label
        seg, _ = label(mask)
        return seg.astype(np.int32), (np.zeros(mask.shape, np.float32), None)

    useg.aggregate_2D_to_3D_segmentation_direct_method = aggregate
    useg.postprocess_3D_cell_segmentation = lambda seg, **kw: (seg, None)
    pkg = types.ModuleType("segment3D")
    pkg.parameters, pkg.usegment3d = params, useg
    monkeypatch.setitem(sys.modules, "segment3D", pkg)
    monkeypatch.setitem(sys.modules, "segment3D.parameters", params)
    monkeypatch.setitem(sys.modules, "segment3D.usegment3d", useg)


def _views():
    f = np.zeros((2, 10, 10, 10), np.float32)
    p = np.zeros((10, 10, 10), np.float32)
    return {v: (f, p, None) for v in ("xy", "xz", "yz")}


def _run(tmp_path, specks):
    rc = ReconstructionConfig()
    rc.postprocess_binary["remove_small_objects"] = specks
    return L.ReconstructionPipelineService().run_real(
        working_dir=str(tmp_path), source_stack_path=str(tmp_path / "S.tif"),
        lateral_model_path="lat", axial_model_path="ax", recon_config=rc,
        cached_views=_views(), output_base=str(tmp_path / "runs"))


def test_run_real_records_what_the_specks_step_removed(tmp_path, fake_useg3d):
    out = _run(tmp_path, 100)          # both blobs are under 100 voxels
    want = {"min_size": 100, "voxels_before": 72, "voxels_after": 0,
            "voxels_removed": 72}
    assert out["speck_filter"] == want
    assert out["result"].stats["speck_filter"] == want
    assert out["result"].stats["num_cells_final"] == 0
    m = json.loads(Path(out["manifest_path"]).read_text(encoding="utf-8"))
    assert m["speck_filter"] == want
    assert L.speck_loss(out["speck_filter"], 0)["pct"] == 100
    assert skmorph.remove_small_objects.__module__.startswith("skimage")


def test_run_real_with_a_low_floor_keeps_both(tmp_path, fake_useg3d):
    out = _run(tmp_path, 5)
    assert out["speck_filter"]["voxels_removed"] == 0
    assert out["result"].stats["num_cells_final"] == 2
    assert L.speck_loss(out["speck_filter"], 2) is None


def test_run_real_with_the_step_off_records_nothing(tmp_path, fake_useg3d):
    out = _run(tmp_path, 0)
    assert out["speck_filter"] is None
    m = json.loads(Path(out["manifest_path"]).read_text(encoding="utf-8"))
    assert "speck_filter" not in m          # additive: absent, never null
