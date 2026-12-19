"""The one-time copy of an earlier version's Step 4 results into regions/.

Qt-free.  A schema-2 workspace (artifacts/step4/runs + qc) is copied: the
labels as a new segmentation, the table when it still describes them, the
removed rows named on one edit line, the prediction cache keyed by stack id;
run.json's migration block last; the state saved last of all.  Nothing is
deleted.  An interrupted copy resumes; the copy is refused while another
program holds the workspace.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from napari_epicycle.segmentation import _step4_region as R
from napari_epicycle.segmentation import _step4_models as M
from napari_epicycle.segmentation import state_manager as SM
from napari_epicycle.segmentation.state_manager import StackStateManager


def _labels():
    a = np.zeros((4, 8, 8), np.uint16)
    a[0:2, 0:3, 0:3] = 1
    a[1:4, 4:8, 4:8] = 2
    a[2:4, 0:2, 5:8] = 5
    return a


def _features(lab, spacing=(1.0, 1.0, 1.0), extra_removed=True):
    ids, counts = np.unique(lab[lab > 0], return_counts=True)
    vol = float(np.prod(spacing))
    rows = [{"label": int(i), "area": float(c) * vol, "solidity": 0.9,
             "qc_tier": ("good" if i == 1 else ""), "label_status": "active"}
            for i, c in zip(ids, counts)]
    if extra_removed:
        rows.append({"label": 9, "area": 3.0, "solidity": 0.5,
                     "qc_tier": "bad", "label_status": "removed"})
    return pd.DataFrame(rows)


def _v2_workspace(tmp_path, *, measured=True, manifest=True, status=None,
                  cache=True, name="P1.tif"):
    ws = tmp_path / "ws"
    run = ws / "artifacts" / "step4" / "runs" / "20261101T000000Z"
    run.mkdir(parents=True)
    lab = _labels()
    tifffile.imwrite(run / "labels_3d.tif", lab)
    if manifest:
        (run / "manifest.json").write_text(json.dumps({
            "run_id": run.name, "labels_path": str(run / "labels_3d.tif"),
            "axes": "ZCYX", "seg_config": {"channels": [1, 2]},
            "recon_config": {"x": 1}}), encoding="utf-8")
    qc = ws / "artifacts" / "step4" / "qc"
    qc.mkdir(parents=True)
    csv = qc / f"{name}_features.csv"
    _features(lab).to_csv(csv, index=False)
    pd.DataFrame([{"label_a": 1, "label_b": 2, "contact_voxels": 3}]).to_csv(
        qc / f"{name}_adjacency.csv", index=False)
    rec = {"status": status or ("qc_extracted" if measured else "reconstructed"),
           "labels_path": str(run / "labels_3d.tif"), "n_cells": 3,
           "spacing": {"zyx": [1.0, 1.0, 1.0], "source": "file"}}
    if measured:
        rec.update(qc_features_csv=str(csv), measured_at="2026-11-01T01:00:00",
                   measured_spacing={"zyx": [1.0, 1.0, 1.0]})
    if cache:
        cdir = ws / "artifacts" / "step4" / "prediction_cache"
        cdir.mkdir(parents=True)
        for v in M.VIEWS:
            for k in ("flows", "probs"):
                np.save(M.cache_array_path(cdir, name, v, k), np.zeros(2))
        M.cache_meta_path(cdir, name).write_text(json.dumps({"made_with": None}),
                                                 encoding="utf-8")
    state = {"schema_version": 2, "workspace_root": str(ws),
             "stacks": {name: rec, "P2.tif": {"status": "unprocessed"}},
             "session": {"ticked": [name, "P2.tif"]}, "active_stack": name}
    (ws / "step4_state.json").write_text(json.dumps(state), encoding="utf-8")
    return ws


def _tree(ws, sub):
    root = ws / sub
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file()}


def _do_copy(ws, **kw):
    sm = StackStateManager()
    sm.load(str(ws))
    assert sm.layout_pending
    new, report = R.copy_layout(str(ws), sm.state_copy(), plugin_version="t", **kw)
    sm.apply_layout_copy(new)
    assert sm.save(layout_copy=True)
    return sm, report


def test_the_copy_moves_nothing_and_writes_the_region(tmp_path):
    ws = _v2_workspace(tmp_path)
    old = _tree(ws, "artifacts/step4/runs") | _tree(ws, "artifacts/step4/qc")
    v2_bytes = (ws / "step4_state.json").read_bytes()
    sm, report = _do_copy(ws)
    # nothing earlier deleted or changed
    assert (_tree(ws, "artifacts/step4/runs") | _tree(ws, "artifacts/step4/qc")) == old
    assert (ws / "step4_state.v2.json").read_bytes() == v2_bytes
    rec = sm.get_record("P1.tif")
    sid = rec["stack_id"]
    assert rec["region"] == {"stack_id": sid, "target": "cells"}
    assert rec["status"] == "qc_extracted"
    # the region owns the labels: the record shows the region's copy only
    assert rec["labels_path"] == str(ws / "regions" / sid / "cells"
                                     / "labels.tif")
    stored = sm.state_copy()["stacks"][sid]["results"]["cells"]
    assert "labels_path" not in stored          # only the earlier names kept
    assert stored["legacy_paths"]["labels_path"].endswith("labels_3d.tif")
    store = R.open_store(str(ws), rec)
    np.testing.assert_array_equal(store.read_labels(), _labels().astype(np.uint32))
    run = store.run()
    assert run.raw["segmentation"]["backend"] == "cellpose_useg3d"
    assert run.raw["segmentation"]["input"]["axes_used"] == "ZCYX"   # M11
    table = store.read_table()
    assert sorted(table["label"]) == [1, 2, 5]          # the removed row dropped
    assert "qc_tier" not in table.columns               # marks never in the table
    assert store.read_edges() is not None and len(store.read_edges()) == 1
    edits = [e for e in store.edits() if e.get("kind") == "migration"]
    assert edits and edits[0]["ids_retired"] == [9]
    mig = run.raw["migration"]
    assert mig["marks_csv"].endswith("P1.tif_features.csv")
    assert mig["legacy_key"] == "P1.tif"
    # the marks are read from the earlier file until they have their own
    df = R.read_step4_table(store, str(ws))
    assert dict(zip(df["label"], df["qc_tier"]))[1] == "good"
    # the cache, keyed by stack id, its meta naming the segmentation
    cdir = ws / "artifacts" / "step4" / "prediction_cache" / "cells"
    meta = json.loads(M.cache_meta_path(cdir, sid).read_text("utf-8"))
    assert meta["target"] == "cells" and meta["stack_id"] == sid
    # the saved state
    data = json.loads((ws / "step4_state.json").read_text("utf-8"))
    assert data["schema_version"] == 3 and data["migration"]["done"] is True
    assert set(data["session"]["ticked"]) == set(data["stacks"])     # M5
    assert (ws / "regions" / "MIGRATION_REPORT.json").is_file()
    assert report["stacks"][sid]["rows_dropped"] == [9]


def test_no_manifest_is_an_import(tmp_path):
    ws = _v2_workspace(tmp_path, manifest=False)
    sm, _ = _do_copy(ws)
    store = R.open_store(str(ws), sm.get_record("P1.tif"))
    assert store.run().raw["segmentation"]["backend"] == "import"


def test_a_table_that_no_longer_describes_the_labels_is_not_copied(tmp_path):
    ws = _v2_workspace(tmp_path)
    csv = ws / "artifacts" / "step4" / "qc" / "P1.tif_features.csv"
    df = pd.read_csv(csv)
    df.loc[df["label"] == 2, "area"] = 1.0           # edited after the Measure
    df.to_csv(csv, index=False)
    sm, report = _do_copy(ws)
    rec = sm.get_record("P1.tif")
    assert rec["status"] == "reconstructed"
    assert "measured_at" not in rec
    assert R.open_store(str(ws), rec).read_table() is None
    assert report["stacks"][rec["stack_id"]]["stale"]


def test_reconcile_after_the_copy_adopts_no_old_run(tmp_path):
    """H3: the old run folders stay on disk; a v3 reconcile never adopts
    them back as a record."""
    ws = _v2_workspace(tmp_path)
    _do_copy(ws)
    sm = StackStateManager()
    sm.load(str(ws))
    assert not sm.layout_pending and sm.converted_from is None
    before = json.dumps(sm.state_copy()["stacks"], sort_keys=True)
    manifests = [json.loads(p.read_text("utf-8")) for p in
                 (ws / "artifacts" / "step4" / "runs").rglob("manifest.json")]
    for m in manifests:
        m["source_stack_path"] = str(ws / "P1.tif")
    changes = sm.reconcile_with_disk(
        cache_dir=ws / "artifacts" / "step4" / "prediction_cache",
        manifests=manifests)
    assert changes == {}
    assert json.dumps(sm.state_copy()["stacks"], sort_keys=True) == before
    assert len(sm.state_copy()["stacks"]) == 2


@pytest.mark.parametrize("step", ["labels", "measure", "cache", "run_json"])
def test_an_interrupted_copy_resumes(tmp_path, step):
    """H8 / L6: a copy stopped after each step (run.json's migration block
    included) finishes on the next run, and the state is saved only then."""
    ws = _v2_workspace(tmp_path)
    sm = StackStateManager()
    sm.load(str(ws))

    class Stop(Exception):
        pass

    def hook(sid, name):
        if name == step:
            raise Stop()

    v2_bytes = (ws / "step4_state.json").read_bytes()
    with pytest.raises(Stop):
        R.copy_layout(str(ws), sm.state_copy(), hook=hook)
    # nothing saved: the state is still schema 2 (its byte copy is kept)
    assert (ws / "step4_state.json").read_bytes() == v2_bytes
    assert (ws / "step4_state.v2.json").read_bytes() == v2_bytes
    sm2, report = _do_copy(ws)
    rec = sm2.get_record("P1.tif")
    store = R.open_store(str(ws), rec)
    assert store.run().raw["migration"]["completed_at"]
    assert store.run().generation == 1                 # labels written once
    assert sorted(store.read_table()["label"]) == [1, 2, 5]
    assert rec["status"] == "qc_extracted"
    if step == "run_json":
        assert report["stacks"][rec["stack_id"]].get("skipped")


def test_the_copy_is_refused_while_another_program_holds_the_workspace(tmp_path):
    """M14."""
    import subprocess
    import sys
    ws = _v2_workspace(tmp_path)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (ws / "workspace.lock").write_text(str(child.pid), encoding="utf-8")
        sm = StackStateManager()
        sm.load(str(ws))
        with pytest.raises(R.CopyRefused):
            R.copy_layout(str(ws), sm.state_copy())
        assert not (ws / "regions").exists() or not any(
            (ws / "regions").glob("*/cells/run.json"))
    finally:
        child.kill()
        child.wait()


def test_a_cache_meta_without_target_reads_as_cells():
    """M7."""
    assert M.cache_meta_target({"made_with": None}) == "cells"
    assert M.cache_meta_target(None) == "cells"
    assert M.cache_meta_target({"target": "nuclei"}) == "nuclei"


def test_a_finalized_result_stays_finalized_only_when_unchanged(tmp_path):
    ws = _v2_workspace(tmp_path, status="finalized")
    sm0 = StackStateManager()
    sm0.load(str(ws))
    state = json.loads((ws / "step4_state.json").read_text("utf-8"))
    rec = state["stacks"]["P1.tif"]
    rec["finalized_at"] = "2026-11-02T00:00:00"
    rec["finalized_fingerprint"] = {
        "labels": [os.path.getsize(rec["labels_path"]), 0],
        "csv": [os.path.getsize(rec["qc_features_csv"]), 0]}
    (ws / "step4_state.json").write_text(json.dumps(state), encoding="utf-8")
    sm, _ = _do_copy(ws)
    rec = sm.get_record("P1.tif")
    assert rec["status"] == "finalized"
    assert rec["finalized_ids"]["labels"] and rec["finalized_ids"]["table"]
    # what Finalize records, so the copied stack can go into Export at once
    from napari_epicycle.segmentation import _step4_rows as S4R
    assert S4R._finalize_matches(rec) == (True, True)
    row = S4R.export_row("P1.tif", rec)
    assert row["can_go"], row


def test_changed_since_copy_names_a_stack_an_older_version_edited(tmp_path):
    ws = _v2_workspace(tmp_path)
    sm, _ = _do_copy(ws)
    assert R.changed_since_copy(str(ws), sm.state_copy()) == []
    csv = ws / "artifacts" / "step4" / "qc" / "P1.tif_features.csv"
    csv.write_text(csv.read_text("utf-8") + "\n", encoding="utf-8")
    assert R.changed_since_copy(str(ws), sm.state_copy()) == [
        sm.get_record("P1.tif")["stack_id"]]
