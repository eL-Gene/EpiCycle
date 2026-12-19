"""A ``step4_state.json`` written by a NEWER EpiCycle (schema above 3).

A later release writes a new state layout.  An older EpiCycle that opens such
a workspace must change nothing: before this guard the loader renamed the
file aside as unreadable, rebuilt a schema-2 file from the run manifests and
saved it, and the adopt path did the same at the first tick.  Now the file is
read as a read-only "newer" state: nothing renamed, nothing written, the
reconcile never runs, every Step 4 action refuses (each first shown to be
live on a current workspace), and the lock lines carry one sentence.  A
newer backup beside a schema-2 main file is never restored from and never
rotated away.  Step 1's delete guard answers "used" for a stack a newer file
names.

Qt-free on the fakes, plus one test on the real panel.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from napari_epicycle.segmentation import _step4_models as M
from napari_epicycle.segmentation import _step4_text as T
from napari_epicycle.segmentation import state_manager as SM
from napari_epicycle.segmentation.io import StackSegmentationRunStore
from napari_epicycle.segmentation.state_manager import StackStateManager

from ._step4_fakes import controller
from ._step4_panel import close, make_workspace, pump


# ---------------------------------------------------------------- helpers


def _v3(ws: Path, stack="P1.tif") -> dict:
    """A state a newer EpiCycle might write: keys this version does not know,
    the stack's result one level down, and a root that is not this one (a
    loader that re-roots would save at once)."""
    return {
        "schema_version": 4,
        "regions": {"cells": {"kind": "cells", "channels": [1, 2]}},
        "stacks": {stack: {"stack_id": "s-0001", "results": {"cells": {
            "status": "finalized",
            "labels_ref": f"regions/cells/{Path(stack).stem}/labels.zarr"}}}},
        "session": {"ticked": [stack], "stack_folders": []},
        "workspace_root": "D:/somewhere/else",
        "last_updated": "2027-01-01T00:00:00+00:00",
    }


def _v2(stack="P1.tif") -> dict:
    return {"schema_version": 2, "stacks": {stack: {"status": "unprocessed"}},
            "session": {}, "active_stack": None}


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _run(ws: Path, stack="P1.tif") -> None:
    """A Step 4 run folder on disk: an older loader re-adopts it."""
    run = ws / "artifacts" / "step4" / "runs" / "20260929T030000Z"
    run.mkdir(parents=True)
    labels = run / "labels_3d.tif"
    labels.write_bytes(b"x")
    (run / "manifest.json").write_text(json.dumps({
        "run_id": run.name, "labels_path": str(labels),
        "source_stack_path": str(ws / "artifacts" / "step1" / "patches"
                                 / stack),
        "num_cells_final": 5}), encoding="utf-8")


def _workspace(tmp_path, *, main, bak=None, name="ws", run=True):
    ws = make_workspace(tmp_path / name, patches=("P1.tif", "P2.tif"))
    _write(SM.step4_state_path(str(ws)), main(ws) if callable(main) else main)
    if bak is not None:
        _write(SM.step4_backup_path(str(ws)),
               bak(ws) if callable(bak) else bak)
    if run:
        _run(ws)
    return ws


def _sid(data, name):
    (sid,) = [k for k, r in data["stacks"].items()
              if r.get("display_name") == name]
    return sid


def _hashes(ws: Path) -> dict:
    return {str(p.relative_to(ws)): hashlib.md5(p.read_bytes()).hexdigest()
            for p in sorted(ws.rglob("*")) if p.is_file()}


@pytest.fixture
def v3ws(tmp_path):
    """A newer main file AND a newer backup (two saves by the newer build)."""
    return _workspace(tmp_path, main=_v3, bak=_v3, name="v3")


@pytest.fixture
def v2ws(tmp_path):
    return _workspace(tmp_path, main=_v2(), name="v2")


@pytest.fixture
def reconciles(monkeypatch):
    calls = []
    real = M.reconcile_records

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(M, "reconcile_records", spy)
    return calls


@pytest.fixture
def quiet(monkeypatch):
    import napari_epicycle.ui_shell.theme as theme
    monkeypatch.setattr(theme, "themed_notice", lambda *a, **k: None)


def _ctrl(ws=None):
    c = controller(ws)
    c.run_store = StackSegmentationRunStore()
    return c


def _browse(c, ws, monkeypatch, *, copy_answer=False):
    """Browse to *ws*.  An earlier version's results ask for the one-time
    copy into regions/ in a real modal box; here the box answers Later
    (``copy_answer``) so the panel's read-only path is what gets exercised,
    and no window waits for a click."""
    import napari_epicycle.segmentation.controller as C
    import napari_epicycle.ui_shell.theme as theme
    monkeypatch.setattr(C.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(ws)))
    monkeypatch.setattr(theme, "themed_confirm",
                        lambda *a, **k: copy_answer)
    c._browse_workdir()


# ---------------------------------------------------- the state manager


@pytest.mark.parametrize("write", (True, False))
def test_a_newer_file_loads_read_only_and_nothing_changes(v3ws, write,
                                                          reconciles):
    before = _hashes(v3ws)
    sm = StackStateManager()
    sm.load(str(v3ws), write=write)
    assert sm.newer_schema == 4
    assert sm.loaded_from == "newer"
    assert sm.needs_write_load is False          # no write-mode re-load
    assert sm.get_all_stack_statuses() == {}     # nothing read as schema 2
    assert sm.save() is False
    assert sm.reconcile_with_disk(cache_dir=v3ws / "nope",
                                  manifests=[]) == {}
    assert reconciles == []
    assert _hashes(v3ws) == before               # nothing renamed or written


def test_a_schema_2_file_still_loads_and_saves(v2ws, reconciles):
    sm = StackStateManager()
    sm.load(str(v2ws))
    assert sm.newer_schema is None and sm.loaded_from == "new"
    assert sm.get_stack_status("P1.tif") == "unprocessed"
    sm.reconcile_with_disk(cache_dir=v2ws / "nope", manifests=[])
    assert reconciles == [1]
    sm.set_ticked(["P1.tif"])
    assert sm.save() is True
    data = json.loads(SM.step4_state_path(str(v2ws)).read_text("utf-8"))
    # a schema-2 file without results is saved as schema 3 (its byte copy
    # kept); the tick names the stack id
    assert data["schema_version"] == 3
    (sid,) = [k for k, r in data["stacks"].items()
              if r["display_name"] == "P1.tif"]
    assert data["session"]["ticked"] == [sid]
    assert json.loads(SM.step4_v2_copy_path(str(v2ws)).read_text(
        "utf-8"))["schema_version"] == 2


# ------------------------------------------------------ Browse and adopt


def test_browse_of_a_newer_workspace_changes_nothing(v3ws, monkeypatch,
                                                     reconciles, quiet):
    before = _hashes(v3ws)
    c = _ctrl()
    _browse(c, v3ws, monkeypatch)
    assert c.working_dir == str(v3ws)
    assert c.state_manager.newer_schema == 4
    assert reconciles == []
    assert c.ui.lock_line == T.STATE_NEWER          # the one sentence
    assert not c.ui.listed or c.ui.listed[-1] == []  # nothing listed
    c.on_step_exit()
    c.shutdown()
    assert _hashes(v3ws) == before
    assert not list(v3ws.rglob("*.corrupt-*"))


def test_the_same_browse_on_a_schema_2_workspace_reconciles_and_lists(
        v2ws, monkeypatch, reconciles, quiet):
    """The teeth of the test above: the same Browse on schema 2 runs the
    reconcile, lists the stacks and writes the re-adopted run."""
    before = _hashes(v2ws)
    c = _ctrl()
    _browse(c, v2ws, monkeypatch)
    assert reconciles
    assert c.ui.listed and "P1.tif" in c.ui.listed[-1]
    assert c.ui.lock_line != T.STATE_NEWER
    assert _hashes(v2ws) != before


def test_adopt_then_tick_of_a_newer_workspace_changes_nothing(
        v3ws, reconciles, quiet):
    before = _hashes(v3ws)
    c = _ctrl()
    c.adopt_workspace(str(v3ws))
    assert c.state_manager.newer_schema == 4
    c._on_ticks_changed(["P1.tif"])                # the first tick
    c._on_ticks_changed([])                        # and the untick
    c._ensure_writable_state()
    c._persist_state()
    c.on_step_exit()
    c.shutdown()
    assert reconciles == []
    assert c.ui.lock_line == T.STATE_NEWER
    assert _hashes(v3ws) == before
    assert not list(v3ws.rglob("*.corrupt-*"))


def test_adopt_then_tick_on_schema_2_does_write(tmp_path, reconciles, quiet):
    """The teeth: the same adopt and tick on a schema-2 file whose results
    need no copy saves the tick (as schema 3).  (A run folder to adopt would
    be a result in the earlier layout: read-only until it is copied.)"""
    ws = _workspace(tmp_path, main=_v2(), name="v2clean", run=False)
    c = _ctrl()
    c.adopt_workspace(str(ws))
    c._on_ticks_changed(["P1.tif"])
    assert reconciles
    data = json.loads(SM.step4_state_path(str(ws)).read_text("utf-8"))
    assert _sid(data, "P1.tif") in data["session"]["ticked"]


# ------------------------------------------------------- every action


class _PastTheGate(Exception):
    pass


#: Every Step 4 action that writes, and how a click reaches it.
ACTIONS = {
    "Segment": lambda c: c._run_prediction(),
    "Reconstruct again": lambda c: c._run_reconstruction(),
    "Measure": lambda c: c._extract_features(),
    "Save": lambda c: c._save_tier_assignments(confirm=False),
    "Finalize": lambda c: c._finalize(),
    "Reset": lambda c: c._reset_to_original(),
    "Remove bad cells": lambda c: c._delete_bad_labels(),
    "Undo": lambda c: c._undo_last_edit(),
    "Smooth all": lambda c: c._smooth_all(),
    "Export": lambda c: c._open_export_window(),
    "Export features": lambda c: c._export_all_stacks(),
    "Export meshes": lambda c: c._export_meshes(),
    "Mark good": lambda c: c._assign_tier("good"),
    "Unmark": lambda c: c._assign_tier(""),
    "Undo a mark": lambda c: c._undo_mark(),
    "Tick": lambda c: c._on_ticks_changed(["P1.tif"]),
    "Untick": lambda c: c._on_ticks_changed([]),
    "Load": lambda c: c._request_load("P1.tif"),
    "Add a folder": lambda c: c._add_folder(),
    "Set spacing": lambda c: c._open_set_spacing(["P1.tif"]),
    "Change model": lambda c: c._on_model_change_clicked(),
    "Clear 2D predictions": lambda c: c._clear_predictions("P1.tif"),
    "Compute a map": lambda c: c._launch_eda("PCA", {}),
}


def _no_dialogs(monkeypatch, exc):
    """Every dialog an action can open: past the gate it raises *exc*, so a
    gate removed by mistake fails the test instead of opening a window."""
    import napari_epicycle.segmentation.controller as C
    from napari_epicycle.fusion_reconstruction import (
        refinement_registry_dialog as RR,
    )
    from napari_epicycle.segmentation import _set_spacing_dialog as SD

    def stop(*_a, **_k):
        raise exc("a dialog opened")

    monkeypatch.setattr(C.QFileDialog, "getExistingDirectory", stop)
    monkeypatch.setattr(C.QFileDialog, "getSaveFileName", stop)
    monkeypatch.setattr(RR.RefinementRegistryDialog, "show_dialog",
                        staticmethod(stop))
    monkeypatch.setattr(SD, "SetSpacingDialog", stop)


def _gated(c, answers, stop_when_live):
    real = c._refuse_newer

    def spy(what):
        refused = real(what)
        answers.append(refused)
        if not refused and stop_when_live:
            raise _PastTheGate(what)
        return refused

    c._refuse_newer = spy
    c._current_stack_name = "P1.tif"          # Save / Finalize ask first
    c._labels_volume = np.zeros((2, 4, 4), np.uint32)


@pytest.mark.parametrize("action", sorted(ACTIONS))
def test_every_action_is_live_on_schema_2_then_refused_on_newer(
        action, v2ws, v3ws, reconciles, quiet, monkeypatch):
    # live on a schema-2 workspace: the gate lets it through
    live = _ctrl(v2ws)
    answers = []
    _gated(live, answers, stop_when_live=True)
    _no_dialogs(monkeypatch, _PastTheGate)
    with pytest.raises(_PastTheGate):
        ACTIONS[action](live)
    assert answers == [False]

    # refused on a newer one: the gate says no, nothing past it runs
    before = _hashes(v3ws)
    c = _ctrl(v3ws)
    answers = []
    _gated(c, answers, stop_when_live=False)

    def boom(*_a, **_k):
        raise AssertionError(f"{action} went past the newer-state gate")

    import napari_epicycle.segmentation.controller as C
    monkeypatch.setattr(C.QFileDialog, "getExistingDirectory", boom)
    for name in ("_ensure_writable_state", "_persist_state",
                 "_start_step4_thread", "_rescan_stacks"):
        setattr(c, name, boom)
    ACTIONS[action](c)
    assert answers and all(answers), answers
    said = re.escape(T.STATE_NEWER_REFUSED).replace(
        re.escape("{action}"), ".+").replace(re.escape("{v}"), "4")
    assert any(re.fullmatch(said, line) for line in c.ui.log_output.lines)
    assert reconciles == []
    assert _hashes(v3ws) == before


# ------------------------------------- a newer backup beside a v2 file


def test_a_newer_backup_is_never_restored_nor_rotated_away(
        tmp_path, monkeypatch, reconciles, quiet):
    ws = _workspace(tmp_path, main=_v2(), bak=_v3, name="mixed", run=False)
    bak = SM.step4_backup_path(str(ws))
    bak_before = hashlib.md5(bak.read_bytes()).hexdigest()
    c = _ctrl()
    _browse(c, ws, monkeypatch)
    sm = c.state_manager
    assert sm.newer_schema is None and sm.loaded_from == "new"
    assert c.ui.lock_line != T.STATE_NEWER          # says nothing
    assert not any(T.STATE_NEWER in l for l in c.ui.log_output.lines)
    sm.set_ticked(["P2.tif"])
    assert c._persist_state() is True
    assert c._persist_state() is True             # two saves: two rotations
    data = json.loads(SM.step4_state_path(str(ws)).read_text("utf-8"))
    assert data["schema_version"] == 3
    assert data["session"]["ticked"] == [_sid(data, "P2.tif")]
    assert hashlib.md5(bak.read_bytes()).hexdigest() == bak_before
    assert not list(ws.rglob("*.corrupt-*"))


# ------------------------------------------------- Step 1's delete guard


def test_step1_guard_answers_used_for_a_stack_a_newer_file_names(v3ws,
                                                                 v2ws):
    from napari_epicycle.data_preparation._downstream import (
        downstream_uses,
    )
    # schema 2: P1 has no result, so Step 4 does not hold it
    assert downstream_uses(str(v2ws), "P1").step4_kinds == ()
    # newer: named -> used; not named -> not used
    assert downstream_uses(str(v3ws), "P1").step4_kinds != ()
    assert downstream_uses(str(v3ws), "P1").any
    assert downstream_uses(str(v3ws), "P2").step4_kinds == ()


def test_step1_guard_answers_used_when_the_newer_shape_is_unknown(tmp_path):
    from napari_epicycle.data_preparation._downstream import (
        downstream_uses,
    )
    ws = make_workspace(tmp_path / "odd", patches=("P1.tif",))
    _write(SM.step4_state_path(str(ws)),
           {"schema_version": 4, "targets": ["something new"]})
    assert downstream_uses(str(ws), "P1").step4_kinds != ()


# ----------------------------------------------------- the real panel


def test_the_real_panel_greys_the_surface_and_keeps_the_workspace_row(
        qapp, tmp_path, monkeypatch, quiet):
    from napari_epicycle.segmentation.ui import SegmentStack

    # No run folder: an earlier version's results would ask for the one-time
    # copy into regions/, which is another test's subject.  A prompt here
    # would be a real modal box, so it fails the test instead.
    v2 = _workspace(tmp_path, main=_v2(), name="p2", run=False)
    v3 = _workspace(tmp_path, main=_v3, bak=_v3, name="p3")
    import napari_epicycle.ui_shell.theme as theme

    def _no_prompt(*a, **k):
        raise AssertionError("a dialog opened on a workspace with nothing to copy")
    monkeypatch.setattr(theme, "themed_confirm", _no_prompt)
    w = SegmentStack(viewer=None)
    w.show()
    pump(qapp)
    c = w.controller
    c._step4_active = True
    try:
        _browse(c, v2, monkeypatch)
        pump(qapp)
        assert w.add_folder_btn.isEnabled()          # live first
        assert w.export_btn.isEnabled()
        assert w.browse_workdir_btn.isEnabled()
        assert w.session_lock_line.isHidden()
        _browse(c, v3, monkeypatch)
        pump(qapp)
        assert not w.add_folder_btn.isEnabled()
        assert not w.model_change_btn.isEnabled()
        assert not w.export_btn.isEnabled()          # ③ too
        assert w.browse_workdir_btn.isEnabled()      # the way out stays
        assert w.workdir_line.isEnabled()
        for line in (w.session_lock_line, w.seg_lock_line, w.mt_lock_line):
            assert line.text() == T.STATE_NEWER
            assert not line.isHidden()
        assert w.session_stacks_list.count() == 0
        _browse(c, v2, monkeypatch)                  # and back
        pump(qapp)
        assert w.add_folder_btn.isEnabled()
        assert w.session_lock_line.isHidden()
    finally:
        close(w)


# ------------------------------------------------------------ fix pass


def test_a_file_that_turns_newer_after_the_load_is_never_overwritten(v2ws):
    """A newer EpiCycle writes the file while this session has it open."""
    sm = StackStateManager()
    sm.load(str(v2ws))
    assert sm.newer_schema is None
    main = SM.step4_state_path(str(v2ws))
    _write(main, _v3(v2ws))
    bak = SM.step4_backup_path(str(v2ws))
    before = main.read_bytes()
    assert sm.save() is False
    assert main.read_bytes() == before
    assert not bak.exists()                       # nothing rotated either
    assert sm.newer_schema == 4
    assert any("4" in line and "refused" in line for line in sm.take_logs())
    assert sm.save() is False                     # and it stays refused


def test_the_panel_greys_when_the_file_turns_newer_at_a_save(
        qapp, v2ws, quiet, monkeypatch):
    c = _ctrl()
    _browse(c, v2ws, monkeypatch)
    assert c.ui.lock_line != T.STATE_NEWER
    c._current_stack_name = "P1.tif"
    c._labels_volume = np.zeros((2, 4, 4), np.uint32)
    main = SM.step4_state_path(str(v2ws))
    _write(main, _v3(v2ws))
    before = main.read_bytes()
    bak = SM.step4_backup_path(str(v2ws))
    bak_before = bak.read_bytes() if bak.exists() else None
    assert c._persist_state() is False
    pump(qapp)                                    # the grey follows a turn later
    assert c.ui.lock_line == T.STATE_NEWER
    assert c._current_stack_name is None          # unloaded once Save is done
    assert c._refuse_while_locked("Save") is True
    # (the v2 Browse's thumbnail worker may still finish a picture here)
    assert main.read_bytes() == before
    assert (bak.read_bytes() if bak.exists() else None) == bak_before
    assert not list(v2ws.rglob("*.corrupt-*"))


def test_browse_to_a_newer_workspace_clears_the_previous_ones_facts(
        qapp, tmp_path, monkeypatch, quiet):
    """Item: the previous workspace's summary, run row, model card,
    Start from and ②'s status line do not stay under the new path."""
    from napari_epicycle.segmentation.ui import SegmentStack

    v2 = _workspace(tmp_path, main=_v2(), name="f2")
    v3 = _workspace(tmp_path, main=_v3, bak=_v3, name="f3")
    w = SegmentStack(viewer=None)
    w.show()
    pump(qapp)
    c = w.controller
    c._step4_active = True
    try:
        _browse(c, v2, monkeypatch)
        c._on_model_use({"_kind": "pretrained", "name": "cyto3"})
        c._apply_start_from("useg3d")
        pump(qapp)
        # the previous workspace's facts, on screen first
        assert "2" in w.run_picker_combo.itemText(0)
        assert "cyto3" in w.model_active_indicator_label.text()
        assert w.start_from_combo.currentData() == "useg3d"
        assert w.run_status_label.text()
        _browse(c, v3, monkeypatch)
        pump(qapp)
        assert w.session_stacks_status.text() == T.STACKS_NONE
        assert "2" not in w.run_picker_combo.itemText(0)
        assert "cyto3" not in w.model_active_indicator_label.text()
        assert c._active_model is None
        assert w.start_from_combo.currentData() == "epicycle"
        assert w.run_status_label.text() == ""
        assert not w.predict_btn.isEnabled()
    finally:
        close(w)


def test_a_newer_status_line_is_blank_even_with_a_kept_done_line(v3ws,
                                                                  quiet):
    c = _ctrl(v3ws)
    c.ui.run_status_label.setText("Done · 2 stacks")
    c._last_done_line = "Done · 2 stacks"
    c._refresh_segment_gates(keep_status=True)
    assert c.ui.run_status_label.text() == ""
    assert c.ui.predict_btn.enabled is False
    # the teeth: the same call on schema 2 keeps the done line
    c.state_manager.newer_schema = None
    c.ui.run_status_label.setText("Done · 2 stacks")
    c._refresh_segment_gates(keep_status=True)
    assert c.ui.run_status_label.text() == "Done · 2 stacks"


def test_browse_to_the_same_path_turned_newer_unloads_the_stack(
        v2ws, monkeypatch, quiet):
    c = _ctrl()
    _browse(c, v2ws, monkeypatch)
    c._current_stack_name = "P1.tif"
    c._labels_volume = np.zeros((2, 4, 4), np.uint32)
    _browse(c, v2ws, monkeypatch)                 # same path, still v2
    assert c._current_stack_name == "P1.tif"      # the teeth: kept
    _write(SM.step4_state_path(str(v2ws)), _v3(v2ws))
    _browse(c, v2ws, monkeypatch)                 # same path, now newer
    assert c._current_stack_name is None
    assert c._labels_volume is None


def test_step_exit_on_a_newer_workspace_logs_nothing_more(v3ws, monkeypatch,
                                                          quiet):
    c = _ctrl()
    _browse(c, v3ws, monkeypatch)
    n = sum(T.STATE_NEWER in l for l in c.ui.log_output.lines)
    for _ in range(3):
        c._step4_active = True
        c.on_step_exit()
    assert sum(T.STATE_NEWER in l for l in c.ui.log_output.lines) == n


def test_step1_guard_reads_a_newer_backup_behind_a_broken_main(tmp_path):
    from napari_epicycle.data_preparation._downstream import (
        downstream_uses,
    )
    ws = make_workspace(tmp_path / "bk", patches=("P1.tif",))
    SM.step4_state_path(str(ws)).write_text("{ broken", encoding="utf-8")
    _write(SM.step4_backup_path(str(ws)), _v3(ws))
    assert downstream_uses(str(ws), "P1").step4_kinds != ()
    # the teeth: a schema-2 backup with no result answers nothing
    _write(SM.step4_backup_path(str(ws)), _v2())
    assert downstream_uses(str(ws), "P1").step4_kinds == ()
