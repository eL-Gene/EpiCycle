"""Deleting a segmentation, and what each per-segmentation action touches.

On the fakes, with a workspace whose P1.tif has a cells result and a nuclei
result in ``regions/``: Delete… moves the nuclei folder of every stack to the
stack's trash on a worker, under the Step 4 lock with its own lock line, and
forgets the segmentation; the cells folder is never touched; the last
segmentation cannot be deleted; a Cancel changes nothing; a result that
cannot move (a file held by another program) keeps the segmentation, its 2D
predictions and the stack open in Measure & tidy, and says so; otherwise the
deleted segmentation's 2D predictions move aside and its open marks are
forgotten; Reset and Reconstruct again open the ACTIVE segmentation's result.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pytest

from napari_epicycle.segmentation import _step4_region as R
from napari_epicycle.segmentation import _step4_text as T

from .test_step4_target_switch import _load, _new, _settle_load, copied  # noqa: F401


def _nuclei_result(ws, c, name="P1.tif"):
    sm = c.state_manager
    with sm.for_target("nuclei"):
        rec = sm.get_record(name)
        rec["target"], rec["target_kind"] = "nuclei", "nuclei"
        lab = np.zeros((3, 6, 6), np.uint32)
        lab[0:2, 1:4, 1:4] = 1
        sid, _lw, store = R.segment_into_region(str(ws), rec, lab)
        sm.set_stack_status(name, "reconstructed",
                            region={"stack_id": sid, "target": "nuclei"})
    c._persist_state()
    return sid


def _digest(folder: Path) -> str:
    h = hashlib.sha1()
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(folder)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def _delete(qapp, c, timeout=60):
    """Delete… and wait for its worker."""
    c._on_delete_target()
    t0 = time.time()
    while getattr(c, "_delete_running", False) and \
            time.time() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        qapp.processEvents()
    assert not getattr(c, "_delete_running", False)


@pytest.fixture
def two(copied):
    ws, c = copied
    _new(c)
    sid = _nuclei_result(ws, c)
    return ws, c, sid


def test_delete_moves_only_its_folders_to_the_trash(qapp, two):
    ws, c, sid = two
    stack = Path(ws) / "regions" / sid
    cells_before = _digest(stack / "cells")
    assert (stack / "nuclei").is_dir()
    asked = []
    c._confirm_delete_target = lambda name, n, *_: asked.append((name, n)) or True
    c.ui.selected = "nuclei"
    _delete(qapp, c)
    assert asked == [("nuclei", 1)]
    assert not (stack / "nuclei").exists()
    assert any(p.name.startswith("nuclei") or "nuclei" in str(p)
               for p in (stack / ".trash").rglob("*"))
    assert _digest(stack / "cells") == cells_before
    sm = c.state_manager
    assert sm.target_order() == ["cells"]
    assert sm.get_stack_status("P1.tif") == "reconstructed"
    from napari_epicycle.segmentation.state_manager import StackStateManager
    again = StackStateManager()
    again.load(str(ws))
    assert again.target_order() == ["cells"]
    assert T.LOG_TARGET_DELETED.format(target="nuclei", n=1, units="stack") \
        in c.ui.log_output.text()


def test_cancel_changes_nothing(qapp, two):
    ws, c, sid = two
    c._confirm_delete_target = lambda name, n, *_: False
    c.ui.selected = "nuclei"
    _delete(qapp, c)
    assert c.state_manager.target_order() == ["cells", "nuclei"]
    assert (Path(ws) / "regions" / sid / "nuclei").is_dir()


def test_the_last_one_cannot_be_deleted(qapp, copied):
    ws, c = copied
    c._confirm_delete_target = lambda name, n, *_: pytest.fail("asked")
    _delete(qapp, c)
    assert c.state_manager.target_order() == ["cells"]
    assert T.TARGET_DELETE_LAST in c.ui.log_output.text()


def test_deleting_the_active_one_unloads_and_falls_back(qapp, two):
    ws, c, sid = two
    assert c._switch_target("nuclei")
    _load(qapp, c)
    c._confirm_delete_target = lambda name, n, *_: True
    c.ui.selected = None                  # no selection: the active one
    _delete(qapp, c)
    assert c._current_stack_name is None
    assert c.state_manager.active_target == "cells"
    assert c.ui.active_target_words == ("cells", "cells")


def test_a_held_file_keeps_the_segmentation(qapp, two, monkeypatch):
    ws, c, sid = two
    from packages.epicycle_io import regions as RG

    def held(self):
        raise PermissionError("annotations.csv is open in another program")
    monkeypatch.setattr(RG.RegionStore, "trash", held)
    c._confirm_delete_target = lambda name, n, *_: True
    c.ui.selected = "nuclei"
    _delete(qapp, c)
    assert c.state_manager.target_order() == ["cells", "nuclei"]
    assert (Path(ws) / "regions" / sid / "nuclei").is_dir()
    assert T.TARGET_DELETE_HELD.format(n=1, units="stack", target="nuclei") \
        in c.ui.log_output.text()


def test_its_predictions_move_aside(qapp, two):
    ws, c, sid = two
    base = c._prediction_cache_dir()
    (base / "nuclei").mkdir(parents=True)
    (base / "nuclei" / "x.npz").write_bytes(b"n")
    (base / "cells").mkdir(parents=True, exist_ok=True)
    (base / "cells" / "y.npz").write_bytes(b"c")
    c._confirm_delete_target = lambda name, n, *_: True
    c.ui.selected = "nuclei"
    _delete(qapp, c)
    assert not (base / "nuclei").exists()
    assert (base / "cells" / "y.npz").read_bytes() == b"c"
    assert list((base / ".deleted").glob("nuclei-*/x.npz"))


def test_reset_and_reconstruct_open_the_active_result(qapp, two):
    ws, c, sid = two
    sm = c.state_manager
    assert R.open_store(str(ws), sm.get_record("P1.tif")).target == "cells"
    sm.set_active_target("nuclei")
    assert R.open_store(str(ws), sm.get_record("P1.tif")).target == "nuclei"
    (cfg,) = c._skip_held_marks([{"stack_name": "P1.tif"}])
    assert R.region_of(cfg["region_record"]) == (sid, "nuclei")


def test_a_held_folder_keeps_its_predictions_and_the_open_stack(
        qapp, two, monkeypatch):
    ws, c, sid = two
    assert c._switch_target("nuclei")
    _load(qapp, c)
    base = c._prediction_cache_dir()
    (base / "nuclei").mkdir(parents=True, exist_ok=True)
    (base / "nuclei" / "x.npz").write_bytes(b"n")
    from packages.epicycle_io import regions as RG

    def held(self):
        raise PermissionError("labels.tif is open in another program")
    monkeypatch.setattr(RG.RegionStore, "trash", held)
    c._confirm_delete_target = lambda name, n, *_: True
    c.ui.selected = None
    _delete(qapp, c)
    sm = c.state_manager
    assert sm.target_order() == ["cells", "nuclei"]
    assert sm.active_target == "nuclei"
    assert c._current_stack_name == "P1.tif"          # its edits kept
    assert (base / "nuclei" / "x.npz").read_bytes() == b"n"


def test_its_open_marks_are_forgotten(qapp, two):
    ws, c, sid = two
    stack = Path(ws) / "regions" / sid
    class Marks:                         # written, nothing held
        has_unsaved = held = False
    c._marks_open = {str(stack / "nuclei"): Marks(),
                     str(stack / "cells"): Marks()}
    c._confirm_delete_target = lambda name, n, *_: True
    c.ui.selected = "nuclei"
    _delete(qapp, c)
    assert list(c._marks_open) == [str(stack / "cells")]


def test_the_delete_runs_under_the_lock_with_its_own_line(qapp, two):
    ws, c, sid = two
    seen = []
    real_start = c._start_step4_thread

    def start(worker, flag, **kw):
        seen.append((flag, c._delete_launch.get("name")))
        return real_start(worker, flag, **kw)
    c._start_step4_thread = start
    c._confirm_delete_target = lambda name, n, *_: True
    c.ui.selected = "nuclei"
    _delete(qapp, c)
    assert seen == [("_delete_running", "nuclei")]
    from napari_epicycle.segmentation._step4_lock import STEP4_BLOCK_FLAGS
    assert "_delete_running" in STEP4_BLOCK_FLAGS
    c._delete_running = True
    try:
        assert c._lock_line_text() == \
            T.STEP4_LOCK_DELETE.format(target="nuclei")
        # a second Delete… (or anything else) is refused meanwhile
        assert c._refuse_while_locked("Delete segmentation")
    finally:
        c._delete_running = False



@pytest.fixture
def said(monkeypatch):
    """The Delete question's text, answered Cancel."""
    import napari_epicycle.ui_shell.theme as theme
    out = []
    monkeypatch.setattr(theme, "themed_confirm",
                        lambda _p, _t, text, **_k: out.append(text) or False)
    return out


def test_delete_says_no_results_only_when_nothing_was_made(qapp, copied,
                                                            said):
    """Nothing past unprocessed and no 2D predictions: "no results yet"."""
    ws, c = copied
    _new(c)
    c.ui.selected = "nuclei"
    c._on_delete_target()
    assert said == [T.TARGET_DELETE_CONFIRM_EMPTY.format(target="nuclei")]


def test_delete_names_the_predictions_it_sets_aside(qapp, copied, said):
    """A segmentation with 2D predictions but no 3D cells: the question
    says its predictions are set aside (never "no results")."""
    ws, c = copied
    _new(c)
    sm = c.state_manager
    with sm.for_target("nuclei"):
        sm.set_stack_status("P1.tif", "predicted")
    (c._prediction_cache_dir() / "nuclei").mkdir(parents=True)
    c.ui.selected = "nuclei"
    c._on_delete_target()
    assert said == [T.TARGET_DELETE_CONFIRM_PREDICTIONS.format(
        target="nuclei")]
    # a predicted stack alone (its cache already gone) is not "nothing"
    (c._prediction_cache_dir() / "nuclei").rmdir()
    c._on_delete_target()
    assert said[-1] == T.TARGET_DELETE_CONFIRM_PREDICTIONS.format(
        target="nuclei")


def test_delete_names_the_results_and_the_predictions(qapp, two, said):
    """With 3D results the count names the stacks; their 2D predictions
    are named too when the segmentation has any."""
    ws, c, sid = two
    c.ui.selected = "nuclei"
    c._on_delete_target()
    assert said[-1] == T.TARGET_DELETE_CONFIRM.format(
        target="nuclei", n=1, units="stack")
    (c._prediction_cache_dir() / "nuclei").mkdir(parents=True)
    c._on_delete_target()
    assert said[-1] == T.TARGET_DELETE_CONFIRM.format(
        target="nuclei", n=1, units="stack") + " " + \
        T.TARGET_DELETE_PREDICTIONS_ASIDE
    assert " 0 " not in " ".join(said)
