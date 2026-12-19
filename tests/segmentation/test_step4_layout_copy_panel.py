"""The copy into the new layout on the panel: Browse asks once (Copy now /
Later); Later keeps the results read-only (every change refuses and asks
again; Load and ticks still work); Copy now runs on a worker under the Step 4
lock and saves the state last; the recovery offer for a state an older
EpiCycle set aside.  On the fakes; the worker runs for real."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from napari_epicycle.segmentation import _step4_text as T
from napari_epicycle.segmentation import state_manager as SM
from napari_epicycle.segmentation.io import StackSegmentationRunStore

from ._step4_fakes import controller
from ._step4_panel import make_workspace


def _v2_ws(tmp_path):
    ws = make_workspace(tmp_path, patches=("P1.tif", "P2.tif"))
    run = ws / "artifacts" / "step4" / "runs" / "20261101T000000Z"
    run.mkdir(parents=True)
    lab = np.zeros((3, 6, 6), np.uint16)
    lab[0:2, 0:3, 0:3] = 1
    lab[1:3, 3:6, 3:6] = 2
    tifffile.imwrite(run / "labels_3d.tif", lab)
    state = {"schema_version": 2, "workspace_root": str(ws),
             "stacks": {"P1.tif": {"status": "reconstructed",
                                   "labels_path": str(run / "labels_3d.tif"),
                                   "source_stack_path": str(
                                       ws / "artifacts/step1/patches/P1.tif")}},
             "session": {"ticked": ["P1.tif"]}, "active_stack": None}
    (ws / "step4_state.json").write_text(json.dumps(state), encoding="utf-8")
    return ws


def _ctrl():
    c = controller(None)
    c.run_store = StackSegmentationRunStore()
    return c


@pytest.fixture
def answers(monkeypatch):
    """The themed confirm's answers, in order; records each question."""
    import napari_epicycle.ui_shell.theme as theme
    asked, queue = [], []

    def confirm(parent, title, message, confirm_text="", cancel_text="", **k):
        asked.append((title, confirm_text, cancel_text))
        return queue.pop(0) if queue else False

    monkeypatch.setattr(theme, "themed_confirm", confirm)
    monkeypatch.setattr(theme, "themed_notice", lambda *a, **k: None)
    return asked, queue


def _browse(c, ws, monkeypatch):
    import napari_epicycle.segmentation.controller as C
    monkeypatch.setattr(C.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(ws)))
    c._browse_workdir()


def _wait(qapp, c, timeout=60):
    t0 = time.time()
    while getattr(c, "_migrate_running", False) and time.time() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        qapp.processEvents()


def test_later_keeps_the_results_read_only(qapp, tmp_path, monkeypatch, answers):
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    before = (ws / "step4_state.json").read_bytes()
    c = _ctrl()
    queue.append(False)                                  # Later
    _browse(c, ws, monkeypatch)
    assert [a[0] for a in asked] == [T.MIGRATE_TITLE]
    assert asked[0][1:] == (T.MIGRATE_NOW, T.MIGRATE_LATER)
    assert c.state_manager.layout_pending
    assert c._lock_line_text() == T.MIGRATE_READ_ONLY
    # a change refuses and asks again; a read does not
    queue.append(False)
    assert c._refuse_while_locked("Measure") is True
    assert len(asked) == 2
    assert any(T.MIGRATE_REFUSED.format(action="Measure") in l
               for l in c.ui.log_output.lines)
    assert c._refuse_while_locked("Load") is False
    assert c._refuse_while_locked("Compute pca") is False
    assert (ws / "step4_state.json").read_bytes() == before   # nothing saved
    assert not (ws / "regions").exists()


def test_an_adopt_never_asks(qapp, tmp_path, answers):
    asked, _ = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    c.adopt_workspace(str(ws))
    assert asked == []
    assert c.state_manager.layout_pending


def test_copy_now_copies_on_a_worker_and_saves_last(qapp, tmp_path, monkeypatch,
                                                   answers):
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    queue.append(True)                                   # Copy now
    lines = []
    real = c._refresh_step4_lock

    def spy():
        lines.append(c._lock_line_text())
        return real()

    monkeypatch.setattr(c, "_refresh_step4_lock", spy)
    _browse(c, ws, monkeypatch)
    _wait(qapp, c)
    assert not c._migrate_running
    assert any(l.startswith("Copying the Step 4 results") for l in lines)
    sm = c.state_manager
    assert not sm.layout_pending
    data = json.loads((ws / "step4_state.json").read_text("utf-8"))
    assert data["schema_version"] == 3 and data["migration"]["done"]
    rec = sm.get_record("P1.tif")
    assert rec["region"]["target"] == "cells"
    assert (ws / "step4_state.v2.json").is_file()
    assert (ws / "artifacts/step4/runs/20261101T000000Z/labels_3d.tif").is_file()
    assert any(T.say(T.MIGRATE_DONE, n=1) in l for l in c.ui.log_output.lines)
    assert not any("1 stacks" in l for l in c.ui.log_output.lines)
    # the stack being copied: "1 of 1" while it copies, never "0 of 1"
    assert T.say(T.STEP4_LOCK_MIGRATE, k=1, n=1) in lines
    assert T.say(T.STEP4_LOCK_MIGRATE, k=0, n=1) not in lines
    assert not any("1 stacks" in l for l in lines)
    assert c._refuse_while_locked("Measure") is False


def test_the_copy_refused_while_another_program_holds_it(qapp, tmp_path,
                                                         monkeypatch, answers):
    import subprocess
    import sys
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (ws / "workspace.lock").write_text(str(child.pid), encoding="utf-8")
        c = _ctrl()
        queue.append(True)
        _browse(c, ws, monkeypatch)
        _wait(qapp, c)
        assert c.state_manager.layout_pending
        assert any(T.MIGRATE_BUSY in l for l in c.ui.log_output.lines)
        assert json.loads((ws / "step4_state.json").read_text(
            "utf-8"))["schema_version"] == 2
    finally:
        child.kill()
        child.wait()


def test_the_v2_after_v3_recovery_offer(qapp, tmp_path, monkeypatch, answers):
    """H6: the set-aside schema-3 state is offered back once, never put back
    silently; Use it again loads it."""
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    queue.append(True)
    _browse(c, ws, monkeypatch)
    _wait(qapp, c)
    v3 = (ws / "step4_state.json").read_text("utf-8")
    # an older EpiCycle sets it aside and writes a schema-2 file
    (ws / "step4_state.json.corrupt-20261216-000000").write_text(v3, "utf-8")
    old = json.loads((ws / "step4_state.v2.json").read_text("utf-8"))
    old["last_updated"] = "2000-01-01T00:00:00"
    (ws / "step4_state.json").write_text(json.dumps(old), encoding="utf-8")
    asked.clear()
    c2 = _ctrl()
    queue.append(True)                                   # Use it again
    _browse(c2, ws, monkeypatch)
    assert asked[0][0] == T.RECOVER_TITLE
    assert asked[0][1:] == (T.RECOVER_USE, T.RECOVER_KEEP)
    assert json.loads((ws / "step4_state.json").read_text(
        "utf-8"))["schema_version"] == 3
    assert not c2.state_manager.layout_pending
    assert c2.state_manager.get_record("P1.tif").get("region")
    assert list(ws.glob("step4_state.json.v2-after-v3-*"))


def test_a_close_during_the_copy_keeps_the_window_open_and_shutdown_stops_it(
        qapp, tmp_path, monkeypatch, answers):
    """The copy writes for minutes: a window close keeps the window open,
    and napari's shutdown stops and releases the copy's thread like every
    other Step 4 job."""
    import threading
    from napari_epicycle.segmentation import _step4_region as R
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    gate = threading.Event()
    real = R.copy_layout

    def slow(*a, **k):
        gate.wait(30)
        return real(*a, **k)

    monkeypatch.setattr(R, "copy_layout", slow)
    queue.append(True)                                   # Copy now
    _browse(c, ws, monkeypatch)
    assert c._migrate_running
    import napari_epicycle.ui_shell.theme as theme
    notices = []
    monkeypatch.setattr(theme, "themed_notice",
                        lambda parent, title, text, **k: notices.append(text))
    assert c.on_app_close() is False
    assert any(T.CLOSE_WHILE_COPYING in l for l in c.ui.log_output.lines)
    # the sections may be folded: a notice says it where the user looks
    assert notices == [T.CLOSE_WHILE_COPYING]
    thread = c._migrate_thread
    assert thread is not None
    gate.set()
    c.shutdown()
    assert c._migrate_thread is None and c._migrate_worker is None
    assert not c._migrate_running
    assert thread.wait(30000)


def test_reset_is_refused_while_the_results_are_not_copied(
        qapp, tmp_path, monkeypatch, answers):
    """Later keeps the earlier files read-only: Reset asks to copy like
    every other change and writes or deletes nothing."""
    from .test_step4_region_io import _load
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    run = ws / "artifacts" / "step4" / "runs" / "20261101T000000Z"
    original = run / "labels_3d_original.tif"
    tifffile.imwrite(original, np.zeros((3, 6, 6), np.uint16))
    state = json.loads((ws / "step4_state.json").read_text("utf-8"))
    state["stacks"]["P1.tif"]["original_labels_path"] = str(original)
    (ws / "step4_state.json").write_text(json.dumps(state), "utf-8")
    labels = (run / "labels_3d.tif").read_bytes()
    c = _ctrl()
    queue.append(False)                                  # Later
    _browse(c, ws, monkeypatch)
    _load(qapp, c)
    asked.clear()
    queue.extend([False, True])          # Later again; a Reset confirm
    c._reset_to_original()
    assert [a[0] for a in asked] == [T.MIGRATE_TITLE]
    assert (run / "labels_3d.tif").read_bytes() == labels
    assert any(T.MIGRATE_REFUSED.format(action="Reset") in l
               for l in c.ui.log_output.lines)


class _Layer:
    def __init__(self, data, name):
        self.data, self.name = data, name
        self.editable, self.mode, self.opacity = True, "paint", 0.5
        self.events = type("E", (), {})()

    def refresh(self):
        pass


class _Viewer:
    def __init__(self):
        self.layers = []

    def add_labels(self, data, name=""):
        lyr = _Layer(data, name)
        self.layers.append(lyr)
        return lyr


def test_every_loaded_stack_is_read_only_while_the_copy_is_declined(
        qapp, tmp_path, monkeypatch, answers):
    """The lock follows the layer: the second stack loaded in read-only
    mode is not paintable either (the flag of the first layer's lock never
    stands for the new layer)."""
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    queue.append(False)                                  # Later
    _browse(c, ws, monkeypatch)
    c.viewer = _Viewer()
    c._labels_volume = np.zeros((2, 2, 2), np.uint16)
    first = c._add_stack_labels_layer()
    c._lock_labels_layer()                     # the load's end
    assert first.editable is False
    c._clear_stack_layers()
    second = c._add_stack_labels_layer()
    c._lock_labels_layer()                     # the load's end
    assert second.editable is False


def test_the_done_line_counts_only_the_stacks_copied(qapp, tmp_path,
                                                     monkeypatch, answers):
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    queue.append(False)                                  # Later
    _browse(c, ws, monkeypatch)
    sid = c.state_manager.get_record("P1.tif")["stack_id"]
    report = {"stacks": {sid: {}, "zz": {"refused": "another stack's"}}}
    c._on_layout_copy_done(c.state_manager.state_copy(), report, [])
    assert any(T.say(T.MIGRATE_DONE, n=1) in l for l in c.ui.log_output.lines)


def test_a_copy_whose_state_save_fails_says_the_results_were_copied(
        qapp, tmp_path, monkeypatch, answers):
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    queue.append(False)                                  # Later
    _browse(c, ws, monkeypatch)

    def refuse(**_k):
        raise OSError("disk full")

    monkeypatch.setattr(c.state_manager, "save", refuse)
    c._on_layout_copy_done(c.state_manager.state_copy(), {"stacks": {}}, [])
    lines = c.ui.log_output.lines
    assert any(T.MIGRATE_SAVE_FAILED in l for l in lines)
    assert not any(T.MIGRATE_FAILED in l for l in lines)


def test_the_lock_line_names_the_stack_being_copied():
    """"4 of 5" while the fifth copies read as stuck: the count is the
    stack being copied."""
    c = _ctrl()
    c._migrate_running = True
    try:
        c._migrate_progress = (4, 5)
        assert c._lock_line_text() == T.say(T.STEP4_LOCK_MIGRATE, k=5, n=5)
        c._migrate_progress = (0, 5)
        assert c._lock_line_text() == T.say(T.STEP4_LOCK_MIGRATE, k=1, n=5)
    finally:
        c._migrate_running = False


def test_the_copy_records_the_packages_version(qapp, tmp_path, monkeypatch,
                                               answers):
    """run.json, the copy's report and the state name the plugin's own
    version."""
    import napari_epicycle
    from napari_epicycle.segmentation import _step4_layout_ui as LU
    assert LU._plugin_version() == napari_epicycle.__version__
    monkeypatch.setattr(napari_epicycle, "__version__", "9.8.7")
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    queue.append(True)                                   # Copy now
    _browse(c, ws, monkeypatch)
    _wait(qapp, c)
    report = json.loads((ws / "regions" / "MIGRATION_REPORT.json")
                        .read_text("utf-8"))
    assert report["runs"][-1]["plugin_version"] == "9.8.7"
    state = json.loads((ws / "step4_state.json").read_text("utf-8"))
    assert state["migration"]["plugin_version"] == "9.8.7"


def test_thumbnails_are_not_written_into_the_workspace_while_read_only(
        qapp, tmp_path, monkeypatch, answers):
    """Read-only means nothing written: the pictures go to a temp folder
    until the results are copied, then into the workspace again."""
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    queue.append(False)                                  # Later
    _browse(c, ws, monkeypatch)
    assert c._layout_pending()
    assert ws not in c._thumb_cache_dir().parents
    queue.append(True)                                   # Copy now
    c._refuse_while_locked("Measure")
    _wait(qapp, c)
    assert not c._layout_pending()
    assert c._thumb_cache_dir() == ws / "artifacts" / "step4" / "thumbs"


def test_use_it_again_names_stacks_an_older_version_edited_after_the_copy(
        qapp, tmp_path, monkeypatch, answers):
    """After this version's state is put back, a stack whose earlier files
    an older EpiCycle rewrote after the copy is named: those edits are not
    in the regions folder."""
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    queue.append(True)                                   # Copy now
    _browse(c, ws, monkeypatch)
    _wait(qapp, c)
    sm = c.state_manager
    assert not sm.layout_pending
    # the older version rewrites the earlier labels after the copy
    tif = ws / "artifacts" / "step4" / "runs" / "20261101T000000Z" \
        / "labels_3d.tif"
    lab = tifffile.imread(tif)
    lab[0, 0, 0] = 0 if lab[0, 0, 0] else 1
    tifffile.imwrite(tif, lab)
    sm.recovery_candidate = (ws / "step4_state.json.corrupt-1",)
    monkeypatch.setattr(sm, "restore_recovery", lambda: True)
    queue.append(True)                                   # Use it again
    assert c._offer_recovery()
    want = T.say(T.RECOVER_CHANGED_SINCE, n=1, names="P1.tif")
    assert any(want in l for l in c.ui.log_output.lines), \
        c.ui.log_output.lines[-5:]


def test_use_it_again_says_nothing_when_no_stack_changed(
        qapp, tmp_path, monkeypatch, answers):
    asked, queue = answers
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    queue.append(True)                                   # Copy now
    _browse(c, ws, monkeypatch)
    _wait(qapp, c)
    sm = c.state_manager
    sm.recovery_candidate = (ws / "step4_state.json.corrupt-1",)
    monkeypatch.setattr(sm, "restore_recovery", lambda: True)
    queue.append(True)                                   # Use it again
    assert c._offer_recovery()
    assert not any("changed" in l and "after their results were copied" in l
                   for l in c.ui.log_output.lines)
