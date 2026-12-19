"""Step 4's marks of a stack in regions/: written at once, held when they
cannot be.

Mark good / bad / Unmark and their Undo reach the result's annotations.csv
within about a second, with no Save; the Save button, the stack card's
pill, the Export note and the exit question are about label edits only;
the mark Undo outlives a Save.  When another program has the marks file
open, the change is kept: ③'s status line says so beside Retry, the step
exit, the window close and a workspace change ask only then, Stay keeps it,
Retry writes it.  The changes waiting for their second are written at the
step exit, at the close, when the panel is destroyed and before a Browse;
a Browse to a copy of the workspace never receives them.  A new
segmentation that fails or never runs leaves the marks where they were;
one that starts in a change's second takes the change aside with the
others.  Every reader of the marks agrees with the file after a mark, an
Undo, a Save, a failed or cancelled Reconstruct, and a close and reopen.
On the fakes; the workers run for real.
"""
from __future__ import annotations

import shutil
import time

import numpy as np
import pandas as pd
import pytest

from packages.epicycle_io import regions as RS
from packages.epicycle_io import regions_files as RF

from napari_epicycle.segmentation import _step4_region as R
from napari_epicycle.segmentation import _step4_text as T
from napari_epicycle.segmentation._step4_region_io import _RegionCountsWorker

from .test_step4_layout_copy_panel import _browse, _ctrl, _wait
from .test_step4_region_io import _load, _measure_df, _store, copied  # noqa: F401


def _measured(ws, c, name="P1.tif"):
    """The copied result measured on disk (a table to mark)."""
    store = _store(ws, c, name)
    lab = store.read_labels()
    R.write_step4_measure(store, _measure_df(lab), lab,
                          labels_write_id=store.run().labels_write_id,
                          spacing=None)
    return store


def _no_workbench(c, monkeypatch):
    """The Workbench dock is not opened (a two-cell table has no map)."""
    monkeypatch.setattr(c, "_open_analysis_dock", lambda: None)
    c._analysis_widget = None


@pytest.fixture
def marked(qapp, copied, monkeypatch):
    ws, c = copied
    _measured(ws, c)
    _no_workbench(c, monkeypatch)
    _load(qapp, c)
    assert c._qc_features_df is not None
    return ws, c


def _mark(c, ids, tier):
    c._selected_label_ids = list(ids)
    {"good": c._mark_good, "bad": c._mark_bad, "": c._unmark}[tier]()


def _on_disk(ws, c):
    return R.saved_marks(_store(ws, c))


def _shown(c):
    df = c._qc_features_df
    return {int(k): v for k, v in zip(df["label"], df["qc_tier"]) if v}


def _pump_until(qapp, cond, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        qapp.processEvents()
        if cond():
            return time.time() - t0
        time.sleep(0.02)
    raise AssertionError("not within the time")


@pytest.fixture
def held(monkeypatch):
    """While ``on``, another program has annotations.csv open."""
    monkeypatch.setattr(RF, "REPLACE_RETRY_DELAY_S", 0.0)
    real = RF._os_replace
    state = {"on": False}

    def replace(src, dst):
        if state["on"] and str(dst).endswith("annotations.csv"):
            raise PermissionError("open in Excel")
        return real(src, dst)

    monkeypatch.setattr(RF, "_os_replace", replace)
    return state


@pytest.fixture
def answers(monkeypatch):
    import napari_epicycle.ui_shell.theme as theme
    asked, queue = [], []

    def confirm(parent, title, message, **k):
        asked.append((title, message))
        return queue.pop(0) if queue else False

    monkeypatch.setattr(theme, "themed_confirm", confirm)
    monkeypatch.setattr(theme, "themed_notice", lambda *a, **k: None)
    return asked, queue


# ---------------------------------------------------------------- at once

def test_a_mark_is_on_disk_within_a_second_with_no_save(qapp, marked):
    ws, c = marked
    _mark(c, [1], "good")
    _mark(c, [2], "bad")
    assert not c._has_unsaved_changes and not c._tiers_dirty
    took = _pump_until(qapp, lambda: _on_disk(ws, c) == {1: "good",
                                                         2: "bad"})
    assert took < 2.0
    c._refresh_mt_panel()
    assert c.ui.stack_card[1] != T.MT_STACK_PILL_UNSAVED_MARKS
    assert not c.ui.save_tiers_btn.isEnabled()


def test_undo_writes_back_and_outlives_a_save(qapp, marked):
    ws, c = marked
    _mark(c, [1, 2], "good")
    _mark(c, [2], "bad")
    c._labels_volume[2, 4:6, 4:6] = 0                  # a label edit
    c._labels_epoch += 1
    c._note_edit("paint")
    c._labels_dirty = True
    assert c._save_tier_assignments(confirm=False)
    assert _on_disk(ws, c) == {1: "good", 2: "bad"}    # Save wrote the wait
    assert len(c._mark_history) == 2
    c._undo_mark()
    assert _shown(c) == {1: "good", 2: "good"}
    _pump_until(qapp, lambda: _on_disk(ws, c) == {1: "good", 2: "good"})
    c._undo_mark()
    _pump_until(qapp, lambda: _on_disk(ws, c) == {})
    assert _shown(c) == {}


def test_the_export_note_is_about_label_edits_only(qapp, marked):
    ws, c = marked
    rec = c.state_manager.get_record("P1.tif")
    c.state_manager.set_stack_status("P1.tif", "finalized")
    _mark(c, [1], "good")
    rows = {r["name"]: r for r in c._export_rows()}
    assert rows["P1.tif"].get("why") != T.EXPORT_ROW_UNSAVED
    c._labels_dirty = True
    assert c._has_unsaved_changes
    c.state_manager.restore_record("P1.tif", rec)


# ---------------------------------------------------------------- held

def test_a_held_write_shows_retry_and_is_never_dropped(qapp, marked, held,
                                                       answers):
    ws, c = marked
    asked, queue = answers
    # nothing held: the exit asks nothing and writes the change
    _mark(c, [1], "good")
    assert c.on_step_exit() is None and asked == []
    assert _on_disk(ws, c) == {1: "good"}
    c._step4_active = True
    held["on"] = True
    _mark(c, [2], "bad")
    _pump_until(qapp, lambda: c.ui.qc_status_line.text()
                == T.MT_MARKS_HELD.format(stack="P1.tif"))
    assert c.ui.marks_retry[0] is True
    assert not c._has_unsaved_changes               # no Save would help
    _mark(c, [1], "")                               # the next change retries
    _pump_until(qapp, lambda: c._held_marks()
                and c._held_marks()[0].unsaved_count == 2)
    queue.append(False)                             # Stay
    assert c.on_step_exit() is False
    assert asked[-1] == (T.MARKS_HELD_TITLE, T.EXIT_MARKS_HELD.format(
        n=2, stack="P1.tif"))
    queue.append(False)
    assert c.on_app_close() is False
    held["on"] = False
    c._retry_marks()
    assert _on_disk(ws, c) == {2: "bad"} == _shown(c)
    assert c.ui.qc_status_line.text() == T.MT_MARKS_SAVED.format(
        stack="P1.tif")
    assert c.ui.marks_retry[0] is False
    n = len(asked)
    assert c.on_step_exit() is None and len(asked) == n


def test_leave_drops_the_held_change_and_shows_the_file(qapp, marked, held,
                                                        answers):
    ws, c = marked
    asked, queue = answers
    _mark(c, [1], "good")
    c._flush_marks_now()
    held["on"] = True
    _mark(c, [2], "bad")
    queue.append(True)                              # Leave Without Saving
    assert c.on_step_exit() is None
    assert any(T.say(T.LOG_MARKS_DISCARDED, n=1, stack="P1.tif") in l
               for l in c.ui.log_output.lines)
    held["on"] = False
    assert _on_disk(ws, c) == {1: "good"} == _shown(c)


# ---------------------------------------------------------------- flushed

def _within_the_second(c, ws):
    _mark(c, [1], "good")
    assert _on_disk(ws, c) == {}           # still waiting for its second


def test_the_close_writes_the_waiting_change(qapp, marked, answers):
    ws, c = marked
    _within_the_second(c, ws)
    assert c.on_app_close() is True
    assert _on_disk(ws, c) == {1: "good"}


def test_the_panels_end_writes_the_waiting_change(qapp, marked):
    ws, c = marked
    _within_the_second(c, ws)
    c._on_ui_destroyed()
    assert _on_disk(ws, c) == {1: "good"}


def test_a_browse_writes_the_change_into_its_own_workspace(
        qapp, marked, monkeypatch, tmp_path):
    ws, c = marked
    copy = tmp_path / "copy_of_ws"
    shutil.copytree(ws, copy)
    _within_the_second(c, ws)
    _browse(c, copy, monkeypatch)
    _wait(qapp, c)
    sid = next(p.name for p in (ws / "regions").iterdir()
               if p.is_dir() and not p.name.startswith(("_", ".")))
    rec = {"region": {"stack_id": sid, "target": "cells"}}
    assert R.saved_marks(R.open_store(str(ws), rec)) == {1: "good"}
    assert R.saved_marks(R.open_store(str(copy), rec)) == {}


# ---------------------------------------------------------------- Reconstruct

def test_a_failed_new_segmentation_brings_the_marks_back(qapp, marked,
                                                         monkeypatch):
    ws, c = marked
    _mark(c, [1], "good")
    c._flush_marks_now("Reconstruct")
    cfgs = c._skip_held_marks([{"stack_name": "P1.tif"}])
    real = RS._write_run_json

    def boom(path, payload):
        if (payload.get("segmentation") or {}).get("generation", 0) and \
                payload["segmentation"]["uid"] != c._loaded_uid:
            raise OSError("out of space")
        return real(path, payload)

    monkeypatch.setattr(RS, "_write_run_json", boom)
    with pytest.raises(OSError):
        R.segment_into_region(str(ws), cfgs[0]["region_record"],
                              _store(ws, c).read_labels(),
                              backend=R.BACKEND_IMPORT)
    c._on_stack_error("P1.tif", "reconstruct", "out of space")
    folder = _store(ws, c).folder
    assert not list(folder.glob("annotations.gen*"))
    assert _on_disk(ws, c) == {1: "good"} == _shown(c)


def test_a_cancelled_run_leaves_the_marks_in_place(qapp, marked):
    ws, c = marked
    _mark(c, [2], "bad")
    c._flush_marks_now("Reconstruct")
    c._skip_held_marks([{"stack_name": "P1.tif"}])
    c._cancel_run() if getattr(c, "_seg_worker", None) else None
    assert _on_disk(ws, c) == {2: "bad"} == _shown(c)
    assert not list(_store(ws, c).folder.glob("annotations.gen*"))


def test_a_new_segmentation_takes_a_waiting_change_aside(qapp, marked):
    """A change in its second when Reconstruct starts is written before the
    run, so the new segmentation's write sets it aside with the others and
    the new cells start unmarked."""
    ws, c = marked
    _mark(c, [1], "good")
    assert _on_disk(ws, c) == {}
    c._flush_marks_now("Reconstruct")
    cfgs = c._skip_held_marks([{"stack_name": "P1.tif"}])
    R.segment_into_region(str(ws), cfgs[0]["region_record"],
                          _store(ws, c).read_labels(),
                          backend=R.BACKEND_IMPORT)
    folder = _store(ws, c).folder
    aside = list(folder.glob("annotations.gen*.csv"))
    assert len(aside) == 1
    kept = pd.read_csv(aside[0], dtype=str, keep_default_na=False)
    assert dict(zip(kept["label"].astype(int), kept["qc_tier"])) == {
        1: "good"}
    assert _on_disk(ws, c) == {}


def test_a_stack_whose_marks_are_held_is_left_out(qapp, marked, held):
    ws, c = marked
    held["on"] = True
    _mark(c, [1], "good")
    c._flush_marks_now("Reconstruct")
    assert c._held_marks()
    assert c._skip_held_marks([{"stack_name": "P1.tif"}]) == []
    assert any(T.RECON_MARKS_HELD.format(stack="P1.tif") in l
               for l in c.ui.log_output.lines)


# ---------------------------------------------------------------- readers

def _counts_on_disk(ws, c):
    out = {}
    w = _RegionCountsWorker(str(ws), [("P1.tif", c.state_manager.get_record(
        "P1.tif"))], 1)
    w.counted.connect(lambda _s, res: out.update(res))
    w.run()
    return out["P1.tif"]


def _counts_shown(c):
    from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
        WB_TIER_BUCKETS, wb_tier_bucket,
    )
    counts = {w: 0 for w in WB_TIER_BUCKETS}
    for t in c._qc_features_df["qc_tier"]:
        counts[wb_tier_bucket(t or None)] += 1
    return counts


def _agree(ws, c):
    store = _store(ws, c)
    table = R.read_step4_table(store, str(ws))
    on_disk = {int(k): v for k, v in zip(table["label"], table["qc_tier"])
               if v}
    assert on_disk == _shown(c) == _on_disk(ws, c)
    assert _counts_on_disk(ws, c) == _counts_shown(c)


def test_every_reader_agrees_with_the_file(qapp, marked, monkeypatch):
    ws, c = marked
    _mark(c, [1], "good")
    _mark(c, [2], "bad")
    c._flush_marks_now()
    _agree(ws, c)                                       # a mark
    c._undo_mark()
    c._flush_marks_now()
    _agree(ws, c)                                       # an undo
    c._labels_dirty = True
    c._note_edit("paint")
    assert c._save_tier_assignments(confirm=False)
    _agree(ws, c)                                       # a Save
    # a close and a reopen
    assert c.on_app_close() is True
    c._on_ui_destroyed()
    c2 = _ctrl()
    _no_workbench(c2, monkeypatch)
    _browse(c2, ws, monkeypatch)
    _wait(qapp, c2)
    _load(qapp, c2)
    assert _shown(c2) == {1: "good"}
    _agree(ws, c2)


# ---------------------------------------------------------------- the questions

@pytest.fixture
def asked_with(monkeypatch):
    """Every question with its keywords; the answers from ``queue``."""
    import napari_epicycle.ui_shell.theme as theme
    asked, queue = [], []

    def confirm(parent, title, message, **k):
        asked.append((title, message, k))
        return queue.pop(0) if queue else False

    monkeypatch.setattr(theme, "themed_confirm", confirm)
    monkeypatch.setattr(theme, "themed_notice", lambda *a, **k: None)
    return asked, queue


def _hold_one(qapp, c, held, cells=(2,), tier="bad"):
    held["on"] = True
    _mark(c, list(cells), tier)
    c._flush_marks_now()
    assert c._held_marks()


def test_the_leave_question_stays_by_default_and_leave_is_red(
        qapp, marked, held, asked_with):
    ws, c = marked
    asked, queue = asked_with
    _hold_one(qapp, c, held)
    queue.append(False)
    assert c.on_step_exit() is False
    title, message, k = asked[-1]
    assert title == T.MARKS_HELD_TITLE
    assert message == T.say(T.EXIT_MARKS_HELD, n=1, stack="P1.tif")
    assert "1 cell of" in message
    assert k.get("default") == "cancel" and k.get("accent") == "red"


def test_leave_logs_what_it_dropped(qapp, marked, held, asked_with):
    ws, c = marked
    asked, queue = asked_with
    _hold_one(qapp, c, held)
    queue.append(True)
    assert c.on_step_exit() is None
    assert any(T.LOG_MARKS_DISCARDED_WHAT.format(
        stack="P1.tif", what="2: unmarked → bad") in l
        for l in c.ui.log_output.lines)


def test_the_window_close_drops_nothing(qapp, marked, held, asked_with):
    """At the window close, Leave goes on but drops nothing: the window may
    still stay open (another step's question), and then the marks are as
    they were."""
    ws, c = marked
    asked, queue = asked_with
    _hold_one(qapp, c, held)
    queue.append(True)
    assert c.on_app_close() is True
    assert c._held_marks() and c._held_marks()[0].unsaved_count == 1
    assert _shown(c) == {2: "bad"}
    held["on"] = False
    c._retry_marks()
    assert _on_disk(ws, c) == {2: "bad"}


# ---------------------------------------------------------------- why it is held

def test_a_refusal_retry_cannot_fix_hides_retry(qapp, marked, monkeypatch):
    ws, c = marked
    m = c._loaded_marks()
    monkeypatch.setattr(m._ann, "flush",
                        lambda: (_ for _ in ()).throw(OSError("disk full")))
    _mark(c, [1], "good")
    c._flush_marks_now()
    assert m.held and m.held_reason == "refused"
    assert c.ui.qc_status_line.text() == T.MT_MARKS_REFUSED.format(
        stack="P1.tif")
    assert c.ui.marks_retry[0] is False
    assert any(l.startswith(T.LOG_MARKS_REFUSED.format(
        stack="P1.tif", why="OSError: disk full"))
        for l in c.ui.log_output.lines)
    assert _shown(c) == {1: "good"}             # kept, never dropped


def test_a_read_only_result_refuses_the_mark_first(qapp, marked,
                                                    monkeypatch):
    ws, c = marked
    cards = []
    monkeypatch.setattr(c, "_card_message",
                        lambda text, kind="ok": cards.append((text, kind)))
    c._loaded_marks().read_only = "a newer EpiCycle wrote it"
    _mark(c, [1], "good")
    assert _shown(c) == {} and not c._held_marks()
    assert not getattr(c, "_mark_history", None)
    assert cards[-1] == (T.MARK_READ_ONLY.format(stack="P1.tif"), "warn")
    assert any(T.MARK_READ_ONLY.format(stack="P1.tif") in l
               for l in c.ui.log_output.lines)


def test_retry_is_refused_while_a_job_runs(qapp, marked, held):
    ws, c = marked
    _hold_one(qapp, c, held)
    held["on"] = False
    c._measure_running = True
    try:
        c._retry_marks()
        assert c._held_marks()                    # nothing written
        assert any(T.LOCK_ACTION_REFUSED.format(action="Retry") in l
                   for l in c.ui.log_output.lines)
    finally:
        c._measure_running = False
    c._retry_marks()
    assert not c._held_marks() and _on_disk(ws, c) == {2: "bad"}


def test_a_reload_shows_the_kept_marks(qapp, marked, held):
    """A load of a stack whose marks are kept shows them, not the file."""
    ws, c = marked
    _hold_one(qapp, c, held)
    _load(qapp, c)
    assert _shown(c) == {2: "bad"}
    held["on"] = False
    c._retry_marks()
    assert _on_disk(ws, c) == {2: "bad"} == _shown(c)


# ---------------------------------------------------------------- Save, Finalize, Export

def test_save_beside_held_marks_never_says_plain_saved(qapp, marked, held):
    ws, c = marked
    _hold_one(qapp, c, held)
    c._labels_volume[2, 4:6, 4:6] = 0
    c._labels_epoch += 1
    c._note_edit("paint")
    c._labels_dirty = True
    c._has_unsaved_changes = True
    assert c._save_tier_assignments(confirm=False)
    assert c.ui.qc_status_line.text() == T.MT_SAVED_MARKS_HELD.format(
        stack="P1.tif")


def test_finalize_waits_for_held_marks(qapp, marked, held, asked_with):
    ws, c = marked
    asked, queue = asked_with
    _hold_one(qapp, c, held)
    assert c._finalize() is False
    assert asked == []                         # refused before its question
    assert c.ui.qc_status_line.text() == T.FINALIZE_MARKS_HELD.format(
        stack="P1.tif")


def test_export_writes_the_waiting_marks_first(qapp, marked):
    ws, c = marked
    _mark(c, [1], "good")
    assert _on_disk(ws, c) == {}
    c._export_all_stacks()
    assert _on_disk(ws, c) == {1: "good"}


def test_a_held_stack_is_not_ready_for_export(qapp, marked, held,
                                              asked_with):
    ws, c = marked
    asked, queue = asked_with
    queue.append(True)
    assert c._finalize() is True
    rows = {r["name"]: r for r in c._export_rows()}
    assert rows["P1.tif"]["can_go"]
    _hold_one(qapp, c, held)
    rows = {r["name"]: r for r in c._export_rows()}
    assert not rows["P1.tif"]["can_go"]
    assert rows["P1.tif"]["why"] == T.EXPORT_ROW_WHY_MARKS_HELD


# ---------------------------------------------------------------- the write's thread

def test_a_write_that_never_ends_is_parked_not_dropped(qapp, marked,
                                                       monkeypatch):
    import threading
    from napari_epicycle.segmentation import _annotations as A
    from napari_epicycle.segmentation._step4_region_io import _PARKED_THREADS
    ws, c = marked
    gate, entered = threading.Event(), threading.Event()
    real = A.StackMarks.flush

    def slow(self):
        if threading.current_thread() is not threading.main_thread():
            entered.set()
            gate.wait(10)
        return real(self)

    monkeypatch.setattr(A.StackMarks, "flush", slow)
    _mark(c, [1], "good")
    c._on_marks_timer()                         # the second is up
    assert entered.wait(5)
    t0 = time.time()
    busy = c._wait_marks_threads(ms=200)
    assert time.time() - t0 < 2.0
    parked = [(t, w) for t, w in _PARKED_THREADS if t.isRunning()]
    assert parked and busy
    assert c._flush_marks_now("test") is True   # never waits on the parked
    gate.set()
    for t, w in parked:
        assert t.wait(5000)
        _PARKED_THREADS.discard((t, w))
    _pump_until(qapp, lambda: _on_disk(ws, c) == {1: "good"})


def test_a_normal_write_is_waited_for_quickly(qapp, marked):
    ws, c = marked
    _mark(c, [1], "good")
    c._on_marks_timer()
    t0 = time.time()
    c._flush_marks_now("test")
    assert time.time() - t0 < 1.0
    assert _on_disk(ws, c) == {1: "good"}
