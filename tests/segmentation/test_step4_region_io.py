"""Step 4 reading and writing a stack's result in regions/ (the run model).

A schema-2 workspace is copied into the new layout on the panel (Copy now),
then: Load reads the region's labels and the write id; Save writes the labels
through the region store (a Save of labels changed elsewhere since the load is
refused, nothing written); the labels layer is locked while a Save writes and
a window close during a Save keeps the window open; Reset is refused across a
segmentation; a Reconstruct writes a new segmentation into the region (the
store sets the marks aside inside that write; nothing is set aside before
the run); the Export rows,
the counts and the thumbnails read the region by write ids; Step 1's guard
reads schema 3.  On the fakes; the workers run for real.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from napari_epicycle.segmentation import _step4_region as R
from napari_epicycle.segmentation import _step4_rows as S4R
from napari_epicycle.segmentation import _step4_text as T

from .test_step4_layout_copy_panel import _browse, _ctrl, _v2_ws, _wait


@pytest.fixture
def copied(qapp, tmp_path, monkeypatch):
    """A workspace copied into regions/ (Copy now) and its controller."""
    import napari_epicycle.ui_shell.theme as theme
    monkeypatch.setattr(theme, "themed_confirm", lambda *a, **k: True)
    monkeypatch.setattr(theme, "themed_notice", lambda *a, **k: None)
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    _browse(c, ws, monkeypatch)
    _wait(qapp, c)
    assert not c.state_manager.layout_pending
    return ws, c


def _load(qapp, c, name="P1.tif", timeout=60):
    c._request_load(name)
    t0 = time.time()
    while getattr(c, "_load_in_flight", False) and time.time() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        qapp.processEvents()
    assert c._current_stack_name == name


def _store(ws, c, name="P1.tif"):
    return R.open_store(str(ws), c.state_manager.get_record(name))


def test_load_reads_the_region_and_its_write_id(qapp, copied):
    ws, c = copied
    _load(qapp, c)
    store = _store(ws, c)
    assert c._loaded_write_id == store.run().labels_write_id
    assert np.array_equal(c._labels_volume, store.read_labels())
    assert c._loaded_uid == store.run().segmentation_uid


def test_save_writes_the_labels_into_the_region(qapp, copied):
    ws, c = copied
    _load(qapp, c)
    before = _store(ws, c).run().labels_write_id
    c._labels_volume[1, 0:2, 0:2] = 0                  # erase a corner
    assert c._labels_volume.any()
    c._labels_epoch += 1
    c._note_edit("paint")
    c._labels_dirty = True
    c._has_unsaved_changes = True
    assert c._save_tier_assignments(confirm=False)
    store = _store(ws, c)
    assert store.run().labels_write_id != before
    assert c._loaded_write_id == store.run().labels_write_id
    assert np.array_equal(store.read_labels(), c._labels_volume)
    assert not c._labels_dirty


def test_a_save_of_labels_changed_elsewhere_is_refused(qapp, copied):
    """H4: another window wrote the labels since the load; this Save would
    undo it, so nothing is written."""
    ws, c = copied
    _load(qapp, c)
    store = _store(ws, c)
    other = store.read_labels()
    other[0, 0, 0] = 0
    store.write_labels(other, reason="paint",
                       labels_write_id=store.run().labels_write_id)
    theirs = store.run().labels_write_id
    c._labels_volume[1, 5, 5] = 0
    c._labels_epoch += 1
    c._note_edit("paint")
    c._labels_dirty = True
    c._has_unsaved_changes = True
    assert not c._save_tier_assignments(confirm=False)
    assert _store(ws, c).run().labels_write_id == theirs
    assert c.ui.qc_status_line.text() == T.LABELS_STALE.format(
        stack="P1.tif")
    assert c._has_unsaved_changes


def test_the_labels_layer_is_locked_while_a_save_writes(qapp, copied):
    """H4: a Save is a volume job: no paint lands while it writes."""
    ws, c = copied
    assert "_save_in_flight" in c._VOLUME_JOB_FLAGS


def test_a_close_during_a_save_keeps_the_window_open(qapp, copied,
                                                     monkeypatch):
    """H4: the close never abandons a Save half-written; a notice says why
    (the log and ③ may be folded away)."""
    import napari_epicycle.ui_shell.theme as theme
    ws, c = copied
    _load(qapp, c)
    notices = []
    monkeypatch.setattr(theme, "themed_notice",
                        lambda parent, title, text, **k: notices.append(text))
    c._save_in_flight = True
    try:
        assert c.on_app_close() is False
    finally:
        c._save_in_flight = False
    assert any(T.CLOSE_WHILE_SAVING.format(stack="P1.tif") in l
               for l in c.ui.log_output.lines)
    assert notices == [T.CLOSE_WHILE_SAVING.format(stack="P1.tif")]


def test_reset_is_refused_across_a_segmentation(qapp, copied):
    """H7: the original belongs to the copied segmentation; a new one was
    written since (another window), so Reset refuses."""
    ws, c = copied
    _load(qapp, c)
    rec = c.state_manager.get_record("P1.tif")
    assert rec.get("original_uid") == rec.get("segmentation_uid")
    store = _store(ws, c)
    store.segment(store.read_labels(), backend="import", writer="test")
    before = store.run().labels_write_id
    c._reset_to_original()
    assert _store(ws, c).run().labels_write_id == before
    assert c.ui.qc_status_line.text() == T.RESET_OTHER_SEGMENTATION.format(
        stack="P1.tif")


def test_reconstruct_writes_a_new_segmentation_and_keeps_the_axes_used(
        qapp, copied, tmp_path):
    """M11: run.json records the axes the backend used (its manifest), not
    the record's axes now."""
    from napari_epicycle.segmentation.controller import (
        _StackSegmentationWorker,
    )
    ws, c = copied
    run = ws / "artifacts" / "step4" / "runs" / "20261201T000000Z"
    run.mkdir(parents=True)
    lab = np.zeros((3, 6, 6), np.uint16)
    lab[0:3, 0:2, 0:2] = 4
    tifffile.imwrite(run / "labels_3d.tif", lab)
    (run / "manifest.json").write_text(json.dumps(
        {"run_id": run.name, "axes": "ZYX",
         "seg_config": {"channels": [0, 0]}}), encoding="utf-8")
    rec = c.state_manager.get_record("P1.tif")
    rec_axes = rec.get("axes")
    w = _StackSegmentationWorker([], pipeline_service=None)
    result = {"labels_path": str(run / "labels_3d.tif"),
              "manifest_path": str(run / "manifest.json"),
              "num_cells_final": 1}
    w._into_region({"working_dir": str(ws), "region_record": rec,
                    "made_with": None}, result)
    result["source_stack_path"] = rec.get("source_stack_path", "")
    c._on_stack_completed("P1.tif", result)
    store = _store(ws, c)
    seg = store.run().raw["segmentation"]
    assert seg["input"]["axes_used"] == "ZYX"
    assert seg["input"]["axes_from"] == "manifest"
    assert rec_axes != "ZYX"            # the record's axes now differ
    now = c.state_manager.get_record("P1.tif")
    assert now["original_uid"] == store.run().segmentation_uid
    assert now["status"] == "reconstructed"
    assert np.array_equal(store.read_labels(), lab)
    # never the earlier layout's run folder
    assert (ws / "artifacts/step4/runs/20261101T000000Z/labels_3d.tif").is_file()


def test_reconstruct_leaves_the_marks_in_place_until_the_new_segmentation(
        qapp, copied):
    """Nothing is set aside before the run: a close or a crash during a
    long Reconstruct strands no marks.  The store sets them aside inside
    the new segmentation's write."""
    ws, c = copied
    store = _store(ws, c)
    res = store.annotations.set("qc_tier", [1], "good",
                                uid=store.run().segmentation_uid)
    assert res.ok
    cfgs = c._skip_held_marks([{"stack_name": "P1.tif"}])
    assert cfgs and cfgs[0]["region_record"]["region"]
    assert (store.folder / "annotations.csv").exists()
    c._on_stack_error("P1.tif", "reconstruct", "boom")
    assert R.saved_marks(_store(ws, c)).get(1) == "good"
    # the new segmentation sets them aside; they never come back to it
    R.segment_into_region(str(ws), cfgs[0]["region_record"],
                          store.read_labels(), backend=R.BACKEND_IMPORT)
    assert R.saved_marks(_store(ws, c)) == {}


def test_reconstruct_skips_a_stack_whose_marks_file_is_held(
        qapp, copied, monkeypatch):
    """Another program holds the marks file: the stack is left out, the log
    names it, and ② says why when nothing is left to run."""
    ws, c = copied
    monkeypatch.setattr(R, "marks_file_held", lambda ws_, rec: True)
    assert c._skip_held_marks([{"stack_name": "P1.tif"}]) == []
    assert any(T.RECON_MARKS_HELD.format(stack="P1.tif") in l
               for l in c.ui.log_output.lines)
    assert c.ui.run_status_label.text() == T.SEG_MARKS_HELD


@pytest.mark.skipif(os.name != "nt", reason="a share-mode lock (Windows)")
def test_the_held_probe_reads_a_spreadsheet_lock_and_changes_nothing(
        qapp, copied):
    import ctypes
    from ctypes import wintypes
    ws, c = copied
    store = _store(ws, c)
    assert store.annotations.set("qc_tier", [1], "good",
                                 uid=store.run().segmentation_uid).ok
    rec = c.state_manager.get_record("P1.tif")
    path = store.folder / "annotations.csv"
    before = path.read_bytes()
    assert not R.marks_file_held(str(ws), rec)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD,
                                wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD,
                                wintypes.HANDLE]
    # GENERIC_READ, FILE_SHARE_READ only, OPEN_EXISTING (as a spreadsheet)
    h = k32.CreateFileW(str(path), 0x80000000, 0x1, None, 3, 0, None)
    assert h and h != wintypes.HANDLE(-1).value
    try:
        assert R.marks_file_held(str(ws), rec)
    finally:
        k32.CloseHandle(h)
    assert not R.marks_file_held(str(ws), rec)
    assert path.read_bytes() == before


def test_export_rows_counts_and_thumbnails_read_the_region(qapp, copied):
    """M5: the Export row by the write ids Finalize recorded; the counts by
    the saved marks; the thumbnails keyed by the labels write id."""
    from napari_epicycle.segmentation._step4_region_io import (
        _RegionCountsWorker,
    )
    ws, c = copied
    store = _store(ws, c)
    lab = store.read_labels()
    ids = [int(i) for i in np.unique(lab) if i]
    df = pd.DataFrame({"label": ids, "area": [float((lab == i).sum())
                                              for i in ids]})
    R.write_step4_measure(store, df, lab,
                          labels_write_id=store.run().labels_write_id,
                          spacing={"zyx": [1.0, 1.0, 1.0]})
    store.annotations.set("qc_tier", [ids[0]], "good",
                          uid=store.run().segmentation_uid)
    rec = c.state_manager.get_record("P1.tif")
    assert rec.get("qc_features_csv")              # the region's table
    # counts
    got = {}
    w = _RegionCountsWorker(str(ws), [("P1.tif", rec)], "s")
    w.counted.connect(lambda stamp, out: got.update(out))
    w.run()
    assert got["P1.tif"]["good"] == 1
    assert got["P1.tif"]["unmarked"] == len(ids) - 1
    # export row: finalized ids match, then a later mark asks to refinalize
    rec = dict(rec, status="finalized", measured_spacing=rec.get("spacing"),
               finalized_ids={"labels": rec["labels_write_id"],
                              "table": rec["table_write_id"],
                              "marks": rec["marks_sig"]})
    assert S4R.export_row("P1.tif", rec)["can_go"]
    time.sleep(0.01)
    store.annotations.set("qc_tier", [ids[-1]], "bad",
                          uid=store.run().segmentation_uid)
    rec2 = dict(c.state_manager.get_record("P1.tif"),
                status="finalized", measured_spacing=rec.get("spacing"),
                finalized_ids=rec["finalized_ids"])
    assert S4R.export_row("P1.tif", rec2)["why"] == \
        T.EXPORT_ROW_WHY_REFINALIZE
    # thumbnails: keyed by the write id, never the mirror's time
    c._rows = [{"name": "P1.tif", "path": rec.get("source_stack_path") or
                str(ws / "x.tif"), "labels_path": rec["labels_path"]}]
    k1 = c._thumb_label_stamps()
    os.utime(rec["labels_path"], None)
    assert c._thumb_label_stamps() == k1
    lab2 = lab.copy()
    lab2[0, 0, 0] = 0
    store.write_labels(lab2, reason="paint",
                       labels_write_id=store.run().labels_write_id)
    assert c._thumb_label_stamps() != k1


def test_step1_guard_reads_schema_3(qapp, copied):
    from napari_epicycle.data_preparation._downstream import _step4_uses
    ws, c = copied
    assert _step4_uses(str(ws), "P1") == ("reconstruction",)
    assert _step4_uses(str(ws), "P9") == ()


def test_reconcile_adopts_no_run_folder_after_the_copy(qapp, copied):
    """H3 on the panel: a refresh after the copy registers no run manifest
    as a result."""
    ws, c = copied
    run = ws / "artifacts" / "step4" / "runs" / "20261102T000000Z"
    run.mkdir(parents=True)
    tifffile.imwrite(run / "labels_3d.tif", np.ones((2, 4, 4), np.uint16))
    (run / "manifest.json").write_text(json.dumps({
        "run_id": run.name, "labels_path": str(run / "labels_3d.tif"),
        "source_stack_path": str(ws / "artifacts/step1/patches/P2.tif")}),
        encoding="utf-8")
    before = json.loads((ws / "step4_state.json").read_text("utf-8"))
    c._refresh_stacks()
    assert c.state_manager.get_stack_status("P2.tif") in (None,
                                                          "unprocessed")
    sm = c.state_manager
    assert sm.get_record("P1.tif")["region"]
    assert len(before["stacks"]) == len(json.loads(
        (ws / "step4_state.json").read_text("utf-8"))["stacks"])


def _dirty(c, kind="paint"):
    c._labels_epoch += 1
    c._note_edit(kind)
    c._labels_dirty = True
    c._has_unsaved_changes = True


def test_a_reused_id_is_renumbered_in_the_volume_and_the_layer(qapp, copied):
    """The store gives a painted id that was removed before a new id above
    the earlier ones; the map is applied to the loaded volume."""
    ws, c = copied
    _load(qapp, c)
    c._labels_volume[c._labels_volume == 2] = 0          # remove cell 2
    _dirty(c, "remove")
    assert c._save_tier_assignments(confirm=False)
    c._labels_volume[2, 0:2, 0:2] = 2                    # paint id 2 again
    _dirty(c)
    assert c._save_tier_assignments(confirm=False)
    on_disk = _store(ws, c).read_labels()
    assert 2 not in np.unique(on_disk)
    assert np.array_equal(on_disk, c._labels_volume)


def _measure_df(lab):
    ids = [int(i) for i in np.unique(lab) if i]
    return pd.DataFrame({"label": ids,
                         "area": [float((lab == i).sum()) for i in ids],
                         "qc_tier": [""] * len(ids),
                         "label_status": ["active"] * len(ids)})


def test_a_measure_of_the_saved_labels_is_written_at_once(qapp, copied):
    ws, c = copied
    _load(qapp, c)
    wid = c._loaded_write_id
    df = _measure_df(c._labels_volume)
    c._keep_region_measure("P1.tif", df, None,
                           {"write_id": wid, "spacing": {"zyx": [1, 1, 1]}},
                           False)
    store = _store(ws, c)
    assert R.measure_current(store.run().raw)
    assert list(store.read_table()["label"]) == list(df["label"])
    assert c._held_measure is None


def test_a_measure_of_edited_labels_waits_for_the_save(qapp, copied):
    """The table is written right after the labels it describes; an edit
    after the Measure drops it (never a table of other labels)."""
    ws, c = copied
    _load(qapp, c)
    c._labels_volume[1, 0:2, 0:2] = 0
    _dirty(c)
    df = _measure_df(c._labels_volume)
    c._keep_region_measure("P1.tif", df, None,
                           {"write_id": None, "spacing": {"zyx": [1, 1, 1]}},
                           False)
    assert c._held_measure is not None
    assert not R.measure_current(_store(ws, c).run().raw)
    assert c._save_tier_assignments(confirm=False)
    store = _store(ws, c)
    assert R.measure_current(store.run().raw)
    assert np.array_equal(store.read_labels(), c._labels_volume)
    # an edit after a Measure: the held table is dropped at the Save
    df2 = _measure_df(c._labels_volume)
    c._keep_region_measure("P1.tif", df2, None,
                           {"write_id": None, "spacing": None}, True)
    c._labels_volume[0, 0, 0] = 0
    _dirty(c)
    assert c._save_tier_assignments(confirm=False)
    assert not R.measure_current(_store(ws, c).run().raw)


def test_a_save_whose_table_fails_follows_the_written_labels(qapp, copied,
                                                             monkeypatch):
    """The labels are written and the table is not: the next Save is not
    refused as stale; it writes the table."""
    ws, c = copied
    _load(qapp, c)
    c._labels_volume[1, 0:2, 0:2] = 0
    _dirty(c)
    c._keep_region_measure("P1.tif", _measure_df(c._labels_volume), None,
                           {"write_id": None, "spacing": None}, False)
    real = R.write_step4_measure
    calls = []

    def once(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("disk full")
        return real(*a, **k)

    monkeypatch.setattr(R, "write_step4_measure", once)
    assert not c._save_tier_assignments(confirm=False)
    # the cells were written: the sentence never says nothing was
    assert c.ui.qc_status_line.text() == T.MT_SAVE_PARTIAL.format(
        stack="P1.tif")
    store = _store(ws, c)
    assert c._loaded_write_id == store.run().labels_write_id
    assert np.array_equal(store.read_labels(), c._labels_volume)
    assert c._has_unsaved_changes
    assert c._save_tier_assignments(confirm=False)
    assert R.measure_current(_store(ws, c).run().raw)


def _quick_measure(monkeypatch):
    """The Measure worker with its extraction stood in for: the frame is one
    row per cell of the volume it was given; the launch-time marks are put
    on it as the real worker does."""
    import napari_epicycle.segmentation.controller as C

    class Quick(C._StackQCFeatureWorker):
        def _run_extraction(self):
            lab = self._labels_array
            ids = [int(i) for i in np.unique(lab) if i]
            df = pd.DataFrame({"label": ids, "area": [
                float((lab == i).sum()) for i in ids]})
            self._apply_launch_tiers(df)
            self.progress.emit(100)
            self._emitted = True
            self.finished.emit(df, self._stack_name, self._token)

    monkeypatch.setattr(C, "_StackQCFeatureWorker", Quick)


def _measure(qapp, c, monkeypatch, timeout=60):
    _quick_measure(monkeypatch)
    monkeypatch.setattr(c, "_open_analysis_dock", lambda: None)
    c._run_feature_extraction(skip_probability=True)
    t0 = time.time()
    while getattr(c, "_measure_running", False) and \
            time.time() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        qapp.processEvents()
    assert c._qc_features_df is not None


def test_a_measure_without_a_current_table_keeps_the_saved_marks(
        qapp, copied, monkeypatch):
    """The table no longer describes the labels, so the load shows no table
    and no marks; Measure then marks one cell and Save: every other saved
    mark is still on disk."""
    ws, c = copied
    store = _store(ws, c)
    lab = store.read_labels()
    R.write_step4_measure(store, _measure_df(lab), lab,
                          labels_write_id=store.run().labels_write_id,
                          spacing=None)
    edited = lab.copy()
    edited[0, 0, 0] = 0
    store.write_labels(edited, reason="paint",
                       labels_write_id=store.run().labels_write_id)
    assert not R.measure_current(store.run().raw)
    assert store.annotations.set("qc_tier", [1], "good",
                                 uid=store.run().segmentation_uid).ok
    _load(qapp, c)
    assert c._qc_features_df is None
    _measure(qapp, c, monkeypatch)
    assert dict(zip(c._qc_features_df["label"],
                    c._qc_features_df["qc_tier"])).get(1) == "good"
    c._selected_label_ids = [2]
    c._mark_bad()
    assert c._save_tier_assignments(confirm=False)
    assert R.saved_marks(_store(ws, c)) == {1: "good", 2: "bad"}


def test_a_save_writes_no_marks(qapp, copied, monkeypatch):
    """The marks are written as they are made, never by Save: a Save of a
    table whose marks differ from the file leaves the file as it is."""
    ws, c = copied
    store = _store(ws, c)
    uid = store.run().segmentation_uid
    assert store.annotations.set("qc_tier", [1], "good", uid=uid).ok
    _load(qapp, c)
    c._qc_features_df = pd.DataFrame({"label": [1, 2],
                                      "qc_tier": ["", "bad"],
                                      "label_status": ["active", "active"]})
    c._labels_volume[1, 0:2, 0:2] = 0
    _dirty(c)
    before = (store.folder / "annotations.csv").read_bytes()
    assert c._save_tier_assignments(confirm=False)
    assert (store.folder / "annotations.csv").read_bytes() == before
    assert R.saved_marks(_store(ws, c)) == {1: "good"}


def test_a_measure_written_at_once_holds_the_save_lock_and_hands_copies(
        qapp, copied, monkeypatch):
    """The table write waits in a local event loop: while it runs the panel
    stays locked (no paint, no Save, no Load, no close), and the worker
    reads copies of the volume and the table."""
    from napari_epicycle.segmentation import _step4_region_io as IO
    ws, c = copied
    _load(qapp, c)
    seen = {}
    real = IO.run_and_wait

    def spy(worker):
        seen["flag"] = c._save_in_flight
        seen["close"] = c.on_app_close()
        seen["labels"] = worker._measure["labels"]
        seen["df"] = worker._measure["df"]
        return real(worker)

    monkeypatch.setattr(IO, "run_and_wait", spy)
    df = _measure_df(c._labels_volume)
    c._keep_region_measure("P1.tif", df, None,
                           {"write_id": c._loaded_write_id,
                            "spacing": {"zyx": [1, 1, 1]}}, False)
    assert seen["flag"] is True
    assert seen["close"] is False
    assert seen["labels"] is not c._labels_volume
    assert np.array_equal(seen["labels"], c._labels_volume)
    assert seen["df"] is not df
    assert c._save_in_flight is False
    assert R.measure_current(_store(ws, c).run().raw)


def test_a_save_hands_the_worker_copies(qapp, copied, monkeypatch):
    """A Save's worker never reads the live volume or the live table: an
    undo landing during the wait cannot change what is written; the marks
    are never the Save's."""
    from napari_epicycle.segmentation import _step4_region_io as IO
    ws, c = copied
    _load(qapp, c)
    c._labels_volume[1, 0:2, 0:2] = 0
    _dirty(c)
    c._keep_region_measure("P1.tif", _measure_df(c._labels_volume), None,
                           {"write_id": None, "spacing": None}, False)
    c._qc_features_df = _measure_df(c._labels_volume)
    seen = {}
    real = IO.run_and_wait

    def spy(worker):
        assert not hasattr(worker, "_marks")
        seen.update(vol=worker._volume,
                    labels=worker._measure["labels"],
                    df=worker._measure["df"])
        return real(worker)

    monkeypatch.setattr(IO, "run_and_wait", spy)
    assert c._save_tier_assignments(confirm=False)
    assert seen["vol"] is not c._labels_volume
    assert seen["labels"] is not c._labels_volume
    assert seen["df"] is not c._qc_features_df


def test_run_and_wait_quits_its_thread_and_waits_with_a_limit(qapp,
                                                              monkeypatch):
    """The thread is told to quit after the loop (a queued quit the loop
    never delivered would leave the wait blocked forever), and the wait has
    a limit."""
    from qtpy.QtCore import QObject, QThread, Signal
    from napari_epicycle.segmentation import _step4_region_io as IO
    calls = []

    class Spy(QThread):
        def quit(self):
            calls.append("quit")
            super().quit()

        def wait(self, *args):
            calls.append(("wait", args))
            return super().wait(*args)

    class W(QObject):
        finished = Signal(object)

        def run(self):
            self.finished.emit({"ok": True})

    monkeypatch.setattr(IO, "QThread", Spy)
    assert IO.run_and_wait(W()) == {"ok": True}
    waits = [c for c in calls if isinstance(c, tuple)]
    assert waits and waits[-1][1], "the wait has a limit"
    assert calls.index(waits[-1]) > 0 and calls[calls.index(waits[-1]) - 1] \
        == "quit"


def test_reset_is_live_for_a_stack_in_regions(qapp, copied):
    """A stack in regions/ keeps its original as a ref; Reset reads it, so
    the button is live once the stack is loaded."""
    ws, c = copied
    _load(qapp, c)
    c._refresh_mt_panel()
    assert c.ui.reset_original_btn.isEnabled()


def _written_elsewhere(ws, c):
    store = _store(ws, c)
    other = store.read_labels()
    other[0, 0, 0] = 0
    store.write_labels(other, reason="paint",
                       labels_write_id=store.run().labels_write_id)
    return other, store.run().labels_write_id


def test_a_click_on_the_loaded_row_loads_cells_changed_elsewhere(qapp,
                                                                 copied):
    """What the stale sentence promises: a click on the loaded row loads
    the newer cells when another window wrote them since the load."""
    ws, c = copied
    _load(qapp, c)
    other, theirs = _written_elsewhere(ws, c)
    _load(qapp, c)
    assert c._loaded_write_id == theirs
    assert np.array_equal(c._labels_volume, other)


def test_a_reset_of_cells_changed_elsewhere_says_so(qapp, copied):
    ws, c = copied
    _load(qapp, c)
    other, theirs = _written_elsewhere(ws, c)
    c._reset_to_original()
    assert _store(ws, c).run().labels_write_id == theirs
    assert c.ui.qc_status_line.text() == T.RESET_STALE.format(
        stack="P1.tif")


def test_a_stack_without_a_current_labels_copy_reads_its_store(qapp, copied):
    """The labels.tif copy is missing (the store skips it over its size
    limit) or out of date: the record names no copy, the row still has a
    result, and Load reads the store."""
    ws, c = copied
    store = _store(ws, c)
    lab = store.read_labels()
    lab[0, 0, 0] = 0
    store.write_labels(lab, reason="paint",
                       labels_write_id=store.run().labels_write_id,
                       tiff=False)                         # out of date
    rec = c.state_manager.get_record("P1.tif")
    assert (store.folder / "labels.tif").is_file()
    assert not rec.get("labels_path")
    row = S4R.build_row({"name": "P1.tif", "path": ""}, rec)
    assert row["has_result"]
    (store.folder / "labels.tif").unlink()                 # missing
    assert not c.state_manager.get_record("P1.tif").get("labels_path")
    _load(qapp, c)
    assert np.array_equal(c._labels_volume, _store(ws, c).read_labels())


def test_the_marks_signature_survives_a_copied_workspace(qapp, copied,
                                                         tmp_path):
    """A finalized stack stays exportable in a copy of the workspace: the
    marks are signed by their content, not by the file's time."""
    import shutil
    ws, c = copied
    store = _store(ws, c)
    assert store.annotations.set("qc_tier", [1], "good",
                                 uid=store.run().segmentation_uid).ok
    sig = c.state_manager.get_record("P1.tif")["marks_sig"]
    assert sig
    copy = tmp_path / "copied_ws"
    shutil.copytree(ws, copy)
    marks = R.region_folder(str(copy), c.state_manager.get_record(
        "P1.tif")) / "annotations.csv"
    os.utime(marks, (1_000_000_000, 1_000_000_000))
    assert R.marks_sig(marks) == sig
    assert R.stamps(str(copy), c.state_manager.get_record("P1.tif"))[2] \
        == sig


def test_a_held_measure_is_on_the_record_only_after_the_save(
        qapp, copied, monkeypatch):
    """A Measure of edited cells waits for the next Save: until then the
    state file does not say "measured" (a Discard would leave it lying),
    while the panel shows the Measure."""
    ws, c = copied
    _load(qapp, c)
    c._labels_volume[1, 0:2, 0:2] = 0
    _dirty(c)
    _measure(qapp, c, monkeypatch)
    assert c._held_measure is not None
    rec = c.state_manager.get_record("P1.tif")
    assert rec.get("status") != "qc_extracted" and not rec.get("measured_at")
    assert "measured_at" not in (ws / "step4_state.json").read_text("utf-8")
    assert c._loaded_record()["status"] == "qc_extracted"
    assert c._save_tier_assignments(confirm=False)
    rec = c.state_manager.get_record("P1.tif")
    assert rec["status"] == "qc_extracted" and rec["measured_at"]
    assert "measured_at" in (ws / "step4_state.json").read_text("utf-8")


def test_reconcile_demotes_a_table_of_earlier_labels(qapp, copied):
    """The labels were written after the Measure: the state's "measured"
    goes back to reconstructed; the border cells' record stays."""
    ws, c = copied
    store = _store(ws, c)
    lab = store.read_labels()
    R.write_step4_measure(store, _measure_df(lab), lab,
                          labels_write_id=store.run().labels_write_id,
                          spacing=None)
    sm = c.state_manager
    sm.set_stack_status("P1.tif", "qc_extracted", measured_at="x",
                        measured_cells=2, border_cells_ref="b.tif")
    assert sm.reconcile_with_disk(cache_dir=ws / "none", manifests=[], workspace=str(ws)) == {}
    edited = lab.copy()
    edited[0, 0, 0] = 0
    store.write_labels(edited, reason="paint",
                       labels_write_id=store.run().labels_write_id)
    assert sm.reconcile_with_disk(cache_dir=ws / "none", manifests=[], workspace=str(ws))
    rec = sm.get_record("P1.tif")
    assert rec["status"] == "reconstructed"
    assert not rec.get("measured_at") and not rec.get("measured_cells")
    assert rec.get("border_cells_ref") == "b.tif"
