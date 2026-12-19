"""Step 4's marks of one result, written into its annotations.csv.

The wrapper over the region store's marks store (``_annotations.py``): a
change is kept at once and written with the others of the same second; Undo
hands the earlier values back; a file another program holds keeps the
change (never dropped) until a retry lands it; the changes go to the file of
the result they were made on (never a copy's, never a new segmentation's);
the earlier version's marks are written first with the first change; marks
of removed cells are kept; a second writer's change is re-read, not lost;
a re-segmentation that starts while a write is under way sets that write's
change aside with the others.  No Qt part runs (the module is Qt-free).
"""
from __future__ import annotations

import json
import shutil
import threading
import time

import numpy as np
import pandas as pd
import pytest

from packages.epicycle_io import regions_annotations as RA
from packages.epicycle_io import regions_files as RF
from packages.epicycle_io.regions import RegionStore

from napari_epicycle.segmentation import _annotations as A


def _cells():
    a = np.zeros((3, 16, 16), dtype=np.uint32)
    a[0:2, 0:6, 0:6] = 1
    a[1:3, 8:14, 8:14] = 2
    a[0:1, 8:12, 0:4] = 3
    return a


def _ws(tmp_path, name="ws"):
    ws = tmp_path / name
    st = RegionStore.open(ws, "s1", "cells", create=True, kind="cells")
    st.segment(_cells(), backend="cellpose_useg3d")
    return ws


def _record():
    return {"stack_id": "s1", "region": {"stack_id": "s1", "target": "cells"}}


def _open(ws):
    m = A.StackMarks.open(str(ws), _record(), stack="s1.tif")
    assert m is not None
    return m


def _disk(ws):
    st = RegionStore.open(ws, "s1", "cells")
    df = st.annotations.read()
    return {int(k): v for k, v in zip(df["label"], df["qc_tier"]) if v}


@pytest.fixture
def held_file(monkeypatch):
    """annotations.csv cannot be replaced while ``on`` (a spreadsheet has it
    open); set it after the result is made."""
    monkeypatch.setattr(RF, "REPLACE_RETRY_DELAY_S", 0.0)
    real = RF._os_replace
    state = {"on": False}

    def held(src, dst):
        if state["on"] and str(dst).endswith("annotations.csv"):
            raise PermissionError("open in Excel")
        return real(src, dst)

    monkeypatch.setattr(RF, "_os_replace", held)
    return state


def test_a_change_is_kept_at_once_and_written_by_the_flush(tmp_path):
    ws = _ws(tmp_path)
    m = _open(ws)
    entry = m.set([1, 2], "good", before={1: "", 2: "bad"})
    assert m.has_unsaved and m.unsaved_count == 2
    assert _disk(ws) == {}                          # waiting for its second
    assert m.current() == {1: "good", 2: "good"}
    assert m.flush().status == RA.WRITTEN
    assert _disk(ws) == {1: "good", 2: "good"} and not m.has_unsaved
    assert entry.before == {1: "", 2: "bad"} and entry.labels == [1, 2]
    m.undo(entry)
    m.flush()
    assert _disk(ws) == {2: "bad"}


def test_changes_of_one_second_are_one_write(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    m = _open(ws)
    writes = []
    real = RF.write_bytes_atomic

    def spy(path, data, **k):
        if str(path).endswith("annotations.csv"):
            writes.append(path)
        return real(path, data, **k)

    monkeypatch.setattr(RF, "write_bytes_atomic", spy)
    m.set([1], "good")
    m.set([2], "bad")
    m.set([1], "")
    m.flush()
    # the first write makes the empty file (with its meta), then one write
    assert len([w for w in writes]) <= 2
    assert _disk(ws) == {2: "bad"}


def test_a_held_file_keeps_the_change_until_a_retry_lands(tmp_path,
                                                          held_file):
    ws = _ws(tmp_path)
    held_file["on"] = True
    m = _open(ws)
    m.set([1], "good")
    res = m.flush()
    assert res.status == RA.HELD and m.held
    assert m.current().get(1) == "good"
    m.set([2], "bad")                               # the next change retries
    assert m.flush().status == RA.HELD and m.unsaved_count == 2
    held_file["on"] = False
    assert m.retry().status == RA.WRITTEN
    assert not m.held and not m.has_unsaved
    assert _disk(ws) == {1: "good", 2: "bad"}


def test_discard_drops_only_on_the_users_word(tmp_path, held_file):
    ws = _ws(tmp_path)
    held_file["on"] = True
    m = _open(ws)
    m.set([1], "good")
    m.flush()
    assert m.held
    assert m.discard() == 1
    held_file["on"] = False
    assert m.flush().status == RA.NOTHING
    assert _disk(ws) == {}


def test_the_change_goes_to_the_file_it_was_made_on(tmp_path):
    """A flush after the user moved to a copy of the workspace writes the
    original's file; the copy (same segmentation id) is never touched."""
    ws = _ws(tmp_path)
    m = _open(ws)
    m.set([1], "good")
    copy = tmp_path / "copy"
    shutil.copytree(ws, copy)
    assert m.belongs_to(str(ws), m.uid)
    assert not m.belongs_to(str(copy), m.uid)
    m.flush()
    assert _disk(ws) == {1: "good"}
    assert _disk(copy) == {}


def test_a_new_segmentation_refuses_the_old_ids_marks(tmp_path):
    ws = _ws(tmp_path)
    m = _open(ws)
    m.set([1], "good")
    st = RegionStore.open(ws, "s1", "cells")
    other = _cells()
    other[other == 1] = 7
    st.segment(other, backend="import")
    assert not m.belongs_to(str(ws), st.run().segmentation_uid)
    res = m.flush()
    assert res.status == RA.REFUSED and res.dropped
    assert _disk(ws) == {}                     # never onto the new cells
    assert not m.has_unsaved


def test_the_earlier_versions_marks_are_written_before_the_first_change(
        tmp_path):
    ws = _ws(tmp_path)
    st = RegionStore.open(ws, "s1", "cells")
    old = ws / "old_features.csv"
    pd.DataFrame({"label": [1, 2, 3],
                  "qc_tier": ["good", "garbage", "review"]}).to_csv(
        old, index=False)
    run = json.loads((st.folder / "run.json").read_text(encoding="utf-8"))
    run["migration"] = {"marks_csv": "old_features.csv",
                        "segmentation_uid": run["segmentation"]["uid"]}
    (st.folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    m = _open(ws)
    assert m.saved() == {1: "good", 2: "garbage", 3: "review"}
    m.set([1], "", before={1: "good"})          # unmark a kept mark
    m.flush()
    # garbage is a bad cell; review is unmarked; the unmark wins
    assert _disk(ws) == {2: "bad"}
    assert _open(ws).saved() == {2: "bad"}


def test_marks_of_removed_cells_are_kept(tmp_path):
    ws = _ws(tmp_path)
    m = _open(ws)
    m.set([3], "bad")
    m.flush()
    st = RegionStore.open(ws, "s1", "cells")
    lab = st.read_labels()
    lab[lab == 3] = 0
    st.write_labels(lab, reason="remove",
                    labels_write_id=st.run().labels_write_id)
    assert _disk(ws) == {3: "bad"}
    assert st.id_floor() >= 3


def test_a_second_writer_is_re_read_not_lost(tmp_path):
    ws = _ws(tmp_path)
    m = _open(ws)
    st = RegionStore.open(ws, "s1", "cells")
    from packages.epicycle_io import regions as R
    other = RA.AnnotationsStore(st.folder, st.target, **R._annotation_callbacks(
        st.workspace, st.stack_folder, st.folder))
    m.set([1], "good")
    assert other.set("qc_tier", [2], "bad",
                     uid=st.run().segmentation_uid).ok
    m.flush()
    assert _disk(ws) == {1: "good", 2: "bad"}


def test_a_set_aside_joins_a_write_under_way(tmp_path, monkeypatch):
    """A re-segmentation starting while a marks write runs waits for it: the
    change is in the set-aside file, the new segmentation starts unmarked."""
    ws = _ws(tmp_path)
    m = _open(ws)
    m.set([1], "good")
    real = RF.write_bytes_atomic
    started = threading.Event()

    def slow(path, data, **k):
        if str(path).endswith("annotations.csv") and b"good" in data:
            started.set()
            time.sleep(0.4)
        return real(path, data, **k)

    monkeypatch.setattr(RF, "write_bytes_atomic", slow)
    t = threading.Thread(target=m.flush)
    t.start()
    assert started.wait(5)
    st = RegionStore.open(ws, "s1", "cells")
    st.segment(_cells(), backend="import")
    t.join(5)
    assert m.last.status == RA.WRITTEN
    aside = list(st.folder.glob("annotations.gen*.csv"))
    assert len(aside) == 1
    kept = pd.read_csv(aside[0], dtype=str, keep_default_na=False)
    assert dict(zip(kept["label"].astype(int), kept["qc_tier"])) == {1: "good"}
    assert _disk(ws) == {}


def test_a_mark_is_good_bad_or_empty():
    assert A.store_value("good") == "good"
    assert A.store_value("BAD") == "bad"
    assert A.store_value("garbage") == "bad"
    assert A.store_value("review") == ""
    assert A.store_value(None) == ""


# ---------------------------------------------------------------- any failure

def test_a_file_that_cannot_be_read_keeps_the_changes(tmp_path):
    """The earlier version's marks file cannot be parsed: the changes are
    kept and the result is refused (Retry cannot fix it), never lost."""
    ws = _ws(tmp_path)
    m = _open(ws)

    def broken():
        raise ValueError("could not parse the earlier marks")

    m._legacy = broken
    m.set([1], "good", before={1: ""})
    res = m.flush()
    assert res.status == RA.REFUSED and res.reason == "error"
    assert m.held and m.held_reason == "refused"
    assert m.has_unsaved and m.unsaved_count == 1
    assert "ValueError" in res.message
    m._legacy = None                          # mended: the next flush lands
    assert m.flush().status == RA.WRITTEN
    assert _disk(ws) == {1: "good"} and not m.has_unsaved


def test_a_write_that_fails_keeps_the_changes(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    m = _open(ws)
    real = m._ann.flush
    state = {"on": True}

    def boom():
        if state["on"]:
            raise OSError("the disk is full")
        return real()

    monkeypatch.setattr(m._ann, "flush", boom)
    m.set([2], "bad", before={2: ""})
    res = m.flush()
    assert res.status == RA.REFUSED and "OSError" in res.message
    assert m.held and m.held_reason == "refused" and m.unsaved_count == 1
    state["on"] = False
    assert m.flush().status == RA.WRITTEN
    assert _disk(ws) == {2: "bad"} and not m.has_unsaved


def test_the_unsaved_changes_are_named_cell_by_cell(tmp_path, held_file):
    ws = _ws(tmp_path)
    held_file["on"] = True
    m = _open(ws)
    m.set([1], "good", before={1: ""})
    m.set([1], "bad", before={1: "good"})
    m.set([3], "", before={3: "good"})
    m.flush()
    assert m.held and m.held_reason == "open"
    assert m.unsaved_text() == "1: unmarked → bad, 3: good → unmarked"
