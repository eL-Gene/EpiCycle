"""Step 4's cell ids never come back.

A removed cell's id, and an id with a row in the marks file, are never
handed to a new cell: the labels layer paints with the next id above every
id the result ever used, and a Save gives a painted cell that still took
such an id (napari's own "new label" key, a picked id) a new id above them,
in the volume, the table and the mark Undo; the new cell starts unmarked
and the old id's mark stays with the removed cell.  Delete, split, delete,
split again, paint: every new id is above every id used before.  Reset puts
the result's own original back with its own ids (never renumbered).  On the
fakes; the workers run for real.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from napari_epicycle.segmentation import _step4_region as R
from napari_epicycle.segmentation import _step4_text as T

from .test_step4_marks_write_through import _mark, _on_disk, marked  # noqa: F401
from .test_step4_region_io import _dirty, _load, _store, copied  # noqa: F401


class _Layer:
    selected_label = 1


def _save(c):
    assert c._save_tier_assignments(confirm=False)


def _ids(a):
    return {int(i) for i in np.unique(a) if i}


def test_the_paint_id_is_above_every_id_ever_used(qapp, copied):
    ws, c = copied
    store = _store(ws, c)
    assert store.annotations.set("qc_tier", [9], "bad",
                                 uid=store.run().segmentation_uid).ok
    _load(qapp, c)
    assert c._next_label_id == 10           # the marks file's 9 counts
    c._stack_labels_layer = _Layer()
    c._set_selected_label()
    assert c._stack_labels_layer.selected_label == 10


def test_a_painted_removed_id_gets_a_new_id_and_starts_unmarked(qapp, marked):
    ws, c = marked
    _mark(c, [2], "bad")
    c._flush_marks_now()
    c._labels_volume[c._labels_volume == 2] = 0           # remove cell 2
    _dirty(c, "remove")
    _save(c)
    c._labels_volume[2, 0:2, 0:2] = 2           # paint with the removed id
    _dirty(c)
    # a Measure of the edited cells (held for the Save) shows the old mark
    c._qc_features_df = pd.DataFrame({"label": [1, 2],
                                      "qc_tier": ["", "bad"],
                                      "label_status": ["active", "active"]})
    c._mark_history = [([2], [""])]
    c._stack_labels_layer = _Layer()
    _save(c)
    on_disk = _store(ws, c).read_labels()
    assert 2 not in _ids(on_disk) and np.array_equal(on_disk, c._labels_volume)
    new = max(_ids(on_disk))
    assert new >= 3
    df = c._qc_features_df
    assert list(df["label"]) == [1, new]
    assert dict(zip(df["label"], df["qc_tier"]))[new] == ""
    assert c._mark_history == [([new], [""])]
    assert _on_disk(ws, c) == {2: "bad"}        # the removed cell's mark
    assert any(T.say(T.LOG_IDS_RENUMBERED, n=1, stack="P1.tif") in l
               for l in c.ui.log_output.lines)
    assert c._stack_labels_layer.selected_label > new


def test_delete_split_delete_split_paint_every_new_id_climbs(qapp, copied):
    ws, c = copied
    _load(qapp, c)
    used = set(_ids(c._labels_volume))

    def step(change, kind):
        change(c._labels_volume)
        _dirty(c, kind)
        _save(c)
        now = _ids(_store(ws, c).read_labels())
        for new in now - used:
            assert new > max(used), (kind, new, used)
        used.update(now)

    def delete_max(v):
        v[v == max(_ids(v))] = 0

    def split_one(v):
        # napari's "new label" key: the highest id on screen + 1
        nid = max(_ids(v)) + 1
        z = np.argwhere(v == 1)
        half = z[: len(z) // 2]
        v[tuple(half.T)] = nid

    def paint(v):
        v[2, 0:1, 0:1] = max(_ids(v)) + 1

    step(delete_max, "remove")
    step(split_one, "split")
    step(delete_max, "remove")
    step(split_one, "split")
    step(paint, "paint")
    assert len(used) >= 5


def test_a_reset_keeps_its_own_ids(qapp, copied):
    ws, c = copied
    _load(qapp, c)
    c._labels_volume[c._labels_volume == 2] = 0
    _dirty(c, "remove")
    _save(c)
    assert 2 not in _ids(_store(ws, c).read_labels())
    c._reset_to_original()
    assert 2 in _ids(_store(ws, c).read_labels())
    assert 2 in _ids(c._labels_volume)


# ---------------------------------------------------------------- marks on drawn cells

def _with_row(c, lab, tier=""):
    """A Measure of the edited cells (held for the Save) lists *lab*."""
    df = c._qc_features_df
    row = {col: (lab if col == "label" else tier if col == "qc_tier"
                 else "active" if col == "label_status" else 0)
           for col in df.columns}
    c._qc_features_df = pd.concat([df, pd.DataFrame([row])],
                                  ignore_index=True)


def test_a_mark_on_a_drawn_cell_keeps_its_id_and_its_mark(qapp, marked):
    """A cell drawn since the last Save is not in the labels on disk: its
    mark waits for the Save (written with the cell), so the marks file
    never raises the id floor over it and the cell keeps its id."""
    ws, c = marked
    x = int(c._next_label_id)
    c._labels_volume[2, 0:2, 0:2] = x
    _dirty(c)
    _with_row(c, x)
    _mark(c, [x], "good")
    c._flush_marks_now()
    assert _on_disk(ws, c) == {}               # not on disk before its cell
    assert any(T.say(T.LOG_MARKS_WITH_CELLS, n=1, stack="P1.tif") in l
               for l in c.ui.log_output.lines)
    _save(c)
    on_disk = _store(ws, c).read_labels()
    assert x in _ids(on_disk)                     # never renumbered
    c._flush_marks_now()                  # the mark's second after the Save
    assert _on_disk(ws, c) == {x: "good"}
    df = c._qc_features_df
    assert dict(zip(df["label"], df["qc_tier"]))[x] == "good"


def test_a_mark_on_a_reused_id_moves_with_the_new_id(qapp, marked):
    ws, c = marked
    _mark(c, [2], "bad")
    c._flush_marks_now()
    c._labels_volume[c._labels_volume == 2] = 0           # remove cell 2
    _dirty(c, "remove")
    _save(c)
    c._labels_volume[2, 0:2, 0:2] = 2           # paint with the removed id
    _dirty(c)
    # the Measure reads the file's orphan mark of the removed cell 2
    _with_row(c, 2, "bad")
    c._blank_new_cells(c._qc_features_df)
    df = c._qc_features_df
    assert dict(zip(df["label"], df["qc_tier"]))[2] == ""   # never its mark
    _mark(c, [2], "good")
    c._flush_marks_now()
    assert _on_disk(ws, c) == {2: "bad"}         # the removed cell's, kept
    _save(c)
    new = max(_ids(_store(ws, c).read_labels()))
    assert new > 2 and 2 not in _ids(c._labels_volume)
    c._flush_marks_now()
    assert _on_disk(ws, c) == {2: "bad", new: "good"}
    df = c._qc_features_df
    assert dict(zip(df["label"], df["qc_tier"]))[new] == "good"


def test_a_measure_never_shows_a_removed_cells_mark(qapp, marked):
    """The Measure's end blanks the file's mark on an id that is not in
    the labels on disk (a removed cell's id, drawn again)."""
    ws, c = marked
    _mark(c, [2], "bad")
    c._flush_marks_now()
    c._labels_volume[c._labels_volume == 2] = 0
    _dirty(c, "remove")
    _save(c)
    c._labels_volume[2, 0:2, 0:2] = 2
    _dirty(c)
    from .test_step4_region_io import _measure_df
    df = _measure_df(c._labels_volume)
    df.loc[df["label"] == 2, "qc_tier"] = "bad"    # as read from the file
    c._on_extract_finished(df, "P1.tif")
    df = c._qc_features_df
    assert dict(zip(df["label"], df["qc_tier"]))[2] == ""
