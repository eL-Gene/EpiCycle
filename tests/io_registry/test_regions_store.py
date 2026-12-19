"""The region store: one segmentation result under ``regions/{stack_id}/{target}/``.

What these tests hold the store to, in plain words:

* every file goes to a temp name in its own folder, then is replaced; ``run.json`` is written
  last and names the stores it describes; a write interrupted at any step leaves the previous
  state readable;
* labels are written to a new ``labels/{write_id}.zarr`` per write (uint32, a strided pyramid),
  the previous store is kept until the next successful write, an orphan is reported and never
  adopted;
* counters (the labels revision, the id high-water mark, the generation) never decrease;
* the features table is made of column groups with their own write ids;
* ``annotations.csv`` is merged per cell, held (never dropped) when another program has it
  open, refused when its ids belong to another segmentation, and never created while a
  set-aside file names the writer's segmentation;
* a reader that meets a newer schema version writes, renames and quarantines nothing.

Napari-free: run with ``-p no:napari -o addopts=""``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from packages.epicycle_io import regions as R
from packages.epicycle_io import regions_annotations as RA
from packages.epicycle_io import regions_files as RF
from packages.epicycle_io import regions_ids as RI
from packages.epicycle_io.regions import (
    AnnotationsStore,
    IncompleteWriteError,
    InvalidHandleError,
    NewerSchemaError,
    PathBudgetError,
    ReadOnlyError,
    RegionsError,
    RegionStore,
    TargetExistsError,
    TargetNotFoundError,
    WriteResult,
    ensure_stack,
    fingerprint,
    make_ref,
    measure_identity,
    read_contract_json,
    read_stack,
    resolve_ref,
    same_spacing,
)

ON_WINDOWS = sys.platform == "win32"


# --------------------------------------------------------------------------- helpers

def _cells(shape=(4, 32, 32)) -> np.ndarray:
    """Three boxes: id 1 touches the faces, ids 2 and 3 sit inside."""
    a = np.zeros(shape, dtype=np.uint32)
    a[0:2, 0:8, 0:8] = 1
    a[1:3, 10:16, 10:16] = 2
    a[1:3, 20:26, 20:26] = 3
    return a


def _seg(tmp_path, *, stack="s1", target="cells", arr=None, spacing=None) -> RegionStore:
    ws = tmp_path / "ws"
    if spacing is not None:
        ensure_stack(ws, stack, spacing={"zyx": list(spacing), "source": "user"})
    st = RegionStore.open(ws, stack, target, create=True, kind="cells")
    st.segment(_cells() if arr is None else arr, backend="cellpose_useg3d")
    return st


def _measure(st: RegionStore) -> str:
    return st.write_columns("identity", measure_identity(st.read_labels()), labels_write_id=_lw(st))


def _lw(st: RegionStore) -> str:
    """The labels write a Measure reads (what a caller passes as ``labels_write_id``)."""
    return st.run().labels_write_id


def _other_process(st: RegionStore) -> AnnotationsStore:
    """A marks store that is not the shared one: another program writing the same file."""
    return AnnotationsStore(st.folder, st.target, **R._annotation_callbacks(st.workspace, st.stack_folder, st.folder))


def _tree(root: Path) -> dict:
    """Every file under root with its SHA-1 (the lock file comes and goes with filelock)."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and not p.name.endswith(".write.lock"):
            out[p.relative_to(root).as_posix()] = hashlib.sha1(p.read_bytes()).hexdigest()
    return out


def _run_json(st: RegionStore) -> dict:
    return json.loads((st.folder / "run.json").read_text(encoding="utf-8"))


def _uid(st: RegionStore) -> str:
    return st.run().segmentation_uid


# --------------------------------------------------------------------------- open / create

def test_create_makes_the_folder_run_json_and_a_workspace_uid_once(tmp_path):
    ws = tmp_path / "ws"
    st = RegionStore.open(ws, "s1", "cells", create=True, kind="cells", display_name="Cells")
    assert st.folder == ws / "regions" / "s1" / "cells"
    run = _run_json(st)
    assert run["schema"] == "epicycle.region_target" and run["schema_version"] == 1
    assert (run["stack_id"], run["target"], run["kind"], run["display_name"]) == ("s1", "cells", "cells", "Cells")
    assert run["segmentation"] is None and run["measure"] is None
    reg = json.loads((ws / "regions" / "regions.json").read_text(encoding="utf-8"))
    uid = reg["workspace_uid"]
    RegionStore.open(ws, "s2", "cells", create=True)
    reg2 = json.loads((ws / "regions" / "regions.json").read_text(encoding="utf-8"))
    assert reg2["workspace_uid"] == uid
    stack = json.loads((ws / "regions" / "s1" / "stack.json").read_text(encoding="utf-8"))
    assert stack["schema"] == "epicycle.region_stack" and stack["stack_id"] == "s1"


def test_open_without_create_refuses_a_missing_target(tmp_path):
    with pytest.raises(TargetNotFoundError):
        RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert not (tmp_path / "ws" / "regions").exists()


def test_create_refuses_an_existing_target_and_a_case_folded_duplicate(tmp_path):
    ws = tmp_path / "ws"
    RegionStore.open(ws, "s1", "cells", create=True)
    with pytest.raises(TargetExistsError):
        RegionStore.open(ws, "s1", "cells", create=True)
    with pytest.raises(InvalidHandleError):
        RegionStore.open(ws, "s1", "Cells", create=True)
    with pytest.raises(InvalidHandleError):
        RegionStore.open(ws, "S1", "nuclei", create=True)


@pytest.mark.parametrize("stack,target", [("_bad", "cells"), ("s1", "trash"), ("con", "cells"),
                                          ("s1", "a/b"), ("x" * 33, "cells")])
def test_create_refuses_a_bad_handle_and_writes_nothing(tmp_path, stack, target):
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(InvalidHandleError):
        RegionStore.open(ws, stack, target, create=True)
    assert list(ws.iterdir()) == []


def test_a_target_folder_without_run_json_is_reused(tmp_path):
    ws = tmp_path / "ws"
    RegionStore.open(ws, "s1", "nuclei", create=True)
    (ws / "regions" / "s1" / "cells").mkdir()          # a crash before run.json
    st = RegionStore.open(ws, "s1", "cells", create=True)
    assert (st.folder / "run.json").is_file()


def test_the_path_budget_is_checked_before_anything_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(RI, "long_paths_enabled", lambda: False)
    monkeypatch.setattr(RI, "WINDOWS_PATH_LIMIT", len(str(tmp_path)) + 20)
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(PathBudgetError):
        RegionStore.open(ws, "s1", "cells", create=True)
    assert list(ws.iterdir()) == []


def test_two_threads_cannot_both_create_the_same_target(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    RegionStore.open(ws, "s1", "other", create=True)        # the stack exists; only the target races
    real = R._write_run_json

    def slow(*args, **kwargs):                              # widen the window between check and write
        time.sleep(0.2)
        return real(*args, **kwargs)

    monkeypatch.setattr(R, "_write_run_json", slow)
    barrier = threading.Barrier(4)
    results = []

    def make():
        barrier.wait()
        try:
            RegionStore.open(ws, "s1", "cells", create=True)
            results.append("made")
        except TargetExistsError:
            results.append("exists")
        except Exception as exc:  # noqa: BLE001 - reported below
            results.append(repr(exc))

    threads = [threading.Thread(target=make) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["exists", "exists", "exists", "made"]


# --------------------------------------------------------------------------- labels: the versioned zarr writer

def test_a_segment_write_names_a_versioned_zarr_and_round_trips(tmp_path):
    st = _seg(tmp_path)
    run = st.run()
    wid = run.labels_write_id
    assert run.raw["labels"]["zarr"] == f"labels/{wid}.zarr"
    assert (st.folder / "labels" / f"{wid}.zarr").is_dir()
    assert np.array_equal(st.read_labels(), _cells())
    assert run.labels_revision == 1 and run.generation == 1
    assert run.raw["labels"]["dtype"] == "uint32" and run.raw["labels"]["n_labels"] == 3
    assert run.raw["labels"]["shape_zyx"] == [4, 32, 32]


def test_the_zarr_carries_ngff_multiscales_and_the_write_id(tmp_path):
    import zarr
    st = _seg(tmp_path, spacing=(2.0, 0.5, 0.5))
    run = st.run()
    g = zarr.open_group(str(st.folder / run.raw["labels"]["zarr"]), mode="r")
    ms = g.attrs["multiscales"][0]
    assert ms["version"] == "0.4"
    assert [a["name"] for a in ms["axes"]] == ["z", "y", "x"]
    assert all(a.get("unit") == "micrometer" for a in ms["axes"])
    assert ms["datasets"][0]["coordinateTransformations"][0]["scale"] == [2.0, 0.5, 0.5]
    ep = g.attrs["epicycle"]
    assert ep == {"labels_revision": 1, "write_id": run.labels_write_id, "segmentation_uid": run.segmentation_uid}
    assert g["0"].dtype == np.uint32


def _pyramid_labels():
    rng = np.random.default_rng(0)
    return rng.integers(0, 50, size=(4, 600, 520), dtype=np.uint32)


def test_each_level_is_the_strided_pick_of_the_one_below(tmp_path):
    import zarr
    arr = _pyramid_labels()
    st = _seg(tmp_path, arr=arr, spacing=(3.0, 1.0, 1.0))    # Z coarser than Y: Z is never halved
    g = zarr.open_group(str(st.folder / st.run().raw["labels"]["zarr"]), mode="r")
    levels = st.run().raw["labels"]["levels"]
    assert [lv["factor_zyx"] for lv in levels] == [[1, 1, 1], [1, 2, 2]]   # next would be 150 x 130 < 256
    lvl0, lvl1 = g["0"][:], g["1"][:]
    assert np.array_equal(lvl1, lvl0[:, ::2, ::2])
    assert set(np.unique(lvl1)) <= set(np.unique(lvl0))
    assert np.array_equal(st.read_labels(), arr)                   # the reader takes level 0


def test_z_is_halved_when_the_spacing_is_unknown(tmp_path):
    arr = _pyramid_labels()
    st = _seg(tmp_path, arr=arr)
    levels = st.run().raw["labels"]["levels"]
    assert levels[1]["factor_zyx"] == [2, 2, 2]
    assert np.array_equal(st.read_labels(level=1), arr[::2, ::2, ::2])


def test_labels_on_disk_are_uint32_with_ids_in_range_and_under_the_high_water(tmp_path):
    ws = tmp_path / "ws"
    st = RegionStore.open(ws, "s1", "cells", create=True)
    for bad in (np.full((2, 4, 4), -1, dtype=np.int32),
                np.full((2, 4, 4), 2 ** 31, dtype=np.int64),
                np.zeros((2, 4, 4), dtype=np.float32),
                np.zeros((4, 4), dtype=np.uint32)):
        with pytest.raises(RegionsError):
            st.segment(bad, backend="import")
    st.segment(np.full((2, 4, 4), 7, dtype=np.int64), backend="import")
    run = st.run()
    assert st.read_labels().dtype == np.uint32
    assert run.label_high_water >= 7


def test_every_target_shape_equals_the_stack_grid(tmp_path):
    st = _seg(tmp_path)
    stack = json.loads((st.folder.parent / "stack.json").read_text(encoding="utf-8"))
    assert stack["grid"]["shape_zyx"] == [4, 32, 32]
    other = RegionStore.open(tmp_path / "ws", "s1", "nuclei", create=True)
    with pytest.raises(RegionsError):
        other.segment(np.zeros((4, 32, 30), dtype=np.uint32), backend="import")


def test_a_labels_write_before_any_segmentation_is_refused(tmp_path):
    st = RegionStore.open(tmp_path / "ws", "s1", "cells", create=True)
    with pytest.raises(ValueError, match="segment"):     # a new segmentation goes through segment()
        st.write_labels(_cells(), reason="segment", labels_write_id=_lw(st))
    with pytest.raises(RegionsError):
        st.write_labels(_cells(), reason="paint", labels_write_id=_lw(st))


def test_a_clean_save_writes_nothing(tmp_path):
    st = _seg(tmp_path)
    before = _tree(st.folder)
    assert st.write_labels(_cells(), reason="paint", labels_write_id=_lw(st)) is None
    assert _tree(st.folder) == before
    assert st.run().labels_revision == 1


def test_each_edit_bumps_the_revision_by_one_and_logs_the_id_diff(tmp_path):
    st = _seg(tmp_path)
    a = _cells()
    a[a == 3] = 0                          # remove 3
    a[0, 30, 30] = 4                       # paint a new id
    a[1, 10, 10] = 0                       # erase one voxel of 2
    wid = st.write_labels(a, reason="paint", parents={4: []}, labels_write_id=_lw(st)).write_id
    run = st.run()
    assert run.labels_revision == 2 and run.labels_write_id == wid
    (line,) = st.edits()
    assert line["kind"] == "paint" and line["labels_revision"] == 2 and line["write_id"] == wid
    assert line["ids_retired"] == [3] and line["ids_added"] == [4] and line["ids_changed"] == [2]
    assert line["parents"] == {"4": []}


def test_the_previous_store_is_kept_until_the_next_write(tmp_path):
    st = _seg(tmp_path)
    w1 = st.run().labels_write_id
    a = _cells()
    a[a == 3] = 0
    w2 = st.write_labels(a, reason="remove", labels_write_id=_lw(st)).write_id
    assert st.run().raw["labels"]["previous_zarr"] == f"labels/{w1}.zarr"
    assert (st.folder / "labels" / f"{w1}.zarr").is_dir()
    a[a == 2] = 0
    w3 = st.write_labels(a, reason="remove", labels_write_id=_lw(st)).write_id
    names = sorted(p.name for p in (st.folder / "labels").iterdir())
    assert names == sorted([f"{w2}.zarr", f"{w3}.zarr"])


def test_an_orphan_store_is_reported_never_adopted_and_removed_by_the_next_write(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    good = st.run().labels_write_id
    a = _cells()
    a[a == 3] = 0

    def boom(*args, **kwargs):
        raise RuntimeError("crash before run.json")

    monkeypatch.setattr(R, "_write_run_json", boom)
    with pytest.raises(RuntimeError):
        st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    monkeypatch.undo()
    st2 = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert st2.run().labels_write_id == good
    assert len(st2.orphans()) == 1 and st2.orphans()[0].startswith("labels/")
    assert np.array_equal(st2.read_labels(), _cells())
    st2.write_labels(a, reason="remove", labels_write_id=_lw(st2))
    assert st2.orphans() == []


def test_a_named_store_that_is_missing_is_an_incomplete_write(tmp_path):
    st = _seg(tmp_path)
    shutil.rmtree(st.folder / st.run().raw["labels"]["zarr"])
    with pytest.raises(IncompleteWriteError):
        st.read_labels()


def test_a_reader_whose_write_id_changed_during_the_read_retries_once(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    a = _cells()
    a[a == 3] = 0
    real = R._read_zarr_level

    def racing(path, level):
        out = real(path, level)                      # the reader got the old labels ...
        monkeypatch.setattr(R, "_read_zarr_level", real)
        other = RegionStore.open(tmp_path / "ws", "s1", "cells")
        other.write_labels(a, reason="remove", labels_write_id=_lw(other))               # ... then a write landed
        return out

    monkeypatch.setattr(R, "_read_zarr_level", racing)
    assert np.array_equal(st.read_labels(), a)       # the write id moved, so the read was done again


def test_the_tiff_copy_equals_level_zero_and_carries_the_write_id(tmp_path):
    import tifffile
    st = _seg(tmp_path)
    run = st.run()
    tif = st.folder / "labels.tif"
    assert run.raw["labels"]["tiff"]["write_id"] == run.labels_write_id
    with tifffile.TiffFile(str(tif)) as tf:
        assert f"write_id={run.labels_write_id}" in tf.pages[0].description
        data = tf.asarray()
    assert data.dtype == np.uint32 and np.array_equal(data, st.read_labels())


def test_the_tiff_copy_is_skipped_over_the_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "TIFF_COPY_LIMIT_BYTES", 16)
    st = _seg(tmp_path)
    assert st.run().raw["labels"]["tiff"] == {"skipped": "over 16 bytes"}
    assert not (st.folder / "labels.tif").exists()


def test_the_outside_write_check_compares_the_stored_write_ids(tmp_path):
    import zarr
    st = _seg(tmp_path)
    _measure(st)
    assert st.check_outside_writes() == {"labels": True, "table": True, "tiff": True, "csv": True, "edges": None}
    g = zarr.open_group(str(st.folder / st.run().raw["labels"]["zarr"]), mode="r+")
    g.attrs["epicycle"] = {"write_id": "someone-else"}
    assert st.check_outside_writes()["labels"] is False


# --------------------------------------------------------------------------- ids, the floor, counters

def test_an_edit_may_not_reuse_a_retired_id_but_a_reset_may(tmp_path):
    st = _seg(tmp_path)
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    b = a.copy()
    b[0, 30, 30] = 3                       # the retired id comes back from a paint
    with pytest.raises(RegionsError, match="3"):
        st.write_labels(b, reason="paint", renumber_reused=False, labels_write_id=_lw(st))
    assert st.run().labels_revision == 2
    st.write_labels(_cells(), reason="reset", labels_write_id=_lw(st))   # Reset brings back the backend's ids
    assert st.run().labels_revision == 3


def test_a_new_id_must_exceed_annotated_orphans(tmp_path):
    st = _seg(tmp_path)
    st.annotations.set("qc_tier", [9], "bad", uid=_uid(st))   # a mark on an id no longer present
    a = _cells()
    a[0, 30, 30] = 9
    with pytest.raises(RegionsError):
        st.write_labels(a, reason="split", renumber_reused=False, labels_write_id=_lw(st))
    a[0, 30, 30] = 10
    assert st.write_labels(a, reason="split", labels_write_id=_lw(st))


def test_the_id_floor_is_live(tmp_path):
    st = _seg(tmp_path)
    assert st.id_floor() == 3
    assert st.id_floor(session_max=12) == 12
    st.annotations.set("qc_tier", [20], "good", uid=_uid(st))
    assert st.id_floor() == 20
    assert st.next_label_id(session_max=25) == 26
    st.annotations.set("note", [4_000_000_000], "typed in Excel", uid=_uid(st))
    assert st.id_floor() == 20                   # ids past the uint32-safe cap are ignored


def test_counters_never_decrease_across_reopen(tmp_path):
    st = _seg(tmp_path)
    a = _cells()
    a[0, 30, 30] = 4
    st.write_labels(a, reason="split", high_water=40, labels_write_id=_lw(st))
    a[a == 4] = 0
    st.write_labels(a, reason="remove", high_water=5, labels_write_id=_lw(st))        # a lower floor is ignored
    st2 = RegionStore.open(tmp_path / "ws", "s1", "cells")
    run = st2.run()
    assert run.labels_revision == 3 and run.label_high_water == 40
    st2.segment(_cells(), backend="cellpose_useg3d")
    run = RegionStore.open(tmp_path / "ws", "s1", "cells").run()
    assert run.labels_revision == 4 and run.label_high_water == 40 and run.generation == 2


# --------------------------------------------------------------------------- generation, uid, the set-aside

def test_a_resegmentation_sets_tags_aside_moves_the_old_result_and_mints_a_uid(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    old_uid = _uid(st)
    st.annotations.set("qc_tier", [1, 2], "good", uid=old_uid)
    old_wid = st.run().labels_write_id
    res = st.segment(_cells(), backend="cellpose_useg3d")
    assert res.generation == 2
    new_uid = _uid(st)
    assert new_uid != old_uid
    assert (st.folder / "annotations.gen1.csv").is_file()
    assert json.loads((st.folder / "annotations.gen1.meta.json").read_text())["segmentation_uid"] == old_uid
    meta = json.loads((st.folder / "annotations.meta.json").read_text())
    assert meta["segmentation_uid"] == new_uid and meta["generation"] == 2
    assert st.annotations.read().empty
    trash = list((st.folder.parent / ".trash").iterdir())
    assert len(trash) == 1 and trash[0].name.startswith("cells-gen1-")
    assert (trash[0] / "labels" / f"{old_wid}.zarr").is_dir() and (trash[0] / "run.json").is_file()
    assert (trash[0] / "cell_features.csv").is_file() and (trash[0] / "labels.tif").is_file()
    assert sorted(p.name for p in (st.folder / "labels").iterdir()) == [f"{res.write_id}.zarr"]
    run = st.run()
    assert run.raw["measure"] is None and run.raw["labels"]["zarr"] == f"labels/{res.write_id}.zarr"
    assert run.labels_revision == 2 and run.raw["labels"]["previous_zarr"] is None
    assert not (st.folder / R.JOURNAL_FILE).exists()
    assert np.array_equal(st.read_labels(), _cells())


def test_a_resegmentation_writes_nothing_while_the_marks_file_is_held(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    before = _tree(st.folder.parent)
    monkeypatch.setattr(RF, "REPLACE_RETRY_DELAY_S", 0.0)
    real = RF._os_replace

    def held(src, dst):
        if Path(src).name == "annotations.csv":
            raise PermissionError("held by another program")
        return real(src, dst)

    monkeypatch.setattr(RF, "_os_replace", held)
    with pytest.raises(R.HeldWriteError, match="Excel"):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    assert _tree(st.folder.parent) == before


def test_the_generation_continues_past_the_trash(tmp_path):
    st = _seg(tmp_path)
    st.segment(_cells(), backend="cellpose_useg3d")
    assert st.run().generation == 2
    st.trash()
    again = RegionStore.open(tmp_path / "ws", "s1", "cells", create=True)
    assert again.segment(_cells(), backend="cellpose_useg3d").generation == 3


def test_set_aside_marks_come_back_when_the_run_never_resegmented(tmp_path):
    st = _seg(tmp_path)
    uid = _uid(st)
    st.annotations.set("qc_tier", [1, 2], "good", uid=uid)
    res = st.annotations.set_aside()
    assert res.status == RA.SET_ASIDE and not (st.folder / "annotations.csv").exists()
    # the batch failed or was cancelled: the uid did not move
    restored = st.annotations.restore_set_aside()
    assert len(restored) == 1
    df = st.annotations.read()
    assert dict(zip(df["label"], df["qc_tier"])) == {1: "good", 2: "good"}


def test_set_aside_marks_stay_aside_once_the_uid_moved(tmp_path):
    st = _seg(tmp_path)
    st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    st.segment(_cells(), backend="cellpose_useg3d")
    # with no current file in the way, only the uid rule keeps the old marks aside
    (st.folder / "annotations.csv").unlink()
    (st.folder / "annotations.meta.json").unlink()
    assert st.annotations.restore_set_aside() == []
    assert (st.folder / "annotations.gen1.csv").is_file()
    assert not (st.folder / "annotations.csv").exists()


def test_no_marks_file_is_created_while_a_set_aside_file_names_the_writers_uid(tmp_path):
    st = _seg(tmp_path)
    uid = _uid(st)
    st.annotations.set("qc_tier", [1], "good", uid=uid)
    st.annotations.set_aside()
    other = RegionStore.open(tmp_path / "ws", "s1", "cells")      # a notebook during the run
    res = other.annotations.set("qc_tier", [2], "bad", uid=uid)
    assert res.status == RA.REFUSED and res.reason == "set_aside"
    assert not (st.folder / "annotations.csv").exists()
    assert other.annotations.has_pending


def test_the_marks_file_is_made_by_the_first_mark_when_run_json_names_the_uid(tmp_path):
    st = _seg(tmp_path)
    (st.folder / "annotations.csv").unlink()
    (st.folder / "annotations.meta.json").unlink()
    res = st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    assert res.status == RA.WRITTEN
    assert json.loads((st.folder / "annotations.meta.json").read_text())["segmentation_uid"] == _uid(st)


def test_a_writer_with_a_stale_uid_cannot_create_the_marks_file(tmp_path):
    st = _seg(tmp_path)
    (st.folder / "annotations.csv").unlink()
    (st.folder / "annotations.meta.json").unlink()
    res = st.annotations.set("qc_tier", [1], "good", uid=uuid.uuid4().hex)
    assert res.status == RA.REFUSED and res.reason == "uid_mismatch"
    assert not (st.folder / "annotations.csv").exists()


def test_a_crash_between_the_two_renames_completes_the_set_aside(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    real = RF._os_replace
    calls = {"n": 0}

    def second_fails(src, dst):
        calls["n"] += 1
        if str(src).endswith("annotations.meta.json"):
            raise OSError("power cut")
        return real(src, dst)

    monkeypatch.setattr(RF, "_os_replace", second_fails)
    with pytest.raises(OSError):
        st.annotations.set_aside()
    monkeypatch.undo()
    assert (st.folder / "annotations.gen1.csv").is_file()
    assert (st.folder / "annotations.meta.json").is_file()        # the half-done pair
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert fresh.annotations.read().empty                          # read as set aside
    assert (st.folder / "annotations.gen1.meta.json").is_file()
    assert not (st.folder / "annotations.meta.json").exists()
    assert len(fresh.annotations.restore_set_aside()) == 1


def test_a_failed_segmentation_before_run_json_puts_everything_back(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    _measure(st)
    old_uid = _uid(st)
    st.annotations.set("qc_tier", [1], "good", uid=old_uid)
    table = st.read_table()
    tif = (st.folder / "labels.tif").read_bytes()
    mirror = (st.folder / "cell_features.csv").read_bytes()

    def boom(*a, **k):
        raise RuntimeError("killed before run.json")

    monkeypatch.setattr(R, "_write_run_json", boom)
    other = _cells()
    other[other == 3] = 0
    with pytest.raises(RuntimeError):
        st.segment(other, backend="cellpose_useg3d")
    monkeypatch.undo()
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert _uid(fresh) == old_uid                                    # run.json never moved
    assert np.array_equal(fresh.read_labels(), _cells())
    pd.testing.assert_frame_equal(fresh.read_table(), table)
    assert (st.folder / "labels.tif").read_bytes() == tif
    assert (st.folder / "cell_features.csv").read_bytes() == mirror
    df = fresh.annotations.read()
    assert dict(zip(df["label"], df["qc_tier"])) == {1: "good"}
    assert fresh.orphans() == [] and not (st.folder / R.JOURNAL_FILE).exists()
    assert not (st.folder.parent / ".trash").exists() or not any((st.folder.parent / ".trash").iterdir())


# --------------------------------------------------------------------------- annotations

def test_annotations_meta_is_written_before_the_csv_and_names_the_uid(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    (st.folder / "annotations.csv").unlink()
    (st.folder / "annotations.meta.json").unlink()
    order = []
    real = RF.write_bytes_atomic

    def spy(path, data, **kw):
        order.append(Path(path).name)
        return real(path, data, **kw)

    monkeypatch.setattr(RF, "write_bytes_atomic", spy)
    st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    assert order.index("annotations.meta.json") < order.index("annotations.csv")


def test_annotations_are_unique_per_label_keep_the_folder_target_and_known_tiers(tmp_path):
    st = _seg(tmp_path)
    uid = _uid(st)
    st.annotations.set("qc_tier", [1, 2], "good", uid=uid)
    st.annotations.set("qc_tier", [2], "bad", uid=uid)
    st.annotations.set("layer", [2, 3], "basal", uid=uid)
    df = pd.read_csv(st.folder / "annotations.csv", dtype={"target": str}, keep_default_na=False)
    assert list(df.columns[:3]) == ["target", "label", "qc_tier"]
    assert not df.duplicated(["target", "label"]).any()
    assert set(df["target"]) == {"cells"}
    assert set(df["qc_tier"]) <= {"good", "bad", ""}
    assert dict(zip(df["label"], df["qc_tier"])) == {1: "good", 2: "bad", 3: ""}
    with pytest.raises(ValueError):
        st.annotations.set("qc_tier", [1], "garbage", uid=uid)
    for col in ("label", "target"):
        with pytest.raises(ValueError):
            st.annotations.set(col, [1], "x", uid=uid)


def test_a_tag_column_may_not_share_a_feature_or_provenance_name(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    with pytest.raises(ValueError):
        st.annotations.set("volume_vox", [1], "x", uid=_uid(st))


def test_analyze_never_writes_marks(tmp_path):
    st = _seg(tmp_path)
    with pytest.raises(ValueError):
        st.annotations.set("qc_tier", [1], "good", uid=_uid(st), writer="analyze")
    assert st.annotations.set("group", [1], "a", uid=_uid(st), writer="analyze").status == RA.WRITTEN


def test_a_writer_holding_another_uid_is_refused_and_the_change_dropped(tmp_path):
    st = _seg(tmp_path)
    before = (st.folder / "annotations.csv").read_bytes()
    res = st.annotations.set("qc_tier", [1], "good", uid="0" * 32)
    assert res.status == RA.REFUSED and res.reason == "uid_mismatch"
    assert res.dropped == [{"column": "qc_tier", "labels": [1], "value": "good", "uid": "0" * 32, "writer": "step4"}]
    assert (st.folder / "annotations.csv").read_bytes() == before
    assert not st.annotations.has_pending          # it can never land: it does not block the next change
    assert st.annotations.set("qc_tier", [2], "bad", uid=_uid(st)).status == RA.WRITTEN


def test_two_writers_merge_per_cell_last_writer_winning(tmp_path):
    st = _seg(tmp_path)
    uid = _uid(st)
    a = _other_process(st)
    b = _other_process(st)
    a.read()
    b.read()
    a.set("qc_tier", [1], "good", uid=uid)
    b.set("layer", [1], "basal", uid=uid)          # b read before a wrote: merges, does not overwrite
    b.set("qc_tier", [2], "bad", uid=uid)
    a.set("qc_tier", [2], "good", uid=uid)          # last writer wins on the same cell
    df = st.annotations.read().set_index("label")
    assert df.loc[1, "qc_tier"] == "good" and df.loc[1, "layer"] == "basal"
    assert df.loc[2, "qc_tier"] == "good"


def test_a_change_landing_between_the_read_and_the_replace_is_merged(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    uid = _uid(st)
    other = _other_process(st)
    real = RA._serialise
    calls = {"n": 0}

    def racing(df):
        calls["n"] += 1
        if calls["n"] == 1:
            monkeypatch.setattr(RA, "_serialise", real)
            other.set("layer", [3], "apical", uid=uid)
        return real(df)

    monkeypatch.setattr(RA, "_serialise", racing)
    st.annotations.set("qc_tier", [1], "good", uid=uid)
    df = st.annotations.read().set_index("label")
    assert df.loc[1, "qc_tier"] == "good" and df.loc[3, "layer"] == "apical"


def test_undo_writes_back_only_cells_that_still_hold_the_undone_value(tmp_path):
    st = _seg(tmp_path)
    uid = _uid(st)
    res = st.annotations.set("qc_tier", [1, 2], "good", uid=uid)
    st.annotations.set("qc_tier", [2], "bad", uid=uid)          # someone changed cell 2 since
    undo = st.annotations.undo(res, uid=uid)
    assert undo.status == RA.WRITTEN
    assert [(c.label, c.column) for c in undo.skipped] == [(2, "qc_tier")]
    df = st.annotations.read().set_index("label")
    assert df.loc[1, "qc_tier"] == "" and df.loc[2, "qc_tier"] == "bad"


def test_a_held_write_is_kept_and_reported_without_raising(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    uid = _uid(st)
    monkeypatch.setattr(RF, "REPLACE_RETRY_DELAY_S", 0.0)
    real = RF._os_replace

    def held(src, dst):
        if str(dst).endswith("annotations.csv"):
            raise PermissionError("open in Excel")
        return real(src, dst)

    monkeypatch.setattr(RF, "_os_replace", held)
    res = st.annotations.set("qc_tier", [1], "good", uid=uid)
    assert res.status == RA.HELD and "Excel" in res.message
    assert st.annotations.held and st.annotations.has_pending
    assert not [p for p in st.folder.iterdir() if p.name.endswith(".tmp")]
    res2 = st.annotations.set("qc_tier", [2], "bad", uid=uid)      # the next change retries both
    assert res2.status == RA.HELD
    monkeypatch.setattr(RF, "_os_replace", real)
    res3 = st.annotations.retry()
    assert res3.status == RA.WRITTEN and not st.annotations.has_pending
    df = st.annotations.read().set_index("label")
    assert df.loc[1, "qc_tier"] == "good" and df.loc[2, "qc_tier"] == "bad"


@pytest.mark.skipif(not ON_WINDOWS, reason="an open handle blocks a replace on Windows only")
def test_a_csv_held_open_by_another_program_waits_then_succeeds(tmp_path):
    st = _seg(tmp_path)
    uid = _uid(st)
    st.annotations.replace_tries = 40
    st.annotations.replace_delay = 0.05
    path = st.folder / "annotations.csv"
    opened = threading.Event()

    def hold():
        with open(path, "rb"):
            opened.set()
            time.sleep(0.4)

    t = threading.Thread(target=hold)
    t.start()
    opened.wait()
    res = st.annotations.set("qc_tier", [1], "good", uid=uid)
    t.join()
    assert res.status == RA.WRITTEN
    assert st.annotations.read().set_index("label").loc[1, "qc_tier"] == "good"


@pytest.mark.skipif(not ON_WINDOWS, reason="an open handle blocks a replace on Windows only")
def test_a_csv_held_open_past_the_timeout_returns_held_then_retries(tmp_path):
    import msvcrt
    st = _seg(tmp_path)
    uid = _uid(st)
    st.annotations.replace_tries = 3
    st.annotations.replace_delay = 0.01
    path = st.folder / "annotations.csv"
    fh = open(path, "r+b")
    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    try:
        res = st.annotations.set("qc_tier", [1], "good", uid=uid)
        assert res.status == RA.HELD
    finally:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        fh.close()
    assert st.annotations.retry().status == RA.WRITTEN


def test_a_queued_write_flushes_to_the_file_it_was_queued_for(tmp_path):
    st = _seg(tmp_path)
    uid = _uid(st)
    st.annotations.queue("qc_tier", [1, 2], "good", uid=uid)
    assert st.annotations.has_pending and not st.annotations.held
    ws_b = tmp_path / "ws_copy"
    shutil.copytree(tmp_path / "ws", ws_b)                      # the user moves to a copy within the second
    b_before = (ws_b / "regions" / "s1" / "cells" / "annotations.csv").read_bytes()
    assert st.annotations.flush().status == RA.WRITTEN
    assert (ws_b / "regions" / "s1" / "cells" / "annotations.csv").read_bytes() == b_before
    assert st.annotations.read().set_index("label").loc[2, "qc_tier"] == "good"


def test_a_queued_write_is_dropped_once_the_segmentation_moved(tmp_path):
    st = _seg(tmp_path)
    uid = _uid(st)
    notebook = _other_process(st)
    notebook.queue("qc_tier", [1], "good", uid=uid)
    st.annotations.set("qc_tier", [3], "bad", uid=uid)
    notebook.flush()
    # another program re-segments while this change is queued: it is dropped, never written onto new ids
    notebook.queue("qc_tier", [2], "bad", uid=uid)
    st.segment(_cells(), backend="cellpose_useg3d")
    res = notebook.flush()
    assert res.status == RA.REFUSED and res.reason == "uid_mismatch"
    assert [d["labels"] for d in res.dropped] == [[2]]
    assert notebook.read().empty and not notebook.has_pending   # the new generation's file is untouched


def test_a_file_without_meta_is_read_but_written_only_after_it_is_adopted(tmp_path):
    st = _seg(tmp_path)
    (st.folder / "annotations.meta.json").unlink()
    (st.folder / "annotations.csv").write_text("target,label,qc_tier\ncells,2,bad\n", encoding="utf-8")
    assert st.annotations.read().set_index("label").loc[2, "qc_tier"] == "bad"
    res = st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    assert res.status == RA.REFUSED and res.reason == "foreign"
    st.annotations.discard_pending()
    assert st.annotations.adopt_foreign(uid=_uid(st)).status == RA.WRITTEN
    assert st.annotations.set("qc_tier", [1], "good", uid=_uid(st)).status == RA.WRITTEN


def test_rows_of_removed_ids_are_kept(tmp_path):
    st = _seg(tmp_path)
    st.annotations.set("qc_tier", [3], "bad", uid=_uid(st))
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    assert 3 in set(st.annotations.read()["label"])


def test_an_interrupted_marks_write_leaves_the_previous_file(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    uid = _uid(st)
    st.annotations.set("qc_tier", [1], "good", uid=uid)
    before = (st.folder / "annotations.csv").read_bytes()

    def boom(*a, **k):
        raise RuntimeError("crash mid-write")

    monkeypatch.setattr(RF, "_os_replace", boom)
    with pytest.raises(RuntimeError):
        st.annotations.set("qc_tier", [2], "bad", uid=uid)
    monkeypatch.undo()
    assert (st.folder / "annotations.csv").read_bytes() == before
    assert not [p for p in st.folder.iterdir() if p.name.endswith(".tmp")]


# --------------------------------------------------------------------------- the features table

_IDENTITY = ["label", "centroid_z_vox", "centroid_y_vox", "centroid_x_vox", "centroid_z_um", "centroid_y_um",
             "centroid_x_um", "volume_vox", "volume_um3", "bbox_z0", "bbox_y0", "bbox_x0", "bbox_z1", "bbox_y1",
             "bbox_x1", "is_border_cell"]


def test_the_identity_group_has_the_required_columns_and_dtypes(tmp_path):
    st = _seg(tmp_path, spacing=(2.0, 0.5, 0.5))
    st.write_columns("identity", measure_identity(st.read_labels(), spacing_zyx=(2.0, 0.5, 0.5)),
                     labels_write_id=_lw(st))
    df = st.read_table()
    assert list(df.columns) == _IDENTITY
    assert df["label"].dtype == np.int64 and df["volume_vox"].dtype == np.int64
    assert str(df["is_border_cell"].dtype) == "Int8"
    assert df["centroid_z_um"].dtype == np.float64
    row = df.set_index("label").loc[2]
    assert row["volume_vox"] == 2 * 6 * 6
    assert row["volume_um3"] == pytest.approx(72 * 2.0 * 0.5 * 0.5)
    assert (row["bbox_z0"], row["bbox_z1"], row["bbox_y0"], row["bbox_y1"]) == (1, 3, 10, 16)
    assert row["centroid_y_vox"] == pytest.approx(12.5) and row["centroid_y_um"] == pytest.approx(6.25)
    border = df.set_index("label")["is_border_cell"]
    assert border.loc[1] == 1 and border.loc[2] == 0


def test_without_a_spacing_the_physical_columns_are_nan(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    df = st.read_table()
    assert df["volume_um3"].isna().all() and df["centroid_x_um"].isna().all()


def test_labels_in_the_table_are_unique_positive_and_present_at_level_zero(tmp_path):
    st = _seg(tmp_path)
    base = measure_identity(st.read_labels())
    for bad in (pd.concat([base, base.iloc[:1]]), base.assign(label=base["label"].replace(3, 0)),
                base.assign(label=base["label"].replace(3, 99))):
        with pytest.raises(RegionsError):
            st.write_columns("identity", bad, labels_write_id=_lw(st))


@pytest.mark.parametrize("col", ["qc_tier", "label_status", "meta_model"])
def test_forbidden_columns_never_enter_the_table(tmp_path, col):
    st = _seg(tmp_path)
    _measure(st)
    df = pd.DataFrame({"label": [1, 2, 3], col: [1.0, 2.0, 3.0]})
    with pytest.raises(RegionsError):
        st.write_columns("catalogue:epicycle", df, units={col: "1"}, labels_write_id=_lw(st))


def test_an_annotation_column_never_enters_the_table(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    st.annotations.set("layer", [1], "basal", uid=_uid(st))
    with pytest.raises(RegionsError):
        st.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "layer": [1.0, 2, 3]}),
                         units={"layer": "1"}, labels_write_id=_lw(st))


def test_an_additive_group_keeps_every_other_groups_write_id(tmp_path):
    st = _seg(tmp_path)
    w_id = _measure(st)
    df = pd.DataFrame({"label": [1, 2, 3], "sphericity": [0.5, 0.6, 0.7]})
    w_cat = st.write_columns("catalogue:epicycle", df, units={"sphericity": "1"}, params={"a": 1},
                             labels_write_id=_lw(st))
    groups = st.run().raw["measure"]["groups"]
    assert groups["identity"]["write_id"] == w_id and groups["catalogue:epicycle"]["write_id"] == w_cat
    assert st.run().raw["measure"]["table"]["parquet"]["write_id"] == w_cat
    table = st.read_table()
    assert list(table.columns) == _IDENTITY + ["sphericity"]
    # re-measuring one group changes only that group's write id
    w_cat2 = st.write_columns("catalogue:epicycle", df.assign(sphericity=[0.1, 0.2, 0.3]), units={"sphericity": "1"},
                              labels_write_id=_lw(st))
    groups = st.run().raw["measure"]["groups"]
    assert groups["identity"]["write_id"] == w_id and groups["catalogue:epicycle"]["write_id"] == w_cat2


def test_every_column_belongs_to_one_group_and_has_a_unit(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    with pytest.raises(RegionsError):           # a column with no unit
        st.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "x": [1.0, 2, 3]}),
                         labels_write_id=_lw(st))
    with pytest.raises(RegionsError):           # a column another group owns
        st.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "volume_vox": [1, 2, 3]}),
                         units={"volume_vox": "voxel3"}, labels_write_id=_lw(st))
    with pytest.raises(RegionsError):           # an unknown group name
        st.write_columns("whatever", pd.DataFrame({"label": [1, 2, 3], "y": [1.0, 2, 3]}), units={"y": "1"},
                         labels_write_id=_lw(st))
    st.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "x": [1.0, 2, 3]}), units={"x": "um"},
                     labels_write_id=_lw(st))
    m = st.run().raw["measure"]
    owned = [c for g in m["groups"].values() for c in g["columns"]]
    assert len(owned) == len(set(owned))
    assert set(owned) == set(st.read_table().columns) - {"label"}
    assert all(c in m["units"] for c in owned)


def test_all_groups_share_one_labels_revision_and_new_labels_drop_the_rest(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    st.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "x": [1.0, 2, 3]}), units={"x": "1"},
                     labels_write_id=_lw(st))
    a = _cells()
    a[0, 30, 30] = 4
    st.write_labels(a, reason="split", labels_write_id=_lw(st))
    assert set(st.run().stale_groups()) == {"identity", "catalogue:epicycle"}
    _measure(st)
    m = st.run().raw["measure"]
    assert m["labels_revision"] == 2 and list(m["groups"]) == ["identity"]
    assert m["dropped"] == ["catalogue:epicycle"]
    assert st.run().stale_groups() == []


def test_a_group_measured_at_another_spacing_is_stale(tmp_path):
    st = _seg(tmp_path, spacing=(2.0, 0.5, 0.5))
    st.write_columns("identity", measure_identity(st.read_labels(), spacing_zyx=(2.0, 0.5, 0.5)),
                     spacing={"zyx": [2.0, 0.5, 0.5], "source": "user"}, labels_write_id=_lw(st))
    run = st.run()
    assert run.stale_groups(stack_spacing={"zyx": [2.0, 0.5, 0.5]}) == []
    assert run.stale_groups(stack_spacing={"zyx": [2.0004, 0.5, 0.5]}) == []
    assert run.stale_groups(stack_spacing={"zyx": [1.0, 0.5, 0.5]}) == ["identity"]


def test_the_parquet_carries_its_write_id_and_the_previous_one_is_kept_once(tmp_path):
    import pyarrow.parquet as pq
    st = _seg(tmp_path)
    w1 = _measure(st)
    f1 = st.folder / f"cell_features.{w1}.parquet"
    assert pq.read_schema(str(f1)).metadata[b"epicycle_write_id"].decode() == w1
    w2 = st.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "x": [1.0, 2, 3]}), units={"x": "1"},
                          labels_write_id=_lw(st))
    assert f1.is_file()
    w3 = st.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "x": [3.0, 2, 1]}), units={"x": "1"},
                          labels_write_id=_lw(st))
    names = sorted(p.name for p in st.folder.glob("cell_features.*.parquet"))
    assert names == sorted([f"cell_features.{w2}.parquet", f"cell_features.{w3}.parquet"])


def test_the_csv_mirror_holds_the_same_rows_and_a_wrong_size_is_rewritten(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    csv = st.folder / "cell_features.csv"
    mirror = pd.read_csv(csv)
    pd.testing.assert_frame_equal(mirror, st.read_table(), check_dtype=False)
    assert st.check_csv_mirror() is False
    csv.write_text("label\n1\n", encoding="utf-8")
    assert st.check_csv_mirror() is True
    assert len(pd.read_csv(csv)) == 3


def test_a_held_csv_mirror_is_a_warning_not_a_failed_measure(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    monkeypatch.setattr(RF, "REPLACE_RETRY_DELAY_S", 0.0)
    real = RF._os_replace

    def held(src, dst):
        if str(dst).endswith("cell_features.csv"):
            raise PermissionError("open in Excel")
        return real(src, dst)

    monkeypatch.setattr(RF, "_os_replace", held)
    wid = _measure(st)
    assert st.run().raw["measure"]["table"]["parquet"]["write_id"] == wid
    assert len(st.read_table()) == 3


def test_the_reference_table_is_always_parquet(tmp_path):
    st = _seg(tmp_path)
    wid = _measure(st)
    t = st.run().raw["measure"]["table"]
    assert t["parquet"]["file"] == f"cell_features.{wid}.parquet" and t["csv"]["file"] == "cell_features.csv"
    assert not hasattr(R, "_HAVE_PARQUET")
    assert list(st.read_table().columns) == _IDENTITY
    assert st.read_table()["label"].dtype == np.int64


@pytest.mark.parametrize("step", ["_write_table_file", "_write_run_json"])
def test_an_interrupted_table_write_leaves_the_previous_table(tmp_path, monkeypatch, step):
    st = _seg(tmp_path)
    w1 = _measure(st)
    before = st.read_table()

    def boom(*a, **k):
        raise RuntimeError("crash")

    monkeypatch.setattr(R, step, boom)
    with pytest.raises(RuntimeError):
        st.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "x": [1.0, 2, 3]}), units={"x": "1"},
                         labels_write_id=_lw(st))
    monkeypatch.undo()
    st2 = RegionStore.open(tmp_path / "ws", "s1", "cells")
    pd.testing.assert_frame_equal(st2.read_table(), before)
    assert list(st2.run().raw["measure"]["groups"]) == ["identity"]
    assert st2.run().raw["measure"]["groups"]["identity"]["write_id"] == w1


# --------------------------------------------------------------------------- a removal-only edit; edges

def _edges():
    return pd.DataFrame({"label_a": [2, 1, 3, 2], "label_b": [1, 3, 2, 1], "contact_voxels": [5, 2, 7, 5]})


def test_edges_are_ordered_once_each_inside_the_table_with_the_radius_recorded(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    st.write_columns("contact_graph", pd.DataFrame({"label": [1, 2, 3], "n_neighbors": [1, 2, 1]}),
                     units={"n_neighbors": "count"}, params={"adjacency_max_radius": 2}, labels_write_id=_lw(st))
    e = _edges()
    e.loc[len(e)] = [3, 99, 1]
    assert st.write_edges(e, adjacency_max_radius=2, labels_write_id=_lw(st)) == 3
    df = st.read_edges()
    assert (df["label_a"] < df["label_b"]).all()
    assert not df.duplicated(["label_a", "label_b"]).any()
    assert set(df["label_a"]) | set(df["label_b"]) <= set(st.read_table()["label"])
    run = st.run().raw
    assert run["edges"]["adjacency_max_radius"] == 2 and run["edges"]["weight"] == "contact_voxels"
    assert run["measure"]["groups"]["contact_graph"]["params"]["adjacency_max_radius"] == 2
    with pytest.raises(RegionsError):
        st.write_edges(e, adjacency_max_radius=3,
                       labels_write_id=_lw(st))          # two radii are never pooled in one table


def test_a_removal_only_edit_keeps_the_measure_current(tmp_path):
    st = _seg(tmp_path)
    w_id = _measure(st)
    st.write_edges(_edges(), adjacency_max_radius=1, labels_write_id=_lw(st))
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    run = st.run()
    m = run.raw["measure"]
    assert m["labels_revision"] == run.labels_revision == 2
    assert m["rows_dropped_by_edit"] == [{"labels_revision": 2, "ids": [3]}]
    assert m["groups"]["identity"]["write_id"] == w_id
    assert set(st.read_table()["label"]) == {1, 2}
    assert set(st.read_edges()["label_b"]) | set(st.read_edges()["label_a"]) <= {1, 2}
    assert run.raw["edges"]["labels_revision"] == 2
    assert run.stale_groups() == []


def test_a_failed_edges_copy_after_run_json_leaves_edges_that_read_correctly(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    _measure(st)
    st.write_edges(_edges(), adjacency_max_radius=1, labels_write_id=_lw(st))
    a = _cells()
    a[a == 3] = 0

    def boom(*args, **kwargs):
        raise RuntimeError("crash after run.json")

    monkeypatch.setattr(R, "_write_copy", boom)
    res = st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    monkeypatch.undo()
    assert len(res.warnings) == 2                    # the CSV mirror and edges.csv: reported, not raised
    st2 = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert st2.run().labels_revision == 2
    edges = st2.read_edges()
    assert len(edges) == 1 and set(edges["label_a"]) | set(edges["label_b"]) == {1, 2}


def test_the_native3d_backend_is_accepted_and_an_unknown_one_refused(tmp_path):
    st = RegionStore.open(tmp_path / "ws", "s1", "cells_native3d", create=True)
    assert st.segment(_cells(), backend="native3d").generation == 1
    assert st.segment(_cells(), backend="derive").generation == 2
    with pytest.raises(ValueError):
        st.segment(_cells(), backend="magic")


def test_any_other_edit_stales_the_measure(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    a = _cells()
    a[1, 10, 10] = 0                     # a partial erase changes a surviving cell
    st.write_labels(a, reason="paint", labels_write_id=_lw(st))
    assert st.run().stale_groups() == ["identity"]
    assert set(st.read_table()["label"]) == {1, 2, 3}


@pytest.mark.parametrize("step", ["_write_pyramid", "_write_table_file", "_write_edges_file", "_append_jsonl",
                                  "_write_run_json"])
def test_a_labels_write_interrupted_at_any_step_leaves_the_previous_state(tmp_path, monkeypatch, step):
    st = _seg(tmp_path)
    _measure(st)
    st.write_edges(_edges(), adjacency_max_radius=1, labels_write_id=_lw(st))
    run_before = _run_json(st)
    table_before = st.read_table()
    copies = {n: (st.folder / n).read_bytes() for n in ("labels.tif", "cell_features.csv", "edges.csv")}
    a = _cells()
    a[a == 3] = 0                          # removal-only: every writer of the save runs

    def boom(*args, **kwargs):
        raise RuntimeError(f"crash in {step}")

    monkeypatch.setattr(R, step, boom)
    with pytest.raises(RuntimeError):
        st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    monkeypatch.undo()
    st2 = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert _run_json(st2) == run_before
    assert np.array_equal(st2.read_labels(), _cells())
    pd.testing.assert_frame_equal(st2.read_table(), table_before)
    assert len(st2.read_edges()) == 3
    assert [e["labels_revision"] for e in st2.edits()] == []      # an uncommitted line is not read
    assert {n: (st.folder / n).read_bytes() for n in copies} == copies
    assert st2.check_outside_writes() == {"labels": True, "table": True, "tiff": True, "csv": True, "edges": True}
    assert not list(st2.folder.glob(".labels.tif.*.tmp"))        # the copy written ahead is removed


def test_the_edit_log_keeps_the_last_line_of_each_committed_revision(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    a = _cells()
    a[a == 3] = 0

    def boom(*args, **kwargs):
        raise RuntimeError("crash after the log line")

    monkeypatch.setattr(R, "_write_run_json", boom)
    with pytest.raises(RuntimeError):
        st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    monkeypatch.undo()
    wid = st.write_labels(a, reason="remove", labels_write_id=_lw(st)).write_id
    lines = (st.folder / "edits.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    (only,) = st.edits()
    assert only["write_id"] == wid


def test_append_edit_records_a_migration_line(tmp_path):
    st = _seg(tmp_path)
    rec = st.append_edit({"kind": "migration", "writer": "migration", "ids_retired": [5, 6]})
    assert rec["labels_revision"] == 1 and "at" in rec
    assert st.edits()[-1]["ids_retired"] == [5, 6]
    with pytest.raises(ValueError):
        st.append_edit({"kind": "nonsense"})


# --------------------------------------------------------------------------- one process, two writers

def test_two_writers_in_one_process_lose_no_update(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    _measure(st)
    real = R._write_table_file

    def slow(*args, **kwargs):
        time.sleep(0.15)
        return real(*args, **kwargs)

    monkeypatch.setattr(R, "_write_table_file", slow)
    barrier = threading.Barrier(2)
    errors = []

    def add(group, col):
        try:
            s = RegionStore.open(tmp_path / "ws", "s1", "cells")
            barrier.wait()
            s.write_columns(group, pd.DataFrame({"label": [1, 2, 3], col: [1.0, 2, 3]}), units={col: "1"},
                            labels_write_id=_lw(s))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=add, args=("catalogue:epicycle", "x")),
               threading.Thread(target=add, args=("profile:shell", "y"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    groups = st.run().raw["measure"]["groups"]
    assert {"identity", "catalogue:epicycle", "profile:shell"} <= set(groups)
    assert {"x", "y"} <= set(st.read_table().columns)


# --------------------------------------------------------------------------- the trash

def test_delete_segmentation_moves_the_target_and_the_pairings_naming_it(tmp_path):
    st = _seg(tmp_path)
    keep = RegionStore.open(tmp_path / "ws", "s1", "nuclei", create=True)
    pdir = st.folder.parent / "pairings" / "cells__nuclei"
    pdir.mkdir(parents=True)
    (pdir / "pairing.json").write_text(json.dumps({"schema": "epicycle.region_pairing", "schema_version": 1,
                                                   "pairing_id": "cells__nuclei", "primary": "cells",
                                                   "secondary": "nuclei"}), encoding="utf-8")
    dest = st.trash()
    assert not st.folder.exists() and dest.is_dir() and dest.name.startswith("cells-gen1-")
    assert not pdir.exists()
    assert any(p.name.startswith("pairing-cells__nuclei-") for p in (st.folder.parent / ".trash").iterdir())
    assert (keep.folder / "run.json").is_file()
    with pytest.raises(RegionsError):
        st.write_labels(_cells(), reason="paint", labels_write_id=_lw(st))


# --------------------------------------------------------------------------- the forward-version guard

_SCHEMA_FILES = ["run.json", "stack.json", "regions.json", "geometry.json", "pairing.json", "tables.json",
                 "tag_columns.json", "annotations.meta.json"]


@pytest.mark.parametrize("name", _SCHEMA_FILES)
def test_every_contract_schema_refuses_a_newer_version_without_writing(tmp_path, name):
    p = tmp_path / name
    raw = json.dumps({"schema_version": 99, "x": 1}).encode()
    p.write_bytes(raw)
    with pytest.raises(NewerSchemaError, match="99"):
        read_contract_json(p)
    assert p.read_bytes() == raw and sorted(q.name for q in tmp_path.iterdir()) == [name]


@pytest.mark.parametrize("name", _SCHEMA_FILES)
def test_every_contract_schema_reads_its_own_version(tmp_path, name):
    p = tmp_path / name
    p.write_text(json.dumps({"schema_version": 1, "extra": True}), encoding="utf-8")
    assert read_contract_json(p)["extra"] is True


@pytest.mark.parametrize("which", ["run", "stack", "regions"])
def test_a_store_under_a_newer_schema_is_read_only_and_writes_nothing(tmp_path, which):
    st = _seg(tmp_path)
    _measure(st)
    uid = _uid(st)
    path = {"run": st.folder / "run.json", "stack": st.folder.parent / "stack.json",
            "regions": tmp_path / "ws" / "regions" / "regions.json"}[which]
    data = json.loads(path.read_text(encoding="utf-8"))
    data["schema_version"] = 2
    path.write_text(json.dumps(data), encoding="utf-8")
    before = _tree(tmp_path / "ws")
    ro = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert ro.read_only and "2" in ro.read_only
    a = _cells()
    a[a == 3] = 0
    attempts = [lambda: ro.write_labels(a, reason="remove", labels_write_id=_lw(ro)),
                lambda: ro.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "x": [1.0, 2, 3]}),
                                         units={"x": "1"}, labels_write_id=_lw(ro)),
                lambda: ro.write_edges(_edges(), adjacency_max_radius=1, labels_write_id=_lw(ro)),
                lambda: ro.segment(_cells(), backend="import"),
                lambda: ro.append_edit({"kind": "remove"}),
                lambda: ro.trash()]
    for attempt in attempts:
        with pytest.raises(ReadOnlyError):
            attempt()
    res = ro.annotations.set("qc_tier", [1], "good", uid=uid)
    assert res.status == RA.REFUSED and res.reason == "read_only"
    assert _tree(tmp_path / "ws") == before
    if which == "regions":
        with pytest.raises(ReadOnlyError):
            RegionStore.open(tmp_path / "ws", "s9", "cells", create=True)
        assert _tree(tmp_path / "ws") == before


def test_a_newer_annotations_meta_refuses_marks_and_renames_nothing(tmp_path):
    st = _seg(tmp_path)
    meta = st.folder / "annotations.meta.json"
    data = json.loads(meta.read_text(encoding="utf-8"))
    data["schema_version"] = 5
    meta.write_text(json.dumps(data), encoding="utf-8")
    before = _tree(st.folder)
    res = st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    assert res.status == RA.REFUSED and res.reason == "read_only"
    with pytest.raises(ReadOnlyError):
        st.segment(_cells(), backend="import")
    assert _tree(st.folder) == before


def test_unknown_keys_are_kept_on_rewrite(tmp_path):
    st = _seg(tmp_path)
    p = st.folder / "run.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["from_a_newer_minor"] = {"keep": 1}
    data["labels"]["extra"] = "kept"
    p.write_text(json.dumps(data), encoding="utf-8")
    _measure(st)
    after = json.loads(p.read_text(encoding="utf-8"))
    assert after["from_a_newer_minor"] == {"keep": 1} and after["labels"]["extra"] == "kept"


# --------------------------------------------------------------------------- refs, paths, staleness without mtimes

def test_no_contract_file_holds_an_absolute_path_except_an_abs_hint(tmp_path):
    ws = tmp_path / "ws"
    model = ws / "models" / "cyto.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"weights" * 100)
    st = RegionStore.open(ws, "s1", "cells", create=True)
    st.segment(_cells(), backend="cellpose_useg3d", model={"lateral": R.model_record(model, ws)},
               settings={"model_path": str(model), "nested": [str(model)]})
    _measure(st)
    st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    needles = {str(tmp_path), tmp_path.as_posix(), str(tmp_path).replace("\\", "\\\\")}
    for p in (ws / "regions").rglob("*"):
        if not p.is_file() or p.suffix not in {".json", ".csv", ".jsonl"}:
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if any(n in line for n in needles):
                assert '"abs_hint"' in line, f"absolute path in {p.name}: {line}"
    seg = st.run().segmentation
    assert seg["settings"]["model_path"]["ws_rel"] == "models/cyto.pt"       # stored as a ref, not refused
    assert seg["settings"]["nested"][0]["ws_rel"] == "models/cyto.pt"
    assert seg["model"]["lateral"]["fingerprint"] == fingerprint(model)
    with pytest.raises(RegionsError, match="absolute"):
        RF.write_json_atomic(tmp_path / "x.json", {"model_path": str(model)})


def test_refs_resolve_workspace_relative_first(tmp_path):
    ws = tmp_path / "ws"
    f = ws / "data" / "stack.tif"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    ref = make_ref(f, ws)
    assert ref == {"ws_rel": "data/stack.tif", "abs_hint": str(f)}
    moved = tmp_path / "moved"
    shutil.copytree(ws, moved)
    assert resolve_ref(ref, moved) == moved / "data" / "stack.tif"
    outside = tmp_path / "elsewhere.tif"
    outside.write_bytes(b"y")
    ref2 = make_ref(outside, ws)
    assert ref2["ws_rel"] is None and resolve_ref(ref2, moved) == outside
    outside.unlink()
    assert resolve_ref(ref2, moved) is None


def test_the_fingerprint_reads_head_and_tail(tmp_path, monkeypatch):
    monkeypatch.setattr(RF, "FINGERPRINT_CHUNK", 8)
    f = tmp_path / "big.bin"
    f.write_bytes(b"A" * 8 + b"middle" + b"B" * 8)
    fp = fingerprint(f)
    assert fp["size"] == 22 and len(fp["sha1_head_tail"]) == 40
    f.write_bytes(b"A" * 8 + b"MIDDLE" + b"B" * 8)          # a same-size middle edit is not seen
    assert fingerprint(f) == fp
    f.write_bytes(b"A" * 8 + b"middle" + b"B" * 7 + b"C")
    assert fingerprint(f) != fp


def test_same_spacing_is_half_a_spin_box_step():
    assert same_spacing({"zyx": [1.0, 0.108, 0.108]}, {"zyx": [1.0, 0.10833, 0.10833]})
    assert not same_spacing({"zyx": [1.0, 0.108, 0.108]}, {"zyx": [1.0, 0.11, 0.108]})
    assert same_spacing(None, None) and not same_spacing(None, {"zyx": [1, 1, 1]})


def test_no_staleness_answer_reads_an_mtime(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    a = _cells()
    a[0, 30, 30] = 4
    st.write_labels(a, reason="split", labels_write_id=_lw(st))
    copy = tmp_path / "copy"
    shutil.copytree(tmp_path / "ws", copy)
    for p in copy.rglob("*"):
        os.utime(p, (0, 0))
    c = RegionStore.open(copy, "s1", "cells")
    assert c.run().stale_groups() == st.run().stale_groups() == ["identity"]
    assert c.check_outside_writes() == st.check_outside_writes()
    assert c.run().raw == st.run().raw


def test_the_store_is_napari_free():
    import subprocess
    code = ("import sys; import packages.epicycle_io.regions; "
            "bad=[m for m in sys.modules if m.split('.')[0] in ('napari','qtpy','PyQt5','PyQt6','napari_epicycle')]; "
            "print(bad); sys.exit(1 if bad else 0)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(Path(__file__).resolve().parents[2]))
    assert out.returncode == 0, out.stdout + out.stderr


def test_write_result_is_a_plain_record():
    r = WriteResult(status=RA.HELD, reason="held", message="m")
    assert not r.ok and WriteResult(status=RA.WRITTEN).ok
    assert isinstance(AnnotationsStore, type)


# =========================================================================== the fix pass
# One section per rule; each test fails on the store as first built.

def _full_result(tmp_path) -> RegionStore:
    """A result with every file of a generation: two labels stores, the table and its copy, the edges
    and their copy, labels.tif, edits.jsonl and marks."""
    st = _seg(tmp_path)
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    _measure(st)
    st.write_edges(_edges().iloc[:1], adjacency_max_radius=1, labels_write_id=_lw(st))
    st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    return st


def _snapshot(st: RegionStore) -> dict:
    df = st.annotations.read()
    return {"labels": st.read_labels(), "table": st.read_table(), "edges": st.read_edges(),
            "marks": dict(zip(df["label"], df["qc_tier"])), "uid": _uid(st),
            "copies": {n: (st.folder / n).read_bytes() for n in ("labels.tif", "cell_features.csv", "edges.csv")}}


def _same(a: dict, b: dict) -> None:
    assert np.array_equal(a["labels"], b["labels"])
    pd.testing.assert_frame_equal(a["table"], b["table"])
    pd.testing.assert_frame_equal(a["edges"], b["edges"])
    assert a["marks"] == b["marks"] and a["uid"] == b["uid"] and a["copies"] == b["copies"]


_N_PRE = 4              # the copies and the log _full_result leaves: they move before run.json
_N_POST = 4             # its stores (two labels zarrs, the table, the edges): they move after it


def test_the_full_result_has_every_generation_entry(tmp_path):
    st = _full_result(tmp_path)
    pre, post = st._generation_entries(keep="")
    assert pre == ["cell_features.csv", "labels.tif", "edges.csv", "edits.jsonl"]   # the copy Excel holds first
    assert len(post) == _N_POST and all(n.startswith(("labels/", "cell_features.", "edges.")) for n in post)


@pytest.mark.parametrize("k", range(_N_PRE))
def test_a_segmentation_failing_at_any_move_puts_everything_back(tmp_path, monkeypatch, k):
    st = _full_result(tmp_path)
    before = _snapshot(st)
    real = R._move_entry
    calls = {"n": 0}

    def fails_once(src, dst):
        calls["n"] += 1
        if calls["n"] == k + 1:
            raise PermissionError(13, "held by another program", str(src))
        return real(src, dst)

    monkeypatch.setattr(R, "_move_entry", fails_once)
    with pytest.raises(R.HeldWriteError):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    _same(_snapshot(fresh), before)
    assert fresh.orphans() == [] and not (fresh.folder / R.JOURNAL_FILE).exists()
    assert not list(fresh.folder.glob("annotations.gen*"))
    assert not any((fresh.stack_folder / ".trash").iterdir())


def test_a_failure_other_than_a_held_file_is_raised_as_itself_after_the_rollback(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    before = _snapshot(st)

    def disk_full(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(R, "_move_entry", disk_full)
    with pytest.raises(OSError, match="No space"):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    _same(_snapshot(RegionStore.open(tmp_path / "ws", "s1", "cells")), before)


class _Kill(BaseException):
    """The process dies here: no rollback runs."""


def test_a_segmentation_killed_mid_move_is_put_back_when_the_result_is_next_opened(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    before = _snapshot(st)
    real = R._move_entry
    calls = {"n": 0}

    def killed(src, dst):
        calls["n"] += 1
        if calls["n"] == 4:
            raise _Kill()
        return real(src, dst)

    monkeypatch.setattr(R, "_move_entry", killed)
    monkeypatch.setattr(RegionStore, "_undo_segment", lambda self, journal: None)
    with pytest.raises(_Kill):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    assert (st.folder / R.JOURNAL_FILE).is_file()              # what the next open reads
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    _same(_snapshot(fresh), before)
    assert not (fresh.folder / R.JOURNAL_FILE).exists() and fresh.orphans() == []


def test_a_segmentation_killed_after_run_json_is_kept_when_next_opened(tmp_path):
    st = _full_result(tmp_path)
    new = np.where(_cells() == 1, 7, _cells()).astype(np.uint32)
    res = st.segment(new, backend="cellpose_useg3d")
    RF.write_json_atomic(st.folder / R.JOURNAL_FILE, {"old_uid": "x", "new_uid": res.segmentation_uid,
                                                     "new_write_id": res.write_id, "dest": None, "entries": []})
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert not (fresh.folder / R.JOURNAL_FILE).exists()
    assert np.array_equal(fresh.read_labels(), new) and _uid(fresh) == res.segmentation_uid


def test_segment_writes_run_json_once_after_the_new_labels_and_the_fresh_marks(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    real = R._write_run_json
    seen = []

    def record(path, payload):
        seen.append((payload["labels"]["zarr"], (st.folder / payload["labels"]["zarr"]).is_dir(),
                     json.loads((st.folder / "annotations.meta.json").read_text())["segmentation_uid"],
                     payload["segmentation"]["uid"]))
        return real(path, payload)

    monkeypatch.setattr(R, "_write_run_json", record)
    res = st.segment(_cells(), backend="cellpose_useg3d")
    assert len(seen) == 1
    zarr_rel, built, marks_uid, run_uid = seen[0]
    assert zarr_rel == f"labels/{res.write_id}.zarr" and built and marks_uid == run_uid == res.segmentation_uid
    assert isinstance(res, R.LabelsWrite) and res.generation == 2 and res.labels_revision == 3


# --------------------------------------------------------------------------- marks of another segmentation

def test_a_mark_held_for_an_old_segmentation_never_blocks_the_new_ones(tmp_path):
    st = _seg(tmp_path)
    old = _uid(st)
    st.annotations.set("qc_tier", [1], "good", uid=old)
    st.annotations.set_aside()                                       # a batch starts ...
    res = st.annotations.set("qc_tier", [2], "bad", uid=old)        # ... a mark during the run waits
    assert res.status == RA.REFUSED and res.reason == "set_aside" and st.annotations.has_pending
    st.segment(_cells(), backend="cellpose_useg3d")                  # the run ends with a new uid
    new = _uid(st)
    for label, tier in ((1, "good"), (2, "bad"), (3, "good")):
        res = st.annotations.set("qc_tier", [label], tier, uid=new)
        assert res.status == RA.WRITTEN, res
    df = st.annotations.read()
    assert dict(zip(df["label"], df["qc_tier"])) == {1: "good", 2: "bad", 3: "good"}
    assert not st.annotations.has_pending
    old_marks = pd.read_csv(st.folder / "annotations.gen1.csv", dtype=str, keep_default_na=False)
    assert dict(zip(old_marks["label"], old_marks["qc_tier"])) == {"1": "good"}


@pytest.mark.parametrize("which_read", [1, 2])
def test_a_write_never_makes_the_file_another_program_set_aside_under_it(tmp_path, monkeypatch, which_read):
    st = _seg(tmp_path)
    uid = _uid(st)
    st.annotations.set("qc_tier", [1], "good", uid=uid)
    notebook = _other_process(st)
    real = RA.AnnotationsStore._read_bytes
    calls = {"n": 0}

    def racing(self):
        out = real(self)
        if self is notebook:
            calls["n"] += 1
            if calls["n"] == which_read:
                _other_process(st).set_aside()          # the batch in another program
        return out

    monkeypatch.setattr(RA.AnnotationsStore, "_read_bytes", racing)
    res = notebook.set("qc_tier", [2], "bad", uid=uid)
    monkeypatch.undo()
    assert res.status != RA.WRITTEN and notebook.has_pending
    assert not (st.folder / "annotations.csv").exists() and not (st.folder / "annotations.meta.json").exists()
    aside = pd.read_csv(st.folder / "annotations.gen1.csv", dtype=str, keep_default_na=False)
    assert dict(zip(aside["label"], aside["qc_tier"])) == {"1": "good"}


# --------------------------------------------------------------------------- the trash and late writers

def test_a_write_or_a_lock_never_brings_a_gone_folder_back(tmp_path):
    gone = tmp_path / "gone"
    with pytest.raises(RF.FolderGoneError):
        RF.write_bytes_atomic(gone / "x.csv", b"1")
    with pytest.raises(RF.FolderGoneError):
        with RF.write_lock(gone):
            pass
    assert not gone.exists()


def test_a_target_lock_taken_after_the_folder_was_trashed_is_refused(tmp_path):
    st = _seg(tmp_path)
    late = RegionStore.open(tmp_path / "ws", "s1", "cells")
    st.trash()
    with pytest.raises((RF.FolderGoneError, ReadOnlyError, TargetNotFoundError)):
        late.write_labels(_cells(), reason="paint", labels_write_id=_lw(late))
    assert not st.folder.exists()


def test_create_refuses_a_folder_that_holds_files_but_no_run_json(tmp_path):
    ws = tmp_path / "ws"
    RegionStore.open(ws, "s1", "nuclei", create=True)
    folder = ws / "regions" / "s1" / "cells"
    folder.mkdir()
    (folder / "labels.tif").write_bytes(b"someone's file")
    with pytest.raises(TargetExistsError, match="labels.tif"):
        RegionStore.open(ws, "s1", "cells", create=True)
    assert sorted(p.name for p in folder.iterdir()) == ["labels.tif"]


def test_trash_waits_for_a_marks_write_in_flight_and_nothing_comes_back(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    uid = _uid(st)
    real = RA._serialise
    started = threading.Event()

    def slow(df):
        started.set()
        time.sleep(0.4)
        return real(df)

    monkeypatch.setattr(RA, "_serialise", slow)
    results = []
    t = threading.Thread(target=lambda: results.append(st.annotations.set("qc_tier", [1], "good", uid=uid)))
    t.start()
    started.wait(5)
    dest = RegionStore.open(tmp_path / "ws", "s1", "cells").trash()
    t.join()
    assert not st.folder.exists()
    assert results[0].status == RA.WRITTEN                      # it finished before the move ...
    moved = pd.read_csv(dest / "annotations.csv", dtype=str, keep_default_na=False)
    assert dict(zip(moved["label"], moved["qc_tier"])) == {"1": "good"}   # ... and moved with the folder


def test_a_flush_after_the_trash_is_refused_and_makes_no_folder(tmp_path):
    st = _seg(tmp_path)
    notebook = _other_process(st)
    notebook.queue("qc_tier", [1], "good", uid=_uid(st))
    st.trash()
    res = notebook.flush()
    assert res.status == RA.REFUSED and notebook.has_pending
    assert not st.folder.exists()


# --------------------------------------------------------------------------- one marks store per folder

def test_every_opening_of_a_result_shares_one_marks_store(tmp_path):
    st = _seg(tmp_path)
    a = RegionStore.open(tmp_path / "ws", "s1", "cells")
    b = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert a.annotations is b.annotations is st.annotations
    a.annotations.queue("qc_tier", [2], "bad", uid=_uid(st))
    assert b.annotations.has_pending
    assert b.annotations.flush().status == RA.WRITTEN
    assert st.annotations.read().set_index("label").loc[2, "qc_tier"] == "bad"


# --------------------------------------------------------------------------- a Measure names its labels

def test_a_measure_of_replaced_labels_is_refused(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    read_at = _lw(st)
    ident = measure_identity(st.read_labels())
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    before = _run_json(st)
    with pytest.raises(R.StaleLabelsError):
        st.write_columns("identity", ident, labels_write_id=read_at)
    with pytest.raises(R.StaleLabelsError):
        st.write_edges(_edges(), adjacency_max_radius=1, labels_write_id=read_at)
    with pytest.raises(R.StaleLabelsError):
        st.write_columns("identity", ident, labels_write_id=None)
    assert _run_json(st) == before


def test_one_measure_is_one_table_write_and_one_run_json(tmp_path, monkeypatch):
    st = _seg(tmp_path, spacing=(2.0, 0.5, 0.5))
    counts = {"table": 0, "run": 0}
    real_t, real_r = R._write_table_file, R._write_run_json

    def t(*a, **k):
        counts["table"] += 1
        return real_t(*a, **k)

    def r(*a, **k):
        counts["run"] += 1
        return real_r(*a, **k)

    monkeypatch.setattr(R, "_write_table_file", t)
    monkeypatch.setattr(R, "_write_run_json", r)
    labels = st.read_labels()
    groups = [R.ColumnGroup("identity", measure_identity(labels, read_stack(tmp_path / "ws", "s1")["spacing"])),
              R.ColumnGroup("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "sphericity": [0.5, 0.6, 0.7]}),
                            units={"sphericity": "1"}),
              ("contact_graph", pd.DataFrame({"label": [1, 2, 3], "n_neighbors": [1, 2, 1]}), {"n_neighbors": "count"},
               {"adjacency_max_radius": 1})]
    res = st.write_measure(groups, edges=_edges(), labels_write_id=_lw(st))
    assert counts == {"table": 1, "run": 1}
    m = st.run().raw["measure"]
    assert set(m["groups"]) == {"identity", "catalogue:epicycle", "contact_graph"}
    assert {g["write_id"] for g in m["groups"].values()} == {res.write_id}
    assert m["labels_write_id"] == _lw(st) and res.n_edges == 3 and res.n_rows == 3
    assert st.run().raw["edges"]["adjacency_max_radius"] == 1 and len(st.read_edges()) == 3


# --------------------------------------------------------------------------- units

def test_every_catalogue_column_has_a_store_unit():
    catalogue = pd.read_csv(Path(__file__).resolve().parents[2] / "docs" / "research" / "FEATURE_CATALOG.csv")
    assert dict(zip(catalogue["feature"], catalogue["units"])) == R.CATALOGUE_WORDS     # row for row
    for known in (True, False):
        units = R.catalogue_units(spacing_known=known)
        assert set(units) == set(catalogue["feature"])
        for feature, unit in units.items():
            assert unit in R.UNITS, f"{feature}: {unit!r} is not a store unit"
    assert R.catalogue_unit("membrane_intensity_mean", True) == "a.u."          # a <channel>_ column
    assert R.catalogue_unit("not_a_feature", True) is None


def test_a_column_of_every_catalogue_unit_is_written(tmp_path):
    st = _seg(tmp_path)
    words = R.catalogue_units(spacing_known=False)
    df = pd.DataFrame({"label": [1, 2, 3], **{f"c{i}": [1.0, 2.0, 3.0] for i in range(len(words))}})
    units = {f"c{i}": u for i, u in enumerate(words.values())}
    st.write_columns("catalogue:epicycle", df, units=units, labels_write_id=_lw(st))
    assert st.run().raw["measure"]["units"] == units


def test_an_unknown_unit_word_is_recorded_as_written_with_a_warning(tmp_path, caplog):
    st = _seg(tmp_path)
    with caplog.at_level("WARNING", logger="packages.epicycle_io.regions"):
        st.write_columns("catalogue:epicycle", pd.DataFrame({"label": [1, 2, 3], "x": [1.0, 2, 3]}),
                         units={"x": "furlongs/fortnight"}, labels_write_id=_lw(st))
    assert st.run().raw["measure"]["units"]["x"] == "furlongs/fortnight"
    assert any("furlongs/fortnight" in r.getMessage() for r in caplog.records)
    with pytest.raises(RegionsError):               # a missing unit is still refused
        st.write_columns("catalogue:other", pd.DataFrame({"label": [1, 2, 3], "y": [1.0, 2, 3]}),
                         labels_write_id=_lw(st))


# --------------------------------------------------------------------------- the edit log, the queue

def test_an_edit_line_after_a_torn_last_line_is_read(tmp_path):
    st = _seg(tmp_path)
    with open(st.folder / "edits.jsonl", "ab") as f:
        f.write(b'{"kind": "paint", "labels_revis')            # a crash mid-line
    st.append_edit({"kind": "migration", "ids_retired": [7]})
    assert [e["ids_retired"] for e in st.edits()] == [[7]]


def test_a_change_queued_while_a_write_runs_stays_pending(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    uid = _uid(st)
    real = RF.write_bytes_atomic
    hit = []

    def during(path, data, **kw):
        if Path(path).name == "annotations.csv" and not hit:
            hit.append(1)
            st.annotations.queue("qc_tier", [1], "good", uid=uid)   # the same change again, queued mid-write
        return real(path, data, **kw)

    monkeypatch.setattr(RF, "write_bytes_atomic", during)
    st.annotations.set("qc_tier", [1], "good", uid=uid)
    assert hit and st.annotations.has_pending
    assert len(st.annotations._pending) == 1


# --------------------------------------------------------------------------- file order and the copies

def test_the_tiff_copy_is_put_in_place_after_run_json(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    order = []
    real_r, real_t = R._write_run_json, R._place_copy
    monkeypatch.setattr(R, "_write_run_json", lambda *a: (order.append("run"), real_r(*a))[1])
    monkeypatch.setattr(R, "_place_copy", lambda *a: (order.append("tiff"), real_t(*a))[1])
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    assert order == ["run", "tiff"]


def test_a_failed_tiff_copy_is_reported_and_the_check_sees_it(tmp_path, monkeypatch):
    st = _seg(tmp_path)

    def broken(*a, **k):
        raise OSError("disk error")

    monkeypatch.setattr(R, "_write_tiff_copy", broken)
    a = _cells()
    a[a == 3] = 0
    res = st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    monkeypatch.undo()
    assert res.write_id == _lw(st) and any("labels.tif" in w for w in res.warnings)
    assert st.check_outside_writes()["tiff"] is False            # the copy still carries the old write id
    assert np.array_equal(st.read_labels(), a)


def test_an_older_tiff_copy_is_removed_when_the_new_one_is_skipped(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    assert (st.folder / "labels.tif").is_file()
    monkeypatch.setattr(R, "TIFF_COPY_LIMIT_BYTES", 1024)
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    assert not (st.folder / "labels.tif").exists()
    assert st.run().raw["labels"]["tiff"] == {"skipped": "over 1 KiB"}
    assert st.check_outside_writes()["tiff"] is None


def test_temp_files_a_crash_left_are_swept_except_the_marks_own(tmp_path):
    st = _seg(tmp_path)
    for name in (".run.json.abc.tmp", ".labels.tif.def.tmp", ".annotations.csv.ghi.tmp"):
        (st.folder / name).write_bytes(b"x")
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    assert sorted(p.name for p in st.folder.glob(".*.tmp")) == [".annotations.csv.ghi.tmp"]


def test_edges_are_versioned_and_a_crash_before_run_json_keeps_the_old_ones(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    _measure(st)
    st.write_edges(_edges(), adjacency_max_radius=1, labels_write_id=_lw(st))
    rec = st.run().raw["edges"]
    assert re.fullmatch(r"edges\.[0-9a-f]{32}\.csv", rec["file"]) and rec["mirror"] == "edges.csv"
    mirror = (st.folder / "edges.csv").read_bytes()

    def boom(*a, **k):
        raise RuntimeError("crash before run.json")

    monkeypatch.setattr(R, "_write_run_json", boom)
    with pytest.raises(RuntimeError):
        st.write_edges(_edges().iloc[:1], adjacency_max_radius=1, labels_write_id=_lw(st))
    monkeypatch.undo()
    assert len(st.read_edges()) == 3 and (st.folder / "edges.csv").read_bytes() == mirror


# --------------------------------------------------------------------------- spacing, refs, ids

def test_a_group_takes_the_stacks_spacing_when_none_is_given(tmp_path):
    st = _seg(tmp_path, spacing=(2.0, 0.5, 0.5))
    st.write_columns("identity", measure_identity(st.read_labels(), read_stack(tmp_path / "ws", "s1")["spacing"]),
                     labels_write_id=_lw(st))
    g = st.run().raw["measure"]["groups"]["identity"]
    assert g["spacing"]["zyx"] == [2.0, 0.5, 0.5]
    assert st.stale_groups() == []
    ensure_stack(tmp_path / "ws", "s1", spacing={"zyx": [1.0, 0.5, 0.5], "source": "user"})
    assert st.stale_groups() == ["identity"]
    assert st.read_table().set_index("label").loc[2, "volume_um3"] == pytest.approx(72 * 0.5)


def test_root_relative_and_drive_paths_are_absolute():
    for text in ("\\Users\\me\\model.pt", "/opt/models/model.pt", "C:\\m.pt", "c:/m.pt", "\\\\server\\share\\m.pt"):
        with pytest.raises(RegionsError, match="absolute"):
            RF.assert_no_absolute_paths({"model": text})
    RF.assert_no_absolute_paths({"model": "models/cyto.pt", "name": "cyto2", "at": "12:00"})


def test_a_ref_with_a_missing_workspace_file_never_falls_back_to_another_workspace(tmp_path):
    ws, copy_ws = tmp_path / "ws", tmp_path / "copy"
    f = ws / "data" / "stack.tif"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"x")
    ref = make_ref(f, ws)
    copy_ws.mkdir()
    assert resolve_ref(ref, copy_ws) is None                  # the hint names the original workspace
    assert resolve_ref(ref, ws) == f


def test_to_refs_and_model_record(tmp_path):
    ws = tmp_path / "ws"
    m = ws / "models" / "net.pt"
    m.parent.mkdir(parents=True)
    m.write_bytes(b"w" * 10)
    out = R.to_refs({"a": str(m), "b": [m, "plain"], "c": {"abs_hint": str(m)}, "n": 3}, ws)
    assert out["a"]["ws_rel"] == "models/net.pt" and out["b"][0]["ws_rel"] == "models/net.pt"
    assert out["b"][1] == "plain" and out["c"] == {"abs_hint": str(m)} and out["n"] == 3
    rec = R.model_record(m, ws)
    assert rec["name"] == "net.pt" and rec["ws_rel"] == "models/net.pt" and rec["fingerprint"] == fingerprint(m)
    assert R.model_record("cyto3", ws)["fingerprint"] is None


def test_a_reused_id_is_renumbered_above_the_floor_and_the_map_returned(tmp_path):
    st = _seg(tmp_path)
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    b = a.copy()
    b[0, 30, 30] = 3                       # a paint hands out the retired id 3 again
    res = st.write_labels(b, reason="paint", labels_write_id=_lw(st))
    assert isinstance(res, R.LabelsWrite)
    assert res.id_map == {3: 4} and res.ids_added == [4] and res.ids_retired == [] and not res.removal_only
    stored = st.read_labels()
    assert stored[0, 30, 30] == 4 and not (stored == 3).any()
    assert st.edits()[-1]["id_map"] == {"3": 4}


def test_a_removal_only_result_says_the_measure_is_current(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    a = _cells()
    a[a == 3] = 0
    res = st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    assert res.removal_only and res.measure_current and res.ids_retired == [3]
    a[0, 30, 30] = 9
    res2 = st.write_labels(a, reason="paint", labels_write_id=_lw(st))
    assert not res2.removal_only and not res2.measure_current


@pytest.mark.parametrize("reason", ["edit", ["merge", "paint"]])
def test_a_mixed_save_is_one_edit_or_a_list_of_kinds(tmp_path, reason):
    st = _seg(tmp_path)
    a = _cells()
    a[a == 3] = 2
    a[0, 30, 30] = 5
    res = st.write_labels(a, reason=reason, labels_write_id=_lw(st))
    assert res.labels_revision == 2
    assert st.edits()[-1]["kind"] == reason
    with pytest.raises(ValueError):
        st.write_labels(_cells(), reason=["merge", "nonsense"], labels_write_id=_lw(st))


def test_a_segmentation_records_its_parent_and_refuses_other_keys(tmp_path):
    nuc = _seg(tmp_path, target="nuclei")
    parent = {"target": "nuclei", "segmentation_uid": _uid(nuc), "labels_revision": 1, "labels_write_id": _lw(nuc)}
    st = RegionStore.open(tmp_path / "ws", "s1", "cells", create=True)
    st.segment(_cells(), backend="derive", parent=parent)
    assert st.run().segmentation["parent"] == parent and st.run().segmentation["backend"] == "derive"
    with pytest.raises(ValueError):
        st.segment(_cells(), backend="derive", parent={"path": "x"})


def test_the_grid_of_a_stack_never_changes(tmp_path):
    _seg(tmp_path)
    with pytest.raises(RegionsError, match="grid"):
        ensure_stack(tmp_path / "ws", "s1", shape_zyx=(4, 32, 31))
    assert read_stack(tmp_path / "ws", "s1")["grid"]["shape_zyx"] == [4, 32, 32]
    ensure_stack(tmp_path / "ws", "s1", shape_zyx=(4, 32, 32))      # the same shape is fine


@pytest.mark.parametrize("version", [2.0, "2", None, True])
def test_a_schema_version_that_is_not_a_whole_number_is_read_only(tmp_path, version):
    p = tmp_path / "run.json"
    payload = {"x": 1} if version is None else {"schema_version": version, "x": 1}
    raw = json.dumps(payload).encode()
    p.write_bytes(raw)
    with pytest.raises(NewerSchemaError):
        read_contract_json(p)
    assert p.read_bytes() == raw


def test_the_id_cap_is_defined_once():
    assert R.MAX_LABEL_ID is RA.MAX_LABEL_ID is RF.MAX_LABEL_ID == 2 ** 31 - 1


def test_empty_trash_erases_only_the_stacks_trash(tmp_path):
    st = _seg(tmp_path)
    keep = _seg(tmp_path, target="nuclei")
    st.trash()
    assert R.empty_trash(tmp_path / "ws", "s1") == 1
    assert not any((keep.stack_folder / ".trash").iterdir())
    assert np.array_equal(keep.read_labels(), _cells())


def test_a_change_queued_after_a_held_write_landed_is_not_reported_held(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    uid = _uid(st)
    monkeypatch.setattr(RF, "REPLACE_RETRY_DELAY_S", 0.0)
    real = RF._os_replace

    def held(src, dst):
        if Path(dst).name == "annotations.csv":
            raise PermissionError("open in Excel")
        return real(src, dst)

    monkeypatch.setattr(RF, "_os_replace", held)
    assert st.annotations.set("qc_tier", [1], "good", uid=uid).status == RA.HELD
    monkeypatch.setattr(RF, "_os_replace", real)
    real_write = RF.write_bytes_atomic

    def during(path, data, **kw):
        out = real_write(path, data, **kw)
        if not st.annotations._pending[1:]:
            st.annotations.queue("qc_tier", [2], "bad", uid=uid)          # queued while the retry writes
        return out

    monkeypatch.setattr(RF, "write_bytes_atomic", during)
    assert st.annotations.retry().status == RA.WRITTEN
    assert st.annotations.has_pending and not st.annotations.held


# =========================================================================== round two
# Each test fails on the store of the fix pass.

def _reads(st: RegionStore) -> dict:
    out = {}
    for name, fn in (("labels", st.read_labels), ("table", st.read_table), ("edges", st.read_edges)):
        try:
            fn()
            out[name] = "ok"
        except Exception as exc:                 # what a reader in another program would meet
            out[name] = type(exc).__name__
    return out


def test_the_old_generation_stays_readable_at_every_move_of_a_segmentation(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    reader = RegionStore.open(tmp_path / "ws", "s1", "cells")
    real = R._move_entry
    seen = []

    def peek(src, dst):
        named = (st.folder / _run_json(st)["labels"]["zarr"]).resolve()
        assert Path(src).resolve() != named, "a labels store moved while run.json still named it"
        real(src, dst)
        seen.append((Path(src).name, _reads(reader)))

    monkeypatch.setattr(R, "_move_entry", peek)
    st.segment(_cells(), backend="cellpose_useg3d")
    assert len(seen) == _N_PRE + _N_POST
    assert all(r == {"labels": "ok", "table": "ok", "edges": "ok"} for _, r in seen[:_N_PRE]), seen
    assert all(r["labels"] == "ok" for _, r in seen), seen


def test_a_labels_store_opened_before_a_segmentation_reads_its_cells_until_run_json_moves(tmp_path, monkeypatch):
    import zarr
    st = _full_result(tmp_path)
    old = st.folder / _run_json(st)["labels"]["zarr"]
    level0 = zarr.open_group(str(old), mode="r")["0"]              # a reader's open chunk handle
    expected = int((level0[:] > 0).sum())
    real = R._write_run_json
    counts = []

    def before_commit(path, payload):
        counts.append(int((level0[:] > 0).sum()))                  # the last instant before the commit
        return real(path, payload)

    monkeypatch.setattr(R, "_write_run_json", before_commit)
    st.segment(_cells(), backend="cellpose_useg3d")
    assert counts == [expected] and expected > 0


@pytest.mark.parametrize("k", range(_N_POST))
def test_a_store_move_failing_after_run_json_keeps_the_commit_and_is_finished_on_the_next_open(
        tmp_path, monkeypatch, k):
    st = _full_result(tmp_path)
    real = R._move_entry
    calls = {"n": 0}

    def fails_once(src, dst):
        calls["n"] += 1
        if calls["n"] == _N_PRE + k + 1:
            raise PermissionError(13, "held by another program", str(src))
        return real(src, dst)

    monkeypatch.setattr(R, "_move_entry", fails_once)
    new = np.where(_cells() == 1, 7, _cells()).astype(np.uint32)
    res = st.segment(new, backend="cellpose_useg3d")
    monkeypatch.undo()
    assert any("trash" in w for w in res.warnings) and _uid(st) == res.segmentation_uid
    assert (st.folder / R.JOURNAL_FILE).is_file()
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert not (fresh.folder / R.JOURNAL_FILE).exists()
    assert np.array_equal(fresh.read_labels(), new) and fresh.orphans() == []
    assert [p.name for p in (fresh.folder / "labels").iterdir()] == [f"{res.write_id}.zarr"]
    dest = next((fresh.stack_folder / ".trash").iterdir())
    assert len(list((dest / "labels").iterdir())) == 2 and list(dest.glob("cell_features.*.parquet"))


def test_a_segmentation_killed_after_run_json_completes_its_moves_on_the_next_open(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    real = R._move_entry
    calls = {"n": 0}

    def killed(src, dst):
        calls["n"] += 1
        if calls["n"] == _N_PRE + 2:
            raise _Kill()
        return real(src, dst)

    monkeypatch.setattr(R, "_move_entry", killed)
    monkeypatch.setattr(RegionStore, "_undo_segment", lambda self, journal: None)
    with pytest.raises(_Kill):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    journal = json.loads((st.folder / R.JOURNAL_FILE).read_text())
    assert journal["phase"] == "committed"
    assert R.empty_trash(tmp_path / "ws", "s1") == 0               # the journal's trash folder is kept
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert not (fresh.folder / R.JOURNAL_FILE).exists() and fresh.orphans() == []
    assert _reads(fresh) == {"labels": "ok", "table": "ok", "edges": "ok"}
    assert len(list((fresh.folder / "labels").iterdir())) == 1


def test_emptying_the_trash_keeps_what_an_interrupted_segmentation_needs(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    before, edits_before = _snapshot(st), st.edits()

    def die(self, uid, gen):
        raise _Kill()

    monkeypatch.setattr(RA.AnnotationsStore, "make_fresh", die)
    monkeypatch.setattr(RegionStore, "_undo_segment", lambda self, journal: None)
    with pytest.raises(_Kill):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    assert R.empty_trash(tmp_path / "ws", "s1") == 0
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    _same(_snapshot(fresh), before)
    assert fresh.edits() == edits_before and not (fresh.folder / R.JOURNAL_FILE).exists()


def test_an_undo_missing_a_file_raises_and_keeps_the_journal(tmp_path, monkeypatch):
    st = _full_result(tmp_path)

    def die(self, uid, gen):
        raise _Kill()

    monkeypatch.setattr(RA.AnnotationsStore, "make_fresh", die)
    monkeypatch.setattr(RegionStore, "_undo_segment", lambda self, journal: None)
    with pytest.raises(_Kill):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    journal = json.loads((st.folder / R.JOURNAL_FILE).read_text())
    lost = st.stack_folder / journal["dest"] / "edits.jsonl"
    lost.unlink()                                                  # erased by hand
    with pytest.raises(RegionsError, match="not back in place"):
        st._undo_segment(journal)
    assert (st.folder / R.JOURNAL_FILE).is_file() and (st.stack_folder / journal["dest"]).is_dir()


def test_segment_holds_the_stack_lock_while_it_moves_files(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    held = []
    real_lock = RF.write_lock

    class Tracked:
        def __init__(self, inner, folder):
            self.inner, self.folder = inner, os.path.normcase(str(Path(folder).absolute()))

        def __enter__(self):
            self.inner.__enter__()
            held.append(self.folder)
            return self

        def __exit__(self, *exc):
            held.remove(self.folder)
            return self.inner.__exit__(*exc)

    monkeypatch.setattr(RF, "write_lock", lambda folder, *a, **k: Tracked(real_lock(folder, *a, **k), folder))
    real_move = R._move_entry
    stack = os.path.normcase(str(st.stack_folder.absolute()))
    seen = []

    def move(src, dst):
        seen.append(stack in held)
        return real_move(src, dst)

    monkeypatch.setattr(R, "_move_entry", move)
    st.segment(_cells(), backend="cellpose_useg3d")
    assert seen and all(seen)


def test_a_mark_for_the_current_segmentation_is_kept_while_a_new_one_is_written(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    old = _uid(st)
    notebook = _other_process(st)
    real = R._write_run_json
    seen = {}

    def mark_then_fail(path, payload):
        if payload.get("segmentation", {}).get("uid") != old:      # the fresh marks exist, run.json is old
            seen["res"] = notebook.set("qc_tier", [2], "bad", uid=old)
            raise OSError(28, "No space left on device")
        return real(path, payload)

    monkeypatch.setattr(R, "_write_run_json", mark_then_fail)
    with pytest.raises(OSError):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    res = seen["res"]
    assert res.status == RA.REFUSED and res.reason == "set_aside" and res.dropped == []
    assert notebook.has_pending and _uid(st) == old
    assert notebook.flush().status == RA.WRITTEN
    df = st.annotations.read()
    assert dict(zip(df["label"], df["qc_tier"])) == {1: "good", 2: "bad"}


def test_an_interrupt_after_run_json_never_undoes_the_committed_segmentation(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    real = R._write_run_json

    def commit_then_interrupt(path, payload):
        real(path, payload)
        raise KeyboardInterrupt()

    monkeypatch.setattr(R, "_write_run_json", commit_then_interrupt)
    new = np.where(_cells() == 1, 7, _cells()).astype(np.uint32)
    with pytest.raises(KeyboardInterrupt):
        st.segment(new, backend="cellpose_useg3d")
    monkeypatch.undo()
    run = _run_json(st)
    meta = json.loads((st.folder / "annotations.meta.json").read_text())
    assert meta["segmentation_uid"] == run["segmentation"]["uid"]
    assert np.array_equal(st.read_labels(), new)
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert not (fresh.folder / R.JOURNAL_FILE).exists() and fresh.orphans() == []
    assert np.array_equal(fresh.read_labels(), new)


def test_a_store_whose_undo_failed_completes_it_before_its_next_write(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    before, edits_before = _snapshot(st), st.edits()

    def disk_full(self, uid, gen):
        raise OSError(28, "disk full")

    def bad_undo(self, journal):
        raise PermissionError(13, "an antivirus holds it")

    monkeypatch.setattr(RA.AnnotationsStore, "make_fresh", disk_full)
    monkeypatch.setattr(RegionStore, "_undo_segment", bad_undo)
    with pytest.raises(OSError):
        st.segment(_cells(), backend="cellpose_useg3d")
    with pytest.raises(RegionsError, match="was interrupted"):            # the undo still cannot run
        st.append_edit({"kind": "remove"})
    assert not (st.folder / "edits.jsonl").exists()                # nothing written into the half-moved folder
    monkeypatch.undo()
    st.append_edit({"kind": "remove"})                             # the undo runs first, then the line
    assert not (st.folder / R.JOURNAL_FILE).exists()
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    _same(_snapshot(fresh), before)
    assert fresh.edits()[:-1] == edits_before and fresh.edits()[-1]["kind"] == "remove"


def test_a_held_file_after_a_failed_undo_does_not_say_nothing_was_changed(tmp_path, monkeypatch):
    st = _full_result(tmp_path)

    def held(self, uid, gen):
        raise PermissionError(13, "open in Excel")

    def bad_undo(self, journal):
        raise PermissionError(13, "an antivirus holds it")

    monkeypatch.setattr(RA.AnnotationsStore, "make_fresh", held)
    monkeypatch.setattr(RegionStore, "_undo_segment", bad_undo)
    with pytest.raises(R.HeldWriteError) as err:
        st.segment(_cells(), backend="cellpose_useg3d")
    assert "nothing was changed" not in str(err.value) and "failed too" in str(err.value)


def test_trash_never_takes_the_folder_lock_while_it_holds_the_marks_lock(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    st.annotations.set("qc_tier", [1], "good", uid=_uid(st))
    folder = os.path.normcase(str(st.folder.absolute()))
    inside = []
    order = []
    real_path_lock, real_lock = R.path_lock, RF.write_lock

    class PathTracked:
        def __init__(self, path):
            self.inner = real_path_lock(path)

        def __enter__(self):
            self.inner.__enter__()
            inside.append(1)
            return self

        def __exit__(self, *exc):
            inside.pop()
            return self.inner.__exit__(*exc)

    def write_lock(f, *a, **k):
        if os.path.normcase(str(Path(f).absolute())) == folder:
            order.append("folder-inside-marks" if inside else "folder")
        return real_lock(f, *a, **k)

    monkeypatch.setattr(R, "path_lock", PathTracked)
    monkeypatch.setattr(RF, "write_lock", write_lock)
    st.trash()
    assert "folder" in order and "folder-inside-marks" not in order


def test_parents_follow_a_renumbered_id(tmp_path):
    st = _seg(tmp_path)
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))                            # 3 retired: the floor is 3
    b = a.copy()
    b[1:3, 10:16, 13:16] = 3                                       # a split of 2 reuses 3
    res = st.write_labels(b, reason="split", parents={3: [2]}, labels_write_id=_lw(st))
    assert res.id_map == {3: 4}
    assert st.edits()[-1]["parents"] == {"4": [2]}


def test_a_labels_write_without_the_tiff_reports_the_old_copy_stale(tmp_path):
    st = _seg(tmp_path)
    tif = st.folder / "labels.tif"
    assert st.run().raw["labels"]["tiff"]["size"] == tif.stat().st_size
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", tiff=False, labels_write_id=_lw(st))
    assert st.check_outside_writes()["tiff"] is False


def test_a_left_over_tiff_where_none_is_recorded_is_reported(tmp_path, monkeypatch):
    st = _seg(tmp_path)
    old = (st.folder / "labels.tif").read_bytes()
    monkeypatch.setattr(R, "TIFF_COPY_LIMIT_BYTES", 16)
    a = _cells()
    a[a == 3] = 0
    st.write_labels(a, reason="remove", labels_write_id=_lw(st))
    (st.folder / "labels.tif").write_bytes(old)                    # a kill before the old copy was removed
    assert st.check_outside_writes()["tiff"] is False


def test_the_copies_are_checked_by_their_content(tmp_path):
    st = _seg(tmp_path)
    _measure(st)
    st.write_edges(_edges(), adjacency_max_radius=1, labels_write_id=_lw(st))
    assert st.check_outside_writes()["csv"] is True and st.check_outside_writes()["edges"] is True
    for name in ("cell_features.csv", "edges.csv"):
        path = st.folder / name
        data = path.read_bytes()
        i = max(i for i, c in enumerate(data) if chr(c).isdigit())
        path.write_bytes(data[:i] + (b"9" if data[i:i + 1] != b"9" else b"8") + data[i + 1:])   # same size
    out = st.check_outside_writes()
    assert out["csv"] is False and out["edges"] is False
    assert st.check_csv_mirror() is True                           # a same-size edit is still rewritten
    assert st.check_outside_writes()["csv"] is True


def _plugin_qc_features():
    """The plugin's feature code, loaded by file path: no napari, Qt or vispy comes with it."""
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "napari_epicycle" / "fusion_reconstruction" / "qc_features.py"
    spec = importlib.util.spec_from_file_location("_regions_units_qc_features", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def test_each_catalogue_column_scales_with_the_spacing_as_its_unit_says():
    before = set(sys.modules)
    qc = _plugin_qc_features()
    lab = np.zeros((24, 40, 40), np.int32)
    lab[2:14, 5:17, 5:22] = 1
    lab[3:15, 18:30, 5:21] = 2
    lab[4:16, 5:20, 23:36] = 3

    def measure(spacing):
        df = qc.extract_features(lab, spacing=spacing)
        df = qc.compute_surface_features(lab, df, spacing=spacing)
        for fn in (qc.compute_neighbor_features, qc.compute_skeleton_features, qc.compute_cross_section_features):
            df = fn(lab, df)
        return df.set_index("label")

    plain, scaled = measure(None), measure((2.0, 2.0, 2.0))
    factor = {"um3": 8.0, "um2": 4.0, "um": 2.0}
    checked = 0
    for column in plain.columns:
        unit_known, unit_plain = R.catalogue_unit(column, True), R.catalogue_unit(column, False)
        if unit_known is None:
            continue
        x, y = plain[column].astype(float), scaled[column].astype(float)
        ok = (x != 0) & x.notna() & y.notna()
        if not ok.any():
            continue
        ratio = (y[ok] / x[ok]).to_numpy()
        want = factor.get(unit_known, 1.0)
        assert np.allclose(ratio, want, rtol=0.02), f"{column}: x{ratio} with spacing, but {unit_known!r} says x{want}"
        assert ("voxel" in unit_plain) == ("voxel" in unit_known or unit_known in factor), column
        checked += 1
    for column in ("area", "equivalent_diameter", "surface_area", "skeleton_length", "basal_area",
                   "nearest_neighbor_distance"):
        assert column in plain.columns
    assert checked >= 30
    gui = sorted(m for m in set(sys.modules) - before
                 if m.split(".")[0] in ("napari", "napari_epicycle", "qtpy", "PyQt5", "PyQt6", "vispy"))
    assert gui == []


def test_trash_and_a_new_result_of_the_same_name_get_a_new_marks_store(tmp_path):
    st = _seg(tmp_path)
    ann = st.annotations
    st.trash()
    again = RegionStore.open(tmp_path / "ws", "s1", "cells", create=True, kind="cells")
    assert again.annotations is not ann


def test_opening_for_reading_never_waits_for_a_busy_writer(tmp_path, monkeypatch):
    st = _full_result(tmp_path)

    def die(self, uid, gen):
        raise _Kill()

    monkeypatch.setattr(RA.AnnotationsStore, "make_fresh", die)
    monkeypatch.setattr(RegionStore, "_undo_segment", lambda self, journal: None)
    with pytest.raises(_Kill):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()

    def busy(folder, timeout=60.0, **kw):
        if timeout:
            raise AssertionError("a reader waited for the lock")
        raise RF.LockBusyError("another writer is busy")

    monkeypatch.setattr(RF, "write_lock", busy)
    reader = RegionStore.open(tmp_path / "ws", "s1", "cells")      # no wait, no error
    assert (reader.folder / R.JOURNAL_FILE).is_file()


def test_a_relative_workspace_is_made_absolute(tmp_path, monkeypatch):
    _seg(tmp_path)
    monkeypatch.chdir(tmp_path)
    st = RegionStore.open("ws", "s1", "cells")
    assert st.workspace.is_absolute() and st.workspace == (tmp_path / "ws").absolute()


def test_a_dropped_change_is_named_in_the_result_text(tmp_path):
    st = _seg(tmp_path)
    old = _uid(st)
    notebook = _other_process(st)
    st.segment(_cells(), backend="cellpose_useg3d")
    res = notebook.set("qc_tier", [1], "good", uid=old)
    assert res.dropped and "DROPPED" in str(res)


# =========================================================================== round three
# Each test fails on the store of round two.

def _hold_old_edges(monkeypatch, st: RegionStore) -> str:
    """Another program holds the old generation's versioned edges file: moving it is refused."""
    held = [n for n in st._generation_entries(keep="")[1] if n.startswith("edges.")][0]
    real = R._move_entry

    def move(src, dst):
        if Path(src).name == held:
            raise PermissionError(13, "open in another program", str(src))
        return real(src, dst)

    monkeypatch.setattr(R, "_move_entry", move)
    return held


def _killed_before_run_json(monkeypatch, st: RegionStore, at_move: Optional[int] = None) -> dict:
    """The process dies during a segmentation, before run.json (no rollback runs); returns the journal."""
    real = R._move_entry
    calls = {"n": 0}

    def killed(src, dst):
        calls["n"] += 1
        if calls["n"] == at_move:
            raise _Kill()
        return real(src, dst)

    def die(self, uid, gen):
        raise _Kill()

    if at_move is None:
        monkeypatch.setattr(RA.AnnotationsStore, "make_fresh", die)
    else:
        monkeypatch.setattr(R, "_move_entry", killed)
    monkeypatch.setattr(RegionStore, "_undo_segment", lambda self, journal, lost=(): None)
    with pytest.raises(_Kill):
        st.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    RA.forget_store(st.folder)                                    # a new process: no shared state
    return json.loads((st.folder / R.JOURNAL_FILE).read_text())


def _all_read(st: RegionStore) -> None:
    st.read_labels()
    st.read_table()
    st.read_edges()


def test_open_reads_a_result_whose_old_file_another_program_holds(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    held = _hold_old_edges(monkeypatch, st)
    new = np.where(_cells() == 1, 7, _cells()).astype(np.uint32)
    res = st.segment(new, backend="cellpose_useg3d")
    assert res.warnings and (st.folder / R.JOURNAL_FILE).is_file()
    reader = RegionStore.open(tmp_path / "ws", "s1", "cells")      # still held: opens, never raises
    assert np.array_equal(reader.read_labels(), new)
    _all_read(reader)
    with pytest.raises(R.InterruptedSegmentError, match="open in another program") as err:
        reader.append_edit({"kind": "remove"})
    assert held in str(err.value)
    monkeypatch.undo()                                             # the program closed it
    reader.append_edit({"kind": "remove"})
    assert not (st.folder / R.JOURNAL_FILE).exists() and (st.stack_folder / ".trash").is_dir()


def test_open_reads_a_result_whose_trash_lost_a_copy(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    before = _snapshot(st)
    journal = _killed_before_run_json(monkeypatch, st)
    (st.stack_folder / journal["dest"] / "labels.tif").unlink()     # removed outside EpiCycle
    reader = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert np.array_equal(reader.read_labels(), before["labels"])
    _all_read(reader)
    with pytest.raises(R.InterruptedSegmentError, match="Repair") as err:
        reader.append_edit({"kind": "remove"})
    assert err.value.missing == ["labels.tif"] and err.value.repairable


def test_a_writer_that_passed_its_guard_before_a_segmentation_never_erases_the_old_stores(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    late = RegionStore.open(tmp_path / "ws", "s1", "cells")
    late._guard = lambda: None                                     # it passed the guard just before
    old_post = st._generation_entries(keep="")[1]
    _hold_old_edges(monkeypatch, st)
    res = st.segment(_cells(), backend="cellpose_useg3d")
    assert (st.folder / R.JOURNAL_FILE).is_file()
    with pytest.raises(R.InterruptedSegmentError):
        late.write_columns("identity", measure_identity(late.read_labels()), labels_write_id=res.write_id)
    with pytest.raises(R.InterruptedSegmentError):                 # a second segmentation waits too
        late.segment(_cells(), backend="cellpose_useg3d")
    monkeypatch.undo()
    dest = next((st.stack_folder / ".trash").iterdir())
    assert [n for n in old_post if not (st.folder / n).exists() and not (dest / n).exists()] == []
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert not (fresh.folder / R.JOURNAL_FILE).exists()
    assert all((dest / n).exists() for n in old_post)


def test_a_line_appended_while_a_segmentation_waits_to_be_undone_never_costs_the_old_log(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    edits_before = st.edits()
    late = RegionStore.open(tmp_path / "ws", "s1", "cells")
    late._guard = lambda: None
    _killed_before_run_json(monkeypatch, st)                       # edits.jsonl is in the trash
    with pytest.raises(R.InterruptedSegmentError):
        late.append_edit({"kind": "remove"})
    assert not (st.folder / "edits.jsonl").exists()
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")
    assert fresh.edits() == edits_before and not (fresh.folder / R.JOURNAL_FILE).exists()


def test_the_undo_refuses_when_a_file_is_both_in_the_folder_and_in_the_trash(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    journal = _killed_before_run_json(monkeypatch, st)
    dest = st.stack_folder / journal["dest"]
    (st.folder / "edits.jsonl").write_text("{}\n")                 # written meanwhile by someone
    with pytest.raises(R.InterruptedSegmentError, match="both") as err:
        st._undo_segment(journal)
    assert err.value.doubled == ["edits.jsonl"] and (dest / "edits.jsonl").is_file()
    assert (st.folder / R.JOURNAL_FILE).is_file()


def test_cleanup_never_runs_while_a_journal_is_left(tmp_path):
    st = _full_result(tmp_path)
    orphan = st.folder / "labels" / "0123456789abcdef.zarr"
    orphan.mkdir()
    RF.write_json_atomic(st.folder / R.JOURNAL_FILE, {"old_uid": None, "new_uid": "x", "dest": None})
    st._cleanup(_run_json(st))
    assert orphan.is_dir()


def test_an_edit_of_labels_replaced_since_is_refused(tmp_path):
    st = _seg(tmp_path)
    late = RegionStore.open(tmp_path / "ws", "s1", "cells")
    base = _lw(late)                                               # the labels the edit was made on
    st.segment(np.where(_cells() == 1, 7, _cells()).astype(np.uint32), backend="cellpose_useg3d")
    a = _cells()
    a[a == 1] = 0
    with pytest.raises(R.StaleLabelsError, match="edit"):
        late.write_labels(a, reason="remove", labels_write_id=base)
    assert set(np.unique(st.read_labels())) == {0, 2, 3, 7}
    b = a.copy()
    st.write_labels(b, reason="remove", labels_write_id=_lw(st))
    with pytest.raises(R.StaleLabelsError):                        # an edit within the generation too
        st.write_labels(_cells(), reason="paint", labels_write_id=base)


def test_repair_puts_back_a_result_whose_trash_was_emptied_by_hand(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    before = _snapshot(st)
    _killed_before_run_json(monkeypatch, st, at_move=3)            # two copies moved, then the crash
    shutil.rmtree(st.stack_folder / ".trash")                      # emptied in Explorer
    fresh = RegionStore.open(tmp_path / "ws", "s1", "cells")       # opens and reads
    assert np.array_equal(fresh.read_labels(), before["labels"])
    with pytest.raises(R.InterruptedSegmentError, match="Repair"):
        fresh.append_edit({"kind": "remove"})
    assert sorted(fresh.repair()) == ["cell_features.csv", "labels.tif"]
    assert not (fresh.folder / R.JOURNAL_FILE).exists()
    df = fresh.annotations.read()
    assert dict(zip(df["label"], df["qc_tier"])) == before["marks"]
    fresh.append_edit({"kind": "remove"})
    assert fresh.check_csv_mirror() is True                        # the lost copy is written again
    a = _cells()
    a[a == 2] = 0
    assert fresh.write_labels(a, reason="remove", labels_write_id=_lw(fresh)).write_id == _lw(fresh)
    assert fresh.check_outside_writes()["tiff"] is True


def test_repair_refuses_when_a_store_is_lost(tmp_path, monkeypatch):
    st = _full_result(tmp_path)
    journal = _killed_before_run_json(monkeypatch, st, at_move=3)
    table = [n for n in journal["post"] if n.endswith(".parquet")][0]
    (st.folder / table).unlink()                                   # a store removed outside EpiCycle
    with pytest.raises(R.InterruptedSegmentError, match="cannot be repaired") as err:
        st.repair()
    assert table in err.value.missing and not err.value.repairable
    assert (st.folder / R.JOURNAL_FILE).is_file()


def test_the_check_names_a_missing_tiff(tmp_path, caplog):
    st = _seg(tmp_path)
    (st.folder / "labels.tif").unlink()
    with caplog.at_level("WARNING", logger="packages.epicycle_io.regions"):
        assert st.check_outside_writes()["tiff"] is False
    assert any("labels.tif" in r.getMessage() and "missing" in r.getMessage() for r in caplog.records)
