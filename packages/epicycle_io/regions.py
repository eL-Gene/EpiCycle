"""The region store: one segmentation result per folder, ``{workspace}/regions/{stack_id}/{target}/``.

A *stack* is one image volume (a Step 1 patch, a whole tissue, a file); a *target* is one segmentation
result on it (``cells``, ``nuclei``, ...).  Step 4, the whole-tissue ingest, a native-3D import and the
notebooks all write the same folder, through this module only.  No Qt, no napari.

Public surface
--------------
``make_stack_id(name, taken)`` / ``make_target_id(kind, taken)``
    The default handle for a file stem or a result kind (rules in ``regions_ids``).
``ensure_stack(workspace, stack_id, ...)`` / ``read_stack(workspace, stack_id)`` / ``empty_trash(...)``
    The stack's ``stack.json``: display name, input ref, grid shape (set once), spacing, z orientation.
``RegionStore.open(workspace, stack_id, target, create=False)``
    The store of one target.  ``create=True`` makes the folder (refusing an existing or case-folded
    duplicate name, a bad handle, a folder holding files, a path past the Windows budget) before
    writing anything.  Opening completes or undoes a segmentation a crash interrupted.
``store.run()``
    A read-only view of ``run.json`` (:class:`RunView`): uid, generation, revision, write id,
    high-water mark, the measure and its column groups, ``stale_groups()``.
``store.segment(array, backend=..., ...)``
    One new segmentation of this target, in one call (:class:`LabelsWrite`).
``store.write_labels(array, reason=..., labels_write_id=...)``
    An edit of the labels it names (:class:`LabelsWrite`, or None when no voxel changed); an edit of
    labels replaced since raises :class:`StaleLabelsError`.
``store.read_labels(level=0)``
    Level 0 is the only labels source for any measurement; other levels are for drawing.
``store.write_measure([ColumnGroup(...), ...], edges=..., labels_write_id=...)``
    One Measure: every column group, the features table and the contact graph in one write.
    ``write_columns`` / ``write_edges`` write one part; ``read_table()`` / ``read_edges()`` read.
``store.annotations``
    The one :class:`AnnotationsStore` of this folder in this process (marks and tags; rules in
    ``regions_annotations``).
``store.append_edit(record)`` / ``store.edits()``
    ``edits.jsonl``, one line per labels edit (written by ``write_labels``) and other edit records.
``store.id_floor(session_max=0)`` / ``store.next_label_id(session_max=0)``
    The live id floor: no new id may be at or under it.
``store.repair()``
    After an interrupted segmentation whose trash lost its copies or log outside EpiCycle: put the
    result before it back without them (a lost store is refused).
``store.trash()``
    Delete this segmentation: the target folder and the pairings naming it move to ``.trash/``.
``catalogue_unit(column, spacing_known)`` / ``catalogue_units(spacing_known)``
    The store's unit of each catalogue column, measured with or without a spacing (``CATALOGUE_WORDS``
    holds the catalogue's own unit word of each feature).
``read_contract_json``, ``make_ref``, ``resolve_ref``, ``to_refs``, ``model_record``, ``fingerprint``,
``same_spacing``, ``measure_identity(labels, spacing)``.

The segmentation record (``run.json`` ``segmentation``): ``uid``, ``generation``, ``backend`` (one of
``BACKENDS``), ``backend_version``, ``model`` keyed by role (``{"lateral": ..., "axial": ...}`` for a
2D model pair, ``{"3d": ...}`` for a native-3D model; each a :func:`model_record`), ``settings``,
``input`` (its ``channel_kind`` says whether its channel numbers are Cellpose codes,
``"cellpose_code"``, or array indices, ``"index"``), ``source``, ``spacing_used``, ``versions`` and
``parent`` (``{target, segmentation_uid, labels_revision, labels_write_id}`` of the result it was
derived from, or None).  Every absolute path in it is stored as a ref.

What the store guarantees
-------------------------
* Safe writes: a temp file in the same folder, fsync, replace.  ``run.json`` is written once per
  write, after the stores it names and before the copies (``labels.tif``, ``cell_features.csv``,
  ``edges.csv``) are put in place; ``labels.tif`` carries the write id it copies and the other two
  are recorded by SHA-1 (:meth:`RegionStore.check_outside_writes`).  Labels are never rewritten in place: each write
  builds a new ``labels/{write_id}.zarr`` (and a new versioned table and edges file); the store of the
  write before is kept until the NEXT successful write; a newer store no ``run.json`` names (a crash)
  is reported by :meth:`RegionStore.orphans`, never adopted, and removed by the next successful write.
  A write interrupted at any step leaves the previous state readable; a copy that fails is reported,
  never fails the write.
* A re-segmentation keeps the old generation readable at every instant: only its copies and log move
  to the trash before ``run.json`` names the new labels, its stores after.  ``.segment.journal.json``
  records the moves: a crash before ``run.json`` is undone, one after it completed, on the next open or
  write.  While neither can be done the result opens and reads as it is, every write (checked again
  under the folder's lock) raises :class:`InterruptedSegmentError` naming the held or the lost files,
  no sweep runs, and ``empty_trash`` keeps what the journal names.
* Lock order: the stack's lock, then the folder's, then a marks file's (``path_lock``).
* One writer at a time: every read-modify-write of ``run.json`` holds the folder's ``.write.lock``
  (``filelock``), in one process or several.  No lock and no write ever makes a folder that is gone.
* Counters only grow: the labels revision (+1 per labels write, across generations), the id
  high-water mark, the generation (continuing past ``.trash/`` and the set-aside marks files).
* Ids: uint32 on disk, 0 is background, ids from 1 to 2**31 - 1.  Within one segmentation an edit may
  not hand out an id at or under the floor (the high-water mark or the highest annotated id, orphans
  included): such ids are renumbered above it at the write (and the map returned); a Reset, which
  brings back the segmenter's own ids, is exempt.
* A labels edit that removes whole objects only keeps the measure current: the same write drops their
  rows and edges and records them; any other edit makes every column group stale.  A Measure names the
  labels write it read; one measured on labels replaced since is refused.
* Staleness is decided by revisions, write ids and segmentation uids stored inside the folder, never
  by a file's modification time, so a copied workspace answers the same.
* The forward guard: a newer (or not whole-number) ``schema_version`` in ``regions.json``,
  ``stack.json`` or ``run.json`` makes the result read-only; every write raises :class:`ReadOnlyError`
  and nothing is written, renamed or quarantined.  The same holds for the marks.

Owner rulings this module follows (each one is a named constant or one function, so a different
ruling changes one place)
-----------------------------------------------------------------------------------------------
* Results live in a step-neutral ``regions/`` folder (``REGIONS_DIRNAME``), not under one step.
* Staleness by counters, write ids and uids; inputs outside the region by size + head/tail SHA-1
  (``fingerprint``); zarr chunk hashes are not computed.
* ``labels.tif`` is an export copy written up to 4 GiB of level-0 data (``TIFF_COPY_LIMIT_BYTES``);
  above it the zarr is the only labels file (an older copy is removed).  No reader takes labels from
  the TIFF.
* Marks and tags are written at once and merged per cell, held (kept, never dropped) when another
  program has the file open (``AnnotationsStore.set`` / ``queue`` / ``flush``).
* A re-segmentation sets the marks aside and never re-attaches them; only a set-aside file whose uid is
  still the current one (the run never happened) is renamed back (``restore_set_aside``).
* The marks file of a new generation is made BEFORE ``run.json`` names its uid, and a first mark
  whose uid ``run.json`` names may make a missing one, so a crash between the two loses no marks.
* The backend words ``native3d`` and ``derive`` are accepted (``BACKENDS``); nothing is built for
  their routes here.

Not built here (later bricks): geometry, stack-level tables, pairings (only moved by ``trash``),
``stack_facts.csv`` / ``tag_columns.json`` (their merge reuses the annotations rule), meshes,
``provenance.csv`` writing, the tile-scope widening rule, Finalize's ``review`` record, the migration
writers, listing stacks and targets, a change signature for a counts worker, the table joined with
the marks, a workspace-wide ``workspace.lock``, and the flushes of pending marks at close, shutdown
and Browse (the controller's).
"""

from __future__ import annotations

import copy
import io
import contextlib
import json
import logging
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from . import regions_files as _files
from . import regions_ids as _ids
from .regions_annotations import (
    HELD,
    REFUSED,
    AnnotationsStore,
    CellChange,
    WriteResult,
    forget_store,
    path_lock,
    shared_store,
)
from .regions_files import (
    MAX_LABEL_ID,
    CorruptFileError,
    FolderGoneError,
    HeldWriteError,
    LockBusyError,
    NewerSchemaError,
    ReadOnlyError,
    RegionsError,
    fingerprint,
    make_ref,
    model_record,
    read_contract_json,
    resolve_ref,
    same_spacing,
    to_refs,
)
from .regions_ids import (
    InvalidHandleError,
    PathBudgetError,
    make_stack_id,
    make_target_id,
    validate_handle,
)

logger = logging.getLogger(__name__)

REGIONS_DIRNAME = "regions"
TRASH_DIRNAME = ".trash"
RUN_FILE = "run.json"
STACK_FILE = "stack.json"
REGIONS_FILE = "regions.json"
EDITS_FILE = "edits.jsonl"
EDGES_FILE = "edges.csv"
TIFF_FILE = "labels.tif"
CSV_MIRROR = "cell_features.csv"
JOURNAL_FILE = ".segment.journal.json"

SCHEMA_VERSION = 1
TIFF_COPY_LIMIT_BYTES = 4 * 1024 ** 3
BIGTIFF_OVER_BYTES = 2 * 1024 ** 3
MAX_LEVELS = 8
MIN_LEVEL_EDGE = 256

BACKENDS = ("cellpose_useg3d", "scaledseg", "native3d", "derive", "step3_run", "reconcile", "import")
SEGMENT = "segment"
#: the kinds of a labels edit; ``edit`` is a Save that mixes several kinds (a list of kinds also works)
EDIT_KINDS = ("remove", "border", "merge", "split", "paint", "smooth", "reshape", "reset", "edit", "migration")
#: edits that may bring back ids at or under the floor (Reset restores the segmenter's own ids)
FLOOR_EXEMPT = ("reset",)
#: the unit words of a column.  ``um2/1`` and ``voxel2/1`` are an area per fraction (a taper);
#: ``1/um`` and ``1/voxel`` a count or a dimensionless change per length.  Another word is accepted
#: with a warning and recorded as written.
UNITS = frozenset({"um", "um2", "um3", "voxel", "voxel2", "voxel3", "1", "a.u.", "deg", "count", "nats",
                   "1/um", "1/voxel", "um2/1", "voxel2/1"})
PARENT_KEYS = ("target", "segmentation_uid", "labels_revision", "labels_write_id")

IDENTITY_DTYPES: Dict[str, str] = {
    "label": "int64",
    "centroid_z_vox": "float64", "centroid_y_vox": "float64", "centroid_x_vox": "float64",
    "centroid_z_um": "float64", "centroid_y_um": "float64", "centroid_x_um": "float64",
    "volume_vox": "int64", "volume_um3": "float64",
    "bbox_z0": "int64", "bbox_y0": "int64", "bbox_x0": "int64",
    "bbox_z1": "int64", "bbox_y1": "int64", "bbox_x1": "int64",
    "is_border_cell": "Int8",
}
IDENTITY_UNITS: Dict[str, str] = {
    **{f"centroid_{a}_vox": "voxel" for a in "zyx"},
    **{f"centroid_{a}_um": "um" for a in "zyx"},
    "volume_vox": "voxel3", "volume_um3": "um3",
    **{f"bbox_{a}{e}": "voxel" for a in "zyx" for e in "01"},
    "is_border_cell": "1",
}
#: the identity columns that only say where a cell is and how big it is in voxels and µm (14):
#: written beside the features, never offered as features themselves
BOOKKEEPING_COLUMNS = frozenset(IDENTITY_DTYPES) - {"label", "is_border_cell"}
FORBIDDEN_COLUMNS = frozenset({"qc_tier", "label_status", "target"})
FORBIDDEN_PREFIXES = ("meta_",)
GROUP_PATTERN = re.compile(
    r"^(identity|contact_graph|(catalogue|depth|landmark|inside|profile|line|tile):[A-Za-z0-9_.-]+)$")
_TABLE_FILE = re.compile(r"^cell_features\.([0-9a-f]{32})\.parquet$")
_EDGES_FILE = re.compile(r"^edges\.([0-9a-f]{32})\.csv$")
_TRASH_GEN = re.compile(r"^(.+)-gen(\d+)-[0-9A-Za-z]+$")
_UNSET = object()


def _size_text(n: int) -> str:
    for unit, size in (("GiB", 1024 ** 3), ("MiB", 1024 ** 2), ("KiB", 1024)):
        if n >= size:
            v = n / size
            return f"{v:g} {unit}"
    return f"{n} bytes"


#: every feature of the catalogue (``docs/research/FEATURE_CATALOG.csv``) with its catalogue unit word; a
#: test holds this table to the catalogue row for row
CATALOGUE_WORDS: Dict[str, str] = {
    **dict.fromkeys(("area", "area_filled", "equivalent_diameter", "bbox_volume", "z_span", "axis_major_length",
                     "axis_minor_length", "skeleton_length", "nearest_neighbor_distance", "nn_birth_median",
                     "nn_birth_std", "nn_accumulation_knee"), "voxels"),
    **dict.fromkeys(("surface_area", "basal_area", "apical_area"), "voxels^2"),
    "cross_section_taper": "voxels^2/fraction",
    **dict.fromkeys(("prob_edge_gradient", "prob_edge_gradient_std"), "dimensionless_per_voxel"),
    "nn_accumulation_rate": "neighbours/voxel",
    "major_axis_z_angle": "degrees",
    **dict.fromkeys(("prob_boundary_entropy", "prob_mask_entropy"), "nats"),
    **dict.fromkeys(("prob_mean", "prob_p10", "prob_std", "prob_boundary_mean", "prob_interior_mean"),
                    "dimensionless_0_1"),
    **dict.fromkeys(("euler_number", "skeleton_branches", "skeleton_nodes", "neighbor_count", "nn_count_r1",
                     "nn_count_r3", "basal_neighbor_count", "apical_neighbor_count"), "integer"),
    **dict.fromkeys(("intensity_mean", "intensity_std", "intensity_min", "intensity_max", "boundary_intensity_mean",
                     "interior_intensity_mean", "z_intensity_variation", "<channel>_intensity_mean",
                     "<channel>_intensity_median", "<channel>_intensity_std", "<channel>_intensity_min",
                     "<channel>_intensity_max", "<channel>_intensity_sum", "<channel>_boundary_intensity_mean",
                     "<channel>_interior_intensity_mean", "<channel>_z_intensity_variation"), "intensity_units"),
    **dict.fromkeys(("extent", "sphericity", "aspect_ratio", "compactness", "discrete_compactness", "z_elongation",
                     "xy_elongation", "fill_ratio", "ellipsoid_solidity", "inertia_elongation", "inertia_flatness",
                     "true_sphericity", "roughness", "solidity", "apical_basal_area_ratio",
                     "max_cross_section_z_relative", "cross_section_bulge", "boundary_interior_ratio",
                     "<channel>_intensity_cv", "<channel>_boundary_interior_ratio", "max_contact_fraction",
                     "background_fraction", "mean_neighbor_size_ratio", "neighbor_size_cv",
                     "contact_weighted_neighbor_size_ratio", "neighbor_z_turnover", "neighbor_persistence_ratio",
                     "prob_boundary_drop", "prob_weighted_volume", "prob_soft_hard_ratio", "qc_score",
                     "merge_signal", "fragment_signal", "boundary_confidence", "shape_abnormality"),
                    "dimensionless"),
}
#: the columns the feature code measures in physical units when it is given a spacing (every other
#: column of a voxel word stays in voxels whatever the spacing: its code never sees one).  The
#: catalogue word ``voxels`` covers volumes, lengths and unscaled distances alike, so the unit is
#: decided per column, never per word.
_SCALED_VOLUMES = frozenset({"area", "area_filled", "bbox_volume"})
_SCALED_LENGTHS = frozenset({"equivalent_diameter", "z_span", "axis_major_length", "axis_minor_length"})
_SCALED_AREAS = frozenset({"surface_area"})
_WORD_UNITS = {"voxels": "voxel", "voxels^2": "voxel2", "voxels^2/fraction": "voxel2/1",
               "dimensionless_per_voxel": "1/voxel", "neighbours/voxel": "1/voxel", "dimensionless": "1",
               "dimensionless_0_1": "1", "integer": "1", "intensity_units": "a.u.", "degrees": "deg", "nats": "nats"}


def catalogue_unit(column: str, spacing_known: bool) -> Optional[str]:
    """The store unit of one catalogue column (``<channel>_...`` columns match by their suffix), or None
    for a column the catalogue does not hold."""
    feature = column
    if column not in CATALOGUE_WORDS:
        feature = next((f for f in CATALOGUE_WORDS if f.startswith("<channel>_") and column.endswith(f[9:])
                        and len(column) > len(f) - 9), None)
        if feature is None:
            return None
    if spacing_known:
        if feature in _SCALED_VOLUMES:
            return "um3"
        if feature in _SCALED_LENGTHS:
            return "um"
        if feature in _SCALED_AREAS:
            return "um2"
    elif feature in _SCALED_VOLUMES:
        return "voxel3"
    return _WORD_UNITS[CATALOGUE_WORDS[feature]]


def catalogue_units(spacing_known: bool) -> Dict[str, str]:
    """The store unit of every catalogue column, measured with (``True``) or without a spacing."""
    return {f: catalogue_unit(f, spacing_known) for f in CATALOGUE_WORDS}


class TargetExistsError(RegionsError):
    """A target of that name already exists in the stack (or its folder holds files)."""


class TargetNotFoundError(RegionsError):
    """No target of that name (with a ``run.json``) exists."""


class IncompleteWriteError(RegionsError):
    """``run.json`` names a store that is not on disk (a crash, or a deletion outside EpiCycle)."""


class InterruptedSegmentError(RegionsError):
    """A segmentation was interrupted and could not be completed or undone yet; nothing was written.
    ``missing`` names the files found neither in the folder nor in the trash, ``doubled`` those found in
    both; ``repairable`` says whether :meth:`RegionStore.repair` can put the result back."""

    def __init__(self, message: str, *, missing: Sequence[str] = (), doubled: Sequence[str] = (),
                 repairable: bool = False) -> None:
        super().__init__(message)
        self.missing, self.doubled, self.repairable = list(missing), list(doubled), repairable


class StaleLabelsError(RegionsError):
    """A Measure read labels that have been replaced since; nothing was written."""


@dataclass
class LabelsWrite:
    """What one labels write did.  ``measure_current`` says whether the features table still describes the
    labels; ``warnings`` lists the copies (and the trash moves) that could not be done (the write itself
    stands).

    ``id_map`` holds the ids renumbered above the floor (old -> new).  WHEN IT IS NOT EMPTY THE CALLER'S
    ARRAY STILL HOLDS THE OLD IDS: apply the map to it (or read the labels again) before the next save,
    or that save renumbers them once more and logs a second set of new ids."""

    write_id: str
    labels_revision: int
    ids_retired: List[int] = field(default_factory=list)
    ids_added: List[int] = field(default_factory=list)
    ids_changed: List[int] = field(default_factory=list)
    id_map: Dict[int, int] = field(default_factory=dict)
    removal_only: bool = False
    measure_current: bool = False
    generation: Optional[int] = None
    segmentation_uid: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class ColumnGroup:
    """One column group of a Measure: ``name`` (``identity``, ``catalogue:<set>``, ...), a dataframe of
    ``label`` plus the group's columns, a unit per column, and the record of how it was measured.
    ``spacing`` left out means the stack's spacing; give ``None`` for a group measured without one."""

    name: str
    dataframe: pd.DataFrame
    units: Optional[Dict[str, str]] = None
    params: Optional[dict] = None
    channels: Any = None
    spacing: Any = _UNSET
    z_orientation: Optional[str] = None
    geometry_items: Optional[dict] = None
    inputs: Optional[dict] = None
    scope: Optional[dict] = None
    vectors: Optional[dict] = None
    versions: Optional[dict] = None


@dataclass
class MeasureWrite:
    """What one Measure wrote: the table's write id, the groups, the rows and the edges."""

    write_id: str
    groups: List[str]
    n_rows: int
    n_edges: Optional[int] = None
    warnings: List[str] = field(default_factory=list)


# =========================================================================== step functions
# Each one writes one kind of file.  They are module functions so a test can stand in for any one
# of them and check that an interruption there leaves the previous state readable.

def _write_run_json(path: Path, payload: dict) -> None:
    _files.write_json_atomic(path, payload)


def _append_jsonl(path: Path, record: dict) -> None:
    """Append one line; a last line a crash left without its newline is ended first."""
    _files.assert_no_absolute_paths(record, where=path.name)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with open(path, "a+b") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.seek(0, os.SEEK_END)
                f.write(b"\n")
        f.seek(0, os.SEEK_END)
        f.write(line.encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())


def _fsync_tree(root: Path) -> None:
    for p in root.rglob("*"):
        if p.is_file():
            with open(p, "r+b") as f:
                os.fsync(f.fileno())


def _move_entry(src: Path, dst: Path) -> None:
    """Move one file or folder (through the long-path form on Windows)."""
    _files.replace_with_retry(_files.long_path(src), _files.long_path(dst))


def _write_pyramid(path: Path, array: np.ndarray, spacing_zyx, attrs: dict) -> List[dict]:
    """Write ``array`` as a new OME-NGFF 0.4 multiscale zarr (v2, ``/`` chunk keys) at ``path``.

    Level k+1 is level k picked with a stride of 2 on Y and X, and on Z only when the level's Z spacing
    is no coarser than its Y spacing (1 / 1 / 1 when the spacing is unknown); it stops when the next
    level's larger of Y and X would be under 256, or at 8 levels.  A strided pick, never a majority
    vote: a vote erases thin objects and a pick never invents an id.  The ``labels`` folder must exist.
    """
    import zarr
    from numcodecs import Blosc

    if not path.parent.is_dir():
        raise FolderGoneError(f"{path.parent} is no longer there; the labels were not written.")
    store = zarr.DirectoryStore(str(path), dimension_separator="/")
    root = zarr.open_group(store=store, mode="w-")
    comp = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    sp = [float(v) for v in spacing_zyx] if spacing_zyx else [1.0, 1.0, 1.0]
    levels: List[dict] = []
    cur, f = array, [1, 1, 1]
    for k in range(MAX_LEVELS):
        z, y, x = cur.shape
        root.create_dataset(str(k), data=cur, chunks=(min(z, 16), min(y, 256), min(x, 256)), dtype="uint32",
                            compressor=comp, overwrite=False)
        levels.append({"path": str(k), "factor_zyx": list(f)})
        if max((y + 1) // 2, (x + 1) // 2) < MIN_LEVEL_EDGE:
            break
        halve_z = sp[0] * f[0] <= sp[1] * f[1]
        cur = cur[::2 if halve_z else 1, ::2, ::2]
        f = [f[0] * (2 if halve_z else 1), f[1] * 2, f[2] * 2]
    axes = [{"name": n, "type": "space", **({"unit": "micrometer"} if spacing_zyx else {})} for n in "zyx"]
    datasets = [{"path": lv["path"], "coordinateTransformations": [
        {"type": "scale", "scale": [sp[i] * lv["factor_zyx"][i] if spacing_zyx else float(lv["factor_zyx"][i])
                                    for i in range(3)]}]} for lv in levels]
    root.attrs["multiscales"] = [{"version": "0.4", "name": "labels", "axes": axes, "datasets": datasets}]
    root.attrs["epicycle"] = dict(attrs)
    _fsync_tree(path)
    return levels


def _read_zarr_level(path: Path, level: int) -> np.ndarray:
    import zarr

    g = zarr.open_group(str(path), mode="r")
    if str(level) not in g:
        raise RegionsError(f"The labels store has no level {level}.")
    return np.asarray(g[str(level)][:])


def _write_tiff_copy(path: Path, array: np.ndarray, write_id: str) -> tuple:
    """Write the ``labels.tif`` copy to a temp file beside it (before ``run.json``, so its size is known);
    returns the temp path and the size.  :func:`_place_copy` puts it in place after ``run.json``."""
    import tempfile

    import tifffile

    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        tifffile.imwrite(tmp, array, bigtiff=array.nbytes > BIGTIFF_OVER_BYTES, photometric="minisblack",
                         description=f"epicycle write_id={write_id}", metadata=None)
        with open(tmp, "r+b") as f:
            os.fsync(f.fileno())
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return tmp, os.path.getsize(tmp)


def _place_copy(tmp: str, path: Path) -> None:
    """Put a copy written before ``run.json`` in place (after it)."""
    _files.replace_with_retry(tmp, str(path))


def _read_tiff_write_id(path: Path) -> Optional[str]:
    import tifffile

    with tifffile.TiffFile(str(path)) as tf:
        desc = tf.pages[0].description or ""
    m = re.search(r"epicycle write_id=([0-9a-f]+)", desc)
    return m.group(1) if m else None


def _table_bytes(df: pd.DataFrame, write_id: str) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"epicycle_write_id"] = write_id.encode()
    table = table.replace_schema_metadata(meta)
    buf = io.BytesIO()
    pq.write_table(table, buf)
    return buf.getvalue()


def _csv_bytes(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def _write_table_file(folder: Path, df: pd.DataFrame, write_id: str) -> tuple:
    """The versioned reference table ``cell_features.{write_id}.parquet``."""
    name = f"cell_features.{write_id}.parquet"
    data = _table_bytes(df, write_id)
    _files.write_bytes_atomic(folder / name, data)
    return name, len(data)


def _write_edges_file(path: Path, data: bytes) -> None:
    _files.write_bytes_atomic(path, data)


def _copy_matches(path: Path, sha1: Optional[str]) -> bool:
    try:
        return bool(sha1) and _files.sha1_bytes(path.read_bytes()) == sha1
    except OSError:
        return False


def _write_copy(path: Path, data: bytes) -> None:
    """A copy written after ``run.json`` (the CSV mirror of the table, ``edges.csv``)."""
    _files.write_bytes_atomic(path, data)


# =========================================================================== spacing and identity

def _spacing_zyx(spacing) -> Optional[List[float]]:
    """Three positive numbers from a spacing record ``{"zyx": [...]}`` or a 3-sequence (else None)."""
    if spacing is None:
        return None
    if isinstance(spacing, dict):
        spacing = spacing.get("zyx")
        if spacing is None:
            return None
    return _files._positive(spacing)


def _spacing_record(spacing) -> Optional[dict]:
    """The one shape a spacing is stored in: ``{"zyx": [z, y, x], ...}`` (a record's other keys,
    such as its source, are kept) or None."""
    zyx = _spacing_zyx(spacing)
    if zyx is None:
        return None
    rec = dict(spacing) if isinstance(spacing, dict) else {}
    rec["zyx"] = zyx
    return rec


def measure_identity(labels: np.ndarray, spacing_zyx: Any = None) -> pd.DataFrame:
    """The identity column group of every id in ``labels`` (level 0): voxel centroids (mean index,
    voxel centres at integers), the same in µm, voxel count and µm³, the half-open bounding box, and
    whether the object touches a face of the volume.  ``spacing_zyx`` is a spacing record
    (``{"zyx": [...]}``, as ``stack.json`` holds it) or three numbers; µm columns are NaN when it is
    unknown.  (It holds the index of every foreground voxel at once; a whole-tissue volume is measured
    by its own engine, not here.)"""
    arr = np.asarray(labels)
    shape = arr.shape
    flat = arr.ravel()
    fg = np.flatnonzero(flat)
    ids = flat[fg].astype(np.int64)
    cols: Dict[str, Any] = {c: np.array([], dtype=d if d != "Int8" else "int8") for c, d in IDENTITY_DTYPES.items()}
    if len(ids):
        order = np.argsort(ids, kind="stable")
        sids = ids[order]
        starts = np.flatnonzero(np.r_[True, sids[1:] != sids[:-1]])
        uniq = sids[starts]
        counts = np.diff(np.r_[starts, len(sids)])
        coords = np.unravel_index(fg[order], shape)
        cols["label"] = uniq
        cols["volume_vox"] = counts.astype(np.int64)
        for axis, name in enumerate("zyx"):
            c = coords[axis].astype(np.int64)
            cols[f"centroid_{name}_vox"] = np.add.reduceat(c, starts) / counts
            cols[f"bbox_{name}0"] = np.minimum.reduceat(c, starts)
            cols[f"bbox_{name}1"] = np.maximum.reduceat(c, starts) + 1
        sp = _spacing_zyx(spacing_zyx)
        for axis, name in enumerate("zyx"):
            cols[f"centroid_{name}_um"] = (cols[f"centroid_{name}_vox"] * sp[axis] if sp
                                           else np.full(len(uniq), np.nan))
        cols["volume_um3"] = counts * (sp[0] * sp[1] * sp[2]) if sp else np.full(len(uniq), np.nan)
        border = ((cols["bbox_z0"] == 0) | (cols["bbox_y0"] == 0) | (cols["bbox_x0"] == 0)
                  | (cols["bbox_z1"] == shape[0]) | (cols["bbox_y1"] == shape[1]) | (cols["bbox_x1"] == shape[2]))
        cols["is_border_cell"] = border.astype(np.int8)
    df = pd.DataFrame({c: cols[c] for c in IDENTITY_DTYPES})
    return _coerce_identity(df)


def _coerce_identity(df: pd.DataFrame) -> pd.DataFrame:
    for c, d in IDENTITY_DTYPES.items():
        if c not in df.columns:
            continue
        try:
            df[c] = df[c].astype(d)
        except (TypeError, ValueError):
            if d == "int64":
                df[c] = df[c].astype("float64")       # a row another group added has no identity yet
    return df


# =========================================================================== regions.json, stack.json

def _regions_dir(workspace) -> Path:
    return Path(workspace) / REGIONS_DIRNAME


def _guard_file(path: Path) -> Optional[str]:
    """The read-only reason for one contract file (None when it is absent or current)."""
    if not path.is_file():
        return None
    try:
        read_contract_json(path)
    except NewerSchemaError as exc:
        return str(exc)
    return None


def ensure_regions(workspace) -> dict:
    """``regions/regions.json``: made once, with a new ``workspace_uid``; read as it is afterwards."""
    root = _regions_dir(workspace)
    path = root / REGIONS_FILE
    if path.is_file():
        return read_contract_json(path)
    root.mkdir(parents=True, exist_ok=True)
    with _files.write_lock(root):
        if path.is_file():
            return read_contract_json(path)
        payload = {"schema": "epicycle.regions", "schema_version": SCHEMA_VERSION,
                   "workspace_uid": uuid.uuid4().hex, "created_at": _files.utc_now()}
        _files.write_json_atomic(path, payload)
        return payload


def _child_dirs(folder: Path) -> List[str]:
    if not folder.is_dir():
        return []
    return [p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")]


def read_stack(workspace, stack_id: str) -> dict:
    """The stack's ``stack.json`` (raises the forward guard on a newer version)."""
    return read_contract_json(_regions_dir(workspace) / stack_id / STACK_FILE)


def ensure_stack(workspace, stack_id: str, *, display_name: Optional[str] = None, input: Optional[dict] = None,
                 shape_zyx: Optional[Sequence[int]] = None, spacing: Optional[dict] = None,
                 z_orientation: Optional[str] = None) -> dict:
    """Make the stack folder and its ``stack.json`` (or update the fields given); return the record.

    The id is checked against the handle rules and against the other stack folders, ignoring case.
    The grid shape is set once (by the first labels); a different shape is refused.
    """
    validate_handle(stack_id, what="stack id")
    _ids.check_path_budget(workspace, stack_id)
    root = _regions_dir(workspace)
    reason = _guard_file(root / REGIONS_FILE)
    if reason:
        raise ReadOnlyError(reason)
    ensure_regions(workspace)
    folder = root / stack_id
    with _files.write_lock(root):
        names = _child_dirs(root)
        if stack_id not in names:
            validate_handle(stack_id, taken=names, what="stack id")
        folder.mkdir(exist_ok=True)
    with _files.write_lock(folder):
        path = folder / STACK_FILE
        now = _files.utc_now()
        if path.is_file():
            rec = read_contract_json(path)
        else:
            rec = {"schema": "epicycle.region_stack", "schema_version": SCHEMA_VERSION, "stack_id": stack_id,
                   "display_name": stack_id, "created_at": now, "updated_at": now, "input": None,
                   "grid": {"shape_zyx": None, "origin_in_source_zyx": None}, "spacing": None,
                   "z_orientation": None}
        before = copy.deepcopy(rec)
        if display_name is not None:
            rec["display_name"] = display_name
        if input is not None:
            rec["input"] = input
        if shape_zyx is not None:
            shape = [int(v) for v in shape_zyx]
            grid = (rec.get("grid") or {}).get("shape_zyx")
            if grid is not None and [int(v) for v in grid] != shape:
                raise RegionsError(f"The stack {stack_id} is {list(grid)} voxels (z, y, x); its grid is set by its "
                                   f"first labels and never changes (asked for {shape}).")
            rec.setdefault("grid", {})["shape_zyx"] = shape
        if spacing is not None:
            rec["spacing"] = spacing
        if z_orientation is not None:
            rec["z_orientation"] = z_orientation
        if rec != before or not path.is_file():
            rec["updated_at"] = now
            _files.write_json_atomic(path, rec)
        return rec


def _journal_dests(stack_folder: Path) -> set:
    """The trash entries an interrupted segmentation's journal still names (never erased)."""
    out = set()
    if not stack_folder.is_dir():
        return out
    for child in stack_folder.iterdir():
        jp = child / JOURNAL_FILE
        if child.is_dir() and jp.is_file():
            try:
                dest = json.loads(jp.read_text(encoding="utf-8")).get("dest")
            except (OSError, ValueError):
                continue
            if dest:
                out.add(Path(dest).name.casefold())
    return out


def empty_trash(workspace, stack_id: str) -> int:
    """Erase everything in the stack's ``.trash/`` (the user's explicit choice) except what an interrupted
    segmentation's journal still names; returns the count erased."""
    folder = _regions_dir(workspace) / stack_id
    trash = folder / TRASH_DIRNAME
    if not trash.is_dir():
        return 0
    n = 0
    with _files.write_lock(folder):
        keep = _journal_dests(folder)
        for p in sorted(trash.iterdir()):
            if p.name.casefold() in keep:
                logger.warning("%s in the trash of %s is kept: an interrupted segmentation still needs it.",
                               p.name, stack_id)
                continue
            target = _files.long_path(p)
            if p.is_dir():
                shutil.rmtree(target)
            else:
                os.unlink(target)
            n += 1
    return n


# =========================================================================== the read-only view

class RunView:
    """A read-only view of one ``run.json`` (``raw`` is a private copy)."""

    def __init__(self, raw: dict) -> None:
        self.raw = raw

    @property
    def segmentation(self) -> Optional[dict]:
        return self.raw.get("segmentation")

    @property
    def segmentation_uid(self) -> Optional[str]:
        return (self.segmentation or {}).get("uid")

    @property
    def generation(self) -> Optional[int]:
        return (self.segmentation or {}).get("generation")

    @property
    def labels(self) -> dict:
        return self.raw.get("labels") or {}

    @property
    def labels_revision(self) -> int:
        return int(self.labels.get("revision") or 0)

    @property
    def labels_write_id(self) -> Optional[str]:
        return self.labels.get("write_id")

    @property
    def label_high_water(self) -> int:
        return int(self.labels.get("label_high_water") or 0)

    @property
    def shape_zyx(self) -> Optional[list]:
        return self.labels.get("shape_zyx")

    @property
    def measure(self) -> Optional[dict]:
        return self.raw.get("measure")

    def group_write_ids(self) -> Dict[str, str]:
        return {g: v.get("write_id") for g, v in ((self.measure or {}).get("groups") or {}).items()}

    def stale_groups(self, stack_spacing: Any = _UNSET) -> List[str]:
        """The column groups that are stale: measured on another labels revision, or (when
        ``stack_spacing`` is given) at a spacing other than the stack's.  Never reads an mtime."""
        m = self.measure
        if not m:
            return []
        out = []
        for name, g in (m.get("groups") or {}).items():
            if m.get("labels_revision") != self.labels_revision:
                out.append(name)
            elif stack_spacing is not _UNSET and not same_spacing(g.get("spacing"), stack_spacing):
                out.append(name)
        return out


def _annotation_callbacks(workspace: Path, stack_folder: Path, folder: Path) -> dict:
    """The callbacks of a folder's shared marks store.  They read the files each time and hold no
    store object, so every opening of the result shares them."""
    run_path = folder / RUN_FILE

    def _run() -> dict:
        try:
            return json.loads(run_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}

    def run_uid():
        return (_run().get("segmentation") or {}).get("uid")

    def run_generation():
        return (_run().get("segmentation") or {}).get("generation")

    def reserved_columns():
        raw = _run()
        out = set()
        for g in ((raw.get("measure") or {}).get("groups") or {}).values():
            out.update(g.get("columns") or [])
        out.update((raw.get("provenance") or {}).get("columns") or [])
        return sorted(out)

    def read_only():
        if not run_path.is_file():
            return f"{stack_folder.name}/{folder.name} is gone (it was moved to the trash)."
        for path in (_regions_dir(workspace) / REGIONS_FILE, stack_folder / STACK_FILE, run_path):
            reason = _guard_file(path)
            if reason:
                return reason
        return None

    return {"run_uid": run_uid, "run_generation": run_generation, "reserved_columns": reserved_columns,
            "read_only": read_only}


# =========================================================================== the store

class RegionStore:
    """The store of one target folder.  Build it with :meth:`open`."""

    def __init__(self, workspace, stack_id: str, target: str, *, lock_timeout: float = 60.0) -> None:
        self.workspace = Path(workspace).absolute()
        self.stack_id = stack_id
        self.target = target
        self.stack_folder = _regions_dir(workspace) / stack_id
        self.folder = self.stack_folder / target
        self.lock_timeout = lock_timeout
        self._closed = False
        self._ids_cache: tuple = (None, None)

    def __repr__(self) -> str:
        return f"RegionStore({self.stack_id}/{self.target})"

    # ------------------------------------------------------------------ open

    @classmethod
    def open(cls, workspace, stack_id: str, target: str, create: bool = False, *, kind: Optional[str] = None,
             display_name: Optional[str] = None, lock_timeout: float = 60.0) -> "RegionStore":
        """The store of ``regions/{stack_id}/{target}/``.

        ``create=False``: the target must exist (raises :class:`TargetNotFoundError`); a segmentation a
        crash interrupted is completed or undone first.  ``create=True``: make it; refuses an existing
        name (:class:`TargetExistsError`), a name that differs only in case from another, a bad or
        reserved handle (:class:`InvalidHandleError`), a folder that holds anything but the lock file,
        and a path past the budget (:class:`PathBudgetError`), all before anything is written.
        """
        validate_handle(stack_id, what="stack id")
        validate_handle(target, what="target")
        ws = Path(workspace)
        store = cls(ws, stack_id, target, lock_timeout=lock_timeout)
        if create:
            _ids.check_path_budget(ws, stack_id, target)
            ensure_stack(ws, stack_id)
            reason = _guard_file(store.stack_folder / STACK_FILE)
            if reason:
                raise ReadOnlyError(reason)
            with _files.write_lock(store.stack_folder, lock_timeout):
                names = [n for n in _child_dirs(store.stack_folder) if not _ids.is_reserved(n)]
                if target in names and (store.folder / RUN_FILE).is_file():
                    raise TargetExistsError(f"{stack_id} already has a result named {target!r}.")
                if target not in names:
                    validate_handle(target, taken=names, what="target")
                if store.folder.is_dir():
                    extra = sorted(p.name for p in store.folder.iterdir() if p.name != _files.LOCK_NAME)
                    if extra:
                        raise TargetExistsError(
                            f"The folder of {stack_id}/{target} holds files ({', '.join(extra[:5])}) but no "
                            "run.json; it is left as found.  Choose another name, or move those files away.")
                store.folder.mkdir(exist_ok=True)
                now = _files.utc_now()
                _write_run_json(store.folder / RUN_FILE, {
                    "schema": "epicycle.region_target", "schema_version": SCHEMA_VERSION,
                    "stack_id": stack_id, "target": target, "display_name": display_name or target,
                    "kind": kind or target, "created_at": now, "updated_at": now,
                    "segmentation": None, "labels": None, "measure": None, "edges": None,
                    "provenance": None, "meshes": None, "review": None,
                })
            return store
        if stack_id not in _child_dirs(store.stack_folder.parent) or target not in _child_dirs(store.stack_folder):
            raise TargetNotFoundError(f"There is no result {stack_id}/{target} in this workspace.")
        if not (store.folder / RUN_FILE).is_file():
            raise TargetNotFoundError(f"{stack_id}/{target} has no run.json (an interrupted start).")
        store._recover(blocking=False)
        return store

    def _recover(self, blocking: bool = True) -> None:
        """Complete or undo a segmentation a crash interrupted (``.segment.journal.json``).  ``run.json`` is
        the commit point: when it already names the new uid, the old generation's stores still in the
        folder move on to the trash; otherwise the moved copies come back and the marks are renamed
        back.  ``blocking=False`` (opening for reading) skips it while another writer holds the lock."""
        journal_path = self.folder / JOURNAL_FILE
        if not journal_path.is_file() or self._read_only_reason():
            return
        timeout = self.lock_timeout if blocking else 0
        try:
            with _files.write_lock(self.stack_folder, timeout), \
                    _files.write_lock(self.folder, timeout, must_exist=self.folder / RUN_FILE):
                if not journal_path.is_file():
                    return
                try:
                    journal = json.loads(journal_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    logger.error("The segmentation journal of %s/%s cannot be read (%s); it was left as found.",
                                 self.stack_id, self.target, exc)
                    return
                if self._run_names_uid(journal.get("new_uid")):
                    self._finish_segment(journal)
                    logger.warning("An interrupted segmentation of %s/%s was completed.", self.stack_id,
                                   self.target)
                else:
                    self._undo_segment(journal)
                    logger.warning("A segmentation of %s/%s was interrupted; the result before it is back.",
                                   self.stack_id, self.target)
        except (OSError, RegionsError) as exc:
            if blocking:
                raise
            if not isinstance(exc, LockBusyError):   # opening to read: the result stays readable
                logger.warning("The interrupted segmentation of %s/%s could not be completed or undone yet "
                               "(%s); the result is read as it is and writes are refused until it is.",
                               self.stack_id, self.target, exc)

    def _run_names_uid(self, uid: Optional[str]) -> bool:
        try:
            run = json.loads((self.folder / RUN_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return bool(uid) and (run.get("segmentation") or {}).get("uid") == uid

    # ------------------------------------------------------------------ guards and reads

    @property
    def read_only(self) -> Optional[str]:
        """Why this result is read-only (a newer schema, or it was trashed), or None."""
        return self._read_only_reason()

    def _read_only_reason(self) -> Optional[str]:
        if self._closed:
            return "This result was moved to the trash."
        for path in (_regions_dir(self.workspace) / REGIONS_FILE, self.stack_folder / STACK_FILE,
                     self.folder / RUN_FILE):
            reason = _guard_file(path)
            if reason:
                return reason
        return None

    def _guard(self) -> None:
        reason = self._read_only_reason()
        if reason:
            raise ReadOnlyError(reason)
        _ids.check_path_budget(self.workspace, self.stack_id, self.target)
        if (self.folder / JOURNAL_FILE).is_file():
            try:
                self._recover()
            except LockBusyError:
                raise
            except (OSError, RegionsError) as exc:
                self._refuse_interrupted(exc)
            self._refuse_interrupted(None)

    def _journal_state(self, journal: dict) -> Tuple[List[str], List[str], List[str]]:
        """The files of an interrupted segmentation that are lost (neither in the folder nor in its trash
        folder), split into copies and log (``pre``) and stores (``post``), and those found in both."""
        dest = self.stack_folder / journal["dest"] if journal.get("dest") else None

        def where(name):
            return (self.folder / name).exists(), dest is not None and (dest / name).exists()

        lost_pre = [n for n in journal.get("pre") or [] if not any(where(n))]
        lost_post = [n for n in journal.get("post") or [] if not any(where(n))]
        doubled = [n for n in list(journal.get("pre") or []) + list(journal.get("post") or []) if all(where(n))]
        return lost_pre, lost_post, doubled

    def _refuse_interrupted(self, exc: Optional[BaseException]) -> None:
        """Raise :class:`InterruptedSegmentError` while a journal is left, with the text the user can act
        on: a file another program holds, or files lost outside EpiCycle (Repair, when only copies and
        the log are lost)."""
        jp = self.folder / JOURNAL_FILE
        if not jp.is_file():
            return
        head = f"A segmentation of {self.stack_id}/{self.target} was interrupted and"
        try:
            journal = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            raise InterruptedSegmentError(f"{head} its journal ({JOURNAL_FILE}) cannot be read ({err}); nothing "
                                          "was written.") from exc
        if self._run_names_uid(journal.get("new_uid")):
            lost_pre, lost_post, doubled = [], [], []
        else:
            lost_pre, lost_post, doubled = self._journal_state(journal)
        if lost_post:
            raise InterruptedSegmentError(
                f"{head} cannot be undone: {', '.join(lost_post[:5])} (stores of the result before it) are in "
                f"neither the folder nor the trash; nothing was written.  They were removed outside EpiCycle; "
                "this result cannot be repaired here.", missing=lost_pre + lost_post) from exc
        if lost_pre:
            raise InterruptedSegmentError(
                f"{head} cannot be undone: {', '.join(lost_pre)} are in neither the folder nor the trash (the trash "
                "was emptied or not copied); nothing was written.  These are copies and the edit log: Repair "
                "(store.repair()) puts the result before it back without them.", missing=lost_pre,
                repairable=True) from exc
        if doubled:
            raise InterruptedSegmentError(
                f"{head} cannot be undone: {', '.join(doubled[:5])} are both in the folder and in the trash; nothing "
                "was written or erased.  Keep the one you need and remove the other.", doubled=doubled) from exc
        held = getattr(exc, "filename", None) if isinstance(exc, PermissionError) else None
        if held:
            raise InterruptedSegmentError(
                f"{head} is not finished: {held} is open in another program; nothing was written.  Close it "
                "and try again.") from exc
        raise InterruptedSegmentError(
            f"{head} is not finished yet ({exc or 'it is finished at the next open'}); nothing was written.  "
            "Try again.") from exc

    def _lock(self):
        return _files.write_lock(self.folder, self.lock_timeout, must_exist=self.folder / RUN_FILE)

    def _load_run(self) -> dict:
        """``run.json`` as a dict, for reading (a newer version is read too, for display)."""
        path = self.folder / RUN_FILE
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if self._closed:
                raise ReadOnlyError("This result was moved to the trash.")
            raise TargetNotFoundError(f"{self.stack_id}/{self.target} has no run.json.")
        except json.JSONDecodeError as exc:
            raise CorruptFileError(f"run.json of {self.stack_id}/{self.target} cannot be read ({exc}).") from exc

    def _strict_run(self) -> dict:
        return read_contract_json(self.folder / RUN_FILE)

    def run(self) -> RunView:
        """A read-only view of ``run.json`` as it is on disk now."""
        return RunView(self._load_run())

    def stale_groups(self) -> List[str]:
        """``run().stale_groups`` against the stack's current spacing."""
        return self.run().stale_groups(stack_spacing=self._stack_spacing_record())

    @property
    def annotations(self) -> AnnotationsStore:
        """The one marks store of this folder in this process (shared by every opening of it)."""
        return shared_store(self.folder, self.target,
                            **_annotation_callbacks(self.workspace, self.stack_folder, self.folder))

    def _stack_spacing_record(self) -> Optional[dict]:
        try:
            return _spacing_record(read_stack(self.workspace, self.stack_id).get("spacing"))
        except (FileNotFoundError, RegionsError):
            return None

    def _stack_spacing(self) -> Optional[list]:
        rec = self._stack_spacing_record()
        return rec["zyx"] if rec else None

    # ------------------------------------------------------------------ generations

    def _next_generation(self, run: dict) -> int:
        best = int((run.get("segmentation") or {}).get("generation") or 0)
        best = max([best] + self.annotations.set_aside_generations())
        trash = self.stack_folder / TRASH_DIRNAME
        if trash.is_dir():
            for p in trash.iterdir():
                m = _TRASH_GEN.match(p.name)
                if m and m.group(1).casefold() == self.target.casefold():
                    best = max(best, int(m.group(2)))
                    for q in p.glob("annotations.gen*"):
                        mm = re.match(r"^annotations\.gen(\d+)", q.name)
                        if mm:
                            best = max(best, int(mm.group(1)))
        return best + 1

    #: moved to the trash BEFORE ``run.json``: the copies and the log, which no reader needs to read the
    #: result (the copy another program most likely holds open first, so a refusal comes before anything
    #: that matters moved)
    _PRE_FILES = (CSV_MIRROR, TIFF_FILE, EDGES_FILE, EDITS_FILE)
    #: moved AFTER ``run.json`` names the new labels: the stores, so the old generation stays readable at
    #: every instant until then, and no store moves under a reader's open chunk handle before the reader
    #: can see that ``run.json`` changed
    _POST_FILES = ("provenance.csv", "meshes", "profiles")

    def _generation_entries(self, keep: str) -> Tuple[List[str], List[str]]:
        """The entries of the current generation that move to the trash: (before ``run.json``, after it).
        ``keep``, the new labels store, stays."""
        top = sorted(p.name for p in self.folder.iterdir())
        pre = [n for n in self._PRE_FILES if (self.folder / n).exists()]
        post = [n for n in top if _EDGES_FILE.match(n)] + [n for n in top if _TABLE_FILE.match(n)]
        post += [n for n in self._POST_FILES if (self.folder / n).exists()]
        ldir = self.folder / "labels"
        if ldir.is_dir():
            post += [f"labels/{q.name}" for q in sorted(ldir.iterdir()) if f"labels/{q.name}" != keep]
        return pre, post

    def segment(self, array, *, backend: str, new_uid: Optional[str] = None, backend_version: Optional[str] = None,
                model: Optional[dict] = None, settings: Optional[dict] = None, input: Optional[dict] = None,
                source: Optional[dict] = None, spacing_used: Optional[dict] = None, versions: Optional[dict] = None,
                parent: Optional[dict] = None, writer: str = "step4", high_water: Optional[int] = None,
                tiff: bool = True) -> LabelsWrite:
        """Write a new segmentation of this target, replacing the current one, in one call.

        In order, under the stack's and the folder's locks: the new labels are built as a new
        ``labels/{write_id}.zarr`` that nothing names yet; a journal (``.segment.journal.json``) records
        the moves; the marks are set aside; the old generation's copies and log (``cell_features.csv``,
        ``labels.tif``, ``edges.csv``, ``edits.jsonl``) and a copy of ``run.json`` move to
        ``.trash/{target}-gen{n}-{stamp}/``; a fresh empty ``annotations.csv`` is made for the new uid;
        ``run.json`` is written once, naming the new uid, generation and labels (the commit point); only
        then do the old stores (labels zarrs, tables, edges, provenance, meshes, profiles) move to the
        same trash folder, so the old generation is readable at every instant before the commit.  The
        copies (``labels.tif``) follow.

        A failure before ``run.json`` puts everything back (the moved files, the marks) and raises:
        :class:`HeldWriteError` when another program holds a file, else the error itself.  A failure
        after it never undoes the commit: the moves left over are listed in ``warnings`` and completed
        when the result is next opened or written, as is a crash at any step.  The labels revision and
        the high-water mark carry on.  ``model``, ``settings``, ``input`` and ``source`` may hold paths:
        each is stored as a ref (:func:`to_refs`).
        """
        self._guard()
        if backend not in BACKENDS:
            raise ValueError(f"Unknown segmentation backend {backend!r}; expected one of {', '.join(BACKENDS)}.")
        if parent is not None and (not isinstance(parent, dict) or set(parent) - set(PARENT_KEYS)):
            raise ValueError(f"parent names the result this one came from with the keys {', '.join(PARENT_KEYS)}.")
        arr = self._as_labels(array)
        uid = new_uid or uuid.uuid4().hex
        seg = to_refs({"uid": uid, "generation": None, "at": _files.utc_now(), "backend": backend,
                       "backend_version": backend_version, "model": model, "settings": settings, "input": input,
                       "source": source, "spacing_used": spacing_used, "versions": versions,
                       "parent": dict(parent) if parent else None, "writer": writer}, self.workspace)
        _files.assert_no_absolute_paths(seg, where="run.json segmentation")
        ann = self.annotations
        ann.meta()                               # the forward guard of the marks, before anything moves
        self._ensure_grid(arr.shape)             # (takes the regions and stack locks itself: before ours)
        with _files.write_lock(self.stack_folder, self.lock_timeout), self._lock():
            self._refuse_interrupted(None)       # another segmentation interrupted since the guard
            run = self._strict_run()
            old_seg = run.get("segmentation")
            old_labels = dict(run.get("labels") or {})
            gen = self._next_generation(run)
            new_ids = np.unique(arr)
            new_ids = new_ids[new_ids > 0].astype(np.int64)
            hw = max(int(old_labels.get("label_high_water") or 0), int(new_ids.max()) if len(new_ids) else 0,
                     int(high_water or 0))
            wid = uuid.uuid4().hex
            rev = int(old_labels.get("revision") or 0) + 1
            rel = f"labels/{wid}.zarr"
            (self.folder / "labels").mkdir(exist_ok=True)
            levels = _write_pyramid(self.folder / rel, arr, self._stack_spacing(),
                                    {"labels_revision": rev, "write_id": wid, "segmentation_uid": uid})
            journal = {"old_uid": (old_seg or {}).get("uid"), "new_uid": uid, "new_write_id": wid,
                       "dest": None, "phase": "moving", "pre": [], "post": []}
            if old_seg:
                old_gen = int(old_seg.get("generation") or 0)
                journal["dest"] = f"{TRASH_DIRNAME}/{self.target}-gen{old_gen}-{_files.stamp()}"
                journal["pre"], journal["post"] = self._generation_entries(keep=rel)
            tiff_rec, copies = self._tiff_plan(arr, wid, None, tiff)
            try:
                _files.write_json_atomic(self.folder / JOURNAL_FILE, journal)
                res = ann.set_aside()
                if res.status == HELD:
                    raise HeldWriteError(res.message)
                if res.status == REFUSED:
                    raise ReadOnlyError(res.message)
                if old_seg:
                    dest = self.stack_folder / journal["dest"]
                    (self.stack_folder / TRASH_DIRNAME).mkdir(exist_ok=True)
                    dest.mkdir()
                    shutil.copy2(self.folder / RUN_FILE, dest / RUN_FILE)
                    for name in journal["pre"]:
                        _move_entry(self.folder / name, dest / name)
                ann.make_fresh(uid, gen)
                seg["generation"] = gen
                labels = dict(old_labels)
                labels.update({"revision": rev, "write_id": wid, "dtype": "uint32", "shape_zyx": list(arr.shape),
                               "n_labels": int(len(new_ids)), "label_high_water": hw, "zarr": rel,
                               "previous_zarr": None, "levels": levels, "tiff": tiff_rec,
                               "written_at": _files.utc_now(), "writer": writer})
                new = copy.deepcopy(run)
                new["segmentation"] = seg
                new["labels"] = labels
                for key in ("measure", "edges", "provenance", "meshes", "review"):
                    new[key] = None
                new["updated_at"] = _files.utc_now()
                _write_run_json(self.folder / RUN_FILE, new)
            except BaseException as exc:
                if self._run_names_uid(uid):     # interrupted after the commit: never undo it
                    try:
                        self._finish_segment(journal)
                    except Exception as err:      # the journal stays: the next open or write completes it
                        logger.warning("The old files of %s/%s move to the trash when the result is next "
                                       "opened (%s).", self.stack_id, self.target, err)
                    self._write_copies(copies)
                    raise
                self._discard_copies(copies)
                undo_error = None
                try:
                    self._undo_segment(journal)
                except Exception as err:          # the journal stays: the next open or write puts it back
                    undo_error = err
                    logger.error("The interrupted segmentation of %s/%s could not be undone yet (%s); it is "
                                 "undone when the result is next opened.", self.stack_id, self.target, err)
                if isinstance(exc, PermissionError):
                    after = ("the result before it was kept as it was" if undo_error is None else
                             f"putting the result before it back failed too ({undo_error}); it is put back when "
                             "the result is next opened or written")
                    raise HeldWriteError(
                        f"A file of {self.stack_id}/{self.target} is open in another program "
                        f"({exc.filename or exc}); {after}.  Close it and segment again.") from exc
                raise
            warnings = []
            try:
                self._finish_segment(journal)
            except Exception as exc:              # committed: the rest moves when the result is next opened
                msg = (f"The new segmentation of {self.stack_id}/{self.target} is in place, but the old one's files "
                       f"could not all move to the trash yet ({exc}); they move when the result is next opened.")
                logger.warning(msg)
                warnings.append(msg)
            warnings += self._write_copies(copies)
            self._cleanup(new)                   # (a no-op while old stores still wait to move)
        return LabelsWrite(write_id=wid, labels_revision=rev, ids_added=new_ids.tolist(), generation=gen,
                           segmentation_uid=uid, warnings=warnings)

    def _finish_segment(self, journal: dict) -> None:
        """After the commit: move the old generation's stores still in the folder to its trash folder,
        then drop the journal."""
        if journal.get("phase") != "committed":
            journal = dict(journal, phase="committed")
            _files.write_json_atomic(self.folder / JOURNAL_FILE, journal)
        if journal.get("dest"):
            dest = self.stack_folder / journal["dest"]
            dest.mkdir(parents=True, exist_ok=True)
            for name in journal.get("post") or []:
                src, dst = self.folder / name, dest / name
                if src.exists() and not dst.exists():
                    dst.parent.mkdir(exist_ok=True)
                    _move_entry(src, dst)
        try:
            (self.folder / JOURNAL_FILE).unlink()
        except FileNotFoundError:
            pass

    def _undo_segment(self, journal: dict, lost: Iterable[str] = ()) -> None:
        """Put back what a segmentation that never reached ``run.json`` changed: the moved copies (in
        reverse order), the new labels store, the fresh marks file and the set-aside marks.  Raises,
        keeping the journal, when any entry the journal lists is not back in the live folder."""
        if not self.folder.is_dir():
            raise FolderGoneError(f"{self.folder} is no longer there; the interrupted segmentation cannot be undone.")
        dest = self.stack_folder / journal["dest"] if journal.get("dest") else None
        lost = set(lost)
        _, _, doubled = self._journal_state(journal)
        if doubled:                               # a file written meanwhile: never erase either copy
            raise InterruptedSegmentError(
                f"{', '.join(doubled[:5])} of {self.stack_id}/{self.target} are both in the folder and in {dest}; "
                "nothing was moved or erased.", doubled=doubled)
        if dest is not None and dest.is_dir():
            for name in reversed(list(journal.get("pre") or []) + list(journal.get("post") or [])):
                src, back = dest / name, self.folder / name
                if src.exists() and not back.exists():
                    back.parent.mkdir(exist_ok=True)
                    _move_entry(src, back)
        new_zarr = self.folder / "labels" / f"{journal.get('new_write_id')}.zarr"
        if journal.get("new_write_id") and new_zarr.exists():
            shutil.rmtree(new_zarr)
        ann = self.annotations
        ann.drop_fresh(journal.get("new_uid"))
        ann.restore_set_aside()
        missing = [n for n in list(journal.get("pre") or []) + list(journal.get("post") or [])
                   if not (self.folder / n).exists() and n not in lost]
        if missing:
            raise InterruptedSegmentError(
                f"{len(missing)} file(s) of {self.stack_id}/{self.target} are not back in place "
                f"({', '.join(missing[:5])}); they were expected in {dest}.  Nothing was erased.", missing=missing)
        if dest is not None and dest.is_dir():
            shutil.rmtree(_files.long_path(dest))
        try:
            (self.folder / JOURNAL_FILE).unlink()
        except FileNotFoundError:
            pass

    def repair(self) -> List[str]:
        """Put the result back after an interrupted segmentation whose trash folder lost files outside
        EpiCycle (emptied by hand, skipped by a copy or a zip).  When only copies and the edit log are lost
        (``cell_features.csv``, ``labels.tif``, ``edges.csv``, ``edits.jsonl``), the undo is finished
        without them, the loss is logged and the journal dropped; returns the names lost.  A lost store
        (labels, table, edges) is outside damage: :class:`InterruptedSegmentError`, nothing changed."""
        reason = self._read_only_reason()
        if reason:
            raise ReadOnlyError(reason)
        jp = self.folder / JOURNAL_FILE
        if not jp.is_file():
            return []
        with _files.write_lock(self.stack_folder, self.lock_timeout), self._lock():
            if not jp.is_file():
                return []
            journal = json.loads(jp.read_text(encoding="utf-8"))
            if self._run_names_uid(journal.get("new_uid")):
                self._finish_segment(journal)
                return []
            lost_pre, lost_post, doubled = self._journal_state(journal)
            if lost_post or doubled:
                self._refuse_interrupted(None)
            self._undo_segment(journal, lost=lost_pre)
            if lost_pre:
                logger.warning("%s/%s was repaired: %s were lost outside EpiCycle (the result before the "
                               "interrupted segmentation is back without them).", self.stack_id, self.target,
                               ", ".join(lost_pre))
            return lost_pre

    # ------------------------------------------------------------------ labels

    @staticmethod
    def _as_labels(array) -> np.ndarray:
        arr = np.asarray(array)
        if arr.ndim != 3:
            raise RegionsError(f"Labels are a 3D volume (z, y, x), not {arr.ndim}D.")
        if not (np.issubdtype(arr.dtype, np.integer) or arr.dtype == bool):
            raise RegionsError(f"Labels are whole numbers, not {arr.dtype}.")
        if arr.size:
            lo, hi = int(arr.min()), int(arr.max())
            if lo < 0 or hi > MAX_LABEL_ID:
                raise RegionsError(f"Label ids run from 0 (background) to {MAX_LABEL_ID}; this volume holds "
                                   f"{lo} .. {hi}.")
        return np.ascontiguousarray(arr, dtype=np.uint32)

    def _ensure_grid(self, shape) -> None:
        """Every target's level-0 shape equals the stack's grid; the first labels set the grid."""
        ensure_stack(self.workspace, self.stack_id, shape_zyx=shape)

    def _read_level0(self, run: dict) -> np.ndarray:
        rel = (run.get("labels") or {}).get("zarr")
        if not rel:
            raise RegionsError(f"{self.stack_id}/{self.target} has no labels yet.")
        path = self.folder / rel
        if not path.is_dir():
            prev = (run.get("labels") or {}).get("previous_zarr")
            more = f"; the write before ({prev}) may be opened read-only" if prev and (self.folder / prev).is_dir() \
                else ""
            raise IncompleteWriteError(f"The labels store {rel} of {self.stack_id}/{self.target} is missing (an "
                                       f"incomplete write){more}.")
        return _read_zarr_level(path, 0)

    def read_labels(self, level: int = 0) -> np.ndarray:
        """The current labels at ``level`` (0 for any measurement; higher levels for drawing only).
        If another writer replaced the labels during the read, the read is retried once."""
        for _attempt in range(2):
            run = self._load_run()
            labels = run.get("labels") or {}
            wid, rel = labels.get("write_id"), labels.get("zarr")
            if level == 0:
                arr = self._read_level0(run)
            else:
                if not rel or not (self.folder / rel).is_dir():
                    self._read_level0(run)        # raises the right error
                arr = _read_zarr_level(self.folder / rel, level)
            if (self._load_run().get("labels") or {}).get("write_id") == wid:
                return arr
        raise RegionsError(f"The labels of {self.stack_id}/{self.target} changed twice during one read; try again.")

    def _level0_ids(self, run: dict) -> np.ndarray:
        wid = (run.get("labels") or {}).get("write_id")
        if self._ids_cache[0] != wid or wid is None:
            ids = np.unique(self._read_level0(run))
            self._ids_cache = (wid, ids[ids > 0].astype(np.int64))
        return self._ids_cache[1]

    def _annotated_max(self) -> int:
        try:
            return self.annotations.max_label()
        except PermissionError:                  # the marks file is locked: the high-water mark covers it
            logger.warning("annotations.csv of %s/%s could not be read; the id floor uses the high-water mark.",
                           self.stack_id, self.target)
            return 0

    def id_floor(self, session_max: int = 0) -> int:
        """The live floor: the highest of the persisted high-water mark, ``session_max`` (the highest id
        this session has seen or handed out) and the highest annotated id (orphan rows included)."""
        return max(self.run().label_high_water, int(session_max or 0), self._annotated_max())

    def next_label_id(self, session_max: int = 0) -> int:
        return self.id_floor(session_max) + 1

    def _tiff_plan(self, arr: np.ndarray, wid: str, old_rec: Optional[dict], tiff: bool) -> tuple:
        """The ``labels.tif`` record ``run.json`` will hold (with the size of a copy written to a temp file
        now), and the step that puts it in place after ``run.json``.  With ``tiff=False`` the old record
        stays; the copy then no longer carries the current write id and the check reports it stale."""
        if not tiff:
            return old_rec, []
        path = self.folder / TIFF_FILE
        if arr.nbytes > TIFF_COPY_LIMIT_BYTES:
            def _remove_old():
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            return {"skipped": f"over {_size_text(TIFF_COPY_LIMIT_BYTES)}"}, [(TIFF_FILE, _remove_old)]
        try:
            tmp, size = _write_tiff_copy(path, arr, wid)
        except Exception as exc:                  # a copy never fails the write: reported after run.json
            def _failed(exc=exc):
                raise exc
            return {"file": TIFF_FILE, "write_id": wid, "size": None}, [(TIFF_FILE, _failed)]
        return {"file": TIFF_FILE, "write_id": wid, "size": size}, [(TIFF_FILE, lambda: _place_copy(tmp, path), tmp)]

    @staticmethod
    def _discard_copies(copies) -> None:
        """Remove the temp files of copies that will not be placed (the write did not commit)."""
        for entry in copies:
            if len(entry) > 2:
                try:
                    os.unlink(entry[2])
                except OSError:
                    pass

    def _write_copies(self, copies: Sequence[Tuple[str, Callable[[], Any]]]) -> List[str]:
        """Write the copies that follow ``run.json``; a failure is reported, never raised."""
        warnings = []
        for name, fn, *_ in copies:
            try:
                fn()
            except PermissionError:
                msg = (f"{name} of {self.stack_id}/{self.target} is open in another program; that copy is out of "
                       "date until the next write.")
            except Exception as exc:              # a copy never fails the write it copies
                msg = (f"{name} of {self.stack_id}/{self.target} could not be written ({exc}); the write itself "
                       "stands.")
            else:
                continue
            logger.warning(msg)
            warnings.append(msg)
        return warnings

    def write_labels(self, array, *, reason: Union[str, Sequence[str]], labels_write_id: str,
                     writer: str = "step4", high_water: Optional[int] = None, parents: Optional[dict] = None,
                     tiff: bool = True, renumber_reused: bool = True) -> Optional[LabelsWrite]:
        """Write an edit of the labels; returns a :class:`LabelsWrite`, or None when no voxel changed.

        ``reason`` is the edit kind (``remove``, ``border``, ``merge``, ``split``, ``paint``, ``smooth``,
        ``reshape``, ``reset``), ``edit`` for a Save that mixes kinds, or a list of kinds.  ``labels_write_id`` is the
        labels write the edit was made on (``run().labels_write_id`` when they were read); an edit of
        labels replaced since (edited or segmented again) raises :class:`StaleLabelsError` and nothing is
        written.  A new segmentation goes through :meth:`segment`.  The write appends one ``edits.jsonl`` line from the
        id-set diff of the stored and the new level 0 (``ids_retired``, ``ids_added``, ``ids_changed``,
        ``parents``).  An added id at or under the floor is renumbered above it (``id_map`` in the
        result) unless ``renumber_reused=False``, which refuses instead; a write whose kinds are all
        ``reset`` is exempt.  ``high_water`` is the session's floor to persist (a lower value is ignored).
        """
        self._guard()
        if isinstance(reason, str) and reason == SEGMENT:
            raise ValueError("A new segmentation is written with segment(), not write_labels.")
        kinds = [reason] if isinstance(reason, str) else list(reason)
        if not kinds or any(k not in EDIT_KINDS or k == "migration" for k in kinds):
            raise ValueError(f"Unknown labels write reason {reason!r}.")
        arr = self._as_labels(array)
        if not self._load_run().get("segmentation"):
            raise RegionsError(f"{self.stack_id}/{self.target} has no segmentation yet; segment it first.")
        self._ensure_grid(arr.shape)
        with self._lock():
            self._refuse_interrupted(None)
            run = self._strict_run()
            self._check_labels_write_id(run, labels_write_id, what="edit")
            uid = (run.get("segmentation") or {}).get("uid")
            labels = dict(run.get("labels") or {})
            old_rev = int(labels.get("revision") or 0)
            if not labels.get("zarr"):
                raise RegionsError(f"{self.stack_id}/{self.target} has no labels to edit yet.")
            old = self._read_level0(run)
            if np.array_equal(old, arr):
                return None
            old_ids = np.unique(old)
            old_ids = old_ids[old_ids > 0].astype(np.int64)
            new_ids = np.unique(arr)
            new_ids = new_ids[new_ids > 0].astype(np.int64)
            added = np.setdiff1d(new_ids, old_ids)
            id_map: Dict[int, int] = {}
            if len(added) and not all(k in FLOOR_EXEMPT for k in kinds):
                floor = max(int(labels.get("label_high_water") or 0), self._annotated_max())
                reused = added[added <= floor]
                if len(reused):
                    if not renumber_reused:
                        raise RegionsError(
                            f"The new ids {reused.tolist()} are at or under the id floor ({floor}): an id that was "
                            "removed, or that has marks or tags, is never handed out again.  Take new ids above "
                            "the floor.")
                    start = max(floor, int(new_ids.max())) + 1
                    if start + len(reused) - 1 > MAX_LABEL_ID:
                        raise RegionsError(f"No free ids are left under {MAX_LABEL_ID} to renumber "
                                           f"{len(reused)} object(s).")
                    arr = arr.copy()
                    for i, old_id in enumerate(reused.tolist()):
                        id_map[int(old_id)] = start + i
                        arr[arr == old_id] = start + i
                    new_ids = np.unique(arr)
                    new_ids = new_ids[new_ids > 0].astype(np.int64)
                    added = np.setdiff1d(new_ids, old_ids)
            diff = old != arr
            retired = np.setdiff1d(old_ids, new_ids)
            touched = np.union1d(np.unique(old[diff]), np.unique(arr[diff])).astype(np.int64)
            changed = np.intersect1d(touched, np.intersect1d(old_ids, new_ids))
            removal_only = len(retired) > 0 and len(added) == 0 and len(changed) == 0
            hw = max(int(labels.get("label_high_water") or 0), int(new_ids.max()) if len(new_ids) else 0,
                     int(high_water or 0))
            wid = uuid.uuid4().hex
            rev = old_rev + 1
            rel = f"labels/{wid}.zarr"
            (self.folder / "labels").mkdir(exist_ok=True)
            levels = _write_pyramid(self.folder / rel, arr, self._stack_spacing(),
                                    {"labels_revision": rev, "write_id": wid, "segmentation_uid": uid})
            tiff_rec, copies = self._tiff_plan(arr, wid, labels.get("tiff"), tiff)
            try:
                new = copy.deepcopy(run)
                labels.update({"revision": rev, "write_id": wid, "dtype": "uint32", "shape_zyx": list(arr.shape),
                               "n_labels": int(len(new_ids)), "label_high_water": hw, "zarr": rel,
                               "previous_zarr": (run.get("labels") or {}).get("zarr"), "levels": levels,
                               "tiff": tiff_rec, "written_at": _files.utc_now(), "writer": writer})
                new["labels"] = labels
                if removal_only:
                    copies = copies + self._drop_removed_rows(run, new, retired.tolist(), old_rev, rev)
                edit = {"ids_retired": retired.tolist(), "ids_added": added.tolist(), "ids_changed": changed.tolist()}
                _append_jsonl(self.folder / EDITS_FILE, {
                    "at": _files.utc_now(), "writer": writer, "kind": reason if isinstance(reason, str) else kinds,
                    "labels_revision": rev, "write_id": wid, **edit,
                    "id_map": {str(k): v for k, v in id_map.items()},
                    "parents": {str(id_map.get(int(k), int(k))): [int(i) for i in v]
                                for k, v in (parents or {}).items()},
                    "labels_write": True})
                new["updated_at"] = _files.utc_now()
                _write_run_json(self.folder / RUN_FILE, new)
            except BaseException:
                self._discard_copies(copies)
                raise
            warnings = self._write_copies(copies)
            self._cleanup(new)
        m = new.get("measure")
        return LabelsWrite(write_id=wid, labels_revision=rev, ids_retired=edit["ids_retired"],
                           ids_added=edit["ids_added"], ids_changed=edit["ids_changed"], id_map=id_map,
                           removal_only=removal_only, measure_current=bool(m) and m.get("labels_revision") == rev,
                           generation=(run.get("segmentation") or {}).get("generation"), segmentation_uid=uid,
                           warnings=warnings)

    def _drop_removed_rows(self, run: dict, new: dict, retired: List[int], old_rev: int, rev: int) -> list:
        """A removal-only edit keeps the measure current: new versioned table and edges files without the
        retired rows (written before ``run.json``); returns their copies, written after it."""
        copies: list = []
        m = run.get("measure")
        if not m or m.get("labels_revision") != old_rev:
            return copies
        table = self._read_table_run(run)
        kept = table[~table["label"].isin(retired)].reset_index(drop=True)
        wid = uuid.uuid4().hex
        m_new = copy.deepcopy(m)
        m_new["table"], mirror = self._write_table(kept, wid, m)
        copies.append((CSV_MIRROR, lambda: _write_copy(self.folder / CSV_MIRROR, mirror)))
        m_new["labels_revision"] = rev
        m_new["n_rows"] = int(len(kept))
        m_new["rows_dropped_by_edit"] = list(m.get("rows_dropped_by_edit") or []) + [
            {"labels_revision": rev, "ids": [int(i) for i in retired]}]
        new["measure"] = m_new
        e = run.get("edges")
        if e and e.get("labels_revision") == old_rev:
            edges = self._read_edges_raw(run)
            edges = edges[~(edges["label_a"].isin(retired) | edges["label_b"].isin(retired))].reset_index(drop=True)
            new["edges"], data = self._write_edges_versioned(edges, e, rev, e.get("adjacency_max_radius"),
                                                             e.get("writer") or "step4")
            copies.append((EDGES_FILE, lambda: _write_copy(self.folder / EDGES_FILE, data)))
        return copies

    def orphans(self) -> List[str]:
        """Stores on disk that ``run.json`` names neither as current nor as previous (a crash before
        ``run.json``); reported, never adopted, removed by the next successful write."""
        run = self._load_run()
        labels = run.get("labels") or {}
        keep = {labels.get("zarr"), labels.get("previous_zarr")}
        out = []
        ldir = self.folder / "labels"
        if ldir.is_dir():
            out += [f"labels/{p.name}" for p in sorted(ldir.iterdir()) if f"labels/{p.name}" not in keep]
        tkeep = self._table_names(run.get("measure"))
        ekeep = {(run.get("edges") or {}).get("file"), (run.get("edges") or {}).get("previous")} - {None}
        for p in sorted(self.folder.iterdir()):
            if (_TABLE_FILE.match(p.name) and p.name not in tkeep) or (_EDGES_FILE.match(p.name)
                                                                      and p.name not in ekeep):
                out.append(p.name)
        return out

    @staticmethod
    def _table_names(measure: Optional[dict]) -> set:
        ref = ((measure or {}).get("table") or {}).get("parquet") or {}
        return {ref.get("file"), ref.get("previous")} - {None}

    def _cleanup(self, run: dict) -> None:
        """Remove the stores two writes back, the orphans and the temp files a crash left (under the
        lock; the marks' own temp files are left to their writer)."""
        if not (self.folder / RUN_FILE).is_file() or (self.folder / JOURNAL_FILE).exists():
            return                                # the old generation's stores may still wait to move
        stale = self.orphans()
        stale += [p.name for p in self.folder.glob(".*.tmp") if not p.name.startswith(".annotations.")]
        for rel in stale:
            path = self.folder / rel
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except OSError as exc:
                logger.warning("Could not remove the old store %s of %s/%s (%s); it is removed at the next "
                               "write.", rel, self.stack_id, self.target, exc)

    def check_outside_writes(self) -> Dict[str, Optional[bool]]:
        """Whether each file is the one ``run.json`` describes (False = changed outside EpiCycle, out of
        date or missing; None = nothing to check): ``labels`` and ``table`` by the write id inside them,
        ``tiff`` by the write id inside ``labels.tif`` against the current labels, ``csv`` and ``edges``
        (the copies ``cell_features.csv`` and ``edges.csv``) by their recorded SHA-1."""
        import zarr

        run = self._load_run()
        labels = run.get("labels") or {}
        out: Dict[str, Optional[bool]] = {"labels": None, "table": None, "tiff": None, "csv": None, "edges": None}
        if labels.get("zarr") and (self.folder / labels["zarr"]).is_dir():
            ep = zarr.open_group(str(self.folder / labels["zarr"]), mode="r").attrs.get("epicycle") or {}
            out["labels"] = ep.get("write_id") == labels.get("write_id")
        table = (run.get("measure") or {}).get("table") or {}
        t = table.get("parquet")
        if t:
            import pyarrow.parquet as pq

            meta = pq.read_schema(str(self.folder / t["file"])).metadata or {}
            out["table"] = meta.get(b"epicycle_write_id", b"").decode() == t.get("write_id")
        if table.get("csv"):
            out["csv"] = _copy_matches(self.folder / CSV_MIRROR, table["csv"].get("sha1"))
        edges = run.get("edges") or {}
        if edges.get("mirror"):
            out["edges"] = _copy_matches(self.folder / edges["mirror"], edges.get("mirror_sha1"))
        tif = self.folder / TIFF_FILE
        tiff = labels.get("tiff") or {}
        if tiff.get("file"):
            try:
                out["tiff"] = tif.is_file() and _read_tiff_write_id(tif) == labels.get("write_id")
            except Exception:                     # an unreadable copy is an out-of-date copy
                out["tiff"] = False
            if not tif.is_file():
                logger.warning("%s of %s/%s is missing (run.json records one); it is written again by the next "
                               "labels write.", TIFF_FILE, self.stack_id, self.target)
        elif tif.exists():                        # a copy where run.json records none (skipped, or a crash)
            out["tiff"] = False
        return out

    # ------------------------------------------------------------------ the features table

    def _write_table(self, table: pd.DataFrame, wid: str, old_measure: Optional[dict]) -> tuple:
        """Write the versioned table (before ``run.json``); return its record and the CSV mirror's bytes
        (written after ``run.json``)."""
        name, size = _write_table_file(self.folder, table, wid)
        prev = (((old_measure or {}).get("table") or {}).get("parquet") or {}).get("file")
        mirror = _csv_bytes(table)
        return ({"parquet": {"file": name, "write_id": wid, "size": size, "previous": prev},
                 "csv": {"file": CSV_MIRROR, "write_id": wid, "size": len(mirror), "sha1": _files.sha1_bytes(mirror)}},
                mirror)

    def _read_table_run(self, run: dict) -> Optional[pd.DataFrame]:
        t = ((run.get("measure") or {}).get("table") or {}).get("parquet")
        if not t:
            return None
        return pd.read_parquet(self.folder / t["file"])

    def read_table(self) -> Optional[pd.DataFrame]:
        """The current features table (None before the first Measure)."""
        return self._read_table_run(self._load_run())

    def check_csv_mirror(self) -> bool:
        """Rewrite the CSV mirror from the reference table when it is not the copy ``run.json`` recorded
        (its SHA-1).  Returns True when it was rewritten.  A mirror another program holds is left, with a
        warning."""
        with self._lock():
            self._refuse_interrupted(None)
            run = self._strict_run()
            t = ((run.get("measure") or {}).get("table") or {})
            if not t.get("parquet"):
                return False
            path = self.folder / CSV_MIRROR
            if _copy_matches(path, (t.get("csv") or {}).get("sha1")):
                return False
            data = _csv_bytes(self._read_table_run(run))
            try:
                _write_copy(path, data)
            except PermissionError:
                logger.warning("cell_features.csv of %s/%s is open in another program.", self.stack_id, self.target)
                return False
            logger.info("Rewrote the CSV copy of the features table of %s/%s from the Parquet table.",
                        self.stack_id, self.target)
            if (t.get("csv") or {}).get("sha1") != _files.sha1_bytes(data):
                new = copy.deepcopy(run)
                new["measure"]["table"]["csv"] = {"file": CSV_MIRROR, "write_id": t["parquet"].get("write_id"),
                                                  "size": len(data), "sha1": _files.sha1_bytes(data)}
                _write_run_json(self.folder / RUN_FILE, new)
            return True

    @staticmethod
    def _check_labels_write_id(run: dict, labels_write_id: Optional[str], what: str = "measure") -> None:
        current = (run.get("labels") or {}).get("write_id")
        if (not labels_write_id or labels_write_id != current) and what == "edit":
            raise StaleLabelsError(
                f"This edit was made on the labels write {labels_write_id!r}, but the labels are now {current!r} "
                "(they were edited or segmented again); nothing was written.  Read the labels again and redo it.")
        if not labels_write_id or labels_write_id != current:
            raise StaleLabelsError(
                f"This Measure read the labels write {labels_write_id!r}, but the labels are now {current!r} (they "
                "were edited or segmented again); nothing was written.  Measure again.")

    @staticmethod
    def _as_group(g) -> ColumnGroup:
        if isinstance(g, ColumnGroup):
            return g
        if isinstance(g, (tuple, list)) and 2 <= len(g) <= 4:
            return ColumnGroup(*g)
        raise TypeError("A Measure takes ColumnGroup(name, dataframe, units, ...) or (name, dataframe[, units[, "
                        "params]]) items.")

    def _prepare_group(self, g: ColumnGroup, ann_cols: set, prov_cols: set) -> tuple:
        """Validate one column group; return its dataframe, its columns and their units."""
        if not isinstance(g.name, str) or not GROUP_PATTERN.match(g.name):
            raise RegionsError(f"{g.name!r} is not a column group name (identity, catalogue:<set>, contact_graph, "
                               "depth:<id>, landmark:<id>, inside:<id>, profile:<name>, line:<id>, tile:<family>).")
        df = g.dataframe.copy()
        if "label" not in df.columns:
            raise RegionsError("A column group needs a 'label' column.")
        if df["label"].isna().any() or not np.issubdtype(df["label"].dtype, np.integer):
            raise RegionsError("Labels in the table are whole numbers.")
        df["label"] = df["label"].astype("int64")
        if df["label"].duplicated().any():
            raise RegionsError("Each label appears once in the table.")
        if (df["label"] <= 0).any():
            raise RegionsError("Labels in the table are positive ids (0 is background).")
        cols = [c for c in df.columns if c != "label"]
        if not cols:
            raise RegionsError("A column group needs at least one column.")
        for c in cols:
            if c in FORBIDDEN_COLUMNS or c.startswith(FORBIDDEN_PREFIXES) or c in ann_cols or c in prov_cols:
                raise RegionsError(f"{c!r} never enters the features table (marks, tags, export and segmenter "
                                   "columns live in their own files).")
        units = dict(g.units or {})
        if g.name == "identity":
            if set(cols) != set(IDENTITY_DTYPES) - {"label"}:
                raise RegionsError("The identity group holds exactly the required columns.")
            df = _coerce_identity(df[list(IDENTITY_DTYPES)])
            cols = [c for c in IDENTITY_DTYPES if c != "label"]
            units = dict(IDENTITY_UNITS)
        for c in cols:
            u = units.get(c)
            if not isinstance(u, str) or not u.strip():
                raise RegionsError(f"The column {c!r} needs a unit (\"1\" when it has none; the usual words are "
                                   f"{', '.join(sorted(UNITS))}).")
            if u not in UNITS:
                logger.warning("The column %r of %s/%s has the unit %r, which is not one of the usual words; it is "
                               "recorded as written.", c, self.stack_id, self.target, u)
        if g.name == "contact_graph" and (g.params or {}).get("adjacency_max_radius") is None:
            raise RegionsError("The contact_graph group records its adjacency_max_radius in params.")
        return df, cols, {c: units[c] for c in cols}

    def _clean_edges(self, dataframe: pd.DataFrame, keep: set) -> pd.DataFrame:
        df = dataframe[["label_a", "label_b", "contact_voxels"]].astype("int64")
        a = np.minimum(df["label_a"], df["label_b"])
        b = np.maximum(df["label_a"], df["label_b"])
        df = pd.DataFrame({"label_a": a, "label_b": b, "contact_voxels": df["contact_voxels"]})
        df = df[df["label_a"] != df["label_b"]].drop_duplicates(["label_a", "label_b"], keep="first")
        n0 = len(df)
        df = df[df["label_a"].isin(keep) & df["label_b"].isin(keep)]
        if len(df) < n0:
            logger.info("Dropped %d edge(s) naming labels outside the table of %s/%s.", n0 - len(df),
                        self.stack_id, self.target)
        return df.sort_values(["label_a", "label_b"]).reset_index(drop=True)

    def _write_edges_versioned(self, df: pd.DataFrame, old_rec: Optional[dict], rev: int, radius, writer: str) -> tuple:
        """Write ``edges.{write_id}.csv`` (before ``run.json``); return its record and the bytes of the
        ``edges.csv`` copy (written after ``run.json``)."""
        wid = uuid.uuid4().hex
        name = f"edges.{wid}.csv"
        data = _csv_bytes(df)
        _write_edges_file(self.folder / name, data)
        rec = {"labels_revision": rev, "file": name, "write_id": wid, "previous": (old_rec or {}).get("file"),
               "mirror": EDGES_FILE, "mirror_sha1": _files.sha1_bytes(data), "size": len(data),
               "n_edges": int(len(df)), "weight": "contact_voxels",
               "adjacency_max_radius": None if radius is None else int(radius), "writer": writer}
        return rec, data

    def write_measure(self, groups: Iterable[Any], *, labels_write_id: str, edges: Optional[pd.DataFrame] = None,
                      adjacency_max_radius: Optional[int] = None, writer: str = "step4") -> MeasureWrite:
        """Write one Measure: every column group, the features table and (with ``edges``) the contact
        graph, with ONE table write and ONE ``run.json``.

        ``labels_write_id`` is the labels write the measurement read (``run().labels_write_id`` at the
        time); a Measure of labels replaced since is refused (:class:`StaleLabelsError`).  Every label
        must exist in the current labels; every column needs a unit (``"1"`` when it has none; a word
        outside ``UNITS`` is recorded as written, with a warning); a column belongs to one group only;
        marks, ``label_status``, ``meta_*``, annotation and provenance columns are refused.  On the
        current labels the groups not in this Measure keep their columns and write ids; on new labels
        the table starts again and the groups not measured yet are listed in ``measure.dropped``.  A
        group's ``spacing`` defaults to the stack's.
        """
        self._guard()
        items = [self._as_group(g) for g in groups]
        if not items:
            raise RegionsError("A Measure writes at least one column group.")
        names = [g.name for g in items]
        if len(set(names)) != len(names):
            raise RegionsError("Each column group appears once in a Measure.")
        try:
            ann_cols = set(self.annotations.read().columns) - {"label"}
        except PermissionError:                  # the marks file is locked: never a failed Measure
            logger.warning("annotations.csv of %s/%s could not be read; its tag names were not checked.",
                           self.stack_id, self.target)
            ann_cols = set()
        prov_cols = set((self._load_run().get("provenance") or {}).get("columns") or []) - {"label"}
        prepared = [(g,) + self._prepare_group(g, ann_cols, prov_cols) for g in items]
        cg = next((g for g in items if g.name == "contact_graph"), None)
        r_cg = (cg.params or {}).get("adjacency_max_radius") if cg is not None else None
        radius = None
        if edges is not None:
            radius = adjacency_max_radius if adjacency_max_radius is not None else r_cg
            if radius is None:
                raise RegionsError("Edges are written with the adjacency_max_radius they were measured at.")
            if r_cg is not None and int(r_cg) != int(radius):
                raise RegionsError(f"The contact_graph columns were measured at radius {r_cg}; edges at radius "
                                   f"{radius} cannot join them.")
        stack_spacing = self._stack_spacing_record()
        with self._lock():
            self._refuse_interrupted(None)
            run = self._strict_run()
            self._check_labels_write_id(run, labels_write_id)
            labels = run.get("labels") or {}
            if not labels.get("zarr"):
                raise RegionsError("Measure needs labels first.")
            rev = int(labels.get("revision") or 0)
            ids = self._level0_ids(run)
            for _g, df, _cols, _units in prepared:
                missing = np.setdiff1d(df["label"].to_numpy(), ids)
                if len(missing):
                    raise RegionsError(f"Labels {missing[:10].tolist()} are not in the current labels.")
            m = run.get("measure")
            current = bool(m) and m.get("labels_revision") == rev
            if current:
                table = self._read_table_run(run)
                groups_all = copy.deepcopy(m.get("groups") or {})
                units_all = dict(m.get("units") or {})
                vectors_all = dict(m.get("vectors") or {})
                dropped = list(m.get("dropped") or [])
                rows_dropped = list(m.get("rows_dropped_by_edit") or [])
            else:
                table, groups_all, units_all, vectors_all, rows_dropped = None, {}, {}, {}, []
                dropped = [g for g in ((m or {}).get("groups") or {}) if g not in names]
            others = {c for name, v in groups_all.items() if name not in names for c in v.get("columns") or []}
            seen: set = set()
            for g, _df, cols, _units in prepared:
                clash = sorted((set(cols) & others) | (set(cols) & seen))
                if clash:
                    raise RegionsError(f"The columns {clash} belong to another group already.")
                seen.update(cols)
            wid = uuid.uuid4().hex
            for g, df, cols, units in prepared:
                old_cols = (groups_all.get(g.name) or {}).get("columns") or []
                part = df[["label"] + cols]
                if table is None or table.empty:
                    table = part
                else:
                    table = table.drop(columns=[c for c in old_cols if c in table.columns])
                    table = table.merge(part, on="label", how="outer")
                for c in old_cols:
                    units_all.pop(c, None)
                if g.name in dropped:
                    dropped.remove(g.name)
                spacing = stack_spacing if g.spacing is _UNSET else _spacing_record(g.spacing)
                groups_all[g.name] = to_refs(
                    {"columns": cols, "params": g.params or {}, "channels": g.channels, "spacing": spacing,
                     "z_orientation": g.z_orientation, "geometry_items": g.geometry_items or {},
                     "inputs": g.inputs or {}, "scope": g.scope, "measured_at": _files.utc_now(), "writer": writer,
                     "versions": g.versions or {}, "write_id": wid}, self.workspace)
                units_all.update(units)
                vectors_all.update(g.vectors or {})
            table = _coerce_identity(table.sort_values("label", kind="stable").reset_index(drop=True))
            table_rec, mirror = self._write_table(table, wid, m)
            copies = [(CSV_MIRROR, lambda: _write_copy(self.folder / CSV_MIRROR, mirror))]
            new = copy.deepcopy(run)
            n_edges = None
            if edges is not None:
                e_df = self._clean_edges(edges, set(table["label"].tolist()))
                new["edges"], e_data = self._write_edges_versioned(e_df, run.get("edges"), rev, radius, writer)
                copies.append((EDGES_FILE, lambda: _write_copy(self.folder / EDGES_FILE, e_data)))
                n_edges = int(len(e_df))
                if "contact_graph" in groups_all:
                    groups_all["contact_graph"].setdefault("params", {})["adjacency_max_radius"] = int(radius)
            new["measure"] = {**(m or {}), "labels_revision": rev, "labels_write_id": labels.get("write_id"),
                              "table": table_rec, "n_rows": int(len(table)), "groups": groups_all,
                              "dropped": dropped, "rows_dropped_by_edit": rows_dropped, "units": units_all,
                              "vectors": vectors_all}
            new["updated_at"] = _files.utc_now()
            _write_run_json(self.folder / RUN_FILE, new)
            warnings = self._write_copies(copies)
            self._cleanup(new)
        return MeasureWrite(write_id=wid, groups=names, n_rows=int(len(table)), n_edges=n_edges, warnings=warnings)

    def write_columns(self, group: str, dataframe: pd.DataFrame, *, labels_write_id: str,
                      units: Optional[Dict[str, str]] = None, params: Optional[dict] = None, channels: Any = None,
                      spacing: Any = _UNSET, z_orientation: Optional[str] = None,
                      geometry_items: Optional[dict] = None, inputs: Optional[dict] = None,
                      scope: Optional[dict] = None, vectors: Optional[dict] = None, versions: Optional[dict] = None,
                      writer: str = "step4") -> str:
        """Write one column group (a Measure of one group, :meth:`write_measure`); return its write id."""
        g = ColumnGroup(group, dataframe, units=units, params=params, channels=channels, spacing=spacing,
                        z_orientation=z_orientation, geometry_items=geometry_items, inputs=inputs, scope=scope,
                        vectors=vectors, versions=versions)
        return self.write_measure([g], labels_write_id=labels_write_id, writer=writer).write_id

    # ------------------------------------------------------------------ edges

    def _read_edges_raw(self, run: dict) -> pd.DataFrame:
        name = (run.get("edges") or {}).get("file")
        return pd.read_csv(self.folder / name, dtype={"label_a": "int64", "label_b": "int64",
                                                      "contact_voxels": "int64"})

    def read_edges(self) -> Optional[pd.DataFrame]:
        """The contact graph, limited to labels of the current table (None before any)."""
        run = self._load_run()
        rec = run.get("edges") or {}
        if not rec.get("file") or not (self.folder / rec["file"]).is_file():
            return None
        edges = self._read_edges_raw(run)
        table = self._read_table_run(run)
        if table is not None:
            keep = set(table["label"].tolist())
            edges = edges[edges["label_a"].isin(keep) & edges["label_b"].isin(keep)].reset_index(drop=True)
        return edges

    def write_edges(self, dataframe: pd.DataFrame, *, adjacency_max_radius: int, labels_write_id: str,
                    writer: str = "step4") -> int:
        """Write the contact graph (``label_a < label_b``, each pair once, both labels in the current table)
        as a new ``edges.{write_id}.csv`` plus its ``edges.csv`` copy, and record the dilation radius;
        returns the number of edges.  Two radii are never pooled: a radius other than the one the
        ``contact_graph`` group recorded is refused, and so are edges of a labels write replaced since."""
        self._guard()
        radius = int(adjacency_max_radius)
        with self._lock():
            self._refuse_interrupted(None)
            run = self._strict_run()
            self._check_labels_write_id(run, labels_write_id)
            m = run.get("measure")
            rev = int((run.get("labels") or {}).get("revision") or 0)
            if not m or m.get("labels_revision") != rev:
                raise RegionsError("Edges are written with a current measure; measure first.")
            cg = (m.get("groups") or {}).get("contact_graph")
            if cg is not None:
                r = (cg.get("params") or {}).get("adjacency_max_radius")
                if r is not None and int(r) != radius:
                    raise RegionsError(f"The contact_graph columns were measured at radius {r}; edges at radius "
                                       f"{radius} cannot join them.")
            df = self._clean_edges(dataframe, set(self._read_table_run(run)["label"].tolist()))
            new = copy.deepcopy(run)
            new["edges"], data = self._write_edges_versioned(df, run.get("edges"), rev, radius, writer)
            if cg is not None:
                new["measure"]["groups"]["contact_graph"].setdefault("params", {})["adjacency_max_radius"] = radius
            new["updated_at"] = _files.utc_now()
            _write_run_json(self.folder / RUN_FILE, new)
            self._write_copies([(EDGES_FILE, lambda: _write_copy(self.folder / EDGES_FILE, data))])
            self._cleanup(new)
        return int(len(df))

    # ------------------------------------------------------------------ the edit log

    def append_edit(self, record: dict) -> dict:
        """Append one record to ``edits.jsonl`` (``kind`` is required; the current labels revision and
        write id are filled in).  Labels writes append their own line; use this for other records, such
        as the migration's line naming the rows it dropped."""
        self._guard()
        kind = (record or {}).get("kind")
        if kind not in EDIT_KINDS:
            raise ValueError(f"An edit record's kind is one of {', '.join(EDIT_KINDS)}, not {kind!r}.")
        with self._lock():
            self._refuse_interrupted(None)
            run = self._strict_run()
            labels = run.get("labels") or {}
            rec = {"at": _files.utc_now(), "writer": "step4", "kind": kind,
                   "labels_revision": int(labels.get("revision") or 0), "write_id": labels.get("write_id"),
                   "ids_retired": [], "ids_added": [], "ids_changed": [], "parents": {}}
            rec.update(record)
            rec["labels_write"] = False
            _append_jsonl(self.folder / EDITS_FILE, rec)
        return rec

    def edits(self) -> List[dict]:
        """The committed edit records.  A labels-write line whose revision ``run.json`` never reached (a
        crash before it) is left out, and of several lines for one revision the last one counts."""
        path = self.folder / EDITS_FILE
        if not path.is_file():
            return []
        current = self.run().labels_revision
        lines = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                try:
                    lines.append(json.loads(raw))
                except json.JSONDecodeError:
                    logger.warning("Skipped an unreadable line of edits.jsonl in %s/%s.", self.stack_id, self.target)
        last_for_rev: Dict[int, int] = {}
        for i, rec in enumerate(lines):
            if rec.get("labels_write"):
                last_for_rev[int(rec.get("labels_revision") or 0)] = i
        out = []
        for i, rec in enumerate(lines):
            rev = int(rec.get("labels_revision") or 0)
            if rev > current:
                continue
            if rec.get("labels_write") and last_for_rev.get(rev) != i:
                continue
            out.append(rec)
        return out

    # ------------------------------------------------------------------ the trash

    def trash(self) -> Path:
        """Delete this segmentation: move the target folder, and every pairing naming it, into the stack's
        ``.trash/`` (never erased by a writer).  Pending marks are written first; a marks write of this
        process waits for the move and then finds the folder gone.  The store is closed afterwards.
        Returns the new folder."""
        self._guard()
        stamp = _files.stamp()
        trash = self.stack_folder / TRASH_DIRNAME
        ann = self.annotations
        with _files.write_lock(self.stack_folder, self.lock_timeout):
            with self._lock():                   # the folder lock before the marks lock, as everywhere
                run = self._strict_run()
            gen = int((run.get("segmentation") or {}).get("generation") or 0)
            trash.mkdir(exist_ok=True)
            dest = trash / f"{self.target}-gen{gen}-{stamp}"
            # The folder lock before the marks lock, as everywhere.  Windows cannot move a folder whose
            # lock file is open, so there the move runs under the stack lock alone.
            folder_lock = contextlib.nullcontext() if os.name == "nt" else self._lock()
            with folder_lock, path_lock(ann.path):
                if ann.has_pending:
                    ann.flush()
                _move_entry(self.folder, dest)
                forget_store(self.folder)
            pdir = self.stack_folder / "pairings"
            if pdir.is_dir():
                for p in sorted(pdir.iterdir()):
                    pj = p / "pairing.json"
                    if not pj.is_file():
                        continue
                    try:
                        rec = json.loads(pj.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        continue
                    sides = {str(rec.get("primary", "")).casefold(), str(rec.get("secondary", "")).casefold()}
                    if self.target.casefold() in sides:
                        _move_entry(p, trash / f"pairing-{p.name}-{stamp}")
        self._closed = True
        return dest


__all__ = [
    "AnnotationsStore", "CellChange", "WriteResult", "RegionStore", "RunView", "LabelsWrite", "ColumnGroup",
    "MeasureWrite", "RegionsError", "ReadOnlyError", "NewerSchemaError", "CorruptFileError", "HeldWriteError",
    "FolderGoneError", "IncompleteWriteError", "StaleLabelsError", "TargetExistsError", "TargetNotFoundError",
    "InvalidHandleError", "PathBudgetError", "make_stack_id", "make_target_id", "validate_handle",
    "ensure_regions", "ensure_stack", "read_stack", "empty_trash", "read_contract_json", "make_ref",
    "resolve_ref", "to_refs", "model_record", "fingerprint", "same_spacing", "measure_identity",
    "catalogue_units", "catalogue_unit", "CATALOGUE_WORDS", "LockBusyError", "InterruptedSegmentError",
    "REGIONS_DIRNAME", "TIFF_COPY_LIMIT_BYTES", "MAX_LABEL_ID", "BACKENDS", "EDIT_KINDS", "SEGMENT", "UNITS",
]
