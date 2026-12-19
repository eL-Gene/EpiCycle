"""Step 4's results in the region store, and the one-time copy into it.  Qt-free.

A Step 4 result lives in ``{workspace}/regions/{stack_id}/{target}/``
(``packages/epicycle_io/regions.py`` is the only code that writes it): the
labels, the measured table, the contact graph, the marks file.  The state
record of a stack says where (``region``: ``{"stack_id", "target"}``); its
workflow keys (status, what made it, when it was measured) stay in
``step4_state.json``.  Step 4's private working files stay under
``artifacts/step4/``: the prediction cache (per segmentation and stack id),
the backend's own output folder (kept as the Reset original), the removed
border cells, the Workbench cache and the exports.

This module reads and writes that layout for the controller: the table
Step 4 works on (the region's table with ``qc_tier`` and ``label_status``
added in memory), the column groups a Measure writes, the stamps the ①
counts and the thumbnails follow, and :func:`copy_layout`, the one-time copy
of an earlier version's results (``artifacts/step4/runs``, ``.../qc``) into
``regions/``.  The copy copies and never deletes: the earlier files stay.

The marks (``qc_tier``) are not moved by the copy: they stay in the earlier
features file, whose path the copy records in ``run.json``'s ``migration``
block (``marks_csv``, with the segmentation it belongs to).  The table
Step 4 works on joins them from the region's ``annotations.csv`` when it
holds any, else from that recorded file while the segmentation is still the
copied one; the first mark made in Step 4 writes them into
``annotations.csv`` before itself (``_annotations.py``).
"""
from __future__ import annotations

import copy
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

#: The segmentation every workspace has (one per workspace until a later
#: brick adds more).
TARGET = "cells"

#: Step 4 always measures neighbours at this dilation radius (the feature
#: registry's default for its neighbour group; no control changes it).
ADJACENCY_RADIUS = 5

#: Columns of Step 4's table that live in memory only: the marks and the
#: removed-row flag (their own files), and the Smooth flag.
MEMORY_ONLY_COLUMNS = ("qc_tier", "label_status", "feature_state")

#: The two backend words a Step 4 result can have today; ``native3d`` and
#: ``derive`` are accepted on a record (no route builds them here).
BACKEND_CELLPOSE = "cellpose_useg3d"
BACKEND_IMPORT = "import"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Refs inside the workspace
# ---------------------------------------------------------------------------

def ws_ref(workspace, path) -> Optional[str]:
    """A workspace-relative posix path (None when *path* is empty or lies
    outside the workspace: a ref must survive a copied workspace)."""
    if not path or not workspace:
        return None
    try:
        rel = Path(os.path.abspath(str(path))).relative_to(
            Path(os.path.abspath(str(workspace))))
    except ValueError:
        return None
    return PurePosixPath(*rel.parts).as_posix()


def ws_path(workspace, ref) -> Optional[Path]:
    """The file a workspace-relative ref names (None for no ref)."""
    if not ref or not workspace:
        return None
    return Path(workspace) / Path(*PurePosixPath(str(ref)).parts)


# ---------------------------------------------------------------------------
# A record's region
# ---------------------------------------------------------------------------

def region_of(record: Optional[Dict[str, Any]]) -> Optional[Tuple[str, str]]:
    reg = (record or {}).get("region")
    if not isinstance(reg, dict) or not reg.get("stack_id"):
        return None
    return str(reg["stack_id"]), str(reg.get("target") or TARGET)


def region_folder(workspace, record) -> Optional[Path]:
    reg = region_of(record)
    if reg is None or not workspace:
        return None
    return Path(workspace) / "regions" / reg[0] / reg[1]


def read_run(workspace, record) -> Optional[Dict[str, Any]]:
    """``run.json`` of the record's region as a dict (None when there is
    none).  Cheap: one small file, no lock."""
    folder = region_folder(workspace, record)
    if folder is None:
        return None
    try:
        data = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def has_labels(workspace, record) -> bool:
    run = read_run(workspace, record)
    return bool(run and (run.get("labels") or {}).get("zarr"))


def labels_write_id(workspace, record) -> Optional[str]:
    run = read_run(workspace, record) or {}
    return (run.get("labels") or {}).get("write_id")


def table_write_id(workspace, record) -> Optional[str]:
    run = read_run(workspace, record) or {}
    table = ((run.get("measure") or {}).get("table") or {}).get("parquet")
    return (table or {}).get("write_id")


def measure_current(run: Optional[Dict[str, Any]]) -> bool:
    """The table describes the current labels (the store's revision rule)."""
    if not run:
        return False
    m = run.get("measure") or {}
    return bool(m) and m.get("labels_revision") == (
        (run.get("labels") or {}).get("revision"))


def stamps(workspace, record) -> Tuple[Optional[str], Optional[str],
                                       Optional[str]]:
    """``(labels write id, table write id, marks file signature)``: what the
    ① counts and the thumbnails are keyed by (never a file's mtime)."""
    run = read_run(workspace, record) or {}
    lw = (run.get("labels") or {}).get("write_id")
    tw = (((run.get("measure") or {}).get("table") or {}).get("parquet")
          or {}).get("write_id")
    folder = region_folder(workspace, record)
    sig = marks_sig(folder / "annotations.csv") if folder is not None \
        else None
    return lw, tw, sig


#: ``(path, size, mtime_ns) -> signature``: the file is hashed once per
#: version on disk (the time only finds the cached answer; the answer is
#: the content's).
_MARKS_SIG_CACHE: Dict[tuple, str] = {}


def marks_sig(path) -> Optional[str]:
    """The marks file's signature: the SHA-1 of its bytes (None when it is
    not there).  A copied workspace keeps it, so a result finalized before
    the copy still matches after it."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (os.path.normcase(os.path.abspath(str(path))), st.st_size,
           st.st_mtime_ns)
    sig = _MARKS_SIG_CACHE.get(key)
    if sig is None:
        import hashlib
        try:
            data = Path(path).read_bytes()
        except OSError:
            return None
        sig = "sha1:" + hashlib.sha1(data).hexdigest()
        if len(_MARKS_SIG_CACHE) > 1024:
            _MARKS_SIG_CACHE.clear()
        _MARKS_SIG_CACHE[key] = sig
    return sig


def marks_file_held(workspace, record) -> bool:
    """True when another program (a spreadsheet) has the result's marks
    file open so that it cannot be written or renamed.  Only opens the file
    for writing and closes it: nothing on disk changes."""
    folder = region_folder(workspace, record)
    if folder is None:
        return False
    path = folder / "annotations.csv"
    if not path.is_file():
        return False
    try:
        with open(path, "r+b"):
            pass
    except PermissionError:
        return True
    except OSError:
        return False
    return False


def open_store(workspace, record, *, lock_timeout: float = 60.0):
    """The region store of the record (None when it has no region or the
    folder is gone)."""
    reg = region_of(record)
    if reg is None or not workspace:
        return None
    from packages.epicycle_io.regions import RegionStore, TargetNotFoundError
    try:
        return RegionStore.open(workspace, reg[0], reg[1],
                                lock_timeout=lock_timeout)
    except TargetNotFoundError:
        return None


# ---------------------------------------------------------------------------
# The table Step 4 works on, and its marks
# ---------------------------------------------------------------------------

def _tiers_from_frame(df) -> Dict[int, str]:
    if df is None or "label" not in getattr(df, "columns", ()) or \
            "qc_tier" not in df.columns:
        return {}
    tiers = df["qc_tier"].fillna("").astype(str)
    keep = (tiers != "") & (tiers.str.lower() != "nan")
    return {int(k): v for k, v in zip(df.loc[keep, "label"], tiers[keep])}


def legacy_marks(workspace, run: Optional[Dict[str, Any]]) -> Dict[int, str]:
    """The marks an earlier version kept in its features file, which the copy
    left where they were (``run.json``'s ``migration.marks_csv``); only while
    the segmentation is still the one the copy made."""
    run = run or {}
    mig = run.get("migration") or {}
    uid = (run.get("segmentation") or {}).get("uid")
    if not mig.get("marks_csv") or mig.get("segmentation_uid") != uid:
        return {}
    path = ws_path(workspace, mig["marks_csv"])
    if path is None or not path.is_file():
        return {}
    import pandas as pd
    try:
        old = pd.read_csv(path)
    except (OSError, ValueError) as exc:
        print(f"[STEP4-REGION] earlier marks unreadable ({path.name}): {exc}")
        return {}
    return _tiers_from_frame(old)


def saved_marks(store, workspace=None, *, strict: bool = False
                ) -> Dict[int, str]:
    """The saved marks of a result: its ``annotations.csv`` when it holds any
    row, else the earlier version's file the copy recorded.  *strict*: a
    marks file that cannot be read raises (else it reads as no marks)."""
    try:
        ann = store.annotations.read()
    except Exception as exc:      # noqa: BLE001
        if strict:
            raise
        print(f"[STEP4-REGION] marks unreadable: {exc}")
        ann = None
    tiers = _tiers_from_frame(ann) if ann is not None and len(ann) else {}
    if tiers or (ann is not None and len(ann)):
        return tiers
    return legacy_marks(workspace or store.workspace, store.run().raw)


def read_step4_table(store, workspace=None):
    """The region's features table as Step 4 works on it: ``qc_tier`` joined
    from the saved marks, every row ``label_status == "active"`` (removed
    cells have no row).  None before the first Measure."""
    df = store.read_table()
    if df is None:
        return None
    df = df.copy()
    try:
        tiers = saved_marks(store, workspace, strict=True)
    except Exception as exc:      # noqa: BLE001
        print(f"[STEP4-REGION] marks unreadable: {exc}")
        tiers = {}
    df["qc_tier"] = [tiers.get(int(v), "") for v in df["label"]]
    df["label_status"] = "active"
    return df


# ---------------------------------------------------------------------------
# A Measure's column groups
# ---------------------------------------------------------------------------

def _unit(col: str, spacing_known: bool) -> str:
    from packages.epicycle_io.regions import catalogue_unit
    u = catalogue_unit(str(col), spacing_known)
    return u if u else "1"


def _zyx(spacing) -> Optional[List[float]]:
    try:
        if isinstance(spacing, dict) and spacing.get("zyx"):
            return [float(v) for v in spacing["zyx"]]
        if spacing is not None and not isinstance(spacing, dict) and \
                len(spacing) == 3:
            return [float(v) for v in spacing]
    except (TypeError, ValueError):
        return None
    return None


def measure_groups(df, labels, spacing, *, channels=None,
                   z_orientation: Optional[str] = None, params=None):
    """The column groups of one Step 4 Measure: ``identity`` computed from
    *labels* (the labels the table describes) for the table's labels, and
    every other column of *df* under ``catalogue:epicycle`` (a column the
    catalogue does not hold gets the unit ``"1"``).  The memory-only columns
    never go to disk."""
    from packages.epicycle_io.regions import (
        IDENTITY_DTYPES, ColumnGroup, measure_identity,
    )
    zyx = _zyx(spacing)
    ident = measure_identity(labels, zyx)
    keep = set(int(v) for v in df["label"])
    ident = ident[ident["label"].isin(keep)].reset_index(drop=True)
    drop = set(MEMORY_ONLY_COLUMNS) | set(IDENTITY_DTYPES) | {"target"}
    cols = [c for c in df.columns if c not in drop
            and not str(c).startswith("meta_")]
    cat = df[["label"] + cols].copy()
    cat["label"] = cat["label"].astype("int64")
    cat = cat[cat["label"].isin(set(ident["label"]))]
    for c in cols:
        if cat[c].dtype == object:
            cat[c] = cat[c].astype(str)
    units = {c: _unit(c, zyx is not None) for c in cols}
    sp = None
    if zyx is not None:
        sp = {"zyx": zyx, "source": (spacing or {}).get("source")
              if isinstance(spacing, dict) else None}
    groups = [ColumnGroup("identity", ident, spacing=sp)]
    if cols:
        groups.append(ColumnGroup(
            "catalogue:epicycle", cat.reset_index(drop=True), units=units,
            params=dict(params or {}), channels=channels, spacing=sp,
            z_orientation=z_orientation))
    return groups


def edges_frame(rows):
    """The contact graph rows a Measure found (``label_a``, ``label_b``,
    ``contact_voxels``), or None."""
    if rows is None:
        return None
    import pandas as pd
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if df.empty or not {"label_a", "label_b", "contact_voxels"} <= set(
            df.columns):
        return None
    return df


def write_step4_measure(store, df, labels, *, labels_write_id: str, spacing,
                        channels=None, z_orientation=None, edges=None,
                        writer: str = "step4"):
    """One Measure into the region (``write_measure``), for the rows of *df*
    still active."""
    if "label_status" in df.columns:
        df = df[df["label_status"].fillna("active").astype(str) == "active"]
    groups = measure_groups(df, labels, spacing, channels=channels,
                            z_orientation=z_orientation)
    e = edges_frame(edges)
    kwargs: Dict[str, Any] = {}
    if e is not None:
        kwargs = {"edges": e, "adjacency_max_radius": ADJACENCY_RADIUS}
    return store.write_measure(groups, labels_write_id=labels_write_id,
                               writer=writer, **kwargs)


# ---------------------------------------------------------------------------
# A new segmentation of a stack (Reconstruct, and the copy)
# ---------------------------------------------------------------------------

def stack_input(workspace, record) -> Dict[str, Any]:
    from packages.epicycle_io.regions import make_ref
    src = (record or {}).get("source_stack_path") or ""
    out: Dict[str, Any] = {"display_name": record.get("display_name")}
    if record.get("legacy_key"):
        out["legacy_key"] = record["legacy_key"]
    if src:
        out["source"] = make_ref(src, workspace)
    return out


def _spacing_record(spacing) -> Optional[Dict[str, Any]]:
    zyx = _zyx(spacing)
    if zyx is None or min(zyx) <= 0:
        return None
    return {"zyx": zyx, "source": (spacing.get("source")
                                   if isinstance(spacing, dict) else None)}


def model_block(workspace, made_with) -> Optional[Dict[str, Any]]:
    """``run.json``'s ``model``, keyed by role, from Step 4's model snapshot
    (each file a ref with its fingerprint)."""
    from packages.epicycle_io.regions import model_record
    if not isinstance(made_with, dict):
        return None
    out = {}
    for role in ("lateral", "axial"):
        path = made_with.get(role)
        if not path:
            continue
        rec = model_record(path, workspace)
        for k in ("kind", "run_id", "bundle"):
            if made_with.get(k) is not None:
                rec[k] = made_with.get(k)
        out[role] = rec
    return out or None


def segment_into_region(workspace, record, labels, *, manifest=None,
                        made_with=None, backend: str = BACKEND_CELLPOSE,
                        writer: str = "step4", high_water=None,
                        lock_timeout: float = 60.0):
    """Write *labels* as a new segmentation of the record's stack (generation
    + 1, a new uid; the store moves the previous one's files to the stack's
    trash and sets its marks aside).  Returns ``(stack_id, LabelsWrite,
    store)``.  Runs on a worker (the pyramid and the TIFF copy)."""
    from packages.epicycle_io.regions import (
        RegionStore, TargetNotFoundError, ensure_stack, to_refs,
    )
    sid = str(record.get("stack_id"))
    target = (region_of(record) or (sid, record.get("target") or TARGET))[1]
    kind = str(record.get("target_kind") or target)
    arr = np.asarray(labels)
    if arr.dtype != np.uint32:
        if arr.size and (int(arr.min()) < 0 or int(arr.max()) > 2 ** 31 - 1):
            raise ValueError("labels outside 0 .. 2147483647")
        arr = arr.astype(np.uint32)
    ensure_stack(workspace, sid, display_name=record.get("display_name"),
                 input=stack_input(workspace, record),
                 spacing=_spacing_record(record.get("spacing")),
                 z_orientation=record.get("z_orientation"))
    try:
        store = RegionStore.open(workspace, sid, target,
                                 lock_timeout=lock_timeout)
    except TargetNotFoundError:
        store = RegionStore.open(workspace, sid, target, create=True,
                                 kind=kind, lock_timeout=lock_timeout)
    man = dict(manifest or {})
    settings = {k: man.get(k) for k in ("seg_config", "recon_config")
                if man.get(k) is not None} or None
    axes = man.get("axes") or record.get("predicted_axes") or None
    inp = {"axes_used": axes,
           "axes_from": ("manifest" if man.get("axes") else
                         "predicted_axes" if axes else None),
           "channel_kind": "cellpose_code",
           "channels": (man.get("seg_config") or {}).get("channels")}
    lw = store.segment(
        arr, backend=backend, model=model_block(workspace, made_with),
        settings=to_refs(settings, workspace) if settings else None,
        input=inp, spacing_used=_spacing_record(record.get("spacing")),
        source={"run_id": man.get("run_id")} if man.get("run_id") else None,
        writer=writer, high_water=high_water)
    return sid, lw, store


# ---------------------------------------------------------------------------
# The one-time copy of an earlier version's results into regions/
# (one layout: a fresh workspace never writes the earlier one; the earlier
# one is copied once, when asked)
# ---------------------------------------------------------------------------

class CopyRefused(RuntimeError):
    """The copy cannot run now (another program holds the workspace)."""


def _fp(path) -> Optional[Dict[str, Any]]:
    from packages.epicycle_io.regions import fingerprint
    try:
        return fingerprint(path) if path and Path(path).is_file() else None
    except OSError:
        return None


def _run_dict(store) -> Dict[str, Any]:
    try:
        return json.loads((store.folder / "run.json").read_text(
            encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_migration_block(store, block: Dict[str, Any]) -> None:
    """Add the copy's ``migration`` block to ``run.json`` under the target's
    lock (every later rewrite of ``run.json`` keeps a key it does not know).
    Written LAST: only this block makes a copied target complete for a
    second run of the copy."""
    from packages.epicycle_io import regions_files as RF
    with RF.write_lock(store.folder, store.lock_timeout,
                       must_exist=store.folder / "run.json"):
        run = json.loads((store.folder / "run.json").read_text(
            encoding="utf-8"))
        run["migration"] = block
        RF.write_json_atomic(store.folder / "run.json", run)


def _manifest_for(labels_path) -> Dict[str, Any]:
    p = Path(labels_path).parent / "manifest.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def measure_still_current(df, labels, record) -> Tuple[bool, str]:
    """An earlier table still describes the labels when its rows and the
    labels name the same cells, each with the volume its voxels give (in the
    voxel size the Measure recorded, or in voxels): only removals happened
    after the Measure.  A record without ``measured_spacing`` (a Measure
    that did not record its units) is not current."""
    from packages.epicycle_io.regions import measure_identity
    if "measured_spacing" not in (record or {}):
        return False, "the earlier Measure did not record its voxel size"
    ident = measure_identity(labels, None).set_index("label")
    rows = df.set_index(df["label"].astype(int))
    if set(rows.index) != set(ident.index):
        return False, "its rows and the labels name different cells"
    if "area" in rows.columns:
        zyx = _zyx(record.get("measured_spacing"))
        vox = ident["volume_vox"].astype(float).to_numpy()
        got = rows["area"].astype(float).reindex(ident.index).to_numpy()
        ok = np.allclose(got, vox, rtol=1e-6)
        if not ok and zyx:
            ok = np.allclose(got, vox * float(np.prod(zyx)), rtol=1e-6)
        if not ok:
            return False, "a cell's volume differs from its labels"
    return True, ""


def finalize_still_current(record) -> bool:
    """Finalized after the Measure, measured after the last labels change,
    and the files the size Finalize saw."""
    fa, ma = record.get("finalized_at"), record.get("measured_at")
    ca = record.get("labels_changed_at")
    if not fa or not ma or str(fa) < str(ma):
        return False
    if ca and str(ma) < str(ca):
        return False
    fp = record.get("finalized_fingerprint")
    if not isinstance(fp, dict):
        return False
    for key, path in (("labels", record.get("labels_path")),
                      ("csv", record.get("qc_features_csv"))):
        want = fp.get(key)
        try:
            size = os.path.getsize(path) if path else None
        except OSError:
            size = None
        if not want or size is None or int(want[0]) != int(size):
            return False
    return True


def copy_prediction_cache(workspace, legacy_name: str, sid: str) -> int:
    """Copy an earlier stack-name-keyed prediction cache to the cells
    segmentation's place keyed by stack id; its meta gains ``target`` and
    ``stack_id``.  Copies (the earlier files stay), never overwrites;
    returns the number of files copied."""
    from . import _step4_models as M
    old_dir = Path(workspace) / "artifacts" / "step4" / "prediction_cache"
    new_dir = old_dir / TARGET
    found = M.find_prediction_cache(old_dir, legacy_name)
    files = found.get("files") or {}
    if not files:
        return 0
    new_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for view, paths in files.items():
        for kind, src in zip(("flows", "probs", "masks"), paths):
            if not src or not Path(src).is_file():
                continue
            dst = M.cache_array_path(new_dir, sid, view, kind)
            if dst.exists():
                continue
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            n += 1
    meta = found.get("meta")
    mpath = M.cache_meta_path(new_dir, sid)
    if isinstance(meta, dict) and not mpath.exists():
        meta = dict(meta)
        meta["target"] = TARGET
        meta["stack_id"] = sid
        tmp = mpath.with_name(mpath.name + ".tmp")
        tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        os.replace(tmp, mpath)
        n += 1
    return n


#: Result keys dropped when a copied result has no current table.
_MEASURE_KEYS = ("measured_at", "measured_cells", "measured_spacing",
                 "measured_z_orientation", "finalized_at",
                 "finalized_fingerprint", "finalized_ids", "qc_tier_map")


def _copy_one(workspace, sid: str, stack: Dict[str, Any],
              res: Dict[str, Any], *, plugin_version: str,
              lock_timeout: float, force: bool = False,
              hook: Optional[Callable[[str, str], None]] = None
              ) -> Dict[str, Any]:
    """Copy one result; fill ``res`` in place; return its report entry.
    *hook* (tests) is called with ``(stack_id, step)`` between the steps."""
    import pandas as pd
    import tifffile
    from packages.epicycle_io.regions import (
        RegionStore, TargetNotFoundError, read_stack,
    )
    def _step(name):
        if hook is not None:
            hook(sid, name)
    legacy = dict(res.get("legacy_paths") or {})
    key = str(stack.get("legacy_key") or stack.get("display_name") or sid)
    entry: Dict[str, Any] = {"legacy_key": key, "read": [], "written": [],
                             "rows_dropped": [], "stale": None,
                             "refused": None}
    flat = {**{k: v for k, v in stack.items() if k != "results"},
            **{k: v for k, v in res.items() if k != "legacy_paths"},
            **legacy, "stack_id": sid}
    labels_path = legacy.get("labels_path") or ""
    if not labels_path or not Path(labels_path).is_file():
        # nothing in 3D to copy (a prediction at most)
        entry["cache_files"] = copy_prediction_cache(workspace, key, sid)
        res["layout_copied_at"] = _now()
        if res.get("status") in ("reconstructed", "qc_extracted",
                                 "finalized", "smoothed"):
            res["status"] = "unprocessed"
            entry["stale"] = "its labels file was not found"
        return entry
    if (Path(workspace) / "regions" / sid / "stack.json").is_file():
        try:
            other = (read_stack(workspace, sid).get("input") or {}).get(
                "legacy_key")
        except Exception:      # noqa: BLE001
            other = None
        if other and other != key:
            entry["refused"] = (f"regions/{sid} belongs to {other}; "
                                f"{key} was not copied")
            return entry
    try:
        store = RegionStore.open(workspace, sid, TARGET,
                                 lock_timeout=lock_timeout)
    except TargetNotFoundError:
        store = None
    run = _run_dict(store) if store is not None else {}
    mig = run.get("migration") or {}
    if mig.get("completed_at") and not force:
        entry["skipped"] = "copied before"
        _fill_result(workspace, sid, res, run, legacy, entry, flat=flat)
        return entry
    labels = tifffile.imread(labels_path)
    entry["read"].append(ws_ref(workspace, labels_path) or labels_path)
    csv = legacy.get("qc_features_csv") or ""
    df = None
    if csv and Path(csv).is_file():
        df = pd.read_csv(csv)
        entry["read"].append(ws_ref(workspace, csv) or csv)
    hw = int(labels.max()) if labels.size else 0
    if df is not None and "label" in df.columns and len(df):
        hw = max(hw, int(df["label"].max()))
    manifest = _manifest_for(labels_path)
    backend = BACKEND_CELLPOSE if manifest else BACKEND_IMPORT
    seg = run.get("segmentation") or {}
    if store is not None and seg.get("writer") == "step4_migration" and \
            not force:
        # a copy interrupted after its labels: keep them, finish the rest
        lw_id = (run.get("labels") or {}).get("write_id")
        uid = seg.get("uid")
        entry["resumed"] = True
    else:
        _sid, lw, store = segment_into_region(
            workspace, flat, labels, manifest=manifest,
            made_with=res.get("made_with"), backend=backend,
            writer="step4_migration", high_water=hw,
            lock_timeout=lock_timeout)
        lw_id, uid = lw.write_id, lw.segmentation_uid
        entry["written"].append(f"regions/{sid}/{TARGET}/labels")
    _step("labels")
    measured = False
    if df is not None and "label" in df.columns:
        status = df["label_status"] if "label_status" in df.columns else None
        active = df if status is None else df[
            status.fillna("active").astype(str) == "active"]
        gone = sorted(set(int(v) for v in df["label"]) - set(
            int(v) for v in active["label"]))
        if gone:
            entry["rows_dropped"] = gone
            if not entry.get("resumed"):
                store.append_edit({"kind": "migration", "ids_retired": gone,
                                   "note": "rows of removed cells in the "
                                           "earlier features file"})
        ok, why = measure_still_current(active, labels, flat)
        if ok:
            adj = Path(csv).with_name(f"{key}_adjacency.csv")
            edges = None
            if adj.is_file():
                edges = pd.read_csv(adj)
                entry["read"].append(ws_ref(workspace, adj) or str(adj))
            write_step4_measure(
                store, active, labels, labels_write_id=lw_id,
                spacing=flat.get("measured_spacing"),
                z_orientation=flat.get("measured_z_orientation"),
                edges=edges, writer="step4_migration")
            measured = True
            entry["written"].append(f"regions/{sid}/{TARGET}/cell_features")
        else:
            entry["stale"] = why
    _step("measure")
    original = legacy.get("original_labels_path") or ""
    if not original or not Path(original).is_file():
        # never loaded in Step 4, so never edited: the backend's own output
        original = labels_path
    border = legacy.get("border_cells_path") or ""
    block = {
        "legacy_key": key, "plugin_version": plugin_version,
        "legacy_paths": {k: ws_ref(workspace, v) or v
                         for k, v in legacy.items() if v},
        "marks_csv": ws_ref(workspace, csv) if csv else None,
        "legacy_fingerprints": {"labels": _fp(labels_path),
                                "csv": _fp(csv) if csv else None},
        "original_labels": ws_ref(workspace, original),
        "border_cells": ws_ref(workspace, border) if border and Path(
            border).is_file() else None,
        "segmentation_uid": uid,
        "measure_copied": measured,
        "completed_at": _now(),
    }
    entry["cache_files"] = copy_prediction_cache(workspace, key, sid)
    _step("cache")
    _write_migration_block(store, block)
    _step("run_json")
    _fill_result(workspace, sid, res, _run_dict(store), legacy, entry,
                 flat=flat)
    return entry


def _fill_result(workspace, sid, res, run, legacy, entry, *, flat) -> None:
    """The state record of a copied result: its region, the refs it keeps,
    and the status the region supports."""
    mig = run.get("migration") or {}
    res["region"] = {"stack_id": sid, "target": TARGET}
    res["layout_copied_at"] = _now()
    res["original_labels_ref"] = mig.get("original_labels")
    res["original_uid"] = mig.get("segmentation_uid")
    if mig.get("border_cells"):
        res["border_cells_ref"] = mig["border_cells"]
    prob = legacy.get("prob_path")
    if prob and Path(prob).is_file():
        res["prob_ref"] = ws_ref(workspace, prob)
    labels = run.get("labels") or {}
    if labels.get("n_labels") is not None:
        res["n_cells"] = labels["n_labels"]
    if not measure_current(run):
        if res.get("status") in ("qc_extracted", "finalized", "smoothed"):
            res["status"] = "reconstructed"
        for k in _MEASURE_KEYS:
            res.pop(k, None)
        return
    m = run.get("measure") or {}
    res["measured_cells"] = m.get("n_rows", res.get("measured_cells"))
    if res.get("status") == "finalized":
        if finalize_still_current(flat):
            table = ((m.get("table") or {}).get("parquet") or {})
            # the same three things Finalize records: the marks by the
            # region's annotations.csv as the copy left it
            res["finalized_ids"] = {
                "labels": labels.get("write_id"),
                "table": table.get("write_id"),
                "marks": marks_sig(Path(workspace) / "regions" / sid
                                   / TARGET / "annotations.csv")}
        else:
            res["status"] = "qc_extracted"
            res.pop("finalized_at", None)
            entry["stale"] = entry.get("stale") or \
                "it was edited after it was finalized"
    res.pop("finalized_fingerprint", None)


def keep_v2_copy(workspace) -> Optional[Path]:
    """Copy the schema-2 ``step4_state.json`` byte for byte to
    ``step4_state.v2.json`` once (never overwritten)."""
    ws = Path(workspace)
    main, v2copy = ws / "step4_state.json", ws / "step4_state.v2.json"
    if v2copy.exists() or not main.is_file():
        return v2copy if v2copy.exists() else None
    try:
        data = json.loads(main.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema_version") != 2:
        return None
    tmp = v2copy.with_name(".step4_state_v2.tmp")
    shutil.copy2(main, tmp)
    os.replace(tmp, v2copy)
    return v2copy


def copy_layout(workspace, state: Dict[str, Any], *,
                plugin_version: str = "",
                progress: Optional[Callable[[int, int, str], None]] = None,
                force: Iterable[str] = (),
                lock_timeout: float = 60.0,
                hook: Optional[Callable[[str, str], None]] = None
                ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Copy every result of a converted state into ``regions/``; return the
    new state (NOT saved: the caller saves it last) and the report (also
    added to ``regions/MIGRATION_REPORT.json``).

    In order: the schema-2 state file kept as ``step4_state.v2.json`` (once);
    the workspace lock taken (refused while another program holds it); then
    per stack, in stack-id order: its labels as a new segmentation (backend
    ``cellpose_useg3d``, or ``import`` when no run manifest is beside them),
    its measured table when it still describes the labels (else the result
    is ``reconstructed`` and wants Measure again), its contact graph, the
    removed rows' ids on one ``migration`` edit line, its prediction cache,
    and ``run.json``'s ``migration`` block last.  A second run skips a target
    whose block is written and finishes one whose block is not (by the
    record's key, never by a folder's existence).  Nothing is deleted.
    *force* names stacks to copy again (their earlier files changed since
    the first copy)."""
    from packages.epicycle_io.regions import ensure_regions
    from packages.epicycle_io.state_store import WorkspaceLock
    ws = Path(workspace)
    lock = WorkspaceLock(str(ws))
    if not lock.acquire():
        raise CopyRefused("another program has this workspace open")
    try:
        keep_v2_copy(ws)
        ensure_regions(ws)
        state = copy.deepcopy(state)
        force = {str(f) for f in force}
        todo = copy_todo(state, force)
        report = {"at": _now(), "plugin_version": plugin_version,
                  "stacks": {}}
        for k, sid in enumerate(todo):
            stack = state["stacks"][sid]
            if progress is not None:
                progress(k, len(todo), str(stack.get("display_name") or sid))
            report["stacks"][sid] = _copy_one(
                workspace, sid, stack, stack["results"][TARGET],
                plugin_version=plugin_version, lock_timeout=lock_timeout,
                force=sid in force, hook=hook)
        if progress is not None:
            progress(len(todo), len(todo), "")
        state["layout_copied_at"] = _now()
        state["migration"] = {
            "done": not any(e.get("refused") for e in
                            report["stacks"].values()),
            "at": _now(), "plugin_version": plugin_version,
            "state_v2_copy": "step4_state.v2.json",
            "legacy_dirs": ["artifacts/step4/runs", "artifacts/step4/qc"]}
        _write_report(ws, report)
        return state, report
    finally:
        lock.release()


def copy_todo(state: Dict[str, Any], force: Iterable[str] = ()) -> List[str]:
    """The stack ids :func:`copy_layout` copies, in its order.  A stack in
    *force* is copied again: its region keys are dropped from *state* (in
    place)."""
    force = {str(f) for f in force}
    todo = []
    for sid in sorted(state.get("stacks") or {}):
        stack = state["stacks"][sid]
        res = (stack.get("results") or {}).get(TARGET)
        if not isinstance(res, dict):
            continue
        if sid in force:
            res.pop("region", None)
            res.pop("layout_copied_at", None)
        if res.get("region") or res.get("layout_copied_at"):
            continue
        if (res.get("status") or "unprocessed") == "unprocessed" and \
                not res.get("legacy_paths"):
            continue
        todo.append(sid)
    return todo


def _write_report(ws: Path, report: Dict[str, Any]) -> None:
    from packages.epicycle_io import regions_files as RF
    path = ws / "regions" / "MIGRATION_REPORT.json"
    runs: List[Any] = []
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
        runs = list(old.get("runs") or []) if isinstance(old, dict) else []
    except (OSError, ValueError):
        pass
    runs.append(report)
    RF.write_json_atomic(path, {"schema": "epicycle.migration_report",
                                "schema_version": 1, "runs": runs})


def changed_since_copy(workspace, state: Dict[str, Any]) -> List[str]:
    """Stack ids whose earlier labels or features file changed after the copy
    recorded it (an earlier EpiCycle edited it after the copy): their region
    does not hold those edits."""
    out = []
    for sid in sorted(state.get("stacks") or {}):
        folder = Path(workspace) / "regions" / sid / TARGET
        try:
            run = json.loads((folder / "run.json").read_text(
                encoding="utf-8"))
        except (OSError, ValueError):
            continue
        mig = run.get("migration") or {}
        fps = mig.get("legacy_fingerprints") or {}
        lp = mig.get("legacy_paths") or {}
        for key, rel in (("labels", lp.get("labels_path")),
                         ("csv", lp.get("qc_features_csv"))):
            want = fps.get(key)
            if want and rel and _fp(ws_path(workspace, rel)) != want:
                out.append(sid)
                break
    return out
