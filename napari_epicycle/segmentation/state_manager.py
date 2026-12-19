"""Per-stack segmentation workflow state persistence (Step 4).

Tracks each stack through the Step 4 pipeline:
    unprocessed → predicted → reconstructed → qc_extracted ("measured")
    → finalized, with ``failed`` for a Predict / Reconstruct that failed
    with nothing later to fall back on.

State lives in ``{workspace}/step4_state.json`` (schema 3), at the
workspace root beside ``step1_state.json`` / ``step2_state.json`` /
``step3_state.json``.  Schema 3 keys every stack by its ``stack_id`` (the
folder name of its results under ``regions/``; the file name is kept as
``display_name``, and an earlier state's key as ``legacy_key``).  A stack's
results live per segmentation (``results[target]``; one segmentation,
``cells``, today), each pointing at its region folder; the workspace-wide
``targets`` hold what each segmentation is.  The controller still names a
stack by its file name: every accessor takes that name (or the stack id)
and returns one flat record, the stack's facts and the active
segmentation's result together.

A schema-2 file (every earlier EpiCycle) is read and converted IN MEMORY
(``migrate_v2_to_v3``); while its results still sit in the earlier layout
(``layout_pending``) nothing is saved: Step 4 shows them read-only until the
one-time copy into ``regions/`` (``_step4_layout_copy``), whose last step is
the first schema-3 save (``save(layout_copy=True)``).  Before the first
schema-3 file replaces a schema-2 one, the schema-2 file is copied byte for
byte to ``step4_state.v2.json``, and that copy is never overwritten.

A workspace whose state still sits at the earlier
``artifacts/step4/step4_state.json`` is read from there and moved once:
written to the root, the old copy renamed aside as
``step4_state.json.moved-<stamp>`` (an adopt reads it and moves nothing).
Loading never silently discards a file it cannot read: the file is
renamed aside where it was read (``step4_state.json.corrupt-<stamp>``) and
Step 4 falls back to the backup, then the legacy
``{workspace}/stack_segmentation_state.json`` (schema 1, migrated in
memory), then an empty state.  If the rename itself
fails, ``save_blocked`` refuses every save so the unreadable file is never
overwritten (invariant I-4).  The adopt path (``load(write=False)``) renames
nothing and writes nothing.  Saves are atomic (mkstemp + fsync +
``os.replace``) and rotate the previous good file to
``artifacts/step4/state_backup/step4_state.json.bak``.  The legacy file is
read, never written (I-15).  A file whose ``schema_version`` is above this
version's was written by a newer EpiCycle: it is read as a read-only "newer"
state (``newer_schema``) -- nothing renamed, nothing reconciled, every save
refused -- and a newer backup is never restored from nor rotated away.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from . import _step4_text as T


VALID_STATUSES = (
    "unprocessed",
    "predicted",
    "segmented",        # legacy only: migrated to "failed"
    "reconstructed",
    "qc_extracted",
    "smoothed",         # legacy only: migrated to "qc_extracted"
    "finalized",
    "failed",
)

_SCHEMA_VERSION = 3
#: Every EpiCycle up to 0.1.6 wrote schema 2: read, converted in memory.
_V2_SCHEMA_VERSION = 2
_LEGACY_SCHEMA_VERSION = 1

#: The one segmentation every workspace has, made without a click (the
#: first one is named "cells"; a second one is a later brick's).
DEFAULT_TARGET = "cells"

#: The facts of a STACK, shared by every segmentation of it (the rest of a
#: flat record belongs to the active segmentation's result).
STACK_KEYS = frozenset({
    "display_name", "legacy_key", "origin", "source_stack_path",
    "stack_shape", "n_channels", "axes", "axes_how", "dtype",
    "axes_override", "spacing", "z_orientation",
})

#: Where an earlier version's result files were (the labels, the features
#: file with the marks, the Reset original, the removed border cells).  In a
#: converted state they sit under ``results[target]["legacy_paths"]``, read
#: only while the result has not been copied into ``regions/`` (Step 4's
#: read-only mode); after the copy nothing reads them.  Step 4's working
#: files (the probability map, the caches) stay ordinary result keys.
LEGACY_PATH_KEYS = (
    "labels_path", "qc_features_csv", "original_labels_path",
    "border_cells_path",
)

LEGACY_STATE_FILENAME = "stack_segmentation_state.json"

# Metadata keys cleared on a backward transition (Reset to Original, and a
# Reconstruct over an existing 3D result).
_QC_METADATA_KEYS = (
    "qc_features_csv", "qc_tier_map", "channel_name_map",
    "border_cells_path", "smoothed_cache_path",
    "measured_at", "measured_cells",
    "measured_spacing", "measured_z_orientation",
    "smoothed_at", "n_thin_kept",
    "finalized_at", "finalized_fingerprint", "finalized_ids",
    "border_cells_ref",
)


def step4_state_path(workspace: str) -> Path:
    """The state file: at the workspace root, like Steps 1-3's."""
    return Path(workspace) / StackStateManager.STATE_FILENAME


def step4_artifacts_state_path(workspace: str) -> Path:
    """Where the state lived before 2026-09-29; read and moved once."""
    return (Path(workspace) / "artifacts" / "step4"
            / StackStateManager.STATE_FILENAME)


def step4_backup_path(workspace: str) -> Path:
    return (Path(workspace) / "artifacts" / "step4" / "state_backup"
            / (StackStateManager.STATE_FILENAME + ".bak"))


def legacy_state_path(workspace: str) -> Path:
    return Path(workspace) / LEGACY_STATE_FILENAME


def step4_v2_copy_path(workspace: str) -> Path:
    """The one-time byte copy of the schema-2 file, written before the first
    schema-3 file replaces it, and never overwritten."""
    return Path(workspace) / "step4_state.v2.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_target(kind: str = DEFAULT_TARGET, *,
                display_name: Optional[str] = None,
                backend: str = "cellpose_useg3d") -> Dict[str, Any]:
    """A segmentation record.  ``backend`` is what makes its results
    (``cellpose_useg3d`` today; ``import``, and the reserved ``native3d`` and
    ``derive``, are accepted on a record and have no route yet)."""
    return {"display_name": display_name or kind, "kind": kind,
            "backend": backend, "created_at": _now(), "pair_partner": None,
            "settings": {"active_model": None, "start_from": None}}


def _empty_state() -> Dict[str, Any]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "stacks": {},
        "session": {"active_target": DEFAULT_TARGET},
        "targets": {DEFAULT_TARGET: _new_target()},
        "target_order": [DEFAULT_TARGET],
        "active_stack": None,
        "last_updated": None,
        "migrated_from_legacy_at": None,
    }


def _empty_v2() -> Dict[str, Any]:
    return {
        "schema_version": _V2_SCHEMA_VERSION,
        "stacks": {},
        "session": {},
        "active_stack": None,
        "last_updated": None,
        "migrated_from_legacy_at": None,
    }


def _read_json(path: Path):
    """``(data, ok)``: ``ok`` is False for an unreadable / non-JSON file."""
    try:
        return json.loads(path.read_text(encoding="utf-8")), True
    except (OSError, ValueError, UnicodeDecodeError):
        return None, False


def _good_v2(data) -> bool:
    """A readable schema-2 state.  A wrong-typed ``stacks`` or ``session``
    is NOT good: it is quarantined, never silently emptied (audit D12)."""
    if not isinstance(data, dict) or data.get("schema_version") != _V2_SCHEMA_VERSION:
        return False
    for key in ("stacks", "session"):
        if key in data and not isinstance(data[key], dict):
            return False
    return True


def _good_v3(data) -> bool:
    """A readable schema-3 state (the same wrong-type rule, and every stack
    record's ``results`` a dict)."""
    if not isinstance(data, dict) or data.get("schema_version") != _SCHEMA_VERSION:
        return False
    for key in ("stacks", "session", "targets"):
        if key in data and not isinstance(data[key], dict):
            return False
    for rec in (data.get("stacks") or {}).values():
        if isinstance(rec, dict) and not isinstance(rec.get("results", {}), dict):
            return False
    return True


def _good_state(data) -> bool:
    return _good_v2(data) or _good_v3(data)


def _newer_schema(data) -> Optional[int]:
    """The schema of a state a NEWER EpiCycle wrote, else None."""
    v = data.get("schema_version") if isinstance(data, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return v if v > _SCHEMA_VERSION else None


def _merge_over_empty(data: Dict[str, Any]) -> Dict[str, Any]:
    """A good schema-3 dict merged over the empty state (unknown keys kept)."""
    state = _empty_state()
    state.update(copy.deepcopy(data))
    for key in ("stacks", "session", "targets"):
        if not isinstance(state.get(key), dict):
            state[key] = {}
    state["stacks"] = {
        str(k): v for k, v in state["stacks"].items() if isinstance(v, dict)
    }
    for rec in state["stacks"].values():
        if not isinstance(rec.get("results"), dict):
            rec["results"] = {}
    if not state["targets"]:
        state["targets"] = {DEFAULT_TARGET: _new_target()}
    order = [t for t in (state.get("target_order") or []) if t in state["targets"]]
    order += [t for t in state["targets"] if t not in order]
    state["target_order"] = order
    if state["session"].get("active_target") not in state["targets"]:
        state["session"]["active_target"] = order[0]
    return state


def _stem(name: str) -> str:
    return Path(str(name)).stem or str(name)


def assign_stack_ids(names: Iterable[str], *, taken: Iterable[str] = (),
                     known: Optional[Dict[str, str]] = None
                     ) -> Dict[str, str]:
    """``{name: stack_id}`` for *names*, taken in SORTED order so a second
    run gives the same ids.  ``known`` holds ids already given (a region's
    ``stack.json`` naming the record as its ``legacy_key``): they are kept
    and never given again.  Each other id is the file stem made a handle,
    unique ignoring case against *taken* and every id given here."""
    from packages.epicycle_io.regions_ids import make_stack_id
    known = dict(known or {})
    used = {str(t).casefold() for t in taken}
    used |= {v.casefold() for v in known.values()}
    out: Dict[str, str] = {}
    for name in sorted(str(n) for n in names):
        if name in known:
            out[name] = known[name]
            continue
        sid = make_stack_id(_stem(name), used)
        used.add(sid.casefold())
        out[name] = sid
    return out


def migrate_v2_to_v3(data: Dict[str, Any], *,
                     known_ids: Optional[Dict[str, str]] = None,
                     taken: Iterable[str] = ()) -> Dict[str, Any]:
    """Schema 2 → schema 3, IN MEMORY and lossless; the input is not mutated.

    Each record becomes ``stacks[stack_id]``: the stack's facts at its top
    (``display_name`` and ``legacy_key`` = the old key), the rest under
    ``results["cells"]``, whose file paths move under ``legacy_paths``
    (read only until the results are copied into ``regions/``).  The session's
    ``active_model`` and ``start_from`` become the cells segmentation's
    settings; ``ticked`` and ``active_stack`` name stack ids.  Unknown keys
    are kept where they were."""
    src = copy.deepcopy(data) if isinstance(data, dict) else {}
    out = _empty_state()
    for key, val in src.items():
        if key not in ("schema_version", "stacks", "session", "active_stack"):
            out[key] = val
    out["schema_version"] = _SCHEMA_VERSION
    out["converted_from_schema"] = _V2_SCHEMA_VERSION
    stacks_in = {str(k): v for k, v in (src.get("stacks") or {}).items()
                 if isinstance(v, dict)}
    session = dict(src.get("session") or {})
    ticked = [str(n) for n in (session.get("ticked") or [])]
    active = src.get("active_stack")
    names = set(stacks_in) | set(ticked) | ({str(active)} if active else set())
    ids = assign_stack_ids(names, taken=taken, known=known_ids)
    stacks: Dict[str, Any] = {}
    for name in sorted(names):
        rec = stacks_in.get(name) or {}
        sid = ids[name]
        stack = {"display_name": name, "legacy_key": name, "results": {}}
        result: Dict[str, Any] = {}
        legacy: Dict[str, Any] = {}
        for key, val in rec.items():
            if key in STACK_KEYS:
                stack[key] = val
            elif key in LEGACY_PATH_KEYS:
                legacy[key] = val
            else:
                result[key] = val
        stack["display_name"] = name
        stack["legacy_key"] = name
        if legacy:
            result["legacy_paths"] = legacy
        if result or name in stacks_in:
            result.setdefault("status", "unprocessed")
            stack["results"][DEFAULT_TARGET] = result
        stacks[sid] = stack
    out["stacks"] = stacks
    settings = out["targets"][DEFAULT_TARGET]["settings"]
    settings["active_model"] = session.pop("active_model", None)
    settings["start_from"] = session.pop("start_from", None)
    session["ticked"] = [ids[n] for n in ticked]
    session["active_target"] = DEFAULT_TARGET
    out["session"] = session
    out["active_stack"] = ids.get(str(active)) if active else None
    return out


def needs_layout_copy(state: Dict[str, Any], *,
                      converted: bool = True) -> bool:
    """The state holds results the region store does not have yet: a result
    with no ``region`` and not copied (``layout_copied_at``) that names an
    earlier version's labels or features file, or -- in a state converted
    from schema 2 -- any result past ``unprocessed`` (its prediction cache is
    copied too).  Only the first segmentation's results count: an earlier
    version had no other, so another segmentation never makes a workspace
    read-only."""
    from ._targets import FIRST_TARGET
    for rec in (state.get("stacks") or {}).values():
        for target, res in ((rec or {}).get("results") or {}).items():
            if target != FIRST_TARGET:
                continue
            if not isinstance(res, dict) or res.get("region") or \
                    res.get("layout_copied_at"):
                continue
            lp = res.get("legacy_paths") or {}
            if lp.get("labels_path") or lp.get("qc_features_csv"):
                return True
            if converted and (res.get("status") or "unprocessed") not in (
                    "unprocessed", "failed"):
                return True
    return False


def drop_adopted_outside_first(state: Dict[str, Any]) -> Dict[str, int]:
    """Results of a segmentation other than the first that name an earlier
    version's files (no region, an earlier-layout labels or features path)
    are removed, IN PLACE: such a result can only have been taken from the
    earlier version's run folders by mistake.  Returns ``{target: n}``."""
    from ._targets import FIRST_TARGET
    dropped: Dict[str, int] = {}
    for rec in (state.get("stacks") or {}).values():
        results = (rec or {}).get("results") or {}
        for target in [t for t in results if t != FIRST_TARGET]:
            res = results[target]
            if not isinstance(res, dict) or res.get("region"):
                continue
            lp = res.get("legacy_paths") or {}
            if lp.get("labels_path") or lp.get("qc_features_csv") or \
                    res.get("labels_path"):
                results.pop(target)
                dropped[target] = dropped.get(target, 0) + 1
    return dropped


def _norm(p) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(p))))


def _strings_in(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings_in(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings_in(v)


def _infer_root(state) -> Optional[str]:
    """The workspace a state was written in, for a file older than the
    ``workspace_root`` key: the part of a RECORD's stored absolute path
    before its ``artifacts/step4`` folder -- Step 4's own outputs only.  A
    model path is never used: an imported model may live in another
    workspace's artifacts (live driver B0-1b)."""
    stacks = state.get("stacks") if isinstance(state, dict) else None
    if not isinstance(stacks, dict):
        return None
    def _parts(rec):
        # schema 3: a stack's facts, each result and its earlier-layout paths
        yield rec
        for res in (rec.get("results") or {}).values():
            if isinstance(res, dict):
                yield res
                if isinstance(res.get("legacy_paths"), dict):
                    yield res["legacy_paths"]

    for rec in (part for r in stacks.values() if isinstance(r, dict)
                for part in _parts(r)):
        for key, val in rec.items():
            if key in ("made_with", "predicted_with") or not isinstance(
                    val, str) or not os.path.isabs(val):
                continue
            parts = Path(val).parts
            for i in range(1, len(parts) - 1):
                if parts[i] == "artifacts" and parts[i + 1] == "step4":
                    return str(Path(*parts[:i]))
    return None


def reroot_paths(obj, old_root: str, new_root: str):
    """``(new_obj, n)``: every absolute path string under *old_root*
    rewritten under *new_root* (the rest kept as it is)."""
    old = _norm(old_root)
    count = [0]

    def walk(x):
        if isinstance(x, str):
            if os.path.isabs(x):
                n = _norm(x)
                if n == old or n.startswith(old + os.sep):
                    rel = os.path.relpath(os.path.abspath(x),
                                          os.path.abspath(old_root))
                    count[0] += 1
                    return str(Path(new_root) / rel) if rel != "." \
                        else str(new_root)
            return x
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        return x

    return walk(obj), count[0]


def _model_label(path: str) -> str:
    try:
        return Path(str(path)).name or str(path)
    except Exception:      # noqa: BLE001
        return str(path)


def _external_model(lateral: str, axial: str) -> Optional[Dict[str, Any]]:
    if not lateral:
        return None
    return {
        "lateral": lateral, "axial": axial or lateral,
        "lateral_label": _model_label(lateral),
        "axial_label": _model_label(axial or lateral),
        "kind": "external",
        "run_id": None, "bundle": None,
        "lateral_rel": None, "axial_rel": None,
    }


def migrate_v1_to_v2(data: Dict[str, Any]) -> Dict[str, Any]:
    """Schema 1 → schema 2, in memory and lossless.

    The input is not mutated.  Every key the table does not name is kept
    as it is -- including schema 1's session keys, which today's widgets
    still read until brick B1a rebuilds the panel.
    """
    out = _empty_v2()
    src = copy.deepcopy(data) if isinstance(data, dict) else {}
    for key, val in src.items():
        if key not in ("schema_version", "stacks", "session"):
            out[key] = val
    out["schema_version"] = _V2_SCHEMA_VERSION

    session = dict(src.get("session") or {})
    folder = session.get("input_stacks_dir") or ""
    session["stack_folders"] = [folder] if folder else []
    mode = session.get("model_source")
    active = None
    try:
        mode = int(mode) if mode is not None else None
    except (TypeError, ValueError):
        mode = None
    if mode == 1:
        active = _external_model(session.get("lateral_model_path", "") or "",
                                 session.get("axial_model_path", "") or "")
    elif mode == 0:
        pack = session.get("model_pack_path") or ""
        if pack and Path(pack).is_file():
            payload, ok = _read_json(Path(pack))
            if ok and isinstance(payload, dict):
                lat = str(payload.get("lateral_model") or "")
                ax = str(payload.get("axial_model") or "")
                if lat and ax and Path(lat).exists() and Path(ax).exists():
                    active = _external_model(lat, ax)
    # mode 2 (Pretrained): the name was never saved -> no model.
    session["active_model"] = active
    out["session"] = session

    stacks = {}
    for name, rec in (src.get("stacks") or {}).items():
        if not isinstance(rec, dict):
            continue
        rec = dict(rec)
        status = rec.get("status")
        if status == "segmented":
            # A Reconstruct started and never finished.  Infer the status
            # from what the record holds (audit D7): an earlier result is
            # kept; only a record with nothing later becomes "failed".
            rec["failed_stage"] = "reconstruct"
            if rec.get("qc_features_csv"):
                rec["status"] = "qc_extracted"
            elif rec.get("labels_path"):
                rec["status"] = "reconstructed"
            else:
                rec["status"] = "failed"
        elif status == "smoothed":
            rec["status"] = "qc_extracted"
        stacks[str(name)] = rec
    out["stacks"] = stacks
    out["active_stack"] = src.get("active_stack")
    out["last_updated"] = src.get("last_updated")
    return out


def _quarantine(path: Path) -> Optional[str]:
    """Rename an unreadable state file aside; its new name, or None."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = f"{path}.corrupt-{stamp}"
    n = 1
    while os.path.exists(target):
        target = f"{path}.corrupt-{stamp}-{n}"
        n += 1
    try:
        os.replace(str(path), target)
    except OSError:
        return None
    return os.path.basename(target)


class StackStateManager:
    """Manages per-stack workflow state with disk persistence."""

    STATE_FILENAME = "step4_state.json"
    LEGACY_STATE_FILENAME = LEGACY_STATE_FILENAME

    def __init__(self) -> None:
        self._state: Dict[str, Any] = _empty_state()
        self._workspace: str = ""
        #: Every save refuses while True (an unreadable file could not be
        #: set aside, or an adopt saw one and has not re-loaded yet).
        self.save_blocked: bool = False
        #: An adopt saw an unreadable file: the next user action that saves
        #: must call ``load(ws)`` (write mode) first, which sets it aside.
        self.needs_write_load: bool = False
        #: Where the in-memory state came from: new / backup / legacy /
        #: empty / newer.
        self.loaded_from: str = "empty"
        #: The schema of a state file a newer EpiCycle wrote: read-only,
        #: every save refused, nothing reconciled.  None otherwise.
        self.newer_schema: Optional[int] = None
        #: The schema the file on disk had (2 for an earlier EpiCycle's,
        #: converted in memory), or None for a schema-3 / new state.
        self.converted_from: Optional[int] = None
        #: A converted state whose results are not in ``regions/`` yet:
        #: shown read-only, nothing saved until the one-time copy.
        self.layout_pending: bool = False
        #: A schema-3 file an earlier EpiCycle set aside (its backup, or a
        #: ``.corrupt-`` file) that is newer than the schema-2 file it
        #: wrote over it, with ``regions/`` present: ``(path, data)``.
        self.recovery_candidate = None
        #: results the last load dropped from a non-first segmentation
        self.dropped_at_load = 0
        #: The schema-2 file a converted state was read from (copied to
        #: ``step4_state.v2.json`` before the first schema-3 save).
        self._v2_source: Optional[Path] = None
        self._notices: List[str] = []
        self._logs: List[str] = []
        #: The segmentation every accessor reads and writes while set
        #: (``for_target``): a job's finish writes the segmentation it was
        #: launched on, whichever one is active by then.
        self._scope: Optional[str] = None

    # ------------------------------------------------------------------
    # Messages for the controller (drained)
    # ------------------------------------------------------------------

    def take_notices(self) -> List[str]:
        """User-facing notices from the last load (drained)."""
        out, self._notices = self._notices, []
        return out

    def take_logs(self) -> List[str]:
        """Log-only lines from the last load (drained)."""
        out, self._logs = self._logs, []
        return out

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------

    def load(self, workspace: str, *, write: bool = True) -> Dict[str, Any]:
        """Load the state of *workspace*, then re-root it (a COPIED
        workspace, live driver 2026-09-29): every stored path under the
        workspace the state was written in moves under this one.  A write
        load saves the re-rooted state at once; an adopt keeps it in memory
        only."""
        self._pending_move = None
        state = self._load_file(workspace, write=write)
        # Re-root BEFORE anything is saved: a save stamps the current
        # workspace as workspace_root (live driver: the move to the root
        # used to save first, so the copy's paths were never re-rooted).
        n = 0
        old = self._state.get("workspace_root") or _infer_root(self._state)
        if old and _norm(old) != _norm(workspace):
            self._state, n = reroot_paths(self._state, old, workspace)
            self._state["workspace_root"] = str(workspace)
            if n:
                self._logs.append(T.STATE_REROOTED.format(n=n, old=old))
                print(f"[STEP4-STATE] re-rooted {n} paths from {old} to "
                      f"{workspace}")
            state = self._state
        pending = self._pending_move
        self._pending_move = None
        if pending is not None and write:
            self._move_to_root(pending)       # saves the re-rooted state
        elif n and write and not self.save_blocked:
            try:
                self.save()
            except Exception as exc:      # noqa: BLE001
                print(f"[STEP4-STATE] re-rooted state not saved: {exc}")
        return state

    def _load_file(self, workspace: str, *, write: bool = True
                   ) -> Dict[str, Any]:
        """Load the state of *workspace*.

        ``write=False`` is the shared-workspace ADOPT path: nothing is
        renamed or written; an unreadable file leaves an empty state with
        ``save_blocked`` and ``needs_write_load`` set.
        """
        self._workspace = workspace
        self.save_blocked = False
        self.needs_write_load = False
        self.newer_schema = None
        self.converted_from = None
        self.layout_pending = False
        self.recovery_candidate = None
        self.dropped_at_load = 0
        self._v2_source = None
        self._notices = []
        self._logs = []
        path = step4_state_path(workspace)
        old = step4_artifacts_state_path(workspace)
        if not path.exists() and old.exists():
            path = old                      # the earlier place: moved below
        if path.exists():
            data, ok = _read_json(path)
            if ok and _newer_schema(data) is not None:
                # Nothing of it is read as schema 2, nothing renamed.
                self._state = _empty_state()
                self.loaded_from = "newer"
                self.newer_schema = _newer_schema(data)
                print(f"[STEP4-STATE] {path.name} is schema "
                      f"{self.newer_schema} (newer): read-only")
                return self._state
            if ok and _good_state(data):
                self._state = self._adopt_data(data)
                self.loaded_from = "new"
                self._check_legacy_newer()
                if self.converted_from is not None:
                    self._v2_source = path
                    self.recovery_candidate = self._find_recovery(data)
                if path == old and write and not self.layout_pending:
                    self._pending_move = old  # moved by load(), re-rooted
                return self._state
            if not write:
                self._state = _empty_state()
                self.loaded_from = "empty"
                self.save_blocked = True
                self.needs_write_load = True
                self._logs.append(T.STATE_UNREADABLE_ON_ADOPT)
                print(f"[STEP4-STATE] adopt: {path} unreadable; nothing renamed")
                return self._state
            saved_as = _quarantine(path)
            print(f"[STEP4-STATE] {path.name} unreadable -> "
                  f"{saved_as or 'RENAME FAILED'}")
            if saved_as is None:
                self.save_blocked = True
                self._notices.append(T.STATE_SAVE_BLOCKED)
            self._fallback_after_bad_file(saved_as)
            return self._state
        # No new file: the legacy file, read-only, migrated in memory.
        state = self._read_legacy()
        if state is not None:
            self._state = state
            self.loaded_from = "legacy"
        else:
            self._state = _empty_state()
            self.loaded_from = "empty"
        # an older EpiCycle may have set this version's file aside and
        # never saved its own: offered back too
        self.recovery_candidate = self._find_recovery(None)
        return self._state

    def _move_to_root(self, old: Path) -> None:
        """Write the state at the root, then rename the old copy aside
        (``.moved-<stamp>``).  A failed write leaves the old file where it
        was, so nothing is ever lost."""
        try:
            if not self.save():
                return
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-STATE] move to the root failed: {exc}; "
                  f"{old} kept")
            return
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        target = f"{old}.moved-{stamp}"
        n = 1
        while os.path.exists(target):
            target = f"{old}.moved-{stamp}-{n}"
            n += 1
        try:
            os.replace(str(old), target)
        except OSError as exc:
            print(f"[STEP4-STATE] old state not renamed aside: {exc}")
            return
        self._logs.append(T.STATE_MOVED_TO_ROOT.format(
            file=os.path.basename(target)))
        print(f"[STEP4-STATE] state moved to the workspace root; the old "
              f"copy is {os.path.basename(target)}")

    def _fallback_after_bad_file(self, saved_as: Optional[str]) -> None:
        name = saved_as or self.STATE_FILENAME
        bak = step4_backup_path(self._workspace)
        if bak.exists():
            data, ok = _read_json(bak)
            if ok and _good_state(data):
                self._state = self._adopt_data(data)
                self.loaded_from = "backup"
                self._notices.append(
                    T.STATE_RESTORED_FROM_BACKUP.format(file=name))
                return
        state = self._read_legacy()
        if state is not None:
            self._state = state
            self.loaded_from = "legacy"
            self._notices.append(T.STATE_RESTORED_FROM_LEGACY.format(file=name))
            return
        self._state = _empty_state()
        self.loaded_from = "empty"
        self._notices.append(T.STATE_STARTED_EMPTY.format(file=name))

    def _read_legacy(self) -> Optional[Dict[str, Any]]:
        legacy = legacy_state_path(self._workspace)
        if not legacy.exists():
            return None
        data, ok = _read_json(legacy)
        if not ok or not isinstance(data, dict) or (
                data.get("schema_version") != _LEGACY_SCHEMA_VERSION):
            self._logs.append(T.STATE_LEGACY_UNREADABLE)
            print(f"[STEP4-STATE] legacy {legacy.name} unreadable; left as is")
            return None
        state = migrate_v1_to_v2(data)
        state["migrated_from_legacy_at"] = _now()
        print(f"[STEP4-STATE] migrated legacy {legacy.name} in memory "
              f"({len(state['stacks'])} stacks)")
        return self._adopt_data(state)

    # ------------------------------------------------------------------
    # Schema 2 → 3 (in memory) and the recovery of a set-aside schema 3
    # ------------------------------------------------------------------

    def region_ids_by_legacy_key(self) -> Dict[str, str]:
        """``{legacy_key: stack_id}`` of the stacks a copy into ``regions/``
        already made (their ``stack.json`` names the old record key), so a
        second conversion gives every record the same id."""
        out: Dict[str, str] = {}
        root = Path(self._workspace) / "regions" if self._workspace else None
        if root is None or not root.is_dir():
            return out
        for folder in sorted(root.iterdir()):
            sj = folder / "stack.json"
            if not folder.is_dir() or not sj.is_file():
                continue
            data, ok = _read_json(sj)
            key = ((data or {}).get("input") or {}).get("legacy_key") \
                if ok and isinstance(data, dict) else None
            if key and key not in out:
                out[str(key)] = folder.name
        return out

    def _region_folders(self) -> List[str]:
        root = Path(self._workspace) / "regions" if self._workspace else None
        if root is None or not root.is_dir():
            return []
        return [p.name for p in root.iterdir() if p.is_dir()]

    def _adopt_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """A good schema-2 or schema-3 dict as the in-memory schema-3 state;
        a schema-2 one is converted (``converted_from``, ``layout_pending``)."""
        if _good_v3(data):
            state = _merge_over_empty(data)
            dropped = drop_adopted_outside_first(state)
            for target, n in dropped.items():
                rec = (state.get("targets") or {}).get(target) or {}
                self._logs.append(T.STATE_ADOPTED_DROPPED.format(
                    target=str(rec.get("display_name") or target),
                    results=T.count_phrase(n, "earlier-version result")))
            # the caller saves the dropped state at once when it may write,
            # so the line is said once, not at every load
            self.dropped_at_load = sum(dropped.values())
            self.layout_pending = needs_layout_copy(state, converted=False)
            return state
        known = self.region_ids_by_legacy_key()
        taken = [f for f in self._region_folders() if f not in known.values()]
        state = _merge_over_empty(migrate_v2_to_v3(
            data, known_ids=known, taken=taken))
        self.converted_from = _V2_SCHEMA_VERSION
        self.layout_pending = needs_layout_copy(state)
        print(f"[STEP4-STATE] schema 2 read as schema 3 in memory "
              f"({len(state['stacks'])} stacks; copy "
              f"{'pending' if self.layout_pending else 'not needed'})")
        return state

    def _find_recovery(self, v2_data) -> Optional[tuple]:
        """A schema-3 state an earlier EpiCycle set aside (it renamed the
        file ``.corrupt-<stamp>``, or left it as the backup) and then wrote
        this schema-2 file over, or wrote nothing (*v2_data* None: no main
        file): offered back, never put back silently.

        Offered whenever one is there, whatever the dates: the older
        version's schema-2 file is always written AFTER it set this one
        aside, so its date says nothing about which holds the newer work.
        The newest good schema-3 candidate (by its own ``last_updated``) is
        the one offered."""
        ws = Path(self._workspace)
        if not (ws / "regions").is_dir():
            return None
        cands = [step4_backup_path(self._workspace)]
        cands += sorted(ws.glob(self.STATE_FILENAME + ".corrupt-*"))
        best = None
        for cand in cands:
            if not cand.is_file():
                continue
            data, ok = _read_json(cand)
            if not ok or not _good_v3(data):
                continue
            stamp = str(data.get("last_updated") or "")
            if best is None or stamp >= best[2]:
                best = (cand, data, stamp)
        if best is None:
            return None
        print(f"[STEP4-STATE] a set-aside schema-3 state is offered back "
              f"over the {'schema-2' if v2_data else 'missing'} file: "
              f"{best[0].name}")
        return best[0], best[1]

    def restore_recovery(self) -> bool:
        """Put the offered schema-3 state back as ``step4_state.json``; the
        schema-2 file is renamed aside (``.v2-after-v3-<stamp>``), never
        deleted.  True when it was put back (then reload)."""
        cand = self.recovery_candidate
        if not cand or not self._workspace:
            return False
        src, _data = cand
        main = step4_state_path(self._workspace)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        aside = Path(f"{main}.v2-after-v3-{stamp}")
        try:
            tmp = main.with_name(".step4_state_recover.tmp")
            shutil.copy2(str(src), str(tmp))
            if main.exists():
                os.replace(str(main), str(aside))
            os.replace(str(tmp), str(main))
        except OSError as exc:
            print(f"[STEP4-STATE] recovery not put back: {exc}")
            return False
        self.recovery_candidate = None
        print(f"[STEP4-STATE] {src.name} put back; the schema-2 file is "
              f"{aside.name}")
        return True

    def apply_layout_copy(self, state: Dict[str, Any]) -> None:
        """The copy's result: the state whose results now name their region
        folders.  The caller then saves it with ``save(layout_copy=True)``."""
        self._state = _merge_over_empty(state)
        self.layout_pending = needs_layout_copy(self._state)

    def state_copy(self) -> Dict[str, Any]:
        """A deep copy of the in-memory state (for a worker)."""
        return copy.deepcopy(self._state)

    def _check_legacy_newer(self) -> None:
        """Name, once, a legacy file an older build wrote after migration."""
        legacy = legacy_state_path(self._workspace)
        if not legacy.exists():
            return
        data, ok = _read_json(legacy)
        if not ok or not isinstance(data, dict):
            return
        stamp = str(data.get("last_updated") or "")
        since = str(self._state.get("migrated_from_legacy_at") or "")
        if not stamp or stamp <= since:
            return
        if self._state.get("legacy_newer_noticed") == stamp:
            return
        self._state["legacy_newer_noticed"] = stamp
        self._notices.append(T.STATE_LEGACY_NEWER)
        print(f"[STEP4-STATE] legacy file newer ({stamp} > {since})")

    def save(self, workspace: Optional[str] = None, *,
             layout_copy: bool = False) -> bool:
        """Atomic write (mkstemp + fsync + ``os.replace``) with ``.bak``.

        Returns False, writing nothing, while ``save_blocked``, while the
        results still wait for the copy into ``regions/`` (``layout_pending``;
        the copy's own last step passes ``layout_copy=True``), or without a
        workspace.  Before a schema-3 file first replaces a schema-2 one, the
        schema-2 file is copied byte for byte to ``step4_state.v2.json``.  A
        failed write raises and leaves the previous file.
        """
        ws = workspace or self._workspace
        if not ws:
            return False
        if self.save_blocked or self.newer_schema is not None:
            print("[STEP4-STATE] save refused: "
                  + ("save_blocked" if self.save_blocked else "newer file"))
            return False
        path = step4_state_path(ws)
        base = path.parent
        if path.exists():
            cur, cur_ok = _read_json(path)
            if cur_ok and _newer_schema(cur) is not None:
                # A newer EpiCycle wrote it while this session had it open.
                self.newer_schema = _newer_schema(cur)
                self._logs.append(T.STATE_NEWER_REFUSED.format(
                    action="Save", v=self.newer_schema))
                print(f"[STEP4-STATE] save refused: {path.name} turned "
                      f"schema {self.newer_schema} since the load")
                return False
        if self.layout_pending and not layout_copy:
            print("[STEP4-STATE] save refused: the results are not copied "
                  "into the new layout yet")
            return False
        base.mkdir(parents=True, exist_ok=True)
        current_v2 = False
        if path.exists():
            cur, cur_ok = _read_json(path)
            current_v2 = bool(cur_ok and _good_v2(cur))
        src = path if current_v2 else None
        if src is None and self._v2_source is not None and \
                self._v2_source.is_file() and \
                _good_v2(_read_json(self._v2_source)[0]):
            src = self._v2_source          # still under artifacts/step4
        if src is not None and not step4_v2_copy_path(ws).exists():
            # The one-time copy of the schema-2 file, BEFORE anything
            # replaces it; never overwritten.
            v2copy = step4_v2_copy_path(ws)
            try:
                tmp = v2copy.with_name(".step4_state_v2.tmp")
                shutil.copy2(str(src), str(tmp))
                os.replace(str(tmp), str(v2copy))
                print(f"[STEP4-STATE] schema-2 file kept as {v2copy.name}")
            except OSError as exc:
                print(f"[STEP4-STATE] save refused: the schema-2 copy "
                      f"could not be written: {exc}")
                return False
        if path.exists():
            # The backup only ever holds a file that parses (audit D12).
            current, ok = _read_json(path)
            # ... and never replaces a backup a newer EpiCycle wrote.
            if ok and _good_state(current) and _newer_schema(
                    _read_json(step4_backup_path(ws))[0]) is None:
                try:
                    bak = step4_backup_path(ws)
                    bak.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(str(path), str(bak))
                except OSError:
                    pass                      # rotation is best-effort

        self._state["schema_version"] = _SCHEMA_VERSION
        self._state["last_updated"] = _now()
        # the workspace these paths belong to, for the re-root on a copy
        self._state["workspace_root"] = str(ws)

        fd, tmp_path = tempfile.mkstemp(
            suffix=".tmp", prefix=".step4_state_", dir=str(base),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self._state, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, str(path))
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        src = self._v2_source
        self._v2_source = None
        if src is not None and src != path and src.is_file() and \
                src == step4_artifacts_state_path(ws):
            # the schema-2 file under artifacts/step4: its byte copy is kept,
            # so it is renamed aside like any moved state (never deleted)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            try:
                os.replace(str(src), f"{src}.moved-{stamp}")
            except OSError as exc:
                print(f"[STEP4-STATE] old state not renamed aside: {exc}")
        return True

    def flush(self) -> bool:
        """Immediate save."""
        return self.save()

    # ------------------------------------------------------------------
    # Names, stack ids and the active segmentation
    # ------------------------------------------------------------------

    @property
    def active_target(self) -> str:
        t = (self._state.get("session") or {}).get("active_target")
        targets = self._state.get("targets") or {}
        if t in targets:
            return t
        order = self._state.get("target_order") or list(targets)
        return order[0] if order else DEFAULT_TARGET

    def targets(self) -> Dict[str, Any]:
        """``{target: record}`` (a copy): what each segmentation is."""
        return copy.deepcopy(self._state.get("targets") or {})

    @property
    def scope_target(self) -> str:
        """The segmentation the accessors act on: the one a ``for_target``
        block names, else the active one."""
        t = self._scope
        if t and t in (self._state.get("targets") or {}):
            return t
        return self.active_target

    @contextlib.contextmanager
    def for_target(self, target: Optional[str]):
        """Every accessor inside the block reads and writes *target*'s
        results and settings (None, or a segmentation that is gone: the
        active one).  Blocks nest."""
        before = self._scope
        self._scope = target or None
        try:
            yield self
        finally:
            self._scope = before

    def target_order(self) -> List[str]:
        """The segmentations in the order they were made."""
        targets = self._state.get("targets") or {}
        order = [t for t in (self._state.get("target_order") or [])
                 if t in targets]
        return order + [t for t in targets if t not in order]

    def target_record(self, target: str) -> Dict[str, Any]:
        """What *target* is (a copy; {} when unknown)."""
        rec = (self._state.get("targets") or {}).get(target)
        return copy.deepcopy(rec) if isinstance(rec, dict) else {}

    def target_name(self, target: Optional[str] = None) -> str:
        """The display name of *target* (the active one by default)."""
        t = target or self.active_target
        rec = (self._state.get("targets") or {}).get(t) or {}
        return str(rec.get("display_name") or t)

    def target_kind(self, target: Optional[str] = None) -> str:
        """The kind word of *target* (``cells``, ``nuclei``, ...): a free
        word, never checked against a list."""
        t = target or self.active_target
        rec = (self._state.get("targets") or {}).get(t) or {}
        return str(rec.get("kind") or t)

    def name_taken(self, display_name: str, *, but: Optional[str] = None
                   ) -> bool:
        """True when another segmentation shows *display_name* (case
        ignored)."""
        fold = str(display_name or "").strip().casefold()
        skip = str(but).casefold() if but else None   # handles ignore case
        for t, rec in (self._state.get("targets") or {}).items():
            if t.casefold() == skip:
                continue
            if str((rec or {}).get("display_name") or t).casefold() == fold \
                    or t.casefold() == fold:
                return True
        return False

    def add_target(self, kind: str, display_name: str, *,
                   backend: str = "cellpose_useg3d",
                   settings: Optional[Dict[str, Any]] = None,
                   taken: Iterable[str] = ()) -> str:
        """Make a segmentation; return its handle (the folder name of its
        results: made from the name, unique ignoring case against every
        segmentation and *taken*, fixed from now on).  No stack gets a
        result until something is made for it."""
        from packages.epicycle_io.regions_ids import make_target_id
        targets = self._state.setdefault("targets", {})
        name = str(display_name or kind).strip() or str(kind)
        handle = make_target_id(name, list(targets) + list(taken))
        rec = _new_target(str(kind), display_name=name, backend=backend)
        if settings:
            rec["settings"] = copy.deepcopy(settings)
        targets[handle] = rec
        self._state.setdefault("target_order", []).append(handle)
        return handle

    def rename_target(self, target: str, display_name: str) -> None:
        """Change the name on screen only (the handle stays)."""
        rec = (self._state.get("targets") or {}).get(target)
        if not isinstance(rec, dict):
            raise KeyError(target)
        rec["display_name"] = str(display_name).strip()

    def remove_target(self, target: str) -> None:
        """Forget *target*: its record and every stack's result for it.
        The last segmentation cannot go.  The active one moves to the first
        that is left."""
        targets = self._state.get("targets") or {}
        if target not in targets:
            raise KeyError(target)
        if len(targets) <= 1:
            raise ValueError("the last segmentation cannot be removed")
        targets.pop(target)
        self._state["target_order"] = [
            t for t in (self._state.get("target_order") or [])
            if t != target]
        for rec in (self._state.get("stacks") or {}).values():
            (rec.get("results") or {}).pop(target, None)
        for t, rec in targets.items():
            if (rec or {}).get("pair_partner") == target:
                rec["pair_partner"] = None
        session = self._state.setdefault("session", {})
        if session.get("active_target") == target:
            session["active_target"] = self.target_order()[0]

    def set_active_target(self, target: str) -> None:
        if target not in (self._state.get("targets") or {}):
            raise KeyError(target)
        self._state.setdefault("session", {})["active_target"] = target

    def target_settings(self, target: Optional[str] = None
                        ) -> Dict[str, Any]:
        """The settings *target* keeps (a copy)."""
        with self.for_target(target):
            return copy.deepcopy(self._settings())

    def set_target_settings(self, target: Optional[str] = None,
                            **values: Any) -> None:
        """Merge *values* into *target*'s settings."""
        with self.for_target(target):
            st = self._settings()
            for k, v in values.items():
                st[k] = copy.deepcopy(v)

    def result_status(self, stack_name: str, target: str) -> str:
        """The status of *stack_name*'s result for *target*."""
        with self.for_target(target):
            return self.get_stack_status(stack_name)

    def stacks_with_result(self, target: str) -> List[str]:
        """The display names of the stacks that hold a result folder for
        *target* in ``regions/``."""
        out = []
        for sid, rec in (self._state.get("stacks") or {}).items():
            res = (rec.get("results") or {}).get(target) or {}
            if isinstance(res, dict) and res.get("region"):
                out.append(self.display_name_of(sid) or sid)
        return out

    def stack_id_of(self, name: Optional[str]) -> Optional[str]:
        """The stack id a controller name stands for: the id itself, else the
        stack whose display name (or earlier key) is *name*, ignoring case."""
        if not name:
            return None
        stacks = self._state.get("stacks") or {}
        name = str(name)
        if name in stacks:
            return name
        fold = name.casefold()
        for sid, rec in stacks.items():
            if str(rec.get("display_name") or "").casefold() == fold:
                return sid
        for sid, rec in stacks.items():
            if str(rec.get("legacy_key") or "").casefold() == fold:
                return sid
        return None

    def display_name_of(self, sid: Optional[str]) -> Optional[str]:
        rec = (self._state.get("stacks") or {}).get(sid or "")
        if not isinstance(rec, dict):
            return None
        return str(rec.get("display_name") or sid)

    def _ensure_sid(self, name: str) -> str:
        """The stack id of *name*, given now when the stack is new (the file
        stem made a handle, unique ignoring case against every other stack
        and every folder under ``regions/``)."""
        sid = self.stack_id_of(name)
        if sid is not None:
            return sid
        name = str(name)
        known = self.region_ids_by_legacy_key()
        own = known.get(name)
        stacks = self._state["stacks"]
        if own and own not in stacks:
            sid = own
        else:
            taken = list(stacks) + self._region_folders()
            sid = assign_stack_ids([name], taken=taken)[name]
        stacks[sid] = {"display_name": name, "results": {}}
        return sid

    def _result(self, sid: str, create: bool = False) -> Dict[str, Any]:
        rec = self._state["stacks"][sid]
        results = rec.setdefault("results", {})
        target = self.scope_target
        if target not in results:
            if not create:
                return {}
            results[target] = {"status": "unprocessed"}
        return results[target]

    def _flat(self, sid: str) -> Dict[str, Any]:
        """One flat record: the stack's facts, then the active
        segmentation's result (its earlier-layout paths only while it has no
        region folder), and ``stack_id``."""
        rec = self._state["stacks"][sid]
        out = {k: v for k, v in rec.items() if k != "results"}
        res = (rec.get("results") or {}).get(self.scope_target) or {}
        for k, v in res.items():
            out[k] = v
        if not res.get("region"):
            for k, v in (res.get("legacy_paths") or {}).items():
                out.setdefault(k, v)
        else:
            out.update(self._region_view(res["region"], sid))
        out.setdefault("status", "unprocessed")
        out["stack_id"] = sid
        return copy.deepcopy(out)

    def _region_view(self, region, sid) -> Dict[str, Any]:
        """Read-only keys of a result in ``regions/``: the store's copies
        (``labels_path`` = its ``labels.tif``, ``qc_features_csv`` = its
        ``cell_features.csv``, each only when on disk) for the readers that
        show or fingerprint a file, and the current write ids.  None of them
        is ever stored."""
        if not self._workspace or not isinstance(region, dict):
            return {}
        folder = (Path(self._workspace) / "regions"
                  / str(region.get("stack_id") or sid)
                  / str(region.get("target") or self.scope_target))
        out: Dict[str, Any] = {}
        tif, csv = folder / "labels.tif", folder / "cell_features.csv"
        data, ok = _read_json(folder / "run.json")
        labels = ((data or {}).get("labels") or {}) if ok and \
            isinstance(data, dict) else {}
        tiff = labels.get("tiff") if isinstance(labels.get("tiff"),
                                                dict) else {}
        if tif.is_file() and tiff.get("write_id") and \
                tiff.get("write_id") == labels.get("write_id"):
            # only a copy of the current labels (a copy over the size
            # limit is not written; one left behind is out of date)
            out["labels_path"] = str(tif)
        measure = (data or {}).get("measure") if ok and \
            isinstance(data, dict) else None
        current = bool(measure) and measure.get("labels_revision") == (
            (data.get("labels") or {}).get("revision"))
        if csv.is_file() and current:
            # (a table left behind by a later edit is not the result's)
            out["qc_features_csv"] = str(csv)
        if ok and isinstance(data, dict):
            out["labels_write_id"] = (data.get("labels") or {}).get(
                "write_id")
            out["segmentation_uid"] = (data.get("segmentation") or {}).get(
                "uid")
            out["table_write_id"] = (((data.get("measure") or {}).get(
                "table") or {}).get("parquet") or {}).get("write_id") \
                if current else None
        from ._step4_region import marks_sig
        out["marks_sig"] = marks_sig(folder / "annotations.csv")
        return out

    #: Keys a flat record shows and nothing stores (``_region_view``).
    _VIEW_KEYS = ("stack_id", "results", "labels_write_id",
                  "segmentation_uid", "table_write_id", "marks_sig")

    def _put(self, sid: str, key: str, val: Any) -> None:
        rec = self._state["stacks"][sid]
        if key in self._VIEW_KEYS:
            return
        if key in STACK_KEYS:
            rec[key] = val
            return
        res = self._result(sid, create=True)
        if key in LEGACY_PATH_KEYS:
            if res.get("region"):
                print(f"[STEP4-STATE] {key} ignored on {sid}: its results "
                      f"are in regions/")
                return
            res.setdefault("legacy_paths", {})[key] = val
            return
        res[key] = val

    # ------------------------------------------------------------------
    # Stack status accessors (a controller name or a stack id)
    # ------------------------------------------------------------------

    def get_stack_status(self, stack_name: str) -> str:
        """Return status for a stack, default 'unprocessed'."""
        sid = self.stack_id_of(stack_name)
        if sid is None:
            return "unprocessed"
        return self._result(sid).get("status", "unprocessed")

    def set_stack_status(
        self, stack_name: str, status: str, **metadata: Any
    ) -> None:
        """Update status and optional metadata (a stack fact goes to the
        stack, the rest to the active segmentation's result)."""
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{status}', expected one of {VALID_STATUSES}"
            )
        sid = self._ensure_sid(stack_name)
        res = self._result(sid, create=True)
        res["status"] = status
        res["updated_at"] = _now()
        for key, val in metadata.items():
            self._put(sid, key, val)

    def update_record(self, stack_name: str, **fields: Any) -> None:
        """Set fields on a record, keeping its status."""
        self.set_stack_status(stack_name, self.get_stack_status(stack_name),
                              **fields)

    def get_record(self, stack_name: str) -> Dict[str, Any]:
        """A deep copy of the stack's flat record ({} when absent)."""
        sid = self.stack_id_of(stack_name)
        if sid is None:
            return {}
        return self._flat(sid)

    def restore_record(self, stack_name: str,
                       record: Optional[Dict[str, Any]]) -> None:
        """Put back a record taken with ``get_record`` (a failed save must
        not leave the in-memory record changed, audit D5); an empty or
        ``None`` record removes the active segmentation's result."""
        sid = self.stack_id_of(stack_name)
        if not record:
            if sid is not None:
                (self._state["stacks"][sid].get("results") or {}).pop(
                    self.scope_target, None)
            return
        if sid is None:
            sid = self._ensure_sid(record.get("display_name") or stack_name)
        rec = self._state["stacks"][sid]
        for key in list(rec):
            if key in STACK_KEYS and key not in record:
                rec.pop(key)
        res: Dict[str, Any] = {}
        region = record.get("region")
        for key, val in record.items():
            if key in self._VIEW_KEYS:
                continue
            if key in STACK_KEYS:
                rec[key] = copy.deepcopy(val)
            elif key in LEGACY_PATH_KEYS:
                if not region:
                    res.setdefault("legacy_paths", {})[key] = copy.deepcopy(val)
            elif key == "legacy_paths":
                res.setdefault("legacy_paths", {}).update(copy.deepcopy(val))
            else:
                res[key] = copy.deepcopy(val)
        rec.setdefault("results", {})[self.scope_target] = res

    def reconcile_with_disk(self, *, cache_dir, manifests,
                            workspace: Optional[str] = None
                            ) -> Dict[str, str]:
        """Bring every record in line with the files on disk (in memory;
        nothing is deleted).  A result in ``regions/`` owns its folder: it
        is checked against its ``run.json`` only, and an earlier version's
        run folders are never adopted into it.  Only results still in the
        earlier layout (before the copy) are checked against their files and
        may adopt a run manifest, as before."""
        if self.newer_schema is not None:
            return {}
        from ._step4_models import reconcile_records, reconcile_regions
        ws = workspace or self._workspace
        target = self.scope_target
        changes = reconcile_regions(self._state["stacks"], target=target,
                                    workspace=ws,
                                    measure_keys=_QC_METADATA_KEYS)
        from ._targets import FIRST_TARGET
        if target != FIRST_TARGET or (not self.converted_from
                                      and not self.layout_pending):
            # an earlier version's results belong to the first
            # segmentation: another one never adopts them
            return {self.display_name_of(k) or k: v
                    for k, v in changes.items()}
        # Before the copy: the earlier layout's rule, on a flat view of the
        # results that are not in regions/ yet, keyed by their old name.
        flat: Dict[str, Dict[str, Any]] = {}
        owner: Dict[str, str] = {}
        for sid, rec in self._state["stacks"].items():
            res = (rec.get("results") or {}).get(target)
            if isinstance(res, dict) and res.get("region"):
                continue
            name = str(rec.get("legacy_key") or rec.get("display_name")
                       or sid)
            flat[name] = {k: v for k, v in self._flat(sid).items()
                          if k != "legacy_paths"} if res is not None else {
                "status": "unprocessed"}
            owner[name] = sid
        regioned = {str(rec.get("legacy_key") or rec.get("display_name"))
                    for rec in self._state["stacks"].values()
                    if ((rec.get("results") or {}).get(target) or {}
                        ).get("region")}
        manifests = [m for m in (manifests or []) if not (
            isinstance(m, dict) and Path(str(m.get("source_stack_path") or
                                             "")).name in regioned)]
        legacy_changes = reconcile_records(
            flat, measure_keys=_QC_METADATA_KEYS, cache_dir=cache_dir,
            manifests=manifests)
        for name in legacy_changes:
            sid = owner.get(name) or self._ensure_sid(name)
            self.restore_record(sid, {**flat[name],
                                      "display_name": self.display_name_of(
                                          sid) or name})
        if legacy_changes:
            # an adopted run is a result in the earlier layout: read-only
            # until it is copied too
            self.layout_pending = needs_layout_copy(self._state)
        out = {self.display_name_of(k) or k: v for k, v in changes.items()}
        out.update(legacy_changes)
        return out

    def clear_stack_keys(self, stack_name: str, keys: Iterable[str]) -> None:
        sid = self.stack_id_of(stack_name)
        if sid is None:
            return
        rec = self._state["stacks"][sid]
        res = self._result(sid)
        for key in keys:
            if key in STACK_KEYS:
                rec.pop(key, None)
            res.pop(key, None)
            (res.get("legacy_paths") or {}).pop(key, None)

    def get_status_counts(self) -> Dict[str, int]:
        """Return {status: count} for dashboard display."""
        counts = {s: 0 for s in VALID_STATUSES}
        for sid in self._state["stacks"]:
            st = self._result(sid).get("status", "unprocessed")
            if st in counts:
                counts[st] += 1
        return counts

    def get_all_stack_statuses(self) -> Dict[str, str]:
        """Return {display name: status} for list coloring."""
        return {
            self.display_name_of(sid): self._result(sid).get(
                "status", "unprocessed")
            for sid in self._state["stacks"]
        }

    def all_records(self) -> Dict[str, Dict[str, Any]]:
        """``{display name: flat record}`` of every stack."""
        return {self.display_name_of(sid): self._flat(sid)
                for sid in self._state["stacks"]}

    def register_stacks(self, stack_names: list) -> None:
        """Ensure all stack names have records without overwriting existing."""
        for name in stack_names:
            sid = self._ensure_sid(name)
            self._result(sid, create=True)

    # ------------------------------------------------------------------
    # Active stack, ticks and model
    # ------------------------------------------------------------------

    @property
    def active_stack(self) -> Optional[str]:
        return self.display_name_of(self._state.get("active_stack"))

    @active_stack.setter
    def active_stack(self, stack_name: Optional[str]) -> None:
        self._state["active_stack"] = (self._ensure_sid(stack_name)
                                       if stack_name else None)

    def set_ticked(self, names: Iterable[str]) -> None:
        # a tick never creates a stack: an unknown name is kept as it is
        # (the panel lists only stacks it knows)
        self._state.setdefault("session", {})["ticked"] = [
            self.stack_id_of(str(n)) or str(n) for n in names]

    def get_ticked(self) -> List[str]:
        out = []
        for sid in (self._state.get("session", {}).get("ticked") or []):
            name = self.display_name_of(sid)
            out.append(name if name is not None else str(sid))
        return out

    def get_workbench_pins(self) -> List[str]:
        """The Workbench's pinned feature names, in the order they were
        pinned; one list for the whole workspace (every stack, every
        segmentation).  None pinned when the file holds no list."""
        raw = (self._state.get("session") or {}).get("workbench_pins")
        if not isinstance(raw, list):
            return []
        out: List[str] = []
        for name in raw:
            name = str(name)
            if name and name not in out:
                out.append(name)
        return out

    def set_workbench_pins(self, names: Iterable[str]) -> None:
        """Keep *names* as the pinned features (repeats dropped); an empty
        list removes the key, so a workspace that never pinned has none."""
        out: List[str] = []
        for name in names or ():
            name = str(name)
            if name and name not in out:
                out.append(name)
        session = self._state.setdefault("session", {})
        if out:
            session["workbench_pins"] = out
        else:
            session.pop("workbench_pins", None)

    def _settings(self) -> Dict[str, Any]:
        targets = self._state.setdefault("targets", {})
        rec = targets.setdefault(self.scope_target, _new_target(
            self.scope_target))
        st = rec.get("settings")
        if not isinstance(st, dict):
            st = rec["settings"] = {}
        return st

    def set_active_model(self, snapshot: Optional[Dict[str, Any]]) -> None:
        self._settings()["active_model"] = (
            copy.deepcopy(snapshot) if snapshot else None)

    def get_active_model(self) -> Optional[Dict[str, Any]]:
        snap = self._settings().get("active_model")
        return copy.deepcopy(snap) if isinstance(snap, dict) else None

    # ------------------------------------------------------------------
    # Backward transitions
    # ------------------------------------------------------------------

    def reset_to_unprocessed(self, stack_name: str) -> None:
        """Reset the active segmentation's result to unprocessed (the
        stack's own facts stay)."""
        sid = self._ensure_sid(stack_name)
        self._state["stacks"][sid].setdefault("results", {})[
            self.scope_target] = {"status": "unprocessed"}

    def reset_to_reconstructed(self, stack_name: str) -> None:
        """Reset to reconstructed, clearing every measure key (F5)."""
        sid = self._ensure_sid(stack_name)
        res = self._result(sid, create=True)
        res["status"] = "reconstructed"
        res["updated_at"] = _now()
        for key in _QC_METADATA_KEYS:
            res.pop(key, None)
            (res.get("legacy_paths") or {}).pop(key, None)

    # ------------------------------------------------------------------
    # Session metadata (workspace-level, not per-stack)
    # ------------------------------------------------------------------

    def get_session_metadata(self) -> Dict[str, Any]:
        """Return session metadata (folders, the last export, ...), with the
        active segmentation's ``start_from``."""
        out = dict(self._state.get("session", {}))
        out["start_from"] = self._settings().get("start_from")
        return out

    def set_session_metadata(self, **kwargs: Any) -> None:
        """Update session metadata (merged, not replaced); ``start_from``
        belongs to the active segmentation."""
        session = self._state.setdefault("session", {})
        for key, val in kwargs.items():
            if key == "start_from":
                self._settings()["start_from"] = val
            elif key not in ("ticked", "active_target"):
                session[key] = val

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _empty_state() -> Dict[str, Any]:
        return _empty_state()
