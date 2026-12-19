"""Low-level file rules shared by the region store: safe writes, the schema guard, refs, the lock.

Safe writes.  Every file is written to a temp name in its own folder, flushed to disk (fsync), then
put in place with ``os.replace``, so a crash leaves either the old file or the new one, never half
of one.  On Windows a replace fails while another program (Excel, Fiji) has the destination open;
:func:`replace_with_retry` waits a little and tries again, then raises ``PermissionError`` for the
caller to report as a held write.  (The retry is a copy of the plugin's helper of the same name:
this package may not import the plugin.)

The schema guard.  Every JSON file of the region contract carries a ``schema_version``.  A reader
that finds a version newer than it knows raises :class:`NewerSchemaError`; it renames, quarantines
and rewrites nothing, and the caller shows that result as read-only, naming the version.

The schema version is a whole number.  A missing one, or one written as ``2.0`` or ``"2"``, is not a
version this code knows: the file is shown read-only too, never guessed at.

Absolute paths.  No region file holds an absolute path, except the ``abs_hint`` beside a
workspace-relative ``ws_rel`` in a ref (:func:`make_ref`).  :func:`to_refs` turns every path in a
settings or model block into a ref, and :func:`model_record` records a model file (ref plus
fingerprint); :func:`assert_no_absolute_paths` refuses any path left over before a JSON file is
written.  A ref resolves through ``ws_rel`` when it has one, and never falls back to the absolute
hint then: a copied workspace must not read the original workspace's files.

Staleness never reads a file's modification time: a copy tool may reset them.  Fingerprints of
inputs outside the region are the size plus the SHA-1 of the first and last 4 MiB
(:func:`fingerprint`).

The lock.  Every read-modify-write of a ``run.json`` (and of the stack-level and region-level
records) holds a ``filelock`` on a ``.write.lock`` file in the same folder, so two writers, in one
process or two, cannot lose an update.  One lock object per lock file per process: the same thread
may take it again (nested calls), another thread or process waits.  The lock never makes a folder:
a lock on a folder that is gone (moved to the trash) is refused with :class:`FolderGoneError`, and so
is a safe write into one, so a late writer cannot bring a deleted result back as an empty folder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- errors

class RegionsError(Exception):
    """Base class of every refusal of the region store."""


class ReadOnlyError(RegionsError):
    """The result is read-only (a newer schema, or a closed store); nothing was written."""


class NewerSchemaError(ReadOnlyError):
    """A contract file carries a schema version newer than this code knows."""


class CorruptFileError(RegionsError):
    """A contract JSON file cannot be read; it is left exactly as found."""


class HeldWriteError(RegionsError):
    """A file another program holds open could not be replaced; nothing was changed."""


class LockBusyError(RegionsError):
    """Another writer holds the folder's lock past the caller's timeout; nothing was written."""


class FolderGoneError(RegionsError, FileNotFoundError):
    """The folder a write or a lock needs is gone (moved to the trash, or deleted outside)."""


#: the highest label id any region file may hold (int32-safe for every reader)
MAX_LABEL_ID = 2**31 - 1


# --------------------------------------------------------------------------- time

def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def stamp() -> str:
    """A sortable UTC stamp for trash and set-aside names."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


# --------------------------------------------------------------------------- safe writes

REPLACE_RETRY_TRIES = 10
REPLACE_RETRY_DELAY_S = 0.05

_os_replace = os.replace          # the one call every replace goes through (tests stand in for it)


def replace_with_retry(src, dst, *, tries: Optional[int] = None, delay: Optional[float] = None) -> None:
    """``os.replace(src, dst)``, retried on ``PermissionError``, then raised."""
    n = max(int(REPLACE_RETRY_TRIES if tries is None else tries), 1)
    wait = REPLACE_RETRY_DELAY_S if delay is None else delay
    for attempt in range(n):
        try:
            _os_replace(src, dst)
            return
        except PermissionError:
            if attempt == n - 1:
                raise
            time.sleep(wait)


def fsync_dir(path: Path) -> None:
    """Flush a folder's entry list where the platform allows it (not on Windows)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def long_path(path) -> str:
    """``path`` as text, with Windows' ``\\\\?\\`` prefix when it is too long for the plain limit."""
    text = str(Path(path).absolute())
    if os.name != "nt" or len(text) < 248 or text.startswith("\\\\?\\"):
        return text
    if text.startswith("\\\\"):
        return "\\\\?\\UNC\\" + text[2:]
    return "\\\\?\\" + text


def write_bytes_atomic(path, data: bytes, *, tries: Optional[int] = None, delay: Optional[float] = None) -> Path:
    """Write ``data`` to ``path`` by temp file + fsync + replace.  A failure leaves the old file.

    The folder must exist (callers that need one make it); a missing one raises
    :class:`FolderGoneError`, so a write never brings a trashed folder back."""
    dest = Path(path)
    if not dest.parent.is_dir():
        raise FolderGoneError(f"{dest.parent} is no longer there; {dest.name} was not written.")
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        replace_with_retry(tmp, str(dest), tries=tries, delay=delay)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    fsync_dir(dest.parent)
    return dest


def write_json_atomic(path, payload: Any) -> Path:
    """Write ``payload`` as indented UTF-8 JSON, refusing any absolute path outside an ``abs_hint``."""
    assert_no_absolute_paths(payload, where=Path(path).name)
    data = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    return write_bytes_atomic(path, data)


def sha1_bytes(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


# --------------------------------------------------------------------------- the schema guard

#: file name -> (schema word or None, the newest version this code knows)
SCHEMA_VERSIONS: Dict[str, tuple] = {
    "run.json": ("epicycle.region_target", 1),
    "stack.json": ("epicycle.region_stack", 1),
    "regions.json": ("epicycle.regions", 1),
    "geometry.json": (None, 1),
    "pairing.json": ("epicycle.region_pairing", 1),
    "tables.json": (None, 1),
    "tag_columns.json": ("epicycle.tag_columns", 1),
    "annotations.meta.json": (None, 1),
}


def known_version(path) -> int:
    name = Path(path).name
    if name in SCHEMA_VERSIONS:
        return SCHEMA_VERSIONS[name][1]
    if re.fullmatch(r"annotations\.gen\d+(?:-[0-9A-Za-z]+)?\.meta\.json", name):
        return SCHEMA_VERSIONS["annotations.meta.json"][1]
    raise KeyError(f"{name} is not a region contract file")


def read_contract_json(path) -> dict:
    """Read one contract JSON file, refusing a newer schema version without touching the file.

    Raises :class:`NewerSchemaError` (a newer version), :class:`CorruptFileError` (unreadable),
    ``FileNotFoundError`` (absent).  Unknown keys are returned as they are, so a rewrite keeps them.
    """
    p = Path(path)
    raw = p.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorruptFileError(f"{p.name} in {p.parent} cannot be read ({exc}); it was left as found.") from exc
    if not isinstance(data, dict):
        raise CorruptFileError(f"{p.name} in {p.parent} does not hold a record; it was left as found.")
    version = data.get("schema_version")
    known = known_version(p)
    if not isinstance(version, int) or isinstance(version, bool):
        raise NewerSchemaError(
            f"{p.name} in {p.parent} carries the schema version {version!r}, which is not a version this "
            "EpiCycle knows.  It is shown read-only and was left as found."
        )
    if version > known:
        raise NewerSchemaError(
            f"{p.name} in {p.parent} was written by a newer EpiCycle (schema version {version}; this "
            f"version reads up to {known}).  It is shown read-only; update EpiCycle to change it."
        )
    return data


# --------------------------------------------------------------------------- absolute paths, refs, fingerprints

#: a drive (``C:\\``, ``C:/``), a UNC or root-relative path (``\\\\server``, ``\\Users``) or a POSIX root
_ABS = re.compile(r"^(?:[A-Za-z]:[\\/]|[\\/])")


def _is_absolute_path_text(s: str) -> bool:
    return bool(_ABS.match(s))


def assert_no_absolute_paths(payload: Any, *, where: str = "record", _key: str = "") -> None:
    """Refuse an absolute path anywhere in ``payload`` except as the value of an ``abs_hint`` key."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            if k == "abs_hint":
                continue
            assert_no_absolute_paths(v, where=where, _key=f"{_key}.{k}" if _key else str(k))
    elif isinstance(payload, (list, tuple)):
        for i, v in enumerate(payload):
            assert_no_absolute_paths(v, where=where, _key=f"{_key}[{i}]")
    elif isinstance(payload, str) and _is_absolute_path_text(payload):
        raise RegionsError(
            f"{where}: {_key or 'a value'} holds the absolute path {payload!r}; region files hold "
            "workspace-relative refs only (make_ref)."
        )


def make_ref(path, workspace) -> dict:
    """A ref to a file outside the region: workspace-relative when possible, with an absolute hint."""
    p = Path(path).absolute()
    ws = Path(workspace).absolute()
    try:
        rel = PurePosixPath(*p.relative_to(ws).parts).as_posix()
    except ValueError:
        rel = None
    return {"ws_rel": rel, "abs_hint": str(p)}


def resolve_ref(ref: Optional[dict], workspace) -> Optional[Path]:
    """The file a ref names: ``ws_rel`` under ``workspace`` when the ref has one (None when that file
    is missing: the hint may name another workspace's file); the ``abs_hint`` only for a ref with no
    ``ws_rel`` (a file outside the workspace)."""
    if not ref:
        return None
    rel = ref.get("ws_rel")
    if rel:
        cand = Path(workspace) / Path(*PurePosixPath(rel).parts)
        return cand if cand.exists() else None
    hint = ref.get("abs_hint")
    if hint and Path(hint).exists():
        return Path(hint)
    return None


def to_refs(payload: Any, workspace) -> Any:
    """A copy of ``payload`` with every absolute path (text or ``Path``) replaced by its ref
    (:func:`make_ref`); everything else is kept as it is.  Use on a settings or model block before
    it goes into a region file."""
    if isinstance(payload, dict):
        return {k: (v if k == "abs_hint" else to_refs(v, workspace)) for k, v in payload.items()}
    if isinstance(payload, (list, tuple)):
        return [to_refs(v, workspace) for v in payload]
    if isinstance(payload, os.PathLike):
        payload = os.fspath(payload)
    if isinstance(payload, str) and _is_absolute_path_text(payload):
        return make_ref(payload, workspace)
    return payload


def model_record(path, workspace) -> dict:
    """The record of a model file: its name, its ref and its fingerprint (None when the file cannot
    be read: a built-in model name, a folder, or a file that is gone)."""
    p = Path(path)
    record = {"name": p.name, **make_ref(p, workspace)}
    try:
        record["fingerprint"] = fingerprint(p) if p.is_file() else None
    except OSError:
        record["fingerprint"] = None
    return record


FINGERPRINT_CHUNK = 4 * 1024 * 1024


def fingerprint(path) -> dict:
    """``{size, sha1_head_tail}``: the size and the SHA-1 of the first and last 4 MiB (the whole
    file when it is under 8 MiB).  A same-size edit in the middle of a large file goes unseen."""
    p = Path(path)
    size = p.stat().st_size
    chunk = int(FINGERPRINT_CHUNK)
    h = hashlib.sha1()
    with open(p, "rb") as f:
        if size < 2 * chunk:
            h.update(f.read())
        else:
            h.update(f.read(chunk))
            f.seek(size - chunk)
            h.update(f.read(chunk))
    return {"size": size, "sha1_head_tail": h.hexdigest()}


def _positive(zyx) -> Optional[list]:
    try:
        vals = [float(v) for v in zyx]
    except (TypeError, ValueError):
        return None
    if len(vals) != 3 or not all(v > 0 for v in vals):
        return None
    return vals


def same_spacing(a: Optional[dict], b: Optional[dict], tol: float = 0.5e-3) -> bool:
    """Two spacings ``{"zyx": [...]}`` are the same numbers to half a spin-box step (3 decimals),
    so a file's 0.10833 equals the 0.108 a spin box holds; their sources may differ.  ``None``
    equals only ``None``.  (Lifted from Step 1's voxel-spacing rules.)"""
    if not a or not b:
        return not a and not b
    za, zb = _positive(a.get("zyx") or ()), _positive(b.get("zyx") or ())
    if za is None or zb is None:
        return za is None and zb is None
    return all(abs(x - y) <= tol + 1e-12 for x, y in zip(za, zb))


# --------------------------------------------------------------------------- the lock

LOCK_NAME = ".write.lock"
_LOCKS: Dict[str, Any] = {}
_LOCKS_GUARD = threading.Lock()


def write_lock(folder, timeout: float = 60.0, *, must_exist=None):
    """The process-wide ``filelock.FileLock`` on ``folder/.write.lock`` (re-entrant per thread).

    ``folder`` must exist (:class:`FolderGoneError` otherwise).  ``must_exist`` names a file that has
    to be there once the lock is held (``run.json`` of a target): when it is not, the folder was
    trashed while this caller waited, and the lock is refused the same way."""
    import filelock

    path = os.path.normcase(str(Path(folder).absolute() / LOCK_NAME))
    with _LOCKS_GUARD:
        lock = _LOCKS.get(path)
        if lock is None:
            lock = filelock.FileLock(path, timeout=timeout)
            _LOCKS[path] = lock
    return _TimedLock(lock, timeout, folder, must_exist)


class _TimedLock:
    """Context manager taking the shared lock with this caller's timeout and a plain refusal."""

    def __init__(self, lock, timeout: float, folder, must_exist=None) -> None:
        self._lock, self._timeout, self._folder = lock, timeout, folder
        self._must_exist = must_exist

    def _gone(self) -> FolderGoneError:
        return FolderGoneError(f"{self._folder} is no longer there (it was deleted or moved); nothing was written.")

    def __enter__(self):
        import filelock

        if not Path(self._folder).is_dir():          # filelock would make the folder: refuse first
            raise self._gone()
        try:
            self._lock.acquire(timeout=self._timeout)
        except filelock.Timeout as exc:
            raise LockBusyError(
                f"Another writer is busy with {self._folder}; try again when it has finished."
            ) from exc
        if self._must_exist is not None and not Path(self._must_exist).exists():
            self._lock.release()
            _remove_if_only_lock(Path(self._folder))
            raise self._gone()
        return self

    def __exit__(self, *exc) -> None:
        self._lock.release()


def _remove_if_only_lock(folder: Path) -> None:
    """Remove a folder the lock itself brought back (it holds nothing but the lock file)."""
    try:
        names = [p.name for p in folder.iterdir()]
    except OSError:
        return
    if names and set(names) <= {LOCK_NAME}:
        try:
            (folder / LOCK_NAME).unlink()
        except OSError:
            return
    try:
        folder.rmdir()
    except OSError:
        pass
