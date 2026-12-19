"""``annotations.csv``: the marks and tags of one segmentation result, and the one code that writes them.

The file.  Columns ``target`` (the folder's name), ``label``, ``qc_tier`` (``good``, ``bad`` or empty
for unmarked), then the user's tag columns in any order; one row per (``target``, ``label``).  Rows of
ids no longer in the labels are kept: a user's decision is never dropped silently, and those ids
still count toward the id floor.  Values are kept as text; empty means missing.

Whose ids.  ``annotations.meta.json`` names the ``segmentation_uid`` (and generation) the ids belong
to.  It is written once when the file is made, BEFORE the CSV, and moves with it.  Every writer passes
the segmentation uid it read.  A change whose uid is not the file's (or, with no file, not the one
``run.json`` names) can never land on these ids: it is refused and dropped, reported in
``WriteResult.dropped``, and never blocks the changes queued after it.  A file with no meta (made
outside EpiCycle) is read, and written only after :meth:`AnnotationsStore.adopt_foreign`, which the
caller runs once the user confirms the file belongs to the current segmentation.

When the file is made.  Only by :meth:`AnnotationsStore.make_fresh` (a segmentation write makes the
new generation's empty file) and by a first mark whose uid is the one ``run.json`` names right now;
both go through one private function.  Never while a set-aside file (``annotations.gen{n}.csv``)
names the writer's uid: those marks wait to be renamed back, and a new file would hide them.  A write
that finds the file gone between its reads (another program set it aside) stops; it never re-creates
it.

Written at once, merged per cell (the recommended save rule: marks and tags are written as they are
made, no Save button, Undo instead).  A write re-reads the file, applies only the cells (column,
label) this writer changed, and checks the file's SHA-1 again just before the replace; if another
writer got in between, it re-reads and applies again.  The last writer wins per cell.  There is no
lock between processes: the window between the last check and the replace is milliseconds, and a
change lost in it is the one gap left.  A file another program set aside in that window is never
brought back: a replace that finds no meta for its uid afterwards removes what it wrote.
:meth:`AnnotationsStore.undo` is compare-and-set: it writes a cell back only when the cell still
holds the value the undone change wrote, and reports the cells it skipped.

One store per folder.  :func:`shared_store` hands every caller in one process the same
:class:`AnnotationsStore` for a target folder, so a change held or queued through one opening of a
result is seen and flushed by any other.

Queued and held.  :meth:`AnnotationsStore.queue` keeps a change for a later :meth:`flush` (the caller
coalesces marks over at most a second); the change carries the store's own file path and the uid from
the moment it is queued, so a flush after the user moved to a copy of the workspace still lands in the
file it was meant for, or is refused.  When another program (Excel) holds the file, the change stays
pending and the result says ``held``; the next change, :meth:`retry` and :meth:`flush` try again.
Only a change that can never land (another segmentation's ids) and :meth:`discard_pending` drop one.

Set aside.  Before a re-segmentation the file and its meta are renamed to ``annotations.gen{n}.csv``
and ``annotations.gen{n}.meta.json`` (the CSV first, then the meta; a crash between the two is
completed on the next read).  A file that holds no rows is removed instead.  If the run then never
re-segments (it failed or was cancelled), :meth:`restore_set_aside` renames back every set-aside file
whose meta still names the current uid; a file whose uid moved stays set aside, never re-attached.
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from . import regions_files as _files
from .regions_files import MAX_LABEL_ID, CorruptFileError, HeldWriteError, NewerSchemaError, RegionsError

logger = logging.getLogger(__name__)

FILE = "annotations.csv"
META = "annotations.meta.json"
KEY_COLUMNS = ("target", "label", "qc_tier")
QC_TIERS = ("good", "bad", "")

# result statuses
WRITTEN = "written"
HELD = "held"
REFUSED = "refused"
NOTHING = "nothing"
QUEUED = "queued"
SET_ASIDE = "set_aside"

_GEN_CSV = re.compile(r"^annotations\.gen(\d+)(-[0-9A-Za-z]+)?\.csv$")
_GEN_META = re.compile(r"^annotations\.gen(\d+)(-[0-9A-Za-z]+)?\.meta\.json$")

#: one re-entrant lock per annotations file per process, so a set-aside or a trash waits for a write
_PATH_LOCKS: Dict[str, threading.RLock] = {}
_PATH_LOCKS_GUARD = threading.Lock()
#: one store per target folder per process (pending and held changes live in it)
_STORES: Dict[str, "AnnotationsStore"] = {}


def _key(path: Path) -> str:
    return os.path.normcase(str(Path(path).absolute()))


def path_lock(path: Path) -> threading.RLock:
    """The process-wide lock of one annotations file."""
    key = _key(path)
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = _PATH_LOCKS[key] = threading.RLock()
    return lock


@dataclass(frozen=True)
class CellChange:
    label: int
    column: str
    old: str
    new: str


@dataclass
class WriteResult:
    """What a marks or tags write did.  ``status`` is one of ``written``, ``held`` (another program has
    the file; the change is kept), ``refused`` (``reason`` says why), ``nothing``, ``queued`` or
    ``set_aside``.  ``dropped`` lists changes for another segmentation's ids, removed for good."""

    status: str
    reason: str = ""
    message: str = ""
    changes: List[CellChange] = field(default_factory=list)
    skipped: List[CellChange] = field(default_factory=list)
    dropped: List[dict] = field(default_factory=list)
    path: Optional[Path] = None

    @property
    def ok(self) -> bool:
        return self.status in (WRITTEN, NOTHING, SET_ASIDE, QUEUED)

    def __str__(self) -> str:
        text = self.status + (f" ({self.reason})" if self.reason else "")
        if self.message:
            text += f": {self.message}"
        if self.dropped:
            cells = sum(len(d.get("labels") or []) for d in self.dropped)
            text += (f"  {len(self.dropped)} change(s) to {cells} cell(s) of another segmentation were DROPPED "
                     "(their ids now name other cells).")
        return text


@dataclass
class _Pending:
    column: str
    labels: Tuple[int, ...]
    value: str
    uid: str
    writer: str
    expect: Optional[Dict[int, str]] = None      # compare-and-set: the value each cell must still hold

    def as_dict(self) -> dict:
        return {"column": self.column, "labels": list(self.labels), "value": self.value, "uid": self.uid,
                "writer": self.writer}


def _serialise(df: pd.DataFrame) -> bytes:
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    return buf.getvalue().encode("utf-8")


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=object) for c in KEY_COLUMNS})


def _parse(raw: bytes) -> pd.DataFrame:
    if not raw.strip():
        return _empty_frame()
    df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8")
    for c in KEY_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    rest = [c for c in df.columns if c not in KEY_COLUMNS]
    df = df[list(KEY_COLUMNS) + rest]
    if len(df):
        df["label"] = df["label"].astype("int64")
    return df


def _text(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def shared_store(folder, target: str, **callbacks) -> "AnnotationsStore":
    """The one :class:`AnnotationsStore` of ``folder`` in this process (made on first use)."""
    key = _key(Path(folder))
    with _PATH_LOCKS_GUARD:
        store = _STORES.get(key)
        if store is None:
            store = _STORES[key] = AnnotationsStore(folder, target, **callbacks)
    return store


def forget_store(folder) -> None:
    """Drop the shared store of a folder that moved to the trash (its pending changes go with it)."""
    with _PATH_LOCKS_GUARD:
        store = _STORES.pop(_key(Path(folder)), None)
    if store is not None and store._pending:
        logger.warning("%d pending mark or tag change(s) of %s were dropped with the deleted segmentation.",
                       len(store._pending), folder)


class AnnotationsStore:
    """The marks and tags of one target folder (see the module docstring for every rule).

    Use :func:`shared_store` (``RegionStore.annotations`` does); a store built directly stands for
    another process.  ``run_uid`` and ``run_generation`` re-read ``run.json`` on each call,
    ``reserved_columns`` returns the feature and provenance column names a tag may not take, and
    ``read_only`` returns a reason when the whole result is read-only.
    """

    def __init__(
        self,
        folder,
        target: str,
        *,
        run_uid: Callable[[], Optional[str]],
        run_generation: Callable[[], Optional[int]],
        reserved_columns: Callable[[], Iterable[str]] = lambda: (),
        read_only: Callable[[], Optional[str]] = lambda: None,
    ) -> None:
        self.folder = Path(folder)
        self.target = target
        self.path = self.folder / FILE
        self.meta_path = self.folder / META
        self._run_uid = run_uid
        self._run_generation = run_generation
        self._reserved = reserved_columns
        self._read_only = read_only
        self._pending: List[_Pending] = []
        self._held = False
        self.replace_tries: Optional[int] = None     # None: the module defaults at call time
        self.replace_delay: Optional[float] = None

    # ------------------------------------------------------------------ reading

    def read(self) -> pd.DataFrame:
        """The current file (completing a half-done set-aside first): ``label`` as int64, the rest text."""
        with path_lock(self.path):
            self._repair_rename_pair()
            raw = self._read_bytes()
        return _empty_frame() if raw is None else _parse(raw)

    def meta(self) -> Optional[dict]:
        if not self.meta_path.is_file():
            return None
        return _files.read_contract_json(self.meta_path)

    def max_label(self) -> int:
        """The highest label with a row (orphans included); ids past the int32-safe cap are ignored."""
        df = self.read()
        if df.empty:
            return 0
        labels = df["label"].astype("int64")
        over = labels[labels > MAX_LABEL_ID]
        if len(over):
            logger.warning("annotations.csv in %s holds %d label(s) above %d (typed by hand?); the id floor "
                           "ignores them.", self.folder, len(over), MAX_LABEL_ID)
        ok = labels[(labels > 0) & (labels <= MAX_LABEL_ID)]
        return int(ok.max()) if len(ok) else 0

    @property
    def has_pending(self) -> bool:
        return bool(self._pending)

    @property
    def held(self) -> bool:
        """True while a change is kept because the file could not be written yet."""
        return bool(self._pending) and self._held

    def _read_bytes(self) -> Optional[bytes]:
        """The file's bytes (None when absent).  A read another program blocks (a locked range) is
        retried like a replace, then raises ``PermissionError`` for the caller to report as held."""
        tries = max(int(_files.REPLACE_RETRY_TRIES if self.replace_tries is None else self.replace_tries), 1)
        delay = _files.REPLACE_RETRY_DELAY_S if self.replace_delay is None else self.replace_delay
        for attempt in range(tries):
            try:
                return self.path.read_bytes()
            except FileNotFoundError:
                return None
            except PermissionError:
                if attempt == tries - 1:
                    raise
                time.sleep(delay)
        return None

    # ------------------------------------------------------------------ writing

    def set(self, column: str, labels: Sequence[int], value, *, uid: str, writer: str = "step4") -> WriteResult:
        """Set ``column`` to ``value`` for ``labels`` and write at once (with anything still pending)."""
        self.queue(column, labels, value, uid=uid, writer=writer)
        return self.flush()

    def queue(self, column: str, labels: Sequence[int], value, *, uid: str, writer: str = "step4") -> WriteResult:
        """Keep a change for the next :meth:`flush` (validated now; bound to this file and ``uid``)."""
        self._validate(column, value, writer)
        lab = tuple(self._labels(labels))
        with path_lock(self.path):
            self._pending.append(_Pending(column, lab, _text(value), str(uid), writer))
        return WriteResult(status=QUEUED, path=self.path)

    def flush(self) -> WriteResult:
        """Write everything pending in one write; the result says written, held or refused."""
        with path_lock(self.path):
            if not self._pending:
                return WriteResult(status=NOTHING, path=self.path)
            return self._write()

    def retry(self) -> WriteResult:
        """Try a held write again (the same as :meth:`flush`)."""
        return self.flush()

    def discard_pending(self) -> None:
        """Drop every pending change (the user's explicit choice)."""
        with path_lock(self.path):
            self._pending.clear()
            self._held = False

    def undo(self, result: WriteResult, *, uid: str, writer: str = "step4") -> WriteResult:
        """Write back the values a change replaced, only where the cell still holds what it wrote."""
        if not result.changes:
            return WriteResult(status=NOTHING, path=self.path)
        with path_lock(self.path):
            self._pending.extend(
                _Pending(c.column, (c.label,), c.old, str(uid), writer, expect={c.label: c.new})
                for c in result.changes)
        return self.flush()

    def adopt_foreign(self, *, uid: str) -> WriteResult:
        """Write the meta for a file made outside EpiCycle, once the user confirmed it belongs to the
        current segmentation (``uid`` must be the one ``run.json`` names)."""
        with path_lock(self.path):
            reason = self._read_only()
            if reason:
                return WriteResult(status=REFUSED, reason="read_only", message=reason, path=self.path)
            if self.meta_path.exists() or not self.path.exists():
                return WriteResult(status=NOTHING, path=self.path)
            if uid != self._run_uid():
                return WriteResult(status=REFUSED, reason="uid_mismatch",
                                   message="That segmentation is no longer the current one.", path=self.path)
            self._write_meta(self.meta_path, uid, self._run_generation())
            return WriteResult(status=WRITTEN, path=self.path)

    def _validate(self, column: str, value, writer: str) -> None:
        if not isinstance(column, str) or not column.strip():
            raise ValueError("A tag column needs a name.")
        if column in ("target", "label"):
            raise ValueError(f"{column!r} is a key column of annotations.csv; it cannot be set.")
        if column == "qc_tier":
            if writer == "analyze":
                raise ValueError("Marks (qc_tier) are set in Steps 4 and 5 only, never by Analyze.")
            if _text(value) not in QC_TIERS:
                raise ValueError(f"A mark is 'good', 'bad' or empty, not {value!r}.")
            return
        if column in set(self._reserved()):
            raise ValueError(f"{column!r} is already a measured or segmenter column; give the tag another name.")

    @staticmethod
    def _labels(labels: Sequence[int]) -> List[int]:
        out = []
        for lab in labels:
            v = int(lab)
            if v <= 0:
                raise ValueError(f"Labels are positive ids, not {lab!r}.")
            out.append(v)
        return out

    def _held_result(self) -> WriteResult:
        self._held = True
        return WriteResult(
            status=HELD, reason="held", path=self.path,
            message=(f"The marks of {self.folder.parent.name} / {self.target} could not be saved: another "
                     "program (Excel?) has annotations.csv open.  They are kept; close it and press Retry."),
        )

    def _refuse(self, reason: str, message: str, dropped: Optional[List[dict]] = None) -> WriteResult:
        self._held = bool(self._pending)
        return WriteResult(status=REFUSED, reason=reason, message=message, path=self.path, dropped=dropped or [])

    def _write(self) -> WriteResult:
        """Write a snapshot of the queue (called with the path lock held)."""
        try:
            return self._write_snapshot()
        except PermissionError:
            return self._held_result()
        except FileNotFoundError:
            return self._refuse("gone", f"{self.folder} is no longer there (the result was deleted or moved).")

    def _current_uid(self) -> Tuple[Optional[str], Optional[WriteResult]]:
        """The uid these ids belong to: the meta's, else the one ``run.json`` names (None for a foreign
        file), or a refusal."""
        self._repair_rename_pair()
        try:
            meta = self.meta()
        except NewerSchemaError as exc:
            return None, self._refuse("read_only", str(exc))
        except CorruptFileError as exc:
            return None, self._refuse("corrupt_meta", str(exc))
        if meta is not None:
            return meta.get("segmentation_uid"), None
        if self.path.exists():
            return None, self._refuse(
                "foreign", "annotations.csv was not made by EpiCycle; confirm it belongs to this segmentation first.")
        return self._run_uid(), None

    def _write_snapshot(self) -> WriteResult:
        reason = self._read_only()
        if reason:
            return self._refuse("read_only", reason)
        items = list(self._pending)
        uid, refusal = self._current_uid()
        if refusal is not None:
            return refusal
        run_uid = self._run_uid()
        if uid != run_uid:
            # the marks file and run.json name different segmentations: one is being written (between
            # the fresh marks file and run.json) or undone.  Which ids are stale is not known yet, so
            # nothing is dropped: every change is kept until the two agree.
            return self._refuse("set_aside", "This result is being segmented again right now; the change is "
                                "kept and written once that has finished.")
        stale = [it for it in items if it.uid != uid]
        live = [it for it in items if it.uid == uid]
        dropped = [it.as_dict() for it in stale]
        stale_ids = set(map(id, stale))
        if stale:
            logger.warning("%d mark or tag change(s) for another segmentation of %s / %s were dropped: their ids "
                           "now name other cells.", len(stale), self.folder.parent.name, self.target)
        if not live:
            self._pending = [p for p in self._pending if id(p) not in stale_ids]
            return self._refuse("uid_mismatch", "These marks belong to another segmentation of this result (it was "
                                "segmented again); they were not written.", dropped)
        if not self.path.exists():
            if not self.meta_path.exists():
                for gen_meta in self._set_aside_metas():
                    if gen_meta.get("segmentation_uid") == uid:
                        self._pending = [p for p in self._pending if id(p) not in stale_ids]
                        return self._refuse(
                            "set_aside", "The marks of this segmentation are set aside while it is segmented again; "
                            "the change is kept until they are back.", dropped)
            self._make(uid, self._run_generation() if not self.meta_path.exists()
                       else (self.meta() or {}).get("generation"))
        for _attempt in range(5):
            raw = self._read_bytes()
            meta = self.meta() if self.meta_path.exists() else None
            if raw is None or (meta or {}).get("segmentation_uid") != uid:
                # set aside or re-segmented by another program between our reads: never re-create it
                self._pending = [p for p in self._pending if id(p) not in stale_ids]
                return self._refuse("set_aside", "annotations.csv was moved away while this change was written; "
                                    "the change is kept.", dropped)
            base_sha = _files.sha1_bytes(raw)
            df, changes, skipped = self._apply(_parse(raw), live)
            if changes:
                data = _serialise(df)
                now = self._read_bytes()
                if now is None:
                    continue
                if _files.sha1_bytes(now) != base_sha:
                    continue                      # another writer got in: re-read, apply again
                _files.write_bytes_atomic(self.path, data, tries=self.replace_tries, delay=self.replace_delay)
                if not self._still_ours(uid, data):
                    self._pending = [p for p in self._pending if id(p) not in stale_ids]
                    return self._refuse("set_aside", "annotations.csv was moved away while this change was written; "
                                        "the change is kept.", dropped)
            done = set(map(id, items))          # this write's snapshot only: a change queued meanwhile stays
            self._pending = [p for p in self._pending if id(p) not in done]
            self._held = False
            status = WRITTEN if changes else NOTHING
            return WriteResult(status=status, changes=changes, skipped=skipped, dropped=dropped, path=self.path)
        self._pending = [p for p in self._pending if id(p) not in stale_ids]
        self._held = True
        return WriteResult(status=HELD, reason="busy", path=self.path, dropped=dropped,
                           message="annotations.csv kept changing under this write; the change is kept.")

    def _still_ours(self, uid: str, data: bytes) -> bool:
        """After a replace: the meta still names ``uid``.  When another program set the file aside in the
        last moment before the replace, the replace made a file with no meta: it is removed again (when
        it still holds exactly what was written), so a set-aside is never undone by a late write."""
        try:
            meta = self.meta() if self.meta_path.exists() else None
        except (NewerSchemaError, CorruptFileError):
            return True
        if (meta or {}).get("segmentation_uid") == uid:
            return True
        try:
            if self.path.read_bytes() == data:
                self.path.unlink()
        except OSError:
            pass
        return False

    def _apply(self, df: pd.DataFrame, items: List[_Pending]):
        changes: List[CellChange] = []
        skipped: List[CellChange] = []
        index = {int(lab): i for i, lab in enumerate(df["label"].tolist())} if len(df) else {}
        rows = {c: df[c].tolist() for c in df.columns}
        columns = list(df.columns)
        for it in items:
            if it.column not in rows:
                columns.append(it.column)
                rows[it.column] = [""] * len(rows["label"])
            for lab in it.labels:
                if lab not in index:
                    index[lab] = len(rows["label"])
                    for c in columns:
                        rows[c].append("")
                    rows["target"][-1] = self.target
                    rows["label"][-1] = lab
                i = index[lab]
                old = _text(rows[it.column][i])
                if it.expect is not None and old != it.expect.get(lab, old):
                    skipped.append(CellChange(lab, it.column, old, it.value))
                    continue
                if old == it.value:
                    continue
                rows[it.column][i] = it.value
                changes.append(CellChange(lab, it.column, old, it.value))
        out = pd.DataFrame({c: rows[c] for c in columns})
        out["target"] = self.target
        if len(out):
            out["label"] = out["label"].astype("int64")
            out = out.sort_values("label", kind="stable").reset_index(drop=True)
        return out, changes, skipped

    # ------------------------------------------------------------------ making the file

    def _make(self, uid: str, generation: Optional[int]) -> None:
        """The one way the file is made: the meta first, then an empty CSV."""
        self._write_meta(self.meta_path, uid, generation)
        _files.write_bytes_atomic(self.path, _serialise(_empty_frame()))

    @staticmethod
    def _write_meta(path: Path, uid: str, generation: Optional[int]) -> None:
        payload = {"schema_version": 1, "generation": generation, "segmentation_uid": uid}
        _files.write_json_atomic(path, payload)

    def make_fresh(self, uid: str, generation: Optional[int]) -> None:
        """Used by the segmentation write: the new generation's empty file, made before ``run.json``
        names the new uid."""
        with path_lock(self.path):
            self._make(uid, generation)

    def drop_fresh(self, uid: Optional[str]) -> bool:
        """Remove the current file and its meta when they are the empty file made for ``uid`` (a
        segmentation that never happened); returns True when removed."""
        if not uid:
            return False
        with path_lock(self.path):
            try:
                meta = self.meta()
            except (NewerSchemaError, CorruptFileError):
                return False
            if (meta or {}).get("segmentation_uid") != uid:
                return False
            if self.path.exists():
                if not _parse(self._read_bytes() or b"").empty:
                    return False
                self.path.unlink()
            self.meta_path.unlink()
            return True

    def _set_aside_metas(self) -> List[dict]:
        out = []
        for p in sorted(self.folder.glob("annotations.gen*.meta.json")):
            if _GEN_META.match(p.name):
                try:
                    out.append(_files.read_contract_json(p))
                except (NewerSchemaError, CorruptFileError):
                    continue
        return out

    def set_aside_generations(self) -> List[int]:
        """The generation numbers in the set-aside file names of this folder."""
        gens = []
        for p in self.folder.glob("annotations.gen*"):
            m = _GEN_CSV.match(p.name) or _GEN_META.match(p.name)
            if m:
                gens.append(int(m.group(1)))
        return gens

    # ------------------------------------------------------------------ set aside and back

    def _gen_names(self, n: int) -> Tuple[Path, Path]:
        base = f"annotations.gen{n}"
        csv, meta = self.folder / f"{base}.csv", self.folder / f"{base}.meta.json"
        if csv.exists() or meta.exists():
            base = f"{base}-{_files.stamp()}"
            csv, meta = self.folder / f"{base}.csv", self.folder / f"{base}.meta.json"
        return csv, meta

    def set_aside(self) -> WriteResult:
        """Rename the file and its meta aside before a re-segmentation (the CSV first, then the meta).

        Anything pending is flushed first (a write in flight in this process is waited for).  ``held``
        when another program has the file (nothing was renamed); ``nothing`` when there is no file; a
        file with no rows is removed, not set aside.
        """
        with path_lock(self.path):
            reason = self._read_only()
            if reason:
                return WriteResult(status=REFUSED, reason="read_only", message=reason, path=self.path)
            self._repair_rename_pair()
            try:
                meta = self.meta()
            except NewerSchemaError as exc:
                return WriteResult(status=REFUSED, reason="read_only", message=str(exc), path=self.path)
            if self._pending:
                res = self._write()
                if res.status == HELD:
                    return res
            if not self.path.exists():
                if meta is not None:
                    self.meta_path.unlink()
                return WriteResult(status=NOTHING, path=self.path)
            raw = self._read_bytes() or b""
            if _parse(raw).empty:                 # nothing to keep: removed, not set aside
                try:
                    self.path.unlink()
                except PermissionError:
                    return self._held_rename()
                if self.meta_path.exists():
                    self.meta_path.unlink()
                return WriteResult(status=NOTHING, path=self.path)
            gen = (meta or {}).get("generation")
            if not isinstance(gen, int):
                gen = self._run_generation() or 0
            csv_dst, meta_dst = self._gen_names(gen)
            try:
                _files.replace_with_retry(self.path, csv_dst, tries=self.replace_tries, delay=self.replace_delay)
            except PermissionError:
                return self._held_rename()
            if self.meta_path.exists():
                _files.replace_with_retry(self.meta_path, meta_dst, tries=self.replace_tries,
                                          delay=self.replace_delay)
            return WriteResult(status=SET_ASIDE, path=csv_dst)

    def _held_rename(self) -> WriteResult:
        return WriteResult(
            status=HELD, reason="held", path=self.path,
            message=(f"annotations.csv of {self.folder.parent.name} / {self.target} is open in another program "
                     "(Excel?).  Close it and try again; nothing was changed."),
        )

    def restore_set_aside(self) -> List[Path]:
        """Rename back every set-aside file whose meta names the current uid (its re-segmentation never
        happened).  A current file with rows is never overwritten; an empty one for another uid is
        removed first.  Returns the restored CSV paths."""
        with path_lock(self.path):
            if self._read_only():
                return []
            self._repair_rename_pair()
            uid = self._run_uid()
            if not uid:
                return []
            restored: List[Path] = []
            for csv in sorted(self.folder.glob("annotations.gen*.csv")):
                if not _GEN_CSV.match(csv.name):
                    continue
                gen_meta = csv.with_name(csv.name[: -len(".csv")] + ".meta.json")
                if not gen_meta.is_file():
                    continue
                try:
                    meta = _files.read_contract_json(gen_meta)
                except (NewerSchemaError, CorruptFileError):
                    continue
                if meta.get("segmentation_uid") != uid:
                    continue
                if self.path.exists():
                    current_meta = self.meta() if self.meta_path.is_file() else None
                    empty = _parse(self._read_bytes() or b"").empty
                    if not empty or (current_meta or {}).get("segmentation_uid") == uid:
                        continue
                    self.path.unlink()
                    if self.meta_path.exists():
                        self.meta_path.unlink()
                elif self.meta_path.exists():
                    if (self.meta() or {}).get("segmentation_uid") == uid:
                        continue
                    self.meta_path.unlink()
                # meta first, then the CSV: a crash between is read as "still set aside"
                _files.replace_with_retry(gen_meta, self.meta_path)
                _files.replace_with_retry(csv, self.path)
                restored.append(self.path)
            return restored

    def _repair_rename_pair(self) -> None:
        """Complete a set-aside that stopped between its two renames: a current meta with no current
        CSV, beside a set-aside CSV of the same generation that has no meta of its own."""
        if self.path.exists() or not self.meta_path.exists():
            return
        try:
            meta = self.meta()
        except (NewerSchemaError, CorruptFileError):
            return
        gen = (meta or {}).get("generation")
        for csv in sorted(self.folder.glob("annotations.gen*.csv")):
            m = _GEN_CSV.match(csv.name)
            if not m or int(m.group(1)) != gen:
                continue
            gen_meta = csv.with_name(csv.name[: -len(".csv")] + ".meta.json")
            if gen_meta.exists():
                continue
            _files.replace_with_retry(self.meta_path, gen_meta)
            logger.info("Completed a set-aside of annotations.csv in %s that a crash had interrupted.", self.folder)
            return


__all__ = [
    "AnnotationsStore", "CellChange", "WriteResult", "shared_store", "forget_store", "path_lock",
    "WRITTEN", "HELD", "REFUSED", "NOTHING", "QUEUED", "SET_ASIDE", "HeldWriteError", "RegionsError",
]
