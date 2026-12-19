"""The marks of one Step 4 result, written at once into its marks file.

Mark good, Mark bad and Unmark change the ``qc_tier`` of some cells.  For a
stack whose result is in ``regions/``, each change goes into the result's
``annotations.csv`` through the region store's marks store (the one code
that writes that file): the panel hands the change here at once, and it is
written together with any other change of the same second, on a worker.
No Save is needed; Undo hands the earlier values back the same way.

When another program (a spreadsheet) has the file open, the write is held:
the change stays here, nothing is dropped, and the next change, Retry, the
step exit and the window close try again.  Only the user's own choice
(leave anyway) drops a held change.

The changes are bound, from the moment they are made, to the file of the
result they were made on and to the segmentation those cell ids belong to:
a write that runs after the user moved to another workspace (a copy of this
one) still goes to the file it was meant for, and the store refuses it when
the result was segmented again since (its ids now name other cells).

The marks an earlier version kept in its features file (the copy into
``regions/`` left them there) are written into ``annotations.csv`` with the
first change, before it, so a first mark never hides the others.

Qt-free: the panel keeps the one-second timer and the worker thread.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

#: The marks column of ``annotations.csv``.
COLUMN = "qc_tier"

#: Changes made within this long of the first unwritten one are written
#: together (ms).
COALESCE_MS = 1000


def store_value(tier) -> str:
    """The value a mark is written as: ``good``, ``bad`` or empty.  An
    earlier version's ``garbage`` is a bad cell; any other word (``review``)
    is unmarked, as the Workbench shows it."""
    text = "" if tier is None else str(tier).strip().lower()
    if text in ("good", "bad"):
        return text
    if text == "garbage":
        return "bad"
    return ""


@dataclass
class MarkUndo:
    """One change, as Undo takes it back: the value each cell had before."""

    before: Dict[int, str]
    value: str
    column: str = COLUMN

    @property
    def labels(self) -> List[int]:
        return sorted(self.before)


@dataclass
class _Change:
    column: str
    labels: Tuple[int, ...]
    value: str
    before: Optional[Dict[int, str]] = None


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


class StackMarks:
    """The marks of one result (one stack's segmentation in ``regions/``).

    ``ann`` is the region's shared marks store; ``uid`` the segmentation the
    loaded cells belong to; ``legacy`` returns the earlier version's marks
    (``{label: tier}``) while they are still this segmentation's."""

    def __init__(self, ann, *, workspace: str, stack: str, uid: str,
                 legacy: Optional[Callable[[], Dict[int, str]]] = None
                 ) -> None:
        if not uid:
            raise ValueError("A result's marks need its segmentation id.")
        self._ann = ann
        self.workspace = str(workspace)
        self.stack = str(stack)
        self.uid = str(uid)
        self._legacy = legacy
        self._lock = threading.Lock()          # the change lists
        self._flush_lock = threading.Lock()    # one write at a time
        self._waiting: List[_Change] = []      # not handed to the store yet
        self._unwritten: List[_Change] = []    # every change not yet on disk
        self._seeded = False
        self.last = None                       # the last write's result
        self.read_only: Optional[str] = None   # why no mark can be written

    # ------------------------------------------------------------ opening

    @classmethod
    def open(cls, workspace, record, *, stack: str = ""
             ) -> Optional["StackMarks"]:
        """The marks of *record*'s result (None when it has no region or
        no segmentation yet)."""
        from . import _step4_region as R
        store = R.open_store(workspace, record)
        if store is None:
            return None
        run = store.run()
        uid = run.segmentation_uid
        if not uid:
            return None
        raw = run.raw
        ws = str(workspace)

        def legacy() -> Dict[int, str]:
            return R.legacy_marks(ws, raw)

        out = cls(store.annotations, workspace=ws,
                  stack=stack or store.stack_id, uid=uid, legacy=legacy)
        try:
            out.read_only = store.read_only
        except Exception as exc:      # noqa: BLE001
            out.read_only = str(exc)
        return out

    @property
    def path(self):
        """The marks file these changes go to."""
        return self._ann.path

    @property
    def key(self) -> str:
        return _norm(self._ann.folder)

    def belongs_to(self, workspace, uid) -> bool:
        """True when these are the marks of *workspace*'s result of
        segmentation *uid* (never a copy's, never another segmentation's)."""
        return (bool(workspace) and _norm(workspace) == _norm(self.workspace)
                and str(uid or "") == self.uid)

    # ------------------------------------------------------------ reading

    def saved(self) -> Dict[int, str]:
        """The marks on disk: the file's rows, else the earlier version's."""
        df = self._ann.read()
        if df is not None and len(df):
            tiers = df[COLUMN].fillna("").astype(str)
            keep = tiers != ""
            return {int(k): v for k, v in zip(df.loc[keep, "label"],
                                               tiers[keep])}
        return dict(self._legacy() if self._legacy else {})

    def current(self) -> Dict[int, str]:
        """The marks as the panel shows them: on disk, then every change not
        written yet."""
        out = self.saved()
        with self._lock:
            changes = list(self._unwritten)
        for ch in changes:
            if ch.column != COLUMN:
                continue
            for lab in ch.labels:
                if ch.value:
                    out[lab] = ch.value
                else:
                    out.pop(lab, None)
        return out

    @property
    def has_unsaved(self) -> bool:
        """A change is not on disk yet (waiting for its second, or held)."""
        with self._lock:
            return bool(self._unwritten)

    def unsaved_text(self) -> str:
        """Every change not on disk, cell by cell, ``"12: bad → good"``
        (the last change of a cell; for the log, so a dropped change can be
        made again by hand)."""
        with self._lock:
            changes = list(self._unwritten)
        first: Dict[int, str] = {}
        last: Dict[int, str] = {}
        for ch in changes:
            for lab in ch.labels:
                first.setdefault(lab, (ch.before or {}).get(lab, ""))
                last[lab] = ch.value
        return ", ".join(
            f"{lab}: {first[lab] or 'unmarked'} → {last[lab] or 'unmarked'}"
            for lab in sorted(last))

    @property
    def unsaved_count(self) -> int:
        """How many cells have a change not on disk yet."""
        with self._lock:
            return len({lab for ch in self._unwritten for lab in ch.labels})

    @property
    def held(self) -> bool:
        """The last write could not land (another program has the file, the
        result is being segmented again, or it was refused) and its change
        is kept."""
        last = self.last
        return self.has_unsaved and last is not None and \
            getattr(last, "status", "") in ("held", "refused")

    @property
    def held_reason(self) -> str:
        """Why a kept change is not on disk: ``"open"`` (another program
        has the file: Retry may write it), ``"waiting"`` (the result is
        being segmented again: Retry may write it once that is done) or
        ``"refused"`` (Retry cannot help; the store's message says why)."""
        reason = getattr(self.last, "reason", "") or ""
        if reason in ("held", "busy"):
            return "open"
        if reason == "set_aside":
            return "waiting"
        return "refused"

    # ------------------------------------------------------------ changing

    def set(self, labels: Iterable[int], value, *,
            before: Optional[Dict[int, str]] = None,
            column: str = COLUMN) -> MarkUndo:
        """Set *column* to *value* for *labels*; the write follows (see
        :meth:`flush`).  *before* is what the cells showed, for Undo."""
        if column != COLUMN:
            raise ValueError("Step 4 sets the marks (qc_tier) only.")
        val = store_value(value)
        labs = tuple(sorted({int(v) for v in labels}))
        if any(lab <= 0 for lab in labs):
            raise ValueError("Cell ids are positive.")
        old = {lab: store_value((before or {}).get(lab, "")) for lab in labs}
        if labs:
            ch = _Change(column, labs, val, old)
            with self._lock:
                self._waiting.append(ch)
                self._unwritten.append(ch)
        return MarkUndo(before=old, value=val, column=column)

    def undo(self, entry: MarkUndo) -> None:
        """Hand back the values *entry* replaced (written as a change)."""
        groups: Dict[str, List[int]] = {}
        for lab, old in entry.before.items():
            groups.setdefault(store_value(old), []).append(int(lab))
        for old, labs in sorted(groups.items()):
            self.set(labs, old, column=entry.column)

    def discard(self) -> int:
        """Drop every change not on disk (the user chose to leave without
        them); returns how many cells they touched."""
        n = self.unsaved_count
        with self._flush_lock:
            self._ann.discard_pending()
            with self._lock:
                self._waiting.clear()
                self._unwritten.clear()
        self.last = None
        return n

    # ------------------------------------------------------------ writing

    def _seed_legacy(self) -> None:
        """Before the first change: the earlier version's marks, when the
        file holds none yet (raises ``PermissionError`` when it cannot be
        read)."""
        if self._seeded:
            return
        legacy = self._legacy() if self._legacy else {}
        if legacy and self._ann.read().empty:
            groups: Dict[str, List[int]] = {}
            for lab, tier in legacy.items():
                val = store_value(tier)
                if val:
                    groups.setdefault(val, []).append(int(lab))
            for val, labs in sorted(groups.items()):
                self._ann.queue(COLUMN, sorted(labs), val, uid=self.uid)
            print(f"[STEP4-MARKS] {self.stack}: the earlier version's "
                  f"{len(legacy)} marks written first")
        self._seeded = True

    def flush(self):
        """Write every change not on disk yet, in one write.  Returns the
        store's result: ``written`` / ``nothing``, ``held`` (kept: another
        program has the file) or ``refused`` (``reason`` says why; a change
        for another segmentation's ids is dropped and listed in
        ``dropped``)."""
        from packages.epicycle_io.regions_annotations import (
            HELD, NOTHING, WRITTEN, WriteResult,
        )
        from packages.epicycle_io.regions_annotations import REFUSED
        with self._flush_lock:
            with self._lock:
                todo, self._waiting = self._waiting, []
            try:
                self._seed_legacy()
            except PermissionError:
                with self._lock:
                    self._waiting[:0] = todo
                res = WriteResult(
                    status=HELD, reason="held", path=self.path,
                    message="another program has annotations.csv open")
                self.last = res
                return res
            except Exception as exc:      # noqa: BLE001 -- kept, said
                # the file could not be read (edited by hand, a full disk):
                # every change is kept and the panel says it is not saved
                with self._lock:
                    self._waiting[:0] = todo
                res = WriteResult(status=REFUSED, reason="error",
                                  path=self.path,
                                  message=f"{type(exc).__name__}: {exc}")
                self.last = res
                print(f"[STEP4-MARKS] {self.stack}: write {res}")
                return res
            for ch in todo:
                self._ann.queue(ch.column, ch.labels, ch.value, uid=self.uid)
            if not self._ann.has_pending and not todo:
                with self._lock:
                    self._unwritten = list(self._waiting)
                res = WriteResult(status=NOTHING, path=self.path)
                self.last = res
                return res
            try:
                res = self._ann.flush()
            except Exception as exc:      # noqa: BLE001 -- kept, said
                # the changes stay queued in the store and listed here
                res = WriteResult(status=REFUSED, reason="error",
                                  path=self.path,
                                  message=f"{type(exc).__name__}: {exc}")
                self.last = res
                print(f"[STEP4-MARKS] {self.stack}: write {res}")
                return res
            with self._lock:
                if not self._ann.has_pending:
                    # written, or dropped for good (another segmentation)
                    self._unwritten = list(self._waiting)
            self.last = res
            if res.status not in (WRITTEN, NOTHING):
                print(f"[STEP4-MARKS] {self.stack}: write {res}")
            return res

    def retry(self):
        """Try a held write again."""
        return self.flush()


__all__ = ["COLUMN", "COALESCE_MS", "MarkUndo", "StackMarks", "store_value"]
