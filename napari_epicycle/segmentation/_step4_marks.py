"""Step 4's marks on the panel: written at once, held when they cannot be.

The controller mixes this in.  For a stack whose result is in
``regions/``, Mark good / Mark bad / Unmark and their Undo hand the change
to the result's marks (:mod:`._annotations`) at once; a one-second timer
then writes every change of that second on a worker thread.  When the
write cannot land, the change is kept: ③'s status line says why (another
program has the file, the stack is being segmented again, or a refusal
Retry cannot fix), with Retry marks beside it when Retry can help; the
next change and the step exit try again, and only the user's own choice
drops it (the step exit and workspace-change question
``EXIT_MARKS_HELD``; the log lists what was dropped).  A mark on a cell
drawn since the last Save waits for that Save (the cell's id is final only
then).  The changes are written synchronously, on the main thread (the
file is small), before the step exit, the window close, the panel's
destruction, a workspace change, a load, a Measure, a Reconstruct, a
Reset, Finalize and Export.

A stack still in the earlier layout keeps its marks in its features file,
written by Save, as before.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from qtpy.QtCore import QObject, QThread, QTimer, Signal

from . import _annotations as A
from . import _step4_text as S4T


class _MarksWriteWorker(QObject):
    """Writes the changes of some results' marks; never touches a widget."""

    finished = Signal(object)          # [(key, result or None)]

    def __init__(self, marks) -> None:
        super().__init__()
        self._marks = list(marks)

    def run(self) -> None:
        out = []
        for m in self._marks:
            try:
                res = m.flush()
            except Exception as exc:      # noqa: BLE001 -- kept, retried
                print(f"[STEP4-MARKS] {m.stack}: write failed: {exc!r}")
                res = None
            out.append((m.key, res))
        self.finished.emit(out)


def _alive(thread) -> bool:
    try:
        return thread.isRunning()
    except RuntimeError:
        return False


class MarksMixin:
    """The controller's marks of stacks in ``regions/``."""

    # ------------------------------------------------------------ opening

    def _marks_registry(self) -> Dict[str, A.StackMarks]:
        reg = getattr(self, "_marks_open", None)
        if reg is None:
            reg = self._marks_open = {}
        return reg

    def _loaded_is_region(self) -> bool:
        name = getattr(self, "_current_stack_name", None)
        if not name or getattr(self, "_labels_volume", None) is None:
            return False
        return self._is_region(self.state_manager.get_record(name))

    def _loaded_marks(self) -> Optional[A.StackMarks]:
        """The marks of the loaded stack's result (None for a stack in the
        earlier layout, or when its result was segmented again elsewhere
        since the load: those cells' marks are not this result's; or when
        they could not be opened, ``_marks_open_error`` saying why)."""
        self._marks_open_error = ""
        if not self._loaded_is_region():
            return None
        name = self._current_stack_name
        ws = str(self.working_dir or "")
        uid = getattr(self, "_loaded_uid", None)
        reg = self._marks_registry()
        for m in reg.values():
            if m.stack == name and m.belongs_to(ws, uid):
                return m
        record = self.state_manager.get_record(name)
        try:
            m = A.StackMarks.open(ws, record, stack=name)
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-MARKS] {name}: marks not opened: {exc!r}")
            self._marks_open_error = f"{type(exc).__name__}: {exc}"
            return None
        if m is None or not m.belongs_to(ws, uid):
            print(f"[STEP4-MARKS] {name}: segmented again since its load; "
                  f"its marks are not written")
            return None
        old = reg.get(m.key)
        if old is not None and old.has_unsaved:
            old.flush()          # another segmentation's: refused, dropped
        reg[m.key] = m
        return m

    # ------------------------------------------------------------ cells not on disk yet

    def _cells_marks(self) -> Dict[int, str]:
        """Marks of cells drawn since the last Save (their ids are not in
        the labels on disk yet): kept here and written by that Save, after
        the store has given the cells their final ids."""
        d = getattr(self, "_marks_with_cells", None)
        if d is None:
            d = self._marks_with_cells = {}
        return d

    def _set_disk_ids(self, ids) -> None:
        """The ids of the loaded result's labels on disk (None: unknown,
        every mark goes to the file)."""
        self._disk_ids = None if ids is None else np.unique(
            np.asarray(ids, dtype=np.int64))

    def _not_on_disk(self, labels) -> set:
        disk = getattr(self, "_disk_ids", None)
        if disk is None or not self._loaded_is_region():
            return set()
        labs = np.asarray([int(v) for v in labels], dtype=np.int64)
        return {int(v) for v in labs[~np.isin(labs, disk)]}

    def _blank_new_cells(self, df) -> None:
        """A cell not on disk shows only a mark made on it since the last
        Save, never the mark a removed cell with the same id left in the
        file."""
        if df is None or "label" not in getattr(df, "columns", ()):
            return
        new = self._not_on_disk(df["label"].tolist())
        if not new:
            return
        if "qc_tier" not in df.columns:
            df["qc_tier"] = ""
        mem = self._cells_marks()
        mask = df["label"].isin(list(new))
        df.loc[mask, "qc_tier"] = [mem.get(int(v), "")
                                   for v in df.loc[mask, "label"]]

    def _marks_follow_labels_write(self, id_map, ids) -> None:
        """A labels write landed: the marks kept for cells not on disk
        follow the store's renumbering and are written now for the cells
        it wrote; the rest (cells not written) are dropped."""
        if ids is None:
            return
        mem = {int(id_map.get(int(k), int(k))): v
               for k, v in self._cells_marks().items()}
        self._marks_with_cells = {}
        self._set_disk_ids(ids)
        if not mem:
            return
        df = getattr(self, "_qc_features_df", None)
        if df is not None and "label" in df.columns:
            if "qc_tier" not in df.columns:
                df["qc_tier"] = ""
            mask = df["label"].isin(list(mem))
            df.loc[mask, "qc_tier"] = [mem.get(int(v), "")
                                       for v in df.loc[mask, "label"]]
        on_disk = {k: v for k, v in mem.items()
                   if k not in self._not_on_disk(mem)}
        groups: Dict[str, List[int]] = {}
        for lab, val in on_disk.items():
            groups.setdefault(val, []).append(lab)
        if groups:
            self._write_marks([(sorted(labs), val, {})
                               for val, labs in sorted(groups.items())])

    # ------------------------------------------------------------ changing

    def _mark_refusal(self, text: str, log: str = "") -> bool:
        """A mark refused before anything changed: the card and the log."""
        self.ui.log_output.append(log or "[marks] " + text)
        card = getattr(self, "_card_message", None)
        if callable(card):
            card(text, "warn")
        return False

    def _write_marks(self, changes) -> bool:
        """Hand *changes* (``[(labels, value, before)]``) to the loaded
        stack's marks and start the one-second timer.  A cell drawn since
        the last Save keeps its mark here until that Save.  False (nothing
        changed) when the marks cannot be written: the card and the log
        say why."""
        stack = self._current_stack_name or ""
        new = self._not_on_disk(
            [lab for labels, _v, _b in changes for lab in labels])
        disk = []
        for labels, value, before in changes:
            labs = [int(v) for v in labels if int(v) not in new]
            if labs:
                disk.append((labs, value,
                             {lab: (before or {}).get(lab, "")
                              for lab in labs}))
        m = None
        if disk:
            m = self._loaded_marks()
            if m is None:
                why = getattr(self, "_marks_open_error", "")
                if why:
                    return self._mark_refusal(
                        S4T.MARK_NOT_OPENED.format(stack=stack),
                        S4T.LOG_MARKS_NOT_OPENED.format(stack=stack,
                                                        why=why))
                return self._mark_refusal(
                    S4T.MARK_SEGMENTED_AGAIN.format(stack=stack))
            if m.read_only:
                print(f"[STEP4-MARKS] {stack}: read-only: {m.read_only}")
                return self._mark_refusal(
                    S4T.MARK_READ_ONLY.format(stack=stack))
        if new:
            mem = self._cells_marks()
            for labels, value, _b in changes:
                for lab in labels:
                    if int(lab) in new:
                        val = A.store_value(value)
                        if val:
                            mem[int(lab)] = val
                        else:
                            mem.pop(int(lab), None)
            self.ui.log_output.append(S4T.say(
                S4T.LOG_MARKS_WITH_CELLS, n=len(new), stack=stack))
        for labs, value, before in disk:
            m.set(labs, value, before=before)
        if disk:
            self._arm_marks_timer()
        return True

    def _arm_marks_timer(self) -> None:
        timer = getattr(self, "_marks_timer", None)
        if timer is None:
            parent = self.ui if isinstance(self.ui, QObject) else None
            timer = QTimer(parent)
            timer.setSingleShot(True)
            timer.setInterval(A.COALESCE_MS)
            timer.timeout.connect(self._on_marks_timer)
            self._marks_timer = timer
        if not timer.isActive():
            timer.start()

    def _live_marks_threads(self) -> list:
        threads = getattr(self, "_marks_threads", None)
        if threads is None:
            threads = self._marks_threads = []
        threads[:] = [(t, w) for t, w in threads if _alive(t)]
        return threads

    def _on_marks_timer(self) -> None:
        """The second is up: write every result's changes on a worker."""
        todo = [m for m in self._marks_registry().values() if m.has_unsaved]
        if not todo:
            return
        threads = self._live_marks_threads()
        if threads:
            # a write is under way: try again in a second (never lost)
            self._arm_marks_timer()
            return
        worker = _MarksWriteWorker(todo)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(self._on_marks_written)
        worker.finished.connect(thread.quit)
        threads.append((thread, worker))
        thread.start()

    def _on_marks_written(self, _results) -> None:
        self._after_marks_write()
        if any(m.has_unsaved and not m.held
               for m in self._marks_registry().values()):
            self._arm_marks_timer()

    def _held_sentence(self, m) -> str:
        reason = m.held_reason
        if reason == "open":
            return S4T.MT_MARKS_HELD.format(stack=m.stack)
        if reason == "waiting":
            return S4T.MT_MARKS_WAITING.format(stack=m.stack)
        return S4T.MT_MARKS_REFUSED.format(stack=m.stack)

    def _after_marks_write(self) -> None:
        """After a write (main thread): the held line and Retry, the
        dropped changes in the log, the ③ counts from the file."""
        reg = self._marks_registry()
        held = [m for m in reg.values() if m.held]
        for m in list(reg.values()):
            last = m.last
            dropped = getattr(last, "dropped", None) if last else None
            if dropped:
                n = len({int(lab) for d in dropped
                         for lab in (d.get("labels") or [])})
                self.ui.log_output.append(S4T.say(
                    S4T.LOG_MARKS_DROPPED, n=n, stack=m.stack))
                last.dropped = []
        if held:
            first = held[0]
            if first.held_reason == "refused":
                why = getattr(first.last, "message", "") or \
                    getattr(first.last, "reason", "")
                line = S4T.LOG_MARKS_REFUSED.format(stack=first.stack,
                                                    why=why)
                if getattr(self, "_marks_refused_logged", "") != line:
                    self._marks_refused_logged = line
                    self.ui.log_output.append(line)
            self._show_marks_held(self._held_sentence(first),
                                  retry=first.held_reason != "refused")
        elif getattr(self, "_marks_held_shown", False):
            self._show_marks_held("")
        loaded = getattr(self, "_current_stack_name", None)
        for key, m in list(reg.items()):
            if not m.has_unsaved and m.stack != loaded:
                del reg[key]
        try:
            self._restart_tier_counts_if_csv_changed()
        except Exception as exc:      # noqa: BLE001 -- a decoration
            print(f"[STEP4-MARKS] counts not restarted: {exc!r}")

    def _show_marks_held(self, text: str, *, retry: bool = True) -> None:
        """③'s status line says the write is held, with Retry marks beside
        it when Retry can help; empty text takes both away."""
        was = bool(getattr(self, "_marks_held_shown", False))
        before = getattr(self, "_marks_held_text", "")
        self._marks_held_shown = bool(text)
        self._marks_held_text = text
        if text:
            self.ui.show_mt_status(text)
            if text != before:
                self.ui.log_output.append("[marks] " + text)
        elif was:
            self.ui.show_mt_status("")
        show = getattr(self.ui, "show_marks_retry", None)
        if callable(show):
            show(bool(text) and retry, text)

    def _held_marks(self) -> List[A.StackMarks]:
        return [m for m in self._marks_registry().values() if m.held]

    def _held_marks_of(self, stack: str) -> List[A.StackMarks]:
        return [m for m in self._held_marks() if m.stack == stack]

    # ------------------------------------------------------------ writing now

    def _wait_marks_threads(self, ms: int = 10000) -> set:
        """Wait for a write under way: told to quit from here (its own
        queued quit needs this thread's event loop), parked, never dropped,
        when it does not stop in time.  Returns the keys of the results
        whose write is still running (parked)."""
        from ._step4_region_io import _PARKED_THREADS
        busy = set()
        for thread, worker in list(self._live_marks_threads()):
            try:
                thread.quit()
                if not thread.wait(ms):
                    print(f"[STEP4-MARKS] a marks write did not stop within "
                          f"{ms / 1000:g} s; kept until it does")
                    _PARKED_THREADS.add((thread, worker))
                    busy.update(m.key for m in worker._marks)
            except RuntimeError:
                pass
        self._marks_threads = []
        return busy

    def _flush_marks_now(self, why: str = "") -> bool:
        """Write every change now, here (the step exit, the close, a
        workspace change, a load, a Measure, a Reconstruct, Retry).  True
        when nothing is held."""
        timer = getattr(self, "_marks_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except RuntimeError:
                pass
        # a parked write still holds its result's marks: never waited on
        # here (it lands by itself; its end arms the next write)
        busy = self._wait_marks_threads()
        todo = [m for m in self._marks_registry().values()
                if m.has_unsaved and m.key not in busy]
        for m in todo:
            try:
                m.flush()
            except Exception as exc:      # noqa: BLE001 -- kept, retried
                print(f"[STEP4-MARKS] {m.stack}: write failed: {exc!r}")
        if todo:
            print(f"[STEP4-MARKS] written before {why or 'this'}: "
                  f"{len(todo)} result(s)")
            self._after_marks_write()
        return not self._held_marks()

    def _retry_marks(self, *_args) -> None:
        """The Retry marks button (``clicked`` passes ``checked``)."""
        if self._refuse_while_locked("Retry"):
            return
        held = self._held_marks()
        names = [m.stack for m in held]
        if self._flush_marks_now("Retry"):
            for name in names:
                self.ui.show_mt_status(S4T.MT_MARKS_SAVED.format(stack=name))
        self._refresh_after_marks_if_loaded()

    def _settle_marks(self, what: str, *, leaving: bool,
                      closing: bool = False) -> bool:
        """Before *what*: write every change now.  When one is still held
        and the user is *leaving* (the step, the window, the workspace),
        ask, Stay the default; Leave drops the held changes (the log keeps
        what they were; the panel then shows the marks on disk), Stay keeps
        everything.  *closing*: the window may still stay open after the
        other questions, so Leave drops nothing here (the end of the panel
        names what could not be written).  True = go on."""
        if self._flush_marks_now(what) or not leaving:
            return True
        held = self._held_marks()
        n = sum(m.unsaved_count for m in held)
        names = ", ".join(sorted({m.stack for m in held}))
        from ..ui_shell import theme as TH
        go = TH.themed_confirm(
            self.ui, S4T.MARKS_HELD_TITLE,
            S4T.say(S4T.EXIT_MARKS_HELD, n=n, stack=names),
            confirm_text=S4T.STEP_EXIT_LEAVE_BTN,
            cancel_text=S4T.LOAD_UNSAVED_STAY, accent="red",
            default="cancel")
        print(f"[STEP4-MARKS] {n} held before {what}: "
              f"{'leave' if go else 'stay'}")
        if not go:
            return False
        if closing:
            return True
        self._discard_held_marks(held)
        return True

    def _discard_held_marks(self, held) -> None:
        for m in held:
            what = m.unsaved_text()
            k = m.discard()
            self.ui.log_output.append(S4T.say(
                S4T.LOG_MARKS_DISCARDED, n=k, stack=m.stack))
            if what:
                self.ui.log_output.append(S4T.LOG_MARKS_DISCARDED_WHAT.format(
                    stack=m.stack, what=what))
        self._show_marks_held("")
        self._rejoin_saved_marks()

    def _rejoin_saved_marks(self) -> None:
        """The loaded table's marks from the file and the changes kept in
        Step 4 (after a held change was dropped, or a reload of a stack
        whose changes are kept), so every reader shows the same marks."""
        df = getattr(self, "_qc_features_df", None)
        if df is None or not self._loaded_is_region():
            return
        m = self._loaded_marks()
        if m is None:
            return
        try:
            tiers = m.current()
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-MARKS] marks not read again: {exc!r}")
            return
        df["qc_tier"] = [tiers.get(int(v), "") for v in df["label"]]
        self._blank_new_cells(df)
        self._refresh_after_marks_if_loaded()

    def _refresh_after_marks_if_loaded(self) -> None:
        if getattr(self, "_qc_features_df", None) is None:
            return
        try:
            self._refresh_after_marks()
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-MARKS] refresh failed: {exc!r}")

    def _flush_marks_for_shutdown(self) -> None:
        """At the panel's end: write what can be written; a held change is
        named in the log with its values (nothing can keep it past the
        process).  The write's signals are cut first, so a late answer
        never reaches a closing panel."""
        for _thread, worker in list(getattr(self, "_marks_threads", None)
                                    or ()):
            try:
                worker.finished.disconnect(self._on_marks_written)
            except (TypeError, RuntimeError):
                pass
        try:
            self._flush_marks_now("closing")
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-MARKS] shutdown write failed: {exc!r}")
        for m in self._held_marks():
            print(f"[STEP4-MARKS] shutdown: the marks of {m.unsaved_count} "
                  f"cells of {m.stack} could not be written: "
                  f"{m.unsaved_text()}")
