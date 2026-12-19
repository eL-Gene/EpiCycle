"""Step 4's one-time copy into the region layout, on the panel.

The controller mixes this in.  A workspace an earlier EpiCycle saved keeps
its Step 4 results in the earlier layout (``layout_pending`` on the state
manager): Step 4 shows them read-only (rows, loads and the Workbench work;
every change refuses and asks again) until the user copies them.  The copy
runs on a worker under the Step 4 lock (``_migrate_running``, its lock line
counting the stacks), and the state is saved last, by the copy's finish.
The recovery offer for a state an older EpiCycle set aside is here too.
"""
from __future__ import annotations

from qtpy.QtCore import QObject, Signal

from . import _step4_text as S4T


def _plugin_version() -> str:
    """The version recorded with a copy: the package's own ``__version__``
    (the one place the plugin declares it), else the installed metadata."""
    try:
        from .. import __version__
        if __version__:
            return str(__version__)
    except Exception:      # noqa: BLE001
        pass
    try:
        from importlib.metadata import version
        return version("napari-epicycle")
    except Exception:      # noqa: BLE001
        return ""


class _LayoutCopyWorker(QObject):
    """Runs ``copy_layout`` on a worker thread; never touches Qt widgets."""

    progress = Signal(int, int, str)
    done = Signal(object, object, object)     # state, report, changed ids
    failed = Signal(str, str)                 # "busy" / "error", the message

    def __init__(self, workspace: str, state: dict) -> None:
        super().__init__()
        self._ws = workspace
        self._state = state

    def run(self) -> None:
        from . import _step4_region as R
        try:
            changed = R.changed_since_copy(self._ws, self._state)
            state, report = R.copy_layout(
                self._ws, self._state, plugin_version=_plugin_version(),
                progress=self._emit_progress, force=changed)
        except R.CopyRefused as exc:
            self.failed.emit("busy", str(exc))
            return
        except BaseException as exc:      # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.failed.emit("error", f"{type(exc).__name__}: {exc}")
            return
        self.done.emit(state, report, changed)

    def _emit_progress(self, k: int, n: int, name: str) -> None:
        self.progress.emit(int(k), int(n), str(name))


class _ChangedSinceCopyWorker(QObject):
    """Which copied stacks an earlier EpiCycle edited after the copy (reads
    the head and tail of each earlier file: off the main thread)."""

    finished = Signal(object)

    def __init__(self, workspace: str, state: dict) -> None:
        super().__init__()
        self._ws, self._state = workspace, state

    def run(self) -> None:
        from . import _step4_region as R
        try:
            changed = R.changed_since_copy(self._ws, self._state)
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-STATE] the check after the copy failed: {exc!r}")
            changed = []
        self.finished.emit({"changed": changed})


#: Actions that only read: allowed while the copy is declined.
_READ_ACTIONS = ("Load", "Tick")


class LayoutCopyMixin:
    """The copy offer, the worker's wiring, the read-only refusal and the
    recovery offer.  Needs the controller's ``state_manager``, ``ui``,
    ``working_dir``, ``_start_step4_thread`` and ``_refresh_stacks``."""

    def _layout_pending(self) -> bool:
        sm = getattr(self, "state_manager", None)
        return bool(getattr(sm, "layout_pending", False)) and \
            getattr(sm, "newer_schema", None) is None

    def _refuse_layout_pending(self, what: str) -> bool:
        """True (and the offer) when *what* would change results that are not
        copied into the new layout yet."""
        if not self._layout_pending():
            return False
        if what in _READ_ACTIONS or str(what).startswith("Compute"):
            return False
        print(f"[STEP4-STATE] {what} refused: the layout copy is pending")
        self._log_line(S4T.MIGRATE_REFUSED.format(action=what))
        self._offer_layout_copy()
        return True

    def _log_line(self, line: str) -> None:
        try:
            self.ui.log_output.append(line)
        except Exception:      # noqa: BLE001
            pass

    def _offer_layout_copy(self) -> bool:
        """The one question: Copy now / Later.  True when the copy started."""
        if not self._layout_pending() or getattr(self, "_migrate_running",
                                                 False):
            return False
        try:
            from ..ui_shell.theme import themed_confirm
            yes = themed_confirm(self.ui, S4T.MIGRATE_TITLE,
                                 S4T.MIGRATE_BODY,
                                 confirm_text=S4T.MIGRATE_NOW,
                                 cancel_text=S4T.MIGRATE_LATER,
                                 accent="green")
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-STATE] copy offer not shown: {exc}")
            yes = False
        if not yes:
            self._log_line(f"[state] {S4T.MIGRATE_READ_ONLY}")
            self._refresh_step4_lock()
            return False
        return self._start_layout_copy()

    def _start_layout_copy(self) -> bool:
        from ._step4_lock import is_locked
        if not self.working_dir or is_locked(self):
            return False
        if getattr(self, "_current_stack_name", None) is not None:
            # its edits could not be saved anyway (the copy was pending)
            self._unload_stack("the results are being copied")
        from . import _step4_region as R
        state = self.state_manager.state_copy()
        # the count the lock line shows before the copy's first word
        self._migrate_progress = (0, len(R.copy_todo(state)))
        worker = _LayoutCopyWorker(str(self.working_dir), state)
        worker.progress.connect(self._on_layout_copy_progress)
        worker.done.connect(self._on_layout_copy_done)
        worker.failed.connect(self._on_layout_copy_failed)
        thread = self._start_step4_thread(
            worker, "_migrate_running", quit_on=("done", "failed"),
            attr="_migrate")
        return thread is not None

    def _on_layout_copy_progress(self, k: int, n: int, name: str) -> None:
        self._migrate_progress = (int(k), int(n))
        print(f"[STEP4-MIGRATE] {k}/{n} {name}")
        self._refresh_step4_lock()

    def _on_layout_copy_done(self, state, report, changed) -> None:
        sm = self.state_manager
        sm.apply_layout_copy(state)
        try:
            ok = sm.save(layout_copy=True)
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-MIGRATE] state not saved: {exc}")
            ok = False
        for sid, entry in sorted(((report or {}).get("stacks") or {}).items()):
            name = sm.display_name_of(sid) or sid
            if entry.get("refused"):
                self._log_line(S4T.MIGRATE_STACK_REFUSED.format(
                    stack=name, why=entry["refused"]))
            elif entry.get("stale"):
                self._log_line(S4T.MIGRATE_STACK_STALE.format(
                    stack=name, why=entry["stale"]))
        # the stacks copied (a refused one was not)
        n = sum(1 for e in ((report or {}).get("stacks") or {}).values()
                if not e.get("refused"))
        if ok:
            self._log_line(
                f"[state] {S4T.say(S4T.MIGRATE_DONE, n=n)}")
            if changed:
                print(f"[STEP4-MIGRATE] copied again: {changed}")
                self._log_line("[state] " + S4T.say(
                    S4T.MIGRATE_CHANGED_SINCE, n=len(changed)))
        else:
            # the region folders are written; only the state save failed
            self._log_line(f"[state] {S4T.MIGRATE_SAVE_FAILED}")
            try:
                from ..ui_shell.theme import themed_notice
                themed_notice(self.ui, S4T.MIGRATE_TITLE,
                              S4T.MIGRATE_SAVE_FAILED, accent="green")
            except Exception as exc:      # noqa: BLE001
                print(f"[STEP4-MIGRATE] notice not shown: {exc}")
        try:
            self._restore_session_from_state()
            self._refresh_stacks()
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-MIGRATE] refresh after the copy failed: {exc}")

    def _on_layout_copy_failed(self, kind: str, message: str) -> None:
        print(f"[STEP4-MIGRATE] failed ({kind}): {message}")
        text = S4T.MIGRATE_BUSY if kind == "busy" else S4T.MIGRATE_FAILED
        self._log_line(f"[state] {text}")
        self._log_line(f"[state] {message}")
        try:
            from ..ui_shell.theme import themed_notice
            themed_notice(self.ui, S4T.MIGRATE_TITLE, text, accent="green")
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-MIGRATE] notice not shown: {exc}")

    def _offer_recovery(self) -> bool:
        """An older EpiCycle saved its state over this version's: offer this
        version's set-aside state back (never silently).  True when it was
        put back and loaded."""
        sm = self.state_manager
        cand = getattr(sm, "recovery_candidate", None)
        if not cand:
            return False
        try:
            from ..ui_shell.theme import themed_confirm
            yes = themed_confirm(
                self.ui, S4T.RECOVER_TITLE,
                S4T.RECOVER_BODY.format(file=cand[0].name),
                confirm_text=S4T.RECOVER_USE,
                cancel_text=S4T.RECOVER_KEEP, accent="green")
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP4-STATE] recovery offer not shown: {exc}")
            yes = False
        if not yes:
            sm.recovery_candidate = None
            return False
        if sm.restore_recovery():
            sm.load(self.working_dir)
            self._report_state_messages(show=False)
            self._say_changed_since_copy()
            return True
        return False

    def _say_changed_since_copy(self) -> None:
        """After this version's state is put back: the stacks the older
        version edited after the copy keep the copied results; say which."""
        from ._step4_region_io import run_and_wait
        sm = self.state_manager
        res = run_and_wait(_ChangedSinceCopyWorker(
            str(self.working_dir), sm.state_copy())) or {}
        changed = list(res.get("changed") or [])
        if not changed:
            return
        names = ", ".join(sm.display_name_of(s) or s for s in changed)
        print(f"[STEP4-STATE] changed after the copy: {changed}")
        self._log_line("[state] " + S4T.say(
            S4T.RECOVER_CHANGED_SINCE, n=len(changed), names=names))
