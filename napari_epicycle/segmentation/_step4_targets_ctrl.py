"""Step 4's segmentations on the panel: make, rename, delete and switch.

The controller mixes this in.  A stack can hold several segmentations (cells
and nuclei, say): each has its own model, settings and one result per stack;
the stacks, ticks and voxel sizes are shared.  One segmentation is ACTIVE:
② Segment and ③ Measure & tidy show it, and Predict, Reconstruct, Measure,
Save, Finalize, Reset and Export act on it.  It is made, renamed and deleted
in ① Session only; ② and ③'s Segmentation rows only pick it.

The switch is refused under any Step 4 job.  It asks about unsaved label
edits (Save / Discard / Stay), closes the stack open in ③, keeps ②'s
settings with the segmentation they belong to, makes the other one active,
fills ② from that one's settings, rebuilds the lists and opens the same
stack again when it has a result there.  Every step is timed in one
``[S4-SWITCH-PERF]`` line.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from qtpy.QtCore import QObject, Signal

from . import _step4_region as S4REG
from . import _step4_text as S4T
from . import _targets as S4TG


#: Segment's settings outside the presets that a run reads, kept per
#: segmentation too
KEPT_EXTRA = ("cellprob_sb", "flow_thresh_sb", "method_combo")
#: Their values in a new panel: what a new segmentation starts from when
#: none are kept for it (the presets then write their own on top)
KEPT_EXTRA_DEFAULTS = {"cellprob_sb": 0.0, "flow_thresh_sb": 0.4,
                       "method_combo": "direct"}


def _widget_value(w):
    if hasattr(w, "currentData"):                # a combo, by its data
        return w.currentData()
    if hasattr(w, "isChecked") and not hasattr(w, "setValue"):
        return bool(w.isChecked())
    if hasattr(w, "value"):
        return w.value()
    return None


class _TargetDeleteWorker(QObject):
    """Moves one segmentation's result of every stack to that stack's
    trash; never touches Qt widgets.  A result that cannot move (a file
    open in another program) is reported, never retried here."""

    done = Signal(object, object)     # moved [stack], held [(stack, why)]

    def __init__(self, workspace: str, items) -> None:
        super().__init__()
        self._ws = workspace
        self._items = list(items)       # [(stack, record)]

    def run(self) -> None:
        moved, held = [], []
        for stack, record in self._items:
            try:
                store = S4REG.open_store(self._ws, record, lock_timeout=5.0)
                # (a folder already gone has nothing to move)
                dest = store.trash() if store is not None else None
                print(f"[STEP4-TARGET] {stack} -> {dest}")
                moved.append(stack)
            except BaseException as exc:      # noqa: BLE001 -- held or gone
                print(f"[STEP4-TARGET] {stack} not moved: {exc!r}")
                held.append((stack, f"{type(exc).__name__}: {exc}"))
        self.done.emit(moved, held)


class TargetsMixin:
    """The Segmentations block, the Segmentation rows and the switch."""

    # ------------------------------------------------------------------
    # What the panel shows
    # ------------------------------------------------------------------

    def _target_rows(self, rows):
        """One record per segmentation for ① and the two combos: the counts
        are over the stacks listed in ①."""
        sm = self.state_manager
        names = [r["name"] for r in rows or []]
        active = sm.active_target
        out = []
        for t in sm.target_order():
            k, n, m = S4TG.counts(S4TG.statuses_of(sm, names, t))
            name = sm.target_name(t)
            out.append({"target": t, "name": name, "kind": sm.target_kind(t),
                        "line2": S4TG.row_line2(k, n, m),
                        "item": S4TG.combo_item(name, k, n,
                                                active=t == active),
                        "active": t == active})
        return out

    def _push_targets(self, rows=None):
        """The Segmentations block, both Segmentation rows and the words
        that follow the active segmentation (the Model line, Pipeline
        status's line)."""
        if rows is None:
            rows = getattr(self, "_rows", []) or []
        show = getattr(self.ui, "show_targets", None)
        # after a switch, ①'s selection follows the active row once
        select = getattr(self, "_targets_select_next", None)
        self._targets_select_next = None
        if callable(show):
            show(self._target_rows(rows), selected=select)
        words = getattr(self.ui, "set_active_target_words", None)
        if callable(words):
            words(kind=self.state_manager.target_kind(),
                  name=self.state_manager.target_name())

    def _targets_line_parts(self, name):
        sm = self.state_manager
        return [(sm.target_name(t), sm.result_status(name, t))
                for t in sm.target_order()]

    # ------------------------------------------------------------------
    # ②'s settings, kept per segmentation
    # ------------------------------------------------------------------

    def _setting_names(self):
        from ._step4_models import STEP4_PRESET_EPICYCLE
        names = list(STEP4_PRESET_EPICYCLE) + [
            n for n in KEPT_EXTRA if n not in STEP4_PRESET_EPICYCLE]
        return [n for n in names if getattr(self.ui, n, None) is not None]

    def _has_kept_settings(self) -> bool:
        """The active segmentation has values kept at a switch."""
        st = self.state_manager.target_settings()
        return isinstance(st.get("advanced"), dict) or \
            st.get("cell_width_um") is not None or bool(st.get("channels"))

    def _remember_target_settings(self, target=None) -> None:
        """Keep ②'s model, channels, cell width, ticks and Advanced values
        with *target* (the active segmentation by default)."""
        values = {}
        for name in self._setting_names():
            try:
                values[name] = _widget_value(getattr(self.ui, name))
            except Exception:      # noqa: BLE001
                continue
        width = values.pop("cell_width_um_sb", None)
        channels = None
        if hasattr(self.ui, "chosen_channels"):
            try:
                channels = list(self.ui.chosen_channels())
            except Exception:      # noqa: BLE001
                channels = None
        self.state_manager.set_target_settings(
            target, active_model=getattr(self, "_active_model", None),
            channels=channels, cell_width_um=width, advanced=values,
            start_from=self._start_from_key())

    def _refill_segment_from_target(self, *, model=None,
                                    start_from=None) -> None:
        """Fill ② from the active segmentation's settings: the model card,
        then its kept values (or the defaults for one that keeps none), then
        its channels.  At a reopen or a Browse, *model* and *start_from* are
        the session's, used where the segmentation keeps none (and the
        Start from line, already said, is not said again)."""
        st = self.state_manager.target_settings()
        self._set_active_model(st.get("active_model") or model, save=False)
        adv = st.get("advanced")
        width = st.get("cell_width_um")
        key = st.get("start_from") or start_from or "epicycle"
        # every kept widget is written: a value the segmentation does not
        # keep starts from EpiCycle's defaults, never from the one shown
        from ._step4_models import STEP4_PRESET_EPICYCLE
        defaults = {**STEP4_PRESET_EPICYCLE, **KEPT_EXTRA_DEFAULTS}
        names = self._setting_names()
        extra = {n: KEPT_EXTRA_DEFAULTS[n] for n in names
                 if n in KEPT_EXTRA_DEFAULTS}
        if isinstance(adv, dict) or width is not None:
            values = {n: defaults[n] for n in names if n in defaults}
            values.update(adv or {})
            if width is not None:
                values["cell_width_um_sb"] = width
            self._refresh_start_from_items()
            self._write_setting_values(values, "kept")
            combo = self.ui.start_from_combo
            if key == "custom" and combo.findData("custom") < 0:
                combo.addItem(S4T.SEG_PRESET_CUSTOM, "custom")
            self._select_start_from(key if combo.findData(key) >= 0
                                    else "epicycle")
        else:
            self._write_setting_values(extra, "defaults")
            self._refresh_start_from_items()
            if key not in ("step3", "useg3d") or \
                    self.ui.start_from_combo.findData(key) < 0:
                key = "epicycle"
            self._apply_start_from(key, save=False, log=start_from is None)
        channels = st.get("channels")
        if channels and hasattr(self.ui, "set_channel_choice"):
            self._refresh_channel_combos()
            self.ui.set_channel_choice(self.ui.chan1_combo, channels[0])
            if len(channels) > 1:
                self.ui.set_channel_choice(self.ui.chan2_combo, channels[1])

    # ------------------------------------------------------------------
    # The switch
    # ------------------------------------------------------------------

    def _on_target_picked(self, target):
        """A double-click in ①'s list, or a pick in ② / ③'s row."""
        if not self._switch_target(str(target)):
            self._push_targets()          # the rows show the active one again

    def _switch_target(self, target: str) -> bool:
        """Make *target* the active segmentation; False when refused or
        stayed."""
        sm = self.state_manager
        if target == sm.active_target:
            return True
        if target not in sm.targets():
            print(f"[STEP4-TARGET] switch to unknown {target!r} ignored")
            return False
        if self._refuse_while_locked("Switch segmentation"):
            return False
        # a write-mode re-load (after a read-only adopt) comes first: it
        # can change what is known, and nothing is closed yet
        self._ensure_writable_state()
        if target not in sm.targets():
            print(f"[STEP4-TARGET] switch to {target!r}: gone after re-load")
            return False
        t0 = time.perf_counter()
        # read before the question: its Discard unloads the stack itself
        loaded = (self._current_stack_name
                  if getattr(self, "_labels_volume", None) is not None
                  else None)
        if not self._settle_unsaved("switching segmentation"):
            print("[STEP4-TARGET] switch stayed (unsaved edits)")
            return False
        t1 = time.perf_counter()
        if self._current_stack_name:
            self._unload_stack("switching segmentation")
        t2 = time.perf_counter()
        # each segmentation keeps the stack it had open (this session and
        # this workspace only), none included: left with nothing open, it
        # reopens nothing
        opened = getattr(self, "_loaded_by_target", None)
        if opened is None:
            opened = self._loaded_by_target = {}
        opened[sm.active_target] = loaded
        self._remember_target_settings()
        sm.set_active_target(target)
        self._persist_state()
        t3 = time.perf_counter()
        self._refill_segment_from_target()
        # the newly active segmentation's records against the disk (a
        # folder removed by hand shows as it is, not as it was)
        self._reconcile_state(write=True)
        t4 = time.perf_counter()
        self._targets_select_next = target
        self._refresh_stacks()
        t5 = time.perf_counter()
        # the stack open now if the new one has a result for it, else the
        # one this segmentation had open when it was left
        again = next((s for s in (loaded, opened.get(target)) if s and
                      sm.get_stack_status(s) in S4TG.RECONSTRUCTED_OR_LATER),
                     None)
        loaded = again
        if again:
            self._request_load(loaded)
        t6 = time.perf_counter()
        name = sm.target_name()
        self.ui.log_output.append(S4T.LOG_TARGET_SWITCHED.format(target=name))
        ms = lambda a, b: f"{(b - a) * 1000:.0f}"      # noqa: E731
        print(f"[S4-SWITCH-PERF] to {target}: settle {ms(t0, t1)} ms, "
              f"unload {ms(t1, t2)} ms, save {ms(t2, t3)} ms, "
              f"refill {ms(t3, t4)} ms, lists {ms(t4, t5)} ms, "
              f"reload request {ms(t5, t6)} ms "
              f"({'reloading ' + loaded if again else 'nothing to reload'})"
              f", total {ms(t0, t6)} ms")
        return True

    # ------------------------------------------------------------------
    # New, Rename, Delete (① Session only)
    # ------------------------------------------------------------------

    def _ask_new_target(self):
        """The New segmentation window's answers, or None (Cancel)."""
        from ._new_target_dialog import NewTargetDialog
        sm = self.state_manager
        # the first kind no segmentation is named after yet (a workspace
        # with cells is offered nuclei)
        free = next((k for k in S4T.TARGET_KINDS
                     if not S4TG.name_problem(sm, k)), None)
        # every kind word already names one: the name starts empty
        dlg = NewTargetDialog(
            self.ui, mode="new", kind=free or S4T.TARGET_KINDS[0],
            prefill=free is not None,
            start_choices=[(t, sm.target_name(t))
                           for t in sm.target_order()],
            check_name=lambda n: S4TG.name_problem(sm, n))
        try:
            return dlg.answers() if dlg.exec_() else None
        finally:
            dlg.deleteLater()

    def _ask_rename_target(self, target):
        from ._new_target_dialog import NewTargetDialog
        sm = self.state_manager
        dlg = NewTargetDialog(
            self.ui, mode="rename", name=sm.target_name(target),
            check_name=lambda n: S4TG.name_problem(sm, n, but=target))
        try:
            return dlg.answers()["name"] if dlg.exec_() else None
        finally:
            dlg.deleteLater()

    def _target_has_predictions(self, target: str) -> bool:
        """*target* has 2D predictions: its prediction-cache folder, or a
        stack past unprocessed for it with no 3D result (predicted, failed
        or cut short)."""
        if self.working_dir and \
                (self._prediction_cache_dir() / target).is_dir():
            return True
        sm = self.state_manager
        with sm.for_target(target):
            statuses = sm.get_all_stack_statuses()
        with_result = set(sm.stacks_with_result(target))
        return any(st != "unprocessed" and name not in with_result
                   for name, st in statuses.items())

    def _confirm_delete_target(self, name: str, n: int,
                               predictions: bool = False) -> bool:
        """The red question: what goes to the trash (*n* stacks' results)
        and whether 2D predictions are set aside; "no results yet" only
        when nothing was made for it (never "on 0 stacks")."""
        from ..ui_shell.theme import pipe_units, themed_confirm
        if n > 0:
            text = S4T.TARGET_DELETE_CONFIRM.format(
                target=name, n=n, units=pipe_units("stack", n))
            if predictions:
                text += " " + S4T.TARGET_DELETE_PREDICTIONS_ASIDE
        elif predictions:
            text = S4T.TARGET_DELETE_CONFIRM_PREDICTIONS.format(target=name)
        else:
            text = S4T.TARGET_DELETE_CONFIRM_EMPTY.format(target=name)
        return themed_confirm(
            self.ui, S4T.TARGET_DELETE_TITLE, text,
            confirm_text=S4T.TARGET_DELETE_BTN, cancel_text=S4T.CANCEL_BTN,
            accent="red", default="cancel")

    def _region_target_folders(self):
        """Every folder name already under ``regions/{stack}/`` (a new
        handle never takes one, even one another tool wrote)."""
        root = Path(self.working_dir or "") / "regions"
        out = set()
        if not self.working_dir or not root.is_dir():
            return out
        try:
            for stack in root.iterdir():
                if stack.is_dir() and not stack.name.startswith("."):
                    for t in stack.iterdir():
                        if t.is_dir():
                            out.add(t.name)
        except OSError:
            pass
        return out

    def _on_new_target(self):
        if self._refuse_while_locked("New segmentation"):
            return
        if not self.working_dir:
            return
        answers = self._ask_new_target()
        if not answers:
            return
        sm = self.state_manager
        self._ensure_writable_state()
        source = answers.get("start_from") or ""
        settings = None
        if source and source in sm.targets():
            if source == sm.active_target:
                self._remember_target_settings()
            settings = sm.target_settings(source)
        target = sm.add_target(answers.get("kind") or "cells",
                               answers.get("name") or "",
                               backend=answers.get("backend")
                               or "cellpose_useg3d",
                               settings=settings,
                               taken=self._region_target_folders())
        self._persist_state()
        name = sm.target_name(target)
        print(f"[STEP4-TARGET] created {target} ({name}, "
              f"{sm.target_kind(target)})")
        self.ui.log_output.append(S4T.LOG_TARGET_CREATED.format(target=name))
        if answers.get("activate") and self._switch_target(target):
            return
        self._refresh_stacks()

    def _selected_or_active_target(self):
        sel = getattr(self.ui, "selected_target", None)
        t = sel() if callable(sel) else None
        return t if t in self.state_manager.targets() else \
            self.state_manager.active_target

    def _on_rename_target(self):
        if self._refuse_while_locked("Rename segmentation"):
            return
        sm = self.state_manager
        target = self._selected_or_active_target()
        new = self._ask_rename_target(target)
        if not new or new == sm.target_name(target):
            return
        if S4TG.name_problem(sm, new, but=target):
            return
        old = sm.target_name(target)
        self._ensure_writable_state()
        sm.rename_target(target, new)
        self._persist_state()
        self.ui.log_output.append(S4T.LOG_TARGET_RENAMED.format(
            old=old, target=new))
        self._refresh_stacks()

    def _on_delete_target(self):
        if self._refuse_while_locked("Delete segmentation"):
            return
        sm = self.state_manager
        if len(sm.target_order()) <= 1:
            self.ui.log_output.append(S4T.TARGET_DELETE_LAST)
            return
        target = self._selected_or_active_target()
        name = sm.target_name(target)
        stacks = sm.stacks_with_result(target)
        if not self._confirm_delete_target(
                name, len(stacks), self._target_has_predictions(target)):
            return
        self._delete_target(target)

    def _delete_target(self, target: str) -> bool:
        """Move every result of *target* to its stack's trash on a worker
        (under the Step 4 lock), then forget the segmentation.  A result
        that cannot move (a file open in another program) keeps the
        segmentation, its prediction cache and the stack open in ③; the
        others are gone.  False when the worker did not start."""
        sm = self.state_manager
        self._ensure_writable_state()
        # its marks are going to the trash with it: written now, then
        # forgotten, so no later write lands in a trashed folder
        self._flush_marks_now("deleting a segmentation")
        self._forget_target_marks(target)
        (getattr(self, "_loaded_by_target", None) or {}).pop(target, None)
        items = []
        for stack in sm.stacks_with_result(target):
            with sm.for_target(target):
                items.append((stack, dict(sm.get_record(stack))))
        self._delete_launch = {"target": target, "name": sm.target_name(target),
                               "t0": time.perf_counter()}
        worker = _TargetDeleteWorker(str(self.working_dir), items)
        worker.done.connect(self._on_target_delete_done)
        thread = self._start_step4_thread(
            worker, "_delete_running", quit_on=("done",), attr="_tdelete")
        return thread is not None

    def _forget_target_marks(self, target: str) -> None:
        """Drop the open marks of *target*'s results (the registry is keyed
        by result folder: ``regions/{stack}/{target}``)."""
        reg = getattr(self, "_marks_open", None) or {}
        tail = os.path.normcase(os.sep + target)
        for key in [k for k in reg if os.path.normcase(k).endswith(tail)]:
            reg.pop(key, None)
            print(f"[STEP4-MARKS] forgotten with its segmentation: {key}")

    def _on_target_delete_done(self, moved, held) -> None:
        from ..ui_shell.theme import pipe_units, themed_notice
        sm = self.state_manager
        launch = getattr(self, "_delete_launch", None) or {}
        target, name = launch.get("target"), launch.get("name") or ""
        if target not in sm.targets():
            return
        for stack in moved:
            with sm.for_target(target):
                record = sm.get_record(stack)
                # Step 4's own files of that result (Workbench cache,
                # removed border cells, exported meshes) are deleted
                self._delete_derived_files(stack, record)
                sm.restore_record(stack, None)
        was_active = target == sm.active_target
        loaded = self._current_stack_name
        if was_active and loaded and loaded in moved:
            # its result is in the trash: nothing left to save
            self._unload_stack("its segmentation is deleted")
        for stack, why in held:
            self.ui.log_output.append(f"[delete] {stack} ({name}): {why}")
        if held:
            text = S4T.TARGET_DELETE_HELD.format(
                n=len(held), units=pipe_units("stack", len(held)),
                target=name)
            self.ui.log_output.append(text)
            self._persist_state()
            self._refresh_stacks()
            themed_notice(self.ui, S4T.TARGET_DELETE_TITLE, text,
                          accent="green")
            return
        self._move_target_cache_aside(target)
        sm.remove_target(target)
        self._persist_state()
        if was_active:
            self._refill_segment_from_target()
        self._refresh_stacks()
        n = len(moved)
        self.ui.log_output.append(S4T.LOG_TARGET_DELETED.format(
            target=name, n=n, units=pipe_units("stack", n)))
        t0 = launch.get("t0") or time.perf_counter()
        print(f"[S4-TARGET-PERF] delete {target}: {n} results moved in "
              f"{(time.perf_counter() - t0) * 1000:.0f} ms")

    def _move_target_cache_aside(self, target: str) -> None:
        """The deleted segmentation's 2D prediction cache moves aside (a
        later segmentation of the same name must never find it)."""
        if not self.working_dir:
            return
        base = self._prediction_cache_dir()
        folder = base / target
        if not folder.is_dir():
            return
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dest = base / ".deleted" / f"{target}-{stamp}"
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(str(folder), str(dest))
            print(f"[STEP4-TARGET] cache {folder} -> {dest}")
        except OSError as exc:
            print(f"[STEP4-TARGET] cache of {target} not moved: {exc}")

