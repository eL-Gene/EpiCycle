"""Switching the active segmentation (cells / nuclei) on the controller.

On the fakes, with a workspace whose P1.tif has a cells result in
``regions/``: the switch is refused under a Step 4 job and stays on an
unsaved-edits Stay; it unloads the stack, keeps ②'s settings with the
segmentation they belong to and fills ② from the other one's, and opens the
same stack again only when the other segmentation has a result for it; every
finish of a job writes the segmentation the job was launched on, never the
one active when it lands; a load that lands after a switch is dropped.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from napari_epicycle.segmentation import _step4_region as R
from napari_epicycle.segmentation import _step4_text as T

from .test_step4_layout_copy_panel import _browse, _ctrl, _v2_ws, _wait


@pytest.fixture
def copied(qapp, tmp_path, monkeypatch):
    import napari_epicycle.ui_shell.theme as theme
    monkeypatch.setattr(theme, "themed_confirm", lambda *a, **k: True)
    monkeypatch.setattr(theme, "themed_notice", lambda *a, **k: None)
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    _browse(c, ws, monkeypatch)
    _wait(qapp, c)
    assert not c.state_manager.layout_pending
    return ws, c


def _load(qapp, c, name="P1.tif", timeout=60):
    c._request_load(name)
    _settle_load(qapp, c, timeout)
    assert c._current_stack_name == name


def _settle_load(qapp, c, timeout=60):
    t0 = time.time()
    while getattr(c, "_load_in_flight", False) and time.time() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.02)
    for _ in range(5):
        qapp.processEvents()


def _new(c, name="nuclei", kind="nuclei", start_from="", activate=False):
    c._ask_new_target = lambda: {"name": name, "kind": kind,
                                 "backend": "cellpose_useg3d",
                                 "start_from": start_from,
                                 "activate": activate}
    before = set(c.state_manager.target_order())
    c._on_new_target()
    (made,) = set(c.state_manager.target_order()) - before
    return made


def test_a_new_segmentation_is_saved_and_shown(qapp, copied):
    ws, c = copied
    t = _new(c)
    assert t == "nuclei"
    assert c.state_manager.active_target == "cells"
    rows = c.ui.target_rows
    assert [r["target"] for r in rows] == ["cells", "nuclei"]
    assert [r["active"] for r in rows] == [True, False]
    assert rows[1]["kind"] == "nuclei"
    from napari_epicycle.segmentation.state_manager import StackStateManager
    again = StackStateManager()
    again.load(str(ws))
    assert again.target_order() == ["cells", "nuclei"]
    assert T.LOG_TARGET_CREATED.format(target="nuclei") in c.ui.log_output.text()


def test_the_switch_unloads_and_opens_again_only_with_a_result(qapp, copied):
    ws, c = copied
    _load(qapp, c)
    _new(c)
    assert c._switch_target("nuclei")
    _settle_load(qapp, c)
    assert c._current_stack_name is None          # nuclei has no result
    assert c.ui.active_target_words == ("nuclei", "nuclei")
    assert T.LOG_TARGET_SWITCHED.format(target="nuclei") in \
        c.ui.log_output.text()
    # nothing to load back: P1 is not reconstructed for nuclei
    assert c.state_manager.get_stack_status("P1.tif") != "reconstructed"
    assert c._switch_target("cells")
    _settle_load(qapp, c)
    # back on cells: the stack cells had open when it was left opens again
    assert c.state_manager.get_stack_status("P1.tif") == "reconstructed"
    assert c._current_stack_name == "P1.tif"


def test_the_stack_opens_again_when_both_have_a_result(qapp, copied):
    ws, c = copied
    _new(c)
    # give nuclei a result for P1 too
    with c.state_manager.for_target("nuclei"):
        rec = c.state_manager.get_record("P1.tif")
        rec["target"], rec["target_kind"] = "nuclei", "nuclei"
        lab = np.zeros((3, 6, 6), np.uint32)
        lab[0:2, 1:4, 1:4] = 1
        sid, lw, store = R.segment_into_region(str(ws), rec, lab)
        assert store.target == "nuclei"
        c.state_manager.set_stack_status(
            "P1.tif", "reconstructed",
            region={"stack_id": sid, "target": "nuclei"})
    _load(qapp, c)
    cells_labels = c._labels_volume.copy()
    assert c._switch_target("nuclei")
    _settle_load(qapp, c)
    assert c._current_stack_name == "P1.tif"
    assert np.array_equal(c._labels_volume, lab)
    assert not np.array_equal(c._labels_volume, cells_labels)


def test_the_switch_is_refused_under_a_job(qapp, copied):
    ws, c = copied
    _new(c)
    c._predict_running = True
    try:
        assert not c._switch_target("nuclei")
    finally:
        c._predict_running = False
    assert c.state_manager.active_target == "cells"
    assert T.LOCK_ACTION_REFUSED.format(action="Switch segmentation") in \
        c.ui.log_output.text()


def test_stay_on_unsaved_edits_keeps_the_segmentation(qapp, copied):
    ws, c = copied
    _load(qapp, c)
    _new(c)
    c._has_unsaved_changes = True
    c._ask_unsaved = lambda stack: "stay"
    assert not c._switch_target("nuclei")
    assert c.state_manager.active_target == "cells"
    assert c._current_stack_name == "P1.tif"
    c._has_unsaved_changes = False


@pytest.fixture
def real(qapp, tmp_path):
    """The real panel and its controller (②'s widgets are real)."""
    from ._step4_panel import close, make_workspace, panel
    w = panel(qapp, make_workspace(tmp_path, patches=("P1.tif",)))
    yield w, w.controller
    close(w)


def test_settings_stay_with_their_segmentation(qapp, real):
    w, c = real
    _new(c)
    w.cell_width_um_sb.setValue(17.5)
    w.normalize_cb.setChecked(False)
    assert c._switch_target("nuclei")
    # a new segmentation starts from EpiCycle's defaults
    from napari_epicycle.segmentation import _step4_models as M
    assert w.cell_width_um_sb.value() == \
        M.STEP4_PRESET_EPICYCLE["cell_width_um_sb"]
    assert w.normalize_cb.isChecked() == \
        M.STEP4_PRESET_EPICYCLE["normalize_cb"]
    w.cell_width_um_sb.setValue(6.0)
    assert c._switch_target("cells")
    assert w.cell_width_um_sb.value() == 17.5
    assert not w.normalize_cb.isChecked()
    assert c._switch_target("nuclei")
    assert w.cell_width_um_sb.value() == 6.0
    assert w.seg_model_desc.text() == \
        T.SEG_MODEL_DESC_KIND.format(kind="nuclei")


def test_a_copy_of_the_settings_of_another(qapp, real):
    w, c = real
    w.cell_width_um_sb.setValue(12.0)
    t = _new(c, name="nuclei-2", start_from="cells", activate=True)
    assert c.state_manager.active_target == t
    assert w.cell_width_um_sb.value() == 12.0


def test_the_panel_rows_follow_the_segmentations(qapp, real):
    w, c = real
    assert w.mt_target_combo.isHidden()          # one: nothing to pick
    assert w.targets_list.count() == 1
    _new(c)
    assert not w.mt_target_combo.isHidden()
    assert w.targets_list.count() == 2
    items = [w.run_picker_combo.itemText(i)
             for i in range(w.run_picker_combo.count())]
    assert items == ["● cells  (0 of 1 stack)", "nuclei  (0 of 1 stack)"]
    assert [w.mt_target_combo.itemText(i) for i in range(2)] == items
    assert w.delete_target_btn.isEnabled()
    # a pick in ③'s row switches
    w.mt_target_combo.activated.emit(1)
    assert c.state_manager.active_target == "nuclei"
    assert w.run_picker_combo.currentIndex() == 1
    assert w.pipeline_desc_label.text() == \
        T.PIPELINE_DESC_TARGET.format(target="nuclei")
    # ①'s selection follows the active row after a switch from a combo
    assert w.selected_target() == "nuclei"


def test_the_segmentations_block_greys_under_a_job(qapp, real):
    w, c = real
    _new(c)
    c._set_step4_flag("_predict_running", True)
    try:
        for name in ("targets_list", "new_target_btn", "rename_target_btn",
                     "delete_target_btn", "run_picker_combo",
                     "mt_target_combo"):
            assert not getattr(w, name).isEnabled(), name
    finally:
        c._set_step4_flag("_predict_running", False)
    assert w.new_target_btn.isEnabled() and w.delete_target_btn.isEnabled()


def test_a_prediction_finish_writes_its_launch_segmentation(qapp, copied):
    ws, c = copied
    _new(c)
    c._run_target = "cells"
    c.state_manager.set_active_target("nuclei")
    c._on_prediction_completed("P2.tif", {"views": None,
                                          "model_snapshot": None,
                                          "source_stack_path": ""})
    assert c.state_manager.result_status("P2.tif", "cells") == "predicted"
    assert c.state_manager.result_status("P2.tif", "nuclei") == "unprocessed"


def test_a_stack_error_writes_its_launch_segmentation(qapp, copied):
    ws, c = copied
    _new(c)
    c._run_target = "nuclei"
    c._running = {}
    c._on_stack_error("P2.tif", "predict", "boom")
    assert c.state_manager.result_status("P2.tif", "nuclei") == "failed"
    assert c.state_manager.result_status("P2.tif", "cells") != "failed"


def test_a_reconstruct_names_the_launch_segmentation(qapp, copied):
    ws, c = copied
    _new(c, activate=True)
    (cfg,) = c._skip_held_marks([{"stack_name": "P2.tif"}])
    assert cfg["region_record"]["target"] == "nuclei"
    assert cfg["region_record"]["target_kind"] == "nuclei"
    folder, key = c._cache_place("P2.tif")
    assert folder.name == "nuclei"


def test_the_run_settings_outside_the_presets_stay_too(qapp, real):
    w, c = real
    _new(c)
    w.cellprob_sb.setValue(1.5)
    w.flow_thresh_sb.setValue(0.7)
    assert c._switch_target("nuclei")
    w.cellprob_sb.setValue(-2.0)
    assert c._switch_target("cells")
    assert w.cellprob_sb.value() == pytest.approx(1.5)
    assert w.flow_thresh_sb.value() == pytest.approx(0.7)
    adv = c.state_manager.target_settings("nuclei")["advanced"]
    assert adv["cellprob_sb"] == pytest.approx(-2.0)
    assert adv["method_combo"] == w.method_combo.currentData()
    assert c._switch_target("nuclei")
    assert w.cellprob_sb.value() == pytest.approx(-2.0)


def test_reopening_keeps_each_segmentations_settings(qapp, tmp_path):
    """At reopen ② shows the active segmentation's kept values, so the
    first switch keeps them instead of EpiCycle's defaults."""
    from ._step4_panel import close, make_workspace, panel, pump
    ws = make_workspace(tmp_path, patches=("P1.tif",))
    w = panel(qapp, ws)
    c = w.controller
    _new(c)
    assert c._switch_target("nuclei")
    w.cell_width_um_sb.setValue(6.0)
    assert c._switch_target("cells")
    w.cell_width_um_sb.setValue(17.5)
    assert c._switch_target("nuclei")             # both kept now
    close(w)
    pump(qapp)
    w2 = panel(qapp, ws)
    try:
        c2 = w2.controller
        assert c2.state_manager.active_target == "nuclei"
        assert w2.cell_width_um_sb.value() == pytest.approx(6.0)
        assert c2._switch_target("cells")
        assert w2.cell_width_um_sb.value() == pytest.approx(17.5)
        assert c2.state_manager.target_settings("nuclei")[
            "cell_width_um"] == pytest.approx(6.0)
    finally:
        close(w2)


def test_the_row_shows_the_kind_only_when_the_name_does_not(qapp, real):
    from napari_epicycle.segmentation.ui import (
        CARD_NAME_STYLE, TARGET_ROW_SHEET,
    )
    w, c = real
    _new(c)
    _new(c, name="walls", kind="cells")
    lw = w.targets_list
    rows = [lw.itemWidget(lw.item(i)) for i in range(lw.count())]
    assert [r._name.text() for r in rows] == ["cells", "nuclei", "walls"]
    assert rows[0]._kind.isHidden() and rows[1]._kind.isHidden()
    assert not rows[2]._kind.isHidden() and rows[2]._kind.text() == "cells"
    assert rows[0]._name.objectName() == "step4TargetName"
    assert rows[0].styleSheet() == TARGET_ROW_SHEET
    assert f"QLabel#step4TargetName {{ {CARD_NAME_STYLE} }}" in \
        TARGET_ROW_SHEET
    # two rows show; the third is reached by scrolling the list
    two = 2 * lw.frameWidth() + lw.sizeHintForRow(0) + lw.sizeHintForRow(1)
    assert lw.height() == two


def test_the_segmentation_list_has_the_family_look(qapp, real):
    """The list is styled like Step 3's run list (the shared list style in
    Step 4's green: the selected row filled with the accent tint); each
    text line is at least one line of its font, so no descender is cut
    (the row's height in the user's font is measured by the Session
    skeleton test, in a process with real fonts)."""
    from qtpy.QtWidgets import QAbstractItemView
    from napari_epicycle.ui_shell.theme import STEP4_ACCENT, list_style
    w, c = real
    _new(c)
    lw = w.targets_list
    assert lw.styleSheet() == list_style(STEP4_ACCENT)
    assert lw.verticalScrollMode() == QAbstractItemView.ScrollPerItem
    w.accordion.setCurrentIndex(0)
    for _ in range(5):
        qapp.processEvents()
    for i in range(lw.count()):
        row = lw.itemWidget(lw.item(i))
        for label in (row._name, row._line2):
            assert label.height() >= label.fontMetrics().height(), (
                label.text(), label.height(),
                label.fontMetrics().height())


def test_the_active_row_stays_in_view_after_a_rebuild(qapp, real):
    """Three segmentations: the list shows two rows and scrolls; after a
    rebuild the active row is on screen (the dot is never scrolled away),
    and the list never scrolls past its last full page."""
    w, c = real
    _new(c)
    third = _new(c, name="membrane", kind="cells")
    assert c._switch_target(third)
    w.accordion.setCurrentIndex(0)
    for _ in range(5):
        qapp.processEvents()
    lw = w.targets_list
    assert lw.count() == 3
    active = next(i for i in range(lw.count())
                  if lw.item(i).data(0x0100) == c.state_manager.active_target)
    rect = lw.visualItemRect(lw.item(active))
    assert lw.viewport().rect().contains(rect), (rect, lw.viewport().rect())
    # a later rebuild that keeps the active row selected still shows it
    # (a rebuild that selects another row shows that one: the next test)
    w.show_targets(list(w._target_rows),
                   selected=c.state_manager.active_target)
    for _ in range(5):
        qapp.processEvents()
    rect = lw.visualItemRect(lw.item(active))
    assert lw.viewport().rect().contains(rect)
    assert lw.verticalScrollBar().maximum() == lw.count() - 2


def test_delete_says_why_it_is_grey_on_screen(qapp, real):
    w, c = real
    assert not w.delete_target_btn.isEnabled()
    assert not w.delete_target_note.isHidden()
    assert w.delete_target_note.text() == T.TARGET_DELETE_LAST
    _new(c)
    assert w.delete_target_btn.isEnabled()
    assert w.delete_target_note.isHidden()


def test_a_wheel_over_the_closed_combo_never_switches(qapp, real):
    from qtpy.QtCore import QPoint, QPointF, Qt
    from qtpy.QtGui import QWheelEvent
    from qtpy.QtWidgets import QApplication
    w, c = real
    _new(c)
    for combo in (w.run_picker_combo, w.mt_target_combo):
        ev = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0),
                         QPoint(0, -120), Qt.NoButton, Qt.NoModifier,
                         Qt.NoScrollPhase, False)
        QApplication.sendEvent(combo, ev)
        qapp.processEvents()
        assert c.state_manager.active_target == "cells"
        assert combo.currentIndex() == 0


def test_enter_on_a_row_switches_like_a_double_click(qapp, real):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    w, c = real
    _new(c)
    w.targets_list.setCurrentRow(1)
    assert c.state_manager.active_target == "cells"   # a selection only
    QTest.keyClick(w.targets_list, Qt.Key_Return)
    assert c.state_manager.active_target == "nuclei"


def test_a_load_landing_after_a_switch_is_dropped(qapp, copied):
    ws, c = copied
    _new(c)
    c._load_token = 7
    c._load_launch = {"token": 7, "stack": "P1.tif",
                      "workspace": c.working_dir, "target": "cells"}
    assert not c._load_is_stale("P1.tif", 7)
    c.state_manager.set_active_target("nuclei")
    assert c._load_is_stale("P1.tif", 7)


def test_rename_changes_the_name_only(qapp, copied):
    ws, c = copied
    _new(c)
    c.ui.selected = "nuclei"
    c._ask_rename_target = lambda t: "Nuclei DAPI"
    c._on_rename_target()
    sm = c.state_manager
    assert sm.target_order() == ["cells", "nuclei"]
    assert sm.target_name("nuclei") == "Nuclei DAPI"
    assert T.LOG_TARGET_RENAMED.format(old="nuclei", target="Nuclei DAPI") \
        in c.ui.log_output.text()


def test_two_segmentations_add_the_line_to_the_rows(qapp, copied):
    ws, c = copied
    rows = c._build_rows()
    assert all("targets_line" not in r for r in rows)
    _new(c)
    rows = {r["name"]: r for r in c._build_rows()}
    assert rows["P1.tif"]["targets_line"].startswith("cells ")
    assert "nuclei ○" in rows["P1.tif"]["targets_line"]


def test_the_export_names_the_segmentation_from_the_second(qapp, copied):
    ws, c = copied
    assert c._export_default_name("2026-12-15", 2) == \
        T.EXPORT_DEFAULT_NAME.format(date="2026-12-15", n=2)
    _new(c)
    assert c._export_default_name("2026-12-15", 2) == \
        "features_cells_2026-12-15_2stacks.csv"


def test_a_stack_opens_again_only_for_the_segmentation_that_had_it(qapp,
                                                                     copied):
    ws, c = copied
    _new(c)
    assert c._switch_target("nuclei")
    assert c._switch_target("cells")
    _settle_load(qapp, c)
    # cells had nothing open when it was left: nothing opens by itself
    assert c._current_stack_name is None


def _manifest_for_p1(ws):
    """The earlier version's run folder of P1, with its manifest, kept in
    place after the copy (the copy moves nothing)."""
    import json
    run = ws / "artifacts" / "step4" / "runs" / "20261101T000000Z"
    (run / "manifest.json").write_text(json.dumps({
        "run_id": run.name, "labels_path": str(run / "labels_3d.tif"),
        "source_stack_path": str(ws / "artifacts/step1/patches/P1.tif"),
        "num_cells_final": 2}), encoding="utf-8")


def test_an_earlier_versions_runs_never_become_another_segmentations(
        qapp, tmp_path, monkeypatch):
    """A workspace copied from the earlier version keeps its run folders;
    a new segmentation takes none of them, stays writable, and the switch
    back works (the copied-workspace trap)."""
    import napari_epicycle.ui_shell.theme as theme
    from napari_epicycle.segmentation.state_manager import StackStateManager
    monkeypatch.setattr(theme, "themed_confirm", lambda *a, **k: True)
    monkeypatch.setattr(theme, "themed_notice", lambda *a, **k: None)
    ws = _v2_ws(tmp_path)
    _manifest_for_p1(ws)
    c = _ctrl()
    _browse(c, ws, monkeypatch)
    _wait(qapp, c)
    sm = c.state_manager
    assert not sm.layout_pending
    assert sm.stacks_with_result("cells") == ["P1.tif"]
    _new(c)
    assert c._switch_target("nuclei")
    assert sm.active_target == "nuclei"
    with sm.for_target("nuclei"):
        assert sm.get_stack_status("P1.tif") == "unprocessed"
        assert not sm.get_record("P1.tif").get("labels_path")
    assert not sm.layout_pending
    assert c._refuse_while_locked("Measure") is False
    assert c._switch_target("cells")
    assert sm.active_target == "cells"
    assert sm.stacks_with_result("cells") == ["P1.tif"]
    again = StackStateManager()
    again.load(str(ws))
    assert not again.layout_pending
    assert again.active_target == "cells"
    with again.for_target("nuclei"):
        assert again.get_stack_status("P1.tif") == "unprocessed"


def test_a_workspace_caught_by_that_trap_comes_back(qapp, tmp_path,
                                                    monkeypatch):
    """A state saved with the earlier version's run held by the second
    segmentation: the load drops it with one log line, the workspace is
    writable, and the switch back to cells works."""
    import json
    import napari_epicycle.ui_shell.theme as theme
    from napari_epicycle.segmentation.state_manager import step4_state_path
    asked = []

    def confirm(*a, **k):
        asked.append(a[1] if len(a) > 1 else k.get("title"))
        return True

    monkeypatch.setattr(theme, "themed_confirm", confirm)
    monkeypatch.setattr(theme, "themed_notice", lambda *a, **k: None)
    ws = _v2_ws(tmp_path)
    _manifest_for_p1(ws)
    c = _ctrl()
    _browse(c, ws, monkeypatch)
    _wait(qapp, c)
    _new(c)
    c.state_manager.set_active_target("nuclei")
    assert c.state_manager.save()
    path = step4_state_path(str(ws))
    data = json.loads(path.read_text("utf-8"))
    labels = str(ws / "artifacts/step4/runs/20261101T000000Z/labels_3d.tif")
    n = len(data["stacks"])
    for rec in data["stacks"].values():
        rec.setdefault("results", {})["nuclei"] = {
            "status": "reconstructed", "n_cells": 2,
            "legacy_paths": {"labels_path": labels}}
    path.write_text(json.dumps(data), encoding="utf-8")
    asked.clear()
    c2 = _ctrl()
    _browse(c2, ws, monkeypatch)
    _wait(qapp, c2)
    sm = c2.state_manager
    assert T.MIGRATE_TITLE not in asked            # no copy is asked for
    assert not sm.layout_pending
    line = T.STATE_ADOPTED_DROPPED.format(
        target="nuclei", results=T.count_phrase(n, "earlier-version result"))
    log = c2.ui.log_output.text()
    assert log.count(line) == 1
    assert "[state] [state]" not in log            # one prefix
    with sm.for_target("nuclei"):
        assert sm.get_stack_status("P1.tif") == "unprocessed"
    # the Browse saved the dropped state at once: the next load is clean
    again = json.loads(path.read_text("utf-8"))
    assert all("nuclei" not in (rec.get("results") or {})
               or not (rec["results"]["nuclei"].get("legacy_paths") or {})
               for rec in again["stacks"].values())
    c3 = _ctrl()
    _browse(c3, ws, monkeypatch)
    _wait(qapp, c3)
    assert line not in c3.ui.log_output.text()
    assert c2._switch_target("cells")
    assert sm.active_target == "cells"
    assert sm.stacks_with_result("cells") == ["P1.tif"]
    assert c2._refuse_while_locked("Measure") is False


def test_the_drop_line_names_the_segmentation_by_its_name(tmp_path):
    """After a rename the line names what the user sees, not the handle."""
    import json
    from napari_epicycle.segmentation.state_manager import (
        StackStateManager, step4_state_path,
    )
    sm = StackStateManager()
    sm.load(str(tmp_path))
    sm.register_stacks(["A.tif"])
    sm.add_target("nuclei", "nuclei")
    sm.rename_target("nuclei", "Nuclei DAPI")
    assert sm.save()
    path = step4_state_path(str(tmp_path))
    data = json.loads(path.read_text("utf-8"))
    (rec,) = data["stacks"].values()
    rec.setdefault("results", {})["nuclei"] = {
        "status": "reconstructed",
        "legacy_paths": {"labels_path": str(tmp_path / "l.tif")}}
    path.write_text(json.dumps(data), encoding="utf-8")
    again = StackStateManager()
    again.load(str(tmp_path))
    assert again.take_logs() == [T.STATE_ADOPTED_DROPPED.format(
        target="Nuclei DAPI", results="1 earlier-version result")]
    assert again.dropped_at_load == 1


def test_a_new_segmentation_starts_every_kept_value_from_the_defaults(
        qapp, real):
    from napari_epicycle.segmentation import _step4_models as M
    w, c = real
    _new(c)
    w.cellprob_sb.setValue(-1.0)
    w.flow_thresh_sb.setValue(0.6)
    w.gd_iters_sb.setValue(50)
    assert c._switch_target("nuclei")
    assert w.cellprob_sb.value() == pytest.approx(0.0)
    assert w.flow_thresh_sb.value() == pytest.approx(0.4)
    assert w.method_combo.currentData() == "direct"
    assert w.gd_iters_sb.value() == M.STEP4_PRESET_EPICYCLE["gd_iters_sb"]
    assert c._switch_target("cells")
    assert w.cellprob_sb.value() == pytest.approx(-1.0)
    assert w.flow_thresh_sb.value() == pytest.approx(0.6)
    assert w.gd_iters_sb.value() == 50
    # a segmentation that keeps only some values: the rest are defaults
    c.state_manager.set_target_settings(
        "nuclei", advanced={"cellprob_sb": 2.0})
    assert c._switch_target("nuclei")
    assert w.cellprob_sb.value() == pytest.approx(2.0)
    assert w.flow_thresh_sb.value() == pytest.approx(0.4)
    assert w.gd_iters_sb.value() == M.STEP4_PRESET_EPICYCLE["gd_iters_sb"]


def test_the_header_line_names_what_the_active_one_finds(qapp, real):
    w, c = real
    assert w.flow_subtitle_label.text() == T.FLOW_SUBTITLE
    _new(c)
    assert c._switch_target("nuclei")
    assert w.flow_subtitle_label.text() == \
        T.FLOW_SUBTITLE_KIND.format(kind="nuclei")
    assert c._switch_target("cells")
    assert w.flow_subtitle_label.text() == T.FLOW_SUBTITLE


# ---------------------------------------------------------------- T2-I


def test_a_segmentation_left_with_nothing_open_reopens_nothing(qapp, copied):
    """The stack a segmentation had open is remembered at every switch away,
    nothing included: left with nothing open, it reopens nothing."""
    ws, c = copied
    _new(c)
    _load(qapp, c)
    assert c._switch_target("nuclei")          # P1 has no nuclei result
    _settle_load(qapp, c)
    assert c._loaded_by_target == {"cells": "P1.tif"}
    assert c._switch_target("cells")
    _settle_load(qapp, c)
    assert c._current_stack_name == "P1.tif"    # it had P1 open
    c._unload_stack("closed by hand")
    assert c._switch_target("nuclei")
    _settle_load(qapp, c)
    assert c._loaded_by_target["cells"] is None
    assert c._switch_target("cells")
    _settle_load(qapp, c)
    assert c._current_stack_name is None        # it had nothing open


def test_a_workspace_change_forgets_the_remembered_stacks(
        qapp, copied, tmp_path, monkeypatch):
    """Browse and a quiet adopt start the memory afresh: a stack of the same
    name in the next workspace is never opened by itself."""
    ws, c = copied
    _new(c)
    _load(qapp, c)
    assert c._switch_target("nuclei")
    _settle_load(qapp, c)
    assert c._loaded_by_target
    other = _v2_ws(tmp_path / "b")
    _browse(c, other, monkeypatch)
    _wait(qapp, c)
    assert c._loaded_by_target == {}
    c._loaded_by_target["cells"] = "P1.tif"
    third = _v2_ws(tmp_path / "c")
    c.adopt_workspace(str(third), previous=c.working_dir)
    assert c.working_dir == str(third)
    assert c._loaded_by_target == {}


def test_a_pending_copy_never_lists_a_run_under_another_segmentation(
        qapp, tmp_path, monkeypatch):
    """While the earlier layout still waits for the copy, the run folders
    are listed under the first segmentation only (the fourth door)."""
    import json
    import napari_epicycle.ui_shell.theme as theme
    monkeypatch.setattr(theme, "themed_confirm", lambda *a, **k: False)
    monkeypatch.setattr(theme, "themed_notice", lambda *a, **k: None)
    ws = _v2_ws(tmp_path)
    c = _ctrl()
    _browse(c, ws, monkeypatch)                   # Later: the copy waits
    _wait(qapp, c)
    sm = c.state_manager
    assert sm.layout_pending
    # a run whose stack the state does not know yet
    run = ws / "artifacts" / "step4" / "runs" / "20261102T000000Z"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({
        "run_id": run.name, "labels_path": str(run / "labels_3d.tif"),
        "source_stack_path": str(ws / "artifacts/step1/patches/P9.tif")}),
        encoding="utf-8")
    sm.add_target("nuclei", "nuclei")
    sm.set_active_target("nuclei")
    c._refresh_stacks()
    with sm.for_target("nuclei"):
        assert sm.get_stack_status("P9.tif") != "reconstructed"
        assert not sm.get_record("P9.tif").get("labels_path")
    sm.set_active_target("cells")
    c._refresh_stacks()
    assert sm.result_status("P9.tif", "cells") == "reconstructed"


def test_a_rebuild_keeps_the_selected_row_in_view(qapp, real):
    """Three segmentations, the third active, the first selected: after a
    rebuild the selected row (the one Rename… and Delete… act on) is on
    screen."""
    w, c = real
    _new(c)
    third = _new(c, name="membrane", kind="cells")
    assert c._switch_target(third)
    w.accordion.setCurrentIndex(0)
    for _ in range(5):
        qapp.processEvents()
    lw = w.targets_list
    w.show_targets(list(w._target_rows), selected="cells")
    for _ in range(5):
        qapp.processEvents()
    assert w.selected_target() == "cells"
    rect = lw.visualItemRect(lw.currentItem())
    assert lw.viewport().rect().contains(rect), (rect, lw.viewport().rect())


def test_the_rows_grey_under_a_lock(qapp, real):
    """A locked list's rows look grey (the dot too), like the stack lists."""
    w, c = real
    _new(c)
    lw = w.targets_list
    row = lw.itemWidget(lw.item(0))
    on = [lab.palette().color(lab.foregroundRole()).name()
          for lab in (row._dot, row._name, row._line2)]
    lw.setEnabled(False)
    for _ in range(3):
        qapp.processEvents()
    for lab in (row._dot, row._name, row._line2):
        lab.style().unpolish(lab)
        lab.style().polish(lab)
    off = [lab.palette().color(lab.foregroundRole()).name()
           for lab in (row._dot, row._name, row._line2)]
    lw.setEnabled(True)
    assert off == ["#666666"] * 3, (on, off)
    assert on[0] != "#666666" and on[1] != "#666666"


def test_a_workspace_change_starts_unkept_settings_from_the_defaults(
        qapp, real, tmp_path):
    """Another workspace whose segmentation keeps no settings shows
    EpiCycle's defaults, never the values the last workspace left."""
    from napari_epicycle.segmentation import _step4_models as M
    from ._step4_panel import make_workspace
    w, c = real
    w.cellprob_sb.setValue(-1.0)
    w.flow_thresh_sb.setValue(0.6)
    w.gd_iters_sb.setValue(50)
    other = make_workspace(tmp_path / "other", patches=("Q1.tif",))
    c.adopt_workspace(str(other), previous=c.working_dir)
    assert c.working_dir == str(other)
    assert not c._has_kept_settings()
    assert w.cellprob_sb.value() == pytest.approx(0.0)
    assert w.flow_thresh_sb.value() == pytest.approx(0.4)
    assert w.gd_iters_sb.value() == M.STEP4_PRESET_EPICYCLE["gd_iters_sb"]
