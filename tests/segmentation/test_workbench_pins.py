"""Pinned features in the Workbench's feature table.

A pin lists a feature a second time, in a first group "★ Pinned", for
every stack of the workspace (the workspace's Step 4 state keeps the
names).  Both rows are the same feature: a tick, a rescale, the odd tag,
the selection's marks and the detail panel's highlight reach every row of
it.  A pinned feature this stack did not measure is listed greyed, with no
tick box.
"""
from __future__ import annotations

import inspect
import re

import pytest

from napari_epicycle.segmentation import _workbench_text as T

from napari_epicycle.segmentation.analysis_widget import PINNED_ROLE

from ._wb_features_tab import close, dock, header_row, pump

PINNED = T.PINNED_GROUP


@pytest.fixture
def wb():
    w = dock()
    yield w
    close(w)


def rows_of(wb, feat):
    """Every row of *feat* that has a tick box, top first."""
    from qtpy.QtCore import Qt

    t = wb.feature_table
    return [r for r in range(t.rowCount())
            if t.item(r, wb.COL_CHECK) is not None
            and t.item(r, wb.COL_CHECK).flags() & Qt.ItemIsUserCheckable
            and t.item(r, wb.COL_CHECK).data(Qt.UserRole) == feat]


def ticked(wb, row):
    from qtpy.QtCore import Qt

    return wb.feature_table.item(row, wb.COL_CHECK).checkState() == Qt.Checked


def click_star(wb, row):
    """A real left click on the star of *row*'s name cell."""
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    t = wb.feature_table
    t.scrollToItem(t.item(row, wb.COL_NAME))
    pump()
    rect = wb.pin_rect_of(row)
    assert rect is not None and rect.isValid()
    QTest.mouseClick(t.viewport(), Qt.LeftButton, Qt.NoModifier,
                     rect.center())
    pump(5)


# ── the words ──

def test_the_words():
    assert T.PINNED_GROUP == "★ Pinned"
    assert T.PIN_ABSENT_TIP == "not measured on this stack"
    assert T.PIN_ON == "★" and T.PIN_OFF == "☆"
    assert "unpin" in T.PIN_TIP and "★ Pinned" in T.PIN_TIP
    assert "unsaved" in T.PIN_UNSAVED


# ── pin and unpin ──

def test_no_pin_no_group(wb):
    assert wb.pinned_features() == []
    assert PINNED not in wb._category_rows
    assert PINNED not in wb._category_header_rows


def test_a_click_on_the_star_pins_then_unpins(wb):
    got = []
    wb.pins_changed.connect(got.append)
    own = rows_of(wb, "solidity")
    assert len(own) == 1
    click_star(wb, own[0])
    assert wb.pinned_features() == ["solidity"]
    assert got == [["solidity"]]
    # the group is first, and the feature keeps its own group's row
    assert header_row(wb, PINNED) == 0
    rows = rows_of(wb, "solidity")
    assert len(rows) == 2 and rows[0] in wb._category_rows[PINNED]
    assert any(rows[1] in rs for c, rs in wb._category_rows.items()
               if c != PINNED)
    # the star of the pinned row unpins
    click_star(wb, rows[0])
    assert wb.pinned_features() == [] and got[-1] == []
    assert PINNED not in wb._category_rows
    assert len(rows_of(wb, "solidity")) == 1


def test_the_star_shows_pinned_and_on_hover_only(wb):
    wb.set_pinned_features(["area"])
    t = wb.feature_table
    d = wb._name_delegate
    pinned_row, own_row = rows_of(wb, "area")
    other = rows_of(wb, "extent")[0]
    idx = t.model().index
    assert d.glyph(idx(pinned_row, wb.COL_NAME)) == T.PIN_ON
    assert d.glyph(idx(own_row, wb.COL_NAME)) == T.PIN_ON
    t.hover_row = -1
    assert d.glyph(idx(other, wb.COL_NAME)) == ""
    t.hover_row = other
    assert d.glyph(idx(other, wb.COL_NAME)) == T.PIN_OFF
    # a header row never shows one
    assert d.glyph(idx(header_row(wb, PINNED), wb.COL_NAME)) == ""


def test_set_pinned_features_says_nothing_and_keeps_ticks(wb):
    got = []
    wb.pins_changed.connect(got.append)
    ticks = wb.get_selected_features()
    wb.set_pinned_features(["area", "area", "extent"])
    assert wb.pinned_features() == ["area", "extent"]
    assert got == []
    assert wb.get_selected_features() == ticks


# ── ticks: every row of the feature ──

def test_ticking_either_row_ticks_both(wb):
    from qtpy.QtCore import Qt

    wb.set_pinned_features(["area"])
    t = wb.feature_table
    a, b = rows_of(wb, "area")
    t.item(a, wb.COL_CHECK).setCheckState(Qt.Unchecked)
    assert not ticked(wb, a) and not ticked(wb, b)
    assert "area" not in wb.get_selected_features()
    t.item(b, wb.COL_CHECK).setCheckState(Qt.Checked)
    assert ticked(wb, a) and ticked(wb, b)
    assert "area" in wb.get_selected_features()


def test_select_all_and_none_reach_both_rows(wb):
    wb.set_pinned_features(["area", "extent"])
    wb._deselect_all()
    assert not any(ticked(wb, r) for f in ("area", "extent")
                   for r in rows_of(wb, f))
    wb._select_all()
    assert all(ticked(wb, r) for f in ("area", "extent")
               for r in rows_of(wb, f))
    # the count says each feature once
    assert wb.selection_label.text() == T.FEAT_COUNT.format(
        k=len(wb._feature_names), n=len(wb._feature_names))


def test_the_group_box_of_either_group_ticks_the_twin(wb):
    from qtpy.QtCore import Qt

    wb.set_pinned_features(["area"])
    wb._deselect_all()
    wb._on_header_box_clicked(PINNED)
    a, b = rows_of(wb, "area")
    assert ticked(wb, a) and ticked(wb, b)
    box = wb.feature_table.cellWidget(header_row(wb, PINNED), wb.COL_CHECK)
    assert box.check_state() == Qt.Checked


# ── a pin this stack did not measure ──

def test_an_absent_pin_is_greyed_with_no_tick_box(wb):
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QColor

    from napari_epicycle.segmentation.analysis_widget import _TEXT_DIM

    wb.set_pinned_features(["area", "never_measured_here"])
    t = wb.feature_table
    rows = wb._category_rows[PINNED]
    assert len(rows) == 2
    absent = [r for r in rows if "never_measured_here"
              in t.item(r, wb.COL_NAME).text()]
    assert len(absent) == 1
    r = absent[0]
    cb = t.item(r, wb.COL_CHECK)
    assert not (cb.flags() & Qt.ItemIsUserCheckable)
    assert cb.data(Qt.CheckStateRole) is None
    name = t.item(r, wb.COL_NAME)
    assert name.toolTip() == T.PIN_ABSENT_TIP
    assert name.foreground().color() == QColor(_TEXT_DIM)
    assert wb._name_delegate.glyph(
        t.model().index(r, wb.COL_NAME)) == T.PIN_ON
    # the header counts what can be ticked; its box reads full when it is
    head = t.item(header_row(wb, PINNED), wb.COL_CHECK).text()
    assert head.endswith("of 1 used")
    wb._select_all()
    box = t.cellWidget(header_row(wb, PINNED), wb.COL_CHECK)
    assert box.check_state() == Qt.Checked
    # it can be unpinned like any other
    wb.toggle_pin("never_measured_here")
    assert wb.pinned_features() == ["area"]


# ── find and fold ──

def test_the_find_box_filters_the_pinned_rows(wb):
    wb.set_pinned_features(["area", "solidity"])
    t = wb.feature_table
    wb.find_edit.setText("solidity")
    pump()
    for r in rows_of(wb, "solidity"):
        assert not t.isRowHidden(r)
    for r in rows_of(wb, "area"):
        assert t.isRowHidden(r)
    assert not t.isRowHidden(header_row(wb, PINNED))
    wb.find_edit.setText("zzz no such feature")
    pump()
    assert t.isRowHidden(header_row(wb, PINNED))
    wb.find_edit.setText("")
    pump()
    assert not any(t.isRowHidden(r) for r in wb._category_rows[PINNED])


def _find_numbers(wb):
    text = wb.find_count_label.text()
    k = int(text.split(" of ")[0].replace(",", ""))
    total = int(text.split(" of ")[1].split()[0].replace(",", ""))
    return k, total


def test_the_find_count_counts_a_feature_once(wb):
    n = len(wb._feature_names)
    want = sum(1 for f in wb._feature_names
               if wb._feature_matches(f, "area"))
    assert 0 < want < n
    wb.set_pinned_features(["area"])
    wb.find_edit.setText("area")
    pump()
    # "area" matches and has two rows: it is counted once
    assert _find_numbers(wb) == (want, n)


def test_a_find_matching_only_an_absent_pin_counts_it(wb):
    n = len(wb._feature_names)
    wb.set_pinned_features(["zq_not_here"])
    wb.find_edit.setText("zq_not")
    pump()
    assert _find_numbers(wb) == (1, n + 1)
    assert wb.find_count_label.isVisibleTo(wb)
    assert not wb.find_none_label.isVisibleTo(wb)
    row = wb._category_rows[PINNED][0]
    assert not wb.feature_table.isRowHidden(row)


def test_fold_all_and_a_header_click_fold_the_group(wb):
    wb.set_pinned_features(["area", "extent"])
    t = wb.feature_table
    wb.fold_all()
    assert PINNED in wb._collapsed
    assert all(t.isRowHidden(r) for r in wb._category_rows[PINNED])
    assert t.item(header_row(wb, PINNED), wb.COL_CHECK).text().startswith(
        "▸ " + PINNED)
    wb.open_all()
    wb.on_category_header_clicked(PINNED, ctrl=False)
    assert wb._collapsed == {PINNED}
    assert all(t.isRowHidden(r) for r in wb._category_rows[PINNED])
    # its twins in their own groups stay shown
    assert not t.isRowHidden(rows_of(wb, "area")[1])
    assert wb.collapsed_groups() == [PINNED]


def test_a_pin_keeps_the_folds(wb):
    wb.on_category_header_clicked("Morphology", ctrl=False)
    wb.set_pinned_features(["area"])
    assert "Morphology" in wb._collapsed
    assert all(wb.feature_table.isRowHidden(r)
               for r in wb._category_rows["Morphology"])


# ── a rescale, the odd tag, the selection's marks, the highlight ──

def test_a_rescale_change_updates_both_rows(wb):
    wb.set_pinned_features(["area"])
    t = wb.feature_table
    a, b = rows_of(wb, "area")
    combo = t.cellWidget(a, wb.COL_XFRM)
    combo.setCurrentIndex(combo.findData("rank"))
    pump()
    assert wb._transforms["area"] == "rank"
    assert t.cellWidget(b, wb.COL_XFRM).currentData() == "rank"
    assert (t.item(a, wb.COL_SKEW).text() == t.item(b, wb.COL_SKEW).text())
    assert (t.item(a, wb.COL_NORM).text() == t.item(b, wb.COL_NORM).text())
    ia = t.cellWidget(a, wb.COL_SPARK).pixmap().toImage()
    ib = t.cellWidget(b, wb.COL_SPARK).pixmap().toImage()
    assert ia == ib
    # and back from the other row
    combo_b = t.cellWidget(b, wb.COL_XFRM)
    combo_b.setCurrentIndex(combo_b.findData("raw"))
    pump()
    assert t.cellWidget(a, wb.COL_XFRM).currentData() == "raw"


def test_restore_transforms_reaches_both_rows(wb):
    wb.set_pinned_features(["extent"])
    wb.restore_transforms({"extent": "log"})
    for r in rows_of(wb, "extent"):
        assert wb.feature_table.cellWidget(r, wb.COL_XFRM).currentData() \
            == "log"


def test_the_odd_tag_is_on_both_rows(wb):
    from napari_epicycle.segmentation.analysis_widget import ODD_TAG_ROLE

    wb.set_pinned_features(["area"])
    t = wb.feature_table
    wb.odd_values = {"area": (2, [3, 4])}
    wb._refresh_odd_rows(["area"])
    tags = [t.item(r, wb.COL_NAME).data(ODD_TAG_ROLE)
            for r in rows_of(wb, "area")]
    assert tags[0] == tags[1] == T.ODD_TAG.format(n="2")


def test_the_selection_marks_are_on_both_rows(wb):
    wb.set_pinned_features(["area"])
    t = wb.feature_table
    a, b = rows_of(wb, "area")
    before = t.cellWidget(b, wb.COL_SPARK).pixmap().toImage()
    wb.set_selected_labels(range(1, 30))
    pump()
    ia = t.cellWidget(a, wb.COL_SPARK).pixmap().toImage()
    ib = t.cellWidget(b, wb.COL_SPARK).pixmap().toImage()
    assert ia == ib and ib != before


def test_the_detail_highlight_covers_every_row(wb):
    from qtpy.QtCore import QModelIndex

    wb.set_pinned_features(["area"])
    t = wb.feature_table
    a, b = rows_of(wb, "area")
    t.selectRow(a)
    wb._on_row_clicked(a, wb.COL_NAME)
    sm = t.selectionModel()
    assert sm.isRowSelected(a, QModelIndex())
    assert sm.isRowSelected(b, QModelIndex())
    other = rows_of(wb, "extent")[0]
    t.selectRow(other)
    wb._on_row_clicked(other, wb.COL_NAME)
    assert not sm.isRowSelected(a, QModelIndex())
    assert not sm.isRowSelected(b, QModelIndex())


# ── the state: a workspace-wide list, saved by the controller ──

def test_the_state_keeps_the_pins_per_workspace(tmp_path):
    from napari_epicycle.segmentation.state_manager import StackStateManager

    sm = StackStateManager()
    sm.load(str(tmp_path))
    assert sm.get_workbench_pins() == []
    assert "workbench_pins" not in (sm._state.get("session") or {})
    sm.set_workbench_pins(["area", "extent", "area"])
    assert sm.get_workbench_pins() == ["area", "extent"]
    assert sm.save()
    fresh = StackStateManager()
    fresh.load(str(tmp_path))
    assert fresh.get_workbench_pins() == ["area", "extent"]
    fresh.set_workbench_pins([])
    assert "workbench_pins" not in fresh._state["session"]


class _FakeStateManager:
    """Just the pin store and a save that answers as told."""

    def __init__(self, pins=()):
        self.pins = list(pins)
        self.saves = 0
        self.save_blocked = False
        self.newer_schema = None
        self.layout_pending = False
        self.needs_write_load = False

    def get_workbench_pins(self):
        return list(self.pins)

    def set_workbench_pins(self, names):
        self.pins = [str(n) for n in names]

    def save(self):
        self.saves += 1
        return not self.save_blocked


def _wired(tmp_path):
    """The controller and a Workbench, ``pins_changed`` connected as the
    dock's opening connects it, the table's pins read from the workspace
    (as a stack's load does)."""
    from ._workbench_ctrl import wired

    c, w = wired(tmp_path)
    w.pins_changed.connect(c._on_workbench_pins_changed)
    c._push_workspace_pins()
    return c, w


def test_a_burst_of_pins_is_saved_once(tmp_path):
    c, w = _wired(tmp_path)
    try:
        fake = _FakeStateManager()
        c.state_manager = fake
        feat, other = w._feature_names[0], w._feature_names[1]
        w.toggle_pin(feat)
        # the state follows at once; the file waits for the burst to end
        assert fake.pins == [feat] and fake.saves == 0
        assert c._pin_save_timer.isActive()
        assert c._pin_save_timer.interval() == 300
        w.toggle_pin(other)
        w.toggle_pin(feat)
        assert fake.pins == [other] and fake.saves == 0
        c._flush_pin_save()
        assert fake.saves == 1 and not c._pin_save_timer.isActive()
        c._flush_pin_save()                 # nothing waits: no second save
        assert fake.saves == 1
    finally:
        w.deleteLater()
        pump()


def test_the_timer_saves_by_itself(tmp_path):
    import time

    c, w = _wired(tmp_path)
    try:
        fake = _FakeStateManager()
        c.state_manager = fake
        w.toggle_pin(w._feature_names[0])
        t0 = time.time()
        while fake.saves == 0 and time.time() - t0 < 5:
            pump()
            time.sleep(0.02)
        assert fake.saves == 1
    finally:
        w.deleteLater()
        pump()


def test_shutdown_writes_a_waiting_pin(tmp_path):
    c, w = _wired(tmp_path)
    try:
        fake = _FakeStateManager()
        c.state_manager = fake
        w.toggle_pin(w._feature_names[0])
        assert fake.saves == 0
        c.shutdown()
        assert fake.saves == 1
    finally:
        w.deleteLater()
        pump()


def test_the_dock_opening_connects_the_pins(tmp_path):
    """The real ``_open_analysis_dock`` (no viewer: a floating window)
    connects ``pins_changed``; the test connects nothing itself."""
    from napari_epicycle.segmentation.state_manager import StackStateManager

    from ._step4_fakes import controller
    from ._workbench_ctrl import table

    c = controller(tmp_path)
    c._current_stack_name = "s.tif"
    c.state_manager.set_stack_status("s.tif", "qc_extracted")
    c._qc_features_df = table()
    c._open_analysis_dock()
    w = c._analysis_widget
    try:
        assert w is not None
        feat = w._feature_names[2]
        w.toggle_pin(feat)
        c._flush_pin_save()
        fresh = StackStateManager()
        fresh.load(str(tmp_path))
        assert fresh.get_workbench_pins() == [feat]
    finally:
        w.hide()
        w.deleteLater()
        pump()


def test_a_workspace_change_keeps_the_other_workspaces_pins(
        tmp_path, monkeypatch):
    """A pin clicked on the table of workspace A after a Browse to B
    leaves B's saved pins as they were, on disk and in memory."""
    from qtpy.QtWidgets import QFileDialog

    from napari_epicycle.segmentation.state_manager import StackStateManager

    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    sm_b = StackStateManager()
    sm_b.load(str(b))
    sm_b.set_workbench_pins(["x_feature", "y_feature"])
    assert sm_b.save()
    c, w = _wired(a)
    try:
        feat = w._feature_names[0]
        w.toggle_pin(feat)                   # A's pin, waiting to be saved
        monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                            staticmethod(lambda *a_, **k: str(b)))
        c._restore_session_from_state = lambda *a_, **k: None
        c._refresh_stacks = lambda: None
        c._browse_workdir()
        assert c.working_dir == str(b)
        # A's waiting pin went to A before B was read
        fresh_a = StackStateManager()
        fresh_a.load(str(a))
        assert fresh_a.get_workbench_pins() == [feat]
        # no stack is loaded: the stale table shows no pins
        assert w.pinned_features() == []
        # a click on the stale table is put back and saves nothing
        w.toggle_pin(w._feature_names[1])
        c._flush_pin_save()
        assert w.pinned_features() == []
        assert c.state_manager.get_workbench_pins() == ["x_feature",
                                                        "y_feature"]
        fresh_b = StackStateManager()
        fresh_b.load(str(b))
        assert fresh_b.get_workbench_pins() == ["x_feature", "y_feature"]
    finally:
        w.deleteLater()
        pump()


def test_a_table_built_for_another_workspace_is_refused(tmp_path):
    """The token: a table whose pins were read from another workspace
    (the workspace moved under it) writes nothing."""
    c, w = _wired(tmp_path)
    try:
        fake = _FakeStateManager(["kept"])
        c.state_manager = fake
        c._pins_root = "somewhere else"
        w.toggle_pin(w._feature_names[0])
        c._flush_pin_save()
        assert fake.pins == ["kept"] and fake.saves == 0
        # the table shows the loaded workspace's own pins again
        assert w.pinned_features() == ["kept"]
    finally:
        w.deleteLater()
        pump()


def test_the_pins_come_back_when_the_workbench_is_filled(tmp_path):
    from napari_epicycle.segmentation.state_manager import StackStateManager

    c, w = _wired(tmp_path)
    try:
        feat = w._feature_names[1]
        w.toggle_pin(feat)
        c._flush_pin_save()
        fresh = StackStateManager()
        fresh.load(str(tmp_path))
        assert fresh.get_workbench_pins() == [feat]
        w.set_pinned_features([])
        c.state_manager = fresh
        c._populate_analysis_features()
        assert w.pinned_features() == [feat]
        assert w._category_rows.get(PINNED)
    finally:
        w.deleteLater()
        pump()


@pytest.mark.parametrize("why", ["save_blocked", "layout_pending", "newer"])
def test_a_refused_save_keeps_the_pin_shown_and_says_so(tmp_path, why):
    c, w = _wired(tmp_path)
    try:
        sm = c.state_manager
        if why == "save_blocked":
            sm.save_blocked = True
        elif why == "layout_pending":
            sm.layout_pending = True
        else:
            sm.newer_schema = 99
        feat = w._feature_names[0]
        w.toggle_pin(feat)
        c._flush_pin_save()
        assert w.pinned_features() == [feat]
        assert w._category_rows.get(PINNED)
        assert c.ui.log_output.lines[-1] == f"[state] {T.PIN_UNSAVED}"
        assert c.state_manager.get_workbench_pins() == (
            [] if why == "newer" else [feat])
    finally:
        w.deleteLater()
        pump()


# ── a real click on the star: nothing else happens ──

def test_a_star_click_neither_selects_nor_shows_nor_ungates(wb):
    from qtpy.QtCore import QModelIndex

    t = wb.feature_table
    own = rows_of(wb, "extent")[0]
    t.selectRow(own)
    wb._on_row_clicked(own, wb.COL_NAME)
    assert wb._current_detail_feature == "extent"
    wb._gate_btn.setChecked(True)
    gated, clicked = [], []
    wb.labels_gated.connect(gated.append)
    t.cellClicked.connect(lambda r, c: clicked.append(r))
    click_star(wb, rows_of(wb, "solidity")[0])
    assert wb.pinned_features() == ["solidity"]
    assert clicked == [] and gated == []
    assert wb._gate_btn.isChecked()
    assert wb._current_detail_feature == "extent"
    assert not wb._detail_panel.isHidden()
    sm = t.selectionModel()
    for r in rows_of(wb, "solidity"):
        assert not sm.isRowSelected(r, QModelIndex())
    assert sm.isRowSelected(rows_of(wb, "extent")[0], QModelIndex())


def test_a_pending_pin_stops_the_row_click(wb):
    wb._pending_pins.append("solidity")
    try:
        wb._on_row_clicked(rows_of(wb, "extent")[0], wb.COL_NAME)
        assert getattr(wb, "_current_detail_feature", None) != "extent"
        wb.on_category_header_clicked("Morphology", ctrl=False)
        folded = set(wb._collapsed)
        wb._on_cell_clicked(header_row(wb, "Morphology"), wb.COL_NAME)
        assert wb._collapsed == folded
    finally:
        wb._pending_pins.clear()


def test_two_clicks_before_the_turn_are_both_applied_in_order(wb):
    got = []
    wb.pins_changed.connect(got.append)
    wb._on_pin_clicked("area")
    wb._on_pin_clicked("extent")
    pump(5)
    assert wb.pinned_features() == ["area", "extent"]
    assert got == [["area", "extent"]]
    assert wb._pending_pins == []


# ── the row under the mouse stays put ──

def test_the_clicked_features_own_row_stays_under_the_mouse(wb):
    from qtpy.QtCore import Qt

    t = wb.feature_table
    bar = t.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    pump()
    assert bar.value() > 0
    vp_h = t.viewport().height()
    pick = [r for r in rows_of_all(wb) if 30 < t.rowViewportPosition(r)
            < vp_h - 30]
    assert pick
    row = pick[len(pick) // 2]
    feat = t.item(row, wb.COL_CHECK).data(Qt.UserRole)
    y = t.rowViewportPosition(row)
    rect = wb.pin_rect_of(row)
    from qtpy.QtTest import QTest
    QTest.mouseClick(t.viewport(), Qt.LeftButton, Qt.NoModifier,
                     rect.center())
    pump(5)
    assert wb.pinned_features() == [feat]
    home = rows_of(wb, feat)[-1]
    assert home == row + 2            # the header and the pinned row above
    assert t.rowViewportPosition(home) == y
    assert t.rowAt(rect.center().y()) == home
    # and the unpin from the same place
    QTest.mouseClick(t.viewport(), Qt.LeftButton, Qt.NoModifier,
                     wb.pin_rect_of(home).center())
    pump(5)
    assert wb.pinned_features() == []
    assert t.rowViewportPosition(rows_of(wb, feat)[0]) == y


def rows_of_all(wb):
    from qtpy.QtCore import Qt

    t = wb.feature_table
    return [r for r in range(t.rowCount())
            if t.item(r, wb.COL_CHECK) is not None
            and t.item(r, wb.COL_CHECK).flags() & Qt.ItemIsUserCheckable]


# ── the table after a pin: the same as a whole build ──

def _table_rows(wb):
    from qtpy.QtCore import Qt

    t = wb.feature_table
    out = []
    for r in range(t.rowCount()):
        cb, nm = t.item(r, wb.COL_CHECK), t.item(r, wb.COL_NAME)
        out.append((nm.text(), cb.data(Qt.UserRole),
                    bool(cb.flags() & Qt.ItemIsUserCheckable),
                    bool(nm.data(PINNED_ROLE)), t.isRowHidden(r),
                    type(t.cellWidget(r, wb.COL_XFRM)).__name__,
                    t.columnSpan(r, wb.COL_NAME)))
    return (out, {k: list(v) for k, v in wb._category_rows.items()},
            dict(wb._category_header_rows))


@pytest.mark.parametrize("steps", [
    (("pin", "solidity"), ("pin", "extent"), ("pin", "area")),
    (("pin", "solidity"), ("pin", "extent"), ("pin", "area"),
     ("pin", "extent")),
    (("set", ["never_here", "area", "solidity"]),),
    (("set", ["area", "solidity"]), ("set", ["solidity", "area"])),
    (("pin", "area"), ("set", [])),
])
def test_a_pin_changes_only_the_pinned_rows(wb, steps):
    wb.on_category_header_clicked("Morphology", ctrl=False)
    wb.find_edit.setText("e")
    pump()
    for kind, arg in steps:
        if kind == "pin":
            wb.toggle_pin(arg)
        else:
            wb.set_pinned_features(arg)
    got = _table_rows(wb)
    wb._rebuild_table()
    assert got == _table_rows(wb)


def test_a_pin_does_not_build_the_table_again(wb, monkeypatch):
    calls = []
    monkeypatch.setattr(wb, "_rebuild_table", lambda: calls.append(1))
    wb.toggle_pin("area")
    wb.toggle_pin("extent")
    wb.toggle_pin("area")
    assert calls == []
    assert wb.pinned_features() == ["extent"]


# ── the detail panel's feature after a pin ──

def test_a_shown_feature_with_one_row_keeps_its_highlight(wb):
    from qtpy.QtCore import QModelIndex

    t = wb.feature_table
    own = rows_of(wb, "extent")[0]
    t.selectRow(own)
    wb._on_row_clicked(own, wb.COL_NAME)
    wb.toggle_pin("solidity")
    row = rows_of(wb, "extent")[0]
    assert t.selectionModel().isRowSelected(row, QModelIndex())
    assert t.currentRow() == row
    # its own pin, then the unpin from the pinned row
    wb.toggle_pin("extent")
    wb.toggle_pin("extent")
    row = rows_of(wb, "extent")[0]
    assert t.selectionModel().isRowSelected(row, QModelIndex())
    assert t.currentRow() == row


# ── small things ──

def test_a_folded_empty_pinned_group_opens_with_the_next_pin(wb):
    wb.toggle_pin("area")
    wb.on_category_header_clicked(PINNED, ctrl=False)
    assert PINNED in wb._collapsed
    wb.toggle_pin("area")                     # the group goes
    wb.toggle_pin("extent")                   # and comes back open
    assert PINNED not in wb._collapsed
    assert not any(wb.feature_table.isRowHidden(r)
                   for r in wb._category_rows[PINNED])
    # a pin into a group that is there and folded keeps the fold
    wb.on_category_header_clicked(PINNED, ctrl=False)
    wb.toggle_pin("area")
    assert PINNED in wb._collapsed


def test_a_tick_draws_each_shape_once(wb, monkeypatch):
    from qtpy.QtCore import Qt

    wb.set_pinned_features(["area"])
    drawn = []
    real = wb._set_sparkline_cell
    monkeypatch.setattr(wb, "_set_sparkline_cell",
                        lambda r, p, s: (drawn.append(r), real(r, p, s)))
    a, b = rows_of(wb, "area")
    state = wb.feature_table.item(a, wb.COL_CHECK).checkState()
    wb.feature_table.item(a, wb.COL_CHECK).setCheckState(
        Qt.Unchecked if state == Qt.Checked else Qt.Checked)
    assert sorted(drawn) == [a, b]
    drawn.clear()
    wb._on_header_box_clicked(PINNED)
    assert sorted(drawn) == [a, b]


def test_the_hover_row_follows_a_scroll(wb):
    from qtpy.QtGui import QCursor

    t = wb.feature_table
    bar = t.verticalScrollBar()
    assert bar.maximum() > 2
    bar.setValue(0)
    t._set_hover_row(3)
    bar.setValue(2)
    pos = t.viewport().mapFromGlobal(QCursor.pos())
    want = (t.rowAt(pos.y()) if t.viewport().rect().contains(pos)
            else -1)
    assert t.hover_row == want


def test_unpin_from_the_own_row(wb):
    wb.toggle_pin("solidity")
    home = rows_of(wb, "solidity")[-1]
    click_star(wb, home)
    assert wb.pinned_features() == []
    assert PINNED not in wb._category_rows


def test_two_pins_keep_their_order(wb):
    wb.toggle_pin("solidity")
    wb.toggle_pin("area")
    t = wb.feature_table
    from qtpy.QtCore import Qt
    order = [t.item(r, wb.COL_CHECK).data(Qt.UserRole)
             for r in wb._category_rows[PINNED]]
    assert order == ["solidity", "area"]
    wb.toggle_pin("solidity")
    assert wb.pinned_features() == ["area"]
    assert [t.item(r, wb.COL_CHECK).data(Qt.UserRole)
            for r in wb._category_rows[PINNED]] == ["area"]


def test_keys_on_an_absent_pin(wb):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    wb.set_pinned_features(["zq_not_here", "area"])
    t = wb.feature_table
    absent = wb._category_rows[PINNED][0]
    t.setFocus()
    t.setCurrentCell(absent, wb.COL_NAME)
    ticks = wb.get_selected_features()
    QTest.keyClick(t, Qt.Key_Space)
    pump()
    assert wb.get_selected_features() == ticks
    assert wb.pinned_features() == ["zq_not_here", "area"]
    assert t.currentRow() == absent          # no jump to another name
    QTest.keyClick(t, Qt.Key_Down)
    pump()
    assert t.currentRow() == rows_of(wb, "area")[0]
    assert wb._current_detail_feature == "area"
    t.setCurrentCell(absent, wb.COL_NAME)
    QTest.keyClick(t, Qt.Key_Up)
    pump()
    assert t.currentRow() == absent          # nothing above to step to


# ── no private documents cited ──

def _block(module, start: str, end: str) -> str:
    """The source of *module* from the line starting with *start* to the
    line before the one starting with *end* (both found once)."""
    src = inspect.getsource(module)
    i = src.index(start)
    j = src.index(end, i + len(start))
    assert src.count(start) == 1
    return src[i:j]


def test_no_private_citations_in_the_pin_code():
    """Every block the pins added, whole: the table and its delegate, the
    widget's pins section (from its marker to the shapes' drawing), the
    pinned group of the table build, the row visibility,
    the controller's pin section and its workspace hooks, the state's two
    accessors, and this file."""
    from napari_epicycle.segmentation import analysis_widget as aw
    from napari_epicycle.segmentation import controller as ctl
    from napari_epicycle.segmentation import state_manager as smod

    W = aw.AnalysisControlsWidget
    C = ctl.SegmentStackController
    parts = [
        _block(aw, "class _FeatureTable(", "class _NameDelegate("),
        _block(aw, "class _NameDelegate(", "#: A rich tooltip's longest"),
        _block(aw, "    # ── pins ──", "    def _set_sparkline_cell("),
        inspect.getsource(W._rebuild_table),
        inspect.getsource(W._apply_row_visibility),
        inspect.getsource(W._insert_absent_pin_row),
        inspect.getsource(W._on_row_clicked),
        inspect.getsource(W._on_cell_clicked),
        _block(ctl, "    def _workspace_key(", "    # Workbench maps on a"),
        inspect.getsource(C._populate_analysis_features),
        inspect.getsource(C._browse_workdir),
        inspect.getsource(C.adopt_workspace),
        inspect.getsource(smod.StackStateManager.get_workbench_pins),
        inspect.getsource(smod.StackStateManager.set_workbench_pins),
    ]
    parts += [T.PINNED_GROUP, T.PIN_TIP, T.PIN_ABSENT_TIP, T.PIN_UNSAVED,
              open(__file__, encoding="utf-8").read()]
    words = ["CLAUDE" + r"\.md", "GOT" + "CHAS", "docs/" + "planning",
             "docs/" + "architecture", r"\bsp" + r"ec\b", "mock" + "up",
             r"\bow" + r"ner\b", r"\bA" + r"3\b", r"\bfra" + r"me\b",
             r"\brev" + r"iew"]
    bad = [w_ for w_ in words for p in parts
           if re.search(w_, p, re.IGNORECASE)]
    assert not bad, bad
