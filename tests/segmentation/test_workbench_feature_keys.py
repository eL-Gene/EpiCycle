"""Keys on the feature table: Up / Down step through the feature rows
(group headers and hidden rows skipped) and show each one's detail; Space
ticks the current row (the box's own column keeps Qt's toggle, so it never
toggles twice); Enter presses "Colour plot by this" when it is enabled and
not already pressed.  The plot's recolour waits 150 ms after the last
step, so a held key does not queue recolours."""
from __future__ import annotations

import pytest
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import QApplication

from napari_epicycle.segmentation import _workbench_text as T

from ._wb_features_tab import close, dock, feature_rows, header_row, pump


@pytest.fixture
def wb():
    w = dock()
    yield w
    close(w)


def _key(wb, key):
    ev = QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier)
    QApplication.sendEvent(wb.feature_table, ev)
    pump(1)


def _time_out(wb):
    """The colour wait's end, driven (not waited for)."""
    timer = wb._colour_timer
    was = timer.isActive()
    timer.stop()
    if was:
        wb._emit_pending_colour()
    return was


def _current_feature(wb):
    t = wb.feature_table
    it = t.item(t.currentRow(), wb.COL_CHECK)
    return it.data(Qt.UserRole) if it is not None else None


def _rows_in_order(wb):
    return sorted(feature_rows(wb).items(), key=lambda kv: kv[1])


def test_the_table_tooltip_says_the_keys(wb):
    assert wb.feature_table.toolTip() == T.KEYS_TIP


def test_down_and_up_step_through_the_features_and_show_each(wb):
    order = _rows_in_order(wb)
    t = wb.feature_table
    t.setCurrentCell(order[0][1], wb.COL_NAME)
    _key(wb, Qt.Key_Down)
    assert _current_feature(wb) == order[1][0]
    assert wb._detail_title.text() == order[1][0]
    assert not wb._detail_panel.isHidden()
    _key(wb, Qt.Key_Up)
    assert _current_feature(wb) == order[0][0]
    assert wb._detail_title.text() == order[0][0]


def test_a_step_skips_the_next_group_header(wb):
    cats = list(wb._category_header_rows)
    first, second = cats[0], cats[1]
    last_row = wb._category_rows[first][-1]
    wb.feature_table.setCurrentCell(last_row, wb.COL_NAME)
    _key(wb, Qt.Key_Down)
    assert wb.feature_table.currentRow() == wb._category_rows[second][0]
    assert wb.feature_table.currentRow() != header_row(wb, second)


def test_a_step_skips_the_rows_of_a_folded_group(wb):
    cats = list(wb._category_header_rows)
    wb.on_category_header_clicked(cats[1], ctrl=False)
    wb.feature_table.setCurrentCell(wb._category_rows[cats[0]][-1],
                                    wb.COL_NAME)
    _key(wb, Qt.Key_Down)
    assert wb.feature_table.currentRow() == wb._category_rows[cats[2]][0]


def test_space_ticks_the_current_feature(wb):
    feat, row = _rows_in_order(wb)[0]
    wb.feature_table.setCurrentCell(row, wb.COL_NAME)
    before = feat in wb.get_selected_features()
    _key(wb, Qt.Key_Space)
    assert (feat in wb.get_selected_features()) is (not before)
    _key(wb, Qt.Key_Space)
    assert (feat in wb.get_selected_features()) is before


def test_space_on_the_box_column_toggles_once(wb):
    feat, row = _rows_in_order(wb)[0]
    wb.feature_table.setCurrentCell(row, wb.COL_CHECK)
    before = feat in wb.get_selected_features()
    _key(wb, Qt.Key_Space)
    assert (feat in wb.get_selected_features()) is (not before)


def test_enter_presses_colour_plot_by_this_after_the_wait(wb):
    got = []
    wb.color_by_feature.connect(got.append)
    feat, row = _rows_in_order(wb)[0]
    wb.feature_table.setCurrentCell(row, wb.COL_NAME)
    wb._show_feature_detail(feat)
    _key(wb, Qt.Key_Return)
    assert wb._sync_colors_cb.isChecked()
    assert got == [feat]                 # the press itself recolours once
    _key(wb, Qt.Key_Return)              # already pressed: not taken back
    assert wb._sync_colors_cb.isChecked()
    assert got == [feat]


def test_enter_with_the_colour_button_grey_does_nothing(wb):
    feat, row = _rows_in_order(wb)[0]
    wb.feature_table.setCurrentCell(row, wb.COL_NAME)
    wb._show_feature_detail(feat)
    wb._sync_colors_cb.setEnabled(False)
    _key(wb, Qt.Key_Return)
    assert not wb._sync_colors_cb.isChecked()


def test_a_held_key_recolours_once_after_150_ms(wb):
    got = []
    order = _rows_in_order(wb)
    wb.feature_table.setCurrentCell(order[0][1], wb.COL_NAME)
    wb._show_feature_detail(order[0][0])
    wb._sync_colors_cb.setChecked(True)
    wb.color_by_feature.connect(got.append)
    for _ in range(4):
        _key(wb, Qt.Key_Down)
        assert wb._colour_timer.isActive()   # each step starts it again
    assert wb._colour_timer.interval() == 150
    assert wb._colour_timer.isSingleShot()
    assert got == []                     # nothing while the key is held
    assert _time_out(wb)
    assert got == [order[4][0]]


def test_closing_the_detail_or_hiding_the_dock_drops_the_wait(wb):
    got = []
    order = _rows_in_order(wb)
    wb.feature_table.setCurrentCell(order[0][1], wb.COL_NAME)
    wb._show_feature_detail(order[0][0])
    wb._sync_colors_cb.setChecked(True)
    wb.color_by_feature.connect(got.append)
    _key(wb, Qt.Key_Down)
    wb._close_detail_panel()
    assert not wb._colour_timer.isActive()
    assert wb._pending_colour_feat is None
    wb._show_feature_detail(order[0][0])
    _key(wb, Qt.Key_Down)
    wb.hide()
    assert not wb._colour_timer.isActive()
    assert not _time_out(wb) and got == []


def test_unpressing_the_colour_button_drops_a_waiting_recolour(wb):
    got = []
    order = _rows_in_order(wb)
    wb.feature_table.setCurrentCell(order[0][1], wb.COL_NAME)
    wb._show_feature_detail(order[0][0])
    wb._sync_colors_cb.setChecked(True)
    wb.color_by_feature.connect(got.append)
    _key(wb, Qt.Key_Down)
    wb._sync_colors_cb.setChecked(False)
    assert not _time_out(wb)
    assert got == [""]


def test_space_on_a_row_the_find_hides_does_nothing(wb):
    feat, row = "area", None
    t = wb.feature_table
    for f, r in _rows_in_order(wb):
        if f == feat:
            row = r
    t.setCurrentCell(row, wb.COL_NAME)
    ticked = feat in wb.get_selected_features()
    wb.find_edit.setText("intens")
    pump(1)
    assert t.isRowHidden(row)
    _key(wb, Qt.Key_Space)
    assert (feat in wb.get_selected_features()) == ticked
