"""The Features tab's find box and the tick box in every group header.

Typing in the find box hides the feature rows whose name and description
both lack the text (case ignored) and every group header left with no row;
the count beside it counts the features that match (a folded group's
matches count too); nothing matching says so in one sentence in place of
the table, whose height is kept so the buttons under it stay put;
Esc clears it.  Filtering never ticks, rescales, reorders or folds
anything.  The box in a group header ticks or unticks the group (the rows
the find shows while one is on, and its state is theirs), shows partly
ticked, and never folds.
"""
from __future__ import annotations

import pytest
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import QApplication

from napari_epicycle.segmentation import _workbench_text as T
from napari_epicycle.segmentation.analysis_widget import (
    _get_feature_description,
)

from ._wb_features_tab import (
    close, dock, feature_rows, header_row, pump, shown_features, table,
)


@pytest.fixture
def wb():
    w = dock()
    yield w
    close(w)


def _find(wb, text):
    wb.find_edit.setText(text)
    pump(1)


def _visible_headers(wb):
    t = wb.feature_table
    return {c for c, (r, _n) in wb._category_header_rows.items()
            if not t.isRowHidden(r)}


def test_the_find_box_sits_between_the_description_and_the_table(wb):
    lay = wb._feature_panel.layout()
    order = []
    for i in range(lay.count()):
        item = lay.itemAt(i)
        w = item.widget()
        if w is None and item.layout() is not None:
            sub = item.layout()
            for j in range(sub.count()):
                if sub.itemAt(j).widget() is wb.find_edit:
                    w = wb.find_edit
        order.append(w)
    assert order.index(wb.find_edit) < order.index(wb.feature_table)
    assert wb.find_edit.placeholderText() == T.FIND_PLACEHOLDER
    assert wb.find_edit.isClearButtonEnabled()
    assert wb.find_count_label.isHidden()
    assert wb.find_none_label.isHidden()


def test_intens_leaves_the_brightness_rows(wb):
    _find(wb, "INTENS")
    shown = shown_features(wb)
    assert {"membrane_intensity_mean", "nuclei_intensity_mean"} <= shown
    for f in shown:
        assert ("intens" in f.casefold()
                or "intens" in _get_feature_description(f).casefold()), f
    hidden = set(feature_rows(wb)) - shown
    assert "area" in hidden and "neighbor_count" in hidden
    heads = _visible_headers(wb)
    for cat, rows in wb._category_rows.items():
        any_shown = any(not wb.feature_table.isRowHidden(r) for r in rows)
        assert (cat in heads) is any_shown, cat
    assert "Morphology" not in heads
    n = len(feature_rows(wb))
    assert wb.find_count_label.text() == T.FIND_COUNT.format(
        k=f"{len(shown)}", n=f"{n}")
    assert not wb.find_count_label.isHidden()


def test_a_description_match_counts(wb):
    word = "bounding box"     # in extent's description, not in its name
    assert word in _get_feature_description("extent").casefold()
    _find(wb, word)
    assert "extent" in shown_features(wb)


def test_no_match_gives_the_table_way_to_the_sentence(wb):
    wb.resize(578, 900)
    wb.show()
    pump(3)
    foot = wb.select_all_btn
    y0 = foot.mapTo(wb._feature_panel, foot.rect().topLeft()).y()
    _find(wb, "zzz")
    pump(3)
    t = wb.feature_table
    assert t.isHidden()                           # the sentence instead
    assert not wb._find_none_spacer.isHidden()
    assert not wb.find_none_label.isHidden()
    assert wb.find_none_label.text() == T.FIND_NONE.format(text="zzz")
    assert wb.find_count_label.isHidden()         # said once, not twice
    y1 = foot.mapTo(wb._feature_panel, foot.rect().topLeft()).y()
    assert abs(y1 - y0) <= 2, (y0, y1)            # the buttons stay put
    _find(wb, "")
    pump(3)
    assert not t.isHidden() and wb._find_none_spacer.isHidden()
    assert wb.find_none_label.isHidden()
    assert shown_features(wb) == set(feature_rows(wb))
    wb.hide()


def test_an_empty_table_shows_no_count():
    import pandas as pd

    w = dock(pd.DataFrame({"label": [1, 2, 3]}))
    try:
        _find(w, "area")
        assert w.feature_table.rowCount() == 0
        assert w.find_count_label.isHidden()
        assert w.find_none_label.isHidden()
    finally:
        close(w)


def test_the_count_counts_matches_in_folded_groups_too(wb):
    _find(wb, "intens")
    n = len(feature_rows(wb))
    both = len(shown_features(wb))
    assert both >= 2
    wb.fold_all()
    pump(1)
    assert shown_features(wb) == set()
    assert wb.find_count_label.text() == T.FIND_COUNT.format(
        k=f"{both}", n=f"{n}")
    assert T.FIND_COUNT.endswith(" match")
    wb.open_all()
    pump(1)
    assert wb.find_count_label.text() == T.FIND_COUNT.format(
        k=f"{both}", n=f"{n}")


def test_clearing_restores_every_row(wb):
    before = shown_features(wb)
    _find(wb, "area")
    assert shown_features(wb) != before
    _find(wb, "")
    assert shown_features(wb) == before == set(feature_rows(wb))
    assert _visible_headers(wb) == set(wb._category_header_rows)
    assert wb.find_count_label.isHidden()


def test_a_filter_changes_no_tick_rescale_order_or_fold(wb):
    cat = "Morphology"
    wb.on_category_header_clicked(cat, ctrl=False)
    ticks = wb.get_selected_features()
    order = list(feature_rows(wb))
    xf = dict(wb._transforms)
    _find(wb, "a")
    _find(wb, "intens")
    _find(wb, "")
    assert wb.get_selected_features() == ticks
    assert list(feature_rows(wb)) == order
    assert wb._transforms == xf
    assert wb._collapsed == {cat}
    assert all(wb.feature_table.isRowHidden(r)
               for r in wb._category_rows[cat])


def test_a_rebuild_keeps_the_filter(wb):
    _find(wb, "intens")
    shown = shown_features(wb)
    wb.set_feature_data(table(seed=3))
    pump(1)
    assert shown_features(wb) == shown
    wb._refresh_category_headers()
    assert shown_features(wb) == shown


def _send_key(widget, kind, key):
    ev = QKeyEvent(kind, key, Qt.NoModifier)
    ev.ignore()
    QApplication.sendEvent(widget, ev)
    return ev


def test_esc_clears_the_box_and_the_dock_does_not_take_it(wb):
    _find(wb, "intens")
    ev = _send_key(wb.find_edit, QEvent.ShortcutOverride, Qt.Key_Escape)
    assert ev.isAccepted()            # the dock's Esc shortcut does not fire
    _send_key(wb.find_edit, QEvent.KeyPress, Qt.Key_Escape)
    assert wb.find_edit.text() == ""
    assert shown_features(wb) == set(feature_rows(wb))
    # an empty box leaves Esc to the dock (it clears the cell selection)
    ev = _send_key(wb.find_edit, QEvent.ShortcutOverride, Qt.Key_Escape)
    assert not ev.isAccepted()


# -- the tick box in each group header --------------------------------------

def _box(wb, cat):
    return wb.feature_table.cellWidget(header_row(wb, cat), wb.COL_CHECK)


def _click(box):
    from qtpy.QtTest import QTest

    QTest.mouseClick(box, Qt.LeftButton, Qt.NoModifier,
                     box.indicator_rect().center())
    pump(1)


def _group_feats(wb, cat):
    return [wb.feature_table.item(r, wb.COL_CHECK).data(Qt.UserRole)
            for r in wb._category_rows[cat]]


def test_every_header_has_a_box_and_stays_a_plain_header(wb):
    for cat in wb._category_header_rows:
        box = _box(wb, cat)
        assert box is not None, cat
        assert box.toolTip() == T.GROUP_BOX_TIP
        item = wb.feature_table.item(header_row(wb, cat), wb.COL_CHECK)
        assert not (item.flags() & Qt.ItemIsUserCheckable)
        assert str(item.data(Qt.UserRole)).startswith("__category__")


def test_the_box_ticks_and_unticks_the_group_without_folding(wb):
    cat = "Morphology"
    feats = _group_feats(wb, cat)
    wb._deselect_all()
    assert _box(wb, cat).check_state() == Qt.Unchecked
    _click(_box(wb, cat))
    assert set(feats) <= set(wb.get_selected_features())
    assert _box(wb, cat).check_state() == Qt.Checked
    assert cat not in wb._collapsed
    assert not any(wb.feature_table.isRowHidden(r)
                   for r in wb._category_rows[cat])
    _click(_box(wb, cat))
    assert not set(feats) & set(wb.get_selected_features())
    assert _box(wb, cat).check_state() == Qt.Unchecked


def test_the_box_shows_partly_when_one_row_differs(wb):
    cat = "Morphology"
    wb._deselect_all()
    _click(_box(wb, cat))
    r = wb._category_rows[cat][0]
    wb.feature_table.item(r, wb.COL_CHECK).setCheckState(Qt.Unchecked)
    pump(1)
    assert _box(wb, cat).check_state() == Qt.PartiallyChecked
    head = wb.feature_table.item(header_row(wb, cat), wb.COL_CHECK).text()
    n = len(wb._category_rows[cat])
    assert f"{n - 1} of {n} used" in head


def test_the_box_ticks_only_the_shown_rows_while_a_find_is_on(wb):
    cat = "Morphology"
    wb._deselect_all()
    _find(wb, "diameter")
    shown = shown_features(wb) & set(_group_feats(wb, cat))
    assert shown == {"equivalent_diameter"}
    _click(_box(wb, cat))
    assert set(wb.get_selected_features()) == shown


def test_the_box_shows_the_state_of_the_rows_the_find_shows(wb):
    cat = "Morphology"
    wb._deselect_all()
    r = feature_rows(wb)["equivalent_diameter"]
    wb.feature_table.item(r, wb.COL_CHECK).setCheckState(Qt.Checked)
    pump(1)
    assert _box(wb, cat).check_state() == Qt.PartiallyChecked
    _find(wb, "diameter")
    # the one row shown is ticked: the box says so, a click unticks it
    assert _box(wb, cat).check_state() == Qt.Checked
    _click(_box(wb, cat))
    assert "equivalent_diameter" not in wb.get_selected_features()
    assert _box(wb, cat).check_state() == Qt.Unchecked
    _find(wb, "")
    assert _box(wb, cat).check_state() == Qt.Unchecked


def test_a_click_beside_the_box_still_folds(wb):
    cat = "Morphology"
    wb._on_cell_clicked(header_row(wb, cat), wb.COL_NAME)
    assert cat in wb._collapsed
    ticks = wb.get_selected_features()
    _click(_box(wb, cat))
    assert cat in wb._collapsed        # the box never folds
    assert wb.get_selected_features() != ticks


def test_the_new_sentence_labels_are_guarded_like_the_others():
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    for name in ("find_count_label", "find_none_label",
                 "selection_key_label", "_detail_raw_label"):
        assert name in AnalysisControlsWidget.STATUS_LABELS, name
