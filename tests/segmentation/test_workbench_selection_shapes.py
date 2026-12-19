"""The selected cells in every Shape cell and in the detail histogram.

A white 1 px tick at the selected cells' median and a 2 px bar along their
middle half, placed on the sparkline's own bars; the same cells' histogram
as a white outline on the detail histogram, drawn without touching the
gate.  The values come from the whole rescaled column, then the selected
rows.  Border cells are not in the shapes; the key line above the table
says how many of the selected are in the shapes.  The selection reaches the
dock through the controller's one selection door.
"""
from __future__ import annotations

import numpy as np
import pytest
from qtpy.QtGui import QColor

from napari_epicycle.segmentation import _workbench_text as T
from napari_epicycle.segmentation.analysis_widget import (
    _SPARK_H, render_sparkline, sparkline_x,
)

from ._wb_features_tab import app, close, dock, feature_rows, pump, table
from ._workbench_ctrl import select, wired

WHITE = QColor("#ffffff").rgb()


@pytest.fixture(autouse=True)
def _qt_app():
    app()             # a QPixmap needs the application first


def _white_columns(pixmap, rows):
    img = pixmap.toImage()
    return sorted({x for x in range(img.width()) for y in rows
                   if img.pixel(x, y) == WHITE})


def test_the_tick_sits_at_the_median_on_the_drawn_bars():
    counts = np.full(16, 5)
    edges = np.linspace(0.0, 1.0, 17)
    pm = render_sparkline(counts, 5, selection=(0.5, 0.25, 0.75, 9),
                          edges=edges)
    # 16 bins x 2 px = the first 32 of the 46 px
    assert sparkline_x(0.5, edges, 32) == 16
    assert _white_columns(pm, [0]) == [16]
    bar = _white_columns(pm, [_SPARK_H - 1])
    assert bar[0] == sparkline_x(0.25, edges, 32) == 8
    assert bar[-1] == sparkline_x(0.75, edges, 32) == 24


def test_one_selected_cell_draws_the_tick_only():
    edges = np.linspace(0.0, 1.0, 17)
    pm = render_sparkline(np.full(16, 5), 5, selection=(0.5, 0.5, 0.5, 1),
                          edges=edges)
    assert _white_columns(pm, [0]) == [16]
    assert _white_columns(pm, [_SPARK_H - 1]) == []


def test_no_selection_draws_no_white():
    pm = render_sparkline(np.full(16, 5), 5)
    assert _white_columns(pm, range(_SPARK_H)) == []


# -- on the dock ------------------------------------------------------------

def _known(n=100, border=None):
    df = table(n=n, border=border)
    df["extent"] = np.linspace(0.0, 1.0, n)      # bounded: auto = none
    return df


@pytest.fixture
def wb():
    w = dock(_known())
    yield w
    close(w)


def _shape(wb, feat):
    row = feature_rows(wb)[feat]
    return wb.feature_table.cellWidget(row, wb.COL_SPARK).pixmap()


def test_a_selection_marks_every_shape_and_the_key_line(wb):
    ids = list(range(41, 61))            # extent 0.40 .. 0.60
    wb.set_selected_labels(ids)
    pump(1)
    med = float(np.median(np.linspace(0, 1, 100)[40:60]))
    edges = wb._spark_hist["extent"]["edges"]
    assert _white_columns(_shape(wb, "extent"), [0]) == [
        sparkline_x(med, edges, 32)]
    for feat in feature_rows(wb):
        assert _white_columns(_shape(wb, feat), [0]), feat
    assert not wb.selection_key_label.isHidden()
    assert wb.selection_key_label.text() == T.SELECTION_KEY.format(
        m="20", k="20", kind="objects")


def test_an_empty_selection_removes_the_marks_and_the_line(wb):
    wb.set_selected_labels([3, 4, 5])
    wb.set_selected_labels([])
    pump(1)
    assert wb.selection_key_label.isHidden()
    for feat in feature_rows(wb):
        assert _white_columns(_shape(wb, feat), range(_SPARK_H)) == [], feat


def test_the_values_come_from_the_whole_rescaled_column(wb):
    from napari_epicycle.segmentation.feature_stats import apply_transform

    feat = "area"                         # lognormal: auto = log
    ids = [7, 8, 9, 10]
    wb.set_selected_labels(ids)
    whole = apply_transform(wb._raw_data[feat], "auto", feature_name=feat)
    want = float(np.median(whole[np.isin(wb._source_df["label"], ids)]))
    assert wb._sel_stats[feat][0] == pytest.approx(want)
    # a rank rescale of the subset alone would put every median at 0.5
    wb._on_transform_changed(feat, feature_rows(wb)[feat], "rank")
    whole = apply_transform(wb._raw_data[feat], "rank")
    want = float(np.median(whole[np.isin(wb._source_df["label"], ids)]))
    assert wb._sel_stats[feat][0] == pytest.approx(want)
    assert want != pytest.approx(0.5)


def test_border_cells_are_not_counted():
    border = np.zeros(100, bool)
    border[:10] = True                    # labels 1..10
    w = dock(_known(border=border))
    try:
        w.set_selected_labels(range(1, 21))
        assert w.selection_key_label.text() == T.SELECTION_KEY.format(
            m="20", k="10", kind="objects")
        w.set_selected_labels(range(1, 6))   # every one a border cell
        assert w.selection_key_label.text() == T.SELECTION_KEY.format(
            m="5", k="0", kind="objects")
        assert not w.selection_key_label.isHidden()
        for feat in feature_rows(w):
            assert _white_columns(_shape(w, feat), range(_SPARK_H)) == []
    finally:
        close(w)


def test_one_selected_label_says_the_singular(wb):
    wb.set_kind_word("nuclei")
    wb.set_selected_labels([50])
    assert wb.selection_key_label.text() == \
        "White: where the one selected nucleus sits."
    wb.set_selected_labels([50, 51])
    assert wb.selection_key_label.text() == T.SELECTION_KEY.format(
        m="2", k="2", kind="nuclei")
    assert "nuclei are in the shapes; border nuclei are left out" in \
        wb.selection_key_label.text()


def test_one_selected_border_label_says_it_is_left_out():
    border = np.zeros(100, bool)
    border[:10] = True
    w = dock(_known(border=border))
    try:
        w.set_kind_word("cells")
        w.set_selected_labels([3])
        assert w.selection_key_label.text() == \
            "The one selected cell is a border cell, left out of the shapes."
    finally:
        close(w)


def test_the_marks_and_the_shapes_hold_the_same_rows():
    df = _known()
    df["label_status"] = "active"
    df.loc[40:44, "label_status"] = "deleted"      # labels 41..45
    w = dock(df)
    try:
        w.set_selected_labels(range(41, 61))
        # the shapes keep every border-free row, so the marks do too
        assert w._sel_k == 20
        assert w.selection_key_label.text() == T.SELECTION_KEY.format(
            m="20", k="20", kind="objects")
    finally:
        close(w)


def test_the_marks_after_a_restore_sit_on_the_restored_bars(wb):
    from napari_epicycle.segmentation.feature_stats import compute_histogram

    feat = "area"                          # lognormal: auto = log
    wb.restore_transforms({feat: "raw"})
    ids = list(range(41, 61))
    wb.set_selected_labels(ids)
    pump(1)
    edges = wb._spark_hist[feat]["edges"]
    raw = wb._raw_data[feat]
    assert np.allclose(edges, compute_histogram(raw)["edges"])  # raw bars
    med = float(np.median(raw[np.isin(wb._source_df["label"], ids)]))
    assert wb._sel_stats[feat][0] == pytest.approx(med)
    assert _white_columns(_shape(wb, feat), [0]) == [
        sparkline_x(med, edges, 32)]


def test_a_new_table_redraws_or_closes_the_open_detail():
    w = dock(_known())
    try:
        w._show_feature_detail("extent")
        df = _known(n=60)
        w.set_feature_data(df)
        assert not w._detail_panel.isHidden()
        assert len(w._current_detail_values) == len(w._source_df) == 60
        w._gate_btn.setChecked(True)
        w._on_gate_changed()                 # no length error
        df2 = _known(n=60).drop(columns=["extent"])
        w.set_feature_data(df2)
        assert w._detail_panel.isHidden()
    finally:
        close(w)


def test_the_detail_histogram_gets_one_outline_and_keeps_the_gate(wb):
    gated = []
    wb.labels_gated.connect(gated.append)
    wb._show_feature_detail("extent")
    wb._gate_btn.setChecked(True)
    gated.clear()
    region = wb._gate_region.getRegion()
    n_items = len(wb._detail_plot.getPlotItem().items)
    wb.set_selected_labels(range(41, 61))
    items = wb._detail_plot.getPlotItem().items
    assert len(items) == n_items + 1
    assert wb._sel_overlay in items
    x, y = wb._sel_overlay.getData()
    assert y.sum() == 20
    assert wb._gate_btn.isChecked() and gated == []
    assert wb._gate_region.getRegion() == region
    wb.set_selected_labels([])
    assert len(wb._detail_plot.getPlotItem().items) == n_items
    assert wb._sel_overlay is None


def test_a_new_table_keeps_the_selection():
    w = dock(_known())
    try:
        w.set_selected_labels(range(41, 61))
        w.set_feature_data(_known())
        pump(1)
        assert not w.selection_key_label.isHidden()
        assert _white_columns(_shape(w, "extent"), [0])
    finally:
        close(w)


def test_the_controller_door_feeds_the_dock(tmp_path):
    c, w = wired(tmp_path)
    try:
        select(c, [3, 4, 5])
        assert w._sel_ids == frozenset({3, 4, 5})
        assert not w.selection_key_label.isHidden()
        select(c, [])
        assert w._sel_ids == frozenset()
        assert w.selection_key_label.isHidden()
    finally:
        w.deleteLater()
        pump()
