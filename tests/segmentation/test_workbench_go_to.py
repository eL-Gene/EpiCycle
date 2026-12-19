"""◎ Go to on the selection card, and the plot's double-click on a dot.

The viewer's slice and view centre go to the selected cells' mean centroid
(voxel indices through the labels layer's ``data_to_world``), the zoom
stays.  The button is grey with no selection, outside Step 4 or without
centroid columns, and NOT greyed by a running job (it only moves the
view); outside Step 4 nothing moves the viewer.  A real napari
``ViewerModel`` with a ``Labels`` layer (scale and translate set) takes
the moves (no window needed).
"""
from __future__ import annotations

import numpy as np
import pytest
from qtpy.QtCore import QObject, Signal

from napari_epicycle.segmentation import _workbench_text as T

from ._workbench_ctrl import pump, table, wired


def _frame(n=20, cols=("centroid-0", "centroid-1", "centroid-2")):
    df = table(n=n)
    df[cols[0]] = np.arange(n, dtype=float)          # z = label - 1
    df[cols[1]] = 100.0 + np.arange(n)
    df[cols[2]] = 200.0
    return df


def _viewer():
    """A real viewer model: one labels layer, scale (2, 0.5, 0.5),
    translate (10, 0, 0); the voxel (z, y, x) is at world
    (10 + 2 z, y / 2, x / 2)."""
    from napari.components import ViewerModel

    v = ViewerModel()
    layer = v.add_labels(np.zeros((30, 130, 210), np.uint8),
                         scale=(2.0, 0.5, 0.5), translate=(10.0, 0.0, 0.0))
    return v, layer


def _attach(c, v, layer):
    c.viewer = v
    c._stack_labels_layer = layer
    c._step4_active = True


@pytest.fixture
def pair(tmp_path):
    c, wb = wired(tmp_path, _frame())
    c._wb_connect_cells(wb)
    v, layer = _viewer()
    _attach(c, v, layer)
    yield c, wb, v
    c._stop_cells_ranking(wait=True)
    wb.deleteLater()
    pump()


def _slice_z(v):
    return float(v.dims.point[0])


def test_go_to_one_cell(pair):
    c, wb, v = pair
    v.camera.zoom = 3.5
    c._wb_set_selection([5], "plot")
    assert wb.go_to_btn.isEnabled()
    wb.go_to_btn.click()
    # label 5: z 4, y 104, x 200 -> world z 18, y 52, x 100
    assert _slice_z(v) == pytest.approx(18.0)
    assert tuple(v.camera.center)[-2:] == pytest.approx((52.0, 100.0))
    assert v.camera.zoom == pytest.approx(3.5)


def test_go_to_a_pair_goes_to_their_mean(pair):
    c, _wb, v = pair
    c._wb_set_selection([1, 3], "plot")
    assert c._go_to_selected()
    # z mean 1 -> 12; y mean 101 -> 50.5
    assert _slice_z(v) == pytest.approx(12.0)
    assert tuple(v.camera.center)[-2:] == pytest.approx((50.5, 100.0))


def test_go_to_in_3d_centres_all_three_axes(pair):
    c, _wb, v = pair
    v.dims.ndisplay = 3
    c._wb_set_selection([5], "plot")
    assert c._go_to_selected()
    assert tuple(v.camera.center) == pytest.approx((18.0, 52.0, 100.0))


def test_go_to_follows_a_turned_view(pair):
    """The displayed axes are read from the viewer: an XZ view (y sliced)
    takes y as its slice and centres z and x."""
    c, _wb, v = pair
    v.dims.order = (1, 0, 2)
    c._wb_set_selection([5], "plot")
    assert c._go_to_selected()
    assert float(v.dims.point[1]) == pytest.approx(52.0)
    assert tuple(v.camera.center)[-2:] == pytest.approx((18.0, 100.0))


def test_the_other_centroid_names(tmp_path):
    df = _frame(cols=("centroid_z_vox", "centroid_y_vox", "centroid_x_vox"))
    c, wb = wired(tmp_path, df)
    v, layer = _viewer()
    _attach(c, v, layer)
    c._wb_set_selection([5], "plot")
    assert wb.go_to_btn.isEnabled()
    assert c._go_to_selected()
    assert tuple(v.camera.center)[-2:] == pytest.approx((52.0, 100.0))
    wb.deleteLater()


def test_grey_with_no_selection(pair):
    _c, wb, _v = pair
    assert not wb.go_to_btn.isEnabled()


def test_grey_without_centroids(tmp_path):
    c, wb = wired(tmp_path, table(n=20))
    c._step4_active = True
    c._wb_set_selection([5], "plot")
    assert wb.mark_good_btn.isEnabled()
    assert not wb.go_to_btn.isEnabled()
    assert not c._go_to_selected()
    wb.deleteLater()


def test_grey_outside_step4_but_not_under_a_job(pair):
    c, wb, _v = pair
    c._wb_set_selection([5], "plot")
    wb.set_workbench_lock("Measure")
    assert not wb.mark_good_btn.isEnabled()
    assert wb.go_to_btn.isEnabled()
    wb.set_workbench_lock(None)
    wb.set_step_inactive(True)
    assert not wb.go_to_btn.isEnabled()


def test_nothing_moves_the_viewer_outside_step4(pair):
    c, wb, v = pair
    c._wb_set_selection([5], "plot")
    before = (tuple(v.dims.point), tuple(v.camera.center))
    c._step4_active = False
    wb.set_step_inactive(True)
    assert not c._go_to_selected()
    c._on_dot_double_clicked(7)
    assert c._selected_label_ids == [5]
    assert (tuple(v.dims.point), tuple(v.camera.center)) == before


def test_the_button_sits_between_the_mix_bar_and_clear(pair):
    _c, wb, _v = pair
    lay = wb.qc_selection_label.parent().layout().itemAt(0).layout()
    order = [lay.itemAt(i).widget() for i in range(lay.count())]
    i_mix = order.index(wb.sel_mix_bar)
    assert order[i_mix + 1] is wb.go_to_btn
    assert order[i_mix + 2] is wb.clear_selection_btn
    assert wb.go_to_btn._epicycle_word.text() == T.GOTO_BTN
    assert wb.go_to_btn.toolTip() == T.GOTO_TIP.format(kind="objects")
    wb.set_kind_word("nuclei")
    assert wb.go_to_btn.toolTip() == T.GOTO_TIP.format(kind="nuclei")


class _PlotWithDoubleClick(QObject):
    dot_double_clicked = Signal(int)


def _connected_to(c, wb, plot):
    """Connect the Cells-tab signals ONCE, with ``plot`` standing in for
    the dock's plot."""
    real = wb.qc_plot_widget
    wb.qc_plot_widget = plot
    try:
        c._wb_connect_cells(wb)
    finally:
        wb.qc_plot_widget = real


def test_a_double_click_on_a_dot_selects_and_goes(tmp_path):
    c, wb = wired(tmp_path, _frame())
    v, layer = _viewer()
    _attach(c, v, layer)
    fake = _PlotWithDoubleClick()
    _connected_to(c, wb, fake)
    fake.dot_double_clicked.emit(7)
    assert c._selected_label_ids == [7]
    # label 7: z 6 -> 22, y 106 -> 53
    assert _slice_z(v) == pytest.approx(22.0)
    assert tuple(v.camera.center)[-2:] == pytest.approx((53.0, 100.0))
    c._stop_cells_ranking(wait=True)
    wb.deleteLater()


def test_a_plot_without_the_double_click_still_connects(tmp_path):
    """Connected by name: a plot that has no such signal is skipped."""
    c, wb = wired(tmp_path, _frame())
    _connected_to(c, wb, QObject())
    c._stop_cells_ranking(wait=True)
    wb.deleteLater()
