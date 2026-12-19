"""Step 4's additions to the Workbench plot.

* the dot under the mouse is described after a rest (one nearest-dot look
  per rest, within 8 screen pixels, finite dots only);
* the lasso adds with Ctrl, removes with Alt (or Ctrl+Shift), replaces with
  no key; a click farther than 8 px from every dot picks nothing;
* a double-click on a dot says its label (``dot_double_clicked``);
* "Rescaled" draws each Scatter axis in its feature's rescale, with the
  ticks of log / square-root axes in the feature's own units; drawing and
  hit-testing read the same values;
* the plot writes itself to a PNG or SVG at twice its size with a footer.

Every one of them is Step 4's only: the plot Step 3 builds from the same
widget gains no control and no behaviour (the last tests).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.fusion_reconstruction import _qc_plot_snap as S


def _pump(n=4):
    from qtpy.QtWidgets import QApplication

    for _ in range(n):
        QApplication.processEvents()


def grid_df(side=20):
    """``side`` × ``side`` dots on the integer grid (area = x, solidity =
    y), label = 1 + x + side * y; a mark and a group on every row."""
    xs, ys = np.meshgrid(np.arange(side), np.arange(side))
    x, y = xs.ravel().astype(float), ys.ravel().astype(float)
    n = len(x)
    return pd.DataFrame({
        "label": np.arange(1, n + 1),
        "area": x,
        "solidity": y,
        "qc_score": np.round(np.linspace(0, 1, n), 4),
        "qc_tier": ["good" if i % 3 == 0 else "" for i in range(n)],
        "cluster_id": np.array([i % 4 for i in range(n)], dtype=np.int64),
    })


def _make(texts):
    S.app()
    from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
        QCPlotWidget,
    )

    pw = QCPlotWidget(layout="workbench", texts=texts)
    pw.resize(562, 600)
    pw.show()
    _pump()
    return pw


@pytest.fixture
def pw():
    from napari_epicycle.segmentation.analysis_widget import (
        WORKBENCH_PLOT_TEXTS,
    )

    w = _make(WORKBENCH_PLOT_TEXTS)
    _scatter(w, grid_df())
    _mouse_over(w, True)
    yield w
    w.hide()
    w.deleteLater()
    _pump()


@pytest.fixture
def step3():
    from napari_epicycle.fusion_reconstruction._qc_plot_text import (
        STEP3_PLOT_TEXTS,
    )
    from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
        STEP3_SCHEME, QCPlotWidget,
    )
    from napari_epicycle.ui_shell.theme import STEP3_PLOT_PALETTE

    S.app()
    w = QCPlotWidget(layout="workbench", texts=STEP3_PLOT_TEXTS,
                     palette=STEP3_PLOT_PALETTE, tier_scheme=STEP3_SCHEME)
    w.resize(562, 600)
    w.show()
    _pump()
    _scatter(w, grid_df())
    yield w
    w.hide()
    w.deleteLater()
    _pump()


def _scatter(w, df, x="area", y="solidity"):
    w.set_features(df)
    w.plot_type_combo.setCurrentText("Scatter")
    w._feature_x_combo.setCurrentText(x)
    w._feature_y_combo.setCurrentText(y)
    w._redraw()
    _pump()


def _mouse_over(w, on):
    """What an Enter / a Leave of the real mouse leaves on the view (an
    offscreen test has no mouse)."""
    from qtpy.QtCore import Qt

    w._plot_widget.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, on)


def _mouse(w, etype, x, y, mods=None):
    """One real mouse event at data (x, y), sent to the plot's viewport
    the way Qt delivers it: the plot's event filter first, then the view
    and pyqtgraph's scene."""
    from qtpy.QtCore import QEvent, QPointF, Qt
    from qtpy.QtGui import QMouseEvent
    from qtpy.QtWidgets import QApplication

    view = w._plot_widget
    vp = view.viewport()
    local = QPointF(view.mapFromScene(_scene(w, x, y)))
    buttons = (Qt.MouseButton.NoButton
               if etype == QEvent.Type.MouseButtonRelease
               else Qt.MouseButton.LeftButton)
    ev = QMouseEvent(etype, local, vp.mapToGlobal(local),
                     Qt.MouseButton.LeftButton, buttons,
                     mods or Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(vp, ev)


def _double_click(w, x, y):
    from qtpy.QtCore import QEvent

    T_ = QEvent.Type
    for etype in (T_.MouseButtonPress, T_.MouseButtonRelease,
                  T_.MouseButtonDblClick, T_.MouseButtonRelease):
        _mouse(w, etype, x, y)
    _pump()


def _scene(w, x, y):
    """The scene point of data (x, y)."""
    from qtpy.QtCore import QPointF

    return w._plot_widget.plotItem.vb.mapViewToScene(QPointF(x, y))


def _px_per_unit(w):
    pw_, ph_ = w._plot_widget.plotItem.vb.viewPixelSize()
    return 1.0 / pw_, 1.0 / ph_


class _Click:
    """What pyqtgraph hands ``sigMouseClicked``."""

    def __init__(self, pos, double=False):
        self._pos, self._double = pos, double

    def scenePos(self):  # noqa: N802
        return self._pos

    def double(self):
        return self._double

    def button(self):
        from qtpy.QtCore import Qt

        return Qt.LeftButton


def _lasso(w, rect, mods=None):
    """Drag a lasso around ``rect`` (x0, y0, x1, y1 in data units) through
    the viewport's event filter, the keys held at the press only."""
    from qtpy.QtCore import QEvent, QPointF, Qt
    from qtpy.QtGui import QMouseEvent

    x0, y0, x1, y1 = rect
    view = w._plot_widget
    vp = view.viewport()
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    def at(x, y):
        return QPointF(view.mapFromScene(_scene(w, x, y)))

    none = Qt.KeyboardModifier.NoModifier
    seq = [(QEvent.Type.MouseButtonPress, pts[0], mods or none)]
    seq += [(QEvent.Type.MouseMove, p, none) for p in pts[1:]]
    seq += [(QEvent.Type.MouseButtonRelease, pts[0], none)]
    for etype, (x, y), m in seq:
        local = at(x, y)
        buttons = (Qt.MouseButton.NoButton
                   if etype == QEvent.Type.MouseButtonRelease
                   else Qt.MouseButton.LeftButton)
        ev = QMouseEvent(etype, local, vp.mapToGlobal(local),
                         Qt.MouseButton.LeftButton, buttons, m)
        assert w.eventFilter(vp, ev) is True
    _pump()


def _selected(w):
    return set(w.selected_label_ids())


# ---------------------------------------------------------------------------
# The lasso adds and removes; a far click picks nothing
# ---------------------------------------------------------------------------

def test_lasso_replaces_adds_and_removes(pw):
    from qtpy.QtCore import Qt

    got = []
    pw.labels_selected.connect(lambda ids: got.append(list(ids)))
    pw._select_btn.setChecked(True)

    _lasso(pw, (-0.5, -0.5, 9.5, 9.5))                       # plain
    assert len(_selected(pw)) == 100
    assert pw.last_lasso_delta is None
    assert len(got[-1]) == 100

    _lasso(pw, (4.5, -0.5, 14.5, 9.5), Qt.KeyboardModifier.ControlModifier)
    assert len(_selected(pw)) == 150
    kind, k, after = pw.last_lasso_delta
    assert (kind, k) == ("added", 50)
    assert after == tuple(sorted(_selected(pw))) == tuple(got[-1])

    _lasso(pw, (-0.5, -0.5, 2.5, 19.5), Qt.KeyboardModifier.AltModifier)
    assert len(_selected(pw)) == 120
    assert pw.last_lasso_delta[:2] == ("removed", 30)

    ctrl_shift = (Qt.KeyboardModifier.ControlModifier
                  | Qt.KeyboardModifier.ShiftModifier)
    _lasso(pw, (2.5, -0.5, 3.5, 19.5), ctrl_shift)          # remove, too
    assert len(_selected(pw)) == 110
    assert pw.last_lasso_delta[:2] == ("removed", 10)

    _lasso(pw, (-0.5, -0.5, 1.5, 1.5))                        # plain again
    assert len(_selected(pw)) == 4
    assert pw.last_lasso_delta is None


def test_ctrl_lasso_adds_to_a_legend_pick(pw):
    from qtpy.QtCore import Qt

    pw._toggle_category_selection("qc_tier", "good")
    before = _selected(pw)
    assert len(before) == 134
    pw._select_btn.setChecked(True)
    _lasso(pw, (-0.5, -0.5, 0.5, 19.5), Qt.KeyboardModifier.ControlModifier)
    lassoed = {1 + 20 * yy for yy in range(20)}
    assert _selected(pw) == before | lassoed
    assert pw.last_lasso_delta[:2] == ("added", len(lassoed - before))


def test_a_far_click_picks_nothing_and_keeps_the_selection(pw):
    sx, sy = _px_per_unit(pw)
    assert 0.5 * min(sx, sy) * 2 ** 0.5 > 8      # the gap is > 8 px
    pw.highlight_labels(list(range(1, 30)))
    got = []
    pw.labels_selected.connect(lambda ids: got.append(list(ids)))
    pw._on_mouse_clicked(_Click(_scene(pw, 4.5, 4.5)))
    _pump()
    assert got == []
    assert len(_selected(pw)) == 29


def test_a_near_click_picks_the_dot(pw):
    got = []
    pw.labels_selected.connect(lambda ids: got.append(list(ids)))
    pw._on_mouse_clicked(_Click(_scene(pw, 3.05, 7.05)))
    _pump()
    assert got[-1] == [1 + 3 + 20 * 7]


def test_a_click_ignores_a_nan_dot(pw):
    df = grid_df()
    df.loc[0, "area"] = np.nan                     # label 1 has no x
    _scatter(pw, df)
    got = []
    pw.labels_selected.connect(lambda ids: got.append(list(ids)))
    pw._on_mouse_clicked(_Click(_scene(pw, 0.5, 0.5)))
    _pump()
    assert got == []                                # not the NaN row
    pw._on_mouse_clicked(_Click(_scene(pw, 1.0, 0.02)))
    _pump()
    assert got[-1] == [2]


# ---------------------------------------------------------------------------
# A double-click names the dot
# ---------------------------------------------------------------------------

def test_a_double_click_on_a_dot_emits_its_label(pw):
    """Real press / release / double-click / release events through the
    viewport, with the Lasso on (its event filter takes the first press
    and release) and off."""
    got = []
    pw.dot_double_clicked.connect(got.append)
    pw._select_btn.setChecked(True)
    assert pw._select_btn.isChecked()
    _double_click(pw, 5.02, 6.0)
    assert got == [1 + 5 + 20 * 6]
    assert _selected(pw) == set()               # the lasso picked nothing
    _double_click(pw, 5.5, 6.5)
    assert got == [1 + 5 + 20 * 6]              # far: nothing
    pw._select_btn.setChecked(False)
    _double_click(pw, 2.0, 3.0)
    assert got == [1 + 5 + 20 * 6, 1 + 2 + 20 * 3]


# ---------------------------------------------------------------------------
# The dot under the mouse
# ---------------------------------------------------------------------------

def test_the_hover_waits_then_describes_the_dot(pw):
    pw.set_colour_by("qc_score")
    _pump()
    pw._wb_on_mouse_moved(_scene(pw, 2.0, 3.03))
    assert pw._wb_hover_timer.isActive()
    assert pw._wb_hover_timer.interval() == 300
    assert pw._wb_hover_text is None
    pw._wb_hover_fire()
    lid = 1 + 2 + 20 * 3
    row = grid_df().set_index("label").loc[lid]
    mark = "good" if (lid - 1) % 3 == 0 else "unmarked"
    group = "G{}".format((lid - 1) % 4 + 1)
    assert pw._wb_hover_text == (
        f"label {lid} · {mark} · {group}\n"
        f"area 2.00 · solidity 3.00\n"
        f"qc_score {row['qc_score']:.2f}")


def test_the_hover_far_from_every_dot_shows_nothing(pw):
    pw._wb_on_mouse_moved(_scene(pw, 2.5, 3.5))
    pw._wb_hover_fire()
    assert pw._wb_hover_text is None


def test_the_hover_drops_the_lines_with_nothing_to_say(pw):
    _scatter(pw, grid_df().drop(columns=["cluster_id"]))
    pw.set_colour_by("QC tier")
    pw._wb_on_mouse_moved(_scene(pw, 1.0, 0.0))
    pw._wb_hover_fire()
    assert pw._wb_hover_text == "label 2 · unmarked\narea 1.00 · solidity 0.00"


def test_the_hover_rests_while_a_lasso_is_drawn(pw):
    pw._lasso_points = [(0.0, 0.0)]
    pw._wb_on_mouse_moved(_scene(pw, 2.0, 3.0))
    pw._wb_hover_fire()
    assert pw._wb_hover_text is None
    pw._lasso_points = []


def test_the_hover_stops_when_the_mouse_leaves_or_the_plot_hides(pw):
    from qtpy.QtCore import QEvent

    vp = pw._plot_widget.viewport()
    # a Leave: the timer stops and a shown tip goes
    pw._wb_on_mouse_moved(_scene(pw, 2.0, 3.0))
    pw._wb_hover_fire()
    assert pw._wb_hover_text
    pw._wb_on_mouse_moved(_scene(pw, 2.0, 3.0))
    assert pw._wb_hover_timer.isActive()
    pw._wb_hover_text = "shown"
    assert pw.eventFilter(vp, QEvent(QEvent.Type.Leave)) is False
    assert not pw._wb_hover_timer.isActive()
    assert pw._wb_hover_text is None
    # the timer fires after the mouse left: no tip at the old place
    _mouse_over(pw, False)
    pw._wb_on_mouse_moved(_scene(pw, 2.0, 3.0))
    pw._wb_hover_fire()
    assert pw._wb_hover_text is None
    _mouse_over(pw, True)
    # the plot hides while the timer runs
    pw._wb_on_mouse_moved(_scene(pw, 2.0, 3.0))
    pw.hide()
    _pump()
    assert not pw._wb_hover_timer.isActive()
    pw._wb_hover_fire()
    assert pw._wb_hover_text is None
    pw.show()
    _pump()


def test_a_move_only_restarts_the_timer(pw, monkeypatch):
    calls = []
    monkeypatch.setattr(pw, "_wb_nearest_dot",
                        lambda pos: calls.append(pos) or None)
    for k in range(20):
        pw._wb_on_mouse_moved(_scene(pw, k * 0.5, 1.0))
    assert calls == []
    pw._wb_hover_fire()
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Rescaled axes
# ---------------------------------------------------------------------------

def _skewed_df(n=200):
    rng = np.random.RandomState(4)
    return pd.DataFrame({
        "label": np.arange(1, n + 1),
        "area": np.round(rng.lognormal(5.0, 1.5, size=n), 3),
        "solidity": np.round(rng.rand(n), 4),
        "qc_tier": [""] * n,
    })


def _rescale_with(pw, methods):
    from napari_epicycle.fusion_reconstruction._unit_axis import (
        rescale_shift,
    )
    from napari_epicycle.segmentation.feature_stats import apply_transform

    def fn(feat, values):
        m = methods.get(feat, "raw")
        return m, rescale_shift(values, m)

    pw.set_axis_rescale(fn, apply_transform)


def test_rescaled_sits_after_y_and_works_on_scatter_only(pw):
    btn = pw._wb_rescaled_btn
    assert btn.text() == "Rescaled"
    assert btn.isCheckable() and not btn.isChecked()
    order = [pw.axes_flow.itemAt(i).widget()
             for i in range(pw.axes_flow.count())]
    assert order.index(btn) == order.index(pw._wb_y_field) + 1
    tool = [pw._wb_tool_row.itemAt(i).widget()
            for i in range(pw._wb_tool_row.count())]
    assert btn not in tool
    assert btn.isEnabled() and not btn.isHidden()
    for kind in ("PCA", "UMAP", "t-SNE", "Violin"):
        pw.plot_type_combo.setCurrentText(kind)
        assert not btn.isEnabled() and btn.isHidden(), kind
    pw.plot_type_combo.setCurrentText("Scatter")
    assert btn.isEnabled() and not btn.isHidden()


def test_rescaled_adds_no_row_to_the_plot_bars(pw):
    """Beside X and Y it wraps nothing at the dock's plot width (562 px),
    with a feature colour (Scale and Colours on) or a category."""
    btn = pw._wb_rescaled_btn
    for colour in ("QC tier", "qc_score"):
        pw.set_colour_by(colour)
        _pump()
        with_btn = (pw.axes_flow.heightForWidth(562),
                    pw._wb_tool_row.heightForWidth(562))
        btn.hide()
        without = (pw.axes_flow.heightForWidth(562),
                   pw._wb_tool_row.heightForWidth(562))
        btn.show()
        assert with_btn == without, (colour, with_btn, without)


def test_rescaled_draws_the_log_and_keeps_raw_ticks(pw):
    from napari_epicycle.segmentation.feature_stats import apply_transform

    df = _skewed_df()
    _scatter(pw, df)
    _rescale_with(pw, {"area": "log", "solidity": "rank"})
    raw_x = pw._axis_values()[0].copy()
    assert np.allclose(raw_x, df["area"].to_numpy())
    pw._wb_rescaled_btn.setChecked(True)
    _pump()
    x, y = pw._axis_values()
    assert np.allclose(x, apply_transform(df["area"].to_numpy(), "log"))
    assert np.allclose(y, apply_transform(df["solidity"].to_numpy(),
                                          "rank"))
    bottom = pw._plot_widget.getAxis("bottom")
    left = pw._plot_widget.getAxis("left")
    assert bottom.labelText == "area (log scale)"
    assert left.labelText == "solidity (rank, 0 to 1)"
    assert bottom.rescale == ("log", 0.0)
    assert left.rescale == (None, 0.0)              # rank: plain ticks
    # the drawn dots are the rescaled ones
    import pyqtgraph as pg
    sc = [it for it in pw._plot_widget.getPlotItem().items
          if isinstance(it, pg.ScatterPlotItem) and len(it.data)][0]
    assert np.allclose(np.sort(sc.data["x"]), np.sort(x))
    # off again: raw values, plain titles
    pw._wb_rescaled_btn.setChecked(False)
    _pump()
    assert np.allclose(pw._axis_values()[0], raw_x)
    assert bottom.labelText == "area"
    assert bottom.rescale == (None, 0.0)


def test_the_log_axis_ticks_read_in_the_raw_unit(pw):
    import math

    _scatter(pw, pd.DataFrame({
        "label": np.arange(1, 6),
        "area": [3.0, 30.0, 300.0, 3000.0, 30000.0],
        "solidity": [0.1, 0.2, 0.3, 0.4, 0.5],
        "qc_tier": [""] * 5}))
    _rescale_with(pw, {"area": "log"})
    pw._wb_rescaled_btn.setChecked(True)
    _pump()
    ax = pw._plot_widget.getAxis("bottom")
    raws = [3.0, 30.0, 300.0, 3000.0, 30000.0]
    assert ax.tickStrings([math.log1p(v) for v in raws], 1.0, 1.0) == [
        "3", "30", "300", "3,000", "30,000"]
    # the ticks sit at round raw values, read in the raw unit
    levels = ax.tickValues(math.log1p(3.0), math.log1p(30000.0), 600)
    words = ax.tickStrings(levels[0][1], 1.0, levels[0][0])
    assert words and all(w.replace(",", "").isdigit() for w in words), words


def test_hit_testing_follows_the_rescaled_dots(pw):
    df = _skewed_df()
    _scatter(pw, df)
    _rescale_with(pw, {"area": "log"})
    pw._wb_rescaled_btn.setChecked(True)
    _pump()
    x, y = pw._get_scatter_coords()
    i = int(np.argmax(df["area"].to_numpy()))
    got = []
    pw.labels_selected.connect(lambda ids: got.append(list(ids)))
    pw._on_mouse_clicked(_Click(_scene(pw, x[i], y[i])))
    _pump()
    assert got[-1] == [int(df["label"].iloc[i])]


def test_rescaled_holds_while_the_dock_greys_the_plot(pw):
    """A job greys the whole dock (the plot's ancestors too): the dots
    keep their rescale and do not jump back to raw values."""
    from qtpy.QtWidgets import QWidget

    from napari_epicycle.segmentation.feature_stats import apply_transform

    df = _skewed_df()
    _scatter(pw, df)
    _rescale_with(pw, {"area": "log"})
    pw._wb_rescaled_btn.setChecked(True)
    _pump()
    logged = apply_transform(df["area"].to_numpy(), "log")
    assert np.allclose(pw._axis_values()[0], logged)
    holder = QWidget()
    pw.setParent(holder)
    holder.setEnabled(False)
    try:
        assert not pw._wb_rescaled_btn.isEnabled()
        pw._redraw()
        _pump()
        assert np.allclose(pw._axis_values()[0], logged)
        assert (pw._plot_widget.getAxis("bottom").labelText
                == "area (log scale)")
    finally:
        holder.setEnabled(True)
        pw.setParent(None)
        holder.deleteLater()
        pw.show()
        _pump()


def test_the_rescaled_toggle_redraws_the_plot_alone(pw):
    """An axis change recolours nothing in the viewer."""
    seen = []
    pw.viewer_color_requested.connect(lambda *a: seen.append(a))
    _rescale_with(pw, {"area": "log"})
    seen.clear()
    pw._wb_rescaled_btn.setChecked(True)
    _pump()
    assert pw._plot_widget.getAxis("bottom").labelText == "area (log scale)"
    pw.refresh_axis_rescale()
    _pump()
    assert seen == []


def test_a_rescale_that_fails_draws_raw(pw):
    def boom(feat, values):
        raise ValueError("no")

    pw.set_axis_rescale(boom)
    pw._wb_rescaled_btn.setChecked(True)
    _pump()
    assert np.allclose(pw._axis_values()[0], grid_df()["area"].to_numpy())
    assert pw._plot_widget.getAxis("bottom").labelText == "area"


# ---------------------------------------------------------------------------
# Save plot
# ---------------------------------------------------------------------------

def test_export_writes_a_png_twice_the_size_with_a_footer(pw, tmp_path):
    from qtpy.QtGui import QImage

    from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
        WB_SAVE_FOOTER_PX, WB_SAVE_SCALE,
    )

    assert pw.has_drawn_plot()
    path = tmp_path / "plot.png"
    pw.export_picture(str(path), "s.tif · Scatter · coloured by QC tier")
    img = QImage(str(path))
    assert not img.isNull()
    rect = pw._plot_widget.getPlotItem().sceneBoundingRect()
    w = int(round(rect.width() * WB_SAVE_SCALE))
    assert img.width() == w
    plot_h = int(round(w * rect.height() / rect.width()))
    assert abs(img.height() - (plot_h + int(round(WB_SAVE_FOOTER_PX
                                                  * WB_SAVE_SCALE)))) <= 1


def test_export_writes_an_svg_with_the_footer(pw, tmp_path):
    import xml.etree.ElementTree as ET

    path = tmp_path / "plot.svg"
    pw.export_picture(str(path), "s.tif · Scatter <&>")
    root = ET.parse(str(path)).getroot()
    texts = [el.text for el in root.iter() if el.tag.endswith("text")]
    assert "s.tif · Scatter <&>" in texts


def test_no_drawn_plot_with_an_empty_map(pw):
    pw.plot_type_combo.setCurrentText("UMAP")       # no UMAP yet
    _pump()
    assert not pw.has_drawn_plot()
    pw.plot_type_combo.setCurrentText("Violin")
    _pump()
    assert pw.has_drawn_plot()


# ---------------------------------------------------------------------------
# Step 3's plot gains none of it
# ---------------------------------------------------------------------------

def test_step3_gains_no_control_and_no_behaviour(step3):
    from qtpy.QtWidgets import QPushButton

    assert not step3._wb_extras()
    assert not hasattr(step3, "_wb_rescaled_btn")
    assert not hasattr(step3, "dot_double_clicked")
    assert not hasattr(step3, "_wb_hover_timer")
    words = {b.text() for b in step3.findChildren(QPushButton)}
    assert "Rescaled" not in words
    axis = step3._plot_widget.getAxis("bottom")
    assert not hasattr(axis, "set_rescale")


def test_step3_lasso_keys_still_replace(step3):
    from qtpy.QtCore import Qt

    step3._select_btn.setChecked(True)
    _lasso(step3, (-0.5, -0.5, 9.5, 9.5))
    _lasso(step3, (4.5, -0.5, 14.5, 9.5), Qt.KeyboardModifier.ControlModifier)
    assert len(_selected(step3)) == 100
    assert step3.last_lasso_delta is None


def test_step3_click_still_takes_the_nearest_dot(step3):
    got = []
    step3.labels_selected.connect(lambda ids: got.append(list(ids)))
    step3._on_mouse_clicked(_Click(_scene(step3, 4.5, 4.5)))
    _pump()
    assert len(got[-1]) == 1                       # far, but still picked
    step3._on_mouse_clicked(_Click(_scene(step3, 4.0, 4.0), double=True))
    _pump()
    assert len(got[-1]) == 1                       # a double: a click, as before
