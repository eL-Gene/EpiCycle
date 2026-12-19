"""The Workbench's side of the plot additions: the card's add / remove line
after a Ctrl / Alt lasso, Rescaled following the Features tab's rescale,
and Save plot… on the see-line row."""
from __future__ import annotations

import numpy as np
import pytest

from napari_epicycle.segmentation import _workbench_text as T

from ._workbench_ctrl import app, pump, table, wired


@pytest.fixture
def cw(tmp_path):
    c, wb = wired(tmp_path, table(40))
    yield c, wb
    wb.deleteLater()
    pump()


def _drawn(c, wb):
    """The Workbench shown, its plot a Scatter of the table's first two
    features (raw axes)."""
    wb.resize(600, 900)
    wb.show()
    pump()
    pw = wb.qc_plot_widget
    feats = [f for f in c._qc_features_df.columns
             if f not in ("label", "qc_tier", "is_border_cell")]
    fx, fy = feats[0], feats[1]
    pw.plot_type_combo.setCurrentText("Scatter")
    pw._feature_x_combo.setCurrentText(fx)
    pw._feature_y_combo.setCurrentText(fy)
    pw._redraw()
    pw._select_btn.setChecked(True)           # the Lasso on
    pump()
    return pw, fx, fy


def test_real_ctrl_and_alt_lassos_say_what_they_changed(tmp_path):
    """Real drags through the plot's event filter, its deferred signal and
    the controller, on a table whose rows are not in label order (the plot
    sends its ids in dot order)."""
    from qtpy.QtCore import Qt

    from tests.fusion_reconstruction.test_qc_plot_wb_extras import _lasso

    df = table(40).sample(frac=1, random_state=3).reset_index(drop=True)
    assert list(df["label"]) != sorted(df["label"])
    c, wb = wired(tmp_path, df)
    wb.set_kind_word("nuclei")  # a real stack names its kind
    try:
        pw, fx, fy = _drawn(c, wb)
        xs = np.sort(df[fx].to_numpy())
        cut1 = (xs[9] + xs[10]) / 2
        cut2 = (xs[24] + xs[25]) / 2
        lo, hi = xs[0] - 1.0, xs[-1] + 1.0
        ylo, yhi = df[fy].min() - 1.0, df[fy].max() + 1.0
        first = set(df.loc[df[fx] < cut1, "label"].astype(int))
        second = set(df.loc[(df[fx] > cut1) & (df[fx] < cut2),
                            "label"].astype(int))
        ctrl = Qt.KeyboardModifier.ControlModifier
        alt = Qt.KeyboardModifier.AltModifier
        ctrl_shift = ctrl | Qt.KeyboardModifier.ShiftModifier

        def drag(x0, x1, mods=None):
            _lasso(pw, (x0, ylo, x1, yhi), mods)
            pump(4)

        def msg():
            # the lasso line alone: the Cells tab may have appended what
            # sets the selection apart by the time the label is read
            text = wb.sel_msg_label.text()
            tail = T.LASSO_STANDS_OUT.split("{note}.", 1)[1].split("{what}")[0]
            return text.split(tail, 1)[0] if tail in text else text

        drag(lo, cut1)                                   # a plain lasso
        assert set(c._selected_label_ids) == first
        assert msg() == "Lasso: 10 nuclei."
        drag(cut1, cut2, ctrl)                           # adds 15
        assert set(c._selected_label_ids) == first | second
        assert msg() == "Lasso: 25 nuclei (15 added)."
        assert pw.last_lasso_delta is None               # read once
        drag(cut1, cut2, ctrl)                           # adds nothing
        assert msg() == "Lasso: 25 nuclei."
        assert pw.last_lasso_delta is None
        drag(lo, cut1, alt)                              # removes 10
        assert set(c._selected_label_ids) == second
        assert msg() == "Lasso: 15 nuclei (10 removed)."
        drag(lo, cut1, ctrl_shift)                       # removes nothing
        assert msg() == "Lasso: 15 nuclei."
        drag(cut1, cut2, alt)                            # removes them all
        assert c._selected_label_ids == []
        assert msg() == ""                # the card's no-selection state
        assert pw.last_lasso_delta is None
        # a later click never says an old lasso's count
        drag(lo, cut1)
        pw.last_lasso_delta = ("added", 3, tuple(sorted(first)))
        from qtpy.QtCore import QPointF

        class _FarClick:          # what pyqtgraph hands a single click
            def double(self):
                return False

            def scenePos(self):  # noqa: N802
                return pw._plot_widget.plotItem.vb.mapViewToScene(
                    QPointF(hi + 50.0, yhi + 50.0))

            def button(self):
                return Qt.MouseButton.LeftButton

        pw._on_mouse_clicked(_FarClick())
        assert pw.last_lasso_delta is None
        # one label reads singular, in the stack's kind word
        one = [int(df["label"].iloc[0])]
        c._selected_label_ids = one
        assert c._wb_lasso_line(None) == "Lasso: 1 nucleus."
        assert c._wb_lasso_line(("added", 1, tuple(one))) == (
            "Lasso: 1 nucleus (1 added).")
        wb.set_kind_word("cells")
        assert c._wb_lasso_line(None) == "Lasso: 1 cell."
        assert c._wb_lasso_line(("removed", 4, tuple(one))) == (
            "Lasso: 1 cell (4 removed).")
        # the gate line names the kind too (a feature with no rescale)
        assert wb._gate_sentence("not_measured", 1, 0.0, 1.0) == (
            "Gate: 1 cell with not_measured between 0.00 and 1.00.")
        wb.set_kind_word("nuclei")
        assert wb._gate_sentence("not_measured", 12, 0.0, 1.0) == (
            "Gate: 12 nuclei with not_measured between 0.00 and 1.00.")
    finally:
        wb.hide()
        wb.deleteLater()
        pump()


# ── Rescaled follows the Features tab ──

def test_the_axis_rescale_is_the_features_tab_choice(cw):
    from napari_epicycle.fusion_reconstruction._unit_axis import (
        rescale_shift,
    )

    c, wb = cw
    feat = [f for f in wb._transforms][0]
    values = np.asarray(c._qc_features_df[feat], dtype=float)
    wb._transforms[feat] = "sqrt"
    assert wb._plot_axis_rescale(feat, values) == (
        "sqrt", rescale_shift(values, "sqrt"))
    wb._transforms[feat] = "auto"
    method, _ = wb._plot_axis_rescale(feat, values)
    assert method in ("log", "raw")
    assert wb._plot_axis_rescale("not_a_feature", values)[0] == "raw"
    assert wb.qc_plot_widget._axis_rescale_fn == wb._plot_axis_rescale


def test_auto_is_decided_on_the_features_tabs_own_rows(cw, monkeypatch):
    from napari_epicycle.segmentation import feature_stats

    c, wb = cw
    feat = next(f for f in wb._transforms if f in wb._raw_data)
    seen = []
    monkeypatch.setattr(feature_stats, "resolve_auto_method",
                        lambda v, f: seen.append(v) or "sqrt")
    wb._transforms[feat] = "auto"
    whole = np.asarray(c._qc_features_df[feat], dtype=float)
    assert wb._plot_axis_rescale(feat, whole)[0] == "sqrt"
    assert seen and seen[-1] is wb._raw_data[feat]


# ── Save plot… ──

def test_save_plot_is_grey_until_a_plot_is_drawn(tmp_path):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    app()
    wb = AnalysisControlsWidget()
    try:
        assert wb.save_plot_btn.text() == T.SAVE_PLOT_BTN
        assert not wb.save_plot_btn.isEnabled()
        wb.qc_plot_widget.set_features(table(30))
        pump()
        assert wb.save_plot_btn.isEnabled()
        wb.qc_plot_widget.plot_type_combo.setCurrentText("UMAP")
        pump()
        assert not wb.save_plot_btn.isEnabled()      # an empty map
    finally:
        wb.deleteLater()
        pump()


def test_save_plot_is_the_shared_button_at_its_rows_size(tmp_path):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )
    from napari_epicycle.ui_shell.theme import SECONDARY_BTN_STYLE

    app()
    wb = AnalysisControlsWidget()
    try:
        btn = wb.save_plot_btn
        assert btn.styleSheet().startswith(SECONDARY_BTN_STYLE)
        assert "#666666" in SECONDARY_BTN_STYLE        # the shared grey
        btn.ensurePolished()
        wb.sync_viewer_colors_cb.ensurePolished()
        assert (btn.font().pixelSize()
                == wb.sync_viewer_colors_cb.font().pixelSize() == 12)
    finally:
        wb.deleteLater()
        pump()


@pytest.mark.parametrize("typed, chosen, written", [
    ("a/plot", "PNG picture (*.png)", "a/plot.png"),
    ("a/plot", "SVG drawing (*.svg)", "a/plot.svg"),
    ("a/plot.png", "SVG drawing (*.svg)", "a/plot.svg"),
    ("a/plot.svg", "PNG picture (*.png)", "a/plot.png"),
    ("a/plot.PNG", "PNG picture (*.png)", "a/plot.PNG"),
    ("a/plot.tif", "PNG picture (*.png)", "a/plot.png"),
    ("a/plot.jpg", "SVG drawing (*.svg)", "a/plot.svg"),
    ("a/stack_1.5um", "PNG picture (*.png)", "a/stack_1.5um.png"),
])
def test_the_chosen_file_type_wins(typed, chosen, written):
    from pathlib import Path

    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    assert (AnalysisControlsWidget.save_plot_path(str(Path(typed)), chosen)
            == str(Path(written)))
    assert ".jpg" not in T.SAVE_PLOT_FILTER and ".tif" not in T.SAVE_PLOT_FILTER


def test_save_plot_keeps_the_see_row_height(tmp_path):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    app()
    wb = AnalysisControlsWidget()
    try:
        row = wb.save_plot_btn.parentWidget()
        lay = row.layout()
        with_btn = (lay.minimumSize().height(), lay.sizeHint().height())
        wb.save_plot_btn.hide()
        without = (lay.minimumSize().height(), lay.sizeHint().height())
        assert with_btn[0] - without[0] <= 2, (with_btn, without)
        assert with_btn[1] - without[1] <= 2, (with_btn, without)
        # the button sits beside Colours in viewer, before it
        order = [lay.itemAt(i).widget() for i in range(lay.count())]
        assert (order.index(wb.save_plot_btn)
                < order.index(wb.sync_viewer_colors_cb))
    finally:
        wb.deleteLater()
        pump()


def test_save_plot_writes_the_picture_with_its_footer(tmp_path):
    from qtpy.QtGui import QImage

    import napari_epicycle
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    app()
    wb = AnalysisControlsWidget()
    try:
        wb.resize(600, 900)
        wb.show()
        wb.set_stack_word("stack_A.tif")
        wb.set_kind_word("nuclei")
        wb.qc_plot_widget.set_features(table(30))
        pump()
        from datetime import datetime

        when = datetime(2026, 12, 16, 21, 5)
        footer = wb.save_plot_footer(when)
        pw = wb.qc_plot_widget
        x, y, rescaled = pw.plotted_axes()
        plot = pw.plot_type_combo.currentText()
        axes = (T.SAVE_AXES_XY.format(x=x, y=y) if plot == "Scatter"
                else T.SAVE_AXES_MAP.format(x=x, y=y))
        if rescaled:
            axes += " · " + T.SAVE_AXES_RESCALED
        assert footer == T.SAVE_FOOTER.format(
            stack="stack_A.tif", plot=plot, axes=axes,
            n="30", kind="nuclei", m="0",
            version=napari_epicycle.__version__) + "\n" + \
            T.SAVE_FOOTER_DATE.format(
                date="2026-12-16 21:05",
                colour=pw._color_combo.currentText(),
                marks=T.SAVE_MARKS.format(g="0", b="0", u="30"))
        one = tmp_path / "one.png"          # the same plot, a one-line foot
        pw.export_picture(str(one), "one line")
        path = tmp_path / "plot.png"
        assert wb.save_plot_to(path)
        img = QImage(str(path))
        assert not img.isNull()
        # the footer's lines under the plot: two unless one cannot fit
        from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
            WB_SAVE_FOOTER_PX, WB_SAVE_SCALE,
        )
        line_h = int(round(WB_SAVE_FOOTER_PX * WB_SAVE_SCALE))
        n_lines = (img.height() - QImage(str(one)).height()) // line_h + 1
        assert (img.height() - QImage(str(one)).height()) % line_h == 0
        assert n_lines >= 2
        w = img.width()
        pad = int(round(8 * WB_SAVE_SCALE))
        assert n_lines == len(pw.footer_lines(
            wb.save_plot_footer(), w - 2 * pad,
            int(round(11 * WB_SAVE_SCALE))))
        # Save plot… is as tall as the row's ``?``
        assert wb.save_plot_btn.height() == wb.workbench_help_btn.height() \
            == 22
        assert wb.sel_msg_label.text() == T.SAVE_PLOT_DONE.format(
            name="plot.png")
        wb.set_stack_word("")
        assert wb.save_plot_footer().startswith(
            pw.plot_type_combo.currentText() + " · " + axes + " · 30 nuclei")
    finally:
        wb.hide()
        wb.deleteLater()
        pump()


def test_the_footer_names_the_axes_and_the_marks(tmp_path):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    app()
    wb = AnalysisControlsWidget()
    try:
        df = table(30)
        df.loc[:16, "qc_tier"] = "good"
        df.loc[17:22, "qc_tier"] = "bad"
        df["label_status"] = "active"
        df.loc[29, "label_status"] = "deleted"      # a ghost: not counted
        pw = wb.qc_plot_widget
        pw.set_features(df)
        pump()
        feats = [f for f in df.columns
                 if f not in ("label", "qc_tier", "is_border_cell",
                              "label_status")]
        pw.plot_type_combo.setCurrentText("Scatter")
        pw._feature_x_combo.setCurrentText(feats[0])
        pw._feature_y_combo.setCurrentText(feats[1])
        pump()
        first, second = wb.save_plot_footer().split("\n")
        assert f" · x: {feats[0]} · y: {feats[1]} · " in first
        assert second.endswith(" · good 17 · bad 6 · unmarked 6")
        assert T.SAVE_AXES_RESCALED not in first
        # while Rescaled redraws the Scatter the footer says so
        pw._wb_rescaled_on = lambda: True
        assert (f" · x: {feats[0]} · y: {feats[1]} · "
                f"{T.SAVE_AXES_RESCALED} · ") in wb.save_plot_footer()
        del pw._wb_rescaled_on
        # a violin names its one feature
        pw.plot_type_combo.setCurrentText("Violin")
        pump()
        x = pw._feature_x_combo.currentText()
        assert wb.save_plot_footer().startswith(f"Violin · {x} · ")
        assert "x: " not in wb.save_plot_footer()
    finally:
        wb.deleteLater()
        pump()


def test_a_map_footer_names_its_two_axes(tmp_path):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    app()
    wb = AnalysisControlsWidget()
    try:
        pw = wb.qc_plot_widget
        pw.set_features(table(30))
        pump()
        pw.plot_type_combo.setCurrentText("PCA")
        pump()
        item = pw._plot_widget.getPlotItem()
        item.setLabel("bottom", "PC 1")
        item.setLabel("left", "PC 2")
        assert pw.plotted_axes() == ("PC 1", "PC 2", False)
        assert wb.save_plot_footer().startswith("PCA · PC 1 · PC 2 · 30 ")
        assert wb.save_plot_name() == "workbench_PCA_PC_1_PC_2.png"
    finally:
        wb.deleteLater()
        pump()


def test_the_offered_name_says_the_stack_plot_and_axes(tmp_path):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    app()
    wb = AnalysisControlsWidget()
    try:
        df = table(30)
        pw = wb.qc_plot_widget
        pw.set_features(df)
        pump()
        feats = [f for f in df.columns
                 if f not in ("label", "qc_tier", "is_border_cell")]
        pw.plot_type_combo.setCurrentText("Scatter")
        pw._feature_x_combo.setCurrentText(feats[0])
        pw._feature_y_combo.setCurrentText(feats[1])
        pump()
        wb.set_stack_word("stack A (2).tif")
        assert wb.save_plot_name() == (
            f"stack_A_2_Scatter_{feats[0]}_{feats[1]}.png")
        wb.set_stack_word("")
        assert wb.save_plot_name().startswith("workbench_Scatter_")
        pw.plot_type_combo.setCurrentText("Violin")
        pump()
        assert wb.save_plot_name() == (
            f"workbench_Violin_{pw._feature_x_combo.currentText()}.png")
        import re
        assert re.fullmatch(r"[\w.-]+\.png", wb.save_plot_name())
    finally:
        wb.deleteLater()
        pump()


def test_a_long_footer_line_breaks_at_a_dot():
    from qtpy.QtGui import QFont, QFontMetrics

    from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
        QCPlotWidget,
    )

    app()
    foot = "aaaa · bbbb · cccc\nshort"
    font = QFont()
    font.setPixelSize(22)
    fm = QFontMetrics(font)
    wide = fm.horizontalAdvance("aaaa · bbbb · cccc") + 2
    assert QCPlotWidget.footer_lines(foot, wide, 22) == [
        "aaaa · bbbb · cccc", "short"]
    two = fm.horizontalAdvance("aaaa · bbbb") + 2
    assert QCPlotWidget.footer_lines(foot, two, 22) == [
        "aaaa · bbbb", "cccc", "short"]


def test_the_footer_says_one_cell_or_one_nucleus(tmp_path):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    app()
    wb = AnalysisControlsWidget()
    try:
        wb.qc_plot_widget.set_features(table(1))
        pump()
        assert " · 1 object, 0 selected · " in wb.save_plot_footer()
        wb.set_kind_word("cells")
        assert " · 1 cell, 0 selected · " in wb.save_plot_footer()
        wb.set_kind_word("nuclei")
        assert " · 1 nucleus, 0 selected · " in wb.save_plot_footer()
        wb.set_kind_word("blobs")
        assert " · 1 blob, 0 selected · " in wb.save_plot_footer()
    finally:
        wb.deleteLater()
        pump()


def test_a_failed_save_is_said_on_the_card(tmp_path):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    app()
    wb = AnalysisControlsWidget()
    try:
        wb.qc_plot_widget.set_features(table(30))
        pump()
        bad = tmp_path / "no_such_folder" / "plot.png"
        assert not wb.save_plot_to(bad)
        assert wb.sel_msg_label.text() == T.SAVE_PLOT_FAILED.format(
            reason=T.SAVE_REASON_NO_FOLDER.format(folder="no_such_folder"))
        assert "Errno" not in wb.sel_msg_label.text()

        def refuse(*a, **k):
            raise PermissionError(13, "Permission denied")

        wb.qc_plot_widget.export_picture = refuse
        assert not wb.save_plot_to(tmp_path / "plot.png")
        assert wb.sel_msg_label.text() == T.SAVE_PLOT_FAILED.format(
            reason=T.SAVE_REASON_DENIED.format(folder=tmp_path.name))
        # a job's lock line keeps its place
        wb.set_workbench_lock("Measure")
        assert not wb.save_plot_to(tmp_path / "plot.png")
        assert wb.sel_msg_label.text() == T.WB_LOCKED.format(job="Measure")
        wb.set_workbench_lock(None)
    finally:
        wb.deleteLater()
        pump()


def test_save_plot_and_help_clear_a_taller_dock_title_bar(tmp_path):
    """napari's dock title bar asks for 20 px but keeps a 26 px minimum: the
    dock places its widget 20 px down and draws the bar over the top 6 px.
    The Workbench starts below the bar, so Save plot… and the ``?`` show
    their whole border; outside a dock nothing moves."""
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtWidgets import (
        QDockWidget,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QWidget,
    )

    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    class _Bar(QWidget):            # napari's title bar's shape
        def __init__(self, parent):
            super().__init__(parent)
            QHBoxLayout(self).addWidget(QLabel("EDA Workbench", self))
            self.setMinimumHeight(26)

        def sizeHint(self):  # noqa: N802
            s = super().sizeHint()
            s.setHeight(20)
            return s

    app()
    plain = AnalysisControlsWidget()
    win = QMainWindow()
    try:
        plain.show()
        pump()
        assert plain.title_bar_overlap() == 0
        assert plain._root_lay.contentsMargins().top() == 0

        win.resize(900, 900)
        dock = QDockWidget("EDA Workbench", win)
        bar = _Bar(dock)
        dock.setTitleBarWidget(bar)
        wb = AnalysisControlsWidget()
        dock.setWidget(wb)
        win.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        win.show()
        pump()
        assert wb.geometry().top() < bar.geometry().bottom() + 1  # the overlap
        bar_end = bar.geometry().bottom() + 1
        for btn in (wb.save_plot_btn, wb.workbench_help_btn):
            assert btn.mapTo(dock, QPoint(0, 0)).y() >= bar_end, btn
        assert wb.save_plot_btn.height() == wb.workbench_help_btn.height()
    finally:
        plain.deleteLater()
        win.deleteLater()
        pump()
