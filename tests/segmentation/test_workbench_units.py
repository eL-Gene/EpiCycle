"""The gate sentence and the detail histogram in the feature's own units.

For a log or square-root rescale the gate's bounds are turned back into
the feature's values (the exact inverse, with the shift a negative minimum
gives) and said with the column's unit word from the catalogue; any other
rescale keeps GATE_LINE word for word.  The detail histogram's axis reads
in the feature's values and a second line gives its numbers in the
feature's unit.  The controller hands the dock whether the Measure recorded
a voxel size (µm), recorded none (voxels) or predates the record (no word),
and the kind word lowercase.  Every rescale change redraws what shows it:
the open detail, the odd tags, the plot's rescaled axes (once).
"""
from __future__ import annotations

import numpy as np
import pytest

from napari_epicycle.segmentation import _workbench_text as T

from ._wb_features_tab import close, dock, feature_rows, table
from ._workbench_ctrl import pump, wired


@pytest.fixture
def wb():
    df = table(n=200)
    df["area"] = np.random.RandomState(5).lognormal(9.5, 1.0, size=200)
    w = dock(df)
    w.set_spacing_known(False)
    yield w
    close(w)


def _gate(wb, feat, lo, hi):
    wb._show_feature_detail(feat)
    wb._gate_btn.setChecked(True)
    wb._gate_region.setRegion([lo, hi])
    wb._on_gate_changed()
    return wb.sel_msg_label.text()


def _m(wb, feat, lo, hi):
    v = wb._current_detail_values
    return int(((v >= lo) & (v <= hi)).sum())


def test_a_log_gated_area_reads_in_voxels(wb):
    assert wb._resolved_rescale("area") == "log"
    lo, hi = np.log1p(6456.0), np.log1p(30849.0)
    text = _gate(wb, "area", lo, hi)
    assert text == T.GATE_LINE_UNITS.format(
        m=f"{_m(wb, 'area', lo, hi):,}", kind="objects", feat="area",
        a="6,456", b="30,849",
        unit=" voxels", method="log", la=f"{lo:.2f}", lb=f"{hi:.2f}")
    assert "between 6,456 and 30,849 voxels (log 8.77 to 10.34)" in text


def test_the_unit_word_follows_the_stack(wb):
    wb.set_spacing_known(True)
    lo, hi = np.log1p(6456.0), np.log1p(30849.0)
    assert "30,849 µm³ (log" in _gate(wb, "area", lo, hi)


def test_an_unrecorded_voxel_size_says_no_unit(wb):
    wb.set_spacing_known(None)
    lo, hi = np.log1p(6456.0), np.log1p(30849.0)
    assert "between 6,456 and 30,849 (log" in _gate(wb, "area", lo, hi)
    assert wb._detail_raw_label.text().startswith("As measured: median ")


def test_the_gate_names_the_segmentation_s_kind(wb):
    wb.set_kind_word("nuclei")
    lo, hi = np.log1p(6456.0), np.log1p(30849.0)
    text = _gate(wb, "area", lo, hi)
    assert text.startswith(f"Gate: {_m(wb, 'area', lo, hi):,} nuclei with")
    assert wb._kind(1) == "nucleus" and wb._kind(3) == "nuclei"


def test_a_feature_without_a_unit_drops_the_word(wb):
    feat = "inertia_elongation"
    assert wb._resolved_rescale(feat) == "log"
    text = _gate(wb, feat, np.log1p(1.0), np.log1p(3.0))
    assert "between 1 and 3 (log 0.69 to 1.39)." in text


def test_square_root_inverts_with_the_shift(wb):
    feat = "z_span"
    raw = wb._raw_data[feat] - 2.0     # a negative minimum: the shift
    wb._raw_data[feat] = raw
    wb._rescaled.pop(feat, None)
    wb._on_transform_changed(feat, feature_rows(wb)[feat], "sqrt")
    shift = float(np.nanmin(raw))
    lo, hi = np.sqrt(1.0 - shift), np.sqrt(4.0 - shift)
    text = _gate(wb, feat, lo, hi)
    assert "between 1 and 4 voxels (square root" in text


@pytest.mark.parametrize("method", ["raw", "rank", "zscore", "winsorize"])
def test_any_other_rescale_keeps_today_s_sentence(wb, method):
    wb._on_transform_changed("area", feature_rows(wb)["area"], method)
    wb._show_feature_detail("area")
    v = wb._current_detail_values
    lo, hi = np.nanpercentile(v, [25, 75])
    text = _gate(wb, "area", lo, hi)
    m = _m(wb, "area", lo, hi)
    assert text == T.GATE_LINE.format(
        m=f"{m:,}", kind=wb._kind(m), feat="area", a=f"{lo:.2f}",
        b=f"{hi:.2f}")


def test_a_bounded_feature_keeps_today_s_sentence(wb):
    text = _gate(wb, "solidity", 0.7, 0.9)
    m = _m(wb, "solidity", 0.7, 0.9)
    assert text == T.GATE_LINE.format(
        m=f"{m:,}", kind=wb._kind(m), feat="solidity", a="0.70",
        b="0.90")


def test_the_detail_axis_and_the_raw_line_follow_the_rescale(wb):
    from napari_epicycle.fusion_reconstruction._unit_axis import (
        UnitAxisItem, format_raw,
    )

    wb._show_feature_detail("area")
    axis = wb._detail_plot.getPlotItem().getAxis("bottom")
    assert isinstance(axis, UnitAxisItem)
    assert axis.rescale == ("log", 0.0)
    assert not wb._detail_raw_label.isHidden()
    med = float(np.median(wb._raw_data["area"]))
    assert wb._detail_raw_label.text().startswith(
        "In voxels: median " + format_raw(med))
    wb.set_spacing_known(True)
    wb._show_feature_detail("area")
    assert wb._detail_raw_label.text().startswith(
        "In µm³: median " + format_raw(med))
    wb._show_feature_detail("solidity")
    assert axis.rescale == (None, 0.0)
    assert wb._detail_raw_label.isHidden()


@pytest.mark.parametrize("feat, known, word", [
    ("area", True, "µm³"), ("area", False, "voxels"),
    ("z_span", True, "µm"), ("z_span", False, "voxels"),
    ("surface_area", True, "µm²"), ("surface_area", False, "voxels²"),
    ("nearest_neighbor_distance", True, "voxels"),
    ("solidity", True, ""), ("area", None, ""),
])
def test_each_column_s_unit_word_is_the_catalogue_s(wb, feat, known, word):
    wb.set_spacing_known(known)
    assert wb._unit_word(feat) == word


def test_the_controller_hands_the_units_and_the_kind(tmp_path):
    c, w = wired(tmp_path)
    try:
        sm = c.state_manager
        sm.update_record(c._current_stack_name, measured_spacing=None)
        c._populate_analysis_features()
        assert w._units == ("voxels", "voxels")
        assert w._spacing_known is False
        assert w._kind_word == "cells"            # lowercase, as stored
        sm.update_record(c._current_stack_name,
                         measured_spacing=[2.0, 0.5, 0.5])
        c._populate_analysis_features()
        assert w._units == ("µm³", "µm") and w._spacing_known is True
        sm.update_record(c._current_stack_name,
                         measured_spacing={"zyx": None})
        c._populate_analysis_features()
        assert w._spacing_known is False          # the store's own rule
        real = sm.get_record

        def without_key(name):
            rec = real(name)
            rec.pop("measured_spacing", None)
            return rec

        sm.get_record = without_key
        c._populate_analysis_features()
        assert w._units == ("", "") and w._spacing_known is None
    finally:
        w.deleteLater()
        pump()


class _CountingPlot:
    def __init__(self):
        self.calls = 0

    def refresh_axis_rescale(self):
        self.calls += 1


def test_a_rescale_change_redraws_the_plot_s_rescaled_axes(wb):
    real = wb.qc_plot_widget
    fake = _CountingPlot()
    wb.qc_plot_widget = fake
    try:
        rows = feature_rows(wb)
        wb._on_transform_changed("area", rows["area"], "rank")
        assert fake.calls == 1
        wb._on_transform_changed("z_span", rows["z_span"], "sqrt")
        assert fake.calls == 2
    finally:
        wb.qc_plot_widget = real


def test_auto_rescale_redraws_the_plot_once(wb):
    real = wb.qc_plot_widget
    fake = _CountingPlot()
    wb.qc_plot_widget = fake
    try:
        wb._auto_transform_all()          # one redraw for the whole pass
        assert fake.calls == 1
    finally:
        wb.qc_plot_widget = real


def test_a_restored_rescale_redraws_the_plot_once(wb):
    real = wb.qc_plot_widget
    fake = _CountingPlot()
    wb.qc_plot_widget = fake
    try:
        wb.restore_transforms({"area": "rank", "z_span": "log"})
        assert fake.calls == 1
        # the controller redraws the plot itself after a restore
        wb.restore_transforms({"area": "raw"}, refresh_plot=False)
        assert fake.calls == 1
    finally:
        wb.qc_plot_widget = real


def test_a_plot_without_rescaled_axes_is_left_alone(wb):
    from qtpy.QtWidgets import QWidget

    real = wb.qc_plot_widget
    stand_in = QWidget(wb)
    assert not hasattr(stand_in, "refresh_axis_rescale")
    wb.qc_plot_widget = stand_in
    try:
        wb._on_transform_changed("area", feature_rows(wb)["area"], "log")
        wb._auto_transform_all()
        wb.restore_transforms({"area": "rank"})
    finally:
        wb.qc_plot_widget = real
        stand_in.deleteLater()


def test_a_rescale_change_redraws_the_open_detail(wb):
    feat = "z_span"
    assert wb._resolved_rescale(feat) == "log"
    _gate(wb, feat, np.log1p(10.0), np.log1p(20.0))
    before = wb._current_detail_values.copy()
    wb._on_transform_changed(feat, feature_rows(wb)[feat], "raw")
    after = wb._current_detail_values
    assert np.allclose(after, wb._raw_data[feat], equal_nan=True)
    assert not np.allclose(after, before, equal_nan=True)
    axis = wb._detail_plot.getPlotItem().getAxis("bottom")
    assert axis.rescale == (None, 0.0)
    assert wb._detail_raw_label.isHidden()
    # a gate on the redrawn histogram reads the same (raw) values
    wb._gate_region.setRegion([10.0, 20.0])
    wb._on_gate_changed()
    m = _m(wb, feat, 10.0, 20.0)
    assert wb.sel_msg_label.text() == T.GATE_LINE.format(
        m=f"{m:,}", kind=wb._kind(m), feat=feat, a="10.00", b="20.00")


def test_a_restored_rescale_redraws_the_open_detail(wb):
    wb._show_feature_detail("area")
    wb.restore_transforms({"area": "raw"})
    assert np.allclose(wb._current_detail_values, wb._raw_data["area"],
                       equal_nan=True)
    assert wb._detail_raw_label.isHidden()


def test_a_segmentation_without_a_kind_says_objects(wb):
    assert wb._kind() == "objects" and wb._kind(1) == "object"
    wb.set_kind_word("")
    assert wb._kind() == "objects"
    wb.set_kind_word("nuclei")
    wb.set_kind_word(None)
    assert wb._kind_word == "objects"
