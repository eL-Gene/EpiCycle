"""The raw-unit axis helpers: the inverse of the Workbench's rescales, the
round raw ticks, and the pyqtgraph axis that uses them."""
from __future__ import annotations

import numpy as np
import pytest

from napari_epicycle.fusion_reconstruction import _unit_axis as UA
from napari_epicycle.segmentation.feature_stats import apply_transform


@pytest.fixture
def qapp():
    """One QApplication (the axis is a QGraphicsItem)."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("method", ["log", "sqrt"])
@pytest.mark.parametrize("raw", [
    np.array([0.0, 1.0, 19.0, 6456.0, 30849.0]),
    np.array([-3.0, 0.0, 2.5, 100.0]),       # a negative minimum shifts
])
def test_inverse_undoes_apply_transform(method, raw):
    shift = UA.rescale_shift(raw, method)
    rescaled = apply_transform(raw, method)
    back = UA.inverse(rescaled, method, shift)
    assert np.allclose(back, raw, atol=1e-9)
    assert np.allclose(UA.forward(raw, method, shift), rescaled)


def test_other_methods_do_not_invert():
    x = np.array([1.0, 2.0])
    assert np.array_equal(UA.inverse(x, "rank"), x)
    assert UA.rescale_shift(np.array([-1.0, 2.0]), "rank") == 0.0


def test_log_ticks_are_a_one_three_ten_series():
    ticks = UA.nice_raw_ticks(1.0, 40000.0, "log", max_ticks=6)
    assert ticks == [3.0, 30.0, 300.0, 3000.0, 30000.0] or \
        ticks == [1.0, 10.0, 100.0, 1000.0, 10000.0]
    assert all(1.0 <= t <= 40000.0 for t in ticks)


def test_linear_ticks_are_round():
    ticks = UA.nice_raw_ticks(0.0, 9.3, "sqrt", max_ticks=6)
    assert ticks[0] == 0.0 and ticks[-1] <= 9.3
    steps = np.diff(ticks)
    assert np.allclose(steps, steps[0])


def test_format_raw():
    assert UA.format_raw(30849.0) == "30,849"
    assert UA.format_raw(3.0) == "3"
    assert UA.format_raw(0.25) == "0.25"
    assert UA.format_raw(3000000.0) == "3,000,000"
    assert UA.format_raw(3e12) == "3e12"
    # a tick inverted from a log axis lands a hair under a round value:
    # it reads like its neighbours
    assert UA.format_raw(float(np.expm1(np.log1p(1000.0)))) == "1,000"
    assert UA.format_raw(999.9999999) == "1,000"
    assert UA.format_raw(2.9999999999) == "3"


def test_axis_places_ticks_at_raw_values(qapp):
    ax = UA.UnitAxisItem("bottom")
    ax.set_rescale("log", 0.0)
    (spacing, positions), = ax.tickValues(np.log1p(1.0), np.log1p(40000.0), 420)
    raws = [float(UA.inverse(p, "log")) for p in positions]
    assert all(abs(r - round(r)) < 1e-6 for r in raws)
    strings = ax.tickStrings(positions, 1.0, spacing)
    assert strings[-1] in ("30,000", "10,000")
    ax.set_rescale("rank")
    assert ax.rescale == (None, 0.0)


def test_a_sqrt_axis_padded_below_zero_keeps_its_zero_tick(qapp):
    ax = UA.UnitAxisItem("bottom")
    ax.set_rescale("sqrt", 0.0)
    (_, positions), = ax.tickValues(-0.4, 10.0, 420)
    assert positions and positions[0] == 0.0
    assert ax.tickStrings(positions, 1.0, 1.0)[0] == "0"
    # a pan far into the negatives still leaves ticks on the positive part
    (_, positions), = ax.tickValues(-15.0, 10.0, 420)
    assert positions and positions[0] == 0.0
    # a view wholly below 0 has nothing to label, and says so quietly
    (_, positions), = ax.tickValues(-15.0, -1.0, 420)
    assert positions == []


def test_a_log_axis_zoomed_far_out_keeps_ticks(qapp):
    import warnings

    ax = UA.UnitAxisItem("left")
    ax.set_rescale("log", 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        (_, positions), = ax.tickValues(-50.0, 1500.0, 420)
        strings = ax.tickStrings(positions, 1.0, 1.0)
        UA.forward(np.array([-np.inf, -2.0]), "log")
    assert positions
    assert all(np.isfinite(positions))
    assert all(s and len(s) < 12 for s in strings)


def test_an_axis_title_gets_room_of_its_own(qapp):
    """With a fixed tick room, a shown title adds its own height: it is
    never drawn over the tick numbers; a wide tick number widens the left
    axis."""
    bottom = UA.UnitAxisItem("bottom")
    bottom.setHeight(24)
    assert bottom.maximumHeight() == 24
    bottom.setLabel("area (log scale)", **{"font-size": "10px"})
    room = bottom.label.boundingRect().height() * 0.8
    assert bottom.maximumHeight() == pytest.approx(24 + room)
    assert room > 8
    bottom.setLabel("")
    assert bottom.maximumHeight() == 24
    left = UA.UnitAxisItem("left")
    left.setWidth(42)
    left.setLabel("area", **{"font-size": "10px"})
    assert left.maximumWidth() >= 42 + left.label.boundingRect().height() * 0.8 - 0.01
    left.textWidth = 80
    left._updateWidth()
    assert left.maximumWidth() >= 80
