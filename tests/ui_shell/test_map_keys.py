"""The shared map-viewer pieces (``ui_shell/_map_keys.py``).

The rules on a patch shaped like a real one: 81 x 256 x 256 voxels at
2 / 0.5 / 0.5 µm (z / y / x), so 162 x 128 x 128 µm, at the four well sizes
the window uses (356 at its default width, 262 at 900, 396 at 1300, 188 at
its minimum):

* the plane's long side fits the square well, the other keeps its true
  aspect; XZ is z down / x across, YZ is y down / z across;
* the All-three cross keeps one scale, never drawing the median object
  under 10 px across: below that it keeps the floor and scrolls;
* the colour bar's numbers sit on the strip between its two triangles; a
  bar under 240 px keeps its ends and its mark only;
* each axis is resized on its own (nearest when enlarged, the area average
  when thinned), and a big plane is stepped through first.

Run one file at a time with ``-o addopts=""``.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from napari_epicycle.ui_shell import _map_keys as MK  # noqa: E402

SHAPE = (81, 256, 256)
SPACING = (2.0, 0.5, 0.5)
#: the median object of the synthetic patch, µm
OBJECT_UM = 8.26


@pytest.fixture(scope="module")
def qapp():
    from qtpy.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


# ------------------------------------------------------------- orientation

def test_each_plane_has_one_fixed_orientation():
    assert MK.ORIENTATION == {"xy": ("y", "x"), "xz": ("z", "x"),
                              "yz": ("y", "z")}
    shape, sp = (10, 20, 30), (3.0, 1.0, 0.5)
    assert MK.plane_extent(shape, sp, "xy") == (20.0, 15.0)
    # XZ: z down, x across
    assert MK.plane_extent(shape, sp, "xz") == (30.0, 15.0)
    # YZ: y down, z across (the annotator's side panel)
    assert MK.plane_extent(shape, sp, "yz") == (20.0, 30.0)


def test_no_voxel_size_draws_voxels_as_cubes():
    for bad in (None, (0, 1, 1), ("a", 1, 1), (1, 1)):
        assert MK.plane_extent((10, 20, 30), bad, "xz") == (10.0, 30.0)


# ------------------------------------------------------------- the fit

@pytest.mark.parametrize("well, want", [
    (356, {"xy": (356, 356), "xz": (281, 356), "yz": (356, 281)}),
    (262, {"xy": (262, 262), "xz": (207, 262), "yz": (262, 207)}),
    (396, {"xy": (396, 396), "xz": (313, 396), "yz": (396, 313)}),
    (188, {"xy": (188, 188), "xz": (149, 188), "yz": (188, 149)}),
])
def test_the_long_side_fits_the_well(well, want):
    for pass_, wh in want.items():
        w, h, s = MK.fit_well(MK.plane_extent(SHAPE, SPACING, pass_), well)
        assert (w, h) == wh, (pass_, w, h)
        assert max(w, h) == well
    # true aspect: XZ is taller than wide (162 µm of z over 128 µm of x)
    w, h, _ = MK.fit_well(MK.plane_extent(SHAPE, SPACING, "xz"), well)
    assert h > w


def test_the_scale_is_pixels_per_micrometre():
    _w, _h, s = MK.fit_well(MK.plane_extent(SHAPE, SPACING, "xy"), 356)
    assert s == pytest.approx(356 / 128.0)


# ------------------------------------------------------------- the cross

def test_the_cross_fits_at_the_default_and_at_1300():
    lay = MK.cross_layout(SHAPE, SPACING, 356, OBJECT_UM)
    assert (lay["xy_w"], lay["xy_h"], lay["side"]) == (155, 155, 197)
    assert (lay["full_w"], lay["full_h"]) == (356, 356)
    assert not lay["scroll"]
    assert lay["object_px"] >= 10.0
    lay = MK.cross_layout(SHAPE, SPACING, 396, OBJECT_UM)
    assert (lay["xy_w"], lay["side"]) == (173, 219)
    assert not lay["scroll"]


@pytest.mark.parametrize("well", [262, 188])
def test_under_the_floor_the_cross_keeps_its_scale_and_scrolls(well):
    lay = MK.cross_layout(SHAPE, SPACING, well, OBJECT_UM)
    assert lay["object_px_fit"] < 10.0          # a fit would be too small
    assert lay["s"] == pytest.approx(10.0 / OBJECT_UM)
    assert lay["object_px"] == pytest.approx(10.0)
    assert lay["scroll"]
    assert lay["full_w"] > well and lay["full_h"] > well


def test_the_cross_shares_its_axes():
    lay = MK.cross_layout(SHAPE, SPACING, 356, OBJECT_UM)
    xy, yz, xz = (lay["rects"][k] for k in ("xy", "yz", "xz"))
    assert yz[1] == xy[1] and yz[3] == xy[3]        # YZ shares y (height)
    assert xz[0] == xy[0] and xz[2] == xy[2]        # XZ shares x (width)
    assert yz[0] == xy[2] + lay["gap"] and xz[1] == xy[3] + lay["gap"]
    assert lay["quadrant"] == (yz[0], xz[1], lay["side"], lay["side"])


def test_the_object_size_is_the_recorded_diameter():
    assert MK.object_size(17, SPACING) == pytest.approx(8.5)
    # no diameter recorded: 10 pixels
    assert MK.object_size(None, SPACING) == pytest.approx(5.0)
    assert MK.object_size(0, None) == pytest.approx(10.0)


# ------------------------------------------------------------- the bar

def test_the_bar_ticks_sit_on_the_strip():
    ticks = MK.bar_ticks(356)
    assert [v for v, _x in ticks] == [-6, -3, 0, 3, 6]
    xs = [x for _v, x in ticks]
    assert xs[0] == MK.BAR_TRI
    assert xs[-1] == pytest.approx(356 - MK.BAR_TRI - 1)
    # the mark sits on its own colour, index 128 of 0..255 (a hair right
    # of the middle)
    assert xs[2] == pytest.approx(xs[0] + 128 / 255 * (xs[-1] - xs[0]))
    assert xs == sorted(xs)


@pytest.mark.parametrize("inner, values", [
    (240, [-6, -3, 0, 3, 6]), (239, [-6, 0, 6]), (202, [-6, 0, 6]),
    (262, [-6, -3, 0, 3, 6])])
def test_a_narrow_bar_keeps_its_ends_and_its_mark(inner, values):
    assert [v for v, _x in MK.bar_ticks(inner)] == values


def test_a_unit_scale_bar_for_a_later_viewer():
    ticks = MK.bar_ticks(300, MK.SCALE_UNIT)
    assert [v for v, _x in ticks] == [0, 0.25, 0.5, 0.75, 1.0]


# ------------------------------------------------------------- resizing

def test_an_enlarged_axis_is_nearest():
    a = np.arange(6, dtype=np.uint8).reshape(2, 3, 1).repeat(3, axis=2)
    out = MK.resize_axes(a, 6, 4)
    assert out.shape == (4, 6, 3)
    assert out[:, :, 0].tolist() == [[0, 0, 1, 1, 2, 2]] * 2 + \
        [[3, 3, 4, 4, 5, 5]] * 2


def test_a_thinned_axis_is_the_area_average():
    a = np.zeros((1, 4, 3), np.uint8)
    a[0, :, 0] = (0, 100, 200, 40)
    out = MK.resize_axes(a, 2, 1)
    assert out[0, :, 0].tolist() == [50, 120]
    # a non-integer thinning keeps the mean
    rng = np.random.default_rng(2)
    b = rng.integers(0, 256, (37, 101, 3)).astype(np.uint8)
    c = MK.resize_axes(b, 29, 37)
    assert abs(float(c.mean()) - float(b.mean())) < 1.0


def test_each_axis_on_its_own():
    a = np.zeros((2, 8, 3), np.uint8)
    a[:, ::2] = 200                     # stripes across
    out = MK.resize_axes(a, 4, 6)       # rows enlarged, columns thinned
    assert out.shape == (6, 4, 3)
    assert np.all(out == 100)
    assert out.flags["C_CONTIGUOUS"] and out.dtype == np.uint8


def test_a_big_plane_is_stepped_to_about_twice_the_drawn_size():
    r, c = MK.thin_steps((2048, 2048), 356, 356)
    assert 2048 // r <= 2 * 356 + 1 and 2048 // c <= 2 * 356 + 1
    assert MK.thin_steps((81, 256), 281, 356) == (1, 1)
    assert MK.thin_steps((4000, 100), 50, 300) == (7, 1)


# ------------------------------------------------------------- scale bar

def test_the_scale_bar_is_20_um_unless_it_does_not_fit():
    assert MK.scale_bar(2.78, 356) == (20, 56)
    um, px = MK.scale_bar(2.78, 60)
    assert um == 10 and px <= 30
    assert MK.scale_bar(0, 100) == (0, 0)


def test_the_crosshair_sits_on_the_plane_centre():
    assert MK.crosshair_px(0, 4, 100) == 12.5
    assert MK.crosshair_px(9, 4, 100) == 87.5


# ------------------------------------------------------------- widgets

def _render_flow(down, across, lo, hi):
    from napari_epicycle.fusion_reconstruction._prediction_preview import (
        render_flow,
    )
    return render_flow(down, across, lo, hi)


def test_the_flow_disc_is_round_and_coloured():
    disc = MK.flow_disc(_render_flow, "wheel", 32)
    assert disc.shape == (32, 32, 4)
    assert disc[0, 0, 3] == 0 and disc[16, 16, 3] == 255
    assert disc[16, 31, :3].sum() > 0                # the rim is bright


def test_the_well_centres_its_picture(qapp):
    from qtpy.QtWidgets import QWidget
    host = QWidget()
    try:
        well = MK.PlaneWell(host, bar_text="{n} µm")
        well.resize(356, 356)
        well.set_picture(np.zeros((356, 281, 3), np.uint8), 2.198)
        r = well.picture_rect()
        assert (r.x(), r.y(), r.width(), r.height()) == (37, 0, 281, 356)
        assert well.scale_bar_um() == 20
        well.set_message("Loading…")
        assert well.picture_rect().isNull() and well.message() == "Loading…"
    finally:
        host.deleteLater()


def test_the_cross_scrolls_under_the_floor(qapp):
    from qtpy.QtWidgets import QWidget
    host = QWidget()
    try:
        well = MK.PlaneWell(host, bar_text="{n} µm")
        well.resize(188, 188)
        lay = MK.cross_layout(SHAPE, SPACING, 188, OBJECT_UM)
        pics = {k: np.zeros((r[3], r[2], 3), np.uint8)
                for k, r in lay["rects"].items()}
        well.set_cross(lay, pics, (40, 128, 128), SHAPE, "z 40")
        assert well.is_scrolling()
        # the cross plus its 1 px margin for the outline
        assert well.canvas.width() == lay["full_w"] + 2 * MK.WELL_EDGE
        assert well.scroll.parent() is well and well.overlay.parent() is well
        lay2 = MK.cross_layout(SHAPE, SPACING, 356, OBJECT_UM)
        well.resize(356, 356)
        pics = {k: np.zeros((r[3], r[2], 3), np.uint8)
                for k, r in lay2["rects"].items()}
        well.set_cross(lay2, pics, (40, 128, 128), SHAPE, "z 40")
        assert not well.is_scrolling()
    finally:
        host.deleteLater()


def test_the_keys(qapp):
    from qtpy.QtWidgets import QWidget
    host = QWidget()
    try:
        lut = np.stack([np.arange(256)] * 3, axis=-1).astype(np.uint8)
        bar = MK.ProbBar(host, lut=lut, low_word="background",
                         high_word="object", mark_word="cut-off")
        bar.resize(356, MK.KEY_H)
        assert [v for v, _x in bar.ticks()] == [-6, -3, 0, 3, 6]
        bar.resize(202, MK.KEY_H)
        assert [v for v, _x in bar.ticks()] == [-6, 0, 6]
        flows = MK.FlowKey(host, render_flow=_render_flow, line="x")
        flows.resize(356, MK.KEY_H)
        assert flows.shows_swatch()
        flows.resize(262, MK.KEY_H)
        assert not flows.shows_swatch()
        ramp = MK.RampKey(host, low="low", high="high")
        ramp.set_channels([("2 green", (0, 255, 0)), ("1 red", (255, 0, 0))])
        assert ramp.channel_names() == ["2 green", "1 red"]
        for w in (bar, flows, ramp):
            assert w.height() == MK.KEY_H
            img = w.grab()                       # paints without error
            assert not img.isNull()
    finally:
        host.deleteLater()



def test_the_mark_sits_on_its_own_colour():
    """Logit 0 is drawn with colour index 128 (the map's 8-bit rule): the
    bar's cut-off mark sits at that index, not at the strip's middle."""
    assert MK.colour_index(0.0) == 128
    assert MK.colour_index(-6.0) == 0 and MK.colour_index(6.0) == 255
    for inner in (356, 202):
        span = inner - 2 * MK.BAR_TRI - 1
        mark = dict(MK.bar_ticks(inner))[0.0]
        assert mark == pytest.approx(MK.BAR_TRI + 128 / 255 * span)


def test_a_tiny_diameter_never_makes_a_huge_cross():
    lay = MK.cross_layout(SHAPE, SPACING, 356, 0.01)
    assert lay["s"] <= MK.FLOOR_MAX_PX_PER_VOXEL / 0.5 + 1e-9
    assert lay["full_w"] < 3000


def test_the_tidy_object_swatch_points_inwards():
    """At the top of a tidy object the flows point down, in: cyan there
    (Cellpose's colour of a flow pointing down)."""
    disc = MK.flow_disc(_render_flow, "object", 64)
    r, g, b, a = (int(v) for v in disc[6, 32])
    assert a == 255
    assert g > 2 * r and b > 2 * r and abs(g - b) <= 8
