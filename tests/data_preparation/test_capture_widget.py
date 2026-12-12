"""Pure, Qt-free tests for ``compose_capture_rgb``.

Deliberately does NOT construct the QDialog — Qt widget tests crash on
teardown in this repo's CI.  Only the pure reduce-to-RGB function is exercised
here, with plain numpy arrays of known values.

Run with:
    python -m pytest tests/data_preparation/test_capture_widget.py -q
"""
import numpy as np
import pytest

from napari_epicycle.data_preparation._capture_widget import (
    _nice_tick_step,
    compose_capture_rgb,
    cut_plane_quads,
    panels_to_reslice,
    plane_reslice,
    point_click_to_cursor,
    scrub_delta_to_cursor,
    volume_channel_limits,
    wheel_step,
)


def _encoded_volume(C, Z, Y, X):
    """A (C,Z,Y,X) volume whose every voxel encodes its own index, so a
    reslice's orientation can be verified voxel-by-voxel:

        value = c*1_000_000 + z*10_000 + y*100 + x
    """
    vol = np.zeros((C, Z, Y, X), dtype=np.float64)
    for c in range(C):
        for z in range(Z):
            for y in range(Y):
                for x in range(X):
                    vol[c, z, y, x] = c * 1_000_000 + z * 10_000 + y * 100 + x
    return vol


def _grad_plane(y, x, scale=1.0, offset=0.0):
    """A varying (non-constant) plane so percentile hi > lo."""
    base = np.arange(y * x, dtype=np.float32).reshape(y, x)
    return base * scale + offset


def test_4d_mip_returns_yx3_uint8():
    # (C=2, Z=3, Y=5, X=7)
    C, Z, Y, X = 2, 3, 5, 7
    data = np.zeros((C, Z, Y, X), dtype=np.uint16)
    for c in range(C):
        for z in range(Z):
            data[c, z] = _grad_plane(Y, X, scale=(c + 1)) + z
    out = compose_capture_rgb(data, z_index=0, mip=True,
                              channels_on=[True, True])
    assert out.shape == (Y, X, 3)
    assert out.dtype == np.uint8


def test_4d_single_z_slice_returns_yx3():
    C, Z, Y, X = 2, 4, 6, 8
    data = np.zeros((C, Z, Y, X), dtype=np.uint16)
    for c in range(C):
        for z in range(Z):
            data[c, z] = _grad_plane(Y, X, scale=(c + 1)) + z * 3
    out = compose_capture_rgb(data, z_index=2, mip=False,
                              channels_on=[True, True])
    assert out.shape == (Y, X, 3)
    assert out.dtype == np.uint8


def test_z_index_out_of_range_is_clamped():
    C, Z, Y, X = 1, 3, 4, 4
    data = np.zeros((C, Z, Y, X), dtype=np.uint16)
    for z in range(Z):
        data[0, z] = _grad_plane(Y, X) + z
    # Far out-of-range indices must not raise and must clamp into [0, Z-1].
    hi = compose_capture_rgb(data, z_index=999, mip=False, channels_on=[True])
    lo = compose_capture_rgb(data, z_index=-999, mip=False, channels_on=[True])
    assert hi.shape == (Y, X, 3)
    assert lo.shape == (Y, X, 3)
    # z=999 clamps to last slice, z=-999 clamps to first slice -> differ.
    top = compose_capture_rgb(data, z_index=Z - 1, mip=False,
                              channels_on=[True])
    bot = compose_capture_rgb(data, z_index=0, mip=False, channels_on=[True])
    assert np.array_equal(hi, top)
    assert np.array_equal(lo, bot)


def test_3d_input_promoted_to_grayscale():
    # (Z=3, Y=5, X=5) single-channel -> grayscale RGB (R == G == B).
    Z, Y, X = 3, 5, 5
    data = np.zeros((Z, Y, X), dtype=np.uint16)
    for z in range(Z):
        data[z] = _grad_plane(Y, X) + z
    out = compose_capture_rgb(data, z_index=0, mip=True, channels_on=[True])
    assert out.shape == (Y, X, 3)
    assert np.array_equal(out[..., 0], out[..., 1])
    assert np.array_equal(out[..., 1], out[..., 2])
    # Grayscale of a varying plane must be visible (not all black).
    assert out.max() > 0


def test_all_channels_off_is_black():
    C, Z, Y, X = 3, 2, 4, 4
    data = (np.arange(C * Z * Y * X, dtype=np.uint16)
            .reshape(C, Z, Y, X))
    out = compose_capture_rgb(data, z_index=0, mip=True,
                              channels_on=[False, False, False])
    assert out.shape == (Y, X, 3)
    assert out.dtype == np.uint8
    assert np.all(out == 0)


def test_single_active_channel_among_many_is_visible():
    # 3 channels, only channel 0 has (varying) signal and is on.
    C, Z, Y, X = 3, 2, 6, 6
    data = np.zeros((C, Z, Y, X), dtype=np.uint16)
    data[0, 0] = _grad_plane(Y, X, scale=4.0) + 10  # varying signal
    data[0, 1] = _grad_plane(Y, X, scale=4.0) + 20
    out = compose_capture_rgb(data, z_index=0, mip=True,
                              channels_on=[True, False, False])
    assert out.shape == (Y, X, 3)
    # Must render visible content, not an empty/black image.
    assert out.max() > 0
    # Signal maps to the red plane; green/blue stay dark.
    assert out[..., 0].max() > 0
    assert out[..., 1].max() == 0
    assert out[..., 2].max() == 0


# --------------------------------------------------------------------------- #
# volume_channel_limits — per-channel bounds computed over the WHOLE volume.
# --------------------------------------------------------------------------- #
def test_volume_channel_limits_one_per_channel_gradient():
    # (C=3, Z=4, Y=5, X=6) — each channel a distinct varying gradient.
    C, Z, Y, X = 3, 4, 5, 6
    data = np.zeros((C, Z, Y, X), dtype=np.float32)
    for c in range(C):
        for z in range(Z):
            data[c, z] = _grad_plane(Y, X, scale=(c + 1)) + z * 7.0

    limits = volume_channel_limits(data)
    assert isinstance(limits, list)
    assert len(limits) == C  # exactly one (lo, hi) per channel
    for (lo, hi) in limits:
        # A varying (gradient) volume must give a real, non-degenerate range.
        assert hi > lo


def test_volume_channel_limits_constant_volume_guard():
    # A perfectly constant channel -> percentile lo == hi -> guard to (lo, lo+1).
    C, Z, Y, X = 2, 3, 4, 4
    data = np.full((C, Z, Y, X), 42.0, dtype=np.float32)
    limits = volume_channel_limits(data)
    assert len(limits) == C
    for (lo, hi) in limits:
        # Guard must keep hi strictly above lo so downstream normalize is safe.
        assert hi > lo
        assert lo == 42.0
        assert hi == 43.0


def test_volume_channel_limits_promotes_3d_single_channel():
    # (Z, Y, X) -> promoted to C=1 -> exactly one (lo, hi).
    Z, Y, X = 3, 5, 5
    data = np.zeros((Z, Y, X), dtype=np.float32)
    for z in range(Z):
        data[z] = _grad_plane(Y, X) + z
    limits = volume_channel_limits(data)
    assert len(limits) == 1
    lo, hi = limits[0]
    assert hi > lo


# --------------------------------------------------------------------------- #
# Global (fixed-limits) normalization — the "saturated Z-ends" regression fix.
# --------------------------------------------------------------------------- #
def test_global_limits_darken_low_signal_slice():
    """A low-signal slice should render MUCH darker under volume-global limits
    than under per-slice percentile normalization.

    Volume: one bright middle slice (values up to 1000) and two low-signal
    slices (values <= 10, but still a gradient so per-slice percentiles are
    non-degenerate).  Per-slice norm stretches the low slice's tiny gradient to
    full brightness; global norm scales it against the whole-volume range so it
    stays near-black.
    """
    C, Z, Y, X = 1, 3, 8, 8
    data = np.zeros((C, Z, Y, X), dtype=np.float32)
    # Low-signal Z-ends: small gradient in [0, 10].
    data[0, 0] = np.linspace(0.0, 10.0, Y * X).reshape(Y, X)
    data[0, 2] = np.linspace(0.0, 10.0, Y * X).reshape(Y, X)
    # Bright middle slice: gradient up to 1000.
    data[0, 1] = np.linspace(0.0, 1000.0, Y * X).reshape(Y, X)

    limits = volume_channel_limits(data)

    # Render the LOW-signal slice (z=0) both ways.
    per_slice = compose_capture_rgb(data, z_index=0, mip=False,
                                    channels_on=[True])
    global_norm = compose_capture_rgb(data, z_index=0, mip=False,
                                      channels_on=[True], limits=limits)

    # Per-slice stretch makes the low slice bright; global keeps it dark.
    assert per_slice.mean() > 0
    assert global_norm.mean() < per_slice.mean() * 0.5
    # And absolutely dark, not merely relatively.
    assert global_norm.mean() < 20.0  # << 255


def test_limits_none_matches_legacy_per_slice_path():
    # Back-compat: limits omitted -> identical to explicit per-slice call.
    C, Z, Y, X = 2, 3, 5, 7
    data = np.zeros((C, Z, Y, X), dtype=np.uint16)
    for c in range(C):
        for z in range(Z):
            data[c, z] = _grad_plane(Y, X, scale=(c + 1)) + z
    a = compose_capture_rgb(data, z_index=1, mip=False,
                            channels_on=[True, True])
    b = compose_capture_rgb(data, z_index=1, mip=False,
                            channels_on=[True, True], limits=None)
    assert np.array_equal(a, b)


# --------------------------------------------------------------------------- #
# Reslice orientation — XZ / YZ planes fed through compose_capture_rgb.
# --------------------------------------------------------------------------- #
def test_reslice_xz_plane_orientation():
    """An XZ reslice (plane at fixed y) fed as (C, 1, Z, X) must compose to a
    (Z, X, 3) image — Z rows, X cols — the orientation the dialog draws."""
    C, Z, Y, X = 1, 4, 5, 6
    data = np.zeros((C, Z, Y, X), dtype=np.float32)
    for z in range(Z):
        for y in range(Y):
            for x in range(X):
                data[0, z, y, x] = z * 100.0 + y * 10.0 + x

    y0 = 2
    xz_plane = data[:, :, y0, :]        # (C, Z, X)
    xz_vol = xz_plane[:, None, :, :]    # (C, 1, Z, X)
    out = compose_capture_rgb(xz_vol, z_index=0, mip=False, channels_on=[True])
    assert out.shape == (Z, X, 3)       # rows = Z, cols = X


def test_reslice_yz_plane_orientation():
    """A YZ reslice (plane at fixed x) is SAGITTAL -> (C, Y, Z); fed through
    compose it yields a (Y, Z, 3) image — Y rows, Z cols."""
    C, Z, Y, X = 1, 4, 5, 6
    data = np.zeros((C, Z, Y, X), dtype=np.float32)
    for z in range(Z):
        for y in range(Y):
            for x in range(X):
                data[0, z, y, x] = z * 100.0 + y * 10.0 + x

    x0 = 3
    yz = plane_reslice(data, "YZ", x0)  # (C, Y, Z) — sagittal transpose
    assert yz.shape == (C, Y, Z)
    yz_vol = yz[:, None, :, :]          # (C, 1, Y, Z)
    out = compose_capture_rgb(yz_vol, z_index=0, mip=False, channels_on=[True])
    assert out.shape == (Y, Z, 3)       # rows = Y, cols = Z


# --------------------------------------------------------------------------- #
# plane_reslice — the ground-truth reslice contract (per panel).
# --------------------------------------------------------------------------- #
def test_plane_reslice_shapes_per_panel():
    """Each panel returns (C, H, W) with H = the ROW axis (never transposed)."""
    C, Z, Y, X = 2, 4, 5, 6
    vol = _encoded_volume(C, Z, Y, X)
    assert plane_reslice(vol, "XY", 0).shape == (C, Y, X)   # rows=Y cols=X
    assert plane_reslice(vol, "XZ", 0).shape == (C, Z, X)   # rows=Z cols=X
    assert plane_reslice(vol, "YZ", 0).shape == (C, Y, Z)   # rows=Y cols=Z (sagittal)


def test_plane_reslice_xy_values_match_source():
    """XY at z=idx -> vol[:, idx]; [c, y, x] == vol[c, idx, y, x]."""
    C, Z, Y, X = 2, 4, 5, 6
    vol = _encoded_volume(C, Z, Y, X)
    idx = 2
    out = plane_reslice(vol, "XY", idx)          # (C, Y, X)
    for c in range(C):
        for y in range(Y):
            for x in range(X):
                assert out[c, y, x] == vol[c, idx, y, x]


def test_plane_reslice_xz_values_match_source():
    """XZ at y=idx -> vol[:, :, idx, :]; [c, z, x] == vol[c, z, idx, x].

    Verifies the row axis is Z (not transposed to X)."""
    C, Z, Y, X = 2, 4, 5, 6
    vol = _encoded_volume(C, Z, Y, X)
    idx = 3
    out = plane_reslice(vol, "XZ", idx)          # (C, Z, X)
    for c in range(C):
        for z in range(Z):
            for x in range(X):
                assert out[c, z, x] == vol[c, z, idx, x]


def test_plane_reslice_yz_values_match_source():
    """YZ at x=idx is sagittal -> (C, Y, Z); [c, y, z] == vol[c, z, y, idx].

    Verifies the sagittal transpose: rows=Y, cols=Z (not the old rows=Z)."""
    C, Z, Y, X = 2, 4, 5, 6
    vol = _encoded_volume(C, Z, Y, X)
    idx = 4
    out = plane_reslice(vol, "YZ", idx)          # (C, Y, Z)
    assert out.shape == (C, Y, Z)
    for c in range(C):
        for y in range(Y):
            for z in range(Z):
                assert out[c, y, z] == vol[c, z, y, idx]


def test_plane_reslice_promotes_3d_to_single_channel():
    """A bare (Z, Y, X) input is promoted to (1, Z, Y, X) before reslicing."""
    Z, Y, X = 3, 5, 6
    vol3d = _encoded_volume(1, Z, Y, X)[0]       # (Z, Y, X)
    out = plane_reslice(vol3d, "XZ", 1)          # (1, Z, X)
    assert out.shape == (1, Z, X)
    for z in range(Z):
        for x in range(X):
            assert out[0, z, x] == vol3d[z, 1, x]


def test_plane_reslice_index_clamped_at_edges():
    """Out-of-range indices clamp into the panel's slice axis."""
    C, Z, Y, X = 1, 4, 5, 6
    vol = _encoded_volume(C, Z, Y, X)
    # XY slice axis is Z (0..Z-1).
    assert np.array_equal(plane_reslice(vol, "XY", 999), vol[:, Z - 1])
    assert np.array_equal(plane_reslice(vol, "XY", -999), vol[:, 0])
    # XZ slice axis is Y (0..Y-1).
    assert np.array_equal(plane_reslice(vol, "XZ", 999), vol[:, :, Y - 1, :])
    # YZ slice axis is X (0..X-1); sagittal -> transpose last two axes to (C,Y,Z).
    assert np.array_equal(
        plane_reslice(vol, "YZ", 999), vol[:, :, :, X - 1].transpose(0, 2, 1))


def test_plane_reslice_unknown_panel_raises():
    vol = _encoded_volume(1, 2, 3, 4)
    with pytest.raises(ValueError):
        plane_reslice(vol, "ZZ", 0)


# --------------------------------------------------------------------------- #
# panels_to_reslice — CW2 per-panel redraw decision (XY<-z, XZ<-y, YZ<-x).
# --------------------------------------------------------------------------- #
def test_panels_to_reslice_none_prev_returns_all():
    # initial load / content change / forced redraw -> every panel.
    assert panels_to_reslice(None, (1, 2, 3)) == {"XY", "XZ", "YZ"}


def test_panels_to_reslice_z_change_only_xy():
    # a wheel over XY moves z only -> only XY's image needs a re-fetch.
    assert panels_to_reslice((5, 5, 5), (6, 5, 5)) == {"XY"}


def test_panels_to_reslice_y_change_only_xz():
    assert panels_to_reslice((5, 5, 5), (5, 6, 5)) == {"XZ"}


def test_panels_to_reslice_x_change_only_yz():
    assert panels_to_reslice((5, 5, 5), (5, 5, 6)) == {"YZ"}


def test_panels_to_reslice_no_change_returns_empty():
    # the throttle can fire with an unchanged cursor -> nothing to reslice.
    assert panels_to_reslice((5, 5, 5), (5, 5, 5)) == set()


def test_panels_to_reslice_two_axis_scrub_returns_two():
    # a scrub drag moves both in-plane axes of a panel at once.
    assert panels_to_reslice((5, 5, 5), (5, 6, 7)) == {"XZ", "YZ"}


def test_panels_to_reslice_all_axes_change_returns_all():
    assert panels_to_reslice((1, 1, 1), (2, 2, 2)) == {"XY", "XZ", "YZ"}


def test_panels_to_reslice_matches_panel_slice_axis_mapping():
    # Guard the mapping against _panel_slice_index drift: bumping ONE axis must
    # flag exactly the panel that indexes on it.
    base = (4, 4, 4)
    assert panels_to_reslice(base, (5, 4, 4)) == {"XY"}   # z -> XY
    assert panels_to_reslice(base, (4, 5, 4)) == {"XZ"}   # y -> XZ
    assert panels_to_reslice(base, (4, 4, 5)) == {"YZ"}   # x -> YZ


# --------------------------------------------------------------------------- #
# point_click_to_cursor — the click -> cursor mapping (per panel).
# --------------------------------------------------------------------------- #
# shape is (Z, Y, X); cursor is [z, y, x].
def test_point_click_xy_maps_col_to_x_row_to_y():
    shape = (10, 20, 30)   # Z, Y, X
    cur = [5, 5, 5]
    # click at (row=7, col=13) -> y=7, x=13, z unchanged.
    out = point_click_to_cursor("XY", row=7, col=13, shape=shape, cursor=cur)
    assert out == [5, 7, 13]


def test_point_click_xz_maps_col_to_x_row_to_z():
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    # rows=Z, cols=X -> row=8 -> z=8, col=14 -> x=14, y unchanged.
    out = point_click_to_cursor("XZ", row=8, col=14, shape=shape, cursor=cur)
    assert out == [8, 5, 14]


def test_point_click_yz_maps_col_to_z_row_to_y():
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    # Sagittal YZ: rows=Y, cols=Z -> row=9 -> y=9, col=8 -> z=8, x unchanged.
    out = point_click_to_cursor("YZ", row=9, col=8, shape=shape, cursor=cur)
    assert out == [8, 9, 5]


def test_point_click_row_is_the_vertical_data_axis():
    """The ROW coord must land on the vertical data axis of each panel:
    Y for XY and YZ (sagittal), Z for XZ (never the horizontal axis)."""
    shape = (10, 20, 30)
    base = [1, 2, 3]
    # XY: row -> y (index 1).
    assert point_click_to_cursor("XY", 7, 0, shape, base)[1] == 7
    # XZ: row -> z (index 0).
    assert point_click_to_cursor("XZ", 7, 0, shape, base)[0] == 7
    # YZ (sagittal): row -> y (index 1).
    assert point_click_to_cursor("YZ", 7, 0, shape, base)[1] == 7


def test_point_click_clamps_beyond_bounds_per_panel():
    shape = (10, 20, 30)   # Z, Y, X
    cur = [5, 5, 5]
    # XY: huge col/row clamp to X-1 / Y-1; negatives clamp to 0.
    out = point_click_to_cursor("XY", row=999, col=999, shape=shape, cursor=cur)
    assert out == [5, 19, 29]
    out = point_click_to_cursor("XY", row=-999, col=-999, shape=shape, cursor=cur)
    assert out == [5, 0, 0]
    # XZ: row clamps to Z-1, col to X-1.
    out = point_click_to_cursor("XZ", row=999, col=999, shape=shape, cursor=cur)
    assert out == [9, 5, 29]
    # YZ (sagittal): row clamps to Y-1, col to Z-1.
    out = point_click_to_cursor("YZ", row=999, col=999, shape=shape, cursor=cur)
    assert out == [9, 19, 5]


def test_point_click_does_not_mutate_input_cursor():
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    out = point_click_to_cursor("XY", 7, 13, shape, cur)
    assert cur == [5, 5, 5]   # original untouched
    assert out is not cur


def test_point_click_leaves_slice_axis_unchanged_per_panel():
    """Clicking within a panel never moves that panel's own slice axis."""
    shape = (10, 20, 30)
    cur = [4, 6, 8]
    assert point_click_to_cursor("XY", 1, 1, shape, cur)[0] == 4  # z fixed
    assert point_click_to_cursor("XZ", 1, 1, shape, cur)[1] == 6  # y fixed
    assert point_click_to_cursor("YZ", 1, 1, shape, cur)[2] == 8  # x fixed


def test_point_click_round_trips_with_plane_reslice():
    """A click that decodes to (row, col) via plane_reslice's orientation must
    map back to the very voxel value shown at that pixel — proving the display
    and click seams share ONE orientation decision (no half-applied flip)."""
    C, Z, Y, X = 1, 6, 7, 8
    vol = _encoded_volume(C, Z, Y, X)
    cursor = [3, 3, 3]
    # In the XZ panel (rows=Z, cols=X) at slice y=cursor.y, click pixel
    # (row=4, col=5).  That pixel shows vol[0, z=4, y=3, x=5].
    xz = plane_reslice(vol, "XZ", cursor[1])       # (C, Z, X)
    shown = xz[0, 4, 5]
    new = point_click_to_cursor("XZ", row=4, col=5, shape=(Z, Y, X), cursor=cursor)
    z, y, x = new
    assert vol[0, z, y, x] == shown                # z=4, y=3 (unchanged), x=5
    assert (z, y, x) == (4, 3, 5)


def test_point_click_round_trips_with_plane_reslice_yz():
    """Same round-trip for the SAGITTAL YZ panel (rows=Y, cols=Z) — proving the
    transpose is applied consistently in the display AND the click seams (a
    half-applied transpose would be a silent wrong-voxel)."""
    C, Z, Y, X = 1, 6, 7, 8
    vol = _encoded_volume(C, Z, Y, X)
    cursor = [3, 3, 3]
    # In the YZ panel (rows=Y, cols=Z) at slice x=cursor.x, click pixel
    # (row=4, col=5).  That pixel shows vol[0, z=5, y=4, x=3]  (row->Y, col->Z).
    yz = plane_reslice(vol, "YZ", cursor[2])       # (C, Y, Z)
    shown = yz[0, 4, 5]                            # [row=4=Y, col=5=Z]
    new = point_click_to_cursor("YZ", row=4, col=5, shape=(Z, Y, X), cursor=cursor)
    z, y, x = new
    assert vol[0, z, y, x] == shown               # z=5 (col), y=4 (row), x=3
    assert (z, y, x) == (5, 4, 3)


def test_point_click_unknown_panel_raises():
    with pytest.raises(ValueError):
        point_click_to_cursor("ZZ", 1, 1, (2, 3, 4), [0, 0, 0])


# --------------------------------------------------------------------------- #
# scrub_delta_to_cursor — Scrub-mode drag mapping, per panel.
#
# CONVENTION (must match the runtime — a pixel-y-down test would bake a
# compensating sign and hide a Z double-flip): d_data = (dx, dy) is ALREADY in
# FLIPPED DATA-SPACE — dx = change along the panel's COLUMN data-axis, dy =
# change along its ROW data-axis, with screen-down = +row = +dy and
# screen-right = +col = +dx (the camera flip is applied UPSTREAM by the
# panel transform).  The seam applies routing only, sign = +identity.
# shape is (Z, Y, X); cursor is [z, y, x].
# --------------------------------------------------------------------------- #
def test_scrub_xy_dx_steps_x_dy_steps_y():
    shape = (10, 20, 30)   # Z, Y, X
    cur = [5, 5, 5]
    out = scrub_delta_to_cursor("XY", (3, 4), cur, shape)
    assert out == [5, 9, 8]        # x += 3 -> 8, y += 4 -> 9, z unchanged


def test_scrub_yz_dx_steps_z_dy_steps_y():
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    # Sagittal YZ: dx -> Z (col), dy -> Y (row).
    out = scrub_delta_to_cursor("YZ", (3, 4), cur, shape)
    assert out == [8, 9, 5]        # z += 3 -> 8, y += 4 -> 9, x unchanged


def test_scrub_xz_dx_steps_x_dy_steps_z():
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    out = scrub_delta_to_cursor("XZ", (3, 4), cur, shape)
    assert out == [9, 5, 8]        # x += 3 -> 8, z += 4 -> 9, y unchanged


def test_scrub_sign_per_panel():
    """Net-on-screen sign check (+identity, no re-flip):
    +dy (screen-down) increases Z (XZ) and Y (XY, YZ-sagittal);
    +dx (screen-right) increases X (XY, XZ) and Z (YZ-sagittal)."""
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    # +dy (screen-down):
    assert scrub_delta_to_cursor("XZ", (0, 2), cur, shape)[0] == 7   # z+2
    assert scrub_delta_to_cursor("XY", (0, 2), cur, shape)[1] == 7   # y+2
    assert scrub_delta_to_cursor("YZ", (0, 2), cur, shape)[1] == 7   # y+2 (row=Y)
    # +dx (screen-right):
    assert scrub_delta_to_cursor("XY", (2, 0), cur, shape)[2] == 7   # x+2
    assert scrub_delta_to_cursor("XZ", (2, 0), cur, shape)[2] == 7   # x+2
    assert scrub_delta_to_cursor("YZ", (2, 0), cur, shape)[0] == 7   # z+2 (col=Z)


def test_scrub_negative_delta_decreases():
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    out = scrub_delta_to_cursor("XY", (-2, -3), cur, shape)
    assert out == [5, 2, 3]        # x -2 -> 3, y -3 -> 2


def test_scrub_diagonal_steps_both_inplane_axes():
    """A diagonal drag moves BOTH in-plane axes at once (dx and dy)."""
    shape = (10, 20, 30)   # Z max 9, Y max 19, X max 29
    cur = [4, 4, 4]
    # XZ: dx -> X, dy -> Z, both move, Y stays (no clamping here).
    out = scrub_delta_to_cursor("XZ", (5, 3), cur, shape)
    assert out == [7, 4, 9]        # z 4+3=7, x 4+5=9, y unchanged


def test_scrub_clamps_each_axis_at_edges():
    shape = (10, 20, 30)   # Z max 9, Y max 19, X max 29
    cur = [5, 5, 5]
    # Large positive -> clamp to max on both axes.
    out = scrub_delta_to_cursor("YZ", (999, 999), cur, shape)
    assert out == [9, 19, 5]        # y->19, z->9, x fixed
    # Large negative -> clamp to 0.
    out = scrub_delta_to_cursor("YZ", (-999, -999), cur, shape)
    assert out == [0, 0, 5]


def test_scrub_rounds_fractional_delta():
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    out = scrub_delta_to_cursor("XY", (2.6, -1.4), cur, shape)
    assert out == [5, 4, 8]        # dx 2.6->3 (x=8), dy -1.4->-1 (y=4)


def test_scrub_does_not_mutate_input_cursor():
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    out = scrub_delta_to_cursor("XY", (3, 4), cur, shape)
    assert cur == [5, 5, 5]
    assert out is not cur


def test_scrub_unknown_panel_raises():
    with pytest.raises(ValueError):
        scrub_delta_to_cursor("ZZ", (1, 1), [0, 0, 0], (2, 3, 4))


# --------------------------------------------------------------------------- #
# wheel_step — wheel steps a panel's OWN slice axis, per panel.
# shape is (Z, Y, X); XY->Z, XZ->Y, YZ->X.
# --------------------------------------------------------------------------- #
def test_wheel_xy_steps_z():
    shape = (10, 20, 30)
    assert wheel_step("XY", +1, [5, 5, 5], shape) == [6, 5, 5]
    assert wheel_step("XY", -1, [5, 5, 5], shape) == [4, 5, 5]


def test_wheel_xz_steps_y():
    shape = (10, 20, 30)
    assert wheel_step("XZ", +1, [5, 5, 5], shape) == [5, 6, 5]
    assert wheel_step("XZ", -1, [5, 5, 5], shape) == [5, 4, 5]


def test_wheel_yz_steps_x():
    shape = (10, 20, 30)
    assert wheel_step("YZ", +1, [5, 5, 5], shape) == [5, 5, 6]
    assert wheel_step("YZ", -1, [5, 5, 5], shape) == [5, 5, 4]


def test_wheel_direction_sign_is_one_voxel_per_notch():
    """Any positive direction steps +1, any negative steps -1 (one voxel per
    wheel notch, regardless of the raw delta magnitude)."""
    shape = (10, 20, 30)
    assert wheel_step("XY", 5.0, [5, 5, 5], shape) == [6, 5, 5]
    assert wheel_step("XY", -0.3, [5, 5, 5], shape) == [4, 5, 5]
    assert wheel_step("XY", 0, [5, 5, 5], shape) == [5, 5, 5]   # no move


def test_wheel_clamps_at_slice_axis_edges():
    shape = (10, 20, 30)   # Z max 9
    # At top of Z, wheeling up clamps.
    assert wheel_step("XY", +1, [9, 5, 5], shape) == [9, 5, 5]
    # At bottom, wheeling down clamps.
    assert wheel_step("XY", -1, [0, 5, 5], shape) == [0, 5, 5]
    # YZ slice axis is X (max 29).
    assert wheel_step("YZ", +1, [5, 5, 29], shape) == [5, 5, 29]


def test_wheel_does_not_mutate_input_cursor():
    shape = (10, 20, 30)
    cur = [5, 5, 5]
    out = wheel_step("XY", +1, cur, shape)
    assert cur == [5, 5, 5]
    assert out is not cur


def test_wheel_unknown_panel_raises():
    with pytest.raises(ValueError):
        wheel_step("ZZ", +1, [0, 0, 0], (2, 3, 4))


# --------------------------------------------------------------------------- #
# _nice_tick_step — finer, fixed-nice-step axis ticks (~6-8 majors).
# --------------------------------------------------------------------------- #
def test_nice_tick_step_gives_finer_ticks():
    # A 0-128 axis -> step 20 -> ticks 0,20,..,120 (7 majors), NOT 0/50/100.
    assert _nice_tick_step(128) == 20.0
    # A 0-143 axis (Z) -> also 20 -> 0,20,..,140 (8 majors).
    assert _nice_tick_step(143) == 20.0
    # Count the majors for a 0-128 range at step 20.
    step = _nice_tick_step(128)
    n = int(128 // step) + 1
    assert 6 <= n <= 8


def test_nice_tick_step_scales_and_guards():
    assert _nice_tick_step(1000) == 200.0        # 0,200,..,1000 (6 majors)
    assert _nice_tick_step(10) == 2.0            # 0,2,..,10
    # Degenerate / bad spans never divide-by-zero or return <= 0.
    assert _nice_tick_step(0) > 0
    assert _nice_tick_step(-5) > 0
    assert _nice_tick_step(float("nan")) > 0


# --------------------------------------------------------------------------- #
# cut_plane_quads — the 3 3-D cut-plane quads in the Volume's (x,y,z) frame.
# cursor is [z, y, x]; shape is (Z, Y, X).  Vertices are (x, y, z).
# --------------------------------------------------------------------------- #
def test_cut_plane_quads_shapes_and_panels():
    quads = cut_plane_quads([5, 6, 7], (10, 20, 30))
    assert set(quads) == {"XY", "XZ", "YZ"}
    for panel in ("XY", "XZ", "YZ"):
        assert quads[panel].shape == (4, 3)


def test_cut_plane_xy_is_perp_z_at_z_plus_half_and_spans_xy():
    # XY-cut ⟂ Z at z+0.5, spanning x in [0,X], y in [0,Y].
    Z, Y, X = 10, 20, 30
    q = cut_plane_quads([5, 6, 7], (Z, Y, X))["XY"]
    # All four corners share the same z = z + 0.5.
    assert np.allclose(q[:, 2], 5 + 0.5)
    # x spans 0..X, y spans 0..Y.
    assert q[:, 0].min() == 0.0 and q[:, 0].max() == X
    assert q[:, 1].min() == 0.0 and q[:, 1].max() == Y


def test_cut_plane_xz_is_perp_y_at_y_plus_half_and_spans_xz():
    # XZ-cut ⟂ Y at y+0.5, spanning x in [0,X], z in [0,Z].
    Z, Y, X = 10, 20, 30
    q = cut_plane_quads([5, 6, 7], (Z, Y, X))["XZ"]
    assert np.allclose(q[:, 1], 6 + 0.5)          # constant y = y+0.5
    assert q[:, 0].min() == 0.0 and q[:, 0].max() == X   # x span
    assert q[:, 2].min() == 0.0 and q[:, 2].max() == Z   # z span


def test_cut_plane_yz_is_perp_x_at_x_plus_half_and_spans_yz():
    # YZ-cut ⟂ X at x+0.5, spanning y in [0,Y], z in [0,Z].
    Z, Y, X = 10, 20, 30
    q = cut_plane_quads([5, 6, 7], (Z, Y, X))["YZ"]
    assert np.allclose(q[:, 0], 7 + 0.5)          # constant x = x+0.5
    assert q[:, 1].min() == 0.0 and q[:, 1].max() == Y   # y span
    assert q[:, 2].min() == 0.0 and q[:, 2].max() == Z   # z span


def test_cut_plane_quads_track_cursor():
    # Moving the cursor moves the perpendicular offset (the +0.5 centring).
    a = cut_plane_quads([2, 2, 2], (10, 10, 10))
    b = cut_plane_quads([8, 2, 2], (10, 10, 10))
    assert np.allclose(a["XY"][:, 2], 2.5)
    assert np.allclose(b["XY"][:, 2], 8.5)        # XY (⟂ Z) followed z


def test_cut_plane_quads_are_float32():
    q = cut_plane_quads([1, 1, 1], (4, 5, 6))
    for panel in q:
        assert q[panel].dtype == np.float32


# --------------------------------------------------------------------------- #
# The ortho panels keep the patch's physical proportions.
#
# Each panel's camera locks its aspect to the voxel size, so a side view shows
# Z at its true scale against X or Y (the panel letterboxes instead of
# stretching the image to fill).  Measured on vispy's own camera maths; no GL
# context is needed for a bare ViewBox.
# --------------------------------------------------------------------------- #

# (Z, Y, X) of the tour's patch, and the panel's (H, W) in voxels.
_ZYX = (124, 240, 240)
_PANEL_HW = {"XY": (240, 240), "XZ": (124, 240), "YZ": (240, 124)}


def _drawn_h_over_w(panel, voxel_size, box=(276, 243)):
    pytest.importorskip("vispy")
    from vispy.scene.widgets import ViewBox

    from napari_epicycle.data_preparation._capture_widget import (
        make_ortho_camera,
    )
    vb = ViewBox()
    vb.size = box
    cam = make_ortho_camera(panel, voxel_size)
    vb.camera = cam
    H, W = _PANEL_HW[panel]
    cam.rect = (0, 0, W, H)
    p0 = cam.transform.map([0, 0])[:2]
    p1 = cam.transform.map([W, H])[:2]
    return abs(p1[1] - p0[1]) / abs(p1[0] - p0[0])


@pytest.mark.parametrize("box", [(276, 243), (500, 200), (180, 420)])
def test_xz_panel_draws_z_at_its_physical_scale(box):
    got = _drawn_h_over_w("XZ", (2.0, 0.5, 0.5), box)
    want = (124 * 2.0) / (240 * 0.5)
    assert got == pytest.approx(want, rel=0.02)


def test_yz_panel_draws_z_at_its_physical_scale():
    got = _drawn_h_over_w("YZ", (2.0, 0.5, 0.5))
    want = (240 * 0.5) / (124 * 2.0)
    assert got == pytest.approx(want, rel=0.02)


def test_xy_panel_is_square_for_a_square_patch():
    assert _drawn_h_over_w("XY", (2.0, 0.5, 0.5)) == pytest.approx(1.0, rel=0.02)


def test_no_spacing_draws_voxels_as_squares():
    assert _drawn_h_over_w("XZ", None) == pytest.approx(124 / 240, rel=0.02)
    assert _drawn_h_over_w("YZ", None) == pytest.approx(240 / 124, rel=0.02)
    assert _drawn_h_over_w("XY", None) == pytest.approx(1.0, rel=0.02)


def test_the_camera_is_flipped_so_row_zero_is_at_the_top():
    pytest.importorskip("vispy")
    from napari_epicycle.data_preparation._capture_widget import (
        make_ortho_camera,
    )
    assert tuple(make_ortho_camera("XY", None).flip)[:2] == (False, True)



# --------------------------------------------------------------------------- #
# A click belongs to the panel whose plot area contains it.
#
# A wheel-zoomed panel's image extends past its own plot area (the canvas
# clips it), so mapping the click into each image alone let a zoomed XY panel
# claim a click made inside XZ.  The pick checks the plot area first.
# --------------------------------------------------------------------------- #

class _FakeNode:
    def __init__(self, transform, size=None):
        self._tr = transform
        self.size = size

    def get_transform(self, map_from="canvas", map_to="visual"):
        assert (map_from, map_to) == ("canvas", "visual")
        return self._tr


def _two_panel_scene():
    pytest.importorskip("vispy")
    from vispy.visuals.transforms import STTransform
    # XY's plot area: canvas (0..200, 0..200); XZ's: canvas (0..200, 220..420).
    views = {
        "XY": _FakeNode(STTransform(translate=(0, 0)), size=(200, 200)),
        "XZ": _FakeNode(STTransform(translate=(0, -220)), size=(200, 200)),
    }
    # XY zoomed 4x on its centre: its image reaches far below its plot area.
    # XZ framed whole: 240 x 124 voxels over its 200 x 200 area.
    images = {
        "XY": _FakeNode(STTransform(scale=(0.25, 0.25), translate=(95, 95))),
        "XZ": _FakeNode(STTransform(scale=(1.2, 0.62), translate=(0, -136.4))),
    }
    hw = {"XY": (240, 240), "XZ": (124, 240), "YZ": (240, 124)}
    return views, images, hw


def test_a_click_in_xz_goes_to_xz_while_xy_is_zoomed():
    from napari_epicycle.data_preparation._capture_widget import (
        pick_ortho_panel,
    )
    views, images, hw = _two_panel_scene()
    hit = pick_ortho_panel((100.0, 300.0), views, images, hw)
    assert hit is not None and hit[0] == "XZ", hit
    panel, row, col = hit
    assert (row, col) == (int(80 * 0.62), int(100 * 1.2))


def test_a_click_in_xy_still_goes_to_xy():
    from napari_epicycle.data_preparation._capture_widget import (
        pick_ortho_panel,
    )
    views, images, hw = _two_panel_scene()
    hit = pick_ortho_panel((100.0, 100.0), views, images, hw)
    assert hit == ("XY", 120, 120)


def test_a_click_in_the_gap_between_panels_is_nobodys():
    from napari_epicycle.data_preparation._capture_widget import (
        pick_ortho_panel,
    )
    views, images, hw = _two_panel_scene()
    assert pick_ortho_panel((100.0, 210.0), views, images, hw) is None



# --------------------------------------------------------------------------- #
# The real ortho grid, laid out without a GL context (vispy solves its grid
# layout at draw time; the tests solve it by hand).  Shared by the axis and
# the cell-size tests below.
# --------------------------------------------------------------------------- #

def _solve(widget):
    from vispy.scene.widgets import Grid
    if isinstance(widget, Grid):
        widget._update_child_widget_dim()
    kids = list(getattr(widget, "_widgets", []))
    kids += [v[-1] for v in getattr(widget, "_grid_widgets", {}).values()]
    for kid in kids:
        _solve(kid)


def _ortho_grid(voxel_size, size=(683, 614), zyx=(124, 240, 240)):
    """Build the dialog's three ortho cells + the 3-D cell in a bare widget
    and lay them out at ``size`` (as the dialog's first draw does, before any
    data), THEN frame them as a load does and lay out again (the next draw).
    The order matters: vispy's Grid builds its layout solver once, so a
    stretch set after that is only seen if the frame step asks for a rebuild."""
    pytest.importorskip("vispy")
    pytest.importorskip("qtpy")
    from types import SimpleNamespace

    from vispy.scene.widgets import Widget

    from napari_epicycle.data_preparation import _capture_widget as cw

    fake = SimpleNamespace(_titles={}, _axis_widgets=[], _panel_axes={},
                           _voxel_size=cw._parse_voxel_size(voxel_size))
    root = Widget()
    outer = root.add_grid(spacing=12, margin=8)
    views = {}
    for panel, (r, c), (xl, yl) in (("XY", (0, 0), ("X", "Y")),
                                    ("YZ", (0, 1), ("Z", "Y")),
                                    ("XZ", (1, 0), ("X", "Z"))):
        views[panel] = cw.PatchCaptureDialog._build_ortho_cell(
            fake, outer, r, c, panel, xl, yl)
    vb_3d = outer.add_view(row=1, col=1)
    Z, Y, X = zyx
    hw = {"XY": (Y, X), "XZ": (Z, X), "YZ": (Y, Z)}
    root.size = size
    _solve(root)                     # the first draw, before the volume loads
    cw.frame_ortho_panels(views, vb_3d, fake._panel_axes, hw, zyx,
                          fake._voxel_size)
    _solve(root)                     # the next draw
    return root, views, fake._panel_axes, hw


def _drawn_extent_px(vb, H, W):
    tr = vb.camera.transform
    p0 = tr.map([0, 0])[:2]
    p1 = tr.map([W, H])[:2]
    return abs(p1[0] - p0[0]), abs(p1[1] - p0[1])


@pytest.mark.parametrize("voxel_size", [(2.0, 0.5, 0.5), None])
def test_the_axes_read_the_data_extent_after_a_resize(voxel_size):
    root, views, axes, hw = _ortho_grid(voxel_size)
    root.size = (1093, 614)          # +60 % width
    _solve(root)
    for panel, (xaxis, yaxis) in axes.items():
        H, W = hw[panel]
        assert sorted(xaxis.axis.domain) == pytest.approx([0, W], abs=1e-3), panel
        assert sorted(yaxis.axis.domain) == pytest.approx([0, H], abs=1e-3), panel


def test_a_letterboxed_axis_spans_the_image_not_the_black_bars():
    root, views, axes, hw = _ortho_grid((2.0, 0.5, 0.5))
    for panel, (xaxis, yaxis) in axes.items():
        H, W = hw[panel]
        drawn_w, drawn_h = _drawn_extent_px(views[panel], H, W)
        xs = np.asarray(xaxis.axis.pos)[:, 0]
        ys = np.asarray(yaxis.axis.pos)[:, 1]
        assert abs(xs[1] - xs[0]) == pytest.approx(drawn_w, rel=0.02), panel
        assert abs(ys[1] - ys[0]) == pytest.approx(drawn_h, rel=0.02), panel


def test_cells_are_sized_by_the_patch_physical_extent():
    from napari_epicycle.data_preparation._capture_widget import (
        _CELL_AXIS_W, _CELL_STRIPS_H, ortho_cell_stretch,
    )

    def plots(st):
        return {k: (w - _CELL_AXIS_W, h - _CELL_STRIPS_H)
                for k, (w, h) in st.items()}

    # physical extents: X*sx = 120, Y*sy = 120, Z*sz = 248
    p = plots(ortho_cell_stretch((124, 240, 240), (2.0, 0.5, 0.5)))
    assert p["XZ"][1] / p["XZ"][0] == pytest.approx(248 / 120)
    assert p["YZ"][0] / p["YZ"][1] == pytest.approx(248 / 120)
    assert p["XY"][0] / p["XY"][1] == pytest.approx(1.0)
    # the grid stays a grid: one width per column, one height per row
    st = ortho_cell_stretch((124, 240, 240), (2.0, 0.5, 0.5))
    assert st["XY"][0] == st["XZ"][0] and st["YZ"][0] == st["3D"][0]
    assert st["XY"][1] == st["YZ"][1] and st["XZ"][1] == st["3D"][1]
    p = plots(ortho_cell_stretch((124, 240, 240), None))
    assert p["XZ"][1] / p["XZ"][0] == pytest.approx(124 / 240)


def test_a_very_thin_stack_keeps_usable_side_cells():
    from napari_epicycle.data_preparation._capture_widget import (
        ortho_cell_stretch,
    )
    st = ortho_cell_stretch((3, 512, 512), None)
    # the side cells keep at least a quarter of the XY cell's height
    assert st["XZ"][1] >= st["XY"][1] / 4.0


@pytest.mark.parametrize("voxel_size", [(2.0, 0.5, 0.5), None])
def test_the_side_views_fill_their_cells(voxel_size):
    root, views, axes, hw = _ortho_grid(voxel_size)
    for panel in ("XZ", "YZ", "XY"):
        H, W = hw[panel]
        vb = views[panel]
        drawn_w, drawn_h = _drawn_extent_px(vb, H, W)
        # each plot area takes its panel's proportions, so the image fills
        # most of it both ways (the fixed title / axis strips aside)
        assert drawn_w / vb.size[0] >= 0.8, (panel, drawn_w, vb.size)
        assert drawn_h / vb.size[1] >= 0.8, (panel, drawn_h, vb.size)



# --------------------------------------------------------------------------- #
# What the panels draw with: the spacing, its limit and its stamp.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("raw", [None, (1.0, 1.0, 1.0), (0, 1, 1), "bad"])
def test_an_unknown_spacing_draws_square_voxels_and_says_so(raw):
    from napari_epicycle.data_preparation._capture_widget import (
        display_spacing,
    )
    spacing, note = display_spacing(raw)
    assert spacing is None
    assert "Z unknown" in note


def test_a_real_spacing_is_drawn_as_it_is():
    from napari_epicycle.data_preparation._capture_widget import (
        display_spacing,
    )
    assert display_spacing((2.0, 0.5, 0.5)) == ((2.0, 0.5, 0.5), "")


def test_an_extreme_spacing_is_limited_to_twenty_to_one_and_says_so():
    from napari_epicycle.data_preparation._capture_widget import (
        display_spacing, ortho_camera_aspect,
    )
    spacing, note = display_spacing((352.0, 0.5, 0.5))
    assert spacing == pytest.approx((10.0, 0.5, 0.5))
    assert "20:1" in note
    assert ortho_camera_aspect("XZ", spacing) == pytest.approx(1 / 20)


def _fake_dialog(voxel_size):
    from types import SimpleNamespace

    from napari_epicycle.data_preparation import _capture_widget as cw
    spacing, note = cw.display_spacing(voxel_size)
    return SimpleNamespace(_titles={}, _axis_widgets=[], _panel_axes={},
                           _voxel_size=spacing, _spacing_note=note)


def test_the_built_panels_carry_the_locked_aspect():
    pytest.importorskip("vispy")
    pytest.importorskip("qtpy")
    from vispy.scene.widgets import Widget

    from napari_epicycle.data_preparation import _capture_widget as cw
    fake = _fake_dialog((2.0, 0.5, 0.5))
    outer = Widget().add_grid()
    want = {"XY": 1.0, "XZ": 0.25, "YZ": 4.0}
    for i, panel in enumerate(("XY", "XZ", "YZ")):
        vb = cw.PatchCaptureDialog._build_ortho_cell(
            fake, outer, i, 0, panel, "a", "b")
        assert vb.camera.aspect == pytest.approx(want[panel]), panel


def test_the_side_view_titles_carry_the_stamp():
    pytest.importorskip("qtpy")
    from napari_epicycle.data_preparation import _capture_widget as cw
    title = cw.PatchCaptureDialog._panel_title
    unknown = _fake_dialog(None)
    assert "Z unknown" in title(unknown, "XZ", (1, 2, 3))
    assert "Z unknown" in title(unknown, "YZ", (1, 2, 3))
    assert title(unknown, "XY", (1, 2, 3)) == "XY  (z=1)"
    known = _fake_dialog((2.0, 0.5, 0.5))
    assert title(known, "XZ", (1, 2, 3)) == "XZ  (y=2)"


@pytest.mark.parametrize("voxel_size, scale", [
    ((2.0, 0.5, 0.25), (0.25, 0.5, 2.0)),
    (None, (1.0, 1.0, 1.0)),
])
def test_the_3d_view_is_scaled_by_the_spacing(voxel_size, scale):
    pytest.importorskip("vispy")
    from vispy.scene import Node

    from napari_epicycle.data_preparation import _capture_widget as cw
    nodes = [Node(), Node()]
    spacing, _note = cw.display_spacing(voxel_size)
    cw.apply_volume_spacing(nodes, spacing)
    for node in nodes:
        assert tuple(node.transform.scale[:3]) == pytest.approx(scale)



@pytest.mark.parametrize("voxel_size, centre", [
    ((2.0, 0.5, 0.5), (60.0, 60.0, 124.0)),
    (None, (120.0, 120.0, 62.0)),
])
def test_the_3d_camera_frames_the_scaled_volume(voxel_size, centre):
    """The 3-D camera is framed on the volume as drawn (scaled by the
    spacing), not on the voxel box: a tall volume sits centred, whole."""
    pytest.importorskip("vispy")
    from vispy.scene.cameras import TurntableCamera
    from vispy.scene.widgets import ViewBox

    from napari_epicycle.data_preparation import _capture_widget as cw
    spacing, _note = cw.display_spacing(voxel_size)
    vb = ViewBox()
    vb.size = (300, 300)
    vb.camera = TurntableCamera()
    cw.frame_volume_camera(vb.camera, (124, 240, 240), spacing)
    assert tuple(vb.camera.center) == pytest.approx(centre)



@pytest.mark.parametrize("voxel_size", [None, (352.0, 0.5, 0.5)])
def test_a_stamped_side_title_fits_a_narrow_cell(voxel_size):
    """The stamped XZ / YZ title must fit a side-view cell at a narrow
    window: at most 40 characters,
    the slice index included."""
    pytest.importorskip("qtpy")
    from napari_epicycle.data_preparation import _capture_widget as cw
    fake = _fake_dialog(voxel_size)
    for panel in ("XZ", "YZ"):
        text = cw.PatchCaptureDialog._panel_title(fake, panel, (123, 239, 239))
        assert fake._spacing_note in text
        assert len(text) <= 40, (len(text), text)



def _fine_axis(length_px, domain):
    pytest.importorskip("vispy")
    from vispy.scene import AxisWidget

    from napari_epicycle.data_preparation import _capture_widget as cw
    w = AxisWidget(orientation="left", tick_font_size=3)
    cw._install_fine_ticks(w)
    w.axis.pos = np.array([[0.0, 0.0], [0.0, float(length_px)]])
    w.axis.domain = domain
    return w.axis.ticker._get_tick_frac_labels()


def test_a_short_axis_gets_few_tick_labels():
    """Labels piled up on a 107 px axis (7 for 124 slices); at most one
    label per ~24 px."""
    _major, _minor, labels = _fine_axis(107, (0.0, 124.0))
    assert 2 <= len(labels) <= 107 // 24 + 1, labels


def test_a_long_axis_keeps_the_fine_ticks():
    _major, _minor, labels = _fine_axis(400, (0.0, 124.0))
    assert 6 <= len(labels) <= 10, labels


def test_the_left_axis_title_clears_three_digit_ticks():
    """The "Y" / "Z" title sat on top of 3-digit tick labels: the title's
    margin leaves room for them beyond the ticks' own margin, and the
    cell's axis strip is as wide as the axis."""
    pytest.importorskip("vispy")
    pytest.importorskip("qtpy")
    from vispy.scene.widgets import Widget

    from napari_epicycle.data_preparation import _capture_widget as cw
    fake = _fake_dialog(None)
    outer = Widget().add_grid()
    cw.PatchCaptureDialog._build_ortho_cell(fake, outer, 0, 0, "XY", "X", "Y")
    _xaxis, yaxis = fake._panel_axes["XY"]
    assert yaxis.axis.axis_label_margin - yaxis.axis.tick_label_margin >= 24
    assert yaxis.width_max == cw._CELL_AXIS_W



# --------------------------------------------------------------------------- #
# The cell proportions and the titles follow the ACTUAL canvas size.
# --------------------------------------------------------------------------- #

def _resize_like_the_dialog(root, views, hw, voxel_size, size,
                            zyx=(124, 240, 240)):
    """What the dialog's canvas-resize hook does at ``size``: re-derive the
    cell stretch from the real size, then the next draw lays it out."""
    from napari_epicycle.data_preparation import _capture_widget as cw
    root.size = size
    _solve(root)                            # the resize's own draw
    outer = views["XY"].parent.parent       # the 2 x 2 grid
    vb_3d = [v[-1] for v in outer._grid_widgets.values()
             if (v[0], v[1]) == (1, 1)][0]  # the 3-D cell
    cells = cw.apply_cell_stretch(views, vb_3d, zyx,
                                  cw.display_spacing(voxel_size)[0],
                                  canvas=size)
    _solve(root)                            # the next draw
    return cells


@pytest.mark.parametrize("voxel_size", [(2.0, 0.5, 0.5), None])
@pytest.mark.parametrize("size", [(683, 614), (1093, 614), (623, 614)])
def test_the_side_views_fill_their_cells_at_any_window_size(voxel_size, size):
    root, views, axes, hw = _ortho_grid(voxel_size)
    _resize_like_the_dialog(root, views, hw, voxel_size, size)
    for panel in ("XZ", "YZ", "XY"):
        H, W = hw[panel]
        vb = views[panel]
        drawn_w, drawn_h = _drawn_extent_px(vb, H, W)
        assert drawn_w / vb.size[0] >= 0.8, (size, panel, drawn_w, vb.size)
        assert drawn_h / vb.size[1] >= 0.8, (size, panel, drawn_h, vb.size)


def test_a_title_keeps_the_longest_variant_that_fits():
    from napari_epicycle.data_preparation._capture_widget import (
        fit_title_text, title_text_width,
    )
    variants = ["YZ  (x=128) · Z unknown · square voxels", "YZ  (x=128)", "YZ"]
    wide = fit_title_text(variants, 400, font_size=5, dpi=96)
    assert wide == variants[0]
    mid = title_text_width(variants[1], 5, 96) + 8
    assert fit_title_text(variants, mid, font_size=5, dpi=96) == variants[1]
    assert fit_title_text(variants, 10, font_size=5, dpi=96) == "YZ"


@pytest.mark.parametrize("dpi", [96, 144])
def test_no_title_runs_past_its_cell_at_the_minimum_width(dpi):
    """At the minimum window the stamped side titles are cut back to what
    fits their cell (the stamp first, then the index)."""
    pytest.importorskip("qtpy")
    from napari_epicycle.data_preparation import _capture_widget as cw
    root, views, axes, hw = _ortho_grid(None)
    cells = _resize_like_the_dialog(root, views, hw, None, (623, 614))
    fake = _fake_dialog(None)
    for panel in ("XY", "XZ", "YZ"):
        variants = cw.PatchCaptureDialog._title_variants(fake, panel,
                                                         (123, 239, 239))
        width = cells[panel][0]
        text = cw.fit_title_text(variants, width, font_size=5, dpi=dpi)
        assert cw.title_text_width(text, 5, dpi) <= width - 8 or text == panel
