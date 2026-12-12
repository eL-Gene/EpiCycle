"""The pictures and keys of a map viewer (a prediction's three cards).

Shared by every step that shows a model's maps beside what the model saw:
the step passes its accent (Step 3 amber, Step 4 green), its colour table,
its scale and its words, and the pieces here do the rest.

The rules (no Qt; the tests hold them):

* :func:`plane_extent` -- a plane's height and width in micrometres (in
  voxels when the voxel size is unknown), in ONE fixed orientation: XY is
  y down / x across, XZ is z down / x across, YZ is y down / z across (the
  annotator's side panels).
* :func:`fit_well` -- the plane's long side fits a square well; the
  picture keeps its true aspect and sits centred in the well.
* :func:`cross_layout` -- the three planes as an orthogonal-views cross
  (XY top-left, YZ to its right sharing y, XZ below sharing x) at ONE
  scale, never so small that the median object is under
  ``OBJECT_FLOOR_PX`` across: below that the cross keeps the floor scale
  and its well scrolls.
* :func:`resize_axes` -- each axis resized on its own: nearest neighbour
  when it is enlarged, an area average when it is thinned.
* :func:`thin_steps` -- a big plane is first stepped through to at most
  about twice the drawn size per axis, so a slider move costs the same at
  any patch size.
* :func:`bar_ticks` -- where the colour bar's numbers sit; a narrow bar
  keeps only its ends and its mark.
* :func:`scale_bar` -- the scale bar's length (20 µm unless it would be
  more than half the picture).

The widgets: :class:`PlaneWell` (one picture, or the cross in a scroll
area, on the dialog's ground, with a 1 px outline just outside each
picture and the scale bar), :class:`RampKey` (one colour chip per channel,
the brightness ramp, low / high), :class:`ProbBar` (the probability's
colour bar: its two ends named above, its numbers below, the mark in the
accent) and :class:`FlowKey` (the flow colour wheel, an optional "tidy
object" swatch and one line).  None of them holds a word of its own: the
caller hands every text in.
"""
from __future__ import annotations

import math
from typing import (
    Any, Callable, Dict, NamedTuple, Optional, Sequence, Tuple,
)

import numpy as np
from qtpy.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt
from qtpy.QtGui import (
    QColor, QFont, QFontMetrics, QImage, QLinearGradient, QPainter, QPen,
    QPolygonF,
)
from qtpy.QtWidgets import QFrame, QScrollArea, QToolTip, QWidget

from . import theme as _theme

# ── colours (the card, the outline, the four text greys) ─────────────────
#: the dialog ground: the empty part of a well, with no frame
GROUND = _theme.DIALOG_GROUND
CARD_FILL = "#2f2f2f"
CARD_EDGE = "#404040"
#: the 1 px outline just outside every picture (square corners)
PIC_EDGE = "#4e4e4e"
#: the tab row's hairline and the divider before its last tab
HAIRLINE = "#3e3e3e"
DIVIDER = "#505050"
#: the four text greys: titles, body lines, small words, numbers
TEXT_TITLE = "#eeeeee"
TEXT_BODY = "#aaaaaa"
TEXT_SMALL = "#999999"
TEXT_NUM = "#bbbbbb"
#: a tab under the pointer, and anything greyed
TEXT_HOVER = "#cccccc"
TEXT_DISABLED = "#666666"

# ── sizes ─────────────────────────────────────────────────────────────────
#: the key row: three lines (a word line, an 8 px strip, a number line)
KEY_H = 36
KEY_LINE_H = 12
#: the well's scroll bars (thin, no arrows)
SCROLLBAR_PX = 6
#: a well's 1 px edge on the card: the outline just outside a picture that
#: fills the well is drawn there, never clipped
WELL_EDGE = 1
STRIP_H = 8
STRIP_Y = 14
#: the colour bar's clip triangles (each end)
BAR_TRI = 6
#: under this inner width the bar keeps its ends and its mark only
FULL_TICKS_MIN = 240
#: the flow wheel and the swatch; the swatch only from this inner width
WHEEL_D = 32
SWATCH_MIN_INNER = 340
#: the gap between the cross's planes
CROSS_GAP = 4
#: the median object is never drawn under this many pixels across
OBJECT_FLOOR_PX = 10
#: the floor never draws a voxel wider than this (a tiny recorded diameter
#: must not make a cross thousands of pixels wide)
FLOOR_MAX_PX_PER_VOXEL = 4
#: the scale bar's preferred length and its lengths to fall back on
SCALE_BAR_UM = 20
_NICE = (500, 200, 100, 50, 20, 10, 5, 2, 1)


class MapScale(NamedTuple):
    """A colour bar's scale: its ends, its numbers, the mark (drawn in the
    accent) and the numbers a narrow bar keeps."""
    lo: float
    hi: float
    ticks: Tuple[float, ...]
    mark: float
    narrow: Tuple[float, ...]


#: Cellpose's cell probability, in logits (0 is the cut-off)
SCALE_LOGIT = MapScale(-6.0, 6.0, (-6.0, -3.0, 0.0, 3.0, 6.0), 0.0,
                       (-6.0, 0.0, 6.0))
#: a 0-1 consensus (a later Step 4 viewer)
SCALE_UNIT = MapScale(0.0, 1.0, (0.0, 0.25, 0.5, 0.75, 1.0), 0.5,
                      (0.0, 0.5, 1.0))

#: the passes and the axis each slider moves
PASSES = ("xy", "xz", "yz")
#: (down, across) of each plane as drawn
ORIENTATION = {"xy": ("y", "x"), "xz": ("z", "x"), "yz": ("y", "z")}
_AXIS = {"z": 0, "y": 1, "x": 2}


# ═════════════════════════════════ rules ══════════════════════════════════
def _spacing3(spacing) -> Tuple[float, float, float]:
    """``(z, y, x)`` micrometres per voxel, or ``(1, 1, 1)`` (voxels) when
    the voxel size is unknown or not positive."""
    try:
        out = tuple(float(v) for v in spacing)
    except (TypeError, ValueError):
        return (1.0, 1.0, 1.0)
    if len(out) != 3 or not all(v > 0 and math.isfinite(v) for v in out):
        return (1.0, 1.0, 1.0)
    return out


def plane_extent(shape: Sequence[int], spacing, pass_: str
                 ) -> Tuple[float, float]:
    """``(height, width)`` of a pass's plane as drawn, in micrometres (in
    voxels with no voxel size): XY (y, x), XZ (z, x), YZ (y, z)."""
    sp = _spacing3(spacing)
    n = tuple(int(v) for v in tuple(shape)[-3:])
    down, across = ORIENTATION[pass_]
    a, b = _AXIS[down], _AXIS[across]
    return (n[a] * sp[a], n[b] * sp[b])


def fit_well(plane_hw: Sequence[float], well_px: int
             ) -> Tuple[int, int, float]:
    """``(width, height, px_per_unit)``: the plane's LONG side fits the
    square well of *well_px*; the other side keeps the true aspect."""
    h, w = float(plane_hw[0]), float(plane_hw[1])
    longest = max(h, w)
    if longest <= 0 or well_px <= 0:
        return (0, 0, 0.0)
    s = float(well_px) / longest
    return (max(1, int(round(w * s))), max(1, int(round(h * s))), s)


def cross_layout(shape: Sequence[int], spacing, well_px: int,
                 object_size: Optional[float], *, gap: int = CROSS_GAP,
                 floor_px: float = OBJECT_FLOOR_PX) -> Dict[str, Any]:
    """The orthogonal-views cross in a square well of *well_px*.

    XY at the top-left, YZ to its right (sharing y), XZ below it (sharing
    x), one scale for all three.  The scale fits the cross in the well,
    unless the median object (*object_size*, in the units of *spacing*)
    would then be under *floor_px* across: the cross then keeps the floor
    scale and the well scrolls (``scroll``).  It never shrinks under the
    floor, and the floor never draws a voxel wider than
    ``FLOOR_MAX_PX_PER_VOXEL`` pixels.  Sizes in pixels; ``s`` is pixels per unit."""
    y_h, x_w = plane_extent(shape, spacing, "xy")
    z_l = plane_extent(shape, spacing, "xz")[0]
    room = max(float(well_px) - gap, 1.0)
    s_fit = room / max(x_w + z_l, y_h + z_l, 1e-9)
    s_floor = 0.0
    if object_size is not None and float(object_size) > 0:
        s_floor = min(float(floor_px) / float(object_size),
                      FLOOR_MAX_PX_PER_VOXEL / min(_spacing3(spacing)))
    s = max(s_fit, s_floor)
    xy_w = max(1, int(round(x_w * s)))
    xy_h = max(1, int(round(y_h * s)))
    side = max(1, int(round(z_l * s)))
    full_w = xy_w + gap + side
    full_h = xy_h + gap + side
    # one pixel of rounding is not a reason to scroll
    scroll = full_w > well_px + 1 or full_h > well_px + 1
    obj = float(object_size) if object_size else 0.0
    return {"s": s, "s_fit": s_fit, "s_floor": s_floor, "xy_w": xy_w,
            "xy_h": xy_h, "side": side, "gap": int(gap), "full_w": full_w,
            "full_h": full_h, "scroll": bool(scroll),
            "object_px_fit": obj * s_fit, "object_px": obj * s,
            "rects": {"xy": (0, 0, xy_w, xy_h),
                      "yz": (xy_w + gap, 0, side, xy_h),
                      "xz": (0, xy_h + gap, xy_w, side)},
            "quadrant": (xy_w + gap, xy_h + gap, side, side)}


def object_size(diameter_px, spacing) -> float:
    """The median object's size in the units of *spacing*: the model's
    recorded diameter in pixels times the lateral voxel size; a diameter
    of 10 pixels when none is recorded."""
    try:
        d = float(diameter_px)
    except (TypeError, ValueError):
        d = 0.0
    if not (d > 0 and math.isfinite(d)):
        d = float(OBJECT_FLOOR_PX)
    sp = _spacing3(spacing)
    return d * 0.5 * (sp[1] + sp[2])


def thin_steps(shape2d: Sequence[int], width: int, height: int
               ) -> Tuple[int, int]:
    """``(row_step, col_step)`` that bring a plane to at most about twice
    the drawn *height* x *width* (each axis on its own)."""
    rows, cols = int(shape2d[0]), int(shape2d[1])

    def step(n: int, drawn: int) -> int:
        room = max(2 * int(drawn), 1)
        return 1 if n <= room else int(math.ceil(n / room))

    return (step(rows, height), step(cols, width))


def thin2(arr: np.ndarray, row_step: int, col_step: int) -> np.ndarray:
    """Every *row_step*-th row and *col_step*-th column."""
    if row_step <= 1 and col_step <= 1:
        return arr
    return arr[::max(row_step, 1), ::max(col_step, 1)]


def _resize_axis(a: np.ndarray, n: int, axis: int) -> np.ndarray:
    src = int(a.shape[axis])
    n = max(int(n), 1)
    if n == src:
        return a
    if n > src:          # enlarged: nearest neighbour
        idx = np.minimum(((np.arange(n) + 0.5) * src / n).astype(np.int64),
                         src - 1)
        return np.take(a, idx, axis=axis)
    # thinned: the area average (each output pixel the mean of the input
    # it covers, partial pixels weighted)
    f = np.moveaxis(np.asarray(a, dtype=np.float64), axis, 0)
    cs = np.concatenate([np.zeros((1,) + f.shape[1:]), np.cumsum(f, axis=0)])
    edges = np.arange(n + 1) * (src / n)
    k = np.minimum(np.floor(edges).astype(np.int64), src)
    frac = (edges - k).reshape((-1,) + (1,) * (f.ndim - 1))
    nxt = np.take(f, np.minimum(k, src - 1), axis=0)
    c = np.take(cs, k, axis=0) + frac * np.where(
        (k < src).reshape(frac.shape), nxt, 0.0)
    out = (c[1:] - c[:-1]) / (src / n)
    return np.moveaxis(out, 0, axis)


def resize_axes(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """*rgb* ``(rows, cols, channels)`` at *width* x *height*, each axis on
    its own: nearest when enlarged, the area average when thinned.  Always
    a C-contiguous uint8 array."""
    a = np.asarray(rgb)
    a = _resize_axis(a, height, 0)
    a = _resize_axis(a, width, 1)
    if a.dtype != np.uint8:
        a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def colour_index(value: float, scale: MapScale = SCALE_LOGIT,
                 levels: int = 256) -> int:
    """The colour-table index a value is drawn with (the map's own 8-bit
    rule: the scale's ends to 0 and 255, rounded half to even), so logit 0
    is index 128."""
    frac = (float(value) - scale.lo) / (scale.hi - scale.lo)
    return int(min(max(np.rint(frac * (levels - 1)), 0), levels - 1))


def bar_ticks(inner_px: int, scale: MapScale = SCALE_LOGIT,
              tri: int = BAR_TRI) -> list:
    """``[(value, x), ...]``: each number's x on a bar *inner_px* wide (the
    strip runs between the two clip triangles), at the colour the map
    draws that value with -- the mark sits on its own colour.  Under
    ``FULL_TICKS_MIN`` the bar keeps ``scale.narrow`` only, so the mark's
    word never collides with a number."""
    values = scale.ticks if inner_px >= FULL_TICKS_MIN else scale.narrow
    span = max(float(inner_px) - 2 * tri - 1, 1.0)
    return [(float(v), tri + colour_index(v, scale) / 255.0 * span)
            for v in values]


def scale_bar(px_per_unit: float, picture_w: int,
              preferred: float = SCALE_BAR_UM) -> Tuple[int, int]:
    """``(micrometres, pixels)`` of the scale bar: *preferred* unless it
    would be wider than half the picture, then the longest of 500, 200,
    100, 50, 20, 10, 5, 2, 1 µm that fits.  ``(0, 0)`` when none does."""
    if px_per_unit <= 0 or picture_w <= 0:
        return (0, 0)
    room = 0.5 * picture_w
    if preferred * px_per_unit <= room:
        return (int(preferred), int(round(preferred * px_per_unit)))
    for um in _NICE:
        if um < preferred and um * px_per_unit <= room:
            return (um, int(round(um * px_per_unit)))
    return (0, 0)


def crosshair_px(index: int, count: int, extent_px: int) -> float:
    """The centre of plane *index* of *count* across *extent_px*."""
    if count <= 0:
        return 0.0
    return (min(max(int(index), 0), count - 1) + 0.5) * extent_px / count


def flow_disc(render_flow: Callable, field: str = "wheel",
              n: int = 64) -> np.ndarray:
    """A ``(n, n, 4)`` disc drawn by the step's own flow colouring:
    ``"wheel"`` (each point the colour of a flow pointing that way from the
    centre: the key) or ``"object"`` (a tidy object: flows pointing in,
    weak at the centre)."""
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    r = np.sqrt(yy ** 2 + xx ** 2)
    if field == "wheel":
        rgb = render_flow(yy, xx, 0.0, 1.0)
    else:
        mag = np.clip(r * 2.5, 0, 1)
        unit = np.maximum(r, 1e-6)
        rgb = render_flow(-yy / unit * mag, -xx / unit * mag, 0.0, 1.0)
    alpha = np.where(r <= 1.0, 255, 0).astype(np.uint8)
    return np.ascontiguousarray(np.dstack([np.asarray(rgb, np.uint8),
                                           alpha]))


# ═════════════════════════════ drawing helpers ════════════════════════════
def to_qimage(rgb: np.ndarray) -> QImage:
    """A ``QImage`` of a uint8 ``(rows, cols, 3|4)`` array: made contiguous,
    the row stride given (Qt would pad rows to 4 bytes) and copied before
    the array can go away."""
    a = np.ascontiguousarray(rgb, dtype=np.uint8)
    rows, cols = int(a.shape[0]), int(a.shape[1])
    if a.ndim == 3 and a.shape[2] == 4:
        return QImage(a.data, cols, rows, 4 * cols,
                      QImage.Format.Format_RGBA8888).copy()
    return QImage(a.data, cols, rows, 3 * cols,
                  QImage.Format.Format_RGB888).copy()


def ui_font(base: QFont, px: int, bold: bool = False,
            caps: bool = False) -> QFont:
    f = QFont(base)
    f.setPixelSize(int(px))
    f.setBold(bool(bold))
    if caps:
        f.setCapitalization(QFont.Capitalization.AllUppercase)
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing,
                           _theme.PANEL_CARD_HEADER_SPACING)
    return f


def mono_font(px: int = 11) -> QFont:
    f = QFont("Consolas")
    f.setStyleHint(QFont.StyleHint.Monospace)
    f.setPixelSize(int(px))
    return f


def _outline(p: QPainter, r: QRectF) -> None:
    """1 px ``PIC_EDGE`` just OUTSIDE *r*, square corners."""
    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    pen = QPen(QColor(PIC_EDGE), 1)
    pen.setCosmetic(True)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(r.x() - 1, r.y() - 1, r.width() + 1, r.height() + 1))


def _halo_text(p: QPainter, r: QRectF, flags, text: str) -> None:
    p.setPen(QColor(0, 0, 0, 200))
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        p.drawText(r.translated(dx, dy), flags, text)
    p.setPen(QColor("#ffffff"))
    p.drawText(r, flags, text)


def draw_scale_bar(p: QPainter, base: QFont, x: float, y_bottom: float,
                   length_px: int, label: str) -> None:
    """A 1 px white line with a 1 px dark halo, its 10 px label above."""
    if length_px <= 0:
        return
    p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    p.fillRect(QRectF(x - 1, y_bottom - 1, length_px + 2, 3),
               QColor(0, 0, 0, 170))
    p.fillRect(QRectF(x, y_bottom, length_px, 1), QColor("#ffffff"))
    p.setFont(ui_font(base, 10))
    _halo_text(p, QRectF(x, y_bottom - 15, 80, 13),
               Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
               label)


def _draw_message(p: QPainter, base: QFont, rect: QRect, text: str) -> None:
    p.setFont(ui_font(base, 11))
    p.setPen(QColor(TEXT_SMALL))
    p.drawText(QRectF(rect).adjusted(12, 12, -12, -12),
               int(Qt.AlignmentFlag.AlignCenter)
               | int(Qt.TextFlag.TextWordWrap), text)


# ═════════════════════════════════ widgets ════════════════════════════════
class _CrossCanvas(QWidget):
    """The cross itself (inside the well's scroll area): three pictures,
    their outlines and the crosshairs."""

    def __init__(self, parent: QWidget, owner: "PlaneWell"):
        super().__init__(parent)
        self._owner = owner
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

    def paintEvent(self, _event):
        o = self._owner
        p = QPainter(self)
        try:
            lay = o._cross
            if lay and not lay.get("scroll"):
                # the canvas covers the well's edge: the card there, the
                # ground inside it
                p.fillRect(self.rect(), QColor(CARD_FILL))
                e = WELL_EDGE
                p.fillRect(self.rect().adjusted(e, e, -e, -e), QColor(GROUND))
            else:
                p.fillRect(self.rect(), QColor(GROUND))
            if not lay:
                return
            ox, oy = o._cross_origin
            for pass_ in ("xy", "yz", "xz"):
                x, y, w, h = lay["rects"][pass_]
                r = QRectF(ox + x, oy + y, w, h)
                img = o._cross_images.get(pass_)
                if img is not None:
                    p.drawImage(r.topLeft(), img)
                _outline(p, r)
            self._crosshairs(p, lay, ox, oy)
        finally:
            p.end()

    def _crosshairs(self, p: QPainter, lay, ox: float, oy: float) -> None:
        o = self._owner
        pos, counts = o._cross_pos, o._cross_counts
        if not pos or not counts:
            return
        z, y, x = pos
        nz, ny, nx = counts
        g = lay["gap"]
        xy_w, xy_h, side = lay["xy_w"], lay["xy_h"], lay["side"]
        cx = ox + crosshair_px(x, nx, xy_w)
        cy = oy + crosshair_px(y, ny, xy_h)
        zr = crosshair_px(z, nz, side)
        right = ox + xy_w + g
        below = oy + xy_h + g
        lines = (
            ((cx, oy), (cx, oy + xy_h)), ((ox, cy), (ox + xy_w, cy)),
            ((right + zr, oy), (right + zr, oy + xy_h)),
            ((right, cy), (right + side, cy)),
            ((cx, below), (cx, below + side)),
            ((ox, below + zr), (ox + xy_w, below + zr)))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        halo = QPen(QColor(0, 0, 0, 150), 3)
        halo.setCosmetic(True)
        p.setPen(halo)
        for (x1, y1), (x2, y2) in lines:
            p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        line = QPen(QColor(o._accent), 1)
        line.setCosmetic(True)
        p.setPen(line)
        for (x1, y1), (x2, y2) in lines:
            p.drawLine(QPointF(x1, y1), QPointF(x2, y2))


class _CrossOverlay(QWidget):
    """The cross's readout and scale bar, over the scroll area's viewport
    (never scrolled away)."""

    def __init__(self, parent: QWidget, owner: "PlaneWell"):
        super().__init__(parent)
        self._owner = owner
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents,
                          True)

    def paintEvent(self, _event):
        o = self._owner
        p = QPainter(self)
        try:
            if o._overlay_backed:
                p.fillRect(self.rect(), QColor(0, 0, 0, 150))
            p.setFont(mono_font(11))
            p.setPen(QColor(TEXT_NUM))
            p.drawText(QRectF(8, 4, self.width() - 8, 14),
                       Qt.AlignmentFlag.AlignLeft
                       | Qt.AlignmentFlag.AlignVCenter, o._readout)
            um, px = o._bar
            if px > 0:
                draw_scale_bar(p, o.font(), 8, self.height() - 8, px,
                               o._bar_text.format(n=um))
        finally:
            p.end()


class PlaneWell(QWidget):
    """A square well on the dialog's ground (no frame): one picture
    centred in it, or the orthogonal-views cross in a scroll area.  Each
    picture has a 1 px outline just outside it and, with a voxel size, a
    scale bar at its bottom-left.  A message (loading, a failure) replaces
    the picture.

    The widget is the well plus a ``WELL_EDGE`` of card around it: place
    it 1 px up and left of the well, 2 px larger, so an outline just
    outside a picture that fills the well is drawn on the card, never
    clipped."""

    def __init__(self, parent: QWidget, *, accent: str = _theme.AMBER,
                 bar_text: str = "{n}"):
        super().__init__(parent)
        self._accent = accent
        self._bar_text = bar_text
        self._message = ""
        self._image: Optional[QImage] = None
        self._picture_rect = QRect()
        self._px_per_unit = 0.0
        self._show_bar = True
        # the cross
        self._cross: Optional[Dict[str, Any]] = None
        self._cross_images: Dict[str, QImage] = {}
        self._cross_pos: Tuple[int, int, int] = ()
        self._cross_counts: Tuple[int, int, int] = ()
        self._cross_origin = (0, 0)
        self._readout = ""
        self._bar = (0, 0)
        self._overlay_backed = False
        self.scroll: Optional[QScrollArea] = None
        self.canvas: Optional[_CrossCanvas] = None
        self.overlay: Optional[_CrossOverlay] = None
        #: the scroll area's two bars (kept: Qt made them)
        self.hbar = None
        self.vbar = None

    # ── one picture ────────────────────────────────────────────────────
    def set_message(self, text: str) -> None:
        self._message = str(text or "")
        self._image = None
        self._cross = None
        self._cross_images = {}
        self._show_cross_widgets(False)
        self.update()

    def message(self) -> str:
        return self._message

    def set_picture(self, rgb: np.ndarray, px_per_unit: float,
                    show_bar: bool = True) -> None:
        """*rgb* is drawn at its own size, centred (the caller sized it with
        :func:`fit_well`)."""
        self._message = ""
        self._cross = None
        self._cross_images = {}
        self._show_cross_widgets(False)
        self._image = to_qimage(rgb)
        self._px_per_unit = float(px_per_unit)
        self._show_bar = bool(show_bar)
        self._place_picture()
        self.update()

    def well_rect(self) -> QRect:
        """The well itself, inside the widget's 1 px edge."""
        e = WELL_EDGE
        return self.rect().adjusted(e, e, -e, -e)

    def picture_rect(self) -> QRect:
        """Where the picture is drawn, in the well (empty with none)."""
        return QRect(self._picture_rect) if self._image is not None \
            else QRect()

    def scale_bar_um(self) -> int:
        if self._image is None or not self._show_bar:
            return 0
        return scale_bar(self._px_per_unit, self._picture_rect.width())[0]

    def _place_picture(self) -> None:
        if self._image is None:
            self._picture_rect = QRect()
            return
        w, h = self._image.width(), self._image.height()
        well = self.well_rect()
        self._picture_rect = QRect(well.x() + (well.width() - w) // 2,
                                   well.y() + (well.height() - h) // 2, w, h)

    # ── the cross ──────────────────────────────────────────────────────
    def set_cross(self, layout: Dict[str, Any], pictures: Dict[str, Any],
                  pos: Tuple[int, int, int], counts: Tuple[int, int, int],
                  readout: str, show_bar: bool = True) -> None:
        """The cross of :func:`cross_layout` with its three pictures (each
        already at its rect's size), the crosshairs at *pos* (z, y, x) of
        *counts* planes, the *readout* line."""
        self._message = ""
        self._image = None
        self._picture_rect = QRect()
        self._cross = dict(layout)
        self._cross_images = {k: to_qimage(v) for k, v in pictures.items()
                              if v is not None}
        self._cross_pos = tuple(int(v) for v in pos)
        self._cross_counts = tuple(int(v) for v in counts)
        self._readout = str(readout)
        self._bar = scale_bar(layout["s"], layout["side"]) if show_bar \
            else (0, 0)
        self._ensure_cross_widgets()
        self._show_cross_widgets(True)
        self._place_cross()
        self.canvas.update()
        self.overlay.update()

    def set_crosshair(self, pos: Tuple[int, int, int], readout: str) -> None:
        """Move the crosshairs only (a slider of another card moved)."""
        self._cross_pos = tuple(int(v) for v in pos)
        self._readout = str(readout)
        if self.canvas is not None:
            self.canvas.update()
        if self.overlay is not None:
            self.overlay.update()

    def is_scrolling(self) -> bool:
        return bool(self._cross and self._cross.get("scroll"))

    def _ensure_cross_widgets(self) -> None:
        if self.scroll is not None:
            return
        self.scroll = QScrollArea(self)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(False)
        self.scroll.setObjectName("mapWellScroll")
        self.scroll.setStyleSheet(
            "#mapWellScroll, #mapWellScroll > QWidget {"
            f" background: {GROUND}; border: none; }}"
            f"QScrollBar:vertical {{ width: {SCROLLBAR_PX}px;"
            " background: transparent; margin: 0; }"
            f"QScrollBar:horizontal {{ height: {SCROLLBAR_PX}px;"
            " background: transparent;"
            " margin: 0; }"
            "QScrollBar::handle { background: rgba(255, 255, 255, 0.16);"
            " border-radius: 3px; min-width: 16px; min-height: 16px; }"
            "QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0;"
            " border: none; background: none; }"
            "QScrollBar::add-page, QScrollBar::sub-page {"
            " background: none; }")
        self.canvas = _CrossCanvas(self.scroll, self)
        self.scroll.setWidget(self.canvas)
        self.hbar = self.scroll.horizontalScrollBar()
        self.vbar = self.scroll.verticalScrollBar()
        self.overlay = _CrossOverlay(self, self)

    def _show_cross_widgets(self, on: bool) -> None:
        for w in (self.scroll, self.overlay):
            if w is not None:
                w.setVisible(on)

    def _place_cross(self) -> None:
        lay = self._cross
        if not lay or self.scroll is None:
            return
        W, H = self.width(), self.height()
        well = self.well_rect()
        e = WELL_EDGE
        scroll = bool(lay["scroll"])
        pol = Qt.ScrollBarPolicy.ScrollBarAsNeeded if scroll \
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        self.scroll.setHorizontalScrollBarPolicy(pol)
        self.scroll.setVerticalScrollBarPolicy(pol)
        if scroll:
            # the well scrolls; the outline at the cross's edges is on the
            # canvas's own 1 px margin
            self.scroll.setGeometry(well)
            self._cross_origin = (e, e)
            self.canvas.resize(lay["full_w"] + 2 * e, lay["full_h"] + 2 * e)
        else:
            self.scroll.setGeometry(0, 0, W, H)
            self._cross_origin = (
                e + max((well.width() - lay["full_w"]) // 2, 0),
                e + max((well.height() - lay["full_h"]) // 2, 0))
            self.canvas.resize(W, H)
        qx, qy, qw, qh = lay["quadrant"]
        fm = QFontMetrics(mono_font(11))
        need_w = max(fm.horizontalAdvance(self._readout),
                     self._bar[1] + 40) + 16
        backed = scroll or need_w > qw or qh < 44
        if backed:
            # the empty quadrant is scrolled away, or too narrow for the
            # readout: the readout and the scale bar keep a fixed corner of
            # the well, on a dark backing
            ow = min(well.width() - 12, need_w)
            self.overlay.setGeometry(well.right() - ow - 7,
                                     well.bottom() - 44 - 7, ow, 44)
        else:
            ox, oy = self._cross_origin
            self.overlay.setGeometry(ox + qx, oy + qy, qw, qh)
        self._overlay_backed = bool(backed)
        self.overlay.raise_()

    def readout_backed(self) -> bool:
        """Whether the readout sits on its backing in a corner (the cross
        scrolls, or its empty corner is too small for it)."""
        return bool(self._cross) and self._overlay_backed

    def centre_on(self, x_px: float, y_px: float) -> None:
        """Scroll so the cross's point (*x_px*, *y_px*) is in the middle."""
        if self.scroll is None or not self.is_scrolling():
            return
        # the viewport and the bars' ranges follow a canvas resize only at
        # the next event turn: take them from the sizes now (each bar
        # SCROLLBAR_PX thick when it will show), so the first centring is
        # neither clamped to 0 nor off by a bar
        cw, ch = self.canvas.width(), self.canvas.height()
        sw, sh = self.scroll.width(), self.scroll.height()
        vw = sw - (SCROLLBAR_PX if ch > sh else 0)
        vh = sh - (SCROLLBAR_PX if cw > sw else 0)
        self.hbar.setRange(0, max(cw - vw, 0))
        self.vbar.setRange(0, max(ch - vh, 0))
        self.hbar.setValue(int(round(x_px - vw / 2)))
        self.vbar.setValue(int(round(y_px - vh / 2)))

    # ── Qt ─────────────────────────────────────────────────────────────
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_picture()
        if self._cross:
            self._place_cross()

    def paintEvent(self, _event):
        p = QPainter(self)
        try:
            # the edge is left to the card; the well is the dialog's ground
            p.fillRect(self.well_rect(), QColor(GROUND))
            if self._message:
                _draw_message(p, self.font(), self.well_rect(),
                              self._message)
                return
            if self._image is None:
                return
            r = QRectF(self._picture_rect)
            p.drawImage(r.topLeft(), self._image)
            _outline(p, r)
            if self._show_bar:
                um, px = scale_bar(self._px_per_unit, int(r.width()))
                draw_scale_bar(p, self.font(), r.x() + 8, r.bottom() - 8,
                               px, self._bar_text.format(n=um))
        finally:
            p.end()


class _Key(QWidget):
    """A key row: ``KEY_H`` tall, as wide as the card's inner width."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setFixedHeight(KEY_H)

    def sizeHint(self) -> QSize:
        return QSize(200, KEY_H)


class RampKey(_Key):
    """What the model saw: one chip per channel (the colour it is drawn in
    and its name; its role in the chip's tooltip), then a note that wraps
    (never cut short; the key grows a line per extra line); the brightness
    strip (one band per channel, black to its colour); low / high under
    it."""

    CHIP = 8
    #: the narrowest room beside the chips the note starts in; less, and
    #: it starts on the line below them
    NOTE_MIN = 60

    def __init__(self, parent: QWidget, *, low: str, high: str):
        super().__init__(parent)
        self.setMinimumHeight(KEY_H)
        self.setMaximumHeight(16777215)
        self._low, self._high = str(low), str(high)
        self._channels: list = []
        self._note = ""
        self._chip_rects: list = []

    def set_channels(self, channels: Sequence[Sequence], note: str = ""
                     ) -> None:
        """*channels*: ``[(name, (r, g, b)[, tip]), ...]`` in the order
        given to the model; *note* follows the chips."""
        out = []
        for ch in channels:
            tip = ch[2] if len(ch) > 2 else ""
            out.append((str(ch[0]), tuple(int(c) for c in ch[1]), str(tip)))
        self._channels = out
        self._note = str(note or "")
        self.update()

    def channel_names(self) -> list:
        return [c[0] for c in self._channels]

    def channel_colours(self) -> list:
        return [c[1] for c in self._channels]

    def channel_tips(self) -> list:
        return [c[2] for c in self._channels]

    def note(self) -> str:
        return self._note

    def _font(self) -> QFont:
        return ui_font(self.font(), 10)

    def _note_box(self, width: int) -> Tuple[QRectF, str]:
        """Where the note is drawn (beside the chips, or from the line
        below them when the room there is too small) and its text."""
        fm = QFontMetrics(self._font())
        x = 0.0
        for name, _rgb, _tip in self._channels:
            x += self.CHIP + 4 + fm.horizontalAdvance(name) + 10
        text = self._note
        y = 0.0
        if self._channels:
            x -= 6
            text = f"\u00b7 {self._note}"
            if width - x < self.NOTE_MIN:
                x, y, text = 0.0, float(KEY_LINE_H), self._note
        wrap = Qt.TextFlag.TextWordWrap
        r = fm.boundingRect(QRect(0, 0, max(int(width - x), 10), 100000),
                            int(getattr(wrap, "value", wrap)), text)
        lines = max(1, int(math.ceil(r.height() / max(fm.lineSpacing(), 1))))
        return QRectF(x, y, max(width - x, 0), lines * KEY_LINE_H), text

    def text_lines(self, width: int) -> int:
        """The lines above the strip at *width*: the chips' line, plus the
        note's extra lines."""
        if not self._note:
            return 1
        box, _text = self._note_box(width)
        return max(1, int(round((box.y() + box.height()) / KEY_LINE_H)))

    def height_for(self, width: int) -> int:
        """The key's height at *width* (``KEY_H`` unless the note wraps)."""
        return KEY_H + KEY_LINE_H * (self.text_lines(width) - 1)

    def event(self, ev):
        if ev.type() == QEvent.Type.ToolTip:
            pos = QPointF(ev.pos())
            for rect, tip in self._chip_rects:
                if tip and rect.contains(pos):
                    QToolTip.showText(ev.globalPos(), tip, self)
                    return True
        return super().event(ev)

    def paintEvent(self, _event):
        p = QPainter(self)
        try:
            w = self.width()
            f = self._font()
            p.setFont(f)
            fm = QFontMetrics(f)
            x = 0
            rects = []
            for name, rgb, tip in self._channels:
                p.fillRect(QRectF(x, 2, self.CHIP, self.CHIP), QColor(*rgb))
                _outline(p, QRectF(x, 2, self.CHIP, self.CHIP))
                tw = fm.horizontalAdvance(name)
                rects.append((QRectF(x - 1, 0, self.CHIP + 4 + tw + 2,
                                     KEY_LINE_H), tip))
                x += self.CHIP + 4
                p.setPen(QColor(TEXT_SMALL))
                p.drawText(QRectF(x, 0, tw + 2, KEY_LINE_H),
                           Qt.AlignmentFlag.AlignLeft
                           | Qt.AlignmentFlag.AlignVCenter, name)
                x += tw + 10
            self._chip_rects = rects
            top = 0
            if self._note:
                box, text = self._note_box(w)
                p.setPen(QColor(TEXT_SMALL))
                p.drawText(box, int(Qt.AlignmentFlag.AlignLeft)
                           | int(Qt.AlignmentFlag.AlignTop)
                           | int(Qt.TextFlag.TextWordWrap), text)
                top = KEY_LINE_H * (self.text_lines(w) - 1)
            colours = [c[1] for c in self._channels] or [(255, 255, 255)]
            band = STRIP_H / len(colours)
            for i, rgb in enumerate(colours):
                g = QLinearGradient(0, 0, w, 0)
                g.setColorAt(0, QColor(0, 0, 0))
                g.setColorAt(1, QColor(*rgb))
                p.fillRect(QRectF(0, top + STRIP_Y + i * band, w, band), g)
            _outline(p, QRectF(0, top + STRIP_Y, w, STRIP_H))
            p.setFont(f)
            p.setPen(QColor(TEXT_SMALL))
            p.drawText(QRectF(0, top + 24, w, 12),
                       Qt.AlignmentFlag.AlignLeft
                       | Qt.AlignmentFlag.AlignVCenter, self._low)
            p.drawText(QRectF(0, top + 24, w, 12),
                       Qt.AlignmentFlag.AlignRight
                       | Qt.AlignmentFlag.AlignVCenter, self._high)
        finally:
            p.end()


class ProbBar(_Key):
    """The probability's colour bar: its two ends named above (caption
    style), the strip with a clip triangle at each end (the bar spans the
    whole inner width), the numbers under it, the mark through the strip
    and its word in the accent."""

    def __init__(self, parent: QWidget, *, lut: np.ndarray,
                 accent: str = _theme.AMBER, scale: MapScale = SCALE_LOGIT,
                 low_word: str = "", high_word: str = "",
                 mark_word: str = ""):
        super().__init__(parent)
        self._lut = np.asarray(lut, dtype=np.uint8)
        self._accent = accent
        self.scale = scale
        self._low_word, self._high_word = str(low_word), str(high_word)
        self._mark_word = str(mark_word)

    def ticks(self) -> list:
        return bar_ticks(self.width(), self.scale)

    @staticmethod
    def _number(v: float) -> str:
        text = f"{abs(v):g}"
        return ("−" + text) if v < 0 else text

    def paintEvent(self, _event):
        p = QPainter(self)
        try:
            w = self.width()
            cap = ui_font(self.font(), 10, bold=True, caps=True)
            p.setFont(cap)
            p.setPen(QColor(TEXT_SMALL))
            p.drawText(QRectF(0, 0, w, 12), Qt.AlignmentFlag.AlignLeft
                       | Qt.AlignmentFlag.AlignVCenter, self._low_word)
            p.drawText(QRectF(0, 0, w, 12), Qt.AlignmentFlag.AlignRight
                       | Qt.AlignmentFlag.AlignVCenter, self._high_word)
            t = BAR_TRI
            x0, x1 = t, w - t
            g = QLinearGradient(x0, 0, x1, 0)
            n = len(self._lut)
            for i in range(0, n, 5):
                c = self._lut[i]
                g.setColorAt(i / (n - 1), QColor(int(c[0]), int(c[1]),
                                                 int(c[2])))
            c = self._lut[-1]
            g.setColorAt(1.0, QColor(int(c[0]), int(c[1]), int(c[2])))
            ys = STRIP_Y
            p.fillRect(QRectF(x0, ys, x1 - x0, STRIP_H), g)
            _outline(p, QRectF(x0, ys, x1 - x0, STRIP_H))
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            mid = ys + STRIP_H / 2
            for pts, c in (
                    ([QPointF(0, mid), QPointF(x0 - 1, mid - 4.5),
                      QPointF(x0 - 1, mid + 4.5)], self._lut[0]),
                    ([QPointF(w, mid), QPointF(x1 + 1, mid - 4.5),
                      QPointF(x1 + 1, mid + 4.5)], self._lut[-1])):
                p.setPen(QPen(QColor(PIC_EDGE), 1))
                p.setBrush(QColor(int(c[0]), int(c[1]), int(c[2])))
                p.drawPolygon(QPolygonF(pts))
            p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            f = ui_font(self.font(), 10)
            p.setFont(f)
            fm = QFontMetrics(f)
            for v, tx in self.ticks():
                if v == self.scale.mark:
                    p.setPen(QPen(QColor(self._accent), 2))
                    p.drawLine(QPointF(tx, ys - 2), QPointF(tx, ys + 10))
                    p.setPen(QColor(self._accent))
                    zw = fm.horizontalAdvance(self._number(v))
                    p.drawText(QRectF(tx - zw / 2, 24, 120, 12),
                               Qt.AlignmentFlag.AlignLeft
                               | Qt.AlignmentFlag.AlignVCenter,
                               f"{self._number(v)}  {self._mark_word}"
                               if self._mark_word else self._number(v))
                    continue
                p.setPen(QPen(QColor(TEXT_SMALL), 1))
                p.drawLine(QPointF(tx, ys + STRIP_H),
                           QPointF(tx, ys + STRIP_H + 2))
                p.setPen(QColor(TEXT_SMALL))
                text = self._number(v)
                if v == self.scale.lo:
                    r, al = QRectF(x0, 24, 40, 12), Qt.AlignmentFlag.AlignLeft
                elif v == self.scale.hi:
                    r, al = QRectF(x1 - 40, 24, 40, 12), \
                        Qt.AlignmentFlag.AlignRight
                else:
                    r, al = QRectF(tx - 20, 24, 40, 12), \
                        Qt.AlignmentFlag.AlignHCenter
                p.drawText(r, al | Qt.AlignmentFlag.AlignVCenter, text)
        finally:
            p.end()


class FlowKey(_Key):
    """The flows' key: the colour wheel (four rim arrowheads), a "tidy
    object" swatch when the key is at least ``SWATCH_MIN_INNER`` wide, and
    one line vertically centred on the wheel (it wraps when it must)."""

    def __init__(self, parent: QWidget, *, render_flow: Callable,
                 line: str, swatch_tip: str = ""):
        super().__init__(parent)
        self._wheel = to_qimage(flow_disc(render_flow, "wheel"))
        self._good = to_qimage(flow_disc(render_flow, "object"))
        self._line = str(line)
        self._swatch_tip = str(swatch_tip)

    def shows_swatch(self) -> bool:
        return self.width() >= SWATCH_MIN_INNER

    def _text_x(self) -> float:
        x = 6 + WHEEL_D + 6 + 8
        if self.shows_swatch():
            x += WHEEL_D + 8
        return x

    def line_fits_one(self) -> bool:
        fm = QFontMetrics(ui_font(self.font(), 10))
        return fm.horizontalAdvance(self._line) <= self.width() - \
            self._text_x()

    def swatch_rect(self) -> QRectF:
        if not self.shows_swatch():
            return QRectF()
        return QRectF(6 + WHEEL_D + 6 + 8, (KEY_H - WHEEL_D) / 2, WHEEL_D,
                      WHEEL_D)

    def event(self, ev):
        if ev.type() == QEvent.Type.ToolTip:
            pos = ev.pos()
            if self._swatch_tip and self.swatch_rect().contains(
                    QPointF(pos)):
                QToolTip.showText(ev.globalPos(), self._swatch_tip, self)
            else:
                QToolTip.hideText()
                ev.ignore()
            return True
        return super().event(ev)

    def paintEvent(self, _event):
        p = QPainter(self)
        try:
            d = WHEEL_D
            cx, cy = 6.0, (KEY_H - d) / 2
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            p.drawImage(QRectF(cx, cy, d, d), self._wheel)
            p.setPen(QPen(QColor(255, 255, 255, 50), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(cx, cy, d, d))
            ox, oy, r = cx + d / 2, cy + d / 2, d / 2
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(TEXT_BODY))
            for ux, uy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                tip = QPointF(ox + ux * (r + 5), oy + uy * (r + 5))
                b1 = QPointF(ox + ux * (r + 1) - uy * 3,
                             oy + uy * (r + 1) + ux * 3)
                b2 = QPointF(ox + ux * (r + 1) + uy * 3,
                             oy + uy * (r + 1) - ux * 3)
                p.drawPolygon(QPolygonF([tip, b1, b2]))
            sw = self.swatch_rect()
            if not sw.isNull():
                p.drawImage(sw, self._good)
                p.setPen(QPen(QColor(255, 255, 255, 50), 1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(sw)
            tx = self._text_x()
            p.setFont(ui_font(self.font(), 10))
            p.setPen(QColor(TEXT_SMALL))
            p.drawText(QRectF(tx, 0, max(self.width() - tx, 0), KEY_H),
                       int(Qt.AlignmentFlag.AlignLeft)
                       | int(Qt.AlignmentFlag.AlignVCenter)
                       | int(Qt.TextFlag.TextWordWrap), self._line)
        finally:
            p.end()
