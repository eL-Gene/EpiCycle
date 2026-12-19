"""Axis ticks in a feature's own units when the plotted values are rescaled.

The Workbench rescales a feature (``feature_stats.apply_transform``):
``log`` is ``log1p(x - shift)`` and ``sqrt`` is ``sqrt(x - shift)``, where
``shift`` is the column's minimum when it is negative and 0 otherwise.  Both
invert exactly; rank, z-score and clip do not invert to one raw value and
keep plain ticks.  The helpers here are Qt-free; ``UnitAxisItem`` is the
pyqtgraph axis that places its ticks at round raw values (3 · 30 · 300 …)
and labels them in the raw unit while the data stays rescaled.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

#: The rescale methods whose raw value is recoverable from the rescaled one.
INVERTIBLE = ("log", "sqrt")

#: The largest log-axis value the ticks invert: ``expm1`` overflows a
#: float64 just past 709, and a view zoomed out that far would otherwise
#: lose every tick.
LOG_AXIS_MAX = 700.0


def rescale_shift(raw_values, method: str) -> float:
    """The shift ``apply_transform`` used for *method* on *raw_values*
    (the finite minimum when it is negative, else 0); 0 for other methods."""
    if method not in INVERTIBLE:
        return 0.0
    arr = np.asarray(raw_values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size and finite.min() < 0:
        return float(finite.min())
    return 0.0


def forward(raw, method: str, shift: float = 0.0):
    """Raw → rescaled, as ``apply_transform`` does it (NaN kept)."""
    arr = np.asarray(raw, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if method == "log":
            return np.log1p(arr - shift)
        if method == "sqrt":
            return np.sqrt(arr - shift)
    return arr


def inverse(rescaled, method: str, shift: float = 0.0):
    """Rescaled → raw; the identity for a method that does not invert."""
    arr = np.asarray(rescaled, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        if method == "log":
            return np.expm1(arr) + shift
        if method == "sqrt":
            return arr * arr + shift
    return arr


def nice_raw_ticks(lo: float, hi: float, method: str,
                   max_ticks: int = 6) -> List[float]:
    """Round raw values between *lo* and *hi* to put ticks at.

    ``log``: a 1-3-10 series (… 3, 10, 30, 100 …) so equal steps on the
    axis read as equal factors; ``sqrt`` and the rest: a 1-2-5 series.
    At most *max_ticks* values; an empty list when the range is empty."""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return []
    if method == "log":
        start = max(lo, 0.0)
        ticks: List[float] = []
        # 1-3-10 from the decade under the low end
        decade = 10.0 ** math.floor(math.log10(max(hi, 1e-9)))
        decade = min(decade, 10.0 ** math.floor(math.log10(max(start, 1e-9)))
                     if start > 0 else decade)
        cand = []
        d = decade / 1000.0 if decade > 0 else 1.0
        while d <= hi * 1.0001 and len(cand) < 60:
            for m in (1.0, 3.0):
                v = m * d
                if lo <= v <= hi:
                    cand.append(v)
            d *= 10.0
        if 0.0 >= lo and 0.0 <= hi:
            cand.insert(0, 0.0)
        ticks = cand
        while len(ticks) > max_ticks:
            # keep every other of the 1-3 pairs: drop the 3s first
            threes = [t for t in ticks if t > 0 and
                      abs(math.log10(t / 3.0) - round(math.log10(t / 3.0))) < 1e-9]
            if threes and len(ticks) - len(threes) >= 2:
                ticks = [t for t in ticks if t not in threes]
            else:
                ticks = ticks[::2]
        return ticks
    # linear 1-2-5
    span = hi - lo
    raw_step = span / max(1, max_ticks - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    for mult in (1.0, 2.0, 5.0, 10.0):
        step = mult * mag
        if span / step <= max_ticks - 1:
            break
    first = math.ceil(lo / step) * step
    ticks = []
    v = first
    while v <= hi * (1 + 1e-9) and len(ticks) <= max_ticks:
        ticks.append(round(v, 10))
        v += step
    return ticks


def format_raw(value: float) -> str:
    """A raw tick's text: thousands separated, decimals only when needed."""
    if not math.isfinite(value):
        return ""
    # an inverted rescale gives 999.999…: rounded first, it takes the
    # same branch (and reads "1,000") as 3,000 beside it
    value = round(value, 6)
    if abs(value) >= 1e7:
        # past ten million a digit string stops being readable
        return f"{value:.0e}".replace("e+0", "e").replace("e+", "e")
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value))}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}".rstrip("0").rstrip(".")


def voxel_volume_parts(n_voxels, zyx) -> Optional[dict]:
    """The numbers of a voxel count's physical size, each through
    :func:`format_raw`: ``n`` (the count), ``um3`` (its volume in µm³ at
    the voxel size *zyx*, [z, y, x] µm), ``d`` (the diameter, in µm, of a
    ball of that volume) and ``z`` / ``y`` / ``x``.  ``None`` for a count
    of 0 or less, or a voxel size that is not three positive numbers."""
    try:
        n = float(n_voxels)
        z, y, x = (float(v) for v in zyx)
    except (TypeError, ValueError):
        return None
    if not (n > 0 and z > 0 and y > 0 and x > 0):
        return None
    um3 = n * z * y * x
    d = (6.0 * um3 / math.pi) ** (1.0 / 3.0)
    return {"n": format_raw(n), "um3": format_raw(um3), "d": format_raw(d),
            "z": format_raw(z), "y": format_raw(y), "x": format_raw(x)}


try:  # the Qt part; the helpers above need no Qt
    import pyqtgraph as pg

    class UnitAxisItem(pg.AxisItem):
        """A pyqtgraph axis whose ticks sit at round RAW values and read
        in the raw unit while the data it spans is rescaled.

        ``set_rescale(method, shift)`` with an invertible method turns it
        on; any other method (or ``None``) gives pyqtgraph's own ticks."""

        def __init__(self, orientation: str = "bottom", **kw):
            super().__init__(orientation, **kw)
            self._method = None
            self._shift = 0.0

        # The tick room is fixed (setHeight / setWidth), and pyqtgraph then
        # gives the axis title no room of its own: the title is drawn over
        # the tick numbers.  Here a shown title adds its own height to the
        # fixed room (pyqtgraph's own measure, 0.8 of its box), and a tick
        # number wider than the fixed width widens the left axis.
        def _label_room(self) -> float:
            label = getattr(self, "label", None)
            if label is None or not label.isVisible():
                return 0.0
            return label.boundingRect().height() * 0.8

        def _updateHeight(self):  # noqa: N802
            super()._updateHeight()
            if self.fixedHeight is None or not self.isVisible():
                return
            h = self.fixedHeight + self._label_room()
            self.setMaximumHeight(h)
            self.setMinimumHeight(h)

        def _updateWidth(self):  # noqa: N802
            super()._updateWidth()
            if self.fixedWidth is None or not self.isVisible():
                return
            ticks = (self.textWidth + self.style["tickTextOffset"][0]
                     if self.style["showValues"] else 0)
            w = max(self.fixedWidth, ticks) + self._label_room()
            self.setMaximumWidth(w)
            self.setMinimumWidth(w)

        def set_rescale(self, method, shift: float = 0.0) -> None:
            self._method = method if method in INVERTIBLE else None
            self._shift = float(shift or 0.0)
            self.picture = None
            self.update()

        @property
        def rescale(self) -> Tuple[object, float]:
            return self._method, self._shift

        def tickValues(self, minVal, maxVal, size):  # noqa: N802
            if self._method is None:
                return super().tickValues(minVal, maxVal, size)
            # Only the part of the view the rescale can come from gets
            # ticks: a square root is never below 0 (the padding and a pan
            # to negatives would square back to a large raw value), and a
            # log past LOG_AXIS_MAX does not invert to a finite number.
            if self._method == "sqrt":
                minVal = max(float(minVal), 0.0)
            elif self._method == "log":
                maxVal = min(float(maxVal), LOG_AXIS_MAX)
            if not maxVal > minVal:
                return [(max(1e-9, abs(maxVal - minVal)), [])]
            lo = float(inverse(minVal, self._method, self._shift))
            hi = float(inverse(maxVal, self._method, self._shift))
            n = max(2, min(8, int(size // 70)))
            raws = nice_raw_ticks(lo, hi, self._method, max_ticks=n)
            positions = [float(forward(r, self._method, self._shift))
                         for r in raws]
            spacing = (positions[1] - positions[0]) if len(positions) > 1 \
                else max(1e-9, maxVal - minVal)
            return [(spacing, positions)]

        def tickStrings(self, values, scale, spacing):  # noqa: N802
            if self._method is None:
                return super().tickStrings(values, scale, spacing)
            return [format_raw(float(inverse(v, self._method, self._shift)))
                    for v in values]

except Exception:  # pragma: no cover - pyqtgraph missing
    UnitAxisItem = None  # type: ignore
