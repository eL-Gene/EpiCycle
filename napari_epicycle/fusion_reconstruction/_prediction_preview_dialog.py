"""The prediction window of a Predict + Reconstruct row, and its loader.

Opened by the row's eye on a predicted patch (or "Show prediction…" in the
row's menu).  A non-modal window in the settings dialogs' family (the
step's accent, the dialog ground, the title line and the foot buttons):

* the header: the title with the guide's ``?`` at its right; one meta line
  (the run, the model, when, and the voxel size the pictures are drawn
  to); the tabs XY (top-down) / XZ (side) / YZ (side) and, set apart,
  All three;
* three equal cards -- what the model saw, the object probability, the
  flows -- each with its caption, a square well, its key row and one
  sentence (wrapped, never cut short).  In a pass tab each well shows that
  pass's plane at its true aspect, its long side fitting the well (XZ is
  z down / x across, YZ y down / z across, as the annotator's side
  panels); in All three each well holds the orthogonal-views cross (XY,
  YZ to its right, XZ below) at one scale with linked crosshairs, and
  scrolls rather than draw the median object under 10 px across;
* what the model saw is a composite of every channel it was given, each in
  its own colour, with one chip per channel in the key;
* one plane slider per shown pass under the cards (z for XY, y for XZ, x
  for YZ, counted from 0 as napari counts); moves are drawn on a 0 ms
  single-shot timer, so a fast drag draws once per event-loop turn, and
  each plane is stepped through to about twice its drawn size before it
  is coloured, so a move costs the same at any patch size;
* the foot: "Model details…" at the left (``on_details()``; hidden for a
  patch with no made-by record), Close at the right.

A tab change hands ``on_choice(view)`` to the caller (``"xy"`` /
``"xz"`` / ``"yz"`` / ``"all"``), which reads that tab's maps on a worker
and answers with :meth:`set_map`; a tab whose maps the window still holds
is shown at once, with no read.

The window opens 1180 px wide (never wider than its screen) and as tall as
its content at that width; it is never taller than its content at its
width (its maximum height follows its width) and never under 720 x 520;
it is the same size on every tab.

The window does no file I/O and holds no array file open: every array it
gets is in memory.  Every widget is parented; no lambda is connected; it
deletes itself on close.  Every word arrives in ``texts``
(``_step3_pr_text.PRED_TEXTS``).

:class:`PredictionPreviewWorker` runs ONE loader function of
``_prediction_preview`` on a ``QThread`` and answers ``loaded`` or
``failed``.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from qtpy.QtCore import QObject, QRect, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QPainter, QPixmap
from qtpy.QtWidgets import (
    QDialog, QFrame, QLabel, QPushButton, QSlider, QWidget,
)

from ..ui_shell import _map_keys as MK
from ..ui_shell import theme as _theme
from ..ui_shell._guides import guide_path
from . import _prediction_preview as PP

#: the guide the window's ``?`` opens, at the window's own section
GUIDE = "step3_predict_reconstruct_patch_state.md"
GUIDE_SECTION = "the-prediction-window"

# ── the grid: vertical gaps are 4 / 8 / 12 / 16 only ─────────────────────
MARGIN_L, MARGIN_T, MARGIN_R, MARGIN_B = _theme.DIALOG_MARGINS
TITLE_H = 24
META_LINE_H = 14
TABS_H = 24
GAP_TITLE_META = 4
GAP_META_TABS = 8
GAP_TABS_CARDS = 12
CARD_GAP = 12
#: card padding: every caption, key and sentence starts at card + 8
PAD = 8
CAP_H = 12
KEY_GAP = 12
KTITLE_GAP = 4
KTITLE_H = 12
LINE_H = 14
SLIDER_GAP = 12
SLIDER_H = 20
FOOT_GAP = 16
FOOT_H = 32
BUTTON_W = 118
#: the window's default width and its minimum
DEFAULT_W = 1180
MIN_W, MIN_H = 720, 520
MIN_WELL = 60
#: the three cards, left to right
CARDS = ("input", "prob", "flows")
_AXIS_INDEX = {"z": 0, "y": 1, "x": 2}

_META_STYLE = (f"color: {MK.TEXT_BODY}; font-size: 11px;"
               " background: transparent;")
_SMALL_STYLE = (f"color: {MK.TEXT_SMALL}; font-size: 10px;"
                " background: transparent;")
_NUM_STYLE = (f"color: {MK.TEXT_NUM}; font-size: 11px; {_theme.MONO_FONT}"
              " background: transparent;")


def _window_style(accent: str) -> str:
    """The settings dialogs' sheet in *accent*, plus the cards, the tabs
    and the sliders."""
    return (
        _theme.settings_dialog_style(accent)
        + f"QFrame#predCard {{ background: {MK.CARD_FILL};"
        f" border: 1px solid {MK.CARD_EDGE}; border-radius: 4px; }}"
        "QPushButton#predTab { background: transparent; border: none;"
        " border-bottom: 2px solid transparent; border-radius: 0;"
        f" color: {MK.TEXT_SMALL}; font-size: 11px; padding: 0 2px 4px 2px;"
        " min-width: 0; }"
        f"QPushButton#predTab:checked {{ color: {MK.TEXT_TITLE};"
        f" border-bottom: 2px solid {accent}; }}"
        f"QPushButton#predTab:hover:!checked {{ color: {MK.TEXT_HOVER}; }}"
        f"QPushButton#predTab:disabled {{ color: {MK.TEXT_DISABLED}; }}"
        "QSlider::groove:horizontal { height: 4px; border-radius: 2px;"
        " background: rgba(255, 255, 255, 0.15); }"
        "QSlider::handle:horizontal { width: 12px; height: 12px;"
        f" margin: -4px 0; border-radius: 6px; background: {accent}; }}"
        "QSlider::handle:horizontal:disabled {"
        f" background: {MK.TEXT_DISABLED}; }}"
    )


_LUT: Optional[np.ndarray] = None


def magma_lut() -> np.ndarray:
    """napari's magma as a ``(256, 3)`` uint8 table, built once."""
    global _LUT
    if _LUT is None:
        try:
            from napari.utils.colormaps import ensure_colormap
            rgba = np.asarray(ensure_colormap("magma").map(
                np.linspace(0.0, 1.0, 256)), dtype=np.float64)
            _LUT = np.clip(np.rint(rgba[:, :3] * 255.0), 0, 255).astype(
                np.uint8)
        except Exception as exc:      # noqa: BLE001 -- a grey ramp then
            print(f"[STEP3-PRED] magma colour table unavailable: {exc!r}")
            ramp = np.arange(256, dtype=np.uint8)
            _LUT = np.stack([ramp, ramp, ramp], axis=-1)
    return _LUT


def to_pixmap(rgb: np.ndarray) -> QPixmap:
    """A ``QPixmap`` of a ``uint8 (rows, cols, 3)`` picture (contiguous,
    its row stride given, copied before the array can go away)."""
    return QPixmap.fromImage(MK.to_qimage(rgb))


# ── the pictures (Qt-free: a plane cut, stepped through, coloured, sized) ─
def input_picture(image: Dict[str, Any], channels: Sequence, pass_: str,
                  i: int, width: int, height: int) -> np.ndarray:
    """What the model saw on plane *i*: every channel in its colour."""
    planes = [PP.plane(image[ch[2]], pass_, i) for ch in channels]
    rs, cs = MK.thin_steps(planes[0].shape, width, height)
    planes = [MK.thin2(p, rs, cs) for p in planes]
    rgb = PP.render_composite(planes, [ch[1] for ch in channels])
    return MK.resize_axes(rgb, width, height)


def prob_picture(the_map: Dict[str, Any], pass_: str, i: int, width: int,
                 height: int) -> np.ndarray:
    pl = PP.plane(the_map["prob"], pass_, i)
    rs, cs = MK.thin_steps(pl.shape, width, height)
    rgb = PP.render_prob(MK.thin2(pl, rs, cs), magma_lut())
    return MK.resize_axes(rgb, width, height)


def flow_picture(the_map: Dict[str, Any], pass_: str, i: int, width: int,
                 height: int) -> np.ndarray:
    down, across = PP.flow_plane(the_map["comps"], pass_, i)
    rs, cs = MK.thin_steps(down.shape, width, height)
    rgb = PP.render_flow(MK.thin2(down, rs, cs), MK.thin2(across, rs, cs),
                         the_map["lo"], the_map["hi"])
    return MK.resize_axes(rgb, width, height)


class PredictionPreviewWorker(QObject):
    """Runs ``fn(*args)`` once (``run``) and answers ``loaded(result)`` or
    ``failed((kind, detail[, view]))`` -- *kind* ``"too_large"`` (*detail*
    the patch's Z, Y, X, *view* the tab whose limit it is over) or
    ``"error"`` (*detail* the error's text)."""

    loaded = Signal(object)
    failed = Signal(object)

    def __init__(self, fn: Callable, args: Tuple):
        super().__init__()
        self._fn = fn
        self._args = tuple(args)

    def run(self) -> None:
        try:
            result = self._fn(*self._args)
        except PP.PreviewTooLarge as exc:
            self.failed.emit(("too_large", exc.shape, exc.view))
            return
        except Exception as exc:      # noqa: BLE001 -- said in the window
            print(f"[STEP3-PRED] read failed: {type(exc).__name__}: {exc}")
            self.failed.emit(("error", f"{type(exc).__name__}: {exc}"))
            return
        self.loaded.emit(result)


class _Tab(QPushButton):
    """One tab: a checkable button that names its view when clicked (no
    button group: a group takes the Tab focus from its unchecked
    buttons)."""

    picked = Signal(str)

    def __init__(self, parent: QWidget, key: str, text: str):
        super().__init__(text, parent)
        self.key = key
        self.setCheckable(True)
        self.setObjectName("predTab")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(self._on_clicked)

    def _on_clicked(self, _checked: bool = False) -> None:
        self.picked.emit(self.key)


class _TabRow(QWidget):
    """The tabs on one 1 px hairline (the checked tab's 2 px underline sits
    ON it: one rule); the last tab set apart by a 1 px divider and 24 px."""

    GAP = 24

    def __init__(self, parent: QWidget, words: Sequence[Tuple[str, str]]):
        super().__init__(parent)
        self.tabs: Dict[str, _Tab] = {}
        for key, text in words:
            self.tabs[key] = _Tab(self, key, text)
        self.divider = QFrame(self)
        self.divider.setFixedWidth(1)
        self.divider.setStyleSheet(f"background: {MK.DIVIDER}; border: none;")

    def set_current(self, key: str) -> None:
        for k, tab in self.tabs.items():
            tab.setChecked(k == key)

    def current(self) -> str:
        return next((k for k, t in self.tabs.items() if t.isChecked()), "")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()

    def _place(self) -> None:
        h = self.height()
        x = 0
        keys = list(self.tabs)
        for n, key in enumerate(keys):
            tab = self.tabs[key]
            tab.ensurePolished()
            w = tab.fontMetrics().horizontalAdvance(tab.text()) + 4
            if n == len(keys) - 1 and n > 0:
                self.divider.setGeometry(x - self.GAP + 12, 4, 1, 14)
                x += 12
            tab.setGeometry(x, 0, w, h)
            x += w + self.GAP

    def paintEvent(self, _event):
        p = QPainter(self)
        try:
            p.fillRect(QRect(0, self.height() - 1, self.width(), 1),
                       QColor(MK.HAIRLINE))
        finally:
            p.end()


class PredictionPreviewDialog(QDialog):
    """``PredictionPreviewDialog(parent, *, title, texts, on_choice,
    on_details, details=True, spacing=None, object_um=None)``; the caller
    shows it (non-modal).  *spacing* is the patch's voxel size ``(z, y,
    x)`` in µm (``None``: each voxel drawn as a cube, no scale bar);
    *object_um* overrides the median object's size (otherwise the
    recorded diameter, read with the first answer)."""

    def __init__(self, parent, *, title: str, texts: Dict[str, Any],
                 on_choice: Callable[[str], Any],
                 on_details: Callable[[], Any], details: bool = True,
                 spacing: Optional[Sequence[float]] = None,
                 object_um: Optional[float] = None,
                 accent: str = _theme.AMBER):
        super().__init__(parent)
        self._texts = dict(texts or {})
        self._on_choice = on_choice
        self._on_details = on_details
        self._accent = accent
        self._spacing = self._clean_spacing(spacing)
        self._object_override = object_um
        self._diameter_px: Optional[float] = None
        self._image: Optional[Dict[str, Any]] = None
        self._channels: list = []
        self._maps: Dict[str, Dict[str, Any]] = {}
        self._shape: Optional[Tuple[int, int, int]] = None
        self._view = PP.PASSES[0]
        self._pos = {"z": 0, "y": 0, "x": 0}
        self._lines: Dict[str, str] = {}
        self._failed = False
        self._msg = {k: self._t("loading") for k in CARDS}
        #: the cards whose message is a failure or a refusal (their key
        #: and sentence are hidden: they describe a picture not there)
        self._fail: set = set()
        self._cross_cache: Dict[Tuple[str, str], Tuple[Tuple, np.ndarray]] \
            = {}
        self._cross_key: Optional[Tuple] = None
        #: the wells centred on the crosshairs for the current layout
        self._centred: set = set()
        self._linked: set = set()
        self._syncing = False
        self._well_side = 0
        self._geom: Dict[str, Any] = {}
        #: the last pictures drawn (the tests and the driver read them):
        #: the input, the probability, the flows; in All three, per card
        #: and pass
        self.last_left: Optional[np.ndarray] = None
        self.last_right: Optional[np.ndarray] = None
        self.last_flows: Optional[np.ndarray] = None
        self.last_cross: Dict[str, Dict[str, np.ndarray]] = {}

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle(title)
        self.setStyleSheet(_window_style(accent))
        self.setMinimumSize(MIN_W, MIN_H)

        # ── the header ─────────────────────────────────────────────────
        self._title = str(title)
        self.title_label = QLabel(title, parent=self)
        self.title_label.setStyleSheet(_theme.DIALOG_TITLE_STYLE)
        self.title_label.setToolTip(self._title)
        _help_title = self._t("window_title") or title
        self.help_btn = _theme.help_button(
            self, str(guide_path(GUIDE)), _help_title,
            accent=accent, tooltip=f"Help: {_help_title}",
            section=GUIDE_SECTION, crumb=self._t("help_crumb") or None)
        self.meta_label = QLabel(self._t("loading"), parent=self)
        self.meta_label.setWordWrap(True)
        self.meta_label.setStyleSheet(_META_STYLE)
        self.tab_row = _TabRow(self, [
            ("xy", self._t("pass_xy")), ("xz", self._t("pass_xz")),
            ("yz", self._t("pass_yz")), ("all", self._t("view_all"))])
        for tab in self.tab_row.tabs.values():
            tab.picked.connect(self.set_view)
        self.tab_row.set_current(self._view)

        # ── the three cards ────────────────────────────────────────────
        caps = {"input": self._t("cap_input"), "prob": self._t("cap_prob"),
                "flows": self._t("cap_flows")}
        sents = {"input": self._t("sent_input"),
                 "prob": self._t("sent_prob"),
                 "flows": self._t("sent_flows")}
        self.cards: Dict[str, QFrame] = {}
        self.captions: Dict[str, QLabel] = {}
        self.wells: Dict[str, MK.PlaneWell] = {}
        self.sentences: Dict[str, QLabel] = {}
        self.keys: Dict[str, QWidget] = {}
        for kind in CARDS:
            card = QFrame(self)
            card.setObjectName("predCard")
            self.cards[kind] = card
            self.captions[kind] = _theme.panel_card_header(caps[kind], card)
            self.wells[kind] = MK.PlaneWell(card, accent=accent,
                                            bar_text=self._t("scale_bar"))
            sentence = QLabel(sents[kind], parent=card)
            sentence.setWordWrap(True)
            sentence.setStyleSheet(_SMALL_STYLE)
            sentence.setAlignment(Qt.AlignmentFlag.AlignLeft
                                  | Qt.AlignmentFlag.AlignTop)
            self.sentences[kind] = sentence
        self.keys["input"] = MK.RampKey(
            self.cards["input"], low=self._t("ramp_low"),
            high=self._t("ramp_high"))
        self.keys["prob"] = MK.ProbBar(
            self.cards["prob"], lut=magma_lut(), accent=accent,
            scale=MK.SCALE_LOGIT, low_word=self._t("bar_low"),
            high_word=self._t("bar_high"), mark_word=self._t("bar_mark"))
        self.keys["prob"].setToolTip(self._t("bar_tip"))
        self.keys["flows"] = MK.FlowKey(
            self.cards["flows"], render_flow=PP.render_flow,
            line=self._t("flow_line"),
            swatch_tip=self._t("flow_swatch_tip"))
        self.bar_title = QLabel(self._t("bar_title"),
                                parent=self.cards["prob"])
        self.bar_title.setStyleSheet(_SMALL_STYLE)
        self.bar_title.setToolTip(self._t("bar_tip"))

        # ── the plane sliders (one per shown pass) ─────────────────────
        self.sliders: Dict[str, QSlider] = {}
        self.slider_letters: Dict[str, QLabel] = {}
        self.slider_counts: Dict[str, QLabel] = {}
        moved = {"z": self._on_z_moved, "y": self._on_y_moved,
                 "x": self._on_x_moved}
        for axis in ("z", "y", "x"):
            letter = QLabel(parent=self)
            letter.setText(axis)
            letter.setStyleSheet(_NUM_STYLE)
            slider = QSlider(Qt.Orientation.Horizontal, self)
            slider.setRange(0, 0)
            slider.setEnabled(False)
            count = QLabel(parent=self)
            count.setStyleSheet(_NUM_STYLE)
            count.setAlignment(Qt.AlignmentFlag.AlignRight
                               | Qt.AlignmentFlag.AlignVCenter)
            slider.valueChanged.connect(moved[axis])
            self.sliders[axis] = slider
            self.slider_letters[axis] = letter
            self.slider_counts[axis] = count
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(0)
        self._render_timer.timeout.connect(self._render)

        # ── the foot ───────────────────────────────────────────────────
        self.details_btn = QPushButton(self._t("details"), self)
        self.close_btn = QPushButton(self._t("close"), self)
        for btn in (self.details_btn, self.close_btn):
            btn.setStyleSheet(_theme._DIALOG_BTN_CANCEL)
            btn.setFixedSize(BUTTON_W, FOOT_H)
        self.details_btn.clicked.connect(self._on_details_clicked)
        self.details_btn.setVisible(bool(details))
        self.close_btn.setDefault(True)
        self.close_btn.clicked.connect(self.close)

        self.set_loading()
        self._fit()

    # ── words ──────────────────────────────────────────────────────────
    def _t(self, key: str) -> str:
        value = self._texts.get(key, "")
        return value if isinstance(value, str) else ""

    def _view_name(self, pass_: str) -> str:
        names = self._texts.get("view_names")
        if isinstance(names, dict) and pass_ in names:
            return str(names[pass_])
        return pass_.upper()

    @staticmethod
    def _clean_spacing(spacing) -> Optional[Tuple[float, float, float]]:
        try:
            out = tuple(float(v) for v in spacing)
        except (TypeError, ValueError):
            return None
        if len(out) != 3 or not all(v > 0 and math.isfinite(v)
                                    for v in out):
            return None
        return out

    def _set_meta(self) -> None:
        sp = self._spacing
        if sp is None:
            voxel = self._t("meta_no_voxel")
        else:
            voxel = self._t("meta_voxel").format(
                z=f"{sp[0]:g}", y=f"{sp[1]:g}", x=f"{sp[2]:g}")
        line1 = str(self._lines.get("line1") or "")
        text = self._t("meta").format(line1=line1, voxel=voxel) if line1 \
            else voxel
        self.meta_label.setText(text)
        self.meta_label.setToolTip(str(self._lines.get("line2") or ""))

    # ── what the caller tells the window ───────────────────────────────
    def current_choice(self) -> str:
        """The tab shown: ``"xy"``, ``"xz"``, ``"yz"`` or ``"all"``."""
        return self._view

    def object_size(self) -> float:
        """The median object's size the All-three floor uses (µm; voxels
        with no voxel size)."""
        if self._object_override is not None and \
                float(self._object_override) > 0:
            return float(self._object_override)
        return MK.object_size(self._diameter_px, self._spacing)

    def set_loading(self) -> None:
        """Every card says "Loading…" (the first read)."""
        for kind in CARDS:
            self._msg[kind] = self._t("loading")
        self._fail.clear()
        self._render_now()

    def set_loading_map(self) -> None:
        """The two map cards say what is loading; the tabs stay live (a
        newer choice wins)."""
        if self._view == "all":
            text = self._t("loading_all")
        else:
            text = self._t("loading_map").format(
                view=self._view_name(self._view))
        self._msg["prob"] = self._msg["flows"] = text
        self._fail -= {"prob", "flows"}
        self._render_now()

    def set_image(self, payload: Dict[str, Any]) -> None:
        """The first read's answer: the provenance, the model's input (or
        the shape-changed sentence), the tab's maps."""
        self._lines = dict(payload.get("lines") or {})
        self._set_meta()
        self._diameter_px = payload.get("diameter_px")
        self._image = payload.get("image")
        shape = payload.get("shape")
        if shape:
            self._shape = tuple(int(s) for s in shape)
        if self._image is None and payload.get("shape_changed"):
            self._msg["input"] = self._t("shape_changed")
            self._fail.add("input")
            self._channels = []
        else:
            self._msg["input"] = ""
            self._fail.discard("input")
            self._channels = PP.input_channels(self._image)
        ramp = self.keys["input"]
        ramp.set_channels([(ch[0], ch[1], ch[3]) for ch in self._channels],
                          PP.channel_note(self._image))
        tip = [str(payload.get("caption") or ""),
               str(self._lines.get("line2") or "")]
        ramp.setToolTip("\n".join(t for t in tip if t))
        the_map = payload.get("map")
        self._reset_sliders()
        if the_map is not None:
            self.set_map(the_map)
        else:
            self._render_now()
        self._grow()

    def set_map(self, the_map: Dict[str, Any], *,
                reset_slider: bool = False,
                view: Optional[str] = None) -> None:
        """A tab's maps (one pass, or ``{"pass": "all", "passes": ...}``);
        the passes the shown tab does not need are not kept.  *view* is the
        tab the read was for: an answer for a tab no longer shown is
        dropped (the user moved on to a tab the window held)."""
        if view is not None and view != self._view:
            print(f"[STEP3-PRED] an answer for {view} dropped: "
                  f"{self._view} is shown")
            return
        if the_map.get("pass") == "all":
            items = list((the_map.get("passes") or {}).values())
        else:
            items = [the_map]
        need = PP.view_passes(self._view)
        for m in items:
            if m.get("pass") in need:
                self._maps[m["pass"]] = m
        shape = the_map.get("shape")
        if shape and self._shape is None:
            self._shape = tuple(int(s) for s in shape)
            reset_slider = True
        if reset_slider:
            self._reset_sliders()
        if all(p in self._maps for p in need):
            self._msg["prob"] = self._msg["flows"] = ""
            self._fail -= {"prob", "flows"}
            for kind in ("prob", "flows"):
                self.wells[kind].setToolTip("")
        self._render_now()

    def set_failed(self, text: str, detail: str = "") -> None:
        """The first read failed: every card carries the sentence (what
        went wrong, *detail*, in its tooltip), and there is nothing to
        choose."""
        self._failed = True
        self.meta_label.setText("")
        for kind in CARDS:
            self._msg[kind] = str(text)
            self.wells[kind].setToolTip(str(detail or ""))
        self._fail = set(CARDS)
        for tab in self.tab_row.tabs.values():
            tab.setEnabled(False)
        for slider in self.sliders.values():
            slider.setEnabled(False)
        self._render_now()

    def set_map_failed(self, text: str, detail: str = "",
                       view: Optional[str] = None) -> None:
        """A tab's read failed, or was refused: the map cards say why (what
        went wrong, *detail*, in their tooltip).  *view* is the tab the
        read was for: a failure of a tab no longer shown is dropped."""
        if view is not None and view != self._view:
            print(f"[STEP3-PRED] a failure of {view} dropped: "
                  f"{self._view} is shown")
            return
        for p in PP.view_passes(self._view):
            self._maps.pop(p, None)
        self._msg["prob"] = self._msg["flows"] = str(text)
        self._fail |= {"prob", "flows"}
        for kind in ("prob", "flows"):
            self.wells[kind].setToolTip(str(detail or ""))
        self._render_now()

    def set_view(self, view: str) -> None:
        """Show a tab; its maps are asked for unless the window holds
        them."""
        view = str(view)
        if view not in PP.VIEWS or self._failed:
            self.tab_row.set_current(self._view)
            return
        if view == self._view:
            self.tab_row.set_current(view)
            return
        self._view = view
        self.tab_row.set_current(view)
        need = PP.view_passes(view)
        self._maps = {p: m for p, m in self._maps.items() if p in need}
        self._cross_cache = {}
        self._cross_key = None
        self._centred = set()
        self.last_cross = {}
        self._layout()
        if all(p in self._maps for p in need):
            self._msg["prob"] = self._msg["flows"] = ""
            self._fail -= {"prob", "flows"}
            self._render_now()
            return
        self.set_loading_map()
        try:
            self._on_choice(view)
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP3-PRED] choice failed: {type(exc).__name__}: {exc}")

    # ── the sliders ────────────────────────────────────────────────────
    def _reset_sliders(self) -> None:
        """Each slider's range follows the patch; it starts in the
        middle."""
        if self._shape is None:
            return
        for axis, slider in self.sliders.items():
            n = int(self._shape[_AXIS_INDEX[axis]])
            was = slider.blockSignals(True)
            try:
                slider.setRange(0, max(n - 1, 0))
                slider.setValue(n // 2)
            finally:
                slider.blockSignals(was)
            slider.setEnabled(n > 1 and not self._failed)
            self._pos[axis] = slider.value()
            self._set_count(axis)

    def _set_count(self, axis: str) -> None:
        if self._shape is None:
            self.slider_counts[axis].setText("")
            return
        n = int(self._shape[_AXIS_INDEX[axis]])
        self.slider_counts[axis].setText(self._t("slider_count").format(
            i=self.sliders[axis].value(), n=max(n - 1, 0)))

    def _on_z_moved(self, value: int) -> None:
        self._slider_moved("z", value)

    def _on_y_moved(self, value: int) -> None:
        self._slider_moved("y", value)

    def _on_x_moved(self, value: int) -> None:
        self._slider_moved("x", value)

    def _slider_moved(self, axis: str, value: int) -> None:
        self._pos[axis] = int(value)
        self._set_count(axis)
        self._render_timer.start()

    def plane_index(self, pass_: str) -> int:
        return self._pos[PP.SLIDER_AXIS[pass_]]

    # ── drawing ────────────────────────────────────────────────────────
    def _render_now(self) -> None:
        self._render_timer.stop()
        self._render()

    def _show_card_words(self) -> None:
        """A failed or refused card hides its key, its bar line and its
        sentence (they describe a picture that is not there)."""
        for kind in CARDS:
            shown = kind not in self._fail
            for w in (self.keys[kind], self.sentences[kind]):
                if w.isHidden() == shown:
                    w.setVisible(shown)
            if kind == "prob":
                self.bar_title.setVisible(shown)

    def _render(self) -> None:
        self._show_card_words()
        for kind in CARDS:
            if self._msg[kind]:
                well = self.wells[kind]
                if well.message() != self._msg[kind]:
                    well.set_message(self._msg[kind])
        if self._shape is None or self._well_side <= 0:
            return
        if self._view == "all":
            self._render_cross()
        else:
            self._render_pass(self._view)

    def _render_pass(self, pass_: str) -> None:
        i = self.plane_index(pass_)
        w, h, s = MK.fit_well(
            MK.plane_extent(self._shape, self._spacing, pass_),
            self._well_side)
        bar = self._spacing is not None
        if not self._msg["input"] and self._image is not None \
                and self._channels:
            self.last_left = input_picture(self._image, self._channels,
                                           pass_, i, w, h)
            self.wells["input"].set_picture(self.last_left, s, bar)
        m = self._maps.get(pass_)
        if m is None:
            return
        if not self._msg["prob"] and "prob" in m:
            self.last_right = prob_picture(m, pass_, i, w, h)
            self.wells["prob"].set_picture(self.last_right, s, bar)
        if not self._msg["flows"] and "comps" in m:
            self.last_flows = flow_picture(m, pass_, i, w, h)
            self.wells["flows"].set_picture(self.last_flows, s, bar)

    def _cross_picture(self, kind: str, pass_: str, i: int, w: int,
                       h: int) -> Optional[np.ndarray]:
        key = (kind, pass_)
        want = (i, w, h)
        hit = self._cross_cache.get(key)
        if hit is not None and hit[0] == want:
            return hit[1]
        if kind == "input":
            if self._image is None or not self._channels:
                return None
            rgb = input_picture(self._image, self._channels, pass_, i, w, h)
        else:
            m = self._maps.get(pass_)
            if m is None:
                return None
            if kind == "prob":
                rgb = prob_picture(m, pass_, i, w, h)
            elif "comps" in m:
                rgb = flow_picture(m, pass_, i, w, h)
            else:
                return None
        self._cross_cache[key] = (want, rgb)
        return rgb

    def _render_cross(self) -> None:
        lay = MK.cross_layout(self._shape, self._spacing, self._well_side,
                              self.object_size())
        pos = (self._pos["z"], self._pos["y"], self._pos["x"])
        readout = self._t("readout").format(z=pos[0], y=pos[1], x=pos[2])
        bar = self._spacing is not None
        if self._cross_key != (lay["full_w"], lay["full_h"],
                               self._well_side):
            self._centred = set()
        self._cross_key = (lay["full_w"], lay["full_h"], self._well_side)
        for kind in CARDS:
            if self._msg[kind]:
                continue
            pics = {}
            for pass_ in PP.PASSES:
                _x, _y, w, h = lay["rects"][pass_]
                pics[pass_] = self._cross_picture(
                    kind, pass_, self.plane_index(pass_), w, h)
            if any(v is None for v in pics.values()):
                continue
            well = self.wells[kind]
            well.set_cross(lay, pics, pos, self._shape, readout, bar)
            self.last_cross[kind] = pics
            self._link_scroll(well)
            if lay["scroll"] and kind not in self._centred:
                # each well once per layout, when its pictures arrive (a
                # map card's arrive after the input's); the cross's own
                # 1 px margin is part of the scrolled canvas
                e = MK.WELL_EDGE
                well.centre_on(
                    e + MK.crosshair_px(pos[2], self._shape[2], lay["xy_w"]),
                    e + MK.crosshair_px(pos[1], self._shape[1],
                                        lay["xy_h"]))
                self._centred.add(kind)

    def _link_scroll(self, well: MK.PlaneWell) -> None:
        """The three wells' scroll bars move together (the bars are Qt's
        own children: the well keeps them, the slots are bound
        methods)."""
        if well.hbar is None or id(well) in self._linked:
            return
        # a well linked late starts where the others are
        for other in self.wells.values():
            if other is not well and id(other) in self._linked \
                    and other.is_scrolling():
                well.hbar.setValue(other.hbar.value())
                well.vbar.setValue(other.vbar.value())
                break
        self._linked.add(id(well))
        well.hbar.valueChanged.connect(self._on_hscroll)
        well.vbar.valueChanged.connect(self._on_vscroll)

    def _on_hscroll(self, value: int) -> None:
        self._sync_scroll("hbar", value)

    def _on_vscroll(self, value: int) -> None:
        self._sync_scroll("vbar", value)

    def _sync_scroll(self, which: str, value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            for well in self.wells.values():
                bar = getattr(well, which)
                if bar is not None and bar.value() != value:
                    bar.setValue(value)
        finally:
            self._syncing = False

    # ── the foot ───────────────────────────────────────────────────────
    def _on_details_clicked(self) -> None:
        try:
            self._on_details()
        except Exception as exc:      # noqa: BLE001
            print(f"[STEP3-PRED] details failed: {type(exc).__name__}: {exc}")

    # ── size and layout ────────────────────────────────────────────────
    @staticmethod
    def _lines_for(label: QLabel, width: int, texts: Sequence[str]) -> int:
        """The most lines any of *texts* wraps to at *width* in *label*'s
        font."""
        label.ensurePolished()
        fm = label.fontMetrics()
        wrap = Qt.TextFlag.TextWordWrap
        flags = int(getattr(wrap, "value", wrap))
        lines = 1
        step = max(fm.lineSpacing(), 1)
        for text in texts:
            if not text:
                continue
            r = fm.boundingRect(QRect(0, 0, max(int(width), 10), 100000),
                                flags, text)
            lines = max(lines, int(math.ceil(r.height() / step)))
        return lines

    @staticmethod
    def _columns(width: int) -> Tuple[int, int, int]:
        """``(body width, card width, card inner width)`` at *width*."""
        body = width - MARGIN_L - MARGIN_R
        card = (body - 2 * CARD_GAP) // 3
        return body, card, card - 2 * PAD

    def sentence_lines(self, width: Optional[int] = None) -> int:
        """The most lines a card's sentence takes at the window *width*."""
        _b, _c, inner = self._columns(self.width() if width is None
                                      else width)
        return self._lines_for(self.sentences["prob"], inner,
                               [s.text() for s in self.sentences.values()])

    def _top(self, width: int) -> Tuple[int, int]:
        body = width - MARGIN_L - MARGIN_R
        meta_h = META_LINE_H * self._lines_for(
            self.meta_label, body, [self.meta_label.text()])
        top = (MARGIN_T + TITLE_H + GAP_TITLE_META + meta_h + GAP_META_TABS
               + TABS_H + GAP_TABS_CARDS)
        return top, meta_h

    def key_height(self, width: int) -> int:
        """The key row's height at the window *width*: 36 px, more when the
        chips' note wraps (the same in every card)."""
        _b, _c, inner = self._columns(width)
        return max(MK.KEY_H, self.keys["input"].height_for(inner))

    def _card_fixed(self, width: int) -> Tuple[int, int]:
        sent_h = LINE_H * self.sentence_lines(width)
        fixed = (PAD + CAP_H + PAD + KEY_GAP + self.key_height(width)
                 + KTITLE_GAP + KTITLE_H + PAD + sent_h + PAD)
        return fixed, sent_h

    @staticmethod
    def _bottom() -> int:
        return SLIDER_GAP + SLIDER_H + FOOT_GAP + FOOT_H + MARGIN_B

    def content_height(self, width: int) -> int:
        """The window's height at *width* with each well a full square of
        the card's inner width: its maximum height there."""
        _b, _c, inner = self._columns(width)
        top, _m = self._top(width)
        fixed, _s = self._card_fixed(width)
        return top + fixed + max(inner, MIN_WELL) + self._bottom()

    def _screen_room(self) -> Tuple[int, int]:
        """The room on the window's screen (its available area less a
        margin)."""
        screen = self.screen()
        if screen is None:
            return (10 ** 6, 10 ** 6)
        area = screen.availableGeometry()
        return (max(area.width() - 20, 200), max(area.height() - 40, 200))

    def _min_size(self) -> Tuple[int, int]:
        """720 x 520, or the screen's room when it is smaller (a 516 px
        tall screen still shows the foot)."""
        room_w, room_h = self._screen_room()
        return (min(MIN_W, room_w), min(MIN_H, room_h))

    def _max_height(self, width: int) -> int:
        return max(self._min_size()[1],
                   min(self.content_height(width), self._screen_room()[1]))

    def _fit(self) -> None:
        room_w, _room_h = self._screen_room()
        self.setMinimumSize(*self._min_size())
        width = max(self._min_size()[0], min(DEFAULT_W, room_w))
        height = self._max_height(width)
        self.setMaximumHeight(height)
        self.resize(width, height)
        self._layout()

    def _grow(self) -> None:
        """When the new texts need more room (a meta line that wraps), the
        window grows to its content's height at its width -- never
        shorter, so nothing jumps."""
        need = self._max_height(self.width())
        if need != self.maximumHeight():
            self.setMaximumHeight(need)
        if need > self.height():
            self.resize(self.width(), need)
        self._layout()

    def _layout(self) -> None:
        W, H = self.width(), self.height()
        body, cw, inner = self._columns(W)
        top, meta_h = self._top(W)
        y = MARGIN_T
        self.title_label.setGeometry(MARGIN_L, y, body - 30, TITLE_H)
        # a long patch name keeps its start and its end (the tooltip has
        # all of it)
        self.title_label.ensurePolished()
        self.title_label.setText(self.title_label.fontMetrics().elidedText(
            self._title, Qt.TextElideMode.ElideMiddle, body - 30))
        self.help_btn.move(W - MARGIN_R - self.help_btn.width(), y + 1)
        y += TITLE_H + GAP_TITLE_META
        # one pixel more than the grid's line: a descender is never cut
        self.meta_label.setGeometry(MARGIN_L, y, body, meta_h + 1)
        y += meta_h + GAP_META_TABS
        self.tab_row.setGeometry(MARGIN_L, y, body, TABS_H)
        fixed, sent_h = self._card_fixed(W)
        key_h = self.key_height(W)
        room = H - top - self._bottom() - fixed
        well_h = max(MIN_WELL, min(inner, room))
        card_h = fixed + well_h
        xs = (0, cw + CARD_GAP, body - cw)
        for k, kind in enumerate(CARDS):
            card = self.cards[kind]
            card.setGeometry(MARGIN_L + xs[k], top, cw, card_h)
            self.captions[kind].setGeometry(PAD, PAD, inner, CAP_H)
            wy = PAD + CAP_H + PAD
            # the well widget carries a 1 px edge of card around the well
            e = MK.WELL_EDGE
            self.wells[kind].setGeometry(PAD - e, wy - e, inner + 2 * e,
                                         well_h + 2 * e)
            ky = wy + well_h + KEY_GAP
            self.keys[kind].setGeometry(
                PAD, ky, inner, key_h if kind == "input" else MK.KEY_H)
            if kind == "prob":
                # two pixels more than the grid's line: descenders
                self.bar_title.setGeometry(PAD, ky + key_h + KTITLE_GAP,
                                           inner, KTITLE_H + 2)
            self.sentences[kind].setGeometry(
                PAD, ky + key_h + KTITLE_GAP + KTITLE_H + PAD, inner,
                sent_h)
        ys = top + card_h + SLIDER_GAP
        if self._view == "all":
            spans = {axis: (MARGIN_L + xs[k], cw)
                     for k, axis in enumerate(("z", "y", "x"))}
        else:
            spans = {PP.SLIDER_AXIS[self._view]: (MARGIN_L, body)}
        for axis in ("z", "y", "x"):
            shown = axis in spans
            for w in (self.slider_letters[axis], self.sliders[axis],
                      self.slider_counts[axis]):
                w.setVisible(shown)
            if not shown:
                continue
            x0, w = spans[axis]
            self.slider_letters[axis].setGeometry(x0, ys, 12, SLIDER_H)
            self.slider_counts[axis].setGeometry(x0 + w - 76, ys, 76,
                                                 SLIDER_H)
            self.sliders[axis].setGeometry(x0 + 18, ys, w - 18 - 84,
                                           SLIDER_H)
        fy = H - MARGIN_B - FOOT_H
        self.details_btn.setGeometry(MARGIN_L, fy, BUTTON_W, FOOT_H)
        self.close_btn.setGeometry(W - MARGIN_R - BUTTON_W, fy, BUTTON_W,
                                   FOOT_H)
        side = min(inner, well_h)
        self._geom = {"body": body, "card": (cw, card_h), "inner": inner,
                      "well": side, "well_h": well_h, "top": top,
                      "key_h": key_h,
                      "slider_y": ys, "foot_y": fy, "sent_h": sent_h,
                      "spare_above_foot": fy - (ys + SLIDER_H) - FOOT_GAP}
        if side != self._well_side:
            self._well_side = side
            self._cross_cache = {}
            self._cross_key = None
            self._render_now()

    def geometry_report(self) -> Dict[str, Any]:
        """The layout as last placed (the tests and the shots read it)."""
        return dict(self._geom)

    def resizeEvent(self, event):
        """The maximum height follows the width (the content's height at
        it); a window that was as tall as it could be stays so (wider:
        taller), so there is never an empty band above the foot."""
        super().resizeEvent(event)
        old_max = self.maximumHeight()
        need = self._max_height(self.width())
        if need != old_max:
            was_full = self.height() >= old_max
            self.setMaximumHeight(need)
            if was_full and need > self.height():
                self.resize(self.width(), need)
        self._layout()

    def showEvent(self, event):
        super().showEvent(event)
        # a second monitor's size is known only once the window is on it
        self.setMinimumSize(*self._min_size())
        room_w, room_h = self._screen_room()
        w, h = min(self.width(), room_w), min(self.height(), room_h)
        if (w, h) != (self.width(), self.height()):
            self.resize(w, h)

    def closeEvent(self, event):
        """The arrays go with the window (it is deleted later)."""
        self._render_timer.stop()
        self._image = None
        self._maps = {}
        self._channels = []
        self._cross_cache = {}
        self.last_left = None
        self.last_right = None
        self.last_flows = None
        self.last_cross = {}
        super().closeEvent(event)
