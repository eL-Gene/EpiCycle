"""The help card dialog: a guide's first screen as a short card.

A guide whose file opens with quick blocks (``_help_quick``) opens FOLDED on a
card: a lead sentence, at most five steps beside a short clip, a tip, the
related links, and a fold bar that opens the full guide.  The full guide is
one ``QTextBrowser``, built empty and filled the first time the fold opens,
one event-loop turn after the click so the fold bar's "Loading" line paints
first.  The full text is typeset in code (``style_full_doc``) and folded by
``##`` section: each heading stays as a row (a chevron, the heading, a word
count, a one-line summary, painted over the text), its blocks hidden until
the row, its link, or the jump list opens it; only the first section and the
one the window opens at are open on arrival.  Hidden, never removed: the
document's text is the guide's.  A ``#slug`` link jumps to a heading (Qt
writes no heading anchors, so the block is found by its GitHub slug) and
opens its section; a link to another guide opens it in the same window, and
Back returns.

Lifetime: ``WA_DeleteOnClose``; Esc and Close both close (``reject`` is
routed through ``close``).  The window can also die with its parent widget,
with no close event: every Qt virtual here is exception-safe and checks
whether the widgets it touches still exist, and the open-window registry
drops its key on ``destroyed`` as well as on ``finished``.

Every signal goes to a bound method (no lambda, no ``partial``): a slot held
only by PyQt can outlive what it closes over.
"""
import re
import threading
import time
import traceback
from pathlib import Path

from qtpy.QtCore import QEvent, QPoint, QRect, QSize, Qt, QTimer, QUrl, Signal
from qtpy.QtGui import QBrush, QColor, QDesktopServices, QKeySequence, \
    QMovie, QPainter, QPalette, QPen, QPixmap, QImageReader, QTextCursor, \
    QTextDocument
from qtpy.QtWidgets import (
    QApplication, QBoxLayout, QButtonGroup, QDialog, QDockWidget, QFrame,
    QHBoxLayout,
    QLabel, QLayout, QListWidget, QListWidgetItem, QMenu, QProgressBar,
    QPushButton, QScrollArea, QShortcut, QSizePolicy, QStackedWidget,
    QTextBrowser, QToolButton, QVBoxLayout, QWidget,
)

from . import _help_quick as HQ
from . import theme as T

try:
    from qtpy import sip as _sip
except Exception:                                    # pragma: no cover
    _sip = None

#: the window size, as the plain help window
DIALOG_SIZE = (680, 620)
#: a card with a clip opens taller (the clip under the steps needs the
#: room), never taller than its screen's free height less a margin; a card
#: without one opens at its content's height (``card_window_height``)
DIALOG_SIZE_CLIP = (680, 760)
SCREEN_MARGIN = 80
#: pixels a no-clip card's window keeps under its content (a word-wrapped
#: label's height for a width can be a pixel or two short of its laid-out
#: height; without this the page could show a scroll bar)
CONTENT_SLACK = 2
DIALOG_MIN = (520, 400)
#: a content column at least this wide puts the clip beside the steps
WIDE_COLUMN = 600
#: below this window width the jump list gives way to a Sections menu
NARROW_WINDOW = 600
JUMP_LIST_WIDTH = 176
CLIP_MIN_SIDE = 300
#: a clip under the steps is shown at its own width, at most this tall
CLIP_MAX_STACKED_H = 340
#: room the steps box keeps beside the clip (the mockup's measured split)
STEPS_MIN_BESIDE = 316
MISSING_CLIP_SIZE = (300, 200)
HISTORY_MAX = 20
SECOND_WINDOW_OFFSET = 32
#: pixels kept free under the card when the clip is sized to fit
FIT_SLACK = 16
#: a clip starts its one run only when this share of it is on screen, or
#: when it fills this share of the card page (a clip taller than the page)
IN_VIEW_SHARE = 0.75
IN_VIEW_PAGE_SHARE = 0.66
#: a clip under the steps is scrolled up to show this much of its top
CLIP_PEEK = 40
#: the clip's control strip (inside its frame) and its icon buttons
CONTROLS_H = 24
CONTROL_BTN = 22
#: the round play badge on a paused clip, and the Replay mark on an ended one
BADGE_D = 44
REPLAY_ICON = 34
#: the words the controls carry (tooltip and accessible name)
PAUSE = "Pause"
RESUME = "Resume"
REPLAY = "Replay"
SEEK_TIP = "Click to jump; a tick marks each click in the clip"

#: a guide's file-name prefix -> the band's crumb and the window's accent.
#: The one place a step's help window takes its colour: every tinted element
#: of the window (the band, the chips, the full guide's open headings, links,
#: control names and Tip boxes) is drawn in this accent, so a new step's help
#: is one row here naming its theme constant.
_STEP_BY_PREFIX = (
    ("step1_", "Step 1", T.STEP1_ACCENT),
    ("step2_", "Step 2", T.STEP2_ACCENT),
    ("annotator_2d_", "Step 2", T.STEP2_ACCENT),
    ("step3_", "Step 3", T.PANEL_GOLD),
    ("annotator_3d_", "Step 3", T.PANEL_GOLD),
    ("step4_", "Step 4", T.STEP4_ACCENT),
)

FOLD_OPEN = "Read the full guide"
FOLD_BACK = "Back to the steps"
#: the fold's words when the full guide was opened by a link, not by the fold
#: (the band's Back is then the one way back; two "Back"s would compete)
FOLD_SHOW = "Show the steps"
REFUSED_LINE = "Card {index} is not shown: {reason}"
#: a focused chip is ringed in a light grey: the amber edge means "checked"
CHIP_RING = "rgba(255,255,255,0.55)"
#: the line over the chips, in the house caption style: a question the
#: chips answer, so they read as choices to click
CHIP_CAPTION = "What do you want to do?"
#: the caption's gap to the first chip row
CHIP_CAPTION_GAP = 6
#: a cut chip title ends with this
CHIP_ELLIPSIS = "\u2026"
FOLD_LOADING = "Loading the full guide…"
SECTIONS = "Sections"
JUMP_HEAD = "On this page"
EXPAND_ALL = "Expand all"
COLLAPSE_ALL = "Collapse all"
#: a folded section's count, right of its heading
WORD_COUNT = "{n:,} words"
#: the href a heading carries in the full view: a click (or Enter) on it
#: toggles its section
FOLD_SCHEME = "fold:"
#: the Sections menu entry that opens (or folds) every section
FOLD_ALL_DATA = "fold-all"
RELATED_HEAD = "Related"
DO_THIS = "Do this"
#: the Do-this box: its padding, the gap between its rows, and the room
#: under the tip row when the card has a tip
DO_PAD = 12
DO_STEP_GAP = 6
DO_TIP_BOTTOM = 10
CLIP_NOT_FOUND = "Clip not found: {path}"
PLACEHOLDER = (
    "# Guide not yet written\n\n"
    "The markdown file for this section does not exist yet:\n\n"
    "`{path}`\n\n"
    "This is a placeholder — content is being added section by section in "
    "the guides folder.")

#: where a window was placed: by the last one's place, beside the dock that
#: holds its ``?``, or centred over its parent (Qt's own choice)
PLACED_REMEMBERED, PLACED_BESIDE, PLACED_CENTRED = "remembered", "beside", "centred"
#: no room left of the dock: to its right; neither: at the screen's left edge
PLACED_RIGHT, PLACED_CLAMPED = "right", "clamped"
#: the placements made against the dock (re-made with the frame after show)
_DOCK_PLACEMENTS = (PLACED_BESIDE, PLACED_RIGHT, PLACED_CLAMPED)
#: the last help window's place and size per (step, holds a clip), for the
#: next one of the same kind (this process only): {key: QRect}
_LAST_GEOMETRY = {}
#: a remembered place is used only when this share of it is on a screen
REMEMBERED_ON_SCREEN = 0.5

#: the fill states of the full guide's browser
FILL_NONE, FILL_FILLING, FILL_DONE = "none", "filling", "done"
#: the window's states
FOLDED, EXPANDED, FULL_ONLY = "folded", "expanded", "full"


def _log(msg: str) -> None:
    try:
        print(f"[HELP] {msg}", flush=True)
    except Exception:
        pass


def _perf(msg: str) -> None:
    try:
        print(f"[HELP-PERF] {msg}", flush=True)
    except Exception:
        pass


def _dead(obj) -> bool:
    """True when *obj* is None or its C++ side is gone."""
    if obj is None:
        return True
    try:
        return _sip is not None and _sip.isdeleted(obj)
    except Exception:
        return True


def _icon(name: str, color: str = "#cfcfcf"):
    return T._qta_icon_or_none(name, color)


def band_for_guide(name: str):
    """(crumb, accent) of a guide by its file-name prefix, or (None, None)."""
    for prefix, crumb, accent in _STEP_BY_PREFIX:
        if name.startswith(prefix):
            return crumb, accent
    return None, None


def guide_accent(path, accent: str = None) -> str:
    """The help window's accent: *accent* when passed, else the step of the
    guide's file name (``_STEP_BY_PREFIX``), else Step 3's gold."""
    if accent:
        return accent
    step = band_for_guide(Path(str(path)).name)[1]
    return step or T.PANEL_GOLD


# ------------------------------------------------- where the window opens --
def forget_window_geometry():
    """Forget every remembered place and size (the next windows open beside
    their docks again)."""
    _LAST_GEOMETRY.clear()


def remember_window_geometry(dlg):
    """Keep *dlg*'s place and size for the next help window of its kind
    (the same step, its card with or without a clip)."""
    try:
        if _dead(dlg) or not dlg.isVisible():
            return
        _LAST_GEOMETRY[dlg.geometry_key()] = QRect(dlg.pos(), dlg.size())
    except Exception:
        _log("remember: " + traceback.format_exc(limit=2))


def _share_on_screens(rect) -> float:
    """The largest share of *rect* inside one screen's free area."""
    area = max(1, rect.width() * rect.height())
    best = 0.0
    for scr in QApplication.screens():
        r = scr.availableGeometry().intersected(rect)
        if not r.isEmpty():
            best = max(best, r.width() * r.height() / float(area))
    return best


def _dock_spot(dg, w, h, avail):
    """(x, y, how) for a window of w x h by the dock rectangle *dg*: to its
    left, else to its right, else at the screen's left edge, the top edges
    level; None when the window is wider than the screen."""
    y = max(avail.top(), min(dg.top(), avail.bottom() + 1 - h))
    x = dg.left() - w
    if x >= avail.left():
        return x, y, PLACED_BESIDE
    x = dg.right() + 1
    if x + w - 1 <= avail.right():
        return x, y, PLACED_RIGHT
    if w <= avail.width():
        return avail.left(), y, PLACED_CLAMPED
    return None


def _host_dock(widget):
    """The dock widget that holds *widget* (its ``?``), or None."""
    w = widget
    while w is not None and not _dead(w):
        if isinstance(w, QDockWidget):
            return w
        w = w.parentWidget()
    return None


def place_window(dlg, anchor) -> str:
    """Put a new help window where the reader wants it, before it shows:
    where the last one of its kind was (same size, while at least half of
    it is on a screen); else beside the dock holding the ``?`` (*anchor*),
    on the dock's screen, top edges level: to its LEFT, else to its RIGHT,
    else at the screen's left edge; else where Qt puts it (centred over its
    parent).  Returns how it was placed."""
    r = _LAST_GEOMETRY.get(dlg.geometry_key())
    if r is not None and _share_on_screens(r) >= REMEMBERED_ON_SCREEN:
        dlg.resize(max(r.width(), dlg.minimumWidth()),
                   max(r.height(), dlg.minimumHeight()))
        # a card without a clip keeps the place and the width, never a
        # remembered height: it opens at its content's height
        if dlg.card_has_clip():
            dlg._fit_on_show = False
            dlg._auto_h = None
        else:
            dlg.fit_height_to_card()
        dlg.move(r.topLeft())
        return PLACED_REMEMBERED
    dock = _host_dock(anchor)
    if dock is None or not dock.isVisible():
        return PLACED_CENTRED
    scr = dock.screen()
    if scr is None:
        return PLACED_CENTRED
    dg = dock.frameGeometry() if dock.isWindow() else QRect(
        dock.mapToGlobal(QPoint(0, 0)), dock.size())
    # the window's frame (title bar, borders) is known only once shown;
    # ``fix_beside`` places it again with the frame right after the show
    spot = _dock_spot(dg, dlg.width(), dlg.height(), scr.availableGeometry())
    if spot is None:
        return PLACED_CENTRED
    x, y, how = spot
    dlg.move(x, y)
    dlg._beside_dock = QRect(dg)
    return how


def fix_beside(dlg):
    """After the show: place a window put by its dock again with its FRAME,
    not its inside, so the frame never lies over the dock (the same rules:
    left, right, the screen's left edge)."""
    try:
        dg = getattr(dlg, "_beside_dock", None)
        if dg is None or _dead(dlg):
            return
        fg = dlg.frameGeometry()
        scr = dlg.screen()
        if scr is None:
            return
        spot = _dock_spot(dg, fg.width(), fg.height(), scr.availableGeometry())
        if spot is None:
            return
        x, y, how = spot
        dlg.placement = how
        if (x, y) != (fg.left(), fg.top()):
            dlg.move(x, y)
    except Exception:
        _log("place: " + traceback.format_exc(limit=2))


# ----------------------------------------------------- the font fallback --
_WARM_LOCK = threading.Lock()
_WARM_STARTED = False
_WARM_THREAD = None
#: how long quitting waits for a running warm-up (a Qt font call cut off by
#: the interpreter's exit can crash the process)
WARM_JOIN_SECONDS = 1.5


def _warm_body():
    try:
        from qtpy.QtGui import QTextDocument
        doc = QTextDocument()
        doc.setPlainText("▸ ↺ ✓ ⌖")
        doc.setTextWidth(400)
        doc.documentLayout().documentSize()
    except Exception:
        pass


def warm_text_fallback() -> bool:
    """Lay out a few glyphs the UI font lacks on a worker thread, once per
    process, so the first help window does not pay Qt's one-time font
    fallback (about a second on Windows) on the main thread.  Skipped on the
    offscreen platform.  Returns True when a warm-up was started."""
    global _WARM_STARTED
    with _WARM_LOCK:
        if _WARM_STARTED:
            return False
        app = QApplication.instance()
        if app is None or QApplication.platformName() in ("offscreen", "minimal"):
            return False
        _WARM_STARTED = True
    global _WARM_THREAD
    th = threading.Thread(target=_warm_body, name="help-font-fallback",
                          daemon=True)
    _WARM_THREAD = th
    try:
        app.aboutToQuit.connect(_join_warm_thread)
    except Exception:
        pass
    th.start()
    return True


def _join_warm_thread():
    """At quit: wait (briefly) for a warm-up still laying out its glyphs."""
    th = _WARM_THREAD
    if th is not None and th.is_alive():
        th.join(WARM_JOIN_SECONDS)


# ------------------------------------------------------------- the registry --
class _RegistryDrop:
    """Drops a registry key when its window's C++ side is destroyed (the
    window can die with its parent dock, with no ``finished``)."""

    _alive: dict = {}

    def __init__(self, key: str, registry: dict, finished=None):
        self.key = key
        self.registry = registry
        self.finished = finished
        _RegistryDrop._alive[id(self)] = self

    def __call__(self, *_args):
        try:
            d = self.registry.get(self.key)
            if d is None or _dead(d):
                self.registry.pop(self.key, None)
        except Exception:
            pass
        if self.finished is not None:
            _RegistryFinished._alive.pop(id(self.finished), None)
            self.finished = None
        _RegistryDrop._alive.pop(id(self), None)


def _button_text(text: str) -> str:
    """A label for a button or a menu entry: ``&`` doubled, or Qt reads it as
    a keyboard mnemonic (``Measure & tidy`` would show ``Measure  tidy``)."""
    return text.replace("&", "&&")


def chip_title(text: str, limit: int = T.HELP_CHIP_MAX_CHARS) -> str:
    """A card's title as its chip shows it: at most *limit* characters,
    a longer one cut at the last word that fits (or mid-word when the first
    word is longer than half the room) and ended with an ellipsis."""
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    room = text[:limit - 1]
    cut = room.rfind(" ")
    if cut >= limit // 2:
        room = room[:cut]
    return room.rstrip(" ,;:-") + CHIP_ELLIPSIS


class _Chip(QPushButton):
    """A card chip that says which card it is.  The chips are not a
    ``QButtonGroup``: Qt takes the Tab focus away from the unchecked buttons
    of any group whenever one of them gains the focus, so a group would make
    the other cards unreachable by Tab.  A title longer than
    ``HELP_CHIP_MAX_CHARS`` is cut (``chip_title``), the full title then
    its tooltip."""

    picked = Signal(int)

    def __init__(self, text: str, index: int, parent=None):
        shown = chip_title(text)
        super().__init__(_button_text(shown), parent)
        self._index = index
        self.full_title = text
        if shown != " ".join(str(text).split()):
            self.setToolTip(text)
        self.setFixedHeight(T.HELP_CHIP_H)
        self.setCheckable(True)
        self.clicked.connect(self._on_clicked)

    def _on_clicked(self, *_args):
        self.picked.emit(self._index)


class _ChipSet:
    """The chips in card order (a light stand-in for an exclusive group)."""

    def __init__(self):
        self._chips = []

    def buttons(self):
        return list(self._chips)

    def button(self, i: int):
        return self._chips[i] if 0 <= i < len(self._chips) else None

    def checkedButton(self):
        for b in self._chips:
            if not _dead(b) and b.isChecked():
                return b
        return None

    def add(self, chip):
        self._chips.append(chip)

    def clear(self):
        self._chips = []

    def check(self, idx: int):
        for i, b in enumerate(self._chips):
            if not _dead(b):
                b.setChecked(i == idx)


# ------------------------------------------------------------- flow layout --
class FlowLayout(QLayout):
    """Chips that wrap onto the next line instead of clipping, left-aligned,
    *spacing* px apart in a row and *v_spacing* px (default: *spacing*)
    between rows.  An item wider than the layout is narrowed to its width."""

    def __init__(self, parent=None, spacing: int = 6, v_spacing: int = None):
        super().__init__(parent)
        self._items = []
        self._sp = spacing
        self._vsp = spacing if v_spacing is None else v_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return self._do(QRect(0, 0, w, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._do(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        s = QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _do(self, rect, test):
        x, y, line_h = rect.x(), rect.y(), 0
        for it in self._items:
            if it.widget() is not None and it.widget().isHidden():
                continue
            hint = it.sizeHint()
            if rect.width() > 0 and hint.width() > rect.width():
                hint = QSize(rect.width(), hint.height())
            nx = x + hint.width() + self._sp
            if nx - self._sp > rect.right() + 1 and line_h > 0:
                x, y = rect.x(), y + line_h + self._vsp
                nx, line_h = x + hint.width() + self._sp, 0
            if not test:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x, line_h = nx, max(line_h, hint.height())
        return y + line_h - rect.y()

    def clear(self):
        """Remove and delete every widget of the layout."""
        while self._items:
            it = self._items.pop()
            w = it.widget()
            if w is not None and not _dead(w):
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.invalidate()


# ------------------------------------------------------------ the clip view --
class _ClipView(QLabel):
    """The clip's picture: focusable; Space or a click toggles the clip.
    It takes the focus when the window opens (so Space works at once) but
    draws its ring only when the keyboard brought the focus (Tab)."""

    def __init__(self, player, parent):
        super().__init__(parent)
        self._player = player
        self.setObjectName("clipView")
        self.setProperty("kbfocus", False)

    def focusInEvent(self, ev):
        try:
            kb = ev.reason() in (Qt.FocusReason.TabFocusReason,
                                 Qt.FocusReason.BacktabFocusReason)
            if bool(self.property("kbfocus")) != kb:
                self.setProperty("kbfocus", kb)
                st = self.style()
                st.unpolish(self)
                st.polish(self)
        except Exception:
            _log("clip focus: " + traceback.format_exc(limit=2))
        try:
            super().focusInEvent(ev)
        except Exception:
            pass

    def keyPressEvent(self, ev):
        try:
            if ev.key() == Qt.Key.Key_Space and self._player.is_movie():
                self._player.toggle()
                ev.accept()
                return
        except Exception:
            _log("clip key: " + traceback.format_exc(limit=2))
        try:
            super().keyPressEvent(ev)
        except Exception:
            pass

    def mousePressEvent(self, ev):
        try:
            if ev.button() == Qt.MouseButton.LeftButton and self._player.is_movie():
                self._player.toggle()
                ev.accept()
                return
        except Exception:
            _log("clip click: " + traceback.format_exc(limit=2))
        try:
            super().mousePressEvent(ev)
        except Exception:
            pass


class _ClipOverlay(QWidget):
    """Drawn over the picture: a dim veil and a centred Replay mark on an
    ended clip, a round play badge on a paused (or not yet started) one,
    nothing while it plays.  Clicks go through to the picture, which acts."""

    NONE, PLAY, REPLAY = "none", "play", "replay"

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("clipOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self._state = self.NONE
        self._play_pix = None
        self._replay_pix = None
        ii = _icon("mdi6.play", T.HELP_CLIP_BADGE_FG)
        if ii is not None:
            self._play_pix = ii.pixmap(QSize(26, 26))
        ii = _icon("mdi6.replay", T.HELP_CLIP_BADGE_FG)
        if ii is not None:
            self._replay_pix = ii.pixmap(QSize(REPLAY_ICON, REPLAY_ICON))

    def state(self) -> str:
        return self._state

    def set_state(self, state: str):
        if state != self._state:
            self._state = state
            self.update()

    def paintEvent(self, ev):
        try:
            if self._state == self.NONE:
                return
            p = QPainter(self)
            try:
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                r = self.rect()
                if self._state == self.REPLAY:
                    p.fillRect(r, QColor(*T.HELP_CLIP_SCRIM_RGBA))
                    th = p.fontMetrics().height()
                    top = r.center().y() - (REPLAY_ICON + 4 + th) // 2
                    if self._replay_pix is not None:
                        p.drawPixmap(r.center().x() - REPLAY_ICON // 2, top,
                                     self._replay_pix)
                    p.setPen(QPen(QColor(T.HELP_CLIP_BADGE_FG)))
                    p.drawText(QRect(r.left(), top + REPLAY_ICON + 4,
                                     r.width(), th),
                               int(Qt.AlignmentFlag.AlignCenter), REPLAY)
                else:
                    d = BADGE_D
                    c = r.center()
                    p.setPen(QPen(QColor(*T.HELP_CLIP_BADGE_EDGE_RGBA), 1))
                    p.setBrush(QBrush(QColor(*T.HELP_CLIP_BADGE_RGBA)))
                    p.drawEllipse(QRect(c.x() - d // 2, c.y() - d // 2, d, d))
                    if self._play_pix is not None:
                        # the triangle's weight sits left: nudge it right
                        p.drawPixmap(c.x() - 11, c.y() - 13, self._play_pix)
            finally:
                p.end()
        except Exception:
            _log("clip overlay: " + traceback.format_exc(limit=2))


class _SeekBar(QWidget):
    """The clip's position: a thin track the user clicks (or drags) to jump,
    with a tick at each recorded click.  The value is a frame number; when
    the clip's frame times are known, the fill follows time, not frames."""

    sought = Signal(float)
    #: the share at the button's release (the drag's last word)
    released = Signal(float)

    def __init__(self, accent: str, parent):
        super().__init__(parent)
        self.setObjectName("clipSeek")
        self._accent = accent
        self._max = 0
        self._value = 0
        self._fractions = None
        self._ticks = []
        self.setFixedHeight(14)
        self.setMinimumWidth(40)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(SEEK_TIP)

    def setRange(self, lo: int, hi: int):
        self._max = max(0, int(hi))
        self.update()

    def maximum(self) -> int:
        return self._max

    def setValue(self, v: int):
        self._value = max(0, min(int(v), self._max))
        self.update()

    def value(self) -> int:
        return self._value

    def set_frame_fractions(self, fractions):
        """Each frame's start as a share of the clip's length (or None)."""
        self._fractions = list(fractions) if fractions else None
        self.update()

    def set_ticks(self, ticks):
        self._ticks = [min(1.0, max(0.0, float(t))) for t in (ticks or [])]
        self.update()

    def ticks(self) -> list:
        return list(self._ticks)

    def fraction(self) -> float:
        """How much of the clip has played, 0..1."""
        if self._max <= 0:
            return 0.0
        if self._value >= self._max:
            return 1.0
        if self._fractions and len(self._fractions) == self._max + 1:
            return self._fractions[self._value]
        return self._value / float(self._max)

    def _track(self):
        return QRect(4, self.height() // 2 - 2, max(1, self.width() - 8), 4)

    def _share_at(self, x: float) -> float:
        t = self._track()
        return min(1.0, max(0.0, (x - t.left()) / float(t.width())))

    def _seek_at(self, x: float):
        self.sought.emit(self._share_at(x))

    def mouseReleaseEvent(self, ev):
        try:
            if ev.button() == Qt.MouseButton.LeftButton:
                self.released.emit(self._share_at(ev.position().x()))
                ev.accept()
                return
        except Exception:
            _log("seek release: " + traceback.format_exc(limit=2))
        try:
            super().mouseReleaseEvent(ev)
        except Exception:
            pass

    def mousePressEvent(self, ev):
        try:
            if ev.button() == Qt.MouseButton.LeftButton:
                self._seek_at(ev.position().x())
                ev.accept()
                return
        except Exception:
            _log("seek: " + traceback.format_exc(limit=2))
        try:
            super().mousePressEvent(ev)
        except Exception:
            pass

    def mouseMoveEvent(self, ev):
        try:
            if ev.buttons() & Qt.MouseButton.LeftButton:
                self._seek_at(ev.position().x())
                ev.accept()
                return
        except Exception:
            _log("seek drag: " + traceback.format_exc(limit=2))
        try:
            super().mouseMoveEvent(ev)
        except Exception:
            pass

    def paintEvent(self, ev):
        try:
            p = QPainter(self)
            try:
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                t = self._track()
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QBrush(QColor(*T.HELP_CLIP_TRACK_RGBA)))
                p.drawRoundedRect(t, 2, 2)
                fw = int(round(t.width() * self.fraction()))
                if fw > 0:
                    p.setBrush(QBrush(QColor(self._accent)))
                    p.drawRoundedRect(QRect(t.left(), t.top(), fw, t.height()), 2, 2)
                p.setBrush(QBrush(QColor(*T.HELP_CLIP_TICK_RGBA)))
                for f in self._ticks:
                    x = t.left() + int(round(t.width() * f))
                    p.drawRect(QRect(x - 1, t.top() - 3, 2, t.height() + 6))
            finally:
                p.end()
        except Exception:
            _log("seek paint: " + traceback.format_exc(limit=2))


class ClipPlayer(QWidget):
    """A clip (GIF / WebP), a still (PNG), or the frame of a missing clip.

    A clip starts the first time it is in view (a clip under the steps
    waits until the card page is scrolled to it) and LOOPS: after its last
    frame it starts again from the first, whatever loop count the file
    carries (a play-once file is restarted in code).  The controls sit
    inside the clip's frame, under the picture: an icon toggle (Pause /
    Resume), a seek bar (a click jumps; a tick marks each click the clip
    records, read from the clip's sidecar ``<name>.json`` when there is
    one), an icon Replay.  Over the picture a paused clip shows a play badge;
    a clip paused on its last frame (a seek to the end while paused) shows a
    dim veil with Replay.
    Space or a click on the picture toggles it.  ``CacheNone`` keeps a
    decoded frame or two, not the whole clip.  Hiding it (the full guide, a
    closed window) pauses it; it never starts again by itself.
    """

    def __init__(self, media_path, caption: str, rel_path: str,
                 accent: str = T.PANEL_GOLD, parent=None, measure_only=False):
        super().__init__(parent)
        self._measure_only = bool(measure_only)
        self._path = Path(media_path)
        self._accent = accent
        self._movie = None
        self._pix = None
        self._frames = 0
        self._autoplayed = False
        self._ended = False
        #: let go of (stop_and_detach): a finished movie is not restarted
        self._detached = False
        self._seeking = False
        self._pending_seek = None
        self._seek_queued = False
        self._fractions = None
        self._missing = not self._path.is_file()
        self._native = QSize(*MISSING_CLIP_SIZE)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.frame = QFrame(self)
        self.frame.setObjectName("clipFrame")
        self.frame.setStyleSheet(
            "QFrame#clipFrame { background-color: #111111;"
            " border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 4px; }")
        fl = QVBoxLayout(self.frame)
        fl.setContentsMargins(1, 1, 1, 1)
        fl.setSpacing(0)
        self.view = _ClipView(self, self.frame)
        self.view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.view.setStyleSheet(
            "QLabel#clipView { background: #111111; color: #8c8c8c;"
            " font-size: 10pt; border: 1px solid transparent; border-radius: 3px; }"
            + T.focus_ring_rule('QLabel#clipView[kbfocus="true"]', accent,
                                width=2))
        # a paused frame is redrawn at the label's size when the card is
        # resized (a QMovie that is not running never repaints by itself)
        self.view.setScaledContents(True)
        fl.addWidget(self.view, 1)
        self.overlay = _ClipOverlay(self.view)

        self.controls = QWidget(self.frame)
        self.controls.setObjectName("clipControls")
        self.controls.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.controls.setStyleSheet(T.HELP_CLIP_CONTROLS_STYLE)
        self.controls.setFixedHeight(CONTROLS_H)
        cl = QHBoxLayout(self.controls)
        cl.setContentsMargins(3, 1, 3, 1)
        cl.setSpacing(4)
        self.pause_btn = QPushButton(self.controls)
        self.pos_bar = _SeekBar(accent, self.controls)
        self.replay_btn = QPushButton(self.controls)
        for b, ic, word in ((self.pause_btn, "mdi6.pause", PAUSE),
                            (self.replay_btn, "mdi6.replay", REPLAY)):
            b.setFixedSize(CONTROL_BTN, CONTROL_BTN)
            b.setStyleSheet(T.HELP_CLIP_ICON_BTN_STYLE
                            + T.focus_ring_rule("QPushButton", accent))
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)      # no ring on a click
            b.setAccessibleName(word)
            ii = _icon(ic)
            if ii is not None:
                b.setIcon(ii)
                b.setIconSize(QSize(16, 16))
            else:                                          # no qtawesome
                b.setText(word[0])
        self.pause_btn.setToolTip(f"{PAUSE} (Space)")
        self.replay_btn.setToolTip(REPLAY)
        cl.addWidget(self.pause_btn)
        cl.addWidget(self.pos_bar, 1)
        cl.addWidget(self.replay_btn)
        fl.addWidget(self.controls)
        lay.addWidget(self.frame)

        self.caption = QLabel(HQ.to_rich_text(caption, T.HELP_STRONG_COLOR), self)
        self.caption.setWordWrap(True)
        self.caption.setTextFormat(Qt.TextFormat.RichText)
        self.caption.setStyleSheet(T.HELP_CAPTION_STYLE)
        lay.addWidget(self.caption)
        self.pause_btn.clicked.connect(self.toggle)
        self.replay_btn.clicked.connect(self.replay)
        self.pos_bar.sought.connect(self.seek_fraction)
        self.pos_bar.released.connect(self.seek_release)

        is_clip = self._path.suffix.lower() in HQ.CLIP_EXTS
        if self._missing:
            _log(f"clip missing: {self._path}")
            self.view.setText(CLIP_NOT_FOUND.format(path=rel_path))
            self.view.setWordWrap(True)
            self.view.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._still_controls()
        elif is_clip and self._measure_only:
            # a copy that only measures the card: the clip's size and
            # whether it has controls, never a movie
            reader = QImageReader(str(self._path))
            size = reader.size()
            if size.isValid():
                self._native = size
            if reader.imageCount() <= 1:
                self._still_controls()
        elif is_clip:
            reader = QImageReader(str(self._path))
            size = reader.size()
            if size.isValid():
                self._native = size
            movie = QMovie(str(self._path), parent=self)
            movie.setCacheMode(QMovie.CacheMode.CacheNone)
            self._frames = movie.frameCount()
            if self._frames <= 1:
                # one frame: a still, no bar, no buttons
                movie.deleteLater()
                self._pix = QPixmap(str(self._path))
                if not self._pix.isNull():
                    self._native = self._pix.size()
                self._still_controls()
            else:
                self._movie = movie
                movie.frameChanged.connect(self._on_frame)
                # a file that plays once stops at its end: start it again
                movie.finished.connect(self._on_finished)
                self.pos_bar.setRange(0, self._frames - 1)
                self.pos_bar.setValue(0)
                self._read_sidecar()
                self.view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                self.view.setCursor(Qt.CursorShape.PointingHandCursor)
                self.view.setMovie(movie)
                # the first frame under a play badge until it is in view
                movie.jumpToFrame(0)
                self.overlay.set_state(_ClipOverlay.PLAY)
        else:
            self._pix = QPixmap(str(self._path))
            if not self._pix.isNull():
                self._native = self._pix.size()
            self._still_controls()
        self.set_display_width(min(self._native.width(), 600))

    def _read_sidecar(self):
        """The click ticks and frame times from ``<name>.json`` beside the
        clip.  None (no ticks, a bar by frame count) when it is absent,
        unreadable, or written for another version of the clip."""
        try:
            side = HQ.read_sidecar(self._path)
            if side is None:
                return
            frames_ms = [float(t) for t in (side.get("frames_ms") or [])]
            dur = float(side.get("duration_ms") or 0)
            ticks = [float(t) / dur for t in (side.get("clicks_ms") or [])] if dur > 0 else []
            if len(frames_ms) != self._frames or dur <= 0:
                _log(f"clip sidecar of {self._path.name} is for another version "
                     f"of the clip ({len(frames_ms)} frames, the clip has "
                     f"{self._frames}): no ticks")
                return
            if any(b < a for a, b in zip(frames_ms, frames_ms[1:])):
                _log(f"clip sidecar of {self._path.name}: its frame times go "
                     f"back: no ticks")
                return
        except Exception:
            _log(f"clip sidecar of {self._path.name} cannot be read: no ticks "
                 + traceback.format_exc(limit=1))
            return
        self._fractions = [min(1.0, max(0.0, t / dur)) for t in frames_ms]
        self.pos_bar.set_frame_fractions(self._fractions)
        self.pos_bar.set_ticks(ticks)

    # -- facts ----------------------------------------------------------
    def is_movie(self) -> bool:
        return self._movie is not None and not _dead(self._movie)

    def is_missing(self) -> bool:
        return self._missing

    def movie(self):
        return self._movie

    def native_width(self) -> int:
        return max(1, self._native.width())

    def _still_controls(self):
        self.view.setScaledContents(False)
        self.pos_bar.hide()
        self.pause_btn.hide()
        self.replay_btn.hide()
        self.controls.hide()
        self.overlay.set_state(_ClipOverlay.NONE)
        self.view.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def badge_state(self) -> str:
        """What the overlay shows: "play", "replay" or "none"."""
        return self.overlay.state()

    # -- size -----------------------------------------------------------
    def set_display_width(self, w: int):
        w = max(120, int(w))
        h = int(round(w * self._native.height() / max(1, self._native.width())))
        self.view.setFixedSize(w, h)
        self.overlay.setGeometry(0, 0, w, h)
        bar = 0 if self.controls.isHidden() else CONTROLS_H
        self.frame.setFixedSize(w + 2, h + 2 + bar)
        self.caption.setFixedWidth(w + 2)
        if self.is_movie():
            self._movie.setScaledSize(QSize(w, h))
        elif self._pix is not None and not self._pix.isNull():
            self.view.setPixmap(self._pix.scaled(
                w, h, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation))

    def extra_height(self, w: int) -> int:
        """The player's height beyond its picture at display width *w*: the
        frame with its control strip, the caption."""
        lay = self.layout()
        sp = lay.spacing() if lay is not None else 6
        h = 2 + (0 if self.controls.isHidden() else CONTROLS_H)
        if self.caption.text():
            ch = self.caption.heightForWidth(w + 2)
            h += sp + (ch if ch > 0 else self.caption.sizeHint().height())
        return h

    def aspect(self) -> float:
        return self._native.height() / max(1, self._native.width())

    # -- play once, pause, replay, seek -----------------------------------
    def _show_state(self, paused: bool, ended: bool = False):
        """Pause while playing, Resume while paused; at the end only Replay.
        The overlay: a play badge while paused, a veil with Replay at the
        end, nothing while playing."""
        if _dead(self.pause_btn):
            return
        self.pause_btn.setVisible(not ended)
        word = RESUME if paused else PAUSE
        self.pause_btn.setAccessibleName(word)
        self.pause_btn.setToolTip(f"{word} (Space)")
        ii = _icon("mdi6.play" if paused else "mdi6.pause")
        if ii is not None:
            self.pause_btn.setIcon(ii)
        if not _dead(self.overlay):
            self.overlay.set_state(_ClipOverlay.REPLAY if ended else
                                   _ClipOverlay.PLAY if paused else
                                   _ClipOverlay.NONE)

    def _on_frame(self, n: int):
        if _dead(self) or not self.is_movie():
            return
        if not _dead(self.pos_bar):
            self.pos_bar.setValue(n)

    def _on_finished(self):
        """The file's own loop count ran out: loop on, one turn later (not
        inside the movie's own frame step)."""
        if self._detached or self._seeking:
            return
        QTimer.singleShot(0, self._loop_again)

    def _loop_again(self):
        try:
            if (_dead(self) or self._detached or not self.is_movie()
                    or self._ended or not self.isVisible()):
                return
            if self._movie.state() == QMovie.MovieState.NotRunning:
                self._movie.start()
                self._show_state(False)
        except Exception:
            _log("clip loop: " + traceback.format_exc(limit=2))

    def play(self):
        if not self.is_movie():
            return
        self._autoplayed = True
        self._ended = False
        self._movie.stop()
        self._movie.start()
        self._show_state(False)

    def toggle(self):
        if not self.is_movie():
            return
        st = self._movie.state()
        if self._ended or st == QMovie.MovieState.NotRunning:
            self.play()
        elif st == QMovie.MovieState.Paused:
            self._movie.setPaused(False)
            self._show_state(False)
        else:
            self._movie.setPaused(True)
            self._show_state(True)

    def replay(self):
        self.play()

    def pause(self):
        if self.is_movie() and self._movie.state() == QMovie.MovieState.Running:
            self._movie.setPaused(True)
            self._show_state(True)

    def frame_for_fraction(self, f: float) -> int:
        """The frame shown at share *f* of the clip (by time when the clip's
        frame times are known, else by frame count)."""
        last = max(0, self._frames - 1)
        if self._fractions:
            k = 0
            for i, start in enumerate(self._fractions):
                if start <= f + 1e-9:
                    k = i
            return min(k, last)
        return int(round(f * last))

    def seek_fraction(self, f: float, final: bool = False):
        """Jump to share *f* of the clip.  A press or a drag only asks: the
        seeks of one event-loop turn are coalesced into one (the latest
        share), since an earlier frame is reached by rewinding and decoding
        forward (no frame cache).  The release (*final*) seeks at once and
        drops the pending one."""
        try:
            if not self.is_movie():
                return
            if final:
                self._pending_seek = None
                self.seek_frame(self.frame_for_fraction(f))
                return
            self._pending_seek = float(f)
            if not self._seek_queued:
                self._seek_queued = True
                QTimer.singleShot(0, self._apply_pending_seek)
        except Exception:
            _log("seek: " + traceback.format_exc(limit=2))

    def seek_release(self, f: float):
        self.seek_fraction(f, final=True)

    def _apply_pending_seek(self):
        try:
            if _dead(self):
                return
            self._seek_queued = False
            f, self._pending_seek = self._pending_seek, None
            if f is not None and self.is_movie():
                self.seek_frame(self.frame_for_fraction(f))
        except Exception:
            _log("seek: " + traceback.format_exc(limit=2))

    def seek_frame(self, i: int):
        """Show frame *i*: a playing clip plays on from there, a paused or
        ended one stays paused there.  A clip read without a frame cache can
        only step forward, so an earlier frame rewinds to the start first."""
        if not self.is_movie():
            return
        m = self._movie
        last = self._frames - 1
        i = max(0, min(int(i), last))
        running = (m.state() == QMovie.MovieState.Running and not self._ended)
        self._autoplayed = True
        self._seeking = True
        cur = m.currentFrameNumber()
        try:
            if m.state() == QMovie.MovieState.NotRunning:
                m.start()
            m.setPaused(True)
            cur = m.currentFrameNumber()
            if cur < 0 or i < cur:
                m.jumpToFrame(0)
                cur = m.currentFrameNumber()
            guard = 0
            while cur < i and guard <= last:
                if not m.jumpToNextFrame():
                    break
                cur = m.currentFrameNumber()
                guard += 1
        finally:
            self._seeking = False
        if not _dead(self.pos_bar):
            self.pos_bar.setValue(max(0, cur))
        # a playing clip plays on (and loops); a paused one stays there, and
        # paused on its last frame it shows the veil with Replay
        self._ended = (not running) and cur >= last
        if running:
            m.setPaused(False)
            self._show_state(False)
        elif self._ended:
            self._show_state(True, ended=True)
        else:
            self._show_state(True)

    def stop_and_detach(self):
        """Stop the clip and let go of it (before this card is deleted)."""
        try:
            self._detached = True
            if self.is_movie():
                self._movie.stop()
            if not _dead(self.view):
                self.view.setMovie(None)
        except Exception:
            _log("clip stop: " + traceback.format_exc(limit=2))

    # -- play when in view ------------------------------------------------
    def _scroll_viewport(self):
        """The viewport of the scroll area the clip sits in, or None."""
        w = self.parentWidget()
        while w is not None:
            if isinstance(w, QScrollArea):
                return w.viewport()
            w = w.parentWidget()
        return None

    def in_view(self) -> bool:
        """True when enough of the clip's frame is on screen: at least
        ``IN_VIEW_SHARE`` of its height, or ``IN_VIEW_PAGE_SHARE`` of the
        page's height (a clip taller than the page, its caption under it)."""
        if _dead(self.frame) or not self.frame.isVisible():
            return False
        vp = self._scroll_viewport()
        if vp is None or _dead(vp):
            return True
        top = self.frame.mapTo(vp, QPoint(0, 0)).y()
        h = self.frame.height()
        seen = min(top + h, vp.height()) - max(top, 0)
        return seen > 0 and (seen >= IN_VIEW_SHARE * h
                             or seen >= IN_VIEW_PAGE_SHARE * vp.height())

    def check_in_view(self):
        """Start the one autoplay if it has not run and the clip is in
        view (called on show, on a scroll of the card page, after a fit)."""
        try:
            if _dead(self) or not self.is_movie() or self._autoplayed:
                return
            if self.in_view():
                self._autoplayed = True
                self.play()
        except Exception:
            _log("clip in view: " + traceback.format_exc(limit=2))

    # -- Qt virtuals -------------------------------------------------------
    def showEvent(self, ev):
        try:
            super().showEvent(ev)
            if self.is_movie() and not self._autoplayed:
                # after the layout has placed it: one event-loop turn later
                QTimer.singleShot(0, self.check_in_view)
        except Exception:
            _log("clip show: " + traceback.format_exc(limit=2))

    def hideEvent(self, ev):
        try:
            if self.is_movie():
                self.pause()
        except Exception:
            _log("clip hide: " + traceback.format_exc(limit=2))
        try:
            super().hideEvent(ev)
        except Exception:
            pass


# -------------------------------------------------------------- the card --
class QuickCardView(QWidget):
    """One card: the lead, the Do-this box (steps + tip), the clip."""

    def __init__(self, card, guide_dir: Path, accent: str = T.PANEL_GOLD,
                 parent=None, measure_only=False):
        super().__init__(parent)
        self.card = card
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        self.lead = QLabel(HQ.to_rich_text(card.lead, T.HELP_STRONG_COLOR), self)
        self.lead.setObjectName("cardLead")
        self.lead.setWordWrap(True)
        self.lead.setTextFormat(Qt.TextFormat.RichText)
        self.lead.setStyleSheet(T.HELP_LEAD_STYLE)
        lay.addWidget(self.lead)

        self.row = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.row.setSpacing(16)
        lay.addLayout(self.row)

        box = QWidget(self)
        # Preferred, not Maximum: a Maximum height is capped at the size hint
        # (the steps at their widest), so beside the clip, where the steps
        # wrap onto more lines, the last step was cut off
        box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        bl = QVBoxLayout(box)
        # 12 px all round, the step rows 6 px apart; with a tip, the tip row
        # 10 px above the box's bottom edge
        T.make_panel_card(box, margins=(DO_PAD, DO_PAD, DO_PAD,
                                        DO_TIP_BOTTOM if card.tip else DO_PAD),
                          spacing=DO_STEP_GAP)
        head = QHBoxLayout()
        head.addWidget(T.panel_card_header(DO_THIS, box))
        head.addStretch(1)
        n = len(card.steps)
        count = QLabel(f"{n} step" + ("" if n == 1 else "s"), box)
        count.setStyleSheet(T.PANEL_HELP_STYLE)
        head.addWidget(count)
        bl.addLayout(head)
        self.step_labels = []
        for i, s in enumerate(card.steps, 1):
            r = QHBoxLayout()
            r.setSpacing(10)
            badge = QLabel(str(i), box)
            badge.setFixedSize(20, 20)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(T.HELP_STEP_BADGE_STYLE(accent))
            r.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
            t = QLabel(HQ.to_rich_text(s, T.HELP_STRONG_COLOR), box)
            t.setWordWrap(True)
            t.setTextFormat(Qt.TextFormat.RichText)
            t.setStyleSheet(T.HELP_BODY_STYLE)
            r.addWidget(t, 1)
            bl.addLayout(r)
            self.step_labels.append(t)
        self.tip = None
        if card.tip:
            rule = QFrame(box)
            rule.setObjectName("tipRule")
            rule.setFixedHeight(1)
            rule.setStyleSheet("QFrame#tipRule { background: rgba(255,255,255,0.06); }")
            bl.addSpacing(1)
            bl.addWidget(rule)
            tr = QHBoxLayout()
            tr.setSpacing(8)
            il = QLabel(box)
            il.setStyleSheet("background: transparent;")
            ii = _icon("mdi6.lightbulb-on-outline", "#9a9a9a")
            if ii is not None:
                il.setPixmap(ii.pixmap(QSize(15, 15)))
            tr.addWidget(il, 0, Qt.AlignmentFlag.AlignTop)
            self.tip = QLabel(HQ.to_rich_text(card.tip, T.HELP_STRONG_COLOR), box)
            self.tip.setWordWrap(True)
            self.tip.setTextFormat(Qt.TextFormat.RichText)
            self.tip.setStyleSheet(T.HELP_CAPTION_STYLE.replace("10pt", "10.5pt"))
            tr.addWidget(self.tip, 1)
            bl.addLayout(tr)
        self.box = box
        self.row.addWidget(box, 1, Qt.AlignmentFlag.AlignTop)
        self.clip = None
        if card.media:
            self.clip = ClipPlayer(guide_dir / card.media, card.caption,
                                   card.media, accent, self,
                                   measure_only=measure_only)
            self.row.addWidget(self.clip, 0, Qt.AlignmentFlag.AlignTop)
        lay.addStretch(1)

    def _box_height(self, width: int) -> int:
        lay = self.box.layout()
        if lay is not None and lay.hasHeightForWidth():
            h = lay.totalHeightForWidth(max(1, width))
            if h > 0:
                return h
        return self.box.sizeHint().height()

    def plan(self, column: int, room: int = 0):
        """(beside, clip width) for a content column of *column* px and a
        first screen *room* px tall.  Beside the steps only when the steps
        fit beside the clip: a column of ``WIDE_COLUMN`` px or more, and the
        Do-this box, at the width the clip leaves it, no taller than the
        first screen.  Beside the steps the clip shrinks so the card fits
        the first screen, down to ``CLIP_MIN_SIDE``."""
        if self.clip is None:
            return column >= WIDE_COLUMN, 0
        native = self.clip.native_width()
        aspect = self.clip.aspect()
        lead_h = self.lead.heightForWidth(column)
        if lead_h <= 0:
            lead_h = self.lead.sizeHint().height()
        sp = self.layout().spacing()
        # the estimate leaves a little room: a word-wrapped label's height
        # for a width is a few pixels short of what the layout gives it
        room = room - FIT_SLACK if room > 0 else room

        def clip_h(w):
            return int(round(w * aspect)) + self.clip.extra_height(w)

        wide = column >= WIDE_COLUMN
        w = 0
        if wide:
            w = max(CLIP_MIN_SIDE, min(column - STEPS_MIN_BESIDE, native))
            if room > 0:
                avail = room - lead_h - sp
                while w > CLIP_MIN_SIDE and clip_h(w) > avail:
                    w = max(CLIP_MIN_SIDE, w - 10)
                box_w = column - w - self.row.spacing()
                wide = self._box_height(box_w) <= avail
        return wide, w

    def stacked_width(self, column: int) -> int:
        """The clip under the steps: its own width, at most
        ``CLIP_MAX_STACKED_H`` tall."""
        if self.clip is None:
            return 0
        return min(self.clip.native_width(), column - 2,
                   int(CLIP_MAX_STACKED_H / max(self.clip.aspect(), 1e-6)))

    def fit(self, column: int, room: int = 0, allow_beside: bool = True):
        """Lay the card out (see ``plan``).  *allow_beside* False keeps the
        clip under the steps even where this card alone would fit beside
        it: the window makes one choice for all its cards.  Under the
        steps the clip has its own width (at most ``CLIP_MAX_STACKED_H``
        tall) and the card page scrolls as a whole; the fold and Related
        stay pinned under it."""
        wide, w = self.plan(column, room)
        wide = wide and allow_beside
        if self.clip is None:
            self._set_wide(wide)
            return
        if not wide:
            w = self.stacked_width(column)
        self._set_wide(wide)
        self.clip.set_display_width(w)

    def _set_wide(self, wide: bool):
        self.row.setDirection(QBoxLayout.Direction.LeftToRight if wide
                              else QBoxLayout.Direction.TopToBottom)

    def is_side_by_side(self) -> bool:
        return self.row.direction() == QBoxLayout.Direction.LeftToRight

    def stop(self):
        if self.clip is not None:
            self.clip.stop_and_detach()


# ---------------------------------------------------------- browser helpers --
def heading_blocks(document):
    """[(level, text, slug, block)] of every heading block of *document*,
    slugs numbered as GitHub numbers repeats (over every level)."""
    out, seen = [], {}
    b = document.begin()
    while b.isValid():
        lvl = b.blockFormat().headingLevel()
        if lvl > 0:
            text = b.text().strip()
            base = HQ.github_slug(text)
            n = seen.get(base, 0)
            seen[base] = n + 1
            out.append((lvl, text, base if n == 0 else f"{base}-{n}", b))
        b = b.next()
    return out


def scroll_to_block(browser, block):
    y = browser.document().documentLayout().blockBoundingRect(block).top()
    browser.verticalScrollBar().setValue(int(y))


# ------------------------------------------------------ the full text's type --
# Qt applies a default style sheet only to HTML: ``setMarkdown`` builds its
# formats directly, so ``theme._help_dialog_css`` never reaches a guide.  The
# full text is typeset by this pass instead, on the document, before a view
# lays it out (the text itself is not touched: ``toPlainText`` is unchanged).
BODY_FONT = "Segoe UI"
BODY_PT = 11
BODY_LEADING = 145                 # per cent of the line
CODE_LEADING = 120
TABLE_LEADING = 130
PARA_AFTER = 10
ITEM_AFTER = 4
INDENT_W = 18
#: level -> (point size, space above, space below, colour).  An open ``##``
#: takes the window's accent; its colour here is the one it has folded (and
#: without an accent).
HEADINGS = {1: (18, 0, 10, T.HELP_DOC_H1),
            2: (15, 28, 4, T.HELP_DOC_HEAD_FOLDED),
            3: (12.5, 22, 4, T.HELP_DOC_H3)}
#: ``####`` and deeper: small, muted, in capitals with a little tracking
HEADING_OTHER = (9.5, 14, 4, T.HELP_DOC_H4)
HEADING_CAPS_SPACING = 0.8
HEADING_LEADING = 120
HEADING_WEIGHT = 600
BOLD_WEIGHT = 600
BOLD_COLOUR = "#e6e6e6"
BODY_COLOUR = "#c4c4c4"
CODE_FAMILIES = ["Cascadia Mono", "Consolas", "Courier New"]
CODE_PT = 10
#: a table cell's padding: the table's own on every side (zeroed while
#: folded), and left and right as far again as the cell's blocks' margins
#: make it (a hidden block takes no room, so a folded table leaves none).
#: Its grounds and row lines are painted (``paint_under``), not cell formats:
#: a cell format changed on every fold costs seconds on a long guide.
TABLE_PAD = 6
TABLE_PAD_X = 10
#: every table's width, in per cent of the column.  A table left to size
#: itself can come out 1 px wider than the column (Qt rounds its columns
#: up), which gives the whole guide a sideways scroll bar; at 100 % too.
TABLE_WIDTH_PCT = 99.9
#: a quote that is not a callout box (one inside a list item)
QUOTE_INDENT = 12
#: an image's line: proportional leading would add a share of the picture's
#: height under it
IMAGE_LEADING = 100
#: the character an inline image stands as in a block's text
OBJECT_CHAR = "￼"
#: the browser's own sheet: the widget's font follows the document's, so a
#: style polish (napari's app sheet) that resets the document's default font
#: to the widget's keeps 11 pt
BROWSER_FONT_RULE = f"font-family: '{BODY_FONT}'; font-size: {BODY_PT}pt;"

# Callouts: a paragraph that opens with ``Tip:`` / ``Note:`` /
# ``Important:`` / ``Warning:``, or a ``>`` quote, is drawn as a tinted box
# with a bar on its left.  The type pass makes the room (block margins) and
# marks the blocks; ``paint_under`` draws the box.
CALLOUT_TIP, CALLOUT_NOTE, CALLOUT_WARNING = 1, 2, 3
_CALLOUT_LEAD = re.compile(r"^(Tip|Note|Important|Warning):\s")
_CALLOUT_KIND = {"Tip": CALLOUT_TIP, "Note": CALLOUT_NOTE,
                 "Important": CALLOUT_NOTE, "Warning": CALLOUT_WARNING}
#: a quote whose text opens with this sign is a Warning box
WARNING_SIGN = "⚠"
#: the box: the text this far in from its left edge (the bar included) and
#: from the column's right edge, this much ground above and below the text
CALLOUT_PAD_L = 16
CALLOUT_PAD_R = 12
CALLOUT_PAD_V = 8
CALLOUT_BAR = 3
CALLOUT_RADIUS = 3

# Inline marks: a bold run is a control name (a rounded tint), a key (a
# key cap in the mono face) or plain bright bold (a lead-in, emphasis, and
# every bold run in a table that is not a key).
MARK_CONTROL, MARK_KEY = 1, 2
#: how far a mark's ground reaches past its text on each side (the
#: neighbouring characters are spaced apart by as much)
CONTROL_PAD = 3
KEY_PAD = 4
MARK_RADIUS = 3
KEY_PT = 9.5
KEY_WEIGHT = 500
#: a bold run of this many words or more is emphasis, not a control name
EMPHASIS_WORDS = 7
_KEY_NAMES = (r"Ctrl|Shift|Alt|Esc|Enter|Return|Space|Tab|Delete|Backspace|"
              r"Left|Right|Up|Down|Home|End|PgUp|PgDn|F\d{1,2}")
_KEY_RE = re.compile(
    r"^(?:(?:" + _KEY_NAMES + r"|[A-Z0-9])"
    r"(?:\s*\+\s*(?:click|drag|mouse wheel|arrow keys|[A-Za-z0-9]+))+"
    r"|(?:" + _KEY_NAMES + r")(?:\s*\(held\))?|Right-click|Middle-click)$")
#: a lone letter or digit is a key only where its sentence says key or its
#: table is headed Key (**X** and **Y** are also the names of two boxes)
_LONE_KEY_RE = re.compile(r"^[A-Z0-9]$")
#: quote marks at either end of a bold run stay outside a control's tint
_QUOTES = '"\u201c\u201d'
_KEY_WORD = re.compile(r"\bkeys?\b", re.I)

_P = None


def _props():
    global _P
    if _P is None:
        from qtpy.QtGui import QTextFormat
        _P = QTextFormat.Property
    return _P


def _user_prop(n: int) -> int:
    up = _props().UserProperty
    return int(getattr(up, "value", up)) + n


#: a block that held a markdown ``---`` (its rule cleared, the block hidden)
RULE_GONE = _user_prop(11)
#: char: ``MARK_CONTROL`` or ``MARK_KEY`` (what ``paint_under`` draws under it)
MARK = _user_prop(20)
#: block: its callout kind; block: a box starts here; char: the lead word
CALLOUT = _user_prop(21)
CALLOUT_START = _user_prop(23)
CALLOUT_LEAD = _user_prop(22)
#: block: it is in a table cell (``paint_under`` draws the table's rows)
TABLE_CELL = _user_prop(24)


def _rgba_colour(rgba) -> QColor:
    """A ``QColor`` of an (r, g, b, a) tuple, alpha 0-255."""
    r, g, b, a = rgba
    return QColor(int(r), int(g), int(b), int(a))


def _alpha(colour: str, a: float) -> QColor:
    c = QColor(colour)
    c.setAlphaF(float(a))
    return c


def callout_colours(kind: int, accent: str):
    """(bar, ground) of a callout box of *kind*: a Tip in the window's
    accent, a Note and a Warning in the theme's neutral and error colours."""
    if kind == CALLOUT_TIP:
        return QColor(accent), _alpha(accent, T.HELP_DOC_TIP_ALPHA)
    if kind == CALLOUT_WARNING:
        return (QColor(T.HELP_DOC_WARN_BAR),
                _rgba_colour(T.HELP_DOC_WARN_RGBA))
    return QColor(T.HELP_DOC_NOTE_BAR), _rgba_colour(T.HELP_DOC_NOTE_RGBA)


def control_ground(accent: str) -> QColor:
    """A control name's rounded ground: the window's accent, faint."""
    return _alpha(accent, T.HELP_DOC_CONTROL_ALPHA)


def is_emphasis(text: str) -> bool:
    """A bold run that reads as emphasis or a lead-in, not as a control's
    name: it ends a sentence or a clause (``**Undo.**``, ``**Object:**``;
    an ellipsis is a control's name) or runs to ``EMPHASIS_WORDS`` words."""
    t = " ".join(text.split())
    if t.endswith(("...", "…")):
        return False
    return t.endswith((".", ":", "?", "!")) or len(t.split()) >= EMPHASIS_WORDS


def mark_kind(run: str, sentence: str = "", in_table: bool = False,
              key_table: bool = False) -> int:
    """What a bold *run* is drawn as: ``MARK_KEY`` (a key or a key combo),
    ``MARK_CONTROL`` (a control's name, outside tables) or 0 (plain bold).
    *sentence* is the run's paragraph (or table cell); *key_table* says the
    run's table is headed Key."""
    t = " ".join(run.split())
    if not t:
        return 0
    if _KEY_RE.match(t):
        return MARK_KEY
    if _LONE_KEY_RE.match(t) and (key_table or _KEY_WORD.search(sentence)):
        return MARK_KEY
    if in_table or is_emphasis(t):
        return 0
    return MARK_CONTROL


def _bold_runs(frags):
    """[(first, end)] fragment-index ranges of the bold runs of *frags*: a
    run is the bold fragments next to each other, with the code spans
    between two of them (markdown gives code inside bold no weight), so
    ``**Default `[2, 1]`:**`` is classified as one run."""
    out, n, i = [], len(frags), 0
    while i < n:
        cf = frags[i][2]
        if cf.fontWeight() < 700 or cf.isImageFormat() or cf.fontFixedPitch():
            i += 1
            continue
        last, j = i, i + 1
        while j < n and frags[j][0] == frags[j - 1][0] + frags[j - 1][1]:
            fj = frags[j][2]
            if fj.isImageFormat():
                break
            if fj.fontWeight() >= 700 and not fj.fontFixedPitch():
                last = j
            elif not fj.fontFixedPitch():
                break
            j += 1
        out.append((i, last + 1))
        i = last + 1
    return out


def _frag_spans(block):
    """[(position, length, char format)] of *block*'s fragments."""
    out = []
    it = block.begin()
    while not it.atEnd():
        f = it.fragment()
        if f.isValid():
            out.append((f.position(), f.length(), f.charFormat()))
        it += 1
    return out


def _set_span(doc, pos, length, fmt):
    from qtpy.QtGui import QTextCursor
    c = QTextCursor(doc)
    c.setPosition(pos)
    c.setPosition(pos + length, QTextCursor.MoveMode.KeepAnchor)
    c.setCharFormat(fmt)


def _merge_span(doc, pos, length, fmt, c=None):
    """Merge *fmt* into [pos, pos + length) of *doc* (with the cursor *c*
    when given: one cursor for a whole pass)."""
    if c is None:
        from qtpy.QtGui import QTextCursor
        c = QTextCursor(doc)
    c.setPosition(pos)
    c.setPosition(pos + length, _KEEP)
    c.mergeCharFormat(fmt)


#: a cursor move that keeps the anchor (a selection)
_KEEP = QTextCursor.MoveMode.KeepAnchor


def _line_height_type(name: str) -> int:
    from qtpy.QtGui import QTextBlockFormat
    v = getattr(QTextBlockFormat.LineHeightTypes, name)
    return int(getattr(v, "value", v))


_PROPORTIONAL = _line_height_type("ProportionalHeight")


def _table_ranges(doc):
    """[(first, last, table)] of every table in *doc* (nested frames too)."""
    from qtpy.QtGui import QTextTable
    out, todo = [], [doc.rootFrame()]
    while todo:
        fr = todo.pop()
        for ch in fr.childFrames():
            if isinstance(ch, QTextTable):
                out.append((ch.firstPosition(), ch.lastPosition(), ch))
            todo.append(ch)
    return out


class _EditBlock:
    """``with _EditBlock(doc):`` -- the changes inside are one edit: a shown
    document lays itself out once at the end, not after each change."""

    def __init__(self, doc):
        self._c = QTextCursor(doc)

    def __enter__(self):
        self._c.beginEditBlock()
        return self

    def __exit__(self, *_exc):
        self._c.endEditBlock()
        return False


def _cell_text(cell) -> str:
    from qtpy.QtGui import QTextCursor
    c = cell.firstCursorPosition()
    c.setPosition(cell.lastCursorPosition().position(),
                  QTextCursor.MoveMode.KeepAnchor)
    return c.selectedText()


def _style_tables(doc):
    """Frame-less tables, cells padded ``TABLE_PAD`` (the cells' blocks add
    the rest of ``TABLE_PAD_X``), the header row's text bright; the grounds
    and row lines are painted.  Returns [(first, last, key table, header
    first, header last)] of every table."""
    from qtpy.QtGui import (QTextCharFormat, QTextCursor, QTextFrameFormat,
                            QTextLength)
    head = QTextCharFormat()
    head.setFontWeight(HEADING_WEIGHT)
    head.setForeground(QColor(T.HELP_DOC_TABLE_HEAD_FG))
    out = []
    for a, z, t in _table_ranges(doc):
        tf = t.format()
        tf.setBorder(0)
        tf.setBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_None)
        tf.setBorderCollapse(True)
        tf.setCellPadding(TABLE_PAD)
        tf.setCellSpacing(0)
        tf.setMargin(0)
        tf.setBottomMargin(PARA_AFTER)
        tf.setWidth(QTextLength(QTextLength.Type.PercentageLength,
                                TABLE_WIDTH_PCT))
        t.setFormat(tf)
        rows, cols = t.rows(), t.columns()
        h_lo = h_hi = -1
        key_table = False
        for col in range(cols if rows else 0):
            cell = t.cellAt(0, col)
            if not cell.isValid():
                continue
            c = cell.firstCursorPosition()
            if h_lo < 0:
                h_lo = c.position()
                key_table = bool(_KEY_WORD.search(_cell_text(cell)))
            h_hi = cell.lastCursorPosition().position()
            c.setPosition(h_hi, QTextCursor.MoveMode.KeepAnchor)
            c.mergeCharFormat(head)
        out.append((a, z, key_table, h_lo, h_hi))
    return out


def style_full_doc(doc, link: str = None, accent: str = None) -> float:
    """Typeset a markdown-built *doc* for the help window, in one walk over
    its blocks: 11 pt body at 145 % leading, 10 px after paragraphs, 18 px
    list indents; headings 18 / 15 / 12.5 pt at weight 600, ``##`` in
    *accent*, ``####`` in small muted capitals; code in the mono face;
    frame-less tables (``_style_tables``); no ``---`` rule (each rule's empty
    block is hidden: ``paint_under`` draws a rule above every open ``##``);
    callout paragraphs and quotes made room for and marked (``CALLOUT``);
    bold runs marked as control names or keys (``MARK``) with their
    neighbours spaced apart for the ground ``paint_under`` draws; images no
    wider than the column, one alone in its paragraph (a drawn equation)
    centred with ``HELP_DOC_EQUATION_MARGIN`` more air than a paragraph gap
    above and below; links in *link*, not underlined, when given
    (markdown links come in the application's link blue, which the style
    sheet cannot change).  *accent* defaults to *link*.  The text is never
    touched: ``toPlainText`` stays the guide.  Returns the time taken, in
    ms."""
    from qtpy.QtGui import (QFont, QTextBlockFormat, QTextCharFormat,
                            QTextCursor, QTextLength)
    t0 = time.perf_counter()
    accent = accent or link
    P = _props()
    doc.setUndoRedoEnabled(False)
    font = QFont(BODY_FONT)
    font.setPointSizeF(BODY_PT)
    doc.setDefaultFont(font)
    doc.setIndentWidth(INDENT_W)
    prop_h = QTextBlockFormat.LineHeightTypes.ProportionalHeight
    prop_h = int(getattr(prop_h, "value", prop_h))
    hr = P.BlockTrailingHorizontalRulerWidth
    code_props = (P.BlockCodeFence, P.BlockCodeLanguage)
    quote_prop = P.BlockQuoteLevel
    size_adj = P.FontSizeAdjustment
    abs_spacing = QFont.SpacingType.AbsoluteSpacing
    full_width = QTextLength(QTextLength.Type.PercentageLength, 100)
    edit = QTextCursor(doc)
    edit.beginEditBlock()
    try:
        # in document order: the walk keeps a pointer, not a search
        tables = sorted(_style_tables(doc))
        n_tables, t_next = len(tables), 0
        mc = QTextCursor(doc)            # one cursor for every char merge
        bold_fmt = QTextCharFormat()
        bold_fmt.setFontWeight(BOLD_WEIGHT)
        bold_fmt.setForeground(QColor(BOLD_COLOUR))
        control_fmt = QTextCharFormat(bold_fmt)
        control_fmt.setProperty(MARK, MARK_CONTROL)
        link_colour = QColor(link) if link else None
        spaced = []                     # (position, length, px) of a mark
        unmark = []                     # (position, length) of quotes
        box = None                      # [kind, last block] of an open box
        prev_quote = False

        def close_box():
            # the box's ground reaches CALLOUT_PAD_V under its last line
            nb = QTextBlockFormat()
            nb.setBottomMargin(PARA_AFTER + CALLOUT_PAD_V)
            QTextCursor(box[1]).mergeBlockFormat(nb)

        b = doc.begin()
        while b.isValid():
            bf = b.blockFormat()
            cur = QTextCursor(b)
            if bf.hasProperty(hr):
                nf = QTextBlockFormat(bf)
                nf.clearProperty(hr)
                nf.setProperty(RULE_GONE, True)
                cur.setBlockFormat(nf)
                if not b.text().strip():
                    b.setVisible(False)
                b = b.next()
                continue
            lvl = bf.headingLevel()
            nb = QTextBlockFormat()
            if lvl > 0:
                if box is not None:
                    close_box()
                    box = None
                prev_quote = False
                size, above, below, colour = HEADINGS.get(lvl, HEADING_OTHER)
                if lvl == 2 and accent:
                    colour = accent
                nb.setTopMargin(above)
                nb.setBottomMargin(below)
                nb.setLineHeight(HEADING_LEADING, prop_h)
                cur.mergeBlockFormat(nb)
                for pos, ln, cf in _frag_spans(b):
                    cf = QTextCharFormat(cf)
                    # a size adjustment wins over a point size: clear it
                    cf.clearProperty(size_adj)
                    cf.setFontPointSize(size)
                    cf.setFontWeight(HEADING_WEIGHT)
                    cf.setForeground(QColor(colour))
                    if lvl >= 4:
                        cf.setFontCapitalization(
                            QFont.Capitalization.AllUppercase)
                        cf.setFontLetterSpacingType(abs_spacing)
                        cf.setFontLetterSpacing(HEADING_CAPS_SPACING)
                    if link_colour is not None and cf.isAnchor():
                        cf.setForeground(link_colour)
                        cf.setFontUnderline(False)
                    _set_span(doc, pos, ln, cf)
                b = b.next()
                continue
            pos0 = b.position()
            text = b.text()
            while t_next < n_tables and tables[t_next][1] < pos0:
                t_next += 1
            table = (tables[t_next] if t_next < n_tables
                     and tables[t_next][0] <= pos0 else None)
            code = any(bf.hasProperty(p) for p in code_props) \
                or bf.nonBreakableLines()
            frags = _frag_spans(b)
            # ---- callouts: a Tip: / Note: / Warning: paragraph, a quote
            quote = bf.hasProperty(quote_prop)
            kind, start, lead = 0, False, None
            if table is None and not code and b.textList() is None:
                lead = _CALLOUT_LEAD.match(text)
                if lead:
                    kind, start = _CALLOUT_KIND[lead.group(1)], True
                elif quote and box is not None and prev_quote:
                    # Qt keeps no boundary between two quotes in a row:
                    # they are one box, its kind from its first block
                    kind = box[0]
                elif quote:
                    kind = (CALLOUT_WARNING
                            if text.lstrip().startswith(WARNING_SIGN)
                            else CALLOUT_NOTE)
                    start = True
            if box is not None and (start or not kind):
                close_box()
                box = None
            prev_quote = quote
            if table is not None:
                nb.setLineHeight(TABLE_LEADING, prop_h)
                nb.setTopMargin(0)
                nb.setBottomMargin(0)
                nb.setLeftMargin(TABLE_PAD_X - TABLE_PAD)
                nb.setRightMargin(TABLE_PAD_X - TABLE_PAD)
                nb.setProperty(TABLE_CELL, True)
            elif code:
                nb.setLineHeight(CODE_LEADING, prop_h)
                nb.setTopMargin(0)
                nb.setBottomMargin(PARA_AFTER)
            else:
                n_images = sum(1 for _p, _l, cf in frags
                               if cf.isImageFormat())
                image = n_images > 0
                nb.setLineHeight(IMAGE_LEADING if image else BODY_LEADING,
                                 prop_h)
                nb.setTopMargin(0)
                tl = b.textList()
                if tl is not None:
                    last = tl.itemNumber(b) == tl.count() - 1
                    nb.setBottomMargin(PARA_AFTER if last else ITEM_AFTER)
                else:
                    nb.setBottomMargin(PARA_AFTER)
                if (n_images == 1 and tl is None and not kind and not quote
                        and not text.replace(OBJECT_CHAR, "").strip()):
                    # an image alone in its paragraph (a drawn equation):
                    # centred on its own line, with air above and below
                    nb.setAlignment(Qt.AlignmentFlag.AlignHCenter)
                    # (Qt keeps the larger of two touching margins, so the
                    # air is added to the paragraph gap, not set beside it)
                    air = PARA_AFTER + T.HELP_DOC_EQUATION_MARGIN
                    nb.setTopMargin(air)
                    nb.setBottomMargin(air)
                if kind:
                    nb.setProperty(CALLOUT, kind)
                    nb.setProperty(CALLOUT_START, start)
                    nb.setLeftMargin(CALLOUT_PAD_L)
                    nb.setRightMargin(CALLOUT_PAD_R)
                    nb.setTopMargin(CALLOUT_PAD_V if start else 0)
                    if start:
                        box = [kind, b]
                    else:
                        box[1] = b
                elif quote:
                    nb.setLeftMargin(QUOTE_INDENT)
            cur.mergeBlockFormat(nb)
            # ---- inline: code, images, bold (controls, keys), links
            runs = {}                   # fragment index -> its run's mark
            for a, z in (() if code else _bold_runs(frags)):
                kind_ = 0
                linked = any(frags[i][2].isAnchor() for i in range(a, z))
                in_head = (table is not None
                           and table[3] <= frags[a][0] <= table[4])
                if not linked and not in_head:
                    q0 = r0 = frags[a][0]
                    q1 = r1 = frags[z - 1][0] + frags[z - 1][1]
                    # quote marks inside the bold stay outside the tint
                    while r0 < r1 and text[r0 - pos0] in _QUOTES:
                        r0 += 1
                    while r1 > r0 and text[r1 - 1 - pos0] in _QUOTES:
                        r1 -= 1
                    kind_ = mark_kind(text[r0 - pos0:r1 - pos0], text,
                                      table is not None,
                                      table is not None and table[2])
                    if kind_ == MARK_CONTROL:
                        unmark.extend(sp for sp in ((q0, r0 - q0),
                                                    (r1, q1 - r1)) if sp[1])
                    if kind_:
                        spaced.append((r0, r1 - r0, KEY_PAD
                                       if kind_ == MARK_KEY else CONTROL_PAD))
                for i in range(a, z):
                    runs[i] = kind_
            for fi, (pos, ln, cf) in enumerate(frags):
                if cf.isImageFormat():
                    imf = cf.toImageFormat()
                    if hasattr(imf, "setMaximumWidth"):
                        imf.setMaximumWidth(full_width)
                    _set_span(doc, pos, ln, imf)
                    continue
                anchor = link_colour is not None and cf.isAnchor()
                kind_ = runs.get(fi, 0)
                if kind_ == MARK_KEY:
                    k = QTextCharFormat(cf)
                    k.clearProperty(size_adj)
                    k.setFontFamilies(CODE_FAMILIES)
                    k.setFontFixedPitch(True)
                    k.setFontPointSize(KEY_PT)
                    k.setFontWeight(KEY_WEIGHT)
                    k.setForeground(QColor(T.HELP_DOC_KEY_FG))
                    k.setProperty(MARK, MARK_KEY)
                    _set_span(doc, pos, ln, k)
                    continue
                if cf.fontFixedPitch() or code:
                    mono = QTextCharFormat(cf)
                    mono.clearProperty(size_adj)
                    mono.setFontFamilies(CODE_FAMILIES)
                    mono.setFontFixedPitch(True)
                    mono.setFontPointSize(CODE_PT)
                    if kind_ == MARK_CONTROL:
                        # code inside a control's bold name: tinted with it
                        mono.setProperty(MARK, MARK_CONTROL)
                    if anchor:
                        mono.setForeground(link_colour)
                        mono.setFontUnderline(False)
                    _set_span(doc, pos, ln, mono)
                    continue
                merge = None
                if cf.fontWeight() >= 700:
                    merge = QTextCharFormat(control_fmt if kind_ == MARK_CONTROL
                                            else bold_fmt)
                if anchor:
                    if merge is None:
                        merge = QTextCharFormat()
                    merge.setForeground(link_colour)
                    merge.setFontUnderline(False)
                if merge is not None:
                    _merge_span(doc, pos, ln, merge, mc)
            if lead:
                bar = (callout_colours(kind, accent)[0]
                       if (accent or kind != CALLOUT_TIP)
                       else QColor(BOLD_COLOUR))
                lf = QTextCharFormat()
                lf.setForeground(bar)
                lf.setFontWeight(HEADING_WEIGHT)
                lf.setProperty(CALLOUT_LEAD, True)
                _merge_span(doc, pos0, len(lead.group(1)) + 1, lf, mc)
            b = b.next()
        if box is not None:
            close_box()
        # a mark's ground reaches past its text: the character before it
        # and its own last character are spaced apart by as much, so the gap
        # a reader sees stays a space (the text is unchanged)
        if unmark:
            plain = QTextCharFormat()
            plain.setProperty(MARK, 0)
            for pos, ln in unmark:
                _merge_span(doc, pos, ln, plain, mc)
        for pos, ln, px in spaced:
            # only beside a space: before a comma, a full stop or the 's of
            # a possessive the pad would open a gap ("Curation 's"), and
            # the ground then ends with the text.  A mark that opens its
            # block reaches into the margin left of it (a first-line indent
            # would wrap a key in a table: its column widths leave it out)
            blk = doc.findBlock(pos)
            bt, a = blk.text(), pos - blk.position()
            at = []
            if a > 0 and bt[a - 1].isspace():
                at.append(pos - 1)
            if a + ln >= len(bt) or bt[a + ln].isspace():
                at.append(pos + ln - 1)
            sp = QTextCharFormat()
            sp.setFontLetterSpacingType(abs_spacing)
            sp.setFontLetterSpacing(px)
            for q in at:
                _merge_span(doc, q, 1, sp, mc)
    finally:
        edit.endEditBlock()
    doc.markContentsDirty(0, doc.characterCount())
    return (time.perf_counter() - t0) * 1000.0


# ------------------------------------------------------- the under-paint --
def _line_x(line, i) -> float:
    r = line.cursorToX(i)
    return r[0] if isinstance(r, tuple) else r


def _span_rects(lay, block, pos, ln):
    """Document rects of the characters [pos, pos + ln) of *block*, one per
    line, each the height of the glyphs (not the line's leading)."""
    from qtpy.QtCore import QRectF
    bl = block.layout()
    if bl is None or bl.lineCount() == 0:
        return []
    # the block's rect starts at its layout's origin (a table cell's too);
    # cursorToX counts from there, the left margin included
    origin = lay.blockBoundingRect(block).topLeft()
    a = pos - block.position()
    z = a + ln
    out = []
    for k in range(bl.lineCount()):
        line = bl.lineAt(k)
        s = line.textStart()
        e = s + line.textLength()
        lo, hi = max(a, s), min(z, e)
        if lo >= hi:
            continue
        x1, x2 = _line_x(line, lo), _line_x(line, hi)
        out.append(QRectF(origin.x() + x1, origin.y() + line.y(), x2 - x1,
                          line.ascent() + line.descent()))
    return out


def _block_marks(block):
    """[(mark, first, end)] of *block*'s marked runs: adjacent fragments of
    one mark are one run (the mark's spacing splits it in two)."""
    out, run = [], None
    it = block.begin()
    while not it.atEnd():
        f = it.fragment()
        cf = f.charFormat()
        m = cf.intProperty(MARK) if cf.hasProperty(MARK) else 0
        if run is not None and m == run[0] and f.position() == run[2]:
            run[2] = f.position() + f.length()
        else:
            if run is not None:
                out.append(tuple(run))
            run = [m, f.position(), f.position() + f.length()] if m else None
        it += 1
    if run is not None:
        out.append(tuple(run))
    return out


def _table_rows(lay, table, cache=None):
    """[(row, left, right, top, bottom)] of *table*'s rows in document
    coordinates.  A row runs across the cells (their content less the cell
    padding: the frame's own rect sits a padding to the right) and from its
    cells' first line less the padding to the next row's top (the last row:
    its tallest cell's last line, leading included, plus the padding).
    With *cache* (a dict) the rows are kept per table, relative to its
    frame, until the document's revision, width or the table's height
    changes (a zoom relays the text out without a revision)."""
    fr = lay.frameBoundingRect(table)
    key = None
    if cache is not None:
        doc = table.document()
        key = (doc.revision(), round(doc.textWidth()), round(fr.height()))
        hit = cache.get(table.firstPosition())
        if hit is not None and hit[0] == key:
            x, y = fr.left(), fr.top()
            return [(r, x + a, x + b, y + c, y + d)
                    for r, a, b, c, d in hit[1]]
    pad = table.format().cellPadding()
    cols = table.columns()
    out = []
    for r in range(table.rows()):
        top = bottom = left = None
        for c in range(cols):
            cell = table.cellAt(r, c)
            if not cell.isValid():
                continue
            a = lay.blockBoundingRect(cell.firstCursorPosition().block())
            zb = cell.lastCursorPosition().block()
            z = lay.blockBoundingRect(zb)
            # the last line's full height, its leading included (the rect
            # stops at the glyphs): what the row's height is made of
            zl = zb.layout()
            end = z.bottom()
            if zl is not None and zl.lineCount():
                ln = zl.lineAt(zl.lineCount() - 1)
                h = ln.height()
                zf = zb.blockFormat()
                if zf.lineHeightType() == _PROPORTIONAL:
                    # the leading follows the line: the row holds it
                    h = h * zf.lineHeight() / 100.0
                end = max(end, z.top() + ln.y() + h)
            top = a.top() if top is None else min(top, a.top())
            bottom = end if bottom is None else max(bottom, end)
            left = a.left() if left is None else min(left, a.left())
        if top is not None:
            out.append((r, left - pad, None, top - pad, bottom + pad))
    # a row ends where the next begins (the measure above is within a
    # pixel), and every row spans the widest
    if out:
        # the frame's rect sits a padding right of the cells but has the
        # table's width
        x1 = min(o[1] for o in out)
        x2 = x1 + fr.width()
        out = [(r, x1, x2, c,
                out[k + 1][3] if k + 1 < len(out) else d)
               for k, (r, _a, _b, c, d) in enumerate(out)]
    if key is not None:
        x, y = fr.left(), fr.top()
        # one entry per table: a stale one is replaced, never piled up
        cache[table.firstPosition()] = (
            key, [(r, a - x, b - x, c - y, d - y) for r, a, b, c, d in out])
    return out


def _cached_marks(block, cache):
    """``_block_marks`` of *block*, kept in *cache* (a dict) per document
    revision: a repaint reads no fragment format again."""
    if cache is None:
        return _block_marks(block)
    rev = block.document().revision()
    if cache.get("_rev") != rev:
        cache.clear()
        cache["_rev"] = rev
    n = block.blockNumber()
    got = cache.get(n)
    if got is None:
        got = cache[n] = _block_marks(block)
    return got


def _first_block_near(doc, lay, start, lo, back: int = 8):
    """The block to start the paint's walk at: from *start* (a heading,
    always shown), a bisection over the shown blocks of the open text to
    the first whose bottom reaches *lo*, then *back* blocks earlier (a table
    row's cells are not in height order) and back to the start of a callout
    box it is inside."""
    a, z = start.blockNumber(), doc.blockCount() - 1
    if z - a < 2 * back:
        return start

    def bottom(n):
        b = doc.findBlockByNumber(n)
        while b.isValid() and not b.isVisible():
            b = b.next()
        return lay.blockBoundingRect(b).bottom() if b.isValid() else 1e18
    lo_n, hi_n = a, z
    while lo_n < hi_n:
        mid = (lo_n + hi_n) // 2
        if bottom(mid) < lo:
            lo_n = mid + 1
        else:
            hi_n = mid
    b = doc.findBlockByNumber(max(a, lo_n - back))
    while b.blockNumber() > a:
        bf = b.blockFormat()
        if not bf.hasProperty(CALLOUT) or bf.boolProperty(CALLOUT_START):
            break
        b = b.previous()
    return b


def rule_y(head_rect, top_margin) -> int:
    """The pixel row of the rule above a ``##`` heading whose block rect is
    *head_rect*: midway in the space above its text (its space above and
    the paragraph space of the block before it)."""
    return int(head_rect.top() - (top_margin + PARA_AFTER) / 2.0)


def paint_under(browser, accent: str, heads=(), ruled=(), cache=None,
                clip=None, marks_cache=None):
    """Paint the full guide's look under *browser*'s text (Qt draws the text
    over it): a 1 px rule above each ``##`` heading in *ruled* (block
    numbers), the callout boxes, the tables' header and zebra grounds and
    row lines, the control names' rounded grounds and the key caps, from the
    marks ``style_full_doc`` left.  *heads* are the
    ``##`` block numbers, in order: the walk starts at the last one above
    the view (``hitTest`` is unreliable over hidden blocks).  Tinted
    elements take *accent*; the others the theme's ``HELP_DOC_*`` colours.
    *cache*: a dict the browser keeps for the tables' row geometry;
    *marks_cache*: one for the blocks' marks; *clip*: the exposed rect in
    viewport coordinates (the whole viewport when None): nothing outside it
    is measured."""
    from qtpy.QtCore import QRectF
    from qtpy.QtGui import QTextCursor
    doc = browser.document()
    lay = doc.documentLayout()
    dy = browser.verticalScrollBar().value()
    dx = browser.horizontalScrollBar().value()
    vh = browser.viewport().height()
    margin = doc.documentMargin()
    tw = doc.textWidth()
    right = (tw if tw > 0 else browser.viewport().width()) - margin
    if clip is not None:
        lo, hi = dy + clip.top() - 20, dy + clip.bottom() + 20
    else:
        lo, hi = dy - 20, dy + vh + 20
    rules = []
    for n in ruled:
        hb = doc.findBlockByNumber(n)
        if not hb.isValid() or not hb.isVisible():
            continue
        r = lay.blockBoundingRect(hb)
        if r.bottom() < lo or r.top() - 40 > hi:
            continue
        rules.append(rule_y(r, hb.blockFormat().topMargin()))
    # the walk: from the last heading above the view
    b = doc.begin()
    for n in heads:
        hb = doc.findBlockByNumber(n)
        if not hb.isValid() or not hb.isVisible():
            continue
        if lay.blockBoundingRect(hb).top() > lo:
            break
        b = hb
    b = _first_block_near(doc, lay, b, lo)
    boxes, marks, rows = [], [], []
    t_end = -1                          # the last table's last position
    while b.isValid():
        if not b.isVisible():
            b = b.next()
            continue
        r = lay.blockBoundingRect(b)
        if r.top() > hi:
            break
        bf = b.blockFormat()
        if b.position() > t_end and bf.hasProperty(TABLE_CELL):
            t = QTextCursor(b).currentTable()
            if t is not None:
                t_end = t.lastPosition()
                rows.extend(_table_rows(lay, t, cache))
        kind = bf.intProperty(CALLOUT) if bf.hasProperty(CALLOUT) else 0
        if kind:
            bl = b.layout()
            if bl is not None and bl.lineCount():
                first, last = bl.lineAt(0), bl.lineAt(bl.lineCount() - 1)
                y1 = r.top() + first.y() - CALLOUT_PAD_V
                y2 = (r.top() + last.y() + last.ascent() + last.descent()
                      + CALLOUT_PAD_V)
                if boxes and not bf.boolProperty(CALLOUT_START):
                    boxes[-1][2] = y2
                else:
                    boxes.append([kind, y1, y2, r.left()])
        if r.bottom() >= lo:
            for m, a, z in _cached_marks(b, marks_cache):
                marks.append((m, b, a, z))
        b = b.next()
    if not (rules or boxes or marks or rows):
        return
    p = QPainter(browser.viewport())
    try:
        p.translate(-dx, -dy)
        # the 1 px lines and the table grounds on whole pixels, not
        # anti-aliased: a line between two pixel rows (a 125 % or 150 %
        # screen) would draw as two dim ones
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        if rules:
            p.setPen(QPen(QColor(T.HELP_DOC_RULE), 1))
            for y in rules:
                p.drawLine(QPoint(int(margin), y), QPoint(int(right) - 1, y))
        head_bg = _rgba_colour(T.HELP_DOC_TABLE_HEAD_RGBA)
        zebra = _rgba_colour(T.HELP_DOC_TABLE_ZEBRA_RGBA)
        head_line = QColor(T.HELP_DOC_TABLE_HEAD_LINE)
        row_line = QColor(T.HELP_DOC_TABLE_LINE)
        for k, x1, x2, y1, y2 in rows:
            if y2 < lo or y1 > hi:
                continue
            x1, x2, y1, y2 = round(x1), round(x2), round(y1), round(y2)
            ground = head_bg if k == 0 else (zebra if k % 2 == 0 else None)
            if ground is not None:
                p.fillRect(QRect(x1, y1, x2 - x1, y2 - y1), ground)
            # the row's last pixel row
            p.setPen(QPen(head_line if k == 0 else row_line, 1))
            p.drawLine(QPoint(x1, y2 - 1), QPoint(x2 - 1, y2 - 1))
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        for kind, y1, y2, x1 in boxes:
            if y2 < lo or y1 > hi:
                continue
            bar, ground = callout_colours(kind, accent)
            p.setBrush(ground)
            p.drawRoundedRect(QRectF(x1, y1, right - x1, y2 - y1),
                              CALLOUT_RADIUS, CALLOUT_RADIUS)
            p.setBrush(bar)
            p.drawRect(QRectF(x1, y1, CALLOUT_BAR, y2 - y1))
        ctrl = control_ground(accent)
        key_fill = _rgba_colour(T.HELP_DOC_KEY_FILL_RGBA)
        key_edge = QPen(_rgba_colour(T.HELP_DOC_KEY_EDGE_RGBA), 1)
        for m, blk, a, z in marks:
            pad = KEY_PAD if m == MARK_KEY else CONTROL_PAD
            # the ground reaches left only where the type pass made room: a
            # space before the mark, or the start of the block (the margin)
            a_rel = a - blk.position()
            bt = blk.text()
            first_pad = pad if a_rel == 0 or bt[a_rel - 1].isspace() else 0
            for k, rr in enumerate(_span_rects(lay, blk, a, z - a)):
                left = first_pad if k == 0 else pad
                if m == MARK_KEY:
                    p.setPen(key_edge)
                    p.setBrush(key_fill)
                    p.drawRoundedRect(rr.adjusted(-left + 0.5, 0.5,
                                                  -0.5, -0.5),
                                      MARK_RADIUS, MARK_RADIUS)
                else:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(ctrl)
                    p.drawRoundedRect(rr.adjusted(-left, 0, 0, 0),
                                      MARK_RADIUS, MARK_RADIUS)
    finally:
        p.end()


class GuideBrowser(QTextBrowser):
    """A help window's text browser: Qt draws the text over the look that
    ``paint_under`` paints first (the viewport's ground is already filled).
    The plain help window uses it as it is (every ``##`` open, a rule above
    each); ``_FoldBrowser`` adds the fold rows."""

    def __init__(self, parent=None, accent: str = None):
        super().__init__(parent)
        self._look_accent = accent
        self._heads_key = None
        self._heads = []
        self._rows_doc = None
        self._rows_cache = {}
        self._marks_cache = {}

    def look_accent(self) -> str:
        """The colour of the tinted elements: the window's accent."""
        return self._look_accent or HEADINGS[2][3]

    def set_look_accent(self, accent: str):
        self._look_accent = accent
        self.viewport().update()

    def look_heads(self):
        """(every ``##`` block number, the ones ruled above)."""
        doc = self.document()
        key = (id(doc), doc.blockCount())
        if key != self._heads_key:
            heads, b = [], doc.begin()
            while b.isValid():
                if b.blockFormat().headingLevel() == 2:
                    heads.append(b.blockNumber())
                b = b.next()
            self._heads_key, self._heads = key, heads
        return self._heads, self._heads

    def paint_over(self):
        """What a subclass paints over the text."""

    def paintEvent(self, ev):
        try:
            heads, ruled = self.look_heads()
            doc = self.document()
            if self._rows_doc is not doc:
                # a new document (a fill, a hop): its tables measured anew
                # (the wrapper is kept: an id can be reused, a wrapper not)
                self._rows_doc, self._rows_cache = doc, {}
                self._marks_cache = {}
            paint_under(self, self.look_accent(), heads, ruled,
                        self._rows_cache, clip=ev.rect(),
                        marks_cache=self._marks_cache)
        except Exception:
            _log("look paint: " + traceback.format_exc(limit=2))
        try:
            super().paintEvent(ev)
            self.paint_over()
        except Exception:
            _log("guide paint: " + traceback.format_exc(limit=2))


# ------------------------------------------------------ the fold, by ## --
#: space above a folded heading, past the previous row's summary (an open
#: one keeps HEADINGS[2]'s 28 px); after text, a folded heading has 18 px
FOLD_ABOVE = 4
FOLD_TOP_FIRST = 18
#: a folded heading's leading (an open one keeps HEADING_LEADING)
FOLD_LEADING = 100
#: room left of a heading's text for the chevron, right of it for the count
FOLD_HEAD_LEFT = 22
#: room right of a heading's text: the widest count label plus this gap
COUNT_GAP = 8
#: a press and a release further apart than this are a drag, not a click
CLICK_SLOP = 4
CHEVRON_PX = 14
CHEVRON_COLOUR = "#8a8a8a"
SUMMARY_PT = 10.5
SUMMARY_COLOUR = "#8f8f8f"
SUMMARY_GAP = 2
COUNT_PT = 10
COUNT_COLOUR = "#7a7a7a"
HAIRLINE_COLOUR = "#2a2a2a"
HOVER_ALPHA = 0.08
#: the longest summary kept (it is elided to one line when painted)
SUMMARY_MAX = 240


def _ev_pos(ev):
    try:
        return ev.position().toPoint()
    except AttributeError:                           # pragma: no cover
        return ev.pos()


#: the jump-list item role that holds whether its section is open
LIT_ROLE = int(getattr(Qt.ItemDataRole.UserRole, "value",
                       Qt.ItemDataRole.UserRole)) + 1


def _first_sentence(text: str) -> str:
    """The first sentence of *text* (to the first . ! ? followed by a space),
    at most ``SUMMARY_MAX`` characters."""
    import re
    t = " ".join(text.split())
    m = re.search(r"[.!?](\s|$)", t)
    if m:
        t = t[:m.start() + 1]
    return t[:SUMMARY_MAX]


def _count_font():
    from qtpy.QtGui import QFont
    f = QFont(BODY_FONT)
    f.setPointSizeF(COUNT_PT)
    return f


def _count_room(sections) -> int:
    """The room right of a heading's text: the widest count label among
    *sections*, by the count font's own metrics, plus ``COUNT_GAP``."""
    from qtpy.QtGui import QFontMetrics
    fm = QFontMetrics(_count_font())
    widest = max([fm.horizontalAdvance(WORD_COUNT.format(n=s.words))
                  for s in sections if s.words] or [0])
    return widest + COUNT_GAP if widest else COUNT_GAP


def _is_code_block(fmt) -> bool:
    P = _props()
    return (fmt.hasProperty(P.BlockCodeFence)
            or fmt.hasProperty(P.BlockCodeLanguage)
            or fmt.nonBreakableLines())


def _summary_font():
    from qtpy.QtGui import QFont
    f = QFont(BODY_FONT)
    f.setPointSizeF(SUMMARY_PT)
    return f


def _summary_room() -> int:
    """A folded heading's space below: its summary line, then the hairline."""
    from qtpy.QtGui import QFontMetrics
    return QFontMetrics(_summary_font()).lineSpacing() + SUMMARY_GAP + 4


class _Section:
    """One ``##`` section of the full view: its heading block, the block
    after its last (both block numbers), its slug and words, and the tables
    inside it with their own formats (zeroed while folded)."""

    __slots__ = ("head", "end", "slug", "title", "summary", "words", "tables")

    def __init__(self, head, end, slug, title):
        self.head, self.end, self.slug, self.title = head, end, slug, title
        self.summary, self.words, self.tables = "", 0, []


class _FoldBrowser(GuideBrowser):
    """The full view's browser.  It paints each ``##`` heading's fold row
    over the text (the chevron, the count, the folded summary line, the
    hairline, the hover tint) and toggles a section on a click on its row;
    the text itself is never changed, so ``toPlainText`` stays the guide.
    Under the text it paints the guide's look (``paint_under``) in the
    window's accent, with a rule above an open section only after open text
    (a folded row has its own hairline)."""

    def __init__(self, parent):
        super().__init__(parent)
        self._owner = None
        self._hover = -1
        self._press_row = -1
        self._press_pos = None
        self.viewport().setMouseTracking(True)

    def set_owner(self, owner):
        self._owner = owner

    def hover_row(self) -> int:
        return self._hover

    def look_accent(self) -> str:
        o = self._owner
        if o is not None and not _dead(o):
            return getattr(o, "_accent", None) or super().look_accent()
        return super().look_accent()

    def look_heads(self):
        o = self._owner
        if o is None or _dead(o) or o.fill_state() != FILL_DONE:
            return (), ()
        secs, opened = o._sections, o._open
        heads = [s.head for s in secs]
        ruled = [s.head for i, s in enumerate(secs)
                 if i in opened and (i == 0 or (i - 1) in opened)]
        return heads, ruled

    def paint_over(self):
        o = self._owner
        if o is not None and not _dead(o):
            try:
                o._paint_fold(self)
            except Exception:
                _log("fold paint: " + traceback.format_exc(limit=2))

    def _row_at(self, pos) -> int:
        o = self._owner
        if o is None or _dead(o):
            return -1
        return o._row_at(pos)

    def mouseMoveEvent(self, ev):
        try:
            super().mouseMoveEvent(ev)
            row = self._row_at(_ev_pos(ev))
            if row != self._hover:
                self._hover = row
                self.viewport().update()
            if row >= 0:
                self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
            elif not self.anchorAt(_ev_pos(ev)):
                self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
        except Exception:
            _log("fold move: " + traceback.format_exc(limit=2))

    def focusNextPrevChild(self, nxt):
        """Tab steps through the links of the open text only: a link in a
        folded section is skipped (its block is hidden)."""
        try:
            moved = super().focusNextPrevChild(nxt)
            for _ in range(self.document().blockCount()):
                c = self.textCursor()
                if not moved or not c.hasSelection() or c.block().isVisible():
                    break
                moved = super().focusNextPrevChild(nxt)
            return moved
        except Exception:
            _log("fold tab: " + traceback.format_exc(limit=2))
            return False

    def leaveEvent(self, ev):
        try:
            super().leaveEvent(ev)
            if self._hover != -1:
                self._hover = -1
                self.viewport().update()
        except Exception:
            _log("fold leave: " + traceback.format_exc(limit=2))

    def mousePressEvent(self, ev):
        try:
            self._press_pos = _ev_pos(ev)
            self._press_row = self._row_at(self._press_pos)
            super().mousePressEvent(ev)
        except Exception:
            _log("fold press: " + traceback.format_exc(limit=2))

    def mouseReleaseEvent(self, ev):
        try:
            pos = _ev_pos(ev)
            row = self._row_at(pos)
            on_fold_link = self.anchorAt(pos).startswith(FOLD_SCHEME)
            super().mouseReleaseEvent(ev)
            # a click on the heading's text is its link (anchorClicked); a
            # click elsewhere on the row toggles here; a drag (a selection)
            # that starts and ends on the row does not
            still = (self._press_pos is not None
                     and (pos - self._press_pos).manhattanLength()
                     <= CLICK_SLOP)
            if (ev.button() == Qt.MouseButton.LeftButton and row >= 0
                    and row == self._press_row and still
                    and not on_fold_link):
                o = self._owner
                if o is not None and not _dead(o):
                    o.toggle_section(row)
            self._press_row = -1
            self._press_pos = None
        except Exception:
            _log("fold release: " + traceback.format_exc(limit=2))


def browser_sheet(extra: str = "") -> str:
    """The full text's browser sheet: the dark page, the body colour and the
    body font (see ``BROWSER_FONT_RULE``)."""
    return (f"QTextBrowser {{ background-color: #1e1e1e; border: 0;"
            f" color: {BODY_COLOUR}; {BROWSER_FONT_RULE} }}" + extra)


# ------------------------------------------------------------- the dialog --
class HelpCardDialog(QDialog):
    """The ``?`` window in card mode (see the module docstring)."""

    def __init__(self, parent, title: str, md_path, accent: str = None,
                 crumb: str = None, *, registry: dict = None, key: str = None,
                 card=None, section=None, text: str = None, parsed=None):
        super().__init__(parent)
        accent = guide_accent(md_path, accent)
        t0 = time.perf_counter()
        self._registry = registry if registry is not None else {}
        self._key = key if key is not None else str(md_path)
        self._home = dict(path=Path(str(md_path)), title=title, crumb=crumb,
                          accent=accent)
        self._accent = accent
        self._history = []
        self._token = 0
        self._fill_state = FILL_NONE
        self._pending = None
        self._mode = FOLDED
        self._closing = False
        self._card_view = None
        self._card_index = 0
        self._cards = []
        self._related = []
        self._jump = []
        self._full_text = ""
        self._path = Path(str(md_path))
        self._parsed = None
        self._refused_lines = []
        self._narrow = False
        self._fill_token = -1
        self._fold_from_card = True
        self._refused_full = ""
        #: how the window was placed (``place_window``)
        self.placement = PLACED_CENTRED
        #: one layout per window: (column, room) it was decided for, and the
        #: decision (clip beside the steps on every card, or under them)
        self._layout_key = None
        self._layout_wide = True
        self._measure_views = []
        #: the full view's ``##`` sections (``_Section``), which are open,
        #: the one the jump list opened last, and an open set to restore
        self._sections = []
        self._open = set()
        self._jump_opened = None
        self._pending_open = None
        self._icon_cache = {}
        #: the opening height is an estimate made before the show; the
        #: first show sets it from the laid-out page
        self._fit_on_show = False
        #: the height the window last set itself (None: the reader's, or
        #: a remembered one): a card switch grows only a height it set
        self._auto_h = None

        self.setWindowTitle(title)
        self.setModal(False)
        try:
            self.setWindowFlags(Qt.WindowType.Tool | Qt.WindowType.WindowTitleHint
                                | Qt.WindowType.WindowCloseButtonHint
                                | Qt.WindowType.CustomizeWindowHint)
        except Exception:
            pass
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setStyleSheet(T._DIALOG_STYLE)
        self.resize(*DIALOG_SIZE)
        self.setMinimumSize(*DIALOG_MIN)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self._root = root
        self._build_band()
        root.addWidget(self.band)

        self.stack = QStackedWidget(self)
        root.addWidget(self.stack, 1)
        self._build_card_page()
        self._build_full_page()
        self._build_fold()
        root.addWidget(self.fold_wrap)
        self._build_footer()
        root.addWidget(self.footer)

        self._back_sc = QShortcut(QKeySequence("Alt+Left"), self)
        self._back_sc.activated.connect(self.go_back)

        self._load(self._path, text=text, parsed=parsed, title=title,
                   crumb=crumb, accent=accent, card=card, section=section)
        self._size_for_card(parent)
        _perf(f"card dialog built in {(time.perf_counter() - t0) * 1000:.1f} ms"
              f" ({self._path.name})")

    def geometry_key(self):
        """The kind of window, for its remembered place: (the step of its
        own guide, whether the card it shows holds a clip)."""
        crumb = band_for_guide(self._home["path"].name)[0] or ""
        return (crumb, self.card_has_clip())

    def card_has_clip(self) -> bool:
        """Whether the card on show holds a clip."""
        v = self._card_view
        return bool(v is not None and not _dead(v) and v.card.media)

    def _max_height(self, parent=None) -> int:
        """The tallest the window opens: its screen's free height less
        ``SCREEN_MARGIN``."""
        scr = None
        try:
            scr = self.screen() if self.isVisible() else None
            if scr is None and parent is not None and not _dead(parent):
                scr = parent.screen()
        except Exception:
            scr = None
        scr = scr or QApplication.primaryScreen()
        if scr is None:
            return 10 ** 6
        return scr.availableGeometry().height() - SCREEN_MARGIN

    def _footer_height(self, width: int) -> int:
        """The footer's height at *width*: its Related chips wrap in the
        room the head and Close leave them (the footer layout's own height
        for a width gives the chips only their minimum, one chip wide)."""
        lay = self.footer.layout()
        m = lay.contentsMargins()
        fixed = [self.close_btn]
        if not self.related_head.isHidden():
            fixed.append(self.related_head)
        room = width - m.left() - m.right() - sum(
            w.sizeHint().width() + lay.spacing() for w in fixed)
        h = max(w.sizeHint().height() for w in fixed)
        if not self.related_box.isHidden() and self.related_flow.count():
            h = max(h, self.related_flow.heightForWidth(max(1, room)))
        # an estimate (Close draws a few px taller than its hint): the
        # first show replaces it with a measurement (``_page_shortfall``)
        return max(h + m.top() + m.bottom(), self.footer.minimumHeight())

    def card_content_height(self, width: int = None) -> int:
        """The window's height that shows the card on show whole, with
        nothing under it, at *width* (default: the window's): the band, the
        chip strip, the lead, the Do-this box and the clip, the fold bar and
        the footer."""
        width = self.width() if width is None else width
        self.ensurePolished()
        lay = self.card_page.layout()
        m = lay.contentsMargins()
        column = max(1, width - m.left() - m.right())
        h = m.top() + m.bottom()
        if not self.chips.isHidden():
            h += self._strip_height(column) + lay.spacing()
        v = self._card_view
        if v is not None and not _dead(v):
            vh = v.layout().totalHeightForWidth(column)
            h += vh if vh > 0 else v.sizeHint().height()
        h += max(self.band.sizeHint().height(), self.band.minimumHeight())
        if not self.fold_wrap.isHidden():
            h += self.fold_wrap.sizeHint().height()
        if not self.footer.isHidden():
            h += self._footer_height(width)
        return h + CONTENT_SLACK

    def card_window_height(self, width: int = None, parent=None) -> int:
        """The height a window opens at for the card on show: a card with a
        clip ``DIALOG_SIZE_CLIP``'s, one without its content's
        (``card_content_height``); between the window's minimum and the
        screen's free height less ``SCREEN_MARGIN``."""
        if self.card_has_clip():
            h = DIALOG_SIZE_CLIP[1]
        elif self.isVisible() and width in (None, self.width()):
            h = self.height() + self._page_shortfall()
        else:
            h = self.card_content_height(width)
        return max(DIALOG_MIN[1], min(h, self._max_height(parent)))

    def _page_shortfall(self) -> int:
        """On a shown window: the pixels the card page needs beyond the
        room it has (negative: room to spare), from the laid-out page and
        the card's height for the page's width with no scroll bar.  Exact
        where ``card_content_height`` only estimates the chrome around it
        (the footer's and the scroll area's own heights)."""
        self.layout().activate()
        vp = self.card_scroll.viewport()
        sb = self.card_scroll.verticalScrollBar()
        width = vp.width() + (sb.width() if sb.isVisible() else 0)
        lay = self.card_page.layout()
        m = lay.contentsMargins()
        column = max(1, width - m.left() - m.right())
        need = m.top() + m.bottom()
        if not self.chips.isHidden():
            need += self._strip_height(column) + lay.spacing()
        v = self._card_view
        if v is not None and not _dead(v):
            vh = v.layout().totalHeightForWidth(column)
            need += vh if vh > 0 else v.sizeHint().height()
        return need + CONTENT_SLACK - vp.height()

    def fit_height_to_card(self):
        """Set the window's height to the card's (``card_window_height``),
        shorter or taller, at the window's width.  Before the show it is an
        estimate; the first show makes it exact (``showEvent``)."""
        try:
            if self._cards and self._mode == FOLDED:
                self._fit_on_show = not self.isVisible() and not self.card_has_clip()
                self.resize(self.width(), self.card_window_height())
                self._auto_h = self.height()
        except Exception:
            _log("fit height: " + traceback.format_exc(limit=2))

    def _grow_for_card(self):
        """After a card switch: taller when the new card needs it (a clip,
        or more text), kept on its screen; never shorter.  Only a height the
        window set itself grows: once the reader sizes the window (or it
        opened at a remembered size), a card switch keeps that height."""
        try:
            if not self._cards or self._mode != FOLDED or not self.isVisible():
                return
            if self._auto_h is None or self.height() != self._auto_h:
                return
            want = self.card_window_height()
            if want <= self.height():
                return
            self.resize(self.width(), want)
            self._auto_h = self.height()
            scr = self.screen()
            if scr is not None:
                avail = scr.availableGeometry()
                fg = self.frameGeometry()
                if fg.bottom() > avail.bottom():
                    self.move(fg.left(), max(avail.top(),
                                             fg.top() - (fg.bottom() - avail.bottom())))
        except Exception:
            _log("grow: " + traceback.format_exc(limit=2))

    def _size_for_card(self, parent):
        """The opening height: a card with a clip ``DIALOG_SIZE_CLIP``, a
        card without one its content's height, capped to the screen (a
        full-only window keeps ``DIALOG_SIZE``)."""
        try:
            if not self._cards:
                return
            if self.card_has_clip():
                self.resize(DIALOG_SIZE_CLIP[0], self.card_window_height(
                    DIALOG_SIZE_CLIP[0], parent))
            else:
                self.resize(DIALOG_SIZE[0], self.card_window_height(
                    DIALOG_SIZE[0], parent))
                # the estimate made exact once the window is laid out
                self._fit_on_show = True
            self._auto_h = self.height()
        except Exception:
            _log("size: " + traceback.format_exc(limit=2))

    # ----------------------------------------------------------- building --
    def _build_band(self):
        band = QFrame(self)
        band.setObjectName("helpBand")
        band.setMinimumHeight(40)
        self.band = band
        hl = QHBoxLayout(band)
        hl.setContentsMargins(10, 4, 12, 4)
        hl.setSpacing(8)
        self.back_btn = QPushButton("Back", band)
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.setToolTip("Back (Alt+Left)")
        ii = _icon("mdi6.arrow-left")
        if ii is not None:
            self.back_btn.setIcon(ii)
            self.back_btn.setIconSize(QSize(14, 14))
        self.back_btn.clicked.connect(self.go_back)
        self.back_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.back_btn.hide()
        hl.addWidget(self.back_btn)
        self.band_icon = QLabel(band)
        self.band_icon.setStyleSheet("background: transparent;")
        hl.addWidget(self.band_icon)
        col = QVBoxLayout()
        col.setSpacing(0)
        line = QHBoxLayout()
        line.setSpacing(6)
        self.crumb_label = QLabel(band)
        line.addWidget(self.crumb_label)
        self.title_label = QLabel(band)
        self.title_label.setStyleSheet(
            "color: #e2e2e2; font-size: 13px; font-weight: 600;"
            " background: transparent;")
        line.addWidget(self.title_label)
        line.addStretch(1)
        col.addLayout(line)
        self.refused_label = QLabel(band)
        self.refused_label.setWordWrap(False)
        self.refused_label.setStyleSheet(T.PANEL_HELP_STYLE)
        self.refused_label.hide()
        col.addWidget(self.refused_label)
        hl.addLayout(col, 1)

    def _build_card_page(self):
        self.card_scroll = QScrollArea(self.stack)
        self.card_scroll.setObjectName("cardScroll")
        self.card_scroll.setWidgetResizable(True)
        self.card_scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.card_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.card_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.card_scroll.setStyleSheet(
            "QScrollArea#cardScroll { background-color: #1e1e1e; border: 0; }"
            + T.SCROLLBAR_STYLE + T.H_SCROLLBAR_STYLE)
        page = QWidget(self.card_scroll)
        page.setObjectName("cardPage")
        page.setStyleSheet("QWidget#cardPage { background-color: #1e1e1e; }")
        self.card_page = page
        lay = QVBoxLayout(page)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(12)
        # the chip strip: an optional caption over the chips, then the chips
        # in rows under each other, left-aligned with the card below (the
        # page's spacing is the gap to the card)
        self.chips = QWidget(page)
        self.chips.setObjectName("chipStrip")
        self.chips.setStyleSheet(
            "QWidget#chipStrip, QWidget#chipBox { background: transparent; }")
        ccol = QVBoxLayout(self.chips)
        ccol.setContentsMargins(0, 0, 0, 0)
        ccol.setSpacing(CHIP_CAPTION_GAP)
        self.chip_caption = T.panel_card_header(CHIP_CAPTION or "", self.chips)
        self.chip_caption.setObjectName("chipCaption")
        self.chip_caption.setVisible(bool(CHIP_CAPTION))
        ccol.addWidget(self.chip_caption)
        self.chip_box = QWidget(self.chips)
        self.chip_box.setObjectName("chipBox")
        self.chip_flow = FlowLayout(self.chip_box, spacing=T.HELP_CHIP_GAP_X,
                                    v_spacing=T.HELP_CHIP_GAP_Y)
        ccol.addWidget(self.chip_box)
        self.chip_group = _ChipSet()
        lay.addWidget(self.chips)
        self.card_holder = QVBoxLayout()
        self.card_holder.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.card_holder, 1)
        self.card_scroll.setWidget(page)
        self.card_scroll.verticalScrollBar().valueChanged.connect(
            self._on_card_scroll)
        self.stack.addWidget(self.card_scroll)
        # never shown: holds one measuring copy of each card (no clip), so
        # the window can choose one layout for all of them
        self._measure_host = QWidget(self)
        self._measure_host.setObjectName("measureHost")
        self._measure_host.hide()

    def _build_full_page(self):
        full = QWidget(self.stack)
        full.setObjectName("fullPage")
        full.setStyleSheet("QWidget#fullPage { background-color: #1e1e1e; }")
        hl = QHBoxLayout(full)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(0)
        self.jump_wrap = QWidget(full)
        jl = QVBoxLayout(self.jump_wrap)
        jl.setContentsMargins(10, 12, 4, 8)
        jl.setSpacing(6)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(4)
        head.addWidget(T.panel_card_header(JUMP_HEAD, self.jump_wrap))
        head.addStretch(1)
        self.fold_all_btn = QPushButton(EXPAND_ALL, self.jump_wrap)
        self.fold_all_btn.setObjectName("foldAll")
        self.fold_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.fold_all_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.fold_all_btn.clicked.connect(self._on_fold_all)
        head.addWidget(self.fold_all_btn)
        jl.addLayout(head)
        self.jump_list = QListWidget(self.jump_wrap)
        self.jump_list.setObjectName("helpJump")
        self.jump_list.setStyleSheet(
            "QListWidget#helpJump { background: transparent; border: 1px solid"
            " transparent; color: #aaaaaa; font-size: 12px; outline: 0; }"
            "QListWidget#helpJump::item { padding: 4px 6px; border-radius: 3px; }"
            "QListWidget#helpJump::item:hover { background: rgba(255,255,255,0.06); }"
            f"QListWidget#helpJump::item:selected {{ color: #eeeeee;"
            f" background: {T._rgba(self._accent, 0.20)}; }}"
            + T.focus_ring_rule("QListWidget#helpJump", self._accent)
            + T.SCROLLBAR_STYLE + T.H_SCROLLBAR_STYLE)
        self.jump_list.setWordWrap(False)
        self.jump_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.jump_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.jump_list.itemClicked.connect(self._on_jump_item)
        # a lit row (an open section) shows the accent bar as its icon
        self.jump_list.setIconSize(QSize(3, 14))
        jl.addWidget(self.jump_list, 1)
        self.jump_wrap.setFixedWidth(JUMP_LIST_WIDTH)
        hl.addWidget(self.jump_wrap)

        self.browser = _FoldBrowser(full)
        self.browser.set_owner(self)
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.browser.anchorClicked.connect(self._on_link)
        self.browser.document().setDefaultStyleSheet(
            T._help_dialog_css(self._accent))
        self.browser.document().setDocumentMargin(18)
        self.browser.setStyleSheet(
            browser_sheet(T.SCROLLBAR_STYLE + T.H_SCROLLBAR_STYLE))
        # after the style sheet's polish, or the polish puts the roles back
        self.browser.ensurePolished()
        pal = self.browser.palette()
        for role in (QPalette.ColorRole.Dark, QPalette.ColorRole.Mid,
                     QPalette.ColorRole.Midlight, QPalette.ColorRole.Light,
                     QPalette.ColorRole.Shadow, QPalette.ColorRole.WindowText):
            # a markdown --- is drawn in WindowText; the others for safety
            pal.setColor(role, QColor(58, 58, 58))
        self.browser.setPalette(pal)
        self.browser.verticalScrollBar().valueChanged.connect(self._on_scroll)
        hl.addWidget(self.browser, 1)
        self.full_page = full
        self.stack.addWidget(full)

    def _build_fold(self):
        wrap = QFrame(self)
        wrap.setObjectName("foldWrap")
        wrap.setStyleSheet(
            "QFrame#foldWrap { background-color: #232323;"
            " border-top: 1px solid rgba(255, 255, 255, 0.08); }")
        self.fold_wrap = wrap
        hl = QHBoxLayout(wrap)
        hl.setContentsMargins(12, 6, 12, 6)
        hl.setSpacing(8)
        fold = QPushButton(wrap)
        fold.setObjectName("foldBtn")
        fold.setCursor(Qt.CursorShape.PointingHandCursor)
        fold.setMinimumHeight(30)
        fold.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        fold.setStyleSheet(T.disclosure_btn_style("foldBtn")
                           + T.focus_ring_rule("QPushButton#foldBtn", self._accent)
                           + " QPushButton#foldBtn { outline: none; }")
        fl = QHBoxLayout(fold)
        fl.setContentsMargins(10, 0, 12, 0)
        fl.setSpacing(8)
        self.fold_icon = QLabel(fold)
        self.fold_text = QLabel(FOLD_OPEN, fold)
        self.fold_meta = QLabel("", fold)
        self.fold_text.setStyleSheet(
            "color: #cccccc; font-size: 11px; font-weight: bold;"
            " background: transparent; border: none;")
        self.fold_meta.setStyleSheet(
            "color: #8c8c8c; font-size: 11px; background: transparent; border: none;")
        self.fold_icon.setStyleSheet("background: transparent; border: none;")
        for w in (self.fold_icon, self.fold_text, self.fold_meta):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        fl.addWidget(self.fold_icon)
        fl.addWidget(self.fold_text)
        fl.addStretch(1)
        fl.addWidget(self.fold_meta)
        fold.clicked.connect(self._on_fold)
        self.fold_btn = fold
        hl.addWidget(fold, 1)
        sec = QToolButton(wrap)
        sec.setText(SECTIONS)
        sec.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        sec.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        sec.setStyleSheet(T.SECONDARY_TOOLBTN_STYLE
                          + T.focus_ring_rule("QToolButton", self._accent))
        ii = _icon("mdi6.format-list-bulleted", "#cccccc")
        if ii is not None:
            sec.setIcon(ii)
            sec.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        menu = QMenu(sec)
        menu.setStyleSheet(
            "QMenu { background: #2a2d33; color: #eeeeee;"
            " border: 1px solid rgba(255,255,255,0.18); }"
            f"QMenu::item:selected {{ background: {T._rgba(self._accent, 0.35)}; }}")
        menu.triggered.connect(self._on_section_action)
        sec.setMenu(menu)
        sec.hide()
        self.sections_btn = sec
        self.sections_menu = menu
        hl.addWidget(sec)

    def _build_footer(self):
        ft = QFrame(self)
        ft.setObjectName("helpFoot")
        ft.setStyleSheet("QFrame#helpFoot { background-color: #232323;"
                         " border-top: 1px solid rgba(255, 255, 255, 0.08); }")
        self.footer = ft
        fl = QHBoxLayout(ft)
        fl.setContentsMargins(14, 8, 14, 8)
        fl.setSpacing(6)
        self.related_head = T.panel_card_header(RELATED_HEAD, ft)
        fl.addWidget(self.related_head, 0, Qt.AlignmentFlag.AlignVCenter)
        self.related_box = QWidget(ft)
        self.related_box.setObjectName("relatedBox")
        self.related_box.setStyleSheet(
            "QWidget#relatedBox { background: transparent; }")
        self.related_flow = FlowLayout(self.related_box, spacing=5)
        self.related_group = QButtonGroup(self)
        self.related_group.setExclusive(False)
        self.related_group.idClicked.connect(self._on_related)
        fl.addWidget(self.related_box, 1)
        self.close_btn = QPushButton("Close", ft)
        self.close_btn.setMinimumWidth(80)
        self.close_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.close_btn.clicked.connect(self.close)
        fl.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignVCenter)

    # -------------------------------------------------------------- accent --
    def _apply_accent(self, accent: str):
        self._accent = accent
        self.band.setStyleSheet(
            f"QFrame#helpBand {{ background-color: {T._rgba(accent, 0.18)};"
            f" border-bottom: 1px solid {T._rgba(accent, 0.45)}; }}")
        self.crumb_label.setStyleSheet(T.HELP_CRUMB_STYLE(accent))
        ii = _icon("mdi6.help-circle-outline", accent)
        if ii is not None:
            self.band_icon.setPixmap(ii.pixmap(QSize(18, 18)))
        self.back_btn.setStyleSheet(T.SECONDARY_BTN_STYLE
                                    + T.focus_ring_rule("QPushButton", accent))
        self.close_btn.setStyleSheet(T.primary_btn_style(accent)
                                     + T.focus_ring_rule("QPushButton", accent)
                                     + " QPushButton { outline: none; }")
        self.browser.document().setDefaultStyleSheet(T._help_dialog_css(accent))
        pal = self.browser.palette()
        for role in (QPalette.ColorRole.Link, QPalette.ColorRole.LinkVisited):
            pal.setColor(role, QColor(accent))
        self.browser.setPalette(pal)
        self.fold_all_btn.setStyleSheet(
            "QPushButton#foldAll { background: transparent; border: 1px solid"
            " transparent; border-radius: 3px; color: #9a9a9a; font-size: 11px;"
            " padding: 0px 3px; }"
            f"QPushButton#foldAll:hover {{ color: {accent}; }}"
            + T.focus_ring_rule("QPushButton#foldAll", accent)
            + " QPushButton#foldAll { outline: none; }")
        self._icon_cache = {}
        if self._fill_state == FILL_DONE:
            self._light_jump()

    # ---------------------------------------------------------- loading --
    def _read(self, path: Path):
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return PLACEHOLDER.format(path=path)
        except Exception as exc:
            return (f"# Error loading guide\n\nCould not read `{path}`:\n\n"
                    f"```\n{exc}\n```")

    def _load(self, path: Path, *, text=None, parsed=None, title=None,
              crumb=None, accent=None, card=None, section=None, view=None):
        """Show the guide at *path* (no history push).  *view* restores a
        history entry: (card index, mode, scroll value)."""
        t0 = time.perf_counter()
        self._token += 1
        self._stop_card()
        self._path = Path(path)
        if text is None:
            text = self._read(self._path)
        if parsed is None:
            parsed = HQ.parse_quick_blocks(text)
        self._parsed = parsed
        self._cards = list(parsed.cards)
        self._full_text = HQ.strip_quick_blocks(text)
        self._fill_state = FILL_NONE
        self._pending = None
        if view is None:
            self._pending_open = None
        self._sections = []
        self._open = set()
        self._jump_opened = None
        self.browser.clear()
        self.browser.setSearchPaths([str(self._path.parent)])
        self.jump_list.clear()
        self.sections_menu.clear()
        self._jump = []
        # band
        if title is None:
            title = parsed.h1 or self._path.stem
        if crumb is None:
            # the step comes from the guide's name; a passed accent is kept
            crumb, step_accent = band_for_guide(self._path.name)
            accent = accent or step_accent
        self._apply_accent(accent or self._home["accent"])
        self.title_label.setText(title)
        self.crumb_label.setText((crumb + "  ›") if crumb else "")
        self.crumb_label.setVisible(bool(crumb))
        self._show_refusals(parsed)
        self._clear_measure()
        # chips
        self.chip_flow.clear()
        self.chip_group.clear()
        if len(self._cards) > 1:
            # the checked chip in the step's colour, by the guide's name
            chip_accent = band_for_guide(self._path.name)[1] or self._accent
            for i, c in enumerate(self._cards):
                b = _Chip(c.title, i, self.chip_box)
                b.picked.connect(self.set_card)
                b.setCursor(Qt.CursorShape.PointingHandCursor)
                b.setStyleSheet(T.help_chip_style(chip_accent)
                                + T.focus_ring_rule("QPushButton", self._accent,
                                                    color=CHIP_RING))
                b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
                self.chip_group.add(b)
                self.chip_flow.addWidget(b)
        self.chips.setVisible(len(self._cards) > 1)
        n_sec = len(HQ.heading_slugs(self._full_text, levels=(2,)))
        self.fold_meta.setText(f"{n_sec} section" + ("" if n_sec == 1 else "s"))
        # what to show
        if view is not None:
            idx, mode, scroll = view
            if self._cards and mode == FOLDED:
                self._set_card_index(idx)
                self._set_mode(FOLDED)
            else:
                if self._cards:
                    self._set_card_index(idx)
                else:
                    self._clear_related()
                self._set_mode(EXPANDED if self._cards else FULL_ONLY)
                self._pending = ("scroll", scroll)
                self._start_fill()
        elif self._cards:
            idx = 0
            if card is not None:
                # by title, or by slug (a slug outlives a retitle)
                hit = [i for i, c in enumerate(self._cards)
                       if card in (c.title, c.slug)]
                if hit:
                    idx = hit[0]
                else:
                    _log(f"no card titled {card!r} in {self._path.name}; "
                         f"opening card 1")
            self._set_card_index(idx)
            if section is not None:
                self._fold_from_card = False
                self._set_mode(EXPANDED)
                self._pending = ("slug", section)
                self._start_fill()
            else:
                self._set_mode(FOLDED)
        else:
            self._set_mode(FULL_ONLY)
            self._clear_related()
            self._pending = ("slug", section) if section else None
            self._start_fill()
        self.back_btn.setVisible(bool(self._history))
        self._tab_order()
        # a hop (a link, Back) to a card that needs more room
        self._grow_for_card()
        _perf(f"{self._path.name}: read+parse+card in "
              f"{(time.perf_counter() - t0) * 1000:.1f} ms")

    def _show_refusals(self, parsed):
        self._refused_lines = [r.line(self._path.name) for r in parsed.refusals]
        for ln in self._refused_lines:
            _log(ln[len("[HELP] "):])
        show = False
        if parsed.refusals:
            try:
                from ._guides import guides_dir
                show = guides_dir().parent.name == "docs"
            except Exception:
                show = False
        self._refused_full = ""
        if show:
            r = parsed.refusals[0]
            more = len(parsed.refusals) - 1
            self._refused_full = (
                REFUSED_LINE.format(index=r.index,
                                    reason=HQ.plain_text(r.reason))
                + (f" (and {more} more)" if more else ""))
            self.refused_label.setToolTip(self._refused_full)
            self._elide_refused()
        self.refused_label.setVisible(show)

    def _elide_refused(self):
        if not self._refused_full:
            return
        fm = self.refused_label.fontMetrics()
        width = max(80, self.band.width() - 90)
        self.refused_label.setText(fm.elidedText(
            self._refused_full, Qt.TextElideMode.ElideRight, width))

    # ------------------------------------------------------------- cards --
    def _stop_card(self):
        view = self._card_view
        self._card_view = None
        if view is None or _dead(view):
            return
        view.stop()
        view.hide()
        self.card_holder.removeWidget(view)
        view.setParent(None)
        view.deleteLater()

    def _set_card_index(self, idx: int):
        idx = max(0, min(idx, len(self._cards) - 1))
        self._stop_card()
        self._card_index = idx
        c = self._cards[idx]
        self._card_view = QuickCardView(c, self._path.parent, self._accent,
                                        self.card_page)
        self.card_holder.addWidget(self._card_view)
        self.chip_group.check(idx)
        self._set_related(c.related)
        self._fit()
        self._tab_order()

    def _tab_order(self):
        """Chips, the clip, Pause, Replay, the fold, Related, Close."""
        chain = list(self.chip_group.buttons())
        v = self._card_view
        if v is not None and v.clip is not None and v.clip.is_movie():
            chain += [v.clip.view, v.clip.pause_btn, v.clip.replay_btn]
        chain.append(self.fold_btn)
        chain += list(self.related_group.buttons())
        chain.append(self.close_btn)
        for a, b in zip(chain, chain[1:]):
            QWidget.setTabOrder(a, b)

    def set_card(self, idx: int):
        """Show card *idx* (0-based), folded."""
        try:
            if not self._cards:
                return
            self._set_card_index(idx)
            if self._mode != FOLDED:
                self._set_mode(FOLDED)
            self._grow_for_card()
            self._focus_card()
            self._scroll_card_top()
        except Exception:
            _log("set card: " + traceback.format_exc(limit=3))

    def _scroll_card_top(self):
        """The card page back at its top (the chips in view): now, and once
        more after the layout settles, since giving the clip the focus
        scrolls the page down to it."""
        self.card_scroll.verticalScrollBar().setValue(0)
        QTimer.singleShot(0, self._scroll_card_top_later)

    def _scroll_card_top_later(self):
        """The top, or -- a clip under the steps, below the fold -- just far
        enough that the clip's top edge shows, if the chips (with one card:
        the Do-this box) stay in view; the in-view rule then starts the clip
        when the reader scrolls to it."""
        try:
            if _dead(self) or _dead(self.card_scroll):
                return
            bar = self.card_scroll.verticalScrollBar()
            value = 0
            v = self._card_view
            if v is not None and not _dead(v) and v.clip is not None \
                    and not v.is_side_by_side():
                vp_h = self.card_scroll.viewport().height()
                clip_top = v.clip.frame.mapTo(self.card_page, QPoint(0, 0)).y()
                # the chips (or, with one card, the Do-this box) stay in view
                keep = (self.chips if self.chips.isVisible() else v.box)
                keep_top = keep.mapTo(self.card_page, QPoint(0, 0)).y()
                want = clip_top + CLIP_PEEK - vp_h
                if 0 < want <= keep_top:
                    value = want
            bar.setValue(value)
        except Exception:
            _log("card top: " + traceback.format_exc(limit=2))

    def current_card(self):
        if not self._cards:
            return None
        return self._cards[self._card_index]

    def card_view(self):
        return self._card_view

    def _focus_card(self):
        """The clip's picture when it sits beside the steps (Space works at
        once); the selected chip when the clip is under the steps, maybe
        below the fold (Space would play it unseen)."""
        v = self._card_view
        if v is not None and v.clip is not None and v.clip.is_movie() \
                and (v.is_side_by_side() or not self.chips.isVisible()):
            v.clip.view.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        b = self.chip_group.button(self._card_index)
        if b is not None and self.chips.isVisible():
            b.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        self.close_btn.setFocus(Qt.FocusReason.OtherFocusReason)

    # ----------------------------------------------------------- related --
    def _clear_related(self):
        self.related_flow.clear()
        for b in list(self.related_group.buttons()):
            self.related_group.removeButton(b)
        self._related = []
        self.related_head.hide()

    def _is_own_card(self, target: str) -> bool:
        """True when *target* opens a card of this guide (``#slug`` or
        ``this-guide.md#slug``): that card is already a chip above."""
        name, _, slug = target.partition("#")
        if not slug or (name and name != self._path.name):
            return False
        return self._parsed is not None and \
            self._parsed.card_by_slug(slug) is not None

    def _set_related(self, related):
        self._clear_related()
        # Related lists only what the chip row does not: sections and other
        # guides, never another card of this guide
        related = [(label, target) for label, target in related
                   if not self._is_own_card(target)]
        for i, (label, target) in enumerate(related):
            b = QPushButton(_button_text(HQ.plain_text(label)), self.related_box)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setStyleSheet(T.PANEL_CHIP_STYLE
                            + T.focus_ring_rule("QPushButton", self._accent,
                                                color=CHIP_RING))
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            if target.startswith("#"):
                b.setToolTip(f"Jump to the section {HQ.plain_text(label)}")
                icon = "mdi6.pound"
            else:
                b.setToolTip(f"Open the guide {HQ.plain_text(label)}")
                icon = "mdi6.book-open-page-variant-outline"
            if icon:
                ii = _icon(icon, "#bbbbbb")
                if ii is not None:
                    b.setIcon(ii)
                    b.setIconSize(QSize(12, 12))
            self.related_group.addButton(b, i)
            self.related_flow.addWidget(b)
            self._related.append(target)
        self.related_head.setVisible(bool(related))

    def _on_related(self, idx: int):
        try:
            if 0 <= idx < len(self._related):
                self.open_target(self._related[idx])
        except Exception:
            _log("related: " + traceback.format_exc(limit=3))

    # ------------------------------------------------------------- modes --
    def mode(self) -> str:
        return self._mode

    def fill_state(self) -> str:
        return self._fill_state

    def _set_mode(self, mode: str):
        self._mode = mode
        self._root.removeWidget(self.fold_wrap)
        if mode == FOLDED:
            self.stack.setCurrentIndex(0)
            self._root.insertWidget(2, self.fold_wrap)       # under the page
        else:
            self.stack.setCurrentIndex(1)
            self._root.insertWidget(1, self.fold_wrap)       # over the page
        self.fold_btn.setVisible(mode != FULL_ONLY)
        self._sync_fold()
        self._sync_narrow()

    def _sync_fold(self):
        expanded = self._mode != FOLDED
        if self._fill_state == FILL_FILLING:
            self.fold_text.setText(FOLD_LOADING)
        else:
            back = FOLD_BACK if self._fold_from_card else FOLD_SHOW
            self.fold_text.setText(back if expanded else FOLD_OPEN)
        self.fold_meta.setVisible(not expanded)
        ii = _icon("mdi6.chevron-up" if expanded else "mdi6.chevron-down", "#bbbbbb")
        if ii is not None:
            self.fold_icon.setPixmap(ii.pixmap(QSize(16, 16)))

    def _on_fold(self):
        try:
            if self._mode == FOLDED:
                self._fold_from_card = True
                self.expand()
            elif self._mode == EXPANDED:
                self.collapse()
        except Exception:
            _log("fold: " + traceback.format_exc(limit=3))

    def expand(self):
        """Open the full guide (filled the first time, at the card's slug)."""
        if self._mode == FULL_ONLY:
            return
        first = self._fill_state == FILL_NONE
        self._set_mode(EXPANDED)
        if first:
            c = self.current_card()
            if c is not None and c.slug and self._pending is None:
                self._pending = ("slug", c.slug)
            self._start_fill()

    def collapse(self):
        """Back to the card; a matching history entry is popped."""
        if not self._cards:
            return
        if self._history:
            top = self._history[-1]
            if top["path"] == self._path and top["mode"] == FOLDED:
                self._history.pop()
                self._card_index = top["card"]
                self._set_card_index(self._card_index)
        self._fold_from_card = True        # the next unfold is the fold's
        self._set_mode(FOLDED)
        self.back_btn.setVisible(bool(self._history))
        self._focus_card()

    # -------------------------------------------------------------- fill --
    def _start_fill(self):
        if self._fill_state != FILL_NONE:
            return
        self._fill_state = FILL_FILLING
        self._fill_token = self._token
        self._sync_fold()
        self.setCursor(Qt.CursorShape.WaitCursor)
        QTimer.singleShot(0, self._do_fill)

    def _do_fill(self):
        try:
            if _dead(self) or _dead(self.browser):
                return
            if getattr(self, "_fill_token", None) != self._token \
                    or self._fill_state != FILL_FILLING:
                # a stale fill: the wait cursor goes unless a newer fill
                # is queued (it turns the cursor off itself)
                if self._fill_state != FILL_FILLING:
                    self.unsetCursor()
                return
            t0 = time.perf_counter()
            self._fill_text()
            t1 = time.perf_counter()
            self._fill_state = FILL_DONE
            self._build_jump()
            self.unsetCursor()
            self._sync_narrow()
            self._sync_fold()
            self._apply_pending()
            _perf(f"{self._path.name}: full guide filled, setMarkdown "
                  f"{(t1 - t0) * 1000:.1f} ms, total "
                  f"{(time.perf_counter() - t0) * 1000:.1f} ms")
        except Exception:
            _log("fill: " + traceback.format_exc(limit=3))
            # never leave the window waiting: the fill is over, good or not
            try:
                if not _dead(self):
                    self._fill_state = FILL_DONE
                    self.unsetCursor()
                    self._sync_fold()
            except Exception:
                pass

    def _fill_text(self):
        """The full guide into the browser.  The markdown is read into a
        fresh document that no view lays out yet, then handed to the
        browser, which lays it out once at its width: measured on the Add
        guide, 280-330 ms from the click to filled instead of 470-570 ms
        when the shown browser's own document takes the text."""
        old = self.browser.document()
        doc = QTextDocument(self.browser)
        doc.setDefaultStyleSheet(old.defaultStyleSheet())
        doc.setDocumentMargin(old.documentMargin())
        doc.setMarkdown(self._full_text)
        ms = style_full_doc(doc, link=self._accent)
        t0 = time.perf_counter()
        # folded before a view lays it out: the browser lays out ~2 screens
        self._prepare_folds(doc)
        _perf(f"{self._path.name}: the type pass {ms:.1f} ms, the folds "
              f"{(time.perf_counter() - t0) * 1000:.1f} ms")
        mine = getattr(self, "_own_doc", None)
        # the browser deletes only the document it made itself; one this
        # dialog made earlier is deleted here, or every fill would keep one
        self.browser.setDocument(doc)
        # the scroll range is taken before the hidden blocks count: lay the
        # (folded, short) text out again so the range fits the shown text
        doc.markContentsDirty(0, doc.characterCount())
        if mine is not None and mine is old and not _dead(mine):
            mine.deleteLater()
        self._own_doc = doc

    def _build_jump(self):
        self._jump = heading_blocks(self.browser.document())
        self.jump_list.clear()
        self.sections_menu.clear()
        for lvl, text, slug, block in self._jump:
            if lvl != 2:
                continue
            it = QListWidgetItem(text)
            it.setToolTip(text)
            it.setData(Qt.ItemDataRole.UserRole, block.position())
            self.jump_list.addItem(it)
            act = self.sections_menu.addAction(_button_text(text))
            act.setData(block.position())
        self._fold_all_action = None
        if self._sections:
            self.sections_menu.addSeparator()
            act = self.sections_menu.addAction(EXPAND_ALL)
            act.setData(FOLD_ALL_DATA)
            self._fold_all_action = act
        self._light_jump()

    # -------------------------------------------------------------- folds --
    def _prepare_folds(self, doc):
        """Index *doc*'s ``##`` sections, make each heading a fold link, and
        fold every section but the first and the one the window opens at."""
        jump = heading_blocks(doc)
        self._sections = self._index_sections(doc, jump)
        self._head_right = _count_room(self._sections)
        want = set()
        if self._pending_open is not None:
            want = {i for i in self._pending_open
                    if 0 <= i < len(self._sections)}
        else:
            if self._sections:
                want.add(0)
            p = self._pending
            if p is not None and p[0] == "slug":
                for _l, _t, slug, block in jump:
                    if slug == p[1]:
                        i = self._section_of(block.blockNumber())
                        if i is not None:
                            want.add(i)
                        break
        self._pending_open = None
        self._open = set()
        self._jump_opened = None
        with _EditBlock(doc):
            for i in range(len(self._sections)):
                self._apply_section(doc, i, i in want)
            self._sync_heads(doc, range(len(self._sections)))
            doc.markContentsDirty(0, doc.characterCount())

    def _index_sections(self, doc, jump):
        from qtpy.QtGui import QTextCharFormat
        heads = [(t, s, b) for lvl, t, s, b in jump if lvl == 2]
        tables = _table_ranges(doc)
        out = []
        for k, (title, slug, block) in enumerate(heads):
            end = (heads[k + 1][2].blockNumber() if k + 1 < len(heads)
                   else doc.blockCount())
            sec = _Section(block.blockNumber(), end, slug, title)
            words, b = 0, block.next()
            while b.isValid() and b.blockNumber() < end:
                txt = b.text()
                words += len(txt.split())
                # the summary is the first sentence of prose: never a table
                # cell (a header word) or a line of code
                if (not sec.summary and txt.strip()
                        and b.blockFormat().headingLevel() == 0
                        and not _is_code_block(b.blockFormat())
                        and not any(a <= b.position() <= z
                                    for a, z, _t in tables)):
                    sec.summary = _first_sentence(txt)
                b = b.next()
            sec.words = words
            lo = block.position()
            hi = (doc.findBlockByNumber(end).position()
                  if end < doc.blockCount() else doc.characterCount())
            sec.tables = [(t, t.format()) for a, _z, t in tables
                          if lo <= a < hi]
            # the heading is a link that toggles its section (Tab + Enter too)
            for pos, ln, cf in _frag_spans(block):
                cf = QTextCharFormat(cf)
                cf.setAnchor(True)
                cf.setAnchorHref(FOLD_SCHEME + slug)
                _set_span(doc, pos, ln, cf)
            out.append(sec)
        return out

    def _apply_section(self, doc, i, opened: bool):
        """Show or hide section *i*'s blocks (a hidden rule stays hidden),
        zero its tables' frames while folded, set its heading's room, and
        colour its heading: the accent open, the plain heading colour folded
        (the folded list stays quiet)."""
        from qtpy.QtGui import QTextBlockFormat, QTextCharFormat, QTextCursor
        sec = self._sections[i]
        head = doc.findBlockByNumber(sec.head)
        if not head.isValid():
            return
        b = head.next()
        while b.isValid() and b.blockNumber() < sec.end:
            b.setVisible(bool(opened) and not
                         b.blockFormat().hasProperty(RULE_GONE))
            b = b.next()
        for t, fmt in sec.tables:
            if _dead(t):
                continue
            if opened:
                t.setFormat(fmt)
            else:
                z = type(fmt)(fmt)
                z.setBorder(0)
                z.setCellPadding(0)
                z.setCellSpacing(0)
                z.setMargin(0)
                z.setPadding(0)
                t.setFormat(z)
        hf = QTextCharFormat()
        hf.setForeground(QColor(self._accent if opened else HEADINGS[2][3]))
        hc = QTextCursor(head)
        hc.movePosition(QTextCursor.MoveOperation.EndOfBlock,
                        QTextCursor.MoveMode.KeepAnchor)
        hc.mergeCharFormat(hf)
        nb = QTextBlockFormat()
        nb.setLeftMargin(FOLD_HEAD_LEFT)
        nb.setRightMargin(getattr(self, "_head_right", COUNT_GAP))
        nb.setBottomMargin(HEADINGS[2][2])
        prop_h = QTextBlockFormat.LineHeightTypes.ProportionalHeight
        nb.setLineHeight(HEADING_LEADING if opened else FOLD_LEADING,
                         int(getattr(prop_h, "value", prop_h)))
        QTextCursor(head).mergeBlockFormat(nb)
        if opened:
            self._open.add(i)
        else:
            self._open.discard(i)

    def _sync_heads(self, doc, indexes):
        """The space above each heading in *indexes*.  A folded section's
        summary line is painted under its heading, in the space above the
        NEXT heading: Qt drops a block's bottom margin when the blocks after
        it are hidden, so the room goes on the next visible heading (and,
        after the last section, on the root frame)."""
        from qtpy.QtGui import QTextBlockFormat, QTextCursor
        room = _summary_room()
        n = len(self._sections)
        for i in sorted(set(indexes)):
            if not 0 <= i < n:
                continue
            opened = i in self._open
            if i == 0:
                top = HEADINGS[2][1] if opened else FOLD_TOP_FIRST
            elif (i - 1) in self._open:
                top = HEADINGS[2][1] if opened else FOLD_TOP_FIRST
            else:
                top = room + (FOLD_ABOVE if not opened else HEADINGS[2][1] - 8)
            nb = QTextBlockFormat()
            nb.setTopMargin(top)
            head = doc.findBlockByNumber(self._sections[i].head)
            if head.isValid():
                QTextCursor(head).mergeBlockFormat(nb)
        if n and (n - 1) in indexes:
            ff = doc.rootFrame().frameFormat()
            last_folded = (n - 1) not in self._open
            ff.setBottomMargin(doc.documentMargin()
                               + (room if last_folded else 0))
            doc.rootFrame().setFrameFormat(ff)

    def _set_open(self, i: int, opened: bool):
        doc = self.browser.document()
        sec = self._sections[i]
        with _EditBlock(doc):
            self._apply_section(doc, i, opened)
            self._sync_heads(doc, (i, i + 1))
            head = doc.findBlockByNumber(sec.head)
            # through the next heading, whose space above follows this one
            nxt = doc.findBlockByNumber(sec.end)
            end = (nxt.position() + nxt.length() if nxt.isValid()
                   else doc.characterCount())
            doc.markContentsDirty(head.position(),
                                  max(1, min(end, doc.characterCount())
                                      - head.position()))

    def _after_folds(self):
        """After a fold change: the layout to the end (the scroll range),
        the jump list's lit rows, the button, a repaint."""
        doc = self.browser.document()
        doc.documentLayout().blockBoundingRect(doc.lastBlock())
        self._light_jump()
        self.browser.viewport().update()

    def _section_of(self, block_no: int):
        """The index of the ``##`` section holding block *block_no*, or None
        (the text before the first ``##``)."""
        hit = None
        for i, sec in enumerate(self._sections):
            if sec.head <= block_no < sec.end:
                hit = i
        return hit

    def _section_by_slug(self, slug: str):
        for i, sec in enumerate(self._sections):
            if sec.slug == slug:
                return i
        return None

    def open_sections(self) -> list:
        """The open sections' indexes, in order."""
        return sorted(self._open)

    def section_slugs(self) -> list:
        return [sec.slug for sec in self._sections]

    def toggle_section(self, i: int):
        """Open or fold section *i*; its heading keeps its place on screen."""
        if not (0 <= i < len(self._sections)) or self._fill_state != FILL_DONE:
            return
        doc = self.browser.document()
        lay = doc.documentLayout()
        bar = self.browser.verticalScrollBar()
        head = doc.findBlockByNumber(self._sections[i].head)
        y0 = lay.blockBoundingRect(head).top() - bar.value()
        self._set_open(i, i not in self._open)
        if self._jump_opened == i:
            self._jump_opened = None
        self._after_folds()
        bar.setValue(int(lay.blockBoundingRect(head).top() - y0))

    def open_section(self, i: int, accordion: bool = False):
        """Open section *i*.  With *accordion*, the section the jump list
        opened before folds again."""
        if not (0 <= i < len(self._sections)) or self._fill_state != FILL_DONE:
            return
        prev = self._jump_opened
        if accordion and prev is not None and prev != i and prev in self._open:
            self._set_open(prev, False)
        was = i in self._open
        if not was:
            self._set_open(i, True)
        if accordion:
            self._jump_opened = None if was else i
        self._after_folds()

    def set_open_sections(self, indexes):
        want = set(indexes)
        with _EditBlock(self.browser.document()):
            for i in range(len(self._sections)):
                if (i in want) != (i in self._open):
                    self._set_open(i, i in want)
        self._after_folds()

    def expand_all(self):
        self._fold_all(True)

    def collapse_all(self):
        self._fold_all(False)

    def _fold_all(self, opened: bool):
        if self._fill_state != FILL_DONE or not self._sections:
            return
        doc = self.browser.document()
        lay = doc.documentLayout()
        bar = self.browser.verticalScrollBar()
        # the heading at the top of the view keeps its place
        anchor = None
        for sec in self._sections:
            b = doc.findBlockByNumber(sec.head)
            if lay.blockBoundingRect(b).top() <= bar.value() + 8:
                anchor = b
        y0 = (lay.blockBoundingRect(anchor).top() - bar.value()
              if anchor is not None else 0)
        with _EditBlock(doc):
            for i in range(len(self._sections)):
                self._apply_section(doc, i, opened)
            self._sync_heads(doc, range(len(self._sections)))
            doc.markContentsDirty(0, doc.characterCount())
        self._jump_opened = None
        self._after_folds()
        bar.setValue(int(lay.blockBoundingRect(anchor).top() - y0)
                     if anchor is not None else 0)

    def _on_fold_all(self, *_args):
        try:
            if self._sections and len(self._open) == len(self._sections):
                self.collapse_all()
            else:
                self.expand_all()
        except Exception:
            _log("fold all: " + traceback.format_exc(limit=3))

    def _scroll_to(self, block):
        doc = self.browser.document()
        doc.documentLayout().blockBoundingRect(doc.lastBlock())
        scroll_to_block(self.browser, block)

    def _bar_icon(self, lit: bool):
        from qtpy.QtGui import QIcon
        key = ("bar", lit)
        ic = self._icon_cache.get(key)
        if ic is None:
            pm = QPixmap(3, 14)
            pm.fill(QColor(self._accent) if lit else QColor(0, 0, 0, 0))
            ic = QIcon(pm)
            self._icon_cache[key] = ic
        return ic

    def _light_jump(self):
        """A lit jump-list row is an open section: the accent bar and a
        brighter name; the button reads Collapse all when all are open."""
        for k in range(self.jump_list.count()):
            it = self.jump_list.item(k)
            lit = k in self._open
            it.setData(LIT_ROLE, lit)
            it.setIcon(self._bar_icon(lit))
            it.setForeground(QBrush(QColor("#e6e6e6" if lit else "#9a9a9a")))
        every = bool(self._sections) and len(self._open) == len(self._sections)
        self.fold_all_btn.setText(COLLAPSE_ALL if every else EXPAND_ALL)
        self.fold_all_btn.setEnabled(bool(self._sections))
        act = getattr(self, "_fold_all_action", None)
        if act is not None and not _dead(act):
            act.setText(COLLAPSE_ALL if every else EXPAND_ALL)

    def lit_rows(self) -> list:
        return [k for k in range(self.jump_list.count())
                if self.jump_list.item(k).data(LIT_ROLE)]

    # the rows painted over the text --------------------------------------
    def _fold_rows(self, browser):
        """[(index, opened, text rect, row rect)] of the headings on screen,
        in viewport coordinates."""
        out = []
        if self._fill_state != FILL_DONE or not self._sections:
            return out
        doc = browser.document()
        lay = doc.documentLayout()
        dy = browser.verticalScrollBar().value()
        dx = browser.horizontalScrollBar().value()
        vw = browser.viewport().width()
        vh = browser.viewport().height()
        margin = doc.documentMargin()
        room = _summary_room()
        for i, sec in enumerate(self._sections):
            b = doc.findBlockByNumber(sec.head)
            if not b.isValid() or not b.isVisible():
                continue
            r = lay.blockBoundingRect(b)
            if r.bottom() - dy < -80:
                continue
            if r.top() - dy > vh + 80:
                break
            bl = b.layout()
            if bl is None or bl.lineCount() == 0:
                continue
            p = bl.position()
            first, last = bl.lineAt(0), bl.lineAt(bl.lineCount() - 1)
            top = p.y() + first.y()
            bottom = p.y() + last.y() + last.height()
            x = p.x() + first.x()
            opened = i in self._open
            row_bottom = bottom + (room - 2 if not opened else 0)
            text = QRect(int(x - dx), int(top - dy),
                         int(max(1, vw - margin - (x - dx))), int(bottom - top))
            row = QRect(int(margin - 6 - dx), int(top - 3 - dy),
                        int(vw - 2 * (margin - 6)),
                        int(row_bottom - top + 6))
            out.append((i, opened, text, row))
        return out

    def _row_at(self, pos) -> int:
        try:
            for i, _o, _t, row in self._fold_rows(self.browser):
                if row.contains(pos):
                    return i
        except Exception:
            _log("fold hit: " + traceback.format_exc(limit=2))
        return -1

    def _chevron(self, opened: bool, colour: str):
        key = (opened, colour)
        pm = self._icon_cache.get(key)
        if pm is None:
            ic = _icon("mdi6.chevron-down" if opened else "mdi6.chevron-right",
                       colour)
            pm = (ic.pixmap(QSize(CHEVRON_PX, CHEVRON_PX)) if ic is not None
                  else QPixmap())
            self._icon_cache[key] = pm
        return pm

    def _text_right(self, browser) -> int:
        """The right edge of the text column in viewport coordinates (the
        document's width less its margin, moved by the horizontal scroll)."""
        doc = browser.document()
        tw = doc.textWidth()
        if tw <= 0:
            tw = browser.viewport().width()
        return int(tw - doc.documentMargin()
                   - browser.horizontalScrollBar().value())

    def _paint_fold(self, browser):
        rows = self._fold_rows(browser)
        if not rows:
            return
        from qtpy.QtGui import QFont, QFontMetrics
        vp = browser.viewport()
        painter = QPainter(vp)
        try:
            hover = browser.hover_row()
            sfont = _summary_font()
            sfm = QFontMetrics(sfont)
            cfont = _count_font()
            cfm = QFontMetrics(cfont)
            margin = int(browser.document().documentMargin())
            # the text's right edge on screen: it scrolls with the text
            right = self._text_right(browser)
            for i, opened, text, row in rows:
                sec = self._sections[i]
                if i == hover:
                    c = QColor(self._accent)
                    c.setAlphaF(HOVER_ALPHA)
                    painter.fillRect(row, c)
                colour = self._accent if i == hover else CHEVRON_COLOUR
                pm = self._chevron(opened, colour)
                if not pm.isNull():
                    lh = min(text.height(), 40)
                    painter.drawPixmap(text.left() - FOLD_HEAD_LEFT + 2,
                                       text.top() + (lh - CHEVRON_PX) // 2, pm)
                if sec.words:
                    painter.setFont(cfont)
                    painter.setPen(QColor(COUNT_COLOUR))
                    label = WORD_COUNT.format(n=sec.words)
                    w = cfm.horizontalAdvance(label)
                    painter.drawText(right - w,
                                     text.top() + cfm.ascent() + 6, label)
                if not opened:
                    if sec.summary:
                        painter.setFont(sfont)
                        painter.setPen(QColor(SUMMARY_COLOUR))
                        avail = max(10, right - text.left())
                        line = sfm.elidedText(sec.summary,
                                              Qt.TextElideMode.ElideRight,
                                              avail)
                        painter.drawText(text.left(),
                                         text.bottom() + SUMMARY_GAP
                                         + sfm.ascent(), line)
                    y = row.bottom() + 1
                    painter.setPen(QPen(QColor(HAIRLINE_COLOUR), 1))
                    dx = browser.horizontalScrollBar().value()
                    painter.drawLine(margin - dx, y, right, y)
        finally:
            painter.end()

    def _apply_pending(self):
        p, self._pending = self._pending, None
        if p is None:
            return
        kind, value = p
        if kind == "scroll":
            self.browser.verticalScrollBar().setValue(int(value))
        elif kind == "slug":
            if not self._jump_slug(value):
                _log(f"no heading #{value} in {self._path.name}; "
                     f"opening at the top")
                self.browser.verticalScrollBar().setValue(0)

    def _jump_slug(self, slug: str) -> bool:
        for _lvl, _t, s, block in self._jump:
            if s == slug:
                i = self._section_of(block.blockNumber())
                if i is not None and i not in self._open:
                    self._set_open(i, True)
                    self._after_folds()
                self._scroll_to(block)
                return True
        return False

    def jump_to(self, slug: str):
        """Expand and scroll to the heading *slug* (now, or when filled)."""
        if self._mode == FOLDED:
            self._set_mode(EXPANDED)
        if self._fill_state == FILL_DONE:
            if not self._jump_slug(slug):
                _log(f"no heading #{slug} in {self._path.name}; opening at the top")
                self.browser.verticalScrollBar().setValue(0)
        else:
            self._pending = ("slug", slug)
            self._start_fill()

    def _block_at(self, pos):
        return self.browser.document().findBlock(int(pos))

    def _on_jump_item(self, item):
        try:
            pos = item.data(Qt.ItemDataRole.UserRole)
            if pos is not None:
                self._jump_to_position(pos)
        except Exception:
            _log("jump: " + traceback.format_exc(limit=3))

    def _on_section_action(self, action):
        try:
            pos = action.data()
            if pos == FOLD_ALL_DATA:
                self._on_fold_all()
            elif pos is not None:
                self._jump_to_position(pos)
        except Exception:
            _log("sections: " + traceback.format_exc(limit=3))

    def _jump_to_position(self, pos):
        """The jump list (or the Sections menu) opens a section and scrolls
        to it; the section it opened before folds again (an accordion)."""
        block = self._block_at(pos)
        i = self._section_of(block.blockNumber())
        if i is not None:
            self.open_section(i, accordion=True)
        self._scroll_to(block)

    def _on_scroll(self, value: int):
        try:
            if self._fill_state != FILL_DONE or self.jump_list.count() == 0:
                return
            lay = self.browser.document().documentLayout()
            row = 0
            k = 0
            for lvl, _t, _s, block in self._jump:
                if lvl != 2:
                    continue
                if lay.blockBoundingRect(block).top() <= value + 8:
                    row = k
                k += 1
            self.jump_list.blockSignals(True)
            self.jump_list.setCurrentRow(row)
            self.jump_list.blockSignals(False)
        except Exception:
            _log("scroll: " + traceback.format_exc(limit=2))

    # ------------------------------------------------------------- links --
    def _view_entry(self):
        return dict(path=self._path, card=self._card_index, mode=self._mode,
                    scroll=self.browser.verticalScrollBar().value(),
                    open=(sorted(self._open) if self._fill_state == FILL_DONE
                          else None),
                    title=self.title_label.text(),
                    crumb=self.crumb_label.text().replace("  ›", "") or None,
                    accent=self._accent)

    def _push(self):
        self._history.append(self._view_entry())
        del self._history[:-HISTORY_MAX]
        self.back_btn.setVisible(True)

    def _on_link(self, url):
        try:
            self.open_target(url.toString())
        except Exception:
            _log("link: " + traceback.format_exc(limit=3))

    def open_target(self, target: str):
        """Follow a link: ``#slug`` (a card with that slug, else a jump),
        ``guide.md`` / ``guide.md#slug`` (a hop in this window), ``http(s)``
        (the browser)."""
        if target.startswith(FOLD_SCHEME):
            i = self._section_by_slug(target[len(FOLD_SCHEME):])
            if i is not None:
                self.toggle_section(i)
            return
        if target.startswith(("http://", "https://")):
            QDesktopServices.openUrl(QUrl(target))
            return
        if target.startswith("#"):
            slug = target[1:]
            self._push()
            hit = [i for i, c in enumerate(self._cards) if c.slug == slug]
            if hit:
                self.set_card(hit[0])
            else:
                if self._mode == FOLDED:
                    self._fold_from_card = False
                self.jump_to(slug)
                self._sync_fold()
            return
        name, _, slug = target.partition("#")
        if name.endswith(".md") and "/" not in name and "\\" not in name:
            self._push()
            self._load(self._path.parent / name, section=slug or None)
            return
        _log(f"link ignored: {target}")

    def go_back(self):
        try:
            if not self._history:
                return
            e = self._history.pop()
            if e["path"] != self._path:
                self._pending_open = e.get("open")
                self._load(e["path"], title=e["title"], crumb=e["crumb"],
                           accent=e["accent"],
                           view=(e["card"], e["mode"], e["scroll"]))
            elif e["mode"] == FOLDED and self._cards:
                self._set_card_index(e["card"])
                self._set_mode(FOLDED)
            else:
                if self._cards:
                    self._set_card_index(e["card"])
                self._set_mode(e["mode"])
                if self._fill_state == FILL_DONE:
                    if e.get("open") is not None:
                        self.set_open_sections(e["open"])
                    self.browser.verticalScrollBar().setValue(e["scroll"])
                else:
                    self._pending = ("scroll", e["scroll"])
                    self._start_fill()
            self.back_btn.setVisible(bool(self._history))
            if self._mode == FOLDED:
                self._focus_card()
        except Exception:
            _log("back: " + traceback.format_exc(limit=3))

    def is_away_from_home(self) -> bool:
        return self._path != self._home["path"]

    def go_home(self, card=None, section=None):
        """Its own guide again: history cleared, the card rebuilt (its clip
        plays once more)."""
        self._history = []
        h = self._home
        self._load(h["path"], title=h["title"], crumb=h["crumb"],
                   accent=h["accent"], card=card, section=section)

    # ---------------------------------------------------------- geometry --
    def _on_card_scroll(self, *_args):
        self._check_clip()

    def _check_clip(self):
        """Let the card's clip start its one run if it is now in view."""
        try:
            if _dead(self):
                return
            v = self._card_view
            if v is not None and not _dead(v) and v.clip is not None                     and self._mode == FOLDED:
                v.clip.check_in_view()
        except Exception:
            _log("clip check: " + traceback.format_exc(limit=2))

    def _clear_measure(self):
        for mv in self._measure_views:
            if not _dead(mv):
                mv.setParent(None)
                mv.deleteLater()
        self._measure_views = []
        self._layout_key = None

    def _decide_layout(self, column: int, room: int, key_column=None) -> bool:
        """One layout for the window: the clip beside the steps only when
        EVERY card of the guide fits beside its clip at this size (the
        widest card decides), so a card switch never moves the clip from
        beside to under.  Decided again only when the size changes."""
        # the key is the width with the scroll bar added back: a decision
        # that shows or hides the bar must not change its own key
        key = (column if key_column is None else key_column, room)
        if key == self._layout_key:
            return self._layout_wide
        t0 = time.perf_counter()
        if len(self._cards) <= 1:
            wide = True
        else:
            if not self._measure_views:
                for c in self._cards:
                    mv = QuickCardView(c, self._path.parent, self._accent,
                                       self._measure_host, measure_only=True)
                    mv.hide()
                    mv.ensurePolished()
                    self._measure_views.append(mv)
            wide = all(mv.plan(column, room)[0] for mv in self._measure_views)
        self._layout_key = key
        self._layout_wide = wide
        _perf(f"layout for {len(self._cards)} cards at {column} x {room}: "
              f"{'beside' if wide else 'under'} in "
              f"{(time.perf_counter() - t0) * 1000:.1f} ms")
        return wide

    def layout_side_by_side(self) -> bool:
        """The window's one layout: True = every clip beside its steps."""
        return bool(self._layout_wide)

    def _sync_narrow(self):
        narrow = self.width() < NARROW_WINDOW
        self._narrow = narrow
        full = self._mode != FOLDED
        self.jump_wrap.setVisible(full and not narrow)
        sections = full and narrow and self._fill_state != FILL_NONE
        self.sections_btn.setVisible(sections)
        # a full-only window has no fold: its row shows only when narrow,
        # to hold the Sections button (the jump list is hidden then)
        self.fold_wrap.setVisible(self._mode != FULL_ONLY or sections)

    def _fit(self):
        v = self._card_view
        if v is None or _dead(v):
            return
        lay = self.card_page.layout()
        m = lay.contentsMargins()
        width = self.card_scroll.viewport().width()
        if width < 50:
            width = self.width()
        column = width - m.left() - m.right()
        height = self.card_scroll.viewport().height()
        room = height - m.top() - m.bottom()
        if self.chips.isVisibleTo(self):
            room -= self._strip_height(column) + lay.spacing()
        room = room if height >= 50 else 0
        # before the first show the page has no size yet: no decision then
        sb = self.card_scroll.verticalScrollBar()
        key_column = column + (sb.width() if sb.isVisible() else 0)
        wide = (self._decide_layout(column, room, key_column) if self.isVisible()
                else self._layout_wide)
        v.fit(column, room, wide)
        # the fit may have moved the clip into (or out of) view
        QTimer.singleShot(0, self._check_clip)

    def _strip_height(self, column: int) -> int:
        """The chip strip's height in a content column *column* px wide
        (the caption, its gap, the chip rows)."""
        h = self.chip_flow.heightForWidth(max(1, column))
        if h <= 0:
            h = self.chip_box.sizeHint().height()
        if not self.chip_caption.isHidden():
            h += (self.chip_caption.sizeHint().height()
                  + self.chips.layout().spacing())
        return h

    def resizeEvent(self, ev):
        try:
            super().resizeEvent(ev)
            self._sync_narrow()
            self._fit()
            self._elide_refused()
        except Exception:
            _log("resize: " + traceback.format_exc(limit=2))

    def showEvent(self, ev):
        try:
            super().showEvent(ev)
            self._sync_narrow()
            self._fit()
            if self._fit_on_show:
                self._fit_on_show = False
                self.fit_height_to_card()
        except Exception:
            _log("show: " + traceback.format_exc(limit=2))

    def keyPressEvent(self, ev):
        try:
            super().keyPressEvent(ev)
        except Exception:
            _log("key: " + traceback.format_exc(limit=2))

    # ----------------------------------------------------------- closing --
    def reject(self):
        try:
            if self._closing:
                super().reject()
            else:
                self.close()
        except Exception:
            _log("reject: " + traceback.format_exc(limit=2))

    def closeEvent(self, ev):
        try:
            remember_window_geometry(self)
            self._closing = True
            self._token += 1                       # any queued fill is stale
            v = self._card_view
            if v is not None and not _dead(v):
                v.stop()
            super().closeEvent(ev)
            if not ev.isAccepted():
                self._closing = False
        except Exception:
            _log("close: " + traceback.format_exc(limit=2))

    def hideEvent(self, ev):
        try:
            super().hideEvent(ev)
        except Exception:
            _log("hide: " + traceback.format_exc(limit=2))


# ------------------------------------------------------------- the opener --
def open_card_dialog(parent, title, md_path, accent, crumb, *, registry,
                     key, card=None, section=None, text=None, parsed=None):
    """Build, register and show a card dialog (``themed_help_dialog``'s
    CARD path)."""
    others = [d for d in registry.values() if not _dead(d)]
    dlg = None
    try:
        dlg = HelpCardDialog(parent, title, md_path, accent, crumb,
                             registry=registry, key=key, card=card,
                             section=section, text=text, parsed=parsed)
        registry[key] = dlg
        fin = _RegistryFinished(key, registry, dlg)
        dlg.finished.connect(fin)
        dlg.destroyed.connect(_RegistryDrop(key, registry, fin))
        try:
            dlg.placement = place_window(dlg, parent)
        except Exception:
            _log("place: " + traceback.format_exc(limit=2))
        dlg.show()
        if dlg.placement in _DOCK_PLACEMENTS:
            fix_beside(dlg)
    except Exception:
        # never leave a half-built window: drop it, the caller opens the
        # plain window instead
        if registry.get(key) is dlg:
            registry.pop(key, None)
        if dlg is not None and not _dead(dlg):
            try:
                dlg.hide()
                dlg.deleteLater()
            except Exception:
                pass
        raise
    try:
        visible = [d for d in others if d.isVisible()]
        if visible:
            p = visible[-1].pos()
            dlg.move(p.x() + SECOND_WINDOW_OFFSET, p.y() + SECOND_WINDOW_OFFSET)
    except Exception:
        pass
    dlg.raise_()
    dlg.activateWindow()
    dlg._focus_card()
    dlg._scroll_card_top()
    return dlg


class _RegistryFinished:
    """Drops the registry key when its window finishes (closes)."""

    _alive: dict = {}

    def __init__(self, key, registry, dlg):
        self.key = key
        self.registry = registry
        self.dlg_id = id(dlg)
        _RegistryFinished._alive[id(self)] = self

    def __call__(self, *_args):
        try:
            d = self.registry.get(self.key)
            if d is not None and id(d) == self.dlg_id:
                self.registry.pop(self.key, None)
        except Exception:
            pass
        _RegistryFinished._alive.pop(id(self), None)
