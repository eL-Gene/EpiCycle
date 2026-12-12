"""The parts every launched window of the settings-dialog family shares.

Lifted from Step 3's windows (New run, Model details, Manage runs) for
Step 2's run windows; Step 3 keeps its private copies until a later pass
points them here.  The look is in ``theme.py`` (``dialog_window_sheet``,
``dialog_table_style``, the ``DIALOG_*`` tokens); this module holds the
pieces with behaviour:

* ``dialog_icon``: a qtawesome icon in the dialog's icon grey, dimmed on a
  disabled control (``None`` with no application, never an exception);
* ``NoRoomPage``: a stack page that claims no room while out of view;
* ``MiddleElidedLabel``: one line cut in the middle (a path keeps its start
  and its file name), the whole text in its tooltip;
* ``CappedElidedLabel``: one line cut at the right, asking for at most
  *cap* px of minimum width;
* ``PathValue``: a path in the dialogs' ice-blue monospace with a
  "Copy path" button (the button's words are the caller's);
* ``local_time``: a recorded time in the computer's local time,
  ``YYYY-MM-DD HH:MM``;
* ``make_scroll_body`` / ``fit_scroll_dialog`` / ``keep_on_screen``: the
  fixed-title, fixed-buttons, scrolling-form window that opens showing the
  whole form when the screen has the room and never runs off a short
  (643 px) screen.
"""
from __future__ import annotations

from datetime import datetime
from typing import Callable, Optional, Tuple

from qtpy.QtCore import QCoreApplication, QEvent, QRect, QSize, Qt
from qtpy.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
    QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from napari_epicycle.ui_shell.theme import (
    DIALOG_ICON_COLOR,
    DIALOG_ICON_DISABLED_COLOR,
    DIALOG_PATH_SMALL_STYLE,
    DIALOG_SCROLL_OBJECT,
    DIALOG_SPACING,
    SECONDARY_BTN_STYLE,
    _qta_icon_or_none,
    mark_dialog_wrap,
)

#: the room a window's frame takes outside the dialog on Windows (a 31 px
#: title bar, an 8 px bottom border): the dialog's own height plus this
#: must fit the screen's free height
FRAME_ROOM = 40
#: a dialog icon's size beside a word (a status line, a choice)
ICON_SIZE = 12


def dialog_icon(icon_name: str, color: str = DIALOG_ICON_COLOR):
    """A dialog icon (dimmed when its control is disabled), or None."""
    return _qta_icon_or_none(icon_name, color,
                             color_disabled=DIALOG_ICON_DISABLED_COLOR)


def local_time(stamp) -> Optional[str]:
    """An ISO time (a string or a ``datetime``) in the computer's local
    time, ``YYYY-MM-DD HH:MM`` -- no seconds, no zone -- or None when it is
    not a time.  A time with a zone (the records write UTC) is converted; a
    time with none is taken as local already."""
    if isinstance(stamp, datetime):
        t = stamp
    elif not isinstance(stamp, str) or not stamp.strip():
        return None
    else:
        try:
            t = datetime.fromisoformat(stamp.strip())
        except (TypeError, ValueError):
            return None
    try:
        t = t.astimezone()
    except (OSError, ValueError, OverflowError):
        pass
    return t.strftime("%Y-%m-%d %H:%M")


def local_day(stamp) -> Optional[str]:
    """``local_time`` cut to the day, ``YYYY-MM-DD`` (a list's date column,
    a card's "last used"), or None."""
    t = local_time(stamp)
    return t[:10] if t else None


class NoRoomPage(QWidget):
    """A stack page that claims no room while it is out of view: a
    ``QStackedWidget`` asks EVERY page for its size, its smallest size and
    the height its wrapped lines need, and takes the largest answers, so a
    short page would sit on the empty band of the tallest one."""

    def _out_of_view(self) -> bool:
        stack = self.parentWidget()
        return (isinstance(stack, QStackedWidget)
                and stack.currentWidget() is not self)

    def sizeHint(self):                       # noqa: N802 -- Qt
        return QSize(0, 0) if self._out_of_view() else super().sizeHint()

    def minimumSizeHint(self):                # noqa: N802 -- Qt
        return (QSize(0, 0) if self._out_of_view()
                else super().minimumSizeHint())

    def heightForWidth(self, width):          # noqa: N802 -- Qt
        return 0 if self._out_of_view() else super().heightForWidth(width)


def refresh_stack_geometry(stack: QStackedWidget, *ancestors) -> None:
    """After a page change: drop every cached height on the way up (the
    stack's, its pages', and each of *ancestors*' layouts)."""
    for i in range(stack.count()):
        stack.widget(i).updateGeometry()
    if stack.layout() is not None:
        stack.layout().invalidate()
    stack.updateGeometry()
    for w in ancestors:
        if w is not None and w.layout() is not None:
            w.layout().invalidate()
            w.updateGeometry()


class MiddleElidedLabel(QLabel):
    """A one-line label that shows its whole text when it fits and elides
    it in the middle when it does not; the whole text is its tooltip."""

    def __init__(self, text: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._full = str(text)
        self.setToolTip(self._full)
        self.setSizePolicy(QSizePolicy.Policy.Ignored,
                           QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(40)
        self.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self._elide()

    def full_text(self) -> str:
        return self._full

    def set_full_text(self, text: str) -> None:
        self._full = str(text)
        self.setToolTip(self._full)
        self._elide()

    def _elide(self) -> None:
        width = max(10, self.contentsRect().width())
        self.setText(self.fontMetrics().elidedText(
            self._full, Qt.TextElideMode.ElideMiddle, width))

    def resizeEvent(self, event):             # noqa: N802 -- Qt
        super().resizeEvent(event)
        self._elide()

    def changeEvent(self, event):             # noqa: N802 -- Qt
        # a stylesheet set after construction changes the font with no
        # resize: elide again in the font that is drawn
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange,
                            QEvent.Type.StyleChange):
            self._elide()


class CappedElidedLabel(QLabel):
    """One line cut with "..." at the right to the room it is given.  It
    asks for its full width (``sizeHint``) but needs no more than *cap* px
    (``minimumSizeHint``), so a very long name never makes a window wider
    than the screen; the full text is its tooltip."""

    def __init__(self, text: str, cap: int,
                 parent: Optional[QWidget] = None):
        super().__init__(str(text), parent)
        self._full = str(text)
        self._cap = int(cap)
        self.setToolTip(self._full)

    def full_text(self) -> str:
        return self._full

    def _full_width(self) -> int:
        return self.fontMetrics().horizontalAdvance(self._full) + 2

    def sizeHint(self) -> QSize:              # noqa: N802 -- Qt
        hint = super().sizeHint()
        return QSize(self._full_width(), hint.height())

    def minimumSizeHint(self) -> QSize:       # noqa: N802 -- Qt
        hint = super().minimumSizeHint()
        return QSize(min(self._full_width(), self._cap), hint.height())

    def resizeEvent(self, event):             # noqa: N802 -- Qt
        super().resizeEvent(event)
        shown = self.fontMetrics().elidedText(
            self._full, Qt.TextElideMode.ElideRight,
            max(0, self.contentsRect().width()))
        if shown != self.text():
            super().setText(shown)


class PathValue(QWidget):
    """A path row's value: the path elided in the middle (the full path in
    its tooltip) and a Copy path button that puts the full path on the
    clipboard.  *button* / *tip* are the caller's words; *on_copied*
    (optional, a bound method) is told the path that was copied."""

    def __init__(self, shown: str, full: str, *, button: str, tip: str = "",
                 on_copied: Optional[Callable[[str], None]] = None,
                 parent: Optional[QWidget] = None):
        super().__init__(parent)
        mark_dialog_wrap(self)
        self._full = str(full)
        self._on_copied = on_copied
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.label = MiddleElidedLabel(shown, self)
        self.label.setStyleSheet(DIALOG_PATH_SMALL_STYLE)
        self.label.setToolTip(self._full)
        lay.addWidget(self.label, 1, Qt.AlignmentFlag.AlignVCenter)
        self.copy_btn = QPushButton(button, self)
        self.copy_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        if tip:
            self.copy_btn.setToolTip(tip)
        self.copy_btn.setSizePolicy(QSizePolicy.Policy.Fixed,
                                    QSizePolicy.Policy.Fixed)
        self.copy_btn.clicked.connect(self._copy)
        lay.addWidget(self.copy_btn, 0, Qt.AlignmentFlag.AlignVCenter)

    def full_path(self) -> str:
        return self._full

    def _copy(self) -> None:
        clip = QApplication.clipboard()
        if clip is not None:
            clip.setText(self._full)
        if self._on_copied is not None:
            try:
                self._on_copied(self._full)
            except Exception as exc:      # noqa: BLE001
                print(f"[DIALOG] copy note failed: {type(exc).__name__}: "
                      f"{exc}")


# ---------------------------------------------------------------------------
# The fixed-title, fixed-buttons, scrolling-form window
# ---------------------------------------------------------------------------

def make_scroll_body(dialog: QWidget,
                     right_margin: int = 4) -> Tuple[QScrollArea, QWidget,
                                                     QVBoxLayout]:
    """The scroll area that sits between a window's title row and its
    button row, its transparent body and the body's layout.  Add the scroll
    area to the root layout with stretch 1; put the form in the body."""
    scroll = QScrollArea(dialog)
    scroll.setObjectName(DIALOG_SCROLL_OBJECT)
    scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)   # Tab goes field to field
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    body = mark_dialog_wrap(QWidget())
    lay = QVBoxLayout(body)
    lay.setContentsMargins(0, 0, right_margin, 0)
    lay.setSpacing(DIALOG_SPACING)
    scroll.setWidget(body)       # the scroll area now owns (parents) body
    return scroll, body, lay


def available_rect(widget: QWidget) -> QRect:
    """The free area of the screen *widget* opens on: its parent's screen
    when it has a parent (a dialog opens over its parent, so a short second
    monitor sizes it, not the primary screen), else its own, else the
    primary screen's."""
    try:
        screen = None
        if widget.parentWidget() is not None:
            screen = widget.parentWidget().screen()
        if screen is None:
            screen = widget.screen()
        if screen is None:
            screen = QApplication.primaryScreen()
        if screen is not None:
            return screen.availableGeometry()
    except Exception:          # noqa: BLE001
        pass
    return QRect(0, 0, 1280, 800)


def keep_on_screen(dialog: QWidget) -> None:
    """Move the window up (never above the screen's top) when its frame
    would run off the bottom of the screen."""
    avail = available_rect(dialog)
    bottom = dialog.y() + dialog.height() + FRAME_ROOM
    if bottom > avail.y() + avail.height():
        dialog.move(dialog.x(), max(
            avail.y(),
            avail.y() + avail.height() - dialog.height() - FRAME_ROOM))


def wanted_height(dialog: QWidget, scroll: QScrollArea, body: QWidget,
                  width: int) -> int:
    """The height that shows the whole form with no scroll bar, for a
    window *width* px wide (wrapped lines need fewer rows on a wider
    window, so the form is measured at the width it gets)."""
    root = dialog.layout()
    margins = root.contentsMargins()
    body_lay = body.layout()
    body_w = (width - margins.left() - margins.right()
              - scroll.verticalScrollBar().sizeHint().width())
    if body_lay is not None and body_lay.hasHeightForWidth():
        body_h = body_lay.totalHeightForWidth(body_w)
    else:
        body_h = body.sizeHint().height()
    chrome = root.sizeHint().height() - scroll.sizeHint().height()
    return chrome + body_h + 2


def fit_scroll_dialog(dialog: QWidget, scroll: QScrollArea, body: QWidget,
                      *, min_height: int, keep_width: bool = False,
                      grow_only: bool = False,
                      max_height: Optional[int] = None) -> bool:
    """Show the whole form if the screen has the room, else be as tall as
    the screen's free height (less the frame) with the form scrolling
    between the title and the buttons.  *keep_width* keeps the width the
    user gave the window; *grow_only* never makes it shorter; *max_height*
    (optional) caps the window below the screen's room.  Returns True when
    the window grew."""
    # measure the form as it will be drawn: every widget polished (its
    # final font and padding) and every pending re-layout done
    for widget in [dialog, *dialog.findChildren(QWidget)]:
        widget.ensurePolished()
    QCoreApplication.sendPostedEvents(dialog, QEvent.Type.LayoutRequest)
    dialog.layout().activate()
    if keep_width:
        width = dialog.width()
    else:
        width = max(dialog.minimumWidth(), dialog.sizeHint().width())
    cap = max(min_height, available_rect(dialog).height() - FRAME_ROOM)
    if max_height is not None:
        cap = min(cap, max(min_height, int(max_height)))
    want = min(wanted_height(dialog, scroll, body, width), cap)
    grew = want > dialog.height()
    if (grow_only and not grew) or (keep_width and want == dialog.height()):
        return False
    dialog.resize(width, want)
    return grew


__all__ = [
    "FRAME_ROOM", "ICON_SIZE", "dialog_icon", "local_time", "local_day",
    "NoRoomPage", "refresh_stack_geometry", "MiddleElidedLabel",
    "CappedElidedLabel", "PathValue", "make_scroll_body", "available_rect",
    "keep_on_screen", "wanted_height", "fit_scroll_dialog",
]
