"""The frame Step 1's settings windows share: the settings-dialog family in
Step 1's blue.

Every step's windows wear one look, told apart by the accent only: the
dialog ground, a 13 px title row that stays put, the form scrolling under it
when the screen is short, and the Cancel / confirm pair at the foot, each
button at least as wide as its word.  This module builds that frame for the
Step 1 windows (Large-data settings, Resample, the big-stack decision, the
layout migration) so the four cannot drift apart.

* :func:`dialog_sheet` -- the window's whole style sheet in *accent*.
* :func:`build_frame` -- the title row, the scrolling body and the foot row.
* :func:`foot_button` -- a foot button held at its own width.
* :func:`fit_to_screen` -- the whole form when the screen has the room,
  else as tall as the screen allows with the form scrolling.
"""

from __future__ import annotations

from typing import NamedTuple

from qtpy.QtCore import QCoreApplication, QEvent, QRect, Qt
from qtpy.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..ui_shell.theme import (
    DIALOG_MARGINS,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    PANEL_GOLD,
    PANEL_RADIO_STYLE,
    STEP1_ACCENT,
    dialog_accent,
    dialog_popup_style,
    mark_dialog_wrap,
    settings_dialog_style,
)

#: the room Windows' frame and title bar take around a window: a window
#: this much shorter than the screen's free height fits on it
FRAME_ROOM = 40
#: the scroll area between the title and the buttons
SCROLL_OBJECT = "step1DialogScroll"


def radio_style(accent: str = STEP1_ACCENT) -> str:
    """The panel radio (11 px ring, a dot when on) with the dot in *accent*.

    The theme has it in amber only; the ring and the dot are the same shape
    in every step, so the accent is the one thing swapped."""
    return PANEL_RADIO_STYLE.replace(PANEL_GOLD, accent)


def dialog_sheet(accent: str = STEP1_ACCENT, *, radios: bool = False) -> str:
    """A Step 1 window's whole sheet: the settings-dialog family in
    *accent* (ground, labels, groups, fields, ticks), its painted dropdown
    lists, a see-through scroll area, and the accent radios when asked.
    *accent* is a family accent name (``"blue"``, ``"amber"`` ...) or a
    ``#rrggbb``."""
    accent = dialog_accent(accent)
    sheet = (
        settings_dialog_style(accent)
        + dialog_popup_style(accent)
        + f"QScrollArea#{SCROLL_OBJECT} {{ background: transparent; }}"
    )
    if radios:
        sheet += radio_style(accent)
    return sheet


class Frame(NamedTuple):
    """What :func:`build_frame` made."""
    title: QLabel
    scroll: QScrollArea
    body: QWidget
    body_layout: QVBoxLayout
    foot: QHBoxLayout


def build_frame(dlg: QDialog, title: str) -> Frame:
    """Lay *dlg* out as a family window: *title* in the 13 px title row,
    a scrolling body (fill ``body_layout``; parent widgets to ``body``) and
    a right-aligned foot row (add the buttons to ``foot``).  The title and
    the foot stay in view; only the body scrolls."""
    root = QVBoxLayout(dlg)
    root.setContentsMargins(*DIALOG_MARGINS)
    root.setSpacing(DIALOG_SPACING)

    title_lbl = QLabel(title, parent=dlg)
    title_lbl.setStyleSheet(DIALOG_TITLE_STYLE)
    title_lbl.setWordWrap(True)
    root.addWidget(title_lbl)

    scroll = QScrollArea(dlg)
    scroll.setObjectName(SCROLL_OBJECT)
    scroll.setFocusPolicy(Qt.NoFocus)          # Tab goes field to field
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    body = mark_dialog_wrap(QWidget(scroll))
    body_layout = QVBoxLayout(body)
    body_layout.setContentsMargins(0, 0, 4, 0)
    body_layout.setSpacing(DIALOG_SPACING)
    scroll.setWidget(body)
    root.addWidget(scroll, 1)

    foot = QHBoxLayout()
    foot.setSpacing(DIALOG_SPACING)
    foot.addStretch(1)
    root.addLayout(foot)
    return Frame(title_lbl, scroll, body, body_layout, foot)


def foot_button(parent: QWidget, text: str, style: str) -> QPushButton:
    """A foot button in *style*, held at its own size so a narrow window
    never squeezes it below its word (a style sheet ``min-width`` becomes
    the button's explicit minimum, which a layout may otherwise honour over
    the word's width)."""
    btn = QPushButton(text, parent=parent)
    btn.setStyleSheet(style)
    btn.ensurePolished()
    btn.setMinimumWidth(btn.sizeHint().width())
    return btn


def available_rect(dlg: QWidget) -> QRect:
    """The free area of the screen *dlg* opens on."""
    try:
        screen = dlg.screen()
        if screen is None and dlg.parentWidget() is not None:
            screen = dlg.parentWidget().screen()
        if screen is not None:
            return screen.availableGeometry()
    except Exception:
        pass
    return QRect(0, 0, 1280, 800)


def fit_to_screen(dlg: QDialog, frame: Frame, *, min_height: int = 160) -> None:
    """Size *dlg* to show its whole form when the screen has the room, else
    as tall as the screen allows (less :data:`FRAME_ROOM`) with the form
    scrolling between the title and the buttons."""
    for widget in [dlg, *dlg.findChildren(QWidget)]:
        widget.ensurePolished()
    # the body sits in the scroll area, outside the window's own layout:
    # drop its cached size (a row shown or hidden since) and lay it out anew
    frame.body_layout.invalidate()
    # this window's own pending layouts only, never the whole app's
    for widget in [dlg, *dlg.findChildren(QWidget)]:
        QCoreApplication.sendPostedEvents(widget,
                                          QEvent.Type.LayoutRequest)
    frame.body_layout.activate()
    root = dlg.layout()
    root.invalidate()
    root.activate()
    width = max(dlg.minimumWidth(), frame.body.sizeHint().width()
                + root.contentsMargins().left()
                + root.contentsMargins().right()
                + frame.scroll.verticalScrollBar().sizeHint().width())
    margins = root.contentsMargins()
    body_w = (width - margins.left() - margins.right()
              - frame.scroll.verticalScrollBar().sizeHint().width())
    body_lay = frame.body_layout
    if body_lay.hasHeightForWidth():
        body_h = body_lay.totalHeightForWidth(body_w)
    else:
        body_h = frame.body.sizeHint().height()
    title_h = (frame.title.heightForWidth(width - margins.left()
                                          - margins.right())
               if frame.title.hasHeightForWidth()
               else frame.title.sizeHint().height())
    foot_h = frame.foot.sizeHint().height()
    want = (margins.top() + title_h + DIALOG_SPACING + body_h + 2
            + DIALOG_SPACING + foot_h + margins.bottom())
    cap = max(min_height, available_rect(dlg).height() - FRAME_ROOM)
    dlg.resize(width, min(want, cap))
