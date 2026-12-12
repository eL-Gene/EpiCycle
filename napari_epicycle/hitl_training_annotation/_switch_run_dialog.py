"""Themed Qt dialogs for the run-switch safety prompts, and the small
question / notice window every Step 2 run window asks its questions in.

Two dialogs:

* :func:`show_switch_blocked` — modal error when training is in flight;
  user can't proceed, only "OK" to dismiss.
* :func:`show_switch_confirm` — modal warn dialog when annotator dock
  is open; "Cancel" / "Switch + Reload Annotator".

Both wear the settings-dialog family look in Step 2's accent (the sheet,
the 13 px title, the help line, the dialog pair of buttons); a warning or
a refusal is told by an icon beside the words, never by a glyph or a
hand-coloured title.  The same pieces (:func:`message_box`,
:func:`add_box_line`, :func:`add_box_buttons`, :func:`run_box`) build the
Manage Runs window's questions and the two import windows' questions.

Terminology (2026-05-25 sweep): user-facing strings prefer the
``display_name`` of each run; the handle (a.k.a. ``run_id`` / ``slug``
internally) is surfaced as a parenthetical when both are known.  When
no display_name is provided (e.g. legacy callers), the handle stands
in alone — same as before the sweep.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.ui_shell._dialog_kit import ICON_SIZE, dialog_icon
from napari_epicycle.ui_shell.theme import (
    DIALOG_LABEL_STYLE,
    DIALOG_MARGINS,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    PANEL_ERROR_TEXT_COLOR,
    PANEL_HELP_STYLE,
    PANEL_ROW_LABEL_STYLE,
    PANEL_WARN_COLOR,
    STEP2_ACCENT,
    _DIALOG_BTN_CANCEL,
    _DIALOG_BTN_CONFIRM,
    dialog_window_sheet,
)

from .ui._step2_text import (  # the window's words
    SWITCH_BLOCKED_WINDOW_TITLE as BLOCKED_WINDOW_TITLE,
    SWITCH_BLOCKED_TITLE as BLOCKED_TITLE,
    SWITCH_BLOCKED_TRIED as BLOCKED_TRIED,
    SWITCH_CONFIRM_WINDOW_TITLE as CONFIRM_WINDOW_TITLE,
    SWITCH_CONFIRM_TITLE as CONFIRM_TITLE,
    SWITCH_CONFIRM_INFO as CONFIRM_INFO,
    SWITCH_CONFIRM_BUTTON as CONFIRM_BUTTON,
    SWITCH_OK_BUTTON as OK_BUTTON,
    SWITCH_CANCEL_BUTTON as CANCEL_BUTTON,
)


# ----------------------------------------------------------------------------
# The family's question / notice window
# ----------------------------------------------------------------------------

#: the icon beside a warning (a question that can go ahead)
WARN_ICON = "fa5s.exclamation-triangle"
#: the icon beside a refusal or a destructive question
ERROR_ICON = "fa5s.exclamation-circle"
#: the icon beside a note
INFO_ICON = "fa5s.info-circle"
#: the side of the icon beside a box's title
TITLE_ICON_SIZE = 14


def icon_label(icon_name: str, color: str, size: int = ICON_SIZE,
               parent: Optional[QWidget] = None) -> QLabel:
    """A label drawing one qtawesome icon (empty when qtawesome is not
    there): the icon beside a title or a warning line."""
    lbl = QLabel(parent)
    lbl.setFixedWidth(size + 4)
    icon = dialog_icon(icon_name, color)
    if icon is not None:
        lbl.setPixmap(icon.pixmap(size, size))
    lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter
                     | Qt.AlignmentFlag.AlignTop)
    lbl.setStyleSheet("background: transparent; padding-top: 2px;")
    return lbl


def message_box(parent: Optional[QWidget], window_title: str, title: str, *,
                icon: Optional[str] = None,
                icon_color: str = PANEL_WARN_COLOR,
                min_width: int = 440) -> Tuple[QDialog, QVBoxLayout]:
    """A question / notice window in the family look: the Step 2 sheet,
    the margins, a 13 px title (an icon beside it when *icon* is given).
    Returns the dialog and its layout; add the lines with
    :func:`add_box_line`, the buttons with :func:`add_box_buttons` and
    show it with :func:`run_box`."""
    dlg = QDialog(parent)
    dlg.setWindowTitle(window_title)
    dlg.setStyleSheet(dialog_window_sheet(STEP2_ACCENT))
    dlg.setMinimumWidth(min_width)
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(*DIALOG_MARGINS)
    lay.setSpacing(DIALOG_SPACING)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    dlg._title_icon = None
    if icon:
        dlg._title_icon = icon_label(icon, icon_color, TITLE_ICON_SIZE, dlg)
        dlg._title_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        dlg._title_icon.setStyleSheet("background: transparent;")
        row.addWidget(dlg._title_icon, 0, Qt.AlignmentFlag.AlignVCenter)
    title_lbl = QLabel(title, parent=dlg)
    title_lbl.setStyleSheet(DIALOG_TITLE_STYLE)
    title_lbl.setWordWrap(True)
    title_lbl.setAlignment(Qt.AlignmentFlag.AlignLeft
                           | Qt.AlignmentFlag.AlignTop)
    row.addWidget(title_lbl, 1)
    dlg._title_label = title_lbl
    lay.addLayout(row)
    return dlg, lay


def add_box_line(dlg: QDialog, lay: QVBoxLayout, text: str, *,
                 style: str = DIALOG_LABEL_STYLE, icon: Optional[str] = None,
                 icon_color: str = PANEL_WARN_COLOR,
                 rich: bool = False) -> QLabel:
    """One wrapped line of a box (an icon before it when *icon* is given:
    a warning drawn as an icon beside the same words)."""
    lbl = QLabel(text, parent=dlg)
    lbl.setWordWrap(True)
    lbl.setStyleSheet(style)
    lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    if rich:
        lbl.setTextFormat(Qt.TextFormat.RichText)
    if icon:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(icon_label(icon, icon_color, ICON_SIZE, dlg), 0,
                      Qt.AlignmentFlag.AlignTop)
        row.addWidget(lbl, 1)
        lay.addLayout(row)
    else:
        lay.addWidget(lbl)
    return lbl


def add_box_buttons(dlg: QDialog, lay: QVBoxLayout,
                    buttons: Sequence[Tuple[str, str, bool]],
                    default: int = -1) -> List[QPushButton]:
    """The button row at a box's foot, right-aligned.  *buttons* is
    ``(words, style, accepts)``: a button that accepts closes the box with
    Accepted, else with Rejected.  *default* is the index of the button
    Enter presses (the last one when -1); the others never take Enter."""
    row = QHBoxLayout()
    row.setSpacing(DIALOG_SPACING)
    row.addStretch(1)
    made: List[QPushButton] = []
    for words, style, accepts in buttons:
        btn = QPushButton(words, parent=dlg)
        btn.setStyleSheet(style)
        btn.clicked.connect(dlg.accept if accepts else dlg.reject)
        btn.setAutoDefault(False)
        row.addWidget(btn)
        made.append(btn)
    for btn in made:
        # a style's min-width must never squeeze the words
        btn.ensurePolished()
        btn.setMinimumWidth(btn.sizeHint().width())
    if made:
        chosen = made[default]
        chosen.setAutoDefault(True)
        chosen.setDefault(True)
    # a taller window than its words need puts the room above the buttons
    lay.addStretch(1)
    lay.addSpacing(4)
    lay.addLayout(row)
    dlg._box_buttons = made
    return made


def fit_box(dlg: QDialog) -> None:
    """Size a box to its words: as wide as it asks, and as tall as its
    wrapped lines need at that width (a wrapped label's own size hint is
    measured at a narrower width and leaves a blank band)."""
    try:
        for widget in [dlg, *dlg.findChildren(QWidget)]:
            widget.ensurePolished()
        lay = dlg.layout()
        lay.activate()
        width = max(dlg.minimumWidth(), dlg.sizeHint().width())
        if lay.hasHeightForWidth():
            height = lay.totalHeightForWidth(width)
        else:
            height = dlg.sizeHint().height()
        dlg.resize(width, max(height, dlg.minimumSizeHint().height()))
    except RuntimeError:
        pass


def run_box(dlg: QDialog) -> bool:
    """Show the box modally, sized to its words; True when it was
    accepted.  The box is deleted afterwards (the answer read first)."""
    fit_box(dlg)
    try:
        return dlg.exec_() == QDialog.Accepted
    finally:
        dlg.deleteLater()


# ----------------------------------------------------------------------------
# The switch questions
# ----------------------------------------------------------------------------

def _format_run_label(run_id: str, display_name: Optional[str]) -> str:
    """Format a run for user-facing display.

    Prefers ``"Display Name (handle)"`` when both exist + differ.
    Falls back to bare handle when no display_name is provided or it
    matches the handle.
    """
    rid = (run_id or "").strip()
    dn = (display_name or "").strip()
    if dn and dn != rid:
        return f"{dn} (handle: {rid})"
    return rid


def show_switch_blocked(
    parent: Optional[QWidget],
    reasons: List[str],
    old_run_id: str,
    new_run_id: str,
    old_display_name: Optional[str] = None,
    new_display_name: Optional[str] = None,
) -> None:
    """Show a hard-block dialog (training in flight); no proceed option."""
    old_label = _format_run_label(old_run_id, old_display_name)
    new_label = _format_run_label(new_run_id, new_display_name)

    dlg, lay = message_box(parent, BLOCKED_WINDOW_TITLE, BLOCKED_TITLE,
                           icon=ERROR_ICON,
                           icon_color=PANEL_ERROR_TEXT_COLOR)
    add_box_line(dlg, lay, BLOCKED_TRIED.format(old=old_label,
                                                new=new_label),
                 style=PANEL_ROW_LABEL_STYLE)
    for reason in reasons:
        add_box_line(dlg, lay, reason)
    add_box_buttons(dlg, lay, [(OK_BUTTON, _DIALOG_BTN_CANCEL, False)])
    run_box(dlg)


def show_switch_confirm(
    parent: Optional[QWidget],
    warnings: List[str],
    old_run_id: str,
    new_run_id: str,
    old_display_name: Optional[str] = None,
    new_display_name: Optional[str] = None,
) -> bool:
    """Show a warn-with-confirm dialog; return True if user proceeds.

    Args:
        parent: parent widget.
        warnings: list of human-readable warning strings.
        old_run_id: current active run handle.
        new_run_id: target run handle.
        old_display_name: display name for the current run (optional —
            falls back to handle).
        new_display_name: display name for the target run (optional —
            falls back to handle).

    Returns:
        True if user clicked "Switch + Reload Annotator"; False if Cancel
        or dialog closed.
    """
    old_label = _format_run_label(old_run_id, old_display_name)
    new_label = _format_run_label(new_run_id, new_display_name)

    dlg, lay = message_box(parent, CONFIRM_WINDOW_TITLE,
                           CONFIRM_TITLE.format(old=old_label,
                                                new=new_label),
                           min_width=460)
    for warning in warnings:
        add_box_line(dlg, lay, warning, icon=WARN_ICON)
    add_box_line(dlg, lay, CONFIRM_INFO.format(old=old_label, new=new_label),
                 style=PANEL_HELP_STYLE)
    add_box_buttons(dlg, lay, [
        (CANCEL_BUTTON, _DIALOG_BTN_CANCEL, False),
        (CONFIRM_BUTTON, _DIALOG_BTN_CONFIRM, True),
    ], default=1)
    return run_box(dlg)


__all__ = [
    "show_switch_blocked",
    "show_switch_confirm",
    "message_box",
    "add_box_line",
    "add_box_buttons",
    "run_box",
    "icon_label",
]
