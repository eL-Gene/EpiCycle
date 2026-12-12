"""Export features: the question asked when the stacks' tables differ.

Stacks measured with different feature sets share only some columns.  Before
the file is picked, Export asks whether to keep the shared columns only; the
answer is the tick, Cancel stops the export.

The window wears the settings-dialog look in Step 4's green: the title row,
the words, the green tick, then Cancel and the green Export (which Enter
presses).  A long list of columns scrolls between the title and the buttons,
so the window never runs off a short screen.
"""
from __future__ import annotations

from typing import Mapping, Optional, Set, Tuple

from qtpy.QtCore import QRect, Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.ui_shell.theme import (
    DIALOG_MARGINS,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    STEP4_ACCENT,
    _DIALOG_BTN_CANCEL,
    dialog_confirm_btn_style,
    mark_dialog_wrap,
    settings_dialog_style,
)

from . import _step4_text as S4T

#: the object name of the scrolling words (their own scoped rule)
_SCROLL_OBJECT = "exportColumnsScroll"
#: the room a window's frame takes outside the dialog on Windows: the
#: dialog's own height plus this must fit the screen's free height
_FRAME_ROOM = 40
_MIN_WIDTH = 450
#: a stack list longer than this per column is left out of the words
_MAX_STACKS_NAMED = 2


def export_columns_message(shared_cols, missing_cols,
                           per_stack_cols: Mapping[str, Set[str]]) -> str:
    """The question's words: the shared and the non-shared counts, each
    non-shared column missing from at most two stacks with their names,
    then the merge rule."""
    parts = [S4T.EXPORT_COLS_SHARED.format(n=len(shared_cols)),
             S4T.EXPORT_COLS_NOT_SHARED.format(n=len(missing_cols))]
    for col in sorted(missing_cols):
        missing_from = [s for s, c in per_stack_cols.items() if col not in c]
        if len(missing_from) <= _MAX_STACKS_NAMED:
            parts.append(S4T.EXPORT_COLS_MISSING_FROM.format(
                col=col, stacks=", ".join(missing_from)))
    parts.append(S4T.EXPORT_COLS_RULE)
    return "\n".join(parts)


def _foot_button(dlg: QDialog, text: str, style: str) -> QPushButton:
    """A foot button held at its own size, so a narrow window never squeezes
    it below its word."""
    btn = QPushButton(text, dlg)
    btn.setStyleSheet(style)
    btn.ensurePolished()
    btn.setMinimumWidth(btn.sizeHint().width())
    return btn


def _available_rect(dlg: QDialog) -> QRect:
    try:
        screen = dlg.screen()
        if screen is None and dlg.parentWidget() is not None:
            screen = dlg.parentWidget().screen()
        if screen is not None:
            return screen.availableGeometry()
    except Exception:      # noqa: BLE001
        pass
    return QRect(0, 0, 1280, 800)


def build_export_columns_dialog(
        parent: Optional[QWidget], shared_cols, missing_cols,
        per_stack_cols: Mapping[str, Set[str]]) -> Tuple[QDialog, QCheckBox]:
    """The question's window (not shown) and its tick."""
    dlg = QDialog(parent)
    dlg.setWindowTitle(S4T.EXPORT_FILE_TITLE)
    dlg.setStyleSheet(
        settings_dialog_style(STEP4_ACCENT)
        + f"QScrollArea#{_SCROLL_OBJECT} {{ background: transparent; }}")
    dlg.setMinimumWidth(_MIN_WIDTH)

    root = QVBoxLayout(dlg)
    root.setContentsMargins(*DIALOG_MARGINS)
    root.setSpacing(DIALOG_SPACING)

    title = QLabel(S4T.EXPORT_FILE_TITLE, dlg)
    title.setStyleSheet(DIALOG_TITLE_STYLE)
    title.setObjectName("exportColumnsTitle")
    root.addWidget(title)

    scroll = QScrollArea(dlg)
    scroll.setObjectName(_SCROLL_OBJECT)
    scroll.setFocusPolicy(Qt.NoFocus)
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    body = mark_dialog_wrap(QWidget(scroll))
    body_lay = QVBoxLayout(body)
    body_lay.setContentsMargins(0, 0, 4, 0)
    body_lay.setSpacing(DIALOG_SPACING)
    info = QLabel(export_columns_message(shared_cols, missing_cols,
                                         per_stack_cols), body)
    info.setObjectName("exportColumnsWords")
    info.setWordWrap(True)
    body_lay.addWidget(info)
    body_lay.addStretch(1)
    scroll.setWidget(body)
    root.addWidget(scroll, 1)

    shared_only_cb = QCheckBox(S4T.EXPORT_COLS_SHARED_ONLY, dlg)
    shared_only_cb.setChecked(True)
    root.addWidget(shared_only_cb)

    btn_row = QHBoxLayout()
    btn_row.addStretch(1)
    cancel_btn = _foot_button(dlg, S4T.CANCEL_BTN, _DIALOG_BTN_CANCEL)
    export_btn = _foot_button(dlg, S4T.EXPORT_COLS_EXPORT_BTN,
                              dialog_confirm_btn_style(STEP4_ACCENT))
    export_btn.setDefault(True)
    cancel_btn.clicked.connect(dlg.reject)
    export_btn.clicked.connect(dlg.accept)
    btn_row.addWidget(cancel_btn)
    btn_row.addWidget(export_btn)
    root.addLayout(btn_row)
    dlg._cancel_btn = cancel_btn
    dlg._export_btn = export_btn
    dlg._scroll = scroll

    # the whole words when the screen has the room, else as tall as the
    # screen allows with the words scrolling
    for widget in [dlg, *dlg.findChildren(QWidget)]:
        widget.ensurePolished()
    root.activate()
    width = max(_MIN_WIDTH, dlg.sizeHint().width())
    text_w = (width - DIALOG_MARGINS[0] - DIALOG_MARGINS[2]
              - scroll.verticalScrollBar().sizeHint().width())
    words_h = info.heightForWidth(text_w) + 2
    chrome = root.sizeHint().height() - scroll.sizeHint().height()
    cap = _available_rect(dlg).height() - _FRAME_ROOM
    dlg.resize(width, max(160, min(chrome + words_h, cap)))
    return dlg, shared_only_cb


def ask_export_columns_differ(
        parent: Optional[QWidget], shared_cols, missing_cols,
        per_stack_cols: Mapping[str, Set[str]]) -> Optional[bool]:
    """Ask before an export whose stacks' columns differ.  Returns None on
    Cancel (the export stops), else whether to keep the shared columns
    only (the tick, ticked at the start)."""
    dlg, shared_only_cb = build_export_columns_dialog(
        parent, shared_cols, missing_cols, per_stack_cols)
    accepted = dlg.exec_() == QDialog.Accepted
    shared_only = shared_only_cb.isChecked()
    # parented to the panel: without this every answered window stayed
    # alive, hidden, until the panel died
    dlg.deleteLater()
    return shared_only if accepted else None
