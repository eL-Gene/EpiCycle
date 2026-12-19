"""New segmentation… and Rename… (① Session's Segmentations block).

One small window in the settings-dialog family, in Step 4's green: a fixed
title row with its ``?`` (the Session guide's Segmentations card), the form
in one scrolling area, a fixed foot with Cancel then the green default.
In ``"new"`` mode it asks the name, what the segmentation finds, how it is
made, what its settings start from and whether it becomes the active one;
in ``"rename"`` mode only the name.  It only collects the answers: the
controller makes, renames and switches.  *check_name* returns why a name
cannot be used ("" when it can); the answer shows in amber under the form
and the confirm stays grey until it is empty.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from ..ui_shell._dialog_kit import fit_scroll_dialog, keep_on_screen, \
    make_scroll_body
from ..ui_shell._guides import guides_dir
from ..ui_shell.theme import (
    DIALOG_MARGINS,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    PANEL_WARN_STYLE,
    STEP4_ACCENT,
    _DIALOG_BTN_CANCEL,
    dialog_confirm_btn_style,
    dialog_window_sheet,
    help_button,
)
from . import _step4_text as T

GUIDE = "step4_session.md"
CARD = "segmentations"
_MIN_WIDTH = 380
_MIN_HEIGHT = 160


class NewTargetDialog(QDialog):
    """The New segmentation / Rename window."""

    def __init__(self, parent=None, *, mode: str = "new", name: str = "",
                 kind: str = "",
                 start_choices: Sequence[Tuple[str, str]] = (),
                 check_name: Optional[Callable[[str], str]] = None,
                 prefill: bool = True):
        super().__init__(parent)
        self._mode = "rename" if mode == "rename" else "new"
        self._check = check_name or (lambda _n: "")
        title_text = (T.RENAME_TARGET_TITLE if self._mode == "rename"
                      else T.NEW_TARGET_TITLE)
        self.setWindowTitle(title_text)
        self.setModal(True)
        self.setStyleSheet(dialog_window_sheet(STEP4_ACCENT))
        self.setMinimumWidth(_MIN_WIDTH)
        self.setMinimumHeight(_MIN_HEIGHT)

        root = QVBoxLayout(self)
        root.setContentsMargins(*DIALOG_MARGINS)
        root.setSpacing(DIALOG_SPACING)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title = QLabel(title_text, self)
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.help_btn = help_button(self, str(guides_dir() / GUIDE),
                                    T.TARGETS_TITLE, accent=STEP4_ACCENT,
                                    card=CARD)
        title_row.addWidget(self.help_btn)
        root.addLayout(title_row)

        self._scroll, self._body, body = make_scroll_body(self)
        root.addWidget(self._scroll, 1)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self.name_edit = QLineEdit(self._body)
        self.name_edit.setText(name)
        self.kind_combo = QComboBox(self._body)
        self.how_combo = QComboBox(self._body)
        self.start_combo = QComboBox(self._body)
        self.activate_cb = QCheckBox(T.NEW_TARGET_ACTIVATE, self._body)
        rows = [(T.NEW_TARGET_NAME, self.name_edit)]
        if self._mode == "new":
            for word in T.TARGET_KINDS:
                self.kind_combo.addItem(word, word)
            if kind:
                i = self.kind_combo.findData(kind)
                if i >= 0:
                    self.kind_combo.setCurrentIndex(i)
            for word in T.NEW_TARGET_HOW_ITEMS:
                self.how_combo.addItem(word, "cellpose_useg3d")
            self.start_combo.addItem(T.NEW_TARGET_START_DEFAULTS, "")
            for handle, shown in start_choices:
                self.start_combo.addItem(
                    T.NEW_TARGET_START_FROM.format(target=shown), handle)
            self.activate_cb.setChecked(True)
            rows += [(T.NEW_TARGET_KIND, self.kind_combo),
                     (T.NEW_TARGET_HOW, self.how_combo),
                     (T.NEW_TARGET_START, self.start_combo)]
        for r, (label, widget) in enumerate(rows):
            grid.addWidget(QLabel(label, self._body), r, 0)
            grid.addWidget(widget, r, 1)
        body.addLayout(grid)
        if self._mode == "new":
            body.addWidget(self.activate_cb)
        else:
            for w in (self.kind_combo, self.how_combo, self.start_combo,
                      self.activate_cb):
                w.setVisible(False)
        self.note = QLabel("", self._body)
        self.note.setWordWrap(True)
        self.note.setStyleSheet(PANEL_WARN_STYLE)
        self.note.setVisible(False)
        body.addWidget(self.note)
        body.addStretch(1)

        foot = QHBoxLayout()
        foot.addStretch(1)
        self.cancel_btn = self._foot_button(T.CANCEL_BTN, _DIALOG_BTN_CANCEL)
        self.ok_btn = self._foot_button(
            T.RENAME_TARGET_OK if self._mode == "rename"
            else T.NEW_TARGET_CREATE, dialog_confirm_btn_style(STEP4_ACCENT))
        self.ok_btn.setDefault(True)
        self.cancel_btn.clicked.connect(self.reject)
        self.ok_btn.clicked.connect(self._on_ok)
        foot.addWidget(self.cancel_btn)
        foot.addWidget(self.ok_btn)
        root.addLayout(foot)

        self.name_edit.textChanged.connect(self._on_name_edited)
        self.kind_combo.currentIndexChanged.connect(self._on_kind_chosen)
        self._name_typed = bool(name)
        if self._mode == "new" and not name and prefill:
            self._fill_name_from_kind()
        self._on_name_edited(self.name_edit.text(), typed=False)
        fit_scroll_dialog(self, self._scroll, self._body,
                          min_height=_MIN_HEIGHT)
        keep_on_screen(self)

    def _foot_button(self, text: str, style: str) -> QPushButton:
        btn = QPushButton(text, self)
        btn.setStyleSheet(style)
        btn.ensurePolished()
        btn.setMinimumWidth(btn.sizeHint().width())
        return btn

    # -- the name follows the kind until the user types one --
    def _fill_name_from_kind(self) -> None:
        word = self.kind_combo.currentData() or ""
        self.name_edit.blockSignals(True)
        self.name_edit.setText(str(word))
        self.name_edit.blockSignals(False)
        self._on_name_edited(self.name_edit.text(), typed=False)

    def _on_kind_chosen(self, _index: int) -> None:
        if not self._name_typed:
            self._fill_name_from_kind()

    def _on_name_edited(self, text: str, typed: bool = True) -> None:
        if typed and text:
            self._name_typed = True
        why = self._check(text)
        self.note.setText(why)
        # an emptied name says so too (never at opening: the name is filled)
        self.note.setVisible(bool(why) and (typed or bool(text.strip())))
        self.ok_btn.setEnabled(not why)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        """The window opens on the name, all of it selected (a rename is
        a typed word away)."""
        super().showEvent(event)
        self.name_edit.setFocus(Qt.OtherFocusReason)
        self.name_edit.selectAll()

    def _on_ok(self) -> None:
        if self._check(self.name_edit.text()):
            return
        self.accept()

    def answers(self) -> Dict[str, object]:
        """What the user chose."""
        return {
            "name": self.name_edit.text().strip(),
            "kind": self.kind_combo.currentData() or "",
            "backend": self.how_combo.currentData() or "cellpose_useg3d",
            "start_from": self.start_combo.currentData() or "",
            "activate": bool(self.activate_cb.isChecked()),
        }
