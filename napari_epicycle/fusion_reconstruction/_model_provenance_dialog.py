"""The model details window ("On
screen", brick R6a), opened by a row's menu ("Model details…") in the
Predict + Reconstruct list and by the prediction window's foot.

A small window in the settings-dialog look (``ui_shell/theme.py``:
``settings_dialog_style`` in Step 3's amber, each section a
``make_dialog_group`` box, the ``DIALOG_*`` margins, ``PANEL_HELP_STYLE``
lines and the ``_DIALOG_BTN_*`` pair at the foot; no colour of its own).

What it shows, in plain words (``_model_provenance.view_rows``): one box
per view, a labelled table -- the model, its type, its file, where it was
made, the channels it was trained with, then everything else the record
holds, a time in local time, a size in MB, a missing fact "not recorded";
a key no code has heard of gets a row named from its own name, so nothing
recorded is hidden.  A file's path is elided in the middle, its full path
in the tooltip and on a "Copy path" button.  When both views used the very
same model, the axial box says so in one line.  At the foot of the
listing a collapsed fold shows the record exactly as saved.  Then an
editable notes box.

* Save hands the notes to the caller's ``on_save(notes)`` (a bound method
  of the caller); the window does no file I/O.  ``on_save`` answers
  ``None`` / ``True`` (saved), a sentence (shown as it is) or ``False``
  (``save_failed``); an exception is caught and logged.
* ``locked=True`` (row 21's lock: Predict / Reconstruct running) greys Save
  and writes the reason ON SCREEN -- Qt shows no tooltip on a disabled
  widget; ``set_locked`` follows the lock while the window is open.
* Every widget is parented; no lambda is connected; the window deletes
  itself on close (``WA_DeleteOnClose``).
* It opens ``PREF_W`` wide (at most ``MAX_W``, to fit the 566 px dock)
  and at most ``MAX_H`` tall; the listing scrolls.

Every word arrives in ``texts`` (``_step3_pr_text.DIALOG_TEXTS``) or from
the row builder (``_step3_pr_text`` too).
"""
from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

from qtpy.QtCore import QEvent, Qt
from qtpy.QtWidgets import (
    QApplication, QDialog, QFormLayout, QFrame, QHBoxLayout, QLabel,
    QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout,
    QWidget,
)

from ..ui_shell.theme import (
    _DIALOG_BTN_CANCEL, _DIALOG_BTN_CONFIRM,
    DIALOG_LABEL_STYLE, DIALOG_MARGINS, DIALOG_PATH_SMALL_STYLE,
    DIALOG_SPACING, DIALOG_TITLE_STYLE, MONO_FONT, PANEL_ERROR_STYLE, PANEL_HELP_STYLE, PANEL_ROW_LABEL_STYLE,
    SCROLLBAR_STYLE, SECONDARY_BTN_STYLE, dialog_text_area_style,
    make_dialog_group, mark_dialog_wrap, settings_dialog_style,
)
from ._model_provenance import (
    BACKFILLED_KEY, ROW_PATH, VIEW_NAMES, humanise_key, local_time,
    record_rows, view_rows,
)

#: the widest the window opens: the 566 px dock
MAX_W = 560
#: the tallest it opens; the listing scrolls beyond
MAX_H = 620
#: the narrowest, as ``themed_notice``
MIN_W = 380
#: the width it opens at: room for the label column and a value column
#: without wrapping every value (inside ``MAX_W``)
PREF_W = 520
#: the label column never grows past this; a longer label wraps
LABEL_MAX_W = 140
#: a value with an unbroken run longer than this is drawn on one line,
#: whole when it fits and elided in the middle when it does not (a
#: word-wrapped label cannot break inside a word, and would widen the
#: window instead)
LONG_RUN = 20
#: the narrowest a wrapped value may be squeezed (its longest word then
#: clips rather than widening the window past its minimum)
VALUE_MIN_W = 40
#: the raw record's box
RAW_H = 180

#: a row's label (the left column) and its value (the right): the house
#: form-row label and the dialog's own label colour
_KEY_STYLE = PANEL_ROW_LABEL_STYLE
_VALUE_STYLE = DIALOG_LABEL_STYLE
#: a path: the family's ice-blue monospace path, at 10 px (the size this
#: window always drew its paths at)
_PATH_STYLE = DIALOG_PATH_SMALL_STYLE
_RAW_STYLE = f"QPlainTextEdit {{ {MONO_FONT} font-size: 10px; }}"


class _ElidedLabel(QLabel):
    """A one-line label that shows its whole text when it fits and elides
    it in the middle when it does not (a path keeps its start and its file
    name); the whole text is its tooltip."""

    def __init__(self, text: str, parent: QWidget):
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

    def _elide(self) -> None:
        width = max(10, self.contentsRect().width())
        self.setText(self.fontMetrics().elidedText(
            self._full, Qt.TextElideMode.ElideMiddle, width))

    def resizeEvent(self, event):      # noqa: N802 -- Qt
        super().resizeEvent(event)
        self._elide()

    def changeEvent(self, event):      # noqa: N802 -- Qt
        # a stylesheet set after construction changes the font with no
        # resize: elide again in the font that is drawn
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange,
                            QEvent.Type.StyleChange):
            self._elide()


class _PathValue(QWidget):
    """A path row's value: the path elided in the middle (the full path in
    its tooltip) and a "Copy path" button that puts the full path on the
    clipboard and tells the window (*on_copied*, a bound method)."""

    def __init__(self, shown: str, full: str, *, button: str, tip: str,
                 on_copied: Callable[[str], None], parent: QWidget):
        super().__init__(parent)
        mark_dialog_wrap(self)
        self._full = full
        self._on_copied = on_copied
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.label = _ElidedLabel(shown, self)
        self.label.setStyleSheet(_PATH_STYLE)
        self.label.setToolTip(full)
        lay.addWidget(self.label, 1, Qt.AlignmentFlag.AlignVCenter)
        self.copy_btn = QPushButton(button, self)
        self.copy_btn.setStyleSheet(SECONDARY_BTN_STYLE)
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
        try:
            self._on_copied(self._full)
        except Exception as exc:      # noqa: BLE001
            print(f"[PROVENANCE] copy note failed: {type(exc).__name__}: "
                  f"{exc}")


def _same_known_model(lateral, axial) -> bool:
    """Both views name the very same KNOWN model: two unknown views (a
    record added later, a model not found) are not "the same model"."""
    if not isinstance(lateral, dict) or lateral != axial:
        return False
    return (lateral.get("kind") not in (None, "unknown")
            and bool(lateral.get("path")))


class ModelProvenanceDialog(QDialog):
    """``ModelProvenanceDialog(parent, block, *, title, texts, on_save,
    locked=False, workspace="")``; the caller shows it (non-modal) and
    keeps no reference it needs after close.  *workspace* turns a
    workspace-relative path into the full path the tooltip and "Copy path"
    give."""

    def __init__(self, parent, block, *, title: str,
                 texts: Dict[str, Any],
                 on_save: Callable[[str], Any],
                 locked: bool = False,
                 workspace: str = ""):
        super().__init__(parent)
        self._texts = dict(texts or {})
        self._on_save = on_save
        self._workspace = str(workspace or "")
        self._block = block if isinstance(block, dict) else {}
        self._shown: List[Tuple[str, str, str]] = []
        self._key_labels: List[QLabel] = []
        self.path_values: List[_PathValue] = []

        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle(title)
        self.setStyleSheet(settings_dialog_style() + SCROLLBAR_STYLE
                           + dialog_text_area_style())
        self.setMinimumWidth(MIN_W)

        root = QVBoxLayout(self)
        root.setContentsMargins(*DIALOG_MARGINS)
        root.setSpacing(DIALOG_SPACING)

        self.title_label = QLabel(title, parent=self)
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet(DIALOG_TITLE_STYLE)
        root.addWidget(self.title_label)

        # ── when it was recorded (the line under the title) ────────────
        self.meta_label = QLabel(self._meta_text(), parent=self)
        self.meta_label.setWordWrap(True)
        self.meta_label.setStyleSheet(PANEL_HELP_STYLE)
        self.meta_label.setHidden(not self.meta_label.text())
        root.addWidget(self.meta_label)

        # ── the listing ────────────────────────────────────────────────
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setStyleSheet("QScrollArea { background: transparent; }")
        mark_dialog_wrap(self.scroll.viewport())
        body = mark_dialog_wrap(QWidget(self.scroll))
        self._body_layout = QVBoxLayout(body)
        self._body_layout.setContentsMargins(0, 0, 6, 0)
        self._body_layout.setSpacing(DIALOG_SPACING)
        self.raw_btn: Optional[QPushButton] = None
        self.raw_edit: Optional[QPlainTextEdit] = None
        self._build_listing(body)
        self._build_raw_fold(body)
        self._body_layout.addStretch(1)
        self.scroll.setWidget(body)
        root.addWidget(self.scroll, 1)
        self._align_label_column()
        self._set_minimum_width()

        # ── the notes ──────────────────────────────────────────────────
        self.notes_group = make_dialog_group(self._t("notes"), self)
        notes_lay = QVBoxLayout(self.notes_group)
        notes_lay.setContentsMargins(8, 4, 8, 6)
        self.notes_edit = QPlainTextEdit(self.notes_group)
        self.notes_edit.setPlaceholderText(self._t("notes_hint"))
        self.notes_edit.setFixedHeight(64)
        notes = self._block.get("notes")
        self.notes_edit.setPlainText("" if notes is None else str(notes))
        notes_lay.addWidget(self.notes_edit)
        root.addWidget(self.notes_group)

        # ── the reason Save is grey, and the save result: on screen ────
        self.reason_label = QLabel(self._t("locked"), parent=self)
        self.reason_label.setWordWrap(True)
        self.reason_label.setStyleSheet(PANEL_HELP_STYLE)
        root.addWidget(self.reason_label)
        self.status_label = QLabel("", parent=self)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(PANEL_HELP_STYLE)
        self.status_label.hide()
        root.addWidget(self.status_label)

        # ── the buttons ────────────────────────────────────────────────
        row = QHBoxLayout()
        row.addStretch(1)
        self.close_btn = QPushButton(self._t("close"), self)
        self.close_btn.setStyleSheet(_DIALOG_BTN_CANCEL)
        self.close_btn.clicked.connect(self.close)
        self.save_btn = QPushButton(self._t("save"), self)
        # the family's confirm (its greyed look included)
        self.save_btn.setStyleSheet(_DIALOG_BTN_CONFIRM)
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(self._on_save_clicked)
        row.addWidget(self.close_btn)
        row.addWidget(self.save_btn)
        root.addLayout(row)

        self.set_locked(locked)
        self._fit()

    # ── words ──────────────────────────────────────────────────────────
    def _t(self, key: str) -> str:
        value = self._texts.get(key, "")
        return value if isinstance(value, str) else ""

    def _meta_text(self) -> str:
        """The line under the title: when the record was made, and that it
        was added later when it was."""
        if not self._block:
            return ""
        if self._block.get(BACKFILLED_KEY) is True:
            # its time is when it was added, not when the patch was
            # predicted: no time is claimed
            return self._t("backfilled")
        empty = self._t("empty")
        when = local_time(self._block.get("recorded_at")) or empty
        return self._t("recorded_when").format(when=when)

    def _full_path(self, shown: str) -> str:
        """The full path of a recorded path: as it is when absolute, under
        the workspace when the record kept it relative."""
        text = str(shown)
        try:
            if os.path.isabs(text):
                return os.path.normpath(text)
            if self._workspace:
                return os.path.normpath(os.path.join(self._workspace, text))
        except (TypeError, ValueError):
            pass
        return text

    # ── the listing ────────────────────────────────────────────────────
    def _section(self, parent: QWidget, heading: str,
                 sub: Optional[str] = None
                 ) -> Tuple[QWidget, QFormLayout]:
        group = make_dialog_group(heading, parent)
        lay = QVBoxLayout(group)
        lay.setContentsMargins(8, 4, 8, 6)
        lay.setSpacing(4)
        if sub:
            sub_lbl = QLabel(sub, parent=group)
            sub_lbl.setWordWrap(True)
            sub_lbl.setStyleSheet(PANEL_HELP_STYLE)
            lay.addWidget(sub_lbl)
        holder = mark_dialog_wrap(QWidget(group))
        # a form, not a grid: a form gives a wrapped value the height it
        # needs at the width it is drawn at (a grid guesses, and leaves gaps)
        grid = QFormLayout(holder)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        grid.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        grid.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        grid.setLabelAlignment(Qt.AlignmentFlag.AlignLeft
                               | Qt.AlignmentFlag.AlignTop)
        lay.addWidget(holder)
        self._body_layout.addWidget(group)
        return holder, grid

    def _value_widget(self, holder: QWidget, value: str,
                      row_kind: str) -> QWidget:
        if row_kind == ROW_PATH:
            pv = _PathValue(value, self._full_path(value),
                            button=self._t("copy_path"),
                            tip=self._t("copy_path_tip"),
                            on_copied=self._on_path_copied, parent=holder)
            self.path_values.append(pv)
            return pv
        if any(len(tok) > LONG_RUN for tok in value.split()):
            v = _ElidedLabel(value, holder)
        else:
            v = QLabel(value, parent=holder)
            v.setWordWrap(True)
            v.setMinimumWidth(VALUE_MIN_W)
            v.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse)
            v.setToolTip(value)
        v.setStyleSheet(_VALUE_STYLE)
        v.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        return v

    def _rows(self, holder: QWidget, grid: QFormLayout, section: str,
              rows) -> None:
        for key, label, value, row_kind in rows:
            k = QLabel(label, parent=holder)
            k.setWordWrap(True)
            k.setStyleSheet(_KEY_STYLE)
            k.setAlignment(Qt.AlignmentFlag.AlignTop
                           | Qt.AlignmentFlag.AlignLeft)
            self._key_labels.append(k)
            field = self._value_widget(holder, value, row_kind)
            if row_kind == ROW_PATH:
                # a path row is as tall as its button: its label is too,
                # centred, so it sits on the path's line
                k.setAlignment(Qt.AlignmentFlag.AlignLeft
                               | Qt.AlignmentFlag.AlignVCenter)
                k.setMinimumHeight(field.sizeHint().height())
            grid.addRow(k, field)
            self._shown.append((section, key, value))

    def _build_listing(self, body: QWidget) -> None:
        empty = self._t("empty")
        views = self._block.get("views")
        if not isinstance(views, dict):
            views = None
        if not self._block or views is None:
            note = QLabel(self._t("no_block"), parent=body)
            note.setWordWrap(True)
            note.setStyleSheet(PANEL_HELP_STYLE)
            self._body_layout.addWidget(note)
        if views is not None:
            order = [n for n in VIEW_NAMES if n in views] + \
                [n for n in views if n not in VIEW_NAMES]
            for name in VIEW_NAMES:
                if name not in views:
                    order.append(name)
            for name in order:
                view = views.get(name)
                heading = self._t(name) or humanise_key(str(name))
                if not isinstance(view, dict):
                    self._section(body, heading, self._t("view_missing"))
                    continue
                if name == "axial" and _same_known_model(
                        views.get("lateral"), view):
                    self._section(body, heading, self._t("same_as_lateral"))
                    continue
                holder, grid = self._section(body, heading)
                self._rows(holder, grid, str(name),
                           view_rows(view, empty=empty))
        rest = record_rows(self._block, empty=empty)
        if rest:
            holder, grid = self._section(body, self._t("record"))
            self._rows(holder, grid, "record", rest)

    def _build_raw_fold(self, body: QWidget) -> None:
        """The record exactly as saved, folded away at the foot of the
        listing (nothing recorded is out of reach)."""
        if not self._block:
            return
        wrap = mark_dialog_wrap(QWidget(body))
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        self.raw_btn = QPushButton(self._t("raw_show"), wrap)
        self.raw_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        self.raw_btn.setToolTip(self._t("raw_tip"))
        self.raw_btn.setCheckable(True)
        self.raw_btn.toggled.connect(self._on_raw_toggled)
        btn_row.addWidget(self.raw_btn)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)
        self.raw_edit = QPlainTextEdit(wrap)
        self.raw_edit.setReadOnly(True)
        self.raw_edit.setStyleSheet(_RAW_STYLE)
        self.raw_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.raw_edit.setFixedHeight(RAW_H)
        try:
            raw = json.dumps(self._block, indent=2, ensure_ascii=False,
                             default=str)
        except (TypeError, ValueError):
            raw = str(self._block)
        self.raw_edit.setPlainText(raw)
        self.raw_edit.hide()
        lay.addWidget(self.raw_edit)
        self._body_layout.addWidget(wrap)

    def _on_raw_toggled(self, shown: bool) -> None:
        if self.raw_edit is None or self.raw_btn is None:
            return
        self.raw_edit.setVisible(bool(shown))
        self.raw_btn.setText(self._t("raw_hide" if shown else "raw_show"))
        if shown:
            self.scroll.ensureWidgetVisible(self.raw_edit)

    def _align_label_column(self) -> None:
        """Every box's labels one width (the longest label's, at most
        ``LABEL_MAX_W``), so the values line up from box to box."""
        if not self._key_labels:
            return
        advances = []
        for k in self._key_labels:
            k.ensurePolished()
            advances.append(k.fontMetrics().horizontalAdvance(k.text()))
        width = min(max(advances) + 4, LABEL_MAX_W)
        for k, adv in zip(self._key_labels, advances):
            k.setFixedWidth(width)
            # one line unless it cannot fit: a wrapped label guesses its
            # height and sits off its value's line
            k.setWordWrap(adv + 4 > width)

    def _set_minimum_width(self) -> None:
        """Never narrower than ``MIN_W``, nor than the listing's own
        minimum (the label column, a path with its Copy path button): the
        window cannot be dragged so narrow that the listing is cut."""
        body = self.scroll.widget()
        if body is None:
            return
        bar = self.scroll.verticalScrollBar().sizeHint().width()
        need = (body.minimumSizeHint().width() + DIALOG_MARGINS[0]
                + DIALOG_MARGINS[2] + bar + 2)
        self.setMinimumWidth(max(MIN_W, need))

    def showEvent(self, event):      # noqa: N802 -- Qt
        # measured again once shown: the dialog's sheet sets the labels'
        # font, and only a shown widget is sure to draw in it
        super().showEvent(event)
        if not getattr(self, "_aligned_on_show", False):
            self._aligned_on_show = True
            self._align_label_column()
            self._set_minimum_width()

    def shown_items(self) -> List[Tuple[str, str, str]]:
        """``[(section, record key, shown value)]`` as listed (for tests and
        the driver); the key is the record's own (never on screen)."""
        return list(self._shown)

    def _on_path_copied(self, _path: str) -> None:
        self._show_status(self._t("path_copied"), failed=False)

    # ── the lock ───────────────────────────────────────────────────────
    def set_locked(self, locked: bool) -> None:
        """Save greyed, with its reason on screen, while *locked*."""
        locked = bool(locked)
        self.save_btn.setEnabled(not locked)
        self.reason_label.setHidden(not locked)

    # ── Save ───────────────────────────────────────────────────────────
    def _on_save_clicked(self) -> None:
        if not self.save_btn.isEnabled():
            return
        notes = self.notes_edit.toPlainText()
        try:
            answer = self._on_save(notes)
        except Exception as exc:      # noqa: BLE001
            print(f"[PROVENANCE] notes save raised: {type(exc).__name__}: "
                  f"{exc}")
            answer = False
        if answer is None or answer is True:
            self._show_status(self._t("saved"), failed=False)
        elif isinstance(answer, str) and answer:
            self._show_status(answer, failed=True)
        else:
            self._show_status(self._t("save_failed"), failed=True)

    def _show_status(self, text: str, *, failed: bool) -> None:
        self.status_label.setStyleSheet(
            PANEL_ERROR_STYLE if failed else PANEL_HELP_STYLE)
        self.status_label.setText(text)
        self.status_label.show()

    # ── size ───────────────────────────────────────────────────────────
    def _fit(self) -> None:
        """Open ``PREF_W`` wide and as tall as the listing needs at that
        width (wrapped values measured at the width they are drawn at), at
        most ``MAX_H``."""
        hint = self.sizeHint()
        width = min(max(MIN_W, PREF_W, hint.width()), MAX_W)
        body = self.scroll.widget()
        want_h = hint.height()
        if body is not None:
            # the listing's width: the window's, less the margins, the
            # body's own right margin and the scroll bar's room
            inner = width - DIALOG_MARGINS[0] - DIALOG_MARGINS[2] - 12
            body_h = body.heightForWidth(inner)
            if body_h < 0:
                body_h = body.sizeHint().height()
            want_h += body_h - self.scroll.sizeHint().height() + 4
        self.resize(width, min(max(want_h, 200), MAX_H))
