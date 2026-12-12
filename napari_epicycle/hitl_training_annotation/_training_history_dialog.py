"""The Training History window: every round of a Step 2 run, per view.

Pulls per-round data via ``_training_history.read_full_history`` and shows
each view (lateral, axial) in its own box: the rounds as two parallel
lifelines (pairs + model) and, under them, the shown round as labelled
rows.  The pairs line is always continuous (pairs accumulate); the model
line breaks where a round did not continue the previous round's model
(``init_mode != "inherited"``).

The window is in the settings-dialog family look in Step 2's accent: a
fixed title row (with its ``?``), the two boxes scrolling between it and a
fixed button row, sized to show everything when the screen has the room.

* Before any dot is clicked a box shows its latest round; a click on a dot
  shows that round.  A click in the view you train also hands the round to
  ``use_config_callback`` (its settings fill Training setup); a click in
  the other view only shows it.
* A time is shown in the computer's local time; a fact the round's
  manifest does not hold reads "not recorded"; the manifest's path has a
  Copy path button.
* Non-modal; the window deletes itself on close (the controller treats a
  deleted window as closed).  Every widget is parented; no lambda slot.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Tuple

from qtpy.QtCore import QSize, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QFont, QPainter, QPen
from qtpy.QtWidgets import (
    QDialog, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from napari_epicycle.ui_shell._dialog_kit import (
    ICON_SIZE, MiddleElidedLabel, PathValue, dialog_icon,
    fit_scroll_dialog, keep_on_screen, local_time, make_scroll_body,
)
from napari_epicycle.ui_shell.theme import (
    _DIALOG_BTN_CANCEL,
    DIALOG_LABEL_STYLE,
    DIALOG_MARGINS,
    DIALOG_NOT_RECORDED_STYLE,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    PANEL_HELP_COLOR,
    PANEL_HELP_STYLE,
    PANEL_ROW_LABEL_COLOR,
    PANEL_ROW_LABEL_STYLE,
    SECONDARY_BTN_STYLE,
    STEP2_ACCENT,
    dialog_window_sheet,
    make_dialog_group,
    mark_dialog_wrap,
)

from ._training_history import (
    RoundHistoryEntry, read_full_history, has_continuous_lineage_from_prior,
)


from .ui._step2_text import (  # the window's words
    HISTORY_TITLE as TITLE,
    HISTORY_SUBTITLE as SUBTITLE,
    HISTORY_LATERAL as LATERAL,
    HISTORY_AXIAL as AXIAL,
    HISTORY_ACTIVE_LINE as ACTIVE_LINE,
    HISTORY_INACTIVE_LINE as INACTIVE_LINE,
    HISTORY_LATEST_HINT as LATEST_HINT,
    HISTORY_INACTIVE_CLICK_NOTE as INACTIVE_CLICK_NOTE,
    HISTORY_NO_ROUNDS as NO_ROUNDS,
    HISTORY_ROW_ROUND as ROW_ROUND,
    HISTORY_ROW_STARTED_FROM as ROW_STARTED_FROM,
    HISTORY_ROW_CHANNELS as ROW_CHANNELS,
    HISTORY_ROW_PAIRS as ROW_PAIRS,
    HISTORY_ROW_EPOCHS as ROW_EPOCHS,
    HISTORY_ROW_FINISHED as ROW_FINISHED,
    HISTORY_ROW_DURATION as ROW_DURATION,
    HISTORY_ROW_CELLPOSE as ROW_CELLPOSE,
    HISTORY_ROW_WEIGHTS as ROW_WEIGHTS,
    HISTORY_ROW_MANIFEST as ROW_MANIFEST,
    HISTORY_NOT_RECORDED as NOT_RECORDED,
    HISTORY_COPY_PATH as COPY_PATH,
    HISTORY_COPY_PATH_TIP as COPY_PATH_TIP,
    HISTORY_ROUND_VALUE as ROUND_VALUE,
    HISTORY_ROUND_VALUE_LATEST as ROUND_VALUE_LATEST,
    HISTORY_STARTED_FROM as STARTED_FROM,
    HISTORY_DURATION_H as DURATION_H,
    HISTORY_DURATION_M as DURATION_M,
    HISTORY_DURATION_S as DURATION_S,
    HISTORY_CHANNEL_JOIN as CHANNEL_JOIN,
    HISTORY_TIP_ROUND as TIP_ROUND,
    HISTORY_TIP_PAIRS as TIP_PAIRS,
    HISTORY_TIP_EPOCHS as TIP_EPOCHS,
    HISTORY_TIP_FINISHED as TIP_FINISHED,
    HISTORY_TL_ROUND as TL_ROUND,
    HISTORY_TL_DATA as TL_DATA,
    HISTORY_TL_MODEL as TL_MODEL,
    HISTORY_TL_PAIRS as TL_PAIRS,
    HISTORY_REFRESH as REFRESH,
    HISTORY_CLOSE as CLOSE,
)


#: the narrowest the window opens (the timeline's room, the label column
#: and a path with its Copy path button)
PREF_W = 600
#: the smallest height the window is ever sized to
MIN_FIT_H = 360


# ---------------------------------------------------------------------------
# Pure-Python rendering helpers (unit-testable without Qt instantiation)
# ---------------------------------------------------------------------------

def _base_name(path: Optional[str]) -> str:
    """The file or folder name at the end of *path* ("" for none)."""
    if not path:
        return ""
    text = str(path)
    if "/" in text or "\\" in text:
        return os.path.basename(text.rstrip("/\\"))
    return text


def format_round_summary(entry: RoundHistoryEntry) -> str:
    """One-line text summary of a round (its raw words: ``round_NN``, the
    init mode, the channels, pairs, epochs and the finish time in local
    time)."""
    parts = [f"round_{entry.round_idx:02d}"]
    init_disp = entry.init_mode
    if entry.init_path:
        path_str = _base_name(entry.init_path)
        init_disp = (f"{entry.init_mode}: {path_str}"
                     if entry.init_mode != "inherited"
                     else f"inherited ({path_str})")
    parts.append(init_disp)
    parts.append(f"ch{entry.channels_used}")
    parts.append(f"{entry.n_train_pairs} pairs")
    parts.append(f"ep={entry.n_epochs}")
    when = local_time(entry.finished_at)
    if when:
        parts.append(when)
    return "  ·  ".join(parts)


def format_history_for_bucket(
    entries: List[RoundHistoryEntry], bucket: str,
) -> str:
    """A bucket's history as a multi-line text block (one
    ``format_round_summary`` line per round; a round that did not continue
    the previous model is marked "reset")."""
    if not entries:
        return f"({bucket}: no training rounds yet)"
    lineage = has_continuous_lineage_from_prior(entries)
    lines: List[str] = []
    for idx, entry in enumerate(entries):
        line = format_round_summary(entry)
        if idx > 0 and not lineage[idx]:
            line = "reset: " + line
        lines.append(line)
    return "\n".join(lines)


def started_from_text(entry: RoundHistoryEntry) -> Optional[str]:
    """How the round started, in plain words, or None when the manifest
    names a start this window has no words for and no starting model."""
    mode = str(entry.init_mode or "")
    name = _base_name(entry.init_path) or _base_name(entry.init_combo_text)
    template = STARTED_FROM.get(mode)
    if template is None:
        if not mode:
            return None
        return f"{mode}: {name}" if name else mode
    if "{name}" in template:
        return template.format(name=name or NOT_RECORDED)
    return template


def duration_text(seconds) -> Optional[str]:
    """A duration in plain hours / minutes / seconds, or None for none."""
    try:
        total = int(round(float(seconds)))
    except (TypeError, ValueError):
        return None
    if total <= 0:
        return None
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return DURATION_H.format(h=hours, m=minutes)
    if minutes:
        return DURATION_M.format(m=minutes, s=secs)
    return DURATION_S.format(s=secs)


def round_rows(entry: RoundHistoryEntry, *, latest: bool = False
               ) -> List[Tuple[str, Optional[str]]]:
    """The shown round as ``[(row label, value or None)]``; None is a fact
    the manifest does not hold ("not recorded").  The manifest row's value
    is its full path."""
    channels = [str(c) for c in (entry.channels_used or []) if str(c)]
    return [
        (ROW_ROUND, (ROUND_VALUE_LATEST if latest else ROUND_VALUE).format(
            n=entry.round_idx)),
        (ROW_STARTED_FROM, started_from_text(entry)),
        (ROW_CHANNELS, CHANNEL_JOIN.join(channels) if channels else None),
        # a round trains on at least one pair for at least one epoch: a 0
        # is the reader's default for a missing key
        (ROW_PAIRS, str(entry.n_train_pairs) if entry.n_train_pairs > 0
         else None),
        (ROW_EPOCHS, str(entry.n_epochs) if entry.n_epochs > 0 else None),
        (ROW_FINISHED, local_time(entry.finished_at)),
        (ROW_DURATION, duration_text(entry.duration_seconds)),
        (ROW_CELLPOSE, entry.cellpose_version or None),
        (ROW_WEIGHTS, entry.weights_filename or None),
        (ROW_MANIFEST, entry.manifest_path or None),
    ]


def round_tooltip(entry: RoundHistoryEntry) -> str:
    """A dot's hover text in plain words: the round, its start, channels,
    pairs, epochs and finish time (a missing fact left out)."""
    lines = [TIP_ROUND.format(n=entry.round_idx)]
    start = started_from_text(entry)
    if start:
        lines.append(start)
    channels = [str(c) for c in (entry.channels_used or []) if str(c)]
    if channels:
        lines.append(CHANNEL_JOIN.join(channels))
    counts = []
    if entry.n_train_pairs > 0:
        counts.append(TIP_PAIRS.format(n=entry.n_train_pairs))
    if entry.n_epochs > 0:
        counts.append(TIP_EPOCHS.format(n=entry.n_epochs))
    if counts:
        lines.append(CHANNEL_JOIN.join(counts))
    when = local_time(entry.finished_at)
    if when:
        lines.append(TIP_FINISHED.format(when=when))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The parallel-line timeline
# ---------------------------------------------------------------------------

class _TimelineWidget(QWidget):
    """Custom-painted parallel-line timeline for one bucket.

    Layout (height ``HEIGHT``):

        Round:    00      01      02      03

        Data:     ●───────●───────●───────●     (always solid)
        Model:    ●───────●       ○───────●     (broken on init != inherited)

    The shown round is ringed.  Emits ``round_clicked(int)`` when the user
    clicks a dot.  Colours from the Step 2 accent and the theme's greys;
    type at the dialog's sizes.
    """
    round_clicked = Signal(int)

    # Layout constants
    LEFT_PADDING = 64           # room for the "Data:" / "Model:" labels
    RIGHT_PADDING = 28
    TOP_PADDING = 18            # room for the round-number axis
    DOT_RADIUS = 6
    DATA_LINE_Y_OFFSET = 25     # below the top padding
    MODEL_LINE_Y_OFFSET = 60
    HEIGHT = 112
    LABEL_PX = 11
    SMALL_PX = 10
    #: the widest a label under a dot is drawn (elided beyond)
    UNDER_W = 96

    # Colours (theme tokens)
    ACCENT = QColor(STEP2_ACCENT)
    TEXT = QColor(PANEL_ROW_LABEL_COLOR)
    LABEL_TEXT = QColor(PANEL_HELP_COLOR)

    def __init__(self, entries: List[RoundHistoryEntry], parent=None):
        super().__init__(parent)
        self._entries = list(entries)
        self._lineage = has_continuous_lineage_from_prior(self._entries)
        self._selected: Optional[int] = None
        self.setMinimumHeight(self.HEIGHT)
        self.setMinimumWidth(320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)

    def sizeHint(self):                       # noqa: N802 -- Qt
        return QSize(360, self.HEIGHT)

    def minimumSizeHint(self):                # noqa: N802 -- Qt
        return QSize(320, self.HEIGHT)

    def set_entries(self, entries: List[RoundHistoryEntry]) -> None:
        self._entries = list(entries)
        self._lineage = has_continuous_lineage_from_prior(self._entries)
        if self._selected is not None and not any(
                e.round_idx == self._selected for e in self._entries):
            self._selected = None
        self.update()

    def set_selected(self, round_idx: Optional[int]) -> None:
        """Ring the dots of round *round_idx* (None: no ring)."""
        self._selected = round_idx
        self.update()

    def selected(self) -> Optional[int]:
        return self._selected

    # ------------------------------------------------------------------
    # Geometry helpers (testable separately from paintEvent)
    # ------------------------------------------------------------------

    def _dot_x(self, idx: int) -> int:
        """X-pixel center of the dot for round at index ``idx``."""
        if not self._entries:
            return self.LEFT_PADDING
        usable_w = max(1, self.width() - self.LEFT_PADDING - self.RIGHT_PADDING)
        if len(self._entries) == 1:
            return self.LEFT_PADDING + usable_w // 2
        step = usable_w / max(1, len(self._entries) - 1)
        return int(self.LEFT_PADDING + idx * step)

    def _hit_test(self, mouse_x: int, mouse_y: int) -> int:
        """Return the index of the round the mouse is over (by hit-test
        radius), or -1 if no dot was hit."""
        data_y = self.TOP_PADDING + self.DATA_LINE_Y_OFFSET
        model_y = self.TOP_PADDING + self.MODEL_LINE_Y_OFFSET
        for i in range(len(self._entries)):
            dx = self._dot_x(i)
            if abs(mouse_x - dx) > self.DOT_RADIUS + 2:
                continue
            for dy in (data_y, model_y):
                if abs(mouse_y - dy) <= self.DOT_RADIUS + 2:
                    return i
        return -1

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def _font(self, px: int) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(px)
        font.setBold(False)
        return font

    def _centred_text(self, painter: QPainter, cx: int, baseline: int,
                      text: str, width: int) -> None:
        metrics = painter.fontMetrics()
        shown = metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, width)
        w = metrics.horizontalAdvance(shown)
        x = int(cx - w / 2)
        x = max(0, min(x, self.width() - w))
        painter.drawText(x, baseline, shown)

    def paintEvent(self, _event):             # noqa: N802 -- Qt
        painter = QPainter(self)
        try:
            self._paint(painter)
        finally:
            painter.end()

    def _paint(self, painter: QPainter) -> None:
        if not self._entries:
            painter.setFont(self._font(self.LABEL_PX))
            painter.setPen(self.LABEL_TEXT)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             NO_ROUNDS)
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        data_y = self.TOP_PADDING + self.DATA_LINE_Y_OFFSET
        model_y = self.TOP_PADDING + self.MODEL_LINE_Y_OFFSET
        n = len(self._entries)
        gap = self.UNDER_W if n < 2 else max(
            24, min(self.UNDER_W, self._dot_x(1) - self._dot_x(0) - 6))

        # Row labels.
        painter.setFont(self._font(self.LABEL_PX))
        half = painter.fontMetrics().ascent() // 2 - 1
        painter.setPen(self.LABEL_TEXT)
        painter.drawText(0, self.TOP_PADDING - 2, TL_ROUND)
        painter.drawText(0, data_y + half, TL_DATA)
        painter.drawText(0, model_y + half, TL_MODEL)

        # Round numbers along the top.
        painter.setPen(self.TEXT)
        for i, entry in enumerate(self._entries):
            self._centred_text(painter, self._dot_x(i), self.TOP_PADDING - 2,
                               ROUND_VALUE.format(n=entry.round_idx), gap)

        # Data lifeline -- always continuous.
        painter.setPen(QPen(self.ACCENT, 2))
        for i in range(n - 1):
            x1 = self._dot_x(i) + self.DOT_RADIUS
            x2 = self._dot_x(i + 1) - self.DOT_RADIUS
            painter.drawLine(x1, data_y, x2, data_y)

        # Model lifeline -- broken where lineage[i] is False (i > 0).
        for i in range(1, n):
            if not self._lineage[i]:
                continue
            x1 = self._dot_x(i - 1) + self.DOT_RADIUS
            x2 = self._dot_x(i) - self.DOT_RADIUS
            painter.drawLine(x1, model_y, x2, model_y)

        # Dots -- data row (filled).
        painter.setPen(QPen(self.ACCENT, 1))
        painter.setBrush(self.ACCENT)
        for i in range(n):
            painter.drawEllipse(
                self._dot_x(i) - self.DOT_RADIUS, data_y - self.DOT_RADIUS,
                self.DOT_RADIUS * 2, self.DOT_RADIUS * 2,
            )

        # Dots -- model row: filled when the round continued the previous
        # model, hollow where a new model line starts.
        for i in range(n):
            painter.setPen(QPen(self.ACCENT, 2))
            if i > 0 and not self._lineage[i]:
                painter.setBrush(Qt.BrushStyle.NoBrush)
            else:
                painter.setBrush(self.ACCENT)
            painter.drawEllipse(
                self._dot_x(i) - self.DOT_RADIUS, model_y - self.DOT_RADIUS,
                self.DOT_RADIUS * 2, self.DOT_RADIUS * 2,
            )

        # The shown round: a ring round both of its dots.
        if self._selected is not None:
            ring = self.DOT_RADIUS + 3
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(self.TEXT, 1))
            for i, entry in enumerate(self._entries):
                if entry.round_idx != self._selected:
                    continue
                for y in (data_y, model_y):
                    painter.drawEllipse(self._dot_x(i) - ring, y - ring,
                                        ring * 2, ring * 2)

        # Pair counts under the data dots; the start under a model dot
        # where a model line starts.
        painter.setFont(self._font(self.SMALL_PX))
        painter.setPen(self.LABEL_TEXT)
        under = painter.fontMetrics().ascent() + self.DOT_RADIUS + 3
        for i, entry in enumerate(self._entries):
            self._centred_text(painter, self._dot_x(i), data_y + under,
                               TL_PAIRS.format(n=entry.n_train_pairs), gap)
        for i, entry in enumerate(self._entries):
            if i == 0 or not self._lineage[i]:
                label = _base_name(entry.init_path) or entry.init_mode
                self._centred_text(painter, self._dot_x(i), model_y + under,
                                   label, gap)

    def mouseMoveEvent(self, event):          # noqa: N802 -- Qt
        idx = self._hit_test(event.x(), event.y())
        if idx >= 0:
            self.setToolTip(round_tooltip(self._entries[idx]))
        else:
            self.setToolTip("")
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):         # noqa: N802 -- Qt
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_test(event.x(), event.y())
            if idx >= 0:
                self.round_clicked.emit(self._entries[idx].round_idx)
        super().mousePressEvent(event)


# ---------------------------------------------------------------------------
# The shown round: labelled rows
# ---------------------------------------------------------------------------

def _icon_label(icon_name: str, color: str, parent: QWidget) -> QLabel:
    """A small icon in a label (empty when qtawesome has no icon)."""
    lbl = QLabel(parent)
    icon = dialog_icon(icon_name, color)
    if icon is not None:
        lbl.setPixmap(icon.pixmap(ICON_SIZE, ICON_SIZE))
    lbl.setFixedWidth(ICON_SIZE + 2)
    lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter
                     | Qt.AlignmentFlag.AlignTop)
    return lbl


class _IconLine(QWidget):
    """A help line with a small icon before it (the view's state, the
    shown-only note)."""

    def __init__(self, icon_name: str, color: str, parent: QWidget):
        super().__init__(parent)
        mark_dialog_wrap(self)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.icon = _icon_label(icon_name, color, self)
        lay.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignTop)
        self.label = QLabel("", self)
        self.label.setWordWrap(True)
        self.label.setStyleSheet(PANEL_HELP_STYLE)
        lay.addWidget(self.label, 1)

    def set_line(self, icon_name: str, color: str, text: str) -> None:
        icon = dialog_icon(icon_name, color)
        if icon is not None:
            self.icon.setPixmap(icon.pixmap(ICON_SIZE, ICON_SIZE))
        self.label.setText(text)

    def text(self) -> str:
        return self.label.text()


class _RoundDetail(QWidget):
    """Under a box's timeline: the shown round as labelled rows (a key
    column, a value column), the manifest's path with Copy path, a missing
    fact "not recorded"; or "(no rounds yet)"; and the shown-only note of a
    click in the view you do not train."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        mark_dialog_wrap(self)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(4)
        self.hint_label = QLabel("", self)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(PANEL_HELP_STYLE)
        self._lay.addWidget(self.hint_label)
        self._holder: Optional[QWidget] = None
        self._rows: List[Tuple[str, Optional[str]]] = []
        self.path_value: Optional[PathValue] = None
        self.note = _IconLine("fa5s.info-circle", PANEL_HELP_COLOR, self)
        self.note.hide()
        self._lay.addWidget(self.note)

    # -- what is shown --------------------------------------------------
    def rows(self) -> List[Tuple[str, Optional[str]]]:
        """The shown ``[(row label, value or None)]`` (for tests)."""
        return list(self._rows)

    def text(self) -> str:
        """Everything the area shows, one line per row (for tests)."""
        lines = [self.hint_label.text()] if not self.hint_label.isHidden() \
            else []
        lines += [f"{k}: {v if v is not None else NOT_RECORDED}"
                  for k, v in self._rows]
        if not self.note.isHidden():
            lines.append(self.note.text())
        return "\n".join(line for line in lines if line)

    def _drop_rows(self) -> None:
        if self._holder is not None:
            self._lay.removeWidget(self._holder)
            self._holder.hide()
            self._holder.setParent(None)
            self._holder.deleteLater()
            self._holder = None
        self._rows = []
        self.path_value = None

    def show_empty(self) -> None:
        self._drop_rows()
        self.hint_label.setText(NO_ROUNDS)
        self.hint_label.show()
        self.note.hide()

    def show_entry(self, entry: RoundHistoryEntry, *, latest: bool,
                   hint: str = "") -> None:
        self._drop_rows()
        self.hint_label.setText(hint)
        self.hint_label.setVisible(bool(hint))
        self.note.hide()
        holder = mark_dialog_wrap(QWidget(self))
        form = QFormLayout(holder)
        form.setContentsMargins(0, 2, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(4)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
        form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft
                               | Qt.AlignmentFlag.AlignVCenter)
        self._rows = round_rows(entry, latest=latest)
        for label, value in self._rows:
            key = QLabel(label, holder)
            key.setStyleSheet(PANEL_ROW_LABEL_STYLE)
            if label == ROW_MANIFEST and value is not None:
                field = PathValue(value, value, button=COPY_PATH,
                                  tip=COPY_PATH_TIP, parent=holder)
                self.path_value = field
                key.setMinimumHeight(field.sizeHint().height())
            else:
                field = MiddleElidedLabel(
                    value if value is not None else NOT_RECORDED, holder)
                field.setStyleSheet(DIALOG_LABEL_STYLE if value is not None
                                    else DIALOG_NOT_RECORDED_STYLE)
            form.addRow(key, field)
        self._holder = holder
        self._lay.insertWidget(1, holder)

    def show_note(self, text: str) -> None:
        self.note.label.setText(text)
        self.note.show()

    def hide_note(self) -> None:
        self.note.hide()


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------

class TrainingHistoryDialog(QDialog):
    """Non-modal window showing training history per bucket.

    Layout:
        title row (title + ?)                       fixed
        subtitle                                    scrolls
        ┌─ Lateral ──────────┐
        │  state line         │
        │  timeline           │                     scrolls
        │  the shown round    │
        └─────────────────────┘
        ┌─ Axial ────────────┐  (the same)
        [Refresh]          [Close]                  fixed
    """

    def __init__(
        self,
        *,
        workspace,
        run_id: str,
        display_name: Optional[str] = None,
        use_config_callback: Optional[Callable[[RoundHistoryEntry], None]] = None,
        active_bucket_callback: Optional[Callable[[], str]] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._workspace = workspace
        self._run_id = run_id
        self._display_name = display_name or run_id
        self._use_config_callback = use_config_callback
        # A click applies a round's config only for the bucket matching the
        # current view target; a click in the other bucket only shows the
        # round (read-only inspection).
        self._active_bucket_callback = active_bucket_callback
        self._lateral_entries: List[RoundHistoryEntry] = []
        self._axial_entries: List[RoundHistoryEntry] = []
        #: the round each box shows after a click, and the run it belongs
        #: to (a Refresh keeps it; another run shows the latest again)
        self._shown: Dict[str, Optional[int]] = {"lateral": None,
                                                 "axial": None}
        self._shown_run: Optional[str] = None
        self._note_bucket = "axial"
        self._fitted = False

        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setWindowTitle(TITLE.format(name=self._display_name))
        self.setStyleSheet(dialog_window_sheet(STEP2_ACCENT))

        self._build_ui()
        self.refresh()
        self._set_minimum_width()

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def _build_bucket(self, body: QWidget, title: str, bucket: str):
        group = make_dialog_group(title, body)
        lay = QVBoxLayout(group)
        lay.setContentsMargins(8, 4, 8, 6)
        lay.setSpacing(4)
        state = _IconLine("fa5s.check-circle", STEP2_ACCENT, group)
        state.hide()
        lay.addWidget(state)
        timeline = _TimelineWidget([], parent=group)
        lay.addWidget(timeline)
        detail = _RoundDetail(group)
        lay.addWidget(detail)
        return group, state, timeline, detail

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(*DIALOG_MARGINS)
        root.setSpacing(DIALOG_SPACING)

        self._title_label = QLabel(TITLE.format(name=self._display_name),
                                   parent=self)
        self._title_label.setStyleSheet(DIALOG_TITLE_STYLE)
        # the window's ``?`` on its title row (its guide's how-to)
        from ._step2_help import title_row_with_help
        _title_row, self.help_btn = title_row_with_help(
            self, self._title_label, "training_history")
        root.addLayout(_title_row)

        self._scroll, body, body_lay = make_scroll_body(self)
        self._body = body
        # the subtitle opens the scrolling form: a wrapped line is measured
        # at the width it is drawn at only inside the form
        self._subtitle = QLabel(SUBTITLE, parent=body)
        self._subtitle.setWordWrap(True)
        self._subtitle.setStyleSheet(PANEL_HELP_STYLE)
        body_lay.addWidget(self._subtitle)
        (self._lateral_group, self._lateral_state, self._lateral_timeline,
         self._lateral_detail) = self._build_bucket(body, LATERAL, "lateral")
        self._lateral_timeline.round_clicked.connect(
            self._on_lateral_round_clicked)
        body_lay.addWidget(self._lateral_group)
        (self._axial_group, self._axial_state, self._axial_timeline,
         self._axial_detail) = self._build_bucket(body, AXIAL, "axial")
        self._axial_timeline.round_clicked.connect(
            self._on_axial_round_clicked)
        body_lay.addWidget(self._axial_group)
        body_lay.addStretch(1)
        root.addWidget(self._scroll, 1)

        # Bottom buttons: Refresh is a body action (left), Close the foot's
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        self._refresh_btn = QPushButton(REFRESH, parent=self)
        self._refresh_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        self._refresh_btn.setAutoDefault(False)
        self._refresh_btn.clicked.connect(self.refresh)
        btn_row.addWidget(self._refresh_btn)
        btn_row.addStretch(1)
        self._close_btn = QPushButton(CLOSE, parent=self)
        self._close_btn.setStyleSheet(_DIALOG_BTN_CANCEL)
        self._close_btn.clicked.connect(self.close)
        btn_row.addWidget(self._close_btn)
        root.addLayout(btn_row)

    # ------------------------------------------------------------------
    # Contents
    # ------------------------------------------------------------------

    def _parts(self, bucket: str):
        if bucket == "lateral":
            return (self._lateral_entries, self._lateral_state,
                    self._lateral_timeline, self._lateral_detail)
        return (self._axial_entries, self._axial_state,
                self._axial_timeline, self._axial_detail)

    def _show_round(self, bucket: str) -> None:
        """Fill *bucket*'s box: the clicked round when one is kept, else
        the latest; "(no rounds yet)" for none."""
        entries, _state, timeline, detail = self._parts(bucket)
        timeline.setVisible(bool(entries))
        if not entries:
            self._shown[bucket] = None
            timeline.set_selected(None)
            detail.show_empty()
            return
        wanted = self._shown.get(bucket)
        entry = next((e for e in entries if e.round_idx == wanted), None)
        hint = ""
        if entry is None:
            self._shown[bucket] = None
            entry = entries[-1]
            hint = LATEST_HINT
        timeline.set_selected(entry.round_idx)
        detail.show_entry(entry, latest=entry is entries[-1], hint=hint)

    def refresh(self):
        """Re-read manifests from disk and re-render both boxes (and the
        in-window title, which follows ``_display_name``)."""
        name = self._display_name or self._run_id
        self._title_label.setText(TITLE.format(name=name))
        if self._shown_run != self._run_id:
            self._shown = {"lateral": None, "axial": None}
            self._shown_run = self._run_id
        history = read_full_history(self._workspace, self._run_id)
        self._lateral_entries = history.get("lateral", [])
        self._axial_entries = history.get("axial", [])
        self._lateral_timeline.set_entries(self._lateral_entries)
        self._axial_timeline.set_entries(self._axial_entries)
        self._show_round("lateral")
        self._show_round("axial")
        # Which view a click copies from: a line at the top of each box,
        # only when the window was told the view you train.
        active_bucket = self._resolve_active_bucket()
        for bucket in ("lateral", "axial"):
            state = self._parts(bucket)[1]
            if active_bucket is None:
                state.hide()
            elif active_bucket == bucket:
                state.set_line("fa5s.check-circle", STEP2_ACCENT, ACTIVE_LINE)
                state.show()
            else:
                state.set_line("fa5s.eye", PANEL_HELP_COLOR, INACTIVE_LINE)
                state.show()
        if self._fitted and self.isVisible():
            self._refit(grow_only=True)

    def _on_lateral_round_clicked(self, round_idx: int) -> None:
        self._on_round_clicked("lateral", round_idx)

    def _on_axial_round_clicked(self, round_idx: int) -> None:
        self._on_round_clicked("axial", round_idx)

    def _on_round_clicked(self, bucket: str, round_idx: int):
        entries = self._lateral_entries if bucket == "lateral" else self._axial_entries
        entry = next((e for e in entries if e.round_idx == round_idx), None)
        if entry is None:
            return
        # Show the round -- read-only inspection, allowed for BOTH buckets
        # regardless of the active view target.
        self._shown[bucket] = round_idx
        self._show_round(bucket)
        detail = self._parts(bucket)[3]
        active_bucket = self._resolve_active_bucket()
        is_active = (active_bucket == bucket) or active_bucket is None
        if not is_active:
            detail.show_note(INACTIVE_CLICK_NOTE.format(
                active=active_bucket, bucket=bucket))
            if self.isVisible():
                # scrolled into view once the new rows are laid out
                self._note_bucket = bucket
                QTimer.singleShot(0, self._scroll_to_note)
        # The config callback fires ONLY when the clicked bucket matches
        # the current view target.
        if not is_active:
            return
        if self._use_config_callback is not None:
            try:
                self._use_config_callback(entry)
            except Exception as exc:
                print(f"[HISTORY-CALLBACK] use_config_callback failed: "
                      f"{type(exc).__name__}: {exc}")

    def _scroll_to_note(self) -> None:
        try:
            note = self._parts(self._note_bucket)[3].note
            if not note.isHidden():
                self._scroll.ensureWidgetVisible(note)
        except RuntimeError:      # closed (and deleted) before the timer
            pass

    def _resolve_active_bucket(self) -> Optional[str]:
        """Return the active bucket name via the callback, or None if no
        callback was wired (in which case all buckets are treated as
        active — backward-compat for callers that don't pass the param)."""
        cb = self._active_bucket_callback
        if cb is None:
            return None
        try:
            v = cb()
            return v if v in ("lateral", "axial") else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Size: the whole window when the screen has the room
    # ------------------------------------------------------------------

    def _set_minimum_width(self) -> None:
        """Never narrower than the form's own minimum (the timeline, the
        label column, a path with its Copy path button) or the title row."""
        bar = self._scroll.verticalScrollBar().sizeHint().width()
        body_min = self._body.minimumSizeHint().width()
        layout = self.layout()
        need = max(body_min + bar + 6,
                   layout.minimumSize().width()
                   - DIALOG_MARGINS[0] - DIALOG_MARGINS[2])
        self.setMinimumWidth(need + DIALOG_MARGINS[0] + DIALOG_MARGINS[2])

    def _refit(self, *, keep_width: bool = True,
               grow_only: bool = False) -> bool:
        grew = fit_scroll_dialog(self, self._scroll, self._body,
                                 min_height=MIN_FIT_H, keep_width=keep_width,
                                 grow_only=grow_only)
        keep_on_screen(self)
        return grew

    def showEvent(self, event):               # noqa: N802 -- Qt
        """Measure the window once it wears its final style, size it to its
        contents (at most the screen's free height less the frame) and keep
        it on the screen."""
        super().showEvent(event)
        if not self._fitted:
            self._fitted = True
            self._set_minimum_width()
            self.resize(max(self.minimumWidth(), PREF_W), self.height())
            self._refit(keep_width=True)
            # once more after the first paint: a window that opens on a
            # screen of another scale measures its words again there
            QTimer.singleShot(0, self._refit_after_show)

    def _refit_after_show(self) -> None:
        try:
            if self.isVisible():
                self._refit(keep_width=True, grow_only=True)
        except RuntimeError:      # closed (and deleted) before the timer
            pass


__all__ = [
    "TrainingHistoryDialog", "format_round_summary",
    "format_history_for_bucket", "round_rows", "round_tooltip",
    "started_from_text", "duration_text",
]
