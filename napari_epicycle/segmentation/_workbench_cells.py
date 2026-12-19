"""The Workbench's Cells tab (named by the segmentation's kind word).

Everything about the current selection, to look at (the card stays the
place to act): a head line, the table "What sets them apart" (Cliff's
delta per feature, the medians on both sides), the picks Typical /
Similar / ◀ ▶, and the selection's own table (label, mark, group, the
ticked features), model-backed and sortable.

The comparison runs on :class:`RankWorker`, one ``QThread`` of its own;
the page only shows what the controller hands it.  Every slot here is a
bound method (no lambda is connected).
"""
from __future__ import annotations

import html as _html
from typing import List, Optional

from qtpy.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QObject,
    QRect,
    Qt,
    Signal,
)
from qtpy.QtGui import QColor, QFont, QFontMetrics, QPainter
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QStyle,
    QSizePolicy,
    QStyledItemDelegate,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.segmentation import _workbench_text as T
from napari_epicycle.segmentation._workbench_rank import (
    MIN_SELECTED,
    PICK_K,
    run_ranking,
)

#: The grey of a link that cannot be followed now.
_LINK_GREY = "#6f6f6f"
#: The selection table's visible height (px) before it scrolls on its own.
SELECTION_TABLE_H = 240
#: Column widths are measured on at most this many rows.
RESIZE_ROWS = 200


def _skin(name: str) -> str:
    """One of the Workbench dock's own colours (``_ACCENT``,
    ``_TEXT_DIM``, ``_HEADER_BG``, ...), read from the dock's module."""
    from napari_epicycle.segmentation import analysis_widget as _aw
    return getattr(_aw, name)


def table_sheet(kind: str = "QTableWidget") -> str:
    """The Features table's look for another table of the dock: its
    ground, row rules, header and text colour."""
    return f"""
        {kind} {{
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 3px;
            gridline-color: rgba(255, 255, 255, 0.04);
            font-size: 11px; color: #cccccc;
        }}
        {kind}::item {{
            padding: 1px 4px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
        }}
        {kind}::item:selected {{
            background: {_skin("_SELECTED_BG")}; color: #eeeeee;
        }}
        QHeaderView::section {{
            background: {_skin("_HEADER_BG")};
            color: #aaaaaa;
            border: none;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
            padding: 3px 4px;
            font-size: 10px;
        }}
    """


def pass_wheel_at_ends(view, event) -> bool:
    """A table inside the scrolling page scrolls its own rows; at its top
    or end a vertical wheel turn is left to the page (True: ignored)."""
    dy = event.angleDelta().y()
    bar = view.verticalScrollBar()
    if dy and event.angleDelta().x() == 0 and (
            (dy < 0 and bar.value() >= bar.maximum())
            or (dy > 0 and bar.value() <= bar.minimum())):
        event.ignore()
        return True
    return False


def kind_title(word: str) -> str:
    """The tab's title from the kind word: its first letter capitalised;
    no word reads "Objects"."""
    w = str(word or "").strip() or "objects"
    return w[:1].upper() + w[1:]


# ---------------------------------------------------------------------------
# The worker
# ---------------------------------------------------------------------------

class RankWorker(QObject):
    """One comparison on its own thread.  ``finished(dict)`` carries the
    :func:`run_ranking` result with ``token`` (or ``error``), emitted
    exactly once from a ``finally``."""

    finished = Signal(object)

    def __init__(self, inputs: dict, token):
        super().__init__()
        self.inputs = inputs
        self.token = token
        self._cancel = False

    def request_cancel(self):
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    def run(self):
        import time
        out: dict = {}
        t0 = time.perf_counter()
        try:
            out = run_ranking(self.inputs, cancelled=self.is_cancelled)
        except BaseException as exc:      # noqa: BLE001 -- always answer
            out = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            self.inputs = None          # the copy goes with the job
            out["token"] = self.token
            out["seconds"] = time.perf_counter() - t0
            self.finished.emit(out)


#: Every comparison thread still running, held here so a thread is never
#: deleted while it runs (the controller that started it may go first);
#: pruned at each start.
_LIVE_RANK_THREADS: list = []


def _running(thread) -> bool:
    try:
        return bool(thread.isRunning())
    except RuntimeError:
        return False


def keep_rank_thread(thread, worker) -> None:
    """Hold ``thread`` (and its worker) until a later start finds it
    stopped."""
    _LIVE_RANK_THREADS[:] = [p for p in _LIVE_RANK_THREADS
                             if _running(p[0])]
    _LIVE_RANK_THREADS.append((thread, worker))


def stop_rank_thread(thread, wait_ms: int = 3000) -> bool:
    """Quit and wait at most ``wait_ms``; True if the thread stopped."""
    if thread is None:
        return True
    try:
        if not thread.isRunning():
            return True
        thread.quit()
        return bool(thread.wait(int(wait_ms)))
    except RuntimeError:
        return True


# ---------------------------------------------------------------------------
# The difference column: a signed number over a small bar
# ---------------------------------------------------------------------------

#: The difference bar: its full width (half each side of its centre) and
#: height, the room left of it and the gap before its number (px).
DELTA_BAR_W = 60
DELTA_BAR_H = 8
DELTA_PAD = 4
DELTA_GAP = 6
#: The widest number the column writes.
_DELTA_WIDEST = "−0.00"


def delta_column_width(font) -> int:
    """The Difference column's width: the bar, the gap, the widest number."""
    return (DELTA_PAD + DELTA_BAR_W + DELTA_GAP
            + QFontMetrics(font).horizontalAdvance(_DELTA_WIDEST) + 8)


class _DeltaDelegate(QStyledItemDelegate):
    """Draws delta as a bar from the centre of a 60 px track (the dock's
    green to the right for a higher selection, its amber to the left for a
    lower one) with the number beside it in the same colour."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._higher = QColor(_skin("_ACCENT"))
        self._lower = QColor(_skin("_AMBER"))
        self._track = QColor(255, 255, 255, 18)

    def paint(self, painter: QPainter, option, index):
        value = index.data(Qt.UserRole)
        try:
            v = float(value)
        except (TypeError, ValueError):
            v = None
        if v is None or v != v:
            super().paint(painter, option, index)
            return
        # the cell's ground (its row rule) as the table draws it, no text
        opt = option.__class__(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        widget = opt.widget
        style = widget.style() if widget is not None else None
        if style is not None:
            style.drawControl(QStyle.CE_ItemViewItem, opt, painter, widget)
        r = option.rect
        x0 = r.x() + DELTA_PAD
        y = r.y() + (r.height() - DELTA_BAR_H) // 2
        mid = x0 + DELTA_BAR_W // 2
        w = int(round(min(1.0, abs(v)) * (DELTA_BAR_W // 2)))
        colour = self._higher if v >= 0 else self._lower
        painter.save()
        try:
            painter.fillRect(QRect(x0, y, DELTA_BAR_W, DELTA_BAR_H),
                             self._track)
            bar = (QRect(mid, y, w, DELTA_BAR_H) if v >= 0
                   else QRect(mid - w, y, w, DELTA_BAR_H))
            painter.fillRect(bar, colour)
            painter.setPen(colour)
            painter.setFont(option.font)
            tx = x0 + DELTA_BAR_W + DELTA_GAP
            painter.drawText(QRect(tx, r.y(), max(1, r.right() - tx), r.height()),
                             int(Qt.AlignLeft | Qt.AlignVCenter),
                             str(index.data(Qt.DisplayRole) or ""))
        finally:
            painter.restore()


# ---------------------------------------------------------------------------
# The selection's table model and view
# ---------------------------------------------------------------------------

class SelectionModel(QAbstractTableModel):
    """The selected cells, one row each, filled in ONE reset.  Display is
    text; ``Qt.UserRole`` is the raw value.  A header click sorts the rows
    in the model itself, one Python sort on the raw values (a missing
    number first): no proxy model, whose per-comparison ``data()`` calls
    take seconds on tens of thousands of rows."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cols: List[str] = []
        self._rows: List[list] = []

    def set_rows(self, columns, rows):
        self.beginResetModel()
        self._cols = [str(c) for c in columns]
        # the worker's own lists (no copy: the table can hold every cell)
        self._rows = rows if isinstance(rows, list) else list(rows)
        self.endResetModel()

    def set_column(self, col: int, by_label: dict) -> int:
        """Rewrite column ``col`` from ``by_label`` (label -> value) for
        the rows it names; one dataChanged.  The number rewritten."""
        if not self._rows or not 0 <= col < len(self._cols):
            return 0
        n = 0
        for row in self._rows:
            lid = int(row[0])
            if lid in by_label and row[col] != by_label[lid]:
                row[col] = by_label[lid]
                n += 1
        if n:
            self.dataChanged.emit(self.index(0, col),
                                  self.index(len(self._rows) - 1, col))
        return n

    def rowCount(self, parent=QModelIndex()):  # noqa: N802
        return 0 if parent.isValid() else len(self._rows)

    def sort(self, column, order=Qt.AscendingOrder):
        if not self._rows or not 0 <= column < len(self._cols):
            return

        def key(row):
            v = row[column]
            if isinstance(v, float):
                return (0, float("-inf") if v != v else v, "")
            if isinstance(v, (int,)) and not isinstance(v, bool):
                return (0, float(v), "")
            return (1, 0.0, str(v))

        self.layoutAboutToBeChanged.emit()
        self._rows.sort(key=key, reverse=(order == Qt.DescendingOrder))
        self.layoutChanged.emit()

    def columnCount(self, parent=QModelIndex()):  # noqa: N802
        return 0 if parent.isValid() else len(self._cols)

    def label_at(self, row: int) -> Optional[int]:
        try:
            return int(self._rows[row][0])
        except (IndexError, TypeError, ValueError):
            return None

    def labels(self) -> List[int]:
        return [int(r[0]) for r in self._rows]

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        v = self._rows[index.row()][index.column()]
        if role == Qt.UserRole:
            if isinstance(v, float) and v != v:
                return float("-inf")
            return v
        if role == Qt.DisplayRole:
            if isinstance(v, float):
                return T.format_number(v)
            return str(v)
        if role == Qt.TextAlignmentRole and index.column() != 1 \
                and index.column() != 2:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):  # noqa: N802
        if role == Qt.DisplayRole and orientation == Qt.Horizontal \
                and 0 <= section < len(self._cols):
            return self._cols[section]
        return None


class _SelectionView(QTableView):
    """The selection's table: scrolls its own rows; at its top or end the
    wheel passes to the page."""

    def wheelEvent(self, event):  # noqa: N802
        if not pass_wheel_at_ends(self, event):
            super().wheelEvent(event)


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------

class CellsTabPage(QWidget):
    """The tab's page; the controller fills it.

    ``pick_requested(list, bool)``: select these label ids (Typical,
    Similar, Back to all, or one cell of a step); the bool says the pick
    is one step of ◀ ▶ (the controller then also goes to it).  The page
    keeps the comparison it was built from while a pick changes the
    selection, and says so in its head line."""

    pick_requested = Signal(object, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._kind = "objects"
        self._state = "none"
        self._pending_m = 0
        self._result: Optional[dict] = None
        self._live: Optional[List[int]] = None
        self._list: List[int] = []
        self._list_word = ""
        self._pos = -1
        accent = _skin("_ACCENT")
        dim = _skin("_TEXT_DIM")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        self.head_label = QLabel("", self)
        self.head_label.setTextFormat(Qt.PlainText)
        self.head_label.setWordWrap(True)
        self.head_label.setStyleSheet("color: #dddddd; font-size: 12px;")
        self.head_label.setSizePolicy(QSizePolicy.Ignored,
                                      QSizePolicy.Preferred)
        lay.addWidget(self.head_label)
        self.back_label = QLabel("", self)
        self.back_label.setTextFormat(Qt.RichText)
        self.back_label.setStyleSheet("font-size: 11px;")
        self.back_label.linkActivated.connect(self._on_pick_link)
        self.back_label.hide()
        lay.addWidget(self.back_label)

        self.diff_title = QLabel(T.CELLS_DIFF_TITLE, self)
        self.diff_title.setStyleSheet(
            f"font-weight: bold; font-size: 12px; color: {accent};")
        lay.addWidget(self.diff_title)

        self.diff_table = QTableWidget(self)
        self.diff_table.setColumnCount(len(T.CELLS_COLS))
        for c, word in enumerate(T.CELLS_COLS):
            self.diff_table.setHorizontalHeaderItem(c, QTableWidgetItem(word))
        self.diff_table.verticalHeader().setVisible(False)
        # rows as short as the font allows (Qt holds a row to its font's
        # minimum); the table's height is read from the real rows
        self.diff_table.verticalHeader().setDefaultSectionSize(20)
        self.diff_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.diff_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.diff_table.setFocusPolicy(Qt.NoFocus)
        self.diff_table.setShowGrid(False)
        self.diff_table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.diff_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.diff_table.setItemDelegateForColumn(1, _DeltaDelegate(
            self.diff_table))
        self.diff_table.horizontalScrollBar().rangeChanged.connect(
            self._on_diff_hbar_range)
        hdr = self.diff_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.Fixed)
        for c in (2, 3):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hdr.setMinimumSectionSize(40)
        self.diff_table.setStyleSheet(table_sheet("QTableWidget"))
        self.diff_table.setSizePolicy(QSizePolicy.Ignored,
                                      QSizePolicy.Fixed)
        lay.addWidget(self.diff_table)
        self.diff_key_label = QLabel(T.CELLS_DIFF_KEY, self)
        self.diff_key_label.setStyleSheet(f"color: {dim}; font-size: 10px;")
        self.diff_key_label.setSizePolicy(QSizePolicy.Ignored,
                                          QSizePolicy.Preferred)
        lay.addWidget(self.diff_key_label)

        self.note_label = QLabel("", self)
        self.note_label.setWordWrap(True)
        self.note_label.setStyleSheet(f"color: {dim}; font-size: 11px;")
        self.note_label.setSizePolicy(QSizePolicy.Ignored,
                                      QSizePolicy.Preferred)
        lay.addWidget(self.note_label)

        # Typical · Similar (links), then ◀ ▶ (two of the dock's small
        # buttons)
        self.picks_row = QWidget(self)
        picks_lay = QHBoxLayout(self.picks_row)
        picks_lay.setContentsMargins(0, 0, 0, 0)
        picks_lay.setSpacing(6)
        self.picks_label = QLabel("", self.picks_row)
        self.picks_label.setTextFormat(Qt.RichText)
        self.picks_label.setStyleSheet("font-size: 12px;")
        self.picks_label.linkActivated.connect(self._on_pick_link)
        picks_lay.addWidget(self.picks_label)
        picks_lay.addSpacing(6)
        make = _skin("_key_button")
        # the arrow glyphs draw small at the dock's 11 px: 14 px here
        self.prev_btn = make(T.CELLS_PICK_PREV, "", self.picks_row, "#cccccc",
                             px=14)
        self.next_btn = make(T.CELLS_PICK_NEXT, "", self.picks_row, "#cccccc",
                             px=14)
        for btn in (self.prev_btn, self.next_btn):
            btn._epicycle_key.hide()
            btn.layout().setContentsMargins(8, 0, 8, 0)
            btn.setStyleSheet(_skin("_SMALL_BTN_STYLE"))
            btn.setCursor(Qt.PointingHandCursor)
            picks_lay.addWidget(btn)
        self.prev_btn.clicked.connect(self._on_prev_clicked)
        self.next_btn.clicked.connect(self._on_next_clicked)
        picks_lay.addStretch(1)
        lay.addWidget(self.picks_row)
        self.focus_label = QLabel("", self)
        self.focus_label.setStyleSheet(f"color: {dim}; font-size: 11px;")
        lay.addWidget(self.focus_label)

        self.table_title = QLabel("", self)
        self.table_title.setStyleSheet(
            f"font-weight: bold; font-size: 12px; color: {accent};")
        lay.addWidget(self.table_title)

        self.selection_model = SelectionModel(self)
        self.selection_table = _SelectionView(self)
        self.selection_table.setModel(self.selection_model)
        self.selection_table.setSortingEnabled(True)
        self.selection_table.sortByColumn(0, Qt.AscendingOrder)  # by label
        self.selection_table.verticalHeader().setVisible(False)
        self.selection_table.verticalHeader().setDefaultSectionSize(18)
        self.selection_table.setEditTriggers(
            QAbstractItemView.NoEditTriggers)
        # a row pick here would do nothing: the picks above select
        self.selection_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.selection_table.setFocusPolicy(Qt.NoFocus)
        self.selection_table.setShowGrid(False)
        self.selection_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAsNeeded)
        self.selection_table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        th = self.selection_table.horizontalHeader()
        th.setSectionResizeMode(QHeaderView.Interactive)
        th.setDefaultSectionSize(84)
        th.setResizeContentsPrecision(RESIZE_ROWS)
        self.selection_table.setFixedHeight(SELECTION_TABLE_H)
        self.selection_table.setSizePolicy(QSizePolicy.Ignored,
                                           QSizePolicy.Fixed)
        self.selection_table.setStyleSheet(table_sheet("QTableView"))
        lay.addWidget(self.selection_table)
        lay.addStretch(1)
        self._apply_kind_tips()
        self.show_none()

    # ── words ──

    def _count(self, n) -> str:
        return T.kind_count(int(n), self._kind)

    def _apply_kind_tips(self):
        one = T.kind_one(self._kind)
        tip = T.CELLS_DIFF_TIP.format(kind=self._kind, kind_one=one)
        self.diff_title.setToolTip(tip)
        self.diff_table.setToolTip(tip)
        for c, words in enumerate(T.CELLS_COL_TIPS):
            item = self.diff_table.horizontalHeaderItem(c)
            if item is not None:
                item.setToolTip(words.format(kind=self._kind, kind_one=one))

    # ── what the controller tells the page ──

    def set_kind(self, word: str):
        """The kind word changed: every sentence on the page follows."""
        self._kind = str(word or "").strip() or "objects"
        self._apply_kind_tips()
        if self._state == "result" and self._result is not None:
            self._render_head()
            self._render_picks()
            self._set_table_title(int(self._result.get("table_total", 0)))
        elif self._state == "pending":
            self.show_pending(self._pending_m)
        else:
            self.show_none()

    def _parts(self, *, table: bool, picks: bool, rows: bool):
        self.diff_title.setVisible(table)
        self.diff_table.setVisible(table)
        self.diff_key_label.setVisible(table)
        self.picks_row.setVisible(picks)
        self.focus_label.setVisible(picks and bool(self.focus_label.text()))
        self.table_title.setVisible(rows)
        self.selection_table.setVisible(rows)

    def _set_table_title(self, total: int):
        self.table_title.setText(
            T.CELLS_TABLE_TITLE_ONE.format(kind_one=T.kind_one(self._kind))
            if total == 1 else
            T.CELLS_TABLE_TITLE.format(count=self._count(total)))

    def show_none(self):
        self._state = "none"
        self._result = None
        self._live = None
        self._list, self._pos, self._list_word = [], -1, ""
        self.head_label.setText(T.CELLS_NONE.format(kind=self._kind))
        self.back_label.setText("")
        self.back_label.hide()
        self.note_label.setText("")
        self.note_label.hide()
        self.focus_label.setText("")
        self.diff_table.setRowCount(0)
        self.selection_model.set_rows([], [])
        self._parts(table=False, picks=False, rows=False)

    def show_pending(self, m: int):
        """The comparison of ``m`` selected cells is running."""
        self._state = "pending"
        self._pending_m = int(m)
        self._result = None
        self._live = None
        self._list, self._pos, self._list_word = [], -1, ""
        self.head_label.setText(T.CELLS_RANKING.format(count=self._count(m)))
        self.back_label.hide()
        self.note_label.hide()
        self.focus_label.setText("")
        self.diff_table.setRowCount(0)
        self._parts(table=False, picks=False, rows=False)

    def show_result(self, res: dict):
        """The landed comparison (``run_ranking``'s dict)."""
        self._state = "result"
        self._result = res
        self._live = None
        self._list, self._pos, self._list_word = [], -1, ""
        self.focus_label.setText("")
        k = int(res.get("k", 0))
        few = k < MIN_SELECTED
        self._render_head()
        rows = list(res.get("rows") or [])
        self._fill_diff(rows)
        no_diff = not few and not rows
        self.note_label.setText(T.CELLS_NO_DIFF if no_diff else "")
        self.note_label.setVisible(no_diff)
        total = int(res.get("table_total", 0))
        self._fill_table(res.get("table_columns") or [],
                         res.get("table_rows") or [], total)
        self._render_picks()
        self._parts(table=not few and bool(rows), picks=True,
                    rows=total > 0)

    def _fill_table(self, columns, rows, total: int) -> None:
        self.selection_model.set_rows(columns, rows)
        self._set_table_title(total)
        # the rows come by label; the header's sort (the user's last
        # click, else by label) is applied again
        hdr = self.selection_table.horizontalHeader()
        col = hdr.sortIndicatorSection()
        if not 0 <= col < self.selection_model.columnCount():
            col = 0
        self.selection_table.sortByColumn(col, hdr.sortIndicatorOrder())
        # column widths from the first RESIZE_ROWS rows only (the table
        # holds every selected cell)
        self.selection_table.resizeColumnsToContents()

    def table_columns(self) -> List[str]:
        """The selection table's columns now."""
        return list(self.selection_model._cols)

    def set_table(self, columns, rows, total: int) -> bool:
        """New feature columns for the comparison shown (the ticks
        changed): the selection table only; the comparison, its picks and
        its head stay.  False when no comparison is shown."""
        if self._state != "result" or self._result is None:
            return False
        self._result = dict(self._result, table_columns=list(columns),
                            table_rows=rows, table_total=int(total))
        self._fill_table(columns, rows, int(total))
        return True

    def show_live(self, ids):
        """A pick from this page changed the selection to ``ids``: the
        comparison stays, the head line says what it was built from."""
        if self._state != "result":
            return
        self._live = [int(i) for i in (ids or ())]
        self._render_head()

    def refresh_marks(self, words_by_label: dict) -> int:
        """A mark changed: the selection table's Mark column follows the
        live table (no new comparison)."""
        if self._state != "result":
            return 0
        return self.selection_model.set_column(1, words_by_label)

    def base_ids(self) -> List[int]:
        return [int(i) for i in ((self._result or {}).get("selected") or ())]

    def _render_head(self):
        res = self._result or {}
        m, k, n = (int(res.get("m", 0)), int(res.get("k", 0)),
                   int(res.get("n", 0)))
        count = self._count(m)
        base = self.base_ids()
        live = self._live
        if live is not None and set(live) != set(base):
            p = len(live)
            inside = set(live) <= set(base)
            if inside:
                text = (T.CELLS_BUILT_FROM_ONE.format(count=count) if p == 1
                        else T.CELLS_BUILT_FROM.format(count=count, p=f"{p:,}"))
            else:
                text = (T.CELLS_BUILT_FROM_NEAR_ONE.format(
                            count=count, kind_one=T.kind_one(self._kind))
                        if p == 1 else T.CELLS_BUILT_FROM_NEAR.format(
                            count=count, p=f"{p:,}", kind=self._kind))
            self.head_label.setText(text)
            accent = _skin("_ACCENT")
            self.back_label.setText(
                f'<a href="back://" style="color:{accent};">'
                f'{_html.escape(T.CELLS_BACK.format(m=f"{m:,}"))}</a>')
            self.back_label.show()
            return
        self.back_label.setText("")
        self.back_label.hide()
        others = (T.CELLS_OTHERS_ONE if n == 1
                  else T.CELLS_OTHERS.format(n=f"{n:,}"))
        if k < MIN_SELECTED and k < m:
            # the rest are border ones: measured, not compared
            tpl = (T.CELLS_FEW_BORDER_NONE if k == 0 else
                   T.CELLS_FEW_BORDER_ONE if k == 1 else T.CELLS_FEW_BORDER)
            text = tpl.format(count=count, k=f"{k:,}", kind=self._kind)
        elif k < MIN_SELECTED:
            text = T.CELLS_FEW.format(count=count)
        elif k != m:
            text = T.CELLS_HEAD_COMPARED.format(count=count, k=f"{k:,}",
                                                others=others)
        else:
            text = T.CELLS_HEAD.format(count=count, others=others)
        self.head_label.setText(text)

    def _fill_diff(self, rows):
        t = self.diff_table
        t.setRowCount(len(rows))
        for r, (feat, delta, med_in, med_out, _ni, _no) in enumerate(rows):
            name = QTableWidgetItem(str(feat))
            name.setToolTip(str(feat))
            t.setItem(r, 0, name)
            d = QTableWidgetItem(f"{delta:+.2f}")
            d.setData(Qt.UserRole, float(delta))
            d.setTextAlignment(Qt.AlignCenter)
            t.setItem(r, 1, d)
            for c, v in ((2, med_in), (3, med_out)):
                it = QTableWidgetItem(T.format_number(v))
                it.setTextAlignment(int(Qt.AlignRight | Qt.AlignVCenter))
                t.setItem(r, c, it)
        self._fit_diff_table()

    def _fit_diff_table(self):
        """Every row of the comparison on screen, no scroll bar: the
        table's height from its real rows (their height follows the font
        the table is drawn in), the Difference column from its bar and
        number."""
        t = self.diff_table
        t.ensurePolished()
        font = QFont(t.font())
        font.setPixelSize(11)
        t.horizontalHeader().resizeSection(1, delta_column_width(font))
        hdr = t.horizontalHeader()
        hdr_h = hdr.height() if hdr.isVisible() else hdr.sizeHint().height()
        bar = t.horizontalScrollBar()
        # the sideways bar's room only while it is needed
        scroll_h = bar.sizeHint().height() if bar.maximum() > 0 else 0
        rows_h = t.verticalHeader().length()
        t.setFixedHeight(hdr_h + rows_h + scroll_h + 2 * t.frameWidth())

    def _on_diff_hbar_range(self, *_):
        if self.diff_table.rowCount():
            self._fit_diff_table()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        # the row height is final once the page is on screen
        if self.diff_table.rowCount():
            self._fit_diff_table()

    # ── the picks ──

    def picks_available(self) -> bool:
        res = self._result or {}
        return res.get("pca_state") == "ok" and bool(
            res.get("typical") or res.get("similar"))

    def _render_picks(self):
        res = self._result or {}
        ok = self.picks_available()
        accent = _skin("_ACCENT")

        def link(word, href, live):
            if live:
                return (f'<a href="{href}" style="color:{accent};'
                        f' text-decoration:none;">{word}</a>')
            return f'<span style="color:{_LINK_GREY};">{word}</span>'

        typical = res.get("typical") or []
        similar = res.get("similar") or []
        has_list = self._step_count() > 0
        html = T.CELLS_PICKS.format(
            typical=link(T.CELLS_PICK_TYPICAL.format(k=PICK_K),
                         "typical://", ok and bool(typical)),
            similar=link(T.CELLS_PICK_SIMILAR.format(k=PICK_K),
                         "similar://", ok and bool(similar)))
        self.picks_label.setText(html)
        tip = self.picks_tip()
        self.picks_label.setToolTip(tip)
        enable = _skin("_key_button_enable")
        for btn in (self.prev_btn, self.next_btn):
            enable(btn, has_list)
            btn.setToolTip(tip)

    def picks_tip(self) -> str:
        res = self._result or {}
        state = res.get("pca_state", "none")
        if self.picks_available():
            first = T.CELLS_PICKS_TIP.format(kind=self._kind)
        elif state == "stale":
            first = T.CELLS_PICKS_STALE_PCA
        else:
            first = T.CELLS_PICKS_NO_PCA
        return first + " " + T.CELLS_PICKS_STEP_TIP.format(
            kind_one=T.kind_one(self._kind))

    def current_list(self) -> List[int]:
        return list(self._step_list())

    def _step_count(self) -> int:
        if self._list:
            return len(self._list)
        return (self.selection_model.rowCount()
                if self._result is not None else 0)

    def _step_at(self, i: int) -> Optional[int]:
        """Item ``i`` of what ◀ ▶ step through (one row read, however
        many cells the table holds)."""
        if self._list:
            return int(self._list[i])
        return self.selection_model.label_at(i)

    def _step_list(self) -> List[int]:
        """What ◀ ▶ step through: the last Typical / Similar list, else
        the selection's table in its current sort order."""
        if self._list:
            return list(self._list)
        if self._result is None:
            return []
        return self.selection_model.labels()

    def _on_prev_clicked(self):
        self._on_pick_link("prev://")

    def _on_next_clicked(self):
        self._on_pick_link("next://")

    def _on_pick_link(self, href: str):
        res = self._result or {}
        if href == "back://":
            base = self.base_ids()
            if not base:
                return
            self._list, self._pos, self._list_word = [], -1, ""
            self.focus_label.setText("")
            self.focus_label.hide()
            self._render_picks()
            self.pick_requested.emit(base, False)
            return
        if href in ("typical://", "similar://"):
            if not self.picks_available():
                return
            ids = list(res.get("typical" if href == "typical://"
                               else "similar") or [])
            if not ids:
                return
            self._list = ids
            self._list_word = href
            self._pos = -1
            self.focus_label.setText("")
            self.focus_label.hide()
            self._render_picks()
            self.pick_requested.emit(list(ids), False)
            return
        n_items = self._step_count()
        if href in ("prev://", "next://") and n_items:
            step = 1 if href == "next://" else -1
            if self._pos < 0 or self._pos >= n_items:
                self._pos = 0 if step > 0 else n_items - 1
            else:
                self._pos = (self._pos + step) % n_items
            lid = self._step_at(self._pos)
            if lid is None:
                return
            self.focus_label.setText(T.CELLS_FOCUS.format(
                i=f"{self._pos + 1:,}", n=f"{n_items:,}", id=lid))
            self.focus_label.setVisible(True)
            self.pick_requested.emit([lid], True)
