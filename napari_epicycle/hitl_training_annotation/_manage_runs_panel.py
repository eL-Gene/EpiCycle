"""Phase 8c — Manage Runs panel (card list + per-run actions).

Themed Qt dialog showing all runs in the active workspace.  Per-run
actions: Switch / Edit metadata / Archive / Unarchive / Delete.

Data flow:

* `_run_management.list_run_summaries(workspace)` → one card per run
* User picks a card, clicks an action button
* Action handler calls into `_run_management` helpers (archive_run,
  unarchive_run, edit_run_metadata, delete_run_from_disk +
  remove_run_from_state_json)
* For Delete, runs `find_runs_inheriting_from` first — if any dependents
  exist, BLOCK the delete with a themed dialog listing them

The look is the settings-dialog family in Step 2's accent, laid out as
Step 3's Manage runs window: a title row with its ``?``, a help line, ONE
group ("Runs in this workspace") holding the filter row, the card list,
the picked-run line and the buttons that act on the picked run, and a
foot with Close.  A card's lines are cut with "…" to the list's width
(the full line on hover), so a long run name never makes the window wider
than the screen; the list re-lays its cards out when the window is
resized.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from qtpy.QtCore import QSize, Qt
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.ui_shell._dialog_kit import (
    FRAME_ROOM,
    CappedElidedLabel,
    available_rect,
    dialog_icon,
    keep_on_screen,
    local_day,
)
from napari_epicycle.ui_shell.theme import (
    DIALOG_LABEL_STYLE,
    DIALOG_MARGINS,
    DIALOG_PATH_STYLE,
    DIALOG_SMALL_DELETE_BTN_STYLE,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    PANEL_BRIGHT_COLOR,
    PANEL_ERROR_TEXT_COLOR,
    PANEL_HELP_COLOR,
    PANEL_HELP_STYLE,
    PANEL_ROW_LABEL_COLOR,
    PANEL_ZERO_COLOR,
    SECONDARY_BTN_STYLE,
    STEP2_ACCENT,
    _DIALOG_BTN_CANCEL,
    _DIALOG_BTN_CONFIRM,
    _DIALOG_BTN_CONFIRM_RED,
    dialog_window_sheet,
    list_style,
    make_dialog_group,
    mark_dialog_wrap,
    tier_pill_style,
)

from ._switch_run_dialog import (
    ERROR_ICON,
    WARN_ICON,
    add_box_buttons,
    add_box_line,
    message_box,
    run_box,
)

from .ui._step2_text import (  # the window's words
    MANAGE_TITLE,
    MANAGE_INTRO,
    MANAGE_GROUP_TITLE,
    MANAGE_SEARCH_HINT,
    MANAGE_NONE_PICKED,
    MANAGE_PICKED,
    MANAGE_PICKED_WITH_HANDLE,
    MANAGE_PICKED_ACTIVE,
    MANAGE_PICKED_ARCHIVED,
    MANAGE_CARD_META as CARD_META,
    MANAGE_CARD_NO_TARGET as CARD_NO_TARGET,
    MANAGE_CARD_PAIRS_ONE as CARD_PAIRS_ONE,
    MANAGE_CARD_PAIRS_MANY as CARD_PAIRS_MANY,
    MANAGE_NOT_RECORDED as NOT_RECORDED,
    MANAGE_BADGE_ACTIVE as BADGE_ACTIVE,
    MANAGE_BADGE_ARCHIVED as BADGE_ARCHIVED,
    MANAGE_EDIT_GROUP_TITLE as EDIT_GROUP_TITLE,
    MANAGE_DELETE_TIP as DELETE_TIP,
    MANAGE_EDIT_INTRO as EDIT_INTRO,
    MANAGE_ARCHIVE_TIP as ARCHIVE_TIP,
    MANAGE_UNARCHIVE_TIP as UNARCHIVE_TIP,
    MANAGE_ARCHIVE_BODY as ARCHIVE_BODY,
)


# ----------------------------------------------------------------------------
# The look
# ----------------------------------------------------------------------------

#: the whole sheet of the Manage Runs window, its Edit window and its boxes
DIALOG_SHEET = dialog_window_sheet(STEP2_ACCENT)
#: a run button inside the runs group (the house secondary button)
RUN_BTN_STYLE = SECONDARY_BTN_STYLE
#: the widest a card's text line asks the window to be: a longer name or
#: line is cut with "…" to the list's width (its full text on hover)
CARD_TEXT_CAP = 560
#: the width the window opens at, never under its content's own minimum
#: and never wider than the screen
DEFAULT_WIDTH = 760
#: the padding ``list_style`` gives each row (top / bottom, left / right):
#: a card shown in a row is drawn inside it
ROW_PAD = (3, 6)
#: the list shows at least this many px of cards (about two)
LIST_MIN_HEIGHT = 130
#: the active run's dot on its card
ACTIVE_DOT_ICON = "fa5s.circle"
ACTIVE_DOT_SIZE = 8
#: the line under the list: grey while nothing is picked ...
SELECTION_NONE_STYLE = PANEL_HELP_STYLE
#: ... and in the form-label white once a run is picked
SELECTION_PICKED_STYLE = DIALOG_LABEL_STYLE


# Action enum for the result dict returned to the caller (controller decides
# whether to refresh picker / switch active / etc.)
ACTION_NONE = "none"
ACTION_SWITCH = "switch"
ACTION_EDIT = "edit"
ACTION_ARCHIVE = "archive"
ACTION_UNARCHIVE = "unarchive"
ACTION_DELETE = "delete"


def _pairs_words(n) -> str:
    try:
        n = int(n or 0)
    except (TypeError, ValueError):
        n = 0
    return CARD_PAIRS_ONE if n == 1 else CARD_PAIRS_MANY.format(n=n)


def run_card_meta(target, lateral, axial, pairs, last_activity_iso) -> str:
    """The third line of a run's card in words: its target, its rounds per
    view, its pairs and the local day it was last used ("not recorded"
    when the record holds no time)."""
    target = str(target or "").strip() or CARD_NO_TARGET
    day = local_day(last_activity_iso) or NOT_RECORDED
    return CARD_META.format(target=target, lateral=int(lateral or 0),
                            axial=int(axial or 0),
                            pairs=_pairs_words(pairs), day=day)


class ManageRunsPanel(QDialog):
    """Card-list panel for managing all runs in a workspace."""

    def __init__(
        self,
        *,
        run_summaries: List[Dict],
        active_run_id: str,
        # Callbacks the dialog calls back into the controller for side-effects.
        # All take (slug) → outcome (bool ok or raises).
        on_switch: Optional[Callable[[str], None]] = None,
        on_edit: Optional[Callable[[str, Dict], bool]] = None,
        on_archive: Optional[Callable[[str], bool]] = None,
        on_unarchive: Optional[Callable[[str], bool]] = None,
        on_delete: Optional[Callable[[str], bool]] = None,
        find_dependents_callback: Optional[Callable[[str], List[str]]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._summaries = list(run_summaries)
        self._active_run_id = active_run_id
        self._on_switch = on_switch
        self._on_edit = on_edit
        self._on_archive = on_archive
        self._on_unarchive = on_unarchive
        self._on_delete = on_delete
        self._find_dependents = find_dependents_callback

        self._cancel_style = _DIALOG_BTN_CANCEL
        self._confirm_style = _DIALOG_BTN_CONFIRM
        self._fitted = False

        self.setWindowTitle(MANAGE_TITLE)
        self.setStyleSheet(DIALOG_SHEET)
        # No fixed minimum size: the layout's own minimum (every button at
        # its full word, a short list) is the floor.

        self._build_ui()
        self._wire_signals()
        self._refresh_table()
        self._open_at_default_size()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(*DIALOG_MARGINS)
        root.setSpacing(DIALOG_SPACING)

        title = QLabel(MANAGE_TITLE, parent=self)
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        # the window's ``?`` on its title row (its guide's how-to)
        from ._step2_help import title_row_with_help
        _title_row, self.help_btn = title_row_with_help(
            self, title, "manage_runs")
        root.addLayout(_title_row)

        subtitle = QLabel(MANAGE_INTRO, parent=self)
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(PANEL_HELP_STYLE)
        root.addWidget(subtitle)

        # The runs group: the filter row, the list, the picked-run line and
        # the buttons that act on the picked run.
        group = make_dialog_group(MANAGE_GROUP_TITLE, parent=self)
        self._runs_group = group
        group_lay = QVBoxLayout(group)
        group_lay.setContentsMargins(8, 12, 8, 8)
        group_lay.setSpacing(6)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        filter_row.addWidget(QLabel("Filter:", parent=group))
        self._filter_combo = QComboBox(parent=group)
        self._filter_combo.addItems(["Active", "Archived", "All"])
        filter_row.addWidget(self._filter_combo)
        filter_row.addSpacing(12)
        filter_row.addWidget(QLabel("Search:", parent=group))
        self._search_edit = QLineEdit(parent=group)
        self._search_edit.setPlaceholderText(MANAGE_SEARCH_HINT)
        self._search_edit.setMinimumWidth(
            self._search_edit.fontMetrics().horizontalAdvance(
                MANAGE_SEARCH_HINT) + 24)
        filter_row.addWidget(self._search_edit, 1)
        # 2026-05-25 audit fix (Group C): explicit Refresh button.  Panel
        # otherwise shows stale counts if user imports / trains / etc.
        # in another modal cycle while this dialog stays cached.
        # showEvent also re-fetches so manual click is rarely needed.
        self._refresh_btn = QPushButton("Refresh", parent=group)
        self._refresh_btn.setStyleSheet(RUN_BTN_STYLE)
        self._refresh_btn.setToolTip(
            "Re-read run metadata from disk.  Use after creating, importing, "
            "or training in another part of the UI."
        )
        filter_row.addWidget(self._refresh_btn)
        group_lay.addLayout(filter_row)

        # One card per run (handle / display name / a line in words /
        # badge); single selection, double-click switches.
        self._list = QListWidget(parent=group)
        self._list.setSelectionMode(QListWidget.SingleSelection)
        self._list.setStyleSheet(list_style(STEP2_ACCENT))
        self._list.setMinimumHeight(LIST_MIN_HEIGHT)
        # a card is never cut: the list is as wide as its widest card's
        # minimum (``_fit_list_to_cards``), so it needs no sideways bar
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # re-lay the cards out when the window is resized: Qt's default
        # (Fixed) keeps each card at the width it first had
        self._list.setResizeMode(QListWidget.ResizeMode.Adjust)
        group_lay.addWidget(self._list, 1)

        self._selection_label = QLabel(MANAGE_NONE_PICKED, parent=group)
        self._selection_label.setStyleSheet(SELECTION_NONE_STYLE)
        # wraps, and asks for no width of its own: a long run name never
        # widens the window
        self._selection_label.setWordWrap(True)
        self._selection_label.setSizePolicy(QSizePolicy.Policy.Ignored,
                                            QSizePolicy.Policy.Preferred)
        group_lay.addWidget(self._selection_label)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self._switch_btn = QPushButton("Switch to", parent=group)
        self._switch_btn.setStyleSheet(RUN_BTN_STYLE)
        self._switch_btn.setEnabled(False)
        self._switch_btn.setToolTip(
            "Make the selected run the active run.  Same as picking it "
            "in the Curation header dropdown — closes this panel + "
            "reloads the new run's state (patch, slices, model, etc.).  "
            "Disabled if you're already on this run."
        )
        self._edit_btn = QPushButton("Edit Metadata", parent=group)
        self._edit_btn.setStyleSheet(RUN_BTN_STYLE)
        self._edit_btn.setEnabled(False)
        self._edit_btn.setToolTip(
            "Edit the run's display name, target (e.g. 'nuclei', "
            "'membrane'), and description.  Useful for renaming a run "
            "without touching its filesystem folder.  The run handle "
            "(folder name) + backend stay immutable."
        )
        self._archive_btn = QPushButton("Archive", parent=group)
        self._archive_btn.setStyleSheet(RUN_BTN_STYLE)
        self._archive_btn.setEnabled(False)
        self._archive_btn.setToolTip(
            ARCHIVE_TIP
        )
        self._unarchive_btn = QPushButton("Unarchive", parent=group)
        self._unarchive_btn.setStyleSheet(RUN_BTN_STYLE)
        self._unarchive_btn.setEnabled(False)
        self._unarchive_btn.setVisible(False)
        self._unarchive_btn.setToolTip(
            UNARCHIVE_TIP
        )
        self._delete_btn = QPushButton("Delete", parent=group)
        self._delete_btn.setStyleSheet(DIALOG_SMALL_DELETE_BTN_STYLE)
        self._delete_btn.setEnabled(False)
        self._delete_btn.setToolTip(DELETE_TIP)
        action_row.addWidget(self._switch_btn)
        action_row.addWidget(self._edit_btn)
        action_row.addWidget(self._archive_btn)
        action_row.addWidget(self._unarchive_btn)
        action_row.addWidget(self._delete_btn)
        action_row.addStretch(1)
        group_lay.addLayout(action_row)
        root.addWidget(group, 1)

        # The foot: Close
        foot = QHBoxLayout()
        foot.setSpacing(DIALOG_SPACING)
        foot.addStretch(1)
        self._close_btn = QPushButton("Close", parent=self)
        self._close_btn.setStyleSheet(self._cancel_style)
        foot.addWidget(self._close_btn)
        root.addLayout(foot)
        # The button style's min-width would let the layout squeeze a button
        # below its own word; hold each at its size hint so the narrowest
        # window still shows every word whole and side by side.
        for btn in (self._refresh_btn, self._switch_btn, self._edit_btn,
                    self._archive_btn, self._unarchive_btn, self._delete_btn,
                    self._close_btn):
            btn.ensurePolished()
            btn.setMinimumWidth(btn.sizeHint().width())

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def _wire_signals(self):
        self._filter_combo.currentIndexChanged.connect(self._refresh_table)
        self._search_edit.textChanged.connect(self._refresh_table)
        self._list.itemSelectionChanged.connect(self._on_selection_changed)
        self._list.itemDoubleClicked.connect(self._on_double_click)
        self._switch_btn.clicked.connect(self._on_switch_clicked)
        self._edit_btn.clicked.connect(self._on_edit_clicked)
        self._archive_btn.clicked.connect(self._on_archive_clicked)
        self._unarchive_btn.clicked.connect(self._on_unarchive_clicked)
        self._delete_btn.clicked.connect(self._on_delete_clicked)
        self._close_btn.clicked.connect(self.accept)
        # 2026-05-25 audit fix (Group C): explicit Refresh wiring.
        self._refresh_btn.clicked.connect(self._on_refresh_clicked)

    def _on_refresh_clicked(self):
        """User-triggered refresh — re-fetch summaries from disk."""
        self._reload_from_callback()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        try:
            self._list.doItemsLayout()
        except RuntimeError:
            pass

    def showEvent(self, event):
        """Override to refresh-on-show.

        2026-05-25 audit fix (Group C): without this, opening the panel
        a second time in one session shows the snapshot from the FIRST
        open.  Cheap to call (filesystem scan via list_run_summaries)
        and removes the stale-window class of bug entirely.

        At the first show the window is sized again for the screen it
        opens on (its style has reached every card by then) and kept on
        that screen.
        """
        super().showEvent(event)
        if getattr(self, "_summaries_provider", None) is not None:
            try:
                self._reload_from_callback()
            except Exception as e:
                print(f"[WARN] Manage Runs auto-refresh failed: {e}")
        if not self._fitted:
            self._fitted = True
            self._size_card_rows()
            self._fit_list_to_cards()
            self._open_at_default_size()
            keep_on_screen(self)

    # ------------------------------------------------------------------
    # Card population
    # ------------------------------------------------------------------

    def _make_run_card(self, summary: Dict) -> QWidget:
        """Build a card widget for one run.

        Layout:
          (dot)  {run_handle}                       [active | archived]
                 {display_name}
                 {target} · rounds per view · pairs · last used {day}

        The dot (an icon in the accent) shows on the active run only.
        Archived runs render with dimmed text + an "archived" pill.
        Selected state is the list's own selection tint.
        """
        is_active = summary.get("is_active", False)
        archived = summary.get("archived", False)
        run_handle = str(summary.get("run_id", ""))
        display_name = str(summary.get("display_name", "")) or run_handle

        card = mark_dialog_wrap(QWidget(parent=self._list))
        row = QHBoxLayout(card)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(10)

        dot = QLabel(parent=card)
        dot.setFixedWidth(14)
        dot.setStyleSheet("background: transparent; border: none;")
        dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        if is_active:
            icon = dialog_icon(ACTIVE_DOT_ICON, STEP2_ACCENT)
            if icon is not None:
                dot.setPixmap(icon.pixmap(ACTIVE_DOT_SIZE, ACTIVE_DOT_SIZE))
        card._dot = dot
        row.addWidget(dot, 0, Qt.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        handle_label = CappedElidedLabel(run_handle, CARD_TEXT_CAP, card)
        handle_color = PANEL_HELP_COLOR if archived else PANEL_BRIGHT_COLOR
        handle_label.setStyleSheet(
            f"color: {handle_color}; font-size: 12px; font-weight: bold;"
            " background: transparent; border: none;"
        )
        text_col.addWidget(handle_label)

        display_label = CappedElidedLabel(display_name, CARD_TEXT_CAP, card)
        display_color = PANEL_ZERO_COLOR if archived else PANEL_ROW_LABEL_COLOR
        display_label.setStyleSheet(
            f"color: {display_color}; font-size: 11px;"
            " background: transparent; border: none;"
        )
        text_col.addWidget(display_label)

        meta = run_card_meta(
            summary.get("target", ""),
            summary.get("lateral_round_count", 0),
            summary.get("axial_round_count", 0),
            summary.get("accepted_pair_count", 0),
            summary.get("last_activity_iso"),
        )
        meta_label = CappedElidedLabel(meta, CARD_TEXT_CAP, card)
        meta_color = PANEL_ZERO_COLOR if archived else PANEL_HELP_COLOR
        meta_label.setStyleSheet(
            f"color: {meta_color}; font-size: 10px;"
            " background: transparent; border: none;"
        )
        text_col.addWidget(meta_label)
        card._meta_label = meta_label

        row.addLayout(text_col, 1)

        if archived:
            badge = QLabel(BADGE_ARCHIVED, parent=card)
            badge.setStyleSheet(tier_pill_style(PANEL_HELP_COLOR))
        elif is_active:
            badge = QLabel(BADGE_ACTIVE, parent=card)
            badge.setStyleSheet(tier_pill_style(STEP2_ACCENT))
        else:
            badge = QLabel("", parent=card)
            badge.setStyleSheet("background: transparent; border: none;")
        badge.setAlignment(Qt.AlignCenter)
        row.addWidget(badge, 0, Qt.AlignVCenter)

        return card

    def _refresh_table(self, *args):
        """Re-populate from self._summaries with current filter + search.

        Method name kept as ``_refresh_table`` for back-compat with
        existing callers (filter_combo / search_edit / refresh_btn
        signals all wired here).  Render target is a QListWidget of
        per-run card widgets.
        """
        filter_mode = self._filter_combo.currentText()
        search = self._search_edit.text().strip().lower()

        rows = []
        for s in self._summaries:
            archived = s.get("archived", False)
            if filter_mode == "Active" and archived:
                continue
            if filter_mode == "Archived" and not archived:
                continue
            if search:
                haystack = " ".join([
                    str(s.get("run_id", "")),
                    str(s.get("display_name", "")),
                    str(s.get("target", "")),
                ]).lower()
                if search not in haystack:
                    continue
            rows.append(s)

        self._list.clear()
        for s in rows:
            card = self._make_run_card(s)
            item = QListWidgetItem(self._list)
            # Stash the full summary dict on the item for retrieval
            item.setData(Qt.UserRole, s)
            self._list.addItem(item)
            self._list.setItemWidget(item, card)

        self._size_card_rows()
        self._fit_list_to_cards()
        # Clear selection + reset action buttons
        self._list.clearSelection()
        self._update_action_buttons(None)
        self._selection_label.setText(MANAGE_NONE_PICKED)
        self._selection_label.setStyleSheet(SELECTION_NONE_STYLE)

    def _size_card_rows(self) -> None:
        """Give each row its card's size, measured in the card's final
        fonts (a card measured before its style reached it was too short,
        and the handle's underscores were cut off).  The row asks only for
        the card's minimum width: the list gives it the viewport's width,
        and a long line is cut to it."""
        for i in range(self._list.count()):
            item = self._list.item(i)
            card = self._list.itemWidget(item)
            if card is None:
                continue
            card.ensurePolished()
            # the list style pads each row (``ROW_PAD``): the card is drawn
            # inside the padding, so the row is that much taller and wider
            item.setSizeHint(QSize(
                card.minimumSizeHint().width() + 2 * ROW_PAD[1],
                card.sizeHint().height() + 2 * ROW_PAD[0]))

    def _fit_list_to_cards(self) -> None:
        """Hold the list at least as wide as its widest card's minimum (a
        line longer than ``CARD_TEXT_CAP`` is cut with "…"), so the
        window's minimum shows every card, and no name pushes it wider
        than the screen."""
        widest = 0
        for i in range(self._list.count()):
            card = self._list.itemWidget(self._list.item(i))
            if card is not None:
                widest = max(widest, card.minimumSizeHint().width())
        if widest <= 0:
            self._list.setMinimumWidth(0)
            return
        frame = 2 * self._list.frameWidth()
        bar = self._list.verticalScrollBar().sizeHint().width()
        # the list's own padding and its rows' (list_style: 2 px + 6 px a
        # side)
        pad = 2 * (2 + ROW_PAD[1]) + 4
        self._list.setMinimumWidth(widest + frame + bar + pad)

    def _open_at_default_size(self) -> None:
        """Open at ``DEFAULT_WIDTH`` and the height the content asks for,
        never under the content's minimum and never larger than the
        screen the window opens on (its parent's screen first)."""
        try:
            avail = available_rect(self)
            room_w, room_h = int(avail.width()), int(avail.height())
        except Exception:
            room_w, room_h = 0, 0
        floor = self.minimumSizeHint()
        width = max(DEFAULT_WIDTH, floor.width())
        if room_w > 0:
            width = min(width, int(room_w * 0.95))
        width = max(width, floor.width())
        # every card in view when the screen has the room
        height = max(self.sizeHint().height() + self._cards_extra_height(),
                     floor.height())
        if room_h > 0:
            height = min(height, room_h - FRAME_ROOM)
        height = max(height, floor.height())
        self.resize(width, height)

    def _cards_extra_height(self) -> int:
        """The height the cards need beyond the list's own size hint (0
        when they fit in it)."""
        need = 2 * self._list.frameWidth() + 2 * 2
        for i in range(self._list.count()):
            need += self._list.sizeHintForRow(i)
        return max(0, need - self._list.sizeHint().height())

    def _selected_summary(self) -> Optional[Dict]:
        """Return the full summary dict for the currently-selected row."""
        items = self._list.selectedItems()
        if not items:
            return None
        return items[0].data(Qt.UserRole)

    def _on_selection_changed(self):
        summary = self._selected_summary()
        self._update_action_buttons(summary)
        if summary is None:
            self._selection_label.setText(MANAGE_NONE_PICKED)
            self._selection_label.setStyleSheet(SELECTION_NONE_STYLE)
        else:
            self._selection_label.setStyleSheet(SELECTION_PICKED_STYLE)
            slug = summary.get("run_id", "?")
            display = (summary.get("display_name") or "").strip() or slug
            active_suffix = (MANAGE_PICKED_ACTIVE
                             if summary.get("is_active") else "")
            archived_suffix = (MANAGE_PICKED_ARCHIVED
                               if summary.get("archived") else "")
            # display_name first, the handle in brackets when it differs
            if display != slug:
                label = MANAGE_PICKED_WITH_HANDLE.format(name=display,
                                                         handle=slug)
            else:
                label = MANAGE_PICKED.format(name=slug)
            self._selection_label.setText(
                f"{label}{active_suffix}{archived_suffix}"
            )

    def _update_action_buttons(self, summary: Optional[Dict]):
        if summary is None:
            self._switch_btn.setEnabled(False)
            self._edit_btn.setEnabled(False)
            self._archive_btn.setEnabled(False)
            self._unarchive_btn.setVisible(False)
            self._unarchive_btn.setEnabled(False)
            self._delete_btn.setEnabled(False)
            return
        is_active = summary.get("is_active", False)
        archived = summary.get("archived", False)
        # Can switch to: any non-active run (regardless of archived status)
        self._switch_btn.setEnabled(not is_active)
        # Can edit: any run
        self._edit_btn.setEnabled(True)
        # Can archive: active (not currently-active runs only — must
        # switch off first) + not already archived
        self._archive_btn.setEnabled(not is_active and not archived)
        self._archive_btn.setVisible(not archived)
        # Can unarchive: archived runs
        self._unarchive_btn.setEnabled(archived)
        self._unarchive_btn.setVisible(archived)
        # Can delete: any run except the currently-active one (force user
        # to switch off first; protects against deleting the run they're
        # working on by accident)
        self._delete_btn.setEnabled(not is_active)

    def _on_double_click(self, _item):
        """Double-click a row = switch to it (if not active)."""
        summary = self._selected_summary()
        if summary is None or summary.get("is_active"):
            return
        self._on_switch_clicked()

    # ------------------------------------------------------------------
    # Action handlers
    # ------------------------------------------------------------------

    def _on_switch_clicked(self):
        summary = self._selected_summary()
        if summary is None or self._on_switch is None:
            return
        slug = summary["run_id"]
        try:
            self._on_switch(slug)
        except Exception as e:
            self._show_error("Switch failed", str(e))
            return
        # Switch closes this panel + caller refreshes
        self.accept()

    def _on_edit_clicked(self):
        summary = self._selected_summary()
        if summary is None or self._on_edit is None:
            return
        slug = summary["run_id"]
        # 2026-05-25 Group D: pass other runs' display names so the
        # Edit dialog can soft-warn on collision.
        other_names = [
            (s.get("display_name") or "")
            for s in self._summaries
            if s.get("run_id") != slug
        ]
        # Open EditRunMetadataDialog (sub-dialog)
        dlg = EditRunMetadataDialog(
            slug=slug,
            current_display_name=summary.get("display_name", slug),
            current_target=summary.get("target", "") or "",
            current_backend=summary.get("backend", "cellpose"),
            current_description=summary.get("description", "") or "",
            existing_display_names=other_names,
            parent=self,
        )
        try:
            if not dlg.exec_():
                return
            updates = dlg.get_updates()
        finally:
            # the answer is read: the window goes
            dlg.deleteLater()
        if not updates:
            return
        try:
            ok = self._on_edit(slug, updates)
        except Exception as e:
            self._show_error("Edit failed", str(e))
            return
        if ok:
            # Re-read summaries + refresh table
            self._reload_from_callback()

    def _on_archive_clicked(self):
        summary = self._selected_summary()
        if summary is None or self._on_archive is None:
            return
        slug = summary["run_id"]
        # 2026-05-25 terminology sweep: display_name primary.
        display = (summary.get("display_name") or "").strip() or slug
        label = f"{display} (handle: {slug})" if display != slug else slug
        if not self._confirm(
            "Archive run?",
            ARCHIVE_BODY.format(label=label),
            confirm_text="Archive",
        ):
            return
        try:
            ok = self._on_archive(slug)
        except Exception as e:
            self._show_error("Archive failed", str(e))
            return
        if ok:
            self._reload_from_callback()

    def _on_unarchive_clicked(self):
        summary = self._selected_summary()
        if summary is None or self._on_unarchive is None:
            return
        slug = summary["run_id"]
        try:
            ok = self._on_unarchive(slug)
        except Exception as e:
            self._show_error("Unarchive failed", str(e))
            return
        if ok:
            self._reload_from_callback()

    def _on_delete_clicked(self):
        summary = self._selected_summary()
        if summary is None or self._on_delete is None:
            return
        slug = summary["run_id"]
        # 2026-05-25 audit-1 LOW: use display_name + handle parens
        # consistent with sibling Delete + Archive dialogs.
        display = (summary.get("display_name") or "").strip() or slug
        label = f"{display} (handle: {slug})" if display != slug else slug

        # Provenance dependency check FIRST
        if self._find_dependents is not None:
            try:
                dependents = self._find_dependents(slug)
            except Exception:
                dependents = []
            if dependents:
                self._show_error(
                    "Cannot delete — other runs depend on this",
                    f"Run {label} is referenced by {len(dependents)} other "
                    f"run(s) as their initialization source:\n\n"
                    + "\n".join(f"  • {d}" for d in dependents[:10])
                    + (f"\n  ... and {len(dependents) - 10} more"
                       if len(dependents) > 10 else "")
                    + "\n\nDelete those runs first (or change their init "
                    "source) before deleting this one.",
                )
                return

        # Strong confirm
        lat = summary.get("lateral_round_count", 0)
        ax = summary.get("axial_round_count", 0)
        # display + label already computed above (used by both the
        # provenance-block error and this confirm dialog).
        # 2026-09-07: delete now MOVES the run to artifacts/step2/.trash/ —
        # the old "permanently / CANNOT be undone / Delete forever" wording
        # was simply false, and scared people off a reversible action.
        if not self._confirm(
            "Delete run?",
            f"Delete run {label}?  It will disappear from your run list, "
            f"along with {lat} lateral and {ax} axial training rounds, their "
            f"models, and all curated 2D pairs.\n\n"
            f"The folder is moved to artifacts/step2/.trash/ — you can drag "
            f"it back if you change your mind, or delete it there to free "
            f"the disk space.",
            confirm_text="Delete",
            destructive=True,
        ):
            return
        try:
            ok = self._on_delete(slug)
        except Exception as e:
            self._show_error("Delete failed", str(e))
            return
        if ok:
            self._reload_from_callback()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _reload_from_callback(self):
        """Re-fetch summaries + refresh.  Set externally via set_run_summaries."""
        # The controller updates the dialog's summaries after each action
        # by calling refresh_summaries(); the panel re-populates from
        # self._summaries.  This indirection lets the controller stay
        # responsible for fresh-state fetches.
        if hasattr(self, "_summaries_provider") and callable(self._summaries_provider):
            try:
                self._summaries = self._summaries_provider()
            except Exception as e:
                print(f"[WARN] Manage Runs summaries reload failed: {e}")
        self._refresh_table()

    def set_summaries_provider(self, provider: Callable[[], List[Dict]]):
        """Inject a 0-arg callable that returns fresh summaries.  Used by
        the controller so action handlers can self-refresh without a full
        re-init."""
        self._summaries_provider = provider

    def _show_error(self, title: str, body: str):
        """A refusal or a failure: the error icon beside the title, the
        sentence, one OK."""
        dlg, lay = message_box(self, title, title, icon=ERROR_ICON,
                               icon_color=PANEL_ERROR_TEXT_COLOR,
                               min_width=480)
        add_box_line(dlg, lay, body)
        add_box_buttons(dlg, lay, [("OK", _DIALOG_BTN_CANCEL, True)])
        run_box(dlg)

    def _confirm(self, title: str, body: str, confirm_text: str = "Confirm",
                 destructive: bool = False) -> bool:
        """A question: Cancel (the safe default, Enter presses it) and the
        confirm button, red when the action is destructive (the warning
        icon beside the title then too)."""
        dlg, lay = message_box(
            self, title, title,
            icon=WARN_ICON if destructive else None,
            icon_color=PANEL_ERROR_TEXT_COLOR)
        add_box_line(dlg, lay, body)
        add_box_buttons(dlg, lay, [
            ("Cancel", _DIALOG_BTN_CANCEL, False),
            (confirm_text,
             _DIALOG_BTN_CONFIRM_RED if destructive else _DIALOG_BTN_CONFIRM,
             True),
        ], default=0)  # Cancel is the safe default
        return run_box(dlg)


# ----------------------------------------------------------------------------
# Sub-dialog: Edit Metadata
# ----------------------------------------------------------------------------

class EditRunMetadataDialog(QDialog):
    """Sub-dialog for editing display_name / target / description.

    Slug + backend are shown but not editable (immutable).
    """

    def __init__(
        self,
        *,
        slug: str,
        current_display_name: str,
        current_target: str,
        current_backend: str,
        current_description: str = "",
        existing_display_names: Optional[List[str]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._slug = slug
        self._original_display_name = current_display_name
        self._original_target = current_target
        self._original_description = current_description
        # 2026-05-25 Group D: case-folded set of OTHER runs' display
        # names — used to soft-warn the user when they try to rename
        # this run to a name another run is already using.
        _names = list(existing_display_names or [])
        self._other_display_names_lower = {
            n.strip().lower() for n in _names
            if n and n.strip().lower() != (current_display_name or "").strip().lower()
        }
        self._updates: Dict = {}

        self._cancel_style = _DIALOG_BTN_CANCEL
        self._confirm_style = _DIALOG_BTN_CONFIRM
        self._fitted = False

        # 2026-05-25 terminology sweep: prefer display_name in title +
        # show handle as parenthetical.  Internal var stays `slug` for
        # code clarity (matches disk manifest field name).
        _title_display = (current_display_name or "").strip() or slug
        self.setWindowTitle(f"Edit Run: {_title_display}")
        self.setStyleSheet(DIALOG_SHEET)
        self.setMinimumWidth(440)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(*DIALOG_MARGINS)
        layout.setSpacing(DIALOG_SPACING)

        title = QLabel(
            f"Edit Metadata — {_title_display} (handle: {slug})",
            parent=self,
        )
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        # wraps, and asks for no width: a long run name never widens the
        # window
        title.setWordWrap(True)
        title.setSizePolicy(QSizePolicy.Policy.Ignored,
                            QSizePolicy.Policy.Preferred)
        layout.addWidget(title)

        subtitle = QLabel(EDIT_INTRO, parent=self)
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(PANEL_HELP_STYLE)
        layout.addWidget(subtitle)

        group = make_dialog_group(EDIT_GROUP_TITLE, parent=self)
        self._details_group = group
        form = QFormLayout(group)
        form.setContentsMargins(8, 12, 8, 8)
        form.setSpacing(DIALOG_SPACING)
        # Run handle (read-only): the dialog family's path text
        slug_lbl = CappedElidedLabel(slug, CARD_TEXT_CAP, group)
        slug_lbl.setStyleSheet(DIALOG_PATH_STYLE)
        slug_lbl.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        self._slug_label = slug_lbl
        form.addRow("Run handle:", slug_lbl)
        # Backend (read-only)
        backend_lbl = QLabel(current_backend, parent=group)
        backend_lbl.setStyleSheet(PANEL_HELP_STYLE)
        self._backend_label = backend_lbl
        form.addRow("Backend:", backend_lbl)
        # Display name (editable)
        self._display_name_edit = QLineEdit(current_display_name, parent=group)
        form.addRow("Display name:", self._display_name_edit)
        # Target (editable)
        self._target_edit = QLineEdit(current_target, parent=group)
        self._target_edit.setPlaceholderText("e.g. nuclei, membrane, (none)")
        form.addRow("Target:", self._target_edit)
        # Description (editable, multiline)
        self._description_edit = QPlainTextEdit(parent=group)
        self._description_edit.setMaximumHeight(80)
        self._description_edit.setPlaceholderText(
            "Optional notes about this run's purpose."
        )
        if self._original_description:
            self._description_edit.setPlainText(self._original_description)
        form.addRow("Description:", self._description_edit)
        layout.addWidget(group)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(DIALOG_SPACING)
        btn_row.addStretch(1)
        self._cancel_btn = QPushButton("Cancel", parent=self)
        self._cancel_btn.setStyleSheet(self._cancel_style)
        self._cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._cancel_btn)
        self._save_btn = QPushButton("Save Changes", parent=self)
        self._save_btn.setStyleSheet(self._confirm_style)
        self._save_btn.setDefault(True)
        self._save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(self._save_btn)
        for btn in (self._cancel_btn, self._save_btn):
            btn.ensurePolished()
            btn.setMinimumWidth(btn.sizeHint().width())
        layout.addLayout(btn_row)

    def showEvent(self, event):
        """At the first show: no taller than the screen it opens on, and
        kept on it."""
        super().showEvent(event)
        if not self._fitted:
            self._fitted = True
            try:
                room = int(available_rect(self).height()) - FRAME_ROOM
            except Exception:
                room = 0
            if room > 0 and self.height() > room:
                self.resize(self.width(),
                            max(room, self.minimumSizeHint().height()))
            keep_on_screen(self)

    def _on_save(self):
        display_name = self._display_name_edit.text().strip()
        if not display_name:
            # display_name is required — refuse to save with empty
            from qtpy.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "Display name required",
                "Display name cannot be empty.  Use the run handle if you "
                "want the human-readable name to match the filesystem name.",
            )
            return

        # 2026-05-25 Group D: soft-warn on display-name collision with
        # another run.  Two runs with the same display_name render
        # identically in the dropdown — confusing.  Soft-warn (not
        # hard-block) so the user can override if intentional.
        if display_name.lower() in self._other_display_names_lower:
            from qtpy.QtWidgets import QMessageBox
            res = QMessageBox.question(
                self, "Display name already in use",
                f"Another run already has the display name "
                f"'{display_name}'.  Two runs with the same display "
                f"name will look identical in the Run dropdown — only "
                f"the handle distinguishes them.\n\nUse this name "
                f"anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if res != QMessageBox.Yes:
                return

        target = self._target_edit.text().strip()
        description = self._description_edit.toPlainText().strip()

        # Only include fields the user actually changed (audit-fix
        # 2026-05-24): avoid wasted disk writes when Save is clicked
        # without changes.  description was previously unconditional but
        # that re-wrote the manifest on every Save.
        self._updates = {}
        if display_name != self._original_display_name:
            self._updates["display_name"] = display_name
        if target != self._original_target:
            self._updates["target"] = target
        if description != getattr(self, "_original_description", ""):
            self._updates["description"] = description

        self.accept()

    def get_updates(self) -> Dict:
        return self._updates


__all__ = [
    "ManageRunsPanel",
    "EditRunMetadataDialog",
    "run_card_meta",
]
