"""Step 3 Manage Runs panel (Phase 4a — card list + per-row actions).

The Step 3 mirror of ``hitl_training_annotation/_manage_runs_panel.py``.
Themed Qt dialog showing all runs in the active workspace.  Per-row
actions: Switch / Edit metadata / Archive / Unarchive / Delete.

Data flow:

* ``_run_management.list_run_summaries(workspace)`` → cards (one per run)
* User picks a card, clicks an action button
* Action handler calls a controller-injected callback
  (``on_switch`` / ``on_edit`` / ``on_archive`` / ``on_unarchive`` /
  ``on_delete``)
* For Delete, runs ``find_dependents_callback`` first.  Step 3 uses
  copy-on-reuse for models (the source is COPIED into the new run), so a
  dependent does NOT actually need the source on disk — the dependency
  warning is therefore a SOFT warn ("Proceed anyway"), not a hard block
  like Step 2.

ADAPTATIONS from the Step 2 original:

* Cards show the Step-3 ``patch_counts`` (reconstructed / curated /
  accepted / finalized / total) rather than Step 2's lateral/axial round
  counts + accepted-pair count.
* **DEFAULT-RUN GUARD:** the implicit FLAT default run (``"default"``)
  has no manifest dir, so Archive / Delete / Edit are DISABLED for it.
* Dependency guard on Delete is a soft warn (see above), not a block.

The action-enablement decision is extracted into the pure
:func:`_action_enablement` helper so it is unit-testable without a Qt
display.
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
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.ui_shell.theme import (
    AMBER,
    DESTRUCTIVE_BTN_STYLE,
    DIALOG_LABEL_STYLE,
    DIALOG_MARGINS,
    DIALOG_PATH_STYLE,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    PANEL_BRIGHT_COLOR,
    PANEL_ERROR_TEXT_COLOR,
    PANEL_HELP_COLOR,
    PANEL_HELP_STYLE,
    PANEL_ROW_LABEL_COLOR,
    PANEL_ZERO_COLOR,
    SECONDARY_BTN_STYLE,
    _DIALOG_BTN_CANCEL,
    _DIALOG_BTN_CONFIRM,
    _DIALOG_BTN_CONFIRM_RED,
    dialog_popup_style,
    dialog_text_area_style,
    list_style,
    make_dialog_group,
    settings_dialog_style,
)

from ._migrate_step3_runs import DEFAULT_RUN_ID


# ----------------------------------------------------------------------------
# The look: the settings-dialog family in Step 3's amber
# ----------------------------------------------------------------------------

#: the whole sheet of the Manage runs window and its Edit window
DIALOG_SHEET = settings_dialog_style(AMBER) + dialog_popup_style(AMBER)
#: a run button inside the runs group (the house secondary button)
RUN_BTN_STYLE = SECONDARY_BTN_STYLE
#: Delete: the house red, at the secondary button's size
DELETE_BTN_STYLE = (
    DESTRUCTIVE_BTN_STYLE
    + "QPushButton { padding: 5px 12px; font-size: 10px; }"
)
#: the widest a card's text line asks the window to be: a longer name or
#: line is cut with "…" to the list's width (its full text on hover), so a
#: very long run name never pushes the window wider than the screen
CARD_TEXT_CAP = 560
#: the line under the list: grey while nothing is picked
SELECTION_NONE_STYLE = PANEL_HELP_STYLE
#: ... and in the form-label white once a run is picked
SELECTION_PICKED_STYLE = DIALOG_LABEL_STYLE

# ----------------------------------------------------------------------------
# The words
# ----------------------------------------------------------------------------

MANAGE_TITLE = "Manage Step 3 Runs"
MANAGE_INTRO = (
    "Click a run in the list, then press a button under it.  The run you "
    "are working on has an amber dot and an \"active\" tag.  Archive hides "
    "a run from the Run picker and keeps its files on disk.  The default "
    "run cannot be edited, archived or deleted."
)
MANAGE_GROUP_TITLE = "Runs in this workspace"
MANAGE_SEARCH_HINT = "Part of a folder, name or target"
#: the width the window opens at (the width the owner judged right), never
#: under its content's own minimum and never wider than the screen
DEFAULT_WIDTH = 1020
MANAGE_NONE_PICKED = "No run picked: click a run in the list above."


# Action enum for the result dict returned to the caller.
ACTION_NONE = "none"
ACTION_SWITCH = "switch"
ACTION_EDIT = "edit"
ACTION_ARCHIVE = "archive"
ACTION_UNARCHIVE = "unarchive"
ACTION_DELETE = "delete"


# ----------------------------------------------------------------------------
# Pure decision helpers (no Qt — unit-tested directly)
# ----------------------------------------------------------------------------

def _action_enablement(
    run_id: str,
    active_run_id: str,
    is_default: bool,
    is_archived: bool = False,
) -> Dict[str, bool]:
    """Decide which per-run actions are enabled for a given run.

    Pure function — drives the Manage Runs button states without a Qt
    display, and is the single source of truth the dialog delegates to.

    Rules (Step 3):

    * **Switch** — any run that is NOT the active run.
    * **Edit / Archive / Delete** — DISABLED for the FLAT default run
      (``run_id == "default"``): it is synthesized, has no manifest, and
      cannot be archived / deleted / edited.
    * **Edit** — any NAMED run.
    * **Archive** — a named, non-active, not-already-archived run (you
      must switch off a run before archiving it).
    * **Unarchive** — a named, currently-archived run.
    * **Delete** — a named, non-active run (force the user to switch off
      the run they're working on before deleting it).
    * **Clean intermediates** — ANY selected run, including the FLAT default
      run (which has its own ``prediction_cache/``) and the active run (the
      cache is regenerable via re-PREDICT).  This is the SIMPLER enablement
      path (design choice): rather than pre-scanning each run for cache on
      every selection, the button is always enabled and the controller
      handler no-ops with an info modal when there is nothing to clean.

    Returns:
        ``{"switch", "edit", "archive", "unarchive", "delete", "clean"}`` →
        bool.
    """
    is_active = (run_id == active_run_id)
    named = not is_default
    return {
        "switch": not is_active,
        "edit": named,
        "archive": named and (not is_active) and (not is_archived),
        "unarchive": named and is_archived,
        "delete": named and (not is_active),
        "clean": True,
    }


def _should_warn_dependents(dependents: Optional[List[str]]) -> bool:
    """True iff the delete flow should surface a dependency warning.

    Step 3's copy-on-reuse makes this a SOFT warn (not a block) — so the
    decision is simply "are there any dependents to mention?".
    """
    return bool(dependents)


class _ElidedLabel(QLabel):
    """One line of a run card, cut with "…" to the room it is given.

    It asks for its full width (``sizeHint``) but needs no more than
    ``CARD_TEXT_CAP`` (``minimumSizeHint``); the full text is its
    tooltip."""

    def __init__(self, text: str, parent: Optional[QWidget] = None):
        super().__init__(str(text), parent)
        self._full = str(text)
        self.setToolTip(self._full)

    def full_text(self) -> str:
        return self._full

    def _full_width(self) -> int:
        return self.fontMetrics().horizontalAdvance(self._full) + 2

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        return QSize(self._full_width(), hint.height())

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()
        return QSize(min(self._full_width(), CARD_TEXT_CAP), hint.height())

    def _shown_text(self) -> str:
        return self.fontMetrics().elidedText(
            self._full, Qt.ElideRight, max(0, self.contentsRect().width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        shown = self._shown_text()
        if shown != self.text():
            # setText re-asks for the size: the hints above stay the same
            super().setText(shown)


def run_card_meta(target, recon, cur, acc, fin, total, last_used) -> str:
    """The third line of a run's card: its target, its patch counts in
    words and the day it was last used."""
    target = str(target or "").strip() or "—"
    if int(total or 0) <= 0:
        counts = "no patches yet"
    else:
        counts = (f"{recon} of {total} patches reconstructed, {cur} in "
                  f"curation, {acc} accepted, {fin} finalized")
    return f"{target}  ·  {counts}  ·  last used {last_used}"


# ----------------------------------------------------------------------------
# Dialog
# ----------------------------------------------------------------------------

class ManageRunsPanel(QDialog):
    """Card-list panel for managing all Step 3 runs in a workspace."""

    def __init__(
        self,
        run_summaries: List[Dict],
        active_run_id: str,
        on_switch: Optional[Callable[[str], None]] = None,
        on_edit: Optional[Callable[[str, Dict], bool]] = None,
        on_archive: Optional[Callable[[str], bool]] = None,
        on_unarchive: Optional[Callable[[str], bool]] = None,
        on_delete: Optional[Callable[[str], bool]] = None,
        on_clean_intermediates: Optional[Callable[[str], bool]] = None,
        find_dependents_callback: Optional[Callable[[str], List[str]]] = None,
        on_convert_layout: Optional[Callable[[], bool]] = None,
        is_unified: bool = False,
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
        self._on_clean_intermediates = on_clean_intermediates
        self._find_dependents = find_dependents_callback
        # Phase 7: workspace-level "Convert to unified layout" migration.
        self._on_convert_layout = on_convert_layout
        self._is_unified = bool(is_unified)
        self._summaries_provider: Optional[Callable[[], List[Dict]]] = None

        self._cancel_style = _DIALOG_BTN_CANCEL
        self._confirm_style = _DIALOG_BTN_CONFIRM

        self.setWindowTitle(MANAGE_TITLE)
        self.setStyleSheet(DIALOG_SHEET)
        # No fixed minimum width: the layout's own minimum (every button at
        # its full word, see _build_ui) is the floor.
        self.setMinimumHeight(440)

        self._build_ui()
        self._wire_signals()
        self._refresh_table()
        self._open_at_default_width()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(*DIALOG_MARGINS)
        root.setSpacing(DIALOG_SPACING)

        title = QLabel(MANAGE_TITLE, parent=self)
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        root.addWidget(title)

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

        # Filter + search row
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
        self._refresh_btn = QPushButton("Refresh", parent=group)
        self._refresh_btn.setStyleSheet(RUN_BTN_STYLE)
        self._refresh_btn.setToolTip(
            "Read the runs from disk again.  Use it after you create, "
            "reconstruct or curate a run elsewhere in the panel."
        )
        filter_row.addWidget(self._refresh_btn)
        group_lay.addLayout(filter_row)

        self._list = QListWidget(parent=group)
        self._list.setSelectionMode(QListWidget.SingleSelection)
        self._list.setStyleSheet(list_style(AMBER))
        # a card is never cut: the list is as wide as its widest card
        # (``_fit_list_to_cards``), so it needs no sideways scroll bar
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # re-lay the cards out when the window is resized: Qt's default
        # (Fixed) keeps each card at the width it first had, so a narrowed
        # window cut the cards' right end (the "active" tag) off.  Adjust
        # does it on a timer; ``resizeEvent`` does it at once.
        self._list.setResizeMode(QListWidget.ResizeMode.Adjust)
        group_lay.addWidget(self._list, 1)

        self._selection_label = QLabel(MANAGE_NONE_PICKED, parent=group)
        self._selection_label.setStyleSheet(SELECTION_NONE_STYLE)
        # wraps: a long run name never widens the window
        self._selection_label.setWordWrap(True)
        group_lay.addWidget(self._selection_label)

        # The buttons that act on the picked run
        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        self._switch_btn = QPushButton("Switch to", parent=group)
        self._switch_btn.setStyleSheet(RUN_BTN_STYLE)
        self._switch_btn.setEnabled(False)
        self._switch_btn.setToolTip(
            "Work on the picked run: this window closes and the panel loads "
            "that run's patches.  Greyed when you are already on it."
        )
        self._edit_btn = QPushButton("Edit Metadata", parent=group)
        self._edit_btn.setStyleSheet(RUN_BTN_STYLE)
        self._edit_btn.setEnabled(False)
        self._edit_btn.setToolTip(
            "Change the picked run's display name, target and description.  "
            "The folder name and segmentation tool stay as they are.  "
            "Greyed for the default run."
        )
        self._archive_btn = QPushButton("Archive", parent=group)
        self._archive_btn.setStyleSheet(RUN_BTN_STYLE)
        self._archive_btn.setEnabled(False)
        self._archive_btn.setToolTip(
            "Hide the picked run from the Run picker.  Its models and "
            "labels stay on disk; Unarchive brings it back.  Greyed for the "
            "default run and the run you are on."
        )
        self._unarchive_btn = QPushButton("Unarchive", parent=group)
        self._unarchive_btn.setStyleSheet(RUN_BTN_STYLE)
        self._unarchive_btn.setEnabled(False)
        self._unarchive_btn.setVisible(False)
        self._unarchive_btn.setToolTip(
            "Put the picked archived run back in the Run picker."
        )
        self._delete_btn = QPushButton("Delete", parent=group)
        self._delete_btn.setStyleSheet(DELETE_BTN_STYLE)
        self._delete_btn.setEnabled(False)
        self._delete_btn.setToolTip(
            "Remove the picked run from disk for good: its reconstructed "
            "and curated labels go with it.  Greyed for the default run and "
            "the run you are on.  Cannot be undone."
        )
        self._clean_btn = QPushButton("Clean intermediates", parent=group)
        self._clean_btn.setStyleSheet(RUN_BTN_STYLE)
        self._clean_btn.setEnabled(False)
        self._clean_btn.setToolTip(
            "Free disk space: delete the picked run's saved Cellpose "
            "predictions for the patches it has reconstructed.  The "
            "reconstructed and curated labels stay; Predict makes the "
            "predictions again if you need them."
        )
        # Hide entirely if no clean callback was injected (back-compat).
        self._clean_btn.setVisible(self._on_clean_intermediates is not None)
        action_row.addWidget(self._switch_btn)
        action_row.addWidget(self._edit_btn)
        action_row.addWidget(self._archive_btn)
        action_row.addWidget(self._unarchive_btn)
        action_row.addWidget(self._delete_btn)
        action_row.addWidget(self._clean_btn)
        action_row.addStretch(1)
        group_lay.addLayout(action_row)
        root.addWidget(group, 1)

        # The foot: the workspace-wide action, then Close.
        foot = QHBoxLayout()
        foot.setSpacing(DIALOG_SPACING)
        # Phase 7: workspace-level (selection-INDEPENDENT) "Convert to
        # unified layout" button.  Deliberately NOT registered in
        # _update_action_buttons — its enablement depends only on whether the
        # workspace is already unified, never on the selected row.
        self._convert_btn = QPushButton("Convert to unified layout", parent=self)
        self._convert_btn.setStyleSheet(RUN_BTN_STYLE)
        if self._is_unified:
            self._convert_btn.setEnabled(False)
            self._convert_btn.setToolTip("Already unified")
        else:
            self._convert_btn.setToolTip(
                "Move the default run's files into runs/default/, beside "
                "the other runs.  A backup is taken first.  Optional, and "
                "it cannot be reversed."
            )
        # Hide the button entirely if no migration callback was injected.
        self._convert_btn.setVisible(self._on_convert_layout is not None)
        foot.addWidget(self._convert_btn)
        foot.addStretch(1)
        self._close_btn = QPushButton("Close", parent=self)
        self._close_btn.setStyleSheet(self._cancel_style)
        foot.addWidget(self._close_btn)
        # The button style's min-width would let the layout squeeze a button
        # below its own word; hold each at its size hint so the narrowest
        # window still shows every word whole and side by side.
        for btn in (self._refresh_btn, self._switch_btn, self._edit_btn,
                    self._archive_btn, self._unarchive_btn, self._delete_btn,
                    self._clean_btn, self._convert_btn, self._close_btn):
            btn.setMinimumWidth(btn.sizeHint().width())
        root.addLayout(foot)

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
        self._clean_btn.clicked.connect(self._on_clean_intermediates_clicked)
        self._close_btn.clicked.connect(self.accept)
        self._refresh_btn.clicked.connect(self._on_refresh_clicked)
        self._convert_btn.clicked.connect(self._on_convert_clicked)

    def _on_refresh_clicked(self):
        self._reload_from_callback()

    def _on_convert_clicked(self):
        """Workspace-level: convert the default run to the nested layout.

        Confirms (destructive-ish — moves real reconstruction data, but a
        backup is taken first), invokes the controller-injected
        ``on_convert_layout`` callback, then refreshes the panel.  On
        success the button disables (already-unified).
        """
        if self._on_convert_layout is None or self._is_unified:
            return
        if not self._confirm(
            "Convert to unified layout?",
            "This MOVES your default-run data (reconstructions, QC, curation, "
            "prediction cache, refinement) into runs/default/ — the symmetric "
            "nested layout.\n\nA full backup is taken first, and the migration "
            "rolls back automatically if anything fails.  The 3D annotator "
            "must be closed and no Step-3 operation may be running.\n\n"
            "Continue?",
            confirm_text="Convert",
        ):
            return
        try:
            ok = bool(self._on_convert_layout())
        except Exception as e:  # noqa: BLE001
            self._show_error("Convert failed", str(e))
            return
        if ok:
            self._is_unified = True
            self._convert_btn.setEnabled(False)
            self._convert_btn.setToolTip("Already unified")
            self._reload_from_callback()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        try:
            self._list.doItemsLayout()
        except RuntimeError:
            pass

    def showEvent(self, event):
        """Refresh-on-show so a re-opened panel never shows a stale snapshot."""
        super().showEvent(event)
        if getattr(self, "_summaries_provider", None) is not None:
            try:
                self._reload_from_callback()
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] Manage Runs auto-refresh failed: {e}")

    # ------------------------------------------------------------------
    # Card population
    # ------------------------------------------------------------------

    def _is_default(self, summary: Dict) -> bool:
        return str(summary.get("run_id", "")) == DEFAULT_RUN_ID

    def _make_run_card(self, summary: Dict) -> QWidget:
        """Build a card widget for one run.

        Layout:
          ●  {run_handle}                         [active | archived]
             {display_name}
             {target} · the patch counts in words · last used {date}
        """
        from napari_epicycle.ui_shell.theme import tier_pill_style

        is_active = summary.get("is_active", False)
        archived = summary.get("archived", False)
        run_handle = str(summary.get("run_id", ""))
        display_name = str(summary.get("display_name", "")) or run_handle
        target = str(summary.get("target", "")) or "—"
        counts = summary.get("patch_counts") or {}
        recon = counts.get("reconstructed", 0)
        cur = counts.get("curated", 0)
        acc = counts.get("accepted", 0)
        fin = counts.get("finalized", 0)
        total = counts.get("total", 0)
        mtime = summary.get("last_activity_iso") or "—"
        mtime_short = mtime[:10] if len(mtime) >= 10 else mtime

        card = QWidget(parent=self._list)
        card.setStyleSheet("QWidget { background-color: transparent; }")
        row = QHBoxLayout(card)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(10)

        dot = QLabel("●" if is_active else " ", parent=card)
        dot.setFixedWidth(14)
        dot.setStyleSheet(
            f"color: {AMBER}; font-size: 14px; font-weight: bold;"
            " background: transparent; border: none;"
            if is_active else
            "color: transparent; background: transparent; border: none;"
        )
        row.addWidget(dot, 0, Qt.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        handle_label = _ElidedLabel(run_handle, parent=card)
        handle_color = PANEL_HELP_COLOR if archived else PANEL_BRIGHT_COLOR
        handle_label.setStyleSheet(
            f"color: {handle_color}; font-size: 12px; font-weight: bold;"
            " background: transparent; border: none;"
        )
        text_col.addWidget(handle_label)

        display_label = _ElidedLabel(display_name, parent=card)
        display_color = PANEL_ZERO_COLOR if archived else PANEL_ROW_LABEL_COLOR
        display_label.setStyleSheet(
            f"color: {display_color}; font-size: 11px;"
            " background: transparent; border: none;"
        )
        text_col.addWidget(display_label)

        meta = run_card_meta(target, recon, cur, acc, fin, total,
                             mtime_short)
        meta_label = _ElidedLabel(meta, parent=card)
        meta_color = PANEL_ZERO_COLOR if archived else PANEL_HELP_COLOR
        meta_label.setStyleSheet(
            f"color: {meta_color}; font-size: 10px;"
            " background: transparent; border: none;"
        )
        text_col.addWidget(meta_label)

        row.addLayout(text_col, 1)

        if archived:
            badge = QLabel("archived", parent=card)
            badge.setStyleSheet(tier_pill_style(PANEL_HELP_COLOR))
        elif is_active:
            badge = QLabel("active", parent=card)
            badge.setStyleSheet(tier_pill_style(AMBER))
        else:
            badge = QLabel("", parent=card)
            badge.setStyleSheet("background: transparent; border: none;")
        badge.setAlignment(Qt.AlignCenter)
        row.addWidget(badge, 0, Qt.AlignVCenter)

        return card

    def _refresh_table(self, *args):
        """Re-populate from self._summaries with current filter + search."""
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
            # the row asks only for the card's minimum width: the list
            # gives it the viewport's width, and a long line is cut to it
            item.setSizeHint(QSize(card.minimumSizeHint().width(),
                                   card.sizeHint().height()))
            item.setData(Qt.UserRole, s)
            self._list.addItem(item)
            self._list.setItemWidget(item, card)

        self._fit_list_to_cards()
        self._list.clearSelection()
        self._update_action_buttons(None)
        self._selection_label.setText(MANAGE_NONE_PICKED)
        self._selection_label.setStyleSheet(SELECTION_NONE_STYLE)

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
        # the list's own padding and its rows' (list_style: 2 px + 6 px a side)
        pad = 2 * (2 + 6) + 4
        self._list.setMinimumWidth(widest + frame + bar + pad)

    def _open_at_default_width(self) -> None:
        """Open at ``DEFAULT_WIDTH``, never under the content's minimum
        and never wider than the screen the window is on."""
        width = max(DEFAULT_WIDTH, self.minimumSizeHint().width())
        try:
            screen = self.screen() if hasattr(self, "screen") else None
            if screen is not None:
                width = min(width, int(screen.availableGeometry().width()
                                       * 0.95))
        except Exception:
            pass
        width = max(width, self.minimumSizeHint().width())
        self.resize(width, max(self.height(), self.sizeHint().height()))

    def _selected_summary(self) -> Optional[Dict]:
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
            active_suffix = (" — the run you are on"
                             if summary.get("is_active") else "")
            archived_suffix = " (archived)" if summary.get("archived") else ""
            if display != slug:
                label = f"Picked: {display} (folder: {slug})"
            else:
                label = f"Picked: {slug}"
            self._selection_label.setText(
                f"{label}{active_suffix}{archived_suffix}"
            )

    def _update_action_buttons(self, summary: Optional[Dict]):
        if summary is None:
            self._switch_btn.setEnabled(False)
            self._edit_btn.setEnabled(False)
            self._archive_btn.setEnabled(False)
            self._archive_btn.setVisible(True)
            self._unarchive_btn.setVisible(False)
            self._unarchive_btn.setEnabled(False)
            self._delete_btn.setEnabled(False)
            self._clean_btn.setEnabled(False)
            return
        run_id = str(summary.get("run_id", ""))
        is_archived = bool(summary.get("archived", False))
        enablement = _action_enablement(
            run_id,
            self._active_run_id,
            is_default=self._is_default(summary),
            is_archived=is_archived,
        )
        self._switch_btn.setEnabled(enablement["switch"])
        self._edit_btn.setEnabled(enablement["edit"])
        self._archive_btn.setEnabled(enablement["archive"])
        self._archive_btn.setVisible(not is_archived)
        self._unarchive_btn.setEnabled(enablement["unarchive"])
        self._unarchive_btn.setVisible(is_archived)
        self._delete_btn.setEnabled(enablement["delete"])
        self._clean_btn.setEnabled(enablement["clean"])

    def _on_double_click(self, _item):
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
        except Exception as e:  # noqa: BLE001
            self._show_error("Switch failed", str(e))
            return
        self.accept()

    def _on_edit_clicked(self):
        summary = self._selected_summary()
        if summary is None or self._on_edit is None:
            return
        slug = summary["run_id"]
        other_names = [
            (s.get("display_name") or "")
            for s in self._summaries
            if s.get("run_id") != slug
        ]
        dlg = EditRunMetadataDialog(
            slug=slug,
            current_display_name=summary.get("display_name", slug),
            current_target=summary.get("target", "") or "",
            current_backend=summary.get("backend", "cellpose"),
            current_description=summary.get("description", "") or "",
            existing_display_names=other_names,
            parent=self,
        )
        if not dlg.exec_():
            return
        updates = dlg.get_updates()
        if not updates:
            return
        try:
            ok = self._on_edit(slug, updates)
        except Exception as e:  # noqa: BLE001
            self._show_error("Edit failed", str(e))
            return
        if ok:
            self._reload_from_callback()

    def _on_archive_clicked(self):
        summary = self._selected_summary()
        if summary is None or self._on_archive is None:
            return
        slug = summary["run_id"]
        display = (summary.get("display_name") or "").strip() or slug
        label = f"{display} (folder: {slug})" if display != slug else slug
        if not self._confirm(
            "Archive run?",
            f"Archive {label}?  It'll be hidden from the active picker but "
            f"preserved on disk.  You can unarchive any time.",
            confirm_text="Archive",
        ):
            return
        try:
            ok = self._on_archive(slug)
        except Exception as e:  # noqa: BLE001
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
        except Exception as e:  # noqa: BLE001
            self._show_error("Unarchive failed", str(e))
            return
        if ok:
            self._reload_from_callback()

    def _on_delete_clicked(self):
        summary = self._selected_summary()
        if summary is None or self._on_delete is None:
            return
        slug = summary["run_id"]
        display = (summary.get("display_name") or "").strip() or slug
        label = f"{display} (folder: {slug})" if display != slug else slug

        # Provenance dependency check.  Step 3 uses copy-on-reuse, so a
        # dependent does NOT need the source on disk — this is a SOFT
        # warn folded into the confirm body, NOT a hard block.
        dependents: List[str] = []
        if self._find_dependents is not None:
            try:
                dependents = list(self._find_dependents(slug) or [])
            except Exception:  # noqa: BLE001
                dependents = []

        counts = summary.get("patch_counts") or {}
        recon = counts.get("reconstructed", 0)
        cur = counts.get("curated", 0)
        acc = counts.get("accepted", 0)
        fin = counts.get("finalized", 0)

        body = (
            f"Permanently delete run {label}?\n\n"
            f"This will remove:\n"
            f"  • {recon} reconstructed + {cur} in-curation patch(es)\n"
            f"  • {acc} accepted + {fin} finalized patch(es)\n"
            f"  • The run's QC features + run manifest\n\n"
        )
        if _should_warn_dependents(dependents):
            body += (
                f"NOTE: {len(dependents)} other run(s) record this run as "
                f"their init source:\n"
                + "\n".join(f"  • {d}" for d in dependents[:10])
                + (f"\n  ... and {len(dependents) - 10} more"
                   if len(dependents) > 10 else "")
                + "\n\nStep 3 copies the model into each run at create "
                "time, so those runs keep working — but their recorded "
                "lineage will point at a deleted run.\n\n"
            )
        body += "This action CANNOT be undone."

        if not self._confirm(
            "DELETE run?",
            body,
            confirm_text="Delete forever",
            destructive=True,
        ):
            return
        try:
            ok = self._on_delete(slug)
        except Exception as e:  # noqa: BLE001
            self._show_error("Delete failed", str(e))
            return
        if ok:
            self._reload_from_callback()

    def _on_clean_intermediates_clicked(self):
        """Free the selected run's reclaimable prediction cache.

        The CONFIRM dialog (with the size estimate) + the "nothing to clean"
        info modal are built in the CONTROLLER handler, which has the cache
        summary — so the panel just invokes the injected callback and
        refreshes the cards on success.
        """
        summary = self._selected_summary()
        if summary is None or self._on_clean_intermediates is None:
            return
        slug = summary["run_id"]
        try:
            ok = self._on_clean_intermediates(slug)
        except Exception as e:  # noqa: BLE001
            self._show_error("Clean intermediates failed", str(e))
            return
        if ok:
            self._reload_from_callback()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _reload_from_callback(self):
        """Re-fetch summaries via the injected provider + refresh cards."""
        if callable(self._summaries_provider):
            try:
                self._summaries = self._summaries_provider()
            except Exception as e:  # noqa: BLE001
                print(f"[WARN] Manage Runs summaries reload failed: {e}")
        self._refresh_table()

    def set_summaries_provider(self, provider: Callable[[], List[Dict]]):
        """Inject a 0-arg callable that returns fresh summaries."""
        self._summaries_provider = provider

    def _show_error(self, title: str, body: str):
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.setStyleSheet(DIALOG_SHEET)
        dlg.setMinimumWidth(480)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(*DIALOG_MARGINS)
        layout.setSpacing(DIALOG_SPACING)
        title_lbl = QLabel(title, parent=dlg)
        title_lbl.setStyleSheet(
            DIALOG_TITLE_STYLE + f" color: {PANEL_ERROR_TEXT_COLOR};"
        )
        layout.addWidget(title_lbl)
        body_lbl = QLabel(body, parent=dlg)
        body_lbl.setWordWrap(True)
        body_lbl.setStyleSheet(DIALOG_LABEL_STYLE)
        layout.addWidget(body_lbl)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        ok_btn = QPushButton("OK", parent=dlg)
        ok_btn.setStyleSheet(_DIALOG_BTN_CANCEL)
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(ok_btn)
        layout.addLayout(btn_row)
        dlg.exec_()

    def _confirm(self, title: str, body: str, confirm_text: str = "Confirm",
                 destructive: bool = False) -> bool:
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        dlg.setStyleSheet(DIALOG_SHEET)
        dlg.setMinimumWidth(440)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(*DIALOG_MARGINS)
        layout.setSpacing(DIALOG_SPACING)
        title_lbl = QLabel(title, parent=dlg)
        color = PANEL_ERROR_TEXT_COLOR if destructive else AMBER
        title_lbl.setStyleSheet(DIALOG_TITLE_STYLE + f" color: {color};")
        layout.addWidget(title_lbl)
        body_lbl = QLabel(body, parent=dlg)
        body_lbl.setWordWrap(True)
        body_lbl.setStyleSheet(DIALOG_LABEL_STYLE)
        layout.addWidget(body_lbl)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel", parent=dlg)
        cancel_btn.setStyleSheet(_DIALOG_BTN_CANCEL)
        cancel_btn.setDefault(True)
        cancel_btn.clicked.connect(dlg.reject)
        btn_row.addWidget(cancel_btn)
        confirm_btn = QPushButton(confirm_text, parent=dlg)
        if destructive:
            confirm_btn.setStyleSheet(_DIALOG_BTN_CONFIRM_RED)
        else:
            confirm_btn.setStyleSheet(_DIALOG_BTN_CONFIRM)
        confirm_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(confirm_btn)
        layout.addLayout(btn_row)
        return dlg.exec_() == QDialog.Accepted


# ----------------------------------------------------------------------------
# Sub-dialog: Edit Metadata
# ----------------------------------------------------------------------------

class EditRunMetadataDialog(QDialog):
    """Sub-dialog for editing display_name / target / description.

    Slug + backend are shown but greyed (immutable).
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
        _names = list(existing_display_names or [])
        self._other_display_names_lower = {
            n.strip().lower() for n in _names
            if n and n.strip().lower() != (current_display_name or "").strip().lower()
        }
        self._updates: Dict = {}

        self._cancel_style = _DIALOG_BTN_CANCEL
        self._confirm_style = _DIALOG_BTN_CONFIRM

        _title_display = (current_display_name or "").strip() or slug
        self.setWindowTitle(f"Edit Run: {_title_display}")
        self.setStyleSheet(DIALOG_SHEET + dialog_text_area_style(AMBER))
        self.setMinimumWidth(440)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(*DIALOG_MARGINS)
        layout.setSpacing(DIALOG_SPACING)

        title = QLabel(
            f"Edit Metadata — {_title_display} (folder: {slug})",
            parent=self,
        )
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        # wraps: a long run name never widens the window
        title.setWordWrap(True)
        layout.addWidget(title)

        subtitle = QLabel(
            "Type a new display name, target or description, then press "
            "Save Changes.  The folder name and the "
            "segmentation tool stay as they are: they say which run this is.",
            parent=self,
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(PANEL_HELP_STYLE)
        layout.addWidget(subtitle)

        group = make_dialog_group("Run details", parent=self)
        form = QFormLayout(group)
        form.setContentsMargins(8, 12, 8, 8)
        form.setSpacing(DIALOG_SPACING)
        slug_lbl = QLabel(slug, parent=group)
        # the folder name: the dialog family's path text
        slug_lbl.setStyleSheet(DIALOG_PATH_STYLE)
        form.addRow("Folder name:", slug_lbl)
        backend_lbl = QLabel(current_backend, parent=group)
        backend_lbl.setStyleSheet(PANEL_HELP_STYLE)
        form.addRow("Segmentation tool:", backend_lbl)
        self._display_name_edit = QLineEdit(current_display_name, parent=group)
        form.addRow("Display name:", self._display_name_edit)
        self._target_edit = QLineEdit(current_target, parent=group)
        self._target_edit.setPlaceholderText("e.g. cells, nuclei, membrane")
        form.addRow("Target:", self._target_edit)
        self._description_edit = QPlainTextEdit(parent=group)
        self._description_edit.setMaximumHeight(80)
        self._description_edit.setPlaceholderText(
            "Optional notes about this run's purpose."
        )
        if self._original_description:
            self._description_edit.setPlainText(self._original_description)
        form.addRow("Description:", self._description_edit)
        layout.addWidget(group)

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
        layout.addLayout(btn_row)

    def _on_save(self):
        display_name = self._display_name_edit.text().strip()
        if not display_name:
            from qtpy.QtWidgets import QMessageBox
            QMessageBox.warning(
                self, "Display name required",
                "Display name cannot be empty.  Use the folder name if you "
                "want the human-readable name to match the filesystem name.",
            )
            return

        if display_name.lower() in self._other_display_names_lower:
            from qtpy.QtWidgets import QMessageBox
            res = QMessageBox.question(
                self, "Display name already in use",
                f"Another run already has the display name "
                f"'{display_name}'.  Two runs with the same display name "
                f"will look identical in the Run picker — only the folder name "
                f"distinguishes them.\n\nUse this name anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if res != QMessageBox.Yes:
                return

        target = self._target_edit.text().strip()
        description = self._description_edit.toPlainText().strip()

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
    "_action_enablement",
    "_should_warn_dependents",
]
