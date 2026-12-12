"""Phase 8f — themed Qt dialog for importing external 2D image/mask pairs.

User flow:
1. Pick Manage ▾ → Import external pairs… in the Curation run row
2. Folder picker → user picks source folder
3. Suffix inputs: img + mask suffix (text fields with [Auto] suggest button)
4. Live preview: count of detected pairs + orphans + sample basenames
5. Target: bucket + round picker (defaults to active bucket's current round)
6. Optional: relabel basenames to EpiCycle convention (default ON)
7. Optional: overwrite collisions
8. Import → backend copies + writes inherited_from_external provenance

Per user feedback 2026-05-24: suffix is user-specified (not auto-detected
silently) for safety, with optional [Auto] button to suggest a default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional

from qtpy.QtCore import QSize, Qt
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.ui_shell._dialog_kit import (
    ICON_SIZE,
    MiddleElidedLabel,
    dialog_icon,
    fit_scroll_dialog,
    keep_on_screen,
    make_scroll_body,
)
from napari_epicycle.ui_shell.theme import (
    DIALOG_MARGINS,
    DIALOG_PATH_STYLE,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    PANEL_ERROR_TEXT_COLOR,
    PANEL_HELP_COLOR,
    PANEL_HELP_STYLE,
    PANEL_ROW_LABEL_STYLE,
    PANEL_WARN_COLOR,
    SECONDARY_BTN_STYLE,
    STEP2_ACCENT,
    _DIALOG_BTN_CANCEL,
    _DIALOG_BTN_CONFIRM,
    dialog_window_sheet,
    list_style,
    make_dialog_group,
    mark_dialog_wrap,
)

from . import _import_external_pairs as _ext
from ._switch_run_dialog import (
    ERROR_ICON,
    INFO_ICON,
    WARN_ICON,
    add_box_buttons,
    add_box_line,
    message_box,
    run_box,
)

from .ui._step2_text import (  # the window's words
    IMPORT_EXT_WINDOW_TITLE as WINDOW_TITLE,
    IMPORT_EXT_NO_FOLDER as NO_FOLDER,
    IMPORT_EXT_SUFFIXES_MUST_DIFFER as SUFFIXES_MUST_DIFFER,
    IMPORT_EXT_AXIS_2D_HINT as AXIS_2D_HINT,
    IMPORT_EXT_AXIS_3D_PICKED_2D as AXIS_3D_PICKED_2D,
    IMPORT_EXT_AXIS_LOOKS_LAST as AXIS_LOOKS_LAST,
    IMPORT_EXT_AXIS_LOOKS_FIRST as AXIS_LOOKS_FIRST,
    IMPORT_EXT_AXIS_TOO_MANY as AXIS_TOO_MANY,
    IMPORT_EXT_ORIENT_WINDOW_TITLE as ORIENT_WINDOW_TITLE,
    IMPORT_EXT_ORIENT_TITLE as ORIENT_TITLE,
    IMPORT_EXT_ORIENT_BODY as ORIENT_BODY,
    IMPORT_EXT_ORIENT_WARN as ORIENT_WARN,
    IMPORT_EXT_ORIENT_INFO as ORIENT_INFO,
    IMPORT_EXT_ORIENT_CONFIRM as ORIENT_CONFIRM,
)


# ----------------------------------------------------------------------------
# The look
# ----------------------------------------------------------------------------

#: the whole sheet of the window and its question
DIALOG_SHEET = dialog_window_sheet(STEP2_ACCENT)
#: the smallest the window gets: the title, a few rows and the buttons
MIN_HEIGHT = 300
#: the pair list shows about three cards
PAIR_LIST_MIN_HEIGHT = 300
#: the padding ``list_style`` gives each row (top / bottom, left / right):
#: a card shown in a row is drawn inside it
ROW_PAD = (3, 6)
#: the icon on Browse...
BROWSE_ICON = "fa5s.folder-open"
#: a status line's look per kind: (icon, its colour, the words' colour;
#: None = the line's plain style).  Any other kind is a plain line.
_KIND_LOOK = {
    "warn": (WARN_ICON, PANEL_WARN_COLOR, PANEL_WARN_COLOR),
    "error": (ERROR_ICON, PANEL_ERROR_TEXT_COLOR, PANEL_ERROR_TEXT_COLOR),
    "hint": (INFO_ICON, PANEL_HELP_COLOR, None),
}


def _set_icon_line(icon_lbl: QLabel, text_lbl: QLabel, kind: str,
                   plain_style: str) -> None:
    """Draw a status line as *kind*: "warn" / "error" in its colour with
    its icon beside it, "hint" with the info icon; anything else ("info",
    "plain") a plain line in *plain_style* with no icon."""
    look = _KIND_LOOK.get(kind)
    if look is None:
        icon_lbl.clear()
        icon_lbl.setVisible(False)
        text_lbl.setStyleSheet(plain_style)
        return
    icon_name, icon_color, text_color = look
    icon = dialog_icon(icon_name, icon_color)
    if icon is not None:
        icon_lbl.setPixmap(icon.pixmap(ICON_SIZE, ICON_SIZE))
    icon_lbl.setVisible(True)
    text_lbl.setStyleSheet(
        plain_style if text_color is None else
        f"color: {text_color}; font-size: 11px; background: transparent;")


class ImportExternalPairsDialog(QDialog):
    """Dialog for importing external image/mask pairs into a run."""

    def __init__(
        self,
        *,
        active_run_id: str,
        suggest_target_round_callback: Optional[Callable[[str], int]] = None,
        active_display_name: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._active_run_id = active_run_id
        # 2026-05-25 terminology sweep: prefer display_name in subtitle.
        _dn = (active_display_name or "").strip()
        self._active_display_name = _dn if _dn else active_run_id
        self._suggest_target_round = suggest_target_round_callback
        self._result: Optional[dict] = None
        self._current_folder: str = ""
        self._current_pairs: List[Dict] = []

        # 2026-05-25 Group G: 300ms debounce on suffix-field typing.
        # Previously every keystroke triggered a full _rescan_pairs +
        # thumbnail rebuild.  Typing "img" decoded everything 3x.  Now:
        # consecutive keystrokes collapse to a single rescan after the
        # user pauses for 300ms.  setSingleShot + start() resets the
        # timer on each call — standard Qt debounce idiom.
        from qtpy.QtCore import QTimer
        self._suffix_debounce_timer = QTimer(self)
        self._suffix_debounce_timer.setSingleShot(True)
        self._suffix_debounce_timer.timeout.connect(self._rescan_pairs)

        self._cancel_style = _DIALOG_BTN_CANCEL
        self._confirm_style = _DIALOG_BTN_CONFIRM

        self.setWindowTitle(WINDOW_TITLE)
        self.setStyleSheet(DIALOG_SHEET)
        # No fixed minimum width: the layout's own minimum keeps the
        # "Source channel axis:" label beside its three choices.
        self.setMinimumHeight(MIN_HEIGHT)
        self.setSizeGripEnabled(True)

        self._build_ui()
        self._wire_signals()
        # Initial state — buttons disabled until folder picked
        self._update_import_state()
        # Sized again at the first show, for the screen it opens on.
        self._fitted_on_show = False
        self._fit_to_screen()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        # A fixed title row and a fixed button row; the form scrolls
        # between them, so the window fits a short screen and Import /
        # Cancel stay in view.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(*DIALOG_MARGINS)
        outer.setSpacing(DIALOG_SPACING)

        title = QLabel(WINDOW_TITLE, parent=self)
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        # the window's ``?`` on its title row (its guide's how-to)
        from ._step2_help import title_row_with_help
        _title_row, self.help_btn = title_row_with_help(
            self, title, "import_external")
        outer.addLayout(_title_row)

        self._body_scroll, body, root = make_scroll_body(self)
        mark_dialog_wrap(self._body_scroll.viewport())
        self._body = body

        # 2026-05-25 terminology sweep: prefer display_name + handle as parens.
        if self._active_display_name != self._active_run_id:
            _target_str = f"{self._active_display_name} (handle: {self._active_run_id})"
        else:
            _target_str = self._active_run_id
        subtitle = QLabel(
            f"Import 2D image+mask pairs from outside EpiCycle into run "
            f"{_target_str}.  Useful when you have curated "
            f"training data from another tool and want to reuse it here.",
            parent=body,
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(PANEL_HELP_STYLE)
        root.addWidget(subtitle)

        # Three groups: Source / Detected pairs / Target.

        # ===== Source (folder + pair convention + channel layout) =====
        src_group = make_dialog_group("Source", parent=body)
        src_v = QVBoxLayout(src_group)
        src_v.setContentsMargins(8, 12, 8, 8)
        src_v.setSpacing(6)

        folder_row = QHBoxLayout()
        folder_row.setSpacing(6)
        # the folder: the family's path text, cut in the middle when it is
        # long (the whole path on hover), so it never widens the window
        self._folder_label = MiddleElidedLabel(NO_FOLDER, parent=src_group)
        self._folder_label.setStyleSheet(DIALOG_PATH_STYLE)
        folder_row.addWidget(self._folder_label, 1)
        self._browse_btn = QPushButton("Browse...", parent=src_group)
        self._browse_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        _folder_icon = dialog_icon(BROWSE_ICON)
        if _folder_icon is not None:
            self._browse_btn.setIcon(_folder_icon)
        folder_row.addWidget(self._browse_btn)
        src_v.addLayout(folder_row)

        conv_form = QFormLayout()
        conv_form.setSpacing(6)
        img_row = QHBoxLayout()
        img_row.setSpacing(6)
        self._img_suffix_edit = QLineEdit("_img.tif", parent=src_group)
        self._img_suffix_edit.setPlaceholderText("e.g. _img.tif, _raw.tif, .tif")
        img_row.addWidget(self._img_suffix_edit, 1)
        self._auto_btn = QPushButton("Auto", parent=src_group)
        self._auto_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        self._auto_btn.setToolTip(
            "Scan the source folder + suggest the most likely suffix "
            "convention based on what's there."
        )
        img_row.addWidget(self._auto_btn)
        conv_form.addRow("Image suffix:", img_row)

        self._mask_suffix_edit = QLineEdit("_mask.tif", parent=src_group)
        self._mask_suffix_edit.setPlaceholderText("e.g. _mask.tif, _label.tif, _gt.tif")
        conv_form.addRow("Mask suffix:", self._mask_suffix_edit)
        src_v.addLayout(conv_form)

        conv_hint = QLabel(
            "Pairs are detected by basename matching: e.g. for img suffix "
            "'_img.tif' + mask suffix '_mask.tif', file 'patch_42_img.tif' "
            "pairs with 'patch_42_mask.tif'.",
            parent=src_group,
        )
        conv_hint.setWordWrap(True)
        conv_hint.setStyleSheet(PANEL_HELP_STYLE)
        src_v.addWidget(conv_hint)

        # Channel layout (Phase 8f Tier 2 polish 2026-05-24) — channel-axis
        # radio.  EpiCycle is channel-first (n_channels = shape[0]).
        ch_form = QFormLayout()
        ch_form.setSpacing(6)
        self._channel_axis_group = QButtonGroup(self)
        ch_axis_row = QHBoxLayout()
        ch_axis_row.setContentsMargins(0, 0, 0, 0)
        self._channel_axis_first = QRadioButton(
            "Channels first (C, H, W)", parent=src_group
        )
        self._channel_axis_first.setChecked(True)
        self._channel_axis_first.setToolTip(
            "Your source images have channels as the FIRST axis — e.g., "
            "shape (2, 1024, 1024) for [nuclei, membrane].  This is "
            "EpiCycle's native convention; no transpose needed."
        )
        self._channel_axis_last = QRadioButton(
            "Channels last (H, W, C)", parent=src_group
        )
        self._channel_axis_last.setToolTip(
            "Your source images have channels as the LAST axis — e.g., "
            "shape (1024, 1024, 3) for RGB or similar.  Common from "
            "QuPath / Fiji exports.  EpiCycle will transpose each image "
            "to channels-first on copy."
        )
        self._channel_axis_none = QRadioButton(
            "2D / grayscale (no channel axis)", parent=src_group
        )
        self._channel_axis_none.setToolTip(
            "Your source images are single-channel 2D arrays — e.g., "
            "shape (1024, 1024).  No transpose needed."
        )
        for rb in (self._channel_axis_first,
                   self._channel_axis_last,
                   self._channel_axis_none):
            self._channel_axis_group.addButton(rb)
            ch_axis_row.addWidget(rb)
        ch_axis_row.addStretch(1)
        # an inert wrapper: named, so the dialog's ground shows through it
        # and no unscoped rule reaches anything inside
        ch_axis_widget = mark_dialog_wrap(QWidget(parent=src_group))
        ch_axis_widget.setLayout(ch_axis_row)
        ch_form.addRow("Source channel axis:", ch_axis_widget)
        src_v.addLayout(ch_form)
        ch_hint = QLabel(
            "EpiCycle's Cellpose pipeline expects channels-first.  "
            "Channel-last sources are auto-transposed on copy.  Detected "
            "shape per pair is shown in the Dimensions column below.",
            parent=src_group,
        )
        ch_hint.setWordWrap(True)
        ch_hint.setStyleSheet(PANEL_HELP_STYLE)
        src_v.addWidget(ch_hint)

        root.addWidget(src_group)

        # ===== Detected pairs =====
        pairs_group = make_dialog_group("Detected pairs", parent=body)
        pairs_v = QVBoxLayout(pairs_group)
        pairs_v.setContentsMargins(8, 12, 8, 8)
        pairs_v.setSpacing(6)

        # the scan's status line: an icon beside it when it warns
        status_row = QHBoxLayout()
        status_row.setContentsMargins(0, 0, 0, 0)
        status_row.setSpacing(6)
        self._status_icon = QLabel(parent=pairs_group)
        self._status_icon.setFixedWidth(ICON_SIZE + 4)
        self._status_icon.setStyleSheet(
            "background: transparent; padding-top: 2px;")
        self._status_icon.setAlignment(Qt.AlignmentFlag.AlignHCenter
                                       | Qt.AlignmentFlag.AlignTop)
        self._status_icon.setVisible(False)
        status_row.addWidget(self._status_icon, 0, Qt.AlignmentFlag.AlignTop)
        self._preview_status = QLabel(
            "Pick a source folder to scan for pairs.", parent=pairs_group,
        )
        self._preview_status.setWordWrap(True)
        self._preview_status.setStyleSheet(PANEL_ROW_LABEL_STYLE)
        status_row.addWidget(self._preview_status, 1)
        pairs_v.addLayout(status_row)

        # the channel-axis check of the first pair (hidden when it agrees)
        axis_row = QHBoxLayout()
        axis_row.setContentsMargins(0, 0, 0, 0)
        axis_row.setSpacing(6)
        self._axis_icon = QLabel(parent=pairs_group)
        self._axis_icon.setFixedWidth(ICON_SIZE + 4)
        self._axis_icon.setStyleSheet(
            "background: transparent; padding-top: 2px;")
        self._axis_icon.setAlignment(Qt.AlignmentFlag.AlignHCenter
                                     | Qt.AlignmentFlag.AlignTop)
        axis_row.addWidget(self._axis_icon, 0, Qt.AlignmentFlag.AlignTop)
        self._axis_warning = QLabel("", parent=pairs_group)
        self._axis_warning.setWordWrap(True)
        axis_row.addWidget(self._axis_warning, 1)
        self._axis_icon.setVisible(False)
        self._axis_warning.setVisible(False)
        pairs_v.addLayout(axis_row)

        # 2026-05-25 Group E: per-row checkboxes (parity with cherry-pick).
        select_row = QHBoxLayout()
        select_row.setSpacing(6)
        self._select_all_btn = QPushButton("Select All", parent=pairs_group)
        self._select_all_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        self._select_none_btn = QPushButton("Select None", parent=pairs_group)
        self._select_none_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        self._selection_count_label = QLabel("0 selected", parent=pairs_group)
        self._selection_count_label.setStyleSheet(
            PANEL_ROW_LABEL_STYLE + " padding-left: 8px;")
        select_row.addWidget(self._select_all_btn)
        select_row.addWidget(self._select_none_btn)
        select_row.addWidget(self._selection_count_label)
        select_row.addStretch(1)
        pairs_v.addLayout(select_row)

        self._pair_list = QListWidget(parent=pairs_group)
        self._pair_list.setSelectionMode(QListWidget.NoSelection)
        self._pair_list.setMinimumHeight(PAIR_LIST_MIN_HEIGHT)
        self._pair_list.setStyleSheet(list_style(STEP2_ACCENT))
        # the cards follow the list's width: a badge is never pushed out
        self._pair_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._pair_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        pairs_v.addWidget(self._pair_list)
        root.addWidget(pairs_group)

        # ===== Target =====
        target_group = make_dialog_group(
            f"Target — '{self._active_run_id}'", parent=body,
        )
        target_form = QFormLayout(target_group)
        target_form.setContentsMargins(8, 12, 8, 8)
        target_form.setSpacing(6)

        self._target_bucket_combo = QComboBox(parent=target_group)
        self._target_bucket_combo.addItems(["lateral", "axial"])
        target_form.addRow("Target bucket:", self._target_bucket_combo)

        self._target_round_spin = QSpinBox(parent=target_group)
        self._target_round_spin.setRange(0, 99)
        self._target_round_spin.setValue(0)
        target_form.addRow("Target round index:", self._target_round_spin)

        self._relabel_check = QCheckBox(
            "Rename pairs to EpiCycle's filename convention (recommended)",
            parent=target_group,
        )
        self._relabel_check.setChecked(True)
        self._relabel_check.setToolTip(
            "EpiCycle's slice list expects filenames like "
            "'{stack}_{VIEW}_z{N:04d}_img.tif'.  With this ON (default), "
            "your source pairs are copied with renamed basenames like "
            "'ext_{your_basename}_XY_z0000_img.tif' so they parse + show "
            "up correctly in the Slices list.\n\n"
            "Uncheck only if your source filenames ALREADY follow the "
            "EpiCycle pattern (rare for data from outside the plugin)."
        )
        target_form.addRow("", self._relabel_check)

        self._overwrite_check = QCheckBox(
            "Overwrite existing pairs (default: skip duplicates)",
            parent=target_group,
        )
        self._overwrite_check.setToolTip(
            "If a pair with the same target label already exists in the "
            "destination round (from a previous import or native curation), "
            "the default is to SKIP it (preserve what's there).  Check this "
            "to overwrite the existing pair with the source's version."
        )
        target_form.addRow("", self._overwrite_check)

        root.addWidget(target_group)

        root.addStretch(1)

        # ===== Buttons (fixed, below the scrolling form) =====
        btn_row = QHBoxLayout()
        btn_row.setSpacing(DIALOG_SPACING)
        btn_row.addStretch(1)
        self._cancel_btn = QPushButton("Cancel", parent=self)
        self._cancel_btn.setStyleSheet(self._cancel_style)
        self._import_btn = QPushButton("Import", parent=self)
        self._import_btn.setStyleSheet(self._confirm_style)
        self._import_btn.setDefault(True)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addWidget(self._import_btn)

        outer.addWidget(self._body_scroll, 1)
        outer.addLayout(btn_row)
        # a style's min-width must never squeeze a word
        for btn in (self._browse_btn, self._auto_btn, self._select_all_btn,
                    self._select_none_btn, self._cancel_btn,
                    self._import_btn):
            btn.ensurePolished()
            btn.setMinimumWidth(btn.sizeHint().width())
        self._hold_form_width()

    # ------------------------------------------------------------------
    # The window's size
    # ------------------------------------------------------------------

    def showEvent(self, event):
        """At the first show (every style has reached the form): hold the
        form's width, size the window for the screen its PARENT is on (a
        short second monitor sizes it, not the primary screen) and keep it
        on that screen."""
        super().showEvent(event)
        if not getattr(self, "_fitted_on_show", True):
            self._fitted_on_show = True
            self._hold_form_width()
            self._fit_to_screen()
            self._widen_to_form()
            keep_on_screen(self)

    def _hold_form_width(self) -> None:
        """The form never scrolls sideways: hold the scroll area at the
        form's own minimum width plus its vertical bar."""
        self._body.ensurePolished()
        self._body_scroll.setMinimumWidth(
            self._body.minimumSizeHint().width()
            + self._body_scroll.verticalScrollBar().sizeHint().width()
            + 2 * self._body_scroll.frameWidth())

    def _widen_to_form(self) -> None:
        """If the form's minimum is wider than the scroll area's viewport (a
        styled scroll bar can be wider than its size hint), widen the window
        by the difference: the form never scrolls sideways, so nothing may
        be cut."""
        try:
            self.layout().activate()
            short = (self._body.minimumSizeHint().width()
                     - self._body_scroll.viewport().width())
            if short > 0:
                self._body_scroll.setMinimumWidth(
                    self._body_scroll.minimumWidth() + short)
                self.resize(self.width() + short, self.height())
        except Exception:
            pass

    def _fit_to_screen(self) -> None:
        """Open as tall as the whole form needs, but never taller than the
        free height of the screen the window opens on (less its frame); the
        form scrolls for the rest."""
        fit_scroll_dialog(self, self._body_scroll, self._body,
                          min_height=MIN_HEIGHT)

    # ------------------------------------------------------------------
    # The status lines
    # ------------------------------------------------------------------

    def _set_status(self, text: str, kind: str = "info") -> None:
        """The scan's status line: *kind* "info" (plain), "warn" (amber,
        a warning icon beside it) or "error" (red, an error icon)."""
        self._preview_status.setText(text)
        _set_icon_line(self._status_icon, self._preview_status, kind,
                       PANEL_ROW_LABEL_STYLE)

    def _set_axis_warning(self, kind: str, text: str) -> None:
        """The channel-axis check of the first pair: hidden when *text* is
        empty, else the words with an icon beside them."""
        shown = bool(text)
        self._axis_warning.setText(text)
        self._axis_warning.setVisible(shown)
        self._axis_icon.setVisible(shown)
        if shown:
            _set_icon_line(self._axis_icon, self._axis_warning, kind,
                           PANEL_HELP_STYLE)

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def _wire_signals(self):
        self._browse_btn.clicked.connect(self._on_browse_clicked)
        self._auto_btn.clicked.connect(self._on_auto_clicked)
        self._img_suffix_edit.textChanged.connect(self._on_suffix_changed)
        self._mask_suffix_edit.textChanged.connect(self._on_suffix_changed)
        # Audit-fix 2026-05-24 (A): channel-axis radio change should
        # re-render thumbnails so the preview matches what'll be copied.
        self._channel_axis_group.buttonClicked.connect(
            self._on_channel_axis_clicked
        )
        self._target_bucket_combo.currentTextChanged.connect(
            self._on_target_bucket_changed
        )
        self._cancel_btn.clicked.connect(self.reject)
        self._import_btn.clicked.connect(self._on_import_clicked)
        # 2026-05-25 Group E: per-row selection.  2026-05-26 theming
        # sweep: signals now wired per-card via stateChanged in the
        # populate loop, not a single itemChanged on the table.
        self._select_all_btn.clicked.connect(self._on_select_all)
        self._select_none_btn.clicked.connect(self._on_select_none)

    def _on_channel_axis_clicked(self, *_args):
        """A channel-axis choice re-reads the pairs (the thumbnails and
        the axis check follow the choice); nothing to do with no folder."""
        if self._current_folder:
            self._rescan_pairs()

    def _iter_card_checkboxes(self):
        """Yield (item, checkbox) for every card in _pair_list."""
        for i in range(self._pair_list.count()):
            item = self._pair_list.item(i)
            card = self._pair_list.itemWidget(item)
            cb = getattr(card, "_checkbox", None) if card else None
            if cb is not None:
                yield item, cb

    def _on_select_all(self):
        """Check every card."""
        for _item, cb in self._iter_card_checkboxes():
            cb.setChecked(True)
        self._update_selection_count()
        self._update_import_state()

    def _on_select_none(self):
        """Uncheck every card."""
        for _item, cb in self._iter_card_checkboxes():
            cb.setChecked(False)
        self._update_selection_count()
        self._update_import_state()

    def _on_pair_check_changed(self, *_args):
        """Wired per-card from stateChanged in populate loop."""
        self._update_selection_count()
        self._update_import_state()

    def _update_selection_count(self):
        """Refresh the '<N>/<total> selected' label."""
        total = self._pair_list.count()
        n_checked = sum(1 for _i, cb in self._iter_card_checkboxes() if cb.isChecked())
        self._selection_count_label.setText(
            f"{n_checked}/{total} selected"
        )

    def _on_browse_clicked(self):
        from qtpy.QtWidgets import QFileDialog
        folder = QFileDialog.getExistingDirectory(
            self, "Pick source folder", ""
        )
        if not folder:
            return
        self._current_folder = folder
        self._folder_label.set_full_text(folder)
        self._rescan_pairs()

    def _on_auto_clicked(self):
        if not self._current_folder:
            self._set_status("Pick a source folder first, then click Auto.")
            return
        try:
            img_suf, mask_suf = _ext.suggest_pair_convention(self._current_folder)
            self._img_suffix_edit.setText(img_suf)
            self._mask_suffix_edit.setText(mask_suf)
            # _on_suffix_changed will fire from setText and trigger rescan
        except Exception as e:
            self._set_status(f"Auto-detect failed: {e}", "error")

    def _on_suffix_changed(self, _text: str):
        # 2026-05-25 Group G: route through the 300ms debounce timer so
        # typing "img" triggers a single rescan, not three.  start()
        # resets the timer if already running — that's the debounce.
        # No-op when no folder is picked (rescan would be a no-op anyway).
        if self._current_folder:
            self._suffix_debounce_timer.start(300)

    def done(self, result):
        """Stop the debounce timer before the dialog closes.

        2026-05-25 audit-A HIGH fix: without this, if the user types
        in the suffix field and clicks Cancel within 300ms, the
        QTimer fires AFTER the dialog has been hidden/destroyed and
        calls `_rescan_pairs` on a stale Qt object — RuntimeError on
        the C++ side ("wrapped C/C++ object has been deleted") or
        silent stale widget reads.  Override both accept + reject by
        gating QDialog.done() which is called by both paths.
        """
        try:
            if self._suffix_debounce_timer.isActive():
                self._suffix_debounce_timer.stop()
        except Exception as e:
            pass
        super().done(result)

    def _on_target_bucket_changed(self, bucket_text: str):
        if self._suggest_target_round is not None:
            try:
                suggested = self._suggest_target_round(bucket_text)
                if isinstance(suggested, int) and 0 <= suggested <= 99:
                    self._target_round_spin.setValue(suggested)
            except Exception:
                pass

    def _rescan_pairs(self):
        """Re-scan the source folder + update preview table.

        2026-05-25 audit-A MEDIUM fix: re-entry guard.  The progress-
        feedback `processEvents()` call inside the table-build loop can
        deliver new signals (suffix textChanged, button clicks, etc.).
        Without this guard, a new `_rescan_pairs` could start while the
        previous one is mid-build → corrupted table state, double row
        counts, or `_current_pairs` reset mid-iteration.  The guard
        makes the second call a no-op; the debounce will re-fire after
        the current call returns.
        """
        if getattr(self, "_populating_pair_table", False):
            return
        img_suf = self._img_suffix_edit.text().strip()
        mask_suf = self._mask_suffix_edit.text().strip()
        if not img_suf or not mask_suf:
            self._set_status("Enter both image + mask suffixes.", "warn")
            self._set_axis_warning("plain", "")
            self._pair_list.clear()
            self._current_pairs = []
            self._update_import_state()
            return
        if img_suf == mask_suf:
            self._set_status(SUFFIXES_MUST_DIFFER, "warn")
            self._set_axis_warning("plain", "")
            self._pair_list.clear()
            self._current_pairs = []
            self._update_import_state()
            return

        try:
            pairs, orphan_imgs, orphan_masks = _ext.enumerate_pairs(
                self._current_folder, img_suf, mask_suf,
            )
        except Exception as e:
            self._set_status(f"Scan failed: {e}", "error")
            self._set_axis_warning("plain", "")
            self._pair_list.clear()
            self._current_pairs = []
            self._update_import_state()
            return

        self._current_pairs = pairs
        n_pairs = len(pairs)
        n_orphans = len(orphan_imgs) + len(orphan_masks)
        status_bits = [f"{n_pairs} pair(s) detected"]
        if orphan_imgs:
            status_bits.append(f"{len(orphan_imgs)} orphan image(s)")
        if orphan_masks:
            status_bits.append(f"{len(orphan_masks)} orphan mask(s)")
        self._set_status("   ·   ".join(status_bits))

        # Audit-fix 2026-05-24 (G): heuristic warning if the detected shape
        # of the first pair doesn't match the chosen channel-axis radio.
        # Prevents silent training-data corruption from a wrong axis pick.
        # Shown on its own line under the status, with an icon beside it.
        if pairs:
            self._set_axis_warning(*self._axis_check(pairs[0]["img_path"]))
        else:
            self._set_axis_warning("plain", "")

        # Populate list — 2026-05-25 Group G: NO row cap (was [:50] —
        # which silently dropped pairs 51+ from import despite showing
        # "60 detected").  Thumbnail cache in _thumbnails.py handles
        # the resulting cold-cache cost (~10-20ms/pair first time,
        # cache-hit instant on rescan).
        # 2026-05-26 theming sweep: render target swapped to QListWidget
        # of pair cards; checkbox state lives on each card's QCheckBox,
        # wired via stateChanged → _on_pair_check_changed.
        from napari_epicycle.hitl_training_annotation._thumbnails import (
            make_image_thumbnail, make_mask_thumbnail,
        )
        from napari_epicycle.ui_shell.theme import (
            make_pair_card, PAIR_STATUS_BADGE_COLORS,
        )
        from qtpy.QtWidgets import QApplication as _QApp
        n_pairs = len(pairs)
        self._pair_list.clear()
        # Determine channel_axis from the current radio selection so the
        # thumbnail picks the right channel for display.  Default "first".
        if hasattr(self, "_channel_axis_first") and self._channel_axis_last.isChecked():
            thumb_channel_axis = "last"
        elif hasattr(self, "_channel_axis_none") and self._channel_axis_none.isChecked():
            thumb_channel_axis = "none"
        else:
            thumb_channel_axis = "first"
        # 2026-05-25 Group G: progress feedback for cold-cache folders.
        # For folders with >50 pairs, periodically update the status
        # label + processEvents so the UI doesn't appear frozen.
        _progress_status_base = self._preview_status.text()
        _progress_threshold = 50
        # 2026-05-25 audit-A MEDIUM: _populating_pair_table is a re-entry
        # guard for _rescan_pairs (still fires from suffix-debounce while
        # processEvents() is running here).  Preserved post-card-list
        # conversion since the guard is in _rescan_pairs (line top), not
        # the populate loop itself.
        self._populating_pair_table = True
        try:
            for row, p in enumerate(pairs):
                img_name = Path(p["img_path"]).name
                mask_name = Path(p["mask_path"]).name
                dims_str = self._read_dims(p["img_path"])
                img_thumb = make_image_thumbnail(
                    p["img_path"], size=72, channel_axis=thumb_channel_axis,
                )
                mask_thumb = make_mask_thumbnail(p["mask_path"], size=72)

                # External-import pairs are always rendered with the
                # external badge — they're not yet tagged with a workflow
                # status (that happens post-import).  Soft-purple tint
                # matches PAIR_STATUS_BADGE_COLORS["external"].
                badge_color = PAIR_STATUS_BADGE_COLORS.get(
                    "external", PANEL_HELP_COLOR)
                meta = f"{dims_str}"

                card, checkbox = make_pair_card(
                    title=p["basename"],
                    meta=meta,
                    img_pixmap=img_thumb,
                    mask_pixmap=mask_thumb,
                    badge_text="external",
                    badge_color_hex=badge_color,
                    checked=True,  # default checked = natural select-all start
                    thumb_size=72,
                    parent=self._pair_list,
                )
                checkbox.stateChanged.connect(self._on_pair_check_changed)
                card.setToolTip(
                    f"Image: {img_name}\nMask: {mask_name}\nDimensions: {dims_str}"
                )

                item = QListWidgetItem(self._pair_list)
                # Stash the row index so _on_import_clicked can map
                # back to self._current_pairs[i] without iterating cards.
                item.setData(Qt.UserRole, row)
                self._pair_list.addItem(item)
                self._pair_list.setItemWidget(item, card)
                _size_card_row(item, card)

                # Progress feedback: only for large folders, every 25 rows
                if n_pairs > _progress_threshold and (row + 1) % 25 == 0:
                    self._preview_status.setText(
                        f"{_progress_status_base}  (decoding "
                        f"thumbnails: {row + 1}/{n_pairs})"
                    )
                    _QApp.processEvents()
        finally:
            self._populating_pair_table = False
        # Restore final status text after the progress updates.
        if n_pairs > _progress_threshold:
            self._preview_status.setText(_progress_status_base)
        self._update_selection_count()

        self._update_import_state()

    def _check_axis_consistency(self, img_path: str) -> str:
        """Audit-fix 2026-05-24 (G): heuristic warn if detected shape
        doesn't match the selected channel-axis radio.

        Returns:
            Empty string if shape is consistent with selected axis.
            Warning string otherwise (shown with an icon in the preview).
        """
        return self._axis_check(img_path)[1]

    def _axis_check(self, img_path: str):
        """``(kind, sentence)`` for the first pair's shape against the
        channel-axis choice: ``("plain", "")`` when they agree, ``("hint",
        ...)`` for a 2D source (harmless either way), ``("warn", ...)`` for
        a likely wrong pick."""
        try:
            import tifffile
            with tifffile.TiffFile(img_path) as tif:
                shape = tif.pages[0].shape
        except Exception:
            return "plain", ""
        if self._channel_axis_first.isChecked():
            chosen = "first"
        elif self._channel_axis_last.isChecked():
            chosen = "last"
        else:
            chosen = "none"

        # Heuristic: channel axis is the SMALLEST dim of a 3D array.
        # For 2D arrays, any declaration is fine (no channels to interpret).
        if len(shape) == 2:
            # Mildly nudge user toward 2D radio if they picked first/last,
            # but don't block — 2D pass-through is harmless either way.
            if chosen == "first" or chosen == "last":
                return "hint", AXIS_2D_HINT.format(shape=tuple(shape),
                                                   chosen=chosen)
            return "plain", ""
        if len(shape) == 3:
            if chosen == "none":
                return "warn", AXIS_3D_PICKED_2D.format(shape=tuple(shape))
            # Smallest dim heuristic — channels usually 1-5, spatial much larger
            smallest = min(shape)
            smallest_idx = shape.index(smallest)
            # If chosen='first' but smallest is at index -1, likely mis-picked
            if chosen == "first" and smallest_idx == len(shape) - 1 and smallest <= 10:
                return "warn", AXIS_LOOKS_LAST.format(shape=tuple(shape),
                                                      size=smallest)
            if chosen == "last" and smallest_idx == 0 and smallest <= 10:
                return "warn", AXIS_LOOKS_FIRST.format(shape=tuple(shape),
                                                       size=smallest)
            return "plain", ""
        if len(shape) > 3:
            return "warn", AXIS_TOO_MANY.format(n=len(shape),
                                                shape=tuple(shape))
        return "plain", ""

    def _read_dims(self, tiff_path: str) -> str:
        """Read tiff shape via header only (fast — no full image load).

        Returns a string like "(2, 1024, 1024) uint16" for display in the
        Dimensions column.  Falls back to '?' on read failure.
        """
        try:
            import tifffile
            with tifffile.TiffFile(tiff_path) as tif:
                shape = tif.pages[0].shape
                dtype = tif.pages[0].dtype
            return f"{tuple(shape)} {dtype}"
        except Exception:
            return "?"

    def _update_import_state(self):
        # 2026-05-25 Group E: require >=1 checked pair, not just >=1 detected.
        n_checked = sum(1 for _i, cb in self._iter_card_checkboxes() if cb.isChecked())
        ok = (
            bool(self._current_folder)
            and n_checked > 0
            and self._img_suffix_edit.text().strip()
            and self._mask_suffix_edit.text().strip()
            and self._img_suffix_edit.text() != self._mask_suffix_edit.text()
        )
        self._import_btn.setEnabled(ok)

    # ------------------------------------------------------------------
    # Submit
    # ------------------------------------------------------------------

    def _on_import_clicked(self):
        if not self._current_pairs:
            return
        # Phase 8f Tier 2 polish 2026-05-24: read channel-axis radio
        if self._channel_axis_first.isChecked():
            source_channel_axis = "first"
        elif self._channel_axis_last.isChecked():
            source_channel_axis = "last"
        else:
            source_channel_axis = "none"
        target_bucket = self._target_bucket_combo.currentText()

        # 2026-05-25 Group E: filter to checked-only.  2026-05-26 theming
        # sweep: read checkbox state from cards.  Each card item stores
        # its row index (in self._current_pairs) via setData(Qt.UserRole)
        # at populate time — same mapping invariant as the pre-card
        # table but explicit instead of implicit.
        selected_pairs = []
        for item, cb in self._iter_card_checkboxes():
            if not cb.isChecked():
                continue
            row_idx = item.data(Qt.UserRole)
            if isinstance(row_idx, int) and 0 <= row_idx < len(self._current_pairs):
                selected_pairs.append(self._current_pairs[row_idx])
        n_pairs = len(selected_pairs)
        if n_pairs == 0:
            return

        # 2026-05-25 audit CRITICAL — orientation-confirm gate.  External
        # Import has no source-bucket metadata (cherry-pick has one — the
        # source run's bucket — and we compare-and-warn on mismatch).
        # Here, the user is providing arbitrary 2D image+mask pairs from
        # an external tool.  We tag them XY (lateral bucket) or XZ
        # (axial bucket); XZ and YZ share one pooled axial bucket.  If the
        # user accidentally imports YZ slices into axial-as-XZ, Cellpose
        # trains on mis-oriented data with NO recoverable signal.
        # Mirror the cherry-pick _confirm_cross_bucket pattern: explicit
        # themed confirm with the orientation assumption spelled out.
        if not self._confirm_orientation(target_bucket, n_pairs):
            return

        self._result = {
            "folder": self._current_folder,
            "img_suffix": self._img_suffix_edit.text().strip(),
            "mask_suffix": self._mask_suffix_edit.text().strip(),
            # 2026-05-25 Group E: pass ONLY checked pairs, not all
            # detected pairs.  Previous behavior was all-or-nothing.
            "pair_records": selected_pairs,
            "target_bucket": target_bucket,
            "target_round_idx": int(self._target_round_spin.value()),
            "relabel_basename": self._relabel_check.isChecked(),
            "overwrite_collisions": self._overwrite_check.isChecked(),
            "source_channel_axis": source_channel_axis,
        }
        self.accept()

    def _confirm_orientation(self, target_bucket: str, n_pairs: int) -> bool:
        """Themed confirm dialog spelling out the orientation assumption.

        Returns True if user clicks Confirm, False if they Cancel.

        Background (2026-05-25 audit finding): External Import has no
        per-pair orientation metadata — the user's external tool may
        have produced XY, XZ, or YZ slices.  We tag the lateral bucket
        as XY, the axial bucket as XZ (views map to buckets as XY -> lateral
        and XZ/YZ -> one pooled axial bucket).  If the user imports YZ slices into the lateral
        bucket, Cellpose trains on mis-oriented data with no recovery.
        This dialog forces the user to acknowledge the assumption.
        """
        if str(target_bucket).lower() == "lateral":
            assumed_view = "XY"
            warn_kind = "lateral (XY) slices"
            wrong_kind = "XZ or YZ"
            view_explanation = "XY"
        else:
            # 2026-05-25 audit-2 L5: axial bucket pools both XZ and YZ
            # (views map XY -> lateral and XZ/YZ -> pooled axial).  Previous "tag as XZ"
            # wording was misleading for users with YZ data — the
            # underlying mapping is "axial bucket accepts XZ + YZ
            # interchangeably for training".
            assumed_view = "XZ or YZ"
            warn_kind = "axial (XZ or YZ) slices"
            wrong_kind = "XY"
            view_explanation = "axial (XZ/YZ pooled)"

        dlg, lay = message_box(self, ORIENT_WINDOW_TITLE,
                               ORIENT_TITLE.format(kind=warn_kind),
                               icon=WARN_ICON, min_width=480)
        add_box_line(dlg, lay, ORIENT_BODY.format(
            n=n_pairs, bucket=target_bucket, view=view_explanation),
            rich=True)
        add_box_line(dlg, lay, ORIENT_WARN.format(wrong=wrong_kind),
                     style=(f"color: {PANEL_ERROR_TEXT_COLOR}; "
                            "font-size: 11px; background: transparent;"),
                     icon=ERROR_ICON, icon_color=PANEL_ERROR_TEXT_COLOR,
                     rich=True)
        add_box_line(dlg, lay, ORIENT_INFO.format(view=assumed_view),
                     style=PANEL_HELP_STYLE)
        # 2026-05-25 audit-2 H2 fix: Cancel is the safe default so
        # pressing Enter on a half-read dialog does NOT trigger the
        # import of mis-oriented slices.
        add_box_buttons(dlg, lay, [
            ("Cancel", _DIALOG_BTN_CANCEL, False),
            (ORIENT_CONFIRM.format(view=view_explanation),
             _DIALOG_BTN_CONFIRM, True),
        ], default=0)
        return run_box(dlg)

    def get_result(self) -> Optional[dict]:
        return self._result


def _size_card_row(item, card) -> None:
    """Give a pair card's row the card's size, measured in its final
    fonts: the row asks only for the card's minimum width (the list gives
    it the viewport's width, so the badge stays inside the list), and is
    as tall as the card plus the list style's row padding."""
    card.ensurePolished()
    item.setSizeHint(QSize(card.minimumSizeHint().width() + 2 * ROW_PAD[1],
                           card.sizeHint().height() + 2 * ROW_PAD[0]))


__all__ = ["ImportExternalPairsDialog"]
