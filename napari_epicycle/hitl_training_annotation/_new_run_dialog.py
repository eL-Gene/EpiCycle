"""Themed Qt dialog for creating a new Step 2 training run.

UI surface for ``_run_management.create_run_on_disk`` + the controller's
``_create_new_run`` wrapper.  A launched window of the settings-dialog
family in Step 2's accent: a fixed title row (the title and its ``?``), the
form scrolling below it, a fixed button row at the foot.  The form's four
groups:

* Identity: the run handle (live-checked), display name, target,
  description, backend (Cellpose enabled; the others greyed)
* Initialization: five starting choices, each with its own page
* Channels: the viewer's channels, for the run's record
* Preview: the folders the run will get

The pure pieces (slug validation, collision suggestion, display-name
derivation) are tested in
``tests/hitl_training_annotation/test_new_run_dialog.py``; the window's
look and its fit on a short screen in ``test_step2_new_run_look.py``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set

from qtpy.QtCore import QSize, Qt, QTimer
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.ui_shell._dialog_kit import (
    ICON_SIZE,
    NoRoomPage,
    dialog_icon,
    fit_scroll_dialog,
    keep_on_screen,
    local_day,
    make_scroll_body,
    refresh_stack_geometry,
)
from napari_epicycle.ui_shell.theme import (
    DIALOG_MARGINS,
    DIALOG_PATH_SMALL_STYLE,
    DIALOG_PATH_STYLE,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    PANEL_ERROR_TEXT_COLOR,
    PANEL_HELP_COLOR,
    PANEL_HELP_STYLE,
    PANEL_OK_COLOR,
    PANEL_WARN_COLOR,
    SECONDARY_BTN_STYLE,
    STEP2_ACCENT,
    _DIALOG_BTN_CANCEL,
    _DIALOG_BTN_CONFIRM,
    dialog_table_style,
    dialog_window_sheet,
    make_dialog_group,
    mark_dialog_wrap,
)

from . import _paths as _step2_paths
from packages.epicycle_io.step2_run_manifest import (
    ENABLED_BACKENDS,
    init_spec_browse,
    init_spec_inherited,
    init_spec_pretrained,
    init_spec_scratch,
    init_spec_step3_refined,
)


from .ui._step2_text import (  # the window's words
    NEW_RUN_CHOICE_SCRATCH,
    NEW_RUN_CHOICE_RUN_MODEL,
    NEW_RUN_CHOICE_STEP3,
    NEW_RUN_CHOICE_PRETRAINED,
    NEW_RUN_CHOICE_BROWSE,
    NEW_RUN_SLUG_HELP,
    NEW_RUN_NOT_RECORDED,
    NEW_RUN_SCRATCH_HINT,
)


# The icon beside each starting choice and on the Browse... button
# (qtawesome names; the words stay the choice's name).
_ICON_SCRATCH = "fa5s.ban"
_ICON_RUN_MODEL = "fa5s.redo"
_ICON_STEP3 = "fa5s.cog"
_ICON_PRETRAINED = "fa5s.plus"
_ICON_BROWSE = "fa5s.folder-open"
# The icons of the line under the Run handle.
_ICON_HELP = "fa5s.info-circle"
_ICON_OK = "fa5s.check"
_ICON_TAKEN = "fa5s.exclamation-triangle"
_ICON_BAD = "fa5s.times"

# The folder preview's lines once a run handle is typed.
_PREVIEW_LINES = 4
# Never shorter than this: the title, a few form rows and the buttons.
_MIN_HEIGHT = 360
_MIN_WIDTH = 560


# ----------------------------------------------------------------------------
# Common targets list (UX hint — doesn't constrain the stored value)
# ----------------------------------------------------------------------------

_COMMON_TARGETS = [
    "(none)",
    "general",
    "nuclei",
    "membrane",
    "cytoplasm",
    "actin",
    "whole cell",
    "mitochondria",
    "(custom)",
]

# ----------------------------------------------------------------------------
# Built-in Cellpose pretrained models (UX dropdown — actual list maintained
# by Cellpose; we surface the most common ones)
# ----------------------------------------------------------------------------

_CELLPOSE_PRETRAINED = [
    "cyto3",
    "cyto2",
    "cyto",
    "nuclei",
    "tissuenet",
    "livecell",
]


# ----------------------------------------------------------------------------
# Validation helpers (pure — used by tests too)
# ----------------------------------------------------------------------------

def validate_slug_input(
    slug: str,
    existing_slugs: Iterable[str],
) -> tuple[bool, str]:
    """Validate a user-typed slug; return (is_valid, message).

    Pure function — no Qt.  Wraps ``_paths.validate_run_id`` (format
    check) + collision check against existing run IDs.

    Collision check is CASE-INSENSITIVE because the underlying
    ``mkdir(exist_ok=False)`` call in ``create_run_on_disk`` will fail
    on Windows / macOS (case-insensitive filesystems) even when the
    case differs — without case-folded comparison, the dialog would
    say "Available" then creation would fail with a confusing
    "directory already exists" error.  Audit-found CRITICAL fix
    2026-05-23.

    Args:
        slug: user input.
        existing_slugs: iterable of slugs already on disk.

    Returns:
        (True, "Available") on success.
        (False, <reason>) on any failure.  Message is user-facing.
    """
    if not slug:
        return False, "Required"
    try:
        _step2_paths.validate_run_id(slug)
    except ValueError as e:
        # 2026-05-25 terminology sweep: validator now emits "Run handle"
        # in error messages directly, so no string-replace needed.  Keep
        # a generic stripper for any legacy callers that may still
        # surface "run_id " in their own custom error wording.
        msg = str(e).replace("run_id ", "Run handle ")
        return False, msg
    slug_lower = slug.lower()
    existing_lower = {s.lower() for s in existing_slugs}
    if slug_lower in existing_lower:
        return False, f"'{slug}' already exists in this workspace"
    return True, "Available"


def suggest_alternate_slug(
    slug: str,
    existing_slugs: Iterable[str],
) -> str:
    """If slug collides, suggest a numeric suffix that doesn't.

    e.g., "nuclei_v1" → "nuclei_v2" (or "nuclei_v3" if v2 also taken).
    For slugs not ending in a digit, appends "_2".

    Returns:
        Suggested slug.  If input slug has no collision, returns it
        unchanged.
    """
    existing = set(existing_slugs)
    if slug not in existing:
        return slug

    # Parse trailing digits
    import re
    m = re.search(r"(\d+)$", slug)
    if m:
        base = slug[:m.start()]
        n = int(m.group(1)) + 1
    else:
        base = slug + "_"
        n = 2

    while f"{base}{n}" in existing:
        n += 1
    return f"{base}{n}"


def derive_display_name_from_slug(slug: str) -> str:
    """Auto-suggest a display name from a slug.

    e.g., "nuclei_v1" → "Nuclei v1"; "membrane-test" → "Membrane Test"
    """
    parts = slug.replace("_", " ").replace("-", " ").split()
    return " ".join(p.capitalize() for p in parts)


# ----------------------------------------------------------------------------
# Dialog
# ----------------------------------------------------------------------------

class NewRunDialog(QDialog):
    """Themed dialog for creating a new Step 2 training run.

    Usage::

        dlg = NewRunDialog(existing_slugs=existing, parent=self.ui)
        if dlg.exec_():
            result = dlg.get_result()
            controller._create_new_run(**result)

    Result dict shape::

        {
            "slug": str,
            "display_name": str,
            "target": str,
            "description": str,
            "backend": str,
            "init_spec": dict,            # from init_spec_* builders
            "channels_snapshot": list[str] | None,
            "notes": str,
            "activate": bool,
        }
    """

    def __init__(
        self,
        existing_slugs: Optional[Iterable[str]] = None,
        channels_snapshot: Optional[List[str]] = None,
        run_model_sources: Optional[List[Dict]] = None,
        step3_refined_sources: Optional[List[Dict]] = None,
        parent: Optional[QWidget] = None,
        allow_create_only: bool = True,
    ):
        super().__init__(parent)
        # False when there is no current run to stay on (the folder's first
        # run): "Create only" is hidden and the run is always switched to.
        self._allow_create_only = bool(allow_create_only)
        self._existing_slugs: Set[str] = set(existing_slugs or [])
        self._channels_snapshot: List[str] = list(channels_snapshot or [])
        self._run_model_sources = list(run_model_sources or [])
        self._step3_refined_sources = list(step3_refined_sources or [])
        self._browsed_external_path: str = ""
        self._result: Optional[dict] = None
        self._activate: bool = True  # which Create button was clicked

        self.setWindowTitle("Create New Training Run")
        # the settings-dialog family in Step 2's accent: the ground, the
        # group rule, the root input style, the house radios, the text
        # areas, the painted dropdown lists, the thin scroll bars
        self._dialog_style = dialog_window_sheet(STEP2_ACCENT)
        self._cancel_style = _DIALOG_BTN_CANCEL
        self._confirm_style = _DIALOG_BTN_CONFIRM

        self.setStyleSheet(self._dialog_style)
        self.setMinimumWidth(_MIN_WIDTH)
        self.setMinimumHeight(_MIN_HEIGHT)
        self.setSizeGripEnabled(True)

        self._build_ui()
        self._wire_signals()
        # index 0 (Scratch) sends no change signal: size the stack here
        self._on_init_page_changed(self._init_stack.currentIndex())
        # Trigger initial validation pass so OK button reflects empty-slug state
        self._update_validation()
        self._fitted = False
        self._fit_to_screen()
        # the window opens on the field typed first (not on the title's ?,
        # which as the focused button would stand in for Create + Activate)
        self._slug_edit.setFocus()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(*DIALOG_MARGINS)
        root.setSpacing(DIALOG_SPACING)

        # Title row: the title and the window's ``?`` (its guide's how-to)
        title = QLabel("Create New Training Run", parent=self)
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        from ._step2_help import title_row_with_help
        _title_row, self.help_btn = title_row_with_help(
            self, title, "new_run")
        root.addLayout(_title_row)

        # The form scrolls; the title above and the buttons below stay in
        # view, so a short screen never cuts Create + Activate off.
        self._scroll, self._body, body = make_scroll_body(self)
        root.addWidget(self._scroll, 1)
        form_parent = self._body

        subtitle = QLabel(
            "Each run is a training campaign with its own data, channels, "
            "and model.  Use a new run to bootstrap a separate model "
            "(e.g. nuclei, membrane) without disturbing existing runs.",
            parent=form_parent,
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet(PANEL_HELP_STYLE)
        body.addWidget(subtitle)

        # ===== § Identity =====
        identity_group = make_dialog_group("Identity", parent=form_parent)
        identity_form = QFormLayout(identity_group)
        identity_form.setContentsMargins(8, 12, 8, 8)
        identity_form.setSpacing(6)

        # Run handle (was "Slug" pre-2026-05-24 — biologists found "slug" too web-dev-y)
        self._slug_edit = QLineEdit(parent=identity_group)
        self._slug_edit.setPlaceholderText("nuclei_v1")
        self._slug_edit.setMaxLength(_step2_paths.RUN_ID_MAX_LENGTH)
        self._slug_edit.setToolTip(
            "Short identifier used as the run's folder name on disk.  Letters, "
            "digits, underscores, and dashes only.  Distinct from 'Display "
            "name' which can be any text."
        )
        identity_form.addRow("Run handle:", self._slug_edit)

        # the line under the run handle: an icon, the words and, for a taken
        # handle, a free one to click -- one row, so a taken handle never
        # makes the window taller or adds a scroll bar
        status_row = mark_dialog_wrap(QWidget(parent=identity_group))
        status_lay = QHBoxLayout(status_row)
        status_lay.setContentsMargins(0, 0, 0, 0)
        status_lay.setSpacing(4)
        self._slug_status_icon = QLabel("", parent=status_row)
        self._slug_status_icon.setFixedSize(ICON_SIZE, ICON_SIZE)
        self._slug_status = QLabel("", parent=status_row)
        self._slug_status.setStyleSheet("font-size: 10px;")
        self._slug_status.setMinimumHeight(14)
        self._slug_suggestion = QPushButton("", parent=status_row)
        self._slug_suggestion.setFlat(True)
        self._slug_suggestion.setStyleSheet(
            f"QPushButton {{ color: {PANEL_OK_COLOR}; font-size: 10px; "
            "text-align: left; padding: 0; border: none; "
            "background: transparent; }"
            "QPushButton:hover { text-decoration: underline; }"
        )
        self._slug_suggestion.setVisible(False)
        status_lay.addWidget(self._slug_status_icon)
        status_lay.addWidget(self._slug_status)
        status_lay.addWidget(self._slug_suggestion)
        status_lay.addStretch(1)
        identity_form.addRow("", status_row)

        # Display name
        self._display_name_edit = QLineEdit(parent=identity_group)
        self._display_name_edit.setPlaceholderText("Auto-suggested from run handle")
        identity_form.addRow("Display name:", self._display_name_edit)

        # Target (combo + free text)
        target_widget = mark_dialog_wrap(QWidget(parent=identity_group))
        target_row = QHBoxLayout(target_widget)
        target_row.setContentsMargins(0, 0, 0, 0)
        target_row.setSpacing(6)
        self._target_combo = QComboBox(parent=target_widget)
        self._target_combo.addItems(_COMMON_TARGETS)
        self._target_combo.setEditable(True)
        target_row.addWidget(self._target_combo, 1)
        identity_form.addRow("Target:", target_widget)

        # Description (multiline)
        self._description_edit = QTextEdit(parent=identity_group)
        self._description_edit.setMaximumHeight(60)
        self._description_edit.setPlaceholderText(
            "Optional notes about this run's purpose."
        )
        identity_form.addRow("Description:", self._description_edit)

        # Backend (radio) -- a backend not offered yet is greyed by the
        # house radio style
        backend_widget = mark_dialog_wrap(QWidget(parent=identity_group))
        backend_row = QHBoxLayout(backend_widget)
        backend_row.setContentsMargins(0, 0, 0, 0)
        backend_row.setSpacing(12)
        self._backend_group = QButtonGroup(backend_widget)
        self._backend_radios = {}
        for label, value, enabled in [
            ("Cellpose", "cellpose", True),
            ("Omnipose", "omnipose", False),
            ("StarDist", "stardist", False),
            ("Custom U-Net", "unet2d", False),
        ]:
            rb = QRadioButton(label, parent=backend_widget)
            rb.setEnabled(enabled and value in ENABLED_BACKENDS)
            if value == "cellpose":
                rb.setChecked(True)
            if not rb.isEnabled():
                rb.setToolTip("Coming in a future release")
            backend_row.addWidget(rb)
            self._backend_group.addButton(rb)
            self._backend_radios[value] = rb
        backend_row.addStretch(1)
        identity_form.addRow("Backend:", backend_widget)

        body.addWidget(identity_group)

        # ===== § Initialization (5 modes) =====
        init_widget = make_dialog_group("Initialization", parent=form_parent)
        self._init_group = init_widget
        init_layout = QVBoxLayout(init_widget)
        init_layout.setContentsMargins(8, 12, 8, 8)
        init_layout.setSpacing(8)

        mode_widget = mark_dialog_wrap(QWidget(parent=init_widget))
        mode_grid = QHBoxLayout(mode_widget)
        mode_grid.setContentsMargins(0, 0, 0, 0)
        mode_grid.setSpacing(8)

        self._init_mode_group = QButtonGroup(mode_widget)
        self._init_scratch_rb = QRadioButton(
            NEW_RUN_CHOICE_SCRATCH, parent=mode_widget)
        self._init_scratch_rb.setToolTip("Random weights — start fresh.")
        self._init_scratch_rb.setChecked(True)
        self._init_run_model_rb = QRadioButton(
            NEW_RUN_CHOICE_RUN_MODEL, parent=mode_widget)
        self._init_run_model_rb.setToolTip(
            "Init from another run's trained model in this workspace."
        )
        self._init_step3_rb = QRadioButton(
            NEW_RUN_CHOICE_STEP3, parent=mode_widget)
        self._init_step3_rb.setToolTip(
            "Init from a Step 3 refinement bundle in this workspace."
        )
        self._init_pretrained_rb = QRadioButton(
            NEW_RUN_CHOICE_PRETRAINED, parent=mode_widget)
        self._init_pretrained_rb.setToolTip(
            "Init from a Cellpose built-in model (cyto3, nuclei, etc.)."
        )
        self._init_browse_rb = QRadioButton(
            NEW_RUN_CHOICE_BROWSE, parent=mode_widget)
        self._init_browse_rb.setToolTip(
            "Init from any weights file on disk."
        )
        # the button's id is its page's index in the stack
        for page, (rb, icon_name) in enumerate((
            (self._init_scratch_rb, _ICON_SCRATCH),
            (self._init_run_model_rb, _ICON_RUN_MODEL),
            (self._init_step3_rb, _ICON_STEP3),
            (self._init_pretrained_rb, _ICON_PRETRAINED),
            (self._init_browse_rb, _ICON_BROWSE),
        )):
            icon = dialog_icon(icon_name)
            if icon is not None:
                rb.setIcon(icon)
                rb.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
            self._init_mode_group.addButton(rb, page)
            mode_grid.addWidget(rb)
        mode_grid.addStretch(1)
        # Disable empty sources (no run models / no Step 3 refined)
        if not self._run_model_sources:
            self._init_run_model_rb.setEnabled(False)
            self._init_run_model_rb.setToolTip(
                "No other runs have trained models in this workspace yet."
            )
        if not self._step3_refined_sources:
            self._init_step3_rb.setEnabled(False)
            self._init_step3_rb.setToolTip(
                "No Step 3 refinement bundles in this workspace yet."
            )
        init_layout.addWidget(mode_widget)

        # Stacked sub-forms, one per choice (index order = the radio order).
        # A page out of view claims no room, so the stack is as tall as the
        # page in view.
        self._init_stack = mark_dialog_wrap(QStackedWidget(parent=init_widget))

        # Page 0: Scratch (no sub-options)
        scratch_page = mark_dialog_wrap(NoRoomPage(parent=self._init_stack))
        scratch_v = QVBoxLayout(scratch_page)
        scratch_v.setContentsMargins(0, 0, 0, 0)
        scratch_lbl = QLabel(NEW_RUN_SCRATCH_HINT, parent=scratch_page)
        scratch_lbl.setWordWrap(True)
        scratch_lbl.setStyleSheet(PANEL_HELP_STYLE)
        scratch_v.addWidget(scratch_lbl)
        scratch_v.addStretch(1)
        self._init_stack.addWidget(scratch_page)

        # Page 1: Run model — table of (run, bucket, round)
        run_model_page = mark_dialog_wrap(NoRoomPage(parent=self._init_stack))
        run_model_v = QVBoxLayout(run_model_page)
        run_model_v.setContentsMargins(0, 0, 0, 0)
        run_model_v.setSpacing(4)
        run_model_hint = QLabel(
            "Pick a trained model from another run in this workspace.",
            parent=run_model_page,
        )
        run_model_hint.setWordWrap(True)
        run_model_hint.setStyleSheet(PANEL_HELP_STYLE)
        run_model_v.addWidget(run_model_hint)
        self._run_model_table = QTableWidget(parent=run_model_page)
        self._run_model_table.setColumnCount(4)
        self._run_model_table.setHorizontalHeaderLabels(
            ["Run", "Bucket", "Round", "Last modified"]
        )
        self._configure_source_table(self._run_model_table)
        self._populate_run_model_table()
        run_model_v.addWidget(self._run_model_table)
        self._init_stack.addWidget(run_model_page)

        # Page 2: Step 3 refined — table of (bundle, bucket)
        step3_page = mark_dialog_wrap(NoRoomPage(parent=self._init_stack))
        step3_v = QVBoxLayout(step3_page)
        step3_v.setContentsMargins(0, 0, 0, 0)
        step3_v.setSpacing(4)
        step3_hint = QLabel(
            "Pick a Step 3 refinement bundle.  Refined models tend to be "
            "more polished than HITL training output.",
            parent=step3_page,
        )
        step3_hint.setWordWrap(True)
        step3_hint.setStyleSheet(PANEL_HELP_STYLE)
        step3_v.addWidget(step3_hint)
        self._step3_table = QTableWidget(parent=step3_page)
        self._step3_table.setColumnCount(3)
        self._step3_table.setHorizontalHeaderLabels(
            ["Bundle", "Bucket", "Last modified"]
        )
        self._configure_source_table(self._step3_table)
        self._populate_step3_table()
        step3_v.addWidget(self._step3_table)
        self._init_stack.addWidget(step3_page)

        # Page 3: Pretrained
        pretrained_page = mark_dialog_wrap(NoRoomPage(parent=self._init_stack))
        pretrained_v = QVBoxLayout(pretrained_page)
        pretrained_v.setContentsMargins(0, 0, 0, 0)
        pretrained_v.setSpacing(4)
        pretrained_lbl = QLabel(
            "Pick a Cellpose built-in pretrained model.  Most users start "
            "with cyto3 (general) or nuclei (for DAPI-style channels).",
            parent=pretrained_page,
        )
        pretrained_lbl.setWordWrap(True)
        pretrained_lbl.setStyleSheet(PANEL_HELP_STYLE)
        pretrained_v.addWidget(pretrained_lbl)
        self._pretrained_combo = QComboBox(parent=pretrained_page)
        self._pretrained_combo.addItems(_CELLPOSE_PRETRAINED)
        pretrained_v.addWidget(self._pretrained_combo)
        pretrained_v.addStretch(1)
        self._init_stack.addWidget(pretrained_page)

        # Page 4: Browse external
        browse_page = mark_dialog_wrap(NoRoomPage(parent=self._init_stack))
        browse_v = QVBoxLayout(browse_page)
        browse_v.setContentsMargins(0, 0, 0, 0)
        browse_v.setSpacing(4)
        browse_hint = QLabel(
            "Pick any weights file on disk (e.g. a model from another "
            "workspace or a manually-saved checkpoint).",
            parent=browse_page,
        )
        browse_hint.setWordWrap(True)
        browse_hint.setStyleSheet(PANEL_HELP_STYLE)
        browse_v.addWidget(browse_hint)
        browse_btn_row = QHBoxLayout()
        self._browse_btn = QPushButton("Browse...", parent=browse_page)
        self._browse_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        browse_icon = dialog_icon(_ICON_BROWSE)
        if browse_icon is not None:
            self._browse_btn.setIcon(browse_icon)
            self._browse_btn.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        self._browsed_label = QLabel("(no file selected)", parent=browse_page)
        self._browsed_label.setStyleSheet(DIALOG_PATH_SMALL_STYLE)
        self._browsed_label.setWordWrap(True)
        browse_btn_row.addWidget(self._browse_btn)
        browse_btn_row.addWidget(self._browsed_label, 1)
        browse_v.addLayout(browse_btn_row)
        browse_v.addStretch(1)
        self._init_stack.addWidget(browse_page)

        init_layout.addWidget(self._init_stack)
        body.addWidget(init_widget)

        # ===== § Channels =====
        channels_group = make_dialog_group("Channels", parent=form_parent)
        channels_v = QVBoxLayout(channels_group)
        channels_v.setContentsMargins(8, 12, 8, 8)
        channels_v.setSpacing(4)
        if self._channels_snapshot:
            ch_text = ", ".join(self._channels_snapshot)
            ch_msg = f"Viewer channels: {ch_text}"
        else:
            ch_msg = "No channels detected in viewer (or no viewer running)."
        ch_label = QLabel(ch_msg, parent=channels_group)
        ch_label.setWordWrap(True)
        channels_v.addWidget(ch_label)
        body.addWidget(channels_group)

        # ===== § Preview =====
        preview_group = make_dialog_group("Preview", parent=form_parent)
        preview_v = QVBoxLayout(preview_group)
        preview_v.setContentsMargins(8, 12, 8, 8)
        preview_v.setSpacing(4)
        self._preview_label = QLabel("(run handle not yet entered)", parent=preview_group)
        self._preview_label.setStyleSheet(DIALOG_PATH_STYLE)
        self._preview_label.setWordWrap(True)
        # the first line at the top of its four lines' room
        self._preview_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        preview_v.addWidget(self._preview_label)
        body.addWidget(preview_group)
        body.addStretch(1)

        # ===== Button row (fixed, below the scrolling form) =====
        btn_row = QHBoxLayout()
        btn_row.setSpacing(DIALOG_SPACING)
        btn_row.addStretch(1)

        self._cancel_btn = QPushButton("Cancel", parent=self)
        self._cancel_btn.setStyleSheet(self._cancel_style)
        btn_row.addWidget(self._cancel_btn)

        self._create_only_btn = QPushButton("Create only", parent=self)
        self._create_only_btn.setStyleSheet(self._cancel_style)
        self._create_only_btn.setToolTip(
            "Create the run but stay on the current run.  Useful for "
            "prepping multiple runs ahead of time."
        )
        btn_row.addWidget(self._create_only_btn)
        if not self._allow_create_only:
            self._create_only_btn.setVisible(False)

        self._create_activate_btn = QPushButton("Create + Activate", parent=self)
        self._create_activate_btn.setStyleSheet(self._confirm_style)
        self._create_activate_btn.setDefault(True)
        btn_row.addWidget(self._create_activate_btn)

        root.addLayout(btn_row)

    def _configure_source_table(self, table: QTableWidget):
        """The Run model / Step 3 refined tables' shared look: whole-row
        single choice, no grid, the alternate rows painted by the window's
        sheet in Step 2's accent."""
        table.setMaximumHeight(140)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setStyleSheet(dialog_table_style(STEP2_ACCENT))
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, table.columnCount()):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)

    @staticmethod
    def _date_item(mtime_iso) -> QTableWidgetItem:
        """A table's date cell: the recorded time's local day, or "not
        recorded" in the help grey, in italics."""
        day = local_day(mtime_iso)
        if day is not None:
            return QTableWidgetItem(day)
        item = QTableWidgetItem(NEW_RUN_NOT_RECORDED)
        item.setForeground(QColor(PANEL_HELP_COLOR))
        font = item.font()
        font.setItalic(True)
        item.setFont(font)
        return item

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def _wire_signals(self):
        self._display_name_user_edited = False
        self._slug_edit.textChanged.connect(self._on_slug_changed)
        self._display_name_edit.textEdited.connect(self._on_display_name_changed)
        self._slug_suggestion.clicked.connect(self._apply_suggestion)
        # the five starting choices swap the stack's page (the button's id is
        # its page); a page change sizes the window to the page in view
        self._init_mode_group.idToggled.connect(self._on_init_mode_toggled)
        self._init_stack.currentChanged.connect(self._on_init_page_changed)
        self._browse_btn.clicked.connect(self._on_browse_clicked)
        self._cancel_btn.clicked.connect(self.reject)
        self._create_only_btn.clicked.connect(self._on_create_only)
        self._create_activate_btn.clicked.connect(self._on_create_activate)

    def _on_init_mode_toggled(self, page: int, checked: bool):
        if checked:
            self._init_stack.setCurrentIndex(page)

    def _on_init_page_changed(self, index: int):
        """The stack takes the height of the page in view, not the tallest;
        the window follows it at its current width: taller (never past the
        screen) or shorter."""
        refresh_stack_geometry(self._init_stack, self._init_group, self._body)
        if self.isVisible():
            self._body.layout().activate()
            if self._fit_to_screen(keep_width=True):
                keep_on_screen(self)

    # ------------------------------------------------------------------
    # The window's size: the whole form when it fits, else a scroll bar
    # ------------------------------------------------------------------

    def showEvent(self, event):
        """Measure the form once it wears its final style (napari's sheet
        and this one reach it at the first show), size the window to it and
        keep the whole frame on the screen."""
        super().showEvent(event)
        if not self._fitted:
            self._fitted = True
            self._fit_to_screen()
            keep_on_screen(self)
            # once more after the first paint: a window that opens on a
            # screen of another scale measures its words again there
            QTimer.singleShot(0, self._refit_after_show)

    def _refit_after_show(self):
        try:
            if self.isVisible() and self._fit_to_screen(
                    keep_width=True, grow_only=True):
                keep_on_screen(self)
        except RuntimeError:     # closed before the timer fired
            pass

    def _fit_to_screen(self, keep_width: bool = False,
                       grow_only: bool = False) -> bool:
        """Show the whole form if the screen has the room, else be as tall
        as the screen's free height allows (less the frame) with the form
        scrolling between the title and the buttons.  Returns True when the
        window grew."""
        # the folder preview is one line until a run handle is typed, then
        # four: keep its four lines' room so typing never adds a scroll bar
        self._preview_label.ensurePolished()
        self._preview_label.setMinimumHeight(
            self._preview_label.fontMetrics().lineSpacing() * _PREVIEW_LINES
            + 8)
        # the foot's buttons keep their words: a style's min-width never
        # lets the row squeeze one below its text
        for btn in (self._cancel_btn, self._create_only_btn,
                    self._create_activate_btn):
            btn.ensurePolished()
            btn.setMinimumWidth(btn.sizeHint().width())
        return fit_scroll_dialog(self, self._scroll, self._body,
                                 min_height=_MIN_HEIGHT,
                                 keep_width=keep_width, grow_only=grow_only)

    def _populate_run_model_table(self):
        """Fill the Run model table with available source models."""
        sources = [s for s in self._run_model_sources if s.get("exists")]
        self._run_model_table.setRowCount(len(sources))
        for row, src in enumerate(sources):
            # 1b#7: `display_label` carries the "inference failed" marker.
            display = (
                src.get("display_label")
                or src.get("run_display_name")
                or src["run_id"]
            )
            items = [
                QTableWidgetItem(display),
                QTableWidgetItem(src["bucket"]),
                QTableWidgetItem(src["round_id"]),
                self._date_item(src.get("mtime_iso")),
            ]
            for col, it in enumerate(items):
                self._run_model_table.setItem(row, col, it)
            # Stash the dict on the first cell for later retrieval
            items[0].setData(Qt.UserRole, src)
        if sources:
            self._run_model_table.selectRow(0)

    def _populate_step3_table(self):
        """Fill the Step 3 refined table with available source bundles."""
        sources = [s for s in self._step3_refined_sources if s.get("exists")]
        self._step3_table.setRowCount(len(sources))
        for row, src in enumerate(sources):
            items = [
                QTableWidgetItem(src["bundle_name"]),
                QTableWidgetItem(src["bucket"]),
                self._date_item(src.get("mtime_iso")),
            ]
            for col, it in enumerate(items):
                self._step3_table.setItem(row, col, it)
            items[0].setData(Qt.UserRole, src)
        if sources:
            self._step3_table.selectRow(0)

    def _on_browse_clicked(self):
        """Open file picker for external weights file."""
        from qtpy.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Pick weights file",
            "",
            "All Files (*.*)",  # Cellpose weights have no consistent extension
        )
        if not path:
            return
        self._browsed_external_path = path
        # Show just the filename if path is long; full path in tooltip
        from pathlib import Path as _Path
        name = _Path(path).name or path
        self._browsed_label.setText(name)
        self._browsed_label.setToolTip(path)

    def _on_slug_changed(self, text: str):
        # Auto-fill display_name as user types the slug.  Track whether the
        # user has manually edited display_name — if so, stop auto-syncing.
        # Audit-feedback UX fix 2026-05-23: previously only the PLACEHOLDER
        # was updated, which felt subtle and many users never noticed.
        if not getattr(self, "_display_name_user_edited", False):
            derived = derive_display_name_from_slug(text) if text else ""
            self._display_name_edit.blockSignals(True)
            try:
                self._display_name_edit.setText(derived)
            finally:
                self._display_name_edit.blockSignals(False)
        self._update_validation()
        self._update_preview()

    def _on_display_name_changed(self, text: str):
        """Track that user has manually edited display_name so we stop
        auto-syncing from slug.  Reset when display_name is cleared."""
        if not text:
            self._display_name_user_edited = False
        else:
            # Only mark user-edited if the text DIFFERS from what slug-derive
            # would produce — that way programmatic setText in _on_slug_changed
            # doesn't trip the flag.
            derived = derive_display_name_from_slug(self._slug_edit.text())
            if text != derived:
                self._display_name_user_edited = True

    def _apply_suggestion(self):
        suggested = self._slug_suggestion.text().replace("Try '", "").rstrip("'")
        if suggested:
            self._slug_edit.setText(suggested)

    def _update_validation(self):
        slug = self._slug_edit.text().strip()
        is_valid, message = validate_slug_input(slug, self._existing_slugs)
        if not slug:
            # nothing typed yet: say what the field is for (Create waits)
            self._set_slug_status(NEW_RUN_SLUG_HELP, _ICON_HELP,
                                  PANEL_HELP_COLOR)
            self._slug_suggestion.setVisible(False)
        elif is_valid:
            self._set_slug_status(message, _ICON_OK, PANEL_OK_COLOR)
            self._slug_suggestion.setVisible(False)
        else:
            taken = "already exists" in message
            self._set_slug_status(
                message,
                _ICON_TAKEN if taken else _ICON_BAD,
                PANEL_WARN_COLOR if taken else PANEL_ERROR_TEXT_COLOR,
            )
            # Show suggestion on collision
            if taken and slug:
                suggested = suggest_alternate_slug(slug, self._existing_slugs)
                self._slug_suggestion.setText(f"Try '{suggested}'")
                self._slug_suggestion.setVisible(True)
            else:
                self._slug_suggestion.setVisible(False)
        # Toggle create buttons
        self._create_only_btn.setEnabled(is_valid)
        self._create_activate_btn.setEnabled(is_valid)

    def _set_slug_status(self, message: str, icon_name: str, color: str):
        """The line under the run handle: an icon and the words, one colour."""
        self._slug_status.setText(message)
        self._slug_status.setStyleSheet(f"color: {color}; font-size: 10px;")
        icon = dialog_icon(icon_name, color)
        if icon is None:
            self._slug_status_icon.clear()
        else:
            self._slug_status_icon.setPixmap(
                icon.pixmap(QSize(ICON_SIZE - 2, ICON_SIZE - 2)))

    def _update_preview(self):
        slug = self._slug_edit.text().strip()
        if not slug:
            self._preview_label.setText("(run handle not yet entered)")
            return
        # Resolve target from the form (falls back to <target> placeholder
        # if user hasn't picked one)
        target_text = self._target_combo.currentText().strip()
        if target_text in ("(none)", "(custom)") or not target_text:
            target_text = "<unset>"
        self._preview_label.setText(
            f"artifacts/step2/runs/{slug}/\n"
            f"  ├─ run_manifest.json    (cellpose, target={target_text})\n"
            f"  ├─ lateral/             (empty until first training)\n"
            f"  └─ axial/               (empty until first training)"
        )

    def _get_selected_run_model_source(self) -> Optional[Dict]:
        """Return the dict stashed on the selected Run model row, or None."""
        rows = self._run_model_table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self._run_model_table.item(rows[0].row(), 0)
        if item is None:
            return None
        return item.data(Qt.UserRole)

    def _get_selected_step3_source(self) -> Optional[Dict]:
        """Return the dict stashed on the selected Step 3 row, or None."""
        rows = self._step3_table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self._step3_table.item(rows[0].row(), 0)
        if item is None:
            return None
        return item.data(Qt.UserRole)

    # ------------------------------------------------------------------
    # Submit
    # ------------------------------------------------------------------

    def _on_create_only(self):
        if not self._allow_create_only:
            return
        self._activate = False
        self._submit()

    def _on_create_activate(self):
        self._activate = True
        self._submit()

    def _submit(self):
        slug = self._slug_edit.text().strip()
        is_valid, _ = validate_slug_input(slug, self._existing_slugs)
        if not is_valid:
            return  # button should be disabled, but defensive

        display_name = self._display_name_edit.text().strip()
        if not display_name:
            display_name = derive_display_name_from_slug(slug)

        target_raw = self._target_combo.currentText().strip()
        if target_raw in ("(none)", "(custom)"):
            target = "" if target_raw == "(none)" else ""
        else:
            target = target_raw

        description = self._description_edit.toPlainText().strip()

        backend = "cellpose"
        for value, rb in self._backend_radios.items():
            if rb.isChecked():
                backend = value
                break

        # Resolve init_spec per selected mode (Phase 8b — 5 modes).
        # Audit-found 2026-05-23: validate selections before submit.
        # Previously these silently fell back to scratch + console print,
        # so user got an unexpected scratch run.  Now block submit + show
        # inline error.
        from qtpy.QtWidgets import QMessageBox
        if self._init_run_model_rb.isChecked():
            src = self._get_selected_run_model_source()
            if src is None:
                QMessageBox.warning(
                    self, "No model selected",
                    "Picked 'Run model' but no row selected in the table.\n"
                    "Please pick a row or switch to a different init mode."
                )
                return
            init_spec = init_spec_inherited(
                source_run_id=src["run_id"],
                source_bucket=src["bucket"],
                source_round_id=src["round_id"],
            )
        elif self._init_step3_rb.isChecked():
            src = self._get_selected_step3_source()
            if src is None:
                QMessageBox.warning(
                    self, "No bundle selected",
                    "Picked 'Step 3 refined' but no row selected in the table.\n"
                    "Please pick a row or switch to a different init mode."
                )
                return
            init_spec = init_spec_step3_refined(
                source_step3_bundle=src["bundle_name"],
                source_step3_bucket=src["bucket"],
            )
        elif self._init_pretrained_rb.isChecked():
            pretrained = self._pretrained_combo.currentText().strip() or "cyto3"
            init_spec = init_spec_pretrained(pretrained_name=pretrained)
        elif self._init_browse_rb.isChecked():
            if not self._browsed_external_path:
                QMessageBox.warning(
                    self, "No file selected",
                    "Picked 'Browse' but no weights file selected.\n"
                    "Please click Browse... and pick a file, or switch "
                    "to a different init mode."
                )
                return
            init_spec = init_spec_browse(
                external_path=self._browsed_external_path,
            )
        else:
            init_spec = init_spec_scratch()

        self._result = {
            "slug": slug,
            "display_name": display_name,
            "target": target,
            "description": description,
            "backend": backend,
            "init_spec": init_spec,
            "channels_snapshot": list(self._channels_snapshot),
            "notes": "",
            "activate": self._activate,
        }
        self.accept()

    def get_result(self) -> Optional[dict]:
        """Return the result dict from a successful submit, or None if cancelled."""
        return self._result


__all__ = [
    "NewRunDialog",
    "validate_slug_input",
    "suggest_alternate_slug",
    "derive_display_name_from_slug",
]
