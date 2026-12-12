"""Themed Qt dialog for creating a new Step 3 reconstruction/curation run.

The Step 3 mirror of ``hitl_training_annotation/_new_run_dialog.py``
(Phase 4a — port the run-management dialogs).  UI surface for
``_run_management.create_run_on_disk`` + the (Phase 4b) controller
``_create_new_step3_run`` wrapper.

ADAPTATIONS from the Step 2 original (see module docstring of
``packages/epicycle_io/step3_run_manifest.py`` for the why):

* **4-mode init picker, NO scratch.**  Step 3 ALWAYS starts from a model
  (it segments + reconstructs) — there is no random-init "scratch" mode.
  The 4 modes are ``pretrained`` / ``step2_run`` / ``step3_refined`` /
  ``browse``, each driving a ``QStackedWidget`` page.  A radio is
  disabled when its source list is empty; the dialog defaults to the
  first ENABLED mode.
* **No channels snapshot section.**  Step 3 runs reuse the workspace's
  patch stacks; there is no per-run channel campaign like Step 2.
* **One "Activate this run after creating it" tick** on the button row,
  instead of Step 2's two Create buttons (Create only / Create + Activate).
* **Reserved-slug guard** rejects ``"default"`` (the implicit FLAT
  default run has no context dir).

The pure pieces — ``validate_slug_input``, ``suggest_alternate_slug``,
``derive_display_name_from_slug``, ``build_init_spec_for_mode`` — are
tested in ``tests/fusion_reconstruction/test_step3_new_run_dialog.py`` and
are importable WITHOUT constructing the QDialog.  The dialog itself (its
look, its icons, its dropdown lists, its height on a short screen) is
built offscreen in ``test_step3_new_run_dialog_look.py``.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set

from qtpy.QtCore import QCoreApplication, QEvent, QRect, QSize, Qt, QTimer
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.ui_shell.theme import (
    AMBER,
    DIALOG_MARGINS,
    DIALOG_PATH_SMALL_STYLE,
    DIALOG_PATH_STYLE,
    DIALOG_SPACING,
    DIALOG_TEXT_EDIT_STYLE,
    DIALOG_TITLE_STYLE,
    PANEL_ERROR_TEXT_COLOR,
    PANEL_HELP_COLOR,
    PANEL_HELP_STYLE,
    PANEL_OK_COLOR,
    PANEL_RADIO_STYLE,
    PANEL_WARN_COLOR,
    SECONDARY_BTN_STYLE,
    _DIALOG_BTN_CANCEL,
    _DIALOG_BTN_CONFIRM,
    DIALOG_ICON_COLOR,
    DIALOG_ICON_DISABLED_COLOR,
    _qta_icon_or_none,
    dialog_popup_style,
    make_dialog_group,
    mark_dialog_wrap,
    settings_dialog_style,
    themed_table_style,
)

from . import _paths as _step3_paths
from . import _step3_pr_text as _PRT
from ._migrate_step3_runs import DEFAULT_RUN_ID
from packages.epicycle_io.step3_run_manifest import (
    init_spec_browse,
    init_spec_pretrained,
    init_spec_step2_run,
    init_spec_step3_refined,
)


# ----------------------------------------------------------------------------
# Suggested target vocabulary (UX hint — doesn't constrain the stored value;
# free text is accepted).  Mirrors VALID_TARGETS + "(none)"/"(custom)" UX
# sentinels.  VALID_TARGETS already contains "cells".
# ----------------------------------------------------------------------------

_TARGET_CHOICES = [
    "(none)",
    "cells",
    "nuclei",
    "membrane",
    "general",
    "(custom)",
]

# Built-in Cellpose pretrained models surfaced in the Pretrained combo when
# the caller doesn't pass an explicit list.
_CELLPOSE_PRETRAINED = [
    "cyto3",
    "cyto2",
    "cyto",
    "nuclei",
    "tissuenet",
    "livecell",
]

# The object name of the scrolling form (its own scoped rule).
_SCROLL_OBJECT = "newRunScroll"

# Slugs that may never be used for a named run (reserved identities).
_RESERVED_SLUGS = frozenset({DEFAULT_RUN_ID})

# The icon beside each starting-model choice and on the Browse button
# (qtawesome names; the words stay the choice's name).
_ICON_PRETRAINED = "fa5s.plus"
_ICON_STEP2_RUN = "fa5s.redo"
_ICON_STEP3_REFINED = "fa5s.cog"
_ICON_BROWSE = "fa5s.folder-open"
_ICON_SIZE = 12

# The room a window's frame takes outside the dialog on Windows (a 31 px
# title bar, an 8 px bottom border): the dialog's own height plus this
# must fit the screen's free height.
_FRAME_ROOM = 40
# The folder preview's lines once a folder name is typed.
_PREVIEW_LINES = 4
# The line under an empty Folder name says what the field is for.
# Short enough to fit the field beside the widest form label.
_SLUG_HELP = "The run's folder: letters, numbers, _ and -"
# Never shorter than this: the title, a few form rows and the buttons.
_MIN_HEIGHT = 360

# Init-mode identifiers (match step3_run_manifest VALID_INIT_MODES).
_MODE_PRETRAINED = "pretrained"
_MODE_STEP2_RUN = "step2_run"
_MODE_STEP3_REFINED = "step3_refined"
_MODE_BROWSE = "browse"


# ----------------------------------------------------------------------------
# Validation helpers (pure — used by tests too; NO Qt)
# ----------------------------------------------------------------------------

def validate_slug_input(
    slug: str,
    existing_slugs: Iterable[str],
) -> tuple[bool, str]:
    """Validate a user-typed run handle; return ``(is_valid, message)``.

    Pure function — no Qt.  Wraps ``_paths.validate_run_id`` (format
    check) + a reserved-slug guard (``"default"``) + a CASE-FOLDED
    collision check against existing run handles.

    The collision + reserved checks are case-insensitive because
    ``create_run_on_disk``'s ``mkdir(exist_ok=False)`` fails on
    Windows / macOS (case-insensitive filesystems) even when the case
    differs — without case-folding, the dialog would show
    "✓ Available" then creation would fail.

    Returns:
        ``(True, "Available")`` on success; ``(False, <reason>)`` on any
        failure.  Message is user-facing.
    """
    if not slug:
        return False, "Required"
    try:
        _step3_paths.validate_run_id(slug)
    except ValueError as e:
        msg = str(e).replace("run_id ", "Folder name ")
        return False, msg
    slug_lower = slug.lower()
    if slug_lower in {r.lower() for r in _RESERVED_SLUGS}:
        return False, f"'{slug}' is reserved for the workspace's default run"
    existing_lower = {s.lower() for s in existing_slugs}
    if slug_lower in existing_lower:
        return False, f"'{slug}' already exists in this workspace"
    return True, "Available"


def suggest_alternate_slug(
    slug: str,
    existing_slugs: Iterable[str],
) -> str:
    """If ``slug`` collides, suggest a numeric-suffix variant that doesn't.

    e.g. ``"nuclei_v1"`` → ``"nuclei_v2"``.  For slugs not ending in a
    digit, appends ``"_2"``.  Returns the input unchanged if it has no
    collision.
    """
    existing = set(existing_slugs)
    if slug not in existing:
        return slug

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

    e.g. ``"nuclei_v1"`` → ``"Nuclei V1"``; ``"membrane-test"`` →
    ``"Membrane Test"``.
    """
    parts = slug.replace("_", " ").replace("-", " ").split()
    return " ".join(p.capitalize() for p in parts)


def build_init_spec_for_mode(
    mode: str,
    *,
    pretrained_name: Optional[str] = None,
    step2_run_id: Optional[str] = None,
    step3_bundle: Optional[str] = None,
    step3_run_id: Optional[str] = None,
    browse_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the ``created_from`` init-spec for ``mode``.

    Pure dispatch onto the ``step3_run_manifest`` builders so the dialog's
    submit path and the tests share ONE source of truth.

    ``step3_run_id`` (Phase 5 audit HIGH-1B) disambiguates a
    ``step3_refined`` bundle's owning run so resolution pins to exactly
    ``(run_id, bundle)`` instead of a name-scan.  ``None`` / the flat default
    leaves the key off the spec.

    Raises:
        ValueError: unknown ``mode`` or a builder rejects its args
            (missing name / id / path).
    """
    if mode == _MODE_PRETRAINED:
        return init_spec_pretrained(pretrained_name=pretrained_name or "")
    if mode == _MODE_STEP2_RUN:
        return init_spec_step2_run(source_step2_run_id=step2_run_id or "")
    if mode == _MODE_STEP3_REFINED:
        return init_spec_step3_refined(
            source_step3_bundle=step3_bundle or "",
            source_step3_run_id=step3_run_id or None,
        )
    if mode == _MODE_BROWSE:
        return init_spec_browse(external_path=browse_path or "")
    raise ValueError(f"unknown init mode {mode!r}")


# ----------------------------------------------------------------------------
# Dialog
# ----------------------------------------------------------------------------

def _icon(icon_name: str, color: str = DIALOG_ICON_COLOR):
    """A dialog icon (dimmed when its control is disabled), or None."""
    return _qta_icon_or_none(icon_name, color,
                             color_disabled=DIALOG_ICON_DISABLED_COLOR)


class _Page(QWidget):
    """A stack page that claims no room while it is out of view: a stack
    asks EVERY page for its size, its smallest size and the height its
    wrapped lines need, and takes the largest answers."""

    def _out_of_view(self) -> bool:
        stack = self.parentWidget()
        return (isinstance(stack, QStackedWidget)
                and stack.currentWidget() is not self)

    def sizeHint(self):
        return QSize(0, 0) if self._out_of_view() else super().sizeHint()

    def minimumSizeHint(self):
        return (QSize(0, 0) if self._out_of_view()
                else super().minimumSizeHint())

    def heightForWidth(self, width):
        return 0 if self._out_of_view() else super().heightForWidth(width)


class NewRunDialog(QDialog):
    """Themed dialog for creating a new Step 3 run.

    Usage::

        dlg = NewRunDialog(
            existing_slugs=existing,
            step2_run_sources=step2_sources,
            step3_refined_sources=step3_sources,
            parent=self.ui,
        )
        if dlg.exec_():
            result = dlg.get_result()
            controller._create_new_step3_run(**result)

    Result dict shape::

        {
            "slug": str,
            "display_name": str,
            "target": str,
            "description": str,
            "backend": str,            # "cellpose" (only enabled today)
            "init_spec": dict,         # from step3_run_manifest builders
            "notes": str,
            "activate": bool,
        }

    Source-list dict shapes (each list optional — an empty list greys the
    corresponding init mode):

    * ``step2_run_sources``  — ``{"run_id", "display_name"?, "target"?,
      "mtime_iso"?}``
    * ``step3_refined_sources`` — ``{"bundle_name", "run_id"?, "bucket"?,
      "mtime_iso"?}`` (one per bundle/bucket; the dialog collapses these to
      one row per owning-run + bundle — the ``run_id`` disambiguates a
      same-named bundle across runs, and the bucket is inert)
    * ``pretrained_names`` — ``list[str]`` (Cellpose built-in names)
    """

    def __init__(
        self,
        existing_slugs: Optional[Iterable[str]] = None,
        pretrained_names: Optional[List[str]] = None,
        step2_run_sources: Optional[List[Dict]] = None,
        step3_refined_sources: Optional[List[Dict]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._existing_slugs: Set[str] = set(existing_slugs or [])
        self._pretrained_names = list(pretrained_names or _CELLPOSE_PRETRAINED)
        self._step2_run_sources = list(step2_run_sources or [])
        self._step3_refined_sources = list(step3_refined_sources or [])
        self._browsed_external_path: str = ""
        self._result: Optional[dict] = None

        self.setWindowTitle("Create New Step 3 Run")
        # the settings-dialog family in Step 3's amber: the ground, the one
        # group-box rule, the root input style and ticks, the amber radios
        self._dialog_style = (
            settings_dialog_style(AMBER)
            + PANEL_RADIO_STYLE
            + DIALOG_TEXT_EDIT_STYLE
            + dialog_popup_style(AMBER)
            + f"QScrollArea#{_SCROLL_OBJECT} {{ background: transparent; }}"
        )
        self._cancel_style = _DIALOG_BTN_CANCEL
        self._confirm_style = _DIALOG_BTN_CONFIRM

        self.setStyleSheet(self._dialog_style)
        self.setMinimumWidth(560)
        self.setMinimumHeight(_MIN_HEIGHT)
        self.setSizeGripEnabled(True)

        self._build_ui()
        self._wire_signals()
        self._select_default_mode()
        self._update_validation()
        self._fitted = False
        self._fit_to_screen()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(*DIALOG_MARGINS)
        root.setSpacing(DIALOG_SPACING)

        title = QLabel("Create New Step 3 Run", parent=self)
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        root.addWidget(title)

        # The form scrolls; the title above and the buttons below stay in
        # view, so a short screen never cuts Create Run off.
        self._scroll = QScrollArea(self)
        self._scroll.setObjectName(_SCROLL_OBJECT)
        self._scroll.setFocusPolicy(Qt.NoFocus)   # Tab goes field to field
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._body = mark_dialog_wrap(QWidget())
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 4, 0)
        body.setSpacing(DIALOG_SPACING)
        self._scroll.setWidget(self._body)
        root.addWidget(self._scroll, 1)
        form_parent = self._body

        subtitle = QLabel(
            "Each run reconstructs and curates the workspace's patches with "
            "its own model.  Make a new run to try another model (for "
            "example one for cells, one for nuclei) without changing the "
            "runs you have.",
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

        self._slug_edit = QLineEdit(parent=identity_group)
        self._slug_edit.setPlaceholderText("cells_v1")
        self._slug_edit.setMaxLength(_step3_paths.RUN_ID_MAX_LENGTH)
        self._slug_edit.setToolTip(
            "Short identifier used as the run's folder name on disk.  "
            "Letters, digits, underscores, and dashes only.  Distinct from "
            "'Display name' which can be any text."
        )
        identity_form.addRow("Folder name:", self._slug_edit)

        # the line under the folder name: an icon, the words and, for a
        # taken name, a free one to click -- one row, so a taken name never
        # makes the window taller or adds a scroll bar
        status_row = mark_dialog_wrap(QWidget(parent=identity_group))
        status_lay = QHBoxLayout(status_row)
        status_lay.setContentsMargins(0, 0, 0, 0)
        status_lay.setSpacing(4)
        self._slug_status_icon = QLabel("", parent=status_row)
        self._slug_status_icon.setFixedSize(_ICON_SIZE, _ICON_SIZE)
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

        self._display_name_edit = QLineEdit(parent=identity_group)
        self._display_name_edit.setPlaceholderText(
            "Auto-suggested from the folder name")
        identity_form.addRow("Display name:", self._display_name_edit)

        # Target (combo + free text)
        target_widget = mark_dialog_wrap(QWidget(parent=identity_group))
        target_row = QHBoxLayout(target_widget)
        target_row.setContentsMargins(0, 0, 0, 0)
        target_row.setSpacing(6)
        self._target_combo = QComboBox(parent=target_widget)
        self._target_combo.addItems(_TARGET_CHOICES)
        self._target_combo.setEditable(True)
        target_row.addWidget(self._target_combo, 1)
        identity_form.addRow("Target:", target_widget)

        self._description_edit = QTextEdit(parent=identity_group)
        self._description_edit.setMaximumHeight(60)
        self._description_edit.setPlaceholderText(
            "Optional notes about this run's purpose."
        )
        identity_form.addRow("Description:", self._description_edit)

        # Segmentation tool (radio; the backend) — only Cellpose enabled today
        backend_widget = mark_dialog_wrap(QWidget(parent=identity_group))
        backend_row = QHBoxLayout(backend_widget)
        backend_row.setContentsMargins(0, 0, 0, 0)
        backend_row.setSpacing(12)
        from packages.epicycle_io.step3_run_manifest import ENABLED_BACKENDS
        self._backend_group = QButtonGroup(backend_widget)
        self._backend_radios = {}
        for label, value in [
            ("Cellpose", "cellpose"),
            ("StarDist", "stardist"),
            ("Omnipose", "omnipose"),
        ]:
            rb = QRadioButton(label, parent=backend_widget)
            rb.setEnabled(value in ENABLED_BACKENDS)
            if value == "cellpose":
                rb.setChecked(True)
            if not rb.isEnabled():
                rb.setToolTip("Coming in a future release")
            backend_row.addWidget(rb)
            self._backend_group.addButton(rb)
            self._backend_radios[value] = rb
        backend_row.addStretch(1)
        identity_form.addRow("Segmentation tool:", backend_widget)

        body.addWidget(identity_group)

        # ===== § Initialization (4 modes — NO scratch) =====
        init_widget = make_dialog_group("Starting model", parent=form_parent)
        self._init_group = init_widget
        init_layout = QVBoxLayout(init_widget)
        init_layout.setContentsMargins(8, 12, 8, 8)
        init_layout.setSpacing(8)

        mode_widget = mark_dialog_wrap(QWidget(parent=init_widget))
        mode_grid = QHBoxLayout(mode_widget)
        mode_grid.setContentsMargins(0, 0, 0, 0)
        mode_grid.setSpacing(8)

        self._init_mode_group = QButtonGroup(mode_widget)
        self._init_pretrained_rb = QRadioButton("Pretrained", parent=mode_widget)
        self._init_pretrained_rb.setToolTip(
            "Start from one of Cellpose's built-in models (cyto3, nuclei "
            "and others)."
        )
        self._init_step2_rb = QRadioButton("Step 2 run", parent=mode_widget)
        self._init_step2_rb.setToolTip(
            "Start from the model a Step 2 run trained in this workspace."
        )
        self._init_step3_rb = QRadioButton("Step 3 refined", parent=mode_widget)
        self._init_step3_rb.setToolTip(
            "Start from a model refined in Step 3 in this workspace."
        )
        self._init_browse_rb = QRadioButton("Browse", parent=mode_widget)
        self._init_browse_rb.setToolTip(
            "Start from a model file on disk."
        )
        # Order: pretrained, step2_run, step3_refined, browse
        for rb, icon_name in (
            (self._init_pretrained_rb, _ICON_PRETRAINED),
            (self._init_step2_rb, _ICON_STEP2_RUN),
            (self._init_step3_rb, _ICON_STEP3_REFINED),
            (self._init_browse_rb, _ICON_BROWSE),
        ):
            icon = _icon(icon_name)
            if icon is not None:
                rb.setIcon(icon)
                rb.setIconSize(QSize(_ICON_SIZE, _ICON_SIZE))
            self._init_mode_group.addButton(rb)
            mode_grid.addWidget(rb)
        mode_grid.addStretch(1)

        # Disable empty-source modes (pretrained + browse are always enabled)
        if not self._step2_run_sources:
            self._init_step2_rb.setEnabled(False)
            self._init_step2_rb.setToolTip(
                "No Step 2 run in this workspace has trained a model yet."
            )
        if not self._step3_refined_sources:
            self._init_step3_rb.setEnabled(False)
            self._init_step3_rb.setToolTip(
                "No model in this workspace has been refined in Step 3 yet."
            )
        init_layout.addWidget(mode_widget)

        # Stacked sub-forms (index order matches the radio order)
        self._init_stack = mark_dialog_wrap(QStackedWidget(parent=init_widget))

        # Page 0: Pretrained combo
        pretrained_page = mark_dialog_wrap(_Page(parent=self._init_stack))
        pretrained_v = QVBoxLayout(pretrained_page)
        pretrained_v.setContentsMargins(0, 0, 0, 0)
        pretrained_v.setSpacing(4)
        pretrained_lbl = QLabel(
            "Pick one of Cellpose's built-in models: cyto3 for most cells, "
            "nuclei for a nuclear stain such as DAPI. "
            + _PRT.S3_NEW_RUN_BUILTIN_NOTE,
            parent=pretrained_page,
        )
        pretrained_lbl.setWordWrap(True)
        pretrained_lbl.setStyleSheet(PANEL_HELP_STYLE)
        pretrained_v.addWidget(pretrained_lbl)
        self._pretrained_combo = QComboBox(parent=pretrained_page)
        self._pretrained_combo.addItems(self._pretrained_names)
        pretrained_v.addWidget(self._pretrained_combo)
        pretrained_v.addStretch(1)
        self._init_stack.addWidget(pretrained_page)

        # Page 1: Step 2 run — table of (run, target)
        step2_page = mark_dialog_wrap(_Page(parent=self._init_stack))
        step2_v = QVBoxLayout(step2_page)
        step2_v.setContentsMargins(0, 0, 0, 0)
        step2_v.setSpacing(4)
        step2_hint = QLabel(
            "Pick a Step 2 run.  The model it trained is copied into the "
            "new run; the Step 2 run is left as it is.",
            parent=step2_page,
        )
        step2_hint.setWordWrap(True)
        step2_hint.setStyleSheet(PANEL_HELP_STYLE)
        step2_v.addWidget(step2_hint)
        self._step2_table = QTableWidget(parent=step2_page)
        self._step2_table.setColumnCount(3)
        self._step2_table.setHorizontalHeaderLabels(
            ["Run", "Target", "Last modified"]
        )
        self._configure_source_table(self._step2_table)
        self._populate_step2_table()
        step2_v.addWidget(self._step2_table)
        self._init_stack.addWidget(step2_page)

        # Page 2: Step 3 refined — table of (bundle, bucket)
        step3_page = mark_dialog_wrap(_Page(parent=self._init_stack))
        step3_v = QVBoxLayout(step3_page)
        step3_v.setContentsMargins(0, 0, 0, 0)
        step3_v.setSpacing(4)
        step3_hint = QLabel(
            "Pick a model refined in Step 3.  It has learned from your "
            "curated 3D patches, so it tends to segment them better than "
            "the Step 2 model it started from.",
            parent=step3_page,
        )
        step3_hint.setWordWrap(True)
        step3_hint.setStyleSheet(PANEL_HELP_STYLE)
        step3_v.addWidget(step3_hint)
        self._step3_table = QTableWidget(parent=step3_page)
        self._step3_table.setColumnCount(3)
        self._step3_table.setHorizontalHeaderLabels(
            ["Model", "Run", "Last modified"]
        )
        self._configure_source_table(self._step3_table)
        self._populate_step3_table()
        step3_v.addWidget(self._step3_table)
        self._init_stack.addWidget(step3_page)

        # Page 3: Browse external
        browse_page = mark_dialog_wrap(_Page(parent=self._init_stack))
        browse_v = QVBoxLayout(browse_page)
        browse_v.setContentsMargins(0, 0, 0, 0)
        browse_v.setSpacing(4)
        browse_hint = QLabel(
            "Pick a Cellpose model file on disk, for example one trained "
            "in another workspace.",
            parent=browse_page,
        )
        browse_hint.setWordWrap(True)
        browse_hint.setStyleSheet(PANEL_HELP_STYLE)
        browse_v.addWidget(browse_hint)
        browse_btn_row = QHBoxLayout()
        self._browse_btn = QPushButton("Browse...", parent=browse_page)
        self._browse_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        browse_icon = _icon(_ICON_BROWSE)
        if browse_icon is not None:
            self._browse_btn.setIcon(browse_icon)
            self._browse_btn.setIconSize(QSize(_ICON_SIZE, _ICON_SIZE))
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

        # ===== § Preview =====
        preview_group = make_dialog_group("Preview", parent=form_parent)
        preview_v = QVBoxLayout(preview_group)
        preview_v.setContentsMargins(8, 12, 8, 8)
        preview_v.setSpacing(4)
        self._preview_label = QLabel("(folder name not yet entered)",
                                     parent=preview_group)
        self._preview_label.setStyleSheet(DIALOG_PATH_STYLE)
        self._preview_label.setWordWrap(True)
        preview_v.addWidget(self._preview_label)
        body.addWidget(preview_group)
        body.addStretch(1)

        # Activate checkbox + button row
        self._activate_checkbox = QCheckBox(
            "Activate this run after creating it", parent=self
        )
        self._activate_checkbox.setChecked(True)
        self._activate_checkbox.setToolTip(
            "Ticked: Step 3 switches to the new run as soon as it is made.  "
            "Unticked: the run is made and Step 3 stays on the run it is on "
            "(handy for setting up several runs ahead)."
        )
        btn_row = QHBoxLayout()
        btn_row.setSpacing(DIALOG_SPACING)
        btn_row.addWidget(self._activate_checkbox)
        btn_row.addStretch(1)
        self._cancel_btn = QPushButton("Cancel", parent=self)
        self._cancel_btn.setStyleSheet(self._cancel_style)
        btn_row.addWidget(self._cancel_btn)
        self._create_btn = QPushButton("Create Run", parent=self)
        self._create_btn.setStyleSheet(self._confirm_style)
        self._create_btn.setDefault(True)
        btn_row.addWidget(self._create_btn)
        root.addLayout(btn_row)

    def _configure_source_table(self, table: QTableWidget):
        """Shared styling for the step2 / step3 source tables."""
        table.setMaximumHeight(140)
        table.setSelectionBehavior(QTableWidget.SelectRows)
        table.setSelectionMode(QTableWidget.SingleSelection)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setStyleSheet(themed_table_style(AMBER))
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for col in range(1, table.columnCount()):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)

    # ------------------------------------------------------------------
    # Signals + mode selection
    # ------------------------------------------------------------------

    def _wire_signals(self):
        self._display_name_user_edited = False
        self._slug_edit.textChanged.connect(self._on_slug_changed)
        self._display_name_edit.textEdited.connect(self._on_display_name_changed)
        self._target_combo.currentTextChanged.connect(
            lambda _t: self._update_preview()
        )
        self._slug_suggestion.clicked.connect(self._apply_suggestion)
        self._init_stack.currentChanged.connect(self._on_init_page_changed)
        self._init_pretrained_rb.toggled.connect(
            lambda c: c and self._init_stack.setCurrentIndex(0)
        )
        self._init_step2_rb.toggled.connect(
            lambda c: c and self._init_stack.setCurrentIndex(1)
        )
        self._init_step3_rb.toggled.connect(
            lambda c: c and self._init_stack.setCurrentIndex(2)
        )
        self._init_browse_rb.toggled.connect(
            lambda c: c and self._init_stack.setCurrentIndex(3)
        )
        self._browse_btn.clicked.connect(self._on_browse_clicked)
        self._cancel_btn.clicked.connect(self.reject)
        self._create_btn.clicked.connect(self._submit)

    def _on_init_page_changed(self, index: int):
        """The stack takes the height of the page in view, not the tallest:
        the Pretrained page no longer sits on an empty band the size of the
        tables' pages.  The window follows the page in view at its current
        width: taller (never past the screen) or shorter."""
        # every cached height on the way up is stale: the stack's, the
        # group's and the form's
        for i in range(self._init_stack.count()):
            self._init_stack.widget(i).updateGeometry()
        self._init_stack.layout().invalidate()
        self._init_stack.updateGeometry()
        self._init_group.layout().invalidate()
        self._init_group.updateGeometry()
        self._body.layout().invalidate()
        if self.isVisible():
            self._body.layout().activate()
            if self._fit_to_screen(keep_width=True):
                self._keep_on_screen()

    def showEvent(self, event):
        """Measure the form once it wears its final style (napari's sheet
        and this one reach it at the first show), size the window to it and
        keep the whole frame on the screen."""
        super().showEvent(event)
        if not self._fitted:
            self._fitted = True
            self._fit_to_screen()
            self._keep_on_screen()
            # once more after the first paint: a window that opens on a
            # screen of another scale measures its words again there
            QTimer.singleShot(0, self._refit_after_show)

    def _refit_after_show(self):
        try:
            if self.isVisible() and self._fit_to_screen(
                    keep_width=True, grow_only=True):
                self._keep_on_screen()
        except RuntimeError:     # closed before the timer fired
            pass

    def _keep_on_screen(self):
        """Move the window up (never above the screen's top) when its frame
        would run off the bottom of the screen."""
        avail = self._available_rect()
        bottom = self.y() + self.height() + _FRAME_ROOM
        if bottom > avail.y() + avail.height():
            self.move(self.x(), max(
                avail.y(), avail.y() + avail.height()
                - self.height() - _FRAME_ROOM))

    # ------------------------------------------------------------------
    # The window's size: the whole form when it fits, else a scroll bar
    # ------------------------------------------------------------------

    def _available_rect(self) -> QRect:
        """The free area of the screen the dialog opens on."""
        try:
            screen = self.screen()
            if screen is None and self.parentWidget() is not None:
                screen = self.parentWidget().screen()
            if screen is not None:
                return screen.availableGeometry()
        except Exception:
            pass
        return QRect(0, 0, 1280, 800)

    def _wanted_height(self, width: int) -> int:
        """The height that shows the whole form with no scroll bar, for a
        window *width* px wide (the wrapped lines need fewer rows on a
        wider window, so the form is measured at the width it gets)."""
        root = self.layout()
        margins = root.contentsMargins()
        body_lay = self._body.layout()
        body_w = (width - margins.left() - margins.right()
                  - self._scroll.verticalScrollBar().sizeHint().width())
        if body_lay.hasHeightForWidth():
            body_h = body_lay.totalHeightForWidth(body_w)
        else:
            body_h = self._body.sizeHint().height()
        chrome = root.sizeHint().height() - self._scroll.sizeHint().height()
        return chrome + body_h + 2

    def _height_cap(self) -> int:
        """The tallest the window may be: the screen's free height less the
        frame Windows draws around it."""
        return max(_MIN_HEIGHT, self._available_rect().height() - _FRAME_ROOM)

    def _fit_to_screen(self, keep_width: bool = False,
                       grow_only: bool = False) -> bool:
        """Show the whole form if the screen has the room, else be as tall
        as the screen allows with the form scrolling between the title and
        the buttons.  *keep_width* keeps the width the user gave the window;
        *grow_only* never makes it shorter.  Returns True when it grew."""
        # measure the form as it will be drawn: every widget polished (its
        # final font and padding) and every pending re-layout done
        for widget in [self, *self.findChildren(QWidget)]:
            widget.ensurePolished()
        # the folder preview is one line until a folder name is typed, then
        # four: keep its four lines' room so typing never adds a scroll bar
        self._preview_label.setMinimumHeight(
            self._preview_label.fontMetrics().lineSpacing() * _PREVIEW_LINES
            + 8)
        QCoreApplication.sendPostedEvents(self, QEvent.Type.LayoutRequest)
        self.layout().activate()
        if keep_width:
            width = self.width()
        else:
            width = max(self.minimumWidth(), self.sizeHint().width())
        want = min(self._wanted_height(width), self._height_cap())
        grew = want > self.height()
        if (grow_only and not grew) or (keep_width and want == self.height()):
            return False
        self.resize(width, want)
        return grew

    def _select_default_mode(self):
        """Check the first ENABLED init radio (pretrained is always enabled)."""
        for rb, idx in (
            (self._init_pretrained_rb, 0),
            (self._init_step2_rb, 1),
            (self._init_step3_rb, 2),
            (self._init_browse_rb, 3),
        ):
            if rb.isEnabled():
                rb.setChecked(True)
                self._init_stack.setCurrentIndex(idx)
                # index 0 sends no change signal: size the stack here
                self._on_init_page_changed(idx)
                return

    def _populate_step2_table(self):
        sources = list(self._step2_run_sources)
        self._step2_table.setRowCount(len(sources))
        for row, src in enumerate(sources):
            display = src.get("display_name") or src.get("run_id", "")
            target = src.get("target") or "—"
            mtime = src.get("mtime_iso") or "-"
            items = [
                QTableWidgetItem(str(display)),
                QTableWidgetItem(str(target)),
                QTableWidgetItem(mtime[:10] if len(mtime) >= 10 else mtime),
            ]
            for col, it in enumerate(items):
                self._step2_table.setItem(row, col, it)
            items[0].setData(Qt.UserRole, src)
        if sources:
            self._step2_table.selectRow(0)

    def _populate_step3_table(self):
        # Phase 5 audit HIGH-1B: the cross-run source list yields one entry
        # per (bundle, BUCKET).  Collapse to ONE row per (owning-run, bundle)
        # — the bucket selection is inert (resolution returns the full
        # lateral+axial pair), and the owning RUN is what disambiguates a
        # same-named bundle across runs.  Each row stores both bundle_name +
        # run_id in UserRole so _submit can build the run-pinned init_spec.
        rows = self._group_step3_sources(self._step3_refined_sources)
        self._step3_table.setRowCount(len(rows))
        for row, src in enumerate(rows):
            mtime = src.get("mtime_iso") or "-"
            items = [
                QTableWidgetItem(str(src.get("bundle_name", ""))),
                QTableWidgetItem(self._format_run_label(src.get("run_id"))),
                QTableWidgetItem(mtime[:10] if len(mtime) >= 10 else mtime),
            ]
            for col, it in enumerate(items):
                self._step3_table.setItem(row, col, it)
            items[0].setData(Qt.UserRole, src)
        if rows:
            self._step3_table.selectRow(0)

    @staticmethod
    def _group_step3_sources(sources: Iterable[Dict]) -> List[Dict]:
        """Collapse per-(bundle, bucket) source entries to one per (run, bundle).

        Preserves first-seen order; keeps the latest ``mtime_iso`` across the
        collapsed buckets.  Pure (no Qt) so the submit path + tests can reuse
        it.  Each output dict: ``{bundle_name, run_id, mtime_iso}``.
        """
        grouped: Dict[tuple, Dict] = {}
        order: List[tuple] = []
        for src in sources or []:
            if not isinstance(src, dict):
                continue
            key = (src.get("run_id"), src.get("bundle_name", ""))
            mt = src.get("mtime_iso")
            existing = grouped.get(key)
            if existing is None:
                grouped[key] = {
                    "bundle_name": src.get("bundle_name", ""),
                    "run_id": src.get("run_id"),
                    "mtime_iso": mt,
                }
                order.append(key)
            elif mt and (existing["mtime_iso"] is None or mt > existing["mtime_iso"]):
                existing["mtime_iso"] = mt
        return [grouped[k] for k in order]

    @staticmethod
    def _format_run_label(run_id: Optional[str]) -> str:
        """Display label for a bundle's owning run (flat default → '(default)')."""
        return str(run_id) if run_id else "(default)"

    def _on_browse_clicked(self):
        from qtpy.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(
            self, "Pick a model file", "", "All Files (*.*)"
        )
        if not path:
            return
        self._browsed_external_path = path
        from pathlib import Path as _Path
        name = _Path(path).name or path
        self._browsed_label.setText(name)
        self._browsed_label.setToolTip(path)

    def _on_slug_changed(self, text: str):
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
        if not text:
            self._display_name_user_edited = False
        else:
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
            self._set_slug_status(_SLUG_HELP, "fa5s.info-circle",
                                  PANEL_HELP_COLOR)
            self._slug_suggestion.setVisible(False)
        elif is_valid:
            self._set_slug_status(message, "fa5s.check", PANEL_OK_COLOR)
            self._slug_suggestion.setVisible(False)
        else:
            taken = "already exists" in message
            self._set_slug_status(
                message,
                "fa5s.exclamation-triangle" if taken else "fa5s.times",
                PANEL_WARN_COLOR if taken else PANEL_ERROR_TEXT_COLOR,
            )
            if "already exists" in message and slug:
                suggested = suggest_alternate_slug(slug, self._existing_slugs)
                self._slug_suggestion.setText(f"Try '{suggested}'")
                self._slug_suggestion.setVisible(True)
            else:
                self._slug_suggestion.setVisible(False)
        self._create_btn.setEnabled(is_valid)

    def _set_slug_status(self, message: str, icon_name: str, color: str):
        """The line under the folder name: an icon and the words, one colour."""
        self._slug_status.setText(message)
        self._slug_status.setStyleSheet(f"color: {color}; font-size: 10px;")
        icon = _icon(icon_name, color)
        if icon is None:
            self._slug_status_icon.clear()
        else:
            self._slug_status_icon.setPixmap(
                icon.pixmap(QSize(_ICON_SIZE - 2, _ICON_SIZE - 2)))

    def _update_preview(self):
        slug = self._slug_edit.text().strip()
        if not slug:
            self._preview_label.setText("(folder name not yet entered)")
            return
        target_text = self._target_combo.currentText().strip()
        if target_text in ("(none)", "(custom)") or not target_text:
            target_text = "<unset>"
        self._preview_label.setText(
            f"artifacts/step3/runs/{slug}/\n"
            f"  ├─ run_manifest.json    (cellpose, target={target_text})\n"
            f"  ├─ qc/                  (empty until first extraction)\n"
            f"  └─ <patch>/             (one per reconstructed patch)"
        )

    def _get_selected_step2_source(self) -> Optional[Dict]:
        rows = self._step2_table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self._step2_table.item(rows[0].row(), 0)
        return item.data(Qt.UserRole) if item is not None else None

    def _get_selected_step3_source(self) -> Optional[Dict]:
        rows = self._step3_table.selectionModel().selectedRows()
        if not rows:
            return None
        item = self._step3_table.item(rows[0].row(), 0)
        return item.data(Qt.UserRole) if item is not None else None

    # ------------------------------------------------------------------
    # Submit
    # ------------------------------------------------------------------

    def _submit(self):
        slug = self._slug_edit.text().strip()
        is_valid, _ = validate_slug_input(slug, self._existing_slugs)
        if not is_valid:
            return  # button should be disabled, but defensive

        display_name = self._display_name_edit.text().strip()
        if not display_name:
            display_name = derive_display_name_from_slug(slug)

        target_raw = self._target_combo.currentText().strip()
        target = "" if target_raw in ("(none)", "(custom)") else target_raw

        description = self._description_edit.toPlainText().strip()

        backend = "cellpose"
        for value, rb in self._backend_radios.items():
            if rb.isChecked():
                backend = value
                break

        from qtpy.QtWidgets import QMessageBox
        if self._init_step2_rb.isChecked():
            src = self._get_selected_step2_source()
            if src is None:
                QMessageBox.warning(
                    self, "No run picked",
                    "'Step 2 run' is chosen, but no run is picked in its "
                    "list.\nPick a run, or choose another starting model."
                )
                return
            init_spec = build_init_spec_for_mode(
                _MODE_STEP2_RUN, step2_run_id=src["run_id"],
            )
        elif self._init_step3_rb.isChecked():
            src = self._get_selected_step3_source()
            if src is None:
                QMessageBox.warning(
                    self, "No model picked",
                    "'Step 3 refined' is chosen, but no model is picked in "
                    "its list.\nPick a model, or choose another starting "
                    "model."
                )
                return
            init_spec = build_init_spec_for_mode(
                _MODE_STEP3_REFINED,
                step3_bundle=src["bundle_name"],
                step3_run_id=src.get("run_id"),
            )
        elif self._init_browse_rb.isChecked():
            if not self._browsed_external_path:
                QMessageBox.warning(
                    self, "No file picked",
                    "'Browse' is chosen, but no model file is picked.\n"
                    "Click Browse... and pick a model file, or choose "
                    "another starting model."
                )
                return
            init_spec = build_init_spec_for_mode(
                _MODE_BROWSE, browse_path=self._browsed_external_path,
            )
        else:
            pretrained = self._pretrained_combo.currentText().strip() or "cyto3"
            init_spec = build_init_spec_for_mode(
                _MODE_PRETRAINED, pretrained_name=pretrained,
            )

        self._result = {
            "slug": slug,
            "display_name": display_name,
            "target": target,
            "description": description,
            "backend": backend,
            "init_spec": init_spec,
            "notes": "",
            "activate": bool(self._activate_checkbox.isChecked()),
        }
        self.accept()

    def get_result(self) -> Optional[dict]:
        """Return the result dict from a successful submit, or None."""
        return self._result


__all__ = [
    "NewRunDialog",
    "validate_slug_input",
    "suggest_alternate_slug",
    "derive_display_name_from_slug",
    "build_init_spec_for_mode",
]
