"""Per-orientation extraction configuration dialog.

Modal popup that lets the user configure lateral (XY) and axial (XZ + YZ)
extraction parameters INDEPENDENTLY.  Reads / writes the
``refinement_extraction_config`` field in state_manager so the values
persist across sessions and inform every subsequent Extract Training
Pairs run.

Shipped 2026-05-19 as part of feature/refinement-extraction-redesign
sub-commit (2).  Replaces the legacy "Views: All / Lateral / Axial"
combo with a richer per-orientation knob layout — extraction always
populates both spatial/ and axial/ subdirs, and the dialog controls
HOW each orientation is processed.

Usage:

    initial = state_manager.get_refinement_extraction_config()
    scalar_defaults = controller._read_extraction_settings()
    cfg = ExtractionConfigDialog.show_dialog(
        parent, initial_config=initial,
        scalar_defaults=scalar_defaults,
    )
    if cfg is not None:
        state_manager.set_refinement_extraction_config(
            lateral=cfg["lateral"], axial=cfg["axial"],
        )

Returns None when the user clicks Cancel.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


from napari_epicycle.ui_shell.theme import (
    DIALOG_CAPTION_STYLE,
    DIALOG_HAIRLINE_STYLE,
    DIALOG_MARGINS,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    FLOW_SUBTITLE_STYLE,
    SECONDARY_BTN_STYLE,
    _DIALOG_BTN_CANCEL,
    _DIALOG_BTN_CONFIRM,
    fit_spin_box_width,
    make_dialog_group,
    settings_dialog_style,
)

# The look is the settings-dialog family's (the theme): the dialog's ground,
# one group box per orientation under the shared group rule (its amber
# title is the column's name), the house caption over each block of rows,
# the root input style, the gold ticks and the dialog button pair.


# Keys that the dialog reads/writes per orientation, in display order.
# Must match the 8 keys consumed by extract_training_pairs_from_3d
# (and persisted by state_manager).
_SAMPLING_KEYS = (
    "min_labels_per_slice",
    "edge_buffer",
    "slices_per_patch",
    "min_distance",
)
_CLEANING_KEYS = (
    "remove_boundaries",
    "relabel",
    "min_size",
    "smoothing_disk_size",
    "expand_labels_distance",
)

_LABELS = {
    "min_labels_per_slice": "Min labels per slice",
    "edge_buffer": "Edge buffer",
    "slices_per_patch": "Slices per patch (0 = all)",
    "min_distance": "Min distance",
    "remove_boundaries": "Remove boundaries",
    "relabel": "Relabel components",
    "min_size": "Min region size (px)",
    "smoothing_disk_size": "Smoothing disk size",
    "expand_labels_distance": "Expand labels (px)",
}

_TOOLTIPS = {
    "min_labels_per_slice": (
        "Skip 2D slices that contain fewer than this many unique cell "
        "labels.\nKeeps the training set focused on slices with rich "
        "annotation.\nDefault: 3 lateral, 2 axial."
    ),
    "edge_buffer": (
        "Skip slices within this many voxels of the volume edge along "
        "the relevant axis.\nAvoids partial cells clipped by the patch "
        "boundary.\nDefault: 5 lateral, 20 axial."
    ),
    "slices_per_patch": (
        "Maximum slices to extract per patch (per view).  0 means "
        "extract every valid slice.\nWhen > 0, picks are sampled "
        "uniformly across the full stack — never clustered at one "
        "end.\nDefault: 0 (no cap).\n"
        "Note: the cap is PER-SUB-VIEW.  Axial = XZ + YZ, so axial "
        "cap of N yields up to 2N slices per patch (N from each "
        "sub-view).  Lateral has one view, so N is exact."
    ),
    "min_distance": (
        "Minimum spacing (in slices) between two extracted slices in "
        "the same view.\nActs only when Slices per patch is above 0 and "
        "below the valid count.\nDefault: 3 lateral, 5 axial."
    ),
    "remove_boundaries": (
        "Erode 1 px from the perimeter of every label to separate "
        "touching cells.\nIMPORTANT: this is mostly useful for first-"
        "round extractions from raw Cellpose output.\nFor iterative "
        "refinement, consider turning this OFF — repeated boundary "
        "removal will shrink cells across rounds."
    ),
    "relabel": (
        "Reassign connected-component IDs after boundary removal so "
        "split fragments get unique labels.\nUsually paired with "
        "remove_boundaries=True.  Off by itself is rarely useful."
    ),
    "min_size": (
        "Drop any cell region smaller than this many pixels in 2D.\n"
        "Removes tiny fragments created by boundary erosion + cell "
        "edges clipped by the slice plane.\nDefault: 100."
    ),
    "smoothing_disk_size": (
        "Morphological opening + closing per-cell with a disk of this "
        "radius (in pixels).\n0 disables smoothing.  Default: 1 "
        "(3×3 kernel — cleans NN-upsample stair-steps from downsampled "
        "curation).\nLarger values will erode thin features."
    ),
    "expand_labels_distance": (
        "Expand each label outward by this many pixels AFTER the "
        "smoothing step.\n0 disables expansion (legacy behavior).\n"
        "Uses skimage.segmentation.expand_labels — labels stop "
        "growing when they meet another label, so cells don't merge.\n"
        "\nWHY: \"Remove boundaries\" erodes 1 px off every cell to "
        "separate touching cells.  Trained models then learn under-"
        "segmentation as correct, and masks shrink across refinement "
        "rounds.  Setting this to 1 adds that 1 px back AFTER "
        "relabeling — cells stay separated but recover original size.\n"
        "\nRecommended values:\n"
        "  • 1 if remove_boundaries=True and smoothing_disk_size=0 "
        "(exactly compensates the 1 px erosion).\n"
        "  • 2 if remove_boundaries=True and smoothing_disk_size≥1 "
        "(also compensates for smoothing-induced shrinkage of a few "
        "more pixels).\n"
        "  • 3+ to make cells larger than the original annotation "
        "(grows into background, never into neighbors)."
    ),
}


# Hard-coded ranges (mirrors the spinbox configs in fusion_reconstruction/ui.py).
_RANGES = {
    "min_labels_per_slice": (0, 50),
    "edge_buffer": (0, 200),
    "slices_per_patch": (0, 500),
    "min_distance": (1, 50),
    "min_size": (0, 10000),
    "smoothing_disk_size": (0, 10),
    "expand_labels_distance": (0, 10),
}


# Differentiated per-orientation defaults (2026-05-19 sub-commit 4).
# Lateral cells (XY top-down) and axial cells (XZ + YZ cross-section)
# have genuinely different geometries in 2D — these defaults reflect
# that.  Tune by editing here; the controller imports both constants
# and uses them as the fallback when state_manager has no overrides.
#
# Lateral: XY slices sliced along Z.  Cell appearance ~ circular blobs.
#   - edge_buffer SMALLER because Z is typically small (~80 slices)
#   - min_distance SMALLER because Z is dense in real µm
#   - min_size LARGER because XY area of a cell is bigger
LATERAL_DEFAULT_CONFIG = {
    "min_labels_per_slice": 3,
    "edge_buffer": 5,
    "slices_per_patch": 0,        # 0 = all valid slices
    "min_distance": 3,
    "remove_boundaries": True,
    "relabel": True,
    "min_size": 100,
    "smoothing_disk_size": 1,
    # 2026-05-21: default 0 (legacy behavior).  User opts in via
    # the per-orientation extraction dialog.  Setting to 1 cancels
    # out remove_boundaries=True's 1 px erosion bias — see
    # `clean_mask_slice` docstring for the why.
    "expand_labels_distance": 0,
}

# Axial: XZ + YZ slices sliced along Y or X.  Cell appearance ~ tall
# narrow cross-sections.
#   - edge_buffer LARGER because Y/X are typically big (~1000 px)
#   - min_distance LARGER because in-plane pixels are independent
#   - min_size SMALLER because cross-section area is smaller
#   - min_labels_per_slice LOWER because fewer cells per cross-section
AXIAL_DEFAULT_CONFIG = {
    "min_labels_per_slice": 2,
    "edge_buffer": 20,
    "slices_per_patch": 0,
    "min_distance": 5,
    "remove_boundaries": True,
    "relabel": True,
    "min_size": 50,
    "smoothing_disk_size": 1,
    "expand_labels_distance": 0,  # see lateral comment
}


def get_default_config_for(orientation: str) -> dict:
    """Return a fresh copy of the default config for the orientation.

    Used by both the dialog (for the Reset button + initial population)
    and the controller (as fallback when state_manager has no override).
    """
    if orientation == "lateral":
        return dict(LATERAL_DEFAULT_CONFIG)
    if orientation == "axial":
        return dict(AXIAL_DEFAULT_CONFIG)
    raise ValueError(
        f"Invalid orientation {orientation!r}; expected 'lateral' or 'axial'."
    )


class ExtractionConfigDialog(QDialog):
    """Modal dialog for per-orientation extraction parameter configuration.

    One group box per orientation (Lateral / Axial), each holding a
    Slice Sampling block of 4 rows and a Mask Preprocessing block of 5.
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        initial_config: Optional[Dict[str, Dict[str, Any]]] = None,
        scalar_defaults: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Configure per-orientation extraction")
        self.setSizeGripEnabled(True)
        self.setStyleSheet(settings_dialog_style())

        self._scalar_defaults = dict(scalar_defaults or {})
        self._initial_config = dict(initial_config or {})

        # ── Widgets are stored as nested dicts:
        #    self._widgets[orientation][key] = QSpinBox / QCheckBox
        self._widgets: Dict[str, Dict[str, QWidget]] = {
            "lateral": {},
            "axial": {},
        }
        # each column's row labels, to give its two blocks one label column
        self._row_labels: Dict[str, list] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(*DIALOG_MARGINS)
        outer.setSpacing(DIALOG_SPACING)

        # ── Title (matches QC Settings dialog pattern) ───────────────
        title = QLabel("Per-Orientation Extraction Configuration")
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        outer.addWidget(title)

        # ── Top description ──────────────────────────────────────────
        desc = QLabel(
            "Lateral (XY top-down) and axial (XZ + YZ cross-section) "
            "cells often look different — and benefit from different "
            "extraction tuning.  Set per-orientation overrides here; "
            "Reset to defaults restores the orientation-specific "
            "defaults.  Settings persist per workspace."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet(FLOW_SUBTITLE_STYLE)
        outer.addWidget(desc)

        # ── Two columns: Lateral | Axial ─────────────────────────────
        # One group box per orientation; inside it a caption + rows, a
        # hairline, a caption + rows.
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)

        grid.addWidget(self._build_orientation_column("lateral"), 0, 0)
        grid.addWidget(self._build_orientation_column("axial"), 0, 1)
        outer.addLayout(grid)

        # ── Button row ───────────────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self._reset_btn = QPushButton("Reset to defaults")
        self._reset_btn.setStyleSheet(SECONDARY_BTN_STYLE)
        self._reset_btn.setToolTip(
            "Restore every field in both columns to the orientation-"
            "specific default.  Does not save until you click Save."
        )
        self._reset_btn.clicked.connect(self._on_reset)
        btn_row.addWidget(self._reset_btn)

        btn_row.addStretch(1)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setStyleSheet(_DIALOG_BTN_CANCEL)
        self._cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._cancel_btn)

        self._save_btn = QPushButton("Save")
        self._save_btn.setStyleSheet(_DIALOG_BTN_CONFIRM)
        self._save_btn.setDefault(True)
        self._save_btn.clicked.connect(self.accept)
        btn_row.addWidget(self._save_btn)

        outer.addLayout(btn_row)

        # Populate widget values from initial_config + scalar_defaults.
        self._populate_widgets_from_initial_state()

        # every number field as wide as its longest value
        for sb in self.findChildren(QSpinBox):
            fit_spin_box_width(sb)
        self._align_label_columns()

    # ----------------------------------------------------------------
    # Column builders
    # ----------------------------------------------------------------

    def _build_orientation_column(self, orientation: str) -> QWidget:
        """One orientation's group box: its name as the box's title, then
        the "Slice Sampling" caption and its four rows, a hairline, the
        "Mask Preprocessing" caption and its five rows."""
        if orientation == "lateral":
            header_text = "Lateral (XY)"
        else:
            header_text = "Axial (XZ + YZ)"
        container = make_dialog_group(header_text)
        col_lay = QVBoxLayout(container)
        col_lay.setContentsMargins(8, 8, 8, 6)
        col_lay.setSpacing(4)

        # Slice Sampling caption + form
        sampling_header = QLabel("Slice Sampling")
        sampling_header.setStyleSheet(DIALOG_CAPTION_STYLE)
        col_lay.addWidget(sampling_header)

        sampling_form = QFormLayout()
        sampling_form.setLabelAlignment(Qt.AlignRight)
        sampling_form.setContentsMargins(8, 2, 0, 4)
        sampling_form.setSpacing(4)
        for key in _SAMPLING_KEYS:
            widget = self._make_spinbox(key)
            self._widgets[orientation][key] = widget
            sampling_form.addRow(self._row_label(orientation, key), widget)
        col_lay.addLayout(sampling_form)

        # a hairline between the two blocks
        hline = QFrame()
        hline.setFrameShape(QFrame.HLine)
        hline.setFrameShadow(QFrame.Plain)
        hline.setFixedHeight(1)
        hline.setStyleSheet(DIALOG_HAIRLINE_STYLE)
        col_lay.addWidget(hline)

        # Mask Preprocessing caption + form
        cleaning_header = QLabel("Mask Preprocessing")
        cleaning_header.setStyleSheet(DIALOG_CAPTION_STYLE)
        col_lay.addWidget(cleaning_header)

        cleaning_form = QFormLayout()
        cleaning_form.setLabelAlignment(Qt.AlignRight)
        cleaning_form.setContentsMargins(8, 2, 0, 4)
        cleaning_form.setSpacing(4)
        for key in _CLEANING_KEYS:
            if key in ("remove_boundaries", "relabel"):
                widget = self._make_checkbox(key)
            else:
                widget = self._make_spinbox(key)
            self._widgets[orientation][key] = widget
            cleaning_form.addRow(self._row_label(orientation, key), widget)
        col_lay.addLayout(cleaning_form)

        col_lay.addStretch(1)
        return container

    def _row_label(self, orientation: str, key: str) -> QLabel:
        label = QLabel(_LABELS[key] + ":")
        label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._row_labels.setdefault(orientation, []).append(label)
        return label

    def _align_label_columns(self) -> None:
        """The two blocks of a column share one label column, so their
        fields start at the same left edge."""
        for labels in self._row_labels.values():
            for label in labels:
                label.ensurePolished()
            width = max(label.sizeHint().width() for label in labels)
            for label in labels:
                label.setMinimumWidth(width)

    def _make_spinbox(self, key: str) -> QSpinBox:
        sb = QSpinBox()
        lo, hi = _RANGES.get(key, (0, 100000))
        sb.setRange(lo, hi)
        if key in _TOOLTIPS:
            sb.setToolTip(_TOOLTIPS[key])
        return sb

    def _make_checkbox(self, key: str) -> QCheckBox:
        cb = QCheckBox()
        if key in _TOOLTIPS:
            cb.setToolTip(_TOOLTIPS[key])
        return cb

    # ----------------------------------------------------------------
    # State population
    # ----------------------------------------------------------------

    def _populate_widgets_from_initial_state(self) -> None:
        """Fill each widget from initial_config[orientation][key] if
        present, else the orientation-specific default.

        2026-05-19 sub-commit 4: defaults are now ORIENTATION-SPECIFIC
        (LATERAL_DEFAULT_CONFIG vs AXIAL_DEFAULT_CONFIG) — the legacy
        scalar_defaults pass-through is gone since the main panel no
        longer has scalar widgets to read from.  scalar_defaults param
        is kept for backwards compatibility with older callers but no
        longer drives the precedence.
        """
        for orientation in ("lateral", "axial"):
            orient_cfg = self._initial_config.get(orientation, {}) or {}
            orientation_defaults = get_default_config_for(orientation)
            for key in _SAMPLING_KEYS + _CLEANING_KEYS:
                # Precedence: initial_config orientation override →
                # orientation-specific default.
                if key in orient_cfg:
                    value = orient_cfg[key]
                else:
                    value = orientation_defaults[key]
                self._set_widget_value(orientation, key, value)

    def _set_widget_value(
        self, orientation: str, key: str, value: Any,
    ) -> None:
        widget = self._widgets[orientation][key]
        if isinstance(widget, QCheckBox):
            widget.setChecked(bool(value))
        else:
            widget.setValue(int(value))

    def _get_widget_value(self, orientation: str, key: str) -> Any:
        widget = self._widgets[orientation][key]
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        return widget.value()

    # ----------------------------------------------------------------
    # Public API
    # ----------------------------------------------------------------

    def get_config(self) -> Dict[str, Dict[str, Any]]:
        """Read current widget state into the {lateral, axial} dict."""
        return {
            orientation: {
                key: self._get_widget_value(orientation, key)
                for key in _SAMPLING_KEYS + _CLEANING_KEYS
            }
            for orientation in ("lateral", "axial")
        }

    def _on_reset(self) -> None:
        """Clear all overrides — repopulate from scalar_defaults only."""
        self._initial_config = {}  # forget per-orientation overrides
        self._populate_widgets_from_initial_state()

    # ----------------------------------------------------------------
    # Convenience launcher
    # ----------------------------------------------------------------

    @classmethod
    def show_dialog(
        cls,
        parent: Optional[QWidget],
        *,
        initial_config: Optional[Dict[str, Dict[str, Any]]] = None,
        scalar_defaults: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        """Open the dialog modally and return the saved config or None.

        Returns ``{"lateral": {...}, "axial": {...}}`` if the user
        clicked Save, or ``None`` if they clicked Cancel.
        """
        dlg = cls(
            parent=parent,
            initial_config=initial_config,
            scalar_defaults=scalar_defaults,
        )
        if dlg.exec_() != QDialog.Accepted:
            print("[PERVIEW-DLG] user cancelled dialog — no save")
            return None
        cfg = dlg.get_config()
        print(
            f"[PERVIEW-DLG] user saved dialog: "
            f"lateral={cfg.get('lateral')} | axial={cfg.get('axial')}"
        )
        return cfg
