"""Extract Features dialog with full feature transparency and PCA preset selection.

Shows all feature groups that will be computed, lets the user choose a PCA
preset (or customize per-feature), and carries forward the existing options
(skip probability, remove border cells).  Progressive disclosure: groups are
collapsed by default, expand on click to show individual features.

The window wears the settings-dialog look in Step 4's green: the dialog
ground, the root input style, the green ticks, a painted dropdown list.  Its
title row and its button row stay fixed; everything between them scrolls as
one form, so a short screen never squeezes the feature list to one row.  The
window sizes itself to the whole form when the screen has the room, else to
the screen's free height less the frame Windows draws around it.
"""

from __future__ import annotations

from typing import Optional

from qtpy.QtCore import (
    QCoreApplication, QEvent, QRect, QSize, Qt, QTimer, Signal,
)
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.fusion_reconstruction._step3_pr_text import (
    QC_CATALOGUE_GUIDE,
    QC_CATALOGUE_TIP,
    QC_CATALOGUE_TITLE,
    QC_CATALOGUE_TOP_SECTION,
)
from napari_epicycle.fusion_reconstruction.qc_pairing import (
    COLUMNS as _MATCH_COLUMNS,
)
from napari_epicycle.ui_shell._guides import guides_dir
from napari_epicycle.ui_shell.theme import (
    DIALOG_CAPTION_STYLE,
    DIALOG_HAIRLINE_STYLE,
    DIALOG_LABEL_STYLE,
    DIALOG_MARGINS,
    DIALOG_SPACING,
    DIALOG_TITLE_STYLE,
    PANEL_CARD_BG,
    PANEL_CARD_BORDER,
    PANEL_HELP_COLOR,
    PANEL_HELP_STYLE,
    PANEL_WARN_STYLE,
    PANEL_ZERO_COLOR,
    STEP4_ACCENT,
    _DIALOG_BTN_CANCEL,
    _qta_icon_or_none,
    dialog_confirm_btn_style,
    dialog_popup_style,
    help_button,
    make_dialog_group,
    mark_dialog_wrap,
    settings_dialog_style,
)

#: the help window's band before the title, when opened from Step 4
CATALOGUE_CRUMB = "Step 4"

# ---------------------------------------------------------------------------
# Look
# ---------------------------------------------------------------------------

#: the object names of the scrolling form and of a group's header row (each
#: takes its own scoped rule, so no rule reaches anything else)
_SCROLL_OBJECT = "extractFeaturesScroll"
_GROUP_HEADER_OBJECT = "extractFeatureGroupHeader"

#: a group's disclosure chevron and the dot before its "in PCA" count
#: (qtawesome names; no glyph is drawn in any words)
_ICON_COLLAPSED = "mdi6.chevron-right"
_ICON_EXPANDED = "mdi6.chevron-down"
_ICON_IN_PCA = "mdi6.circle"
_ICON_NONE_IN_PCA = "mdi6.circle-outline"
_CHEVRON_SIZE = 14
_DOT_SIZE = 8

#: a group's header: a faint card that brightens under the mouse
_GROUP_HEADER_STYLE = (
    f"QWidget#{_GROUP_HEADER_OBJECT} {{"
    f"  background: {PANEL_CARD_BG};"
    f"  border: 1px solid {PANEL_CARD_BORDER};"
    "  border-radius: 3px;"
    "}"
    f"QWidget#{_GROUP_HEADER_OBJECT}:hover {{"
    f"  background: {PANEL_CARD_BORDER};"
    "}"
)
_GROUP_NAME_STYLE = DIALOG_LABEL_STYLE + " font-size: 12px; font-weight: bold;"
_GROUP_NAME_DIM_STYLE = _GROUP_NAME_STYLE + f" color: {PANEL_ZERO_COLOR};"
_COUNT_ON_STYLE = (
    f"color: {STEP4_ACCENT}; font-size: 11px; background: transparent;")
_COUNT_OFF_STYLE = (
    f"color: {PANEL_ZERO_COLOR}; font-size: 11px; background: transparent;")
#: a feature's tick: its words bright when it is in the PCA, grey when not
_FEATURE_ON_STYLE = "QCheckBox { font-size: 11px; }"
_FEATURE_OFF_STYLE = (
    f"QCheckBox {{ color: {PANEL_HELP_COLOR}; font-size: 11px; }}")
#: the "N features selected for PCA" line
_SELECTION_STYLE = (
    f"color: {STEP4_ACCENT}; font-size: 11px; font-weight: bold;"
    " background: transparent;")

# The room a window's frame takes outside the dialog on Windows (a 31 px
# title bar, an 8 px bottom border): the dialog's own height plus this
# must fit the screen's free height.
_FRAME_ROOM = 40
# Never shorter than this: the title, a few rows of the form and the buttons.
_MIN_HEIGHT = 320
_MIN_WIDTH = 480


def _icon_pixmap(name: str, color: str, size: int):
    """A qtawesome icon as a pixmap, or None when qtawesome is missing."""
    icon = _qta_icon_or_none(name, color)
    return None if icon is None else icon.pixmap(QSize(size, size))


#: left out of the "Standard" PCA preset: position and raw orientation
#: components
STANDARD_PCA_EXCLUDE = frozenset({
    "centroid-0", "centroid-1", "centroid-2",
    "major_axis_z", "major_axis_y", "major_axis_x",
    "mid_axis_z", "mid_axis_y", "mid_axis_x",
    "minor_axis_z", "minor_axis_y", "minor_axis_x",
    "inertia_eigval_major", "inertia_eigval_mid",
    "inertia_eigval_minor",
})
#: also left out: the pairing check's columns (a comparison with another
#: run, not a measurement of the cell) and the word column the plot derives
#: from them -- exactly these, not every name that starts "match_"
STANDARD_PCA_EXCLUDE_MATCH = frozenset(_MATCH_COLUMNS) | {"match_status"}


def standard_pca_set(features) -> set:
    """The "Standard" preset's PCA features: every feature given, minus
    position, raw orientation components and the match columns."""
    return {
        f for f in features
        if f not in STANDARD_PCA_EXCLUDE
        and f not in STANDARD_PCA_EXCLUDE_MATCH
    }


# ---------------------------------------------------------------------------
# Collapsible feature group widget
# ---------------------------------------------------------------------------

class _FeatureGroupWidget(QWidget):
    """A single collapsible feature group with per-feature PCA checkboxes."""

    selection_changed = Signal()
    #: the group opened or closed (the window may grow to show it)
    toggled = Signal()

    def __init__(
        self,
        category: str,
        features: list[str],
        pca_set: set[str],
        descriptions: dict[str, str],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        mark_dialog_wrap(self)
        self._category = category
        self._features = features
        self._expanded = False
        self._checkboxes: dict[str, QCheckBox] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # --- Header row (clickable) ---
        self._header = QWidget(self)
        self._header.setObjectName(_GROUP_HEADER_OBJECT)
        self._header.setAttribute(Qt.WA_StyledBackground, True)
        self._header.setCursor(Qt.PointingHandCursor)
        self._header.setStyleSheet(_GROUP_HEADER_STYLE)
        header_lay = QHBoxLayout(self._header)
        header_lay.setContentsMargins(6, 4, 8, 4)
        header_lay.setSpacing(6)

        self._arrow = QLabel(self._header)
        self._arrow.setFixedWidth(_CHEVRON_SIZE)
        self._arrow.setStyleSheet("background: transparent;")
        header_lay.addWidget(self._arrow)

        self._name_label = QLabel(
            f"{category} ({len(features)})", self._header
        )
        self._name_label.setStyleSheet(_GROUP_NAME_STYLE)
        header_lay.addWidget(self._name_label)

        header_lay.addStretch()

        self._pca_dot = QLabel(self._header)
        self._pca_dot.setFixedWidth(_DOT_SIZE)
        self._pca_dot.setStyleSheet("background: transparent;")
        header_lay.addWidget(self._pca_dot)
        self._pca_label = QLabel(self._header)
        header_lay.addWidget(self._pca_label)

        # Click handler on whole header
        self._header.mousePressEvent = self._toggle_expand

        layout.addWidget(self._header)

        # --- Feature list (hidden by default) ---
        self._feature_container = mark_dialog_wrap(QWidget(self))
        self._feature_container.setVisible(False)
        feat_lay = QVBoxLayout(self._feature_container)
        feat_lay.setContentsMargins(28, 2, 8, 4)
        feat_lay.setSpacing(1)

        for feat in features:
            cb = QCheckBox(feat, self._feature_container)
            cb.setChecked(feat in pca_set)
            tooltip = descriptions.get(feat, "")
            if tooltip:
                cb.setToolTip(tooltip)
            cb.setStyleSheet(self._checkbox_style(feat in pca_set))
            cb.stateChanged.connect(self._on_checkbox_changed)
            feat_lay.addWidget(cb)
            self._checkboxes[feat] = cb

        layout.addWidget(self._feature_container)
        self._show_arrow()
        self._update_pca_label()

    # --- Public API ---

    def checked_features(self) -> list[str]:
        """Return list of features currently checked for PCA."""
        return [f for f, cb in self._checkboxes.items() if cb.isChecked()]

    def set_pca_features(self, pca_set: set[str]):
        """Update checkboxes to match a new PCA feature set."""
        for feat, cb in self._checkboxes.items():
            cb.blockSignals(True)
            cb.setChecked(feat in pca_set)
            cb.setStyleSheet(self._checkbox_style(feat in pca_set))
            cb.blockSignals(False)
        self._update_pca_label()

    def set_dimmed(self, dimmed: bool):
        """Grey the group out (and back): its ticks and its header."""
        self.setEnabled(not dimmed)
        self._name_label.setStyleSheet(
            _GROUP_NAME_DIM_STYLE if dimmed else _GROUP_NAME_STYLE)
        self._update_pca_label()

    @property
    def category(self) -> str:
        return self._category

    # --- Internals ---

    def _toggle_expand(self, event=None):
        self._expanded = not self._expanded
        self._feature_container.setVisible(self._expanded)
        self._show_arrow()
        self.toggled.emit()

    def _show_arrow(self):
        pixmap = _icon_pixmap(
            _ICON_EXPANDED if self._expanded else _ICON_COLLAPSED,
            PANEL_HELP_COLOR, _CHEVRON_SIZE)
        if pixmap is None:
            self._arrow.clear()
        else:
            self._arrow.setPixmap(pixmap)

    def _on_checkbox_changed(self):
        sender = self.sender()
        if sender:
            sender.setStyleSheet(self._checkbox_style(sender.isChecked()))
        self._update_pca_label()
        self.selection_changed.emit()

    def _update_pca_label(self):
        n_checked = sum(1 for cb in self._checkboxes.values() if cb.isChecked())
        on = n_checked > 0 and self.isEnabled()
        self._pca_label.setText(f"{n_checked} in PCA")
        self._pca_label.setStyleSheet(
            _COUNT_ON_STYLE if on else _COUNT_OFF_STYLE)
        pixmap = _icon_pixmap(
            _ICON_IN_PCA if n_checked > 0 else _ICON_NONE_IN_PCA,
            STEP4_ACCENT if on else PANEL_ZERO_COLOR, _DOT_SIZE)
        if pixmap is None:
            self._pca_dot.clear()
        else:
            self._pca_dot.setPixmap(pixmap)

    @staticmethod
    def _checkbox_style(checked: bool) -> str:
        return _FEATURE_ON_STYLE if checked else _FEATURE_OFF_STYLE


# ---------------------------------------------------------------------------
# Main dialog
# ---------------------------------------------------------------------------

class ExtractFeaturesDialog(QDialog):
    """Feature extraction dialog with full transparency and PCA preset selection.

    Parameters
    ----------
    parent : QWidget
        Parent widget (usually the Step 4 UI panel).
    feature_manifest : dict[str, list[str]]
        ``{category: [feature_names]}`` from ``get_feature_manifest()``.
    n_labels : int
        Number of labels in the current volume.
    was_smoothed : bool
        Whether the current stack was smoothed (triggers defaults).
    has_saved_border_cells : bool
        Whether border cells were previously removed and saved.
    pca_presets : dict
        ``PCA_PRESETS`` from ``qc_features.py``.
    descriptions : dict[str, str]
        Feature name → tooltip description mapping.
    """

    def __init__(
        self,
        parent: QWidget,
        *,
        feature_manifest: dict[str, list[str]],
        n_labels: int,
        was_smoothed: bool = False,
        has_saved_border_cells: bool = False,
        pca_presets: dict | None = None,
        descriptions: dict[str, str] | None = None,
    ):
        super().__init__(parent)
        self._manifest = feature_manifest
        self._pca_presets = pca_presets or {}
        self._descriptions = descriptions or {}
        self._group_widgets: dict[str, _FeatureGroupWidget] = {}
        self._base_preset_name: str | None = None

        self.setWindowTitle("Extract Features")
        # the settings-dialog family in Step 4's green: the ground, the
        # labels, the group rule, the root input style and the green ticks,
        # a painted dropdown list, and the form's own transparent scroll area
        self._dialog_style = (
            settings_dialog_style(STEP4_ACCENT)
            + dialog_popup_style(STEP4_ACCENT)
            + f"QScrollArea#{_SCROLL_OBJECT} {{ background: transparent; }}"
        )
        self.setStyleSheet(self._dialog_style)
        self.setMinimumWidth(_MIN_WIDTH)
        self.setMinimumHeight(_MIN_HEIGHT)
        self.setSizeGripEnabled(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(*DIALOG_MARGINS)
        root.setSpacing(DIALOG_SPACING)

        # --- Title (fixed above the form) ---
        total_features = sum(len(f) for f in feature_manifest.values())
        n_groups = len(feature_manifest)

        title = QLabel("Extract Features", self)
        title.setStyleSheet(DIALOG_TITLE_STYLE)
        self._title_label = title
        # the title, and at its end the feature catalogue's `?` (the Step 3
        # guide, opened in Step 4's colour on its top)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        title_row.addWidget(title)
        title_row.addStretch(1)
        self.catalogue_help_btn = help_button(
            self, str(guides_dir() / QC_CATALOGUE_GUIDE), QC_CATALOGUE_TITLE,
            accent=STEP4_ACCENT, tooltip=QC_CATALOGUE_TIP,
            section=QC_CATALOGUE_TOP_SECTION, crumb=CATALOGUE_CRUMB)
        title_row.addWidget(self.catalogue_help_btn)
        root.addLayout(title_row)

        # --- The form: it scrolls as one between the title and the
        # buttons, so a short screen never cuts the buttons off or squeezes
        # the feature list ---
        self._scroll = QScrollArea(self)
        self._scroll.setObjectName(_SCROLL_OBJECT)
        self._scroll.setFocusPolicy(Qt.NoFocus)   # Tab goes field to field
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._body = mark_dialog_wrap(QWidget(self._scroll))
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 4, 0)
        body.setSpacing(DIALOG_SPACING)
        self._scroll.setWidget(self._body)
        root.addWidget(self._scroll, 1)
        form = self._body

        desc = QLabel(
            f"Computing {total_features} features across {n_groups} groups "
            f"for {n_labels} labels.\n"
            f"All features will be extracted. Select which to include in "
            f"the initial PCA.",
            form,
        )
        desc.setWordWrap(True)
        body.addWidget(desc)

        # --- PCA Preset Dropdown ---
        preset_row = QHBoxLayout()
        preset_row.setSpacing(8)
        preset_label = QLabel("PCA Preset:", form)
        preset_label.setStyleSheet(DIALOG_LABEL_STYLE + " font-weight: bold;")
        preset_row.addWidget(preset_label)

        self._preset_combo = QComboBox(form)
        for name, info in self._pca_presets.items():
            n_feat = (
                len(info["features"]) if info["features"] else
                ("all" if info["features"] is None else "0")
            )
            self._preset_combo.addItem(f"{name} ({n_feat} features)", name)
        self._preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        preset_row.addWidget(self._preset_combo, 1)
        body.addLayout(preset_row)

        # Preset description
        self._preset_desc = QLabel(form)
        self._preset_desc.setWordWrap(True)
        self._preset_desc.setStyleSheet(PANEL_HELP_STYLE)
        body.addWidget(self._preset_desc)

        # --- Selection counter ---
        self._selection_label = QLabel(form)
        self._selection_label.setStyleSheet(_SELECTION_STYLE)
        body.addWidget(self._selection_label)

        # --- The feature groups ---
        groups_box = mark_dialog_wrap(QWidget(form))
        groups_lay = QVBoxLayout(groups_box)
        groups_lay.setContentsMargins(0, 0, 0, 0)
        groups_lay.setSpacing(3)
        self._groups_box = groups_box

        all_features_flat = set()
        channel_separator_added = False

        for cat, feats in feature_manifest.items():
            # Add separator before channel groups
            if cat.startswith("Channel:") and not channel_separator_added:
                sep = self._make_separator("Intensity Channels", groups_box)
                groups_lay.addWidget(sep)
                channel_separator_added = True

            all_features_flat.update(feats)
            group_w = _FeatureGroupWidget(
                cat, feats,
                pca_set=set(),  # will be set by preset
                descriptions=self._descriptions,
                parent=groups_box,
            )
            group_w.selection_changed.connect(self._on_selection_changed)
            group_w.toggled.connect(self._on_group_toggled)
            groups_lay.addWidget(group_w)
            self._group_widgets[cat] = group_w

        body.addWidget(groups_box)

        self._all_features = all_features_flat

        # --- Options section ---
        options = make_dialog_group("Options", form)
        options_lay = QVBoxLayout(options)
        options_lay.setContentsMargins(8, 6, 8, 6)
        options_lay.setSpacing(6)
        self._options_group = options

        self._skip_prob_cb = QCheckBox(
            "Skip probability features (recommended after smoothing)",
            options,
        )
        self._skip_prob_cb.setChecked(was_smoothed)
        self._skip_prob_cb.stateChanged.connect(self._on_skip_prob_changed)
        options_lay.addWidget(self._skip_prob_cb)

        self._remove_border_cb = QCheckBox(
            "Remove border cells from final results", options,
        )
        self._remove_border_cb.setChecked(was_smoothed)
        options_lay.addWidget(self._remove_border_cb)

        # Conditional notes: the smoothing one is a warning (amber block),
        # the border-cells one a plain help line
        self._smooth_note: Optional[QLabel] = None
        self._border_note: Optional[QLabel] = None
        if was_smoothed:
            note = QLabel(
                "Smooth detected — probability features are misaligned "
                "with the smoothed volume and should be skipped.",
                options,
            )
            note.setWordWrap(True)
            note.setStyleSheet(PANEL_WARN_STYLE)
            options_lay.addWidget(note)
            self._smooth_note = note

        if has_saved_border_cells:
            border_note = QLabel(
                "Border cells will be temporarily restored for neighbor "
                "computation, then removed from the final DataFrame.",
                options,
            )
            border_note.setWordWrap(True)
            border_note.setStyleSheet(PANEL_HELP_STYLE)
            options_lay.addWidget(border_note)
            self._border_note = border_note

        body.addWidget(options)
        body.addStretch(1)

        # --- Buttons (fixed below the form): Cancel, then the green
        # confirm, which Enter presses ---
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._cancel_btn = self._foot_button("Cancel", _DIALOG_BTN_CANCEL)
        self._extract_btn = self._foot_button(
            "Extract Features", dialog_confirm_btn_style(STEP4_ACCENT))
        self._extract_btn.setDefault(True)
        self._cancel_btn.clicked.connect(self.reject)
        self._extract_btn.clicked.connect(self.accept)
        btn_row.addWidget(self._cancel_btn)
        btn_row.addWidget(self._extract_btn)
        root.addLayout(btn_row)

        # --- Apply initial preset ---
        self._apply_preset_by_index(0)
        # the tick starts ticked after a smoothing: grey its group at once
        if self._skip_prob_cb.isChecked():
            self._on_skip_prob_changed()

        self._fitted = False
        self._fit_to_screen()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def selected_pca_features(self) -> list[str]:
        """Return list of feature names currently checked for PCA."""
        result = []
        for gw in self._group_widgets.values():
            result.extend(gw.checked_features())
        return result

    def selected_preset_name(self) -> str:
        """Return current preset name, or 'Custom (based on ...)'."""
        if self._is_selection_matching_preset():
            return self._base_preset_name
        if self._base_preset_name:
            return f"Custom (based on {self._base_preset_name})"
        return "Custom"

    def skip_probability(self) -> bool:
        return self._skip_prob_cb.isChecked()

    def remove_border(self) -> bool:
        return self._remove_border_cb.isChecked()

    def pca_mode(self) -> str | None:
        """Return the PCA mode for the selected preset ('qc', 'eda', or None)."""
        idx = self._preset_combo.currentIndex()
        base_name = self._preset_combo.itemData(idx)
        preset = self._pca_presets.get(base_name, {})
        return preset.get("mode")

    # -----------------------------------------------------------------
    # Internals
    # -----------------------------------------------------------------

    def _foot_button(self, text: str, style: str) -> QPushButton:
        """A foot button held at its own size, so a narrow window never
        squeezes it below its word (a style sheet ``min-width`` becomes the
        button's explicit minimum, which a layout may otherwise honour over
        the word's width)."""
        btn = QPushButton(text, self)
        btn.setStyleSheet(style)
        btn.ensurePolished()
        btn.setMinimumWidth(btn.sizeHint().width())
        return btn

    def _on_preset_changed(self, index: int):
        self._apply_preset_by_index(index)

    def _apply_preset_by_index(self, index: int):
        """Apply a named preset: check/uncheck features accordingly."""
        base_name = self._preset_combo.itemData(index)
        self._base_preset_name = base_name
        preset = self._pca_presets.get(base_name, {})

        features = preset.get("features")
        desc = preset.get("description", "")
        self._preset_desc.setText(desc)

        # Resolve feature set
        if features is None:
            # "Standard" — all numeric features (excluding position, orientation vectors)
            pca_set = standard_pca_set(self._all_features)
        elif features:
            pca_set = set(features)
        else:
            pca_set = set()

        for gw in self._group_widgets.values():
            gw.set_pca_features(pca_set)

        self._update_selection_count()

    def _on_selection_changed(self):
        """Called when any individual feature checkbox changes."""
        self._update_selection_count()
        self._update_preset_label()

    def _update_selection_count(self):
        n = len(self.selected_pca_features())
        self._selection_label.setText(f"{n} features selected for PCA")

    def _is_selection_matching_preset(self) -> bool:
        """Check if current selection matches the active preset exactly."""
        preset = self._pca_presets.get(self._base_preset_name, {})
        preset_features = preset.get("features")
        current = set(self.selected_pca_features())

        if preset_features is None:
            # "Standard" — all numeric minus exclusions
            return current == standard_pca_set(self._all_features)
        else:
            # Named preset — compare against its feature list
            # Only compare features that actually exist in the manifest
            expected = set(preset_features) & self._all_features
            return current == expected

    def _update_preset_label(self):
        """Update the preset description to show Custom if diverged."""
        if self._is_selection_matching_preset():
            preset = self._pca_presets.get(self._base_preset_name, {})
            self._preset_desc.setText(preset.get("description", ""))
        else:
            n = len(self.selected_pca_features())
            self._preset_desc.setText(
                f"Custom selection based on {self._base_preset_name} "
                f"({n} features)"
            )

    def _on_skip_prob_changed(self, _state=None):
        """Dim the Probability group when skip is checked.  Reads the box,
        not the signal's argument: PyQt6 emits ``stateChanged`` as a bare
        int, which never equals the ``Qt.Checked`` enum."""
        prob_group = self._group_widgets.get("Probability")
        if prob_group:
            prob_group.set_dimmed(self._skip_prob_cb.isChecked())

    def _on_group_toggled(self):
        """An opened group grows the window when the screen has the room."""
        if self.isVisible():
            self._body.layout().activate()
            if self._fit_to_screen(keep_width=True, grow_only=True):
                self._keep_on_screen()

    @staticmethod
    def _make_separator(text: str, parent: QWidget = None) -> QWidget:
        """A caption between two hairlines."""
        container = mark_dialog_wrap(QWidget(parent))
        lay = QHBoxLayout(container)
        lay.setContentsMargins(0, 6, 0, 2)
        lay.setSpacing(8)

        def _line():
            line = QFrame(container)
            line.setFrameShape(QFrame.NoFrame)
            line.setStyleSheet(DIALOG_HAIRLINE_STYLE)
            line.setFixedHeight(1)
            return line

        lay.addWidget(_line(), 1)
        label = QLabel(text, container)
        label.setStyleSheet(DIALOG_CAPTION_STYLE)
        lay.addWidget(label)
        lay.addWidget(_line(), 1)
        return container

    # -----------------------------------------------------------------
    # The window's size: the whole form when it fits, else a scroll bar
    # -----------------------------------------------------------------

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

    def _keep_on_screen(self):
        """Move the window up (never above the screen's top) when its frame
        would run off the bottom of the screen."""
        avail = self._available_rect()
        bottom = self.y() + self.height() + _FRAME_ROOM
        if bottom > avail.y() + avail.height():
            self.move(self.x(), max(
                avail.y(), avail.y() + avail.height()
                - self.height() - _FRAME_ROOM))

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
