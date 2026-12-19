"""EDA Workbench — dockable widget for interactive feature analysis.

Phase 1: Dockable widget + dark theme + feature table with checkboxes,
grouped by category. Foundation for sparklines, transforms, and
dimensionality reduction in later phases.

Phase 2: Sparkline histograms, skewness indicators, normality tests
in the feature table.  Uses feature_stats.py for pure computation.

Step 4 revamp, brick B3a: one 578 px column -- the
"what you see" line, the pinned plot part (plot, legend, selection card,
busy strip), a draggable divider, then the tabs Features · Map · Groups;
at a wide dock the feature panel moves to a 420 px left column.  Every
sentence and help line lives in ``_workbench_text.py``.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from qtpy.QtCore import QEvent, Qt, QTimer, Signal
from qtpy.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QPainter,
    QPixmap,
)
from qtpy.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QShortcut,
    QSplitterHandle,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from napari_epicycle.segmentation import _workbench_text as T
from napari_epicycle.segmentation._stack_row_delegate import (
    CHECK_DISABLED_STYLE,
)

H = T.WORKBENCH_HELP_LINES


# ---------------------------------------------------------------------------
# Feature category definitions
# ---------------------------------------------------------------------------

# Map feature names to their category for grouped display
_FEATURE_CATEGORIES = {
    # Core morphology
    "area": "Morphology",
    "area_filled": "Morphology",
    "equivalent_diameter": "Morphology",
    "extent": "Morphology",
    "euler_number": "Morphology",
    "bbox_volume": "Morphology",
    "compactness": "Morphology",
    "fill_ratio": "Morphology",
    # Shape (proportions, the fitted ellipsoid and its inertia values)
    "sphericity": "Shape",
    "aspect_ratio": "Shape",
    "z_span": "Shape",
    "z_elongation": "Shape",
    "xy_elongation": "Shape",
    "ellipsoid_solidity": "Shape",
    "discrete_compactness": "Shape",
    "inertia_elongation": "Shape",
    "inertia_flatness": "Shape",
    "axis_major_length": "Shape",
    "axis_minor_length": "Shape",
    "inertia_eigval_major": "Shape",
    "inertia_eigval_mid": "Shape",
    "inertia_eigval_minor": "Shape",
    "solidity": "Shape",
    "true_sphericity": "Shape",
    # Orientation (principal axis directions and the long axis's tilt)
    "major_axis_z_angle": "Orientation",
    "major_axis_z": "Orientation",
    "major_axis_y": "Orientation",
    "major_axis_x": "Orientation",
    "mid_axis_z": "Orientation",
    "mid_axis_y": "Orientation",
    "mid_axis_x": "Orientation",
    "minor_axis_z": "Orientation",
    "minor_axis_y": "Orientation",
    "minor_axis_x": "Orientation",
    # Surface
    "surface_area": "Surface",
    "roughness": "Surface",
    # NOTE: Intensity and Membrane categories removed from Step 4.
    # These features are now computed per-channel via compute_channel_intensity
    # (11 features each). Dynamic channel categorization in _rebuild_table()
    # handles them as "Channel: {name}" groups.
    # Probability
    "prob_mean": "Probability",
    "prob_p10": "Probability",
    "prob_std": "Probability",
    "prob_boundary_mean": "Probability",
    "prob_interior_mean": "Probability",
    "prob_boundary_drop": "Probability",
    "prob_weighted_volume": "Probability",
    "prob_soft_hard_ratio": "Probability",
    "prob_boundary_entropy": "Probability",
    "prob_mask_entropy": "Probability",
    "prob_edge_gradient": "Probability",
    "prob_edge_gradient_std": "Probability",
    # Neighbor / adjacency
    "neighbor_count": "Neighbors",
    "nearest_neighbor_distance": "Neighbors",
    "max_contact_fraction": "Neighbors",
    "background_fraction": "Neighbors",
    "nn_count_r1": "Neighbors",
    "nn_count_r3": "Neighbors",
    "nn_birth_median": "Neighbors",
    "nn_birth_std": "Neighbors",
    "nn_accumulation_rate": "Neighbors",
    "nn_accumulation_knee": "Neighbors",
    "mean_neighbor_size_ratio": "Neighbors",
    "neighbor_size_cv": "Neighbors",
    "contact_weighted_neighbor_size_ratio": "Neighbors",
    # Neighbor layers (the neighbours from the object's bottom to its top)
    "basal_neighbor_count": "Neighbor layers",
    "apical_neighbor_count": "Neighbor layers",
    "neighbor_z_turnover": "Neighbor layers",
    "neighbor_persistence_ratio": "Neighbor layers",
    # Skeleton
    "skeleton_branches": "Skeleton",
    "skeleton_nodes": "Skeleton",
    "skeleton_length": "Skeleton",
    # Cross-section (epithelial)
    "apical_area": "Cross-Section",
    "basal_area": "Cross-Section",
    "apical_basal_area_ratio": "Cross-Section",
    "max_cross_section_z_relative": "Cross-Section",
    "cross_section_taper": "Cross-Section",
    "cross_section_bulge": "Cross-Section",
    # Named composites
    "merge_signal": "Composites",
    "fragment_signal": "Composites",
    "boundary_confidence": "Composites",
    "shape_abnormality": "Composites",
    "qc_score": "Composites",
    # Position (centroid coordinates)
    "centroid-0": "Position",
    "centroid-1": "Position",
    "centroid-2": "Position",
    # The pairing check against another run of the same patch (Step 3).
    # Not a catalogue feature: it needs two runs; the manifest leaves this
    # category out unless asked (``get_feature_manifest(include_match=)``).
    "match_count": "Overlap with other run",
    "match_id": "Overlap with other run",
    "match_overlap": "Overlap with other run",
    "match_shared": "Overlap with other run",
    "match_minor_ratio": "Overlap with other run",
}

#: the category of the pairing check's columns
_MATCH_CATEGORY = "Overlap with other run"

_CATEGORY_ORDER = [
    "Morphology", "Shape", "Orientation", "Surface",
    "Probability", "Neighbors", "Neighbor layers", _MATCH_CATEGORY, "Skeleton",
    "Cross-Section", "Composites", "Position",
]

# One-line descriptions for feature name tooltips (from Feature Reference)
_FEATURE_DESCRIPTIONS = {
    # Core morphology
    "area": "Total volume of the cell mask (voxels or µm³). Abnormally large → merge, tiny → fragment.",
    "area_filled": "Volume with all internal holes filled. Compare with area to detect hollow cells.",
    "equivalent_diameter": "Diameter of a sphere with the same volume. Size-normalized comparison.",
    "extent": "Fraction of bounding box filled. Low = sparse/elongated, high = compact.",
    "euler_number": "Topological invariant: 1 = solid, <1 = holes or tunnels. Detects donut artifacts.",
    "bbox_volume": "Volume of the axis-aligned bounding box.",
    "compactness": "area / bbox_volume. 1.0 = fills entire box. Lower = more irregular.",
    "fill_ratio": "area / area_filled. 1.0 = no internal holes. <1 = has cavities.",
    # Shape / orientation
    "sphericity": "How sphere-like the bounding box proportions are.",
    "aspect_ratio": "Longest / shortest bounding box edge. High = very elongated.",
    "z_span": "Extent along Z. Very short = flat, very tall = columnar.",
    "z_elongation": "z_span / max(Y, X). >1 = vertically elongated, <1 = flat.",
    "xy_elongation": "max(Y, X) / min(Y, X). >1 = elliptical cross-section, 1.0 = circular.",
    "ellipsoid_solidity": "Volume / best-fit ellipsoid volume. >1 = extends beyond, <1 = smaller.",
    "major_axis_z_angle": "Angle between major inertia axis and Z (degrees). 0° = vertical, 90° = horizontal.",
    "inertia_elongation": (
        "The square root of the largest over the smallest inertia "
        "eigenvalue, √(I₀/I₂): 1.0 for a sphere, higher for a more "
        "elongated shape."),
    "inertia_flatness": (
        "The square root of the middle over the largest inertia eigenvalue, "
        "√(I₁/I₀): 1.0 for a sphere or a rod, lower (down to about 0.71) "
        "for a flatter, more disc-like shape."),
    "axis_major_length": "Length of the longest principal axis.",
    "axis_minor_length": "Length of the shortest principal axis.",
    # Orientation
    "major_axis_z": "Major principal axis Z-component. Defines cell orientation direction.",
    "major_axis_y": "Major principal axis Y-component.",
    "major_axis_x": "Major principal axis X-component.",
    "mid_axis_z": "Middle principal axis Z-component.",
    "mid_axis_y": "Middle principal axis Y-component.",
    "mid_axis_x": "Middle principal axis X-component.",
    "minor_axis_z": "Minor principal axis Z-component.",
    "minor_axis_y": "Minor principal axis Y-component.",
    "minor_axis_x": "Minor principal axis X-component.",
    "inertia_eigval_major": "Largest inertia eigenvalue. Proportional to spread along major axis.",
    "inertia_eigval_mid": "Middle inertia eigenvalue.",
    "inertia_eigval_minor": "Smallest inertia eigenvalue. Low = elongated along that axis.",
    # Surface
    "surface_area": "Triangle mesh surface area (marching cubes). Sensitive to roughness.",
    "true_sphericity": (
        "The surface area of a sphere with the same volume divided by the "
        "object's surface area, π^(1/3)·(6V)^(2/3)/SA: 1.0 for a perfect "
        "sphere, lower for an irregular shape."),
    "roughness": (
        "The object's surface area divided by that of a sphere with the "
        "same volume (the inverse of true sphericity): 1.0 for a smooth "
        "sphere, higher for a bumpier or less round shape."),
    "solidity": "V / convex_hull_V. 1.0 = perfectly convex. Lower = concavities/lobes.",
    "discrete_compactness": "Bribiesca C_d = (n - A_v/6) / (n - n^(2/3)). 1.0 = perfect cube; voxel-face based, orthogonal to true_sphericity.",
    # NOTE: Per-seg-channel intensity descriptions removed.
    # Channel-specific descriptions are generated dynamically by
    # _get_channel_description() below.
    # Probability
    "prob_mean": "Overall segmentation confidence. Low = uncertain.",
    "prob_p10": "10th percentile probability. Low = weak evidence at cell edges.",
    "prob_std": "Variation in probability values within the mask.",
    "prob_boundary_mean": "Mean probability at boundaries.",
    "prob_interior_mean": "Mean probability in interior.",
    "prob_boundary_drop": "Probability drop at boundaries. Large = well-defined edges.",
    "prob_weighted_volume": "Soft volume. Low ratio vs mask = extends beyond confident region.",
    "prob_soft_hard_ratio": "Soft/hard volume ratio. Low = mask extends beyond confident region.",
    "prob_boundary_entropy": "Shannon entropy at boundaries. High = uncertain segmentation.",
    "prob_mask_entropy": "Shannon entropy of mask probabilities. High = uncertain.",
    "prob_edge_gradient": "Gradient magnitude at boundaries. High = sharp edges (good).",
    "prob_edge_gradient_std": "Variation in edge sharpness. High = inconsistent boundaries.",
    # Neighbors
    "neighbor_count": "Number of distinct labels touching this cell.",
    "nearest_neighbor_distance": "EDT distance to closest neighbor (voxels).",
    "max_contact_fraction": "Largest shared surface / total surface. High = one dominant neighbor.",
    "background_fraction": "Surface touching background. High = isolated cell.",
    "nn_count_r1": "Neighbors at radius 1 (direct contact). The 'hard' neighbor count.",
    "nn_count_r3": "Neighbors within radius 3. Includes near-neighbors across 1-2 voxel gaps.",
    "nn_birth_median": "Median birth radius. Typical gap width to neighbors (more robust than min).",
    "nn_birth_std": "Std of birth radii. Low = uniform packing, high = heterogeneous.",
    "nn_accumulation_rate": "Slope of cumulative neighbors vs radius. Steep = dense tissue.",
    "nn_accumulation_knee": "Radius at 80% of total neighbors. Early = tight, late = scattered.",
    "mean_neighbor_size_ratio": "Cell volume / mean neighbor volume. >2 = merge, <0.5 = fragment.",
    "neighbor_size_cv": "CV of neighbor volumes. High = boundary between different-sized populations.",
    "contact_weighted_neighbor_size_ratio": "Size ratio weighted by contact area. Emphasizes true neighbors.",
    # Neighbor layers
    "basal_neighbor_count": "Distinct neighbors in bottom third of Z-range.",
    "apical_neighbor_count": "Distinct neighbors in top third of Z-range.",
    "neighbor_z_turnover": "1 − |basal∩apical|/|basal∪apical|. 0 = same neighbors, 1 = completely different.",
    "neighbor_persistence_ratio": "|basal∩apical| / total. High = stable columnar packing.",
    # Skeleton
    "skeleton_branches": "Number of branches. High = complex/lobulated shape.",
    "skeleton_nodes": "Number of branch points (junctions).",
    "skeleton_length": "Total skeleton path length (voxels).",
    # Cross-section
    "apical_area": "Mean cross-section area in top 20% of Z-range.",
    "basal_area": "Mean cross-section area in bottom 20% of Z-range.",
    "apical_basal_area_ratio": "apical/basal. <0.5 = pyramidal, ~1 = columnar, >2 = inverted.",
    "max_cross_section_z_relative": "Z of widest slice [0,1]. 0 = bottom, 0.5 = barrel, 1 = top.",
    "cross_section_taper": "Slope of area vs Z. Negative = pyramid, positive = expanding, ~0 = columnar.",
    "cross_section_bulge": "RMS residual / mean area. High = vase, barrel, or dumbbell (merge signal).",
    # Composites
    "merge_signal": "Weighted composite: how merge-like is this cell? High = suspicious.",
    "fragment_signal": "Weighted composite: how fragment-like? High = suspicious.",
    "boundary_confidence": "Probability-based boundary confidence. High = good. Requires prob features.",
    "shape_abnormality": "Population-relative shape outlier score. High = unusual shape.",
    "qc_score": "Mean |robust z-score| across all features. Higher = more unusual cell.",
    # Position
    "centroid-0": "Cell centroid Z coordinate (voxels). Spatial position along Z axis.",
    "centroid-1": "Cell centroid Y coordinate (voxels). Spatial position along Y axis.",
    "centroid-2": "Cell centroid X coordinate (voxels). Spatial position along X axis.",
    # Overlap with other run (the pairing check against another run of the
    # patch).
    # The 0.20 is the check's link floor, written as its help states it.
    "match_count": "How many objects of the other run overlap this one (shared voxels at least 0.20 of the smaller object).",
    "match_id": "The label, in the other run, of the object it shares the most voxels with (0 = none, too small, or not measured).",
    "match_overlap": "How much this object and its best match overlap: shared voxels over the smaller of the two [0,1]; 1 = one lies wholly inside the other.",
    "match_shared": "The largest number of objects of this run that any one of its matches overlaps; 2 or more = a match is shared (e.g. one nucleus across two cells).",
    "match_minor_ratio": "Voxels shared with its second match over those shared with its best match [0,1]: near 0 = one clear match, near 1 = split evenly between two; blank with fewer than two matches.",
}

# Dynamic channel feature descriptions
_CHANNEL_STAT_DESCRIPTIONS = {
    "_intensity_mean": "Average pixel brightness inside the cell mask.",
    "_intensity_median": "Median pixel brightness inside the cell mask.",
    "_intensity_std": "Variation in brightness. High = heterogeneous staining.",
    "_intensity_min": "Darkest voxel in the mask.",
    "_intensity_max": "Brightest voxel in the mask.",
    "_intensity_sum": "Total brightness across all voxels in the mask.",
    "_intensity_cv": "Coefficient of variation (std/mean). Normalized variability.",
    "_boundary_intensity_mean": "Mean brightness in the 2-voxel outer shell.",
    "_interior_intensity_mean": "Mean brightness in the eroded core.",
    "_boundary_interior_ratio": "boundary/interior. >1 = bright membrane. ~1 = possible merge.",
    "_z_intensity_variation": "Std of per-Z-slice means. High = inconsistent staining or Z-artifact.",
}


def _get_feature_description(feat_name: str) -> str:
    """Return tooltip description, including dynamic channel features."""
    if feat_name in _FEATURE_DESCRIPTIONS:
        return _FEATURE_DESCRIPTIONS[feat_name]
    # Check channel feature suffixes, longest first: "_intensity_mean" is
    # also the end of "_boundary_intensity_mean" and
    # "_interior_intensity_mean", which have their own sentences.
    for suffix in sorted(_CHANNEL_STAT_DESCRIPTIONS, key=len, reverse=True):
        if feat_name.endswith(suffix):
            return _CHANNEL_STAT_DESCRIPTIONS[suffix]
    return ""


# Import canonical suffix list from feature_registry (single source of truth).
# Sort longest-first so "_boundary_intensity_mean" matches before "_intensity_mean".
from napari_epicycle.segmentation.feature_registry import (
    _CHANNEL_SUFFIXES as _CHANNEL_SUFFIXES_RAW,
)
_CHANNEL_SUFFIXES = tuple(sorted(_CHANNEL_SUFFIXES_RAW, key=len, reverse=True))


def _extract_channel_prefix(feat_name: str) -> str | None:
    """Extract channel prefix from a per-channel feature name.

    Returns the prefix (e.g. ``"membrane"`` from ``"membrane_intensity_mean"``,
    or ``"membrane"`` from ``"membrane_boundary_intensity_mean"``), or None
    if the feature doesn't match any known channel suffix.
    """
    for suffix in _CHANNEL_SUFFIXES:
        if feat_name.endswith(suffix):
            prefix = feat_name[: -len(suffix)]
            if prefix:  # non-empty prefix
                return prefix
    return None


# Styling constants -- the family's neutral dock skin:
# the navy panes (#1e1e2e / #333348) go; green only on controls.
_BG = "#23242b"
_BG_CONTENT = "#23242b"
_TEXT = "#e0e0e0"
_TEXT_DIM = "#999999"
_ACCENT = "#6abf69"
_ACCENT_LIGHT = "#8bc34a"
_HEADER_BG = "#2a2c33"
_ROW_ALT = "rgba(255, 255, 255, 0.02)"
_SELECTED_BG = "rgba(255, 255, 255, 0.08)"
_AMBER = "#d4a843"
#: The bad tier's own orange (qc_plot_widget._TIER_COLORS["bad"]), for
#: Mark bad instead of today's red.
_BAD_ORANGE = "#FF7828"
_GOOD_GREEN = "#50C878"
#: The mockup's grey for unassigned (its plot colour is B3b's).
_UNASSIGNED_GREY = "#8b909a"

#: The dock's small secondary button (All, None, Unmark, Undo, the Cells
#: tab's ◀ ▶).
_SMALL_BTN_STYLE = """
            QPushButton {
                background: rgba(255, 255, 255, 0.05);
                border: 1px solid rgba(255, 255, 255, 0.10);
                border-radius: 4px; color: #cccccc;
                padding: 4px 10px; font-size: 10px;
            }
            QPushButton:hover { background: rgba(255, 255, 255, 0.10); }
            QPushButton:checked {
                background: rgba(106, 191, 105, 0.25);
                border-color: rgba(106, 191, 105, 0.50); color: #ffffff;
            }
            QPushButton:disabled { color: #666666; }
        """

# Sparkline dimensions (a 46 x 16 sparkline)
_SPARK_W = 46
_SPARK_H = 16

# --- The Workbench layout ---------------------------------
#: The dock widths the layout is built for: tabbed beside the plugin, and
#: split out with the features in a left column.
WORKBENCH_NARROW_W = 578
WORKBENCH_WIDE_W = 1000
#: The dock's ``?`` (in the see row, right of Colours in viewer): the
#: Workbench guide, opened on its first card, in Step 4's green with the
#: window's crumb.  A card the guide lacks (or a guide not written yet)
#: falls back to card 1 / the "not yet written" page.
WORKBENCH_GUIDE = "step4_workbench.md"
WORKBENCH_GUIDE_CARD = "the-plot"
WORKBENCH_GUIDE_CRUMB = "Step 4 › Workbench"
#: what the see row's margins give to its label for the ``?`` (px)
_SEE_ROW_GIVE = 3
#: The left feature column at the wide width.
WORKBENCH_LEFT_COL_W = 420
#: Resize hysteresis (Appendix B R6): the feature panel moves
#: to the left column at WIDE_ON or wider, back into its tab below
#: WIDE_OFF.  The earlier 1020 / 980 put the 1000 px layout itself INSIDE the
#: band (a 1000 px dock stayed narrow when it grew from 578), so the band
#: sits below 1000 instead: 420 + 578 = 998 px is where the column fits.
WORKBENCH_WIDE_ON_PX = 1000
WORKBENCH_WIDE_OFF_PX = 960
#: The divider's own height (9 px, green on hover).
WORKBENCH_HANDLE_PX = 9
#: The plot height a divider reset gives (the mockup's default plot): 270 px
#: in the 578 px layout, 340 px split out (the mockup's ``sizePlot``).
WORKBENCH_PLOT_DEFAULT_PX = 270
WORKBENCH_PLOT_DEFAULT_WIDE_PX = 340
#: The least the tabs keep: the first reset waits until they can have it,
#: a reset never takes it, and the plot's kept height (a chrome line that
#: appears grows the top pane) gives way at it.
WORKBENCH_TABS_MIN_PX = 160
#: The pinned part's height WITHOUT the plot, at 578 px
#: (WORKBENCH_PINNED_PX): toolbar, the axes row wrapped for a feature colour,
#: legend, the selection card with every chip and the busy strip on.  The
#: mockup measures 331.8 px there (headless Chrome, 603.8 px pinned less its
#: 272 px plot, B3a mockup check); + 5 %.
WORKBENCH_PINNED_PX = 348


# ---------------------------------------------------------------------------
# Sparkline renderer (QPixmap)
# ---------------------------------------------------------------------------

def render_sparkline(
    counts: np.ndarray,
    max_count: int,
    *,
    bar_color: str = _ACCENT,
    bg_color: str = _BG_CONTENT,
    width: int = _SPARK_W,
    height: int = _SPARK_H,
    selection=None,
    edges=None,
    mark_color: str = "#ffffff",
) -> QPixmap:
    """Render a mini histogram as a QPixmap.

    With ``selection`` (``(median, q1, q3[, n])`` of the selected cells, in
    the same values as the histogram) and the histogram's bin ``edges``, a
    1 px tick is drawn at the median and a 2 px bar along the middle half
    under it (the bar only when more than one cell is selected), placed on
    the bars' own pixels.

    Parameters
    ----------
    counts : array of int
        Bin counts from compute_histogram.
    max_count : int
        Maximum bin count (for normalization across features).
    bar_color : str
        Hex color for the bars.
    bg_color : str
        Hex color for the background.
    width, height : int
        Pixel dimensions of the output pixmap.

    Returns
    -------
    QPixmap
    """
    pixmap = QPixmap(width, height)
    pixmap.fill(QColor(bg_color))

    if max_count == 0 or len(counts) == 0:
        return pixmap

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, False)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QBrush(QColor(bar_color)))

    n_bins = len(counts)
    bar_w = max(1, width // n_bins)
    padding = 1  # 1px gap between bars

    for i, c in enumerate(counts):
        if c == 0:
            continue
        bar_h = max(1, int((c / max_count) * (height - 2)))
        x = i * bar_w
        y = height - bar_h - 1
        painter.drawRect(x, y, max(1, bar_w - padding), bar_h)

    if selection is not None and edges is not None and len(edges) >= 2:
        _draw_selection_mark(painter, selection, edges,
                             drawn=n_bins * bar_w, height=height,
                             color=mark_color)
    painter.end()
    return pixmap


def sparkline_x(value: float, edges, drawn: int) -> int:
    """The pixel column of *value* on a sparkline whose bars span the
    first *drawn* pixels from ``edges[0]`` to ``edges[-1]``."""
    lo, hi = float(edges[0]), float(edges[-1])
    if not np.isfinite(value) or hi <= lo:
        return 0
    x = int(np.floor((float(value) - lo) / (hi - lo) * drawn))
    return max(0, min(drawn - 1, x))


def _draw_selection_mark(painter, selection, edges, *, drawn, height, color):
    med, q1, q3 = (float(v) for v in tuple(selection)[:3])
    n = int(selection[3]) if len(tuple(selection)) > 3 else 2
    if not np.isfinite(med):
        return
    painter.setPen(Qt.NoPen)
    painter.setBrush(QBrush(QColor(color)))
    painter.drawRect(sparkline_x(med, edges, drawn), 0, 1, height - 3)
    if n > 1 and np.isfinite(q1) and np.isfinite(q3):
        x1 = sparkline_x(q1, edges, drawn)
        x2 = sparkline_x(q3, edges, drawn)
        painter.drawRect(x1, height - 2, max(1, x2 - x1 + 1), 2)


# ---------------------------------------------------------------------------
# The Features tab's own small widgets: the find box, a group's tick box
# ---------------------------------------------------------------------------

from qtpy.QtCore import QRect  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QLineEdit,
    QStyle,
    QStyleOptionViewItem,
    QToolTip,
)


class _FindEdit(QLineEdit):
    """The find box.  Esc clears it while it holds text, and takes the key
    before the dock's own Esc (which clears the cell selection) can."""

    def event(self, e):  # noqa: D401
        if (e.type() == QEvent.ShortcutOverride
                and e.key() == Qt.Key_Escape and self.text()):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):  # noqa: N802
        if e.key() == Qt.Key_Escape and self.text():
            self.clear()
            e.accept()
            return
        super().keyPressEvent(e)


class _FeatureTable(QTableWidget):
    """The feature table; the dock may take a key before Qt does.  It
    knows the row under the mouse (``hover_row``, -1 for none): a feature
    row shows its pin star while the mouse is anywhere on it.

    A left click on a star is the table's own: the press, the release and
    a double-click there never reach Qt's item view, so the click neither
    selects the row nor reaches ``cellClicked`` (the detail panel and the
    gate stay as they are).  The release over the same star says
    ``star_clicked``."""

    #: A click on the pin star of the named feature.
    star_clicked = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._key_handler = None
        self._star_press = None
        self.hover_row = -1
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        # a wheel scroll moves the rows under a still mouse
        self.verticalScrollBar().valueChanged.connect(
            self._hover_from_cursor)

    def _set_hover_row(self, row: int) -> None:
        if row != self.hover_row:
            self.hover_row = row
            self.viewport().update()

    def _hover_from_cursor(self, *_):
        from qtpy.QtGui import QCursor

        pos = self.viewport().mapFromGlobal(QCursor.pos())
        inside = self.viewport().rect().contains(pos)
        self._set_hover_row(self.rowAt(pos.y()) if inside else -1)

    @staticmethod
    def _pos(e):
        return e.position().toPoint() if hasattr(e, "position") else e.pos()

    def star_at(self, pos):
        """The feature whose pin star is at *pos* (viewport coordinates),
        or None."""
        index = self.indexAt(pos)
        if not index.isValid() or not index.data(PIN_ROLE):
            return None
        delegate = self.itemDelegateForColumn(index.column())
        if not hasattr(delegate, "pin_rect"):
            return None
        opt = QStyleOptionViewItem()
        opt.initFrom(self)
        opt.widget = self
        opt.rect = self.visualRect(index)
        rect = delegate.pin_rect(opt, index)
        if rect is None or not rect.contains(pos):
            return None
        return str(index.data(PIN_ROLE))

    def mousePressEvent(self, e):  # noqa: N802
        if e.button() == Qt.LeftButton:
            feat = self.star_at(self._pos(e))
            if feat is not None:
                self._star_press = feat
                e.accept()
                return
        self._star_press = None
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):  # noqa: N802
        # the second press of a double-click on a star is a second click
        self.mousePressEvent(e)

    def mouseReleaseEvent(self, e):  # noqa: N802
        feat, self._star_press = self._star_press, None
        if feat is not None:
            if (e.button() == Qt.LeftButton
                    and self.star_at(self._pos(e)) == feat):
                self.star_clicked.emit(feat)
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def mouseMoveEvent(self, e):  # noqa: N802
        pos = self._pos(e)
        self._set_hover_row(self.rowAt(pos.y()))
        if self._star_press is not None:
            return          # a drag from a star selects nothing
        super().mouseMoveEvent(e)

    def viewportEvent(self, e):  # noqa: N802
        if e.type() == QEvent.Leave:
            self._set_hover_row(-1)
        return super().viewportEvent(e)

    def set_key_handler(self, handler) -> None:
        self._key_handler = handler

    def keyPressEvent(self, e):  # noqa: N802
        handler = self._key_handler
        if handler is not None and handler(e):
            e.accept()
            return
        super().keyPressEvent(e)


from qtpy.QtWidgets import QStyledItemDelegate  # noqa: E402

#: The name cell's role holding its odd-value tag (" · 2 odd").
ODD_TAG_ROLE = int(Qt.UserRole) + 7
#: The name cell's role holding the feature a pin star pins (feature rows
#: only; a group header has none).
PIN_ROLE = int(Qt.UserRole) + 8
#: The name cell's role: True when the feature is pinned.
PINNED_ROLE = int(Qt.UserRole) + 9
#: The pin star's room at the right of the name cell, in pixels.
PIN_W = 16


class _NameDelegate(QStyledItemDelegate):
    """Paints a feature name as Qt does, then its odd-value tag (when it
    has one) after the name, in amber.  A name too long for the cell
    loses its middle (an ellipsis), never the tag.  A feature row keeps
    room at its right for the pin star: ★ when the feature is pinned, ☆
    while the mouse is on the row; the table takes a click on the star
    (``_FeatureTable.star_clicked``)."""

    def glyph(self, index) -> str:
        """The star the name cell shows now ("" for none)."""
        if not index.isValid() or not index.data(PIN_ROLE):
            return ""
        if index.data(PINNED_ROLE):
            return T.PIN_ON
        table = self.parent()
        if getattr(table, "hover_row", -1) == index.row():
            return T.PIN_OFF
        return ""

    @staticmethod
    def _text_rect(option):
        widget = option.widget
        style = widget.style() if widget is not None else None
        if style is not None:
            return style.subElementRect(QStyle.SE_ItemViewItemText, option,
                                        widget)
        return option.rect.adjusted(4, 0, -4, 0)

    def pin_rect(self, option, index):
        """Where the star sits in the cell (view coordinates), or None for
        a row without one."""
        if not index.isValid() or not index.data(PIN_ROLE):
            return None
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        rect = self._text_rect(opt)
        return QRect(rect.right() - PIN_W + 1, option.rect.top(), PIN_W,
                     option.rect.height())

    @staticmethod
    def layout(option, text: str, tag: str, reserve: int = 0):
        """``(shown_name, tag_x, rect)``: the name as it fits beside the
        whole tag (and ``reserve`` pixels kept free at the right), and
        where the tag starts (None without a style)."""
        widget = option.widget
        style = widget.style() if widget is not None else None
        fm = option.fontMetrics
        if style is not None:
            rect = style.subElementRect(QStyle.SE_ItemViewItemText, option,
                                        widget)
            margin = style.pixelMetric(QStyle.PM_FocusFrameHMargin, None,
                                       widget) + 1
        else:
            rect, margin = option.rect.adjusted(4, 0, -4, 0), 0
        room = (rect.width() - 2 * margin - fm.horizontalAdvance(tag)
                - int(reserve))
        shown = text
        if fm.horizontalAdvance(text) > room:
            shown = fm.elidedText(text, Qt.ElideMiddle, max(0, room))
        x = rect.left() + margin + fm.horizontalAdvance(shown)
        return shown, x, rect

    def paint(self, painter, option, index):  # noqa: D401
        tag = str(index.data(ODD_TAG_ROLE) or "")
        pin_row = bool(index.data(PIN_ROLE))
        if not tag and not pin_row:
            super().paint(painter, option, index)
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        # a feature row always keeps the star's room: the name never
        # moves when the star comes and goes
        reserve = PIN_W if pin_row else 0
        shown, x, rect = self.layout(opt, str(opt.text or ""), tag, reserve)
        opt.text = shown
        widget = opt.widget
        style = widget.style() if widget is not None else None
        if style is not None:
            style.drawControl(QStyle.CE_ItemViewItem, opt, painter, widget)
        else:
            super().paint(painter, option, index)
        star = self.glyph(index)
        painter.save()
        try:
            painter.setFont(option.font)
            if tag:
                painter.setPen(QColor(_AMBER))
                painter.drawText(rect.adjusted(x - rect.left(), 0, 0, 0),
                                 int(Qt.AlignLeft | Qt.AlignVCenter), tag)
            if star:
                painter.setPen(QColor(_ACCENT if star == T.PIN_ON
                                      else _TEXT_DIM))
                painter.drawText(self.pin_rect(option, index),
                                 int(Qt.AlignCenter), star)
        finally:
            painter.restore()

    @staticmethod
    def _event_pos(event):
        return (event.position().toPoint() if hasattr(event, "position")
                else event.pos())

    def editorEvent(self, event, model, option, index):  # noqa: N802
        """A mouse event on the star never edits through it (the table
        takes the star's clicks before the view sees them)."""
        kind = event.type()
        if kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease,
                    QEvent.MouseButtonDblClick):
            rect = self.pin_rect(option, index)
            if (rect is not None and event.button() == Qt.LeftButton
                    and rect.contains(self._event_pos(event))):
                return True
        return super().editorEvent(event, model, option, index)

    def helpEvent(self, event, view, option, index):  # noqa: N802
        """The star's own tooltip over the star; the cell's elsewhere."""
        if event is not None and event.type() == QEvent.ToolTip:
            rect = self.pin_rect(option, index)
            if rect is not None and rect.contains(event.pos()):
                QToolTip.showText(event.globalPos(), T.PIN_TIP, view, rect)
                return True
        return super().helpEvent(event, view, option, index)


#: A rich tooltip's longest line, in characters.
TIP_LINE_CHARS = 60


def wrapped_tip(head_lines, body: str, width: int = TIP_LINE_CHARS) -> str:
    """A rich-text tooltip: ``head_lines`` (each wrapped), an empty line,
    then ``body`` wrapped; no line longer than ``width`` characters."""
    import html as _html
    import textwrap

    def wrap(text):
        return [_html.escape(ln) for ln in textwrap.wrap(
            str(text), width, break_long_words=True,
            break_on_hyphens=False)] or [""]

    head = [ln for t in head_lines for ln in wrap(t)]
    return ("<qt><p style='white-space:pre'>" + "<br>".join(head)
            + "<br><br>" + "<br>".join(wrap(body)) + "</p></qt>")


#: The group header's tick box widget: the 16 px box and its margins.
HEADER_BOX_MIN_W = 22


class _HeaderBox(QWidget):
    """The tick box in a group header's first cell: ticked, partly ticked
    or unticked from the group's rows, painted the way the table paints a
    feature row's box.  A click on it ticks or unticks the group; it never
    folds (the fold is a click on the header's words)."""

    clicked = Signal(str)

    def __init__(self, category: str, table, parent=None):
        super().__init__(parent)
        self._category = category
        self._table = table
        self._state = Qt.Unchecked
        self._pressed = False
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        # the table places a cell widget inside the item's padding, which
        # leaves less than the 16 px box and its margins: the box would be
        # cut on its right (the geometry the table sets is held to this)
        self.setMinimumWidth(HEADER_BOX_MIN_W)

    @property
    def category(self) -> str:
        return self._category

    def check_state(self):
        return self._state

    def set_check_state(self, state) -> None:
        if state != self._state:
            self._state = state
            self.update()

    def _cell_rect(self):
        """The whole cell, in this widget's own coordinates (the table
        places a cell widget inside the item's padding)."""
        table = self._table
        index = table.indexAt(self.geometry().center())
        if not index.isValid():
            return self.rect()
        return table.visualRect(index).translated(-self.x(), -self.y())

    def _option(self) -> QStyleOptionViewItem:
        opt = QStyleOptionViewItem()
        opt.initFrom(self._table)
        opt.rect = self._cell_rect()
        opt.features |= QStyleOptionViewItem.HasCheckIndicator
        opt.checkState = self._state
        return opt

    def indicator_rect(self):
        opt = self._option()
        return self._table.style().subElementRect(
            QStyle.SE_ItemViewItemCheckIndicator, opt, self._table)

    def paintEvent(self, event):  # noqa: N802
        opt = self._option()
        opt.rect = self.indicator_rect()
        opt.state |= {Qt.Checked: QStyle.State_On,
                      Qt.PartiallyChecked: QStyle.State_NoChange}.get(
                          self._state, QStyle.State_Off)
        painter = QPainter(self)
        try:
            self._table.style().drawPrimitive(
                QStyle.PE_IndicatorItemViewItemCheck, opt, painter,
                self._table)
        finally:
            painter.end()

    def mousePressEvent(self, e):  # noqa: N802
        if e.button() == Qt.LeftButton:
            self._pressed = True
            e.accept()
        else:
            e.ignore()

    def mouseDoubleClickEvent(self, e):  # noqa: N802
        e.accept()

    def mouseReleaseEvent(self, e):  # noqa: N802
        if self._pressed and e.button() == Qt.LeftButton:
            self._pressed = False
            pos = (e.position().toPoint() if hasattr(e, "position")
                   else e.pos())
            if self.rect().contains(pos):
                self.clicked.emit(self._category)
            e.accept()
        else:
            e.ignore()


def skew_look(value: float) -> tuple:
    """The Skew column's arrow, number and colour.

    Amber when |s| > 1, green below 0.5, grey otherwise; the arrow points
    up-right for a long tail of large values, down-right for small ones.
    """
    if value is None or not np.isfinite(value):
        return "—", _TEXT_DIM
    a = abs(value)
    colour = _AMBER if a > 1.0 else (_ACCENT if a < 0.5 else "#bbbbbb")
    arrow = "↗" if value > 0.5 else ("↘" if value < -0.5 else "→")
    return f"{arrow} {value:.1f}", colour


def loading_tint(value: float) -> QColor:
    """A loading cell's tint: green pushes up the component, red down
    (the mockup's scale, alpha grows with |loading|)."""
    a = min(1.0, abs(float(value)) * 1.6) * 0.6
    if value > 0:
        return QColor(80, 200, 120, int(round(a * 255)))
    return QColor(240, 60, 60, int(round(a * 255)))


#: The words ``QCPlotWidget(layout="workbench")`` shows, passed in so the
#: Step 3 plot module never imports Step 4's sentence table (W1-10).
WORKBENCH_PLOT_TEXTS = {
    "help": T.WORKBENCH_HELP_LINES,
    "UMAP_EMPTY": T.UMAP_EMPTY,
    "TSNE_EMPTY": T.TSNE_EMPTY,
    "MAP_BUSY_EMPTY": T.MAP_BUSY_EMPTY,
    "VIOLIN_GROUPS": T.VIOLIN_GROUPS,
    "MAP_AXES": T.MAP_AXES,
    # B3b re-audit LOW-3: the legend's Step 4 words
    "UNMARKED_WORD": T.UNMARKED_WORD,
    "GROUP_WORD": T.GROUP_WORD,
    "NOISE_WORD": T.NOISE_WORD,
    # "QC status" only on a table that has the column (none of Step 4's
    # does: it painted every cell grey).
    "QC_STATUS_NEEDS_COLUMN": True,
    "VIOLIN_NO_VALUES": T.VIOLIN_NO_VALUES,
    # Step 4's plot additions (the hover, the lasso keys, the far click,
    # Rescaled, the double-click): a key only this table carries, so the
    # plot Step 3 builds from the same widget gains none of them.
    "WB_EXTRAS": True,
    "TIP_DOT_HEAD": T.TIP_DOT_HEAD,
    "TIP_DOT_HEAD_NO_GROUP": T.TIP_DOT_HEAD_NO_GROUP,
    "TIP_DOT_AXES": T.TIP_DOT_AXES,
    "TIP_DOT_COLOUR": T.TIP_DOT_COLOUR,
    "RESCALED_BTN": T.RESCALED_BTN,
    "RESCALED_TIP": T.RESCALED_TIP,
    "AXIS_SCALE_WORD": T.AXIS_SCALE_WORD,
}

#: The Rescale combo's words (the mockup's XF_LABEL); the item DATA stays
#: the transform key every reader uses.
RESCALE_WORDS = {
    "raw": "none", "log": "log", "sqrt": "square root", "rank": "rank",
    "zscore": "z-score", "winsorize": "clip ends", "auto": "auto",
}


# ---------------------------------------------------------------------------
# The selection card's parts -- pure, Qt-free
# ---------------------------------------------------------------------------

#: Step 4's three tier buckets, in the card's order, with their colours:
#: the plot's good / bad (``qc_plot_widget._TIER_COLORS``) and the
#: Workbench's grey unassigned.  "garbage" counts as bad, anything else
#: (empty, NaN, a Step 3 "review") as unmarked -- the rule
#: ``_update_tier_summary`` has always used.
TIER_BUCKETS = (
    ("good", "#50C878"),
    ("bad", "#FF7828"),
    ("unmarked", "#8b909a"),
)


def tier_bucket(tier) -> str:
    """The Step 4 bucket of one ``qc_tier`` value -- the plot's own rule
    (``qc_plot_widget.wb_tier_bucket``), so the card, the legend and the
    drawn highlight always agree (audit E1-5)."""
    from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
        wb_tier_bucket,
    )
    return wb_tier_bucket(tier)


def tier_counts(tiers) -> dict:
    """``{"good": g, "bad": b, "unmarked": u}`` over ``tiers``."""
    out = {name: 0 for name, _ in TIER_BUCKETS}
    for t in tiers:
        out[tier_bucket(t)] += 1
    return out


def selection_card_parts(tiers, first_id=None) -> dict:
    """What the selection card shows for a selection whose tiers are
    ``tiers`` (one per selected cell): line 1, the mix bar's shares and
    the chips.  ``first_id`` names the one cell of SEL_ONE."""
    tiers = list(tiers)
    n = len(tiers)
    if n == 0:
        return {"count_text": T.SEL_NONE, "mix": [], "chips_html": ""}
    if n == 1:
        count_text = T.SEL_ONE.format(id=first_id)
    else:
        count_text = T.SEL_COUNT.format(m=f"{n:,}")
    counts = tier_counts(tiers)
    mix = [(colour, counts[name]) for name, colour in TIER_BUCKETS
           if counts[name]]
    chips = [T.CHIP_HTML.format(colour=colour, tier=name,
                                n=f"{counts[name]:,}")
             for name, colour in TIER_BUCKETS]
    return {"count_text": count_text, "mix": mix,
            "chips_html": T.CHIP_SEP.join(chips)}


def totals_line(tiers) -> str:
    """TOTALS_STEP4 over every active cell's tier."""
    c = tier_counts(tiers)
    return T.TOTALS_STEP4.format(g=f"{c['good']:,}", b=f"{c['bad']:,}",
                                 u=f"{c['unmarked']:,}")


# ---------------------------------------------------------------------------
# Small widgets of the Workbench layout
# ---------------------------------------------------------------------------

class _AutoHideLabel(QLabel):
    """A label that is on screen only while it has text (the card's totals
    line, which the controller writes: no empty band at the card's foot).
    ``text_set`` lets the Workbench keep the plot's height."""

    text_set = Signal()

    def setText(self, text):  # noqa: N802
        super().setText(text)
        self.setVisible(bool(text))
        self.text_set.emit()


class _KeyButton(QPushButton):
    """A QPushButton sized by its child labels (its own text is empty), so
    the word and the key letter are never cut once the theme is applied."""

    def sizeHint(self):  # noqa: N802
        hint = super().sizeHint()
        lay = self.layout()
        if lay is not None:
            inner = lay.sizeHint()
            hint.setWidth(max(hint.width(), inner.width()))
            hint.setHeight(max(hint.height(), inner.height(), 28))
        return hint

    def minimumSizeHint(self):  # noqa: N802
        return self.sizeHint()


def _key_button(text: str, key: str, parent, fg: str,
                px: int = 11) -> QPushButton:
    """A button whose key letter is drawn dimmed after its word (mockup
    "Mark good  G").  The word and the letter are child labels that let the
    mouse through, so the button clicks as any button does."""
    btn = _KeyButton("", parent)
    lay = QHBoxLayout(btn)
    lay.setContentsMargins(12, 0, 12, 0)
    lay.setSpacing(6)
    word = QLabel(text, btn)
    word.setStyleSheet(f"font-weight: bold; font-size: {px}px;"
                       f" background: transparent; color: {fg};")
    letter = QLabel(key, btn)
    letter.setStyleSheet("font-size: 11px; background: transparent;"
                         " color: rgba(255, 255, 255, 0.55);"
                         " font-family: Consolas, monospace;")
    for lab in (word, letter):
        lab.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        lay.addWidget(lab)
    btn._epicycle_word = word
    btn._epicycle_key = letter
    btn._epicycle_fg = fg
    btn._epicycle_px = px
    return btn


def _key_button_enable(btn, enabled: bool):
    """Enable a key button AND dim its child labels: they carry their own
    colours, so a disabled one otherwise still reads as live (B3b shots)."""
    btn.setEnabled(enabled)
    fg = getattr(btn, "_epicycle_fg", "#dddddd") if enabled else "#6f6f6f"
    key = ("rgba(255, 255, 255, 0.55)" if enabled
           else "rgba(255, 255, 255, 0.25)")
    px = getattr(btn, "_epicycle_px", 11)
    btn._epicycle_word.setStyleSheet(
        f"font-weight: bold; font-size: {px}px; background: transparent;"
        f" color: {fg};")
    btn._epicycle_key.setStyleSheet(
        f"font-size: 11px; background: transparent; color: {key};"
        " font-family: Consolas, monospace;")


class _WorkbenchHandle(QSplitterHandle):
    """The divider between the plot part and the tabs.

    9 px, a grip line that turns green on hover; a double click resets the
    two panes (``reset_requested``).
    """

    reset_requested = Signal()

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self.setAttribute(Qt.WA_Hover, True)
        self.setMouseTracking(True)
        self._hover = False

    def enterEvent(self, event):  # noqa: N802
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):  # noqa: N802
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event):  # noqa: N802
        self.reset_requested.emit()
        event.accept()

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(255, 255, 255, 8))
        p.fillRect(0, 0, w, 1, QColor("#555555"))
        grip = QColor(_ACCENT) if self._hover else QColor(255, 255, 255, 72)
        p.fillRect(w // 2 - 18, 4, 36, 2, grip)
        p.end()


class _WorkbenchSplitter(QSplitter):
    """A vertical QSplitter whose handle is a ``_WorkbenchHandle``."""

    reset_requested = Signal()

    def createHandle(self):  # noqa: N802
        handle = _WorkbenchHandle(self.orientation(), self)
        handle.reset_requested.connect(self.reset_requested)
        return handle


class _TierMixBar(QWidget):
    """The selection card's tier-mix bar: one coloured share per tier."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._shares: list = []
        self.setFixedHeight(10)
        self.setMinimumWidth(60)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_counts(self, counts: list):
        """``counts`` = ``[(colour, n), ...]``; an empty list clears it."""
        self._shares = [(c, int(n)) for c, n in counts if int(n) > 0]
        self.update()

    def paintEvent(self, event):  # noqa: N802
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(255, 255, 255, 15))
        total = sum(n for _, n in self._shares)
        x = 0.0
        for colour, n in self._shares:
            if total <= 0:
                break
            dw = w * n / total
            p.fillRect(int(round(x)), 0, int(round(x + dw)) - int(round(x)), h,
                       QColor(colour))
            x += dw
        p.end()


class _LoadingsHeader(QHeaderView):
    """The loadings table's column header.

    Each PC column draws a green variance bar (its share of the variation
    over PC1's share, at most 28 px), then ``PC{i}``, then ``{%}``; the
    bars together replace the scree plot.
    """

    BAR_MAX_PX = 28

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self._shares: list = []
        self.setSectionsClickable(False)
        self.setHighlightSections(False)
        self.setFixedHeight(self.BAR_MAX_PX + 34)

    def set_shares(self, shares):
        self._shares = [float(s) for s in shares]
        self.viewport().update()

    def bar_height(self, pc_index: int) -> int:
        """The bar of PC ``pc_index`` (0-based), in px."""
        if not self._shares or self._shares[0] <= 0:
            return 1
        return max(1, int(round(self._shares[pc_index] / self._shares[0]
                                * self.BAR_MAX_PX)))

    def paintSection(self, painter, rect, logical):  # noqa: N802
        painter.save()
        painter.fillRect(rect, QColor(_HEADER_BG))
        painter.setPen(QColor(255, 255, 255, 30))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        font = QFont(painter.font())
        font.setPixelSize(10)
        painter.setFont(font)
        if logical == 0:
            painter.setPen(QColor("#aaaaaa"))
            painter.drawText(rect.adjusted(4, 0, -2, -4),
                             int(Qt.AlignLeft | Qt.AlignBottom), "Feature")
        else:
            i = logical - 1
            if i < len(self._shares):
                bh = self.bar_height(i)
                bw = max(4, int(rect.width() * 0.7))
                bx = rect.x() + (rect.width() - bw) // 2
                by = rect.y() + 2 + self.BAR_MAX_PX - bh
                painter.fillRect(bx, by, bw, bh, QColor(_ACCENT))
                painter.setPen(QColor("#aaaaaa"))
                text_top = rect.y() + self.BAR_MAX_PX + 4
                painter.drawText(rect.x(), text_top, rect.width(), 14,
                                 int(Qt.AlignHCenter | Qt.AlignTop),
                                 f"PC{i + 1}")
                painter.setPen(QColor("#999999"))
                painter.drawText(rect.x(), text_top + 14, rect.width(), 14,
                                 int(Qt.AlignHCenter | Qt.AlignTop),
                                 f"{self._shares[i] * 100:.0f}%")
        painter.restore()


#: The loadings table shows at most this many rows; the rest scroll.
LOADINGS_VISIBLE_ROWS = 10


class _LoadingsTable(QTableWidget):
    """The loadings table: scrolls its own rows, and at its top or end a
    wheel turn passes to the page around it."""

    def wheelEvent(self, event):  # noqa: N802
        from napari_epicycle.segmentation._workbench_cells import (
            pass_wheel_at_ends,
        )
        if not pass_wheel_at_ends(self, event):
            super().wheelEvent(event)


def _heading(title: str, desc: str, parent) -> QLabel:
    """A form section heading: bold title, dim description on the line."""
    lab = QLabel(parent)
    lab.setTextFormat(Qt.RichText)
    lab.setWordWrap(True)
    lab.setText(
        f'<span style="color:#cccccc; font-size:12px; font-weight:bold;">'
        f'{title}</span>&nbsp;&nbsp;'
        f'<span style="color:#888888; font-size:10px;">{desc}</span>')
    return lab


class AnalysisControlsWidget(QWidget):
    """EDA Workbench — dockable widget for feature analysis.

    Layout: the "what you see" line; a vertical
    splitter with the pinned part (plot, legend, selection card, busy
    strip) above and the tabs Features · Map · Groups below.  At a wide dock
    (> 1020 px) the one feature panel moves into a 420 px left column and
    the Features tab is hidden; back below 980 px.
    """

    # Signals emitted to the controller
    compute_pca_requested = Signal(dict)
    compute_clusters_requested = Signal(dict)
    compute_umap_requested = Signal(dict)
    compute_tsne_requested = Signal(dict)
    labels_gated = Signal(list)         # label IDs from histogram range gate
    color_by_feature = Signal(str)      # feature name for label colormap sync
    mark_good_requested = Signal()
    mark_bad_requested = Signal()
    #: New: the controller connects these in B3b.
    unmark_requested = Signal()
    undo_mark_requested = Signal()
    #: New: Stop on the busy strip; the controller connects it
    #: in B3b.
    stop_map_requested = Signal()
    sync_viewer_toggled = Signal(bool)  # sync viewer colors checkbox
    #: The ticked set changed (any way: a box, a group, Defaults, a restore).
    feature_ticks_changed = Signal()
    #: The Cells tab picked label ids (Typical, Similar, one step of
    #: ◀ ▶: the bool); the controller selects them.
    cells_pick_requested = Signal(object, bool)
    #: ◎ Go to on the card.
    go_to_requested = Signal()
    #: A "select label N" link (the Map tab's odd-value line).
    select_label_requested = Signal(int)
    #: The Cells tab came to the front (a waiting comparison starts).
    cells_tab_shown = Signal()
    #: A pin or an unpin by the user: the pinned feature names, in order.
    pins_changed = Signal(list)

    # Column indices
    COL_CHECK = 0
    COL_NAME = 1
    COL_SPARK = 2
    COL_SKEW = 3
    COL_NORM = 4       # the "Bell" column since, kept by index
    COL_XFRM = 5

    #: The labels whose text is a SENTENCE of ``_workbench_text`` (or a
    #: number): ``test_workbench_sentences.py`` forbids a literal or an
    #: f-string reaching any of them from this module.
    STATUS_LABELS = (
        "status_label", "groups_result_label", "qc_selection_label",
        "tier_summary_label", "sel_msg_label", "busy_label", "see_label",
        "selection_label", "_detail_norm_label", "_pca_done_label",
        "_pca_stale_label", "_maps_old_label", "_map_error_label",
        "_seed_off_label", "_gate_status", "sel_chips_label",
        "_pca_excluded_label", "_map_why_label", "_groups_why_label",
        "find_count_label", "find_none_label", "selection_key_label",
        "_detail_raw_label", "_odd_map_label",
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        #: Per feature: (count, ids) of values far outside the rest; the
        #: Features tab fills it, the Map tab reads it.
        self.odd_values: dict = {}
        # the kind word when a segmentation names none (lowercase)
        self._kind_word = "objects"
        self._stack_word = ""
        self._units = ("", "")
        self._spacing_known = None
        self.setWindowTitle(T.WB_WINDOW_TITLE)
        self._feature_names: list = []
        self._selected_features: set = set()
        self._category_rows: dict = {}  # category -> list of table row indices
        self._category_header_rows: dict = {}  # category -> header row index
        self._profiles: Dict[str, dict] = {}  # feature -> profile dict
        self._bell: Dict[str, tuple] = {}  # feature -> (skew, excess kurtosis)
        self._raw_data: Dict[str, np.ndarray] = {}  # feature -> raw values
        self._transforms: Dict[str, str] = {}  # feature -> current method
        self._source_df = None  # for correlation computation
        self._all_labels = None
        self._wide = False
        self._pca_result = None
        self._embeddings_stale = False
        self._status_base_text = ""
        self._spark_hist: Dict[str, dict] = {}  # feature -> rescaled histogram
        self._collapsed: set = set()  # folded categories (W1-3)
        # the pinned features (the workspace's, in pin order): listed again
        # in the table's first group
        self._pin_names: list = []
        # star clicks waiting for the next event-loop turn, in order
        self._pending_pins: list = []
        self._pca_excluded_n = 0  # regress-out features left out of the PCA
        # Divider state: reset once, then keep the plot's height.
        self._divider_was_reset = False
        self._divider_user_moved = False
        self._last_chrome: Optional[int] = None
        self._pending_width = 0
        # B3b: what the mark buttons and keys may do.
        self._has_selection = False
        self._can_undo = False
        self._locked_job: Optional[str] = None
        self._step_inactive = False       # K7: shown outside Step 4
        self._map_running: Optional[str] = None
        self._build_ui()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build_ui(self):
        from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
            QCPlotWidget,
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        self._root_lay = root
        self._title_bar_gap = 0
        self.setStyleSheet(f"""
            QWidget {{ background: {_BG}; color: {_TEXT}; }}
            QLabel {{ color: {_TEXT}; font-size: 11px; background: transparent; }}
            QToolTip {{ background: #2b2b2b; color: #dddddd;
                        border: 1px solid rgba(255,255,255,0.15); }}
        """ + CHECK_DISABLED_STYLE)   # a greyed tick dims too
        self._styles = self._make_styles()

        # ── 1. the "what you see" line + Colours in viewer ──
        see_row = QWidget(self)
        see_row.setObjectName("wbSeeRow")
        see_row.setStyleSheet(
            "#wbSeeRow { border-bottom: 1px solid #555555; }")
        see_lay = QHBoxLayout(see_row)
        # the 22 px ``?`` is 6 px taller than the line: 3 px of the row's
        # top and bottom margins move into the label's own, so the row and
        # the text keep their height and place (one line or wrapped)
        see_lay.setContentsMargins(10, 4 - _SEE_ROW_GIVE, 10,
                                   6 - _SEE_ROW_GIVE)
        see_lay.setSpacing(10)
        self.see_label = QLabel(see_row)
        self.see_label.setContentsMargins(0, _SEE_ROW_GIVE, 0, _SEE_ROW_GIVE)
        self.see_label.setTextFormat(Qt.RichText)
        self.see_label.setWordWrap(True)
        self.see_label.setStyleSheet("color: #cccccc; font-size: 12px;")
        self.see_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        see_lay.addWidget(self.see_label, 1)
        # Save plot…: the shared secondary button (its grey when disabled),
        # at the row's 12 px and no taller than the row's ``?``, so the row
        # keeps its height; grey until a plot is drawn.
        from napari_epicycle.ui_shell.theme import SECONDARY_BTN_STYLE

        self.save_plot_btn = QPushButton(T.SAVE_PLOT_BTN, see_row)
        self.save_plot_btn.setToolTip(T.SAVE_PLOT_TIP)
        self.save_plot_btn.setFixedHeight(22)     # the ``?``'s height
        self.save_plot_btn.setCursor(Qt.PointingHandCursor)
        self.save_plot_btn.setStyleSheet(
            SECONDARY_BTN_STYLE
            + "QPushButton { font-size: 12px; padding: 0px 10px; }")
        self.save_plot_btn.setEnabled(False)
        self.save_plot_btn.clicked.connect(self._on_save_plot)
        see_lay.addWidget(self.save_plot_btn, 0, Qt.AlignVCenter)
        self.sync_viewer_colors_cb = QCheckBox(T.COLOURS_IN_VIEWER, see_row)
        self.sync_viewer_colors_cb.setChecked(True)
        self.sync_viewer_colors_cb.setStyleSheet(
            "QCheckBox { color: #dddddd; font-size: 12px; }")
        self.sync_viewer_colors_cb.toggled.connect(self._on_sync_viewer_toggled)
        see_lay.addWidget(self.sync_viewer_colors_cb)
        # the dock's ``?``: never greyed (K5), so the guide stays readable
        # while a job holds the marks and maps
        from napari_epicycle.ui_shell._guides import guide_path
        from napari_epicycle.ui_shell.theme import STEP4_ACCENT, help_button
        self.workbench_help_btn = help_button(
            see_row, str(guide_path(WORKBENCH_GUIDE)), T.WB_WINDOW_TITLE,
            accent=STEP4_ACCENT, card=WORKBENCH_GUIDE_CARD,
            crumb=WORKBENCH_GUIDE_CRUMB)
        see_lay.addWidget(self.workbench_help_btn, 0, Qt.AlignVCenter)
        root.addWidget(see_row)

        # ── the main area: [left column (wide only)] | splitter ──
        main = QWidget(self)
        main_lay = QHBoxLayout(main)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)
        self._main_lay = main_lay

        self._left_scroll = QScrollArea(main)
        self._left_scroll.setObjectName("wbLeftColumn")
        self._left_scroll.setWidgetResizable(True)
        self._left_scroll.setFrameShape(QFrame.NoFrame)
        self._left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._left_scroll.setFixedWidth(WORKBENCH_LEFT_COL_W)
        self._left_scroll.setStyleSheet(
            "#wbLeftColumn { border-right: 1px solid #555555; }")
        self._left_scroll.hide()
        main_lay.addWidget(self._left_scroll)

        self._splitter = _WorkbenchSplitter(Qt.Vertical, main)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setHandleWidth(WORKBENCH_HANDLE_PX)
        self._splitter.reset_requested.connect(self.reset_divider)
        main_lay.addWidget(self._splitter, 1)
        root.addWidget(main, 1)

        # ── 2. the pinned part (top pane) ──
        pinned = QWidget(self._splitter)
        pinned.setObjectName("wbPinned")
        pin_lay = QVBoxLayout(pinned)
        pin_lay.setContentsMargins(8, 6, 8, 6)
        pin_lay.setSpacing(6)
        self._pinned = pinned

        self.qc_plot_widget = QCPlotWidget(pinned, layout="workbench",
                                           texts=WORKBENCH_PLOT_TEXTS)
        pin_lay.addWidget(self.qc_plot_widget, 1)
        self.qc_plot_widget.stats_changed.connect(self.refresh_see_line)
        self.qc_plot_widget.stats_changed.connect(
            self._refresh_save_plot_btn)
        # (a held selection keeps the count, so a switch to an empty map
        # may not recount: the switch itself refreshes the button too)
        self.qc_plot_widget.plot_type_combo.currentIndexChanged.connect(
            self._refresh_save_plot_btn)
        from napari_epicycle.segmentation.feature_stats import (
            apply_transform,
        )
        self.qc_plot_widget.set_axis_rescale(self._plot_axis_rescale,
                                             apply_transform)
        self.qc_plot_widget._color_combo.currentTextChanged.connect(
            self._on_plot_colour_changed)
        self.qc_plot_widget.plot_type_combo.currentIndexChanged.connect(
            self._on_plot_type_changed)

        self._build_selection_card(pinned)
        pin_lay.addWidget(self._sel_card)
        self._build_busy_strip(pinned)
        pin_lay.addWidget(self.busy_strip)
        # When the plot is at its 560 px clamp, the spare room goes here,
        # not into the card's labels.
        pin_lay.addStretch(0)

        # ── 4. the tabs (bottom pane) ──
        self._tabs = QTabWidget(self._splitter)
        self._tabs.setStyleSheet(self._styles["tabs"])
        self._build_feature_panel()
        self._features_scroll = self._tab_scroll()
        self._features_scroll.setWidget(self._feature_panel)
        self._tabs.addTab(self._features_scroll, T.TAB_FEATURES)
        self._map_scroll = self._tab_scroll()
        self._map_scroll.setWidget(self._build_map_tab())
        self._tabs.addTab(self._map_scroll, T.TAB_MAP)
        self._groups_scroll = self._tab_scroll()
        self._groups_scroll.setWidget(self._build_groups_tab())
        self._tabs.addTab(self._groups_scroll, T.TAB_GROUPS)
        # The Cells tab, named by the segmentation's kind word.
        from napari_epicycle.segmentation._workbench_cells import (
            CellsTabPage, kind_title,
        )
        self._cells_scroll = self._tab_scroll()
        self.cells_page = CellsTabPage()
        self.cells_page.pick_requested.connect(self.cells_pick_requested)
        self._cells_scroll.setWidget(self.cells_page)
        self._tabs.addTab(self._cells_scroll, kind_title(self._kind_word))
        self._tabs.currentChanged.connect(self._on_tab_changed)

        self._splitter.addWidget(pinned)
        self._splitter.addWidget(self._tabs)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        for i in range(self._splitter.count()):
            handle = self._splitter.handle(i)
            if handle is not None:
                handle.setToolTip(H["Divider"])

        # The PC pickers ride the plot's axes row.
        self.qc_plot_widget.add_axes_widget(self._pc_axes_field)

        self._apply_help_lines()
        self._on_plot_type_changed()
        self.refresh_see_line()
        self._on_cluster_method_changed()
        self._splitter.splitterMoved.connect(self._on_splitter_moved)
        # One coalescing timer keeps the plot's height after the chrome
        # changed; another applies a width change one loop turn later.
        self._keep_timer = QTimer(self)
        self._keep_timer.setSingleShot(True)
        self._keep_timer.setInterval(0)
        self._keep_timer.timeout.connect(self.keep_plot_height)
        self._width_timer = QTimer(self)
        self._width_timer.setSingleShot(True)
        self._width_timer.setInterval(0)
        self._width_timer.timeout.connect(self._apply_pending_width)
        self._title_bar_timer = QTimer(self)
        self._title_bar_timer.setSingleShot(True)
        self._title_bar_timer.setInterval(0)
        self._title_bar_timer.timeout.connect(self._clear_dock_title_bar)
        # W2 (owner live test 2026-10-05): the top pane's minimum is the
        # pinned chrome AT ITS WIDTH plus the plot's floor, recomputed one
        # loop turn after a width change (and on every chrome change, in
        # keep_plot_height).  The non-collapsible splitter trusts a child's
        # minimum, and the FlowLayouts' own minimum is one row: with the
        # axes row wrapped to two, the divider's top stop squeezed the plot
        # and drew the legend over its x-axis.
        self._min_timer = QTimer(self)
        self._min_timer.setSingleShot(True)
        self._min_timer.setInterval(0)
        self._min_timer.timeout.connect(self._update_pinned_minimum)
        self._pin_names_w = -1
        self._pinned.installEventFilter(self)
        self._install_keys()
        self.qc_plot_widget._select_btn.toggled.connect(
            self._on_lasso_toggled)
        self._refresh_action_enables()

    # ── the plot's Rescaled axes and Save plot… ──

    def _plot_axis_rescale(self, feat: str, values) -> tuple:
        """The plot's Rescaled axes: ``(method, shift)`` of a feature's
        rescale on the Features tab ("auto" resolved on the column the
        plot hands in, the whole column); a column the tab does not list
        keeps its raw values."""
        from napari_epicycle.fusion_reconstruction._unit_axis import (
            rescale_shift,
        )
        from napari_epicycle.segmentation.feature_stats import (
            resolve_auto_method,
        )

        method = self._transforms.get(feat, "raw")
        if method == "auto":
            # the rows the Features tab decides on (its own column when it
            # has one), so the axis says what the tab's "auto" says
            own = None
            try:
                if feat in self._raw_data:
                    own = self._raw_data[feat]
            except Exception:  # noqa: BLE001
                own = None
            method = resolve_auto_method(values if own is None else own,
                                         feat)
        return method, rescale_shift(values, method)

    def _refresh_save_plot_btn(self, *_):
        self.save_plot_btn.setEnabled(self.qc_plot_widget.has_drawn_plot())

    def _footer_axes(self) -> str:
        """What the plot's axes show, for the footer: a Scatter's two
        features (and "rescaled axes" while Rescaled is on), a map's two
        axis titles, a violin's feature."""
        pw = self.qc_plot_widget
        x, y, rescaled = pw.plotted_axes()
        pt = pw.plot_type_combo.currentText()
        if pt == "Scatter":
            words = T.SAVE_AXES_XY.format(x=x, y=y)
            if rescaled:
                words += " · " + T.SAVE_AXES_RESCALED
            return words
        if pt == "Violin" or not y:
            return T.SAVE_AXES_ONE.format(x=x)
        return T.SAVE_AXES_MAP.format(x=x, y=y)

    def _footer_marks(self) -> str:
        """SAVE_MARKS over the plotted labels (ghosts left out)."""
        df = self.qc_plot_widget._df
        tiers: list = []
        if df is not None and len(df):
            keep = np.ones(len(df), bool)
            if "label_status" in df.columns:
                status = df["label_status"].astype(str).to_numpy()
                keep = ~np.isin(status, ("deleted", "superseded"))
            tiers = (df["qc_tier"].fillna("").to_numpy()[keep].tolist()
                     if "qc_tier" in df.columns else [""] * int(keep.sum()))
        c = tier_counts(tiers)
        return T.SAVE_MARKS.format(g=f"{c['good']:,}", b=f"{c['bad']:,}",
                                   u=f"{c['unmarked']:,}")

    def save_plot_footer(self, when=None) -> str:
        """The two lines under a saved plot: the stack, the plot, what its
        axes show, the counts and the version; then the date and time
        (local, ISO), the colouring and the marks.  ``when`` is a
        ``datetime`` (default: now).  The picture breaks a line too long
        for its width at a " · "."""
        from datetime import datetime

        try:
            from napari_epicycle import __version__ as version
        except Exception:  # noqa: BLE001
            version = ""
        pw = self.qc_plot_widget
        counts = pw.see_counts()
        kind = (self._kind_word or "cells").lower()
        if counts["labels"] == 1:
            kind = T.KIND_ONE.get(kind, kind[:-1] if kind.endswith("s")
                                  and len(kind) > 1 else kind)
        words = dict(stack=self._stack_word,
                     plot=pw.plot_type_combo.currentText(),
                     axes=self._footer_axes(),
                     colour=counts["colour_by"], n=f"{counts['labels']:,}",
                     kind=kind, m=f"{counts['selected']:,}",
                     version=version)
        sentence = T.SAVE_FOOTER if self._stack_word else T.SAVE_FOOTER_NO_STACK
        when = when or datetime.now()
        second = T.SAVE_FOOTER_DATE.format(
            date=when.strftime("%Y-%m-%d %H:%M"), colour=counts["colour_by"],
            marks=self._footer_marks())
        return sentence.format(**words) + "\n" + second

    def save_plot_name(self) -> str:
        """The file name Save plot… offers: ``{stack}_{plot}_{x}_{y}.png``
        (a violin has one feature), every character a file name may not
        hold replaced by "_"."""
        import re
        from pathlib import Path

        pw = self.qc_plot_widget
        x, y, _rescaled = pw.plotted_axes()
        stack = Path(self._stack_word).stem if self._stack_word else ""
        parts = [stack or "workbench", pw.plot_type_combo.currentText(), x]
        if pw.plot_type_combo.currentText() != "Violin":
            parts.append(y)
        safe = [re.sub(r"[^\w.-]+", "_", str(p)).strip("_.") for p in parts]
        return "_".join(p for p in safe if p) + ".png"

    def _on_save_plot(self, *_):
        """Save plot…: ask where, then write the picture."""
        from qtpy.QtWidgets import QFileDialog

        if not self.qc_plot_widget.has_drawn_plot():
            return
        name = self.save_plot_name()
        path, chosen = QFileDialog.getSaveFileName(
            self, T.SAVE_PLOT_TITLE, name, T.SAVE_PLOT_FILTER)
        if not path:
            return
        self.save_plot_to(self.save_plot_path(path, chosen))

    @staticmethod
    def save_plot_path(path: str, chosen_filter: str) -> str:
        """The file Save plot… writes: the chosen file type wins.  A name
        with no picture suffix gains the type's; a name with another
        picture suffix ("plot.png" under SVG, "plot.tif") takes the type's
        instead; any other dot is part of the name ("stack_1.5um").  Only
        PNG and SVG are written."""
        from pathlib import Path

        pictures = (".png", ".svg", ".jpg", ".jpeg", ".tif", ".tiff",
                    ".bmp", ".gif", ".pdf")
        want = ".svg" if "svg" in str(chosen_filter or "").lower() else ".png"
        p = Path(str(path))
        if p.suffix.lower() == want:
            return str(p)
        if p.suffix.lower() in pictures:
            return str(p.with_suffix(want))
        return str(p) + want

    def save_plot_to(self, path) -> bool:
        """Write the plot to ``path`` (PNG, or SVG for ``.svg``) at twice
        its size with :meth:`save_plot_footer` under it; a wait cursor
        meanwhile.  The card says "Saved {name}." or, in plain words, why
        it could not (a job's lock line keeps its place)."""
        from pathlib import Path

        from qtpy.QtWidgets import QApplication

        path = Path(path)
        folder = path.parent
        if not folder.is_dir():
            self._say_save_failed(
                T.SAVE_REASON_NO_FOLDER.format(folder=folder.name or folder),
                path, "no folder")
            return False
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.qc_plot_widget.export_picture(str(path),
                                               self.save_plot_footer())
        except PermissionError as exc:
            self._say_save_failed(
                T.SAVE_REASON_DENIED.format(folder=folder.name or folder),
                path, exc)
            return False
        except Exception as exc:  # noqa: BLE001 -- said, never a crash
            self._say_save_failed(
                T.SAVE_REASON_OTHER.format(folder=folder.name or folder),
                path, exc)
            return False
        finally:
            QApplication.restoreOverrideCursor()
        print(f"[WB-SAVE] the plot is saved: {path}")
        self.show_card_message(T.SAVE_PLOT_DONE.format(name=path.name), "ok")
        return True

    def _say_save_failed(self, reason: str, path, detail) -> None:
        print(f"[WB-SAVE] {path}: {detail}")
        self.show_card_message(T.SAVE_PLOT_FAILED.format(reason=reason),
                               "warn")

    def _make_styles(self) -> dict:
        combo = f"""
            QComboBox {{
                background: rgba(255, 255, 255, 0.04); color: #dddddd;
                border: 1px solid rgba(255, 255, 255, 0.10);
                border-radius: 3px; padding: 2px 6px; font-size: 11px;
                min-height: 20px;
            }}
            QComboBox:disabled {{ color: #666666; }}
            QComboBox QAbstractItemView {{
                background: #2b2d35; color: #dddddd;
                selection-background-color: rgba(106, 191, 105, 0.25);
            }}
        """
        spin = """
            QSpinBox, QDoubleSpinBox {
                background: rgba(255, 255, 255, 0.04); color: #dddddd;
                border: 1px solid rgba(255, 255, 255, 0.10);
                border-radius: 3px; padding: 2px 4px; font-size: 11px;
                min-height: 20px;
            }
            QSpinBox:disabled, QDoubleSpinBox:disabled {
                color: #666666; background: rgba(255, 255, 255, 0.02);
            }
        """
        small_btn = _SMALL_BTN_STYLE
        primary = """
            QPushButton {
                background: rgba(106, 191, 105, 0.25);
                border: 1px solid rgba(106, 191, 105, 0.40);
                border-radius: 4px; color: #eeeeee; font-weight: bold;
                padding: 6px 12px; font-size: 11px;
            }
            QPushButton:hover { background: rgba(106, 191, 105, 0.35); }
            QPushButton:disabled {
                background: rgba(106, 191, 105, 0.08);
                border: 1px solid rgba(106, 191, 105, 0.15); color: #777777;
            }
        """
        tabs = f"""
            QTabWidget::pane {{
                border: none; border-top: 1px solid rgba(255, 255, 255, 0.08);
                background: {_BG_CONTENT};
            }}
            QTabBar::tab {{
                background: rgba(255, 255, 255, 0.03); color: #aaaaaa;
                border: 1px solid rgba(255, 255, 255, 0.08); border-bottom: none;
                border-top-left-radius: 4px; border-top-right-radius: 4px;
                padding: 5px 14px; font-size: 12px; margin-right: 2px;
            }}
            QTabBar::tab:selected {{
                background: rgba(255, 255, 255, 0.06); color: #eeeeee;
                border-color: rgba(255, 255, 255, 0.14);
                border-bottom: 2px solid {_ACCENT};
            }}
        """
        return {"combo": combo, "spin": spin, "small_btn": small_btn,
                "primary": primary, "tabs": tabs}

    def _tab_scroll(self) -> QScrollArea:
        sc = QScrollArea(self._tabs)
        sc.setWidgetResizable(True)
        sc.setFrameShape(QFrame.NoFrame)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        return sc

    def _combo(self, parent, items=(), data=None) -> QComboBox:
        c = QComboBox(parent)
        for i, text in enumerate(items):
            c.addItem(text, data[i] if data else None)
        c.setStyleSheet(self._styles["combo"])
        c.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        c.setMinimumContentsLength(8)
        return c

    def _spin(self, cls, parent, lo, hi, value, *, step=None, decimals=None):
        s = cls(parent)
        s.setRange(lo, hi)
        if decimals is not None:
            s.setDecimals(decimals)
        if step is not None:
            s.setSingleStep(step)
        s.setValue(value)
        s.setStyleSheet(self._styles["spin"])
        s.setMinimumWidth(self._readable_spin_width(s))
        return s

    @staticmethod
    def _readable_spin_width(box) -> int:
        """A spin box's readable floor: an explicit minimum width that fits its
        widest value, so a shrinking form never squeezes the number out of sight."""
        fm = box.fontMetrics()
        texts = [str(box.maximum()), str(box.minimum())]
        widest = max(fm.horizontalAdvance(t) for t in texts)
        return widest + 44

    def _form(self, parent) -> QGridLayout:
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(0, 44)
        grid.setColumnStretch(1, 56)
        return grid

    def _form_label(self, text, parent, *, extra: str = "") -> QLabel:
        lab = QLabel(parent)
        lab.setTextFormat(Qt.RichText)
        lab.setWordWrap(True)
        if extra:
            lab.setText(
                f'<span style="color:#dddddd; font-size:12px;">{text}</span>'
                f'&nbsp;<span style="color:#777777; font-size:10px; '
                f'font-family:Consolas, monospace;">{extra}</span>')
        else:
            lab.setText(f'<span style="color:#dddddd; font-size:12px;">'
                        f'{text}</span>')
        lab.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        return lab

    # ── the selection card (its behaviour is B3b's) ──

    def _build_selection_card(self, parent):
        card = QFrame(parent)
        card.setObjectName("wbSelCard")
        self._sel_card = card
        self._set_card_style(False)
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(5)

        l1 = QHBoxLayout()
        l1.setSpacing(10)
        self.qc_selection_label = QLabel(T.SEL_NONE, card)
        self.qc_selection_label.setWordWrap(True)
        self.qc_selection_label.setStyleSheet(
            "color: #aaaaaa; font-size: 11px;")
        self.qc_selection_label.setSizePolicy(
            QSizePolicy.Ignored, QSizePolicy.Preferred)
        l1.addWidget(self.qc_selection_label, 1)
        self.sel_mix_bar = _TierMixBar(card)
        self.sel_mix_bar.hide()
        l1.addWidget(self.sel_mix_bar, 1)
        self.clear_selection_btn = self.qc_plot_widget.take_clear_button()
        # ◎ Go to: the viewer to the selection's middle, between the mix bar
        # and Clear, in Clear's look (the count elides first: it is the
        # line's Ignored-width part)
        self.go_to_btn = _key_button(T.GOTO_BTN, "", card, "#bbbbbb")
        self.go_to_btn._epicycle_key.hide()
        self.go_to_btn.layout().setContentsMargins(8, 0, 8, 0)
        self.go_to_btn.setStyleSheet(self.clear_selection_btn.styleSheet())
        self.go_to_btn.setToolTip(T.GOTO_TIP.format(kind=self._kind_word))
        self.go_to_btn.clicked.connect(self.go_to_requested)
        l1.addWidget(self.go_to_btn)
        l1.addWidget(self.clear_selection_btn)
        lay.addLayout(l1)

        self.sel_chips_label = QLabel("", card)
        self.sel_chips_label.setTextFormat(Qt.RichText)
        self.sel_chips_label.setWordWrap(True)
        self.sel_chips_label.setStyleSheet("color: #bbbbbb; font-size: 11px;")
        self.sel_chips_label.hide()
        lay.addWidget(self.sel_chips_label)

        acts = QHBoxLayout()
        acts.setSpacing(6)
        self.mark_good_btn = _key_button("Mark good", "G", card, "#e6f7ec")
        self.mark_good_btn.setStyleSheet(self._tier_btn_style(80, 200, 120,
                                                              "#e6f7ec"))
        self.mark_good_btn.clicked.connect(self.mark_good_requested)
        self.mark_bad_btn = _key_button("Mark bad", "B", card, "#fbe3d4")
        self.mark_bad_btn.setStyleSheet(self._tier_btn_style(255, 120, 40,
                                                             "#fbe3d4"))
        self.mark_bad_btn.clicked.connect(self.mark_bad_requested)
        self.unmark_btn = QPushButton("Unmark", card)
        self.unmark_btn.setStyleSheet(self._styles["small_btn"])
        self.unmark_btn.clicked.connect(self.unmark_requested)
        self.undo_mark_btn = QPushButton("↶ Undo", card)
        self.undo_mark_btn.setStyleSheet(self._styles["small_btn"])
        self.undo_mark_btn.clicked.connect(self.undo_mark_requested)
        for b in (self.mark_good_btn, self.mark_bad_btn, self.unmark_btn,
                  self.undo_mark_btn):
            acts.addWidget(b)
        acts.addStretch(1)
        lay.addLayout(acts)

        self.sel_msg_label = QLabel("", card)
        self.sel_msg_label.setWordWrap(True)
        self.sel_msg_label.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        # the card's width is the dock's: the line never widens it (the
        # stand-out line is fitted to one line, the rest wrap)
        self.sel_msg_label.setSizePolicy(QSizePolicy.Ignored,
                                         QSizePolicy.Preferred)
        self.sel_msg_label.linkActivated.connect(self._on_card_link)
        self.sel_msg_label.hide()
        lay.addWidget(self.sel_msg_label)
        # the stand-out line's builder (refitted when the card's width
        # changes) and the rich text it last wrote
        self._stands_out_refit = None
        self._stands_out_rich = ""
        card.installEventFilter(self)

        self.tier_summary_label = _AutoHideLabel("", card)
        self.tier_summary_label.setWordWrap(True)
        self.tier_summary_label.setStyleSheet("color: #999999; font-size: 11px;")
        self.tier_summary_label.hide()
        self.tier_summary_label.text_set.connect(self._schedule_keep_plot)
        lay.addWidget(self.tier_summary_label)

    @staticmethod
    def _tier_btn_style(r, g, b, fg) -> str:
        return f"""
            QPushButton {{
                background: rgba({r}, {g}, {b}, 0.20);
                border: 1px solid rgba({r}, {g}, {b}, 0.45);
                border-radius: 4px; color: {fg}; font-weight: bold;
                padding: 5px 12px; font-size: 11px;
            }}
            QPushButton:hover {{ background: rgba({r}, {g}, {b}, 0.30); }}
            QPushButton:disabled {{ color: #777777;
                background: rgba({r}, {g}, {b}, 0.06); }}
        """

    def _set_card_style(self, has_selection: bool):
        edge = _ACCENT if has_selection else "rgba(255, 255, 255, 0.15)"
        self._sel_card.setStyleSheet(f"""
            #wbSelCard {{
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.10);
                border-left: 3px solid {edge}; border-radius: 4px;
            }}
        """)

    def show_selection(self, *, count_text: str, mix: list, chips_html: str):
        """View-only (B3b decides what to show): line 1, the tier-mix bar
        and the chips of the selection card.  ``mix`` = ``[(colour, n)]``;
        an empty ``mix`` means nothing is selected."""
        has = bool(mix)
        self.qc_selection_label.setText(count_text)
        self.qc_selection_label.setStyleSheet(
            "color: #eeeeee; font-size: 13px; font-weight: bold;" if has
            else "color: #aaaaaa; font-size: 11px;")
        self.sel_mix_bar.set_counts(mix)
        self.sel_mix_bar.setVisible(has)
        self.sel_chips_label.setText(chips_html)
        self.sel_chips_label.setVisible(has and bool(chips_html))
        self._set_card_style(has)
        self._schedule_keep_plot()

    def show_card_message(self, text: str, kind: str = ""):
        """The selection card's message line (``kind``: "", "ok", "warn").
        While a Step 4 job locks the card (R1-2) the line keeps WB_LOCKED:
        a lasso, a pick or a gate never replaces the reason the Mark
        buttons are grey."""
        locked = getattr(self, "_locked_job", None)
        if getattr(self, "_step_inactive", False):
            text, kind = T.WB_STEP_INACTIVE, "warn"
        elif locked:
            text, kind = T.WB_LOCKED.format(job=locked), "warn"
        colour = {"ok": _ACCENT, "warn": _AMBER}.get(kind, "#aaaaaa")
        self._stands_out_refit = None
        self._stands_out_rich = ""
        self.sel_msg_label.setToolTip("")
        self.sel_msg_label.setWordWrap(True)
        self.sel_msg_label.setStyleSheet(f"color: {colour}; font-size: 11px;")
        self.sel_msg_label.setText(text)
        self.sel_msg_label.setVisible(bool(text))
        self._schedule_keep_plot()

    def show_card_stands_out(self, sentence: str, refit=None) -> bool:
        """The card's lasso line names what sets the cells apart, its
        closing "More…" a link to the Cells tab, on ONE line: it never
        wraps.  ``refit(fits=...)`` builds the sentence for a width (it
        names only the features that fit, the last one cut with "…"); it
        is asked again when the card's width changes.  Never over the
        lock's or the inactive step's line (False then, nothing changes)."""
        if self._locked_job or self._step_inactive:
            return False
        full = sentence
        if refit is not None:
            sentence = refit(fits=self.stands_out_fits)
            # every name it picked, whole: the line's tooltip
            full = refit(fits=lambda _s: True)
        if not sentence:
            return False
        self._stands_out_refit = refit
        self._write_stands_out(sentence)
        self._set_stands_out_tip(full)
        self._schedule_keep_plot()
        return True

    def _write_stands_out(self, sentence: str) -> None:
        import html as _html
        more = T.STANDS_MORE
        body = sentence[:-len(more)] if sentence.endswith(more) else sentence
        rich = (_html.escape(body) + f'<a href="cells://more" style="color:'
                f'{_ACCENT}; text-decoration:underline;">'
                f'{_html.escape(more)}</a>')
        self.sel_msg_label.setWordWrap(False)
        self.sel_msg_label.setStyleSheet(
            f"color: {_ACCENT}; font-size: 11px;")
        self.sel_msg_label.setText(rich)
        self.sel_msg_label.setVisible(True)
        self._stands_out_rich = rich

    def _set_stands_out_tip(self, full: str) -> None:
        """The stand-out line's tooltip: its whole sentence, every feature
        it picked named in full (the line itself may cut the last)."""
        more = T.STANDS_MORE
        body = full[:-len(more)].rstrip() if full.endswith(more) else full
        self.sel_msg_label.setToolTip(
            wrapped_tip([], body).replace("<br><br>", "", 1) if body else "")

    def _card_text_width(self, card_width: Optional[int] = None) -> int:
        """The width the card's lines have at ``card_width`` (default: the
        card's own): the card less its frame and its layout's margins."""
        card = self._sel_card
        w = card.width() if card_width is None else int(card_width)
        frame = card.width() - card.contentsRect().width()
        m = card.layout().contentsMargins()
        return max(1, w - frame - m.left() - m.right())

    def stands_out_fits(self, sentence: str, card_width=None) -> bool:
        """True when ``sentence`` fits the card's message line in one line
        (in the line's own font)."""
        lab = self.sel_msg_label
        lab.ensurePolished()
        font = QFont(lab.font())
        font.setPixelSize(11)
        fm = QFontMetrics(font)
        # 2 px for the link's underline and rounding
        return (fm.horizontalAdvance(str(sentence)) + 2
                <= self._card_text_width(card_width))

    def _refit_stands_out(self, card_width: int) -> None:
        """The card's width changed: the stand-out line is fitted again,
        while it is still the line the card shows."""
        refit = self._stands_out_refit
        if refit is None:
            return
        if self.sel_msg_label.text() != self._stands_out_rich:
            self._stands_out_refit = None
            return
        from functools import partial

        sentence = refit(fits=partial(self.stands_out_fits,
                                      card_width=card_width))
        if sentence:
            self._write_stands_out(sentence)

    def _on_card_link(self, link: str):
        if link == "cells://more":
            self.show_cells_tab()

    # ── what the mark buttons, the keys and the maps may do (B3b) ──

    def set_mark_state(self, *, has_selection: bool, can_undo: bool):
        """The controller's word on the card's buttons: Mark
        good / Mark bad / Unmark need a selection, Undo a history."""
        self._has_selection = bool(has_selection)
        self._can_undo = bool(can_undo)
        self._refresh_action_enables()

    def set_workbench_lock(self, job: Optional[str]):
        """While a Step 4 job runs (``job`` = its word) marking
        and maps wait: the buttons are grey and WB_LOCKED is on the card's
        message line.  ``None`` lifts it.  B2's lock drives this."""
        was = self._locked_job
        self._locked_job = job or None
        if self._locked_job:
            self.show_card_message(T.WB_LOCKED.format(job=self._locked_job),
                                   "warn")
        elif was:
            self.show_card_message("")
        self._refresh_action_enables()

    def set_step_inactive(self, inactive: bool):
        """K7: outside Step 4 the Workbench's Mark / Unmark / Undo /
        Clear are grey and WB_STEP_INACTIVE is on the card's line."""
        was = self._step_inactive
        self._step_inactive = bool(inactive)
        if self._step_inactive:
            self.show_card_message(T.WB_STEP_INACTIVE, "warn")
        elif was:
            try:
                sel = self.qc_plot_widget.selected_label_ids()
            except Exception:      # noqa: BLE001
                sel = None
            self.clear_selection_btn.setEnabled(bool(sel))
            if self._locked_job:
                self.show_card_message(
                    T.WB_LOCKED.format(job=self._locked_job), "warn")
            else:
                self.show_card_message("")
        self._refresh_action_enables()

    def set_map_running(self, map_word: Optional[str]):
        """A map is computing (``map_word``) or none is: only Compute and
        Cluster go grey, each with BUSY_ONE beside it.  Marks
        stay live (I-17)."""
        self._map_running = map_word or None
        why = (T.BUSY_ONE.format(map=self._map_running)
               if self._map_running else "")
        for label in (self._map_why_label, self._groups_why_label):
            label.setText(why)
            label.setVisible(bool(why))
        self._refresh_action_enables()

    # ── the Map and Groups result lines ──

    def show_map_result(self, text: str):
        """The Map tab's result line (MAP_DONE, STOPPED)."""
        self.status_label.setText(text)

    def show_map_error(self, text: str):
        """The Map tab's amber line (PCA_TOO_FEW, MAP_FAILED)."""
        self._map_error_label.setText(text)
        self._map_error_label.setVisible(bool(text))

    def show_groups_result(self, text: str, kind: str = "ok"):
        """The Groups tab's result line: CLUSTER_DONE / CLUSTER_DONE_HDB
        in green, CLUSTER_NEEDS_UMAP / STOPPED / a failure in amber."""
        colour = _AMBER if kind == "warn" else _ACCENT
        self.groups_result_label.setStyleSheet(
            f"color: {colour}; font-size: 11px;")
        self.groups_result_label.setText(text)
        self.groups_result_label.setVisible(bool(text))

    def set_maps_old(self, old: bool):
        """MAPS_OLD (amber): the UMAP / t-SNE predate the current PCA."""
        self._maps_old_label.setVisible(bool(old))

    def set_cluster_seed(self, value):
        """The saved seed back into the Seed box (EDA ``ui_state``)."""
        try:
            self._cluster_seed_spin.setValue(int(value))
        except (TypeError, ValueError):
            pass

    def refresh_groups_legend(self):
        """The clickable Groups legend: one swatch per group, the plot's
        own colours, each click selecting that group."""
        pw = self.qc_plot_widget
        df = getattr(pw, "_df", None)
        if df is None or "cluster_id" not in df.columns:
            self._groups_legend_label.setText("")
            self.groups_legend.hide()
            return
        _col, cmap = pw._get_categorical_info("Cluster")
        counts = df["cluster_id"].value_counts(dropna=True)
        items = []
        for cid, (r, g, b) in (cmap or {}).items():
            word = (T.NOISE_WORD if cid == -1
                    else T.GROUP_WORD.format(n=int(cid) + 1))
            n = int(counts.get(cid, 0))
            items.append(T.GROUP_SWATCH_HTML.format(
                cid=cid, r=int(r), g=int(g), b=int(b), word=word,
                n=f"{n:,}"))
        self._groups_legend_label.setText(T.CHIP_SEP.join(items))
        self.groups_legend.setVisible(bool(items))

    def _on_group_link(self, link: str):
        if not link.startswith("group://"):
            return
        self.qc_plot_widget._toggle_category_selection(
            "cluster_id", link[len("group://"):])

    def clear_map_results(self):
        """Spec: a load, a Reset, a Remove or a Measure drops the
        map results -- the loadings table, the result lines, MAPS_OLD /
        PCA_STALE, the Groups legend.  The seed box keeps its value."""
        self._pca_result = None
        self._embeddings_stale = False
        self._refresh_odd_map_line()
        self.loadings_table.clear()
        self.loadings_table.setRowCount(0)
        self.loadings_table.setColumnCount(0)
        self._loadings_more_label.setText("")
        self._loadings_more_label.hide()
        self._pca_results_panel.setVisible(False)
        self._pca_done_label.setText("")
        self._pca_excluded_label.setText("")
        self._pca_excluded_label.hide()
        for label in (self._pca_stale_label, self._maps_old_label):
            label.hide()
        self.show_map_error("")
        self.show_map_result("")
        self.show_groups_result("")
        self._groups_legend_label.setText("")
        self.groups_legend.hide()
        for combo in (self._umap_input_combo, self._tsne_input_combo,
                      self._cluster_input_combo):
            combo.blockSignals(True)
            combo.setItemText(0, "PCA components")
            combo.setItemData(0, "PCA")
            combo.blockSignals(False)

    def _refresh_action_enables(self):
        locked = bool(self._locked_job) or self._step_inactive
        can_mark = self._has_selection and not locked
        if self._step_inactive:
            # K7: grey outside Step 4 (the plot's own selection rule
            # enables it otherwise; see set_step_inactive)
            self.clear_selection_btn.setEnabled(False)
        _key_button_enable(self.mark_good_btn, can_mark)
        _key_button_enable(self.mark_bad_btn, can_mark)
        # Go to moves the viewer only: a running job does not grey it.
        # With nothing selected it is not on the line at all (the card's
        # one-line "No cells selected" keeps its room).
        _key_button_enable(self.go_to_btn, self._has_selection
                           and not self._step_inactive
                           and self._has_centroids())
        self.go_to_btn.setVisible(self._has_selection)
        self.unmark_btn.setEnabled(can_mark)
        self.undo_mark_btn.setEnabled(self._can_undo and not locked)
        can_map = not locked and not self._map_running
        for btn in (self.compute_pca_btn, self.compute_umap_btn,
                    self.compute_tsne_btn, self.compute_clusters_btn):
            btn.setEnabled(can_map)

    def _has_centroids(self) -> bool:
        """The plot's table has the (z, y, x) centroid columns Go to reads."""
        from napari_epicycle.segmentation._workbench_rank import (
            centroid_columns,
        )
        df = getattr(self.qc_plot_widget, "_df", None)
        cols = getattr(df, "columns", None)
        return cols is not None and centroid_columns(cols) is not None

    def _install_keys(self):
        """G / B / Ctrl+Z / Esc on this dock only.  A
        QShortcut fires whatever the buttons show, so every slot checks
        its button's enable state and does nothing while it is grey."""
        self._shortcuts = []
        for seq, slot in (("G", self._on_key_good), ("B", self._on_key_bad),
                          ("Ctrl+Z", self._on_key_undo),
                          ("Esc", self._on_key_escape)):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

    @staticmethod
    def _press_if_enabled(btn) -> bool:
        if btn is None or not btn.isEnabled():
            return False
        btn.click()
        return True

    def _key_refused(self, reason: str):
        """A key whose button is grey (audit X1-4): under the lock it does
        nothing (WB_LOCKED is on screen); otherwise the reason goes to the
        message line and nothing else happens."""
        if self._locked_job or self._step_inactive:
            return
        self.show_card_message(reason, "warn")

    def _on_key_good(self):
        if not self._press_if_enabled(self.mark_good_btn):
            self._key_refused(T.MARK_NEEDS_SEL)

    def _on_key_bad(self):
        if not self._press_if_enabled(self.mark_bad_btn):
            self._key_refused(T.MARK_NEEDS_SEL)

    def _on_key_undo(self):
        if not self._press_if_enabled(self.undo_mark_btn):
            self._key_refused(T.UNDO_EMPTY)

    def _on_key_escape(self):
        btn = self.clear_selection_btn
        if self._step_inactive:
            return
        if btn is not None and btn.isEnabled() and btn.isVisibleTo(self):
            btn.click()

    def _on_lasso_toggled(self, checked: bool):
        """LASSO_VIOLIN on the card when the lasso is turned on over a
        violin."""
        if (checked and self.qc_plot_widget.plot_type_combo.currentText()
                == "Violin"):
            self.show_card_message(T.LASSO_VIOLIN, "warn")

    # ── the busy strip (its behaviour is B3b's) ──

    def _build_busy_strip(self, parent):
        strip = QFrame(parent)
        strip.setObjectName("wbBusy")
        strip.setStyleSheet("""
            #wbBusy {
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.10); border-radius: 4px;
            }
        """)
        strip.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        lay = QVBoxLayout(strip)
        lay.setContentsMargins(8, 5, 8, 5)
        lay.setSpacing(4)
        r = QHBoxLayout()
        r.setSpacing(8)
        self.busy_label = QLabel("", strip)
        self.busy_label.setWordWrap(True)
        self.busy_label.setStyleSheet("color: #dddddd; font-size: 11px;")
        self.busy_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        r.addWidget(self.busy_label, 1)
        self.busy_stop_btn = QPushButton("■ Stop", strip)
        self.busy_stop_btn.setStyleSheet(self._styles["small_btn"])
        self.busy_stop_btn.clicked.connect(self.stop_map_requested)
        r.addWidget(self.busy_stop_btn)
        lay.addLayout(r)
        self.busy_bar = QProgressBar(strip)
        self.busy_bar.setFixedHeight(14)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setStyleSheet(f"""
            QProgressBar {{ background: rgba(255, 255, 255, 0.06);
                            border: none; border-radius: 3px; }}
            QProgressBar::chunk {{ background: {_ACCENT}; border-radius: 3px; }}
        """)
        lay.addWidget(self.busy_bar)
        self.busy_strip = strip
        strip.hide()

    def set_busy_strip(self, text: Optional[str], *, maximum: int = 0,
                       value: int = 0):
        """View-only: show the busy strip with ``text`` (``None`` hides it).
        ``maximum=0`` is a marquee bar."""
        timer = getattr(self, "_flash_timer", None)
        if timer is not None:
            timer.stop()
        if text is None:
            self.busy_strip.hide()
            self.busy_label.setText("")
        else:
            self.busy_label.setText(text)
            self.busy_bar.setRange(0, maximum)
            if maximum:
                self.busy_bar.setValue(value)
            self.busy_bar.show()
            self.busy_stop_btn.show()
            self.busy_strip.show()
        self._schedule_keep_plot()

    #: How long STOPPED stays on the strip (audit X1-3).
    FLASH_MS = 3000

    def flash_busy_strip(self, text: str, ms: Optional[int] = None):
        """Keep the strip up with ``text`` (STOPPED) for a moment, no bar,
        no Stop, then hide it.  A timer, never a pump; a new
        ``set_busy_strip`` cancels the hide."""
        self.set_busy_strip(text)
        self.busy_bar.hide()
        self.busy_stop_btn.hide()
        timer = getattr(self, "_flash_timer", None)
        if timer is None:
            # Parented, single-shot, stopped by any set_busy_strip (LOW-1).
            timer = self._flash_timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._end_flash)
        timer.start(int(self.FLASH_MS if ms is None else ms))

    def _end_flash(self):
        self.set_busy_strip(None)

    # ── the feature panel (one instance: Features tab, or the left column) ──

    def _build_feature_panel(self):
        panel = QWidget()
        panel.setObjectName("wbFeaturePanel")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        self._feature_panel = panel

        title = QLabel(T.FEATURES_TITLE, panel)
        title.setStyleSheet(
            "color: #cccccc; font-size: 12px; font-weight: bold;")
        lay.addWidget(title)
        desc = QLabel(T.FEATURES_DESC, panel)
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 10px;")
        lay.addWidget(desc)

        # The find box: hides the rows whose name and description lack
        # the text; ticks, rescales, order and folds stay as they are.
        self._find_text = ""
        self._find_raw = ""
        self._find_hidden: set = set()
        find_row = QHBoxLayout()
        find_row.setSpacing(6)
        self.find_edit = _FindEdit(panel)
        self.find_edit.setPlaceholderText(T.FIND_PLACEHOLDER)
        self.find_edit.setClearButtonEnabled(True)
        self.find_edit.setToolTip(T.FIND_TIP)
        from napari_epicycle.ui_shell.theme import INPUT_STYLE
        # the dock's inputs (focus and disabled looks included), at the
        # height of the dock's own boxes
        self.find_edit.setStyleSheet(
            INPUT_STYLE + "\nQLineEdit { padding: 2px 6px; min-height: 18px; }")
        self.find_edit.textChanged.connect(self._on_find_text_changed)
        find_row.addWidget(self.find_edit, 1)
        self.find_count_label = QLabel("", panel)
        self.find_count_label.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 10px;")
        self.find_count_label.hide()
        find_row.addWidget(self.find_count_label)
        # Fold all · Open all
        self.fold_links_label = QLabel(T.FOLD_LINKS_HTML.format(
            fold=T.FOLD_ALL_WORD, open=T.OPEN_ALL_WORD, link=_ACCENT_LIGHT,
            dim=_TEXT_DIM), panel)
        self.fold_links_label.setTextFormat(Qt.RichText)
        self.fold_links_label.setTextInteractionFlags(
            Qt.LinksAccessibleByMouse)
        self.fold_links_label.setStyleSheet("font-size: 10px;")
        self.fold_links_label.setToolTip(T.FOLD_LINKS_TIP)
        self.fold_links_label.linkActivated.connect(self._on_fold_link)
        find_row.addWidget(self.fold_links_label)
        lay.addLayout(find_row)

        self.find_none_label = QLabel("", panel)
        self.find_none_label.setWordWrap(True)
        self.find_none_label.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 11px; padding: 8px 2px;")
        self.find_none_label.hide()

        # The selection in the shapes: the key line, the dock's one mirror
        # of the selected labels (written only by set_selected_labels).
        self._sel_ids: frozenset = frozenset()
        self._sel_mask = None
        self._sel_stats: dict = {}
        self._sel_k = 0
        self._rescaled: dict = {}
        self._sel_overlay = None
        self._detail_edges = None
        self.selection_key_label = QLabel("", panel)
        self.selection_key_label.setWordWrap(True)
        self.selection_key_label.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 10px;")
        self.selection_key_label.hide()
        lay.addWidget(self.selection_key_label)
        # nothing found: said just above the (empty) table, under the key
        lay.addWidget(self.find_none_label)

        self.feature_table = _FeatureTable(panel)
        self.feature_table.set_key_handler(self._on_table_key)
        self._name_delegate = _NameDelegate(self.feature_table)
        self.feature_table.setItemDelegateForColumn(self.COL_NAME,
                                                    self._name_delegate)
        self.feature_table.star_clicked.connect(self._on_pin_clicked)
        self.feature_table.setToolTip(T.KEYS_TIP)
        self.feature_table.setColumnCount(6)
        self.feature_table.setHorizontalHeaderLabels(list(T.FEATURE_COLUMNS))
        self.feature_table.horizontalHeaderItem(self.COL_NAME).setTextAlignment(
            Qt.AlignLeft | Qt.AlignVCenter)
        hdr = self.feature_table.horizontalHeader()
        hdr.setMinimumSectionSize(18)
        hdr.setSectionResizeMode(self.COL_CHECK, QHeaderView.Fixed)
        hdr.resizeSection(self.COL_CHECK, 26)
        hdr.setSectionResizeMode(self.COL_NAME, QHeaderView.Stretch)
        hdr.setSectionResizeMode(self.COL_SPARK, QHeaderView.Fixed)
        hdr.resizeSection(self.COL_SPARK, _SPARK_W + 8)
        hdr.setSectionResizeMode(self.COL_SKEW, QHeaderView.Fixed)
        hdr.resizeSection(self.COL_SKEW, 54)
        hdr.setSectionResizeMode(self.COL_NORM, QHeaderView.Fixed)
        hdr.resizeSection(self.COL_NORM, 34)
        hdr.setSectionResizeMode(self.COL_XFRM, QHeaderView.Fixed)
        hdr.resizeSection(self.COL_XFRM, 84)
        self.feature_table.verticalHeader().setVisible(False)
        self.feature_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.feature_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.feature_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.feature_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.feature_table.setAlternatingRowColors(False)
        self.feature_table.setWordWrap(True)
        self.feature_table.setMinimumHeight(160)
        self.feature_table.setStyleSheet(f"""
            QTableWidget {{
                background: rgba(255, 255, 255, 0.02);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 3px;
                gridline-color: rgba(255, 255, 255, 0.04);
                font-size: 11px; color: #cccccc;
            }}
            QTableWidget::item {{
                padding: 1px 4px;
                border-bottom: 1px solid rgba(255, 255, 255, 0.04);
            }}
            QTableWidget::item:selected {{
                background: {_SELECTED_BG}; color: #eeeeee;
            }}
            QHeaderView::section {{
                background: {_HEADER_BG};
                color: #aaaaaa;
                border: none;
                border-bottom: 1px solid rgba(255, 255, 255, 0.12);
                padding: 3px 4px;
                font-size: 10px;
            }}
        """)
        self.feature_table.cellClicked.connect(self._on_cell_clicked)
        self.feature_table.cellClicked.connect(self._on_row_clicked)
        self.feature_table.itemChanged.connect(self._on_checkbox_changed)
        lay.addWidget(self.feature_table, 1)
        # while nothing matches, the table gives way to the sentence and
        # this keeps its height, so the buttons under it stay put
        self._find_none_spacer = QWidget(panel)
        self._find_none_spacer.hide()
        lay.addWidget(self._find_none_spacer, 1)

        # The foot wraps (mockup ``.ffoot``) so the panel fits the 420 px
        # left column too.
        from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
            FlowLayout,
        )

        foot = FlowLayout(h_spacing=6, v_spacing=4)
        self.select_all_btn = QPushButton("All", panel)
        self.select_all_btn.clicked.connect(self._select_all)
        self.deselect_all_btn = QPushButton("None", panel)
        self.deselect_all_btn.clicked.connect(self._deselect_all)
        self.reset_defaults_btn = QPushButton("Defaults", panel)
        self.reset_defaults_btn.clicked.connect(self._reset_defaults)
        self.auto_transform_btn = QPushButton("Auto rescale", panel)
        self.auto_transform_btn.clicked.connect(self._auto_transform_all)
        for btn in (self.select_all_btn, self.deselect_all_btn,
                    self.reset_defaults_btn, self.auto_transform_btn):
            btn.setStyleSheet(self._styles["small_btn"])
            foot.addWidget(btn)
        self.selection_label = QLabel("", panel)
        self.selection_label.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        foot.addWidget(self.selection_label)
        lay.addLayout(foot)

        # Feature Detail Panel
        self._detail_panel = self._build_detail_panel()
        lay.addWidget(self._detail_panel)
        self._detail_panel.setVisible(False)

    def _build_detail_panel(self) -> QWidget:
        """Build the collapsible feature detail panel under the table."""
        import pyqtgraph as pg

        panel = QFrame(self._feature_panel)
        panel.setObjectName("wbDetail")
        panel.setStyleSheet("""
            #wbDetail {
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.10); border-radius: 4px;
            }
        """)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        # Header: feature name · Colour plot by this · Gate · close
        header_row = QHBoxLayout()
        self._detail_title = QLabel("", panel)
        self._detail_title.setWordWrap(True)
        self._detail_title.setStyleSheet(
            f"font-weight: bold; font-size: 13px; color: {_ACCENT};")
        self._detail_title.setSizePolicy(QSizePolicy.Ignored,
                                         QSizePolicy.Preferred)
        header_row.addWidget(self._detail_title, 1)
        # A checkable button (mockup), same toggled / isChecked API.
        self._sync_colors_cb = QPushButton("Colour plot by this", panel)
        self._sync_colors_cb.setCheckable(True)
        self._sync_colors_cb.setStyleSheet(self._styles["small_btn"])
        self._sync_colors_cb.toggled.connect(self._on_sync_colors_toggled)
        header_row.addWidget(self._sync_colors_cb)
        # The plot's recolour behind "Colour plot by this" waits 150 ms
        # after the last step, so a held arrow key queues no recolours.
        self._pending_colour_feat = None
        self._colour_timer = QTimer(self)
        self._colour_timer.setSingleShot(True)
        self._colour_timer.setInterval(150)
        self._colour_timer.timeout.connect(self._emit_pending_colour)
        self._gate_btn = QPushButton("Gate", panel)
        self._gate_btn.setCheckable(True)
        self._gate_btn.setStyleSheet(self._styles["small_btn"])
        self._gate_btn.toggled.connect(self._on_gate_toggled)
        header_row.addWidget(self._gate_btn)
        close_btn = QPushButton("✕", panel)
        close_btn.setFixedSize(22, 22)
        close_btn.setStyleSheet(f"""
            QPushButton {{
                background: transparent; border: none;
                color: {_TEXT_DIM}; font-size: 12px;
            }}
            QPushButton:hover {{ color: {_TEXT}; }}
        """)
        close_btn.clicked.connect(self._close_detail_panel)
        header_row.addWidget(close_btn)
        lay.addLayout(header_row)

        # Description
        self._detail_desc = QLabel("", panel)
        self._detail_desc.setWordWrap(True)
        self._detail_desc.setStyleSheet("color: #bbbbbb; font-size: 11px;")
        lay.addWidget(self._detail_desc)

        # Histogram (pyqtgraph); its bottom axis reads in the feature's own
        # values when the rescale is log or square root.
        from napari_epicycle.fusion_reconstruction._unit_axis import (
            UnitAxisItem,
        )
        axis_items = ({"bottom": UnitAxisItem("bottom")}
                      if UnitAxisItem is not None else None)
        self._detail_plot = pg.PlotWidget(background="#1a1b22",
                                          axisItems=axis_items)
        self._detail_plot.setFixedHeight(110)
        self._detail_plot.getPlotItem().hideAxis("left")
        self._detail_plot.getPlotItem().getAxis("bottom").setPen(
            pg.mkPen(color="#666666", width=1)
        )
        self._detail_plot.getPlotItem().getAxis("bottom").setTextPen(
            pg.mkPen(color="#999999")
        )
        self._detail_plot.getPlotItem().getAxis("bottom").setStyle(
            tickFont=QFont("Consolas", 8)
        )
        lay.addWidget(self._detail_plot)

        # Gate region (draggable range selector)
        self._gate_region = pg.LinearRegionItem(
            values=[0, 1],
            brush=pg.mkBrush(106, 191, 105, 40),
            pen=pg.mkPen(color=_ACCENT, width=1),
            movable=True,
        )
        self._gate_region.setVisible(False)
        self._detail_plot.addItem(self._gate_region, ignoreBounds=True)
        self._gate_region.sigRegionChangeFinished.connect(
            self._on_gate_changed
        )
        # The gate's result goes to the selection card's message line
        # (GATE_LINE); this line is kept empty and hidden.
        self._gate_status = QLabel("", panel)
        self._gate_status.hide()

        # Stats line (wraps)
        self._detail_stats_label = QLabel("", panel)
        self._detail_stats_label.setWordWrap(True)
        self._detail_stats_label.setStyleSheet(
            "color: #bbbbbb; font-size: 11px; "
            "font-family: 'Consolas', monospace;"
        )
        lay.addWidget(self._detail_stats_label)

        # The same numbers before a log or square-root rescale
        self._detail_raw_label = QLabel("", panel)
        self._detail_raw_label.setWordWrap(True)
        self._detail_raw_label.setStyleSheet(
            "color: #bbbbbb; font-size: 11px; "
            "font-family: 'Consolas', monospace;")
        self._detail_raw_label.hide()
        lay.addWidget(self._detail_raw_label)

        # Bell line + the Shapiro-Wilk caveat (BELL_YES / BELL_NO / SHAPIRO)
        self._detail_norm_label = QLabel("", panel)
        self._detail_norm_label.setWordWrap(True)
        self._detail_norm_label.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 11px;")
        lay.addWidget(self._detail_norm_label)

        # Correlations (kept empty: skipped for performance, as before)
        self._detail_corr_label = QLabel("", panel)
        self._detail_corr_label.setWordWrap(True)
        self._detail_corr_label.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 10px;")
        self._detail_corr_label.hide()
        lay.addWidget(self._detail_corr_label)

        return panel

    # ── the Map tab ──

    def _build_map_tab(self) -> QWidget:
        from napari_epicycle.fusion_reconstruction.qc_features import (
            RESIDUAL_PCA_REGRESS_OUT,
        )

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        # PCA results FIRST, so they never clip
        self._pca_results_panel = self._build_pca_results_panel(page)
        lay.addWidget(self._pca_results_panel)
        self._pca_results_panel.setVisible(False)

        # PCA
        lay.addWidget(_heading(T.MAP_PCA_TITLE, T.MAP_PCA_DESC, page))
        grid = self._form(page)
        self._pca_method_combo = self._combo(page, ["PCA", "Residual PCA"])
        self._pca_method_combo.currentTextChanged.connect(
            self._on_pca_method_changed)
        self._lab_method_map = self._form_label("Method", page)
        grid.addWidget(self._lab_method_map, 0, 0)
        grid.addWidget(self._pca_method_combo, 0, 1)
        self._n_components_spin = self._spin(QSpinBox, page, 2, 200, 10)
        self._lab_components = self._form_label("Components", page)
        grid.addWidget(self._lab_components, 1, 0)
        grid.addWidget(self._n_components_spin, 1, 1)
        # Items keep "Robust": the controller reads that word (S4c:2531).
        self._scaling_combo = self._combo(
            page, ["Standard (mean and spread)", "Robust (median and MAD)"])
        self._scaling_combo.currentIndexChanged.connect(
            self._mark_embeddings_stale)
        self._lab_scaling = self._form_label("Scaling", page)
        grid.addWidget(self._lab_scaling, 2, 0)
        grid.addWidget(self._scaling_combo, 2, 1)
        clip = QHBoxLayout()
        clip.setSpacing(6)
        self._winsorize_cb = QCheckBox("at ±", page)
        self._winsorize_cb.setStyleSheet(
            "QCheckBox { color: #bbbbbb; font-size: 11px; }")
        self._winsorize_cb.stateChanged.connect(self._mark_embeddings_stale)
        clip.addWidget(self._winsorize_cb)
        self._winsorize_spin = self._spin(QDoubleSpinBox, page, 1.0, 50.0, 10.0,
                                          step=1.0, decimals=1)
        self._winsorize_spin.valueChanged.connect(self._mark_embeddings_stale)
        clip.addWidget(self._winsorize_spin)
        clip.addStretch(1)
        self._lab_clip = self._form_label("Clip extremes", page,
                                          extra="winsorize")
        grid.addWidget(self._lab_clip, 3, 0)
        grid.addLayout(clip, 3, 1)
        lay.addLayout(grid)

        # Regress out (Residual PCA only)
        self._regress_out_widget = QWidget(page)
        rlay = QGridLayout(self._regress_out_widget)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.setHorizontalSpacing(8)
        rlay.setVerticalSpacing(4)
        rlay.addWidget(self._form_label("Remove the effect of",
                                        self._regress_out_widget,
                                        extra="regress out"), 0, 0, 1, 2)
        self._regress_checkboxes: dict = {}
        for i, feat in enumerate(RESIDUAL_PCA_REGRESS_OUT):
            cb = QCheckBox(feat, self._regress_out_widget)
            cb.setChecked(True)
            cb.setStyleSheet("QCheckBox { color: #cccccc; font-size: 11px; }")
            rlay.addWidget(cb, 1 + i // 2, i % 2)
            self._regress_checkboxes[feat] = cb
        lay.addWidget(self._regress_out_widget)
        self._regress_out_widget.setVisible(False)

        # Each Compute sits under its own form, right half; BUSY_ONE in the
        # PCA row's left half while a map runs.
        self.compute_pca_btn = QPushButton(T.COMPUTE_PCA_BTN, page)
        self.compute_pca_btn.clicked.connect(self._on_compute_pca)
        self.compute_umap_btn = QPushButton("Compute UMAP", page)
        self.compute_umap_btn.clicked.connect(self._on_compute_umap)
        self.compute_tsne_btn = QPushButton("Compute t-SNE", page)
        self.compute_tsne_btn.clicked.connect(self._on_compute_tsne)
        for b in (self.compute_pca_btn, self.compute_umap_btn,
                  self.compute_tsne_btn):
            b.setStyleSheet(self._styles["primary"])
            b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            b.setMinimumWidth(0)
        self._map_why_label = QLabel("", page)
        self._map_why_label.setWordWrap(True)
        self._map_why_label.setStyleSheet(
            f"color: {_AMBER}; font-size: 10px;")
        self._map_why_label.hide()
        self._pca_btn_row = self._compute_row(page, self.compute_pca_btn,
                                              self._map_why_label)
        lay.addWidget(self._pca_btn_row)
        # Result lines, right under the Compute PCA they mostly speak of
        # (the old status line under the tabs lives here now)
        self._map_error_label = QLabel("", page)
        self._map_error_label.setWordWrap(True)
        self._map_error_label.setStyleSheet(
            f"color: {_AMBER}; font-size: 10px;")
        self._map_error_label.hide()
        lay.addWidget(self._map_error_label)
        self._pca_stale_label = QLabel(T.PCA_STALE, page)
        self._pca_stale_label.setWordWrap(True)
        self._pca_stale_label.setStyleSheet(
            f"color: {_AMBER}; font-size: 11px;")
        self._pca_stale_label.hide()
        lay.addWidget(self._pca_stale_label)
        self._maps_old_label = QLabel(T.MAPS_OLD, page)
        self._maps_old_label.setWordWrap(True)
        self._maps_old_label.setStyleSheet(
            f"color: {_AMBER}; font-size: 11px;")
        self._maps_old_label.hide()
        lay.addWidget(self._maps_old_label)
        # on screen only while it says something (no empty band between
        # Compute PCA and the lines under it)
        self.status_label = _AutoHideLabel("", page)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(f"color: {_ACCENT}; font-size: 11px;")
        self.status_label.hide()
        lay.addWidget(self.status_label)

        # A ticked feature with a value far outside the rest (amber)
        self._odd_map_label = QLabel("", page)
        self._odd_map_label.setTextFormat(Qt.RichText)
        self._odd_map_label.setWordWrap(True)
        self._odd_map_label.setStyleSheet(
            f"color: {_AMBER}; font-size: 11px;")
        self._odd_map_label.setSizePolicy(QSizePolicy.Ignored,
                                          QSizePolicy.Preferred)
        self._odd_map_label.linkActivated.connect(self._on_odd_link)
        self._odd_map_label.hide()
        lay.addWidget(self._odd_map_label)
        self.feature_ticks_changed.connect(self._refresh_odd_map_line)

        lay.addWidget(self._map_rule(page))

        # UMAP
        lay.addWidget(_heading(T.MAP_UMAP_TITLE, T.MAP_UMAP_DESC, page))
        grid = self._form(page)
        self._umap_neighbors_spin = self._spin(QSpinBox, page, 2, 200, 15)
        self._lab_umap_nb = self._form_label("Neighbours", page)
        grid.addWidget(self._lab_umap_nb, 0, 0)
        grid.addWidget(self._umap_neighbors_spin, 0, 1)
        self._umap_min_dist_spin = self._spin(QDoubleSpinBox, page, 0.0, 1.0,
                                              0.1, step=0.05, decimals=2)
        self._lab_umap_md = self._form_label("Spacing", page, extra="min_dist")
        grid.addWidget(self._lab_umap_md, 1, 0)
        grid.addWidget(self._umap_min_dist_spin, 1, 1)
        # The DATA of each item is today's text, which the controller reads
        # as input_space; the words on screen are the mockup's.
        self._umap_input_combo = self._combo(
            page, ["PCA components", "Features"], ["PCA", "Features"])
        self._lab_umap_in = self._form_label("Start from", page)
        grid.addWidget(self._lab_umap_in, 2, 0)
        grid.addWidget(self._umap_input_combo, 2, 1)
        self._umap_metric_combo = self._combo(
            page, ["euclidean", "cosine", "correlation"])
        self._lab_umap_metric = self._form_label("Distance", page)
        grid.addWidget(self._lab_umap_metric, 3, 0)
        grid.addWidget(self._umap_metric_combo, 3, 1)
        lay.addLayout(grid)
        self._umap_btn_row = self._compute_row(page, self.compute_umap_btn)
        lay.addWidget(self._umap_btn_row)

        lay.addWidget(self._map_rule(page))

        # t-SNE
        lay.addWidget(_heading(T.MAP_TSNE_TITLE, T.MAP_TSNE_DESC, page))
        grid = self._form(page)
        self._tsne_perplexity_spin = self._spin(QSpinBox, page, 5, 100, 30)
        self._lab_tsne_perp = self._form_label("Perplexity", page)
        grid.addWidget(self._lab_tsne_perp, 0, 0)
        grid.addWidget(self._tsne_perplexity_spin, 0, 1)
        self._tsne_input_combo = self._combo(
            page, ["PCA components", "Features"], ["PCA", "Features"])
        self._lab_tsne_in = self._form_label("Start from", page)
        grid.addWidget(self._lab_tsne_in, 1, 0)
        grid.addWidget(self._tsne_input_combo, 1, 1)
        lay.addLayout(grid)
        self._tsne_btn_row = self._compute_row(page, self.compute_tsne_btn)
        lay.addWidget(self._tsne_btn_row)

        lay.addStretch(1)

        # PC pickers for the PCA plot: they ride the plot's axes row.
        self._pc_axes_field = QWidget(self)
        f = QHBoxLayout(self._pc_axes_field)
        f.setContentsMargins(0, 0, 0, 0)
        f.setSpacing(6)
        self._pc_x_label = QLabel("X", self._pc_axes_field)
        self._pc_y_label = QLabel("Y", self._pc_axes_field)
        self._pc_x_combo = self._combo(self._pc_axes_field)
        self._pc_y_combo = self._combo(self._pc_axes_field)
        for lab in (self._pc_x_label, self._pc_y_label):
            lab.setStyleSheet("color: #bbbbbb; font-size: 12px;")
        for combo in (self._pc_x_combo, self._pc_y_combo):
            combo.setMinimumContentsLength(5)
        self._populate_pc_combos(10)
        self._pc_x_combo.setCurrentIndex(0)
        self._pc_y_combo.setCurrentIndex(1)
        self._pc_x_combo.currentIndexChanged.connect(self._on_pc_axis_changed)
        self._pc_y_combo.currentIndexChanged.connect(self._on_pc_axis_changed)
        f.addWidget(self._pc_x_label)
        f.addWidget(self._pc_x_combo)
        f.addSpacing(4)
        f.addWidget(self._pc_y_label)
        f.addWidget(self._pc_y_combo)
        return page

    @staticmethod
    def _compute_row(page, button, left=None) -> QWidget:
        """A Compute button under its form: the right half of the row; the
        left half holds ``left`` (or nothing) and keeps its share even
        when ``left`` is hidden."""
        row = QWidget(page)
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        side = QWidget(row)
        side.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        side_lay = QVBoxLayout(side)
        side_lay.setContentsMargins(0, 0, 0, 0)
        side_lay.setSpacing(0)
        if left is not None:
            left.setParent(side)
            left.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            side_lay.addWidget(left, 0, Qt.AlignVCenter)
        lay.addWidget(side, 1)
        lay.addWidget(button, 1)
        return row

    @staticmethod
    def _map_rule(page) -> QFrame:
        """The 1 px line between two sections of the Map tab."""
        rule = QFrame(page)
        rule.setFrameShape(QFrame.HLine)
        rule.setFixedHeight(1)
        rule.setStyleSheet("QFrame { border: none;"
                           " background: rgba(255, 255, 255, 0.08); }")
        return rule

    # ── the Map tab's odd-value line ──

    @property
    def odd_values(self) -> dict:
        """Per feature: (count, ids) of values far outside the rest; the
        Features tab fills it, the Map tab's amber line reads it."""
        return self._odd_values

    @odd_values.setter
    def odd_values(self, value) -> None:
        self._odd_values = value if value is not None else {}
        if getattr(self, "_odd_map_label", None) is not None:
            self._refresh_odd_map_line()

    def _refresh_odd_map_line(self) -> None:
        """ODD_MAP under the PCA form when a TICKED feature holds an odd
        value (the one with the most, then by name); hidden otherwise."""
        label = getattr(self, "_odd_map_label", None)
        if label is None:
            return
        ticked = set(self.get_selected_features())
        best = None
        for feat, entry in (self._odd_values or {}).items():
            if feat not in ticked:
                continue
            try:
                n, ids = int(entry[0]), list(entry[1])
            except (TypeError, ValueError, IndexError):
                continue
            if n <= 0 or not ids:
                continue
            key = (-n, str(feat))
            if best is None or key < best[0]:
                best = (key, feat, n, int(ids[0]))
        if best is None:
            label.setText("")
            label.hide()
            return
        import html as _html
        _key, feat, n, lid = best
        link = (f'<a href="select://{lid}" style="color:{_AMBER};">'
                f'{_html.escape(T.ODD_MAP_LINK.format(id=lid))}</a>')
        tpl = T.ODD_MAP_ONE if n == 1 else T.ODD_MAP
        stretch = ""
        ids = list((self._odd_values or {}).get(feat, (0, []))[1])
        if self._map_stretches_to(ids):
            stretch = T.ODD_MAP_STRETCH_ONE if n == 1 else T.ODD_MAP_STRETCH
        text = _html.escape(tpl.format(feat=feat, n=f"{n:,}", link="\x00",
                                       stretch=stretch))
        label.setText(text.replace("\x00", link))
        label.show()

    #: A PC score this many robust standard deviations from the median is
    #: one the map stretches to show.
    ODD_MAP_STRETCH_Z = 5.0

    def _map_stretches_to(self, ids) -> bool:
        """True when the PCA shown holds a score of one of the labels *ids*
        on PC 1 or PC 2 more than ODD_MAP_STRETCH_Z robust standard
        deviations (1.4826 median absolute deviations) from the median:
        the map does stretch to fit that label.  False with no PCA, or
        scores not row-aligned with the table."""
        res = self._pca_result
        labels = getattr(self, "_all_labels", None)
        if not res or labels is None or not ids:
            return False
        proj = np.asarray(res.get("projected"), dtype=float)
        if proj.ndim != 2 or proj.shape[0] != len(labels):
            return False
        rows = np.flatnonzero(np.isin(labels, np.asarray(ids)))
        if not rows.size:
            return False
        for k in range(min(2, proj.shape[1])):
            col = proj[:, k]
            fin = col[np.isfinite(col)]
            if fin.size < 3:
                continue
            med = float(np.median(fin))
            mad = float(np.median(np.abs(fin - med))) * 1.4826
            if mad <= 0:
                continue
            z = np.abs(col[rows] - med) / mad
            if np.any(np.isfinite(z) & (z > self.ODD_MAP_STRETCH_Z)):
                return True
        return False

    def _on_odd_link(self, link: str):
        if not link.startswith("select://"):
            return
        try:
            lid = int(link[len("select://"):])
        except ValueError:
            return
        self.select_label_requested.emit(lid)

    def _build_pca_results_panel(self, parent) -> QWidget:
        """The PCA results card: one named table of every ticked
        feature against every component, the variation share drawn as a
        bar in each column's header."""
        panel = QFrame(parent)
        panel.setObjectName("wbPcaResults")
        panel.setStyleSheet("""
            #wbPcaResults {
                background: rgba(255, 255, 255, 0.02);
                border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 4px;
            }
        """)
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)
        header = QLabel(T.PCA_RESULTS_TITLE, panel)
        header.setStyleSheet(
            f"font-weight: bold; font-size: 12px; color: {_ACCENT};")
        lay.addWidget(header)
        self._pca_done_label = QLabel("", panel)
        self._pca_done_label.setWordWrap(True)
        self._pca_done_label.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 10px;")
        lay.addWidget(self._pca_done_label)
        self._pca_excluded_label = QLabel("", panel)
        self._pca_excluded_label.setWordWrap(True)
        self._pca_excluded_label.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 10px;")
        self._pca_excluded_label.hide()
        lay.addWidget(self._pca_excluded_label)

        self.loadings_table = _LoadingsTable(panel)
        self._loadings_header = _LoadingsHeader(self.loadings_table)
        self.loadings_table.setHorizontalHeader(self._loadings_header)
        self.loadings_table.verticalHeader().setVisible(False)
        self.loadings_table.verticalHeader().setDefaultSectionSize(18)
        self.loadings_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.loadings_table.setSelectionMode(QAbstractItemView.NoSelection)
        self.loadings_table.setFocusPolicy(Qt.NoFocus)
        self.loadings_table.setShowGrid(False)
        # at most LOADINGS_VISIBLE_ROWS on screen; the rest scroll inside
        self.loadings_table.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.loadings_table.setCursor(Qt.PointingHandCursor)
        self.loadings_table.cellClicked.connect(self._on_loadings_row_clicked)
        self.loadings_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.loadings_table.setSizeAdjustPolicy(
            QAbstractScrollArea.AdjustToContents)
        self.loadings_table.setStyleSheet("""
            QTableWidget { background: transparent; border: none;
                           font-size: 10px; color: #eeeeee; }
            QTableWidget::item { padding: 0px 3px; }
        """)
        # its height follows whether a sideways scroll bar is needed
        self.loadings_table.horizontalScrollBar().rangeChanged.connect(
            self._fit_loadings_height)
        lay.addWidget(self.loadings_table)
        self._loadings_more_label = QLabel("", panel)
        self._loadings_more_label.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 10px;")
        self._loadings_more_label.hide()
        lay.addWidget(self._loadings_more_label)

        self._pca_caption_label = QLabel(T.PCA_TABLE_CAPTION, panel)
        self._pca_caption_label.setWordWrap(True)
        self._pca_caption_label.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 10px;")
        lay.addWidget(self._pca_caption_label)
        return panel

    # ── the Groups tab (seeds are B3b's) ──

    def _build_groups_tab(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        lay.addWidget(_heading(T.GROUPS_TITLE, T.GROUPS_DESC, page))

        grid = self._form(page)
        # DATA = today's algorithm keys, which the controller reads.
        self._cluster_algo_combo = self._combo(
            page, ["Leiden", "HDBSCAN", "K-means", "GMM (mixture)"],
            ["leiden", "hdbscan", "kmeans", "gmm"])
        self._cluster_algo_combo.currentIndexChanged.connect(
            self._on_cluster_method_changed)
        self._lab_method_groups = self._form_label("Method", page)
        grid.addWidget(self._lab_method_groups, 0, 0)
        grid.addWidget(self._cluster_algo_combo, 0, 1)

        self._cluster_resolution_spin = self._spin(
            QDoubleSpinBox, page, 0.1, 5.0, 1.0, step=0.1, decimals=1)
        self._lab_resolution = self._form_label("Resolution", page)
        grid.addWidget(self._lab_resolution, 1, 0)
        grid.addWidget(self._cluster_resolution_spin, 1, 1)
        self._cluster_knn_spin = self._spin(QSpinBox, page, 2, 100, 15)
        self._lab_knn = self._form_label("Neighbours", page, extra="kNN")
        grid.addWidget(self._lab_knn, 2, 0)
        grid.addWidget(self._cluster_knn_spin, 2, 1)
        # Today's one "k/min_size" spin, split into two visible rows over
        # the same value: _cluster_k_spin stays the one read.
        self._cluster_min_size_spin = self._spin(QSpinBox, page, 2, 50, 5)
        self._lab_min_size = self._form_label("Smallest group", page,
                                              extra="min_size")
        grid.addWidget(self._lab_min_size, 3, 0)
        grid.addWidget(self._cluster_min_size_spin, 3, 1)
        self._cluster_k_spin = self._spin(QSpinBox, page, 2, 50, 5)
        self._lab_k = self._form_label("Number of groups", page, extra="k")
        grid.addWidget(self._lab_k, 4, 0)
        grid.addWidget(self._cluster_k_spin, 4, 1)
        self._cluster_k_spin.valueChanged.connect(self._on_k_spin_changed)
        self._cluster_min_size_spin.valueChanged.connect(
            self._on_min_size_spin_changed)

        self._cluster_input_combo = self._combo(
            page, ["PCA components", "UMAP", "Features"],
            ["PCA", "UMAP", "Features"])
        self._lab_cluster_in = self._form_label("Start from", page)
        grid.addWidget(self._lab_cluster_in, 5, 0)
        grid.addWidget(self._cluster_input_combo, 5, 1)
        self._cluster_metric_combo = self._combo(
            page, ["euclidean", "cosine", "correlation"])
        self._lab_cluster_metric = self._form_label("Distance", page)
        grid.addWidget(self._lab_cluster_metric, 6, 0)
        grid.addWidget(self._cluster_metric_combo, 6, 1)

        seed_box = QWidget(page)
        seed_lay = QHBoxLayout(seed_box)
        seed_lay.setContentsMargins(0, 0, 0, 0)
        seed_lay.setSpacing(6)
        self._cluster_seed_spin = self._spin(QSpinBox, seed_box, 0, 99999, 42)
        seed_lay.addWidget(self._cluster_seed_spin)
        self._seed_off_label = QLabel(T.SEED_OFF, seed_box)
        self._seed_off_label.setWordWrap(True)
        self._seed_off_label.setStyleSheet(
            f"color: {_AMBER}; font-size: 10px;")
        self._seed_off_label.setSizePolicy(QSizePolicy.Ignored,
                                           QSizePolicy.Preferred)
        seed_lay.addWidget(self._seed_off_label, 1)
        self._lab_seed = self._form_label("Seed", page)
        grid.addWidget(self._lab_seed, 7, 0)
        grid.addWidget(seed_box, 7, 1)
        lay.addLayout(grid)

        self.compute_clusters_btn = QPushButton("Cluster", page)
        self.compute_clusters_btn.setStyleSheet(self._styles["primary"])
        self.compute_clusters_btn.clicked.connect(self._on_compute_clusters)
        lay.addWidget(self.compute_clusters_btn)
        self._groups_why_label = QLabel("", page)
        self._groups_why_label.setWordWrap(True)
        self._groups_why_label.setStyleSheet(
            f"color: {_AMBER}; font-size: 10px;")
        self._groups_why_label.hide()
        lay.addWidget(self._groups_why_label)

        self.groups_result_label = QLabel("", page)
        self.groups_result_label.setWordWrap(True)
        self.groups_result_label.setStyleSheet(
            f"color: {_ACCENT}; font-size: 11px;")
        self.groups_result_label.hide()
        lay.addWidget(self.groups_result_label)

        # The clickable Groups legend (filled by B3b after a Cluster).
        self.groups_legend = QFrame(page)
        self.groups_legend.setObjectName("wbGroupsLegend")
        glay = QVBoxLayout(self.groups_legend)
        glay.setContentsMargins(0, 0, 0, 0)
        glay.setSpacing(2)
        hint = QLabel(T.GROUPS_LEGEND_HINT, self.groups_legend)
        hint.setStyleSheet("color: #888888; font-size: 10px;")
        glay.addWidget(hint)
        self._groups_legend_label = QLabel("", self.groups_legend)
        self._groups_legend_label.setTextFormat(Qt.RichText)
        self._groups_legend_label.setWordWrap(True)
        self._groups_legend_label.setStyleSheet("font-size: 11px;")
        self._groups_legend_label.setTextInteractionFlags(
            Qt.LinksAccessibleByMouse)
        self._groups_legend_label.linkActivated.connect(self._on_group_link)
        glay.addWidget(self._groups_legend_label)
        self.groups_legend.hide()
        lay.addWidget(self.groups_legend)
        lay.addStretch(1)
        return page

    def _on_cluster_method_changed(self, *_):
        """Show only the knobs the chosen method uses."""
        key = self._cluster_algo_combo.currentData()
        rows = {
            "leiden": (True, True, False, False),
            "hdbscan": (False, False, True, False),
            "kmeans": (False, False, False, True),
            "gmm": (False, False, False, True),
        }.get(key, (True, True, False, False))
        for (lab, box), show in zip(
                ((self._lab_resolution, self._cluster_resolution_spin),
                 (self._lab_knn, self._cluster_knn_spin),
                 (self._lab_min_size, self._cluster_min_size_spin),
                 (self._lab_k, self._cluster_k_spin)), rows):
            lab.setVisible(show)
            box.setVisible(show)
        hdb = key == "hdbscan"
        self._cluster_seed_spin.setEnabled(not hdb)
        self._seed_off_label.setVisible(hdb)

    def _on_k_spin_changed(self, value):
        self._cluster_min_size_spin.blockSignals(True)
        self._cluster_min_size_spin.setValue(value)
        self._cluster_min_size_spin.blockSignals(False)

    def _on_min_size_spin_changed(self, value):
        self._cluster_k_spin.blockSignals(True)
        self._cluster_k_spin.setValue(value)
        self._cluster_k_spin.blockSignals(False)

    @staticmethod
    def _input_value(combo: QComboBox) -> str:
        """The input_space the controller reads: the item's data (today's
        text), falling back to the text."""
        data = combo.currentData()
        return data if isinstance(data, str) and data else combo.currentText()

    # ── help lines (the mockup's H table) ──

    def _apply_help_lines(self):
        pairs = (
            ("Colours in viewer", (self.sync_viewer_colors_cb,)),
            ("Mark good", (self.mark_good_btn,)),
            ("Mark bad", (self.mark_bad_btn,)),
            ("Unmark", (self.unmark_btn,)),
            ("Undo", (self.undo_mark_btn,)),
            ("Clear", (self.clear_selection_btn,)),
            ("Auto rescale", (self.auto_transform_btn,)),
            ("Defaults", (self.reset_defaults_btn,)),
            ("Gate", (self._gate_btn,)),
            ("Colour plot by this", (self._sync_colors_cb,)),
            ("Method (Map)", (self._lab_method_map, self._pca_method_combo)),
            ("Components", (self._lab_components, self._n_components_spin)),
            ("Scaling", (self._lab_scaling, self._scaling_combo)),
            ("Clip extremes", (self._lab_clip, self._winsorize_cb,
                               self._winsorize_spin)),
            ("Neighbours", (self._lab_umap_nb, self._umap_neighbors_spin,
                            self._lab_knn, self._cluster_knn_spin)),
            ("Spacing", (self._lab_umap_md, self._umap_min_dist_spin)),
            ("Start from", (self._lab_umap_in, self._umap_input_combo,
                            self._lab_tsne_in, self._tsne_input_combo,
                            self._lab_cluster_in, self._cluster_input_combo)),
            ("Distance", (self._lab_umap_metric, self._umap_metric_combo,
                          self._lab_cluster_metric, self._cluster_metric_combo)),
            ("Perplexity", (self._lab_tsne_perp, self._tsne_perplexity_spin)),
            ("Method (Groups)", (self._lab_method_groups,
                                 self._cluster_algo_combo)),
            ("Resolution", (self._lab_resolution,
                            self._cluster_resolution_spin)),
            ("Number of groups", (self._lab_k, self._cluster_k_spin)),
            ("Smallest group", (self._lab_min_size,
                                self._cluster_min_size_spin)),
            ("Seed", (self._lab_seed, self._cluster_seed_spin)),
        )
        for key, widgets in pairs:
            for w in widgets:
                w.setToolTip(H[key])
        # The header tooltips of the feature table (Shape · Skew · Bell ·
        # Rescale).
        for col, key in ((self.COL_SPARK, "Shape"), (self.COL_SKEW, "Skew"),
                         (self.COL_NORM, "Bell"), (self.COL_XFRM, "Rescale")):
            item = self.feature_table.horizontalHeaderItem(col)
            if item is not None:
                item.setToolTip(H[key])
        self._sync_viewer_tooltip(self.sync_viewer_colors_cb.isChecked())

    def _sync_viewer_tooltip(self, checked: bool):
        """The tick's tooltip: its help line, then SYNC_ON / SYNC_OFF."""
        self.sync_viewer_colors_cb.setToolTip("\n".join(
            (H["Colours in viewer"], T.SYNC_ON if checked else T.SYNC_OFF)))

    def _on_sync_viewer_toggled(self, checked: bool):
        self._sync_viewer_tooltip(checked)
        self.sync_viewer_toggled.emit(checked)

    # ------------------------------------------------------------------
    # The "what you see" line, the plot type and the divider
    # ------------------------------------------------------------------

    def refresh_see_line(self, *_):
        """Recount the "what you see" line (SEE_LINE / SEE_LINE_NONE)."""
        pw = self.qc_plot_widget
        df = getattr(pw, "_df", None)
        if df is None or len(df) == 0:
            self.see_label.setText("")
            return
        ghost = pw._get_ghost_mask()
        n = int(len(df) - (int(ghost.sum()) if ghost is not None else 0))
        try:
            m = len(pw.selected_label_ids())
        except Exception:  # noqa: BLE001 -- a count, never a crash
            m = 0
        colour = pw._color_combo.currentText() or "QC status"
        sentence = T.SEE_LINE if m else T.SEE_LINE_NONE
        self.see_label.setText(sentence.format(
            n=f"{n:,}", m=f"{m:,}", c=colour))

    def _on_plot_colour_changed(self, *_):
        self.refresh_see_line()
        self._schedule_keep_plot()   # Scale / Colours may wrap a new row

    def _on_plot_type_changed(self, *_):
        """The PC pickers show on the PCA plot only; the map notes follow
        the Start-from choices."""
        is_pca = self.qc_plot_widget.plot_type_combo.currentText() == "PCA"
        self._pc_axes_field.setVisible(is_pca)
        self.qc_plot_widget.axes_flow.invalidate()
        self._schedule_keep_plot()

    def plot_default_px(self) -> int:
        """The plot height a reset gives: 270 px, or 340 px split out."""
        return (WORKBENCH_PLOT_DEFAULT_WIDE_PX if self._wide
                else WORKBENCH_PLOT_DEFAULT_PX)

    def reset_divider(self):
        """Double-click on the divider: the plot back to its default height,
        the rest to the tabs."""
        total = sum(self._splitter.sizes())
        if total <= 0:
            return
        chrome = self.pinned_chrome_height()
        top = chrome + self.plot_default_px()
        top = max(self._pinned.minimumSizeHint().height(),
                  min(top, total - WORKBENCH_TABS_MIN_PX))
        self._splitter.setSizes([top, max(0, total - top)])
        self._divider_was_reset = True
        self._divider_user_moved = False
        self._last_chrome = chrome
        print(f"[WB-LAYOUT] divider reset -> sizes={self._splitter.sizes()} "
              f"(pinned chrome {chrome} px + plot {self.plot_default_px()} px)")

    def _on_splitter_moved(self, *_):
        """The user dragged the divider: a width change no longer resets it.
        The plot's new height is the one kept from now on."""
        self._divider_user_moved = True
        self._last_chrome = self.pinned_chrome_height()

    def _schedule_keep_plot(self, *_):
        timer = getattr(self, "_keep_timer", None)
        if timer is not None and not timer.isActive():
            timer.start()

    def keep_plot_height(self):
        """The plot keeps its height when a chrome line appears or goes
        (the busy strip, a wrapped axes row, the card's message): the top
        pane grows or shrinks by the change and the tabs give way, never
        below WORKBENCH_TABS_MIN_PX (V1-2)."""
        self._update_pinned_minimum()
        if not self._divider_was_reset or self._last_chrome is None:
            return
        chrome = self.pinned_chrome_height()
        delta = chrome - self._last_chrome
        if delta == 0:
            return
        top, bottom = self._splitter.sizes()
        if delta > 0:
            give = min(delta, max(0, bottom - WORKBENCH_TABS_MIN_PX))
        else:
            give = delta
        if give:
            self._splitter.setSizes([top + give, bottom - give])
        self._last_chrome = chrome
        print(f"[WB-LAYOUT] keep plot: chrome {delta:+d} px, top pane "
              f"{give:+d} px -> sizes={self._splitter.sizes()}")

    def eventFilter(self, obj, event):  # noqa: N802
        if (obj is getattr(self, "_sel_card", None)
                and event.type() == QEvent.Resize
                and event.size().width() != event.oldSize().width()):
            self._refit_stands_out(event.size().width())
        if (obj is getattr(self, "_pinned", None)
                and event.type() == QEvent.Resize
                and event.size().width() != self._pin_names_w):
            self._pin_names_w = event.size().width()
            timer = getattr(self, "_min_timer", None)
            if timer is not None and not timer.isActive():
                timer.start()
        return super().eventFilter(obj, event)

    def pinned_minimum_px(self, width: Optional[int] = None) -> int:
        """W2: the top pane's honest minimum at ``width`` -- the pinned
        chrome there (a wrapped axes row counts two rows) plus the plot's
        150 px floor."""
        from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
            WB_PLOT_MIN_H,
        )
        return self.pinned_chrome_height(width) + WB_PLOT_MIN_H

    def _update_pinned_minimum(self):
        """Hold the top pane to ``pinned_minimum_px`` at its own width
        (an explicit minimum outranks the layout's one-row estimate)."""
        pinned = getattr(self, "_pinned", None)
        if pinned is None or not pinned.isVisible() or pinned.width() <= 0:
            return
        need = self.pinned_minimum_px(pinned.width())
        if need != pinned.minimumHeight():
            pinned.setMinimumHeight(need)
            print(f"[WB-LAYOUT] top pane minimum {need} px at "
                  f"{pinned.width()} px")

    def pinned_chrome_height(self, width: Optional[int] = None) -> int:
        """The pinned part's height WITHOUT the plot, at ``width`` (default:
        the pane's own width): toolbar, axes row, legend, the selection
        card and the busy strip when shown, with their spacing.

        Summed from the real layouts' height-for-width, item by item, with
        the plot counted as zero -- nothing is resized to measure it (a
        measurement that resized the plot would flicker on every resize).
        ``tests/segmentation/test_workbench_layout.py`` checks the sum
        against a measurement that pins the plot instead.
        """
        pw = self.qc_plot_widget
        w = width if width is not None else self._pinned.width()
        return self._layout_height_without(self._pinned.layout(), w,
                                           pw._plot_widget)

    @staticmethod
    def _layout_holds(lay, widget) -> bool:
        for i in range(lay.count()):
            item = lay.itemAt(i)
            wd = item.widget()
            if wd is not None and (wd is widget or wd.isAncestorOf(widget)):
                return True
            sub = item.layout()
            if sub is not None and AnalysisControlsWidget._layout_holds(
                    sub, widget):
                return True
        return False

    @staticmethod
    def _layout_height_without(lay, width: int, skip) -> int:
        """``lay``'s height for ``width``, with the widget ``skip`` (and
        only it) counted as 0 px; hidden widgets and empty items drop out,
        as QBoxLayout drops them."""
        m = lay.contentsMargins()
        inner = max(1, width - m.left() - m.right())
        total = m.top() + m.bottom()
        n = 0
        for i in range(lay.count()):
            item = lay.itemAt(i)
            wd = item.widget()
            if wd is not None and wd.isHidden():
                continue
            if item.isEmpty() and item.layout() is None:
                continue
            n += 1
            if wd is skip:
                continue
            # Walk down only along the path that holds the plot; every
            # other item is asked for its own height-for-width.
            sub = None
            if wd is not None and wd.isAncestorOf(skip):
                sub = wd.layout()
            elif wd is None and item.layout() is not None:
                if AnalysisControlsWidget._layout_holds(item.layout(), skip):
                    sub = item.layout()
            if sub is not None:
                total += AnalysisControlsWidget._layout_height_without(
                    sub, inner, skip)
            elif item.hasHeightForWidth():
                total += item.heightForWidth(inner)
            else:
                total += item.sizeHint().height()
        spacing = max(0, lay.spacing())
        return int(total + spacing * max(0, n - 1))

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self._first_divider_reset()
        self._title_bar_timer.start()

    def moveEvent(self, event):  # noqa: N802
        super().moveEvent(event)
        timer = getattr(self, "_title_bar_timer", None)
        if timer is not None:
            timer.start()

    def title_bar_overlap(self) -> int:
        """How many px of the top of this widget its dock's title bar
        covers.  napari's dock title bar asks for 20 px but has a minimum of
        its font's height + 10 (26 px at a 16 px font): the dock places this
        widget 20 px down and the taller bar is drawn over its top rows --
        the see-line's Save plot… and ``?`` lost their top 4 px to it.
        0 outside a dock, and for a vertical (side) title bar."""
        from qtpy.QtWidgets import QDockWidget

        dock = self.parentWidget()
        if not isinstance(dock, QDockWidget):
            return 0
        bar = dock.titleBarWidget()
        if bar is None or bar.isHidden():
            return 0
        g = bar.geometry()
        if g.height() > g.width():
            return 0
        return max(0, g.bottom() + 1 - self.geometry().top())

    def _clear_dock_title_bar(self):
        """Start the Workbench below its dock's title bar (one loop turn
        after a show or a move, once the dock has placed both)."""
        gap = self.title_bar_overlap()
        if gap != self._title_bar_gap:
            self._title_bar_gap = gap
            self._root_lay.setContentsMargins(0, gap, 0, 0)
            print(f"[WB-LAYOUT] the dock's title bar covers {gap} px: "
                  f"the Workbench starts below it")

    def _first_divider_reset(self):
        """The first time the dock is tall enough: the plot at its default
        height, the rest to the tabs (a QSplitter would otherwise give the
        tabs only their minimum).  A dock first shown small (tabbed and not
        yet raised) waits for a resize that makes room."""
        if self._divider_was_reset or not self.isVisible():
            return
        need = (self.pinned_chrome_height() + WORKBENCH_PLOT_DEFAULT_PX
                + WORKBENCH_TABS_MIN_PX)
        if sum(self._splitter.sizes()) >= need:
            self.reset_divider()

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._first_divider_reset()
        timer = getattr(self, "_title_bar_timer", None)
        if timer is not None:
            timer.start()
        # The re-parent runs one loop turn later, never inside Qt's resize
        # dispatch; a burst of resizes applies only the last width.
        self._pending_width = event.size().width()
        timer = getattr(self, "_width_timer", None)
        if timer is not None and not timer.isActive():
            timer.start()

    def _apply_pending_width(self):
        w = self._pending_width or self.width()
        if not self._wide and w >= WORKBENCH_WIDE_ON_PX:
            self._set_wide(True, w)
        elif self._wide and w < WORKBENCH_WIDE_OFF_PX:
            self._set_wide(False, w)

    def _set_wide(self, wide: bool, width: int = 0):
        """Move the ONE feature panel between its tab and the left column
        (Appendix B R6): a reparent, never a rebuild."""
        if wide == self._wide:
            return
        self._wide = wide
        panel = self._feature_panel
        if wide:
            self._features_scroll.takeWidget()
            self._left_scroll.setWidget(panel)
            self._left_scroll.show()
            if self._tabs.currentIndex() == 0:
                self._tabs.setCurrentIndex(1)
            self._tabs.setTabVisible(0, False)
        else:
            self._left_scroll.takeWidget()
            self._features_scroll.setWidget(panel)
            self._left_scroll.hide()
            self._tabs.setTabVisible(0, True)
        panel.show()
        if self._divider_was_reset and not self._divider_user_moved:
            self.reset_divider()   # 270 px narrow, 340 px split out
        print(f"[WB-LAYOUT] width={width} -> "
              f"{'wide: features in the left column' if wide else 'narrow: features in their tab'}")

    def is_wide(self) -> bool:
        return self._wide

    # ── keys on the feature table ──

    def _on_table_key(self, e) -> bool:
        """Up / Down, Space and Enter on the feature table; True when the
        key was taken."""
        mods = e.modifiers()
        if mods & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier):
            return False
        key = e.key()
        if key in (Qt.Key_Up, Qt.Key_Down):
            self._step_feature(-1 if key == Qt.Key_Up else 1)
            return True
        t = self.feature_table
        if key == Qt.Key_Space:
            if t.currentRow() < 0 or t.isRowHidden(t.currentRow()):
                return True         # a row the find or a fold hides
            if t.currentColumn() == self.COL_CHECK:
                return False        # Qt's own toggle of the box
            cb = t.item(t.currentRow(), self.COL_CHECK)
            if cb is None or not (cb.flags() & Qt.ItemIsUserCheckable):
                # a group header or a pin this stack did not measure: no
                # tick to flip (Qt's own type-ahead would jump to the
                # next name starting with a space: every name does)
                return True
            cb.setCheckState(Qt.Unchecked if cb.checkState() == Qt.Checked
                             else Qt.Checked)
            return True
        if key in (Qt.Key_Return, Qt.Key_Enter):
            btn = self._sync_colors_cb
            if (btn.isEnabled() and not btn.isChecked()
                    and not self._detail_panel.isHidden()
                    and getattr(self, "_current_detail_feature", None)):
                btn.click()
            return True
        return False

    def _step_feature(self, step: int):
        """Make the next shown feature row up or down current and show it."""
        t = self.feature_table
        n = t.rowCount()
        start = t.currentRow()
        if start < 0:
            start = -1 if step > 0 else n
        col = t.currentColumn()
        if col < 0:
            col = self.COL_NAME
        r = start + step
        while 0 <= r < n:
            cb = t.item(r, self.COL_CHECK)
            if (cb is not None and cb.flags() & Qt.ItemIsUserCheckable
                    and not t.isRowHidden(r)):
                t.setCurrentCell(r, col)
                t.scrollToItem(cb)
                feat = cb.data(Qt.UserRole)
                if feat and feat in self._raw_data:
                    self._show_feature_detail(feat)
                return
            r += step

    def _on_row_clicked(self, row: int, col: int):
        """Show the detail panel for the clicked feature (never for a
        click that pinned: the table is about to be rebuilt)."""
        if self._pending_pins:
            return
        cb_item = self.feature_table.item(row, self.COL_CHECK)
        if not cb_item:
            return
        feat = cb_item.data(Qt.UserRole)
        if not feat or feat not in self._raw_data:
            return
        self._show_feature_detail(feat)

    def _show_feature_detail(self, feat: str):
        """Populate and show the detail panel for a feature."""
        import pyqtgraph as pg

        from napari_epicycle.segmentation.feature_stats import (
            apply_transform,
            compute_correlations,
            compute_detail_stats,
            compute_normality,
        )

        self._detail_panel.setVisible(True)

        # Clear any existing gate selection before switching features
        if self._gate_btn.isChecked():
            self.labels_gated.emit([])
        self._gate_status.setText("")
        self._current_detail_feature = feat
        self._highlight_rows_of(feat)

        # Title + description
        desc = _get_feature_description(feat)
        self._detail_title.setText(feat)
        self._detail_desc.setText(desc if desc else T.WB_NO_DESCRIPTION)

        # Get raw + transformed data
        raw = self._raw_data[feat]
        method = self._transforms.get(feat, "auto")
        transformed = apply_transform(raw, method, feature_name=feat)
        self._current_detail_values = transformed

        # Histogram
        self._detail_plot.clear()
        self._sel_overlay = None          # clear() took it
        self._detail_edges = None
        clean = transformed[np.isfinite(transformed)]
        if len(clean) > 1:
            n_bins = min(50, max(15, len(clean) // 5))
            counts, edges = np.histogram(clean, bins=n_bins)
            self._detail_edges = edges
            is_selected = feat in self._selected_features
            color = _ACCENT if is_selected else "#888888"
            for i in range(len(counts)):
                if counts[i] == 0:
                    continue
                bar = pg.BarGraphItem(
                    x0=[edges[i]], x1=[edges[i + 1]], height=[counts[i]],
                    brush=pg.mkBrush(color),
                    pen=pg.mkPen(None),
                )
                self._detail_plot.addItem(bar)

            # Re-add gate region and position at center 50%
            # Block signal during programmatic setRegion to avoid
            # spurious re-gate when switching features
            self._detail_plot.addItem(self._gate_region, ignoreBounds=True)
            self._gate_region.blockSignals(True)
            q25, q75 = np.percentile(clean, [25, 75])
            self._gate_region.setRegion([q25, q75])
            self._gate_region.blockSignals(False)
            self._gate_region.setVisible(self._gate_btn.isChecked())
        else:
            self._gate_region.setVisible(False)
        self._draw_selection_overlay()

        # Sync colors if checkbox is on (after the 150 ms wait)
        if self._sync_colors_cb.isChecked():
            self._pending_colour_feat = feat
            self._colour_timer.start()

        # Reset gate status
        self._gate_status.setText("")

        # Summary stats
        stats = compute_detail_stats(transformed)
        xfrm_label = f" ({method})" if method != "raw" else ""
        self._detail_stats_label.setText(T.WB_DETAIL_STATS.format(
            xfrm=xfrm_label, **stats))
        self._show_raw_units(feat)

        # Bell (owner: |skew| < 0.5 and |excess kurtosis| < 1),
        # then the Shapiro-Wilk p-value with the sentence saying why the
        # Bell column does not use it (BELL_YES / BELL_NO / SHAPIRO).
        self._detail_norm_label.setText(
            self._bell_sentence(feat, stats, compute_normality(transformed)))

        # Correlations skipped for performance (100+ features × scipy = slow).
        # The distribution histogram + stats above are sufficient for EDA.
        self._detail_corr_label.setText("")

    def _bell_sentence(self, feat: str, stats: dict, norm: dict) -> str:
        """The detail panel's Bell line and, for a Shapiro-Wilk test, the
        caveat under it."""
        from napari_epicycle.segmentation.feature_stats import (
            resolve_auto_method,
        )

        skew, kurt = stats.get("skew"), stats.get("kurtosis")
        if skew is None or kurt is None or not (
                np.isfinite(skew) and np.isfinite(kurt)):
            return ""
        s, k = f"{skew:.2f}", f"{kurt:.2f}"
        if T.is_bell(skew, kurt):
            line = T.BELL_YES.format(s=s, k=k)
        else:
            raw = self._raw_data.get(feat)
            picks = (resolve_auto_method(raw, feat) if raw is not None
                     else "raw")
            line = T.BELL_NO.format(s=s, k=k, x=picks)
        if norm.get("test") == "shapiro":
            p = norm.get("p_value")
            p_txt = (f"{p:.1e}" if p is not None and p < 1e-4
                     else f"{p:.4f}" if p is not None else "—")
            line = "\n".join((line, T.SHAPIRO.format(p=p_txt)))
        return line

    # ------------------------------------------------------------------
    # Gating + color sync (Phase 4.5)
    # ------------------------------------------------------------------

    def _close_detail_panel(self):
        """Close the detail panel and clean up gate selection."""
        self._colour_timer.stop()
        self._pending_colour_feat = None
        self._detail_panel.setVisible(False)
        if self._gate_btn.isChecked():
            self._gate_btn.setChecked(False)  # triggers _on_gate_toggled → clears
        self._gate_status.setText("")
        self.show_card_message("")  # the GATE_LINE goes with the gate
        self.labels_gated.emit([])  # clear any residual gate highlight

    def _on_gate_toggled(self, checked: bool):
        """Show/hide the gate region on the histogram."""
        self._gate_region.setVisible(checked)
        if not checked:
            self._gate_status.setText("")
            self.show_card_message("")  # the GATE_LINE goes with the gate
            self.labels_gated.emit([])  # clear gate selection

    def _on_gate_changed(self):
        """Handle gate region drag — find cells in range and emit."""
        feat = getattr(self, "_current_detail_feature", None)
        values = getattr(self, "_current_detail_values", None)
        if feat is None or values is None:
            return
        if self._source_df is None or "label" not in self._source_df.columns:
            return

        lo, hi = self._gate_region.getRegion()
        # Find labels within the gate range
        finite_mask = np.isfinite(values)
        in_range = finite_mask & (values >= lo) & (values <= hi)
        labels_in = self._source_df.loc[in_range, "label"].tolist()
        label_ids = [int(lid) for lid in labels_in]

        # GATE_LINE goes to the selection card's message line; a log or
        # square-root feature says its bounds in its own values.
        self.show_card_message(self._gate_sentence(
            feat, len(label_ids), lo, hi), "ok")
        self.labels_gated.emit(label_ids)

    def _emit_pending_colour(self):
        feat = self._pending_colour_feat
        self._pending_colour_feat = None
        if (feat and self._sync_colors_cb.isChecked()
                and feat == getattr(self, "_current_detail_feature", None)):
            self.color_by_feature.emit(feat)

    # ── the feature's own units (log and square root invert exactly) ──

    def _resolved_rescale(self, feat: str) -> str:
        """The feature's rescale with auto resolved the way it applies."""
        from napari_epicycle.segmentation.feature_stats import (
            resolve_auto_method,
        )

        method = self._transforms.get(feat, "auto")
        if method == "auto":
            raw = self._raw_data.get(feat)
            return resolve_auto_method(raw, feat) if raw is not None \
                else "raw"
        return method

    def _rescale_and_shift(self, feat: str):
        """``(method, shift)`` when the feature's rescale inverts (log or
        square root), else ``(None, 0.0)``."""
        from napari_epicycle.fusion_reconstruction._unit_axis import (
            INVERTIBLE, rescale_shift,
        )

        method = self._resolved_rescale(feat)
        if method not in INVERTIBLE or feat not in self._raw_data:
            return None, 0.0
        return method, rescale_shift(self._raw_data[feat], method)

    def _unit_word(self, feat: str) -> str:
        """The feature's unit word: the catalogue's unit of the column as
        this table was measured ("" when the stack's voxel size is unknown
        or the unit has no word)."""
        from packages.epicycle_io.regions import catalogue_unit

        known = self._spacing_known
        if known is None:
            return ""
        try:
            unit = catalogue_unit(str(feat), bool(known))
        except Exception:  # noqa: BLE001 - a word only
            return ""
        return T.UNIT_WORDS.get(unit or "", "")

    def _kind(self, n: int = 2) -> str:
        """The segmentation's kind word, for *n* labels."""
        word = self._kind_word or "objects"
        if n != 1:
            return word
        one = T.KIND_ONE.get(word.casefold())
        if one:
            return one
        return word[:-1] if len(word) > 1 and word.endswith("s") else word

    def _gate_sentence(self, feat: str, m: int, lo: float, hi: float) -> str:
        from napari_epicycle.fusion_reconstruction._unit_axis import (
            format_raw, inverse,
        )

        method, shift = self._rescale_and_shift(feat)
        if method is None:
            return T.GATE_LINE.format(m=f"{m:,}", kind=self._kind(m),
                                      feat=feat, a=f"{lo:.2f}",
                                      b=f"{hi:.2f}")
        # both rescales start at 0: a bound below the data reads as 0
        a = float(inverse(max(lo, 0.0), method, shift))
        b = float(inverse(max(hi, 0.0), method, shift))
        word = self._unit_word(feat)
        return T.GATE_LINE_UNITS.format(
            m=f"{m:,}", kind=self._kind(m), feat=feat, a=format_raw(a), b=format_raw(b),
            unit=f" {word}" if word else "",
            method=RESCALE_WORDS.get(method, method),
            la=f"{lo:.2f}", lb=f"{hi:.2f}")

    def _show_raw_units(self, feat: str) -> None:
        """The detail axis in the feature's own values, and the line of
        its numbers before the rescale, for a log or square-root feature."""
        from napari_epicycle.fusion_reconstruction._unit_axis import (
            format_raw,
        )

        method, shift = self._rescale_and_shift(feat)
        axis = self._detail_plot.getPlotItem().getAxis("bottom")
        if hasattr(axis, "set_rescale"):
            axis.set_rescale(method, shift)
        raw = np.asarray(self._raw_data.get(feat, ()), dtype=np.float64)
        raw = raw[np.isfinite(raw)]
        if method is None or not raw.size:
            self._detail_raw_label.setText("")
            self._detail_raw_label.hide()
            return
        q1, med, q3 = np.percentile(raw, [25, 50, 75])
        word = self._unit_word(feat)
        line = T.DETAIL_RAW_LINE if word else T.DETAIL_RAW_LINE_NO_UNIT
        self._detail_raw_label.setText(line.format(
            unit=word, median=format_raw(med),
            q1=format_raw(q1), q3=format_raw(q3), lo=format_raw(raw.min()),
            hi=format_raw(raw.max())))
        self._detail_raw_label.show()

    def _on_sync_colors_toggled(self, checked: bool):
        """Toggle feature color sync to viewer."""
        self._colour_timer.stop()
        self._pending_colour_feat = None
        feat = getattr(self, "_current_detail_feature", None)
        if checked and feat:
            self.color_by_feature.emit(feat)
        elif not checked:
            # Empty string signals "revert to default colors"
            self.color_by_feature.emit("")

    # ------------------------------------------------------------------
    # Feature table population
    # ------------------------------------------------------------------

    def set_feature_data(
        self,
        df: "pd.DataFrame",
        *,
        exclude_border: bool = True,
        pca_features_override: list | None = None,
    ):
        """Populate the feature table with stats from a DataFrame.

        This is the Phase 2 entry point.  Computes sparklines, skewness,
        and normality for each numeric feature and populates the table.

        Parameters
        ----------
        df : DataFrame
            Full QC features DataFrame (may contain ``is_border_cell``).
        exclude_border : bool
            If True, exclude border cells from all computations.
        pca_features_override : list, optional
            If provided, use this list for the initial PCA feature selection
            instead of the default ``PCA_FEATURES``.  Comes from the Extract
            Features dialog.
        """
        from napari_epicycle.fusion_reconstruction.qc_features import PCA_FEATURES
        from napari_epicycle.segmentation.feature_stats import profile_dataframe
        from packages.epicycle_io.regions import BOOKKEEPING_COLUMNS

        _exclude_meta = {
            "label", "is_border_cell", "qc_tier",
            "label_status", "feature_state", "patch_name",
            "stack_name", "euler_category", "cluster_id",
            # a label number of the other run, never a feature
            "match_id",
            # the region table's centroids, voxel / µm³ volumes and boxes
            *BOOKKEEPING_COLUMNS,
        }
        numeric_cols = [
            c for c in df.select_dtypes(include="number").columns
            if c not in _exclude_meta
            and not c.startswith("bbox-")
            and not c.startswith("inertia_tensor")
        ]

        self._feature_names = list(numeric_cols)
        pca_source = pca_features_override if pca_features_override else PCA_FEATURES
        self._selected_features = set(
            f for f in pca_source if f in numeric_cols
        )

        # Store raw data for transform recomputation + correlations
        work = df
        if exclude_border and "is_border_cell" in df.columns:
            work = df[~df["is_border_cell"].astype(bool)]
        self._source_df = work  # for correlation computation
        # the whole table's labels, in its row order: a PCA's scores are
        # row-aligned with it
        self._all_labels = (df["label"].to_numpy() if "label" in df.columns
                            else None)
        self._raw_data = {
            col: work[col].to_numpy() for col in numeric_cols
            if col in work.columns
        }

        # Initialize all transforms to "auto"
        self._transforms = {col: "auto" for col in numeric_cols}
        self._rescaled = {}

        self._profiles = profile_dataframe(
            df, numeric_cols, exclude_border=exclude_border,
        )
        # Bell: skew and excess kurtosis of the same values the
        # profile's skew was computed from.
        self._bell = {
            col: self._skew_kurt(self._raw_data[col])
            for col in numeric_cols if col in self._raw_data
        }
        # Shape (V1-3, the mockup's applyXf): the histogram AFTER the
        # feature's rescale, as the frozen help line says.
        self._spark_hist = {
            col: self._rescaled_histogram(col)
            for col in numeric_cols if col in self._raw_data
        }
        self._find_odd_values(work, numeric_cols)
        # the selection, re-applied to the new table (its rows draw it)
        self._compute_selection_stats()
        self._rebuild_table()
        self._show_selection_key()
        # an open detail shows the new table's values, or closes
        shown = getattr(self, "_current_detail_feature", None)
        if not self._detail_panel.isHidden():
            if shown in self._raw_data:
                self._show_feature_detail(shown)
            else:
                self._close_detail_panel()
        if shown not in self._raw_data:
            self._detail_edges = None
        self._draw_selection_overlay()

    def _rescaled_histogram(self, feat: str) -> dict:
        """The Shape column's histogram: the values after the feature's
        current rescale (``auto`` resolved the way PCA resolves it)."""
        from napari_epicycle.segmentation.feature_stats import (
            apply_transform,
            compute_histogram,
        )

        return compute_histogram(self._rescaled_values(feat))

    def _find_odd_values(self, work, numeric_cols) -> None:
        """``odd_values``: per feature, how many of its (border-free,
        active) values sit far outside the rest, and the labels of up to
        three."""
        import time

        t0 = time.perf_counter()
        odd: dict = {}
        for col in numeric_cols:
            got = self._odd_for(col)
            if got:
                odd[col] = got
        self.odd_values = odd
        print(f"[WB-PERF] odd values: {len(numeric_cols)} features x "
              f"{len(work)} cells in "
              f"{(time.perf_counter() - t0) * 1000:.0f} ms, "
              f"{len(odd)} tagged")

    def _active_rows(self):
        """The rows of the border-free table whose label is active (all of
        them when the table says nothing of status)."""
        df = self._source_df
        if df is None or "label_status" not in df.columns:
            return None
        return (df["label_status"].astype(str) == "active").to_numpy()

    def _odd_for(self, feat: str):
        """``(count, up to three label ids)`` of *feat*'s odd values on its
        current rescale, or None."""
        from napari_epicycle.segmentation.feature_stats import (
            find_odd_values,
        )

        raw = self._raw_data.get(feat)
        df = self._source_df
        if raw is None:
            return None
        rescaled = self._rescaled_values(feat)
        active = self._active_rows()
        where = np.arange(len(raw))
        if active is not None and len(active) == len(raw):
            raw, rescaled, where = raw[active], rescaled[active], \
                where[active]
        n, pos = find_odd_values(
            raw, feat, self._transforms.get(feat, "auto"), rescaled=rescaled)
        if not n:
            return None
        labels = (df["label"].to_numpy()
                  if df is not None and "label" in df.columns else None)
        ids = ([int(labels[where[i]]) for i in pos]
               if labels is not None else [])
        return (int(n), ids[:3])

    def _refresh_odd(self, feats) -> None:
        """The odd tags of *feats* after their rescale changed: one pass
        over those features, and their name cells rewritten."""
        import time

        t0 = time.perf_counter()
        odd = dict(self.odd_values)
        for feat in feats:
            got = self._odd_for(feat)
            if got:
                odd[feat] = got
            else:
                odd.pop(feat, None)
        self.odd_values = odd           # a new dict: readers see a change
        self._refresh_odd_rows(feats)
        print(f"[WB-PERF] odd values again: {len(list(feats))} features in "
              f"{(time.perf_counter() - t0) * 1000:.0f} ms")

    def _refresh_odd_rows(self, feats) -> None:
        """The odd tag and tooltip of every row of *feats*."""
        for feat in feats:
            for row in self._rows_of(feat):
                self._set_name_tag(row, feat)

    def _row_of(self, feat: str):
        rows = self._rows_of(feat)
        return rows[0] if rows else None

    def _rows_of(self, feat: str) -> list:
        """Every row of *feat* with a tick box: its own group's row and,
        when it is pinned, its row in the pinned group."""
        t = self.feature_table
        out = []
        for row in range(t.rowCount()):
            cb = t.item(row, self.COL_CHECK)
            if (cb is not None and cb.flags() & Qt.ItemIsUserCheckable
                    and cb.data(Qt.UserRole) == feat):
                out.append(row)
        return out

    def _set_name_tag(self, row: int, feat: str) -> None:
        """The name cell's tooltip and its odd tag (or none)."""
        item = self.feature_table.item(row, self.COL_NAME)
        if item is None:
            return
        desc = _get_feature_description(feat)
        tooltip = f"{feat}\n{desc}" if desc else feat
        odd = self.odd_values.get(feat)
        if odd:
            # a value far outside the rest: the amber tag after the name
            item.setData(ODD_TAG_ROLE, T.ODD_TAG_ONE if odd[0] == 1
                         else T.ODD_TAG.format(n=f"{odd[0]:,}"))
            odd_tip = self._odd_tip(feat)
            if odd_tip:
                # rich text, broken into short lines: Qt would draw a
                # plain tip on one line as wide as the screen
                numbers = self._odd_numbers(feat)
                tooltip = wrapped_tip(
                    [feat] + ([desc] if desc else [])
                    + ([numbers] if numbers else []), odd_tip)
        else:
            item.setData(ODD_TAG_ROLE, None)
        item.setToolTip(tooltip)

    def _odd_tip(self, feat: str) -> str:
        """The odd tag's tooltip: the farthest value, the middle half, the
        two ways on (and the other labels, when there are more)."""
        n, ids = self.odd_values.get(feat, (0, []))
        df = self._source_df
        raw = self._raw_data.get(feat)
        if not n or not ids or raw is None or df is None:
            return ""
        fmt = T.format_number

        where = np.flatnonzero(df["label"].to_numpy() == ids[0])
        value = raw[where[0]] if where.size else float("nan")
        finite = raw[np.isfinite(raw)]
        q1, q3 = (np.percentile(finite, [25, 75]) if finite.size
                  else (float("nan"), float("nan")))
        tip = T.ODD_TIP.format(feat=feat, value=fmt(value), id=ids[0],
                               q1=fmt(q1), q3=fmt(q3), kind=self._kind(),
                               one=self._kind(1))
        size = self._label_size_words(where[0] if where.size else None)
        if size:
            tip = " ".join((tip, T.ODD_TIP_SIZE.format(id=ids[0], **size)))
        if n > 1:
            tip = " ".join((tip, T.ODD_TIP_MORE.format(
                n=f"{n:,}", feat=feat,
                ids=", ".join(str(i) for i in ids))))
        return tip

    def _odd_numbers(self, feat: str) -> str:
        """ODD_TIP_NUMBERS: the feature's median and middle half over the
        border-free labels, how many have a value and how many none."""
        raw = self._raw_data.get(feat)
        if raw is None:
            return ""
        raw = np.asarray(raw, dtype=float)
        finite = raw[np.isfinite(raw)]
        if not finite.size:
            return ""
        fmt = T.format_number
        med, q1, q3 = np.percentile(finite, [50, 25, 75])
        return T.ODD_TIP_NUMBERS.format(
            median=fmt(med), q1=fmt(q1), q3=fmt(q3),
            measured=T.kind_count(int(finite.size), self._kind()),
            missing=f"{int(raw.size - finite.size):,}")

    def _label_size_words(self, pos) -> dict:
        """``{"size", "thin"}`` for ODD_TIP_SIZE of the label at row *pos*
        of the border-free table, or {} when the table has no size
        (``area``).  "one voxel thin" when its fitted ellipsoid has no
        thickness (``axis_minor_length`` 0: every voxel in one plane)."""
        df = self._source_df
        if pos is None or df is None or "area" not in df.columns:
            return {}
        try:
            area = float(df["area"].iloc[int(pos)])
        except (TypeError, ValueError, IndexError):
            return {}
        if not np.isfinite(area):
            return {}
        unit = self._units[0] if getattr(self, "_units", None) else ""
        size = T.format_number(area) + (f" {unit}" if unit else "")
        thin = ""
        if "axis_minor_length" in df.columns:
            try:
                minor = float(df["axis_minor_length"].iloc[int(pos)])
            except (TypeError, ValueError):
                minor = float("nan")
            if np.isfinite(minor) and minor <= 1e-9:
                thin = T.ODD_TIP_THIN
        return {"size": size, "thin": thin}

    def _rescaled_values(self, feat: str) -> np.ndarray:
        """The WHOLE border-free column after the feature's current
        rescale (kept until the rescale or the table changes); anything
        that marks a position indexes it, never rescales a subset."""
        from napari_epicycle.segmentation.feature_stats import (
            apply_transform,
        )

        method = self._transforms.get(feat, "auto")
        held = self._rescaled.get(feat)
        if held is not None and held[0] == method:
            return held[1]
        values = apply_transform(self._raw_data[feat], method,
                                 feature_name=feat)
        self._rescaled[feat] = (method, values)
        return values

    @staticmethod
    def _skew_kurt(values) -> tuple:
        """``(skew, excess kurtosis)`` of the finite values, NaN when too few."""
        from scipy.stats import kurtosis as _kurtosis
        from scipy.stats import skew as _skew

        clean = np.asarray(values, dtype=np.float64)
        clean = clean[np.isfinite(clean)]
        if len(clean) < 4 or np.ptp(clean) == 0:
            return (float("nan"), float("nan"))
        return (float(_skew(clean, bias=False)),
                float(_kurtosis(clean, bias=False)))

    def set_available_features(self, feature_names: list):
        """Populate the feature table (Phase 1 fallback — no stats)."""
        from napari_epicycle.fusion_reconstruction.qc_features import PCA_FEATURES

        self._feature_names = list(feature_names)
        self._selected_features = set(
            f for f in PCA_FEATURES if f in feature_names
        )
        self._profiles = {}
        self.odd_values = {}
        self._rebuild_table()

    def _rebuild_table(self):
        """Rebuild the table with grouped features + sparklines/stats."""
        self.feature_table.setRowCount(0)
        self.feature_table.clearSpans()
        self.feature_table.blockSignals(True)
        self._category_rows = {}
        self._category_header_rows = {}

        has_profiles = bool(self._profiles)

        # Group features by category
        groups = {}
        uncategorized = []
        channel_groups = {}  # "Membrane channel" → [features]
        for feat in self._feature_names:
            cat = _FEATURE_CATEGORIES.get(feat)
            if cat:
                groups.setdefault(cat, []).append(feat)
            else:
                # Check if it's a channel feature by matching known suffixes
                ch_prefix = _extract_channel_prefix(feat)
                if ch_prefix is not None:
                    ch_cat = T.CHANNEL_GROUP.format(
                        channel=ch_prefix.replace('_', ' ').capitalize())
                    channel_groups.setdefault(ch_cat, []).append(feat)
                else:
                    uncategorized.append(feat)

        row = 0
        if self._pin_names:
            # the pinned group: each pinned feature once more (a pin this
            # stack did not measure is listed greyed, with no tick box)
            pinned = T.PINNED_GROUP
            known = set(self._feature_names)
            self._category_rows[pinned] = []
            present = [f for f in self._pin_names if f in known]
            row = self._insert_header_row(row, pinned, len(present))
            row += 1
            for feat in self._pin_names:
                if feat in known:
                    self._insert_feature_row(row, feat, has_profiles)
                else:
                    self._insert_absent_pin_row(row, feat)
                self._category_rows[pinned].append(row)
                row += 1

        for cat in _CATEGORY_ORDER:
            if cat not in groups:
                continue
            feats = groups[cat]
            self._category_rows[cat] = []

            # Category header row
            row = self._insert_header_row(row, cat, len(feats))
            row += 1

            # Feature rows
            for feat in feats:
                self._insert_feature_row(row, feat, has_profiles)
                self._category_rows.setdefault(cat, []).append(row)
                row += 1

        # Channel intensity groups (after core categories)
        for ch_cat in sorted(channel_groups.keys()):
            feats = channel_groups[ch_cat]
            self._category_rows[ch_cat] = []
            row = self._insert_header_row(row, ch_cat, len(feats))
            row += 1
            for feat in feats:
                self._insert_feature_row(row, feat, has_profiles)
                self._category_rows.setdefault(ch_cat, []).append(row)
                row += 1

        # Truly uncategorized (anything else)
        if uncategorized:
            self._category_rows["Other"] = []
            row = self._insert_header_row(row, "Other", len(uncategorized))
            row += 1
            for feat in uncategorized:
                self._insert_feature_row(row, feat, has_profiles)
                self._category_rows["Other"].append(row)
                row += 1

        self.feature_table.blockSignals(False)
        # itemChanged is connected ONCE, in _build_feature_panel (it used
        # to be connected again on every rebuild).
        self._update_selection_label()

    def _insert_header_row(self, row: int, category: str, count: int) -> int:
        """Insert a category header row ("▾ {cat}  {on} of {n} used") spanning the table.  Returns the same row index."""
        self.feature_table.insertRow(row)
        header_item = QTableWidgetItem("")
        header_item.setFlags(Qt.ItemIsEnabled)
        header_item.setData(Qt.UserRole, f"__category__{category}")
        header_font = QFont()
        header_font.setBold(True)
        header_font.setPixelSize(11)
        header_item.setFont(header_font)
        header_item.setForeground(QBrush(QColor("#cccccc")))
        header_item.setBackground(QBrush(QColor(255, 255, 255, 10)))
        # The same item sits under COL_NAME too, which the header-click
        # handler reads; the span shows the COL_CHECK one.
        self.feature_table.setItem(row, self.COL_CHECK, header_item)
        self.feature_table.setItem(row, self.COL_NAME, header_item.clone())
        for col in (self.COL_SPARK, self.COL_SKEW, self.COL_NORM,
                    self.COL_XFRM):
            empty = QTableWidgetItem("")
            empty.setFlags(Qt.ItemIsEnabled)
            self.feature_table.setItem(row, col, empty)
        header_item.setToolTip(T.CATEGORY_HEADER_TIP)
        self.feature_table.item(row, self.COL_NAME).setToolTip(
            T.CATEGORY_HEADER_TIP)
        # The words span the name column onward; the first cell holds the
        # group's tick box (its item keeps the same words, unpainted, for
        # every reader of the header's text).
        header_item.setForeground(QBrush(QColor(0, 0, 0, 0)))
        self.feature_table.setSpan(row, self.COL_NAME, 1,
                                   self.feature_table.columnCount()
                                   - self.COL_NAME)
        box = _HeaderBox(category, self.feature_table)
        box.setToolTip(T.GROUP_BOX_TIP)
        box.clicked.connect(self._on_header_box_clicked)
        self.feature_table.setCellWidget(row, self.COL_CHECK, box)
        self._category_header_rows[category] = (row, count)
        self.feature_table.setRowHeight(row, 24)
        return row

    def _refresh_category_headers(self):
        """Rewrite every category header's "{on} of {n} used"."""
        was = self.feature_table.blockSignals(True)
        try:
            self._refresh_category_headers_now()
        finally:
            self.feature_table.blockSignals(was)

    def _refresh_category_headers_now(self):
        for category, (row, count) in self._category_header_rows.items():
            item = self.feature_table.item(row, self.COL_CHECK)
            if item is None:
                continue
            on = 0
            for r in self._category_rows.get(category, []):
                cb = self.feature_table.item(r, self.COL_CHECK)
                if cb is not None and cb.data(Qt.UserRole) in \
                        self._selected_features:
                    on += 1
            fmt = (T.CATEGORY_HEADER_SHUT if category in self._collapsed
                   else T.CATEGORY_HEADER)
            text = fmt.format(cat=category, on=on, n=count)
            item.setText(text)
            words = self.feature_table.item(row, self.COL_NAME)
            if words is not None:
                words.setText(text)
        self._apply_row_visibility()

    def _refresh_header_boxes(self):
        """Each group box's state from the rows a click on it acts on:
        the whole group, or while a find is on the rows the find shows."""
        t = self.feature_table
        finding = bool(getattr(self, "_find_text", ""))
        for category, (row, _count) in self._category_header_rows.items():
            box = t.cellWidget(row, self.COL_CHECK)
            if not isinstance(box, _HeaderBox):
                continue
            rows = [r for r in self._category_rows.get(category, [])
                    if not (finding and r in self._find_hidden)
                    and t.item(r, self.COL_CHECK) is not None
                    and t.item(r, self.COL_CHECK).flags()
                    & Qt.ItemIsUserCheckable]
            on = 0
            for r in rows:
                cb = t.item(r, self.COL_CHECK)
                if cb is not None and cb.data(Qt.UserRole) in \
                        self._selected_features:
                    on += 1
            box.set_check_state(
                Qt.Unchecked if on == 0 else
                Qt.Checked if on >= len(rows) else Qt.PartiallyChecked)

    # ── the find box ──

    def _on_find_text_changed(self, text: str):
        self._find_raw = str(text or "").strip()
        self._find_text = self._find_raw.casefold()
        self._apply_row_visibility()

    @staticmethod
    def _feature_matches(feat: str, needle: str) -> bool:
        if needle in str(feat).casefold():
            return True
        return needle in _get_feature_description(str(feat)).casefold()

    def _apply_row_visibility(self):
        """Hide a feature row when its group is folded or the find box's
        text is in neither its name nor its description; hide a group's
        header when a find leaves none of its rows; say how many features
        match (a folded group's matches count), or, when none does, say so
        in place of the table (its height kept, the buttons stay put)."""
        t = self.feature_table
        needle = getattr(self, "_find_text", "")
        hidden: set = set()
        # a pinned feature has two rows: the count says each feature once
        matched_feats: set = set()
        all_feats: set = set()
        any_row_matched = False
        for category, rows in self._category_rows.items():
            folded = category in self._collapsed
            any_match = False
            for r in rows:
                cb = t.item(r, self.COL_CHECK)
                feat = cb.data(Qt.UserRole) if cb is not None else None
                # every feature row counts, a pin this stack did not
                # measure too: it is a row the find shows or hides
                if feat is not None:
                    all_feats.add(feat)
                ok = (not needle or feat is None
                      or self._feature_matches(feat, needle))
                if ok:
                    any_match = any_row_matched = True
                    if feat is not None:
                        matched_feats.add(feat)
                else:
                    hidden.add(r)
                t.setRowHidden(r, folded or not ok)
            head = self._category_header_rows.get(category)
            if head is not None:
                t.setRowHidden(head[0], bool(needle) and not any_match)
        self._find_hidden = hidden
        matched, total = len(matched_feats), len(all_feats)
        none = (bool(needle) and not any_row_matched
                and bool(self._category_rows))
        if needle and total and not none:
            self.find_count_label.setText(T.FIND_COUNT.format(
                k=f"{matched:,}", n=f"{total:,}"))
            self.find_count_label.show()
        else:
            self.find_count_label.setText("")
            self.find_count_label.hide()
        self.find_none_label.setText(
            T.FIND_NONE.format(text=self._find_raw) if none else "")
        spacer = self._find_none_spacer
        if none and not t.isHidden():
            # the sentence takes the table's place; the rest keeps its
            # height (the sentence's own height comes out of it)
            lab = self.find_none_label
            gap = max(0, t.parentWidget().layout().spacing())
            label_h = lab.heightForWidth(t.width())
            if label_h < 0:
                label_h = lab.sizeHint().height()
            spacer.setMinimumHeight(max(0, t.height() - label_h - gap))
            t.hide()
            spacer.show()
        elif not none and t.isHidden():
            spacer.hide()
            t.show()
        self.find_none_label.setVisible(none)
        self._refresh_header_boxes()

    # ── Fold all · Open all; the folds kept with the maps ──

    def _on_fold_link(self, link: str):
        if str(link).startswith("fold"):
            self.fold_all()
        elif str(link).startswith("open"):
            self.open_all()

    def fold_all(self):
        """Fold every group of the table."""
        self._collapsed = set(self._category_rows)
        self._refresh_category_headers()

    def open_all(self):
        """Open every group of the table."""
        self._collapsed = set()
        self._refresh_category_headers()

    def collapsed_groups(self) -> list:
        """The folded groups, sorted (what a save writes)."""
        return sorted(str(c) for c in self._collapsed
                      if c in self._category_rows)

    def restore_collapsed(self, names) -> None:
        """Fold exactly the saved groups this table has; a name it does
        not have is ignored."""
        if names is None:
            return
        self._collapsed = {str(n) for n in names
                           if str(n) in self._category_rows}
        self._refresh_category_headers()

    def _on_header_box_clicked(self, category: str):
        if category in self._category_rows:
            self._toggle_category_ticks(category)

    def _insert_feature_row(self, row: int, feat: str, has_profiles: bool):
        """Insert a single feature row with checkbox, name, and stats."""
        self.feature_table.insertRow(row)
        is_selected = feat in self._selected_features

        # Col 0: Checkbox
        cb_item = QTableWidgetItem()
        cb_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
        cb_item.setCheckState(Qt.Checked if is_selected else Qt.Unchecked)
        cb_item.setData(Qt.UserRole, feat)
        self.feature_table.setItem(row, self.COL_CHECK, cb_item)

        # Col 1: Feature name
        name_item = QTableWidgetItem(f"  {feat}")
        name_item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
        name_item.setForeground(QBrush(QColor(_TEXT)))
        name_item.setData(PIN_ROLE, feat)
        name_item.setData(PINNED_ROLE, feat in self._pin_names)
        self.feature_table.setItem(row, self.COL_NAME, name_item)
        self._set_name_tag(row, feat)

        if has_profiles and feat in self._profiles:
            profile = self._profiles[feat]
            self._set_sparkline_cell(row, profile, is_selected)
            self._set_skewness_cell(row, profile)
            self._set_normality_cell(row, profile)
            self._set_transform_cell(row, feat)
            self.feature_table.setRowHeight(row, 26)
        else:
            # Phase 1 fallback: empty stats columns
            for col in (self.COL_SPARK, self.COL_SKEW, self.COL_NORM,
                        self.COL_XFRM):
                empty = QTableWidgetItem("")
                empty.setFlags(Qt.ItemIsEnabled)
                self.feature_table.setItem(row, col, empty)
            self.feature_table.setRowHeight(row, 24)

    def _insert_absent_pin_row(self, row: int, feat: str) -> None:
        """A pinned feature this stack's table does not hold: its name,
        greyed, with no tick box and nothing measured; its star unpins it."""
        t = self.feature_table
        t.insertRow(row)
        cb_item = QTableWidgetItem()
        cb_item.setFlags(Qt.ItemIsEnabled)       # no tick box
        cb_item.setData(Qt.UserRole, feat)       # the find box reads it
        cb_item.setToolTip(T.PIN_ABSENT_TIP)
        t.setItem(row, self.COL_CHECK, cb_item)
        name_item = QTableWidgetItem(f"  {feat}")
        name_item.setFlags(Qt.ItemIsEnabled)
        name_item.setForeground(QBrush(QColor(_TEXT_DIM)))
        name_item.setData(PIN_ROLE, feat)
        name_item.setData(PINNED_ROLE, True)
        name_item.setToolTip(T.PIN_ABSENT_TIP)
        t.setItem(row, self.COL_NAME, name_item)
        for col in (self.COL_SPARK, self.COL_SKEW, self.COL_NORM,
                    self.COL_XFRM):
            empty = QTableWidgetItem("")
            empty.setFlags(Qt.ItemIsEnabled)
            empty.setToolTip(T.PIN_ABSENT_TIP)
            t.setItem(row, col, empty)
        t.setRowHeight(row, 24)

    # ── pins ──

    def pinned_features(self) -> list:
        """The pinned feature names, in the order they were pinned."""
        return list(self._pin_names)

    def set_pinned_features(self, names, *, rebuild: bool = True) -> None:
        """Pin exactly *names* (repeats dropped), saying nothing: the
        controller restores the workspace's pins here.  ``rebuild`` False
        when the table is about to be built anyway."""
        clean: list = []
        for name in names or ():
            name = str(name)
            if name and name not in clean:
                clean.append(name)
        if clean == self._pin_names:
            return
        old, self._pin_names = self._pin_names, clean
        if rebuild:
            self._rebuild_keeping_view(old)

    def _flip_pin(self, feat: str) -> None:
        """Pin or unpin *feat* in the list only.  A first pin opens a
        Pinned group left folded by an earlier one (it would otherwise
        come back folded, the new row out of sight)."""
        feat = str(feat)
        if feat in self._pin_names:
            self._pin_names = [f for f in self._pin_names if f != feat]
        else:
            if not self._pin_names:
                self._collapsed.discard(T.PINNED_GROUP)
            self._pin_names = self._pin_names + [feat]
        print(f"[WB-PINS] {'pinned' if feat in self._pin_names else 'unpinned'}"
              f" {feat!r}: {len(self._pin_names)} pinned")

    def toggle_pin(self, feat: str) -> None:
        """Pin *feat*, or unpin it when it is pinned; ``pins_changed``
        says the new list.  Nothing else moves: the feature keeps its own
        group's row, its tick and its rescale, and its own group's row
        stays where it was on screen."""
        old = list(self._pin_names)
        self._flip_pin(feat)
        self._rebuild_keeping_view(old, anchor=str(feat))
        self.pins_changed.emit(list(self._pin_names))

    def _on_pin_clicked(self, feat: str) -> None:
        # the click is still inside the table's own mouse handling: the
        # table is rebuilt one turn later, never under it.  Clicks that
        # come before that turn (a busy GUI) wait in order.
        self._pending_pins.append(str(feat))
        if len(self._pending_pins) == 1:
            QTimer.singleShot(0, self._apply_pending_pins)

    def _apply_pending_pins(self) -> None:
        feats, self._pending_pins = list(self._pending_pins), []
        if not feats:
            return
        old = list(self._pin_names)
        for feat in feats:
            self._flip_pin(feat)
        self._rebuild_keeping_view(old, anchor=feats[-1])
        self.pins_changed.emit(list(self._pin_names))

    def _home_row(self, feat) -> Optional[int]:
        """*feat*'s row in its own group (its last row with a tick box:
        the Pinned group comes first), or None."""
        rows = self._rows_of(feat) if feat else []
        return rows[-1] if rows else None

    def _rebuild_keeping_view(self, old_pins,
                              anchor: Optional[str] = None) -> None:
        """Show a new set of pins (``old_pins`` were shown), keeping the
        table's scroll, its folds, the find and the detail panel's feature
        (highlighted, the current row).  Only the Pinned group's rows are
        added or taken (a whole table build costs a combo box per row).
        With ``anchor`` (the feature whose star was clicked) the scroll
        follows the rows added or taken above that feature's own row, so
        the row under the mouse stays put."""
        import time

        t = self.feature_table
        bar = t.verticalScrollBar()
        at = bar.value()
        col = t.currentColumn()
        old_home = self._home_row(anchor)
        old_y = (t.rowViewportPosition(old_home) if old_home is not None
                 else None)
        t0 = time.perf_counter()
        self._apply_pin_rows(list(old_pins or ()), list(self._pin_names))
        shown = getattr(self, "_current_detail_feature", None)
        if shown and not self._detail_panel.isHidden():
            rows = self._rows_of(shown)
            if rows:
                # Qt scrolls to a new current cell: set it before the
                # scroll is put back
                t.setCurrentCell(rows[-1], col if col >= 0
                                 else self.COL_NAME)
        t.updateGeometries()             # the scroll range of the new rows
        new_home = self._home_row(anchor)
        if old_home is not None and new_home is not None:
            at += new_home - old_home
        bar.setValue(max(0, min(at, bar.maximum())))
        if old_y is not None and new_home is not None:
            self._settle_row_at(new_home, old_y)
        if shown and not self._detail_panel.isHidden():
            self._highlight_rows_of(shown)
        print(f"[WB-PERF] pin rebuild: {t.rowCount()} rows in "
              f"{(time.perf_counter() - t0) * 1000:.0f} ms")

    def _apply_pin_rows(self, old: list, new: list) -> None:
        """Turn the Pinned group's rows from ``old`` into ``new``: the
        rows of unpinned features go, the rows of new pins come at the
        group's end, its header comes with the first pin and goes with the
        last (a new order rebuilds the group's rows alone).  Every other
        group's rows are left as they are; the groups' row lists are read
        again from the table, then the headers, the folds and the find are
        applied again."""
        t = self.feature_table
        pinned = T.PINNED_GROUP
        known = set(self._feature_names)
        has_profiles = bool(self._profiles)
        head = self._category_header_rows.get(pinned)
        keep = [f for f in old if f in new]
        in_place = head is not None and new[:len(keep)] == keep
        was = t.blockSignals(True)
        try:
            if head is not None:
                rows = list(self._category_rows.get(pinned, []))
                gone = [r for r, f in zip(rows, old)
                        if not in_place or f not in new]
                for r in sorted(gone, reverse=True):
                    t.removeRow(r)
                if not new:
                    t.removeRow(head[0])
            if new and head is None:
                self._insert_header_row(0, pinned, 0)
            add = new[len(keep):] if in_place else new
            row = 1 + (len(keep) if in_place else 0)
            for feat in add:
                if feat in known:
                    self._insert_feature_row(row, feat, has_profiles)
                else:
                    self._insert_absent_pin_row(row, feat)
                row += 1
            # the star of each feature's own row
            for feat in set(old) ^ set(new):
                for r in self._rows_of(feat):
                    item = t.item(r, self.COL_NAME)
                    if item is not None:
                        item.setData(PINNED_ROLE, feat in new)
        finally:
            t.blockSignals(was)
        self._reindex_groups({pinned: len([f for f in new if f in known])})
        self._refresh_category_headers()
        t.viewport().update()

    def _reindex_groups(self, counts: dict) -> None:
        """Read each group's header row and feature rows from the table
        (rows were added or taken above them).  A group keeps its count
        ("{on} of {n} used") unless ``counts`` gives a new one."""
        t = self.feature_table
        old = dict(self._category_header_rows)
        rows_by: dict = {}
        heads: dict = {}
        current = None
        for r in range(t.rowCount()):
            item = t.item(r, self.COL_NAME)
            data = item.data(Qt.UserRole) if item is not None else None
            if isinstance(data, str) and data.startswith("__category__"):
                current = data[len("__category__"):]
                n = counts.get(current, old.get(current, (0, 0))[1])
                heads[current] = (r, n)
                rows_by[current] = []
            elif current is not None:
                rows_by[current].append(r)
        self._category_header_rows = heads
        self._category_rows = rows_by

    def _settle_row_at(self, row: int, y: int) -> None:
        """Nudge the scroll until *row* sits as near to viewport height
        *y* as the scroll steps allow (a scroll by rows skips the hidden
        ones, so a row count alone can be off by a folded row)."""
        t = self.feature_table
        bar = t.verticalScrollBar()
        for _ in range(64):
            diff = t.rowViewportPosition(row) - y
            if diff == 0:
                return
            step = 1 if diff > 0 else -1
            value = bar.value() + step
            if not bar.minimum() <= value <= bar.maximum():
                return
            bar.setValue(value)
            if abs(t.rowViewportPosition(row) - y) >= abs(diff):
                bar.setValue(value - step)       # past it: one back
                return

    def pin_rect_of(self, row: int):
        """The star of *row*'s name cell, in the table's viewport (None
        for a row without one)."""
        t = self.feature_table
        index = t.model().index(row, self.COL_NAME)
        if not index.isValid():
            return None
        opt = QStyleOptionViewItem()
        opt.initFrom(t)
        opt.widget = t
        opt.rect = t.visualRect(index)
        return self._name_delegate.pin_rect(opt, index)

    def _sync_rows_of(self, feat: str) -> None:
        """Every row of *feat* shows its tick (a row whose tick changes
        here draws its shape again; a row already right is left alone)."""
        t = self.feature_table
        on = feat in self._selected_features
        state = Qt.Checked if on else Qt.Unchecked
        was = t.blockSignals(True)
        try:
            for r in self._rows_of(feat):
                cb = t.item(r, self.COL_CHECK)
                if cb.checkState() == state:
                    continue
                cb.setCheckState(state)
                if feat in self._profiles:
                    self._set_sparkline_cell(r, self._profiles[feat], on)
        finally:
            t.blockSignals(was)

    def _highlight_rows_of(self, feat: str) -> None:
        """The detail panel's feature: every row of it is highlighted (the
        clicked row is already; its twin joins it; after a rebuild, which
        clears the selection, its one row too)."""
        from qtpy.QtCore import QItemSelectionModel

        t = self.feature_table
        sm = t.selectionModel()
        if sm is None:
            return
        rows = self._rows_of(feat)
        if not rows:
            return
        was = sm.blockSignals(True)
        try:
            for r in rows:
                if not sm.isRowSelected(r, t.rootIndex()):
                    sm.select(t.model().index(r, 0),
                              QItemSelectionModel.Select
                              | QItemSelectionModel.Rows)
        finally:
            sm.blockSignals(was)
        t.viewport().update()

    def _set_sparkline_cell(self, row: int, profile: dict, selected: bool):
        """Render and place a sparkline pixmap in the table: the rescaled
        values, green whether the feature is ticked or not (mockup)."""
        cb = self.feature_table.item(row, self.COL_CHECK)
        feat = cb.data(Qt.UserRole) if cb is not None else None
        hist = self._spark_hist.get(feat) or profile["histogram"]
        color = _ACCENT
        pixmap = render_sparkline(
            hist["counts"], hist["max_count"], bar_color=color,
            selection=self._sel_stats.get(feat), edges=hist.get("edges"),
        )
        label = self.feature_table.cellWidget(row, self.COL_SPARK)
        if isinstance(label, QLabel):
            label.setPixmap(pixmap)       # the same cell: no new widget
            return
        label = QLabel()
        label.setPixmap(pixmap)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("background: transparent; padding: 0;")
        label.setToolTip(H["Shape"])
        self.feature_table.setCellWidget(row, self.COL_SPARK, label)

    def _set_skewness_cell(self, row: int, profile: dict):
        """Set skewness text with color and arrow."""
        sk = profile["skewness"]
        val = sk["value"]
        text, color = skew_look(val)

        item = QTableWidgetItem(text)
        item.setFlags(Qt.ItemIsEnabled)
        item.setForeground(QBrush(QColor(color)))
        item.setTextAlignment(Qt.AlignCenter)
        item.setToolTip(T.WB_SKEW_TIP.format(v=val) if not np.isnan(val)
                        else T.WB_SKEW_TIP_NONE)
        self.feature_table.setItem(row, self.COL_SKEW, item)

    def _set_normality_cell(self, row: int, profile: dict):
        """The Bell column: a filled dot when
        |skew| < 0.5 and |excess kurtosis| < 1, hollow otherwise.  The
        Shapiro-Wilk p-value stays in the tooltip and the detail panel."""
        norm = profile["normality"]
        cb = self.feature_table.item(row, self.COL_CHECK)
        feat = cb.data(Qt.UserRole) if cb is not None else None
        skew, kurt = self._bell.get(feat, (float("nan"), float("nan")))
        bell = T.is_bell(skew, kurt)
        item = QTableWidgetItem("●" if bell else "○")
        item.setFlags(Qt.ItemIsEnabled)
        item.setForeground(QBrush(QColor(_ACCENT if bell else "#666666")))
        item.setTextAlignment(Qt.AlignCenter)

        p = norm["p_value"]
        if np.isnan(p):
            tooltip = T.WB_NORM_TIP_NONE
        else:
            test_name = (T.WB_NORM_TEST_SHAPIRO if norm["test"] == "shapiro"
                         else T.WB_NORM_TEST_DAGOSTINO)
            tooltip = (T.WB_NORM_TIP_NORMAL if norm["normal"]
                       else T.WB_NORM_TIP_NON).format(test=test_name, p=p)
        item.setToolTip(tooltip)
        self.feature_table.setItem(row, self.COL_NORM, item)

    def _set_transform_cell(self, row: int, feat: str):
        """Place a transform combo box in the table."""
        from napari_epicycle.segmentation.feature_stats import (
            TRANSFORM_METHODS,
            resolve_auto_method,
        )

        # The mockup's words; the DATA is the transform key.  "auto" says
        # what it picked ("auto · log").
        combo = QComboBox()
        raw = self._raw_data.get(feat)
        picked = resolve_auto_method(raw, feat) if raw is not None else None
        for method in TRANSFORM_METHODS:
            word = RESCALE_WORDS.get(method, method)
            if method == "auto" and picked:
                word = f"auto · {RESCALE_WORDS.get(picked, picked)}"
            combo.addItem(word, method)
        current = self._transforms.get(feat, "auto")
        idx = combo.findData(current)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        combo.setToolTip(H["Rescale"])
        combo.setStyleSheet(f"""
            QComboBox {{
                background: rgba(255, 255, 255, 0.04);
                color: {_TEXT};
                border: 1px solid rgba(255, 255, 255, 0.10);
                border-radius: 3px;
                padding: 0px 2px;
                font-size: 10px;
            }}
            QComboBox::drop-down {{
                border: none;
                width: 14px;
            }}
            QComboBox QAbstractItemView {{
                background: {_BG};
                color: {_TEXT};
                selection-background-color: rgba(106, 191, 105, 0.25);
                font-size: 10px;
            }}
        """)
        combo.setProperty("feature_name", feat)
        combo.setProperty("table_row", row)
        combo.currentIndexChanged.connect(self._on_transform_combo_changed)
        self.feature_table.setCellWidget(row, self.COL_XFRM, combo)

    def _on_transform_combo_changed(self, _index):
        """A Rescale combo changed: its row and feature ride on the combo."""
        combo = self.sender()
        if not isinstance(combo, QComboBox):
            return
        feat = combo.property("feature_name")
        row = combo.property("table_row")
        method = combo.currentData()
        if feat and method:
            self._on_transform_changed(feat, int(row), method)

    def _on_transform_changed(self, feat: str, row: int, method: str):
        """Handle transform dropdown change — recompute stats for this row
        (and the feature's other row, when it is pinned)."""
        self._transforms[feat] = method
        self._sync_combos_of(feat)
        self._recompute_row(feat, row)
        self._mark_embeddings_stale()
        self._after_rescale([feat])

    def _after_rescale(self, feats, *, refresh_plot: bool = True) -> None:
        """Everything that shows a rescale follows it: the odd tags of
        *feats*, the detail panel when it shows one of them, and (unless
        the caller redraws the plot itself) the plot's rescaled axes."""
        feats = [f for f in feats if f in self._raw_data]
        if feats:
            self._refresh_odd(feats)
        shown = getattr(self, "_current_detail_feature", None)
        if shown in feats and not self._detail_panel.isHidden():
            self._show_feature_detail(shown)
        if refresh_plot:
            self._refresh_plot_rescale()

    def _refresh_plot_rescale(self):
        """The plot's rescaled axes read each feature's rescale from this
        table: redraw them after a rescale changed (a plot without such
        axes has nothing to redraw)."""
        fn = getattr(self.qc_plot_widget, "refresh_axis_rescale", None)
        if fn is not None:
            fn()

    def _sync_combos_of(self, feat: str) -> None:
        """Every Rescale box of *feat* shows its current rescale."""
        method = self._transforms.get(feat, "auto")
        for r in self._rows_of(feat):
            combo = self.feature_table.cellWidget(r, self.COL_XFRM)
            if isinstance(combo, QComboBox) and combo.currentData() != method:
                was = combo.blockSignals(True)
                try:
                    idx = combo.findData(method)
                    if idx >= 0:
                        combo.setCurrentIndex(idx)
                finally:
                    combo.blockSignals(was)

    def _recompute_row(self, feat: str, row: int):
        """Recompute sparkline/skew/norm for a feature after transform
        change, on every row of the feature (*row* when it has none)."""
        from napari_epicycle.segmentation.feature_stats import (
            apply_transform,
            compute_feature_profile,
        )

        raw = self._raw_data.get(feat)
        if raw is None:
            return

        method = self._transforms.get(feat, "auto")
        transformed = apply_transform(raw, method, feature_name=feat)
        self._rescaled[feat] = (method, transformed)
        profile = compute_feature_profile(transformed)
        self._profiles[feat] = profile
        self._bell[feat] = self._skew_kurt(transformed)
        self._spark_hist[feat] = profile["histogram"]
        self._selection_stats_for(feat)

        is_selected = feat in self._selected_features
        for r in self._rows_of(feat) or [row]:
            self._set_sparkline_cell(r, profile, is_selected)
            self._set_skewness_cell(r, profile)
            self._set_normality_cell(r, profile)

    def _auto_transform_all(self):
        """Apply skewness-based auto-transform rules to all features."""
        from napari_epicycle.segmentation.feature_stats import resolve_auto_method

        changed = []
        for row in range(self.feature_table.rowCount()):
            cb_item = self.feature_table.item(row, self.COL_CHECK)
            if not cb_item or not (cb_item.flags() & Qt.ItemIsUserCheckable):
                continue
            feat = cb_item.data(Qt.UserRole)
            if not feat or feat not in self._raw_data or feat in changed:
                continue          # a pinned feature's second row: done

            resolved = resolve_auto_method(self._raw_data[feat], feat)
            self._transforms[feat] = resolved
            changed.append(feat)

            # Update combo box (every row of the feature)
            self._sync_combos_of(feat)

            # Recompute stats
            self._recompute_row(feat, row)

        # The Rescale column shows each feature's new rescale; the old
        # "Auto-transform: n → log" status line is gone with the status
        # line itself.
        self._mark_embeddings_stale()
        self._after_rescale(changed)

    def _on_cell_clicked(self, row: int, col: int):
        """A click on a category header folds or unfolds it (its caret
        turns); Ctrl+click ticks or unticks every feature in it.  A click
        that pinned does nothing here."""
        from qtpy.QtWidgets import QApplication

        if self._pending_pins:
            return
        name_item = self.feature_table.item(row, self.COL_NAME)
        if name_item is None:
            return
        data = name_item.data(Qt.UserRole)
        if not isinstance(data, str) or not data.startswith("__category__"):
            return
        category = data[len("__category__"):]
        if category not in self._category_rows:
            return
        ctrl = bool(QApplication.keyboardModifiers() & Qt.ControlModifier)
        self.on_category_header_clicked(category, ctrl=ctrl)

    def on_category_header_clicked(self, category: str, *, ctrl: bool):
        """Fold / unfold ``category``, or with ``ctrl`` tick / untick all."""
        if category not in self._category_rows:
            return
        if not ctrl:
            if category in self._collapsed:
                self._collapsed.discard(category)
            else:
                self._collapsed.add(category)
            self._refresh_category_headers()
            return
        self._toggle_category_ticks(category)

    def _toggle_category_ticks(self, category: str):
        # Check current state: if all are selected, deselect all; else select all
        feat_rows = self._category_rows[category]
        if getattr(self, "_find_text", ""):
            # a find is on: the group's tick touches the rows it shows
            feat_rows = [r for r in feat_rows if r not in self._find_hidden]
        feats_in_cat = []
        for r in feat_rows:
            cb = self.feature_table.item(r, self.COL_CHECK)
            if cb and cb.flags() & Qt.ItemIsUserCheckable:
                feat = cb.data(Qt.UserRole)
                if feat:
                    feats_in_cat.append((r, feat))

        if not feats_in_cat:
            return
        all_selected = all(f in self._selected_features for _, f in feats_in_cat)
        new_state = Qt.Unchecked if all_selected else Qt.Checked

        self.feature_table.blockSignals(True)
        for r, feat in feats_in_cat:
            cb = self.feature_table.item(r, self.COL_CHECK)
            cb.setCheckState(new_state)
            if new_state == Qt.Checked:
                self._selected_features.add(feat)
            else:
                self._selected_features.discard(feat)
            if feat in self._profiles:
                self._set_sparkline_cell(
                    r, self._profiles[feat], new_state == Qt.Checked,
                )
        self.feature_table.blockSignals(False)
        for _r, feat in feats_in_cat:
            self._sync_rows_of(feat)      # its row in the other group
        self._update_selection_label()
        self._mark_embeddings_stale()

    def _mark_embeddings_stale(self, *_):
        """PCA_STALE (amber, Map tab) once a PCA exists and the feature
        list, a rescale or the scaling changed."""
        if self._pca_result is None:
            return  # no embeddings computed yet — nothing to mark stale
        if not self._embeddings_stale:
            self._embeddings_stale = True
            self._pca_stale_label.show()

    def _on_checkbox_changed(self, item):
        """Track checkbox state changes."""
        if item.column() != self.COL_CHECK:
            return
        feat = item.data(Qt.UserRole)
        if feat is None or str(feat).startswith("__category__"):
            return
        was_selected = feat in self._selected_features
        if item.checkState() == Qt.Checked:
            self._selected_features.add(feat)
        else:
            self._selected_features.discard(feat)

        is_selected = feat in self._selected_features
        if was_selected != is_selected and feat in self._profiles:
            # Update sparkline color
            row = item.row()
            self._set_sparkline_cell(row, self._profiles[feat], is_selected)
        # a pinned feature's other row follows the one ticked
        self._sync_rows_of(feat)

        self._update_selection_label()
        self._mark_embeddings_stale()

    def _update_selection_label(self):
        n_sel = len(self._selected_features)
        n_total = len(self._feature_names)
        self.selection_label.setText(T.FEAT_COUNT.format(k=n_sel, n=n_total))
        self._refresh_category_headers()
        # Update PCs spinner max to match number of selected features
        if n_sel > 0:
            self._n_components_spin.setMaximum(n_sel)
            if self._n_components_spin.value() > n_sel:
                self._n_components_spin.setValue(min(10, n_sel))
        self.feature_ticks_changed.emit()

    # ------------------------------------------------------------------
    # Facts the controller hands the dock (words it cannot know itself)
    # ------------------------------------------------------------------

    def set_kind_word(self, word: str) -> None:
        """The segmentation's kind, lowercase as the state stores it
        ("cells", "nuclei", a free word; "objects" when it names none); the
        dock's own sentences and tab names take it from here."""
        self._kind_word = str(word or "").strip() or "objects"
        self._refresh_kind_titles()

    def _refresh_kind_titles(self) -> None:
        """The Cells tab's title and its page's sentences follow the kind
        word ("Cells", "Nuclei", the free word capitalised)."""
        scroll = getattr(self, "_cells_scroll", None)
        if scroll is None:
            return
        from napari_epicycle.segmentation._workbench_cells import kind_title
        idx = self._tabs.indexOf(scroll)
        if idx >= 0:
            self._tabs.setTabText(idx, kind_title(self._kind_word))
        self.cells_page.set_kind(self._kind_word)
        self.go_to_btn.setToolTip(T.GOTO_TIP.format(kind=self._kind_word))

    def cells_tab_in_front(self) -> bool:
        """The Cells tab is the current tab (whatever the dock's own
        visibility)."""
        return self._tabs.currentWidget() is self._cells_scroll

    def _on_tab_changed(self, _index: int):
        if self.cells_tab_in_front():
            self.cells_tab_shown.emit()

    def show_cells_tab(self) -> None:
        """Bring the Cells tab to the front (the card's More… link)."""
        idx = self._tabs.indexOf(self._cells_scroll)
        if idx >= 0:
            self._tabs.setCurrentIndex(idx)

    def set_stack_word(self, name: str) -> None:
        """The open stack's display name, for anything the dock writes
        to a file (a saved plot's footer)."""
        self._stack_word = str(name or "")

    def hideEvent(self, event):  # noqa: N802
        """A hidden dock recolours nothing: the colour wait ends here."""
        timer = getattr(self, "_colour_timer", None)
        if timer is not None:
            timer.stop()
            self._pending_colour_feat = None
        super().hideEvent(event)

    def set_spacing_known(self, known) -> None:
        """Whether this table was measured with a voxel size (True: µm,
        False: voxels, None: not recorded, no unit word is said)."""
        self._spacing_known = None if known is None else bool(known)

    def set_units(self, volume_word: str, length_word: str) -> None:
        """The unit words of this table's volumes and lengths ("voxels"
        or "µm³"; "voxels" or "µm"); an empty word means unknown and is
        dropped from every sentence."""
        self._units = (str(volume_word or ""), str(length_word or ""))

    # ------------------------------------------------------------------
    # The selected cells in the shapes and in the detail histogram
    # ------------------------------------------------------------------

    def set_selected_labels(self, ids) -> None:
        """The plot's selection (any way it was made).  The ONE writer of
        the dock's mirror of it; ``set_feature_data`` re-applies it."""
        try:
            new = frozenset(int(i) for i in (ids or ()))
        except (TypeError, ValueError):
            new = frozenset()
        had = bool(self._sel_stats)
        self._sel_ids = new
        self._compute_selection_stats()
        self._show_selection_key()
        if had or self._sel_stats:
            self._redraw_sparklines()
        self._draw_selection_overlay()

    def _compute_selection_stats(self) -> None:
        """Which rows of the border-free table (the shapes' rows) are
        selected, and per feature the median and middle half of their
        rescaled values (taken from the whole rescaled column)."""
        self._sel_mask = None
        self._sel_stats = {}
        self._sel_k = 0
        df = self._source_df
        if not self._sel_ids or df is None or "label" not in df.columns:
            return
        mask = np.isin(df["label"].to_numpy(), np.fromiter(
            self._sel_ids, dtype=np.int64, count=len(self._sel_ids)))
        self._sel_k = int(mask.sum())
        if not self._sel_k:
            return
        self._sel_mask = mask
        for feat in self._raw_data:
            self._selection_stats_for(feat)

    def _selection_stats_for(self, feat: str) -> None:
        mask = self._sel_mask
        if mask is None or feat not in self._raw_data:
            self._sel_stats.pop(feat, None)
            return
        vals = self._rescaled_values(feat)
        if len(vals) != len(mask):
            self._sel_stats.pop(feat, None)
            return
        sel = vals[mask]
        sel = sel[np.isfinite(sel)]
        if not sel.size:
            self._sel_stats.pop(feat, None)
            return
        q1, med, q3 = np.percentile(sel, [25, 50, 75])
        self._sel_stats[feat] = (float(med), float(q1), float(q3),
                                 int(sel.size))

    def _show_selection_key(self) -> None:
        m = len(self._sel_ids)
        if m == 1:
            line = (T.SELECTION_KEY_ONE if self._sel_k
                    else T.SELECTION_KEY_ONE_OUT)
            self.selection_key_label.setText(line.format(one=self._kind(1)))
        elif m:
            self.selection_key_label.setText(T.SELECTION_KEY.format(
                m=f"{m:,}", k=f"{self._sel_k:,}", kind=self._kind()))
        else:
            self.selection_key_label.setText("")
        self.selection_key_label.setVisible(bool(m))

    def _redraw_sparklines(self) -> None:
        t = self.feature_table
        for row in range(t.rowCount()):
            cb = t.item(row, self.COL_CHECK)
            if cb is None or not (cb.flags() & Qt.ItemIsUserCheckable):
                continue
            feat = cb.data(Qt.UserRole)
            if feat in self._profiles:
                self._set_sparkline_cell(row, self._profiles[feat],
                                         feat in self._selected_features)

    def _draw_selection_overlay(self) -> None:
        """The selected cells' own histogram, a white outline on the
        detail histogram's bins.  Adds or removes this one item only; the
        bars and the gate are left as they are."""
        import pyqtgraph as pg

        plot = self._detail_plot
        if self._sel_overlay is not None:
            try:
                plot.removeItem(self._sel_overlay)
            except Exception:  # noqa: BLE001 - already gone with a clear
                pass
            self._sel_overlay = None
        feat = getattr(self, "_current_detail_feature", None)
        edges = self._detail_edges
        if (self._sel_mask is None or edges is None or not feat
                or feat not in self._raw_data):
            return
        vals = self._rescaled_values(feat)
        if len(vals) != len(self._sel_mask):
            return
        sel = vals[self._sel_mask]
        sel = sel[np.isfinite(sel)]
        if not sel.size:
            return
        counts, _ = np.histogram(sel, bins=edges)
        item = pg.PlotDataItem(np.asarray(edges, dtype=float),
                               counts.astype(float), stepMode="center",
                               pen=pg.mkPen("#ffffff", width=1))
        plot.addItem(item)
        self._sel_overlay = item

    # ------------------------------------------------------------------
    # Selection helpers
    # ------------------------------------------------------------------

    def _select_all(self):
        self.feature_table.blockSignals(True)
        for row in range(self.feature_table.rowCount()):
            item = self.feature_table.item(row, self.COL_CHECK)
            if item and item.flags() & Qt.ItemIsUserCheckable:
                item.setCheckState(Qt.Checked)
                feat = item.data(Qt.UserRole)
                if feat:
                    self._selected_features.add(feat)
                    if feat in self._profiles:
                        self._set_sparkline_cell(row, self._profiles[feat], True)
        self.feature_table.blockSignals(False)
        self._update_selection_label()

    def _deselect_all(self):
        self.feature_table.blockSignals(True)
        for row in range(self.feature_table.rowCount()):
            item = self.feature_table.item(row, self.COL_CHECK)
            if item and item.flags() & Qt.ItemIsUserCheckable:
                item.setCheckState(Qt.Unchecked)
                feat = item.data(Qt.UserRole)
                if feat and feat in self._profiles:
                    self._set_sparkline_cell(row, self._profiles[feat], False)
        self.feature_table.blockSignals(False)
        self._selected_features.clear()
        self._update_selection_label()

    def _reset_defaults(self):
        from napari_epicycle.fusion_reconstruction.qc_features import PCA_FEATURES
        self._selected_features = set(
            f for f in PCA_FEATURES if f in self._feature_names
        )
        self.feature_table.blockSignals(True)
        for row in range(self.feature_table.rowCount()):
            item = self.feature_table.item(row, self.COL_CHECK)
            if item and item.flags() & Qt.ItemIsUserCheckable:
                feat = item.data(Qt.UserRole)
                is_sel = feat in self._selected_features
                item.setCheckState(Qt.Checked if is_sel else Qt.Unchecked)
                if feat and feat in self._profiles:
                    self._set_sparkline_cell(row, self._profiles[feat], is_sel)
        self.feature_table.blockSignals(False)
        self._update_selection_label()

    def get_selected_features(self) -> list:
        """Return the list of selected feature names."""
        return [f for f in self._feature_names if f in self._selected_features]

    def restore_selected_features(self, features: list):
        """Restore feature checkbox state from a saved list.

        Features not present in the current table are silently ignored.
        """
        valid = set(f for f in features if f in self._feature_names)
        self._selected_features = valid
        self.feature_table.blockSignals(True)
        for row in range(self.feature_table.rowCount()):
            item = self.feature_table.item(row, self.COL_CHECK)
            if item and item.flags() & Qt.ItemIsUserCheckable:
                feat = item.data(Qt.UserRole)
                is_sel = feat in self._selected_features
                item.setCheckState(Qt.Checked if is_sel else Qt.Unchecked)
                if feat and feat in self._profiles:
                    self._set_sparkline_cell(row, self._profiles[feat], is_sel)
        self.feature_table.blockSignals(False)
        self._update_selection_label()

    def restore_transforms(self, transforms: dict, *,
                           refresh_plot: bool = True):
        """Restore per-feature transform choices from a saved dict.

        Only applies transforms for features present in the current table.
        Unknown features or invalid methods are silently ignored.  Each
        changed row is recomputed (its shape, skew, bell, the selection's
        marks and its odd tag); *refresh_plot* False when the caller
        redraws the plot itself.
        """
        valid_methods = {"auto", "raw", "log", "rank"}
        changed = []
        for feat, method in transforms.items():
            if feat in self._transforms and method in valid_methods:
                if self._transforms[feat] != method:
                    changed.append(feat)
                self._transforms[feat] = method

        # Update combo box widgets in the table
        for row in range(self.feature_table.rowCount()):
            combo = self.feature_table.cellWidget(row, self.COL_XFRM)
            if combo is not None:
                feat = combo.property("feature_name")
                if feat and feat in transforms:
                    method = transforms[feat]
                    if method in valid_methods:
                        combo.blockSignals(True)
                        idx = combo.findData(method)
                        if idx >= 0:
                            combo.setCurrentIndex(idx)
                        combo.blockSignals(False)
        for feat in changed:
            row = self._row_of(feat)
            if row is not None:
                self._recompute_row(feat, row)
        self._after_rescale(changed, refresh_plot=refresh_plot)

    # ------------------------------------------------------------------
    # PCA method selection (Phase 5)
    # ------------------------------------------------------------------

    def _populate_pc_combos(self, n: int):
        """Populate the PC axis selector combos with PC1..PCn."""
        for idx, combo in enumerate((self._pc_x_combo, self._pc_y_combo)):
            combo.blockSignals(True)
            prev = combo.currentIndex()
            combo.clear()
            for i in range(n):
                combo.addItem(f"PC{i + 1}")
            if prev >= 0 and prev < n:
                combo.setCurrentIndex(prev)
            else:
                # Default: X=PC1 (0), Y=PC2 (1)
                combo.setCurrentIndex(min(idx, n - 1))
            combo.blockSignals(False)

    def show_pca_result(self, result: dict, pc_x: int = 0, pc_y: int = 1):
        """Display PCA results: the named loadings table.

        Called by the controller after PCA computation.  Every ticked
        feature is a row (no 20-feature cap), sorted by |PC1|; every PC is
        a column whose header carries its variance bar.
        """
        self._pca_result = result
        self._embeddings_stale = False
        self._pca_stale_label.hide()
        self._map_error_label.hide()
        self._pca_results_panel.setVisible(True)
        self._refresh_odd_map_line()    # whether the map stretches to it

        # The first "Start from" item names the PCA kind now stored; its
        # DATA is "PCA" or "Residual PCA", and since B3b the controller
        # reads both as the stored projection (``_eda_worker.PCA_INPUTS``).
        is_residual = "regress_cols_used" in result
        pca_label = "Residual PCA" if is_residual else "PCA"
        for combo in (self._umap_input_combo, self._tsne_input_combo,
                      self._cluster_input_combo):
            combo.blockSignals(True)
            prev = combo.currentIndex()
            combo.setItemText(0, f"{pca_label} components")
            combo.setItemData(0, pca_label)
            combo.setCurrentIndex(prev)
            combo.blockSignals(False)

        loadings = np.asarray(result["loadings"])   # (n_components, n_features)
        var_ratio = np.asarray(result["explained_variance_ratio"])
        feat_names = list(result["feature_names"])
        n_pcs = len(var_ratio)

        # Update PC axis combos
        self._populate_pc_combos(n_pcs)
        self._pc_x_combo.blockSignals(True)
        self._pc_y_combo.blockSignals(True)
        self._pc_x_combo.setCurrentIndex(min(pc_x, n_pcs - 1))
        self._pc_y_combo.setCurrentIndex(min(pc_y, n_pcs - 1))
        self._pc_x_combo.blockSignals(False)
        self._pc_y_combo.blockSignals(False)

        v12 = float(var_ratio[:2].sum()) * 100.0 if n_pcs else 0.0
        self._pca_done_label.setText(
            T.PCA_DONE.format(f=len(feat_names), v=f"{v12:.0f}"))
        excluded = self._pca_excluded_n if is_residual else 0
        self._pca_excluded_label.setText(
            T.PCA_EXCLUDED.format(k=excluded) if excluded else "")
        self._pca_excluded_label.setVisible(bool(excluded))
        self._fill_loadings_table(loadings, var_ratio, feat_names)

    def _fill_loadings_table(self, loadings, var_ratio, feat_names):
        """Every feature x every component, sorted by |PC1|."""
        table = self.loadings_table
        n_pcs = int(len(var_ratio))
        n_feat = int(loadings.shape[1]) if loadings.ndim == 2 else 0
        order = (list(np.argsort(-np.abs(loadings[0]), kind="stable"))
                 if n_feat and n_pcs else list(range(n_feat)))
        table.clear()
        table.setRowCount(n_feat)
        table.setColumnCount(1 + n_pcs)
        self._loadings_header.set_shares(var_ratio)
        mono = QFont("Consolas")
        mono.setPixelSize(10)
        for r, j in enumerate(order):
            name = QTableWidgetItem(str(feat_names[j]))
            name.setForeground(QBrush(QColor("#cccccc")))
            name.setToolTip(_get_feature_description(str(feat_names[j]))
                            or str(feat_names[j]))
            table.setItem(r, 0, name)
            for i in range(n_pcs):
                v = float(loadings[i, j])
                cell = QTableWidgetItem(T.format_number(v, signed=True))
                cell.setTextAlignment(Qt.AlignCenter)
                cell.setFont(mono)
                cell.setBackground(QBrush(loading_tint(v)))
                cell.setForeground(QBrush(QColor("#eeeeee")))
                table.setItem(r, 1 + i, cell)
        hdr = table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Interactive)
        table.resizeColumnToContents(0)
        table.setColumnWidth(0, min(170, max(118, table.columnWidth(0))))
        # a PC column fits its widest number (44 px at least)
        widest = 0
        if n_feat and n_pcs:
            fm = QFontMetrics(mono)
            widest = max(fm.horizontalAdvance(table.item(r, c).text())
                         for r in range(n_feat) for c in range(1, 1 + n_pcs))
        for i in range(n_pcs):
            hdr.setSectionResizeMode(1 + i, QHeaderView.Fixed)
            # the number, the item's padding (3 px a side) and Qt's own
            # text margins
            table.setColumnWidth(1 + i, max(44, widest + 16))
        more = n_feat > LOADINGS_VISIBLE_ROWS
        self._loadings_more_label.setText(
            T.LOADINGS_MORE.format(n=f"{n_feat:,}") if more else "")
        self._loadings_more_label.setVisible(more)
        self._fit_loadings_height()

    def _fit_loadings_height(self, *_):
        """The loadings table shows LOADINGS_VISIBLE_ROWS whole rows at
        most, and no part of the next: its height is the header, those
        rows at their real height, the sideways scroll bar when it is
        needed, and the frame."""
        table = self.loadings_table
        n = min(table.rowCount(), LOADINGS_VISIBLE_ROWS)
        rows_h = sum(table.rowHeight(r) for r in range(n))
        bar = table.horizontalScrollBar()
        scroll_h = (bar.sizeHint().height() if bar.maximum() > 0 else 0)
        table.setFixedHeight(table.horizontalHeader().height() + rows_h
                             + scroll_h + 2 * table.frameWidth())

    def _on_loadings_row_clicked(self, row: int, _col: int):
        """A loadings row colours the plot by its feature (a plain pick of
        Colour by, not the detail panel's toggle)."""
        item = self.loadings_table.item(row, 0)
        if item is None:
            return
        self.qc_plot_widget.set_colour_by(item.text())

    def loadings_rows(self) -> list:
        """The loadings table's feature names, top to bottom (for tests and
        the shots driver)."""
        return [self.loadings_table.item(r, 0).text()
                for r in range(self.loadings_table.rowCount())]

    def _on_pca_method_changed(self, method: str):
        is_residual = method == "Residual PCA"
        self._regress_out_widget.setVisible(is_residual)
        self.compute_pca_btn.setText(
            T.COMPUTE_RESIDUAL_PCA_BTN if is_residual else T.COMPUTE_PCA_BTN
        )

    def get_regress_out_features(self) -> list:
        """Return the list of checked regress-out features."""
        return [
            feat for feat, cb in self._regress_checkboxes.items()
            if cb.isChecked()
        ]

    # ------------------------------------------------------------------
    # Compute signals
    # ------------------------------------------------------------------

    def current_pca_params(self) -> Optional[dict]:
        """The params Compute PCA would send now (``None`` with fewer than
        two features) -- for the landing's staleness check (audit E1-1)."""
        n = self._pca_excluded_n
        try:
            return self._pca_params()
        finally:
            self._pca_excluded_n = n

    def _on_compute_pca(self):
        params = self._pca_params()
        if params is None:
            self._map_error_label.setText(T.PCA_TOO_FEW)
            self._map_error_label.show()
            return
        self._map_error_label.hide()
        self.compute_pca_requested.emit(params)

    def _pca_params(self) -> Optional[dict]:
        method = self._pca_method_combo.currentText()
        self._pca_excluded_n = 0
        selected = self.get_selected_features()
        # Scaling controls
        is_robust = "Robust" in self._scaling_combo.currentText()
        scaling_mode = "qc" if is_robust else "eda"
        winsorize = (
            self._winsorize_spin.value() if self._winsorize_cb.isChecked()
            else None
        )

        if method == "Residual PCA":
            regress_out = self.get_regress_out_features()
            # Auto-exclude regress-out features from PCA input (the old
            # "Note: n regress-out features auto-excluded" status line went
            # with the status line; PCA_DONE names the feature count).
            regress_set = set(regress_out)
            before = len(selected)
            selected = [f for f in selected if f not in regress_set]
            self._pca_excluded_n = before - len(selected)

        if len(selected) < 2:
            return None

        # Pass user's per-feature transform choices so PCA respects them
        transforms = {f: self._transforms.get(f, "auto") for f in selected}
        params = {
            "features": selected,
            "transforms": transforms,
            "n_components": self._n_components_spin.value(),
            "pc_x": self._pc_x_combo.currentIndex(),
            "pc_y": self._pc_y_combo.currentIndex(),
            "scaling": scaling_mode,
            "winsorize": winsorize,
        }
        if method == "Residual PCA":
            params["method"] = "residual"
            params["regress_out"] = regress_out
        else:
            params["mode"] = scaling_mode
        return params

    def _on_pc_axis_changed(self):
        """Re-emit PCA request when user changes which PCs to display."""
        if self._pca_result is None:
            return
        # Re-send with stored result to update scatter plot axes
        self._on_compute_pca()

    def _on_compute_clusters(self):
        algo = self._input_value(self._cluster_algo_combo)
        k = self._cluster_k_spin.value()
        selected = self.get_selected_features()
        transforms = {f: self._transforms.get(f, "auto") for f in selected}
        is_robust = "Robust" in self._scaling_combo.currentText()
        winsorize = (
            self._winsorize_spin.value() if self._winsorize_cb.isChecked()
            else None
        )
        self.compute_clusters_requested.emit({
            "algorithm": algo,
            "features": selected,
            "transforms": transforms,
            "scaling": "qc" if is_robust else "eda",
            "winsorize": winsorize,
            "resolution": self._cluster_resolution_spin.value(),
            "n_neighbors": self._cluster_knn_spin.value(),
            "n_clusters": k,
            "n_components": self._n_components_spin.value(),
            "min_cluster_size": k,
            "input_space": self._input_value(self._cluster_input_combo),
            "metric": self._cluster_metric_combo.currentText(),
            # Spec: Leiden / K-means / GMM take it; HDBSCAN ignores it.
            "seed": self._cluster_seed_spin.value(),
        })

    def _on_compute_umap(self):
        selected = self.get_selected_features()
        transforms = {f: self._transforms.get(f, "auto") for f in selected}
        is_robust = "Robust" in self._scaling_combo.currentText()
        winsorize = (
            self._winsorize_spin.value() if self._winsorize_cb.isChecked()
            else None
        )
        self.compute_umap_requested.emit({
            "features": selected,
            "transforms": transforms,
            "scaling": "qc" if is_robust else "eda",
            "winsorize": winsorize,
            "n_neighbors": self._umap_neighbors_spin.value(),
            "min_dist": self._umap_min_dist_spin.value(),
            "input_space": self._input_value(self._umap_input_combo),
            "pca_dims": self._n_components_spin.value(),
            "metric": self._umap_metric_combo.currentText(),
        })

    def _on_compute_tsne(self):
        selected = self.get_selected_features()
        transforms = {f: self._transforms.get(f, "auto") for f in selected}
        is_robust = "Robust" in self._scaling_combo.currentText()
        winsorize = (
            self._winsorize_spin.value() if self._winsorize_cb.isChecked()
            else None
        )
        self.compute_tsne_requested.emit({
            "features": selected,
            "transforms": transforms,
            "scaling": "qc" if is_robust else "eda",
            "winsorize": winsorize,
            "perplexity": self._tsne_perplexity_spin.value(),
            "input_space": self._input_value(self._tsne_input_combo),
            "pca_dims": self._n_components_spin.value(),
        })
