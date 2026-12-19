"""Every sentence and help line of the Step 4 EDA Workbench.

Copied VERBATIM from the accepted Workbench mockup: its
``S`` object (sentences) and its ``H`` object (one help line per control).
``tests/segmentation/test_workbench_text_parity.py`` and
``test_workbench_help_parity.py`` read both objects out of the mockup file
and hold this module to them.  Step 4's own departures (``TOTALS_STEP4``,
``WB_LOCKED``, ``STOPPING``, ``LOG_MAP_ABANDONED``, ``PCA_TABLE_CAPTION``)
are deliberate and are listed in the parity test as intended.

A sentence that has a title and a body (the empty-map sentences) keeps the
mockup's ``|`` between them; :func:`split_title` takes it apart.
"""

from __future__ import annotations


#: The line under the dock title, always.
SEE_LINE = "{n} cells · {m} selected · coloured by {c}"
#: The same line with no selection.
SEE_LINE_NONE = "{n} cells · none selected · coloured by {c}"
#: Selection card, nothing selected.
SEL_NONE = "No cells selected. Drag a lasso, click a point, click a colour in the legend, or gate a feature."
#: Selection card title.
SEL_COUNT = "{m} cells selected"
#: Selection card title, one cell.
SEL_ONE = "1 cell selected (label {id})"
#: After Mark good / Mark bad.
MARKED = "Marked {m} cells {tier}. Maps are kept."
#: After Unmark.  Step 4 says "unmarked" everywhere (audit
#: X1-6): the mockup's "unassigned" is reworded, a recorded departure.
UNMARKED = "Returned {m} cells to unmarked."
#: A mark pressed with nothing selected.
MARK_NEEDS_SEL = "Select cells first, then mark them."
#: After Undo.
UNDONE = "Undid the last mark ({m} cells)."
#: Undo with an empty history.
UNDO_EMPTY = "Nothing to undo."
#: Under the selection card.
TOTALS = "All cells: good {g} · review {r} · bad {b} · unassigned {u}"
#: After a legend colour is clicked.
CAT_PICKED = "Selected every cell in “{cat}” ({m})."
#: After a lasso is released ({count} is kind_count: "30 cells",
#: "1 nucleus", "12 objects").
LASSO_DONE = "Lasso: {count}."
#: Lasso on while the plot is a violin.
LASSO_VIOLIN = "The lasso works on maps and scatters. On a violin, click a group to select it."
#: UMAP plot before a run.
UMAP_EMPTY = "No UMAP yet.|Press Compute UMAP on the Map tab. It takes about 45 s for 3,000 cells."
#: t-SNE plot before a run.
TSNE_EMPTY = "No t-SNE yet.|Press Compute t-SNE on the Map tab. It takes about 20 s for 3,000 cells."
#: Map plot while its run is going.
MAP_BUSY_EMPTY = "Computing {map}…|The plot fills in when it is done. You can keep marking cells meanwhile."
#: Busy strip.
BUSY = "Computing {map} · about {s} s"
#: After Stop.
STOPPED = "{map} stopped. The last map is kept."
#: Map tab result line.
MAP_DONE = "{map} ready: made from {input}."
#: Map tab result line after Compute PCA.
PCA_DONE = "PCA on {f} features: PC1 and PC2 explain {v}% of the variation."
#: Map tab, amber, after a change.
PCA_STALE = "The feature list or scaling changed. Press Compute PCA to update the map."
#: Map tab, amber, after a new PCA.
MAPS_OLD = "The UMAP and t-SNE were made from the previous PCA. Compute them again to match."
#: Compute PCA with fewer than two features.
PCA_TOO_FEW = "Tick at least two features to compute a PCA."
#: A second map pressed during a run.
BUSY_ONE = "Wait for {map} to finish, or press Stop."
#: Groups tab result line.
CLUSTER_DONE = "{k} groups from {method}, seed {seed}. The same seed gives the same groups."
#: Groups tab result line, HDBSCAN.
CLUSTER_DONE_HDB = "{k} groups and {noise} unassigned cells from HDBSCAN."
#: Cluster on UMAP with no UMAP.
CLUSTER_NEEDS_UMAP = "Compute a UMAP first, or group from PCA or the features."
#: Beside the greyed seed.
SEED_OFF = "HDBSCAN has no random start, so it needs no seed."
#: Colour by Group before a run (item text).
NO_GROUPS = "Press Cluster on the Groups tab to colour by group."
#: Under the feature table.
FEAT_COUNT = "{k} of {n} features used for the maps"
#: After a gate drag ({kind} is the kind word for {m}: "cells", "nucleus").
GATE_LINE = "Gate: {m} {kind} with {feat} between {a} and {b}."
#: Feature detail.
BELL_YES = "Bell-shaped: skew {s}, tail weight {k}."
#: Feature detail.
BELL_NO = "Not bell-shaped: skew {s}, tail weight {k}. Auto rescale picks {x}."
#: Feature detail, dim.
SHAPIRO = "Shapiro–Wilk p = {p}. With thousands of cells this test says “not normal” for almost any feature, so the Bell column uses skew and tail weight instead."
#: Viewer caption, sync on.
SYNC_ON = "The viewer uses the plot’s colours."
#: Viewer caption, sync off.
SYNC_OFF = "The viewer keeps napari’s own label colours."
#: Violin axes row.
VIOLIN_GROUPS = "{feat} by {by}"
#: Axes row on UMAP / t-SNE.
MAP_AXES = "{map} 1 vs {map} 2 · made from {input}"

# --- Step 4's own sentences ---

#: Under the selection card, Step 4's words (no review tier; 'unmarked').
TOTALS_STEP4 = "All cells: good {g} · bad {b} · unmarked {u}"
#: The selection card's message line while a Step 4 job other than a map runs.
WB_LOCKED = "A Step 4 job is running ({job}). Marking and maps wait until it ends."
#: B2 R1-6: the dock's window title (= the controller's dock name).
WB_WINDOW_TITLE = "EDA Workbench"
#: B2 R1-6: the feature detail panel's numbers line (``{xfrm}`` is
#: " (method)" or "").
WB_DETAIL_STATS = ("n={n}  mean={mean:.2f}  median={median:.2f}  "
                   "std={std:.2f}  min={min:.2f}  max={max:.2f}  "
                   "IQR={iqr:.2f}  skew={skew:.2f}  kurt={kurtosis:.2f}"
                   "{xfrm}")
#: B2 UI re-audit MED-1: the Features tab's words that were literals.
WB_NO_DESCRIPTION = "No description available."
WB_SKEW_TIP = "Fisher's skewness: {v:.3f}"
WB_SKEW_TIP_NONE = "Insufficient data"
WB_NORM_TIP_NONE = "Insufficient data for normality test"
WB_NORM_TIP_NORMAL = "{test}: p = {p:.4f} (can't reject normality)"
WB_NORM_TIP_NON = "{test}: p = {p:.4f} (significantly non-normal)"
WB_NORM_TEST_SHAPIRO = "Shapiro-Wilk"
WB_NORM_TEST_DAGOSTINO = "D'Agostino-Pearson"
COMPUTE_PCA_BTN = "Compute PCA"
COMPUTE_RESIDUAL_PCA_BTN = "Compute Residual PCA"
#: B2 K7: the Workbench shown outside Step 4 (napari's Window menu).
WB_STEP_INACTIVE = "Step 4 is not open. Go back to Step 4 to mark cells."
#: v2.12 audit LOW-2: a Workbench rebuilt after napari's X, when the closed
#: one held maps or ticks that were never saved (the card's message line).
WB_REBUILT_FROM_SAVED = ("Reopened as last saved; maps made since the last "
                         "Save were not kept.")
#: The busy strip after Stop, until the orphaned fit ends.
STOPPING = "Stopping {map}… a new map can start when it has."
#: The log line when a change of the cells stops a running map.
LOG_MAP_ABANDONED = "{map} was stopped because the cells changed."
#: Under the loadings table when it holds more rows than it shows.
LOADINGS_MORE = "{n} features · scroll for more"
#: Under the PCA loadings table.
PCA_TABLE_CAPTION = (
    "Every ticked feature against every component, sorted by PC1. Green "
    "pushes a cell up the component, red down; the bar over each column is "
    "its share of the variation."
)

# --- B3b: words the behaviour needs beyond the tables ---

#: One chip of the selection card (a coloured dot, the tier, its count).
CHIP_HTML = ('<span style="color:{colour};">&#9679;</span>&nbsp;{tier} '
             '<b style="color:#dddddd;">{n}</b>')
CHIP_SEP = " &nbsp;&nbsp; "
#: One swatch of the clickable Groups legend.
GROUP_SWATCH_HTML = ('<a href="group://{cid}" style="color:rgb({r},{g},{b});'
                     ' text-decoration:none;">&#9679;</a>&nbsp;'
                     '<a href="group://{cid}" style="color:#dddddd;'
                     ' text-decoration:none;">{word}</a> '
                     '<span style="color:#888888;">{n}</span>')
#: What a map was made from (MAP_DONE / MAP_AXES ``{input}``), the
#: mockup's words.
INPUT_PCA = "PCA ({n} components)"
INPUT_RESIDUAL_PCA = "residual PCA ({n} components)"
INPUT_FEATURES = "the rescaled features"
INPUT_UMAP = "the UMAP"
#: The map words of BUSY / STOPPED / BUSY_ONE / MAP_BUSY_EMPTY.
MAP_WORDS = {"pca": "PCA", "umap": "UMAP", "tsne": "t-SNE",
             "cluster": "Groups"}
#: The method words of CLUSTER_DONE.
CLUSTER_METHOD_WORDS = {"leiden": "Leiden", "hdbscan": "HDBSCAN",
                        "kmeans": "K-means", "gmm": "GMM"}
#: A map whose computation raised (the log carries the reason).
MAP_FAILED = "{map} could not be computed. The log has the reason."
#: A map run with too few cells to lay out.
MAP_TOO_FEW_CELLS = "{map} needs at least 3 cells."
#: The words WB_LOCKED names a running Step 4 job by.
LOCK_JOB_WORDS = {
    "_predict_running": "Predict", "_reconstruct_running": "Reconstruct",
    "_load_in_flight": "Load", "_preview_in_flight": "Load",
    "_measure_running": "Measure", "_smooth_running": "Smooth",
    "_save_in_flight": "Save", "_export_running": "Export",
    "_mesh_running": "Export",
    "_migrate_running": "Copy",
    "_delete_running": "Delete",
}
#: The singulars the mockup's table leaves out (shots: "Marked 1 cells").
MARKED_ONE = "Marked 1 cell {tier}. Maps are kept."
UNMARKED_ONE = "Returned 1 cell to unmarked."
UNDONE_ONE = "Undid the last mark (1 cell)."
#: BUSY on the first UMAP of a session (numba compiles; audit X1-5).
BUSY_WARMUP = ("Computing {map} · warming up, the first map of a session "
               "can take a minute")
#: BUSY when the estimate is under 5 s.
BUSY_FEW = "Computing {map} · a few seconds"
#: The legend's words (passed to the plot through ``texts=``, LOW-3).
UNMARKED_WORD = "unmarked"
GROUP_WORD = "G{n}"
NOISE_WORD = "noise"
#: MAP_DONE when the landed map did not take the plot (re-audit LOW-5).
MAP_DONE_PICK = ("{map} ready: made from {input}. Pick {map} in the plot "
                 "type to see it.")
#: A map from the features with no feature ticked (audit E1-4).
MAP_NEEDS_FEATURES = "Tick at least one feature to compute {map} from the features."
#: The seconds BUSY quotes for 3,000 cells (the mockup's figures;
#: scaled linearly by the cell count, rounded to 5 s).
BUSY_SECONDS_3000 = {"umap": 45, "tsne": 20, "pca": 5, "cluster": 5}


def busy_text(kind: str, n_cells: int, rate=None, warmed=False) -> str:
    """The busy strip's line (audit X1-5): the first UMAP of a session
    says BUSY_WARMUP (numba compiles, no number is honest); that run's
    time is never a rate (re-audit MED-1).  Later runs use the last
    measured seconds per cell for that kind, else the mockup's 3,000-cell
    figure scaled; under 5 s, BUSY_FEW."""
    word = MAP_WORDS.get(kind, kind)
    if rate is None:
        if kind == "umap" and not warmed:
            return BUSY_WARMUP.format(map=word)
        raw = BUSY_SECONDS_3000.get(kind, 5) * max(0, int(n_cells)) / 3000.0
    else:
        raw = float(rate) * max(0, int(n_cells))
    if raw < 5:
        return BUSY_FEW.format(map=word)
    return BUSY.format(map=word, s=int(5 * round(raw / 5.0)))


def busy_seconds(kind: str, n_cells: int) -> int:
    """BUSY's ``{s}``: the 3,000-cell figure scaled by the cell count,
    rounded to 5 s, at least 5 s."""
    base = BUSY_SECONDS_3000.get(kind, 5)
    raw = base * max(0, int(n_cells)) / 3000.0
    return max(5, int(5 * round(raw / 5.0)))


# --- Words the mockup draws as plain labels (headings, tabs, buttons) ---

TAB_FEATURES = "Features"
TAB_MAP = "Map"
TAB_GROUPS = "Groups"
FEATURES_TITLE = "Features for the maps"
FEATURES_DESC = ("Ticked features feed PCA, UMAP, t-SNE and grouping. "
                 "Click a row for its histogram.")
PCA_RESULTS_TITLE = "PCA results"
MAP_PCA_TITLE = "PCA"
MAP_PCA_DESC = "the map every other map starts from"
MAP_UMAP_TITLE = "UMAP"
MAP_UMAP_DESC = "about 45 s for 3,000 cells"
MAP_TSNE_TITLE = "t-SNE"
MAP_TSNE_DESC = "about 20 s for 3,000 cells"
GROUPS_TITLE = "Find groups"
GROUPS_DESC = "colours the cells by group; marks are not changed"
GROUPS_LEGEND_HINT = "Click a group to select it."
COLOURS_IN_VIEWER = "Colours in viewer"
CATEGORY_HEADER = "▾ {cat}  {on} of {n} used"
CHANNEL_GROUP = "{channel} channel"
#: A folded category header (the caret turns; addition, W1-3).
CATEGORY_HEADER_SHUT = "▸ {cat}  {on} of {n} used"
#: A category header's tooltip (addition, W1-3).
CATEGORY_HEADER_TIP = ("Click to fold or unfold this group. Ctrl+click to "
                       "tick or untick every feature in it.")
#: One line under PCA_DONE after a residual PCA (addition, W1-12).
PCA_EXCLUDED = "{k} regress-out features were left out of the PCA input."
#: The feature table's column headers (owner: Bell).
FEATURE_COLUMNS = ("", "Feature", "Shape", "Skew", "Bell", "Rescale")


#: One help line per control, verbatim from the mockup's ``H`` table.
WORKBENCH_HELP_LINES = {
    "Plot type": "Choose how to lay out the cells: two features, the PCA map, the UMAP or t-SNE map, or a violin per group.",
    "Lasso": "Drag a loop around cells to select them. Click without dragging to select one cell. Ctrl+drag adds cells; Alt+drag (or Ctrl+Shift+drag) removes them.",
    "Density": "Draw contour lines where cells are packed densely.",
    "Removed": "Show cells removed in earlier edits as hollow grey points. They cannot be selected.",
    "Colour by": "Colour the points by a tier, a group, border cells or any measured feature.",
    "Scale": "How feature values map to colours: Linear, Log, or Rank (even spread, the default).",
    "Colours": "The colour scale used for a feature.",
    "Colours in viewer": "Paint the cells in the napari viewer with the same colours as the plot.",
    "Mark good": "Mark every selected cell good. Maps and groups are kept.",
    "Mark bad": "Mark every selected cell bad. Maps and groups are kept.",
    "Unmark": "Return the selected cells to unmarked.",
    "Undo": "Take back the last mark.",
    "Clear": "Deselect all cells. Marks are not changed.",
    "Shape": ("A small histogram of the feature after its rescale; border "
              "cells are left out."),
    "Skew": "How lopsided the values are. Arrow up-right: a long tail of large values; down-right: a long tail of small values.",
    "Bell": "Filled dot: the values look bell-shaped (small skew and ordinary tails).",
    "Rescale": "How the values are transformed before PCA, UMAP and grouping. Auto uses log for a long right tail and none for bounded or symmetric features.",
    "Auto rescale": "Set every feature’s rescale by the skew rule: log for right-skewed, none for bounded or symmetric.",
    "Defaults": "Tick the default feature set and set every rescale back to auto.",
    "Gate": "Drag a range on the histogram to select the cells whose value falls inside it.",
    "Colour plot by this": "Colour the plot by this feature.",
    "Method (Map)": "PCA, or residual PCA, which first removes the effect of cell size from every feature.",
    "Components": "How many principal components to keep. UMAP, t-SNE and grouping start from these.",
    "Scaling": "Standard centres on the mean and divides by the spread; robust uses the median and MAD and is less pulled by outliers.",
    "Clip extremes": "Cap values more than this many spreads from the centre before PCA (winsorize).",
    "Neighbours": "How many nearby cells UMAP looks at. Larger values show broader structure.",
    "Spacing": "How tightly UMAP packs similar cells (min_dist). Smaller values give tighter clumps.",
    "Start from": "Compute from the PCA components or straight from the rescaled features.",
    "Distance": "How the difference between two cells is measured.",
    "Perplexity": "Roughly how many neighbours t-SNE balances for each cell.",
    "Method (Groups)": "Leiden finds communities in a neighbour graph; HDBSCAN finds dense clumps and leaves stragglers unassigned; K-means and GMM split into a set number of groups.",
    "Resolution": "Leiden only. Higher values give more, smaller groups.",
    "Number of groups": "K-means and GMM only.",
    "Smallest group": "HDBSCAN only. Clumps smaller than this are left unassigned.",
    "Seed": "The random start. The same seed and settings always give the same groups.",
    "Divider": "Drag up or down to give the plot or the tabs more room. Double-click to reset.",
}


def split_title(sentence: str) -> tuple[str, str]:
    """``"Title|Body"`` -> ``("Title", "Body")``; no ``|`` -> ``(sentence, "")``."""
    title, _, body = sentence.partition("|")
    return title, body


#: Owner: a feature is bell-shaped when |skew| < 0.5 and
#: |excess kurtosis| < 1.
BELL_MAX_ABS_SKEW = 0.5
BELL_MAX_ABS_KURT = 1.0


def is_bell(skew, kurt) -> bool:
    """The Bell column's rule; NaN is never bell-shaped."""
    try:
        s, k = float(skew), float(kurt)
    except (TypeError, ValueError):
        return False
    if s != s or k != k:  # NaN
        return False
    return abs(s) < BELL_MAX_ABS_SKEW and abs(k) < BELL_MAX_ABS_KURT


# ---- The plot: hover read-out, lasso add / remove, Rescaled axes, Save plot ----
# (sentences of the plot-side additions go here, in this block only)
#: A violin whose feature has no value on any active cell.
VIOLIN_NO_VALUES = ("No values for {feat} on this stack.|Pick another "
                    "feature next to Feature.")
#: The tooltip of the dot under the mouse: the label, its mark and its
#: group; the two axes; the feature the plot is coloured by.  A line with
#: nothing to say (no group, no feature colour) is left out.
TIP_DOT_HEAD = "label {id} · {mark} · {group}"
TIP_DOT_HEAD_NO_GROUP = "label {id} · {mark}"
TIP_DOT_AXES = "{x_name} {x} · {y_name} {y}"
TIP_DOT_COLOUR = "{colour_name} {c}"
#: The card after a Ctrl+drag (labels added) or an Alt+drag (labels
#: removed); {count} as in LASSO_DONE.
LASSO_ADDED = "Lasso: {count} ({k} added)."
LASSO_REMOVED = "Lasso: {count} ({k} removed)."
#: The plot toolbar's toggle that draws each axis in its feature's rescale.
RESCALED_BTN = "Rescaled"
RESCALED_TIP = ("Draw each axis in its feature's rescale from the Features "
                "tab (log, square root, rank…). Log and square-root axes "
                "keep their ticks in the feature's own units. Scatter plots "
                "only: the maps and the violin draw as before.")
#: Each rescale's word after an axis title (none for no rescale).
AXIS_SCALE_WORD = {"log": "(log scale)", "sqrt": "(square-root scale)",
                   "rank": "(rank, 0 to 1)", "zscore": "(z-score)",
                   "winsorize": "(clip ends)"}
#: The see-line's button that writes the plot to a picture file.
SAVE_PLOT_BTN = "Save plot…"
SAVE_PLOT_TIP = ("Save the plot as a PNG or SVG picture, at twice its size "
                 "on screen, with two lines under it: the stack, the plot, "
                 "what its axes show and the counts, then the date, the "
                 "colouring and the marks.")
#: The save dialog's title and its two file kinds.
SAVE_PLOT_TITLE = "Save plot"
SAVE_PLOT_FILTER = "PNG picture (*.png);;SVG drawing (*.svg)"
#: The first line under a saved plot ({axes}: SAVE_AXES_* below).
SAVE_FOOTER = ("{stack} · {plot} · {axes} · {n} {kind}, {m} selected · "
               "EpiCycle {version}")
#: The same line when the stack has no name.
SAVE_FOOTER_NO_STACK = ("{plot} · {axes} · {n} {kind}, {m} selected · "
                        "EpiCycle {version}")
#: The second line: when it was saved (local time), the colouring and the
#: marks of the plotted labels ({marks}: SAVE_MARKS).
SAVE_FOOTER_DATE = "Saved {date} · coloured by {colour} · {marks}"
#: What a Scatter's axes show.
SAVE_AXES_XY = "x: {x} · y: {y}"
#: A map's two axes, by their titles ("PC 1 · PC 2").
SAVE_AXES_MAP = "{x} · {y}"
#: A violin's one feature.
SAVE_AXES_ONE = "{x}"
#: After the axes when Rescaled is on.
SAVE_AXES_RESCALED = "rescaled axes"
#: The marks of the plotted labels.
SAVE_MARKS = "good {g} · bad {b} · unmarked {u}"
#: The card after a save.
SAVE_PLOT_DONE = "Saved {name}."
#: A save that could not write its file, with the reason in plain words.
SAVE_PLOT_FAILED = "Could not save the plot: {reason}."
SAVE_REASON_NO_FOLDER = "the folder {folder} is not there"
SAVE_REASON_DENIED = ("the folder {folder} cannot be written to, or the "
                      "file is open in another program")
SAVE_REASON_OTHER = "the file could not be written in {folder}"


# ---- The Features tab: find box, folds, keys, the selection in the shapes, units ----
# (sentences of the Features-tab additions go here, in this block only)
#: The find box's placeholder, above the feature table.
FIND_PLACEHOLDER = "Find a feature"
#: Beside the find box while it holds text: the feature rows shown.
FIND_COUNT = "{k} of {n} match"
#: Under the find box when nothing matches.
FIND_NONE = "No feature matches “{text}”."
#: The find box's tooltip.
FIND_TIP = ("Show only the features whose name or description holds these "
            "letters. Esc clears it. Ticks and rescales are not changed.")
#: The tick box in a group's header.
GROUP_BOX_TIP = ("Tick or untick every feature in this group (only the ones "
                 "shown while a find is on).")
#: The two links beside the find box.
FOLD_ALL_WORD = "Fold all"
OPEN_ALL_WORD = "Open all"
FOLD_LINKS = f"{FOLD_ALL_WORD} · {OPEN_ALL_WORD}"
#: The same two words as links (``fold://`` and ``open://``), in the
#: dock's link colour ``{link}`` with a dim dot ``{dim}``.
FOLD_LINKS_HTML = ('<a href="fold://" style="color:{link}; '
                   'text-decoration:none;">{fold}</a>'
                   ' <span style="color:{dim};">·</span> '
                   '<a href="open://" style="color:{link}; '
                   'text-decoration:none;">{open}</a>')
#: The links' tooltip.
FOLD_LINKS_TIP = ("Fold or open every group of the table. The folds are kept "
                  "with the maps the next time they are saved.")
#: The feature table's tooltip: its keys.
KEYS_TIP = ("↑ ↓ step through the features and show each one below "
            "(a step clears the gate's selection, as a click does); Space "
            "ticks the feature; Enter colours the plot by it.")
#: Above the feature table while labels are selected (``{kind}`` is the
#: segmentation's word, "cells" or "nuclei"; "objects" when it has none).
SELECTION_KEY = ("White: where the selected {kind} sit ({k} of the {m} "
                 "selected {kind} are in the shapes; border {kind} are left "
                 "out).")
#: The same with one selected label that is in the shapes (``{one}`` is
#: the kind word for one: "cell", "nucleus").
SELECTION_KEY_ONE = "White: where the one selected {one} sits."
#: The same with one selected label, a border one.
SELECTION_KEY_ONE_OUT = ("The one selected {one} is a border {one}, left "
                         "out of the shapes.")
#: After a gate drag on a log or square-root feature: the bounds in the
#: feature's own values (``{unit}`` is " " + the unit word, or "").
GATE_LINE_UNITS = ("Gate: {m} {kind} with {feat} between {a} and {b}{unit} "
                   "({method} {la} to {lb}).")
#: Under the detail numbers of a log or square-root feature: the same
#: values in the feature's own unit.
DETAIL_RAW_LINE = ("In {unit}: median {median}, middle half {q1} to {q3}, "
                   "from {lo} to {hi}.")
#: The same for a feature without a unit word.
DETAIL_RAW_LINE_NO_UNIT = ("As measured: median {median}, middle half {q1} "
                           "to {q3}, from {lo} to {hi}.")
#: A stored unit's word on screen (any other stored unit says none).
UNIT_WORDS = {"um3": "µm³", "um2": "µm²", "um": "µm", "voxel3": "voxels",
              "voxel2": "voxels²", "voxel": "voxels"}
#: After a feature's name (amber) when one or more of its values sit far
#: outside the rest.
ODD_TAG_ONE = " · 1 odd value"
ODD_TAG = " · {n} odd values"
#: The tag's tooltip, under the feature's name and description: the
#: feature's numbers ({measured}: "692 cells"; {missing}: a count).
ODD_TIP_NUMBERS = ("median {median} · middle half {q1} to {q3} · "
                   "{measured}, {missing} missing")
#: After ODD_TIP when the table has the label's size ({size}: "19 voxels").
ODD_TIP_SIZE = "Label {id} is {size}{thin}."
#: Inside ODD_TIP_SIZE when the label is flat in one direction (its
#: fitted ellipsoid has no thickness).
ODD_TIP_THIN = ", one voxel thin"
#: The tag's tooltip: the value, why it is odd, what to do.
ODD_TIP = ("{feat} is {value} for label {id}, where the middle half of "
           "{kind} is {q1} to {q3}. A value this far out usually means a "
           "broken fit on a tiny or thread-like label, not a real {one}. "
           "Two ways on: on the Map tab, tick “at ±” on the Clip extremes "
           "row so it cannot stretch the map, then press Compute PCA "
           "again; or find label {id} in the viewer and fix or remove it.")
#: Added to the tooltip when more than one value is odd.
ODD_TIP_MORE = ("{n} values of {feat} are this far out; the farthest are "
                "labels {ids}.")
#: The first group of the feature table: the pinned features, each one
#: listed again here (it keeps its row in its own group too).
PINNED_GROUP = "★ Pinned"
#: The star at the right of a feature's name: pinned, and (on hover) not.
PIN_ON = "★"
PIN_OFF = "☆"
#: The star's tooltip.
PIN_TIP = ("Click to pin this feature: it is listed again in ★ Pinned, at "
           "the top of the table, for every stack of this workspace. Click "
           "★ to unpin it. Its own group keeps it either way.")
#: A pinned feature this stack's table does not hold (greyed, no tick box).
PIN_ABSENT_TIP = "not measured on this stack"
#: In the log when the pins could not be written (the state file is
#: read-only for now): the pin shows, but is not kept.
PIN_UNSAVED = ("The pinned features changed on screen only: the change "
               "stays unsaved, as Step 4 cannot write its state file now.")


# ---- The Cells tab, the Map tab's layout, Go to, what stands out ----
# (sentences of the Cells-tab / Map-tab / card additions go here, in this block only)

#: The one-of form of the kind words the dock knows; any other word loses
#: a closing "s" ("spheroids" -> "spheroid"), else stays as it is.  A
#: segmentation with no kind word reads "objects".
KIND_ONE = {"cells": "cell", "nuclei": "nucleus", "objects": "object"}


def kind_one(kind: str) -> str:
    """The kind word for one object: "cell", "nucleus", a free word less
    its closing "s"."""
    w = str(kind or "").strip() or "objects"
    if w.lower() in KIND_ONE:
        one = KIND_ONE[w.lower()]
        return one[:1].upper() + one[1:] if w[:1].isupper() else one
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def kind_count(n: int, kind: str) -> str:
    """"1 cell", "1,234 cells", "1 nucleus", "30 nuclei"."""
    n = int(n)
    return (f"1 {kind_one(kind)}" if n == 1
            else f"{n:,} {str(kind or '').strip() or 'objects'}")


def format_number(value, signed: bool = False) -> str:
    """A measured number as the dock writes it: at least three significant
    figures and never an exponent for a large value.  From 100 up, the
    whole number with thousands separators ("35,920", "17,436,134");
    below, three significant figures ("12.3", "0.531", "0.00412").
    ``signed`` writes "+" before a positive value.  NaN / inf read "—"."""
    import math

    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "—"
    sign = "+" if signed and v > 0 else ""
    if abs(v) >= 99.95:
        return f"{sign}{v:,.0f}"
    if v == 0:
        return "0"
    return f"{sign}{v:.3g}"


#: The other compared objects, by count.
CELLS_OTHERS = "{n} others"
CELLS_OTHERS_ONE = "1 other"
#: The Cells tab's head line: the selection against the rest ({count}
#: is kind_count: "30 cells", "1 nucleus").
CELLS_HEAD = "{count} selected, against {others}."
#: The same when some selected ones are left out of the comparison
#: (border ones: they are measured, not compared).
CELLS_HEAD_COMPARED = ("{count} selected ({k} of them compared), "
                       "against {others}.")
#: The Cells tab with nothing selected.
CELLS_NONE = ("Select {kind} on the plot (a lasso, a click, a legend colour "
              "or a gate) to see here what sets them apart.")
#: The Cells tab with 1-9 selected, all of them compared.
CELLS_FEW = "{count} selected: too few to compare; the table below lists them."
#: The Cells tab when fewer than 10 are compared because the others are
#: border ones.
CELLS_FEW_BORDER = ("{count} selected; {k} of them are compared (border "
                    "{kind} are left out).")
CELLS_FEW_BORDER_ONE = ("{count} selected; one of them is compared (border "
                        "{kind} are left out).")
CELLS_FEW_BORDER_NONE = ("{count} selected; none of them are compared "
                         "(border {kind} are left out).")
#: The Cells tab while the comparison runs.
CELLS_RANKING = "Comparing {count} with the others…"
#: The Cells tab when no feature has enough values on both sides.
CELLS_NO_DIFF = "No feature has enough values on both sides to compare."
#: The head line once a pick from this tab changed the selection: the page
#: still shows the comparison it was built from.
CELLS_BUILT_FROM = "Built from your selection of {count}; {p} of them picked."
CELLS_BUILT_FROM_ONE = ("Built from your selection of {count}; one of them "
                        "picked.")
#: The same when the pick is of others near them (Similar).
CELLS_BUILT_FROM_NEAR = ("Built from your selection of {count}; {p} {kind} "
                         "near them picked.")
CELLS_BUILT_FROM_NEAR_ONE = ("Built from your selection of {count}; one "
                             "{kind_one} near them picked.")
#: The link that selects the compared set again.
CELLS_BACK = "Back to all {m}"
#: The comparison table's title.
CELLS_DIFF_TITLE = "What sets them apart"
#: The comparison table's tooltip (title and table).
CELLS_DIFF_TIP = ("Difference is Cliff's delta: how often a selected "
                  "{kind_one} is higher than another one, minus how often "
                  "it is lower, from −1 (always lower) to +1 (always "
                  "higher). Median, selected and Median, others are the "
                  "middle values of each side. Every measured feature is "
                  "compared, ticked or not, with border {kind} left out on "
                  "both sides; a feature needs at least 10 values on each "
                  "side. Twelve rows at most, the largest differences "
                  "first.")
#: The comparison table's columns, and what each holds.
CELLS_COLS = ("Feature", "Difference", "Median, selected", "Median, others")
CELLS_COL_TIPS = (
    "The measured feature.",
    "Cliff's delta: how often a selected {kind_one} is higher than another "
    "one, minus how often it is lower (−1 to +1).",
    "The median of the selected {kind} (border ones left out).",
    "The median of the other compared {kind} (border ones left out).")
#: The line of picks: Typical · Similar (◀ ▶ are two buttons after it).
CELLS_PICKS = "{typical} · {similar}"
CELLS_PICK_TYPICAL = "Typical {k}"
CELLS_PICK_SIMILAR = "Similar {k}"
CELLS_PICK_PREV = "◀"
CELLS_PICK_NEXT = "▶"
#: The picks' tooltip with a current PCA.
CELLS_PICKS_TIP = ("Typical: the selected {kind} nearest the selection's "
                   "centre in the PCA. Similar: the unselected {kind} "
                   "nearest it. A click on either selects those {kind} in "
                   "the plot and the tissue.")
#: The picks' tooltip without a PCA.
CELLS_PICKS_NO_PCA = ("Typical and Similar need a PCA: press Compute PCA on "
                      "the Map tab.")
#: The picks' tooltip with a PCA older than the ticks or the settings.
CELLS_PICKS_STALE_PCA = ("Typical and Similar need a current PCA: the ticks "
                         "or the settings changed since the last one; press "
                         "Compute PCA on the Map tab.")
#: Appended to every picks tooltip: what the arrows do.
CELLS_PICKS_STEP_TIP = ("◀ ▶ step through that list, or the table below in "
                        "its current order, one {kind_one} at a time: it is "
                        "selected and the view moves to it.")
#: Under the picks while stepping through a list.
CELLS_FOCUS = "{i} of {n}: label {id}"
#: The selection table's first three columns.
CELLS_TABLE_COLS = ("Label", "Mark", "Group")
#: Over the selection table ({count}: "58 cells").
CELLS_TABLE_TITLE = "The {count}"
#: The same, for one.
CELLS_TABLE_TITLE_ONE = "The one {kind_one}"
#: Under the comparison table: what the bars' two colours say.
CELLS_DIFF_KEY = "Green: higher in the selection · Amber: lower"
#: The card's lasso line once the comparison landed ({note}: the lasso
#: line's own " (10 added)" / " (10 removed)", or nothing).
LASSO_STANDS_OUT = "Lasso: {count}{note}. They stand out by {what}. More…"
#: The pieces of {what}.
STANDS_HIGHER = "a higher {names}"
STANDS_LOWER = "a lower {names}"
STANDS_AND = " and "
STANDS_SEP = ", "
#: The link word at the end of LASSO_STANDS_OUT.
STANDS_MORE = "More…"
#: The card's Go to button.
GOTO_BTN = "◎ Go to"
#: Its tooltip.
GOTO_TIP = ("Move the viewer to the selected {kind}: the slice and the view "
            "centre go to their middle; the zoom stays.")
#: The Map tab, amber, when a ticked feature holds values far outside the
#: rest ({link} is ODD_MAP_LINK).
#: ({stretch} is ODD_MAP_STRETCH* when an odd label's PC 1 or PC 2 score
#: is itself far out, else nothing.)
ODD_MAP = ("{feat} has {n} odd values{stretch}. Tick "
           "“at ±” in Clip extremes above (10 by default; 5 clips harder), "
           "or untick the feature. {link}")
ODD_MAP_ONE = ("{feat} has one odd value{stretch}. Tick "
               "“at ±” in Clip extremes above (10 by default; 5 clips "
               "harder), or untick the feature. {link}")
#: Inside ODD_MAP / ODD_MAP_ONE when the map does stretch to the label.
ODD_MAP_STRETCH = ", and the map stretches to fit them"
ODD_MAP_STRETCH_ONE = ", and the map stretches to fit it"
#: The link of ODD_MAP: the first odd label.
ODD_MAP_LINK = "Select label {id}"
