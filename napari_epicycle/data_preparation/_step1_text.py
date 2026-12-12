"""Step 1 (Project Setup): every sentence the page shows.

Qt-free.  Each user-visible sentence of Step 1 -- status lines, tooltips,
help lines, the voxel lines, the empty-list lines, the progress labels, the
capture view's words and the large-data settings window's words -- is a
named constant here, so ``ui.py`` / ``controller.py`` / ``_capture_widget.py``
/ ``_largedata_config_dialog.py`` show it and the ``step1_*.md`` guides
quote it (``tests/data_preparation/test_step1_guide_parity.py``).

A constant with ``{placeholders}`` is filled with ``str.format`` where it is
shown; a guide quotes it with the placeholder filled ("2 patch(es)").

A control's word is kept without its glyph ("Box mode", the button shows
"📦 Box mode"), so a help card bolds the word the reader looks for.
"""
from __future__ import annotations

# ── The preprocessing steps' names ───────────────────────────────────
#: the page's name of a recipe step, by its registry key, where it differs
#: from the registry's own label.  "background" always runs a white top-hat
#: (the image minus its grey opening by a ball), never a rolling ball; one
#: name, "Even out depth brightness", stands for the bleach step in the
#: menu, on the chip, in the progress line and in the preview's notes.
OP_LABELS = {
    "background": "White top-hat (remove haze)",
    "bleach": "Even out depth brightness",
}

#: a recipe chip's word for a parameter, by the parameter's code key (the
#: key stays the step's stored name; only the label changes)
PARAM_LABELS = {
    "sigma": "blur σ",
    "kernel": "kernel size",
    "on_non_decreasing": "monotone",
}


def op_label(key: str, fallback: str = "") -> str:
    """The page's name of the recipe step *key* (the registry's label as
    *fallback*, else the key)."""
    return OP_LABELS.get(str(key), fallback or str(key))


def param_label(name: str) -> str:
    """The chip's word for the parameter *name* (the name itself when it is
    already a plain word: radius, clip, model)."""
    return PARAM_LABELS.get(str(name), str(name))


#: the progress line's words for each step of a whole-volume run, by key
#: (an unknown key shows itself)
PROGRESS_OP_LABELS = {
    "normalize": "Normalizing",
    "gaussian": "Smoothing (Gaussian)",
    "background": "Removing background",
    "clahe": "Boosting contrast (CLAHE)",
    "bleach": "Evening out depth brightness",
    "geometry": "Resizing",
}

# ── ① Session ────────────────────────────────────────────────────────
#: under the Sources list while no source is registered (+ Add is the
#: visible button; Browse is hidden)
SOURCES_EMPTY = "No sources yet — press + Add and pick a folder of TIFFs."

# ── ③ Draw & Extract ─────────────────────────────────────────────────
#: the line under the Draw & ROIs header (a patch is written to disk at
#: Extract checked; there is no later export)
DRAW_DESC = ("Draw boxes, tick the ones to keep, then Extract checked: each "
             "patch is written to the workspace at once.")
#: the box list's empty line, and the refusal of Extract checked with no box
BOXES_EMPTY = ("No boxes yet — turn on Box mode, then Add box or "
               "Click-to-place.")

# ── ④ Review & Library ───────────────────────────────────────────────
#: a library row's camera button (the capture view renders; it saves nothing)
CAPTURE_OPEN_TIP = "Open this patch in the capture view"
#: the same button while that patch's capture view is open
CAPTURE_IS_OPEN_TIP = "Capture view is OPEN for this patch"

# ── ② Preprocess: the preview's notes ────────────────────────────────
#: the preview's note when the region is one slice deep (the step does
#: nothing there but runs on the whole volume); {not_previewable} is
#: PREVIEW_NOT_PREVIEWABLE
PREVIEW_BLEACH_ONE_SLICE = (
    "Even out depth brightness needs more than one slice, so it does nothing "
    "on this region — but it IS applied to the whole volume: "
    "{not_previewable}.")
#: the note when the region holds fewer slices than the stack
PREVIEW_BLEACH_FEWER_SLICES = (
    "Even out depth brightness is measured across the slices it can see "
    "— {crop_z} here, {full_z} in the whole stack — so the "
    "correction differs: {not_previewable}.")


# ══════════════════════════════════════════════════════════════════════
# The panel (ui.py)
# ══════════════════════════════════════════════════════════════════════

# ── __init__ ────────────────────────────────────────────────────
#: tooltip of `select_all_check`
SELECT_ALL_CHECK_TIP = "Tick or untick every box"

# ── _make_row_swatch ────────────────────────────────────────────
#: tooltip
ROW_SWATCH_TIP = "Box colour + style for this patch"

# ── _make_row ───────────────────────────────────────────────────
#: tooltip
ROW_TICK_TIP_HEAD = "Include this box in the next "
#: tooltip
ROW_CAPTURED_TIP = "captured — already on disk, nothing to commit"

# ── _make_row_eye ───────────────────────────────────────────────
#: tooltip
ROW_EYE_HIDE_TIP = "Hide this patch's location box"
#: tooltip
ROW_EYE_SHOW_TIP = "Show where this patch sits in the source volume"

# ── _make_patch_row_actions ─────────────────────────────────────
#: tooltip
ROW_DELETE_TIP = "Delete this patch — removes it from disk and the library"
#: tooltip
ROW_DELETE_UNAVAILABLE_TIP = "Delete this patch — unavailable"

# ── _build_snapshot_button ──────────────────────────────────────
#: tooltip
SNAPSHOT_BTN_TIP = (
    "Save a TIFF of the current main view exactly as shown (scale bar "
    "included if it's on).  Use ▾ for the export resolution.")
#: label
SNAPSHOT_SCALE_BAR_HINT = (
    "Scale bar? use the Scale bar button — it's captured as shown.")
#: tooltip of `snapshot_scale_spin`
SNAPSHOT_SCALE_SPIN_TIP = (
    "Render the figure at this multiple of the on-screen canvas resolution "
    "(clamped so the result fits the GPU texture limit).")

# ── _build_scalebar_button ──────────────────────────────────────
#: tooltip
SCALEBAR_BTN_TIP = (
    "Show a live scale bar in the main viewer.  Reads µm from the voxel size "
    "(pixels when none is set).  Use ▾ to style it.")
#: tooltip of `scalebar_auto_length_check`
SCALEBAR_AUTO_LENGTH_CHECK_TIP = (
    "Let napari pick a round bar length.  Uncheck to fix it below.")
#: tooltip of `scalebar_length_spin`
SCALEBAR_LENGTH_SPIN_TIP = (
    "Fixed bar length in display units (µm when a voxel size is set).")
#: tooltip of `scalebar_unit_combo`
SCALEBAR_UNIT_COMBO_TIP = (
    "Unit shown on the bar.  'auto' uses the source's voxel units (µm once a "
    "voxel size is set); the others force the label.")

# ── _create_session_panel ───────────────────────────────────────
#: label
WORKSPACE_DESC = (
    "Choose a workspace folder where exported ROIs and metadata will be "
    "written.")
#: placeholder of `output_file_path`
OUTPUT_FILE_PATH_PLACEHOLDER = "Select workspace directory..."
#: tooltip of `browse_button`
BROWSE_BTN_TIP = "Select or create a workspace folder for this project"
#: tooltip of `add_source_button`
ADD_SOURCE_BTN_TIP = (
    "Browse a folder of TIFF stacks and register them with this project")
#: label
SOURCES_DESC = (
    "Image stacks registered in this workspace. Adding a source does not "
    "extract anything — sources persist with 0 patches.")
#: placeholder of `source_folder_path`
SOURCE_FOLDER_PATH_PLACEHOLDER = "Source data folder..."
#: tooltip of `source_browse_button`
SOURCE_BROWSE_BTN_TIP = "Select folder containing TIFF stacks"
#: placeholder of `display_name_edit`
DISPLAY_NAME_EDIT_PLACEHOLDER = "Short name for this source…"
#: tooltip of `display_name_edit`
DISPLAY_NAME_EDIT_TIP = (
    "Becomes the prefix on every patch extracted from this source")
#: label of `session_channels_label`
SESSION_CHANNELS_NONE = "Channels: — · named in Draw & Extract"

# ── _make_source_card ───────────────────────────────────────────
#: label
SOURCE_MOVED_LINE = "⚠ source moved — relocate"

# ── confirm_non_eager_load ──────────────────────────────────────
#: window title
BIG_STACK_TITLE = "This stack is larger than memory"
#: label; fills {v}, {v2}
BIG_STACK_BODY = (
    "Decompressed it is {v}, and processing it would peak near {v2} — more "
    "than this machine has free.\n\nLoading it whole would freeze napari.")
#: label
BIG_STACK_UNCOMPRESSED = (
    "It is stored uncompressed, so it can be read memory-mapped: pages stay "
    "on disk and only what you look at is paged in. No conversion needed.")
#: label
BIG_STACK_COMPRESSED = (
    "It is compressed, so it cannot be memory-mapped, and Step 1 cannot load "
    "it whole on this machine.")
#: tooltip
BIG_STACK_MMAP_TIP = "Read the file in place, without copying it into RAM"
#: tooltip
BIG_STACK_CONVERT_TIP = "The chunked write path is not built yet"

# ── _update_alias_hint ──────────────────────────────────────────
#: text of `alias_hint_label`; fills {prefix}, {start}, {v}
ALIAS_HINT = "Patches will be named {prefix}_{start}, {prefix}_{v}, …"

# ── _refresh_prepare_largedata_enabled ──────────────────────────
#: tooltip of `prepare_largedata_button`
PREPARE_LARGEDATA_NEEDS_ORIGINAL_TIP = (
    "Point Step 1 back at the original image file first (“Find the original "
    "file…”)")

# ── _create_data_browser_column ─────────────────────────────────
#: label
SOURCE_DESC = (
    "Load a registered source. Order is confirmed here — if the image looks "
    "scrambled, change it and load again.")
#: tooltip of `axis_order_combo`
AXIS_ORDER_COMBO_TIP = (
    "Axis order of the file. If the loaded image looks scrambled, change "
    "this and load again.")
#: label of `axis_order_hint`
AXIS_ORDER_HINT = "not detected — confirm"
#: tooltip of `transpose_button`
TRANSPOSE_BTN_TIP = "Swap axis 0 and 1 (e.g. ZCYX → CZYX)"
#: tooltip of `load_source_button`
LOAD_SOURCE_BTN_TIP = (
    "Load the selected TIFF into the viewer, splitting channels into "
    "separate layers")
#: tooltip of `unload_source_button`
UNLOAD_SOURCE_BTN_TIP = "Remove the loaded source layers from the viewer"
#: tooltip of `locate_source_button`
LOCATE_SOURCE_BTN_TIP = (
    "Point this source back at its original image file — use it after the "
    "file was renamed, moved, or left behind when the workspace was copied")
#: tooltip of `prepare_largedata_button`
PREPARE_LARGEDATA_BTN_TIP = (
    "Convert this source into a chunked multiscale image so it loads + pans "
    "smoothly without using all your memory. Best for stacks too large to "
    "open whole. Runs in the background; the box tool + extract then work on "
    "the converted image.")
#: tooltip of `largedata_settings_button`
LARGEDATA_SETTINGS_BTN_TIP = (
    "Tune how much of your machine the large-data conversion uses (parallel "
    "workers, chunk size, overview levels). Presets scale to your CPU + "
    "memory automatically; Custom lets you set every value. Saved per "
    "workspace.")
#: tooltip of `progressive_3d_checkbox`
PROGRESSIVE_3D_CHECKBOX_TIP = (
    "Experimental / off by default. Streams high-res 3D detail in as you "
    "zoom, instead of a coarse-only 3D view. Leave unchecked to use the "
    "proven plain view + the 3D-detail slider; check to opt in.")
#: tooltip of `zoom_depth_combo`
ZOOM_DEPTH_COMBO_TIP = (
    "When you zoom in, how much of the tissue THICKNESS (depth / Z) the "
    "sharpened region covers. Off = a thin slab. Higher % = see more of the "
    "depth but a narrower lateral window (and more GPU memory). Full = the "
    "whole depth. Cube = a balanced isotropic box (depth ≈ width).")
#: tooltip
THREED_DETAIL_TIP = (
    "Sharpen the 3D view by pinning a finer pyramid level. In 3D, napari "
    "shows the coarsest (blurriest) level by default. Sharper levels use "
    "more GPU memory; the finest level loads the full volume. Only affects "
    "3D — 2D pan/zoom is unchanged.")
#: tooltip of `threed_detail_slider`
THREED_DETAIL_SLIDER_TIP = (
    "Left = sharper (more memory) · Right = coarser (lighter)")
#: label of `source_status_label`
SOURCE_STATUS_NOT_LOADED = "— not loaded"
#: label
VOXEL_DESC = (
    "Physical spacing of one pixel. It scales the image in the viewer, sets "
    "the units of every box and resample step, and is recorded with each "
    "patch you extract.")
#: tooltip of `voxel_reset_button`
VOXEL_RESET_BTN_TIP = (
    "↺  Reset to the values read from the file (the ↺ in the line below)")
#: label of `voxel_source_label`
VOXEL_SOURCE_NONE = "— load a source to read spacing"
#: tooltip of `view_raw_button`
VIEW_RAW_BTN_TIP = "Show the raw source.  \\ toggles raw / processed."
#: tooltip of `view_processed_button`
VIEW_PROCESSED_BTN_TIP = (
    "Show the processed result (available after Process whole volume).  \\ "
    "toggles raw / processed.")
#: label
VIEW_TOGGLE_NOTE = "sets view + extract"
#: tooltip of `compare_raw_processed_button`
COMPARE_RAW_PROCESSED_BTN_TIP = (
    "Coming soon — splice a region of raw and processed to compare them.")

# ── _update_voxel_aspect ────────────────────────────────────────
#: text of `voxel_aspect_label`; fills {v}
VOXEL_ASPECT_Z_COARSER = "aspect ratio: Z is {v:.3g}× coarser than XY"
#: text of `voxel_aspect_label`; fills {v}
VOXEL_ASPECT_Z_FINER = "aspect ratio: Z is {v:.3g}× finer than XY"

# ── _mark_voxel_edited ──────────────────────────────────────────
#: text of `voxel_source_label`
VOXEL_SOURCE_EDITED = "edited by hand · ↺ to restore detected"

# ── _set_voxel_source_label ─────────────────────────────────────
#: text of `voxel_source_label`
VOXEL_SOURCE_YOURS = "your value · ↺ to restore detected"
#: tooltip of `voxel_source_label`
VOXEL_SOURCE_RECORDED_PRINT_RES_TIP = (
    "These values were read from the image file earlier and are the ones "
    "recorded for this source. The file now records a print resolution, not "
    "a voxel size, so it is not offered.")
#: text of `voxel_source_label`
VOXEL_SOURCE_RECORDED = "recorded for this source"
#: tooltip of `voxel_source_label`
VOXEL_SOURCE_RECORDED_NO_FILE_TIP = (
    "The image file gives no voxel size now (it was moved or has no spacing "
    "tags), so this is the value recorded for this source when it was read "
    "from the file.")
#: text of `voxel_source_label`
VOXEL_SOURCE_DETECTED_DOT = "detected from file · "
#: text of `voxel_source_label`; fills {now}
VOXEL_SOURCE_FILE_NOW_SAYS = "file now says {now}, ↺ to use it"
#: tooltip of `voxel_source_label`
VOXEL_SOURCE_FILE_NOW_SAYS_TIP = (
    "These values were read from the image file earlier and are the ones "
    "recorded for this source (later steps use them). The file now records a "
    "different voxel size; ↺ replaces the recorded values with the file's.")
#: text of `voxel_source_label`
VOXEL_SOURCE_DETECTED_Z_ASSUMED = "detected from file (Z assumed)"
#: text of `voxel_source_label`
VOXEL_SOURCE_DETECTED_Z_IS_XY = "detected from file (Z assumed = XY)"
#: text of `voxel_source_label`
VOXEL_SOURCE_DETECTED = "detected from file"
#: text of `voxel_source_label`
VOXEL_SOURCE_UNKNOWN = "— unknown (1 µm assumed)"

# ── _update_extract_source_hint ─────────────────────────────────
#: text; fills {which}
EXTRACT_HINT = "— extracts from {which} · saved to disk right away"

# ── _create_preprocessing_column ────────────────────────────────
#: label
PREPROCESS_DESC = (
    "One column per channel. Steps run top to bottom. The blue resample chip "
    "is shared — it applies to every channel identically.")
#: label of `recipe_empty_label`
RECIPE_EMPTY = (
    "No channels yet — load a source in this section to build a per-channel "
    "recipe.")
#: tooltip of `recipe_hist_logy_toggle`
RECIPE_HIST_LOGY_TOGGLE_TIP = (
    "Log-scale the height axis (default) so sparse bright tails stay visible "
    "next to the tall pile-up. Off = a straight scale.  Height is voxels per "
    "million voxels, so the raw and processed curves stay comparable even "
    "when a resize step changes how many voxels there are.")
#: tooltip of `recipe_hist_rawaxis_toggle`
RECIPE_HIST_RAWAXIS_TOGGLE_TIP = (
    "Label the x-axis in raw detector counts (DN) instead of normalized "
    "intensity. Same curves — only the tick labels change (raw = "
    "u·(p99.5−p0.1) + p0.1).\n\nCaveat: these raw-DN ticks are exact only "
    "for the raw (before) curve. Remapping ops (CLAHE / gamma / background / "
    "bleach) rescale intensities, so the processed curve's working-space "
    "values no longer correspond to those raw brightnesses.")
#: plot axis label of `_recipe_plot_widget`
RECIPE_AXIS_NORMALIZED = "normalized intensity (0 = p0.1, 1 = p99.5 of raw)"
#: plot axis label of `_recipe_plot_widget`
RECIPE_AXIS_PER_MILLION = "voxels per million voxels"
#: tooltip of `place_preview_button`
PLACE_PREVIEW_BTN_TIP = (
    "Drop a preview region box at the current view centre. Preview then "
    "computes the recipe on THIS region — move it to a representative area "
    "(dense nuclei, a fold, a dim corner).")
#: tooltip of `exit_preview_button`
EXIT_PREVIEW_BTN_TIP = (
    "Remove the preview region + any preview layers and collapse these "
    "controls.")
#: tooltip of `recenter_preview_button`
RECENTER_PREVIEW_BTN_TIP = (
    "Move the preview region to the current view centre (keeps its size).")
#: tooltip; fills {tip}
PREVIEW_SML_TIP = "{tip}. Resizes the preview region and sets the next size."
#: slider tooltip
PREVIEW_X_TIP = "Move the preview region along X (width)."
#: slider tooltip
PREVIEW_Y_TIP = "Move the preview region along Y (height)."
#: slider tooltip
PREVIEW_Z_TIP = (
    "Move the preview region along Z (depth). Inert — and greyed — while the "
    "region spans the whole Z stack.")
#: slider tooltip
PREVIEW_DEPTH_TIP = (
    "How many Z slices the region spans. Full depth = the whole stack (the "
    "default), which is why Z position is greyed there.")
#: label of `preprocess_status_label`
PREPROCESS_STATUS_NOT_APPLIED = "— not applied"

# ── _apply_process_button_gate ──────────────────────────────────
#: tooltip of `apply_preprocess_button`
APPLY_PREPROCESS_BTN_TIP = (
    "Run the recipe over the whole volume → uint16, shown in the viewer and "
    "held in memory (not saved to disk yet)")
#: tooltip of `apply_preprocess_button`
APPLY_PREPROCESS_NEEDS_CHANNELS_TIP = "Load a source with channels first"

# ── _fiji_hint_text ─────────────────────────────────────────────
#: words a helper returns for the screen
RECIPE_FIJI_ORDER_HINT = "order = Fiji default"

# ── _make_recipe_column ─────────────────────────────────────────
#: tooltip
RECIPE_CLEAR_TIP = "Clear this channel's steps"
#: tooltip
RECIPE_ADD_STEP_TIP = (
    "Add an intensity op to this channel, or the shared geometry step to all "
    "channels")

# ── _make_intensity_chip ────────────────────────────────────────
#: tooltip
RECIPE_REMOVE_STEP_TIP = "Remove this step"

# ── _make_geometry_chip ─────────────────────────────────────────
#: tooltip
RESAMPLE_GEAR_TIP = "Configure the shared resample (applies to all channels)"
#: tooltip
RESAMPLE_REMOVE_TIP = "Remove the shared resample from all channels"
#: label
RESAMPLE_LINK_TAG = "⇄ linked · all channels"

# ── _geometry_summary ───────────────────────────────────────────
#: words a helper returns for the screen; fills {v}, {method}
RESAMPLE_SUMMARY_ISO = "isotropic → {v:g} µm · {method}"
#: words a helper returns for the screen; fills {v}, {v2}, {v3}, {method}
RESAMPLE_SUMMARY_PER_AXIS = "rescale  Z {v:g} · Y {v2:g} · X {v3:g}  · {method}"

# ── _show_geometry_config_dialog ────────────────────────────────
#: window title
RESAMPLE_DIALOG_TITLE = "Resample — shared across all channels"
#: label
RESAMPLE_DIALOG_NOTE = "Geometry applies to every channel identically."

# ── _refresh_preview_button_state ───────────────────────────────
#: tooltip
PREVIEW_BTN_NEEDS_REGION_TIP = "Place a preview region first"
#: tooltip
PREVIEW_BTN_TIP = (
    "Preview the recipe on the placed region and draw the before → after "
    "intensity histogram (approximate — CLAHE / bleach / geometry differ on "
    "the whole volume)")

# ── _rebuild_recipe_channel_bar ─────────────────────────────────
#: tooltip; fills {name}
RECIPE_HIST_CHANNEL_TIP = (
    "Show the raw→processed histogram for channel “{name}”.")

# ── _redraw_recipe_histogram ────────────────────────────────────
#: plot axis label of `_recipe_plot_widget`
RECIPE_AXIS_LOG_PER_MILLION = "log(1 + voxels per million voxels)"
#: text of `recipe_hist_stat_label`
RECIPE_STAT_RESIZE_NOTE = (
    "  ·  resize changes how many voxels there are — both curves are shown "
    "as voxels per million voxels, so they stay comparable")

# ── _apply_recipe_stale_visuals ─────────────────────────────────
#: text of `recipe_histogram_hint`
RECIPE_STALE_HINT = "recipe changed — re-Preview"
#: text of `recipe_hist_stat_label`
RECIPE_STALE_STAT = "recipe changed — re-Preview to refresh"

# ── _apply_recipe_hist_x_axis ───────────────────────────────────
#: plot axis label of `_recipe_plot_widget`
RECIPE_AXIS_RAW_DN = "raw intensity (DN)"

# ── _format_recipe_stat ─────────────────────────────────────────
#: words a helper returns for the screen
RECIPE_STAT_DEGENERATE = (
    "degenerate intensity range — normalize collapses this region to 0 "
    "(preview region only)")
#: words a helper returns for the screen; fills {p_lo}, {p_hi}, {lo}, {hi},
#: {mb}, {ma}
RECIPE_STAT_LINE = (
    "raw {p_lo}–{p_hi} (p0.1/p99.5)  ·  clipped {lo:.1f}%↓ {hi:.1f}%↑  ·  "
    "median {mb:.2f}→{ma:.2f}  ·  preview region only")

# ── _log_flattened_recipe ───────────────────────────────────────
#: text of `preprocess_status_label`; fills {v}
PREPROCESS_STATUS_LOGGED = "— {v} logged the recipe (engine not wired yet)"

# ── _update_workspace_status ────────────────────────────────────
#: text of `workspace_status_label`; fills {n}, {n2}
WORKSPACE_STATUS_EXISTING_WORKSPACE_PATCH = (
    "✔  Existing workspace — {n} patch(es), {n2} metadata file(s)")
#: text of `workspace_status_label`
WORKSPACE_STATUS_EXISTING_WORKSPACE_NO = (
    "✔  Existing workspace — no patches yet")
#: text of `workspace_status_label`
WORKSPACE_STATUS_DIRECTORY_EXISTS_EMPTY = (
    "✔  Directory exists — empty (ready for export)")
#: text of `workspace_status_label`
WORKSPACE_STATUS_DIRECTORY_DOES_NOT = (
    "⚠  Directory does not exist — will be created on export")

# ── _create_draw_extract_panel ──────────────────────────────────
#: label of `image_layer_label`
CHANNELS_DESC = "Name, colour, and the order they are stacked."
#: label of `bbox_layer_label`
BBOX_LAYER_LABEL = "Bounding box layer:"
#: label of `bbox_size_label`
BBOX_SIZE_LABEL = "Fixed ROI size:"
#: tooltip of `free_bbox_button`
FREE_BBOX_BTN_TIP = (
    "Sticky: drag on the image to draw rectangles. Each one is a patch.")
#: tooltip of `fixed_bbox_button`
FIXED_BBOX_BTN_TIP = (
    "Click on the image to drop a box at the fixed size. Change the size "
    "with Geometry's presets.")
#: tooltip of `edit_bbox_button`
EDIT_BBOX_BTN_TIP = (
    "Select, move and resize existing boxes — needs the box geometry model")
#: tooltip of `undo_box_button`
UNDO_BOX_BTN_TIP = "Undo the last box change — needs the box undo stack"
#: tooltip of `redo_box_button`
REDO_BOX_BTN_TIP = "Redo the last undone box change — needs the box undo stack"
#: tooltip of `box3d_mode_button`
BOX3D_MODE_BTN_TIP = (
    "Place ROI boxes to extract. Toggle ON to place / edit; toggle OFF keeps "
    "the placed boxes visible + movable (only the drop-guide goes away). Use "
    "napari's own 2D/3D button (bottom-left of the viewer) to inspect in 3D.")
#: tooltip of `box_add_button`
BOX_ADD_BTN_TIP = (
    "Drop a box at the CURRENT view (navigate/zoom there first), sized by "
    "the S/M/L preset. Full depth by default — narrow Z in Geometry.")
#: tooltip of `box_delete_button`
BOX_DELETE_BTN_TIP = "Remove the selected box."
#: tooltip of `box_place_check`
BOX_PLACE_CHECK_TIP = (
    "In 2D, click a slice to drop a new box at the cursor (same S/M/L size).")
#: tooltip; fills {tip}
BOX_SML_TIP = (
    "{tip}. Sets the size for the next Add box / click-to-place, and resizes "
    "the selected box.")
#: tooltip of `extract_roi`
EXTRACT_ROI_TIP = (
    "Extract the ticked, not-yet-captured boxes. The ticked channels become "
    "the patch's channels.")
#: tooltip of `channel_select_all_button`
CHANNEL_SELECT_ALL_BTN_TIP = "Include every channel in the extract"
#: tooltip of `channel_deselect_all_button`
CHANNEL_DESELECT_ALL_BTN_TIP = (
    "Exclude every channel — then tick just the ones to extract")
#: label of `channel_empty_label`
CHANNEL_EMPTY = "No channels — load a source in Load & Adjust."
#: tooltip of `clear_shapes_button`
CLEAR_SHAPES_BTN_TIP = "Remove all drawn ROI shapes"
#: label
DRAW_DEPTH_NOTE = (
    "Full depth by default — narrow Z in Geometry. Drag rows to reorder.")

# ── _create_box_editor_column ───────────────────────────────────
#: label of `geometry_target_label`
GEOMETRY_NO_BOX = "no box selected"
#: label
GEOMETRY_DESC = (
    "The selected box, in voxels. Drag on the image or type an exact value.")
#: tooltip; fills {size}
BOX_PRESET_SIZE_TIP = (
    "Set the next box's XY size to {size} voxels (full depth by default — "
    "narrow Z in the Size group). Resizes the selected box too.")
#: tooltip of `box_custom_size_spin`
BOX_CUSTOM_SIZE_SPIN_TIP = "A custom absolute XY voxel size for the next box."
#: tooltip of `box_custom_apply_button`
BOX_CUSTOM_APPLY_BTN_TIP = (
    "Use this custom XY voxel size for the next box (and resize the selected "
    "one).")
#: tooltip of `box_lock_size_check`
BOX_LOCK_SIZE_CHECK_TIP = (
    "Freeze the SELECTED box — disable its move/resize until you uncheck.  "
    "Per-box; a new box starts unlocked.")
#: tooltip of `box_edge_shrink_button`
BOX_EDGE_SHRINK_BTN_TIP = (
    "Shrink a box that reaches the volume edge to fit — the extracted region "
    "is unchanged and the handle stays on the drawn box (default).")
#: tooltip of `box_edge_keep_button`
BOX_EDGE_KEEP_BTN_TIP = (
    "Keep the box's size and slide it inward off the edge — this changes the "
    "extracted region near an edge.")
#: label of `box_keys_hint`
BOX_KEYS_HINT = "keys ←/→ nudge 1 vx · shift 10"

# ── set_fixed_box_size ──────────────────────────────────────────
#: text of `fixed_bbox_button`; fills {size}
FIXED_BBOX_BTN_LABEL = "⊹ Fixed {size}³"

# ── _create_review_library_panel ────────────────────────────────
#: label of `extracted_roi_label`
LIBRARY_DESC = (
    "Every patch extracted from this workspace, saved on disk. Select one to "
    "see its depth profile, trim it, or open the capture view.")
#: empty-list line of `library_box_list`
LIBRARY_BOX_LIST_EMPTY = (
    "No patches yet — draw boxes in Draw & Extract, then Extract.")
#: tooltip of `show_locations_check`
SHOW_LOCATIONS_CHECK_TIP = (
    "Draw every saved patch's bounding box in the source volume so you can "
    "see where each patch came from.  Use a row's eye to show just one.")
#: label of `selected_roi_label`
SELECTED_ROI_NONE = "Selected ROI: -"
#: label
ZRANGE_PLOT_CAPTION = "signal at each depth"
#: tooltip of `auto_select_zrange_button`
AUTO_SELECT_ZRANGE_BTN_TIP = "Snap the range to the slices that carry signal"
#: label
ZRANGE_HINT = "drag the shaded edges on the plot"
#: tooltip of `set_select_zrange_button`
SET_SELECT_ZRANGE_BTN_TIP = (
    "Crop this saved patch to the selected Z range — overwrites the patch on "
    "disk (can't be undone)")
#: label of `selected_zrange_label`
SELECTED_ZRANGE_NONE = "Selected Z-range: -"
#: label of `patch_details_label`
PATCH_DETAILS_NONE = "— select a patch"
#: tooltip of `save_reviewed_roi`
SAVE_REVIEWED_ROI_TIP = (
    "Write every ticked patch to the workspace. Names are allocated here, at "
    "export, so a patch's number depends on when it is committed.")

# ── _on_ztrunc_spin_changed ─────────────────────────────────────
#: text of `selected_zrange_label`; fills {lo}, {hi}
SELECTED_ZRANGE_LINE = "Selected Z-range: {lo} to {hi}"

# ── _refresh_patch_details ──────────────────────────────────────
#: text
PATCH_SAVED_NOTE = "saved on disk"

# ── _create_diagnostics_panel ───────────────────────────────────
#: label
DIAGNOSTICS_DESC = (
    "Source loading, extraction and export events, plus errors that would "
    "otherwise only reach the console.")

# ── _refresh_system_status ──────────────────────────────────────
#: text of `system_status_label`; fills {v}, {v2}
SYSTEM_STATUS_MEMORY_FREE = "Memory: {v} free of {v2}"
#: text of `system_status_label`; fills {exc}
SYSTEM_STATUS_MEMORY_UNAVAILABLE = "Memory: unavailable ({exc})"

# ── browse_output_file ──────────────────────────────────────────
#: file-dialog caption
WORKSPACE_DIALOG_CAPTION = "Select Workspace Folder"

# ── update_image_layer_list ─────────────────────────────────────
#: text of `session_channels_label`; fills {summary}
SESSION_CHANNELS_LINE = "Channels: {summary} · named in Draw & Extract"

# ── _make_channel_row ───────────────────────────────────────────
#: tooltip
CHANNEL_TICK_TIP = "Include this channel in the extract"
#: tooltip
CHANNEL_SWATCH_TIP = "Display colour for this channel"

# ── _update_channel_order_readout ───────────────────────────────
#: text of `channel_order_label`
CHANNELS_NONE_TICKED = "No channels ticked — the extract needs at least one."

# ── set_selected_roi_status ─────────────────────────────────────
#: text of `selected_roi_label`; fills {v}
SELECTED_ROI_LINE = "Selected ROI: {v}"
#: text of `selected_zrange_label`; fills {v}, {v2}
SELECTED_ZRANGE_LINE_SHOWN = "Selected Z-range: {v} to {v2}"


# ══════════════════════════════════════════════════════════════════════
# Status lines and messages (controller.py)
# ══════════════════════════════════════════════════════════════════════

# ── _format_eta ─────────────────────────────────────────────────
#: words a helper returns for the screen; fills {m}
PROGRESS_ETA_MINUTES = "~{m} min left"
#: words a helper returns for the screen; fills {v}, {v2}
PROGRESS_ETA_HOURS = "~{v}h {v2}m left"

# ── _label ──────────────────────────────────────────────────────
#: words a helper returns for the screen; fills {base}, {v}, {n}
PROGRESS_CHANNEL_LINE = "{base} — channel {v} of {n}"

# ── browse_source_folder ────────────────────────────────────────
#: file-dialog caption
SOURCE_FOLDER_DIALOG_CAPTION = "Select Source Data Folder"
#: text of `source_status_label`; fills {n}
SOURCE_STATUS_FOUND_TIFF_FILE = "Found {n} TIFF file(s)"

# ── _freshness_note ─────────────────────────────────────────────
#: words a helper returns for the screen
SOURCE_FRESHNESS_MAYBE = (
    "⚠  This image file may have changed since it was prepared — Step 1 is "
    "reading the original file to be safe.  Re-Prepare to get the fast copy "
    "back.")
#: words a helper returns for the screen
SOURCE_FRESHNESS_CHANGED = (
    "⚠  This image file has changed since it was prepared — Step 1 is "
    "reading the original file, not the prepared copy.")
#: words a helper returns for the screen
SOURCE_FRESHNESS_NEW_DATE = (
    "⚠  This image file has a new date but the same contents — Step 1 is "
    "still using the prepared copy.")

# ── _pick_source_file ───────────────────────────────────────────
#: file-dialog caption
LOCATE_DIALOG_CAPTION = "Find the original image file"

# ── _confirm_shape_mismatch ─────────────────────────────────────
#: question box
ASK_SAME_IMAGE = "Is this the same image?"
#: question box; fills {basename}, {v}, {v2}
ASK_SAME_IMAGE_BODY = (
    "{basename} isn't the same shape as the image this source was prepared "
    "from ({v} now, {v2} before).  Using it anyway may show you the wrong "
    "pixels.")

# ── locate_source_for_row ───────────────────────────────────────
#: amber source status line
SOURCE_AMBER_SET_WORKSPACE_FIRST_THEN = (
    "Set a workspace first, then find the original file.")
#: amber source status line
SOURCE_AMBER_LOAD_SOURCE_FIRST_THEN = (
    "Load a source first, then find its original file.")
#: amber source status line
SOURCE_AMBER_THAT_DOESN_T_LOOK = (
    "That doesn't look like the same image — it's a different size.")
#: amber source status line; fills {alias}
SOURCE_AMBER_THAT_FILE_ALREADY_REGISTERED = (
    "That file is already registered as {alias} — choose it in the list "
    "instead.")

# ── _refresh_after_relink ───────────────────────────────────────
#: text of `source_status_label`
SOURCE_STATUS_NOW_USING = "✔  Now using "

# ── _flush_source_state_save ────────────────────────────────────
#: state-problem line; fills {exc}
STATE_PROBLEM_SOURCE_SAVE_FLUSH_FAILED = (
    "source save flush FAILED (kept pending, retrying): {exc}")

# ── on_recipe_edited ────────────────────────────────────────────
#: preview status line
PREPROCESS_SELECT_SOURCE_LIST_KEEP = (
    "Select a source in the list to keep this recipe with it.")

# ── _drop_pending_recipe ────────────────────────────────────────
#: preview status line; fills {reason}
PREPROCESS_UNSAVED_RECIPE_WAS_DISCARDED = (
    "The unsaved recipe was discarded ({reason}).")

# ── _adopt_pending_recipe_for ───────────────────────────────────
#: preview status line; fills {want}, {alias}, {have}
PREPROCESS_UNSAVED_RECIPE_WAS_BUILT = (
    "The unsaved recipe was built for {want} channels and {alias} has {have} "
    "— it was discarded rather than trimmed.")
#: preview status line; fills {alias}
PREPROCESS_RECIPE_KEPT = "Recipe kept with {alias}."

# ── load_source ─────────────────────────────────────────────────
#: text of `source_status_label`
SOURCE_STATUS_NO_FILE_SELECTED = "⚠  No file selected"
#: text of `source_status_label`
SOURCE_STATUS_FILE_NOT_FOUND = "⚠  File not found"
#: text of `source_status_label`; fills {display_name}, {n}, {v}
SOURCE_STATUS_LOADED_PREPARED_LARGE = (
    "✔  Loaded {display_name} from prepared large-data store ({n} level{v})")
#: amber source status line; fills {display_name}
SOURCE_AMBER_CAN_T_FIND_ORIGINAL = (
    "⚠  Can't find the original image file — showing the prepared copy of "
    "{display_name}.  You can still cut out patches, but you can't re-run "
    "preprocessing until you point Step 1 back at the original file.")

# ── _preflight_source_route ─────────────────────────────────────
#: text of `source_status_label`
SOURCE_STATUS_TOO_LARGE_LOAD = "⚠  Too large to load whole — see the dialog"

# ── _on_source_loaded ───────────────────────────────────────────
#: text of `source_status_label`; fills {display_name}, {n_ch}, {v},
#: {transpose_note}
SOURCE_STATUS_LOADED_CHANNEL = (
    "✔  Loaded {display_name} ({n_ch} channel{v}){transpose_note}")

# ── _on_source_load_error ───────────────────────────────────────
#: text of `source_status_label`; fills {msg}
SOURCE_STATUS_FAILED_READ = "⚠  Failed to read: {msg}"

# ── prepare_large_data ──────────────────────────────────────────
#: text of `source_status_label`
SOURCE_STATUS_SET_WORKSPACE_FIRST = (
    "⚠  Set a workspace first — large-data stores live under it")
#: text of `source_status_label`; fills {display_name}, {n}, {v}
SOURCE_STATUS_ALREADY_PREPARED_LOADED = (
    "✔  Already prepared — loaded {display_name} ({n} level{v})")
#: text of `source_status_label`; fills {exc}
SOURCE_STATUS_COULD_NOT_CREATE = "⚠  Could not create store folder: {exc}"
#: busy line of `widget`; fills {display_name}
BUSY_WIDGET_PREPARING_LARGE_DATA = (
    "Preparing {display_name} for large-data viewing…")

# ── open_largedata_config_dialog ────────────────────────────────
#: text of `source_status_label`
SOURCE_STATUS_SET_WORKSPACE_SAVE = (
    "⚠  Set a workspace to save large-data settings")

# ── _apply_multiscale_store ─────────────────────────────────────
#: text of `source_status_label`; fills {exc}
SOURCE_STATUS_PREPARED_BUT_COULD = (
    "⚠  Prepared but could not open store: {exc}")
#: text of `source_status_label`; fills {display_name}, {n_levels}, {v}
SOURCE_STATUS_LOADED_LARGE_DATA = (
    "✔  Loaded {display_name} for large-data viewing — {n_levels} level{v}")

# ── _on_large_data_progress ─────────────────────────────────────
#: busy line of `widget`
BUSY_WIDGET_PREPARING_LARGE_DATA_2 = "Preparing for large-data viewing…"

# ── _on_large_data_prep_error ───────────────────────────────────
#: text of `source_status_label`; fills {msg}
SOURCE_STATUS_FAILED_PREPARE = "⚠  Failed to prepare: {msg}"

# ── cancel_large_data_prep ──────────────────────────────────────
#: busy line of `widget`
BUSY_WIDGET_CANCELLING_FINISHING_CURRENT = (
    "Cancelling — finishing the current write…")

# ── _unload_source_inner ────────────────────────────────────────
#: text of `source_status_label`
SOURCE_STATUS_SOURCE_DATA_UNLOADED = "Source data unloaded"

# ── _refresh_source_file_list ───────────────────────────────────
#: text; fills {display}, {shape_str}, {count}
SOURCE_ROW_TEXT = " {display}\n   {shape_str}   • {count} patch(es)"

# ── extract_patches ─────────────────────────────────────────────
#: export status line
STATUS_NO_BOXES_TICKED_TICK = (
    "No boxes ticked — tick at least one in the box list.")
#: export status line; fills {n_already}
STATUS_NO_NEW_ROIS_EXTRACT = (
    "No new ROIs to extract — {n_already} box(es) already captured. Draw a "
    "new ROI first.")
#: export status line; fills {n_dropped}
STATUS_SKIPPED_EMPTY_OUT_BOUNDS = (
    "Skipped {n_dropped} empty / out-of-bounds box(es).")
#: export status line
STATUS_NO_VALID_BOUNDING_BOXES = "No valid bounding boxes to extract."
#: busy line of `widget`; fills {n}
BUSY_WIDGET_EXTRACTING_PATCH_ES = "Extracting {n} patch(es)…"
#: export status line; fills {exc}
STATUS_EXTRACT_COULD_NOT_START = "Extract could not start: {exc}"

# ── _on_extract_progress ────────────────────────────────────────
#: progress-bar format
EXTRACT_PROGRESS_FORMAT = "Writing %v of %m"

# ── _on_extract_finished ────────────────────────────────────────
#: export status line; fills {v}, {n_staged}
STATUS_CANCELLED_WROTE_PATCH_ES = (
    "Cancelled — wrote {v} of {n_staged} patch(es) to the library.")

# ── _on_extract_error ───────────────────────────────────────────
#: export status line; fills {msg}
STATUS_EXTRACT_FAILED = "Extract failed: {msg}"

# ── _on_autoselect_zrange_clicked ───────────────────────────────
#: export status line
STATUS_COULDN_T_DETECT_SAMPLE = (
    "Couldn't detect a sample range for this patch.")
#: export status line
STATUS_NO_SAMPLE_SIGNAL_DETECTED = (
    "No sample signal detected in this patch — nothing to snap to.")
#: export status line
STATUS_STILL_READING_PATCH_CLICK = (
    "Still reading this patch — click Snap again in a moment.")

# ── _on_set_zrange_clicked ──────────────────────────────────────
#: export status line; fills {patch_name}
STATUS_HAS_NO_SAVED_PATCH = (
    "'{patch_name}' has no saved patch file yet — extract it before trimming.")
#: export status line
STATUS_NO_Z_RANGE_SELECTED = (
    "No Z-range selected — drag the band or type a range first.")
#: export status line; fills {z0}, {z1}
STATUS_INVALID_Z_RANGE_PATCH = "Invalid Z range {z0}–{z1} for this patch"
#: export status line
STATUS_THAT_RANGE_KEEPS_WHOLE = (
    "That range keeps the whole stack — nothing to trim.")
#: question box; fills {patch_name}, {z0}, {z1}
ASK_TRIM_Z_OVERWRITES_PATCH = (
    "Trim '{patch_name}' to Z {z0}–{z1}?\n\nThis overwrites the patch and "
    "can't be undone.")
#: export status line; fills {exc}
STATUS_TRIM_COULD_NOT_START = "Trim could not start: {exc}"

# ── _on_trim_finished ───────────────────────────────────────────
#: export status line; fills {name}, {v}, {v2}
STATUS_TRIMMED_Z = "Trimmed '{name}' to Z {v}–{v2}."

# ── _on_trim_error ──────────────────────────────────────────────
#: export status line; fills {msg}
STATUS_TRIM_FAILED = "Trim failed: {msg}"

# ── on_preview_recipe ───────────────────────────────────────────
#: preview status line
PREPROCESS_LOAD_SOURCE_CHANNELS_FIRST = (
    "Load a source with channels first, then Preview.")
#: busy line of `widget`
BUSY_WIDGET_PREVIEW_TEST_REGION = "Preview — test region…"
#: preview status line; fills {exc}
PREPROCESS_PREVIEW_COULD_NOT_START = "Preview could not start: {exc}"

# ── _on_preview_computed ────────────────────────────────────────
#: preview status line; fills {exc}
PREPROCESS_PREVIEW_DRAW_FAILED = "Preview draw failed: {exc}"
#: preview status line; fills {n_layers}, {v}, {preview_edge_caveat}
PREPROCESS_PREVIEW_READY_PREVIEW_LAYER = (
    "Preview ready — {n_layers} ⟨preview⟩ layer(s) added{v}.  Histogram "
    "below.  {preview_edge_caveat}")
#: preview status line; fills {preview_edge_caveat}
PREPROCESS_PREVIEW_READY_HISTOGRAM_BELOW = (
    "Preview ready — histogram below.  {preview_edge_caveat}")

# ── _on_preview_error ───────────────────────────────────────────
#: preview status line; fills {msg}
PREPROCESS_PREVIEW_FAILED = "Preview failed: {msg}"

# ── on_process_whole_volume ─────────────────────────────────────
#: preview status line
PREPROCESS_STILL_FINISHING_PREVIOUS_PROCESSING = (
    "Still finishing the previous processing — try again in a moment.")
#: preview status line
PREPROCESS_LOAD_SOURCE_CHANNELS_FIRST_2 = (
    "Load a source with channels first, then Process whole volume.")
#: preview status line; fills {v}, {v2}
PREPROCESS_VOLUME_TOO_LARGE_PROCESS = (
    "This volume is too large to process in memory here — click \"Prepare "
    "for large data\" first, then Process whole volume (it will stream, "
    "memory-bounded) (needs ~{v}, budget ~{v2}).")
#: busy line of `widget`
BUSY_WIDGET_PROCESSING_WHOLE_VOLUME = "Processing whole volume…"
#: preview status line; fills {exc}
PREPROCESS_PROCESS_COULD_NOT_START = "Process could not start: {exc}"

# ── _process_whole_volume_streaming ─────────────────────────────
#: preview status line
PREPROCESS_RECIPE_INCLUDES_CONTRAST_CLAHE = (
    "This recipe includes a contrast (CLAHE), depth-brightness, or resize "
    "step that can't stream yet — that's coming in the next update.  For "
    "now, drop that step, or use a region Preview to see it on a smaller "
    "crop.")
#: preview status line
PREPROCESS_SET_WORKSPACE_FIRST_STREAMED = (
    "Set a workspace first — the streamed result is written under it.")
#: preview status line; fills {n_layers}
PREPROCESS_ALREADY_PROCESSED_SHOWING_PROCESSED = (
    "Already processed — showing {n_layers} ⟨processed⟩ layer(s) (streamed "
    "to disk).")
#: preview status line
PREPROCESS_ALREADY_PROCESSED_STREAMED_DISK = (
    "Already processed (streamed to disk).")
#: busy line of `widget`
BUSY_WIDGET_PROCESSING_STREAMING = "Processing (streaming) …"
#: preview status line; fills {exc}
PREPROCESS_COULD_NOT_CREATE_STORE = "Could not create the store folder: {exc}"

# ── _on_process_store_ready ─────────────────────────────────────
#: preview status line
PREPROCESS_THAT_RECIPE_INCLUDES_STEP = (
    "That recipe includes a step that can't stream yet — nothing was changed.")
#: preview status line; fills {n_layers}
PREPROCESS_PROCESSED_STREAMING_WHOLE_VOLUME = (
    "Processed (streaming): whole volume added as {n_layers} ⟨processed⟩ "
    "layer(s).  Showing processed — use the Raw / Processed toggle (or the "
    "\\ key) to switch back.  Streamed to disk (memory-bounded).")
#: preview status line
PREPROCESS_PROCESSED_WHOLE_VOLUME_STREAMED = (
    "Processed whole volume (streamed to disk).")

# ── _on_process_store_error ─────────────────────────────────────
#: preview status line; fills {msg}
PREPROCESS_PROCESS_FAILED = "Process failed: {msg}"

# ── _show_processed_view ────────────────────────────────────────
#: busy line
BUSY_LOADING_PROCESSED_VIEW = "Loading processed view…"

# ── _show_raw_view ──────────────────────────────────────────────
#: busy line
BUSY_LOADING_RAW_VIEW = "Loading raw view…"

# ── _on_process_computed ────────────────────────────────────────
#: busy line of `widget`
BUSY_WIDGET_RENDERING_PROCESSED_VOLUME = "Rendering processed volume…"
#: preview status line
PREPROCESS_PROCESSED_WHOLE_VOLUME_HELD = (
    "Processed whole volume — held in memory (not yet saved to disk).")

# ── _confirm_downstream ─────────────────────────────────────────
#: window title
PATCH_USED_LATER_TITLE = "This patch is already used later"
#: text
PATCH_USED_LATER_BODY = (
    "This patch is already being used later in the pipeline.")

# ── _on_delete_patch ────────────────────────────────────────────
#: export status line
STATUS_PLEASE_WAIT_CURRENT_OPERATION = (
    "Please wait for the current operation to finish, then delete.")
#: question box; fills {patch_name}
ASK_DELETE_REMOVES_DISK_LIBRARY = (
    "Delete '{patch_name}'?\n\nThis removes it from disk and the library — "
    "it cannot be undone.")
#: export status line
STATUS_NO_WORKSPACE_CANNOT_DELETE = "No workspace — cannot delete."
#: export status line; fills {exc}
STATUS_DELETE_FAILED_READ_STATE = "Delete failed to read state: {exc}"
#: export status line; fills {exc}
STATUS_DELETE_FAILED_SAVE = "Delete failed to save: {exc}"

# ── _build_box_style_popup ──────────────────────────────────────
#: text; fills {n}, {src}
BOX_STYLE_APPLY_ALL = "Apply to all {n} from '{src}'"

# ── _on_snapshot_clicked ────────────────────────────────────────
#: export status line
STATUS_PLEASE_WAIT_CURRENT_OPERATION_2 = (
    "Please wait for the current operation to finish, then snapshot.")
#: export status line
STATUS_NAPARI_BUILD_HAS_NO = (
    "This napari build has no screenshot — cannot snapshot.")
#: export status line; fills {path}
STATUS_SAVED_SNAPSHOT = "Saved snapshot → {path}"
#: export status line; fills {exc}
STATUS_SNAPSHOT_FAILED = "Snapshot failed: {exc}"

# ── _on_capture_patch_clicked ───────────────────────────────────
#: export status line
STATUS_PLEASE_WAIT_CURRENT_OPERATION_3 = (
    "Please wait for the current operation to finish, then open the capture "
    "view.")

# ── _hidden_layer_phrase ────────────────────────────────────────
#: words a helper returns for the screen; fills {what}
PREVIEW_HIDDEN_LAYERS_PHRASE = ", and {what} hidden while the preview is up"

# ── place_preview_region ────────────────────────────────────────
#: preview status line
PREPROCESS_LOAD_SOURCE_CHANNELS_FIRST_3 = (
    "Load a source with channels first, then place a preview region.")
#: preview status line
PREPROCESS_PREVIEW_REGION_PLACED_DRAG = (
    "Preview region placed — drag X/Y/Z or Z depth to reposition, then click "
    "Preview to compute this region.")

# ── _on_export_clicked ──────────────────────────────────────────
#: export status line
STATUS_NOTHING_TICKED_TICK_PATCHES = (
    "Nothing ticked — tick the patches you want to export.")
#: export status line
STATUS_EXPORT_CANCELLED_NOTHING_WRITTEN = "Export cancelled — nothing written."

# ── _confirm_export ─────────────────────────────────────────────
#: confirm box
CONFIRM_EXPORT_LIBRARY = "Export to Library?"
#: confirm box; fills {n}, {listing}, {where}
CONFIRM_PATCH_ES_WILL_WRITTEN = (
    "{n} patch(es) will be written to disk. This is permanent — names are "
    "allocated now.\n\n{listing}{where}")

# ── _run_patch_export_loop ──────────────────────────────────────
#: progress-bar format; fills {i}, {total}
EXPORT_PROGRESS_FORMAT = "Exporting {i} of {total}  %p%"
#: export status line; fills {exported}, {total}
STATUS_EXPORT_FAILED_AFTER = "Export failed after {exported} of {total}."
#: export status line; fills {exported}, {total}
STATUS_EXPORT_STOPPED_AFTER_LEFT = (
    "Export stopped after {exported} of {total} — you left Step 1.")
#: export status line; fills {exported}, {noun}, {success_tail}
STATUS_EXPORTED = "Exported {exported} {noun}{success_tail}."

# ── _export_current_patch ───────────────────────────────────────
#: export status line
STATUS_NO_PATCH_SELECTED = "No patch selected."

# ── _on_export_all_ready_clicked ────────────────────────────────
#: export status line
STATUS_NO_EXTRACTED_PATCHES_AVAILABLE = "No extracted patches available."
#: export status line
STATUS_NO_ROIS_Z_RANGE = "No ROIs with Z-range set. Select Z-range first."

# ── _persist_patch_to_disk ──────────────────────────────────────
#: export status line
STATUS_NO_WORKSPACE_PATH_SET = "No workspace path set."
#: export status line; fills {patch_name}, {e}
STATUS_FAILED_EXPORT = "Failed to export {patch_name}: {e}"
#: export status line; fills {final_name}
STATUS_EXPORTED_SUCCESSFULLY = "Exported '{final_name}' successfully."

# ── _note_source_unloaded_on_reentry ────────────────────────────
#: amber source status line
SOURCE_AMBER_SOURCE_UNLOADED_WHEN_LEFT = (
    "Source unloaded when you left Step 1 — click Load to view it again.")

# ── start_up_refusal ────────────────────────────────────────────
#: words a helper returns for the screen
REFUSAL_NEEDS_MIGRATION = "it needs the migration Browse offers"
#: words a helper returns for the screen; fills {exc}
REFUSAL_MIGRATION_CHECK_FAILED = "the migration check failed ({exc})"
#: words a helper returns for the screen
REFUSAL_STATE_UNREADABLE = (
    "its step1_state.json cannot be read; Browse moves it aside and starts "
    "afresh")
#: words a helper returns for the screen
REFUSAL_STORE_RECORDS_STALE = (
    "its prepared-store records are out of date; Browse repairs them")

# ── on_workspace_browsed ────────────────────────────────────────
#: amber workspace status line
WORKSPACE_AMBER_FINISH_CANCEL_RUNNING_JOB = (
    "Finish or cancel the running job before changing the workspace.")


# ══════════════════════════════════════════════════════════════════════
# The capture view (_capture_widget.py)
# ══════════════════════════════════════════════════════════════════════

# ── _build_ui ───────────────────────────────────────────────────
#: window title; fills {patch_name}
CAP_WINDOW_TITLE = "Capture — {patch_name}"
#: text of `_status`
CAP_STATUS_GL_DISABLED = "Capture GL disabled (EPICYCLE_CAPTURE_NO_GL set)."
#: text of `_status`
CAP_STATUS_UNAVAILABLE_VISPY = "Capture view unavailable (vispy)."
#: text of `_status`
CAP_STATUS_UNAVAILABLE = "Capture view unavailable."
#: tooltip of `_mode_btn`
CAP_MODE_BTN_TIP = (
    "Point: click to move the crosshair.\nScrub: wheel = step depth; drag = "
    "scrub in-plane (crosshair locked to centre).")
#: tooltip of `_mode3d_combo`
CAP_MODE3D_COMBO_TIP = (
    "3-D render method: attenuated MIP (depth cue) or plain MIP.")
#: tooltip of `_cut_check`
CAP_CUT_CHECK_TIP = "Show the 3 translucent cut-plane quads at the cursor."

# ── _on_loaded ──────────────────────────────────────────────────
#: text of `_status`
CAP_STATUS_BUILDING_3D = "Building 3-D view…"

# ── _on_load_failed ─────────────────────────────────────────────
#: text of `_status`; fills {msg}
CAP_STATUS_COULD_NOT_LOAD = "Could not load patch:\n{msg}"

# ── _build_volume ───────────────────────────────────────────────
#: 3D-pane message
CAP_MSG_2D_PATCH = "2-D patch — no 3-D view"
#: 3D-pane message
CAP_MSG_NO_3D_GPU = "3-D volume unavailable on this GPU"
#: 3D-pane message
CAP_MSG_NO_3D = "3-D volume unavailable"

# ── _update_title ───────────────────────────────────────────────
#: text of `_title`; fills {patch_name}, {shape}, {z}, {y}, {x}
CAP_READOUT = "{patch_name}    (C,Z,Y,X)={shape}    cursor z={z} y={y} x={x}"


# ══════════════════════════════════════════════════════════════════════
# Large-data preparation settings (_largedata_config_dialog.py)
# ══════════════════════════════════════════════════════════════════════

# ── __init__ ────────────────────────────────────────────────────
#: window title
LD_TITLE = "Large-data preparation settings"
#: label; fills {cpu}, {total_gb}, {avail_gb}
LD_DETECTED = (
    "Detected: {cpu} cores · {total_gb:.0f} GB RAM ({avail_gb:.0f} GB free)")
#: label; fills {cpu}
LD_DETECTED_RAM_UNKNOWN = "Detected: {cpu} cores · RAM unknown"
#: label
LD_INTRO = (
    "Choose how much of your machine to use when converting a big stack for "
    "smooth viewing. A faster preset uses more cores and memory.")
#: tooltip of `preset_combo`
LD_PRESET_COMBO_TIP = (
    "Safe = 1 worker, most portable. Balanced = a few cores. Fast = all "
    "cores. They all write the file the same way — they differ only in how "
    "many cores are used while converting. Custom = set every value yourself.")
#: tooltip of `workers_spin`
LD_WORKERS_SPIN_TIP = (
    "Parallel workers — more = faster, uses more memory and CPU. Capped at "
    "your core count.")
#: tooltip of `chunk_combo`
LD_CHUNK_COMBO_TIP = (
    "How big a piece of the image is read or written at a time, as depth x "
    "height x width. A piece that is shallow but wide keeps scrolling "
    "through slices fast — looking at one slice only has to unpack a few "
    "slices' worth of depth instead of a deep block. 32 x 128 x 128 is the "
    "default and suits most images.")
#: tooltip of `downsample_spin`
LD_DOWNSAMPLE_SPIN_TIP = (
    "Coarsening factor per level — how much each overview level shrinks. 2 = "
    "halve each step (most levels); higher = fewer, coarser levels.")
#: tooltip of `min_size_spin`
LD_MIN_SIZE_SPIN_TIP = (
    "Smallest overview — stop making coarser levels once an axis would fall "
    "below this many voxels. Smaller = more overview levels.")
#: form row label
LD_MIN_SIZE_LABEL = "Smallest overview (min size)"


# ══════════════════════════════════════════════════════════════════════
# Module constants the panel, the controller and the capture view import
# ══════════════════════════════════════════════════════════════════════
#: the voxel line's words for a header value whose Z the file did not give
VOXEL_Z_ASSUMED_WORD = " · Z assumed"
#: the voxel line's tooltip for the same value
VOXEL_Z_ASSUMED_TIP = (
    "Z was set equal to the pixel size. Type the Z step, or press Enter in "
    "the Z box to confirm it.")
#: the whole voxel line for a header value over the print-resolution ceiling
#: (shown, never recorded)
VOXEL_OVER_CEILING_NOTE = (
    "read from file: a pixel size over 50 µm, likely print resolution — not "
    "recorded; type the real values")
#: the same line for a value you typed (kept, it is yours)
VOXEL_USER_OVER_CEILING_NOTE = (
    "your value is over 50 µm — likely a print resolution; type the real "
    "values")
#: a recorded value whose file now gives a print resolution (↺ would refuse it,
#: so it is not offered)
VOXEL_FILE_NOW_OVER_NOTE = (
    "recorded for this source · the file now says a pixel size over 50 µm, "
    "likely print resolution")
#: a header whose XY is fine but whose Z step is out of the boxes' range
VOXEL_Z_OUT_OF_RANGE_NOTE = (
    "the file's Z step ({z} µm) is out of range — type the values")
#: the voxel line's tooltip when Z is ImageJ's default depth (a stack saved by
#: ImageJ with no slice spacing); {depth} is "1 µm", or "1 unit" for a file in
#: another unit
VOXEL_Z_DEFAULT_DEPTH_TIP = (
    "The file records no slice spacing, so Z is ImageJ's default of {depth}. "
    "If your slices are a different distance apart, type the Z step; if "
    "{depth} is right, press Enter in the Z box to confirm it.")
#: the box lists' legend: the three box statuses by their line glyph
BOX_LEGEND = "─ new    ═ staged    ┈ captured"
#: always on the preview's success line: the two things no region can show (its
#: edges, a resize step)
PREVIEW_EDGE_CAVEAT = (
    "Edges of the region and any resize step still differ on the whole "
    "volume.")
#: the tail of a preview note naming a step this region cannot show honestly
PREVIEW_NOT_PREVIEWABLE = (
    "this region is too small to show this step honestly — the whole volume "
    "will look different")
#: the capture view's aspect note when the patch has no voxel size
CAP_NOTE_Z_UNKNOWN = "Z unknown · square voxels"
#: the capture view's aspect note when Z is drawn at the 20:1 limit
CAP_NOTE_ASPECT_LIMITED = "aspect limited to 20:1"
