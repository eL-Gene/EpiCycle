"""Step 3 Predict + Reconstruct: every sentence of the settings column.

Qt-free.  The words both steps share (the plain names, the seven groups,
the shared help lines, the preset names) live in
``ui_shell/_recon_settings_text.py`` and are used through
``STEP3_SETTING_KEYS``; this module holds what is Step 3's own -- the
description, the last-run item and its note, the channel items (Cellpose
codes), the cell width's line and warning (R2b), Step 3's own
help lines and the log lines of Start from.  Every sentence that reaches the
screen from the rebuilt code is a named constant here
(``test_step3_pr_text_literals.py``); the settings guide quotes them
(``test_step3_pr_guide_parity.py``).

Nouns: settings say "cells"; row counts say "labels".
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ..ui_shell import _recon_settings_text as R

# ── The column ────────────────────────────────────────────────────────
#: the description under the Settings header: with the run clause while
#: this run has a reconstruction, without it otherwise
S3_SETTINGS_DESC = (
    "Start from this run’s last reconstruction, or from a standard set.")
S3_SETTINGS_DESC_NO_RUN = (
    "Start from a standard set, then change what you need; any change "
    "makes it Custom.")
#: the Start from item
S3_PRESET_LAST_RUN = "This run’s last reconstruction"
#: under Start from, for a manifest older than R2c (no ``manifest_version``)
S3_LAST_RUN_NOTE = "Settings that run did not record are EpiCycle’s defaults."
#: in the note slot under Start from when the last-run item is picked after
#: its reconstruction was deleted (the item is then taken off the list)
S3_LAST_RUN_VANISHED = (
    "This run’s last reconstruction is no longer there; the settings were "
    "not changed.")
#: in the same slot when "u-Segment3D defaults" cannot be read here
#: (u-Segment3D is not importable, so its preset resolves to nothing)
S3_USEG3D_UNAVAILABLE = (
    "u-Segment3D is not installed here, so its defaults cannot be read; "
    "the settings were not changed.")
#: the grey engine names on the CLOSED Advanced header (batch size is at the
#: top level in Step 3, the owner's 2026-10-06 addition)
S3_ADVANCED_ENGINE = "method · n_cpu · u-Segment3D"
#: the cell width is in µm since R2b: Step 4's shared suffix
S3_CELL_WIDTH_SUFFIX = R.SEG_CELL_WIDTH_SUFFIX
#: under the width, for the highlighted (else the first) patch Predict
#: would run that has a voxel size: Step 4's shared line
S3_CELL_WIDTH_PX = R.SEG_CELL_WIDTH_PX
#: "Remove specks smaller than": its unit, its size at the voxel size of the
#: patch the cell width line names (a second tooltip line), and the two
#: sentences after a Reconstruct whose specks step removed most of what the
#: model found or every object (the log line per patch, then the status
#: line): Step 4's shared words
S3_SPECKS_SUFFIX = R.SEG_SPECKS_SUFFIX
S3_SPECKS_SIZE = R.SEG_SPECKS_SIZE
S3_SPECKS_DROPPED = R.SEG_SPECKS_DROPPED
S3_SPECKS_LOWER = R.SEG_SPECKS_LOWER
#: under it, amber, while the width is not Auto and a patch Predict would
#: run has no voxel size (that patch runs with the number as pixels)
S3_NO_VOXEL_WARNING = "No voxel size — cell width falls back to pixels."
#: B (board D): under the Even out brightness / Rescale ticks -- Cellpose's
#: two mask thresholds act only on the masks, and the 3D build computes none
S3_UNUSED_KNOBS_NOTE = (
    "Outline tolerance and cell confidence are not used by the 3D build, "
    "so they are not shown.")

#: Cellpose's channel codes, unchanged: the item's INDEX is
#: the code ``_collect_seg_config`` passes
S3_CHAN1_ITEMS = R.SEG_CODE_ITEMS_SEGMENT
S3_CHAN2_ITEMS = R.SEG_CODE_ITEMS_HELPER

# ── Step 3 widget names -> the shared keys ───────────────────
#: Step 3 keeps its own widget names; this alias map feeds the labels, the
#: help lines and the presets from the shared tables.
STEP3_SETTING_KEYS = {
    "diameter_sb": "cell_width_um_sb",
    "norm_cb": "normalize_cb",
    "rescale_cb": "rescale_cb",
    "batch_sb": "batch_size_sb",
    "method_combo": "method_combo",
    "n_cpu_sb": "n_cpu_sb",
    "flow_thresh": "flow_thresh_sb",
    "cellprob_thresh": "cellprob_sb",
}
for _name in R.STEP4_ADVANCED_LABELS:
    if _name not in STEP3_SETTING_KEYS.values():
        STEP3_SETTING_KEYS[_name] = _name
del _name

#: Step 3 widget -> (plain name, engine name), for the .frm4 rows
S3_ADVANCED_LABELS = {
    s3: R.STEP4_ADVANCED_LABELS[key]
    for s3, key in STEP3_SETTING_KEYS.items()
    if key in R.STEP4_ADVANCED_LABELS
}

# ── Help lines ─────────────────────────────────────────────────────────────
#: Step 3's own lines: where Step 3 differs from Step 4
S3_OWN_HELP_LINES = {
    "start_from_combo": (
        "Fill the settings below in one go: EpiCycle’s defaults, "
        "u-Segment3D’s defaults, or this run’s last reconstruction. You can "
        "still change any of them; the list then says Custom."),
    "chan1_combo": (
        "The channel that shows what this model finds: cell outlines for "
        "a cell model, nuclei for a nuclei model. As Cellpose’s code: 0 "
        "gray (all channels averaged), 1 red, 2 green, 3 blue."),
    "chan2_combo": (
        "An optional second channel that helps a cell model tell touching "
        "cells apart, usually the nuclei; 0 means none. A nuclei model "
        "needs none. With Channel to segment on 0: gray, this drop-down is "
        "not used."),
    # "diameter_sb": Step 3's own pixel line until R2b; since R2b the width
    # is in µm and the shared line (``cell_width_um_sb``) is Step 3's too
    # "rescale_cb": the prediction manifest records the resize RULE since
    # R2c, not the factor (that needs the model's trained size, R6), so
    # the shared line's "The factor used is recorded" is not true here yet
    # (R2c audit MED-1)
    "rescale_cb": (
        "Used only when no cell width is set. Ticked: the image goes to the "
        "model at its own scale. Unticked: the model resizes it by its own "
        "trained cell size. The rule used is recorded with the result."),
}

#: Step 3 widget -> help line: the shared lines through the alias map, then
#: Step 3's own over them.  The hidden knobs have none.
S3_HELP_LINES = {
    s3: R.RECON_HELP_LINES[key]
    for s3, key in STEP3_SETTING_KEYS.items()
    if key in R.RECON_HELP_LINES
}
S3_HELP_LINES.update(S3_OWN_HELP_LINES)

# ── Log lines of Start from ────────────────────────────────────────────────
S3_LOG_PRESET_APPLIED = "[SETTINGS] Start from: {preset}."
S3_LOG_PRESET_SKIPPED = "[SETTINGS] Start from: {name} was left as it was."
#: a preset value the widget could not take as given -- Qt clamped it to
#: the range or rounded it to the decimals, or the list / combo has no such
#: item (a method, a channel code); named, never dropped silently
S3_LOG_PRESET_INEXACT = (
    "[SETTINGS] Start from: {name} could not take {wanted}; it holds {got}.")
S3_LOG_CUSTOM_NOT_RESTORED = (
    "[SETTINGS] Start from was Custom; custom values are not saved, so the "
    "settings keep the values they have now.")
S3_LOG_RUN_NO_CHOICE = (
    "[SETTINGS] This run has no Start from choice saved; the settings keep "
    "the values they have now.")
S3_LOG_LAST_RUN_VANISHED = (
    "[SETTINGS] Start from: this run’s last reconstruction is no longer "
    "there, so it was taken off the list; the settings were not changed.")
S3_LOG_USEG3D_UNAVAILABLE = (
    "[SETTINGS] Start from: u-Segment3D defaults could not be read "
    "(u-Segment3D is not importable); the settings were not changed.")
S3_LOG_LAST_RUN_GONE = (
    "[SETTINGS] Start from was this run’s last reconstruction, which is no "
    "longer there; the settings keep the values they have now.")

# ── A new run's channels, the run's channel memory, one-channel patches ───
#: "Channel to segment" left blank (a Cellpose built-in records no
#: channels): the grey text the box shows until a channel is picked
S3_CHAN1_PLACEHOLDER = "pick a channel"
#: the New Run dialog, under its built-in model list
S3_NEW_RUN_BUILTIN_NOTE = (
    "A built-in model does not say which channel it reads. After creating "
    "the run, pick the channel to segment in Settings.")
#: ``{seg}`` / ``{helper}`` in the log lines: the box's item text, or this
#: word for a blank "Channel to segment"
S3_CHANNEL_BLANK = "blank"
S3_LOG_NEW_RUN_CHANNELS = (
    "[SETTINGS] New run {run}: channels from its model, channel to segment "
    "{seg}, helper {helper}.")
S3_LOG_NEW_RUN_PICK = (
    "[SETTINGS] New run {run}: its model does not record its channels; pick "
    "the channel to segment.")
#: a run with no channels saved and no prediction or reconstruction: its
#: boxes are filled from its model, as a new run's are (shown, not saved
#: until a channel is changed).  Each line is ``{head}`` + its own words;
#: the head names the run by its display name.  One head for every case:
#: the run's model and Start from are saved even when its channels are not.
#: "not predicted yet" also covers a run whose prediction / reconstruction
#: records all lack valid channels -- the seed reads such a record as no
#: record; the shorter words were kept on purpose
S3_LOG_SEED_HEAD = (
    "[SETTINGS] Step 3 run {run}: no channels saved for this run yet, and "
    "not predicted yet")
#: the channels its model was trained on
S3_LOG_SEED_CHANNELS = (
    "{head}, so the channels are the ones its model was trained on — "
    "channel to segment {seg}, helper {helper}. They follow the model "
    "until you change them or predict.")
#: ... a blank box: the model records no channels (a Cellpose built-in,
#: or no training config beside either view's weights)
S3_LOG_SEED_PICK = (
    "{head}, and its model does not record its channels; pick the channel "
    "to segment.")
#: ... the two views' models were trained on different channels
S3_LOG_SEED_DISAGREE = (
    "{head}, and its lateral and axial models were trained on different "
    "channels; pick the channel to segment.")
#: ... one view's model records its channels, the other's does not;
#: ``{with_view}`` / ``{without_view}`` are "lateral" / "axial"
S3_LOG_SEED_MIXED = (
    "{head}, and its {with_view} model records its channels but its "
    "{without_view} model does not; pick a trained model for the "
    "{without_view} view, or pick the channel to segment.")
#: ... a view has no model
S3_LOG_SEED_NO_MODEL = "{head}; pick a model for both views first."
#: the run's saved specks, put back while its channels come from its
#: model (the seed line says where those come from)
S3_LOG_RUN_SPECKS = (
    "[SETTINGS] This run’s settings: Remove specks smaller than {n} "
    "voxels.")
S3_LOG_NUCLEI_SPECKS = (
    "[SETTINGS] EpiCycle defaults for the nuclei model: Remove specks "
    "smaller than {n} voxels.")
S3_LOG_MODEL_OVERLAY = (
    "[SETTINGS] Another model picked: Remove specks smaller than is back to "
    "{n} voxels for it.")
S3_LOG_RUN_MEMORY = (
    "[SETTINGS] This run’s channels: channel to segment {seg}, helper "
    "{helper}; Remove specks smaller than {n} voxels.")
#: QC reads the channel of a patch with no recorded channels from the box;
#: a blank box is read as channel 0, and said so
S3_LOG_QC_BLANK_CHANNEL = (
    "[SETTINGS] Channel to segment is blank, so QC reads the first "
    "channel.")
S3_LOG_ONE_CHANNEL = (
    "[PREDICT] {patch} has one channel: predicted as 0: gray; the run keeps "
    "channel to segment {seg}.")

# ── Predict (R2b, R2c) ─────────────────────────────────────────────────────
#: the log line after a patch's arrays (and its prediction manifest) are
#: on disk -- the words it had before R2c
S3_LOG_CACHE_SAVED = "Prediction cache saved: {stem}"
#: one line per patch Predict runs with the width taken as pixels (R2b)
S3_LOG_WIDTH_IN_PIXELS = (
    "[PREDICT] {patch}: no voxel size; cell width taken as {px} pixels.")
# --- R3 ---
# The section's layout (brick R3):
# the run row, the Model and Patches cards on the left, the
# pinned foot under the settings, Session's pointer line.

# ── When saving the open edits fails ─────────────────────────────────────
#: shown (and logged) when the save that guards a move (switching the run,
#: converting the layout, leaving Step 3) fails: nothing moved, the edits
#: are still marked unsaved
S3_SAVE_FAILED = ("Your edits could not be saved, so nothing was changed. "
                  "Close any program that has the file open, then try again.")

#: a write of the QC table refused: the table in memory belongs to another
#: patch than the one the write would name (nothing was written)
S3_SAVE_REFUSED_OTHER_PATCH = (
    "Edits for {patch} were not written: they belong to another patch than "
    "the one in view. Open {patch} to save them, or discard them.")
#: leaving Step 3 (or changing the Session folder) refused while an
#: annotator operation is staged
S3_STAGED_WORK_OPEN = "Accept or reject the open edit first."

#: Reset to Predicted pressed while a save, a load or a job is running
S3_RESET_BUSY = "Reset waits for the running job. Try again after it."

#: Browse / Use another folder pressed while a Step 3 job runs
S3_BROWSE_LOCKED = ("A job is running in Step 3. Change the folder when it "
                    "has finished.")
#: the confirm when the 3D annotator is open
S3_BROWSE_CONFIRM_TITLE = "Change folder"
S3_BROWSE_CONFIRM_BODY = (
    "The 3D Curation Annotator is open. Changing the folder closes it. "
    "Work you saved stays where it is.")
S3_BROWSE_CONFIRM = "Change folder"

# ── The run row ────────────────────────────────────────────────────────────
#: "Step 3 run", not a bare "Run": a new project's run is "Default", and
#: Step 2 has runs of its own
S3_RUN_LABEL = "Step 3 run:"
S3_NEW_RUN_BTN = "New Run"
S3_MANAGE_RUNS_BTN = "Manage"

# ── The Model card ─────────────────────────────────────────────────────────
S3_MODEL_TITLE = "Model"
S3_MODEL_DESC = (
    "Two models predict the cells in 2D: one for top-down (XY) slices, one "
    "for side (XZ, YZ) slices.")
S3_MODEL_ACTIVE_LABEL = "Active:"
S3_MODEL_CHANGE_BTN = "Change…"
#: one neutral line per bucket, elided in the middle; the
#: full name is the line's tooltip
S3_MODEL_LAT_LINE = "lat: {name}"
S3_MODEL_AX_LINE = "ax: {name}"
#: a bucket with no model yet
S3_MODEL_NO_NAME = "none"
S3_MODEL_LAT_TIP = "Top-down (XY) model: {name}"
S3_MODEL_AX_TIP = "Side (XZ, YZ) model: {name}"
#: B (board D): under the two model lines, what the active models were
#: trained on (``_step3_rows.trained_line``; the Cellpose codes read from
#: the training config beside the weights).  ``{run}`` is
#: ``S3_MODEL_TRAINED_RUN`` for a Step 2 model, else empty.  Each channel
#: is named by the channel box's own item (``S3_CHAN1_ITEMS`` /
#: ``S3_CHAN2_ITEMS``), so the card and the box beside it never name the
#: same channel two ways.
#: no count: the named channels say how many there are (and the line keeps
#: to the card's wrapped-line room)
S3_MODEL_TRAINED_ON = "Trained on {names}{run}."
S3_MODEL_TRAINED_ONE = "Trained on {names}{run}."
S3_MODEL_TRAINED_RUN = " · Step 2 run “{run}”"
#: one trained channel: its role, then the box's item, "segment 2: green"
S3_MODEL_CHANNEL = R.SEG_TRAINED_CHANNEL
S3_MODEL_CHANNEL_JOIN = ", "
#: the roles by what the model does with the channel (the names are
#: historical: a nuclei model segments the nuclear stain)
S3_MODEL_ROLE_MEMBRANE = R.SEG_ROLE_SEGMENT
S3_MODEL_ROLE_NUCLEI = R.SEG_ROLE_HELPER
#: kept defined, no longer used
S3_MODEL_ROLE_GRAY = "grayscale"
#: the first code 0: every channel averaged into one image, the helper
#: ignored (whatever the second code is), so no channel is named
S3_MODEL_TRAINED_GRAY = (
    "Trained on one grayscale image (all channels averaged){run}.")
S3_MODEL_GRAY_ITEM = R.SEG_TRAINED_GRAY_ITEM
#: grey: nothing is invented for a built-in model or a missing config
S3_MODEL_TRAINED_UNKNOWN = (
    "The channels this model was trained on are not recorded.")
#: the two models disagree: BOTH sets are named; ``{runs}`` is
#: ``S3_MODEL_TRAINED_DIFFER_RUNS`` / ``_RUN`` for Step 2 models, else empty
S3_MODEL_TRAINED_DIFFER = "Trained on lateral {lat} · axial {ax}.{runs}"
S3_MODEL_TRAINED_DIFFER_RUNS = " Step 2 runs “{lat}” / “{ax}”."
S3_MODEL_TRAINED_DIFFER_RUN = " Step 2 run “{run}”."

# ── The Patches card ───────────────────────────────────────────────────────
S3_PATCHES_TITLE = "Patches"
S3_PATCHES_DESC = "Ticked patches are the ones Predict and Reconstruct run on."
S3_TICK_ALL_LINK = "Tick all unprocessed"
S3_UNTICK_ALL_LINK = "Untick all"
#: the ticked lines, one per button; " · {k} protected" only when k > 0
S3_TICKED_PREDICT = "Predict: {n} ticked"
S3_TICKED_PROTECTED = " · {k} protected"
S3_TICKED_RECONSTRUCT = "Reconstruct: {m} ready of {n} ticked"

# ── The pinned foot ────────────────────────────────────────────────────────
S3_PREDICT_BTN = "Predict Selected"
S3_RECONSTRUCT_BTN = "Reconstruct Selected"
S3_CANCEL_BTN = "Cancel"
S3_VIEW_BTN = "View"
#: the foot's gate sentences (Step 4's ``_refresh_segment_gates`` in Step
#: 3's words), first that applies wins
S3_GATE_PICK_MODEL = "Pick a model first."
S3_GATE_NOTHING_TICKED = "Tick a patch to run."
S3_GATE_NONE_RUNNABLE = "Every ticked patch is protected."
#: when Predict can run: the idle line, then why Reconstruct is grey
S3_GATE_READY = "Ready · {n} ticked"
S3_GATE_NOTHING_TO_RECONSTRUCT = "Predict the ticked patches first."
S3_GATE_JOIN = " · "
#: B (board D): the idle line says what a ticked protected patch does --
#: " · 1 protected (finalized) is skipped"; the statuses are the ones the
#: protected patches have, joined by ``S3_GATE_STATUS_JOIN``
S3_GATE_SKIPPED = "{k} protected ({statuses}) is skipped"
S3_GATE_SKIPPED_PLURAL = "{k} protected ({statuses}) are skipped"
S3_GATE_STATUS_JOIN = ", "
#: the same without the statuses -- for a foot too narrow for two lines
S3_GATE_SKIPPED_SHORT = "{k} protected is skipped"
S3_GATE_SKIPPED_SHORT_PLURAL = "{k} protected are skipped"
#: "Channel to segment" is blank and a ticked patch has more than one
#: channel (Step 4's ``SEG_PICK_CHANNEL``, the same sentence)
S3_GATE_PICK_CHANNEL = "Pick the channel to segment."
#: the ready line's sentence for ticked patches that have one channel: they
#: run as gray whatever the boxes say, and the boxes are left as they are.
#: One sentence per state: it is not added after
#: ``S3_GATE_NOTHING_TO_RECONSTRUCT`` (the two would not fit the foot's two
#: lines in the 578 px dock)
S3_GATE_ONE_CHANNEL = "{patch}: one channel, runs as 0: gray."
S3_GATE_ONE_CHANNEL_PLURAL = "{k} patches: one channel, run as 0: gray."

#: a Session-list click on a predicted (or further) patch: its cached
#: predictions restored, or none on disk (the words they had before R3)
#: a Session click on a patch whose predictions are on disk (A2 fold: the
#: click only checks the files -- nothing is restored any more)
S3_STATUS_PREDICTIONS_CACHED = "Predictions cached for {patch}"
S3_STATUS_NO_CACHE = "Status: {status} (no cache)"
S3_LOG_PREDICTIONS_CACHED = "Cached predictions found: {patch}"

# ── Help lines of the run row, the cards and the foot ──────────────────────
S3_LAYOUT_HELP_LINES = {
    "run_picker_combo": (
        "The run you are working in: one pair of models at a time "
        "(Change… swaps them), with its own predictions, reconstructions and "
        "curation. Switch to work "
        "on another run without disturbing the others."),
    "new_run_button": "Make a new run with its own model and results.",
    "manage_runs_button": (
        "Rename, archive or delete the runs of this workspace."),
    "model_change_btn": (
        "Pick the two models: a refined model, a Cellpose built-in, or a "
        "model file on disk."),
    # V1: the ticks are the choice (S3_LIST_HELP / S3_TICK_ALL_HELP below)
    "predict_selected_btn": (
        "Runs the 2D model on every slice of the ticked patches in all "
        "three views and saves the cell probability and flows. Accepted and "
        "finalized patches are skipped."),
    "reconstruct_selected_btn": (
        "Joins the slices' probability maps and flows into 3D objects "
        "(u-Segment3D). A patch must be predicted first."),
    "pipeline_cancel_btn": (
        "Stops a Predict after the slice it is working on, and a "
        "Reconstruct after the patch it is working on."),
    "view_reconstructed_button": (
        "Shows the highlighted patch’s 3D labels over its image in the "
        "viewer."),
}

# ── Session ────────────────────────────────────────────────────────────────
#: where the hidden Model Status block was (P6)
S3_SESSION_MODEL_POINTER = (
    "The model is chosen in Predict + Reconstruct, above its patch list.")
# --- V1 ---
# The Patches card's painted rows, the ticks, the lock line and Forget.

# ── The rows ───────────────────────────────────────────────────────────────
#: the shape line under the status word, from the patch's reconstruction
#: manifest (never a TIFF header on the main thread); nothing without one
S3_ROW_SHAPE = "{z}×{y}×{x} · {n} labels"
S3_ROW_SHAPE_NO_COUNT = "{z}×{y}×{x}"
#: under an accepted / finalized row (row 20); the sentence is its tooltip
S3_ROW_PROTECTED = "protected"
S3_ROW_PROTECTED_TIP = (
    "{status} — protected; Reset to Predicted in Curation to redo it")
#: a patch whose file is gone (row 27): the row stays, untickable
S3_PATCH_MISSING = "The patch file is missing."
#: the sign in front of a row's amber line
S3_WARN_SIGN = "⚠ "
#: a ticked patch with curation edits (row 20)
S3_CHIP_HAS_CURATION = "has curation"
#: help on the row's painted parts (the shared delegate's keys)
S3_ROW_HELP_LINES = {
    "row_tick": (
        "Tick the patches Predict and Reconstruct run on. Accepted, "
        "finalized and missing patches cannot be ticked."),
    "row_chip": (
        "This patch has curation edits; running it again replaces them."),
}
#: the list and the link, now that the ticks are the choice
S3_LIST_HELP = (
    "Tick the patches to run on; Ctrl+A ticks every patch that can be "
    "ticked. Click a row to highlight it for View. Its eye shows what the "
    "patch has so far; right-click a row for its prediction and model "
    "details.")
S3_TICK_ALL_HELP = "Ticks every patch that has not been predicted yet."
S3_LAYOUT_HELP_LINES["_patch_state_list"] = S3_LIST_HELP
S3_LAYOUT_HELP_LINES["pr_tick_all_link"] = S3_TICK_ALL_HELP
S3_UNTICK_ALL_HELP = "Clears every tick in the list."
S3_LAYOUT_HELP_LINES["pr_untick_all_link"] = S3_UNTICK_ALL_HELP
#: under the list while Predict / Reconstruct runs (the ticked lines give
#: way to it; the mockup's board F)
S3_LOCK_LIST_NOTE = "You can still click rows and use View on finished patches."

# ── Re-running patches that already have results (row 20) ─────────────────
S3_REPREDICT_TITLE = "Predict Again"
S3_REPREDICT_BODY = (
    "These ticked patches already have results:\n\n{lines}\n\n"
    "Predicting again replaces their predictions. A reconstructed patch "
    "keeps its 3D labels and curation until you reconstruct it again.")
S3_REPREDICT_CONFIRM = "Predict again"
#: one line of the list above
S3_RERUN_LINE = "{patch} — {status}"

# ── The lock line (row 21) ─────────────────────────────────────────────────
#: jobs, in Step 4's form
S3_LOCK_PREDICT = (
    "Predicting — Cancel stops it after the current slice. The run, the "
    "ticks, the model and the settings are locked.")
#: the line a cancelled Predict ends on (done / total are patches)
S3_PRED_CANCELLED = "Segmentation cancelled: {done}/{total} patches done"
S3_LOCK_RECONSTRUCT = (
    "Reconstructing — Cancel stops it after the current patch. The run, "
    "the ticks, the model and the settings are locked.")
S3_LOCK_LOADING = "Loading a patch — wait for it to finish."
S3_LOCK_CURATION_BUSY = (
    "A curation step is running — wait for it to finish.")
S3_LOCK_TRAINING = (
    "Training a model — wait for it to finish, or stop it in Model "
    "Refinement.")
S3_LOCK_PAIRS = (
    "Extracting training pairs — wait for it to finish.")
S3_LOCK_COMMIT = "Committing the triage — wait for it to finish."
S3_LOCK_SAVE = "Saving the curation — wait for it to finish."
S3_LOCK_EXTRACT_ALL = "Measuring every patch — wait for it to finish."
S3_LOCK_QC_EXTRACT = "Measuring the cells — wait for it to finish."
#: annotator sessions, in the imperative (they grey nothing here)
S3_LOCK_REFINE = (
    "A refine step is staged in the annotator — Accept or Discard it there.")
S3_LOCK_RESHAPE = (
    "A split is open in the annotator — Accept or Discard it there.")
S3_LOCK_ADD = (
    "An Add box is open in the annotator — finish it first: press Accept, "
    "or Discard a result and close the box, on the Add tab.")
S3_LOCK_BATCH_REFINE = (
    "Batch Refine is open in the annotator — finish or close it there.")
#: flag -> sentence, in priority order (specific first, ``_curation_busy``
#: last); the first set flag wins
S3_LOCK_SENTENCES = (
    ("_prediction_running", S3_LOCK_PREDICT),
    ("_reconstruction_running", S3_LOCK_RECONSTRUCT),
    ("_refinement_running", S3_LOCK_TRAINING),
    ("_extraction_running", S3_LOCK_PAIRS),
    ("_extract_all_running", S3_LOCK_EXTRACT_ALL),
    ("_qc_extract_running", S3_LOCK_QC_EXTRACT),
    ("_commit_triage_in_flight", S3_LOCK_COMMIT),
    ("_save_in_flight", S3_LOCK_SAVE),
    ("_refine_running", S3_LOCK_REFINE),
    ("_reshape_running", S3_LOCK_RESHAPE),
    ("_add_mode_running", S3_LOCK_ADD),
    ("_batch_refine_running", S3_LOCK_BATCH_REFINE),
    ("_patch_load_in_flight", S3_LOCK_LOADING),
    ("_curation_busy", S3_LOCK_CURATION_BUSY),
)
#: the two families (a test holds every flag to one of them)
S3_LOCK_SESSION_FLAGS = frozenset({
    "_refine_running", "_reshape_running", "_add_mode_running",
    "_batch_refine_running"})
#: flags whose line shows only after a short wait (they are often brief)
S3_LOCK_DELAYED_FLAGS = frozenset({"_patch_load_in_flight",
                                   "_curation_busy"})
S3_LOCK_DELAY_MS = 300

# ── Forget this patch ───────────────────────────────────────
S3_FORGET_MENU = "Forget this patch…"
S3_FORGET_TITLE = "Forget This Patch"
S3_FORGET_BODY = (
    "{patch} ({status} in this run) is no longer on disk. Forgetting it "
    "moves this run’s files for it to the trash folder:\n\n{items}\n\n"
    "Kept: the snapshots and the training archive, and every other run’s "
    "files. Everything moved can be put back from\n{trash}")
S3_FORGET_NOTHING_ON_DISK = "(no files of this run on disk)"
S3_FORGET_ITEM = "• {what}"
S3_FORGET_CONFIRM = "Forget"
S3_FORGET_DONE = "Forgot {patch}: {n} item(s) moved to {trash}."
S3_FORGET_PARTIAL = (
    "Forgetting {patch} stopped after {n} of {total} item(s); they are in "
    "{trash} and the patch is still listed.")
S3_FORGET_REFUSED_LOCKED = "Wait for the running work to finish first."
S3_FORGET_REFUSED_UNSAVED = (
    "Save or discard this patch’s curation first.")
S3_FORGET_REFUSED_PRESENT = "The patch file is there; nothing to forget."
#: the items the confirm names, as found on disk
S3_FORGET_WHAT = {
    "recon": "the 3D labels and their manifest",
    "features": "the measured features",
    "curation": "the curation",
    "predictions": "the prediction cache",
    "pairs": "the refinement pairs",
}
#: a click on a missing patch in Curation's list
S3_CURATION_MISSING_REFUSED = S3_PATCH_MISSING
#: the log lines of Forget and of a run that met a missing file
S3_LOG_SKIPPED_MISSING = "Skipped {n} patch(es) whose file is missing"
S3_LOG_FORGOT = "Forgot {patch}: {n} item(s) moved to {trash}"
S3_LOG_FORGET_FAILED = "[ERROR] Forget {patch}: {error}"
S3_LOG_FORGET_STOPPED = "[ERROR] Forget {patch} stopped: {error}"
# --- V2 ---
# Session's and Curation's rows on the shared painter, with the pictures.

# ── The pictures (moved here from ``_step3_thumbs.py``) ────────────────────
#: the tooltip of a row's picture
S3_THUMB_TIP = ("The middle slice of the raw patch: channel 0 magenta, "
                "channel 1 green, a third channel blue; one channel in "
                "inferno, dark purple to yellow.")
#: the tooltip while the picture is being drawn
S3_THUMB_PENDING = "The picture of this patch is being drawn."
#: the tooltip when no picture could be drawn; ``{reason}`` is a sentence
S3_THUMB_FAILED = "No picture: {reason}"
#: the reason when the worker gave none
S3_THUMB_FAIL_UNKNOWN = "The patch file could not be read."
#: the shared worker's four reasons speak of a "stack" (Step 4's word);
#: keyed by the shared constant's NAME, Step 3's rows say "patch"
S3_THUMB_REASONS = {
    "THUMB_FAIL_MISSING": "The patch file is missing.",
    "THUMB_FAIL_UNREADABLE": "The patch file could not be read.",
    "THUMB_FAIL_AXES": "The patch's axes do not fit the file.",
    "THUMB_FAIL_ENCODE": "The patch could not be drawn.",
}
#: the console line of a picture that could not be drawn
S3_LOG_THUMB_FAILED = "[STEP3-THUMB] {patch}: {reason}"

# ── Session's rows ─────────────────────────────────────────────────────────
#: between the parts of a row's second line
S3_LINE_SEP = " · "
#: the parts of Session's second line, each only when known: the axes, the
#: shape (``S3_ROW_SHAPE_NO_COUNT``), these two, and from R7 the spacing
S3_SESSION_CHANNELS = "{c} ch"
S3_SESSION_LABELS = "{n} labels"
#: Session's Workspace card (A2, board B): its title and its words
S3_SESSION_WORKSPACE_TITLE = "Workspace"
S3_SESSION_WORKSPACE_DESC = (
    "The project folder every step reads and writes. Shared with Steps 1, "
    "2 and 4.")
#: the Patches card over Session's patch list (A2, board B) and its ``?``
S3_SESSION_PATCHES_TITLE = "Patches"
S3_SESSION_PATCHES_DESC = (
    "Patches you extracted in Step 1 (Project Setup). Each row shows the "
    "patch's voxel size; you tick patches in Predict + Reconstruct.")
#: the header count line under the description -- each clause only when
#: above 0 (:func:`session_header_counts`); the last one amber
S3_SESSION_HEADER_COUNTS = (
    "{n} patches · {c} curating · {f} finalized · {v} without a voxel size")
S3_SESSION_HEADER_ONE = "1 patch"
S3_SESSION_HEADER_PATCHES = "{n} patches"
S3_SESSION_HEADER_CURATING = "{n} curating"
S3_SESSION_HEADER_FINALIZED = "{n} finalized"
S3_SESSION_HEADER_NO_VOXEL = "{n} without a voxel size"
S3_SESSION_HEADER_EMPTY = "No patches yet."
#: the empty list's lines (board B, state A)
S3_SESSION_EMPTY_LINES = (
    "No patches yet.",
    "Patches you extract in Step 1 appear here.",
    "You have not extracted any yet — or use a folder of .tif patches.")
#: under the list: the folder button and the dim sentence beside it
S3_SESSION_USE_FOLDER_BTN = "Use another folder…"
S3_SESSION_USE_FOLDER_TIP = (
    "Read the patches from another folder of .tif files instead.")
S3_SESSION_USING_DEFAULT = "Using the patches from Project Setup."
S3_SESSION_USING_FOLDER = "Using {folder}."
#: the help lines of a Session row's eye, inline button and tier counts
S3_SESSION_EYE_TIP = (
    "View this patch's reconstruction in the viewer (the same as View in "
    "Predict + Reconstruct).")
S3_SESSION_TIERS_TIP = (
    "Labels per tier in this patch's saved features: curated, good, review, "
    "bad, garbage. They change when the features on disk change.")
#: the help line of Session's patch list
S3_SESSION_LIST_HELP = (
    "The patches Step 3 reads, with a picture of each one's middle slice. "
    "Click a patch to make it the active one.")
#: the Pipeline status block (board B)
S3_PIPELINE_TITLE = "Pipeline status"
S3_PIPELINE_DESC = "Patch counts in this run."
S3_PIPELINE_COUNTERS = ("Unprocessed:", "Predicted:", "Reconstructed:",
                        "Curating:", "Accepted:", "Finalized:")
S3_PIPELINE_LAST_ACTIVITY = "Last activity:"
S3_PIPELINE_RESUME = "Resume:"
S3_PIPELINE_SEP = "·"


def session_header_counts(n: int, curating: int = 0, finalized: int = 0,
                          no_voxel: int = 0) -> tuple:
    """Session's header count line as ``(head, amber)``: "{n} patches ·
    {c} curating · {f} finalized · " and the amber "{v} without a voxel
    size", each clause only when above 0; ``("No patches yet.", "")`` for
    an empty list."""
    if n <= 0:
        return S3_SESSION_HEADER_EMPTY, ""
    parts = [S3_SESSION_HEADER_ONE if n == 1
             else S3_SESSION_HEADER_PATCHES.format(n=n)]
    if curating > 0:
        parts.append(S3_SESSION_HEADER_CURATING.format(n=curating))
    if finalized > 0:
        parts.append(S3_SESSION_HEADER_FINALIZED.format(n=finalized))
    head = S3_LINE_SEP.join(parts)
    if no_voxel > 0:
        return head + S3_LINE_SEP, S3_SESSION_HEADER_NO_VOXEL.format(
            n=no_voxel)
    return head, ""

# ── Curation's rows ────────────────────────────────────────────────────────
#: the marks on line 2 of a Curation row (today's words): its cells were
#: measured, and it was edited in this session
S3_CURATION_TAG_QC = "✔QC"
S3_CURATION_TAG_EDITED = "ed"

# ── The Curate box: its line and its buttons' help (the guide's words) ──────
#: the line under the Curate title
S3_CURATE_DESC = (
    "Click a patch, open it in the 3D annotator, fix its labels, then save.")
S3_CURATE_SAVE_TIP = (
    "Write this patch's labels and tiers to file. Clickable while a change "
    "is unsaved.")
S3_CURATE_UNDO_TIP = (
    "Take back the last edit, delete or navigator mark, up to 20 steps. "
    "Tier changes on the plot: Undo assign.")
S3_CURATE_ACCEPT_TIP = (
    "Save, then sign this patch off as accepted. New Predict and "
    "Reconstruct runs skip it.")
S3_CURATE_FINALIZE_TIP = (
    "Save, then set this patch to finalized: its labels become training "
    "data in Model Refinement, and new runs skip it.")
S3_CURATE_RESET_TIP = (
    "Delete the selected patches' 3D labels, edits and feature table with "
    "tiers. Only the 2D predictions stay, to reconstruct again.")
S3_CURATE_COMMIT_TIP = (
    "Delete every label in the garbage tier, then save the patch. It asks "
    "nothing first, and Undo cannot bring them back.")
#: the Reset to Predicted question's line for what it always deletes
S3_RESET_TABLES_LINE = "• Their feature tables, tiers included, are deleted too."
# --- R6 ---
# Model provenance:
# the "made by" chip on the Patches rows, the ⓘ and the details window.
# Folded here from R6a's ``_step3_provenance_text`` (deleted).

# ── The chip (on screen) ────────────────────────────────────────────
#: the chip on a Predict + Reconstruct row; ``{short}`` = the lateral
#: model's name, elided (``_model_provenance.short_name``)
MADE_BY = "made by {short}"
#: a patch with no recorded block (predicted before R6)
MADE_BY_UNKNOWN = "made by: unknown (predicted before 2026-10)"
#: the longest model name the chip carries before it is elided
SHORT_NAME_MAX = 28
#: the elision mark
ELLIPSIS = "…"
#: the chip, amber-bordered, when the recorded model is not the active one
#: (``{made_by}`` = ``MADE_BY`` filled in)
S3_MADE_BY_NOT_ACTIVE_TAIL = " — not the active model"
S3_MADE_BY_NOT_ACTIVE = "{made_by}" + S3_MADE_BY_NOT_ACTIVE_TAIL
#: help on the chip and on the ⓘ (the shared painter's keys)
S3_ROW_HELP_LINES["row_made_by"] = (
    "The model that predicted this patch. An amber border means it is not "
    "the model now active above. Right-click for the model details.")
S3_ROW_HELP_LINES["row_tiers"] = S3_SESSION_TIERS_TIP     # (audit L8)
#: the ⓘ's own line: the glyph gave its slot to the eye, so no row draws it
#: any more (the painter knob stays; a later tidy removes both)
S3_ROW_HELP_LINES["row_info"] = (
    "Opens the details of the model that predicted this patch, with notes "
    "you can keep.")

# ── The kinds (kinds) ───────────────────────────────────────────────
#: one plain word per kind, shown in the details window beside the view
KIND_WORDS = {
    "pretrained": "Cellpose built-in model",
    "bootstrap": "Step 2 round model",
    "domain_specialized": "Step 2 round model, started from a refined "
                          "model or another run",
    "refined": "Step 3 refined model",
    "external": "Model file from outside EpiCycle",
    "unknown": "Unknown model",
}

# ── What ``view_record`` writes into ``extra.error`` ──────────────────────
#: the model file is gone (or the path is empty)
ERR_MODEL_MISSING = "The model file was not found."
#: a manifest sits beside the weights but cannot be read as one
ERR_MANIFEST_UNREADABLE = "The model's manifest could not be read."

# ── The details window ──────────────────────────────────────────────
PROV_WINDOW_TITLE = "Model details"
#: the window's title and first line; ``{patch}`` = the patch name
PROV_TITLE = "The model that made {patch}"
PROV_HEADER = PROV_TITLE
PROV_VIEW_LATERAL = "Lateral model (XY)"
PROV_VIEW_AXIAL = "Axial model (XZ, YZ)"
#: the section listing what the record holds beyond the two models (a
#: key a later version writes); shown only when there is one
PROV_RECORD = "Other details"
PROV_NOTES = "Notes"
PROV_NOTES_HINT = "Anything worth keeping with this patch's model."
PROV_SAVE = "Save notes"
PROV_CLOSE = "Close"
#: Save greyed under the lock (row 21) -- written ON SCREEN, since Qt shows
#: no tooltip on a disabled widget
PROV_LOCKED = ("Notes cannot be saved while Predict or Reconstruct runs; "
               "they can be read.")
PROV_SAVED = "Notes saved."
#: the caller's ``on_save`` answered with no reason
PROV_SAVE_FAILED = "The notes could not be saved; see the log."
#: an empty value (the prediction window's meta line)
PROV_EMPTY = "—"
#: a fact the record does not hold, in the details window: never a blank
PROV_NOT_RECORDED = "not recorded"
#: a view the block does not carry
PROV_VIEW_MISSING = "Not recorded."
#: a patch with no block at all
PROV_NO_BLOCK = ("No model was recorded for this patch: it was predicted "
                 "before 2026-10.  Notes saved here are kept with it.")
#: Save refused: the window's patch is not in this workspace / run any more
PROV_SAVE_GONE = "This patch is no longer in the open run; nothing was saved."
#: the log lines of a save
S3_LOG_PROV_SAVED = "Model notes saved for {patch}"
S3_LOG_PROV_SAVE_FAILED = "[ERROR] Model notes for {patch}: {error}"

#: the line under the title: when the model was recorded (``{when}``: local
#: time, "2026-10-27 05:48")
PROV_RECORDED_WHEN = "Recorded when this patch was predicted: {when}."
#: a record a later version added for a patch predicted before records
#: (shown in place of the time line: the time is when it was added)
PROV_BACKFILLED = ("This record was added later; the model that predicted "
                   "this patch was not recorded.")
#: the axial view's section when both views used the very same model
PROV_SAME_AS_LATERAL = "The same model as the lateral view."
#: a Cellpose built-in model has no file of its own
PROV_BUILTIN_FILE = "built into Cellpose (no file)"
#: a path row's button, and the line once it has copied
PROV_COPY_PATH = "Copy path"
PROV_COPY_PATH_TIP = "Copies the full path of this file."
PROV_PATH_COPIED = "Path copied."
#: the fold at the foot of the listing: the record exactly as saved
PROV_RAW_SHOW = "▸ Show the raw record"
PROV_RAW_HIDE = "▾ Hide the raw record"
PROV_RAW_TIP = ("The record exactly as it is saved with the patch, for "
                "support.")
#: a yes / no value
PROV_YES = "yes"
PROV_NO = "no"
#: "Made in": where the model was trained, in parts joined by ", "
PROV_MADE_IN_STEP2 = "Step 2 run “{run}”"
PROV_MADE_IN_STEP3 = "Step 3 run “{run}”"
PROV_MADE_IN_BUNDLE = "refined model “{bundle}”"
PROV_MADE_IN_VIEW = "{view} view"
PROV_MADE_IN_ROUND = "round {round}"
#: the training's last loss (``{train}`` / ``{val}``: a number, or "not
#: recorded")
PROV_LOSS = "training {train} · validation {val}"
#: a file's size in megabytes, or in kilobytes under one megabyte
PROV_SIZE_MB = "{mb} MB"
PROV_SIZE_KB = "{kb} KB"
#: the device a model was trained on, when it is recorded as a code
PROV_DEVICE_GPU = "GPU ({device})"
PROV_DEVICE_CPU = "processor ({device})"
#: the software a model was trained with, one part per version recorded
PROV_SOFTWARE_PARTS = {
    "cellpose_version": "Cellpose {v}",
    "torch_version": "PyTorch {v}",
    "python_version": "Python {v}",
}
#: the tool that ran a model (``backend``), by its recorded name
PROV_BACKENDS = {"cellpose": "Cellpose"}
#: how a model's training started (``init.mode``), shown only when the
#: record has no sentence of its own for it
PROV_INIT_MODES = {
    "scratch": "random weights",
    "pretrained": "a Cellpose built-in model",
    "cellpose": "a Cellpose built-in",
    "inherited": "an earlier round, or another run",
    "cross_bucket": "from another view's run",
    "browse": "a model file",
    "custom": "a model file you picked",
    "step3_refined": "a Step 3 refined model",
    "step2_run": "a Step 2 run's model",
    "?": PROV_NOT_RECORDED,
}
#: every row's label, by what it shows; a key not named here is shown in
#: words made from its own name ("cell_size" → "Cell size")
PROV_ROW_LABELS = {
    "name": "Model",
    "kind": "Type",
    "path": "File",
    "made_in": "Made in",
    "trained_channels": "Channels",
    "backend": "Tool",
    "extra.training.channels_used": "Channel names",
    "extra.training.n_train_pairs": "Training slices",
    "extra.training.n_val_pairs": "Validation slices",
    "extra.training.n_epochs": "Training passes",
    "extra.created_at": "Date trained",
    "extra.last_updated": "Last changed",
    "extra.init.init_combo_text": "Started from",
    "extra.init.mode": "Started from",
    "extra.init.path": "Starting model file",
    "extra.inherited_from.run": "Inherited from run",
    "extra.inherited_from.run_bucket": "Inherited view",
    "extra.inherited_from.run_round_id": "Inherited round",
    "extra.inherited_from.bucket": "Inherited view",
    "extra.inherited_from.step3_bundle": "Inherited refined model",
    "extra.inherited_from.step3_bucket": "Inherited view",
    "extra.inherited_from.external_path": "Inherited model file",
    "extra.inherited_from.external_label": "Inherited model",
    "extra.final_loss": "Final loss",
    "software": "Software",
    "extra.environment.device": "Computer",
    "extra.environment.platform": "System",
    "fingerprint.size": "File size",
    "fingerprint.mtime_ns": "File saved",
    "extra.model_manifest": "Training record",
    "extra.error": "Problem",
}

#: the words the details window takes (``texts=``); a test holds every key
#: to a constant above
DIALOG_TEXTS = {
    "header": PROV_HEADER,
    "lateral": PROV_VIEW_LATERAL,
    "axial": PROV_VIEW_AXIAL,
    "record": PROV_RECORD,
    "notes": PROV_NOTES,
    "notes_hint": PROV_NOTES_HINT,
    "save": PROV_SAVE,
    "close": PROV_CLOSE,
    "locked": PROV_LOCKED,
    "saved": PROV_SAVED,
    "save_failed": PROV_SAVE_FAILED,
    "empty": PROV_NOT_RECORDED,
    "view_missing": PROV_VIEW_MISSING,
    "no_block": PROV_NO_BLOCK,
    "kinds": KIND_WORDS,
    "recorded_when": PROV_RECORDED_WHEN,
    "backfilled": PROV_BACKFILLED,
    "same_as_lateral": PROV_SAME_AS_LATERAL,
    "copy_path": PROV_COPY_PATH,
    "copy_path_tip": PROV_COPY_PATH_TIP,
    "path_copied": PROV_PATH_COPIED,
    "raw_show": PROV_RAW_SHOW,
    "raw_hide": PROV_RAW_HIDE,
    "raw_tip": PROV_RAW_TIP,
}
# --- R7 ---
# Per-patch voxel size (brick R7):
# Session's spacing line, Set spacing… (its button, the row
# menu, the dialog's words, the confirm), the readers' log lines and QC
# Settings' fallback line.  Folded here from R7a's ``_step3_spacing_text``
# (deleted in R7w).  Step 3 may not import a Step 4 module, so these are
# Step 3's own; they match Step 4's ``ROW_SPACING_*`` / ``SPACING_*`` where
# the meaning is the same.

# ── Session's row (the spacing part of line 2) ─────────────────────────────
S3_ROW_SPACING_STEP1 = "{z} × {y} × {x} µm (from Step 1)"
S3_ROW_SPACING_FILE = "{z} × {y} × {x} µm (from the file)"
S3_ROW_SPACING_USER = "{z} × {y} × {x} µm (set by you)"
#: the amber word of a patch with no voxel size (it runs in voxels)
S3_ROW_SPACING_NONE = "voxels"
S3_ROW_SPACING_BY_SOURCE = {"step1": S3_ROW_SPACING_STEP1,
                            "file": S3_ROW_SPACING_FILE,
                            "user": S3_ROW_SPACING_USER}
#: a Step 1 value whose Z the file did not give (Step 1 set Z equal to the
#: pixel size): usable, but said -- first, so a narrow row keeps it -- in
#: amber on Session's and Curation's rows
S3_ROW_SPACING_STEP1_Z_ASSUMED = "Z assumed · {z} × {y} × {x} µm (from Step 1)"
#: the tooltip of such a row
S3_ROW_SPACING_Z_ASSUMED_TIP = (
    "The file gave no Z step. Z was filled in: the pixel size, or "
    "ImageJ's default depth of 1 unit. If that is right, press Enter in "
    "Step 1's Z field to confirm it. If your slices are further apart, "
    "type the Z step there, or use Set spacing….")
#: the row's tooltip on the amber word
S3_ROW_SPACING_NONE_TIP = (
    "No voxel size — features are measured in voxels. Set spacing… gives "
    "this patch its own.")

# ── Set spacing… (Session's button and row menu) ───────────────────────────
S3_SET_SPACING_BTN = "Set spacing…"
S3_MENU_SET_SPACING = "Set spacing…"
S3_SET_SPACING_TIP = "Set the voxel size of the highlighted patches."
S3_SET_SPACING_NEEDS_PATCH = "Highlight a patch to set its voxel size."
S3_SPACING_DIALOG_TITLE = "Set spacing"
S3_SPACING_DIALOG_DESC = "The voxel size of {n} patches."
#: R7w: several patches, each named (the dialog acts on ALL highlighted
#: rows); ``{names}`` is filled before the dialog fills ``{n}``
S3_SPACING_DIALOG_DESC_NAMED = "The voxel size of {n} patches: {names}."
S3_SPACING_DIALOG_DESC_ONE = "The voxel size of {name}."
S3_SPACING_Z_LABEL = "Z (µm):"
S3_SPACING_Y_LABEL = "Y (µm):"
S3_SPACING_X_LABEL = "X (µm):"
S3_SPACING_OK_BTN = "OK"
S3_SPACING_CANCEL_BTN = "Cancel"

# ── The confirm (Step 4's ``_apply_spacing`` confirm, Step 3's nouns) ─────
S3_SPACING_CHANGE_TITLE = "Voxel size changes"
S3_SPACING_CHANGE_CONFIRM_ONE = (
    "Changing this makes the measured features of {name} out of date. "
    "Extract them again to update them.")
S3_SPACING_CHANGE_CONFIRM = (
    "Changing this makes the measured features of {n} patches out of date: "
    "{names}. Extract them again to update them.")
#: how many names the confirm lists before "and {k} more"
S3_SPACING_CONFIRM_MAX_NAMES = 5
S3_SPACING_CONFIRM_MORE = "{names} and {k} more"
S3_SPACING_APPLY_BTN = "Change it"
S3_SPACING_SAVE_FAILED = (
    "The voxel size could not be saved. The log says why.")
S3_LOG_SPACING_SET = "[spacing] {patch}: {spacing}"

# ── The hint for a Step 1 patch with no voxel size ─────────────────────────
#: Step 1 writes its patch TIFFs with no voxel tags (the R2b-2 audit), so a
#: patch's size comes from Step 1's registry or the user; shown by the R7
#: wiring where a patch from Step 1 has none
S3_SPACING_NO_TAGS_HINT = (
    "Step 1's patch files carry no voxel size of their own. Set it on the "
    "source in Step 1, or here with Set spacing….")

# ── QC Settings (the dialog's spacing row) ─────────────────────────────────
QC_SPACING_FALLBACK = (
    "Used for patches with no voxel size of their own; set one per patch in "
    "Session.")

# ── QC Settings (one dim line under each extraction parameter) ─────────────
QC_EROSION_HINT = (
    "How many voxel layers count as the boundary of each object when the "
    "intensity features split it into boundary and interior.")
QC_RADIUS_HINT = (
    "How far, in voxels, to look for neighbours when counting them and "
    "measuring the nearest one.")
QC_EXCLUDE_BORDER_HINT = (
    "Objects touching any face of the stack never set the PCA; with this "
    "ticked they also stay out of the score's median and spread, then are "
    "scored like the rest.")
#: the feature catalogue's `?` beside the QC Score method (Step 4's Extract
#: Features window opens the same guide, on its top)
QC_CATALOGUE_GUIDE = "step3_feature_catalogue.md"
QC_CATALOGUE_TITLE = "Feature catalogue"
QC_CATALOGUE_TIP = "What each feature measures, and how the QC score is made"
QC_CATALOGUE_QC_SCORE_SECTION = "the-qc-score"
QC_CATALOGUE_TOP_SECTION = "how-to-read-this"
QC_INVERT_Z_HINT = (
    "Tick when the apical side is at the top slice instead of the bottom, so "
    "apical/basal features read the right way round.")

# ── QC Settings (the Intensity channels rows) ──────────────────────────────
#: a channel's row with no role in the active run, and with one
QC_CHANNEL_ROW = "Channel {i}"
QC_CHANNEL_ROW_ROLE = "Channel {i} ({role})"
#: the role words in the row (the channel boxes' own names)
QC_CHANNEL_ROLE_SEGMENT = "channel to segment"
QC_CHANNEL_ROLE_HELPER = "helper channel"
#: the row's tooltip: where its columns are, then the role's sentence
QC_CHANNEL_TIP_PREFIX = "Its columns start with {prefix}."
QC_CHANNEL_TIP_SEGMENT = "The active run segmented this channel."
QC_CHANNEL_TIP_HELPER = "The active run used this channel as its helper."


def _number(v: Any) -> str:
    return f"{float(v):.2f}"


def spacing_row_text(spacing: Optional[Dict[str, Any]]) -> str:
    """Session's spacing part for a ``patch_spacing`` entry, or
    ``S3_ROW_SPACING_NONE`` (the amber "voxels")."""
    if not isinstance(spacing, dict):
        return S3_ROW_SPACING_NONE
    zyx = spacing.get("zyx")
    try:
        z, y, x = (float(v) for v in zyx)
    except (TypeError, ValueError):
        return S3_ROW_SPACING_NONE
    if spacing_z_assumed(spacing):
        tpl = S3_ROW_SPACING_STEP1_Z_ASSUMED
    else:
        tpl = S3_ROW_SPACING_BY_SOURCE.get(spacing.get("source"),
                                           S3_ROW_SPACING_FILE)
    return tpl.format(z=_number(z), y=_number(y), x=_number(x))


def spacing_z_assumed(spacing: Optional[Dict[str, Any]]) -> bool:
    """True for a Step 1 value marked as having an assumed Z (display
    only: the mark is added when Session's rows are built, never stored)."""
    return (isinstance(spacing, dict) and spacing.get("source") == "step1"
            and spacing.get("z_assumed") is True)


def spacing_row_warn(spacing: Optional[Dict[str, Any]]) -> bool:
    """Whether the voxel-size line is amber: no voxel size, or a Step 1
    value with an assumed Z."""
    return (spacing_row_text(spacing) == S3_ROW_SPACING_NONE
            or spacing_z_assumed(spacing))


# ── S1: one voxel size per patch ─────
#: the row's tail when the patch's features were measured at another size
S3_ROW_MEASURED_TAIL = "measured at {z} × {y} × {x} µm"
#: the Extract Features dialog's read-only line (the source in the row's words)
S3_EXTRACT_SPACING_SOURCE = {"step1": "from Step 1", "file": "from the file",
                             "user": "set by you"}
S3_EXTRACT_SPACING_ONE = (
    "This patch: {z} × {y} × {x} µm ({source}) — used for the next extraction")
S3_EXTRACT_SPACING_NONE = (
    "No voxel size of its own: the file's tags, then the fallback below")
S3_EXTRACT_SPACING_MANY = (
    "{n} patches: {k} with their own voxel size, {m} use the fallback below")


def _three(raw):
    try:
        vals = [float(v) for v in (raw or ())]
    except (TypeError, ValueError):
        return None
    return vals if len(vals) == 3 and all(v > 0 for v in vals) else None


def measured_differs(effective: Optional[Dict[str, Any]],
                     measured: Optional[Dict[str, Any]]) -> bool:
    """True when the patch's features were measured at a voxel size other
    than the one in FORCE now -- its own, else QC Settings' fallback (what
    ``_record_extraction_spacing`` stores).  A patch measured in voxels
    (no ``measured`` size) never differs: the record cannot say what it
    should have been (S1 audit H2).  This module is Qt- and
    package-free, so the comparison (to half a spin-box step, as
    ``_voxel_spacing.same_spacing``) is inline."""
    got = _three(measured.get("zyx")) if isinstance(measured, dict) else None
    if got is None:
        return False
    cur = _three(effective.get("zyx")) if isinstance(effective, dict) \
        else None
    if cur is None:
        return True
    return not all(abs(a - b) <= 0.5e-3 + 1e-12 for a, b in zip(cur, got))


def measured_tail(measured: Optional[Dict[str, Any]]) -> str:
    """``" · measured at a × b × c µm"`` for a measured size, else ``""``
    (the caller has decided it differs: ``measured_differs``)."""
    zyx = _three(measured.get("zyx")) if isinstance(measured, dict) else None
    if zyx is None:
        return ""
    z, y, x = (_number(v) for v in zyx)
    return S3_LINE_SEP + S3_ROW_MEASURED_TAIL.format(z=z, y=y, x=x)


def extract_spacing_lines(own_by_patch: Mapping[str, Any]
                          ) -> List[Tuple[str, bool]]:
    """The Extract Features dialog's line(s) about the voxel size the next
    extraction uses: ``[(text, warn)]``.  One patch: its size and where it
    came from, or the amber "no voxel size"; several: the counts; none
    given: nothing (the line is not drawn)."""
    items = list(own_by_patch.items())
    if not items:
        return []
    if len(items) == 1:
        own = items[0][1]
        zyx = own.get("zyx") if isinstance(own, dict) else None
        try:
            z, y, x = (_number(v) for v in zyx)
        except (TypeError, ValueError):
            return [(S3_EXTRACT_SPACING_NONE, True)]
        word = S3_EXTRACT_SPACING_SOURCE.get(own.get("source"),
                                             S3_EXTRACT_SPACING_SOURCE["file"])
        return [(S3_EXTRACT_SPACING_ONE.format(z=z, y=y, x=x, source=word),
                 False)]
    k = sum(1 for _n, own in items if isinstance(own, dict)
            and own.get("zyx") is not None)
    return [(S3_EXTRACT_SPACING_MANY.format(n=len(items), k=k,
                                            m=len(items) - k), k < len(items))]


def _listed_names(names) -> str:
    """Up to ``S3_SPACING_CONFIRM_MAX_NAMES`` names, then "and {k} more"."""
    names = [str(n) for n in names if n]
    cap = S3_SPACING_CONFIRM_MAX_NAMES
    listed = ", ".join(names[:cap])
    if len(names) > cap:
        listed = S3_SPACING_CONFIRM_MORE.format(names=listed,
                                                k=len(names) - cap)
    return listed


def step3_spacing_texts(names=None) -> Dict[str, Any]:
    """Step 3's words for ``ui_shell._set_spacing_dialog.SetSpacingDialog``
    (opened with ``show_z_orientation=False, show_axes=False``).  With
    *names* the several-patches line names them (R7w); the dialog itself
    fills ``{n}`` (the names' own braces are escaped)."""
    desc = S3_SPACING_DIALOG_DESC
    if names:
        listed = _listed_names(names).replace("{", "{{").replace("}", "}}")
        desc = S3_SPACING_DIALOG_DESC_NAMED.format(n="{n}", names=listed)
    return {
        "title": S3_SPACING_DIALOG_TITLE,
        "desc": desc,
        "desc_one": S3_SPACING_DIALOG_DESC_ONE,
        "z_label": S3_SPACING_Z_LABEL,
        "y_label": S3_SPACING_Y_LABEL,
        "x_label": S3_SPACING_X_LABEL,
        "cancel": S3_SPACING_CANCEL_BTN,
        "ok": S3_SPACING_OK_BTN,
    }


def spacing_confirm_text(stale: Iterable[str]) -> str:
    """The confirm naming the patches whose features would go stale; ``""``
    when none would (no confirm then)."""
    names = [str(n) for n in stale if n]
    if not names:
        return ""
    if len(names) == 1:
        return S3_SPACING_CHANGE_CONFIRM_ONE.format(name=names[0])
    cap = S3_SPACING_CONFIRM_MAX_NAMES
    listed = ", ".join(names[:cap])
    if len(names) > cap:
        listed = S3_SPACING_CONFIRM_MORE.format(names=listed,
                                                k=len(names) - cap)
    return S3_SPACING_CHANGE_CONFIRM.format(n=len(names), names=listed)


# ── R7w: the wiring's own words ────────────────────────────────────────────
#: beside the greyed button while Predict or Reconstruct runs (row 21's lock)
S3_SET_SPACING_LOCKED = (
    "Locked while Predict or Reconstruct runs; set it when the run ends.")
#: the console line of a voxel size a worker read from the patch file
S3_LOG_SPACING_FOUND = "[spacing] {patch}: {spacing} (from the file)"
#: the console line of one trigger's main-thread resolve
S3_LOG_SPACING_RESOLVED = (
    "[STEP3-SPACING] {why}: {n} patch(es), {changed} changed")



# ── The Patches rows' eye and the prediction window ────────────────────────
# Every Predict + Reconstruct row that is not missing carries an eye in the
# slot the ⓘ had: a predicted patch opens the prediction window, a
# reconstructed one views its labels (the same method as Session's eye and
# the foot's View), an unprocessed one is dimmed.  The model details window
# moved to the row's right-click menu and to the prediction window's foot.
#: the eye's tooltip, by what a click does
S3_PR_EYE_VIEW_TIP = "Shows this patch’s labels in the viewer."
S3_PR_EYE_PREDICTION_TIP = (
    "Shows what the model saw and predicted for this patch.")
#: an unprocessed row: its tooltip, and the foot's line on a click
S3_PR_EYE_NOTHING = "Nothing to show yet — predict it first."
#: a prediction file a re-Predict could not remove (the console and log)
S3_LOG_CACHE_KEPT = "[PREDICT] Could not remove {file}: {error}"
#: the row menu's two items (a present row)
S3_SHOW_PREDICTION_MENU = "Show prediction…"
S3_MODEL_DETAILS = "Model details…"
#: the window refused (on the foot's status line)
S3_PRED_REFUSED_RUNNING = "{patch} is being predicted. Wait for it to finish."
S3_PRED_GONE = "The prediction of {patch} is no longer on disk."
#: ``{size}`` = "Z × Y × X", ``{limit}`` = millions of voxels
S3_PRED_TOO_LARGE = (
    "This patch is too large to show its prediction here: {size} voxels. "
    "The window shows up to {limit} million.")
#: the patch on disk no longer matches its prediction (its shape, or a
#: channel it no longer has)
S3_PRED_SHAPE_CHANGED = (
    "The patch has changed since it was predicted, so only the prediction "
    "is shown.")

PRED_WINDOW_TITLE = "Prediction"
#: the window's title and first line; ``{patch}`` = the patch name
PRED_TITLE = "Prediction — {patch}"
#: the provenance (``{model}``: the short name; ``{when}``: local time;
#: ``{seg}`` / ``{helper}``: the item texts of the REQUESTED codes): the
#: first line opens the meta line, the second is its tooltip
PRED_LINE1 = "{run} · {model} · predicted {when}"
PRED_LINE2 = "channel to segment {seg} · helper {helper}"
#: the second line of a one-channel patch: what RAN, not the codes asked
#: for (Cellpose reads such a patch as gray whatever they were)
PRED_LINE2_ONE_CHANNEL = "one-channel image · ran as 0: gray"
#: a channel to segment recorded as blank
PRED_CHANNEL_BLANK = "blank"
PRED_LINE_NO_RECORD = "{run} · predicted before EpiCycle recorded its settings"
#: a Cellpose built-in model's name in the first line
PRED_MODEL_BUILTIN = "{model} (built-in)"
#: the tabs (the three passes; ``PRED_VIEW_ALL`` below)
PRED_PASS_XY = "XY (top-down)"
PRED_PASS_XZ = "XZ (side)"
PRED_PASS_YZ = "YZ (side)"
#: a tab's view as its loading sentence names it
PRED_VIEW_NAMES = {"xy": "XY top-down view", "xz": "XZ side view",
                   "yz": "YZ side view"}
#: the first card's caption
PRED_LEFT = "What the model saw"
#: the channels the model was given, in the channel boxes' words (the
#: chips' tooltip)
PRED_LEFT_CAPTION = "{seg}"
PRED_LEFT_CAPTION_PAIR = "{seg} (segment) + {helper} (helper)"
PRED_LEFT_GRAY_AVG = "0: gray — every channel averaged"
PRED_LEFT_ONE_CHANNEL = "0: gray — this image has one channel"
#: no channels recorded on a multi-channel patch: a guess, said so
PRED_LEFT_NO_RECORD = "no record — shown with {seg}"
PRED_LOADING = "Loading…"
PRED_LOADING_MAP = "Loading the {view}…"
#: a read that failed: a plain sentence on the card; what went wrong is
#: in the card's tooltip and the console
PRED_FAILED = "Could not read this prediction's files."
#: after the helper's item when the channel to segment is 0: gray
PRED_HELPER_UNUSED = " (not used with 0: gray)"
PRED_CLOSE = "Close"

# ── the prediction window, as redesigned: tabs and three cards ─────────────
#: the last tab: the three passes at once, as an orthogonal-views cross
PRED_VIEW_ALL = "All three"
#: the line under the title: the provenance's first line, then the voxel
#: size the pictures are drawn to (``{z}`` / ``{y}`` / ``{x}`` µm)
PRED_META = "{line1} · {voxel}"
PRED_META_VOXEL = "voxel {z} × {y} × {x} µm (z · y · x)"
PRED_META_NO_VOXEL = (
    "voxel size not set: voxels drawn as cubes, no scale bar "
    "(Set spacing… in Session)")
#: the three cards' captions (drawn in capitals)
PRED_CAP_INPUT = PRED_LEFT
PRED_CAP_PROB = "Object probability"
PRED_CAP_FLOWS = "Flows"
#: the input's key: a chip per channel the model was given, in the colour
#: its code names (named as its channel box names it, its role in the
#: chip's tooltip); a one-channel image's chip; code 0's chip and note;
#: the note when no channels were recorded (``{n}`` the channel shown)
PRED_CHIP_ONLY_CHANNEL = "only channel"
PRED_CHIP_ALL_CHANNELS = "all channels"
PRED_CHIP_AVERAGED = "averaged"
PRED_CHIP_GUESSED = "not recorded: showing channel {n}"
PRED_CHIP_TIP = "{role}: {item}"
PRED_ROLE_SEGMENT = "channel to segment"
PRED_ROLE_HELPER = "helper"
PRED_RAMP_LOW = "low"
PRED_RAMP_HIGH = "high"
#: the probability's colour bar (logits, the fixed −6 … 6 scale): its two
#: ends, the cut-off's word, the line under it and that line's tooltip
PRED_BAR_LOW = "background"
PRED_BAR_HIGH = "object"
PRED_BAR_MARK = "cut-off"
PRED_BAR_TITLE = "Cellpose cellprob, in logits"
PRED_BAR_TIP = (
    "Cellpose's cell probability, in logits. 0 (the cut-off) is "
    "Cellpose's own threshold for its 2D masks; Reconstruct sets its own "
    "on the joined 3D probabilities.")
#: the flows' key: one line beside the colour wheel; the tooltip of the
#: "tidy object" swatch
PRED_FLOW_LINE = "Flow direction (hue) and strength (brightness)"
PRED_FLOW_SWATCH_TIP = (
    "A well-predicted object: one full ring of colours around its centre.")
#: the sentence under each card (wrapped, never cut short)
PRED_SENT_INPUT = (
    "Brightness is stretched over the whole patch; Cellpose stretches each "
    "slice on its own.")
PRED_SENT_PROB = (
    "One bright blob per object is good; a smear suggests the wrong "
    "channel.")
PRED_SENT_FLOWS = "Each object should show one tidy swirl of colours."
#: the scale bar in each picture (``{n}`` µm)
PRED_SCALE_BAR = "{n} µm"
#: the count at the right of a plane slider (from 0, as napari counts;
#: ``{n}`` the last plane); the axis letter sits at its left
PRED_SLIDER_COUNT = "{i} / {n}"
#: "All three": where the crosshairs cross
PRED_READOUT = "z {z} · y {y} · x {x}"
PRED_LOADING_ALL = "Loading all three views…"
#: "All three" holds six maps at once, so it has a lower limit
#: (``{size}`` = "Z × Y × X", ``{limit}`` = millions of voxels)
S3_PRED_TOO_LARGE_ALL = (
    "Too large for All three: {size} voxels, over its {limit} million "
    "limit. Use the XY, XZ or YZ tab.")
#: the breadcrumb of the window's ``?``
PRED_HELP_CRUMB = "Step 3 › Predict + Reconstruct"

#: the words the prediction window takes (``texts=``); a test holds every
#: key to a constant above
PRED_TEXTS = {
    "view_all": PRED_VIEW_ALL,
    "meta": PRED_META,
    "meta_voxel": PRED_META_VOXEL,
    "meta_no_voxel": PRED_META_NO_VOXEL,
    "cap_input": PRED_CAP_INPUT,
    "cap_prob": PRED_CAP_PROB,
    "cap_flows": PRED_CAP_FLOWS,
    "ramp_low": PRED_RAMP_LOW,
    "ramp_high": PRED_RAMP_HIGH,
    "bar_low": PRED_BAR_LOW,
    "bar_high": PRED_BAR_HIGH,
    "bar_mark": PRED_BAR_MARK,
    "bar_title": PRED_BAR_TITLE,
    "bar_tip": PRED_BAR_TIP,
    "flow_line": PRED_FLOW_LINE,
    "flow_swatch_tip": PRED_FLOW_SWATCH_TIP,
    "sent_input": PRED_SENT_INPUT,
    "sent_prob": PRED_SENT_PROB,
    "sent_flows": PRED_SENT_FLOWS,
    "scale_bar": PRED_SCALE_BAR,
    "slider_count": PRED_SLIDER_COUNT,
    "readout": PRED_READOUT,
    "loading_all": PRED_LOADING_ALL,
    "help_crumb": PRED_HELP_CRUMB,
    "window_title": PRED_WINDOW_TITLE,
    "title": PRED_TITLE,
    "pass_xy": PRED_PASS_XY,
    "pass_xz": PRED_PASS_XZ,
    "pass_yz": PRED_PASS_YZ,
    "view_names": PRED_VIEW_NAMES,
    "loading": PRED_LOADING,
    "loading_map": PRED_LOADING_MAP,
    "failed": PRED_FAILED,
    "shape_changed": S3_PRED_SHAPE_CHANGED,
    "details": S3_MODEL_DETAILS,
    "close": PRED_CLOSE,
}
