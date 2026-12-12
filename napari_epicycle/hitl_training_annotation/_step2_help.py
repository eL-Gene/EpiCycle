"""Step 2's ``?`` buttons: the guide each one opens and the how-to it opens on.

One table, so the panel, the launched windows and the guide writer read the
same list.  A how-to is named by its TITLE (the bold line under the guide's
``<!-- quick card -->`` opener): the help window matches a title or a slug,
and the guide writer titles the how-tos with exactly these words.  A title
the guide does not have yet opens the guide on its first how-to (the help
window logs the miss); a guide with no how-to opens as plain text.

Qt is imported only when a button is built, so the table itself stays
Qt-free (the tests read it without a display).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

# -- the guides --------------------------------------------------------------
GUIDE_SESSION = "step2_session.md"
GUIDE_RUN_MANAGEMENT = "step2_run_management.md"
GUIDE_PATCHES = "step2_patches.md"
GUIDE_SLICES = "step2_slices.md"
GUIDE_PROGRESS = "step2_curation_progress.md"
GUIDE_MODEL = "step2_model.md"
GUIDE_TRAINING_SETUP = "step2_training_setup.md"
GUIDE_ROUND = "step2_round_run.md"
GUIDE_DIAGNOSTICS = "step2_diagnostics.md"
GUIDE_ANNOTATOR_2D = "annotator_2d_quick_annotate.md"

#: every guide's how-tos, in the order the guide shows them (each title at
#: most 32 characters, the how-to grammar's limit)
CARD_PLAN: Dict[str, Tuple[str, ...]] = {
    GUIDE_SESSION: (
        "Open a workspace",
        "Read patches from another folder",
        "See where each patch stands",
        "Read the run summary",
    ),
    GUIDE_RUN_MANAGEMENT: (
        "Start a run",
        "Switch runs",
        "Bring pairs from another run",
        "Import external pairs",
        "Archive or delete a run",
    ),
    GUIDE_PATCHES: (
        "Load a patch",
        "Open the 2D annotator",
        "Read a patch's counts",
    ),
    GUIDE_SLICES: (
        "Go to a slice",
        "Show slices by status",
        "Accept slices",
        "Finalize slices for training",
        "Take a slice back",
    ),
    GUIDE_PROGRESS: (
        "Switch between lateral and axial",
        "Read the progress table",
        "Curate both views",
    ),
    GUIDE_MODEL: (
        "Pick the model Segment uses",
        "Use your own model file",
        "Find more or fewer objects",
        "Set the object size",
        "Pick the channels",
        "Keep the newest round model",
    ),
    GUIDE_TRAINING_SETUP: (
        "Choose where a round starts",
        "Start from a model or a file",
        "Set how long a round trains",
        "Change the advanced settings",
        "Save or load the settings",
        "See past rounds",
    ),
    GUIDE_ROUND: (
        "Train a round",
        "Stop a round",
        "Read the loss curves",
        "Train the other view",
        "When a round fails",
    ),
    GUIDE_DIAGNOSTICS: (
        "Check the graphics card",
        "Find a message in the log",
        "Copy the log to ask for help",
    ),
    GUIDE_ANNOTATOR_2D: (
        "Segment a slice",
        "Fix a mask",
        "Accept a slice",
        "Show or hide layers",
        "See the probability or the flows",
        "Go to another patch",
    ),
}

#: each ``?`` -> (the guide it opens, the how-to it opens on)
HELP: Dict[str, Tuple[str, str]] = {
    # the panel
    "session_workspace": (GUIDE_SESSION, "Open a workspace"),
    "session_patch_folder": (GUIDE_SESSION, "Read patches from another folder"),
    "session_patches": (GUIDE_SESSION, "See where each patch stands"),
    "session_run_summary": (GUIDE_SESSION, "Read the run summary"),
    "run_row": (GUIDE_RUN_MANAGEMENT, "Start a run"),
    "curation_patches": (GUIDE_PATCHES, "Load a patch"),
    "slices": (GUIDE_SLICES, "Go to a slice"),
    "view": (GUIDE_PROGRESS, "Switch between lateral and axial"),
    "progress": (GUIDE_PROGRESS, "Read the progress table"),
    "model": (GUIDE_MODEL, "Pick the model Segment uses"),
    "training_setup": (GUIDE_TRAINING_SETUP, "Choose where a round starts"),
    "staged": (GUIDE_ROUND, "Train a round"),
    "diag_system": (GUIDE_DIAGNOSTICS, "Check the graphics card"),
    "diag_log": (GUIDE_DIAGNOSTICS, "Find a message in the log"),
    "annotator_2d": (GUIDE_ANNOTATOR_2D, "Segment a slice"),
    # the launched windows and the Loss curves block
    "new_run": (GUIDE_RUN_MANAGEMENT, "Start a run"),
    "manage_runs": (GUIDE_RUN_MANAGEMENT, "Archive or delete a run"),
    "import_pairs": (GUIDE_RUN_MANAGEMENT, "Bring pairs from another run"),
    "import_external": (GUIDE_RUN_MANAGEMENT, "Import external pairs"),
    "training_history": (GUIDE_TRAINING_SETUP, "See past rounds"),
    "loss_curves": (GUIDE_ROUND, "Read the loss curves"),
}


def guide_and_card(key: str) -> Tuple[str, str]:
    """(guide file name, how-to title) of the ``?`` named *key*."""
    if key not in HELP:
        raise KeyError(f"no Step 2 help button named {key!r}")
    return HELP[key]


def help_button_for(parent, key: str, title: str,
                    tooltip: Optional[str] = None, guides_dir=None):
    """The ``?`` named *key*: Step 2's accent, its guide, its how-to.

    *title* is the help window's title (the block's own header); the
    button's tooltip is ``Help: <title>`` unless *tooltip* says otherwise.
    The button carries its guide and how-to as the Qt properties
    ``"guide"`` and ``"card"``."""
    from napari_epicycle.ui_shell import theme
    from napari_epicycle.ui_shell._guides import guides_dir as _guides_dir

    guide, card = guide_and_card(key)
    root = guides_dir if guides_dir is not None else _guides_dir()
    btn = theme.help_button(
        parent, guide_path=str(root / guide), title=title,
        accent=theme.STEP2_ACCENT,
        tooltip=tooltip if tooltip is not None else f"Help: {title}",
        card=card)
    btn.setProperty("guide", guide)
    btn.setProperty("card", card)
    return btn


def title_row_with_help(parent, title_label, key: str):
    """A launched window's title row: its bold title, a stretch, then the
    window's ``?`` (*key* in ``HELP``) at the right, centred on the title.
    Returns ``(row layout, button)``; the caller adds the row where the
    title used to go."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QHBoxLayout

    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    row.addWidget(title_label, 1)
    btn = help_button_for(parent, key, title_label.text())
    row.addWidget(btn, 0, Qt.AlignVCenter)
    return row, btn
