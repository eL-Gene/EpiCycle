"""The 2D annotator's words (Step 2's Quick Annotate dock) -- Qt-free.

Every word the Quick Annotate dock shows lives here as a constant, so the
dock and its help guide (``annotator_2d_quick_annotate.md``, held to these
words by Step 2's guide parity test) read one source.  The base three-view
widget builds the shared rows; the 2D annotator renames its Segment / Accept
buttons and adds the axial pair and the ``?``.
"""
from __future__ import annotations

#: the dock's group title
QUICK_ANNOTATE_TITLE = "Quick Annotate"
#: the help window's title (the dock's ``?``)
QUICK_ANNOTATE_HELP_TITLE = "Quick Annotate — 2D HITL Annotator"
QUICK_ANNOTATE_HELP_TIP = "Help: Quick Annotate"

CROSSHAIR = "Crosshair"
CROSSHAIR_TIP = "Show crosshairs"
PATCH_LABEL = "Patch"
SWITCH_BTN = "Switch"
SWITCH_TIP = "Switch to selected patch context"

#: the base widget's two buttons, before the 2D annotator renames them
SEGMENT_LATERAL_BTN = "Segment Lateral (XY)"
ACCEPT_CURRENT_BTN = "Accept Current Slice"
ACCEPT_CURRENT_TIP = (
    "Register the current slice annotation as accepted for training.")

#: the 2D annotator's section over its three rows
ANNOTATE_SECTION = "Annotate"
#: one Segment and one Accept per view
SEGMENT_XY_BTN = "Segment XY"
SEGMENT_XZ_BTN = "Segment XZ"
SEGMENT_YZ_BTN = "Segment YZ"
ACCEPT_XY_BTN = "Accept XY"
ACCEPT_XZ_BTN = "Accept XZ"
ACCEPT_YZ_BTN = "Accept YZ"

OVERLAY_LABEL = "Overlay:"
OPACITY_LABEL = "Opacity:"
#: the Overlay combo's items (the code reads the word)
OVERLAY_ITEMS = ("Off", "Probability", "Flow")
OVERLAY_TIP = "Subviewer-only overlay from cached segmentation outputs."
OPACITY_TIP = "Overlay opacity"

LOGS_TITLE = "Logs"
LOGS_COMPACT = "Logs hidden in compact mode."
