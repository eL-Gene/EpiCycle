"""The Workbench's 36 help lines are the accepted wording (fixture
``fixtures/workbench_help_lines.json``), word for word."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "workbench_help_lines.json"

SPEC_36 = (
    "Plot type", "Lasso", "Density", "Removed", "Colour by", "Scale",
    "Colours", "Colours in viewer", "Mark good", "Mark bad", "Unmark", "Undo",
    "Clear", "Shape", "Skew", "Bell", "Rescale", "Auto rescale", "Defaults",
    "Gate", "Colour plot by this", "Method (Map)", "Components", "Scaling",
    "Clip extremes", "Neighbours", "Spacing", "Start from", "Distance",
    "Perplexity", "Method (Groups)", "Resolution", "Number of groups",
    "Smallest group", "Seed", "Divider",
)


def mockup_help() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["data"]


def test_the_fixture_exists():
    assert FIXTURE.is_file() and FIXTURE.stat().st_size > 0


def test_the_mockup_has_the_spec_36():
    assert tuple(mockup_help()) == SPEC_36


def test_the_help_lines_are_verbatim():
    from napari_epicycle.segmentation._workbench_text import WORKBENCH_HELP_LINES

    # Step 4's one word "unmarked"; the lasso's add / remove keys.
    reworded = {
        "Unmark": "Return the selected cells to unmarked.",
        "Lasso": ("Drag a loop around cells to select them. Click without "
                  "dragging to select one cell. Ctrl+drag adds cells; "
                  "Alt+drag (or Ctrl+Shift+drag) removes them."),
        "Shape": ("A small histogram of the feature after its rescale; "
                  "border cells are left out."),
    }
    assert WORKBENCH_HELP_LINES == dict(mockup_help(), **reworded)


def test_the_lasso_line_says_the_add_and_remove_keys():
    from napari_epicycle.segmentation import _workbench_text as T

    line = T.WORKBENCH_HELP_LINES["Lasso"]
    for keys in ("Ctrl+drag adds", "Alt+drag", "Ctrl+Shift+drag"):
        assert keys in line, keys
