"""Right-click -> select: what the gate refuses, and the words that say so.

The gate never looks at the brush (a right click cannot paint), so no
on-screen text may say right-click pauses while painting.  It refuses for
the whole of an Add (from Place box or Whole patch to its Accept) and while
the Batch Refine window is open, even idle.  Qt-free: the gate runs on a
fake, the tooltip is a module constant, the guide is read as text.
"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

from napari_epicycle.annotator.curation_3d_widget import Curation3DAnnotator
from napari_epicycle.annotator.refinement_state import RefinementOpState


ROOT = Path(__file__).resolve().parents[2]
_gate = Curation3DAnnotator._right_click_navigate_allowed


class _Nav:
    def is_right_click_select_enabled(self):
        return True


def _ann(rs):
    ann = SimpleNamespace(
        _is_closing=False, _navigator_widget=_Nav(), _refine_state=rs,
        _interp_running=False, _split_running=False, _smooth_running=False,
        _merge_dialog=None)
    ann.staged_kinds = lambda: rs.staged_kinds()
    return ann


class _Layer:
    def __init__(self, mode):
        self.mode = mode


def test_painting_does_not_turn_right_click_off():
    for mode in ("paint", "erase", "fill"):
        assert _gate(_ann(RefinementOpState()), _Layer(mode)) is True, mode


def test_an_open_add_turns_right_click_off():
    rs = RefinementOpState()
    rs.add_active = True
    assert _gate(_ann(rs), _Layer("paint")) is False


def test_an_idle_batch_refine_window_turns_right_click_off():
    rs = RefinementOpState()
    rs.batch_refine_active = True          # the window is open, nothing staged
    assert not rs.batch_op_open
    assert _gate(_ann(rs), _Layer("paint")) is False


def test_the_tick_tooltip_names_what_turns_it_off_and_not_painting():
    from napari_epicycle.annotator.curation_label_navigator import (
        RIGHT_CLICK_SELECT_TIP as tip,
    )
    assert "paint" not in tip.lower().replace("painting does not", ""), tip
    for word in ("XY", "XZ", "YZ", "Reshape", "Refine", "Add",
                 "interpolation", "Merge", "Batch Refine"):
        assert word in tip, word


def test_the_navigator_guide_never_pauses_right_click_for_painting():
    """Each line (a tip, a paragraph, a table row) that names right-click
    must not tie it to painting or erasing."""
    text = (ROOT / "docs" / "guides" / "annotator_3d_navigator.md").read_text(
        encoding="utf-8")
    lines = [ln for ln in text.splitlines() if "ight-click" in ln]
    assert lines, "the guide no longer mentions right-click"
    for ln in lines:
        low = ln.lower().replace("isolate while painting", "")
        assert not re.search(r"while you (paint|erase)|paint or erase|"
                             r"while painting", low), ln
