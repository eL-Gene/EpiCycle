"""The Label Navigator's tooltips say what happens to the labels, in plain words.

Qt-free: the tooltips are module constants, read as text, and the source of
``_build_ui`` / the two enable-state setters is checked for the constant each
control is handed.  Each line of a tooltip is one sentence or part of one
(a plain-text tooltip never wraps), at most 20 words, with no code words.

The facts the words carry:
- a tier box hides the table's rows, never the labels drawn in the views;
- Merge Into... keeps the clicked row's label; the neighbours ticked in the
  Merge window join it (the old tooltip said the reverse);
- Merge Into... is greyed by any open edit, Add included, and by the Batch
  Refine window;
- + New Label / Delete Label are also greyed by the Merge window and, after
  a paint stroke, until another label is selected (Clear Edits' copy);
- under Isolate or Isolate while painting, Delete Label deletes the
  Painting: label when it is shown;
- after a Ctrl+click the views wait for Render Selected;
- Auto-advance picks the next review or bad row, not just the next row.
"""
from __future__ import annotations

import inspect
import re

from napari_epicycle.annotator import curation_label_navigator as nav_mod
from napari_epicycle.annotator.curation_label_navigator import (
    AUTO_ADVANCE_TIP,
    DELETE_LABEL_TIP,
    ISOLATE_TIP,
    LABEL_ACTION_GREY_TIP,
    MERGE_INTO_GREY_TIP,
    MERGE_INTO_TIP,
    PAINT_ISOLATE_TIP,
    RENDER_SELECTED_TIP,
    UNTIERED_ROW_TIP,
    CurationLabelNavigator,
    tier_box_tip,
)

TIERS = ("curated", "good", "review", "bad", "garbage")

ALL_TIPS = {
    "DELETE_LABEL_TIP": DELETE_LABEL_TIP,
    "LABEL_ACTION_GREY_TIP": LABEL_ACTION_GREY_TIP,
    "MERGE_INTO_TIP": MERGE_INTO_TIP,
    "MERGE_INTO_GREY_TIP": MERGE_INTO_GREY_TIP,
    "ISOLATE_TIP": ISOLATE_TIP,
    "AUTO_ADVANCE_TIP": AUTO_ADVANCE_TIP,
    "PAINT_ISOLATE_TIP": PAINT_ISOLATE_TIP,
    "RENDER_SELECTED_TIP": RENDER_SELECTED_TIP,
    "UNTIERED_ROW_TIP": UNTIERED_ROW_TIP,
    **{f"tier_box_tip({t!r})": tier_box_tip(t) for t in TIERS},
}

#: words a reader of the window should never meet
CODE_WORDS = ("subviewer", "selected_label", "max(volume)", "tier=",
              "refinement op", "triage list", "multi-selection", "relabel",
              "object", "viewer ")


def test_every_line_is_short_and_plain():
    for name, tip in ALL_TIPS.items():
        for line in tip.splitlines():
            assert len(line.split()) <= 20, (name, line)
        low = tip.lower()
        for word in CODE_WORDS:
            assert word not in low, (name, word)


def test_a_tier_box_hides_rows_not_labels():
    for t in TIERS:
        tip = tier_box_tip(t)
        assert f"the {t} rows" in tip and "table" in tip
        assert "The labels stay shown in the views." in tip


def test_merge_into_keeps_the_clicked_label():
    assert "Merge window" in MERGE_INTO_TIP
    assert "row you clicked last" in MERGE_INTO_TIP
    assert "join that label" in MERGE_INTO_TIP
    assert "into another label" not in MERGE_INTO_TIP


def test_what_greys_merge_into():
    for word in ("Reshape", "Refine", "Add", "interpolation", "Batch Refine"):
        assert word in MERGE_INTO_GREY_TIP, word
    # an open Merge window retargets; it does not grey the button
    assert "Merge" not in MERGE_INTO_GREY_TIP.replace("Merge Into", "")


def test_what_greys_new_and_delete():
    for word in ("Reshape", "Refine", "Add", "interpolation", "Merge",
                 "Batch Refine", "After you paint", "select another label",
                 "Clear Edits"):
        assert word in LABEL_ACTION_GREY_TIP, word


def test_delete_label_names_both_isolate_boxes():
    assert "row you clicked last" in DELETE_LABEL_TIP
    assert "Isolate or Isolate while painting" in DELETE_LABEL_TIP
    assert "Painting:" in DELETE_LABEL_TIP
    assert "Undo, beside Save Curation" in DELETE_LABEL_TIP


def test_the_views_wait_for_render_selected():
    assert "Ctrl+click" in RENDER_SELECTED_TIP
    assert "wait" in RENDER_SELECTED_TIP
    assert "Isolate is ticked" in RENDER_SELECTED_TIP
    assert "Render Selected" in ISOLATE_TIP and "Ctrl+click" in ISOLATE_TIP


def test_auto_advance_names_review_and_bad():
    assert "next review or bad row" in AUTO_ADVANCE_TIP


def test_isolate_while_painting_follows_the_paint_label():
    assert "your next paint stroke adds to" in PAINT_ISOLATE_TIP


def test_an_untiered_row_points_right_of_the_table():
    assert "no tier yet" in UNTIERED_ROW_TIP
    assert "right of the table" in UNTIERED_ROW_TIP
    assert "above" not in UNTIERED_ROW_TIP


def test_each_control_is_handed_its_constant():
    build = inspect.getsource(CurationLabelNavigator._build_ui)
    for call in ("self._merge_btn.setToolTip(MERGE_INTO_TIP)",
                 "self._isolate_cb.setToolTip(ISOLATE_TIP)",
                 "self._auto_advance_cb.setToolTip(AUTO_ADVANCE_TIP)",
                 "self._paint_isolate_cb.setToolTip(PAINT_ISOLATE_TIP)",
                 "self._render_selected_btn.setToolTip(RENDER_SELECTED_TIP)",
                 "self._delete_label_btn.setToolTip(DELETE_LABEL_TIP)"):
        assert call in build, call
    for t in TIERS:
        assert f'self._tier_filter_{t}.setToolTip(tier_box_tip("{t}"))' in build
    grey = inspect.getsource(CurationLabelNavigator.set_label_action_buttons_enabled)
    assert "LABEL_ACTION_GREY_TIP" in grey
    merge = inspect.getsource(CurationLabelNavigator.set_merge_enabled)
    assert "MERGE_INTO_TIP" in merge and "MERGE_INTO_GREY_TIP" in merge
    rebuild = inspect.getsource(CurationLabelNavigator._rebuild_table)
    assert "UNTIERED_ROW_TIP" in rebuild


def test_no_old_sentence_is_left_in_the_module():
    src = inspect.getsource(nav_mod)
    for old in ("Merge selected label into another label",
                "Show only selected labels in all viewers",
                "Automatically navigate to next label",
                '-tier labels")',
                "mark a tier directly from the buttons",
                "Disabled while a refinement op is active",
                "Render the current multi-selection"):
        assert old not in src, old
    assert re.search(r'QCheckBox\("Isolate while painting"\)', src)
