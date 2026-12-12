"""The Add guide's quick cards: seven cards, Shift+click explained once.

The parity rules of the whole guide stay in ``test_add_guide_parity.py``;
this file pins what the carding changed.
"""
from __future__ import annotations

import importlib.util
import pathlib
import re
import sys

import pytest

from .add_widget_fixture import qapp, widget  # noqa: F401

REPO = pathlib.Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "guides" / "annotator_3d_add.md"

TITLES = [
    "Add in five steps",
    "Nuclei: anywhere in the box",
    "Nuclei: inside each cell",
    "Nuclei: at my markers",
    "Cells: from a run or nuclei",
    "Cells: click markers",
    "Click to place markers",
]
SLUGS = [
    "the-quick-version",
    "nuclei--brightness",
    "nuclei-inside-each-cell-of-another-run",
    "nuclei-at-the-markers-you-place",
    "cells--markers",
    "click-markers",
    "clicking",
]


def _hq():
    name = "_epicycle_help_quick_add_cards"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, REPO / "napari_epicycle" / "ui_shell" / "_help_quick.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _text():
    return GUIDE.read_text(encoding="utf-8")


def _section(full, heading):
    """The text of one ``## heading`` up to the next ``## ``."""
    start = full.index(f"\n## {heading}\n")
    end = full.find("\n## ", start + 4)
    return full[start:] if end < 0 else full[start:end]


def test_the_seven_cards_in_order_with_their_slugs():
    g = _hq().parse_quick_blocks(_text())
    assert g.refusals == []
    assert [c.title for c in g.cards] == TITLES
    assert [c.slug for c in g.cards] == SLUGS


def test_card_one_sends_the_reader_to_the_preset_cards():
    card = _hq().parse_quick_blocks(_text()).cards[0]
    assert len(card.steps) == 5
    assert any("Set up your preset" in s and "Nuclei" in s and "Cells" in s
               for s in card.steps)


def test_the_guide_validates_with_every_link_resolving():
    assert _hq().validate_guide(GUIDE, GUIDE.parent) == []


def test_what_changed_is_gone_and_click_markers_has_a_heading():
    text = _text()
    assert "## What changed" not in text
    assert "\n### Click markers\n" in text
    slugs = [s for _l, _t, s in _hq().heading_slugs(_hq().strip_quick_blocks(text))]
    assert slugs.count("click-markers") == 1


def test_shift_click_is_explained_once_in_clicking():
    full = _hq().strip_quick_blocks(_text())
    hits = [m.start() for m in
            re.finditer(r"\*\*Shift\+click\*\* adds another marker", full)]
    assert len(hits) == 1
    clicking = _section(full, "Clicking")
    assert re.search(r"\*\*Shift\+click\*\* adds another marker", clicking)
    for heading in ("Nuclei at the markers you place", "Cells — Markers"):
        assert "see *Clicking*" in " ".join(_section(full, heading).split())


def test_the_cut_copy_s_facts_live_in_clicking():
    clicking = _section(_hq().strip_quick_blocks(_text()), "Clicking")
    for fact in ("with nothing cut", "missing a", "undoes a paint of",
                 "in the side view you last clicked in",
                 "The rest of the result is unchanged",
                 "Every marker of the object shows its number and colour"):
        assert fact in " ".join(clicking.split()), fact


def test_the_add_question_mark_names_its_place(widget, monkeypatch):
    from qtpy.QtWidgets import QPushButton

    from napari_epicycle.ui_shell import theme

    seen = []
    monkeypatch.setattr(theme, "themed_help_dialog",
                        lambda *a, **kw: seen.append((a, kw)))
    page = widget._panel_slots["Add"]["page"]
    btn, = [b for b in page.findChildren(QPushButton)
            if b.toolTip() == "Help: Add"]
    btn.click()
    (args, kw), = seen
    assert args[1] == "Add objects"
    assert pathlib.Path(args[2]) == GUIDE
    assert kw["crumb"] == "Step 3 › Advanced Features"
