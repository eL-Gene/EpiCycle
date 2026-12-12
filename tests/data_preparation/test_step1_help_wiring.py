"""Every Step 1 section header has its `?`, and each opens its own card.

The helper used to build a `?` only when the guide file was on disk, so
eight of the twelve headers had none.  Now every header names its guide and
the quick card (by title) it opens at, Step 3's way: a guide not written yet
opens the help window's "Guide not yet written" page.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tests.data_preparation.test_ui import _FakeViewer

ROOT = Path(__file__).resolve().parents[2]
GUIDES = ROOT / "docs" / "guides"

#: the six guides the headers open (three written, three for the writer)
STEP1_GUIDES = {"step1_session.md", "step1_load_source.md",
                "step1_load_voxel.md", "step1_load_preprocess.md",
                "step1_draw_extract.md", "step1_review_library.md"}


def _hq():
    name = "_epicycle_help_quick_step1_wiring"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "napari_epicycle" / "ui_shell" / "_help_quick.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _help_map():
    # the module's table, read without building a widget
    from napari_epicycle.data_preparation.ui import STEP1_HELP
    return STEP1_HELP


# ── Qt-free: the table ───────────────────────────────────────────────

def test_the_table_names_every_header_and_only_the_six_guides():
    table = _help_map()
    assert set(table) == {
        "Workspace", "Sources", "Session Summary", "Source", "Voxel size",
        "Raw / Processed", "Preprocess", "Channels", "Draw & ROIs",
        "Geometry", "Patch library", "Z-truncate"}
    assert {g for g, _c, _s in table.values()} == STEP1_GUIDES
    for title, (guide, card, _s) in table.items():
        assert card and card[0].isupper(), (title, card)


def test_raw_processed_opens_the_preprocess_guide_at_its_section():
    guide, card, section = _help_map()["Raw / Processed"]
    assert guide == "step1_load_preprocess.md"
    assert card == "Choose raw or processed"
    assert section == "switching-between-raw-and-processed"


@pytest.mark.parametrize("title", sorted(_help_map()))
def test_a_written_guide_holds_the_section_and_card_its_header_opens(title):
    """Teeth for the writer: once a guide is on disk, the section a header
    opens is one of its headings, and once it has quick cards the card a
    header opens is one of them (by title or slug)."""
    guide, card, section = _help_map()[title]
    path = GUIDES / guide
    if not path.is_file():
        pytest.skip(f"{guide} is not written yet")
    hq = _hq()
    text = path.read_text(encoding="utf-8")
    if section:
        assert section in [s for _l, _t, s in hq.heading_slugs(text)], (
            guide, section)
    parsed = hq.parse_quick_blocks(text)
    if parsed.cards:
        assert any(card in (c.title, c.slug) for c in parsed.cards), (
            guide, card, [c.title for c in parsed.cards])


# ── On the widget ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def app():
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def widget(app):
    from napari_epicycle.data_preparation.ui import DataPreparationWidget
    w = DataPreparationWidget(viewer=_FakeViewer())
    yield w
    w.setParent(None)


def _help_buttons(widget):
    from qtpy.QtWidgets import QPushButton
    return {b.toolTip()[len("Help: "):]: b
            for b in widget.findChildren(QPushButton)
            if b.toolTip().startswith("Help: ")}


def test_every_header_has_a_question_mark(widget):
    buttons = _help_buttons(widget)
    assert set(buttons) == set(_help_map()), sorted(buttons)
    assert sorted(widget._help_guides) == sorted(
        g for g, _c, _s in _help_map().values())


def test_each_question_mark_opens_its_guide_card_and_section(widget,
                                                              monkeypatch):
    from napari_epicycle.ui_shell import theme
    calls = []
    monkeypatch.setattr(
        theme, "themed_help_dialog",
        lambda parent, title, path, accent=None, **kw:
        calls.append((title, Path(path).name, kw)))
    for title, btn in sorted(_help_buttons(widget).items()):
        btn.click()
    got = {t: (g, kw.get("card"), kw.get("section")) for t, g, kw in calls}
    assert got == _help_map()


def test_a_guide_not_written_yet_still_gets_its_button(widget):
    """step1_load_source.md is the writer's next file: its `?` is built
    anyway (the window says the guide is not written yet)."""
    if (GUIDES / "step1_load_source.md").is_file():
        pytest.skip("the guide is written now")
    assert "Source" in _help_buttons(widget)
