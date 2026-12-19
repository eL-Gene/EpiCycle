"""Each Step 4 ``?`` opens its guide on its own quick card (by slug), in
Step 4's green; Fix by hand (a grey control, no card) opens its section;
the Workbench's ``?`` opens the Workbench guide on its first card with the
"Step 4 › Workbench" crumb.

The dialog is faked (``theme.themed_help_dialog`` is looked up at click
time), so nothing opens.  Run one file at a time with ``-o addopts=""``.
"""
from __future__ import annotations

from pathlib import Path

import pytest


def _calls(monkeypatch):
    from napari_epicycle.ui_shell import theme
    calls = []

    def fake(parent, title, path, accent=None, **kw):
        calls.append((title, Path(str(path)).name, accent, kw))

    monkeypatch.setattr(theme, "themed_help_dialog", fake)
    return calls


@pytest.fixture
def w(qapp):
    from ._step4_panel import close, panel, pump
    p = panel(qapp, None)
    yield p
    close(p)
    pump(qapp, 5)


def _expected():
    from napari_epicycle.segmentation import _step4_text as T
    from napari_epicycle.segmentation import ui as U
    s, g, m = U.GUIDE_SESSION, U.GUIDE_SEGMENT, U.GUIDE_MEASURE
    return [
        (T.SESSION_WORKSPACE_TITLE, s, {"card": "workspace"}),
        (T.SESSION_STACKS_TITLE, s, {"card": "where-the-stacks-come-from"}),
        (T.TARGETS_TITLE, s, {"card": U.CARD_SESSION_TARGETS}),
        (T.SEG_MODEL_TITLE, g, {"card": "model"}),
        (T.SEG_STACKS_TITLE, g, {"card": "the-buttons"}),
        (T.SEG_SETTINGS_TITLE, g, {"card": "start-from"}),
        (T.MT_STACKS_TITLE, m, {"card": "stacks"}),
        (T.MT_MEASURE_TITLE, m, {"card": "measure"}),
        (T.MT_REVIEW_TITLE, m, {"card": "review"}),
        (T.MT_TIDY_TITLE, m, {"card": "tidy"}),
        (T.MT_FIX_TITLE, m, {"section": "fix-by-hand"}),
    ]


def test_each_question_mark_opens_its_card(w, monkeypatch):
    """The eleven ``?``s, in build order (Session's Segmentations block
    has the third): the guide, the card (or Fix by hand's section) and
    Step 4's green."""
    from napari_epicycle.ui_shell.theme import STEP4_ACCENT
    calls = _calls(monkeypatch)
    assert len(w._help_buttons) == 11, w._help_buttons
    for btn, _guide in w._help_buttons:
        btn.click()
    got = [(t, p, kw) for t, p, _a, kw in calls]
    assert got == _expected()
    assert {a for _t, _p, a, _kw in calls} == {STEP4_ACCENT}


def test_the_help_button_list_names_each_guide(w):
    """``_help_buttons`` keeps its ``(button, guide)`` shape (the lock
    tests read it) and names the guide each ``?`` opens."""
    assert [g for _b, g in w._help_buttons] == [e[1] for e in _expected()]


def test_the_section_of_fix_by_hand_is_a_heading_of_its_guide():
    from napari_epicycle.segmentation import ui as U
    from napari_epicycle.ui_shell import _help_quick as HQ
    from napari_epicycle.ui_shell._guides import guide_path
    text = Path(guide_path(U.GUIDE_MEASURE)).read_text(encoding="utf-8")
    slugs = {s for _l, _t, s in HQ.heading_slugs(text)}
    assert U.SECTION_FIX_BY_HAND in slugs, sorted(slugs)


def _cards_by_guide():
    from napari_epicycle.segmentation import analysis_widget as A
    out = {}
    for _t, guide, kw in _expected():
        if "card" in kw:
            out.setdefault(guide, []).append(kw["card"])
    out.setdefault(A.WORKBENCH_GUIDE, []).append(A.WORKBENCH_GUIDE_CARD)
    return out


@pytest.mark.parametrize("guide", sorted(_cards_by_guide()))
def test_a_wired_card_exists_once_the_guide_has_cards(guide):
    """A ``card=`` naming no card opens card 1 with a log line, so the
    wiring may land before the cards; once a guide HAS cards, every slug
    wired to it must be one of them."""
    from napari_epicycle.ui_shell import _help_quick as HQ
    from napari_epicycle.ui_shell._guides import guide_path
    p = Path(guide_path(guide))
    if not p.is_file():
        pytest.skip(f"{guide} is not written yet")
    cards = HQ.parse_quick_blocks(p.read_text(encoding="utf-8")).cards
    if not cards:
        pytest.skip(f"{guide} has no quick cards yet")
    slugs = {c.slug for c in cards}
    missing = [s for s in _cards_by_guide()[guide] if s not in slugs]
    assert not missing, (guide, missing, sorted(slugs))


def test_sub_header_passes_card_and_section_and_keeps_its_height(qapp,
                                                                monkeypatch):
    """The shared ``sub_header``: ``card=`` / ``section=`` reach the help
    dialog; left out, the call keeps its old shape; the row is no taller
    (① and the lock line sit at their ceilings)."""
    from qtpy.QtWidgets import QPushButton, QWidget

    from napari_epicycle.ui_shell._recon_settings_widgets import sub_header
    from napari_epicycle.ui_shell.theme import STEP4_ACCENT
    calls = _calls(monkeypatch)
    host = QWidget()
    heights = []
    try:
        for kw in ({}, {"card": "a-card"}, {"section": "a-section"},
                   {"card": "a-card", "section": "a-section"}):
            holder = QWidget(host)
            row = sub_header(holder, "Title", "x/step4_session.md",
                             accent=STEP4_ACCENT, **kw)
            holder.setLayout(row)
            heights.append(row.sizeHint().height())
            holder.findChild(QPushButton).click()
        assert len(set(heights)) == 1, heights
        assert [kw for *_x, kw in calls] == [
            {}, {"card": "a-card"}, {"section": "a-section"},
            {"card": "a-card", "section": "a-section"}]
    finally:
        host.deleteLater()
        qapp.processEvents()


# ------------------------------------------------------------ the Workbench

@pytest.fixture
def wb(qapp):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )
    aw = AnalysisControlsWidget()
    aw.resize(578, 900)
    aw.show()
    qapp.processEvents()
    yield aw
    aw.hide()
    aw.deleteLater()
    qapp.processEvents()


def test_the_workbench_question_mark_opens_its_guide(wb, monkeypatch):
    from napari_epicycle.segmentation import _workbench_text as WT
    from napari_epicycle.segmentation import analysis_widget as A
    from napari_epicycle.ui_shell.theme import STEP4_ACCENT
    calls = _calls(monkeypatch)
    wb.workbench_help_btn.click()
    assert calls == [(WT.WB_WINDOW_TITLE, "step4_workbench.md", STEP4_ACCENT,
                      {"card": "the-plot",
                       "crumb": "Step 4 › Workbench"})]
    assert A.WORKBENCH_GUIDE == "step4_workbench.md"


def test_the_workbench_question_mark_sits_in_the_see_row(wb):
    """Right of Colours in viewer, in the row above the plot."""
    lay = wb.see_label.parentWidget().layout()
    order = [lay.itemAt(i).widget() for i in range(lay.count())]
    assert order[-2:] == [wb.sync_viewer_colors_cb, wb.workbench_help_btn]


def test_the_workbench_question_mark_stays_live_under_a_lock(wb):
    """K5: a ``?`` is never greyed, so the guide stays readable during a
    job (the marks and maps grey)."""
    from napari_epicycle.segmentation import _workbench_text as WT
    wb.set_workbench_lock(WT.LOCK_JOB_WORDS["_measure_running"])
    assert not wb.compute_umap_btn.isEnabled()
    assert wb.workbench_help_btn.isEnabled()
    wb.set_step_inactive(True)            # K7: re-shown outside Step 4
    assert wb.workbench_help_btn.isEnabled()
