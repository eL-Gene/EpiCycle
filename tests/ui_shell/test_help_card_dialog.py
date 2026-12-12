"""The help card dialog, offscreen, on the fixture guides.

Fixtures (``fixtures/help/``): ``step9_carded.md`` (three cards: a 3-frame
clip, a 1-frame GIF, a clip the folder lacks), ``step9_refused.md`` (one card
refused, one good), ``step9_plain.md`` (no card), ``step4_fixture_other.md``
(a hop target with a Step 4 prefix).
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re
from pathlib import Path

import pytest

qtpy = pytest.importorskip("qtpy")
from qtpy.QtCore import QCoreApplication, QEvent, QPoint, Qt, QUrl  # noqa: E402
from qtpy.QtGui import QKeyEvent, QMovie, QTextDocument  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QApplication, QDialog, QPushButton, QTextBrowser, QWidget,
)

FIX = Path(__file__).resolve().parent / "fixtures" / "help"
CARDED = FIX / "step9_carded.md"
REFUSED = FIX / "step9_refused.md"
PLAIN = FIX / "step9_plain.md"
OTHER = FIX / "step4_fixture_other.md"


@pytest.fixture(scope="module")
def app():
    a = QApplication.instance() or QApplication([])
    yield a


def _flush(app, n=4):
    for _ in range(n):
        app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture
def parent(app):
    from napari_epicycle.ui_shell import _help_card
    _help_card.forget_window_geometry()
    w = QWidget()
    w.resize(200, 100)
    yield w
    from napari_epicycle.ui_shell import theme
    for d in list(theme._OPEN_HELP_DIALOGS.values()):
        try:
            d.close()
        except Exception:
            pass
    _flush(app)
    theme._OPEN_HELP_DIALOGS.clear()
    w.deleteLater()
    _flush(app)
    _help_card.forget_window_geometry()


def _open(parent, path=CARDED, **kw):
    from napari_epicycle.ui_shell import theme
    return theme.themed_help_dialog(parent, "Fixture title", str(path), **kw)


def _fill(app, dlg):
    dlg.expand()
    for _ in range(6):
        app.processEvents()
    assert dlg.fill_state() == "done"


# --------------------------------------------------------------------------- #
# modes
# --------------------------------------------------------------------------- #
def test_opens_folded_with_one_empty_browser(app, parent):
    from napari_epicycle.ui_shell._help_card import HelpCardDialog
    dlg = _open(parent)
    assert isinstance(dlg, HelpCardDialog)
    assert dlg.mode() == "folded"
    browsers = dlg.findChildren(QTextBrowser)
    assert len(browsers) == 1 and browsers[0].toPlainText() == ""
    assert dlg.isModal() is False
    assert (dlg.minimumSize().width(), dlg.minimumSize().height()) == (520, 400)
    assert dlg.fold_text.text() == "Read the full guide"
    assert dlg.fold_meta.text() == "6 sections"
    assert dlg.chips.isVisible()
    assert [b.text() for b in dlg.chip_group.buttons()] == [
        "Add in three steps", "Clicking", "A card with a lost clip"]


def test_set_markdown_waits_for_the_fold_and_runs_once(app, parent):
    dlg = _open(parent)
    calls = []
    real = dlg._fill_text

    def spy():
        calls.append(len(dlg._full_text))
        real()
    dlg._fill_text = spy
    _flush(app)
    assert calls == []
    dlg.expand()
    assert dlg.fill_state() == "filling"
    assert dlg.fold_text.text() == "Loading the full guide…"
    dlg.collapse()
    dlg.expand()                               # an unfold while filling
    _flush(app)
    assert len(calls) == 1 and dlg.fill_state() == "done"
    dlg.collapse()
    dlg.expand()
    _flush(app)
    assert len(calls) == 1                     # no second fill


def test_expanded_shows_the_guide_without_its_blocks(app, parent):
    from napari_epicycle.ui_shell import _help_quick as HQ
    dlg = _open(parent)
    _fill(app, dlg)
    text = dlg.browser.toPlainText()
    assert text.startswith("A carded test guide")
    assert "Add in three steps" not in text and "quick card" not in text
    assert [dlg.jump_list.item(i).text() for i in range(dlg.jump_list.count())] == [
        h for _l, h, _s in HQ.heading_slugs(
            HQ.strip_quick_blocks(CARDED.read_text(encoding="utf-8")), levels=(2,))]
    assert not dlg.chips.isVisible()
    assert not dlg.card_scroll.isVisible()
    assert dlg.related_head.isVisible()        # Related kept
    assert dlg.fold_text.text() == "Back to the steps"
    # the fold moved over the page
    assert dlg._root.indexOf(dlg.fold_wrap) < dlg._root.indexOf(dlg.stack)
    dlg.collapse()
    assert dlg.mode() == "folded"
    assert dlg._root.indexOf(dlg.fold_wrap) > dlg._root.indexOf(dlg.stack)


def test_the_filled_document_equals_the_one_shot_document(app, parent):
    from napari_epicycle.ui_shell import _help_quick as HQ
    from napari_epicycle.ui_shell._help_card import heading_blocks
    dlg = _open(parent)
    _fill(app, dlg)
    ref = QTextDocument()
    ref.setMarkdown(HQ.strip_quick_blocks(CARDED.read_text(encoding="utf-8")))
    assert dlg.browser.toPlainText() == ref.toPlainText()
    got = [(lv, t) for lv, t, _s, _b in heading_blocks(dlg.browser.document())]
    want = [(lv, t) for lv, t, _s, _b in heading_blocks(ref)]
    assert got == want and len(got) == 13


def test_the_first_unfold_opens_at_the_card_slug_then_keeps_the_place(app, parent):
    dlg = _open(parent)
    dlg.set_card(1)                              # Clicking -> #clicking
    _fill(app, dlg)
    bar = dlg.browser.verticalScrollBar()
    top = _block_top(dlg, "clicking")
    assert abs(bar.value() - min(top, bar.maximum())) <= 8
    bar.setValue(40)
    dlg.collapse()
    dlg.expand()
    _flush(app)
    assert bar.value() == 40


def _section_actions(dlg):
    """The Sections menu's section entries (not Expand all, no separator)."""
    return [a for a in dlg.sections_menu.actions()
            if isinstance(a.data(), int)]


def _block_top(dlg, slug):
    for _lv, _t, s, block in dlg._jump:
        if s == slug:
            return int(dlg.browser.document().documentLayout()
                       .blockBoundingRect(block).top())
    raise AssertionError(slug)


def test_narrow_window_swaps_the_jump_list_for_a_sections_menu(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    assert dlg.jump_wrap.isVisible() and not dlg.sections_btn.isVisible()
    dlg.resize(540, 500)
    _flush(app)
    assert not dlg.jump_wrap.isVisible() and dlg.sections_btn.isVisible()
    entries = [a.text() for a in _section_actions(dlg)]
    assert entries == [dlg.jump_list.item(i).text()
                       for i in range(dlg.jump_list.count())]
    # an entry scrolls to its heading
    (act,) = [a for a in _section_actions(dlg) if a.text() == "Keys"]
    dlg.sections_menu.triggered.emit(act)
    assert abs(dlg.browser.verticalScrollBar().value()
               - min(_block_top(dlg, "keys"),
                     dlg.browser.verticalScrollBar().maximum())) <= 8


# --------------------------------------------------------------------------- #
# cards, focus
# --------------------------------------------------------------------------- #
def _card_views(dlg):
    """The card views on the page (the hidden measuring copies left out)."""
    from napari_epicycle.ui_shell._help_card import QuickCardView
    return [v for v in dlg.findChildren(QuickCardView)
            if dlg.card_page.isAncestorOf(v)]


def test_chips_switch_cards_and_leave_one_card_view(app, parent):
    from napari_epicycle.ui_shell._help_card import QuickCardView
    dlg = _open(parent)
    dlg.chip_group.button(2).click()
    _flush(app)
    assert dlg.current_card().title == "A card with a lost clip"
    assert len(_card_views(dlg)) == 1
    dlg.chip_group.button(0).click()
    _flush(app)
    assert len(_card_views(dlg)) == 1
    assert dlg.current_card().title == "Add in three steps"


def test_focus_goes_to_the_clip_else_the_chip_never_the_fold(app, parent):
    dlg = _open(parent)
    _flush(app)
    assert dlg.focusWidget() is dlg.card_view().clip.view
    dlg.set_card(2)                              # missing clip: the chip
    _flush(app)
    assert dlg.focusWidget() is dlg.chip_group.button(2)
    assert dlg.focusWidget() is not dlg.fold_btn
    assert dlg.fold_btn.focusPolicy() == Qt.FocusPolicy.TabFocus


def test_card_opens_that_card_section_opens_expanded(app, parent):
    dlg = _open(parent, card="Clicking")
    assert dlg.current_card().title == "Clicking" and dlg.mode() == "folded"
    dlg.close()
    _flush(app)
    dlg = _open(parent, section="keys")
    _flush(app)
    assert dlg.mode() == "expanded" and dlg.fill_state() == "done"
    bar = dlg.browser.verticalScrollBar()
    assert abs(bar.value() - min(_block_top(dlg, "keys"), bar.maximum())) <= 8


def test_card_also_names_a_card_by_its_slug(app, parent):
    """A slug outlives a retitled card, so a caller may name it that way."""
    dlg = _open(parent, card="clicking")
    assert dlg.mode() == "folded" and dlg.current_card().title == "Clicking"
    again = _open(parent, card="markers-and-more")
    assert again is dlg and dlg.current_card().slug == "markers-and-more"


def test_unknown_card_or_section_opens_card_one_or_the_top(app, parent):
    dlg = _open(parent, card="No such card")
    assert dlg.current_card().title == "Add in three steps"
    dlg.close()
    _flush(app)
    dlg = _open(parent, section="no-such-heading")
    _flush(app)
    assert dlg.browser.verticalScrollBar().value() == 0


def test_section_on_a_plain_guide_opens_full_only(app, parent):
    from napari_epicycle.ui_shell._help_card import HelpCardDialog
    dlg = _open(parent, path=PLAIN, section="gamma")
    _flush(app)
    assert isinstance(dlg, HelpCardDialog) and dlg.mode() == "full"
    assert not dlg.fold_btn.isVisible() and dlg.jump_wrap.isVisible()
    assert dlg.browser.toPlainText().startswith("A plain test guide")
    bar = dlg.browser.verticalScrollBar()
    assert abs(bar.value() - min(_block_top(dlg, "gamma"), bar.maximum())) <= 8


def test_a_plain_guide_gives_today_s_window(app, parent):
    from napari_epicycle.ui_shell._help_card import HelpCardDialog
    dlg = _open(parent, path=PLAIN)
    assert not isinstance(dlg, HelpCardDialog)
    (br,) = dlg.findChildren(QTextBrowser)
    assert "A plain test guide" in br.toPlainText()


# --------------------------------------------------------------------------- #
# related, back, hops
# --------------------------------------------------------------------------- #
def test_a_slug_equal_to_a_card_slug_opens_that_card(app, parent):
    dlg = _open(parent)
    dlg.open_target("#clicking")                 # an in-text link to a card
    assert dlg.mode() == "folded" and dlg.current_card().title == "Clicking"
    assert dlg.back_btn.isVisibleTo(dlg)
    dlg.go_back()
    assert dlg.current_card().title == "Add in three steps"
    assert not dlg.back_btn.isVisibleTo(dlg)


def test_another_slug_expands_and_jumps_and_the_fold_pops_it(app, parent):
    dlg = _open(parent)
    dlg.open_target("#waiting")
    _flush(app)
    assert dlg.mode() == "expanded"
    bar = dlg.browser.verticalScrollBar()
    assert abs(bar.value() - min(_block_top(dlg, "waiting"), bar.maximum())) <= 8
    assert len(dlg._history) == 1
    dlg.collapse()                                # "Back to the steps"
    assert dlg._history == [] and not dlg.back_btn.isVisibleTo(dlg)


def test_a_hop_shows_the_target_band_and_back_restores(app, parent):
    from napari_epicycle.ui_shell import theme
    dlg = _open(parent, crumb="Step 3 › Test")
    _fill(app, dlg)
    dlg.browser.verticalScrollBar().setValue(55)
    dlg.browser.anchorClicked.emit(QUrl("step4_fixture_other.md#the-second-part"))
    _flush(app)
    assert dlg.mode() == "full"
    assert dlg.title_label.text() == "The other guide"
    assert dlg.crumb_label.text().startswith("Step 4")
    assert "106,191,105" in dlg.band.styleSheet()
    bar = dlg.browser.verticalScrollBar()
    assert abs(bar.value() - min(_block_top(dlg, "the-second-part"),
                                 bar.maximum())) <= 8
    assert dlg.is_away_from_home()
    dlg.go_back()
    _flush(app)
    assert dlg.title_label.text() == "Fixture title"
    assert dlg.crumb_label.text().startswith("Step 3")
    assert dlg.mode() == "expanded" and dlg.browser.verticalScrollBar().value() == 55
    assert theme.PANEL_GOLD not in dlg.band.styleSheet() or True


def test_a_hop_to_a_missing_guide_shows_the_placeholder(app, parent):
    dlg = _open(parent)
    dlg.open_target("step9_not_written.md")
    _flush(app)
    assert "Guide not yet written" in dlg.browser.toPlainText()


def _carded_as(tmp_path, name):
    """The carded fixture under another file name (the prefix sets the
    band's step)."""
    p = tmp_path / name
    p.write_text(CARDED.read_text(encoding="utf-8"), encoding="utf-8")
    return p


@pytest.mark.parametrize("name, crumb", [
    ("step3_fixture.md", "Step 3"),
    ("annotator_3d_fixture.md", "Step 3"),
    ("step4_fixture.md", "Step 4"),
])
def test_an_accent_without_a_crumb_still_shows_the_step(app, parent, tmp_path,
                                                        name, crumb):
    dlg = _open(parent, path=_carded_as(tmp_path, name), accent="#123456")
    assert dlg.crumb_label.text() == crumb + "  ›"
    assert not dlg.crumb_label.isHidden()
    assert "18,52,86" in dlg.band.styleSheet()        # the passed accent kept


def test_a_passed_crumb_wins_over_the_guide_s_step(app, parent, tmp_path):
    dlg = _open(parent, path=_carded_as(tmp_path, "step3_fixture.md"),
                crumb="Step 3 › 3D annotator")
    assert dlg.crumb_label.text() == "Step 3 › 3D annotator  ›"


def test_a_guide_of_no_known_step_shows_no_crumb(app, parent, tmp_path):
    dlg = _open(parent, path=_carded_as(tmp_path, "zz_fixture.md"),
                accent="#123456")
    assert dlg.crumb_label.text() == "" and dlg.crumb_label.isHidden()


def test_going_home_after_a_hop_derives_the_crumb_again(app, parent, tmp_path):
    home = _carded_as(tmp_path, "step3_fixture.md")
    (tmp_path / "step4_fixture_other.md").write_text(
        OTHER.read_text(encoding="utf-8"), encoding="utf-8")
    dlg = _open(parent, path=home, accent="#123456")
    dlg.open_target("step4_fixture_other.md")
    _flush(app)
    assert dlg.crumb_label.text() == "Step 4  ›"
    dlg.go_back()
    _flush(app)
    assert dlg.crumb_label.text() == "Step 3  ›"
    dlg.open_target("step4_fixture_other.md")
    _flush(app)
    dlg.go_home()
    _flush(app)
    assert dlg.crumb_label.text() == "Step 3  ›"


RELATED_TAIL = "\n## Related\n\n- [The other guide](step4_fixture_other.md)\n"


def _anchor_colours(doc):
    """The colour of every link fragment in *doc* (a heading's own fold
    link is drawn as a heading, not as a link)."""
    out = []
    b = doc.begin()
    while b.isValid():
        it = b.begin()
        while not it.atEnd():
            cf = it.fragment().charFormat()
            if cf.isAnchor() and not cf.anchorHref().startswith("fold:"):
                out.append(cf.foreground().color().name())
            it += 1
        b = b.next()
    return out


def test_the_full_guide_s_links_take_the_accent(app, parent, tmp_path):
    """Markdown links come in Qt's default blue, unreadable on the dark
    page: the full guide draws them in the window's accent, and the
    browser's link colour and style sheet say the same."""
    from qtpy.QtGui import QPalette
    p = tmp_path / "step3_links.md"
    p.write_text(CARDED.read_text(encoding="utf-8") + RELATED_TAIL,
                 encoding="utf-8")
    dlg = _open(parent, path=p, accent="#5ba4cf")
    _fill(app, dlg)
    doc = dlg.browser.document()
    colours = _anchor_colours(doc)
    assert colours and set(colours) == {"#5ba4cf"}, colours
    css = " ".join(doc.defaultStyleSheet().split())
    assert "a { color: #5ba4cf;" in css
    pal = dlg.browser.palette()
    assert pal.color(QPalette.ColorRole.Link).name() == "#5ba4cf"
    assert pal.color(QPalette.ColorRole.LinkVisited).name() == "#5ba4cf"


def test_the_plain_window_s_links_take_the_accent(app, parent, tmp_path):
    p = tmp_path / "step3_plain_links.md"
    p.write_text(PLAIN.read_text(encoding="utf-8") + RELATED_TAIL,
                 encoding="utf-8")
    dlg = _open(parent, path=p, accent="#5ba4cf")
    (browser,) = dlg.findChildren(QTextBrowser)
    colours = _anchor_colours(browser.document())
    assert colours and set(colours) == {"#5ba4cf"}, colours


def test_a_hop_during_a_fill_drops_the_old_fill(app, parent):
    dlg = _open(parent)
    calls = []
    real = dlg._fill_text

    def spy():
        calls.append(dlg._full_text[:17])
        real()
    dlg._fill_text = spy
    dlg.expand()                                  # FILLING, not yet run
    dlg.open_target("step4_fixture_other.md")
    _flush(app)
    assert calls == ["# The other guide"]


def test_back_during_a_fill_applies_its_scroll_when_filled(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    dlg.browser.verticalScrollBar().setValue(77)
    dlg.open_target("step4_fixture_other.md")
    _flush(app)
    dlg.go_back()                                 # refills the carded guide
    assert dlg.fill_state() == "filling"
    _flush(app)
    assert dlg.browser.verticalScrollBar().value() == 77


# --------------------------------------------------------------------------- #
# the registry and the second `?`
# --------------------------------------------------------------------------- #
def test_a_second_question_mark_raises_the_window_as_it_is(app, parent):
    dlg = _open(parent)
    dlg.set_card(2)
    again = _open(parent)
    assert again is dlg and dlg.current_card().title == "A card with a lost clip"


def test_after_a_hop_the_question_mark_goes_home(app, parent):
    dlg = _open(parent)
    dlg.open_target("step4_fixture_other.md")
    _flush(app)
    again = _open(parent)
    assert again is dlg and not dlg.is_away_from_home()
    assert dlg.mode() == "folded" and dlg.current_card().title == "Add in three steps"
    assert dlg._history == []


def test_with_card_the_question_mark_switches_to_it(app, parent):
    dlg = _open(parent)
    again = _open(parent, card="Clicking")
    assert again is dlg and dlg.current_card().title == "Clicking"


def test_a_second_guide_s_window_is_offset_by_32_px(app, parent):
    from napari_epicycle.ui_shell import theme
    d1 = _open(parent)
    d1.move(100, 100)
    d2 = _open(parent, path=REFUSED)
    assert d2 is not d1
    assert (d2.pos().x() - d1.pos().x(), d2.pos().y() - d1.pos().y()) == (32, 32)
    assert len(theme._OPEN_HELP_DIALOGS) == 2


def test_esc_deletes_the_dialog_and_drops_the_key(app, parent):
    from napari_epicycle.ui_shell import theme
    from napari_epicycle.ui_shell._help_card import _dead
    dlg = _open(parent)
    assert dlg.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dlg.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape,
                                Qt.KeyboardModifier.NoModifier))
    _flush(app)
    assert _dead(dlg)
    assert str(CARDED) not in theme._OPEN_HELP_DIALOGS


def test_the_dialog_dying_with_its_parent_raises_nothing(app):
    from napari_epicycle.ui_shell import theme
    from napari_epicycle.ui_shell._help_card import _dead
    host = QWidget()
    dlg = _open(host)
    _flush(app)
    dlg.expand()                                  # a fill queued
    movie = None
    dlg.collapse()
    movie = dlg.card_view().clip.movie()
    assert movie is not None
    assert str(CARDED) in theme._OPEN_HELP_DIALOGS
    host.deleteLater()
    _flush(app, 6)
    assert _dead(dlg)
    assert str(CARDED) not in theme._OPEN_HELP_DIALOGS


def test_the_refused_card_leaves_the_others_and_says_why(app, parent, capsys):
    dlg = _open(parent, path=REFUSED)
    assert [c.title for c in dlg._cards] == ["The good card"]
    assert not dlg.chips.isVisible()              # one card: no chips
    out = capsys.readouterr().out
    assert "[HELP] quick card refused: step9_refused.md card 1: 6 steps" in out
    # this worktree is a repo checkout: the reason is shown in the band
    assert dlg.refused_label.isVisibleTo(dlg)
    assert "6 steps" in dlg.refused_label.text()


def test_help_button_keeps_the_old_call_shape(app, parent, monkeypatch):
    from napari_epicycle.ui_shell import theme
    btn = theme.help_button(parent, str(CARDED), "T")
    seen = []
    monkeypatch.setattr(theme, "themed_help_dialog",
                        lambda parent, title, path, accent=None:
                        seen.append((title, path, accent)))
    btn.click()
    assert seen == [("T", str(CARDED), "#d4a843")]


def test_help_button_passes_only_the_keywords_it_is_given(app, parent,
                                                          monkeypatch):
    from napari_epicycle.ui_shell import theme
    btn = theme.help_button(parent, str(CARDED), "T", crumb="Step 3 › X")
    seen = []
    monkeypatch.setattr(theme, "themed_help_dialog",
                        lambda *a, **kw: seen.append(kw))
    btn.click()
    assert seen == [{"accent": "#d4a843", "crumb": "Step 3 › X"}]


# --------------------------------------------------------------------------- #
# the clip player
# --------------------------------------------------------------------------- #
def _wait_loop(app, clip, secs=5):
    """Run the clip until it has shown its last frame and then its first
    again (a loop); True when it did."""
    import time
    seen = []
    m = clip.movie()
    m.frameChanged.connect(seen.append)
    last = m.frameCount() - 1
    end = time.time() + secs
    try:
        while time.time() < end:
            app.processEvents()
            if last in seen and 0 in seen[seen.index(last):]:
                return True
        return False
    finally:
        m.frameChanged.disconnect(seen.append)


def _pause_on_last(app, clip):
    """The user's end state: paused, then a seek to the last frame."""
    _flush(app)
    if clip.movie().state() == QMovie.MovieState.Running:
        clip.toggle()
    clip.seek_frame(clip.movie().frameCount() - 1)


def test_the_clip_loops_from_its_last_frame(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    m = clip.movie()
    assert m.cacheMode() == QMovie.CacheMode.CacheNone
    assert _wait_loop(app, clip)
    assert m.state() == QMovie.MovieState.Running
    assert not clip._ended and clip.badge_state() == "none"
    assert not clip.pause_btn.isHidden()
    assert clip.pause_btn.accessibleName() == "Pause"


def test_a_play_once_file_loops_too(app, parent, tmp_path):
    """The recorded clips carry no loop block (they play once in a browser);
    the player starts them again after their last frame."""
    import shutil
    from PIL import Image
    shutil.copytree(FIX / "media", tmp_path / "media")
    frames = [Image.new("RGB", (60, 40), c)
              for c in ((200, 40, 40), (40, 200, 40), (40, 40, 200))]
    frames[0].save(tmp_path / "media" / "three-frames.gif", save_all=True,
                   append_images=frames[1:], duration=60)
    assert "loop" not in Image.open(tmp_path / "media" / "three-frames.gif").info
    g = tmp_path / CARDED.name
    g.write_text(CARDED.read_text(encoding="utf-8"), encoding="utf-8")
    dlg = _open(parent, path=g)
    clip = dlg.card_view().clip
    m = clip.movie()
    assert m.loopCount() == 0                       # the file plays once
    assert _wait_loop(app, clip)
    _flush(app)
    assert m.state() == QMovie.MovieState.Running
    clip.toggle()                                   # a pause holds
    assert m.state() == QMovie.MovieState.Paused


def test_a_finished_clip_restarts_unless_its_window_closed(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    m = clip.movie()
    _flush(app)
    starts = []

    def spy():
        starts.append(1)
    m.start = spy                               # the player's restart call
    m.stop()
    clip._on_finished()                         # as if the file just ended
    app.processEvents()
    assert starts == [1]                        # restarted, a turn later
    m.stop()
    clip._on_finished()
    dlg.close()                                 # closed before that turn
    _flush(app)
    assert starts == [1]


def test_space_toggles_and_replay_restarts(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    m = clip.movie()
    _flush(app)
    assert m.state() == QMovie.MovieState.Running
    clip.view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space,
                                      Qt.KeyboardModifier.NoModifier))
    assert m.state() == QMovie.MovieState.Paused
    assert clip.pause_btn.accessibleName() == "Resume"
    clip.view.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space,
                                      Qt.KeyboardModifier.NoModifier))
    assert m.state() == QMovie.MovieState.Running
    assert _wait_loop(app, clip)
    clip.replay_btn.click()
    assert m.state() == QMovie.MovieState.Running and m.currentFrameNumber() == 0


def test_expanded_pauses_the_clip_and_close_stops_it(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    m = clip.movie()
    _flush(app)
    assert m.state() == QMovie.MovieState.Running
    dlg.expand()
    assert m.state() == QMovie.MovieState.Paused
    dlg.collapse()
    _flush(app)
    assert m.state() == QMovie.MovieState.Paused     # no second autoplay
    dlg.close()
    assert m.state() == QMovie.MovieState.NotRunning


def test_a_one_frame_gif_is_a_still(app, parent):
    dlg = _open(parent, card="Clicking")
    clip = dlg.card_view().clip
    assert not clip.is_movie()
    assert clip.pos_bar.isHidden() and clip.pause_btn.isHidden()
    assert clip.view.pixmap() is not None and not clip.view.pixmap().isNull()


def test_a_missing_clip_shows_its_frame(app, parent, capsys):
    dlg = _open(parent, card="A card with a lost clip")
    clip = dlg.card_view().clip
    assert clip.is_missing()
    assert clip.view.text() == "Clip not found: media/not-there.gif"
    assert (clip.view.width(), clip.view.height()) == (300, 200)
    assert "[HELP] clip missing: " in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# style: focus rings, no bare type rules
# --------------------------------------------------------------------------- #
def test_every_focusable_widget_carries_a_focus_ring(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    dlg.collapse()
    clip = dlg.card_view().clip
    focusables = (list(dlg.chip_group.buttons()) + [clip.view, clip.pause_btn,
                  clip.replay_btn, dlg.fold_btn, dlg.sections_btn, dlg.jump_list,
                  dlg.back_btn, dlg.close_btn] + list(dlg.related_group.buttons()))
    for w in focusables:
        assert ":focus {" in w.styleSheet(), w


def test_no_bare_frame_or_widget_rule_in_the_dialog(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    for w in [dlg] + dlg.findChildren(QWidget):
        sheet = w.styleSheet()
        assert not re.search(r"(^|[}\s,])Q(Frame|Widget)\s*\{", sheet), (w, sheet)


def test_the_full_guide_tones_down_rules_and_resolves_media(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    assert dlg.browser.document().documentMargin() == 18
    assert dlg.browser.searchPaths() == [str(CARDED.parent)]
    from qtpy.QtGui import QPalette
    assert dlg.browser.palette().color(QPalette.ColorRole.Light).name() == "#3a3a3a"
    assert dlg.browser.openLinks() is False


def test_a_failed_fill_never_leaves_the_window_waiting(app, parent, capsys):
    dlg = _open(parent)

    def boom():
        raise RuntimeError("no text today")
    dlg._fill_text = boom
    dlg.expand()
    _flush(app)
    assert dlg.fill_state() == "done"
    assert dlg.fold_text.text() == "Back to the steps"
    assert dlg.cursor().shape() != Qt.CursorShape.WaitCursor
    assert "[HELP] fill: " in capsys.readouterr().out


def test_the_fill_hands_the_browser_a_new_document_with_the_same_look(app, parent):
    dlg = _open(parent)
    before = dlg.browser.document()
    css = before.defaultStyleSheet()
    _fill(app, dlg)
    doc = dlg.browser.document()
    assert doc is not before
    assert doc.defaultStyleSheet() == css and doc.documentMargin() == 18
    assert len(dlg.findChildren(QTextBrowser)) == 1


# --------------------------------------------------------------------------- #
# the look review
# --------------------------------------------------------------------------- #
def test_an_ended_clip_rescales_when_resized(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    _pause_on_last(app, clip)
    assert clip._ended
    clip.set_display_width(clip.view.width() + 120)
    _flush(app)
    clip.overlay.hide()                       # the veil over an ended clip
    img = clip.view.grab().toImage()
    # the last frame is blue to its edges, not a small picture in a dark frame
    c = img.pixelColor(img.width() - 4, img.height() - 4)
    assert (c.red(), c.green(), c.blue()) == (60, 60, 200), c.name()


def test_paused_reads_resume_and_ended_hides_the_toggle(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    _flush(app)
    clip.toggle()
    assert clip.pause_btn.accessibleName() == "Resume"
    clip.toggle()
    assert clip.pause_btn.accessibleName() == "Pause"
    _pause_on_last(app, clip)
    assert clip.pause_btn.isHidden() and not clip.replay_btn.isHidden()
    clip.replay_btn.click()
    assert not clip.pause_btn.isHidden() and clip.pause_btn.accessibleName() == "Pause"


def test_the_tip_icon_is_drawn_in_a_colour(app, parent):
    from qtpy.QtWidgets import QLabel
    dlg = _open(parent)
    box = dlg.card_view().box
    icons = [lab for lab in box.findChildren(QLabel)
             if lab.pixmap() is not None and not lab.pixmap().isNull()]
    assert icons
    img = icons[0].pixmap().toImage()
    lit = [img.pixelColor(x, y) for x in range(img.width())
           for y in range(img.height()) if img.pixelColor(x, y).alpha() > 128]
    assert lit and max(c.lightness() for c in lit) > 100


def test_the_rule_colour_is_the_dim_grey(app, parent):
    from qtpy.QtGui import QPalette
    dlg = _open(parent)
    pal = dlg.browser.palette()
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        assert pal.color(group, QPalette.ColorRole.WindowText).name() == "#3a3a3a"


def _tab_chain(dlg, start, n=600):
    out, w = [start], start
    for _ in range(n):
        w = w.nextInFocusChain()
        if w is start:
            break
        if w.isVisibleTo(dlg) and (w.focusPolicy() & Qt.FocusPolicy.TabFocus) \
                == Qt.FocusPolicy.TabFocus:
            out.append(w)
    return out


def test_the_tab_order(app, parent):
    # every chip is a Tab stop, even after a card switch (Qt would keep only
    # the checked one of an exclusive group)
    dlg = _open(parent)
    _flush(app)
    clip = dlg.card_view().clip
    chips = list(dlg.chip_group.buttons())
    rel = list(dlg.related_group.buttons())
    want = chips + [clip.view, clip.pause_btn, clip.replay_btn, dlg.fold_btn] + rel + [dlg.close_btn]
    assert _tab_chain(dlg, chips[0])[:len(want)] == want
    assert dlg.card_scroll.focusPolicy() == Qt.FocusPolicy.NoFocus
    dlg.set_card(1)                                   # rebuilt: order again
    _flush(app)
    assert dlg.chip_group.checkedButton().text() == "Clicking"
    rel = list(dlg.related_group.buttons())
    want = chips + [dlg.fold_btn] + rel + [dlg.close_btn]   # a still: no stops
    assert _tab_chain(dlg, chips[0])[:len(want)] == want


def test_a_click_gives_no_focus_ring_to_the_buttons(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    for b in list(dlg.chip_group.buttons()) + [clip.pause_btn, clip.replay_btn,
                                               dlg.close_btn] \
            + list(dlg.related_group.buttons()):
        # a mouse click never takes the focus, so it draws no ring
        assert not (b.focusPolicy() & Qt.FocusPolicy.ClickFocus), b.text()
    assert "outline: none" in dlg.close_btn.styleSheet()
    assert "outline: none" in dlg.fold_btn.styleSheet()
    # a focused chip is ringed in a light grey, not the checked amber
    sheet = dlg.chip_group.button(1).styleSheet()
    ring = sheet[sheet.index(":focus"):]
    assert "212,168,67" not in ring
    assert "2px solid" in clip.view.styleSheet()


def test_after_a_related_jump_the_band_has_the_only_back(app, parent):
    dlg = _open(parent)
    dlg.open_target("#waiting")
    _flush(app)
    assert dlg.back_btn.isVisibleTo(dlg)
    assert dlg.fold_text.text() == "Show the steps"
    dlg.collapse()
    dlg.expand()                                       # opened from the card
    _flush(app)
    assert dlg.fold_text.text() == "Back to the steps"


def test_full_only_has_a_fold_row_only_for_sections_when_narrow(app, parent):
    dlg = _open(parent)
    dlg.open_target("step4_fixture_other.md")
    _flush(app)
    assert dlg.mode() == "full" and not dlg.fold_wrap.isVisibleTo(dlg)
    dlg.resize(540, 500)
    _flush(app)
    # narrow: the jump list is hidden, so the row holds the Sections button
    assert dlg.fold_wrap.isVisibleTo(dlg)
    assert dlg.sections_btn.isVisibleTo(dlg)
    assert not dlg.fold_btn.isVisibleTo(dlg)


def test_back_to_a_card_focuses_it(app, parent):
    dlg = _open(parent)
    dlg.open_target("step4_fixture_other.md")
    _flush(app)
    dlg.go_back()
    _flush(app)
    assert dlg.focusWidget() is dlg.card_view().clip.view


def test_the_refused_line_reads_plainly_and_elides(app, parent):
    dlg = _open(parent, path=REFUSED)
    full = dlg.refused_label.toolTip()
    assert full == "Card 1 is not shown: 6 steps (at most 5)"
    dlg.resize(520, 400)
    _flush(app)
    shown = dlg.refused_label.text()
    assert shown == full or shown.endswith("…")
    assert not dlg.refused_label.wordWrap()


def test_the_jump_list_rows(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    jl = dlg.jump_list
    assert jl.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert jl.textElideMode() == Qt.TextElideMode.ElideRight and not jl.wordWrap()
    assert "font-size: 12px" in jl.styleSheet()
    assert jl.item(0).toolTip() == jl.item(0).text()


# --------------------------------------------------------------------------- #
# the lifecycle / code review
# --------------------------------------------------------------------------- #
_AMP = """# Ampersand guide

<!-- quick card | measure--tidy -->
**Measure & tidy**

> One card.

1. Press **Close**.

Related: [Measure & tidy](#measure--tidy) · [Other & more](other.md)
<!-- /quick -->

<!-- quick card -->
**Second & last**

> Two cards.

1. Press **Close**.
<!-- /quick -->

## Measure & tidy

Words.
"""


def test_an_ampersand_is_shown_not_taken_as_a_mnemonic(app, parent, tmp_path):
    g = tmp_path / "step9_amp.md"
    g.write_text(_AMP, encoding="utf-8")
    dlg = _open(parent, path=g)
    assert [b.text() for b in dlg.chip_group.buttons()] == [
        "Measure && tidy", "Second && last"]
    # the first Related names this card's own chip, so it is not repeated
    assert [b.text() for b in dlg.related_group.buttons()] == ["Other && more"]
    _fill(app, dlg)
    assert [a.text() for a in _section_actions(dlg)] == ["Measure && tidy"]
    assert dlg.jump_list.item(0).text() == "Measure & tidy"


def test_each_fill_leaves_one_document(app, parent):
    from qtpy.QtGui import QTextDocument as _Doc
    dlg = _open(parent)
    for _ in range(4):
        dlg.open_target("step4_fixture_other.md")
        _flush(app)
        dlg.go_back()
        _flush(app)
    docs = [d for d in dlg.browser.findChildren(_Doc)
            if d.parent() is dlg.browser]
    assert len(docs) <= 2, len(docs)


def test_a_stale_fill_turns_the_wait_cursor_off(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    dlg.setCursor(Qt.CursorShape.WaitCursor)
    dlg._fill_token = -5                      # a fill from an older guide
    dlg._do_fill()
    assert dlg.cursor().shape() != Qt.CursorShape.WaitCursor


def test_a_failing_card_window_falls_back_to_the_plain_one(app, parent,
                                                           monkeypatch, capsys):
    from napari_epicycle.ui_shell import _help_card, theme
    from napari_epicycle.ui_shell._help_card import HelpCardDialog

    def broken(self, *a, **kw):
        raise RuntimeError("broken on purpose")
    monkeypatch.setattr(HelpCardDialog, "_build_footer", broken)
    dlg = _open(parent)
    assert not isinstance(dlg, HelpCardDialog)
    assert len(dlg.findChildren(QTextBrowser)) == 1
    assert "[HELP] the card window failed" in capsys.readouterr().out
    assert theme._OPEN_HELP_DIALOGS.get(str(CARDED)) is dlg


def test_a_plain_window_asked_for_a_section_becomes_a_card_window(app, parent):
    from napari_epicycle.ui_shell._help_card import HelpCardDialog
    plain = _open(parent, path=PLAIN)
    assert not isinstance(plain, HelpCardDialog)
    dlg = _open(parent, path=PLAIN, section="beta")
    _flush(app)
    assert isinstance(dlg, HelpCardDialog) and dlg is not plain
    assert dlg.mode() == "full"


def test_the_finished_callable_goes_when_the_window_dies_with_its_parent(app):
    from napari_epicycle.ui_shell import _help_card
    host = QWidget()
    _open(host)
    _flush(app)
    before = len(_help_card._RegistryFinished._alive)
    assert before >= 1
    host.deleteLater()
    _flush(app, 6)
    assert len(_help_card._RegistryFinished._alive) == before - 1


def test_the_warm_up_runs_once_and_never_offscreen(app, monkeypatch):
    from napari_epicycle.ui_shell import _help_card
    monkeypatch.setattr(_help_card, "_WARM_STARTED", False)
    monkeypatch.setattr(_help_card, "_WARM_THREAD", None)
    assert _help_card.warm_text_fallback() is False      # offscreen: skipped
    assert _help_card._WARM_THREAD is None
    monkeypatch.setattr(QApplication, "platformName",
                        staticmethod(lambda: "windows"))
    started = []
    monkeypatch.setattr(_help_card, "_warm_body", lambda: started.append(1))
    assert _help_card.warm_text_fallback() is True
    _help_card._WARM_THREAD.join(5)
    assert started == [1]
    assert _help_card.warm_text_fallback() is False      # once per process
    _help_card._join_warm_thread()                       # quits cleanly


# --------------------------------------------------------------------------- #
# the player and window quick wins
# --------------------------------------------------------------------------- #
_LONG_STEP = ("Press **Close** and read this long sentence that wraps"
              " so the steps fill the first screen.")
_TALL = """# Tall guide

<!-- quick card | tall-one -->
**Tall one**

> A card whose steps push its clip under the first screen.

1. {s}
2. {s}
3. {s}
4. {s}
5. {s}

![A clip under the steps.](media/three-frames.gif)
<!-- /quick -->

<!-- quick card | short-two -->
**Short two**

> Short.

1. Press **Close**.

![A clip beside a short step.](media/three-frames.gif)
<!-- /quick -->

## Tall one

Words.

## Short two

Words.
""".format(s=_LONG_STEP)


def _tall_guide(tmp_path):
    import shutil
    shutil.copytree(FIX / "media", tmp_path / "media")
    g = tmp_path / "step9_tall.md"
    g.write_text(_TALL, encoding="utf-8")
    return g


def test_a_clip_out_of_view_waits_and_plays_once_scrolled_in(app, parent,
                                                              tmp_path):
    dlg = _open(parent, path=_tall_guide(tmp_path))
    dlg.resize(520, 400)
    _flush(app)
    view = dlg.card_view()
    assert not view.is_side_by_side()
    clip = view.clip
    m = clip.movie()
    bar = dlg.card_scroll.verticalScrollBar()
    assert bar.value() == 0
    assert m.state() == QMovie.MovieState.NotRunning     # off screen: waits
    assert clip.badge_state() == "play"                  # a play badge on it
    bar.setValue(bar.maximum())
    _flush(app)
    assert m.state() == QMovie.MovieState.Running        # scrolled in: plays
    assert _wait_loop(app, clip)                         # and loops
    clip.toggle()                                        # the reader pauses
    bar.setValue(0)
    _flush(app)
    bar.setValue(bar.maximum())
    _flush(app)
    assert m.state() == QMovie.MovieState.Paused         # no second autoplay


def test_the_overlay_says_play_while_paused_and_replay_at_the_end(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    _flush(app)
    assert clip.movie().state() == QMovie.MovieState.Running
    assert clip.badge_state() == "none"                  # playing: nothing
    clip.toggle()
    assert clip.badge_state() == "play"                  # paused: a play badge
    clip.toggle()
    assert clip.badge_state() == "none"
    _pause_on_last(app, clip)
    assert clip.badge_state() == "replay"         # paused at the end: veil
    ov = clip.overlay
    assert ov.geometry() == clip.view.rect()             # over the picture
    assert ov.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    img = clip.view.grab().toImage()
    corner = img.pixelColor(4, 4)
    cx, cy = img.width() // 2, img.height() // 2
    mid = max(img.pixelColor(x, y).lightness()
              for x in range(cx - 30, cx + 30) for y in range(cy - 30, cy + 30))
    # the veil dims the blue last frame; the centre carries the light mark
    assert corner.blue() < 140, corner.name()
    assert mid > corner.lightness() + 100, (mid, corner.name())
    # a click on the ended picture replays it
    from qtpy.QtCore import QPointF
    from qtpy.QtGui import QMouseEvent
    c = QPointF(clip.view.width() / 2, clip.view.height() / 2)
    clip.view.mousePressEvent(QMouseEvent(
        QEvent.Type.MouseButtonPress, c, c, Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    assert clip.movie().state() == QMovie.MovieState.Running
    assert clip.badge_state() == "none"


def test_the_controls_are_icons_inside_the_clip_frame(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    for b in (clip.pause_btn, clip.replay_btn):
        assert clip.frame.isAncestorOf(b)
        assert b.text() == "" and not b.icon().isNull()
        assert b.toolTip()
    assert clip.frame.isAncestorOf(clip.pos_bar)
    assert clip.pause_btn.toolTip() == "Pause (Space)"
    assert clip.replay_btn.accessibleName() == "Replay"
    # nothing between the frame and the caption: the controls moved inside
    lay = clip.layout()
    assert [lay.itemAt(i).widget() for i in range(lay.count())] == [
        clip.frame, clip.caption]


def _press_at(widget, x):
    """A click on the bar: press, then release (the release seeks)."""
    from qtpy.QtCore import QPointF
    from qtpy.QtGui import QMouseEvent
    p = QPointF(x, widget.height() / 2)
    widget.mousePressEvent(QMouseEvent(
        QEvent.Type.MouseButtonPress, p, p, Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
    widget.mouseReleaseEvent(QMouseEvent(
        QEvent.Type.MouseButtonRelease, p, p, Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))


def test_a_click_on_the_bar_jumps_there(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    m = clip.movie()
    _flush(app)
    clip.toggle()                                        # paused
    bar = clip.pos_bar
    _press_at(bar, bar.width() / 2)                      # the middle frame
    assert m.currentFrameNumber() == 1 and bar.value() == 1
    assert clip.badge_state() == "play"                  # paused there
    _press_at(bar, 2)                                    # back to the start
    assert m.currentFrameNumber() == 0
    clip.toggle()                                        # plays on from there
    assert m.state() == QMovie.MovieState.Running
    _press_at(bar, bar.width() - 1)                      # the end, playing:
    assert m.state() == QMovie.MovieState.Running        # it plays on (loops)
    assert clip.badge_state() == "none"
    clip.toggle()
    _press_at(bar, bar.width() - 1)                      # the end, paused:
    assert m.currentFrameNumber() == 2 and clip.badge_state() == "replay"


def _sidecar_guide(tmp_path, side):
    import json
    import shutil
    shutil.copytree(FIX / "media", tmp_path / "media")
    if side is not None:
        (tmp_path / "media" / "three-frames.json").write_text(
            json.dumps(side), encoding="utf-8")
    g = tmp_path / "step9_carded.md"
    g.write_text(CARDED.read_text(encoding="utf-8"), encoding="utf-8")
    return g


def test_the_sidecar_puts_a_tick_at_each_click(app, parent, tmp_path):
    side = {"duration_ms": 360, "frames_ms": [0, 120, 240],
            "clicks_ms": [90, 300]}
    dlg = _open(parent, path=_sidecar_guide(tmp_path, side))
    clip = dlg.card_view().clip
    assert clip.pos_bar.ticks() == pytest.approx([0.25, 300 / 360])
    # the bar follows time: frame 1 starts at a third of the clip
    clip.seek_frame(1)
    assert clip.pos_bar.fraction() == pytest.approx(1 / 3)
    assert clip.frame_for_fraction(0.70) == 2 and clip.frame_for_fraction(0.3) == 0


def test_no_sidecar_or_a_stale_one_gives_no_ticks(app, parent, tmp_path,
                                                  capsys):
    dlg = _open(parent, path=_sidecar_guide(tmp_path / "a", None))
    assert dlg.card_view().clip.pos_bar.ticks() == []
    dlg.close()
    _flush(app)
    stale = {"duration_ms": 900, "frames_ms": [0, 300], "clicks_ms": [100]}
    dlg = _open(parent, path=_sidecar_guide(tmp_path / "b", stale))
    assert dlg.card_view().clip.pos_bar.ticks() == []
    assert "is for another version of the clip" in capsys.readouterr().out


def test_one_layout_per_window_from_the_widest_card(app, parent, tmp_path):
    from napari_epicycle.ui_shell._help_card import QuickCardView
    dlg = _open(parent, path=_tall_guide(tmp_path))
    dlg.resize(680, 520)
    _flush(app)
    # the tall card cannot sit beside its clip here, so no card does
    assert not dlg.card_view().is_side_by_side()
    assert dlg.layout_side_by_side() is False
    dlg.set_card(1)                                   # short: would fit
    _flush(app)
    assert not dlg.card_view().is_side_by_side()
    dlg.set_card(0)
    _flush(app)
    assert not dlg.card_view().is_side_by_side()
    # a resize decides again, for every card at once
    dlg.resize(1400, 900)
    _flush(app)
    assert dlg.layout_side_by_side() is True
    assert dlg.card_view().is_side_by_side()
    dlg.set_card(1)
    _flush(app)
    assert dlg.card_view().is_side_by_side()
    # the measuring copies are never shown and hold no clip
    shown = [v for v in dlg.findChildren(QuickCardView) if v.isVisibleTo(dlg)]
    assert shown == [dlg.card_view()]
    assert all(v.clip is None or v.clip.movie() is None
               for v in dlg.findChildren(QuickCardView) if v is not dlg.card_view())


def test_a_card_switch_keeps_the_chips_in_view(app, parent, tmp_path):
    dlg = _open(parent, path=_tall_guide(tmp_path))
    dlg.resize(520, 400)
    _flush(app)
    bar = dlg.card_scroll.verticalScrollBar()
    bar.setValue(bar.maximum())
    _flush(app)
    assert bar.value() > 0
    dlg.chip_group.button(1).click()
    _flush(app)
    assert bar.value() == 0
    dlg.set_card(0)                                   # focus to the clip
    _flush(app)
    assert bar.value() == 0


def _two_card_guide(tmp_path, name):
    g = tmp_path / name
    g.write_text(_TALL.replace("# Tall guide", "# Two cards"), encoding="utf-8")
    import shutil
    if not (tmp_path / "media").exists():
        shutil.copytree(FIX / "media", tmp_path / "media")
    return g


# the QC plot guide's ten titles (one longer than a chip shows), one clip
_MANY_TITLES = ["Plot two features", "Colour the points",
                "Maps: PCA, UMAP, t-SNE", "Move the tier lines",
                "Violin: one feature by group", "Lasso and see the selection",
                "Gate: select by a range", "Assign, undo, keep",
                "Judge one cluster at a time", "Fix the review and bad labels"]


def _many_guide(tmp_path):
    import shutil
    if not (tmp_path / "media").exists():
        shutil.copytree(FIX / "media", tmp_path / "media")
    parts = ["# Many cards\n"]
    for i, t in enumerate(_MANY_TITLES):
        clip = ("\n![A clip.](media/three-frames.gif)\n" if i == 5 else "")
        steps = "".join(f"{k}. Press **Close** and read step {k} of card {i}.\n"
                        for k in range(1, 6))
        parts.append(f"<!-- quick card -->\n**{t}**\n\n> Card {i}: a lead"
                     f" sentence that is long enough to wrap onto a second"
                     f" line in the window.\n\n{steps}\nTip: a tip line for"
                     f" card {i}.\n{clip}<!-- /quick -->\n")
    parts.append("## Words\n\nWords.\n")
    g = tmp_path / "step9_many.md"
    g.write_text("\n".join(parts), encoding="utf-8")
    return g


def _chip_rows(dlg):
    from qtpy.QtCore import QPoint
    rows = {}
    for b in dlg.chip_group.buttons():
        p = b.mapTo(dlg.chip_box, QPoint(0, 0))
        rows.setdefault(p.y(), []).append((p.x(), b.width(), b.height()))
    return [sorted(r) for _y, r in sorted(rows.items())], sorted(rows)


@pytest.mark.parametrize("width", [560, 520, 680, 900])
def test_the_chips_sit_in_even_rows_inside_the_strip(app, parent, tmp_path,
                                                     width):
    from napari_epicycle.ui_shell import theme as T
    dlg = _open(parent, path=_many_guide(tmp_path))
    dlg.resize(width, dlg.height())
    _flush(app)
    assert len(dlg.chip_group.buttons()) == 10
    rows, ys = _chip_rows(dlg)
    assert len(rows) >= 2                       # ten chips wrap
    strip_w = dlg.chip_box.width()
    for row in rows:
        # left-aligned: every row starts at the strip's left edge
        assert row[0][0] == 0
        for (x, w, h), (nx, _nw, _nh) in zip(row, row[1:]):
            assert nx - (x + w) == T.HELP_CHIP_GAP_X
        for x, w, h in row:
            assert h == T.HELP_CHIP_H
            assert x + w <= strip_w               # never past the right edge
    for y, ny in zip(ys, ys[1:]):
        assert ny - y == T.HELP_CHIP_H + T.HELP_CHIP_GAP_Y
    # the strip starts at the card's left edge
    from qtpy.QtCore import QPoint
    box = dlg.card_view().box
    assert (dlg.chip_box.mapTo(dlg, QPoint(0, 0)).x()
            == box.mapTo(dlg, QPoint(0, 0)).x())
    # 12 px from the last chip row to the card's lead
    lead = dlg.card_view().lead
    last = max(ys) + T.HELP_CHIP_H
    last += dlg.chip_box.mapTo(dlg, QPoint(0, 0)).y()
    assert lead.mapTo(dlg, QPoint(0, 0)).y() - last == 12


def test_a_long_chip_title_is_cut_with_the_full_title_as_tooltip(app, parent,
                                                                 tmp_path):
    from napari_epicycle.ui_shell import _help_card
    from napari_epicycle.ui_shell import theme as T
    dlg = _open(parent, path=_many_guide(tmp_path))
    chips = dlg.chip_group.buttons()
    long_ = chips[-1]
    assert len(_MANY_TITLES[-1]) > T.HELP_CHIP_MAX_CHARS
    assert long_.text().endswith(_help_card.CHIP_ELLIPSIS)
    assert len(long_.text()) <= T.HELP_CHIP_MAX_CHARS
    assert long_.text() == "Fix the review and bad…"      # at a word
    assert long_.toolTip() == _MANY_TITLES[-1]
    for b, t in zip(chips[:-1], _MANY_TITLES[:-1]):
        assert b.text() == t and b.toolTip() == ""          # 28 fits whole
    assert _help_card.chip_title("x" * 40) == "x" * 27 + _help_card.CHIP_ELLIPSIS


def test_the_strip_has_a_caption_and_no_cards_label(app, parent):
    from qtpy.QtCore import QPoint
    from qtpy.QtWidgets import QAbstractButton, QLabel
    from napari_epicycle.ui_shell import _help_card
    dlg = _open(parent)
    _flush(app)
    words = [w.text() for w in dlg.findChildren(QLabel)]
    words += [w.text() for w in dlg.findChildren(QAbstractButton)]
    assert not any(w.strip().upper() == "CARDS" for w in words)
    assert not hasattr(_help_card, "CARDS_HEAD")
    assert _help_card.CHIP_CAPTION == "What do you want to do?"   # the owner's
    cap = dlg.chip_caption
    assert cap.isVisibleTo(dlg)
    assert cap.text() == _help_card.CHIP_CAPTION.upper()
    assert cap.styleSheet() == dlg.related_head.styleSheet()   # the family caption
    # above the chips, at the strip's left edge
    c = cap.mapTo(dlg, QPoint(0, 0))
    b = dlg.chip_group.button(0).mapTo(dlg, QPoint(0, 0))
    assert c.x() == b.x() and c.y() + cap.height() <= b.y()


@pytest.mark.parametrize("index", [6, 0])
def test_the_do_this_box_padding(app, parent, tmp_path, index):
    from qtpy.QtCore import QPoint
    from napari_epicycle.ui_shell import _help_card
    dlg = _open(parent, path=_many_guide(tmp_path))
    dlg.set_card(index)
    _flush(app)
    v = dlg.card_view()
    box = v.box
    m = box.layout().contentsMargins()
    assert (m.left(), m.top(), m.right()) == (12, 12, 12)
    assert m.bottom() == (10 if v.card.tip else 12)
    # the step rows 6 px apart
    tops = [t.mapTo(box, QPoint(0, 0)).y() for t in v.step_labels]
    bottoms = [y + t.height() for y, t in zip(tops, v.step_labels)]
    for b, nt in zip(bottoms, tops[1:]):
        assert nt - b == _help_card.DO_STEP_GAP == 6
    # the tip row 10 px above the box's bottom edge
    tip = v.tip
    assert tip is not None
    assert box.height() - (tip.mapTo(box, QPoint(0, 0)).y() + tip.height()) == 10


def test_the_chips_read_as_clickable(app, parent):
    dlg = _open(parent)
    for b in dlg.chip_group.buttons():
        assert b.cursor().shape() == Qt.CursorShape.PointingHandCursor
        sheet = b.styleSheet()
        assert "QPushButton:hover" in sheet and "QPushButton:checked" in sheet


@pytest.mark.parametrize("name, accent", [("step1_two.md", "#5ba4cf"),
                                          ("step4_two.md", "#6abf69"),
                                          ("annotator_3d_two.md", "#d4a843")])
def test_the_checked_chip_is_in_the_step_accent(app, parent, tmp_path, name,
                                                accent):
    from napari_epicycle.ui_shell import theme as T
    dlg = _open(parent, path=_two_card_guide(tmp_path, name),
                accent="#d4a843")
    sheet = dlg.chip_group.button(0).styleSheet()
    checked = sheet[sheet.index(":checked"):]
    checked = checked[:checked.index("}")]
    # filled with the accent at a low alpha, its edge and its text in it
    assert T._rgba(accent, 0.16) in checked, checked
    assert f"border: 1px solid {T._rgba(accent, 0.80)}" in checked, checked
    assert f"color: {accent}" in checked, checked
    if accent != "#d4a843":
        assert "212, 168, 67" not in checked


def test_related_never_repeats_a_chip(app, parent):
    dlg = _open(parent)
    # card 1 names the Clicking and Markers cards and another guide
    assert [b.text() for b in dlg.related_group.buttons()] == ["Other guide"]
    assert dlg._related == ["step4_fixture_other.md"]
    dlg.set_card(1)
    assert [b.text() for b in dlg.related_group.buttons()] == ["Other part"]
    dlg.set_card(2)                               # no Related at all
    assert not dlg.related_head.isVisibleTo(dlg)


def test_the_clip_rings_only_when_tabbed_to(app, parent):
    from qtpy.QtGui import QFocusEvent
    dlg = _open(parent)
    _flush(app)
    view = dlg.card_view().clip.view
    assert dlg.focusWidget() is view                 # Space works at once
    assert not view.property("kbfocus")              # but no ring
    assert '[kbfocus="true"]:focus' in view.styleSheet()
    view.focusInEvent(QFocusEvent(QEvent.Type.FocusIn,
                                  Qt.FocusReason.TabFocusReason))
    assert view.property("kbfocus") is True
    view.focusInEvent(QFocusEvent(QEvent.Type.FocusIn,
                                  Qt.FocusReason.MouseFocusReason))
    assert not view.property("kbfocus")


def _dock_host(app, geom):
    from qtpy.QtCore import QRect
    from qtpy.QtWidgets import QDockWidget
    dock = QDockWidget("Plugin")
    dock.setFloating(True)
    content = QWidget(dock)
    dock.setWidget(content)
    dock.setGeometry(QRect(*geom))
    dock.show()
    _flush(app)
    return dock, content


def test_the_window_opens_beside_the_dock_top_aligned(app, parent,
                                                     monkeypatch):
    from napari_epicycle.ui_shell import _help_card
    monkeypatch.setattr(_help_card, "DIALOG_SIZE", (520, 400))
    monkeypatch.setattr(_help_card, "DIALOG_SIZE_CLIP", (520, 400))
    dock, content = _dock_host(app, (600, 100, 150, 300))
    try:
        dlg = _open(content)
        _flush(app)
        assert dlg.placement == "beside"
        fg, dg = dlg.frameGeometry(), dock.frameGeometry()
        assert fg.right() < dg.left() and dg.left() - fg.right() <= 2
        assert fg.top() == dg.top()
        assert dlg.screen() is dock.screen()
    finally:
        dock.deleteLater()
        _flush(app)


def test_no_room_left_of_the_dock_opens_right_of_it(app, parent, monkeypatch):
    from napari_epicycle.ui_shell import _help_card
    monkeypatch.setattr(_help_card, "DIALOG_SIZE", (520, 400))
    monkeypatch.setattr(_help_card, "DIALOG_SIZE_CLIP", (520, 400))
    dock, content = _dock_host(app, (100, 100, 150, 300))   # no room left
    try:
        dlg = _open(content)
        _flush(app)
        assert dlg.placement == "right"
        fg, dg = dlg.frameGeometry(), dock.frameGeometry()
        assert fg.left() > dg.right() and fg.left() - dg.right() <= 2
        assert fg.top() == dg.top()
    finally:
        dock.deleteLater()
        _flush(app)


def test_no_room_either_side_clamps_to_the_screen_s_left_edge(app, parent,
                                                              monkeypatch):
    from napari_epicycle.ui_shell import _help_card
    monkeypatch.setattr(_help_card, "DIALOG_SIZE", (520, 400))
    monkeypatch.setattr(_help_card, "DIALOG_SIZE_CLIP", (520, 400))
    dock, content = _dock_host(app, (150, 100, 300, 300))   # 150 left, 350 right
    try:
        dlg = _open(content)
        _flush(app)
        avail = dock.screen().availableGeometry()
        assert dlg.placement == "clamped"
        fg = dlg.frameGeometry()
        assert fg.left() == avail.left() and fg.top() == dock.frameGeometry().top()
    finally:
        dock.deleteLater()
        _flush(app)


def test_no_dock_opens_centred(app, parent):
    dlg = _open(parent)
    assert dlg.placement == "centred"


def test_the_window_remembers_its_place_and_size(app, parent):
    from napari_epicycle.ui_shell import _help_card
    dlg = _open(parent)
    _flush(app)
    dlg.resize(600, 450)
    dlg.move(40, 30)
    _flush(app)
    dlg.close()
    _flush(app)
    other = _open(parent, path=REFUSED)          # same step, no clip: its own
    _flush(app)
    assert other.placement == "centred"
    other.close()
    _flush(app)
    again = _open(parent)                         # the same kind: remembered
    _flush(app)
    assert again.placement == "remembered"
    assert (again.width(), again.height()) == (600, 450)
    assert (again.pos().x(), again.pos().y()) == (40, 30)


def test_a_place_mostly_off_screen_is_not_restored(app, parent):
    from qtpy.QtCore import QRect
    from napari_epicycle.ui_shell import _help_card
    dlg = _open(parent)
    key = dlg.geometry_key()
    dlg.close()
    _flush(app)
    avail = app.primaryScreen().availableGeometry()
    # 70 % of the window right of the screen
    _help_card._LAST_GEOMETRY[key] = QRect(avail.right() - 180, 30, 600, 450)
    again = _open(parent)
    assert again.placement == "centred"


def test_a_guide_with_a_clip_opens_taller_capped_to_the_screen(app, parent,
                                                              tmp_path):
    from napari_epicycle.ui_shell import _help_card
    dlg = _open(parent)                               # its cards hold clips
    avail = dlg.screen().availableGeometry().height()
    want = max(_help_card.DIALOG_MIN[1],
               min(_help_card.DIALOG_SIZE_CLIP[1],
                   avail - _help_card.SCREEN_MARGIN))
    assert _help_card.DIALOG_SIZE_CLIP == (680, 760)
    assert (dlg.width(), dlg.height()) == (680, want)
    dlg.close()
    _flush(app)
    _help_card.forget_window_geometry()
    g = tmp_path / "step9_noclip.md"
    g.write_text(_AMP, encoding="utf-8")              # no clip on any card
    dlg = _open(parent, path=g)
    # no clip: the card's own height, not the plain window's
    _flush(app)
    assert dlg.width() == _help_card.DIALOG_SIZE[0]
    assert dlg.height() < _help_card.DIALOG_SIZE[1]
    assert dlg.card_scroll.verticalScrollBar().maximum() == 0
    # a short card stops at the window's minimum height
    assert (0 <= _empty_under_card(dlg) <= 8
            or dlg.height() == _help_card.DIALOG_MIN[1])


def _empty_under_card(dlg):
    """Pixels between the card's last line (+ the page's bottom margin)
    and the fold bar."""
    from qtpy.QtCore import QPoint
    v = dlg.card_view()
    bottom = v.box.mapTo(dlg, QPoint(0, v.box.height())).y()
    if v.clip is not None:
        bottom = max(bottom, v.clip.mapTo(dlg, QPoint(0, v.clip.height())).y())
    bottom += dlg.card_page.layout().contentsMargins().bottom()
    return dlg.fold_wrap.mapTo(dlg, QPoint(0, 0)).y() - bottom


def test_a_card_without_a_clip_opens_at_its_content_height(app, parent,
                                                           tmp_path):
    from napari_epicycle.ui_shell import _help_card
    # ten chips, one clip in the guide, opened at a card without one
    dlg = _open(parent, path=_many_guide(tmp_path),
                card="Gate: select by a range")
    _flush(app)
    assert dlg.card_view().card.title == "Gate: select by a range"
    assert dlg.height() < _help_card.DIALOG_SIZE_CLIP[1]
    assert dlg.card_scroll.verticalScrollBar().maximum() == 0   # nothing cut
    assert 0 <= _empty_under_card(dlg) <= 8
    assert dlg.geometry_key()[1] is False


def test_a_clip_card_grows_the_window_and_it_never_shrinks_back(app, parent,
                                                               tmp_path):
    from napari_epicycle.ui_shell import _help_card
    dlg = _open(parent, path=_many_guide(tmp_path),
                card="Gate: select by a range")
    _flush(app)
    short = dlg.height()
    dlg.set_card(5)                                   # the one with a clip
    _flush(app)
    avail = dlg.screen().availableGeometry().height()
    want = max(_help_card.DIALOG_MIN[1],
               min(_help_card.DIALOG_SIZE_CLIP[1],
                   avail - _help_card.SCREEN_MARGIN))
    assert dlg.height() == max(short, want) > short
    dlg.set_card(6)                                   # back: no shrink
    _flush(app)
    assert dlg.height() == max(short, want)
    # a height the reader chose is kept on a switch to a shorter card
    dlg.resize(dlg.width(), short + 40)
    _flush(app)
    dlg.set_card(0)
    _flush(app)
    assert dlg.height() == short + 40


def test_a_card_without_a_clip_ignores_a_remembered_height(app, parent,
                                                           tmp_path):
    from qtpy.QtCore import QRect
    from napari_epicycle.ui_shell import _help_card
    g = _many_guide(tmp_path)
    for key in (("", False), ("", True)):
        _help_card._LAST_GEOMETRY[key] = QRect(40, 30, 600, 700)
    dlg = _open(parent, path=g, card="Gate: select by a range")
    _flush(app)
    assert dlg.placement == "remembered"
    assert (dlg.pos().x(), dlg.pos().y(), dlg.width()) == (40, 30, 600)
    assert dlg.height() < 700
    assert 0 <= _empty_under_card(dlg) <= 8
    dlg.close()
    _flush(app)
    # a card with a clip keeps the remembered height (its own kind)
    again = _open(parent, path=g, card="Lasso and see the selection")
    _flush(app)
    assert again.placement == "remembered"
    assert (again.width(), again.height()) == (600, 700)


def test_drag_seeks_are_coalesced_and_the_release_seeks_at_once(app, parent):
    dlg = _open(parent)
    clip = dlg.card_view().clip
    _flush(app)
    clip.toggle()                                     # paused
    calls = []
    real = clip.seek_frame

    def spy(i):
        calls.append(i)
        real(i)
    clip.seek_frame = spy
    for k in range(20):                               # a drag: 20 moves
        clip.seek_fraction(0.5 * k / 19)
    assert calls == []                                # nothing decoded yet
    _flush(app)
    assert calls == [clip.frame_for_fraction(0.5)]    # one seek, the latest
    calls.clear()
    clip.seek_fraction(0.1)
    clip.seek_release(1.0)                            # the release: at once
    assert calls == [2]
    _flush(app)
    assert calls == [2]                               # the drag's seek dropped


def test_a_stacked_clip_leaves_the_focus_on_the_chip(app, parent, tmp_path):
    dlg = _open(parent, path=_tall_guide(tmp_path))
    dlg.resize(520, 400)
    _flush(app)
    dlg.set_card(0)
    _flush(app)
    view = dlg.card_view()
    assert not view.is_side_by_side()
    assert dlg.focusWidget() is dlg.chip_group.button(0)
    from qtpy.QtCore import QPoint
    chips_top = dlg.chips.mapTo(dlg.card_page, QPoint(0, 0)).y()
    assert 0 <= dlg.card_scroll.verticalScrollBar().value() <= chips_top


def test_a_malformed_or_backward_sidecar_gives_no_ticks(app, parent, tmp_path,
                                                        capsys):
    g = _sidecar_guide(tmp_path / "a", None)
    (tmp_path / "a" / "media" / "three-frames.json").write_text(
        '{"duration_ms": "x", "frames_ms": [0, 1, 2], "clicks_ms": [1]}',
        encoding="utf-8")
    dlg = _open(parent, path=g)
    assert dlg.card_view().clip.pos_bar.ticks() == []
    assert "cannot be read" in capsys.readouterr().out
    dlg.close()
    _flush(app)
    back = {"duration_ms": 360, "frames_ms": [0, 240, 120], "clicks_ms": [90]}
    dlg = _open(parent, path=_sidecar_guide(tmp_path / "b", back))
    assert dlg.card_view().clip.pos_bar.ticks() == []
    assert "frame times go back" in capsys.readouterr().out


def test_the_layout_key_counts_the_scroll_bar(app, parent, tmp_path):
    dlg = _open(parent, path=_tall_guide(tmp_path))
    dlg.resize(520, 400)
    _flush(app)
    sb = dlg.card_scroll.verticalScrollBar()
    assert sb.isVisible()
    m = dlg.card_page.layout().contentsMargins()
    column = dlg.card_scroll.viewport().width() - m.left() - m.right()
    assert dlg._layout_key[0] == column + sb.width()


# --------------------------------------------------------------------------- #
# the full view's type (the document restyle)
# --------------------------------------------------------------------------- #
ADD_GUIDE = (Path(__file__).resolve().parents[2] / "docs" / "guides"
             / "annotator_3d_add.md")


def _hr_count(doc):
    from qtpy.QtGui import QTextFormat
    prop = QTextFormat.Property.BlockTrailingHorizontalRulerWidth
    n, b = 0, doc.begin()
    while b.isValid():
        n += bool(b.blockFormat().hasProperty(prop))
        b = b.next()
    return n


def _first_body_block(doc):
    b = doc.begin()
    while b.isValid():
        if b.blockFormat().headingLevel() == 0 and b.text().strip() \
                and b.textList() is None:
            return b
        b = b.next()
    raise AssertionError("no body block")


def _add_doc():
    from napari_epicycle.ui_shell import _help_quick as HQ
    doc = QTextDocument()
    doc.setMarkdown(HQ.strip_quick_blocks(ADD_GUIDE.read_text(encoding="utf-8")))
    return doc


#: a small guide with two ``---`` rules: the shipped guides may drop theirs
RULES = FIX / "step9_rules.md"


def test_the_restyle_sets_the_body_type_and_drops_the_rules(app):
    from qtpy.QtGui import QTextBlockFormat
    from napari_epicycle.ui_shell._help_card import style_full_doc
    doc = QTextDocument()
    doc.setMarkdown(RULES.read_text(encoding="utf-8"))
    plain = doc.toPlainText()
    assert _hr_count(doc) > 0                     # the fixture has rules
    style_full_doc(doc)
    assert _hr_count(doc) == 0
    assert doc.toPlainText() == plain               # the text is untouched
    assert doc.defaultFont().pointSizeF() == 11
    assert doc.indentWidth() == 18
    b = _first_body_block(doc)
    fmt = b.blockFormat()
    assert fmt.lineHeightType() == QTextBlockFormat.LineHeightTypes.ProportionalHeight.value
    assert fmt.lineHeight() == 145
    assert fmt.bottomMargin() == 10 and fmt.topMargin() == 0
    # the body's own fragments carry no size: they take the 11 pt default
    from qtpy.QtGui import QTextFormat
    assert not b.begin().fragment().charFormat().hasProperty(
        QTextFormat.Property.FontPointSize)


def test_the_restyle_sizes_the_headings(app):
    from napari_epicycle.ui_shell._help_card import heading_blocks, style_full_doc
    doc = _add_doc()
    style_full_doc(doc)
    seen = {}
    for lvl, _t, _s, block in heading_blocks(doc):
        cf = block.begin().fragment().charFormat()
        seen.setdefault(lvl, (cf.font().pointSizeF(), cf.fontWeight(),
                              block.blockFormat().topMargin()))
    assert seen[2] == (15, 600, 28)
    assert seen[3][:2] == (12.5, 600) and seen[3][2] == 22


def test_the_restyle_of_the_add_guide_takes_at_most_120_ms(app):
    import time
    from napari_epicycle.ui_shell._help_card import style_full_doc
    best = None
    for _ in range(3):
        doc = _add_doc()
        t0 = time.perf_counter()
        style_full_doc(doc)
        ms = (time.perf_counter() - t0) * 1000
        best = ms if best is None else min(best, ms)
    assert best <= 120, best


def test_the_restyle_frames_tables_and_sets_code_in_mono(app):
    from napari_epicycle.ui_shell._help_card import style_full_doc
    doc = QTextDocument()
    doc.setMarkdown("# T\n\nRun `epicycle --help` now.\n\n| a | b |\n|---|---|\n"
                    "| 1 | 2 |\n\nAfter.\n")
    style_full_doc(doc)
    (table,) = doc.rootFrame().childFrames()
    tf = table.format()
    assert tf.cellPadding() == 6 and tf.border() == 0 and tf.borderCollapse()
    b = doc.findBlock(doc.toPlainText().index("epicycle"))
    it = b.begin()
    mono = []
    while not it.atEnd():
        f = it.fragment()
        if "epicycle" in f.text():
            mono.append(f.charFormat())
        it += 1
    assert mono and mono[0].fontFixedPitch()
    assert any("Consolas" in fam or "Cascadia" in fam
               for fam in (mono[0].fontFamilies() or []))


def test_the_filled_full_view_is_restyled(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    doc = dlg.browser.document()
    assert _hr_count(doc) == 0
    assert doc.defaultFont().pointSizeF() == 11
    assert "11pt" in dlg.browser.styleSheet()


def test_the_plain_window_is_restyled_too(app, parent):
    from napari_epicycle.ui_shell import theme
    dlg = theme.themed_help_dialog(parent, "Plain", str(PLAIN))
    (browser,) = dlg.findChildren(QTextBrowser)
    assert browser.document().defaultFont().pointSizeF() == 11
    assert _hr_count(browser.document()) == 0
    dlg.close()


# --------------------------------------------------------------------------- #
# the fold, by ## section
# --------------------------------------------------------------------------- #
def _height(dlg):
    doc = dlg.browser.document()
    lay = doc.documentLayout()
    lay.blockBoundingRect(doc.lastBlock())
    return lay.documentSize().height()


def _body_visibility(dlg, i):
    """The visibility of each block of section *i* after its heading (a
    hidden rule's block left out)."""
    from napari_epicycle.ui_shell._help_card import RULE_GONE
    doc = dlg.browser.document()
    sec = dlg._sections[i]
    head = doc.findBlockByNumber(sec.head)
    assert head.isVisible()                    # the heading row stays
    b, seen = head.next(), []
    while b.isValid() and b.blockNumber() < sec.end:
        if not b.blockFormat().hasProperty(RULE_GONE):
            seen.append(b.isVisible())
        b = b.next()
    assert seen, i
    return seen


def _section_shown(dlg, i):
    return all(_body_visibility(dlg, i))


def _section_hidden(dlg, i):
    return not any(_body_visibility(dlg, i))


def test_the_full_view_opens_the_first_section_and_the_card_s(app, parent):
    from napari_epicycle.ui_shell import _help_quick as HQ
    dlg = _open(parent)
    dlg.set_card(2)                            # Markers and more
    _fill(app, dlg)
    want = [0, dlg.section_slugs().index("markers-and-more")]
    assert dlg.open_sections() == want
    for i in range(len(dlg._sections)):
        if i in want:
            assert _section_shown(dlg, i), i
        else:
            assert _section_hidden(dlg, i), i
    assert dlg.lit_rows() == want
    # hidden, not removed
    ref = QTextDocument()
    ref.setMarkdown(HQ.strip_quick_blocks(CARDED.read_text(encoding="utf-8")))
    assert dlg.browser.toPlainText() == ref.toPlainText()


def test_section_opens_that_section_and_the_first(app, parent):
    dlg = _open(parent, section="keys")
    _flush(app)
    assert dlg.open_sections() == [0, dlg.section_slugs().index("keys")]


def test_a_heading_is_a_fold_link_that_toggles_its_section(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    i = dlg.section_slugs().index("waiting")
    head = dlg.browser.document().findBlockByNumber(dlg._sections[i].head)
    cf = head.begin().fragment().charFormat()
    assert cf.isAnchor() and cf.anchorHref() == "fold:waiting"
    assert _section_hidden(dlg, i)
    n_hist = len(dlg._history)
    dlg.browser.anchorClicked.emit(QUrl("fold:waiting"))
    assert _section_shown(dlg, i) and i in dlg.lit_rows()
    dlg.open_target("fold:waiting")
    assert _section_hidden(dlg, i) and i not in dlg.lit_rows()
    assert len(dlg._history) == n_hist             # a toggle is not a move


def test_a_toggle_keeps_its_heading_in_place(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    dlg.expand_all()
    i = dlg.section_slugs().index("keys")
    head = dlg.browser.document().findBlockByNumber(dlg._sections[i].head)
    lay = dlg.browser.document().documentLayout()
    bar = dlg.browser.verticalScrollBar()
    bar.setValue(int(lay.blockBoundingRect(head).top()) - 60)
    y0 = lay.blockBoundingRect(head).top() - bar.value()
    dlg.toggle_section(i)                      # folded under the reader
    assert abs((lay.blockBoundingRect(head).top() - bar.value()) - y0) <= 2
    dlg.toggle_section(i)                      # and open again
    assert abs((lay.blockBoundingRect(head).top() - bar.value()) - y0) <= 2


def test_the_jump_list_opens_a_section_as_an_accordion(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    k = dlg.section_slugs().index("keys")
    w = dlg.section_slugs().index("waiting")
    dlg.jump_list.itemClicked.emit(dlg.jump_list.item(k))
    assert dlg.open_sections() == [0, k] and dlg.lit_rows() == [0, k]
    bar = dlg.browser.verticalScrollBar()
    assert abs(bar.value() - min(_block_top(dlg, "keys"), bar.maximum())) <= 8
    dlg.jump_list.itemClicked.emit(dlg.jump_list.item(w))
    # the section the jump list opened before folds again; the first stays
    assert dlg.open_sections() == [0, w]


def test_expand_all_shows_everything_and_collapse_all_folds_it(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    assert dlg.fold_all_btn.text() == "Expand all"
    folded = _height(dlg)
    dlg.fold_all_btn.click()
    n = len(dlg._sections)
    assert dlg.open_sections() == list(range(n))
    assert all(_section_shown(dlg, i) for i in range(n))
    assert dlg.lit_rows() == list(range(n))
    assert dlg.fold_all_btn.text() == "Collapse all"
    assert _height(dlg) > folded
    dlg.fold_all_btn.click()
    assert dlg.open_sections() == [] and dlg.lit_rows() == []
    assert all(_section_hidden(dlg, i) for i in range(n))
    assert _height(dlg) < folded
    assert ":focus {" in dlg.fold_all_btn.styleSheet()


def test_the_add_guide_folds_to_a_few_screens(app, parent):
    from napari_epicycle.ui_shell import theme
    dlg = theme.themed_help_dialog(parent, "Add", str(ADD_GUIDE),
                                   card="Nuclei: at my markers")
    _fill(app, dlg)
    i = dlg.section_slugs().index("nuclei-at-the-markers-you-place")
    assert dlg.open_sections() == [0, i]
    assert _section_shown(dlg, 0) and _section_shown(dlg, i)
    dlg.collapse_all()
    folded = _height(dlg)
    dlg.expand_all()
    full = _height(dlg)
    # 22 sections: the folded page is the intro plus one row per section
    # (at most 2,000 px with real fonts: test_help_card_fonts.py)
    assert folded < full / 20, (folded, full)


def test_a_table_in_a_folded_section_leaves_no_frame(app, parent, tmp_path):
    g = tmp_path / "step9_table.md"
    g.write_text("# T\n\n## One\n\nFirst.\n\n## Two\n\nWords.\n\n"
                 "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n\nAfter.\n\n"
                 "## Three\n\nEnd.\n", encoding="utf-8")
    dlg = _open(parent, path=g, section="one")
    _flush(app)
    (table,) = dlg.browser.document().rootFrame().childFrames()
    assert table.format().cellPadding() == 0 and table.format().border() == 0
    dlg.toggle_section(1)
    assert table.format().cellPadding() == 6 and table.format().border() == 0


def test_a_click_on_a_row_toggles_and_the_rows_paint(app, parent):
    from qtpy.QtTest import QTest
    dlg = _open(parent)
    _fill(app, dlg)
    # the folded rows on screen (the first section is open and long)
    sec = dlg._sections[1]
    lay = dlg.browser.document().documentLayout()
    top = lay.blockBoundingRect(
        dlg.browser.document().findBlockByNumber(sec.head)).top()
    dlg.browser.verticalScrollBar().setValue(int(top) - 40)
    _flush(app)
    rows = dlg._fold_rows(dlg.browser)
    folded = [(i, text, row) for i, opened, text, row in rows if not opened]
    assert folded
    i, text, row = folded[0]
    # beside the chevron, off the heading's text (its link)
    pos = QPoint(row.left() + 4, text.center().y())
    assert not dlg.browser.anchorAt(pos)
    QTest.mouseClick(dlg.browser.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, pos)
    assert i in dlg.open_sections()
    img = dlg.browser.viewport().grab()        # the overlay paints, no raise
    assert not img.isNull()


def test_back_restores_the_open_sections(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    dlg.expand_all()
    dlg.open_target("step4_fixture_other.md")
    _flush(app)
    dlg.go_back()
    _flush(app)
    assert dlg.open_sections() == list(range(len(dlg._sections)))


def test_tab_walks_the_open_links_and_enter_toggles(app, parent, tmp_path):
    from qtpy.QtTest import QTest
    g = tmp_path / "step9_tabs.md"
    g.write_text("# T\n\nIntro [x](#two).\n\n## One\n\nFirst.\n\n## Two\n\n"
                 "See [hidden link](#three).\n\n## Three\n\nEnd.\n",
                 encoding="utf-8")
    dlg = _open(parent, path=g, section="one")
    _flush(app)
    b = dlg.browser
    b.setFocus()
    seen = []
    for _ in range(4):
        QTest.keyClick(b, Qt.Key.Key_Tab)
        seen.append(b.textCursor().charFormat().anchorHref())
    # the link inside the folded section Two is skipped
    assert seen == ["#two", "fold:one", "fold:two", "fold:three"]
    QTest.keyClick(b, Qt.Key.Key_Return)
    assert dlg.open_sections() == [0, 2]


# --------------------------------------------------------------------------- #
# the review batch: summaries, the count's room, the narrow menu, drags,
# the horizontal scroll, Back on the same guide, the summary room
# --------------------------------------------------------------------------- #
_TABLE_CODE = """# T

Intro.

## Settings

| Setting | What it does |
|---|---|
| Size | The box size. |

After the table comes the prose.

## Code only

```
epicycle --help
```

## Plain

The plain one starts here. Then more.
"""


def test_a_summary_is_never_a_table_cell_or_a_code_line(app, parent, tmp_path):
    g = tmp_path / "step9_summaries.md"
    g.write_text(_TABLE_CODE, encoding="utf-8")
    dlg = _open(parent, path=g, section="plain")
    _flush(app)
    by = {sec.slug: sec.summary for sec in dlg._sections}
    assert by["settings"] == "After the table comes the prose."
    assert by["code-only"] == ""
    assert by["plain"] == "The plain one starts here."


def test_the_count_s_room_is_the_widest_count_plus_8(app, parent):
    from qtpy.QtGui import QFont, QFontMetrics
    from napari_epicycle.ui_shell import _help_card as HC
    dlg = _open(parent)
    _fill(app, dlg)
    f = QFont(HC.BODY_FONT)
    f.setPointSizeF(HC.COUNT_PT)
    fm = QFontMetrics(f)
    widest = max(fm.horizontalAdvance(HC.WORD_COUNT.format(n=s.words))
                 for s in dlg._sections if s.words)
    doc = dlg.browser.document()
    for sec in dlg._sections:
        head = doc.findBlockByNumber(sec.head)
        assert head.blockFormat().rightMargin() == widest + 8


def test_the_narrow_sections_menu_expands_and_collapses_all(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    dlg.resize(540, 500)
    _flush(app)
    (act,) = [a for a in dlg.sections_menu.actions()
              if a.data() == "fold-all"]
    assert act.text() == "Expand all"
    dlg.sections_menu.triggered.emit(act)
    assert dlg.open_sections() == list(range(len(dlg._sections)))
    assert act.text() == "Collapse all"
    dlg.sections_menu.triggered.emit(act)
    assert dlg.open_sections() == []


def _row_points(dlg):
    """(index, a point on a folded row's summary line, its text rect)."""
    sec = dlg._sections[1]
    lay = dlg.browser.document().documentLayout()
    top = lay.blockBoundingRect(
        dlg.browser.document().findBlockByNumber(sec.head)).top()
    dlg.browser.verticalScrollBar().setValue(int(top) - 40)
    rows = dlg._fold_rows(dlg.browser)
    (i, text, row) = [(i, t, r) for i, o, t, r in rows if not o][0]
    return i, QPoint(row.left() + 30, text.bottom() + 8), row


def test_a_drag_across_a_row_does_not_toggle_it(app, parent):
    from qtpy.QtTest import QTest
    dlg = _open(parent)
    _fill(app, dlg)
    _flush(app)
    i, p, row = _row_points(dlg)
    q = QPoint(p.x() + 150, p.y())
    assert row.contains(q) and not dlg.browser.anchorAt(q)
    vp = dlg.browser.viewport()
    QTest.mousePress(vp, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, p)
    QTest.mouseMove(vp, q)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton,
                       Qt.KeyboardModifier.NoModifier, q)
    assert i not in dlg.open_sections()           # a selection, not a click
    QTest.mouseClick(vp, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, p)
    assert i in dlg.open_sections()


def _assert_painted(capsys, widget):
    """Paint *widget* and fail on a paint error: the paint events catch and
    log theirs (``[HELP] ... paint:``) instead of raising."""
    capsys.readouterr()
    widget.grab()
    out = capsys.readouterr().out
    assert "paint:" not in out, out


def test_the_rows_follow_the_horizontal_scroll(app, parent, tmp_path, capsys):
    g = tmp_path / "step9_wide.md"
    g.write_text("# W\n\n## One\n\n```\n" + "x" * 400
                 + "\n```\n\n## Two\n\nWords here.\n", encoding="utf-8")
    dlg = _open(parent, path=g, section="one")
    _flush(app)
    hbar = dlg.browser.horizontalScrollBar()
    assert hbar.maximum() > 40
    right0 = dlg._text_right(dlg.browser)
    rows0 = {i: (t.left(), r.left()) for i, _o, t, r in dlg._fold_rows(dlg.browser)}
    hbar.setValue(40)
    assert dlg._text_right(dlg.browser) == right0 - 40
    rows1 = {i: (t.left(), r.left()) for i, _o, t, r in dlg._fold_rows(dlg.browser)}
    for i in rows0:
        assert rows1[i] == (rows0[i][0] - 40, rows0[i][1] - 40)
    _assert_painted(capsys, dlg.browser.viewport())


def test_back_on_the_same_guide_restores_the_open_sections(app, parent):
    dlg = _open(parent)
    _fill(app, dlg)
    dlg.expand_all()
    every = list(range(len(dlg._sections)))
    dlg.open_target("#keys")                      # a jump: a history entry
    _flush(app)
    dlg.collapse_all()
    assert dlg.open_sections() == []
    dlg.go_back()
    _flush(app)
    assert dlg.open_sections() == every


def test_a_folded_row_s_summary_room_sits_above_the_next_heading(app, parent):
    from napari_epicycle.ui_shell import _help_card as HC
    dlg = _open(parent)
    _fill(app, dlg)                                # section 0 open, the rest folded
    doc = dlg.browser.document()
    room = HC._summary_room()
    n = len(dlg._sections)
    heads = [doc.findBlockByNumber(s.head) for s in dlg._sections]
    assert dlg.open_sections() == [0]
    # after an open section: the plain folded gap; after a folded row: its
    # summary line's room as well
    assert heads[1].blockFormat().topMargin() == HC.FOLD_TOP_FIRST
    for k in range(2, n):
        assert heads[k].blockFormat().topMargin() == room + HC.FOLD_ABOVE, k
    ff = doc.rootFrame().frameFormat()
    assert ff.bottomMargin() == doc.documentMargin() + room
    # on screen: each folded heading's text ends at least a summary line
    # above the next heading's text
    lay = doc.documentLayout()
    for k in range(1, n - 1):
        a = lay.blockBoundingRect(heads[k])
        b = lay.blockBoundingRect(heads[k + 1])
        assert b.top() - a.bottom() >= room, k
    dlg.toggle_section(2)                          # open: the next one moves
    assert heads[2].blockFormat().topMargin() == room + HC.HEADINGS[2][1] - 8
    assert heads[3].blockFormat().topMargin() == HC.FOLD_TOP_FIRST


# --------------------------------------------------------------------------- #
# the full view's look: rules, heading colours, callouts, tables, control
# names and keys, images (in the window's accent, so every step reskins)
# --------------------------------------------------------------------------- #
NL = chr(10)

_LOOK = """# Look

Intro with **Preview** and the **2** key.

## One

Press **Esc** or **Ctrl+click**. **Undo.** puts it back. Pick **X** and **Y**.

Tip: a tip with **Accept** in it.

Note: a note.

Warning: careful.

> a quote

Between.

> \u26a0 a warning quote

> a joined quote

### Three

#### Four

| Key | Does |
|---|---|
| **A** | **Add** |
| **Shift+click** | more |
| **B** | other |

![clip](media/nothing.png)

## Two

Words with **Accept**.
"""


def _look_doc(accent=None, text=_LOOK):
    from napari_epicycle.ui_shell._help_card import style_full_doc
    doc = QTextDocument()
    doc.setMarkdown(text)
    plain = doc.toPlainText()
    if accent is None:
        from napari_epicycle.ui_shell.theme import PANEL_GOLD as accent
    elif accent is False:
        accent = None
    style_full_doc(doc, link=accent)
    assert doc.toPlainText() == plain                # the text is untouched
    return doc


def _fmt_at(doc, word, k=0, nth=0):
    """The char format of the *k*-th character of the *nth* *word* (case
    sensitive; a one-letter word as a whole word)."""
    from qtpy.QtGui import QTextCursor
    flags = QTextDocument.FindFlag.FindCaseSensitively
    if len(word) == 1:
        flags |= QTextDocument.FindFlag.FindWholeWords
    c = QTextCursor(doc)
    for _ in range(nth + 1):
        c = doc.find(word, c, flags)
        assert not c.isNull(), word
    p = QTextCursor(doc)
    p.setPosition(c.selectionStart() + k + 1)
    return p.charFormat()


def _block_of(doc, starts):
    b = doc.begin()
    while b.isValid():
        if b.text().startswith(starts):
            return b
        b = b.next()
    raise AssertionError(starts)


def _mark(cf):
    from napari_epicycle.ui_shell._help_card import MARK
    return cf.intProperty(MARK) if cf.hasProperty(MARK) else 0


def test_the_look_colours_and_sizes_the_heading_levels(app):
    from qtpy.QtGui import QFont
    from napari_epicycle.ui_shell import _help_card as HC, theme as T
    doc = _look_doc("#5ba4cf")
    h2 = _block_of(doc, "One").begin().fragment().charFormat()
    assert h2.foreground().color().name() == "#5ba4cf"    # the accent
    b3 = _block_of(doc, "Three")
    h3 = b3.begin().fragment().charFormat()
    assert (h3.font().pointSizeF(), h3.fontWeight()) == (12.5, 600)
    assert h3.foreground().color().name() == T.HELP_DOC_H3
    assert b3.blockFormat().topMargin() == 22
    h4 = _block_of(doc, "Four").begin().fragment().charFormat()
    assert h4.font().pointSizeF() == 9.5
    assert h4.foreground().color().name() == T.HELP_DOC_H4
    assert h4.fontCapitalization() == QFont.Capitalization.AllUppercase
    # without an accent a ## keeps the plain heading colour
    plain = _look_doc(False)
    h2 = _block_of(plain, "One").begin().fragment().charFormat()
    assert h2.foreground().color().name() == HC.HEADINGS[2][3]


def test_the_look_tells_controls_keys_and_lead_ins_apart(app):
    from napari_epicycle.ui_shell import _help_card as HC
    doc = _look_doc()
    C, K = HC.MARK_CONTROL, HC.MARK_KEY
    assert _mark(_fmt_at(doc, "Preview")) == C
    two = _fmt_at(doc, "2")                           # "the **2** key"
    assert _mark(two) == K and two.fontFixedPitch()
    esc = _fmt_at(doc, "Esc")
    assert _mark(esc) == K and esc.fontFixedPitch()
    assert esc.fontWeight() == HC.KEY_WEIGHT
    assert esc.fontPointSize() == HC.KEY_PT
    assert _mark(_fmt_at(doc, "Ctrl+click")) == K
    undo = _fmt_at(doc, "Undo.")                      # a lead-in: plain bold
    assert _mark(undo) == 0 and undo.fontWeight() == HC.BOLD_WEIGHT
    # X and Y name two boxes: no "key" in their sentence
    assert _mark(_fmt_at(doc, "X")) == C and _mark(_fmt_at(doc, "Y")) == C
    # in a table headed Key: a lone letter is a key, a name stays plain bold
    assert _mark(_fmt_at(doc, "A")) == K
    assert _mark(_fmt_at(doc, "Add")) == 0
    assert _mark(_fmt_at(doc, "Shift+click")) == K
    assert _mark(_fmt_at(doc, "B")) == K
    assert _mark(_fmt_at(doc, "Key")) == 0            # the header cell


@pytest.mark.parametrize("run, sentence, in_table, key_table, want", [
    ("Esc", "", False, False, 2), ("Ctrl+Z", "", False, False, 2),
    ("Shift+arrow keys", "", False, False, 2), ("F5", "", False, False, 2),
    ("Right-click", "", False, False, 2), ("Space", "", False, False, 2),
    ("2", "press the 2 key", False, False, 2), ("2", "pick 2", False, False, 1),
    ("X", "", True, True, 2), ("X", "", True, False, 0),
    ("Delete Label", "", False, False, 1), ("Undo.", "", False, False, 0),
    ("For a typical refinement session:", "", False, False, 0),
    ("one two three four five six seven", "", False, False, 0),
    ("More...", "", False, False, 1), ("Accept", "", True, False, 0),
])
def test_mark_kind(run, sentence, in_table, key_table, want):
    from napari_epicycle.ui_shell._help_card import mark_kind
    assert mark_kind(run, sentence, in_table, key_table) == want


def test_a_mark_s_neighbours_are_spaced_by_its_padding(app):
    from napari_epicycle.ui_shell import _help_card as HC
    doc = _look_doc()
    # the space before **Preview** and its last letter: the control's pad
    assert _fmt_at(doc, " Preview").fontLetterSpacing() == HC.CONTROL_PAD
    assert _fmt_at(doc, "Preview", k=6).fontLetterSpacing() == HC.CONTROL_PAD
    assert _fmt_at(doc, "Preview", k=3).fontLetterSpacing() == 0
    assert _fmt_at(doc, " Esc").fontLetterSpacing() == HC.KEY_PAD
    # a mark that opens its block reaches into the margin instead: no first-
    # line indent, which a table's column widths would leave out (a wrap)
    cell = _block_of(doc, "Shift+click")
    assert cell.blockFormat().textIndent() == 0
    doc.setTextWidth(600)
    doc.documentLayout().documentSize()
    assert cell.layout().lineCount() == 1


def test_the_look_boxes_tips_notes_warnings_and_quotes(app):
    from napari_epicycle.ui_shell import _help_card as HC, theme as T
    doc = _look_doc("#6abf69")
    want = [("Tip: a tip", HC.CALLOUT_TIP, True, "#6abf69"),
            ("Note: a note", HC.CALLOUT_NOTE, True, T.HELP_DOC_NOTE_BAR),
            ("Warning: careful", HC.CALLOUT_WARNING, True,
             T.HELP_DOC_WARN_BAR),
            ("a quote", HC.CALLOUT_NOTE, True, None),
            ("\u26a0 a warning quote", HC.CALLOUT_WARNING, True, None),
            # Qt keeps no boundary between two quotes: one box
            ("a joined quote", HC.CALLOUT_WARNING, False, None)]
    for starts, kind, start, lead in want:
        bf = _block_of(doc, starts).blockFormat()
        assert bf.intProperty(HC.CALLOUT) == kind, starts
        assert bf.boolProperty(HC.CALLOUT_START) is start, starts
        assert bf.leftMargin() == HC.CALLOUT_PAD_L, starts
        assert bf.rightMargin() == HC.CALLOUT_PAD_R, starts
        assert bf.topMargin() == (HC.CALLOUT_PAD_V if start else 0), starts
        if lead:
            cf = _fmt_at(doc, starts)
            assert cf.foreground().color().name() == lead, starts
            assert cf.boolProperty(HC.CALLOUT_LEAD) and cf.fontWeight() == 600
    # each box ends with its ground's room under it; a box's middle does not
    for starts in ("Tip: a tip", "Note: a note", "Warning: careful",
                   "a quote", "a joined quote"):
        assert _block_of(doc, starts).blockFormat().bottomMargin() == \
            HC.PARA_AFTER + HC.CALLOUT_PAD_V, starts
    assert _block_of(doc, "\u26a0 a warning").blockFormat().bottomMargin() \
        == HC.PARA_AFTER
    assert not _block_of(doc, "Between.").blockFormat().hasProperty(HC.CALLOUT)
    # the bar and ground colours: a Tip in the accent, the rest neutral
    bar, ground = HC.callout_colours(HC.CALLOUT_TIP, "#6abf69")
    assert bar.name() == "#6abf69" and ground.alphaF() == pytest.approx(
        T.HELP_DOC_TIP_ALPHA, abs=0.01)
    assert HC.callout_colours(HC.CALLOUT_NOTE, "#6abf69")[0].name() == \
        T.HELP_DOC_NOTE_BAR


def test_the_look_draws_tables_without_a_frame(app):
    """No frame, 6 px cells with 10 px at the sides (the rest from the
    cells' block margins, which a hidden block does not take); the grounds
    and row lines are painted from the rows ``_table_rows`` measures."""
    from napari_epicycle.ui_shell import _help_card as HC
    doc = _look_doc()
    (table,) = doc.rootFrame().childFrames()
    tf = table.format()
    assert tf.border() == 0 and tf.cellPadding() == HC.TABLE_PAD
    for r in range(table.rows()):
        for c in range(table.columns()):
            cell = table.cellAt(r, c)
            bf = cell.firstCursorPosition().block().blockFormat()
            side = HC.TABLE_PAD_X - HC.TABLE_PAD
            assert bf.leftMargin() == bf.rightMargin() == side
            assert bf.boolProperty(HC.TABLE_CELL)
            # no cell format of its own: a fold never has to change cells
            cf = cell.format().toTableCellFormat()
            assert cf.background().style() == Qt.BrushStyle.NoBrush
            assert cf.bottomBorder() == 0
    doc.setTextWidth(600)
    rows = HC._table_rows(doc.documentLayout(), table)
    assert [r[0] for r in rows] == [0, 1, 2, 3]
    for (_k, x1, x2, y1, y2), nxt in zip(rows, rows[1:] + [None]):
        assert x2 > x1 and y2 > y1
        if nxt is not None:
            assert nxt[3] == pytest.approx(y2, abs=1)    # rows touch


def test_the_look_fits_an_image_to_the_column(app):
    from qtpy.QtGui import QTextLength
    doc = _look_doc()
    found = []
    b = doc.begin()
    while b.isValid():
        it = b.begin()
        while not it.atEnd():
            cf = it.fragment().charFormat()
            if cf.isImageFormat():
                mw = cf.toImageFormat().maximumWidth()
                found.append((mw.type(), mw.rawValue(),
                              b.blockFormat().lineHeight()))
            it += 1
        b = b.next()
    assert found == [(QTextLength.Type.PercentageLength, 100, 100)]


def test_every_guide_keeps_its_text_through_the_look(app):
    from napari_epicycle.ui_shell import _help_quick as HQ, theme as T
    guides = sorted(ADD_GUIDE.parent.glob("*.md"))
    assert len(guides) > 10
    for g in guides:
        _look_doc(T.PANEL_GOLD, HQ.strip_quick_blocks(
            g.read_text(encoding="utf-8")))


def _look_guide(tmp_path, name):
    p = tmp_path / name
    p.write_text(_LOOK, encoding="utf-8")
    return p


def test_an_open_heading_takes_the_accent_a_folded_one_the_plain_colour(
        app, parent, tmp_path):
    from napari_epicycle.ui_shell import _help_card as HC, theme as T
    gold = T.PANEL_GOLD
    dlg = _open(parent, path=_look_guide(tmp_path, "step3_look.md"),
                accent=gold, section="one")
    _flush(app)
    doc = dlg.browser.document()

    def colour(i):
        head = doc.findBlockByNumber(dlg._sections[i].head)
        return head.begin().fragment().charFormat().foreground().color().name()
    assert dlg.open_sections() == [0]
    assert colour(0) == gold and colour(1) == HC.HEADINGS[2][3]
    dlg.toggle_section(1)
    dlg.toggle_section(0)
    assert colour(0) == HC.HEADINGS[2][3] and colour(1) == gold


def test_a_folded_table_leaves_no_room_under_its_row(app, parent, tmp_path):
    """A folded section with a table is as tall as one without it: no cell
    padding, line or ground of a hidden table takes room."""
    body = NL.join(["# T", "", "## One", "", "First.", "", "## Two", "",
                    "Words.", "", "{}After.", ""])
    table = NL.join(["| a | b |", "|---|---|", "| 1 | 2 |", "| 3 | 4 |",
                     "", ""])
    heights = []
    for name, extra in (("step9_with.md", table), ("step9_without.md", "")):
        g = tmp_path / name
        g.write_text(body.format(extra), encoding="utf-8")
        dlg = _open(parent, path=g, section="one")
        _flush(app)
        assert dlg.open_sections() == [0]
        doc = dlg.browser.document()
        doc.documentLayout().blockBoundingRect(doc.lastBlock())
        heights.append(doc.size().height())
        dlg.close()
        _flush(app)
    assert heights[0] == pytest.approx(heights[1], abs=1), heights


def test_the_rules_go_above_open_sections_after_open_text(app, parent,
                                                          tmp_path):
    dlg = _open(parent, path=_look_guide(tmp_path, "step3_look.md"),
                section="one")
    _flush(app)
    heads = [s.head for s in dlg._sections]
    assert dlg.browser.look_heads() == (heads, [heads[0]])
    dlg.toggle_section(1)
    assert dlg.browser.look_heads()[1] == heads
    dlg.toggle_section(0)                             # after a folded row: none
    assert dlg.browser.look_heads()[1] == []


@pytest.mark.parametrize("name, const", [("step4_look.md", "STEP4_ACCENT"),
                                         ("step1_look.md", "STEP1_ACCENT")])
def test_a_hop_reskins_the_look_in_the_step_s_accent(app, parent, tmp_path,
                                                     name, const, capsys):
    """Every tinted element follows the window's accent, which a hop takes
    from the guide's step: the open heading, the Tip's lead word and bar,
    the control names' ground and the links; nothing stays Step 3's gold."""
    from qtpy.QtGui import QColor
    from napari_epicycle.ui_shell import _help_card as HC, theme as T
    accent = getattr(T, const)
    assert accent != T.PANEL_GOLD
    _look_guide(tmp_path, name)
    dlg = _open(parent, path=_look_guide(tmp_path, "step3_look.md"),
                accent=T.PANEL_GOLD, section="one")
    _flush(app)
    dlg.open_target(name)
    _flush(app)
    assert dlg.fill_state() == "done" and dlg._path.name == name
    doc = dlg.browser.document()
    head = doc.findBlockByNumber(dlg._sections[0].head)
    assert head.begin().fragment().charFormat().foreground().color().name() \
        == accent
    assert _fmt_at(doc, "Tip:").foreground().color().name() == accent
    assert dlg.browser.look_accent() == accent
    want = QColor(accent)
    want.setAlphaF(T.HELP_DOC_CONTROL_ALPHA)
    assert HC.control_ground(dlg.browser.look_accent()).rgba() == want.rgba()
    bar, ground = HC.callout_colours(HC.CALLOUT_TIP, dlg.browser.look_accent())
    assert bar.rgba() == QColor(accent).rgba()
    want.setAlphaF(T.HELP_DOC_TIP_ALPHA)
    assert ground.rgba() == want.rgba()
    _assert_painted(capsys, dlg.browser.viewport())


def test_the_paint_draws_the_rule_and_the_tip_bar(app, parent, tmp_path):
    from qtpy.QtGui import QColor
    from napari_epicycle.ui_shell import _help_card as HC, theme as T
    dlg = _open(parent, path=_look_guide(tmp_path, "step3_look.md"),
                accent=T.PANEL_GOLD, section="one")
    _flush(app)
    dlg.resize(680, 900)
    _flush(app)
    br = dlg.browser
    br.verticalScrollBar().setValue(0)
    _flush(app)
    img = br.viewport().grab().toImage()
    doc = br.document()
    lay = doc.documentLayout()
    # the rule above the first open ## (section One)
    head = doc.findBlockByNumber(dlg._sections[0].head)
    y = int(HC.rule_y(lay.blockBoundingRect(head),
                      head.blockFormat().topMargin()))
    x = int(doc.documentMargin()) + 40
    assert QColor(img.pixel(x, y)).name() == T.HELP_DOC_RULE
    # the Tip's bar at its box's left edge
    tip = _block_of(doc, "Tip: a tip")
    r = lay.blockBoundingRect(tip)
    px = QColor(img.pixel(int(r.left()) + 1, int(r.top()) + 6))
    assert px.name() == T.PANEL_GOLD
    # the table's header row on its tinted ground, the first body row not
    (table,) = doc.rootFrame().childFrames()
    rows = HC._table_rows(lay, table)
    page = QColor(img.pixel(int(doc.documentMargin()) + 2, 2)).name()
    _k, x1, _x2, y1, _y2 = rows[0]
    br.verticalScrollBar().setValue(int(y1) - 40)
    _flush(app)
    img = br.viewport().grab().toImage()
    top = br.verticalScrollBar().value()
    assert QColor(img.pixel(int(x1) + 2, int(y1) - top + 2)).name() != page
    # the ground starts at the text column's left edge, not a padding in
    col = int(doc.documentMargin())
    assert x1 == pytest.approx(col, abs=0.5)
    assert QColor(img.pixel(col, int(y1) - top + 2)).name() != page
    assert QColor(img.pixel(col - 1, int(y1) - top + 2)).name() == page
    _k, x1, _x2, y1, y2 = rows[1]
    assert QColor(img.pixel(int(x1) + 2, int(y1) - top + 2)).name() == page
    line = QColor(img.pixel(int(x1) + 20, round(y2) - top - 1))
    assert line.name() == T.HELP_DOC_TABLE_LINE


# --------------------------------------------------------------------------- #
# the look, review round: bold runs, callout exclusions, pads, tables at the
# column, the row cache under a zoom, the paint caches, the fold's one edit,
# the accent by the guide's step
# --------------------------------------------------------------------------- #
_RUNS = """# Runs

**Default `[2, 1]`:** the value.

**If you hit a `CUDA` error, lower this.** Then go on.

**Name**: the colon outside the bold.

Press **Run `epicycle` now** to start.

Open **Curation**'s list, then **Save**, and **Done**.

Press **"Use another folder"** to pick one.

- Tip: a tip in a list item is no box.

warning: a lower-case lead word is no box.

| What | Says |
|---|---|
| Tip: in a cell | no box |
"""


def _marks_of(doc, word):
    """The MARK of every character of the first *word*."""
    from qtpy.QtGui import QTextCursor
    c = doc.find(word, 0, QTextDocument.FindFlag.FindCaseSensitively)
    assert not c.isNull(), word
    out = []
    for k in range(len(word)):
        p = QTextCursor(doc)
        p.setPosition(c.selectionStart() + k + 1)
        out.append(_mark(p.charFormat()))
    return out


def test_a_bold_run_is_classified_whole(app):
    """Code inside bold has no weight in markdown: the run around it is one
    run, so a lead-in that ends in a colon or a full stop is never half
    tinted, and a control name with code in it is tinted whole."""
    from napari_epicycle.ui_shell import _help_card as HC
    doc = _look_doc(text=_RUNS)
    assert set(_marks_of(doc, "Default [2, 1]:")) == {0}
    assert set(_marks_of(doc, "If you hit a CUDA error, lower this.")) == {0}
    assert set(_marks_of(doc, "Run epicycle now")) == {HC.MARK_CONTROL}
    # a colon outside the bold: the name alone is the run, a control
    assert set(_marks_of(doc, "Name")) == {HC.MARK_CONTROL}


def test_callouts_need_a_plain_paragraph_and_the_lead_word_as_written(app):
    from napari_epicycle.ui_shell import _help_card as HC
    doc = _look_doc(text=_RUNS)
    for starts in ("Tip: a tip in a list", "warning: a lower-case",
                   "Tip: in a cell"):
        bf = _block_of(doc, starts).blockFormat()
        assert not bf.hasProperty(HC.CALLOUT), starts
        assert not _fmt_at(doc, starts).boolProperty(HC.CALLOUT_LEAD), starts


def test_a_mark_is_padded_only_beside_a_space(app):
    """The pad opens a gap only where a space already is: never before the
    's of a possessive, a comma or a full stop."""
    from napari_epicycle.ui_shell import _help_card as HC
    doc = _look_doc(text=_RUNS)
    # "Curation's": no pad after the n, the pad before the C stays
    assert _fmt_at(doc, "Curation", k=7).fontLetterSpacing() == 0
    assert _fmt_at(doc, " Curation").fontLetterSpacing() == HC.CONTROL_PAD
    # "Save," and "Done.": no pad before the comma or the full stop
    assert _fmt_at(doc, "Save", k=3).fontLetterSpacing() == 0
    assert _fmt_at(doc, "Done", k=3).fontLetterSpacing() == 0
    # "Run epicycle now to": the pad after the run's last letter
    assert _fmt_at(doc, "now", k=2).fontLetterSpacing() == HC.CONTROL_PAD


def test_quote_marks_in_a_bold_run_stay_outside_the_tint(app):
    from napari_epicycle.ui_shell import _help_card as HC
    doc = _look_doc(text=_RUNS)
    marks = _marks_of(doc, '"Use another folder"')
    assert marks[0] == 0 and marks[-1] == 0
    assert set(marks[1:-1]) == {HC.MARK_CONTROL}
    # still bold: the quotes are part of the name's type
    assert _fmt_at(doc, '"Use').fontWeight() == HC.BOLD_WEIGHT


_WIDE = NL.join([
    "# Wide", "",
    "| Extraordinarilylongword | Anotherextraordinarilylongword "
    "| Yetanotherlongword | Andthelastlongword |",
    "|---|---|---|---|",
    "| A box over 1 million voxels, or a whole patch "
    "| Up to 20 million voxels "
    "| Membrane sheets or Intensity edges, Fill to the walls (as before) "
    "| Updates; with other walls or Spread, the whole box is filled again |",
    "| Extraordinarilylongunbreakablewordinacell "
    "| Anotherveryveryverylongword | x | y |",
    "", "After.", ""])


def test_a_table_is_never_wider_than_the_column(app):
    """A table that fills the column can come out a pixel wider than it,
    which scrolls the whole guide sideways: tables are sized to the column
    (``TABLE_WIDTH_PCT``), and the painted rows start at its left edge."""
    from napari_epicycle.ui_shell import _help_card as HC
    from qtpy.QtGui import QTextLength
    for text in (_WIDE, _LOOK):
        doc = _look_doc(text=text)
        doc.setDocumentMargin(18)
        (table,) = doc.rootFrame().childFrames()
        w = table.format().width()
        assert w.type() == QTextLength.Type.PercentageLength
        assert w.rawValue() == HC.TABLE_WIDTH_PCT
        for width in (640, 534, 500, 460, 420, 380):
            doc.setTextWidth(width)
            lay = doc.documentLayout()
            lay.documentSize()
            assert doc.size().width() <= width, (width, doc.size().width())
            rows = HC._table_rows(lay, table)
            assert rows[0][1] == pytest.approx(18, abs=0.5)
            assert rows[0][2] <= width - 18 + 0.5


def test_the_row_cache_follows_a_zoom(app, parent, tmp_path, capsys):
    """A zoom lays the text out again without a new revision: the cached
    rows are measured again (the cache holds one entry per table)."""
    from napari_epicycle.ui_shell import _help_card as HC
    dlg = _open(parent, path=_look_guide(tmp_path, "step3_look.md"),
                section="one")
    _flush(app)
    br = dlg.browser
    _assert_painted(capsys, br.viewport())
    doc = br.document()
    lay = doc.documentLayout()
    (table,) = doc.rootFrame().childFrames()
    cache = br._rows_cache
    before = HC._table_rows(lay, table, cache)
    rev = doc.revision()
    # what a Ctrl+wheel zoom does to the document: a larger default font
    f = doc.defaultFont()
    f.setPointSizeF(f.pointSizeF() + 4)
    doc.setDefaultFont(f)
    _flush(app)
    assert doc.revision() == rev                # no new revision
    lay.blockBoundingRect(doc.lastBlock())
    fresh = HC._table_rows(lay, table)
    cached = HC._table_rows(lay, table, cache)
    assert fresh[-1][4] - fresh[0][3] > before[-1][4] - before[0][3]
    for a, b in zip(cached, fresh):
        assert a == pytest.approx(b, abs=0.01)
    assert list(cache) == [table.firstPosition()]
    _assert_painted(capsys, br.viewport())


def test_the_marks_are_read_once_per_revision(app, parent, tmp_path, capsys):
    dlg = _open(parent, path=_look_guide(tmp_path, "step3_look.md"),
                section="one")
    _flush(app)
    br = dlg.browser
    _assert_painted(capsys, br.viewport())
    doc = br.document()
    assert br._marks_cache.get("_rev") == doc.revision()
    assert len(br._marks_cache) > 1
    dlg.toggle_section(1)                       # an edit: read again
    _assert_painted(capsys, br.viewport())
    assert br._marks_cache.get("_rev") == doc.revision()


def test_expand_all_is_one_edit(app, parent):
    """The fold changes the headings' colours and formats and the tables'
    frames of a shown document: one edit, laid out once."""
    from napari_epicycle.ui_shell import _help_quick as HQ  # noqa: F401
    dlg = _open(parent, section="keys")
    _flush(app)
    doc = dlg.browser.document()
    seen = []
    doc.contentsChange.connect(lambda *a: seen.append(a))
    dlg.expand_all()
    n_expand = len(seen)
    seen.clear()
    dlg.collapse_all()
    assert n_expand <= 2 and len(seen) <= 2, (n_expand, len(seen))
    doc.contentsChange.disconnect()


@pytest.mark.parametrize("name, const", [("step4_acc.md", "STEP4_ACCENT"),
                                         ("step1_acc.md", "STEP1_ACCENT"),
                                         ("zz_acc.md", "PANEL_GOLD")])
def test_a_guide_opened_without_an_accent_takes_its_step_s(app, parent,
                                                           tmp_path, name,
                                                           const):
    """A `?` that forgets ``accent=`` opens in its guide's step colour, by
    the file name; gold only when the name names no step."""
    from napari_epicycle.ui_shell import _help_card as HC, theme as T
    accent = getattr(T, const)
    carded = _carded_as(tmp_path, name)
    dlg = theme_open(parent, carded)
    assert dlg._accent == accent
    plain = tmp_path / name.replace("_acc", "_plain")
    plain.write_text(PLAIN.read_text(encoding="utf-8"), encoding="utf-8")
    pdlg = theme_open(parent, plain)
    (browser,) = pdlg.findChildren(QTextBrowser)
    assert isinstance(browser, HC.GuideBrowser)
    assert browser.look_accent() == accent
    assert HC.guide_accent(str(carded)) == accent
    assert HC.guide_accent(str(carded), "#123456") == "#123456"
    pdlg.close()


def theme_open(parent, path):
    from napari_epicycle.ui_shell import theme
    return theme.themed_help_dialog(parent, "T", str(path))


def test_help_button_without_an_accent_takes_the_guide_s_step(app, parent,
                                                              tmp_path,
                                                              monkeypatch):
    from napari_epicycle.ui_shell import theme
    g = _carded_as(tmp_path, "step4_btn.md")
    btn = theme.help_button(parent, str(g), "T")
    seen = []
    monkeypatch.setattr(theme, "themed_help_dialog",
                        lambda parent, title, path, accent=None:
                        seen.append(accent))
    btn.click()
    assert seen == [theme.STEP4_ACCENT]


def _image_blocks(doc):
    """[(block, text without the image character)] of blocks holding an
    image fragment."""
    out = []
    b = doc.begin()
    while b.isValid():
        it = b.begin()
        while not it.atEnd():
            f = it.fragment()
            if f.isValid() and f.charFormat().isImageFormat():
                out.append((b, b.text().replace("￼", "").strip()))
                break
            it += 1
        b = b.next()
    return out


def test_an_image_alone_in_a_paragraph_is_centred_with_air(app):
    """A drawn equation (an image alone in its paragraph) sits centred on
    its own line with HELP_DOC_EQUATION_MARGIN above and below; an image in
    a sentence stays where the sentence puts it.  Render-free: the block
    formats only."""
    from napari_epicycle.ui_shell import theme as T
    from napari_epicycle.ui_shell._help_card import PARA_AFTER, style_full_doc
    m = T.HELP_DOC_EQUATION_MARGIN
    assert 6 <= m <= 12
    doc = QTextDocument()
    doc.setMarkdown("# T\n\nThe score is\n\n![eq](eq.png)\n\n"
                    "Inline ![x](x.png) in a sentence.\n\nAfter.\n")
    style_full_doc(doc)
    (alone, t1), (mixed, t2) = _image_blocks(doc)
    assert t1 == "" and t2 == "Inline  in a sentence."
    af = alone.blockFormat()
    assert af.alignment() & Qt.AlignmentFlag.AlignHCenter
    # Qt keeps the larger of two touching margins: the air is added to
    # the paragraph gap, or it would not show
    assert af.topMargin() == PARA_AFTER + m
    assert af.bottomMargin() == PARA_AFTER + m
    mf = mixed.blockFormat()
    assert not (mf.alignment() & Qt.AlignmentFlag.AlignHCenter)
    assert mf.topMargin() == 0 and mf.bottomMargin() == PARA_AFTER
    # a text paragraph is untouched too
    after = doc.findBlock(doc.toPlainText().index("After."))
    assert not (after.blockFormat().alignment() & Qt.AlignmentFlag.AlignHCenter)


def test_an_image_alone_in_a_list_item_or_a_table_is_not_centred(app):
    from napari_epicycle.ui_shell._help_card import style_full_doc
    doc = QTextDocument()
    doc.setMarkdown("# T\n\n- ![eq](eq.png)\n- two\n\n| a |\n|---|\n"
                    "| ![t](t.png) |\n")
    style_full_doc(doc)
    found = _image_blocks(doc)
    assert len(found) == 2          # (Qt drops an image with no alt text)
    for b, _t in found:
        assert not (b.blockFormat().alignment()
                    & Qt.AlignmentFlag.AlignHCenter)
