"""The Workbench's Cells tab, wired to a bare controller.

The fourth tab, named by the kind word; the comparison of the selection
with the rest on its own worker (a newer selection drops an older answer;
a pick made by the tab itself is not compared again); the head line, the
few-cells line, the empty line; Typical / Similar / ◀ ▶ from the stored
PCA scores; the head line once a pick changed the selection, and Back to
all; the selection's table and its Mark column after a mark; the card's
"they stand out" line (only over this selection's own lasso line, never
under the lock); nothing outside Step 4; the worker stopped when the cells
change and at napari's close; a dock deleted by napari's X.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from napari_epicycle.segmentation import _workbench_text as T

from ._workbench_ctrl import app, pump, table, wired


def _frame(n=120, seed=3):
    df = table(n=n, seed=seed)
    feats = [c for c in df.columns if c not in ("label", "qc_tier",
                                                 "is_border_cell")]
    df.loc[:29, feats[0]] = df.loc[:29, feats[0]] + 40.0   # 30 stand out
    df["is_border_cell"] = False
    return df, feats


def _wait(cond, deadline=15.0):
    a = app()
    t0 = time.monotonic()
    while time.monotonic() - t0 < deadline:
        a.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def _landed(wb):
    return wb.cells_page._state == "result"


def _lasso(c, wb, ids):
    """A lasso as the plot makes it: the plot's own selection, then its
    signal."""
    pw = wb.qc_plot_widget
    pw.highlight_labels(list(ids))
    if not pw._selected_indices:
        pw._selected_indices = {0, 1}         # as a lasso leaves it
    c._on_lasso_selection(list(ids))


@pytest.fixture
def pair(tmp_path):
    df, feats = _frame()
    c, wb = wired(tmp_path, df)
    wb.set_kind_word("cells")             # a cell segmentation
    c._step4_active = True
    c._wb_connect_cells(wb)
    yield c, wb, feats
    c._stop_cells_ranking(wait=True)
    wb.deleteLater()
    pump()


def test_the_fourth_tab_is_named_by_the_kind_word(pair):
    c, wb, _ = pair
    idx = wb._tabs.indexOf(wb._cells_scroll)
    assert idx == 3
    assert wb._tabs.tabText(idx) == "Cells"        # "cells" given lowercase
    wb.set_kind_word("nuclei")
    assert wb._tabs.tabText(idx) == "Nuclei"
    assert wb.cells_page.head_label.text() == T.CELLS_NONE.format(
        kind="nuclei")
    # no kind word: "objects", the title capitalised by the tab itself
    wb.set_kind_word("")
    assert wb._tabs.tabText(idx) == "Objects"
    assert wb.cells_page.head_label.text() == T.CELLS_NONE.format(
        kind="objects")


def test_empty_selection_shows_one_sentence(pair):
    _c, wb, _ = pair
    page = wb.cells_page
    assert page.head_label.text() == T.CELLS_NONE.format(kind="cells")
    assert page.diff_table.isHidden() and page.selection_table.isHidden()


def test_a_lasso_is_compared_on_the_worker(pair):
    c, wb, feats = pair
    _lasso(c, wb, range(1, 31))
    assert wb.cells_page.head_label.text() == T.CELLS_RANKING.format(
        count="30 cells")
    assert _wait(lambda: _landed(wb))
    page = wb.cells_page
    assert page.head_label.text() == T.CELLS_HEAD.format(
        count="30 cells", others="90 others")
    assert page.diff_table.item(0, 0).text() == feats[0]
    assert page.diff_table.item(0, 1).text().startswith("+")
    assert page.diff_table.rowCount() <= 12
    assert not page.diff_table.isHidden()
    # the selection's own table: label, mark, group, the ticked features
    from qtpy.QtCore import Qt

    model = page.selection_model
    assert model.rowCount() == 30
    cols = [model.headerData(i, Qt.Horizontal)
            for i in range(model.columnCount())]
    assert cols[:3] == list(T.CELLS_TABLE_COLS)
    assert cols[3:] == wb.get_selected_features()


def test_border_cells_are_said_as_not_compared(tmp_path):
    df, _ = _frame()
    df.loc[:4, "is_border_cell"] = True
    c, wb = wired(tmp_path, df)
    wb.set_kind_word("cells")             # a cell segmentation
    c._step4_active = True
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    assert wb.cells_page.head_label.text() == T.CELLS_HEAD_COMPARED.format(
        count="30 cells", k="25", others="90 others")
    c._stop_cells_ranking(wait=True)


def test_a_border_only_selection_says_why_none_is_compared(tmp_path):
    df, _ = _frame()
    df.loc[:29, "is_border_cell"] = True
    c, wb = wired(tmp_path, df)
    wb.set_kind_word("cells")             # a cell segmentation
    c._step4_active = True
    wb.set_kind_word("nuclei")
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    page = wb.cells_page
    assert page.head_label.text() == T.CELLS_FEW_BORDER_NONE.format(
        count="30 nuclei", kind="nuclei")
    assert page.diff_table.isHidden()
    assert page.selection_model.rowCount() == 30     # still listed
    # a few off the border: their number, "one" for one
    c._stop_cells_ranking(wait=True)
    df.loc[:29, "is_border_cell"] = [False] * 3 + [True] * 27
    _lasso(c, wb, range(1, 30))
    assert _wait(lambda: _landed(wb))
    assert page.head_label.text() == T.CELLS_FEW_BORDER.format(
        count="29 nuclei", k="3", kind="nuclei")
    c._stop_cells_ranking(wait=True)
    df.loc[1:2, "is_border_cell"] = True
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    assert page.head_label.text() == T.CELLS_FEW_BORDER_ONE.format(
        count="30 nuclei", kind="nuclei")
    c._stop_cells_ranking(wait=True)


def test_one_selected_cell_reads_in_the_singular(pair):
    c, wb, _ = pair
    wb.show_cells_tab()
    c._wb_set_selection([1], "plot")
    assert wb.cells_page.head_label.text() == T.CELLS_RANKING.format(
        count="1 cell")
    assert _wait(lambda: _landed(wb))
    assert wb.cells_page.head_label.text() == T.CELLS_FEW.format(
        count="1 cell")
    wb.set_kind_word("nuclei")
    assert wb.cells_page.head_label.text() == T.CELLS_FEW.format(
        count="1 nucleus")


def test_a_few_cells_are_listed_not_compared(pair):
    c, wb, _ = pair
    _lasso(c, wb, [1, 2, 3, 4, 5])
    assert _wait(lambda: _landed(wb))
    page = wb.cells_page
    assert page.head_label.text() == T.CELLS_FEW.format(count="5 cells")
    assert page.diff_table.isHidden()
    assert page.selection_model.rowCount() == 5


def test_a_newer_selection_drops_the_older_answer(pair):
    c, wb, _ = pair
    _lasso(c, wb, range(1, 31))
    old = c._rank_token
    _lasso(c, wb, range(40, 80))
    assert c._rank_token != old
    c._on_rank_finished({"token": old, "m": 99, "k": 99, "n": 1,
                         "rows": []})
    assert not _landed(wb)              # the stale answer never shows
    assert _wait(lambda: _landed(wb))
    assert wb.cells_page.selection_model.rowCount() == 40


def test_clearing_shows_the_empty_sentence(pair):
    c, wb, _ = pair
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    c._on_lasso_selection([])
    assert wb.cells_page.head_label.text() == T.CELLS_NONE.format(
        kind="cells")


def test_the_card_names_what_stands_out(pair):
    c, wb, feats = pair
    # a card wide enough for the whole name (the line is fitted to its
    # width: see test_the_card_keeps_what_the_lasso_added)
    wb.resize(1600, 900)
    wb.show()
    pump()
    _lasso(c, wb, range(1, 31))
    assert wb.sel_msg_label.text() == T.LASSO_DONE.format(count="30 cells")
    assert _wait(lambda: _landed(wb))
    text = wb.sel_msg_label.text()
    assert "They stand out by a higher" in text and feats[0] in text
    assert not wb.sel_msg_label.wordWrap()
    # a narrower card fits the line again, to its new width
    wb.resize(700, 900)
    pump(6)
    narrow = wb.sel_msg_label.text()
    assert 'href="cells://more"' in narrow
    import html as _html
    import re as _re
    plain = _html.unescape(_re.sub(r"<[^>]+>", "", narrow))
    assert wb.stands_out_fits(plain)
    wb.hide()
    assert 'href="cells://more"' in text
    assert "text-decoration:underline" in text       # reads as a link
    # More… brings the Cells tab to the front, by its own index
    wb._tabs.setCurrentIndex(1)
    wb.sel_msg_label.linkActivated.emit("cells://more")
    assert wb._tabs.currentWidget() is wb._cells_scroll


def test_the_card_keeps_a_line_written_since(pair):
    c, wb, _ = pair
    _lasso(c, wb, range(1, 31))
    c._card_message(T.MARKED.format(m="30", tier="good"), "ok")
    assert _wait(lambda: _landed(wb))
    assert wb.sel_msg_label.text() == T.MARKED.format(m="30", tier="good")


def test_the_card_is_not_rewritten_under_the_lock(pair):
    c, wb, _ = pair
    _lasso(c, wb, range(1, 31))
    wb.set_workbench_lock("Measure")
    assert _wait(lambda: _landed(wb))
    assert wb.sel_msg_label.text() == T.WB_LOCKED.format(job="Measure")


def test_a_gate_waits_for_the_tab_and_its_line_stays(pair):
    """Only a lasso's card line needs the comparison at once; any other
    selection is compared when the Cells tab comes to the front."""
    c, wb, _ = pair
    line = T.GATE_LINE.format(m="30", kind="cells", feat="x", a="1", b="2")
    c._card_message(line, "ok")
    c._on_eda_gate_selection(list(range(1, 31)))
    pump(5)
    assert getattr(c, "_rank_thread", None) is None
    assert not _landed(wb)
    wb.show_cells_tab()
    assert _wait(lambda: _landed(wb))
    assert wb.sel_msg_label.text() == line


def test_with_the_tab_in_front_a_click_is_compared_at_once(pair):
    c, wb, _ = pair
    wb.show_cells_tab()
    c._on_eda_gate_selection(list(range(1, 31)))
    assert getattr(c, "_rank_thread", None) is not None
    assert _wait(lambda: _landed(wb))


def _with_pca(c, wb, df):
    rng = np.random.RandomState(0)
    proj = rng.randn(len(df), 3)
    proj[:30] += 6.0                       # the selection sits apart
    c._last_pca_projected = proj
    wb._pca_result = {"projected": proj}
    wb._embeddings_stale = False
    return proj


def test_typical_and_similar_are_grey_without_a_pca(pair):
    c, wb, _ = pair
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    page = wb.cells_page
    assert not page.picks_available()
    assert 'href="typical://"' not in page.picks_label.text()
    assert page.picks_label.toolTip().startswith(T.CELLS_PICKS_NO_PCA)
    assert T.CELLS_PICKS_STEP_TIP.format(kind_one="cell") in \
        page.picks_label.toolTip()
    # a Typical click (a link the page never drew) changes nothing
    before = list(c._selected_label_ids)
    page.picks_label.linkActivated.emit("typical://")
    page.picks_label.linkActivated.emit("similar://")
    assert c._selected_label_ids == before


def test_a_stale_pca_greys_them_too(pair):
    c, wb, _ = pair
    _with_pca(c, wb, c._qc_features_df)
    wb._embeddings_stale = True
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    page = wb.cells_page
    assert not page.picks_available()
    assert page.picks_label.toolTip().startswith(T.CELLS_PICKS_STALE_PCA)
    before = list(c._selected_label_ids)
    page.picks_label.linkActivated.emit("typical://")
    assert c._selected_label_ids == before


def test_typical_picks_ten_selected_cells_without_comparing_again(pair):
    c, wb, _ = pair
    _with_pca(c, wb, c._qc_features_df)
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    page = wb.cells_page
    assert page.picks_available()
    token = c._rank_token
    page.picks_label.linkActivated.emit("typical://")
    picked = list(c._selected_label_ids)
    assert len(picked) == 10 and set(picked) <= set(range(1, 31))
    assert c._rank_token == token                # not compared again
    assert page._state == "result"
    assert page.selection_model.rowCount() == 30  # the compared selection
    assert wb.qc_plot_widget.selected_label_ids() == sorted(picked)
    assert wb.sel_msg_label.text() == ""         # the card is not rewritten
    # the head line says the comparison is of the lasso, not the pick
    assert page.head_label.text() == T.CELLS_BUILT_FROM.format(
        count="30 cells", p="10")
    assert not page.back_label.isHidden()
    assert T.CELLS_BACK.format(m="30") in page.back_label.text()
    assert page.picks_label.toolTip().startswith(
        T.CELLS_PICKS_TIP.format(kind="cells"))
    # Similar: ten cells outside the lasso
    page.picks_label.linkActivated.emit("similar://")
    sim = list(c._selected_label_ids)
    assert len(sim) == 10 and not set(sim) & set(range(1, 31))
    assert page.head_label.text() == T.CELLS_BUILT_FROM_NEAR.format(
        count="30 cells", p="10", kind="cells")
    # Back to all 30: the compared set again, through the normal path,
    # not compared again
    page.back_label.linkActivated.emit("back://")
    assert sorted(c._selected_label_ids) == list(range(1, 31))
    assert wb.qc_plot_widget.selected_label_ids() == list(range(1, 31))
    assert c._rank_token == token
    assert page.head_label.text() == T.CELLS_HEAD.format(
        count="30 cells", others="90 others")
    assert page.back_label.isHidden()


def test_the_arrows_step_one_cell_at_a_time(pair):
    c, wb, _ = pair
    _with_pca(c, wb, c._qc_features_df)
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    page = wb.cells_page
    page.picks_label.linkActivated.emit("typical://")
    typical = page.current_list()
    went = []
    c._go_to_selected = lambda: went.append(list(c._selected_label_ids))
    page.picks_label.linkActivated.emit("next://")
    assert c._selected_label_ids == [typical[0]]
    page.picks_label.linkActivated.emit("next://")
    assert c._selected_label_ids == [typical[1]]
    page.picks_label.linkActivated.emit("prev://")
    assert c._selected_label_ids == [typical[0]]
    assert page.focus_label.text() == T.CELLS_FOCUS.format(
        i=1, n=10, id=typical[0])
    assert went == [[typical[0]], [typical[1]], [typical[0]]]
    assert page._state == "result"
    assert page.head_label.text() == T.CELLS_BUILT_FROM_ONE.format(
        count="30 cells")


def test_the_arrows_step_through_the_table_before_a_pick(pair):
    c, wb, _ = pair
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    c._go_to_selected = lambda: None
    wb.cells_page.picks_label.linkActivated.emit("next://")
    assert c._selected_label_ids == [1]


def test_a_cells_change_stops_the_comparison(pair):
    c, wb, _ = pair
    _lasso(c, wb, range(1, 31))
    old = c._rank_token
    c._workbench_cells_changed("load")
    assert c._rank_token != old
    pump(10)
    _wait(lambda: getattr(c, "_rank_thread", None) is None, 5)
    assert not _landed(wb)
    assert wb.cells_page.head_label.text() == T.CELLS_NONE.format(
        kind="cells")


def _blocking_ranking(monkeypatch, *, honour_cancel):
    """The worker's job replaced by one that waits for ``release`` (or a
    cancel, when ``honour_cancel``); it records whether it saw a cancel."""
    import threading

    from napari_epicycle.segmentation import _workbench_cells as cells

    release = threading.Event()
    started = threading.Event()
    seen = {"cancel": False}

    def job(inputs, cancelled=None):
        started.set()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 20 and not release.is_set():
            if cancelled is not None and cancelled():
                seen["cancel"] = True
                if honour_cancel:
                    break
            time.sleep(0.01)
        return {"m": 30, "k": 30, "n": 90, "rows": [], "typical": [],
                "similar": [], "pca_state": "none", "table_columns": [],
                "table_rows": [], "table_total": 0, "selected": [],
                "cancelled": False}

    monkeypatch.setattr(cells, "run_ranking", job)
    return release, started, seen


def test_shutdown_stops_a_running_comparison(pair, monkeypatch):
    c, wb, _ = pair
    release, started, seen = _blocking_ranking(monkeypatch,
                                               honour_cancel=True)
    _lasso(c, wb, range(1, 31))
    thread = c._rank_thread
    assert thread is not None and started.wait(10)
    assert thread.isRunning()                     # still at work
    c.shutdown()
    assert seen["cancel"]                         # it was asked to stop
    assert not thread.isRunning()                 # and it stopped
    assert c._rank_thread is None and c._rank_token is None
    pump(10)
    assert not _landed(wb)
    release.set()


def test_shutdown_parks_a_comparison_that_will_not_stop(pair, monkeypatch):
    """A job that ignores the cancel: the close waits 3 s, parks it, and
    its late answer never lands (its signals are cut)."""
    c, wb, _ = pair
    release, started, _seen = _blocking_ranking(monkeypatch,
                                                honour_cancel=False)
    _lasso(c, wb, range(1, 31))
    thread = c._rank_thread
    assert started.wait(10)
    c.shutdown()
    assert c._rank_thread is None and c._rank_token is None
    assert thread.isRunning()                     # parked, not deleted
    release.set()
    assert thread.wait(10000)
    pump(10)
    assert not _landed(wb)


def test_a_result_after_the_dock_was_deleted_does_nothing(tmp_path):
    """napari's X deletes the dock: a comparison landing after it, or a
    load clearing the selection, must not reach the dead widgets."""
    from qtpy import sip

    df, _ = _frame()
    c, wb = wired(tmp_path, df)
    wb.set_kind_word("cells")             # a cell segmentation
    c._step4_active = True
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    token = c._rank_token
    sip.delete(wb)
    assert c._live_aw() is None
    c._on_rank_finished({"token": token, "m": 30, "k": 30, "n": 90,
                         "rows": [("x", 0.9, 1.0, 1.0, 30, 90)]})
    c._start_cells_ranking([1, 2, 3])      # a new selection
    c._start_cells_ranking([])             # a load clearing it
    c._on_cells_tab_shown()
    c._cells_refresh_marks()
    c._stop_cells_ranking(wait=True)


def test_a_mark_rewrites_the_mark_column_without_comparing(pair):
    c, wb, _ = pair
    wb.show_cells_tab()
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    page = wb.cells_page
    model = page.selection_model
    token, serial = c._rank_token, c._rank_serial
    assert {model.data(model.index(r, 1)) for r in range(30)} == {
        "unmarked"}
    c._mark_good()
    assert {model.data(model.index(r, 1)) for r in range(30)} == {"good"}
    c._undo_mark()
    assert {model.data(model.index(r, 1)) for r in range(30)} == {
        "unmarked"}
    # no comparison was started again
    assert c._rank_token == token and c._rank_serial == serial


def test_nothing_moves_outside_step4(pair):
    """Outside Step 4 the dock shows its inactive line: the picks, the
    arrows, the odd-value link and a double-click select nothing and move
    nothing."""
    c, wb, _ = pair
    _with_pca(c, wb, c._qc_features_df)
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    went = []
    c._go_to_selected = lambda: went.append(1)
    c._step4_active = False
    wb.set_step_inactive(True)
    before = list(c._selected_label_ids)
    page = wb.cells_page
    for href in ("typical://", "similar://", "next://", "prev://"):
        page.picks_label.linkActivated.emit(href)
    c._wb_select_label(5)
    c._on_dot_double_clicked(7)
    assert c._selected_label_ids == before
    assert went == []
    assert wb.sel_msg_label.text() == T.WB_STEP_INACTIVE


def test_one_cell_the_plot_does_not_show_clears_the_old_highlight(pair):
    c, wb, _ = pair
    _lasso(c, wb, range(1, 6))
    assert wb.qc_plot_widget.selected_label_ids()
    c._wb_set_selection([10_000], "cells_tab")
    assert wb.qc_plot_widget.selected_label_ids() == []
    assert c._selected_label_ids == [10_000]


def test_the_card_keeps_what_the_lasso_added(pair):
    """The plot's lasso line may say what it added: the card's stand-out
    line keeps it."""
    c, wb, feats = pair
    ids = list(range(1, 31))
    line = "Lasso: 30 cells (10 added)."
    wb.qc_plot_widget.highlight_labels(ids)
    c._selected_label_ids = ids
    c._card_message(line, "ok")
    c._wb_selection_changed("plot")
    assert c._rank_card_text == line
    assert _wait(lambda: _landed(wb))
    from napari_epicycle.segmentation._workbench_rank import (
        stands_out_sentence,
    )
    import html

    want = stands_out_sentence("30 cells", wb.cells_page._result["rows"],
                               note=" (10 added)", fits=wb.stands_out_fits)
    assert want.startswith("Lasso: 30 cells (10 added). They stand out")
    assert wb.sel_msg_label.text().startswith(
        html.escape(want[:-len(T.STANDS_MORE)]))
    # one line, always: the card's line does not wrap
    assert not wb.sel_msg_label.wordWrap()
    # its tooltip says the whole sentence: every feature named in full
    full = stands_out_sentence("30 cells", wb.cells_page._result["rows"],
                               note=" (10 added)", fits=lambda _s: True)
    from qtpy.QtGui import QTextDocument
    doc = QTextDocument()
    doc.setHtml(wb.sel_msg_label.toolTip())
    plain = " ".join(doc.toPlainText().split())
    assert plain == " ".join(full[:-len(T.STANDS_MORE)].split())
    assert "…" not in plain
    # another message on the card takes the tooltip away
    wb.show_card_message("Saved x.png.", "ok")
    assert wb.sel_msg_label.toolTip() == ""


def test_the_tooltip_names_what_the_card_cuts(pair):
    """A narrow card cuts the last name; the tooltip does not."""
    c, wb, feats = pair
    ids = list(range(1, 31))
    line = "Lasso: 30 cells."
    wb.qc_plot_widget.highlight_labels(ids)
    c._selected_label_ids = ids
    c._card_message(line, "ok")
    c._wb_selection_changed("plot")
    assert _wait(lambda: _landed(wb))
    rows = wb.cells_page._result["rows"]
    from functools import partial

    from napari_epicycle.segmentation._workbench_rank import (
        stands_out, stands_out_sentence,
    )
    refit = partial(stands_out_sentence, "30 cells", rows, "")
    assert wb.show_card_stands_out("", refit=refit) or not stands_out(rows)
    from qtpy.QtGui import QTextDocument
    doc = QTextDocument()
    doc.setHtml(wb.sel_msg_label.toolTip())
    for feat, _sign in stands_out(rows):
        assert feat in " ".join(doc.toPlainText().split())


def test_the_selection_table_follows_the_ticks(pair):
    """A tick on the Features tab adds its column to the selection table
    (an untick takes it away), from the live table; the comparison is not
    run again."""
    from qtpy.QtCore import Qt

    c, wb, feats = pair
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    page = wb.cells_page
    result = page._result
    serial = c._rank_serial
    ticked = wb.get_selected_features()
    new = [f for f in feats if f in ticked][-1]
    wb._selected_features.discard(new)    # every feature starts ticked
    wb._update_selection_label()          # the tick's own signal
    assert new not in page.table_columns()
    wb._selected_features.add(new)
    wb._update_selection_label()
    cols = page.table_columns()
    assert new in cols
    assert cols[:3] == list(T.CELLS_TABLE_COLS)
    assert cols[3:] == wb.get_selected_features()
    assert page.selection_model.rowCount() == 30
    col = cols.index(new)
    by = dict(zip(c._qc_features_df["label"], c._qc_features_df[new]))
    for r in range(page.selection_model.rowCount()):
        lid = page.selection_model.label_at(r)
        got = page.selection_model.data(
            page.selection_model.index(r, col), Qt.UserRole)
        assert got == pytest.approx(by[lid])
    # the same comparison: no new ranking
    assert c._rank_serial == serial
    assert page._result["rows"] is result["rows"]
    wb._selected_features.discard(new)
    wb._update_selection_label()
    assert new not in page.table_columns()


def test_every_result_line_takes_the_kind_word(pair):
    c, wb, feats = pair
    wb.set_kind_word("nuclei")
    _with_pca(c, wb, c._qc_features_df)
    _lasso(c, wb, range(1, 31))
    page = wb.cells_page
    assert page.head_label.text() == T.CELLS_RANKING.format(
        count="30 nuclei")
    assert _wait(lambda: _landed(wb))
    assert page.head_label.text() == T.CELLS_HEAD.format(
        count="30 nuclei", others="90 others")
    assert wb.sel_msg_label.text().startswith("Lasso: 30 nuclei.")
    assert "nucleus" in page.diff_table.toolTip()
    assert page.picks_label.toolTip().startswith(
        T.CELLS_PICKS_TIP.format(kind="nuclei"))
    assert wb.go_to_btn.toolTip() == T.GOTO_TIP.format(kind="nuclei")
    page.picks_label.linkActivated.emit("typical://")
    assert page.head_label.text() == T.CELLS_BUILT_FROM.format(
        count="30 nuclei", p="10")


def test_the_selection_table_scrolls_on_its_own(pair):
    _c, wb, _ = pair
    from qtpy.QtCore import Qt

    t = wb.cells_page.selection_table
    assert t.horizontalScrollBarPolicy() == Qt.ScrollBarAsNeeded
    assert wb._cells_scroll.horizontalScrollBarPolicy() == \
        Qt.ScrollBarAlwaysOff
    assert t.horizontalHeader().resizeContentsPrecision() == 200


def _wheel(widget, dy):
    from qtpy.QtCore import QPoint, QPointF, Qt
    from qtpy.QtGui import QWheelEvent

    pos = QPointF(5, 5)
    return QWheelEvent(pos, QPointF(widget.mapToGlobal(QPoint(5, 5))),
                       QPoint(0, 0), QPoint(0, dy), Qt.NoButton,
                       Qt.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)


def test_the_selection_table_passes_the_wheel_at_its_ends(pair):
    c, wb, _ = pair
    wb.show_cells_tab()
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    t = wb.cells_page.selection_table
    wb.resize(578, 900)
    wb.show()
    pump(5)
    bar = t.verticalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(0)
    ev = _wheel(t, 120)                     # up, at the top: to the page
    t.wheelEvent(ev)
    assert not ev.isAccepted()
    ev = _wheel(t, -120)                    # down: the table scrolls
    t.wheelEvent(ev)
    assert bar.value() > 0
    bar.setValue(bar.maximum())
    ev = _wheel(t, -120)                    # down, at the end: to the page
    t.wheelEvent(ev)
    assert not ev.isAccepted()
    wb.hide()


def test_the_tables_take_the_features_table_look(pair):
    _c, wb, _ = pair
    from napari_epicycle.segmentation import analysis_widget as aw_mod

    page = wb.cells_page
    for t in (page.diff_table, page.selection_table):
        sheet = t.styleSheet()
        assert aw_mod._HEADER_BG in sheet
        assert "#2a2c33" not in sheet.replace(aw_mod._HEADER_BG, "")
        assert "border-bottom: 1px solid rgba(255, 255, 255, 0.04)" in sheet
        assert "color: #cccccc" in sheet
    heads = [page.diff_table.horizontalHeaderItem(i).text()
             for i in range(4)]
    assert heads == list(T.CELLS_COLS)
    tips = [page.diff_table.horizontalHeaderItem(i).toolTip()
            for i in range(4)]
    assert all(tips) and "Cliff's delta" in tips[1]
    assert "median" in tips[2].lower() and "median" in tips[3].lower()
    tip = page.diff_table.toolTip()
    assert "ticked or not" in tip and "border" in tip and "Twelve" in tip
    # the bars are not the mark colours
    from napari_epicycle.segmentation._workbench_cells import _DeltaDelegate

    d = _DeltaDelegate()
    names = {d._higher.name().lower(), d._lower.name().lower()}
    assert aw_mod._GOOD_GREEN.lower() not in names
    assert aw_mod._BAD_ORANGE.lower() not in names


def test_the_table_lists_every_selected_cell(tmp_path):
    """No row cap: the table holds every selected cell and scrolls; the
    column widths are measured on the first 200 rows only; the arrows
    reach the last row."""
    n = 2300
    df = table(n=n, seed=1)
    c, wb = wired(tmp_path, df)
    c._step4_active = True
    c._wb_connect_cells(wb)
    wb.set_kind_word("cells")             # a cell segmentation
    _lasso(c, wb, range(1, n + 1 - 50))
    assert _wait(lambda: _landed(wb), 30)
    page = wb.cells_page
    assert page.selection_model.rowCount() == n - 50
    assert not hasattr(page, "cap_label")
    assert page.selection_table.horizontalHeader() \
        .resizeContentsPrecision() == 200
    c._go_to_selected = lambda: None
    page.picks_label.linkActivated.emit("prev://")    # wraps to the end
    assert c._selected_label_ids == [n - 50]
    assert page.focus_label.text() == T.CELLS_FOCUS.format(
        i=f"{n - 50:,}", n=f"{n - 50:,}", id=n - 50)
    c._stop_cells_ranking(wait=True)

def test_every_comparison_row_is_on_screen_without_a_scroll_bar(pair):
    """The comparison table's height comes from its real rows (their
    height follows the font), never from a guessed row height."""
    c, wb, _ = pair
    wb.show()
    wb._tabs.setCurrentIndex(wb._tabs.indexOf(wb._cells_scroll))
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    pump()
    t = wb.cells_page.diff_table
    assert t.rowCount() >= 2
    rows = sum(t.rowHeight(r) for r in range(t.rowCount()))
    assert t.viewport().height() >= rows
    assert t.verticalScrollBar().maximum() == 0
    # a taller row (a larger font) still fits once the page is shown again
    t.verticalHeader().setMinimumSectionSize(30)
    t.verticalHeader().setDefaultSectionSize(30)
    for r in range(t.rowCount()):
        t.setRowHeight(r, 30)
    wb.cells_page.hide()
    wb.cells_page.show()
    pump()
    assert t.viewport().height() >= 30 * t.rowCount()
    assert t.verticalScrollBar().maximum() == 0
    wb.hide()


def test_the_medians_read_as_the_dock_writes_numbers(pair):
    c, wb, _ = pair
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    t = wb.cells_page.diff_table
    for r in range(t.rowCount()):
        for col in (2, 3):
            text = t.item(r, col).text()
            assert "e+" not in text and "e-" not in text, text
    assert T.format_number(35920.4) == "35,920"
    assert T.format_number(3.592e4) == "35,920"
    assert T.format_number(17_436_134) == "17,436,134"
    assert T.format_number(0.53123) == "0.531"
    assert T.format_number(12.345) == "12.3"
    assert T.format_number(0.53123, signed=True) == "+0.531"
    assert T.format_number(float("nan")) == "—"


def test_the_bars_have_their_key_and_the_table_its_heading(pair):
    c, wb, _ = pair
    page = wb.cells_page
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    assert not page.diff_key_label.isHidden()
    assert page.diff_key_label.text() == T.CELLS_DIFF_KEY
    assert not page.table_title.isHidden()
    assert page.table_title.text() == T.CELLS_TABLE_TITLE.format(
        count="30 cells")
    wb.set_kind_word("nuclei")
    assert page.table_title.text() == T.CELLS_TABLE_TITLE.format(
        count="30 nuclei")
    page._set_table_title(1)
    assert page.table_title.text() == T.CELLS_TABLE_TITLE_ONE.format(
        kind_one="nucleus")
    from napari_epicycle.segmentation import analysis_widget as aw_mod
    from napari_epicycle.segmentation._workbench_cells import (
        DELTA_BAR_H, DELTA_BAR_W, _DeltaDelegate,
    )
    assert (DELTA_BAR_W, DELTA_BAR_H) == (60, 8)
    d = _DeltaDelegate()
    assert d._higher.name().lower() == aw_mod._ACCENT.lower()
    assert d._lower.name().lower() == aw_mod._AMBER.lower()
    page.show_none()
    assert page.diff_key_label.isHidden() and page.table_title.isHidden()


def test_the_arrows_are_two_small_buttons(pair):
    c, wb, _ = pair
    from napari_epicycle.segmentation.analysis_widget import _KeyButton

    page = wb.cells_page
    assert isinstance(page.prev_btn, _KeyButton)
    assert isinstance(page.next_btn, _KeyButton)
    assert page.prev_btn._epicycle_word.text() == T.CELLS_PICK_PREV
    assert page.next_btn._epicycle_word.text() == T.CELLS_PICK_NEXT
    assert "prev://" not in page.picks_label.text()
    _lasso(c, wb, range(1, 31))
    assert _wait(lambda: _landed(wb))
    assert page.next_btn.isEnabled() and page.prev_btn.isEnabled()
    c._go_to_selected = lambda: None
    page.next_btn.click()
    assert c._selected_label_ids == [1]
    page.prev_btn.click()
    assert c._selected_label_ids == [30]
