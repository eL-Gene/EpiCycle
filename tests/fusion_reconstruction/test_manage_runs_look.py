"""The Step 3 Manage runs window (and its Edit window) wears the
settings-dialog look in Step 3's amber, narrows to its content's own
minimum with every card and button whole, and reads in plain words.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

SRC = (Path(__file__).resolve().parents[2] / "napari_epicycle"
       / "fusion_reconstruction" / "_manage_runs_panel.py")

_SUMMARIES = [
    {"run_id": "default", "display_name": "Default", "target": "cells",
     "archived": False, "is_active": False,
     "patch_counts": {"reconstructed": 12, "curated": 3, "accepted": 2,
                      "finalized": 1, "total": 15},
     "last_activity_iso": "2026-11-27T10:12:00"},
    {"run_id": "cyto3_ft_r2", "display_name": "cyto3 fine-tune, round 2",
     "target": "cells", "archived": False, "is_active": True,
     "patch_counts": {"reconstructed": 15, "curated": 6, "accepted": 4,
                      "finalized": 0, "total": 15},
     "last_activity_iso": "2026-12-02T16:40:00"},
    {"run_id": "old_cells", "display_name": "Old cells", "target": "cells",
     "archived": True, "is_active": False, "patch_counts": {},
     "last_activity_iso": "2026-10-01T09:00:00"},
]



from tests.fusion_reconstruction._platform import windows_font_metrics

@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    # napari's viewer turns this on, so a stylesheet font reaches children
    attr = Qt.ApplicationAttribute.AA_UseStyleSheetPropagationInWidgetStyles
    before = QApplication.testAttribute(attr)
    QApplication.setAttribute(attr, True)
    yield app
    QApplication.setAttribute(attr, before)


def _ok(*_a, **_k):
    return True


def _panel():
    from napari_epicycle.fusion_reconstruction._manage_runs_panel import (
        ManageRunsPanel,
    )
    return ManageRunsPanel(
        _SUMMARIES, "cyto3_ft_r2", on_switch=_ok, on_edit=_ok,
        on_archive=_ok, on_unarchive=_ok, on_delete=_ok,
        on_clean_intermediates=_ok, find_dependents_callback=lambda s: [],
        on_convert_layout=_ok, is_unified=False,
    )


def _pump(app, n=4):
    for _ in range(n):
        app.processEvents()


def test_the_window_takes_the_family_look(app):
    from qtpy.QtWidgets import QGroupBox

    from napari_epicycle.fusion_reconstruction import _manage_runs_panel as m
    from napari_epicycle.ui_shell import theme

    p = _panel()
    p.show()
    _pump(app)
    sheet = p.styleSheet()
    assert theme.settings_dialog_style(theme.AMBER) in sheet
    assert theme.dialog_popup_style(theme.AMBER) in sheet   # painted popup
    assert sheet != theme.DIALOG_FORM_STYLE

    groups = p.findChildren(QGroupBox)
    assert len(groups) == 1
    assert groups[0].objectName() == theme.DIALOG_GROUP_OBJECT
    assert groups[0].title() == m.MANAGE_GROUP_TITLE
    # the list, its filter and the run buttons sit in the group
    for w in (p._list, p._filter_combo, p._search_edit, p._switch_btn,
              p._delete_btn, p._clean_btn, p._selection_label):
        assert groups[0].isAncestorOf(w)
    assert p._list.styleSheet() == theme.list_style(theme.AMBER)

    for btn in (p._refresh_btn, p._switch_btn, p._edit_btn, p._archive_btn,
                p._unarchive_btn, p._clean_btn, p._convert_btn):
        assert btn.styleSheet() == theme.SECONDARY_BTN_STYLE, btn.text()
    assert p._delete_btn.styleSheet().startswith(theme.DESTRUCTIVE_BTN_STYLE)
    assert p._close_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
    assert not groups[0].isAncestorOf(p._close_btn)
    assert not groups[0].isAncestorOf(p._convert_btn)
    p.close()


def test_the_picked_run_line_is_grey_until_a_run_is_picked(app):
    from napari_epicycle.fusion_reconstruction import _manage_runs_panel as m
    from napari_epicycle.ui_shell import theme

    p = _panel()
    p.show()
    _pump(app)
    label = p._selection_label
    assert label.text() == m.MANAGE_NONE_PICKED
    assert label.styleSheet() == theme.PANEL_HELP_STYLE
    assert "#aaccee" not in label.styleSheet()
    p._list.setCurrentRow(1)
    _pump(app)
    assert label.text().startswith("Picked: cyto3 fine-tune, round 2")
    assert label.text().endswith("the run you are on")
    assert label.styleSheet() == theme.DIALOG_LABEL_STYLE
    # a refresh clears the pick, and the line with it
    p._refresh_table()
    _pump(app)
    assert label.text() == m.MANAGE_NONE_PICKED
    assert label.styleSheet() == theme.PANEL_HELP_STYLE
    p.close()


class _BigScreen:
    def availableGeometry(self):
        from qtpy.QtCore import QRect
        return QRect(0, 0, 2560, 1080)

    def geometry(self):
        return self.availableGeometry()


def test_it_opens_at_its_default_width_and_narrows_to_its_content(
        app, monkeypatch):
    from qtpy.QtWidgets import QPushButton

    from napari_epicycle.fusion_reconstruction import _manage_runs_panel as m

    monkeypatch.setattr(m.ManageRunsPanel, "screen",
                        lambda self: _BigScreen())
    p = _panel()
    p.show()
    _pump(app)
    floor = p.minimumSizeHint().width()
    # the owner's default width, unless the content needs more (offscreen
    # fonts draw wider than the real screen's)
    assert p.width() == max(m.DEFAULT_WIDTH, floor)
    # no fixed floor: the minimum is the content's own
    assert p.minimumWidth() <= floor
    p.resize(1, p.height())
    _pump(app)
    assert p.width() == floor

    # every card whole: the list's viewport holds the widest card; a line
    # no wider than the cap is never cut with "…" (on the LG screen every
    # line here fits; the offscreen font draws wider)
    view_w = p._list.viewport().width()
    for i in range(p._list.count()):
        card = p._list.itemWidget(p._list.item(i))
        assert card.minimumSizeHint().width() <= view_w, i
        assert card.width() >= card.minimumSizeHint().width() - 1
        # the card follows the narrowed list: its right end (the tag) shows
        right = card.mapTo(p._list.viewport(), card.rect().topRight()).x()
        assert right < view_w, (i, right, view_w)
        for lbl in card.findChildren(m._ElidedLabel):
            if lbl.sizeHint().width() <= m.CARD_TEXT_CAP:
                assert lbl.text() == lbl.full_text(), lbl.full_text()
    # every visible button whole, inside the window, clear of the others
    from qtpy.QtCore import QPoint, QRect
    rects = []
    for b in p.findChildren(QPushButton):
        if b.isHidden():
            continue
        assert b.width() >= b.minimumSizeHint().width(), b.text()
        top_left = b.mapTo(p, QPoint(0, 0))
        r = QRect(top_left, b.size())
        assert r.left() >= 0 and r.right() < p.width(), b.text()
        for other_text, other in rects:
            assert not r.intersects(other), (b.text(), other_text)
        rects.append((b.text(), r))
    # the search hint is never cut
    hint_w = p._search_edit.fontMetrics().horizontalAdvance(
        m.MANAGE_SEARCH_HINT)
    assert p._search_edit.width() >= hint_w
    p.close()


def test_a_small_screen_caps_the_opening_width(app, monkeypatch):
    from qtpy.QtCore import QRect

    from napari_epicycle.fusion_reconstruction import _manage_runs_panel as m

    class _Small:
        def availableGeometry(self):
            return QRect(0, 0, 900, 643)

    monkeypatch.setattr(m.ManageRunsPanel, "screen", lambda self: _Small())
    p = _panel()
    floor = p.minimumSizeHint().width()
    assert p.width() == max(min(m.DEFAULT_WIDTH, int(900 * 0.95)), floor)
    p.close()


def test_the_card_counts_read_in_words():
    from napari_epicycle.fusion_reconstruction._manage_runs_panel import (
        run_card_meta,
    )
    assert run_card_meta("cells", 12, 3, 2, 1, 15, "2026-11-27") == (
        "cells  ·  12 of 15 patches reconstructed, 3 in curation, "
        "2 accepted, 1 finalized  ·  last used 2026-11-27")
    assert run_card_meta("", 0, 0, 0, 0, 0, "—") == (
        "—  ·  no patches yet  ·  last used —")


def test_the_edit_window_takes_the_family_look(app):
    from qtpy.QtWidgets import QGroupBox, QPlainTextEdit

    from napari_epicycle.fusion_reconstruction._manage_runs_panel import (
        DIALOG_SHEET, EditRunMetadataDialog,
    )
    from napari_epicycle.ui_shell import theme

    d = EditRunMetadataDialog(
        slug="cyto3_ft_r2", current_display_name="cyto3 fine-tune",
        current_target="cells", current_backend="cellpose",
        current_description="notes", existing_display_names=["Default"])
    d.show()
    _pump(app)
    assert DIALOG_SHEET in d.styleSheet()
    assert theme.dialog_text_area_style(theme.AMBER) in d.styleSheet()
    groups = d.findChildren(QGroupBox)
    assert [g.objectName() for g in groups] == [theme.DIALOG_GROUP_OBJECT]
    assert isinstance(d._description_edit, QPlainTextEdit)
    assert d._description_edit.toPlainText() == "notes"
    # the folder name: the family's path text
    from qtpy.QtWidgets import QLabel
    slug = [w for w in d.findChildren(QLabel) if w.text() == "cyto3_ft_r2"]
    assert slug and slug[0].styleSheet() == theme.DIALOG_PATH_STYLE
    assert d._save_btn.styleSheet() == theme._DIALOG_BTN_CONFIRM
    assert d._cancel_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
    # an unchanged Save returns no updates; a changed one returns them
    d._description_edit.setPlainText("new notes")
    d._on_save()
    assert d.get_updates() == {"description": "new notes"}
    d.close()


def test_no_hand_colour_or_old_sheet_in_the_source():
    text = SRC.read_text(encoding="utf-8")
    assert "DIALOG_FORM_STYLE" not in text
    assert "#aaccee" not in text
    assert "QTextEdit" not in text.replace("QPlainTextEdit", "")
    assert "_POPUP_STYLE" not in text          # the theme's popup rule
    assert re.findall(r"#[0-9a-fA-F]{6}", text) == []


@windows_font_metrics
def test_a_very_long_run_name_is_cut_not_the_window(app, monkeypatch):
    """A 224-character display name once set the list's minimum (1425 px):
    the window could not fit a small screen and Close sat off it.  The
    name is cut with "…" to the list's width, its full text on hover."""
    from qtpy.QtCore import QPoint, QRect

    from napari_epicycle.fusion_reconstruction import _manage_runs_panel as m

    class _Small:
        def availableGeometry(self):
            return QRect(0, 0, 900, 643)

    monkeypatch.setattr(m.ManageRunsPanel, "screen", lambda self: _Small())
    long_name = ("Cells on the whole ear patch, fine-tuned twice " * 6)[:224]
    assert len(long_name) == 224
    sums = [dict(s) for s in _SUMMARIES]
    sums[1]["display_name"] = long_name
    p = m.ManageRunsPanel(
        sums, "cyto3_ft_r2", on_switch=_ok, on_edit=_ok, on_archive=_ok,
        on_unarchive=_ok, on_delete=_ok, on_clean_intermediates=_ok,
        find_dependents_callback=lambda s: [], on_convert_layout=_ok,
        is_unified=False)
    p.show()
    _pump(app)
    # the long name asks the list for no more than a card whose lines all
    # reach the cap: no wider than with a short name in its place
    short = _panel()
    longest_line = max(
        lb.minimumSizeHint().width()
        for i in range(p._list.count())
        for lb in p._list.itemWidget(p._list.item(i)).findChildren(
            m._ElidedLabel))
    assert longest_line <= m.CARD_TEXT_CAP
    assert p._list.minimumWidth() <= short._list.minimumWidth()
    short.deleteLater()
    assert p.width() <= 900
    close = QRect(p._close_btn.mapTo(p, QPoint(0, 0)), p._close_btn.size())
    assert close.right() < p.width(), "Close is off the window"
    # the name is cut to the row, the full name is its tooltip
    card = p._list.itemWidget(p._list.item(1))
    names = [lb for lb in card.findChildren(m._ElidedLabel)
             if lb.full_text() == long_name]
    assert len(names) == 1
    assert names[0].toolTip() == long_name
    assert names[0].text() != long_name and names[0].text().endswith("…")
    assert card.width() <= p._list.viewport().width()
    assert names[0].width() < p._list.viewport().width()
    # picking that run writes its name under the list: it wraps there
    p._list.setCurrentRow(1)
    _pump(app)
    assert long_name in p._selection_label.text()
    p.resize(1, p.height())
    _pump(app)
    assert p.width() <= 900
    close = QRect(p._close_btn.mapTo(p, QPoint(0, 0)), p._close_btn.size())
    assert close.right() < p.width(), "Close is off the window"
    p.close()
    p.deleteLater()
