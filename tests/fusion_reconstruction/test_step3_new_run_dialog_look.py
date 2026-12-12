"""The Step 3 New Run window wears the settings-dialog look and fits a short
screen.

Its group boxes take the shared rule (the dialog's ground, a hairline, the
amber title, no bold on what is inside), its fields the root input style,
its radios and tick the amber ones, its buttons the house styles; its
choices carry icons, never symbol glyphs or emoji in their words; its open
dropdown lists are painted (never see-through); and on a screen 643 px tall
the whole window, Create Run included, is on the screen.
Qt-backed (offscreen).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

SRC = (Path(__file__).resolve().parents[2] / "napari_epicycle"
       / "fusion_reconstruction" / "_new_run_dialog.py")

STEP2 = [
    {"run_id": "cells_v1", "display_name": "Cells V1", "target": "cells",
     "mtime_iso": "2026-11-20T10:00:00Z"},
]
STEP3 = [
    {"bundle_name": "refined_03", "run_id": None, "bucket": "lateral",
     "mtime_iso": "2026-11-30T10:00:00Z"},
]


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    # napari's viewer turns this on, so a stylesheet font reaches children
    # in the real app; the bold-leak check means nothing without it
    attr = Qt.ApplicationAttribute.AA_UseStyleSheetPropagationInWidgetStyles
    before = QApplication.testAttribute(attr)
    QApplication.setAttribute(attr, True)
    yield app
    QApplication.setAttribute(attr, before)


class _Screen:
    def __init__(self, height, width=2304):
        self._h, self._w = height, width

    def availableGeometry(self):
        from qtpy.QtCore import QRect
        return QRect(0, 0, self._w, self._h)

    def geometry(self):
        return self.availableGeometry()


def _dialog(app, monkeypatch, screen_h=1032):
    from napari_epicycle.fusion_reconstruction._new_run_dialog import (
        NewRunDialog,
    )
    monkeypatch.setattr(NewRunDialog, "screen",
                        lambda self: _Screen(screen_h))
    d = NewRunDialog(existing_slugs=["cells_v1"], step2_run_sources=STEP2,
                     step3_refined_sources=STEP3)
    d.show()
    for _ in range(6):
        app.processEvents()
    return d


def test_groups_fields_and_buttons_take_the_house_look(app, monkeypatch):
    from qtpy.QtWidgets import QGroupBox, QLabel, QRadioButton

    from napari_epicycle.ui_shell import theme

    d = _dialog(app, monkeypatch)
    sheet = d.styleSheet()
    assert theme.DIALOG_GROUP_STYLE in sheet
    assert theme.INPUT_STYLE in sheet
    assert theme.dialog_checkbox_style() in sheet
    assert theme.PANEL_RADIO_STYLE in sheet
    assert theme.DIALOG_TEXT_EDIT_STYLE in sheet

    groups = d.findChildren(QGroupBox)
    assert len(groups) == 3
    for g in groups:
        assert g.objectName() == theme.DIALOG_GROUP_OBJECT, g.title()
        assert g.font().bold(), g.title()
    # nothing inside a box inherits the title's bold
    inside = [w for g in groups for w in g.findChildren((QLabel, QRadioButton))]
    assert inside
    bold = [w.text() for w in inside if w.font().bold()]
    assert not bold, bold
    assert not d._target_combo.view().font().bold()
    assert not d._activate_checkbox.font().bold()

    assert d._create_btn.styleSheet() == theme._DIALOG_BTN_CONFIRM
    assert d._cancel_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
    assert d._browse_btn.styleSheet() == theme.SECONDARY_BTN_STYLE
    # the folder preview and the picked file keep their ice-blue monospace
    assert d._preview_label.styleSheet() == theme.DIALOG_PATH_STYLE
    assert d._browsed_label.styleSheet() == theme.DIALOG_PATH_SMALL_STYLE
    assert theme.DIALOG_PATH_COLOR == "#aaccee"
    d.close()


def test_no_literal_colour_in_the_source():
    text = SRC.read_text(encoding="utf-8")
    hexes = re.findall(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?(?:[0-9a-fA-F]{2})?"
                       r"(?![0-9A-Za-z_])", text)
    assert not hexes, hexes
    assert not re.search(r"rgba?\(", text)
    assert "QGroupBox(" not in text      # every box through the theme helper


def _is_glyph(ch: str) -> bool:
    """A symbol glyph or emoji: arrows, math operators, technical symbols,
    the symbol and dingbat blocks, the emoji planes, the emoji selector."""
    cp = ord(ch)
    return (0x2190 <= cp <= 0x23FF or 0x2600 <= cp <= 0x27BF
            or 0x2B00 <= cp <= 0x2BFF or cp == 0xFE0F
            or 0x1F000 <= cp <= 0x1FAFF)


def _screen_strings(d):
    from qtpy.QtWidgets import (
        QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit,
        QTableWidget, QTextEdit, QWidget,
    )
    out = [d.windowTitle()]
    for w in d.findChildren(QWidget):
        out.append(w.toolTip())
        if isinstance(w, (QLabel, QAbstractButton)):
            out.append(w.text())
        if isinstance(w, QGroupBox):
            out.append(w.title())
        if isinstance(w, (QLineEdit, QTextEdit)):
            out.append(w.placeholderText())
        if isinstance(w, QComboBox):
            out.extend(w.itemText(i) for i in range(w.count()))
        if isinstance(w, QTableWidget):
            for c in range(w.columnCount()):
                item = w.horizontalHeaderItem(c)
                out.append(item.text() if item else "")
    return out


def test_no_glyph_or_emoji_on_screen_and_the_choices_carry_icons(
        app, monkeypatch):
    d = _dialog(app, monkeypatch)
    strings = []
    # the status line in each of its states, and the preview
    for slug in ("", "cells_v1", "bad slug!", "nuclei_v3"):
        d._slug_edit.setText(slug)
        app.processEvents()
        strings.extend(_screen_strings(d))
    bad = sorted({s for s in strings if any(_is_glyph(c) for c in s)})
    assert not bad, bad
    for rb in (d._init_pretrained_rb, d._init_step2_rb, d._init_step3_rb,
               d._init_browse_rb):
        assert not rb.icon().isNull(), rb.text()
    assert [rb.text() for rb in (d._init_pretrained_rb, d._init_step2_rb,
                                 d._init_step3_rb, d._init_browse_rb)] == [
        "Pretrained", "Step 2 run", "Step 3 refined", "Browse"]
    assert not d._browse_btn.icon().isNull()
    # the status line's icon follows its state
    d._slug_edit.setText("cells_v1")
    app.processEvents()
    assert d._slug_status_icon.pixmap() is not None
    assert not d._slug_status_icon.pixmap().isNull()
    d.close()


def test_the_dropdown_lists_are_painted_and_no_rule_is_unscoped(
        app, monkeypatch):
    from qtpy.QtGui import QPalette
    from qtpy.QtWidgets import QWidget

    from napari_epicycle.ui_shell import theme

    d = _dialog(app, monkeypatch)
    assert theme.dialog_popup_style(theme.AMBER) in d.styleSheet()
    for combo in (d._target_combo, d._pretrained_combo):
        view = combo.view()
        view.ensurePolished()
        view.viewport().ensurePolished()
        for role in (QPalette.Window, QPalette.Base):
            colour = view.viewport().palette().color(role)
            assert colour.alpha() == 255, (combo.objectName(), role)
        assert view.palette().color(QPalette.Base).name() == \
            theme.DIALOG_GROUND
    # a selector-less rule on a widget that has children reaches them all,
    # a dropdown's list included
    for w in d.findChildren(QWidget):
        sheet = w.styleSheet().strip()
        if sheet and w.findChildren(QWidget):
            assert "{" in sheet, (type(w).__name__, w.objectName(), sheet)
    d.close()


def test_fits_a_643_px_screen_with_the_buttons_in_view(app, monkeypatch):
    from napari_epicycle.fusion_reconstruction import _new_run_dialog as M

    d = _dialog(app, monkeypatch, screen_h=643)
    d._init_step2_rb.setChecked(True)          # the tallest page
    for _ in range(4):
        app.processEvents()
    assert d.height() + M._FRAME_ROOM <= 643, d.height()
    for btn in (d._create_btn, d._cancel_btn):
        assert btn.isVisible()
        top_left = btn.mapTo(d, btn.rect().topLeft())
        bottom_right = btn.mapTo(d, btn.rect().bottomRight())
        assert d.rect().contains(top_left) and d.rect().contains(bottom_right)
    # the form scrolls between the title and the buttons
    assert d._scroll.verticalScrollBar().maximum() > 0
    d.close()


def test_a_tall_screen_shows_the_whole_form_with_no_empty_band(
        app, monkeypatch):
    d = _dialog(app, monkeypatch, screen_h=1032)
    assert d._init_pretrained_rb.isChecked()
    assert d._scroll.verticalScrollBar().maximum() == 0
    # the Pretrained page is as tall as its own content, not the tables'
    page = d._init_stack.currentWidget()
    assert d._init_stack.height() <= page.sizeHint().height() + 2
    # a taller page grows the window and still needs no scroll bar
    d._init_step2_rb.setChecked(True)
    for _ in range(4):
        app.processEvents()
    assert d._scroll.verticalScrollBar().maximum() == 0
    # back to a short page after a tall one: the group shrinks to it (the
    # out-of-view tables claim no room), the spare height goes below
    d._init_browse_rb.setChecked(True)
    for _ in range(4):
        app.processEvents()
    page = d._init_stack.currentWidget()
    assert d._init_stack.height() <= page.sizeHint().height() + 2
    group = d._init_group
    assert group.height() <= group.heightForWidth(group.width()) + 2
    d.close()


def test_after_a_table_page_a_short_page_shrinks_the_window(app, monkeypatch):
    """Going back from a table page to a short one takes the window back
    down: no spare band is left under the form."""
    d = _dialog(app, monkeypatch, screen_h=1032)
    first = d.height()
    d._init_step2_rb.setChecked(True)
    for _ in range(4):
        app.processEvents()
    tall = d.height()
    assert tall > first
    for rb in (d._init_pretrained_rb, d._init_browse_rb):
        rb.setChecked(True)
        for _ in range(4):
            app.processEvents()
        assert d.height() < tall, rb.text()
        assert d._scroll.verticalScrollBar().maximum() == 0
        body = d._body.layout()
        spacer = body.itemAt(body.count() - 1)
        assert spacer.spacerItem() is not None
        assert spacer.geometry().height() <= 4, (rb.text(),
                                                 spacer.geometry().height())
    d.close()


def test_the_form_scrolls_in_its_named_transparent_area(app, monkeypatch):
    from qtpy.QtCore import Qt

    from napari_epicycle.fusion_reconstruction import _new_run_dialog as M

    d = _dialog(app, monkeypatch)
    assert d._scroll.objectName() == M._SCROLL_OBJECT
    assert (f"QScrollArea#{M._SCROLL_OBJECT} {{ background: transparent; }}"
            in d.styleSheet())
    assert d._scroll.focusPolicy() == Qt.NoFocus
    d.close()


def test_activate_after_create_is_on_by_default(app, monkeypatch):
    d = _dialog(app, monkeypatch)
    assert d._activate_checkbox.isChecked()
    d._slug_edit.setText("nuclei_v3")
    d._submit()
    assert d.get_result()["activate"] is True
    d.close()


def test_a_taken_handle_adds_no_scroll_bar(app, monkeypatch):
    d = _dialog(app, monkeypatch, screen_h=1032)
    height = d.height()
    d._slug_edit.setText("cells_v1")        # taken: a warning + a suggestion
    for _ in range(4):
        app.processEvents()
    assert d._slug_suggestion.isVisible()
    assert d.height() == height
    assert d._scroll.verticalScrollBar().maximum() == 0
    d.close()


def test_an_empty_folder_name_says_what_it_is_for(app, monkeypatch):
    """The field is labelled Folder name, and while it is empty the line
    under it says what it is for (in at most 20 words); Create waits."""
    from qtpy.QtWidgets import QFormLayout

    from napari_epicycle.fusion_reconstruction import _new_run_dialog as M
    d = _dialog(app, monkeypatch, screen_h=1032)
    form = d._slug_edit.parentWidget().layout()
    label = form.labelForField(d._slug_edit)
    assert label is not None and label.text() == "Folder name:"
    assert isinstance(form, QFormLayout)
    d._slug_edit.setText("")
    app.processEvents()
    assert d._slug_status.text() == M._SLUG_HELP
    assert "folder" in M._SLUG_HELP and len(M._SLUG_HELP.split()) <= 20
    assert not d._create_btn.isEnabled()
    d._slug_edit.setText("nuclei_v3")
    app.processEvents()
    assert d._slug_status.text() == "Available"
    assert d._create_btn.isEnabled()
    d.close()
