"""The Step 2 New Run window wears the settings-dialog look and fits a short
screen.

Its sheet is the family's in Step 2's accent; its four group boxes take the
shared rule (a hairline, the accent title, no bold on what is inside); its
starting choices and Browse... carry icons, never symbol glyphs or emoji in
their words; its open dropdown lists are painted (never see-through); its
tables paint their alternate rows (never white) and show a recorded date as
the local day, a missing one as "not recorded"; and on a screen 643 px tall
the whole window, its three buttons included, is on the screen with the form
scrolling between the title and the buttons.
Qt-backed (offscreen).  The dialog is built without a parent and its
``screen`` reports the height under test.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

SRC = (Path(__file__).resolve().parents[2] / "napari_epicycle"
       / "hitl_training_annotation" / "_new_run_dialog.py")

RUN_MODELS = [
    {"run_id": "nuclei_v1", "display_label": "Nuclei v1", "bucket": "lateral",
     "round_id": "round_00", "exists": True,
     "mtime_iso": "2026-11-02T10:00:00+00:00"},
    {"run_id": "cell", "run_display_name": "Cell", "bucket": "axial",
     "round_id": "round_00", "exists": True},          # no date recorded
]
STEP3 = [
    {"bundle_name": "refined_2026-10-30", "bucket": "lateral", "exists": True,
     "mtime_iso": "2026-10-30T10:00:00+00:00"},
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


def _pump(app, n=4):
    for _ in range(n):
        app.processEvents()


def _dialog(app, monkeypatch, screen_h=1032, **kw):
    from napari_epicycle.hitl_training_annotation._new_run_dialog import (
        NewRunDialog,
    )
    monkeypatch.setattr(NewRunDialog, "screen",
                        lambda self: _Screen(screen_h))
    args = dict(existing_slugs=["Cell", "nuclei_v1"],
                channels_snapshot=["ch0", "ch1"],
                run_model_sources=RUN_MODELS,
                step3_refined_sources=STEP3)
    args.update(kw)
    d = NewRunDialog(**args)            # no parent: the kit reads its screen
    d.show()
    _pump(app, 6)
    return d


def test_the_family_sheet_groups_and_buttons(app, monkeypatch):
    from qtpy.QtWidgets import QGroupBox, QLabel, QRadioButton

    from napari_epicycle.ui_shell import theme

    d = _dialog(app, monkeypatch)
    assert d.styleSheet() == theme.dialog_window_sheet(theme.STEP2_ACCENT)
    assert "DIALOG_FORM_STYLE" not in SRC.read_text(encoding="utf-8")

    groups = d.findChildren(QGroupBox)
    assert [g.title() for g in groups] == [
        "Identity", "Initialization", "Channels", "Preview"]
    for g in groups:
        assert g.objectName() == theme.DIALOG_GROUP_OBJECT, g.title()
    # nothing inside a box inherits the title's bold
    inside = [w for g in groups for w in g.findChildren((QLabel, QRadioButton))]
    assert inside
    bold = [w.text() for w in inside if w.font().bold()]
    assert not bold, bold

    assert d._create_activate_btn.styleSheet() == theme._DIALOG_BTN_CONFIRM
    # Enter in the form presses Create + Activate (a focused button stands
    # in for the default only while it holds the focus)
    d._slug_edit.setFocus()
    _pump(app, 1)
    assert d._create_activate_btn.isDefault()
    assert d._cancel_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
    assert d._create_only_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
    assert d._browse_btn.styleSheet() == theme.SECONDARY_BTN_STYLE
    assert d._preview_label.styleSheet() == theme.DIALOG_PATH_STYLE
    assert d._browsed_label.styleSheet() == theme.DIALOG_PATH_SMALL_STYLE
    # a backend not offered yet is greyed by the house radio rule, not a
    # sheet of its own
    for value, rb in d._backend_radios.items():
        assert rb.styleSheet() == "", value
    assert d._init_scratch_rb.isChecked()
    assert d._init_stack.currentIndex() == 0
    d.close()


def test_no_literal_colour_in_the_source():
    text = SRC.read_text(encoding="utf-8")
    hexes = re.findall(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?(?:[0-9a-fA-F]{2})?"
                       r"(?![0-9A-Za-z_])", text)
    assert not hexes, hexes
    assert not re.search(r"rgba?\(", text)
    assert "QGroupBox(" not in text      # every box through the theme helper
    assert "_section_label" not in text
    assert "lambda" not in text          # bound slots only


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
                for r in range(w.rowCount()):
                    cell = w.item(r, c)
                    out.append(cell.text() if cell else "")
    return out


def test_no_glyph_or_emoji_on_screen_and_the_choices_carry_icons(
        app, monkeypatch):
    d = _dialog(app, monkeypatch)
    strings = []
    # the status line in each of its states, and the preview
    for slug in ("", "Cell", "bad slug!", "membrane_v2"):
        d._slug_edit.setText(slug)
        _pump(app, 1)
        strings.extend(_screen_strings(d))
        pm = d._slug_status_icon.pixmap()
        assert pm is not None and not pm.isNull(), slug
    bad = sorted({s for s in strings if any(_is_glyph(c) for c in s)})
    assert not bad, bad
    radios = (d._init_scratch_rb, d._init_run_model_rb, d._init_step3_rb,
              d._init_pretrained_rb, d._init_browse_rb)
    assert [rb.text() for rb in radios] == [
        "Scratch", "Run model", "Step 3 refined", "Pretrained", "Browse"]
    for rb in radios:
        assert not rb.icon().isNull(), rb.text()
    assert d._browse_btn.text() == "Browse..."
    assert not d._browse_btn.icon().isNull()
    d.close()


def test_the_status_line_says_its_state_in_words(app, monkeypatch):
    from napari_epicycle.hitl_training_annotation import _new_run_dialog as M
    from napari_epicycle.ui_shell import theme

    d = _dialog(app, monkeypatch)
    d._slug_edit.setText("")
    _pump(app, 1)
    assert d._slug_status.text() == M.NEW_RUN_SLUG_HELP
    assert not d._create_activate_btn.isEnabled()
    d._slug_edit.setText("Cell")
    _pump(app, 1)
    assert "already exists" in d._slug_status.text()
    assert theme.PANEL_WARN_COLOR in d._slug_status.styleSheet()
    assert d._slug_suggestion.text() == "Try 'Cell_2'"
    # the suggestion sits on the status line's own row
    assert d._slug_suggestion.parentWidget() is d._slug_status.parentWidget()
    d._slug_suggestion.click()
    _pump(app, 1)
    assert d._slug_edit.text() == "Cell_2"
    assert d._slug_status.text() == "Available"
    assert theme.PANEL_OK_COLOR in d._slug_status.styleSheet()
    assert d._create_activate_btn.isEnabled()
    d._slug_edit.setText("bad slug!")
    _pump(app, 1)
    assert theme.PANEL_ERROR_TEXT_COLOR in d._slug_status.styleSheet()
    d.close()


def test_the_dropdown_lists_are_painted_and_no_rule_is_unscoped(
        app, monkeypatch):
    from qtpy.QtGui import QPalette
    from qtpy.QtWidgets import QWidget

    from napari_epicycle.ui_shell import theme

    d = _dialog(app, monkeypatch)
    assert theme.dialog_popup_style(theme.STEP2_ACCENT) in d.styleSheet()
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


def test_the_tables_paint_their_rows_and_show_local_days(app, monkeypatch):
    from napari_epicycle.hitl_training_annotation import _new_run_dialog as M
    from napari_epicycle.ui_shell import _dialog_kit, theme

    d = _dialog(app, monkeypatch)
    for table in (d._run_model_table, d._step3_table):
        assert table.alternatingRowColors()
        assert table.styleSheet() == theme.dialog_table_style(
            theme.STEP2_ACCENT)
        assert "alternate-background-color" in table.styleSheet()
    t = d._run_model_table
    assert t.rowCount() == 2
    assert t.item(0, 3).text() == _dialog_kit.local_day(
        RUN_MODELS[0]["mtime_iso"])
    assert t.item(1, 3).text() == M.NEW_RUN_NOT_RECORDED
    assert t.item(1, 3).font().italic()
    assert d._step3_table.item(0, 2).text() == _dialog_kit.local_day(
        STEP3[0]["mtime_iso"])
    d.close()


def test_fits_a_643_px_screen_with_the_buttons_in_view(app, monkeypatch):
    from napari_epicycle.ui_shell import _dialog_kit

    d = _dialog(app, monkeypatch, screen_h=643)
    d._slug_edit.setText("membrane_v2")
    d._init_run_model_rb.setChecked(True)      # a table page, the tallest
    _pump(app)
    assert d.height() + _dialog_kit.FRAME_ROOM <= 643, d.height()
    for btn in (d._create_activate_btn, d._create_only_btn, d._cancel_btn):
        assert btn.isVisible(), btn.text()
        top_left = btn.mapTo(d, btn.rect().topLeft())
        bottom_right = btn.mapTo(d, btn.rect().bottomRight())
        assert d.rect().contains(top_left), btn.text()
        assert d.rect().contains(bottom_right), btn.text()
    # the form scrolls between the title and the buttons
    assert d._scroll.verticalScrollBar().maximum() > 0
    assert d.help_btn.isVisible()
    # the Identity rows stand one under the other, never on top
    rows = [d._slug_edit, d._display_name_edit, d._target_combo,
            d._description_edit]
    tops = [w.mapTo(d._body, w.rect().topLeft()).y() for w in rows]
    bottoms = [w.mapTo(d._body, w.rect().bottomLeft()).y() for w in rows]
    for upper_bottom, lower_top in zip(bottoms, tops[1:]):
        assert upper_bottom < lower_top
    d.close()


def test_a_tall_screen_shows_the_whole_form_with_no_scroll_bar(
        app, monkeypatch):
    d = _dialog(app, monkeypatch, screen_h=1032)
    assert d._scroll.verticalScrollBar().maximum() == 0
    # the Scratch page is as tall as its own words, not the tables' pages
    page = d._init_stack.currentWidget()
    assert d._init_stack.height() <= page.sizeHint().height() + 2
    for rb in (d._init_run_model_rb, d._init_step3_rb):
        rb.setChecked(True)
        _pump(app)
        assert d._scroll.verticalScrollBar().maximum() == 0, rb.text()
    d.close()


def test_after_a_table_page_a_short_page_shrinks_the_window(app, monkeypatch):
    d = _dialog(app, monkeypatch, screen_h=1032)
    first = d.height()
    d._init_run_model_rb.setChecked(True)
    _pump(app)
    tall = d.height()
    assert tall > first
    for rb in (d._init_scratch_rb, d._init_pretrained_rb,
               d._init_browse_rb):
        rb.setChecked(True)
        _pump(app)
        assert d.height() < tall, rb.text()
        assert d._scroll.verticalScrollBar().maximum() == 0, rb.text()
        body = d._body.layout()
        spacer = body.itemAt(body.count() - 1)
        assert spacer.spacerItem() is not None
        assert spacer.geometry().height() <= 4, (rb.text(),
                                                 spacer.geometry().height())
    d.close()


def test_a_taken_handle_or_a_typed_one_adds_no_scroll_bar(app, monkeypatch):
    d = _dialog(app, monkeypatch, screen_h=1032)
    height = d.height()
    d._slug_edit.setText("Cell")        # taken: a warning + a suggestion
    _pump(app)
    assert d._slug_suggestion.isVisible()
    assert d.height() == height
    assert d._scroll.verticalScrollBar().maximum() == 0
    d._slug_edit.setText("membrane_v2")  # the preview's four lines
    _pump(app)
    assert d._preview_label.text().count("\n") == 3
    assert d.height() == height
    assert d._scroll.verticalScrollBar().maximum() == 0
    d.close()


def test_the_buttons_are_wider_than_their_words(app, monkeypatch):
    d = _dialog(app, monkeypatch, screen_h=643)
    for btn in (d._cancel_btn, d._create_only_btn, d._create_activate_btn,
                d._browse_btn):
        words = btn.fontMetrics().horizontalAdvance(btn.text())
        assert btn.sizeHint().width() > words, btn.text()
    for btn in (d._cancel_btn, d._create_only_btn, d._create_activate_btn):
        words = btn.fontMetrics().horizontalAdvance(btn.text())
        assert btn.width() > words, btn.text()
        assert btn.width() >= btn.sizeHint().width(), btn.text()
    d.close()


def test_the_first_run_hides_create_only_and_still_fits(app, monkeypatch):
    from napari_epicycle.ui_shell import _dialog_kit

    d = _dialog(app, monkeypatch, screen_h=643, existing_slugs=[],
                run_model_sources=[], step3_refined_sources=[],
                allow_create_only=False)
    assert d._create_only_btn.isHidden()
    assert not d._init_run_model_rb.isEnabled()
    assert not d._init_step3_rb.isEnabled()
    assert d.height() + _dialog_kit.FRAME_ROOM <= 643
    btn = d._create_activate_btn
    assert d.rect().contains(btn.mapTo(d, btn.rect().bottomRight()))
    d.close()


def test_the_choices_swap_the_page_through_one_bound_slot(app, monkeypatch):
    d = _dialog(app, monkeypatch)
    for page, rb in enumerate((d._init_scratch_rb, d._init_run_model_rb,
                               d._init_step3_rb, d._init_pretrained_rb,
                               d._init_browse_rb)):
        rb.setChecked(True)
        _pump(app, 1)
        assert d._init_stack.currentIndex() == page, rb.text()
        assert d._init_mode_group.id(rb) == page
    d.close()
