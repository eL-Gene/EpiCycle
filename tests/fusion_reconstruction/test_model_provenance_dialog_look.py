"""The Model details window wears the settings-dialog look.

Its sections are the shared group boxes (the dialog's ground, a hairline,
the amber title cut out of the line, no bold on what is inside), its notes
box the house field look, its buttons the dialog pair, its lines the
house help style; the file holds no colour of its own.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

SRC = (Path(__file__).resolve().parents[2] / "napari_epicycle"
       / "fusion_reconstruction" / "_model_provenance_dialog.py")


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


def _pump(app, n=6):
    for _ in range(n):
        app.processEvents()


def _dialog(app, block=None, **kw):
    from qtpy.QtWidgets import QWidget

    from napari_epicycle.fusion_reconstruction import _step3_pr_text as PT
    from napari_epicycle.fusion_reconstruction._model_provenance_dialog \
        import ModelProvenanceDialog
    from tests.fusion_reconstruction.test_model_provenance_dialog import (
        sample_block,
    )
    host = QWidget()
    dlg = ModelProvenanceDialog(
        host, sample_block() if block is None else block,
        title=PT.PROV_TITLE.format(patch="p01.tif"), texts=PT.DIALOG_TEXTS,
        on_save=lambda notes: True, **kw)
    dlg.show()
    _pump(app)
    return host, dlg


def test_sections_notes_and_buttons_take_the_house_look(app):
    from qtpy.QtWidgets import QGroupBox, QLabel

    from napari_epicycle.ui_shell import theme

    host, d = _dialog(app)
    try:
        sheet = d.styleSheet()
        assert theme.DIALOG_GROUP_STYLE in sheet       # the amber rule
        assert theme.INPUT_STYLE in sheet
        assert theme.dialog_text_area_style() in sheet
        groups = d.findChildren(QGroupBox)
        # the two views, a foreign view, the record's own keys, the notes
        assert len(groups) >= 4
        for g in groups:
            assert g.objectName() == theme.DIALOG_GROUP_OBJECT, g.title()
            assert g.font().bold(), g.title()          # the title only ...
            for lb in g.findChildren(QLabel):          # ... never inside
                assert not lb.font().bold(), lb.text()
        assert d.notes_group in groups
        assert d.notes_edit.parent() is d.notes_group
        assert d.title_label.styleSheet() == theme.DIALOG_TITLE_STYLE
        assert d.close_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
        # the family's confirm, which carries the greyed look itself
        assert d.save_btn.styleSheet() == theme._DIALOG_BTN_CONFIRM
        assert theme.DIALOG_BTN_DISABLED in d.save_btn.styleSheet()
        assert d.reason_label.styleSheet() == theme.PANEL_HELP_STYLE
        m = d.layout().contentsMargins()
        assert (m.left(), m.top(), m.right(), m.bottom()) == \
            theme.DIALOG_MARGINS
        assert d.layout().spacing() == theme.DIALOG_SPACING
    finally:
        d.close()
        host.deleteLater()
        _pump(app)


def test_the_listing_wrappers_show_the_dialogs_ground(app):
    """napari's ``QWidget`` rule paints a bare wrapper blue-grey on the
    dialog's ground; every wrapper of the listing is named so it does not."""
    from napari_epicycle.ui_shell import theme

    host, d = _dialog(app)
    try:
        assert d.scroll.viewport().objectName() == theme.DIALOG_WRAP_OBJECT
        assert d.scroll.widget().objectName() == theme.DIALOG_WRAP_OBJECT
    finally:
        d.close()
        host.deleteLater()
        _pump(app)


def test_a_group_title_is_cut_out_of_the_hairline(app):
    """The window's boxes carry the rule whose title is painted on the
    dialog's ground (the line stops either side of the words), in amber."""
    from qtpy.QtWidgets import QGroupBox

    from napari_epicycle.ui_shell import theme

    host, d = _dialog(app)
    try:
        rule = theme.dialog_group_style()
        assert rule in d.styleSheet()
        title = rule.split("::title {", 1)[1].split("}", 1)[0]
        assert f"background: {theme.DIALOG_GROUND};" in title
        assert theme.AMBER in title
        for g in d.findChildren(QGroupBox):
            assert g.objectName() == theme.DIALOG_GROUP_OBJECT
    finally:
        d.close()
        host.deleteLater()
        _pump(app)


def test_no_colour_of_its_own_in_the_source():
    text = SRC.read_text(encoding="utf-8")
    assert not re.search(r"#[0-9a-fA-F]{3,6}\b", text), "a hand colour"
    assert "rgba(" not in text
    assert "QGroupBox(" not in text      # every box through the theme helper
    assert "_DIALOG_STYLE " not in text and "_DIALOG_STYLE)" not in text


def test_the_notes_box_takes_the_field_look_in_amber(app):
    """The notes box is drawn by the window's multi-line field rule: the
    house field look with the amber focus ring (the rule follows a step's
    accent; another step's would carry no amber)."""
    from napari_epicycle.ui_shell import theme

    host, d = _dialog(app)
    try:
        area = theme.dialog_text_area_style()
        assert area in d.styleSheet()
        assert "212,168,67" in area.replace(" ", "")
        assert d.notes_edit.styleSheet() == ""        # nothing of its own
        teal = theme.dialog_text_area_style("#5ba4cf")
        assert "91,164,207" in teal.replace(" ", "")
        assert "212,168,67" not in teal.replace(" ", "")
    finally:
        d.close()
        host.deleteLater()
        _pump(app)
