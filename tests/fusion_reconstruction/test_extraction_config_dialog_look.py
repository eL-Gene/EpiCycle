"""The Configure per-orientation extraction window wears the settings-dialog
look: one group box per orientation under the shared group rule, the root
input style, the gold ticks, number fields that show their longest value,
the dialog button pair, and one label column per orientation."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

SRC = (Path(__file__).resolve().parents[2] / "napari_epicycle"
       / "fusion_reconstruction" / "extraction_config_dialog.py")


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    attr = Qt.ApplicationAttribute.AA_UseStyleSheetPropagationInWidgetStyles
    before = QApplication.testAttribute(attr)
    QApplication.setAttribute(attr, True)
    yield app
    QApplication.setAttribute(attr, before)


def test_columns_fields_and_buttons_take_the_house_look(app):
    from qtpy.QtWidgets import QCheckBox, QGroupBox, QLabel, QSpinBox

    from napari_epicycle.fusion_reconstruction.extraction_config_dialog import (
        ExtractionConfigDialog,
    )
    from napari_epicycle.ui_shell import theme

    d = ExtractionConfigDialog(None)
    d.show()
    for _ in range(4):
        app.processEvents()
    sheet = d.styleSheet()
    assert theme.DIALOG_GROUP_STYLE in sheet
    assert theme.INPUT_STYLE in sheet
    assert theme.dialog_checkbox_style() in sheet
    assert "#1e1e2e" not in sheet

    # one box per orientation, its name the box's title (words unchanged)
    groups = d.findChildren(QGroupBox)
    assert sorted(g.title() for g in groups) == \
        ["Axial (XZ + YZ)", "Lateral (XY)"]
    for g in groups:
        assert g.objectName() == theme.DIALOG_GROUP_OBJECT
        assert g.font().bold()
        for label in g.findChildren(QLabel):
            if label.text() in ("Edge buffer:", "Min region size (px):"):
                assert not label.font().bold(), label.text()

    for orientation in ("lateral", "axial"):
        widgets = d._widgets[orientation]
        # every field of the column starts at the same left edge
        lefts = {w.mapTo(d, w.rect().topLeft()).x()
                 for w in widgets.values()}
        assert len(lefts) == 1, (orientation, lefts)
        for key, w in widgets.items():
            if isinstance(w, QSpinBox):
                longest = max(w.textFromValue(w.minimum()),
                              w.textFromValue(w.maximum()), key=len)
                need = w.fontMetrics().horizontalAdvance(longest) + \
                    theme.SPIN_BUTTON_ROOM
                assert w.width() >= need, (key, w.width(), need)
            else:
                assert isinstance(w, QCheckBox)

    assert d._save_btn.styleSheet() == theme._DIALOG_BTN_CONFIRM
    assert d._cancel_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
    assert d._reset_btn.styleSheet() == theme.SECONDARY_BTN_STYLE
    d.close()


def test_no_off_theme_field_colour_in_the_source():
    text = SRC.read_text(encoding="utf-8")
    assert "#1e1e2e" not in text
    assert "QGroupBox(" not in text
