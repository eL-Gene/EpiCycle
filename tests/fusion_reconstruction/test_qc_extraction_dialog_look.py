"""The QC Extraction & Settings window wears the settings-dialog look.

Its group boxes take the shared rule (the dialog's ground, a hairline, the
amber title, no bold on what is inside), its fields the root input style,
its number fields show their longest value, its buttons the house styles.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

SRC = (Path(__file__).resolve().parents[2] / "napari_epicycle"
       / "fusion_reconstruction" / "qc_extraction_dialog.py")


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


def _dialog():
    from napari_epicycle.fusion_reconstruction.qc_extraction_dialog import (
        QCExtractionDialog,
    )
    manifest = {f"Group {i}": [f"feature_{i}_{j}" for j in range(4)]
                for i in range(3)}
    return QCExtractionDialog(
        None,
        feature_manifest=manifest,
        available_channels=[{"index": 0, "prefix": "ch0"},
                            {"index": 1, "prefix": "ch1"}],
        match_runs=[("run_b", "Run B")],
    )


def test_group_boxes_inputs_and_buttons_take_the_house_look(app):
    from qtpy.QtWidgets import (
        QAbstractSpinBox, QDialogButtonBox, QGroupBox, QLabel,
    )

    from napari_epicycle.ui_shell import theme

    d = _dialog()
    d.show()
    for _ in range(4):
        app.processEvents()
    sheet = d.styleSheet()
    # one sheet: the shared group rule, the root input style, the gold ticks
    assert theme.DIALOG_GROUP_STYLE in sheet
    assert theme.INPUT_STYLE in sheet
    assert theme.dialog_checkbox_style() in sheet
    assert "#1e1e2e" not in sheet

    groups = d.findChildren(QGroupBox)
    assert len(groups) == 5
    for g in groups:
        assert g.objectName() == theme.DIALOG_GROUP_OBJECT, g.title()
        # the title is bold (the box's own font) ...
        assert g.font().bold(), g.title()
    # ... and nothing inside a box inherits it: the help lines read normal
    for hint in (d.erosion_hint, d.radius_hint, d.exclude_border_hint,
                 d.invert_z_hint, d._qc_method_desc, d._cluster_algo_desc):
        assert not hint.font().bold(), hint.text()
        assert hint.styleSheet() == theme.PANEL_HELP_STYLE
    assert not d.exclude_border_cb.font().bold()
    form_labels = [w for w in groups[0].findChildren(QLabel)
                   if w.text() in ("Spacing:", "Erosion iters:")]
    assert form_labels and not any(w.font().bold() for w in form_labels)

    # every number field shows its longest value in full
    for sb in d.findChildren(QAbstractSpinBox):
        longest = max(sb.textFromValue(sb.minimum()),
                      sb.textFromValue(sb.maximum()), key=len)
        need = sb.fontMetrics().horizontalAdvance(longest) + \
            theme.SPIN_BUTTON_ROOM
        assert sb.width() >= need, (longest, sb.width(), need)
        assert sb.width() >= theme.SPIN_MIN_WIDTH
    assert d.spacing_z_sb.width() > 72          # the old cap cut "1.000"

    # the buttons: the dialog pair at the foot, the secondary style inside
    box = d.findChild(QDialogButtonBox)
    assert box.button(QDialogButtonBox.Ok).styleSheet() == \
        theme._DIALOG_BTN_CONFIRM
    assert box.button(QDialogButtonBox.Cancel).styleSheet() == \
        theme._DIALOG_BTN_CANCEL
    for btn in (d.spacing_auto_btn, d._select_all_btn, d._reset_defaults_btn):
        assert btn.styleSheet() == theme.SECONDARY_BTN_STYLE
        # never capped below its words
        assert btn.width() >= btn.fontMetrics().horizontalAdvance(btn.text())
    d.close()


def test_no_off_theme_field_colour_in_the_source():
    text = SRC.read_text(encoding="utf-8")
    assert "#1e1e2e" not in text
    assert "QGroupBox(" not in text      # every box through the theme helper


class _BigScreen:
    def availableGeometry(self):
        from qtpy.QtCore import QRect
        return QRect(0, 0, 1920, 1200)

    def geometry(self):
        return self.availableGeometry()


def test_at_its_minimum_width_the_form_is_never_cut(app, monkeypatch):
    """The window cannot be made narrower than its form: at the minimum the
    body's right edge, and every input, is inside the scroll viewport (the
    old 480 px minimum cut a ~600 px body off with no scroll bar)."""
    from qtpy.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox

    from napari_epicycle.fusion_reconstruction.qc_extraction_dialog import (
        QCExtractionDialog,
    )

    monkeypatch.setattr(QCExtractionDialog, "screen", lambda self: _BigScreen())
    d = _dialog()
    d.show()
    for _ in range(4):
        app.processEvents()
    assert d.minimumWidth() >= d._body.minimumSizeHint().width()
    d.resize(1, d.height())              # the user drags it as narrow as it goes
    for _ in range(4):
        app.processEvents()
    assert d.width() == d.minimumWidth()
    viewport = d._scroll.viewport()
    right = d._body.mapTo(viewport, d._body.rect().topRight()).x()
    assert right <= viewport.width(), (right, viewport.width())
    for w in d._body.findChildren((QAbstractSpinBox, QComboBox, QCheckBox)):
        if w.isVisibleTo(d):
            x = w.mapTo(viewport, w.rect().topRight()).x()
            assert x <= viewport.width(), (type(w).__name__, x)
    d.close()


def test_the_dialog_look_takes_each_steps_accent():
    """The same look in another step's accent: Step 1's teal everywhere the
    amber was (group title, ticks, focus ring), and no amber left."""
    from napari_epicycle.ui_shell import theme

    teal = theme.settings_dialog_style("#5ba4cf")
    assert "#5ba4cf" in teal
    assert "91,164,207" in teal                   # the dimmed tick, the ring
    for amber in ("#d4a843", "212, 168, 67", "212,168,67"):
        assert amber not in teal, amber
    # Step 3's dialogs stay amber, and the default is amber
    assert theme.settings_dialog_style() == theme.settings_dialog_style(
        theme.AMBER)
    assert "#d4a843" in theme.settings_dialog_style()


def test_a_group_title_cuts_the_hairline_and_lines_up_with_the_rows():
    """The title is painted on the dialog's ground (the line stops either
    side of the words) and its words start where the box's rows start."""
    from napari_epicycle.ui_shell import theme

    rule = theme.dialog_group_style()
    title = rule.split("::title {", 1)[1].split("}", 1)[0]
    assert f"background: {theme.DIALOG_GROUND};" in title
    left = int(title.split("left:", 1)[1].split("px", 1)[0])
    pad = int(title.split("padding: 0", 1)[1].split("px", 1)[0])
    assert left + pad == theme.DIALOG_GROUP_CONTENT_X


@pytest.mark.parametrize("name", ["_DIALOG_BTN_CONFIRM",
                                  "_DIALOG_BTN_CONFIRM_GREEN"])
def test_a_disabled_confirm_button_looks_disabled(app, name):
    """The dialog family's confirm button has ONE greyed look (the one Model
    details added), so a disabled Create Run / OK never reads as live."""
    from qtpy.QtWidgets import QPushButton
    from napari_epicycle.ui_shell import theme

    sheet = getattr(theme, name)
    assert sheet.rstrip().endswith(theme.DIALOG_BTN_DISABLED)

    def _shot(enabled):
        btn = QPushButton("Create Run")
        btn.setStyleSheet(sheet)
        btn.resize(120, 32)
        btn.setEnabled(enabled)
        img = btn.grab().toImage()
        btn.deleteLater()
        # the ground colour in from the corner (inside the border)
        return img.pixelColor(img.width() // 2, 4).name()

    assert _shot(True) != _shot(False)
