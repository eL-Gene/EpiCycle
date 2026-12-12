"""Step 2's two import windows -- Import Pairs from Another Run and Import
External Pairs -- and their questions wear the settings-dialog look.

The windows take the family sheet in Step 2's accent, their boxes the shared
group rule, their buttons the house styles, each showing its whole word; no
symbol glyph sits on their screens (a warning is an icon beside words);
their dropdown lists are painted; their title row sits above the scrolling
form and their Cancel / Import below it, so on a screen 643 px tall the
whole window, the buttons included, is on the screen.  Qt-backed
(offscreen).
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

FRAME_ROOM = 40

RUNS = [
    {"run_id": "cell", "display_name": "Cell", "target": "membrane",
     "backend": "cellpose", "lateral_round_count": 1,
     "axial_round_count": 0, "archived": False, "is_active": False,
     "last_activity_iso": "2026-11-20T10:00:00Z"},
    {"run_id": "nuclei", "display_name": "Nuclei", "lateral_round_count": 0,
     "axial_round_count": 0, "archived": False, "is_active": True},
]


def _rounds(_run_id):
    return [{"round_id": "round_00", "bucket": "lateral", "round_idx": 0,
             "pair_count": 2}]


def _pairs(_run_id, _bucket, _round_idx):
    return [{"label": f"WholeScale_patch_10_XY_z00{i}", "img_path": "x.tif",
             "mask_path": "x_mask.tif", "status": "committed",
             "size_bytes": 675_000} for i in (1, 2)]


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


def _pump(app, n=6):
    for _ in range(n):
        app.processEvents()


class _Screen:
    def __init__(self, height, width=1280):
        self._h, self._w = height, width

    def availableGeometry(self):
        from qtpy.QtCore import QRect
        return QRect(0, 0, self._w, self._h)

    def geometry(self):
        return self.availableGeometry()


#: every parent made, held for the module's life
_HOSTS = []


def _host(height, width=1280):
    from qtpy.QtWidgets import QWidget

    class _Host(QWidget):
        def screen(self):
            return _Screen(height, width)
    host = _Host()
    # kept alive: a parent only a temporary held would be deleted at
    # once, and the window with it
    _HOSTS.append(host)
    return host


def _pairs_dialog(app, height=1400):
    from napari_epicycle.hitl_training_annotation._import_pairs_dialog import (
        ImportPairsDialog,
    )
    d = ImportPairsDialog(
        active_run_id="nuclei", run_summaries=RUNS,
        list_run_rounds_callback=_rounds, list_source_pairs_callback=_pairs,
        parent=_host(height))
    d.show()
    _pump(app)
    return d


def _external_dialog(app, height=1400):
    from napari_epicycle.hitl_training_annotation._import_external_pairs_dialog import (  # noqa: E501
        ImportExternalPairsDialog,
    )
    d = ImportExternalPairsDialog(active_run_id="nuclei",
                                  active_display_name="Nuclei",
                                  parent=_host(height))
    d.show()
    _pump(app)
    return d


def _is_glyph(ch: str) -> bool:
    cp = ord(ch)
    return (0x2190 <= cp <= 0x23FF or 0x2600 <= cp <= 0x27BF
            or 0x25A0 <= cp <= 0x25FF
            or 0x2B00 <= cp <= 0x2BFF or cp == 0xFE0F
            or 0x1F000 <= cp <= 0x1FAFF)


def _screen_strings(d):
    from qtpy.QtWidgets import (
        QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit, QWidget,
    )
    out = [d.windowTitle()]
    for w in d.findChildren(QWidget):
        out.append(w.toolTip())
        if isinstance(w, (QLabel, QAbstractButton)):
            out.append(w.text())
        if isinstance(w, QGroupBox):
            out.append(w.title())
        if isinstance(w, QLineEdit):
            out.append(w.placeholderText())
        if isinstance(w, QComboBox):
            out.extend(w.itemText(i) for i in range(w.count()))
    return out


def _no_glyph(d):
    bad = sorted({s for s in _screen_strings(d)
                  if any(_is_glyph(c) for c in s)})
    assert not bad, bad


def _button_shows_its_word(btn):
    from qtpy.QtWidgets import QStyle, QStyleOptionButton
    opt = QStyleOptionButton()
    btn.initStyleOption(opt)
    rect = btn.style().subElementRect(QStyle.SE_PushButtonContents, opt, btn)
    return btn.fontMetrics().horizontalAdvance(btn.text()) <= rect.width()


def _inside(widget, window):
    top_left = widget.mapTo(window, widget.rect().topLeft())
    bottom_right = widget.mapTo(window, widget.rect().bottomRight())
    return (window.rect().contains(top_left)
            and window.rect().contains(bottom_right))


def _check_family(d):
    from qtpy.QtWidgets import QGroupBox
    from napari_epicycle.ui_shell import theme
    assert theme.dialog_window_sheet(theme.STEP2_ACCENT) in d.styleSheet()
    groups = d.findChildren(QGroupBox)
    assert groups
    assert {g.objectName() for g in groups} == {theme.DIALOG_GROUP_OBJECT}
    assert d._pair_list.styleSheet() == theme.list_style(theme.STEP2_ACCENT)
    assert d._import_btn.styleSheet() == theme._DIALOG_BTN_CONFIRM
    assert d._cancel_btn.styleSheet() == theme._DIALOG_BTN_CANCEL


def _check_scroll_frame(d):
    """The title row sits above the scrolling form, the buttons below it."""
    scroll = d._body_scroll
    assert not scroll.isAncestorOf(d.help_btn)
    assert not scroll.isAncestorOf(d._import_btn)
    top = scroll.mapTo(d, scroll.rect().topLeft()).y()
    assert d.help_btn.mapTo(d, d.help_btn.rect().bottomLeft()).y() < top
    bottom = scroll.mapTo(d, scroll.rect().bottomLeft()).y()
    assert d._import_btn.mapTo(d, d._import_btn.rect().topLeft()).y() > bottom


def _check_popups_painted(d):
    from qtpy.QtGui import QPalette
    from qtpy.QtWidgets import QComboBox, QWidget
    from napari_epicycle.ui_shell import theme
    assert theme.dialog_popup_style(theme.STEP2_ACCENT) in d.styleSheet()
    for combo in d.findChildren(QComboBox):
        view = combo.view()
        view.ensurePolished()
        view.viewport().ensurePolished()
        for role in (QPalette.Window, QPalette.Base):
            assert view.viewport().palette().color(role).alpha() == 255
    # a selector-less rule on a widget with children reaches them all
    for w in d.findChildren(QWidget):
        sheet = w.styleSheet().strip()
        if sheet and w.findChildren(QWidget):
            assert "{" in sheet, (type(w).__name__, w.objectName(), sheet)


# ---------------------------------------------------------------------------
# Import Pairs from Another Run
# ---------------------------------------------------------------------------

def test_import_pairs_takes_the_family_look(app):
    from napari_epicycle.ui_shell import theme
    d = _pairs_dialog(app)
    _check_family(d)
    _check_scroll_frame(d)
    _check_popups_painted(d)
    _no_glyph(d)
    for btn in (d._select_all_btn, d._select_none_btn):
        assert btn.styleSheet() == theme.SECONDARY_BTN_STYLE
    for btn in (d._select_all_btn, d._select_none_btn, d._import_btn,
                d._cancel_btn):
        assert _button_shows_its_word(btn), btn.text()
    d.close()


def test_import_pairs_source_line_reads_a_local_day(app):
    from napari_epicycle.hitl_training_annotation import (
        _import_pairs_dialog as m,
    )
    from napari_epicycle.ui_shell._dialog_kit import local_day
    d = _pairs_dialog(app)
    text = d._source_run_info.full_text()
    assert text.endswith(
        "last activity: " + local_day("2026-11-20T10:00:00Z")), text
    # a run with no recorded time reads "not recorded"
    d._source_run_combo.setCurrentIndex(
        d._source_run_combo.findData("cell"))
    runs = [dict(r) for r in RUNS]
    runs[0]["last_activity_iso"] = ""
    d._run_summaries = runs
    d._on_source_run_changed(d._source_run_combo.currentIndex())
    assert d._source_run_info.full_text().endswith(
        "last activity: " + m.NOT_RECORDED)
    d.close()


def test_import_pairs_fits_a_643_px_screen(app):
    d = _pairs_dialog(app, height=643)
    assert d.height() + FRAME_ROOM <= 643, d.height()
    for btn in (d._import_btn, d._cancel_btn):
        assert btn.isVisible() and _inside(btn, d), btn.text()
    assert d._body_scroll.verticalScrollBar().maximum() > 0
    d.close()


def test_the_cross_view_question_takes_the_family_look(app, monkeypatch):
    from qtpy.QtWidgets import QDialog
    from napari_epicycle.ui_shell import theme

    d = _pairs_dialog(app)
    seen = []

    def fake_exec(self):
        buttons = list(self._box_buttons)
        seen.append((self.styleSheet(), _screen_strings(self),
                     [b.text() for b in buttons],
                     [b.styleSheet() for b in buttons],
                     [b.isDefault() for b in buttons]))
        return QDialog.Rejected
    monkeypatch.setattr(QDialog, "exec_", fake_exec, raising=False)
    monkeypatch.setattr(QDialog, "exec", fake_exec, raising=False)
    assert d._confirm_cross_bucket("lateral", "axial") is False
    sheet, strings, words, styles, default = seen[0]
    assert theme.dialog_window_sheet(theme.STEP2_ACCENT) in sheet
    assert "Cross-bucket import — are you sure?" in strings
    assert not [s for s in strings if any(_is_glyph(c) for c in s)]
    assert words == ["Cancel", "Proceed anyway"]
    assert styles[1] == theme._DIALOG_BTN_CONFIRM_RED
    assert default == [True, False]
    d.close()


# ---------------------------------------------------------------------------
# Import External Pairs
# ---------------------------------------------------------------------------

def test_import_external_takes_the_family_look(app):
    from napari_epicycle.ui_shell import theme
    d = _external_dialog(app)
    _check_family(d)
    _check_scroll_frame(d)
    _check_popups_painted(d)
    _no_glyph(d)
    assert d._folder_label.styleSheet() == theme.DIALOG_PATH_STYLE
    for btn in (d._browse_btn, d._auto_btn, d._select_all_btn,
                d._select_none_btn):
        assert btn.styleSheet() == theme.SECONDARY_BTN_STYLE, btn.text()
    assert d._browse_btn.text() == "Browse..."
    assert not d._browse_btn.icon().isNull()
    for btn in (d._browse_btn, d._auto_btn, d._select_all_btn,
                d._select_none_btn, d._import_btn, d._cancel_btn):
        assert _button_shows_its_word(btn), btn.text()
    d.close()


def test_import_external_warnings_are_an_icon_beside_words(app, tmp_path):
    import numpy as np
    tifffile = pytest.importorskip("tifffile")
    for i in range(2):
        tifffile.imwrite(tmp_path / f"c{i}_img.tif",
                         np.zeros((32, 32, 2), np.uint8))
        tifffile.imwrite(tmp_path / f"c{i}_mask.tif",
                         np.zeros((32, 32), np.uint16))
    d = _external_dialog(app)
    d._current_folder = str(tmp_path)
    d._folder_label.set_full_text(str(tmp_path))
    # the same suffix twice: a warning with its icon, no glyph
    d._mask_suffix_edit.setText("_img.tif")
    d._rescan_pairs()
    _pump(app)
    assert d._preview_status.text() == "Image + mask suffixes must differ."
    assert d._status_icon.isVisible()
    pm = d._status_icon.pixmap()
    assert pm is not None and not pm.isNull()
    _no_glyph(d)
    # a 2D-looking (H, W, C) source with "Channels first": the axis check
    # shows on its own line with an icon
    d._mask_suffix_edit.setText("_mask.tif")
    d._rescan_pairs()
    _pump(app)
    assert d._pair_list.count() == 2
    assert d._axis_warning.isVisible() and d._axis_warning.text()
    assert d._axis_icon.isVisible()
    assert d._check_axis_consistency(str(tmp_path / "c0_img.tif")) == \
        d._axis_warning.text()
    _no_glyph(d)
    d.close()


def test_import_external_fits_a_643_px_screen(app):
    d = _external_dialog(app, height=643)
    assert d.height() + FRAME_ROOM <= 643, d.height()
    for btn in (d._import_btn, d._cancel_btn):
        assert btn.isVisible() and _inside(btn, d), btn.text()
    assert d._body_scroll.verticalScrollBar().maximum() > 0
    d.close()


def test_the_orientation_question_takes_the_family_look(app, monkeypatch):
    from qtpy.QtWidgets import QDialog
    from napari_epicycle.ui_shell import theme

    d = _external_dialog(app)
    seen = []

    def fake_exec(self):
        buttons = list(self._box_buttons)
        seen.append((self.windowTitle(), _screen_strings(self),
                     [b.text() for b in buttons],
                     [b.isDefault() for b in buttons], self.styleSheet()))
        return QDialog.Accepted
    monkeypatch.setattr(QDialog, "exec_", fake_exec, raising=False)
    monkeypatch.setattr(QDialog, "exec", fake_exec, raising=False)
    assert d._confirm_orientation("lateral", 3) is True
    title, strings, words, default, sheet = seen[0]
    assert title == "Confirm Orientation"
    assert theme.dialog_window_sheet(theme.STEP2_ACCENT) in sheet
    assert not [s for s in strings if any(_is_glyph(c) for c in s)]
    assert words == ["Cancel", "Confirm — these are XY slices"]
    assert default == [True, False]
    d.close()
