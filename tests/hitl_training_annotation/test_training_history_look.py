"""The Training History window wears the settings-dialog look in Step 2's
accent and fits a short screen.

Its sheet is the family's launched-window sheet in the Step 2 accent; the
Lateral and Axial boxes are the shared group boxes; the file holds no colour
of its own and no glyph reaches the screen; the title row stays above the
scrolling form and the buttons below it, and on a 643 px screen the whole
window (with its frame) fits.  A click on a round shows it as labelled rows:
the finish time in local time, a missing fact "not recorded", the manifest's
path with a Copy path button.  The window deletes itself on close, and its
in-window title follows a reused window's run.  Qt-backed (offscreen).
"""
from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

SRC = (Path(__file__).resolve().parents[2] / "napari_epicycle"
       / "hitl_training_annotation" / "_training_history_dialog.py")

FINISHED = "2026-09-18T10:12:40+00:00"
MANIFEST = "C:/ws/artifacts/step2/runs/Cell/lateral/round_01/model/manifest.json"


def _entries():
    from napari_epicycle.hitl_training_annotation._training_history import (
        RoundHistoryEntry,
    )
    lat = [
        RoundHistoryEntry(bucket="lateral", round_idx=0, init_mode="pretrained",
                          init_path="cyto3", channels_used=["2: membrane"],
                          n_train_pairs=7, n_epochs=500,
                          cellpose_version="3.1.1.2",
                          finished_at="2026-09-17T08:06:18+00:00",
                          duration_seconds=978.0,
                          weights_filename="Cell_lateral_round_00",
                          manifest_path=MANIFEST.replace("01", "00")),
        RoundHistoryEntry(bucket="lateral", round_idx=1, init_mode="inherited",
                          init_path="C:/ws/round_00/model/Cell_lateral_round_00",
                          channels_used=["2: membrane", "1: nuclei"],
                          n_train_pairs=13, n_epochs=500,
                          finished_at=FINISHED, duration_seconds=1402.5,
                          weights_filename="Cell_lateral_round_01",
                          manifest_path=MANIFEST),   # no Cellpose version
    ]
    ax = [
        RoundHistoryEntry(bucket="axial", round_idx=0, init_mode="scratch",
                          n_train_pairs=4, n_epochs=500,
                          manifest_path=MANIFEST.replace("lateral", "axial")),
    ]
    return {"lateral": lat, "axial": ax}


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


def _host(screen_h):
    """A parent whose screen has *screen_h* px of room (a window sizes
    itself for its parent's screen)."""
    from qtpy.QtWidgets import QWidget

    class _Host(QWidget):
        def screen(self):
            return _Screen(screen_h)
    return _Host()


def _pump(app, n=6):
    for _ in range(n):
        app.processEvents()


@pytest.fixture
def opened(app, monkeypatch):
    """``make(screen_h=1400, history=None, **kw)`` -> a shown window."""
    from napari_epicycle.hitl_training_annotation import (
        _training_history_dialog as THD,
    )
    made = []

    def make(screen_h=1400, history=None, **kw):
        data = _entries() if history is None else history
        monkeypatch.setattr(THD, "read_full_history",
                            lambda ws, rid: data)
        host = _host(screen_h)
        kw.setdefault("active_bucket_callback", lambda: "lateral")
        d = THD.TrainingHistoryDialog(workspace="C:/ws", run_id="Cell",
                                      display_name="Cell", parent=host, **kw)
        d.show()
        _pump(app)
        made.append((host, d))
        return d

    yield make
    for host, d in made:
        try:
            d.close()
        except RuntimeError:
            pass
        host.deleteLater()
    _pump(app)


# -- the look ------------------------------------------------------------------

def test_the_sheet_and_the_groups_are_the_familys(opened):
    from qtpy.QtWidgets import QGroupBox, QLabel

    from napari_epicycle.ui_shell import theme

    d = opened()
    assert d.styleSheet() == theme.dialog_window_sheet(theme.STEP2_ACCENT)
    groups = d.findChildren(QGroupBox)
    assert [g.title() for g in groups] == ["Lateral", "Axial"]
    for g in groups:
        assert g.objectName() == theme.DIALOG_GROUP_OBJECT, g.title()
    assert {d._lateral_group, d._axial_group} == set(groups)
    inside = [w for g in groups for w in g.findChildren(QLabel)]
    assert inside
    bold = [w.text() for w in inside if w.font().bold()]
    assert not bold, bold
    assert d._title_label.styleSheet() == theme.DIALOG_TITLE_STYLE
    assert d._subtitle.styleSheet() == theme.PANEL_HELP_STYLE


def test_no_literal_colour_no_old_sheet_no_lambda_slot_in_the_source():
    text = SRC.read_text(encoding="utf-8")
    hexes = re.findall(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?(?:[0-9a-fA-F]{2})?"
                       r"(?![0-9A-Za-z_])", text)
    assert not hexes, hexes
    assert not re.search(r"rgba?\(", text)
    assert "QGroupBox(" not in text       # every box through the theme helper
    assert "DIALOG_FORM_STYLE" not in text
    assert not re.search(r"\.connect\(\s*lambda", text)


def _is_glyph(ch: str) -> bool:
    """A symbol glyph or emoji: arrows, math operators, technical symbols,
    the geometric shapes, the symbol and dingbat blocks, the emoji planes."""
    cp = ord(ch)
    return (0x2190 <= cp <= 0x23FF or 0x25A0 <= cp <= 0x27BF
            or 0x2B00 <= cp <= 0x2BFF or cp == 0xFE0F
            or 0x1F000 <= cp <= 0x1FAFF)


def _screen_strings(d):
    from qtpy.QtWidgets import QAbstractButton, QGroupBox, QLabel, QWidget
    out = [d.windowTitle()]
    for w in d.findChildren(QWidget):
        out.append(w.toolTip())
        if isinstance(w, (QLabel, QAbstractButton)):
            out.append(w.text())
        if isinstance(w, QGroupBox):
            out.append(w.title())
    return out


def test_no_glyph_on_screen(opened, app):
    from napari_epicycle.hitl_training_annotation._training_history_dialog \
        import round_tooltip

    d = opened()
    strings = _screen_strings(d)
    d._on_round_clicked("lateral", 0)
    d._on_round_clicked("axial", 0)        # the shown-only note
    _pump(app)
    strings += _screen_strings(d)
    strings += [round_tooltip(e) for b in _entries().values() for e in b]
    bad = sorted({s for s in strings if any(_is_glyph(c) for c in s)})
    assert not bad, bad
    for glyph in ("●", "⚠", "↺"):
        assert not any(glyph in s for s in strings), glyph


def test_the_buttons_wear_the_house_styles_and_show_their_words(opened):
    from qtpy.QtWidgets import QStyle, QStyleOptionButton

    from napari_epicycle.ui_shell import theme

    d = opened()
    assert d._refresh_btn.styleSheet() == theme.SECONDARY_BTN_STYLE
    assert d._close_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
    assert (d._refresh_btn.text(), d._close_btn.text()) == ("Refresh", "Close")
    for btn in (d._refresh_btn, d._close_btn):
        opt = QStyleOptionButton()
        btn.initStyleOption(opt)
        rect = btn.style().subElementRect(
            QStyle.SubElement.SE_PushButtonContents, opt, btn)
        assert btn.fontMetrics().horizontalAdvance(btn.text()) <= rect.width()


# -- the size ------------------------------------------------------------------

def test_fits_a_643_px_screen_with_the_buttons_in_view(opened, app):
    from qtpy.QtCore import QPoint

    from napari_epicycle.ui_shell._dialog_kit import FRAME_ROOM

    d = opened(screen_h=643)
    _pump(app)
    assert d.height() + FRAME_ROOM <= 643, d.height()
    for btn in (d._refresh_btn, d._close_btn):
        assert btn.isVisible()
        top_left = btn.mapTo(d, btn.rect().topLeft())
        bottom_right = btn.mapTo(d, btn.rect().bottomRight())
        assert d.rect().contains(top_left) and d.rect().contains(bottom_right)
    # the title row is fixed above the form, the form scrolls
    title_bottom = d._title_label.mapTo(
        d, QPoint(0, d._title_label.height())).y()
    assert title_bottom <= d._scroll.mapTo(d, QPoint(0, 0)).y()
    assert d._scroll.verticalScrollBar().maximum() > 0
    # no fixed 440 px floor, and the width comes from the content
    assert d.minimumHeight() < 440
    assert d.minimumWidth() < 640


def test_a_tall_screen_shows_everything_with_no_scrolling(opened, app):
    d = opened(screen_h=1400)
    _pump(app)
    assert d._scroll.verticalScrollBar().maximum() == 0
    assert d.height() <= 1400


# -- what a click shows ----------------------------------------------------------

def _local(stamp):
    return datetime.fromisoformat(stamp).astimezone().strftime("%Y-%m-%d %H:%M")


def test_a_box_shows_its_latest_round_before_any_click(opened):
    d = opened()
    rows = dict(d._lateral_detail.rows())
    assert rows["Round"] == "01 (latest)"
    assert d._lateral_timeline.selected() == 1
    assert "latest round" in d._lateral_detail.hint_label.text().lower()


def test_a_click_shows_labelled_rows_in_local_time(opened, app):
    from qtpy.QtWidgets import QLabel

    from napari_epicycle.ui_shell import theme

    applied = []
    d = opened(use_config_callback=applied.append)
    d._on_round_clicked("lateral", 1)
    _pump(app)
    rows = dict(d._lateral_detail.rows())
    assert rows["Round"] == "01 (latest)"
    assert rows["Started from"] == "Continued from Cell_lateral_round_00"
    assert rows["Channels"] == "2: membrane · 1: nuclei"
    assert rows["Pairs"] == "13"
    assert rows["Epochs"] == "500"
    assert rows["Finished"] == _local(FINISHED)
    assert rows["Duration"] == "23 min 22 s"
    assert rows["Cellpose"] is None
    assert rows["Manifest"] == MANIFEST
    # the blank reads "not recorded" in its own style; a key in the row
    # label style, a value in the dialog's
    labels = d._lateral_detail.findChildren(QLabel)
    blank = [w for w in labels if w.text() == "not recorded"]
    assert blank and all(
        w.styleSheet() == theme.DIALOG_NOT_RECORDED_STYLE for w in blank)
    keys = [w for w in labels if w.text() == "Finished"]
    assert keys and keys[0].styleSheet() == theme.PANEL_ROW_LABEL_STYLE
    shown = [w for w in labels if w.text() == _local(FINISHED)]
    assert shown and shown[0].styleSheet() == theme.DIALOG_LABEL_STYLE
    # the view you train: the round's settings are handed on, no note
    assert [e.round_idx for e in applied] == [1]
    assert d._lateral_detail.note.isHidden()


def test_a_click_in_the_other_view_only_shows_the_round(opened, app):
    applied = []
    d = opened(use_config_callback=applied.append)
    d._on_round_clicked("axial", 0)
    _pump(app)
    assert applied == []
    assert not d._axial_detail.note.isHidden()
    assert "lateral" in d._axial_detail.note.text()
    rows = dict(d._axial_detail.rows())
    assert rows["Started from"] == "Scratch (no starting model)"
    assert rows["Finished"] is None


def test_copy_path_puts_the_manifest_path_on_the_clipboard(opened, app):
    from qtpy.QtWidgets import QApplication

    d = opened()
    d._on_round_clicked("lateral", 1)
    _pump(app)
    pv = d._lateral_detail.path_value
    assert pv is not None and pv.copy_btn.text() == "Copy path"
    QApplication.clipboard().setText("")
    pv.copy_btn.click()
    assert QApplication.clipboard().text() == MANIFEST


def test_an_empty_view_says_no_rounds_yet(opened):
    d = opened(history={"lateral": [], "axial": []})
    assert d._lateral_detail.hint_label.text() == "(no rounds yet)"
    assert d._lateral_detail.rows() == []
    assert d._lateral_timeline.isHidden()


# -- lifecycle -----------------------------------------------------------------

def test_the_window_deletes_itself_on_close(opened):
    from qtpy.QtCore import Qt

    d = opened()
    assert d.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)


def test_a_reused_window_follows_its_new_run(opened, app):
    """The controller reuses an open window for another run: it sets the
    run and the frame title, then refreshes.  The in-window title follows,
    and each box shows the new run's latest round."""
    d = opened()
    d._on_round_clicked("lateral", 0)
    d._run_id = "nuclei_v1"
    d._display_name = "Nuclei v1"
    d.setWindowTitle(f"Training History — {d._display_name}")
    d.refresh()
    _pump(app)
    assert d._title_label.text() == "Training History — Nuclei v1"
    assert dict(d._lateral_detail.rows())["Round"] == "01 (latest)"
