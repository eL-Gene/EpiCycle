"""Step 2's Manage Runs window, its Edit Metadata window and its question
boxes (and the two switch-run questions) wear the settings-dialog look.

The windows take the family sheet in Step 2's accent, their boxes the
shared group rule, their buttons the house styles, each showing its whole
word; no literal colour sits in their sources and no symbol glyph on their
screens; their dropdown lists are painted; on a screen 643 px tall the
whole window, Close included, is on the screen; a card's day is local and
an empty one reads "not recorded"; a very long run name never widens the
window past its screen.  Qt-backed (offscreen).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

PKG = Path(__file__).resolve().parents[2] / "napari_epicycle" / \
    "hitl_training_annotation"
SOURCES = [PKG / name for name in (
    "_manage_runs_panel.py", "_import_pairs_dialog.py",
    "_import_external_pairs_dialog.py", "_switch_run_dialog.py")]

FRAME_ROOM = 40

SUMMARIES = [
    {"run_id": "cell_v1", "display_name": "Cell V1", "target": "membrane",
     "backend": "cellpose", "lateral_round_count": 3,
     "axial_round_count": 1, "accepted_pair_count": 24,
     "last_activity_iso": "2026-11-20T10:00:00Z", "is_active": True,
     "archived": False},
    {"run_id": "nuclei_v1", "display_name": "Nuclei V1", "target": "",
     "backend": "cellpose", "lateral_round_count": 0,
     "axial_round_count": 0, "accepted_pair_count": 1,
     "last_activity_iso": "", "is_active": False, "archived": False},
    {"run_id": "old_v0", "display_name": "Old", "target": "cells",
     "backend": "cellpose", "lateral_round_count": 1,
     "axial_round_count": 0, "accepted_pair_count": 0,
     "last_activity_iso": None, "is_active": False, "archived": True},
]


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
    """A parent window on a screen *height* px tall (a dialog sizes itself
    for its parent's screen)."""
    from qtpy.QtWidgets import QWidget

    class _Host(QWidget):
        def screen(self):
            return _Screen(height, width)
    host = _Host()
    # kept alive: a parent only a temporary held would be deleted at
    # once, and the window with it
    _HOSTS.append(host)
    return host


def _ok(*_a, **_k):
    return True


def _panel(app, summaries=SUMMARIES, host=None):
    from napari_epicycle.hitl_training_annotation._manage_runs_panel import (
        ManageRunsPanel,
    )
    p = ManageRunsPanel(
        run_summaries=[dict(s) for s in summaries], active_run_id="cell_v1",
        on_switch=_ok, on_edit=_ok, on_archive=_ok, on_unarchive=_ok,
        on_delete=_ok, find_dependents_callback=lambda s: [],
        parent=host if host is not None else _host(1400, 2560))
    p.show()
    _pump(app)
    return p


def _is_glyph(ch: str) -> bool:
    """A symbol glyph or emoji: arrows, math operators, technical symbols,
    the symbol and dingbat blocks, the emoji planes, the emoji selector."""
    cp = ord(ch)
    return (0x2190 <= cp <= 0x23FF or 0x2600 <= cp <= 0x27BF
            or 0x25A0 <= cp <= 0x25FF
            or 0x2B00 <= cp <= 0x2BFF or cp == 0xFE0F
            or 0x1F000 <= cp <= 0x1FAFF)


def _screen_strings(d):
    from qtpy.QtWidgets import (
        QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit,
        QPlainTextEdit, QWidget,
    )
    out = [d.windowTitle()]
    for w in d.findChildren(QWidget):
        out.append(w.toolTip())
        if isinstance(w, (QLabel, QAbstractButton)):
            out.append(w.text())
        if isinstance(w, QGroupBox):
            out.append(w.title())
        if isinstance(w, (QLineEdit, QPlainTextEdit)):
            out.append(w.placeholderText())
        if isinstance(w, QComboBox):
            out.extend(w.itemText(i) for i in range(w.count()))
    return out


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


# ---------------------------------------------------------------------------
# The sources
# ---------------------------------------------------------------------------

def test_no_literal_colour_or_old_sheet_in_the_four_sources():
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        hexes = re.findall(
            r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?(?:[0-9a-fA-F]{2})?"
            r"(?![0-9A-Za-z_])", text)
        assert not hexes, (path.name, hexes)
        assert not re.search(r"rgba?\(", text), path.name
        assert "DIALOG_FORM_STYLE" not in text, path.name
        assert "QGroupBox(" not in text, path.name
        assert "_section_label" not in text, path.name


def test_no_lambda_on_a_signal_in_the_four_sources():
    for path in SOURCES:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\.connect\(\s*lambda", text), path.name


# ---------------------------------------------------------------------------
# Manage Runs
# ---------------------------------------------------------------------------

def test_manage_takes_the_family_look(app):
    from qtpy.QtWidgets import QGroupBox

    from napari_epicycle.hitl_training_annotation import (
        _manage_runs_panel as m,
    )
    from napari_epicycle.ui_shell import theme

    p = _panel(app)
    assert theme.dialog_window_sheet(theme.STEP2_ACCENT) in p.styleSheet()
    groups = p.findChildren(QGroupBox)
    assert [g.objectName() for g in groups] == [theme.DIALOG_GROUP_OBJECT]
    assert p._list.styleSheet() == theme.list_style(theme.STEP2_ACCENT)
    for btn in (p._switch_btn, p._edit_btn, p._archive_btn,
                p._unarchive_btn):
        assert btn.styleSheet() == theme.SECONDARY_BTN_STYLE, btn.text()
    assert p._delete_btn.styleSheet() == theme.DIALOG_SMALL_DELETE_BTN_STYLE
    assert p._close_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
    p._filter_combo.setCurrentText("All")
    _pump(app)
    p._list.setCurrentRow(2)
    _pump(app)
    for btn in (p._switch_btn, p._edit_btn, p._archive_btn,
                p._unarchive_btn, p._delete_btn, p._close_btn,
                p._refresh_btn):
        assert _button_shows_its_word(btn), btn.text()
    assert [p._filter_combo.itemText(i)
            for i in range(p._filter_combo.count())] == [
        "Active", "Archived", "All"]
    assert m.MANAGE_TITLE == "Manage Runs"
    p.close()


def test_manage_shows_no_glyph(app):
    p = _panel(app)
    strings = []
    for flt in ("Active", "Archived", "All"):
        p._filter_combo.setCurrentText(flt)
        _pump(app)
        for row in range(p._list.count()):
            p._list.setCurrentRow(row)
            _pump(app, 2)
            strings.extend(_screen_strings(p))
    bad = sorted({s for s in strings if any(_is_glyph(c) for c in s)})
    assert not bad, bad
    p.close()


def test_the_active_card_has_its_dot_as_an_icon(app):
    p = _panel(app)
    card = p._list.itemWidget(p._list.item(0))
    assert card._dot.pixmap() is not None and not card._dot.pixmap().isNull()
    assert card._dot.text() == ""
    p.close()


def test_a_card_day_is_local_and_a_missing_one_reads_not_recorded():
    from napari_epicycle.hitl_training_annotation._manage_runs_panel import (
        NOT_RECORDED, run_card_meta,
    )
    from napari_epicycle.ui_shell._dialog_kit import local_day

    stamp = "2026-11-20T23:30:00Z"
    line = run_card_meta("membrane", 3, 1, 24, stamp)
    assert line.endswith("last used " + local_day(stamp))
    assert "3 lateral, 1 axial" in line and "24 pairs" in line
    for blank in ("", None, "not a time"):
        assert run_card_meta("", 0, 0, 1, blank).endswith(
            "last used " + NOT_RECORDED)
    assert "1 pair " in run_card_meta("", 0, 0, 1, "") + " "
    # the card on screen carries the same line
    assert NOT_RECORDED == "not recorded"


def test_manage_card_lines_are_not_squeezed(app):
    """A card's labels get their full height inside the list's row padding
    (a squeezed row clipped the underscores of a run's handle)."""
    p = _panel(app)
    for row in range(p._list.count()):
        card = p._list.itemWidget(p._list.item(row))
        for lab in (card._meta_label,):
            assert lab.height() >= lab.sizeHint().height(), (
                lab.height(), lab.sizeHint().height())
    p.close()


def test_manage_fits_a_643_px_screen(app):
    p = _panel(app, host=_host(643))
    assert p.height() + FRAME_ROOM <= 643, p.height()
    assert p.width() <= 1280
    for btn in (p._close_btn, p._delete_btn, p._switch_btn):
        assert btn.isVisible()
        assert _inside(btn, p), btn.text()
    p.close()


def test_a_very_long_run_name_never_widens_the_window(app):
    long_name = ("Cells on the whole ear patch, fine-tuned twice " * 6)[:224]
    sums = [dict(s) for s in SUMMARIES]
    sums[1]["display_name"] = long_name
    p = _panel(app, sums, host=_host(643, 900))
    assert p.width() <= 900
    assert _inside(p._close_btn, p)
    p._list.setCurrentRow(1)
    _pump(app)
    assert long_name in p._selection_label.text()
    p.resize(1, p.height())
    _pump(app)
    assert p.width() <= 900
    assert _inside(p._close_btn, p)
    card = p._list.itemWidget(p._list.item(1))
    assert card.width() <= p._list.viewport().width()
    p.close()


def test_the_edit_window_takes_the_family_look(app):
    from qtpy.QtWidgets import QGroupBox, QPlainTextEdit

    from napari_epicycle.hitl_training_annotation._manage_runs_panel import (
        EditRunMetadataDialog,
    )
    from napari_epicycle.ui_shell import theme

    d = EditRunMetadataDialog(
        slug="nuclei_v1", current_display_name="Nuclei V1",
        current_target="nuclei", current_backend="cellpose",
        current_description="notes", existing_display_names=["Cell V1"],
        parent=_host(643))
    d.show()
    _pump(app)
    assert theme.dialog_window_sheet(theme.STEP2_ACCENT) in d.styleSheet()
    groups = d.findChildren(QGroupBox)
    assert [g.objectName() for g in groups] == [theme.DIALOG_GROUP_OBJECT]
    assert isinstance(d._description_edit, QPlainTextEdit)
    assert d._slug_label.styleSheet() == theme.DIALOG_PATH_STYLE
    assert d.height() + FRAME_ROOM <= 643
    bad = sorted({s for s in _screen_strings(d)
                  if any(_is_glyph(c) for c in s)})
    assert not bad, bad
    d._description_edit.setPlainText("new notes")
    d._on_save()
    assert d.get_updates() == {"description": "new notes"}
    d.close()


# ---------------------------------------------------------------------------
# The question boxes
# ---------------------------------------------------------------------------

def _capture_box(monkeypatch, answer=True):
    """Run a family box without showing it: record what it shows (read
    while it is alive) and answer."""
    from qtpy.QtWidgets import QDialog

    seen = []

    def fake_exec(self):
        buttons = list(getattr(self, "_box_buttons", []))
        seen.append({
            "sheet": self.styleSheet(),
            "strings": _screen_strings(self),
            "words": [b.text() for b in buttons],
            "styles": [b.styleSheet() for b in buttons],
            "default": [b.isDefault() for b in buttons],
            "whole": [_button_shows_its_word(b) for b in buttons],
            "size": (self.width(), self.height()),
            "hint": self.minimumSizeHint().height(),
        })
        return QDialog.Accepted if answer else QDialog.Rejected
    monkeypatch.setattr(QDialog, "exec_", fake_exec, raising=False)
    monkeypatch.setattr(QDialog, "exec", fake_exec, raising=False)
    return seen


def _check_box(box, *, words):
    from napari_epicycle.ui_shell import theme
    assert theme.dialog_window_sheet(theme.STEP2_ACCENT) in box["sheet"]
    bad = sorted({s for s in box["strings"] if any(_is_glyph(c) for c in s)})
    assert not bad, bad
    assert box["words"] == words
    assert all(box["whole"]), box["words"]
    # sized to its words before it opens
    assert box["size"][1] >= box["hint"]


def test_the_switch_questions_take_the_family_look(app, monkeypatch):
    from napari_epicycle.hitl_training_annotation._switch_run_dialog import (
        show_switch_blocked, show_switch_confirm,
    )
    from napari_epicycle.ui_shell import theme

    seen = _capture_box(monkeypatch, answer=True)
    show_switch_blocked(None, ["A training round is running."],
                        "cell_v1", "nuclei_v1")
    assert len(seen) == 1
    _check_box(seen[0], words=["OK"])
    assert any("Tried to switch from cell_v1 to nuclei_v1." == t
               for t in seen[0]["strings"])
    assert show_switch_confirm(None, ["The annotator will close."],
                               "cell_v1", "nuclei_v1") is True
    box = seen[1]
    _check_box(box, words=["Cancel", "Switch + Reload Annotator"])
    assert box["styles"] == [theme._DIALOG_BTN_CANCEL,
                             theme._DIALOG_BTN_CONFIRM]
    assert box["default"] == [False, True]
    assert "Switch from cell_v1 to nuclei_v1?" in box["strings"]


def test_manage_questions_take_the_family_look(app, monkeypatch):
    from napari_epicycle.ui_shell import theme

    p = _panel(app)
    seen = _capture_box(monkeypatch, answer=False)
    assert p._confirm("Delete run?", "It goes to the trash.", "Delete",
                      destructive=True) is False
    box = seen[0]
    _check_box(box, words=["Cancel", "Delete"])
    assert box["styles"][1] == theme._DIALOG_BTN_CONFIRM_RED
    assert box["default"] == [True, False]
    p._show_error("Cannot delete — other runs depend on this",
                  "nuclei_v2 was started from it.")
    _check_box(seen[1], words=["OK"])
    p.close()
