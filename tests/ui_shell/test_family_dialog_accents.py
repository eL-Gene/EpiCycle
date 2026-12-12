"""The family question boxes take any step's accent (T0 of the Step 1 /
Step 4 launched-windows brick).

``themed_confirm`` / ``themed_notice`` / ``themed_three_choice`` /
``themed_question`` colour their confirm button through ONE factory,
``dialog_confirm_btn_style(accent)``; the amber, green and red strings it
makes are byte-identical to the per-colour constants they replaced
(``fixtures/dialog_confirm_styles_pre_t0.json`` holds the old strings, frozen
from the parent commit).  Every widget of a box is parented to it, the box
uses the family margins, its buttons are never narrower than their words,
and an answered box is deleted.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QCoreApplication, QEvent  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QApplication, QDialog, QLabel, QPushButton, QWidget,
)

from napari_epicycle.ui_shell import theme as T  # noqa: E402

_FIXTURE = Path(__file__).parent / "fixtures" / "dialog_confirm_styles_pre_t0.json"


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def seen(monkeypatch):
    """Answer every box without showing it; keep what it was built with."""
    box = {}

    def _exec(self, _box=box):
        _box["dlg"] = self
        _box["labels"] = self.findChildren(QLabel)
        _box["buttons"] = {b.text(): b for b in self.findChildren(QPushButton)}
        _box["margins"] = self.layout().contentsMargins()
        self.layout().activate()
        _box["widths"] = {b.text(): (b.minimumWidth(),
                                     b.fontMetrics().horizontalAdvance(b.text()))
                          for b in self.findChildren(QPushButton)}
        click = _box.get("click")
        if click:
            _box["buttons"][click].click()
            return self.result()
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec_", _exec)
    return box


# ---------------------------------------------------------------- the factory

def test_the_old_three_colours_are_byte_identical():
    old = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    assert T.dialog_confirm_btn_style("amber") == old["amber"]
    assert T.dialog_confirm_btn_style("green") == old["green"]
    assert T.dialog_confirm_btn_style("red") == old["red"]
    # the module constants every dialog imports
    assert T._DIALOG_BTN_CONFIRM == old["amber"]
    assert T._DIALOG_BTN_CONFIRM_GREEN == old["green"]
    assert T._DIALOG_BTN_CONFIRM_RED == old["red"]
    assert T._DIALOG_BTN_CANCEL == old["cancel"]
    # an accent given as its hex is the same string as its name
    assert T.dialog_confirm_btn_style(T.PANEL_GOLD) == old["amber"]
    assert T.dialog_confirm_btn_style(T.STEP4_ACCENT) == old["green"]


def test_any_step_accent_is_accepted():
    blue = T.dialog_confirm_btn_style("blue")
    assert blue == T.dialog_confirm_btn_style(T.STEP1_ACCENT)
    assert "rgba(91, 164, 207, 0.25)" in blue
    assert T.dialog_confirm_btn_style("#A78BCA") == T.dialog_confirm_btn_style("#a78bca")
    assert T.dialog_accent("Blue") == T.STEP1_ACCENT
    assert T.dialog_accent("green") == T.STEP4_ACCENT
    assert T.dialog_accent("amber") == T.PANEL_GOLD


@pytest.mark.parametrize("bad", ["teal-ish", "#12345", "", None, 3])
def test_an_unknown_accent_fails_loudly(bad):
    with pytest.raises(ValueError):
        T.dialog_confirm_btn_style(bad)


# ---------------------------------------------------------------- the boxes

def _parented_to(dlg, widgets):
    return all(w.parent() is dlg for w in widgets)


def test_confirm_in_blue_is_parented_and_uses_the_family_margins(app, seen):
    assert T.themed_confirm(None, "Export to Library?", "m",
                            confirm_text="Export", accent="blue") is False
    dlg = seen["dlg"]
    assert _parented_to(dlg, seen["labels"])
    assert _parented_to(dlg, seen["buttons"].values())
    m = seen["margins"]
    assert (m.left(), m.top(), m.right(), m.bottom()) == T.DIALOG_MARGINS
    assert seen["buttons"]["Export"].styleSheet() == T.dialog_confirm_btn_style("blue")
    assert seen["labels"][0].styleSheet() == T.DIALOG_TITLE_STYLE


def test_the_old_colours_still_reach_their_buttons(app, seen):
    for accent, const in (("amber", T._DIALOG_BTN_CONFIRM),
                          ("green", T._DIALOG_BTN_CONFIRM_GREEN),
                          ("red", T._DIALOG_BTN_CONFIRM_RED)):
        T.themed_confirm(None, "t", "m", confirm_text="Go", accent=accent)
        assert seen["buttons"]["Go"].styleSheet() == const
        assert seen["buttons"]["Cancel"].styleSheet() == T._DIALOG_BTN_CANCEL
    T.themed_three_choice(None, "t", "m", primary_text="P", accent="green")
    assert seen["buttons"]["P"].styleSheet() == T._DIALOG_BTN_CONFIRM_GREEN
    T.themed_three_choice(None, "t", "m", primary_text="P")
    assert seen["buttons"]["P"].styleSheet() == T._DIALOG_BTN_CONFIRM
    T.themed_notice(None, "t", "m")
    assert seen["buttons"]["OK"].styleSheet() == T._DIALOG_BTN_CONFIRM


def test_buttons_are_never_narrower_than_their_words(app, seen):
    T.themed_three_choice(None, "t", "m",
                          primary_text="Re-extract stale patches first",
                          secondary_text="Train anyway", accent="blue")
    for text, (min_w, text_w) in seen["widths"].items():
        assert min_w > text_w, (text, min_w, text_w)


def test_three_choice_and_notice_take_any_accent(app, seen):
    seen["click"] = "Keep mixed"
    assert T.themed_three_choice(None, "t", "m", primary_text="Redo",
                                 secondary_text="Keep mixed",
                                 accent=T.STEP1_ACCENT) == "secondary"
    assert seen["buttons"]["Redo"].styleSheet() == T.dialog_confirm_btn_style("blue")
    assert _parented_to(seen["dlg"], seen["labels"])
    seen["click"] = None
    T.themed_notice(None, "t", "m", accent="green")
    assert seen["buttons"]["OK"].styleSheet() == T._DIALOG_BTN_CONFIRM_GREEN


def test_question_says_yes_and_no_and_defaults_to_no(app, seen):
    assert T.themed_question(None, "Same image?", "m", accent="blue") is False
    btns = seen["buttons"]
    assert set(btns) == {"Yes", "No"}
    assert btns["No"].isDefault() and not btns["Yes"].isDefault()
    assert btns["Yes"].styleSheet() == T.dialog_confirm_btn_style("blue")
    seen["click"] = "Yes"
    assert T.themed_question(None, "t", "m", accent="green") is True
    seen["click"] = "No"
    assert T.themed_question(None, "t", "m", default="yes") is False
    assert seen["buttons"]["Yes"].isDefault()
    with pytest.raises(ValueError):
        T.themed_question(None, "t", "m", default="maybe")


@pytest.mark.parametrize("call", [
    lambda p: T.themed_confirm(p, "t", "m"),
    lambda p: T.themed_question(p, "t", "m"),
    lambda p: T.themed_three_choice(p, "t", "m"),
    lambda p: T.themed_notice(p, "t", "m"),
])
def test_an_answered_box_is_deleted(app, seen, call):
    parent = QWidget()
    try:
        call(parent)
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        assert parent.findChildren(QDialog) == []
    finally:
        parent.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
