"""The card dialog with real fonts, measured in a child process.

The offscreen Qt platform finds no fonts on Windows unless ``QT_QPA_FONTDIR``
names them, and setting it here would change every other test collected
with this file; so a child process with its own environment builds the
dialog on each fixture card at 680 x 620 and 520 x 400 and reports JSON.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fusion_reconstruction._platform import windows_font_metrics

ROOT = Path(__file__).resolve().parents[2]
GUIDE = Path(__file__).resolve().parent / "fixtures" / "help" / "step9_carded.md"
_FONT_DIR = "C:/Windows/Fonts"

_CHILD = r"""
import json, os, sys
from pathlib import Path
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtGui import QFontDatabase
from qtpy.QtWidgets import QApplication, QLabel, QWidget
app = QApplication([])
if not QFontDatabase.families():
    print("FONTS" + json.dumps({"no_fonts": True}), flush=True)
    os._exit(0)
from napari_epicycle.ui_shell import theme
guide = sys.argv[1]
host = QWidget()
out = {}
for size in ((680, 760), (680, 620), (520, 400), (1100, 620), (560, 520), (680, 480)):
    dlg = theme.themed_help_dialog(host, "Fonts", guide)
    dlg.resize(*size)
    for idx in range(len(dlg._cards)):
        dlg.set_card(idx)
        for _ in range(4):
            app.processEvents()
        view = dlg.card_view()
        clipped = []
        for lab in view.findChildren(QLabel):
            if lab.isVisible() and not lab.wordWrap() and lab.text() \
                    and lab.width() < lab.sizeHint().width():
                clipped.append(lab.text()[:30])
        page = dlg.card_scroll
        chips_ok = all(
            b.mapTo(dlg, b.rect().bottomRight()).x() <= dlg.width()
            for b in dlg.chip_group.buttons())
        steps_bottom = view.box.mapTo(dlg, view.box.rect().bottomLeft()).y()
        out[f"{size[0]}x{size[1]}/{idx}"] = {
            "clipped": clipped,
            "hbar": page.horizontalScrollBar().isVisible(),
            "chips_inside": chips_ok,
            "steps_bottom": steps_bottom,
            "fold_top": dlg.fold_wrap.mapTo(dlg, dlg.fold_wrap.rect().topLeft()).y(),
            "fold_visible": dlg.fold_btn.isVisible(),
            "vbar_value": page.verticalScrollBar().value(),
            "vbar_max": page.verticalScrollBar().maximum(),
            "clip_w": (view.clip.view.width() if view.clip is not None else 0),
            "clip_h": (view.clip.view.height() if view.clip is not None else 0),
            "side_by_side": view.is_side_by_side(),
            # every step label has the height its wrapped text needs, and the
            # last one ends inside the box
            "box_full": all(
                lab.height() >= lab.heightForWidth(lab.width()) - 1
                for lab in view.step_labels) and (
                view.step_labels[-1].mapTo(view.box, view.step_labels[-1]
                                           .rect().bottomLeft()).y()
                <= view.box.height()),
            "steps_top": view.box.mapTo(dlg, view.box.rect().topLeft()).y(),
            "pause_bottom": (view.clip.replay_btn.mapTo(
                dlg, view.clip.replay_btn.rect().bottomLeft()).y()
                if view.clip is not None and view.clip.is_movie() else 0),
        }
    dlg.close()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
print("FONTS" + json.dumps(out), flush=True)
os._exit(0)
"""


def _measure(guide):
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    if os.path.isdir(_FONT_DIR):
        env["QT_QPA_FONTDIR"] = _FONT_DIR
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run([sys.executable, "-c", _CHILD, str(guide)],
                          cwd=str(ROOT), env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=600)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("FONTS")]
    assert lines, (proc.returncode, proc.stdout[-1500:], proc.stderr[-3000:])
    data = json.loads(lines[-1][len("FONTS"):])
    if data.get("no_fonts"):
        pytest.skip("no fonts loaded on this Qt platform")
    return data


@pytest.fixture(scope="module")
def measured():
    return _measure(GUIDE)


ADD = ROOT / "docs" / "guides" / "annotator_3d_add.md"


@pytest.fixture(scope="module")
def measured_add():
    return _measure(ADD)


@windows_font_metrics
def test_the_add_cards_fit_their_window(measured_add):
    """Every Add card at 680 x 760 (the default with a clip), 680 x 620,
    520 x 400, 1100 x 620, 560 x 520 and 680 x 480: no label cut, no
    sideways scroll, the chips inside, the fold shown; card 1's steps above
    the fold at the default size."""
    assert len(measured_add) == 6 * 7
    for key, row in measured_add.items():
        assert row["clipped"] == [], (key, row["clipped"])
        assert row["hbar"] is False, key
        assert row["chips_inside"], key
        assert row["fold_visible"], key
    row = measured_add["680x760/0"]
    assert row["steps_bottom"] <= row["fold_top"], row


@windows_font_metrics
def test_no_label_is_cut_and_no_sideways_scroll(measured):
    for key, row in measured.items():
        assert row["clipped"] == [], (key, row["clipped"])
        assert row["hbar"] is False, key
        assert row["chips_inside"], key


@windows_font_metrics
def test_card_one_s_steps_and_the_fold_show_without_scrolling_at_680(measured):
    row = measured["680x760/0"]                      # the default with a clip
    assert row["fold_visible"]
    assert row["vbar_value"] == 0
    assert row["steps_bottom"] <= row["fold_top"], row


@windows_font_metrics
def test_the_fold_stays_visible_at_the_minimum_size(measured):
    for idx in range(3):
        assert measured[f"520x400/{idx}"]["fold_visible"]


@windows_font_metrics
def test_a_wide_window_keeps_the_card_on_the_first_screen(measured):
    row = measured["1100x620/0"]
    assert row["vbar_max"] == 0, row
    assert row["pause_bottom"] <= row["fold_top"], row
    assert row["clip_w"] < 600, row


@windows_font_metrics
def test_a_stacked_clip_keeps_its_own_width_at_most_340_tall(measured):
    row = measured["560x520/0"]
    assert row["side_by_side"] is False
    assert row["clip_h"] <= 340 and row["clip_w"] <= 600, row


@windows_font_metrics
def test_the_clip_is_beside_the_steps_only_when_they_fit(measured_add):
    """The rule, on every Add card at every size: beside the clip, the steps
    are whole and above the fold; under them, the steps are whole too (the
    page scrolls).  (On the owner's screens card 7 at 680 x 620 stacks; the
    offscreen fonts set it a little narrower, so here it is tested at a
    shorter window.)"""
    for key, row in measured_add.items():
        assert row["box_full"], key
        if row["side_by_side"]:
            assert row["steps_bottom"] <= row["fold_top"], (key, row)


@windows_font_metrics
def test_long_steps_stack_the_clip_under_them(measured_add):
    row = measured_add["680x480/6"]                 # Clicking, five long steps
    assert row["side_by_side"] is False, row
    assert row["clip_h"] <= 340 and row["clip_w"] <= 600, row


@windows_font_metrics
def test_short_steps_keep_the_clip_beside_them(measured_add):
    # at the size a card with a clip opens (680 x 760); at 680 x 620 the
    # chip strip under its caption leaves too little room since 2026-12-03
    row = measured_add["680x760/3"]                 # Nuclei: at my markers
    assert row["side_by_side"] is True, row
    assert row["steps_bottom"] <= row["fold_top"], row


@windows_font_metrics
def test_no_add_card_cuts_its_steps(measured_add):
    for key, row in measured_add.items():
        assert row["box_full"], key


# --------------------------------------------------------------------------- #
# the full view, folded by ## section (the Add guide, real fonts)
# --------------------------------------------------------------------------- #
_FOLD_CHILD = r"""
import json, os, sys, time
from qtpy.QtGui import QFontDatabase
from qtpy.QtWidgets import QApplication, QWidget
app = QApplication([])
if not QFontDatabase.families():
    print("FONTS" + json.dumps({"no_fonts": True}), flush=True)
    os._exit(0)
from napari_epicycle.ui_shell import theme
host = QWidget()
dlg = theme.themed_help_dialog(host, "Add", sys.argv[1],
                               card="Nuclei: at my markers")
dlg.resize(680, 620)
dlg.show()
for _ in range(4):
    app.processEvents()
t0 = time.perf_counter()
dlg.expand()
for _ in range(8):
    app.processEvents()
fill_ms = (time.perf_counter() - t0) * 1000
doc = dlg.browser.document()
lay = doc.documentLayout()

def height():
    lay.blockBoundingRect(doc.lastBlock())
    return lay.documentSize().height()

out = {"open": dlg.open_sections(),
       "slugs": dlg.section_slugs(),
       "arrival": height(), "fill_ms": fill_ms}
t0 = time.perf_counter()
dlg.collapse_all()
out["collapse_ms"] = (time.perf_counter() - t0) * 1000
out["folded"] = height()
dlg.expand_all()
out["full"] = height()
dlg.collapse_all()
for _ in range(2):
    app.processEvents()
head = dlg.fold_all_btn.parentWidget()
lab = [w for w in head.children() if hasattr(w, "text") and w is not
       dlg.fold_all_btn and getattr(w, "text", lambda: "")() == "ON THIS PAGE"]
out["head_fits"] = bool(lab) and (
    lab[0].geometry().right() < dlg.fold_all_btn.geometry().left()
    and lab[0].width() >= lab[0].sizeHint().width()
    and dlg.fold_all_btn.width() >= dlg.fold_all_btn.sizeHint().width())
dlg.expand_all()
for _ in range(2):
    app.processEvents()
out["head_fits_collapse"] = (
    dlg.fold_all_btn.text() == "Collapse all"
    and dlg.fold_all_btn.width() >= dlg.fold_all_btn.sizeHint().width()
    and lab[0].width() >= lab[0].sizeHint().width())
print("FONTS" + json.dumps(out), flush=True)
os._exit(0)
"""


@pytest.fixture(scope="module")
def measured_fold():
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    if os.path.isdir(_FONT_DIR):
        env["QT_QPA_FONTDIR"] = _FONT_DIR
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run([sys.executable, "-c", _FOLD_CHILD, str(ADD)],
                          cwd=str(ROOT), env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=600)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("FONTS")]
    assert lines, (proc.returncode, proc.stdout[-1500:], proc.stderr[-3000:])
    data = json.loads(lines[-1][len("FONTS"):])
    if data.get("no_fonts"):
        pytest.skip("no fonts loaded on this Qt platform")
    return data


@windows_font_metrics
def test_the_add_guide_folds_to_at_most_2000_px(measured_fold):
    """Every section folded, the Add guide is its intro plus one row per
    section: at most 2,000 px at 680 x 620 (it is over 70,000 open)."""
    m = measured_fold
    assert m["folded"] <= 2000, m
    assert m["full"] > 15 * m["folded"], m


@windows_font_metrics
def test_the_add_full_view_opens_the_first_and_the_card_s_section(measured_fold):
    m = measured_fold
    assert m["open"] == [0, m["slugs"].index("nuclei-at-the-markers-you-place")]


@windows_font_metrics
def test_the_jump_list_header_fits_its_button(measured_fold):
    assert measured_fold["head_fits"], measured_fold
    assert measured_fold["head_fits_collapse"], measured_fold
