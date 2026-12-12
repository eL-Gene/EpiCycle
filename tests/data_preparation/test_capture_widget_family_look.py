"""The capture inspector wears the family window look in Step 1's blue.

Two halves:

* Qt-free: the window's sheet is the settings-dialog family in
  ``STEP1_ACCENT`` (no private cyan left anywhere in the module), the canvas
  keeps its black viewing ground, and the vispy colours follow the accent.
* On real widgets, in a child process (a Qt widget torn down inside the
  pytest process can crash it): the window is built on two offscreen
  screens at once -- a 1280 x 643 one, where it must fit with its foot on
  the screen, and a 2560 x 1440 one, where it opens at its natural size.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from napari_epicycle.data_preparation import _capture_widget as cw
from napari_epicycle.ui_shell import theme as T

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "napari_epicycle" / "data_preparation" / "_capture_widget.py"

#: the old private cyan sheet's colours, and the teal-tinted greys and the
#: cyan of the canvas's words and cut planes
_OLD_CYAN = ("3fb6b6", "16302f", "0e1a1a", "1f4544", "9fd8d8", "c8d0d0")


# ── Qt-free ──────────────────────────────────────────────────────────────

def test_no_cyan_is_left_in_the_module():
    text = SOURCE.read_text(encoding="utf-8").lower()
    for hexcode in _OLD_CYAN:
        assert hexcode not in text, hexcode
    assert "cyan" not in text
    assert "teal" not in text
    assert not hasattr(cw, "_DARK_STYLE")
    assert not hasattr(cw, "_DARK_BG")


def test_the_accent_is_step1_blue():
    assert cw._ACCENT == T.STEP1_ACCENT == "#5ba4cf"
    r, g, b = (int(T.STEP1_ACCENT[i:i + 2], 16) / 255.0 for i in (1, 3, 5))
    assert cw._CUT_COLOR[:3] == pytest.approx((r, g, b))
    assert cw._CUT_COLOR[3] < 0.5          # still faint and translucent
    assert cw._AX_FG == T.STEP1_ACCENT


def test_the_sheet_is_the_settings_family_in_blue():
    sheet = cw.capture_window_style(T.STEP1_ACCENT)
    assert sheet.startswith(T.settings_dialog_style(T.STEP1_ACCENT))
    assert T.dialog_popup_style(T.STEP1_ACCENT) in sheet
    assert T.DIALOG_GROUND in sheet
    # the slider's handle and the ticks are the blue, never the old amber
    assert re.search(r"QSlider::handle:horizontal \{[^}]*#5ba4cf", sheet)
    assert T.dialog_checkbox_style(T.STEP1_ACCENT) in sheet
    assert T.PANEL_GOLD not in sheet
    # the default accent is Step 1's
    assert cw.capture_window_style() == sheet


def test_the_canvas_keeps_its_black_ground():
    sheet = cw.capture_window_style()
    assert f"QWidget#{cw._CANVAS_WELL_OBJECT} {{ background: black; }}" \
        in sheet
    assert cw._CANVAS_BG == "black"


def test_the_mode_chip_and_status_lines_take_the_accent():
    chip = cw.capture_mode_chip_style(T.STEP1_ACCENT)
    blue = T._rgba(T.STEP1_ACCENT, 0.40)
    assert blue in chip
    assert "QPushButton:checked" in chip
    assert T.STEP1_ACCENT in cw.capture_status_style("loading")
    assert T.PANEL_WARN_COLOR in cw.capture_status_style("warn")
    assert T.PANEL_ERROR_TEXT_COLOR in cw.capture_status_style("error")


# ── On real widgets, in a child process ───────────────────────────────────

_SCREENS = {
    "synchronousWindowSystemEvents": False,
    "windowFrameMargins": False,
    "screens": [
        {"name": "small", "x": 0, "y": 0, "width": 1280, "height": 643,
         "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1},
        {"name": "big", "x": 1280, "y": 0, "width": 2560, "height": 1440,
         "logicalDpi": 96, "logicalBaseDpi": 96, "dpr": 1},
    ],
}

_CHILD = textwrap.dedent('''
    import json, os, sys
    from qtpy.QtCore import QPoint, QRect
    from qtpy.QtWidgets import QApplication, QWidget
    app = QApplication.instance() or QApplication([])
    from napari_epicycle.data_preparation import _capture_widget as cw
    from napari_epicycle.ui_shell import theme as T

    QT_INTERNAL = ("QComboBoxPrivateContainer", "QTipLabel", "QMenu",
                   "QWidgetWindow", "QToolTip", "QCompleter", "QListView")

    def tops():
        # by Qt's own class name: PyQt reports a private class (a combo's
        # popup container) as its public base, QFrame
        return {id(w): w for w in QApplication.topLevelWidgets()
                if w.metaObject().className() not in QT_INTERNAL}

    def pump(n=10):
        for _ in range(n):
            app.processEvents()

    def inside(dlg, w):
        top_left = w.mapTo(dlg, QPoint(0, 0))
        r = QRect(top_left, w.size())
        return dlg.rect().contains(r) and w.isVisible()

    out = {}
    for name, x in (("small", 100), ("big", 1280 + 100)):
        host = QWidget()
        host.setGeometry(x, 100, 400, 300)
        before = tops()
        dlg = cw.launch_patch_capture(host, "WholeScale_patch_1",
                                      "missing_patch.tif", ["a", "b"])
        pump()
        # the size it opens at, before the failure's long reason is shown
        size_open = [dlg.width(), dlg.height()]
        # the missing file fails off the UI thread: wait for its reason
        for _ in range(400):
            if dlg._status.text().startswith("Could not"):
                break
            pump(2)
        pump()
        avail = dlg.screen().availableGeometry()
        native = dlg._canvas.native if dlg._canvas is not None else None
        well = dlg._canvas_well
        mode = dlg._mode_btn
        mode_word = max(mode.sizeHint().width(), 0)
        new = [type(w).__name__ for k, w in tops().items()
               if k not in before and w is not dlg and w is not host]
        r = {
            "screen": [avail.width(), avail.height()],
            "size_open": size_open,
            "size": [dlg.width(), dlg.height()],
            "frame_top": dlg.y(),
            "close_inside": inside(dlg, dlg._close_btn),
            "title_inside": inside(dlg, dlg._title),
            "mode_inside": inside(dlg, mode),
            "close_w": dlg._close_btn.width(),
            "close_word": dlg._close_btn.fontMetrics().horizontalAdvance(
                dlg._close_btn.text()),
            "close_hint": dlg._close_btn.sizeHint().width(),
            "mode_w": mode.width(),
            "mode_words": max(mode.fontMetrics().horizontalAdvance(t)
                              for t in ("Point mode", "Scrub mode")),
            "status": dlg._status.text(),
            "title_style": dlg._title.styleSheet(),
            "sheet_is_family": dlg.styleSheet()
                == cw.capture_window_style(T.STEP1_ACCENT),
            "well": None if well is None else well.objectName(),
            "native_in_well": native is not None
                and native.parentWidget() is well,
            "canvas_min": None if native is None else [
                native.minimumWidth(), native.minimumHeight()],
            "wrap_names": [mode.parentWidget().objectName(),
                           dlg._chan_container.objectName()],
            "new_toplevels": new,
        }
        # the mode button still flips the mode
        mode.click()
        pump()
        r["after_click"] = [dlg._mode, mode.text()]
        mode.click()
        pump()
        out[name] = r
        dlg.close()
        pump()
    print("RESULT " + json.dumps(out))
    sys.stdout.flush()
    os._exit(0)
''')


@pytest.fixture(scope="module")
def on_screens(tmp_path_factory):
    pytest.importorskip("vispy")
    work = tmp_path_factory.mktemp("capture_screens")
    (work / "screens.json").write_text(json.dumps(_SCREENS))
    (work / "child.py").write_text(_CHILD, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    # a relative config path: a drive letter after "configfile=" is read
    # as another platform option
    env["QT_QPA_PLATFORM"] = "offscreen:configfile=screens.json"
    env.pop("EPICYCLE_CAPTURE_NO_GL", None)
    if sys.platform == "win32":
        env.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
    proc = subprocess.run([sys.executable, "-u", "child.py"], cwd=str(work),
                          env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=900)
    line = next((ln for ln in proc.stdout.splitlines()
                 if ln.startswith("RESULT ")), None)
    assert line is not None, (proc.returncode, proc.stdout[-3000:],
                              proc.stderr[-3000:])
    return json.loads(line[len("RESULT "):])


def test_on_a_short_screen_the_whole_window_fits(on_screens):
    r = on_screens["small"]
    assert r["screen"] == [1280, 643]
    for size in (r["size_open"], r["size"]):
        assert size[1] + 40 <= 643
        assert size[0] <= 1280
    assert r["frame_top"] >= 0
    assert r["close_inside"] and r["title_inside"] and r["mode_inside"]
    # the canvas gave way, never below its floor
    assert cw._CANVAS_MIN_FLOOR <= r["canvas_min"][1] < cw._CANVAS_MIN


def test_on_a_big_screen_it_opens_at_its_natural_size(on_screens):
    r = on_screens["big"]
    assert r["screen"] == [2560, 1440]
    assert tuple(r["size_open"]) == cw._NATURAL_SIZE
    assert r["size"][1] == cw._NATURAL_SIZE[1]
    assert r["canvas_min"] == [cw._CANVAS_MIN, cw._CANVAS_MIN]
    assert r["close_inside"]


@pytest.mark.parametrize("name", ["small", "big"])
def test_the_family_chrome_on_screen(on_screens, name):
    r = on_screens[name]
    assert r["sheet_is_family"]
    assert r["title_style"] == T.DIALOG_TITLE_STYLE
    assert r["well"] == cw._CANVAS_WELL_OBJECT and r["native_in_well"]
    assert r["wrap_names"] == [T.DIALOG_WRAP_OBJECT, T.DIALOG_WRAP_OBJECT]
    assert r["status"].startswith("Could not")    # the failure path ran


@pytest.mark.parametrize("name", ["small", "big"])
def test_buttons_are_wider_than_their_words(on_screens, name):
    r = on_screens[name]
    assert r["close_w"] >= r["close_hint"] > r["close_word"]
    assert r["mode_w"] > r["mode_words"]


@pytest.mark.parametrize("name", ["small", "big"])
def test_no_new_top_level_window_and_the_mode_still_flips(on_screens, name):
    r = on_screens[name]
    assert r["new_toplevels"] == []
    assert r["after_click"] == ["scrub", "Scrub mode"]
