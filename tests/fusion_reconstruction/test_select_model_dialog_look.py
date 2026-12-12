"""The Select model window (``refinement_registry_dialog``), shared by
Step 3 and Step 4: its ``accent=`` keyword and its four readability
changes.

* Gold (the default, Step 3's) rebuilds the window's old sheet strings
  byte for byte (``fixtures/select_model_dialog_gold_sheets.json``, the
  strings as they were before the keyword).
* Step 4's green reaches every coloured part, and no gold is left.
* A recorded time is shown in local time, ``YYYY-MM-DD HH:MM``; a missing
  fact reads "not recorded"; a cell that does not apply keeps its dash.
* Copy path puts the selected row's path on the clipboard; it is greyed
  with no selection or a row with no path.
* The table wears the family table style, on the window's ground.
* No stray top-level window; the buttons are wider than their words and
  the window fits a 1280 x 643 screen (measured in a child process with
  the user's font).
* Step 3's caller passes its gold.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

_FIXTURE = (Path(__file__).resolve().parent / "fixtures"
            / "select_model_dialog_gold_sheets.json")
_ISO = "2026-11-27T14:05:31.112+00:00"
_AMBER_RGB = ("212,168,67", "212, 168, 67")
_AMBER_HEX = "#d4a843"


@pytest.fixture(scope="module")
def qapp():
    try:
        from qtpy.QtWidgets import QApplication
    except Exception:      # noqa: BLE001
        pytest.skip("no Qt")
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def mod():
    from napari_epicycle.fusion_reconstruction import (
        refinement_registry_dialog as m,
    )
    return m


def _refined(**kw):
    row = {
        "name": "refined_a", "mode": "Both",
        "lateral_pairs": 48, "axial_pairs": 36,
        "created": _ISO, "init_summary": "Step 2 run Cell, round 3",
        "bundle_dir": "C:/ws/artifacts/step3/models/refined_a",
        "lateral_weights": "C:/ws/a/lateral", "axial_weights": "C:/ws/a/axial",
    }
    row.update(kw)
    return row


def _step2(**kw):
    row = {
        "weights_path": "C:/ws/runs/cell/lateral/round_03/model/w",
        "bucket": "lateral", "source_type": "step2_run", "run_id": "cell",
        "run_display_name": "Cell", "round_id": "round_03",
        "human_label": "Cell · lateral · round_03",
    }
    row.update(kw)
    return row


def _dialog(mod, **kw):
    kw.setdefault("rows", [_refined()])
    return mod.RefinementRegistryDialog(**kw)


def _row_of(dlg, kind, nth=0):
    hits = [i for i, (k, _p) in enumerate(dlg._row_payloads) if k == kind]
    return hits[nth]


def _cells(dlg, row):
    return [dlg._table.item(row, c).text() for c in range(6)]


def _close(dlg):
    dlg.close()
    dlg.deleteLater()


# --------------------------------------------------------------- accent


def test_gold_rebuilds_the_old_sheet_strings(qapp, mod):
    from napari_epicycle.ui_shell.theme import PANEL_GOLD
    old = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    assert mod._dialog_stylesheet(PANEL_GOLD) == old[
        "dialog_ground_and_labels"]
    assert mod._btn_primary_style(PANEL_GOLD) == old["primary_button"]
    assert mod._btn_primary_style("amber") == old["primary_button"]
    assert mod._BTN_SECONDARY_STYLE == old["secondary_button"]
    dlg = _dialog(mod)      # no accent given: gold
    try:
        assert dlg.styleSheet() == old["dialog_ground_and_labels"]
        assert dlg._use_btn.styleSheet() == old["primary_button"]
        for b in (dlg._open_btn, dlg._init_btn, dlg._close_btn,
                  dlg._ext_apply_btn, dlg._copy_btn):
            assert b.styleSheet() == old["secondary_button"]
    finally:
        _close(dlg)


def test_step4_green_reaches_every_coloured_part(qapp, mod):
    from napari_epicycle.ui_shell.theme import STEP4_ACCENT
    dlg = _dialog(mod, accent=STEP4_ACCENT)
    try:
        r = int(STEP4_ACCENT[1:3], 16)
        g = int(STEP4_ACCENT[3:5], 16)
        b = int(STEP4_ACCENT[5:7], 16)
        btn = dlg._use_btn.styleSheet()
        table = dlg._table.styleSheet()
        assert f"rgba({r},{g},{b},0.20)" in btn
        assert STEP4_ACCENT in btn          # the hover
        # the selection and the header bar
        assert f"rgba({r}, {g}, {b}, 0.22)" in table
        assert f"rgba({r}, {g}, {b}, 0.18)" in table
        for sheet in (btn, table, dlg.styleSheet()):
            for amber in _AMBER_RGB:
                assert amber not in sheet
            assert _AMBER_HEX not in sheet.lower()
    finally:
        _close(dlg)


def test_an_unknown_accent_is_refused(qapp, mod):
    with pytest.raises(ValueError):
        _dialog(mod, accent="goldish")


# --------------------------------------------------------------- times


def test_a_recorded_time_reads_in_local_time(qapp, mod):
    dlg = _dialog(mod, step2_models=[_step2(created=_ISO)])
    try:
        want = datetime.fromisoformat(_ISO).astimezone().strftime(
            "%Y-%m-%d %H:%M")
        for kind in ("refined", "step2_run"):
            shown = _cells(dlg, _row_of(dlg, kind))[4]
            assert shown == want
            assert "T" not in shown and "+" not in shown
    finally:
        _close(dlg)


def test_text_that_is_not_a_time_is_shown_as_it_is(qapp, mod):
    dlg = _dialog(mod, rows=[_refined(created="last spring")])
    try:
        assert _cells(dlg, _row_of(dlg, "refined"))[4] == "last spring"
    finally:
        _close(dlg)


def test_a_step2_file_time_reads_in_local_time(qapp, mod):
    stamp = 1_764_252_331.0
    dlg = _dialog(mod, step2_models=[_step2(mtime=stamp)])
    try:
        want = datetime.fromtimestamp(stamp).strftime("%Y-%m-%d %H:%M")
        assert _cells(dlg, _row_of(dlg, "step2_run"))[4] == want
    finally:
        _close(dlg)


# --------------------------------------------------------------- blanks


def test_a_missing_fact_reads_not_recorded(qapp, mod):
    from napari_epicycle.fusion_reconstruction import _step3_pr_text as PT
    nr = PT.PROV_NOT_RECORDED
    assert nr == "not recorded"
    dlg = _dialog(mod, rows=[
        _refined(name="both_blank", lateral_pairs=None, axial_pairs=None,
                 created="", init_summary=""),
        _refined(name="step4_reader", init_summary="\u2014"),
        _refined(name="lat_only", mode="Lateral", axial_pairs=None,
                 axial_weights=None, init_summary=""),
    ], step2_models=[_step2()])
    try:
        both = _cells(dlg, _row_of(dlg, "refined", 0))
        assert both[2:] == [nr, nr, nr, nr]
        # a reader that does not read the init (Step 4's) keeps its dash
        assert _cells(dlg, _row_of(dlg, "refined", 1))[5] == "\u2014"
        lat = _cells(dlg, _row_of(dlg, "refined", 2))
        # the axial count does not apply to a lateral-only model
        assert lat[2] == "48" and lat[3] == "\u2014" and lat[5] == nr
        s2 = _cells(dlg, _row_of(dlg, "step2_run"))
        assert s2[2] == s2[3] == "\u2014"      # no pair counts: n/a
        assert s2[4] == nr                      # no time recorded
        pre = _cells(dlg, _row_of(dlg, "pretrained"))
        assert pre[2] == pre[3] == pre[4] == "\u2014"
    finally:
        _close(dlg)


# --------------------------------------------------------------- Copy path


def test_copy_path_copies_the_selected_rows_path(qapp, mod):
    from qtpy.QtWidgets import QApplication
    dlg = _dialog(mod, rows=[_refined(), _refined(name="nodir",
                                                  bundle_dir="")],
                  step2_models=[_step2()])
    try:
        btn = dlg._copy_btn
        assert btn.text() == "Copy path"
        assert not btn.isEnabled()          # nothing selected
        dlg._table.selectRow(_row_of(dlg, "refined", 0))
        assert btn.isEnabled()
        QApplication.clipboard().setText("")
        btn.click()
        assert QApplication.clipboard().text() == _refined()["bundle_dir"]
        dlg._table.selectRow(_row_of(dlg, "step2_run"))
        assert btn.isEnabled()
        btn.click()
        assert QApplication.clipboard().text() == _step2()["weights_path"]
        dlg._table.selectRow(_row_of(dlg, "refined", 1))    # no path
        assert not btn.isEnabled()
        dlg._table.selectRow(_row_of(dlg, "pretrained"))    # a name only
        assert not btn.isEnabled()
        dlg._table.clearSelection()
        assert not btn.isEnabled()
    finally:
        _close(dlg)


def test_copy_path_is_parented_in_the_window(qapp, mod):
    dlg = _dialog(mod)
    try:
        assert dlg._copy_btn.parent() is not None
        assert dlg._copy_btn.window() is dlg
    finally:
        _close(dlg)


# --------------------------------------------------------------- table


def test_the_table_wears_the_family_style(qapp, mod):
    from napari_epicycle.ui_shell.theme import (
        PANEL_GOLD, STEP4_ACCENT, themed_table_style,
    )
    for accent in (PANEL_GOLD, STEP4_ACCENT):
        dlg = _dialog(mod, accent=accent)
        try:
            assert dlg._table.styleSheet().startswith(
                themed_table_style(accent))
            assert not dlg._table.showGrid()
            # on the window's ground: the old dark table ground is gone
            assert "#1e1e2e" not in dlg._table.styleSheet()
            assert "#1e1e2e" not in dlg.styleSheet()
            assert dlg._table.parent() is not None
        finally:
            _close(dlg)


def test_the_section_rows_keep_their_band(qapp, mod):
    from qtpy.QtCore import Qt
    dlg = _dialog(mod)
    try:
        row = _row_of(dlg, "header")
        brush = dlg._table.item(row, 0).data(Qt.BackgroundRole)
        assert brush is not None
        assert brush.color().name() == "#3a3a3a"
        assert isinstance(dlg._table.itemDelegate(),
                          mod._SectionGroundDelegate)
    finally:
        _close(dlg)


def test_no_new_top_level_window(qapp, mod):
    from qtpy import sip
    from qtpy.QtWidgets import QApplication

    def _ptr(w):
        # by the C++ object, not id(): a window an earlier test left alive
        # can come back in a fresh Python wrapper with a new id()
        return int(sip.unwrapinstance(w))
    before = {_ptr(w) for w in QApplication.topLevelWidgets()}
    dlg = _dialog(mod, step2_models=[_step2()])
    try:
        new = [w for w in QApplication.topLevelWidgets()
               if _ptr(w) not in before]
        assert new == [dlg]
    finally:
        _close(dlg)


# --------------------------------------------------------------- sizes

_MEASURE = r"""
import os, sys
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
if os.path.isdir('C:/Windows/Fonts'):
    os.environ['QT_QPA_FONTDIR'] = 'C:/Windows/Fonts'
from qtpy.QtGui import QFont
from qtpy.QtWidgets import QApplication, QPushButton
app = QApplication([])
app.setFont(QFont('Segoe UI', 9))
from napari_epicycle.fusion_reconstruction.refinement_registry_dialog import (
    RefinementRegistryDialog)
from napari_epicycle.ui_shell.theme import STEP4_ACCENT
rows = [{'name': 'refined_2026-11-27_1405', 'mode': 'Both',
         'lateral_pairs': 48, 'axial_pairs': 36,
         'created': '2026-11-27T14:05:31+00:00', 'init_summary': '',
         'bundle_dir': 'C:/ws/b'}]
for accent, show_init in (('#d4a843', True), (STEP4_ACCENT, False)):
    d = RefinementRegistryDialog(rows=rows, accent=accent,
                                 show_init=show_init)
    d.show()
    for _ in range(5):
        app.processEvents()
    for b in d.findChildren(QPushButton):
        if not b.isVisible():
            continue
        fm = b.fontMetrics()
        need = fm.horizontalAdvance(b.text())
        if not b.icon().isNull():
            need += b.iconSize().width()
        print('BTN', repr(b.text()), b.width(), need, flush=True)
    print('WIN', accent, d.width(), d.height(), app.font().family(),
          flush=True)
    d.close()
os._exit(0)
"""


def test_buttons_are_wider_than_their_words_and_the_window_fits():
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run([sys.executable, "-c", _MEASURE], cwd=str(repo),
                          env=env, capture_output=True, text=True,
                          timeout=300)
    out = proc.stdout.splitlines()
    btns = [ln for ln in out if ln.startswith("BTN ")]
    wins = [ln for ln in out if ln.startswith("WIN ")]
    assert len(wins) == 2 and btns, (proc.returncode, proc.stdout[-1500:],
                                     proc.stderr[-3000:])
    for ln in btns:
        width, need = (int(x) for x in ln.rsplit(" ", 2)[1:])
        assert need > 0, ln              # the font was found
        assert width > need, ln
    assert any("'Copy path'" in ln for ln in btns)
    for ln in wins:
        parts = ln.split()
        height = int(parts[3])
        assert height + 40 <= 643, ln
        if sys.platform.startswith("win"):
            assert "Segoe" in ln, ln


# --------------------------------------------------------------- Step 3


def test_step3s_caller_passes_its_gold(monkeypatch):
    from napari_epicycle.fusion_reconstruction import controller as C
    from napari_epicycle.fusion_reconstruction import (
        refinement_registry_dialog as m,
    )
    from napari_epicycle.ui_shell.theme import PANEL_GOLD
    seen = {}

    def _fake_show(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(m.RefinementRegistryDialog, "show_dialog",
                        staticmethod(_fake_show))
    fake = SimpleNamespace(
        ui=SimpleNamespace(parent=lambda: None),
        _append_log=lambda *_a, **_k: None,
        _scan_refinement_model_registry=lambda: [],
        _list_all_model_sources=lambda: [],
        _registry_action_use=lambda r: None,
        _registry_action_open_folder=lambda r: None,
        _registry_action_set_init=lambda r: None,
    )
    C.FusionReconstructionController._on_view_refined_models_clicked(fake)
    assert seen.get("accent") == PANEL_GOLD
    assert seen.get("rows") == [] and seen.get("step2_models") == []
