"""Step 1's launched windows wear the settings-dialog family in Step 1's blue.

One look for every step, told apart by the accent only: the dialog ground,
a 13 px title row that stays in view, the form scrolling under it on a short
screen, the Cancel / confirm pair at the foot (each button wider than its
word), painted dropdown lists, the radios in the accent, no glyphs, and
every widget parented to its window.  Covered: Large-data settings,
Resample, the big-stack decision, the layout migration (prompt and result
notice), the three Yes / No questions, the "already used later" confirm and
the Export confirm.  Step 2's own migration window stays amber.
Qt-backed (offscreen).
"""
from __future__ import annotations

import inspect
import os
import re
import types
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

ROOT = Path(__file__).resolve().parents[2]
STEP1 = ROOT / "napari_epicycle" / "data_preparation"
_GB = 1024 ** 3


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    # napari's viewer turns this on, so a style sheet font reaches children
    attr = Qt.ApplicationAttribute.AA_UseStyleSheetPropagationInWidgetStyles
    before = QApplication.testAttribute(attr)
    QApplication.setAttribute(attr, True)
    yield app
    QApplication.setAttribute(attr, before)


def _pump(app, n=6):
    for _ in range(n):
        app.processEvents()


@pytest.fixture
def screen(monkeypatch):
    """Set the free screen height the Step 1 windows fit themselves to."""
    from qtpy.QtCore import QRect
    from napari_epicycle.data_preparation import _dialog_frame as F

    def _set(height, width=1280):
        monkeypatch.setattr(F, "available_rect",
                            lambda _dlg: QRect(0, 0, width, height))
    _set(1032, 2304)
    return _set


@pytest.fixture
def captured(monkeypatch, app):
    """Replace ``QDialog.exec_`` with a show + record; *answer* (a callable
    taking the dialog) decides the result, 0 by default."""
    from qtpy.QtWidgets import QDialog

    state = {"dialogs": [], "answer": None, "tops": []}

    def _exec(self, *a, **k):
        self.show()
        _pump(app)
        state["dialogs"].append(self)
        state["tops"].append(_tops())
        ans = state["answer"]
        result = ans(self) if ans else 0
        self.hide()
        return result

    monkeypatch.setattr(QDialog, "exec_", _exec)
    monkeypatch.setattr(QDialog, "exec", _exec)
    return state


@pytest.fixture
def widget(app):
    from tests.data_preparation.test_ui import _FakeViewer
    from napari_epicycle.data_preparation.ui import DataPreparationWidget

    w = DataPreparationWidget(viewer=_FakeViewer())
    yield w
    w.setParent(None)


# ------------------------------------------------------------------ helpers

def _theme():
    from napari_epicycle.ui_shell import theme
    return theme


def _blue_confirm():
    t = _theme()
    return t.dialog_confirm_btn_style(t.STEP1_ACCENT)


def _assert_family(dlg, frame, *, confirm, cancel_like):
    """The shared checks: the blue sheet, the fixed title row, the foot
    buttons wider than their words."""
    t = _theme()

    sheet = dlg.styleSheet()
    assert t.settings_dialog_style(t.STEP1_ACCENT) in sheet
    assert t.dialog_popup_style(t.STEP1_ACCENT) in sheet
    # the title row is not in the scroll area: it never scrolls away
    assert frame.title.styleSheet() == t.DIALOG_TITLE_STYLE
    assert frame.title.text() == dlg.windowTitle()
    assert not frame.scroll.isAncestorOf(frame.title)
    for btn in [confirm, *cancel_like]:
        assert not frame.scroll.isAncestorOf(btn)
        words = btn.fontMetrics().horizontalAdvance(btn.text())
        assert btn.minimumWidth() > words, btn.text()
        assert btn.width() >= btn.minimumWidth(), btn.text()
    assert confirm.styleSheet() == _blue_confirm()
    for btn in cancel_like:
        assert btn.styleSheet() == t._DIALOG_BTN_CANCEL, btn.text()


def _assert_fits(dlg, frame, screen_h):
    from napari_epicycle.data_preparation._dialog_frame import FRAME_ROOM

    assert dlg.height() + FRAME_ROOM <= screen_h, dlg.height()
    rect = dlg.rect()
    i = 0
    while frame.foot.itemAt(i) is not None:
        w = frame.foot.itemAt(i).widget()
        i += 1
        if w is None or not w.isVisible():
            continue
        tl = w.mapTo(dlg, w.rect().topLeft())
        br = w.mapTo(dlg, w.rect().bottomRight())
        assert rect.contains(tl) and rect.contains(br), w.text()


def _is_glyph(ch: str) -> bool:
    cp = ord(ch)
    return (0x2190 <= cp <= 0x23FF or 0x2600 <= cp <= 0x27BF
            or 0x2B00 <= cp <= 0x2BFF or cp == 0xFE0F
            or 0x1F000 <= cp <= 0x1FAFF)


def _screen_strings(dlg):
    from qtpy.QtWidgets import QAbstractButton, QComboBox, QGroupBox, QLabel
    out = [dlg.windowTitle()]
    for w in dlg.findChildren((QLabel, QAbstractButton, QComboBox,
                               QGroupBox)):
        out.append(w.toolTip())
        if isinstance(w, (QLabel, QAbstractButton)):
            out.append(w.text())
        if isinstance(w, QGroupBox):
            out.append(w.title())
        if isinstance(w, QComboBox):
            out.extend(w.itemText(i) for i in range(w.count()))
    return out


def _no_glyphs(dlg):
    bad = sorted({s for s in _screen_strings(dlg)
                  if any(_is_glyph(c) for c in s)})
    assert not bad, bad


#: Qt's own windows (a dropdown's popup, a tooltip), never ours
_QT_INTERNAL = ("QComboBoxPrivateContainer", "QTipLabel", "QMenu")


def _ptr(w) -> int:
    try:
        from qtpy import sip
    except ImportError:            # pragma: no cover
        import sip
    return int(sip.unwrapinstance(w))


def _tops():
    """Every window open now (a parented dialog is a window too).  A
    combo's popup container is Qt's own, not a stray window: PyQt names
    its type ``QFrame`` (the private class is not wrapped), so it is
    told by its owner, the combo."""
    from qtpy.QtWidgets import QApplication, QComboBox
    return {_ptr(w) for w in QApplication.topLevelWidgets()
            if type(w).__name__ not in _QT_INTERNAL
            and not isinstance(w.parent(), QComboBox)}


# ------------------------------------------------------- Large-data settings

def _largedata(app):
    from napari_epicycle.data_preparation._largedata_config_dialog import (
        LargeDataConfigDialog)
    d = LargeDataConfigDialog(None, cpu_count=20,
                              total_ram_bytes=512 * _GB,
                              avail_ram_bytes=420 * _GB,
                              source_shape=(2, 400, 8192, 8192))
    d.show()
    _pump(app)
    return d


def test_large_data_settings_wear_the_blue_family(app, screen):
    from qtpy.QtWidgets import QFormLayout, QGroupBox, QLabel

    from napari_epicycle.data_preparation import _step1_text as S1
    t = _theme()

    before = _tops()
    d = _largedata(app)
    try:
        assert _tops() - before == {_ptr(d)}        # nothing else top-level
        _assert_family(d, d._frame, confirm=d.ok_button,
                       cancel_like=[d.cancel_button])
        assert d.windowTitle() == S1.LD_TITLE
        # one group, one label column: the preset and the four knobs share
        # one form
        groups = d.findChildren(QGroupBox)
        assert len(groups) == 1
        assert groups[0].objectName() == t.DIALOG_GROUP_OBJECT
        form = groups[0].layout()
        # no form nested inside the group's own (findChildren finds that
        # one too: a widget's layout is its child)
        forms = [f for f in groups[0].findChildren(QFormLayout)
                 if f is not form]
        assert isinstance(form, QFormLayout) and not forms
        fields = [form.itemAt(r, QFormLayout.FieldRole).widget()
                  for r in range(form.rowCount())]
        assert fields == [d.preset_combo, d.workers_spin, d.chunk_combo,
                          d.downsample_spin, d.min_size_spin]
        # the "Detected" line is a readout in the body, not an amber heading
        detected = [lb for lb in d.findChildren(QLabel)
                    if lb.text().startswith("Detected:")]
        assert len(detected) == 1
        assert d._frame.scroll.isAncestorOf(detected[0])
        assert t.PANEL_GOLD not in detected[0].styleSheet()
        _no_glyphs(d)
        # painted dropdown lists
        assert d.preset_combo.view().palette().color(
            d.preset_combo.view().backgroundRole()).alpha() == 255
    finally:
        d.deleteLater()


@pytest.mark.parametrize("screen_h", [643, 300])
def test_large_data_settings_fit_a_short_screen(app, screen, screen_h):
    screen(screen_h)
    d = _largedata(app)
    try:
        _assert_fits(d, d._frame, screen_h)
        if screen_h == 300:
            # the form scrolls between the title and the buttons
            assert d._frame.scroll.verticalScrollBar().maximum() > 0
        else:
            assert d._frame.scroll.verticalScrollBar().maximum() == 0
    finally:
        d.deleteLater()


def test_large_data_settings_behave_as_before(app, screen):
    d = _largedata(app)
    try:
        assert d.get_config()["preset"] == "balanced"
        assert not d.workers_spin.isEnabled()
        d.preset_combo.setCurrentText("Custom")
        assert d.workers_spin.isEnabled()
        d.ok_button.click()
        assert d.result() == 1                    # accepted
    finally:
        d.deleteLater()


# ------------------------------------------------------------- Resample

def _with_geometry(widget):
    from packages.epicycle_preprocessing.recipe import (
        GeometryStep, IntensityStep, Recipe, default_geometry_config)
    widget._recipe = Recipe(
        channels=[[IntensityStep("gaussian", {"sigma": 1.5})], []],
        geometry=GeometryStep("isotropic", 1, default_geometry_config()))
    widget._refresh_recipe_view = lambda *a, **k: None
    widget._notify_recipe_edited = lambda *a, **k: None


def _frame_of(dlg):
    """Rebuild the Frame tuple of a window built by ``build_frame``."""
    from qtpy.QtWidgets import QHBoxLayout, QLabel, QScrollArea
    from napari_epicycle.data_preparation._dialog_frame import (
        Frame, SCROLL_OBJECT)
    root = dlg.layout()
    title = root.itemAt(0).widget()
    scroll = root.itemAt(1).widget()
    foot = root.itemAt(2).layout()
    assert isinstance(title, QLabel) and isinstance(scroll, QScrollArea)
    assert scroll.objectName() == SCROLL_OBJECT
    assert isinstance(foot, QHBoxLayout)
    body = scroll.widget()
    return Frame(title, scroll, body, body.layout(), foot)


def _foot_buttons(frame):
    out = []
    i = 0
    while frame.foot.itemAt(i) is not None:
        w = frame.foot.itemAt(i).widget()
        i += 1
        if w is not None and not w.isHidden():
            out.append(w)
    return out


def test_resample_wears_the_blue_family(app, widget, screen, captured):
    from qtpy.QtWidgets import QDoubleSpinBox, QRadioButton

    from napari_epicycle.data_preparation import _dialog_frame as F
    t = _theme()
    _with_geometry(widget)
    before = _tops()
    widget._show_geometry_config_dialog()
    dlg = captured["dialogs"][0]
    assert captured["tops"][0] - before == {_ptr(dlg)}  # it alone
    assert dlg.parent() is widget
    frame = _frame_of(dlg)
    cancel, done = _foot_buttons(frame)
    assert (cancel.text(), done.text()) == ("Cancel", "Done")
    _assert_family(dlg, frame, confirm=done, cancel_like=[cancel])
    # the radios in Step 1's blue, not napari's or amber
    assert F.radio_style(t.STEP1_ACCENT) in dlg.styleSheet()
    assert t.STEP1_ACCENT in F.radio_style(t.STEP1_ACCENT)
    assert t.PANEL_GOLD not in F.radio_style(t.STEP1_ACCENT)
    assert len(dlg.findChildren(QRadioButton)) == 2
    # every number shows its longest value: no fixed 66 px box
    for spin in dlg.findChildren(QDoubleSpinBox):
        assert spin.width() > 66
        assert spin.minimumWidth() == spin.maximumWidth()
    _no_glyphs(dlg)
    _assert_fits(dlg, frame, 1032)


def test_resample_per_axis_fits_without_a_jump_and_done_applies(
        app, widget, screen, captured):
    from qtpy.QtWidgets import QRadioButton

    screen(643)
    _with_geometry(widget)

    def _answer(dlg):
        radios = {r.text(): r for r in dlg.findChildren(QRadioButton)}
        width = dlg.width()
        radios["Per-axis"].setChecked(True)
        _pump(app)
        # the Factors row fits in the width the window opened with
        assert dlg.width() == width
        body = _frame_of(dlg).body
        assert body.sizeHint().width() <= _frame_of(dlg).scroll.width()
        return 1                                   # Done

    captured["answer"] = _answer
    widget._show_geometry_config_dialog()
    assert widget._recipe.geometry.config["mode"] == "aniso"


# ------------------------------------------------------- Big stack decision

_ROUTE = {"nbytes": 610 * _GB, "proc_peak": 1300 * _GB}


def test_big_stack_wears_the_blue_family_and_keeps_its_answers(
        app, widget, screen, captured):
    from qtpy.QtWidgets import QDialogButtonBox

    screen(643)
    route = dict(_ROUTE, view="MEMMAP")
    before = _tops()
    assert widget.confirm_non_eager_load("D:/data/stack.tif", route) is False
    dlg = captured["dialogs"][-1]
    assert captured["tops"][-1] - before == {_ptr(dlg)}  # it alone
    assert dlg.parent() is widget
    frame = _frame_of(dlg)
    cancel, mmap = _foot_buttons(frame)
    assert (cancel.text(), mmap.text()) == ("Cancel load",
                                            "Load memory-mapped")
    assert mmap.isDefault()
    _assert_family(dlg, frame, confirm=mmap, cancel_like=[cancel])
    assert not dlg.findChildren(QDialogButtonBox)
    assert "stack.tif" in [w.text() for w in
                           frame.body.findChildren(type(frame.title))]
    _no_glyphs(dlg)
    _assert_fits(dlg, frame, 643)

    # choosing the memory-mapped load is the one True answer
    captured["answer"] = lambda d: (_foot_buttons(_frame_of(d))[1].click(),
                                    d.result())[1]
    assert widget.confirm_non_eager_load("D:/data/stack.tif", route) is True


def test_big_stack_compressed_offers_only_cancel(app, widget, captured):
    route = dict(_ROUTE, view="DASK")
    assert widget.confirm_non_eager_load("D:/data/stack.tif", route) is False
    frame = _frame_of(captured["dialogs"][-1])
    visible = _foot_buttons(frame)
    assert [b.text() for b in visible] == ["Cancel load"]


# ----------------------------------------------------------- the migration

def _plan():
    from napari_epicycle.data_preparation import _migrate_step1_layout as L
    ws = Path("C:/ws")
    plan = L.MigrationPlan(workspace=ws)
    for i in range(1, 4):
        n = f"P_{i}"
        plan.patches.append(L.PatchMigration(
            n, L.FileMove(ws / f"{n}.tif", ws / "a" / f"{n}.tif"),
            L.FileMove(ws / f"{n}_metadata.json",
                       ws / "a" / f"{n}_metadata.json"), True))
    plan.conflicts.append("Q_2")
    return plan


@pytest.mark.parametrize("screen_h", [643, 300])
def test_migration_prompt_wears_the_blue_family(app, screen, screen_h):
    from napari_epicycle.data_preparation._migrate_step1_dialog import (
        _MigrationPromptDialog, UserChoice)

    screen(screen_h)
    before = _tops()
    d = _MigrationPromptDialog(None, _plan(), accent="blue")
    d.show()
    _pump(app)
    try:
        assert _tops() - before == {_ptr(d)}
        _assert_family(d, d._frame, confirm=d.migrate_button,
                       cancel_like=[d.skip_button, d.never_button])
        _assert_fits(d, d._frame, screen_h)
        _no_glyphs(d)
        d.never_button.click()
        assert d.choice == UserChoice.SKIP_FOREVER
    finally:
        d.deleteLater()


def test_migration_prompt_default_accent_stays_amber(app, screen):
    from napari_epicycle.data_preparation._migrate_step1_dialog import (
        _MigrationPromptDialog)
    t = _theme()
    d = _MigrationPromptDialog(None, _plan())
    try:
        assert d.migrate_button.styleSheet() == t._DIALOG_BTN_CONFIRM
        assert t.settings_dialog_style(t.AMBER) in d.styleSheet()
    finally:
        d.deleteLater()


@pytest.mark.parametrize("ok", [True, False])
def test_migration_flow_carries_the_accent_to_the_result_notice(
        app, monkeypatch, captured, ok):
    from napari_epicycle.data_preparation import _migrate_step1_dialog as M

    seen = []
    monkeypatch.setattr(M, "themed_notice",
                        lambda parent, title, text, **k: seen.append(
                            (title, text, k)))
    monkeypatch.setattr(M.mlogic, "plan_migration", lambda ws: _plan())
    monkeypatch.setattr(M.mlogic, "is_migration_skipped", lambda ws: False)
    if ok:
        monkeypatch.setattr(
            M.mlogic, "execute_migration",
            lambda plan: types.SimpleNamespace(moved=3, conflicts=[],
                                               skipped=[], backup_dir=None))
    else:
        def _boom(plan):
            raise OSError("disk full")
        monkeypatch.setattr(M.mlogic, "execute_migration", _boom)

    def _click_migrate(dlg):
        assert dlg.migrate_button.styleSheet() == _blue_confirm()
        dlg.migrate_button.click()
        return 1
    captured["answer"] = _click_migrate

    choice, _result = M.prompt_and_migrate_if_needed(
        None, "C:/ws", accent="blue")
    assert choice == M.UserChoice.MIGRATE
    (title, text, kw), = seen
    assert kw == {"accent": "blue"}
    if ok:
        assert title == "Step 1 Migration — Complete"
        assert text.startswith("Migration complete.\n\nMoved 3 patch(es)")
    else:
        assert title == "Step 1 Migration — Failed"
        assert "Error: OSError: disk full" in text


def test_migration_result_notice_is_the_family_notice(app, screen, captured):
    from napari_epicycle.data_preparation import _migrate_step1_dialog as M

    M._show_result_dialog(None, success=True, accent="blue",
                          result=types.SimpleNamespace(
                              moved=2, conflicts=[], skipped=[],
                              backup_dir=None))
    dlg = captured["dialogs"][-1]
    from qtpy.QtWidgets import QPushButton
    (ok,) = dlg.findChildren(QPushButton)
    assert ok.text() == "OK"
    assert ok.styleSheet() == _blue_confirm()
    assert dlg.windowTitle() == "Step 1 Migration — Complete"


def test_step1_caller_asks_in_blue_and_step2_keeps_its_own_amber_window(app):
    src = (STEP1 / "controller.py").read_text(encoding="utf-8")
    assert re.search(r"prompt_and_migrate_if_needed\(\s*self\.widget,\s*"
                     r"workspace,\s*accent=\"blue\"\)", src)
    # Step 2's split-to-flat window is its own class (not Step 1's): it
    # keeps the amber confirm
    from qtpy.QtWidgets import QPushButton
    from napari_epicycle.hitl_training_annotation import (
        _migrate_split_to_flat as L2)
    from napari_epicycle.hitl_training_annotation import (
        _migrate_split_to_flat_dialog as D2)
    assert "_migrate_step1_dialog" not in Path(D2.__file__).read_text(
        encoding="utf-8")
    d = D2._MigrationPromptDialog(None, L2.SplitToFlatPlan(workspace=Path(
        "C:/ws")))
    try:
        migrate = [b for b in d.findChildren(QPushButton)
                   if b.text() == "Migrate Now"]
        assert migrate and migrate[0].styleSheet() == \
            _theme()._DIALOG_BTN_CONFIRM
    finally:
        d.deleteLater()


# ------------------------------------------- the questions and the confirms

def test_no_native_message_box_is_left_in_step1(app):
    for name in ("controller.py", "ui.py", "_migrate_step1_dialog.py",
                 "_largedata_config_dialog.py"):
        text = (STEP1 / name).read_text(encoding="utf-8")
        assert "QMessageBox" not in text, name
        assert "QDialogButtonBox" not in text, name


def test_the_same_image_question_is_the_blue_family_question(
        app, monkeypatch):
    from napari_epicycle.data_preparation.controller import (
        DataPreparationController as C)
    from napari_epicycle.data_preparation import _step1_text as S1
    t = _theme()

    seen = []

    def _q(parent, title, message, **k):
        seen.append((title, message, k))
        return True
    monkeypatch.setattr(t, "themed_question", _q)
    c = types.SimpleNamespace(widget=None, _shape_label=C._shape_label)
    assert C._confirm_shape_mismatch(c, "a.tif", (4, 8, 8), (2, 8, 8)) is True
    (title, message, kw), = seen
    assert title == S1.ASK_SAME_IMAGE
    assert "a.tif" in message
    # Yes / No with No the default (the family question's own default)
    assert kw == {"accent": "blue"}


def test_trim_asks_in_blue_and_delete_in_red():
    from napari_epicycle.data_preparation.controller import (
        DataPreparationController as C)
    # a delete asks in red, as its "used later" confirm does
    for fn, title, accent in (
            (C._on_set_zrange_clicked, '"Trim patch?"', "blue"),
            (C._on_delete_patch, '"Delete patch?"', "red")):
        src = inspect.getsource(fn)
        call = re.search(r"themed_question\((.*?)\):", src, re.S).group(1)
        assert title in call, fn.__name__
        assert f'accent="{accent}"' in call, fn.__name__
        assert "default=" not in call, fn.__name__        # No stays default


def test_the_export_confirm_is_blue(app, monkeypatch):
    from napari_epicycle.data_preparation.controller import (
        DataPreparationController as C)
    t = _theme()
    seen = []
    monkeypatch.setattr(t, "themed_confirm",
                        lambda *a, **k: seen.append(k) or True)
    field = types.SimpleNamespace(text=lambda: "C:/ws")
    c = types.SimpleNamespace(
        widget=types.SimpleNamespace(output_file_path=field))
    assert C._confirm_export(c, ["P_1", "P_2"]) is True
    assert seen[0]["accent"] == "blue"
    assert seen[0]["confirm_text"] == "Export 2"


def test_the_step1_windows_name_no_colour_of_their_own():
    for name in ("_dialog_frame.py", "_largedata_config_dialog.py",
                 "_migrate_step1_dialog.py"):
        text = (STEP1 / name).read_text(encoding="utf-8")
        hexes = re.findall(r"#[0-9a-fA-F]{3}(?:[0-9a-fA-F]{3})?"
                           r"(?![0-9A-Za-z_])", text)
        assert not hexes, (name, hexes)
        assert not re.search(r"rgba?\(", text), name
        assert "QGroupBox(" not in text, name
