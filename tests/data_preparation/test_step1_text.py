"""Step 1's sentences live in ``data_preparation/_step1_text.py`` (S1-1).

Two halves, as Step 3's ``test_step3_pr_text_literals.py``:

* AST only: no sentence literal (three words or more) reaches the screen
  from the panel, the controller, the capture view or the large-data
  settings window -- a literal, an f-string, ``"..." + x``, either branch
  of ``a if c else b``, ``"...".format(...)`` and a local variable later
  shown all count, whether they reach ``setText`` / ``setToolTip`` /
  ``QLabel`` / a placeholder / a window title / a status setter / a
  message box.  The flow strip's two lines are the one exception (frozen
  by the owner).
* On the widgets: the page shows the constants.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from napari_epicycle.data_preparation import _step1_text as S1

ROOT = Path(__file__).resolve().parents[2]
STEP1 = ROOT / "napari_epicycle" / "data_preparation"
FILES = ("ui.py", "controller.py", "_capture_widget.py",
         "_largedata_config_dialog.py")

#: calls whose text argument reaches the screen -> the argument positions
SCREEN_CALLS = {
    "setToolTip": (0,), "setText": (0,), "QLabel": (0,),
    "setPlaceholderText": (0,), "setWindowTitle": (0,),
    "set_empty_text": (0,), "_set_export_status": (0,),
    "_set_preview_status": (0,), "_busy_show": (0,),
    "_view_swap_busy_show": (0,), "_busy_progress": (0,),
    "_set_source_status_amber": (0,), "_set_workspace_status_amber": (0,),
    "_report_state_problem": (0, 1), "question": (1, 2),
    "warning": (1, 2), "information": (1, 2), "critical": (1, 2),
    "themed_confirm": (1, 2), "themed_question": (1, 2),
    "themed_notice": (1, 2), "setFormat": (0,), "_show_3d_message": (0,),
    "getExistingDirectory": (1,), "getOpenFileName": (1,),
    "getSaveFileName": (1,), "addRow": (0,), "setLabel": (1,),
    "_add_pr_slider": (3,),
}
TEXT_KEYWORDS = {"text", "tooltip", "message", "title", "body", "detail"}
#: helpers whose returned words reach the screen (a status line's tail, the
#: progress line's ETA, the recipe's order hint and readouts)
RETURN_FUNCS = {"_fiji_hint_text", "_geometry_summary", "_format_recipe_stat",
                "_format_eta", "_label", "_freshness_note",
                "_hidden_layer_phrase", "start_up_refusal"}
#: the flow strip's words stay where they are (frozen by the owner)
FROZEN = {"Workspace → Load Data → ROI Capture → Review & Export",
          "Set workspace, load source TIFFs, draw ROI bounding boxes, "
          "extract patches, trim Z-range, then export."}


def _flat(node) -> str:
    if isinstance(node, ast.Constant):
        return node.value
    return "".join(v.value if isinstance(v, ast.Constant) else "{}"
                   for v in node.values)


def _is_sentence(text: str) -> bool:
    t = " ".join(text.split())
    if not re.search(r"[A-Za-z]", t) or t.startswith("["):
        return False
    if "{" in t and ";" in t:          # a style sheet
        return False
    return t.count(" ") >= 2 and t not in FROZEN


def _literals(expr):
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        yield expr
    elif isinstance(expr, ast.JoinedStr):
        yield expr
    elif isinstance(expr, ast.IfExp):
        yield from _literals(expr.body)
        yield from _literals(expr.orelse)
    elif isinstance(expr, ast.BoolOp):
        for v in expr.values:
            yield from _literals(v)
    elif isinstance(expr, ast.BinOp) and isinstance(expr.op,
                                                    (ast.Add, ast.Mod)):
        yield from _literals(expr.left)
        if isinstance(expr.op, ast.Add):
            yield from _literals(expr.right)
    elif isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) \
            and expr.func.attr == "format":
        yield from _literals(expr.func.value)


def _name(call):
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)


def screen_literals(path: Path):
    """[(line, text)] of the sentence literals *path* shows."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    funcs = [n for n in ast.walk(tree)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    out = []
    for fn in [tree] + funcs:
        body_nodes = list(ast.walk(fn))
        for call in body_nodes:
            if not isinstance(call, ast.Call) or \
                    _name(call) not in SCREEN_CALLS:
                continue
            args = [call.args[i] for i in SCREEN_CALLS[_name(call)]
                    if i < len(call.args)]
            args += [k.value for k in call.keywords
                     if k.arg in TEXT_KEYWORDS]
            for a in args:
                exprs = [a]
                if isinstance(a, ast.Name) and fn is not tree:
                    for st in body_nodes:
                        if isinstance(st, ast.Assign) and any(
                                isinstance(t, ast.Name) and t.id == a.id
                                for t in st.targets):
                            exprs.append(st.value)
                for e in exprs:
                    for lit in _literals(e):
                        if _is_sentence(_flat(lit)):
                            out.append((lit.lineno, _flat(lit)))
    # the helpers whose returned words the page shows
    for fn in funcs:
        if fn.name in RETURN_FUNCS:
            for r in ast.walk(fn):
                if isinstance(r, ast.Return) and r.value is not None:
                    for lit in _literals(r.value):
                        if _is_sentence(_flat(lit)):
                            out.append((lit.lineno, _flat(lit)))
    return sorted(set(out))


# ── AST: every sentence is a constant ────────────────────────────────

@pytest.mark.parametrize("name", FILES)
def test_no_sentence_literal_reaches_the_screen(name):
    found = screen_literals(STEP1 / name)
    assert not found, (
        f"{name} shows sentences that are not in _step1_text.py:\n" +
        "\n".join(f"  {ln}: {t!r}" for ln, t in found))


def test_the_detector_has_teeth(tmp_path):
    src = tmp_path / "panel.py"
    src.write_text(
        "def build(self, n):\n"
        "    self.a.setToolTip('Load the selected file now')\n"
        "    msg = f'Loaded {n} patches into the list'\n"
        "    self._set_export_status(msg)\n"
        "    self.b.setText('Ok' if n else 'Nothing to show here')\n"
        "    self.c.setText(S1.SOURCES_EMPTY)\n", encoding="utf-8")
    texts = [t for _ln, t in screen_literals(src)]
    assert texts == ["Load the selected file now",
                     "Loaded {} patches into the list",
                     "Nothing to show here"], texts


def test_the_flow_strip_is_left_where_it_is():
    """Frozen by the owner: its two lines stay literal in ``ui.py``."""
    tree = ast.parse((STEP1 / "ui.py").read_text(encoding="utf-8"))
    shown = {_flat(n) for n in ast.walk(tree)
             if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for line in FROZEN:
        assert line in shown, line


# ── The module itself ────────────────────────────────────────────────

def _module_tree():
    return ast.parse((STEP1 / "_step1_text.py").read_text(encoding="utf-8"))


def test_the_module_is_qt_free():
    for node in ast.walk(_module_tree()):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or node.names[0].name
            assert not re.match(r"(qtpy|PyQt|PySide|napari)", mod or ""), mod


def test_every_constant_has_its_comment():
    """Each constant says where it is shown: a ``#:`` line right above it."""
    lines = (STEP1 / "_step1_text.py").read_text(
        encoding="utf-8").splitlines()
    bare = []
    for node in _module_tree().body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and \
                isinstance(node.targets[0], ast.Name) and \
                node.targets[0].id.isupper():
            above = lines[node.lineno - 2].strip() if node.lineno > 1 else ""
            if not above.startswith("#:") and not (
                    above.startswith("#") and lines[node.lineno - 3]
                    .strip().startswith("#:")):
                bare.append(node.targets[0].id)
    assert not bare, bare


def test_no_two_constants_hold_the_same_words():
    seen = {}
    dup = []
    for k, v in vars(S1).items():
        if k.isupper() and isinstance(v, str):
            if v in seen:
                dup.append((seen[v], k))
            seen[v] = k
    assert not dup, dup


def test_the_old_module_names_still_import():
    """Tests and other steps import these by their old names."""
    from napari_epicycle.data_preparation import ui as U
    from napari_epicycle.data_preparation import controller as C
    assert U.VOXEL_Z_ASSUMED_TIP is S1.VOXEL_Z_ASSUMED_TIP
    assert U.VOXEL_Z_DEFAULT_DEPTH_TIP is S1.VOXEL_Z_DEFAULT_DEPTH_TIP
    assert U._BOX_LEGEND is S1.BOX_LEGEND
    assert C._PREVIEW_EDGE_CAVEAT is S1.PREVIEW_EDGE_CAVEAT
    assert C._PREVIEW_UNFAITHFUL_NOT_PREVIEWABLE is \
        S1.PREVIEW_NOT_PREVIEWABLE
    assert C._PROGRESS_OP_LABELS is S1.PROGRESS_OP_LABELS


# ── On the widgets ───────────────────────────────────────────────────

@pytest.fixture(scope="module")
def app():
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def widget(app):
    from tests.data_preparation.test_ui import _FakeViewer
    from napari_epicycle.data_preparation.ui import DataPreparationWidget
    w = DataPreparationWidget(viewer=_FakeViewer())
    yield w
    w.setParent(None)


def test_the_session_panel_shows_the_constants(widget):
    assert widget.add_source_button.toolTip() == S1.ADD_SOURCE_BTN_TIP
    assert widget.browse_button.toolTip() == S1.BROWSE_BTN_TIP
    assert widget.output_file_path.placeholderText() == \
        S1.OUTPUT_FILE_PATH_PLACEHOLDER
    assert widget.display_name_edit.placeholderText() == \
        S1.DISPLAY_NAME_EDIT_PLACEHOLDER
    assert widget.display_name_edit.toolTip() == S1.DISPLAY_NAME_EDIT_TIP
    assert widget.source_empty_label.text() == S1.SOURCES_EMPTY


def test_the_load_panel_shows_the_constants(widget):
    assert widget.load_source_button.toolTip() == S1.LOAD_SOURCE_BTN_TIP
    assert widget.unload_source_button.toolTip() == S1.UNLOAD_SOURCE_BTN_TIP
    assert widget.axis_order_combo.toolTip() == S1.AXIS_ORDER_COMBO_TIP
    assert widget.voxel_source_label.text() == S1.VOXEL_SOURCE_NONE
    assert widget.view_raw_button.toolTip() == S1.VIEW_RAW_BTN_TIP


def test_the_draw_and_review_panels_show_the_constants(widget):
    from qtpy.QtWidgets import QLabel
    assert widget.box3d_mode_button.toolTip() == S1.BOX3D_MODE_BTN_TIP
    assert widget.box_add_button.toolTip() == S1.BOX_ADD_BTN_TIP
    assert widget.geometry_target_label.text() == S1.GEOMETRY_NO_BOX
    texts = {lb.text() for lb in widget.findChildren(QLabel)}
    assert S1.DRAW_DESC in texts
    assert S1.LIBRARY_DESC in texts


@pytest.mark.parametrize("make, const", [
    (lambda root: None, "WORKSPACE_STATUS_DIRECTORY_EXISTS_EMPTY"),
    (lambda root: (root / "step1_state.json").write_text("{}"),
     "WORKSPACE_STATUS_EXISTING_WORKSPACE_NO"),
])
def test_the_workspace_status_lines_are_the_constants(widget, tmp_path, make,
                                                      const):
    make(tmp_path)
    widget._update_workspace_status(str(tmp_path))
    assert widget.workspace_status_label.text() == getattr(S1, const)


def test_the_workspace_status_counts_fill_their_template(widget, tmp_path):
    (tmp_path / "a.tif").write_bytes(b"")
    (tmp_path / "a_metadata.json").write_text("{}")
    widget._update_workspace_status(str(tmp_path))
    assert widget.workspace_status_label.text() == \
        S1.WORKSPACE_STATUS_EXISTING_WORKSPACE_PATCH.format(n=1, n2=1)
    widget._update_workspace_status(str(tmp_path / "missing"))
    assert widget.workspace_status_label.text() == \
        S1.WORKSPACE_STATUS_DIRECTORY_DOES_NOT


def test_the_large_data_settings_window_shows_the_constants(app):
    from qtpy.QtWidgets import QLabel
    from napari_epicycle.data_preparation._largedata_config_dialog import (
        LargeDataConfigDialog)
    dlg = LargeDataConfigDialog(None, cpu_count=8, total_ram_bytes=16 << 30,
                                avail_ram_bytes=8 << 30)
    try:
        assert dlg.windowTitle() == S1.LD_TITLE
        texts = {lb.text() for lb in dlg.findChildren(QLabel)}
        assert S1.LD_INTRO in texts
        head = re.compile(".+?".join(
            re.escape(p) for p in re.split(
                r"\{[^{}]*\}", S1.LD_DETECTED)) + "$")
        assert any(head.match(t) for t in texts), texts
    finally:
        dlg.deleteLater()
