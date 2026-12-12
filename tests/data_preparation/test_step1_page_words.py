"""Step 1's page words name what the page has (S1-0).

The sentences fixed here named hidden or retired controls ("Browse a
folder", "Draw Free or Draw Fixed", "until exported"), promised a save the
capture view does not have, called the background step a rolling ball (the
code always runs a white top-hat) and gave the bleach step three names.
The recipe chips showed the parameters' code keys.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from napari_epicycle.data_preparation import _step1_text as S1
from tests.data_preparation.test_ui import _FakeViewer

ROOT = Path(__file__).resolve().parents[2]
STEP1 = ROOT / "napari_epicycle" / "data_preparation"


def _string_literals(path: Path):
    """Every string constant of *path*'s code (docstrings and comments are
    not on screen, f-string pieces are)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    doc = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef,
                             ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value,
                                                          ast.Constant):
                doc.add(id(first.value))
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in doc]


def _all_page_strings():
    out = []
    for name in ("ui.py", "controller.py", "_step1_text.py",
                 "_capture_widget.py", "_largedata_config_dialog.py"):
        out += _string_literals(STEP1 / name)
    return out


# ── Qt-free: the words themselves ────────────────────────────────────

def test_the_sources_empty_line_names_the_visible_button():
    assert "+ Add" in S1.SOURCES_EMPTY
    assert "Browse" not in S1.SOURCES_EMPTY


def test_the_box_lines_name_box_mode_not_the_retired_draw_buttons():
    assert "Box mode" in S1.BOXES_EMPTY and "Add box" in S1.BOXES_EMPTY
    for s in _all_page_strings():
        assert "Draw Free" not in s and "Draw Fixed" not in s, s


def test_the_draw_line_says_extract_writes_at_once():
    assert "Extract checked" in S1.DRAW_DESC
    assert "export" not in S1.DRAW_DESC.lower()
    assert "Boxes stay editable until exported" not in " ".join(
        _all_page_strings())


def test_the_capture_tip_promises_no_save():
    assert "save" not in S1.CAPTURE_OPEN_TIP.lower()
    assert all("render + save image" not in s for s in _all_page_strings())


def test_the_background_step_is_named_a_white_top_hat():
    assert S1.op_label("background", "Rolling ball / white top-hat") == \
        "White top-hat (remove haze)"
    # the engine's background op is a white top-hat, never a rolling ball
    ops = (ROOT / "packages" / "epicycle_preprocessing" / "ops.py").read_text(
        encoding="utf-8")
    assert "white_tophat" in ops


def test_the_bleach_step_has_one_name():
    one = "Even out depth brightness"
    assert S1.op_label("bleach", "Bleach correction") == one
    assert S1.PREVIEW_BLEACH_ONE_SLICE.startswith(one)
    assert S1.PREVIEW_BLEACH_FEWER_SLICES.startswith(one)
    assert S1.PROGRESS_OP_LABELS["bleach"] == "Evening out depth brightness"
    for s in _all_page_strings():
        for old in ("Depth-brightness", "Evening depth brightness",
                    "Bleach correction"):
            assert old not in s, (old, s)


def test_an_op_without_its_own_name_keeps_the_registry_label():
    assert S1.op_label("gaussian", "Gaussian") == "Gaussian"
    assert S1.op_label("clahe", "CLAHE") == "CLAHE"
    assert S1.op_label("nothing") == "nothing"


def test_the_chip_words_are_plain():
    assert S1.param_label("sigma") == "blur σ"
    assert S1.param_label("kernel") == "kernel size"
    assert S1.param_label("on_non_decreasing") == "monotone"
    assert S1.param_label("radius") == "radius"
    assert S1.param_label("clip") == "clip"


def test_the_preview_notes_use_the_one_name():
    from napari_epicycle.data_preparation import controller as C
    recipe = {"channels": [[{"key": "bleach", "params": {}}]],
              "geometry": None}
    (note,) = C._preview_fidelity_notes(recipe, 1, (16, 64, 64),
                                        (200, 512, 512))
    assert note == S1.PREVIEW_BLEACH_FEWER_SLICES.format(
        crop_z=16, full_z=200,
        not_previewable=C._PREVIEW_UNFAITHFUL_NOT_PREVIEWABLE)
    (note,) = C._preview_fidelity_notes(recipe, 1, (1, 64, 64),
                                        (200, 512, 512))
    assert note.startswith("Even out depth brightness needs more than one")
    assert C._PROGRESS_OP_LABELS is S1.PROGRESS_OP_LABELS


# ── On the widget ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def app():
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def widget(app):
    from napari_epicycle.data_preparation.ui import DataPreparationWidget
    w = DataPreparationWidget(viewer=_FakeViewer())
    yield w
    w.setParent(None)


def test_the_widget_shows_the_fixed_lines(widget):
    assert widget.source_empty_label.text() == S1.SOURCES_EMPTY
    from qtpy.QtWidgets import QLabel
    texts = [lb.text() for lb in widget.findChildren(QLabel)]
    assert S1.DRAW_DESC in texts


def test_the_menu_shows_the_page_names(widget):
    widget.update_image_layer_list(["cad"])
    menu = widget._make_add_op_menu(0)
    texts = [a.text() for a in menu.actions() if a.text()]
    assert "White top-hat (remove haze)" in texts
    assert "Even out depth brightness" in texts
    assert not [t for t in texts if "Rolling ball" in t or "Bleach" in t]


@pytest.mark.parametrize("key, params, word", [
    ("gaussian", {"sigma": 1.5}, "blur σ"),
    ("clahe", {"clip": 0.01, "kernel": 64}, "kernel size"),
    ("bleach", {"model": "exp", "on_non_decreasing": "skip"}, "monotone"),
])
def test_a_chip_shows_the_plain_word_and_keeps_the_key(widget, key, params,
                                                       word):
    from packages.epicycle_preprocessing.recipe import IntensityStep
    from qtpy.QtWidgets import QLabel
    widget.update_image_layer_list(["cad"])
    step = IntensityStep(key, dict(params))
    chip = widget._make_intensity_chip(0, 0, step)
    texts = [lb.text() for lb in chip.findChildren(QLabel)]
    assert word in texts, texts
    for code in ("sigma", "kernel", "on_non_decreasing"):
        assert code not in texts, texts
    assert set(step.params) == set(params)


def test_the_capture_button_tip(widget):
    from qtpy.QtWidgets import QPushButton
    widget.controller.extracted_patches = {"p1": {"data": None}}
    widget.extracted_roi_list.addItem("p1")
    widget.library_box_list.refresh()
    lst = widget.library_box_list.list
    row = lst.itemWidget(lst.item(0))
    tips = [b.toolTip() for b in row.findChildren(QPushButton)]
    assert S1.CAPTURE_OPEN_TIP in tips, tips
