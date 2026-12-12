"""The Curate box's own words (no QApplication): the line under its title,
its buttons' help lines and the Reset question's line for the feature
tables.  They say what happens to the labels, in the Curate guide's words
(``docs/guides/step3_curation_curate.md``), so a reworded line turns this
red until the guide follows.

The panel is read from ``ui.py``'s source with ``ast`` (which call gets
which constant); the Reset question runs the real handler on the stand-in
of ``test_step3_reset_active_patch``.
"""
import ast
from pathlib import Path

from napari_epicycle.fusion_reconstruction import _step3_pr_text as P

from .test_step3_reset_active_patch import CTL, _make, boxes  # noqa: F401

UI = (Path(__file__).resolve().parents[2] / "napari_epicycle"
      / "fusion_reconstruction" / "ui.py")

WORDS = {
    "S3_CURATE_DESC":
        "Click a patch, open it in the 3D annotator, fix its labels, then "
        "save.",
    "S3_CURATE_SAVE_TIP":
        "Write this patch's labels and tiers to file. Clickable while a "
        "change is unsaved.",
    "S3_CURATE_UNDO_TIP":
        "Take back the last edit, delete or navigator mark, up to 20 steps. "
        "Tier changes on the plot: Undo assign.",
    "S3_CURATE_ACCEPT_TIP":
        "Save, then sign this patch off as accepted. New Predict and "
        "Reconstruct runs skip it.",
    "S3_CURATE_FINALIZE_TIP":
        "Save, then set this patch to finalized: its labels become training "
        "data in Model Refinement, and new runs skip it.",
    "S3_CURATE_RESET_TIP":
        "Delete the selected patches' 3D labels, edits and feature table "
        "with tiers. Only the 2D predictions stay, to reconstruct again.",
    "S3_CURATE_COMMIT_TIP":
        "Delete every label in the garbage tier, then save the patch. It "
        "asks nothing first, and Undo cannot bring them back.",
    "S3_RESET_TABLES_LINE":
        "• Their feature tables, tiers included, are deleted too.",
}

#: button attribute -> the constant its help line reads
TIPS = {
    "save_curation_btn": "S3_CURATE_SAVE_TIP",
    "undo_curation_btn": "S3_CURATE_UNDO_TIP",
    "accept_annotation_button": "S3_CURATE_ACCEPT_TIP",
    "finalize_labels_button": "S3_CURATE_FINALIZE_TIP",
    "reset_to_predicted_btn": "S3_CURATE_RESET_TIP",
    "commit_triage_btn": "S3_CURATE_COMMIT_TIP",
}

#: the words these lines replaced (they said "persist", "CSV", "disk", and
#: that Reset overwrites what it really deletes)
OLD = (
    "Open 3D annotator to edit labels and assign triage tiers.",
    "Persist current mask and CSV to disk",
    "Undo last curation action",
    "Existing reconstruction artifacts will be overwritten.",
    "Discard garbage labels, save tier assignments",
)


def _panel_builder() -> ast.FunctionDef:
    tree = ast.parse(UI.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and \
                node.name == "_create_curation_panel":
            return node
    raise AssertionError("_create_curation_panel not found in ui.py")


def _prt_name(arg):
    """``_PRT.NAME`` -> ``NAME``; anything else -> None."""
    if isinstance(arg, ast.Attribute) and isinstance(arg.value, ast.Name) \
            and arg.value.id == "_PRT":
        return arg.attr
    return None


def test_the_words_are_the_guides():
    for name, text in WORDS.items():
        assert getattr(P, name) == text, name


def test_every_line_is_short_and_plain():
    for name in WORDS:
        text = getattr(P, name)
        assert len(text) <= 130, name
        for word in ("CSV", "disk", "persist", "Persist", "artifacts"):
            assert word not in text, (name, word)


def test_each_button_reads_its_line():
    got = {}
    desc = False
    for node in ast.walk(_panel_builder()):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "setToolTip" \
                and node.args and isinstance(f.value, ast.Attribute):
            name = _prt_name(node.args[0])
            if name is not None:
                got[f.value.attr] = name
        if isinstance(f, ast.Name) and f.id == "QLabel" and node.args \
                and _prt_name(node.args[0]) == "S3_CURATE_DESC":
            desc = True
    assert desc, "the Curate line is not S3_CURATE_DESC"
    for button, const in TIPS.items():
        assert got.get(button) == const, (button, got.get(button))


def test_the_old_words_are_gone():
    src = UI.read_text(encoding="utf-8")
    for old in OLD:
        assert old not in src, old


def test_the_reset_question_names_the_feature_tables(boxes):  # noqa: F811
    b = _make(["b.tif"], active="a.tif")
    CTL._on_reset_to_predicted(b)
    text = boxes.question.call_args[0][2]
    assert P.S3_RESET_TABLES_LINE in text
    # the open-patch line keeps its own rule
    assert "will be closed" not in text
