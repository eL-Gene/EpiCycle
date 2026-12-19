"""Every bold name in a quick card is a real on-screen name (Qt-free).

A card says **Place box**, **Update as I click**, **Accept (n)**: each bold
run promises a control the reader will find.  The names are read from the
code's on-screen constants WITHOUT importing it: every string literal (not a
docstring) of the step panels' text modules, the panels and dialogs, the
theme and the Add engine's labels, parsed with ``ast``.  A literal with
``{}`` placeholders matches any filled value (``"Accept ({})"`` matches
``Accept (n)``).  Keys, clicks and the screen's symbols are allowed by the
short list in ``fixtures/help_card_names_allowed.txt``.

A guide listed in ``GUIDE_SOURCES`` is held to its own panels first: a bold
name found only in another panel's file fails with that file named (a name
that existed ANYWHERE used to pass, so a word from another tool could stand
in for the control the card means).  The allow-list of keys still applies.

Also here: the recorded-at mark of a card's clip, ``'rec:SHA'``, and the
check command's warning when the card's bold names changed since that
commit.
"""
import ast
import importlib.util
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = ROOT / "docs" / "guides"
ALLOWED_FILE = Path(__file__).resolve().parent / "fixtures" / "help_card_names_allowed.txt"

#: where the on-screen names live (globs from the repo root)
NAME_SOURCES = (
    "napari_epicycle/**/_*text*.py",
    "napari_epicycle/**/ui.py",
    "napari_epicycle/**/ui/*.py",
    "napari_epicycle/**/*widget*.py",
    "napari_epicycle/**/*dialog*.py",
    "napari_epicycle/**/*navigator*.py",
    "napari_epicycle/ui_shell/theme.py",
    "napari_epicycle/ui_shell/workflow_shell.py",
    "packages/epicycle_annotator/add_preview.py",
    # the Batch Refine window's targets, recipe row and buttons
    "packages/epicycle_annotator/batch_refine.py",
    # Step 2's Manage runs window (Archive, Delete, Switch To...)
    "napari_epicycle/hitl_training_annotation/_manage_runs_panel.py",
)

#: the Model Refinement panel and its words
_MR_SOURCES = ("napari_epicycle/fusion_reconstruction/ui.py",
               "napari_epicycle/fusion_reconstruction/_step3_mr_text.py")

#: Step 1's panel, its words, the capture view and the large-data settings
_STEP1_SOURCES = (
    "napari_epicycle/data_preparation/ui.py",
    "napari_epicycle/data_preparation/_step1_text.py",
    "napari_epicycle/data_preparation/_capture_widget.py",
    "napari_epicycle/data_preparation/_largedata_config_dialog.py",
)

#: Step 2's panel and its words: the panel, its builders, the words module,
#: the loss plot and the 2D annotator's dock
_STEP2_PANEL = (
    "napari_epicycle/hitl_training_annotation/ui/main_widget.py",
    "napari_epicycle/hitl_training_annotation/ui/_step2_text.py",
    "napari_epicycle/hitl_training_annotation/ui/_step2_curation.py",
    "napari_epicycle/hitl_training_annotation/ui/_step2_training.py",
    "napari_epicycle/hitl_training_annotation/ui/_step2_lists.py",
    "napari_epicycle/hitl_training_annotation/ui/loss_plot_widget.py",
    "napari_epicycle/annotator/_annotator_2d_text.py",
)
#: the launched windows of the Runs guide and the Training setup guide
_STEP2_RUN_WINDOWS = (
    "napari_epicycle/hitl_training_annotation/_new_run_dialog.py",
    "napari_epicycle/hitl_training_annotation/_manage_runs_panel.py",
    "napari_epicycle/hitl_training_annotation/_import_pairs_dialog.py",
    "napari_epicycle/hitl_training_annotation/_import_external_pairs_dialog.py",
    "napari_epicycle/hitl_training_annotation/_switch_run_dialog.py",
)
_STEP2_HISTORY = (
    "napari_epicycle/hitl_training_annotation/_training_history_dialog.py",
)

#: the Step 4 panel: its builder, its words and the shared PIPE_* lines
_STEP4_PANEL = ("napari_epicycle/segmentation/ui.py",
                "napari_epicycle/segmentation/_step4_text.py",
                "napari_epicycle/ui_shell/theme.py")
#: the Step 4 Workbench dock: its builder and words, and the shared plot
#: (the dock overrides some of its words, the rest are the plot's own)
_STEP4_WORKBENCH = ("napari_epicycle/segmentation/analysis_widget.py",
                    "napari_epicycle/segmentation/_workbench_text.py",
                    "napari_epicycle/fusion_reconstruction/qc_plot_widget.py",
                    "napari_epicycle/fusion_reconstruction/_qc_plot_text.py")

#: the panels whose controls a guide's cards name (repo-relative paths); a
#: bold name is looked up there first
GUIDE_SOURCES = {
    # Step 2: every guide reads the panel and its words; the Runs guide adds
    # its windows, the Training setup guide the History window, the 2D
    # annotator's guide the base three-view widget and the 2D dock
    "step2_session.md": _STEP2_PANEL,
    "step2_run_management.md": _STEP2_PANEL + _STEP2_RUN_WINDOWS,
    "step2_patches.md": _STEP2_PANEL,
    "step2_slices.md": _STEP2_PANEL,
    "step2_curation_progress.md": _STEP2_PANEL,
    "step2_model.md": _STEP2_PANEL,
    "step2_training_setup.md": _STEP2_PANEL + _STEP2_HISTORY,
    "step2_round_run.md": _STEP2_PANEL,
    "step2_diagnostics.md": _STEP2_PANEL,
    "annotator_2d_quick_annotate.md": _STEP2_PANEL + (
        "napari_epicycle/annotator/native_multiview_widget.py",
        "napari_epicycle/annotator/curation_2d_widget.py",
    ),
    "annotator_3d_add.md": (
        "napari_epicycle/annotator/advanced_features_widget.py",
        "packages/epicycle_annotator/add_preview.py",
        "napari_epicycle/annotator/curation_label_navigator.py",
        # the Step 3 panel the cards send the reader to: Save Curation,
        # Extract, Settings... and its Compare with
        "napari_epicycle/fusion_reconstruction/ui.py",
        "napari_epicycle/fusion_reconstruction/_step3_pr_text.py",
        "napari_epicycle/fusion_reconstruction/_qc_pairing_text.py",
        "napari_epicycle/fusion_reconstruction/qc_extraction_dialog.py",
    ),
    "annotator_3d_reshape.md": (
        "napari_epicycle/annotator/advanced_features_widget.py",
        "napari_epicycle/annotator/curation_label_navigator.py",
        "napari_epicycle/annotator/curation_3d_widget.py",
        # Save Curation, the button the cards send the reader to
        "napari_epicycle/fusion_reconstruction/ui.py",
    ),
    "annotator_3d_refine.md": (
        "napari_epicycle/annotator/advanced_features_widget.py",
        "napari_epicycle/annotator/curation_label_navigator.py",
        "napari_epicycle/annotator/curation_3d_widget.py",
        # the Batch Refine window the recipe card opens
        "napari_epicycle/annotator/batch_refine_dialog.py",
        "packages/epicycle_annotator/batch_refine.py",
        # Save Curation
        "napari_epicycle/fusion_reconstruction/ui.py",
    ),
    # the interpolation section of the 3D annotator, the navigator its
    # card starts from, and Open 3D Curation Annotator / Undo / Save
    # Curation in the Step 3 panel
    "annotator_3d_refinement.md": (
        "napari_epicycle/annotator/curation_3d_widget.py",
        "napari_epicycle/annotator/curation_label_navigator.py",
        "napari_epicycle/fusion_reconstruction/ui.py",
    ),
    # Model Refinement's Fine-Tuning and Model Output, the picker of View
    # Refined Models..., and Predict Selected / New Run / Finalize Labels
    # the cards send the reader to
    "step3_model_refinement_fine_tuning.md": (
        "napari_epicycle/fusion_reconstruction/ui.py",
        "napari_epicycle/fusion_reconstruction/_step3_mr_text.py",
        "napari_epicycle/fusion_reconstruction/_step3_pr_text.py",
        "napari_epicycle/fusion_reconstruction/refinement_registry_dialog.py",
    ),
    # Model Refinement's Patch Selection and Training Configuration
    "step3_model_refinement_patch_selection.md": _MR_SOURCES,
    "step3_model_refinement_training_config.md": _MR_SOURCES,
    # Session's list, its row menu and the Set spacing window
    "step3_session.md": (
        "napari_epicycle/fusion_reconstruction/ui.py",
        "napari_epicycle/fusion_reconstruction/_step3_pr_text.py",
        "napari_epicycle/ui_shell/_set_spacing_dialog.py",
    ),
    # the Settings column: Step 3's words and the shared settings words
    "step3_predict_reconstruct_settings.md": (
        "napari_epicycle/fusion_reconstruction/ui.py",
        "napari_epicycle/fusion_reconstruction/_step3_pr_text.py",
        "napari_epicycle/ui_shell/_recon_settings_text.py",
    ),
    # the Model card, its Select model window, and Channel to segment
    "step3_predict_reconstruct_model_source.md": (
        "napari_epicycle/fusion_reconstruction/ui.py",
        "napari_epicycle/fusion_reconstruction/_step3_pr_text.py",
        "napari_epicycle/fusion_reconstruction/refinement_registry_dialog.py",
        "napari_epicycle/ui_shell/_recon_settings_text.py",
    ),
    # the Patches card, the foot and the prediction window
    "step3_predict_reconstruct_patch_state.md": (
        "napari_epicycle/fusion_reconstruction/ui.py",
        "napari_epicycle/fusion_reconstruction/_step3_pr_text.py",
        "napari_epicycle/fusion_reconstruction/_prediction_preview_dialog.py",
    ),
    # the 3D annotator's own panel (Patch, Switch, Scroll Step, Clear Edits,
    # Label Navigator...), the Navigator's Isolate and Right-click -> select,
    # and Undo / Save Curation in the Step 3 panel's Curate box
    "annotator_3d_main.md": (
        "napari_epicycle/annotator/curation_3d_widget.py",
        "napari_epicycle/annotator/native_multiview_widget.py",
        "napari_epicycle/annotator/curation_label_navigator.py",
        "napari_epicycle/fusion_reconstruction/ui.py",
    ),
    "step3_curation_qc_plot.md": (
        "napari_epicycle/fusion_reconstruction/qc_plot_widget.py",
        "napari_epicycle/fusion_reconstruction/_qc_plot_text.py",
        "napari_epicycle/fusion_reconstruction/ui.py",
        "napari_epicycle/ui_shell/theme.py",
        # the Label Navigator the review-and-bad card sends the reader to:
        # Mark Curated, Mark Good, Delete Label, Auto-advance
        "napari_epicycle/annotator/curation_label_navigator.py",
    ),
    "step3_curation_curate.md": (
        "napari_epicycle/fusion_reconstruction/ui.py",
        "napari_epicycle/fusion_reconstruction/_step3_pr_text.py",
        "napari_epicycle/annotator/curation_label_navigator.py",
        "napari_epicycle/annotator/advanced_features_widget.py",
        "napari_epicycle/annotator/curation_3d_widget.py",
        "napari_epicycle/fusion_reconstruction/_qc_plot_text.py",
    ),
    "annotator_3d_navigator.md": (
        "napari_epicycle/annotator/merge_dialog.py",
        "napari_epicycle/annotator/curation_label_navigator.py",
        "napari_epicycle/annotator/curation_3d_widget.py",
        "napari_epicycle/fusion_reconstruction/ui.py",
    ),
    # Step 1: the panel, its words, the capture view and the large-data
    # settings window (one list for the six guides: a card in one section
    # may send the reader to another, e.g. Extract checked -> Review)
    **{g: _STEP1_SOURCES for g in (
        "step1_session.md", "step1_load_source.md", "step1_load_voxel.md",
        "step1_load_preprocess.md", "step1_draw_extract.md",
        "step1_review_library.md")},

    # Step 4: Session's Workspace, Stacks and Segmentations, the row's
    # words, the Set spacing window (Step 4's subclass passes its words to
    # the shared one) and the New segmentation window
    "step4_session.md": _STEP4_PANEL + (
        "napari_epicycle/segmentation/_set_spacing_dialog.py",
        "napari_epicycle/ui_shell/_set_spacing_dialog.py",
        "napari_epicycle/segmentation/_new_target_dialog.py",
    ),
    # Segment's Model (and the Change... window), Stacks, the foot and the
    # Settings column with its shared words
    "step4_segment.md": _STEP4_PANEL + (
        "napari_epicycle/ui_shell/_recon_settings_text.py",
        "napari_epicycle/ui_shell/_recon_settings_widgets.py",
        "napari_epicycle/fusion_reconstruction/refinement_registry_dialog.py",
    ),
    # Measure & tidy, the Extract Features and Export windows, and the
    # Workbench controls its marking card names
    "step4_measure_tidy.md": _STEP4_PANEL + (
        "napari_epicycle/segmentation/extract_dialog.py",
        "napari_epicycle/segmentation/_export_dialog.py",
    ) + _STEP4_WORKBENCH,
    # the Workbench dock, its words, its plot, and the Step 4 buttons that
    # open it
    "step4_workbench.md": _STEP4_WORKBENCH + _STEP4_PANEL,
}

#: Step 1's guides the writer has not written yet: their rows are in the map
#: already; each comes off this set when its file lands
GUIDES_NOT_WRITTEN_YET: set = set()


def _load():
    name = "_epicycle_help_quick_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "napari_epicycle" / "ui_shell" / "_help_quick.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


hq = _load()


def _norm(s: str) -> str:
    s = " ".join(s.replace("&&", "\0").replace("&", "").replace("\0", "&").split())
    return re.sub(r"\s*(:|…|\.\.\.)$", "", s)


#: a label's leading symbol and its space ("📦 Box mode", "+ Add step",
#: "↻ Preview this region"): a card bolds the words, not the glyph
_LEAD_GLYPH = re.compile(r"^[^\w\s(\[\"'‘“]+\s+(?=\w)")


def _without_glyph(s: str) -> str:
    """*s* without a leading symbol + space; *s* itself when it has none."""
    return _LEAD_GLYPH.sub("", s, count=1)


def _letters(parts) -> int:
    """Letters in a template's fixed text: a template that is mostly a
    placeholder (``f"{x}"``) would match any name."""
    return sum(ch.isalpha() for x in parts for ch in x)


def _docstring_ids(tree):
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                ids.add(id(first.value))
    return ids


def _not_label_ids(tree):
    """Constants that are never on-screen names: the pieces of an f-string
    (an f-string is matched as a template only) and the argument of
    ``setObjectName``."""
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            ids.update(id(v) for v in node.values)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "setObjectName":
            ids.update(id(a) for a in node.args)
    return ids


def _not_a_label(s: str) -> bool:
    """A style sheet (braces and semicolons) or a log line (``[TAG] ...``)."""
    return ("{" in s and ";" in s) or s.lstrip().startswith("[")


def _collect_names(sources=NAME_SOURCES, root=ROOT):
    by_file = _collect_by_file(sources, root)
    exact, patterns = set(), []
    for e, pats in by_file.values():
        exact |= e
        patterns += pats
    return exact, patterns, len(by_file)


def _collect_by_file(sources=NAME_SOURCES, root=ROOT):
    """{repo-relative path: (exact names, placeholder patterns)}"""
    out = {}
    files = sorted({p for g in sources for p in root.glob(g)})
    for f in files:
        exact, patterns = set(), []
        out[f.relative_to(root).as_posix()] = (exact, patterns)
        tree = ast.parse(f.read_text(encoding="utf-8"))
        skip = _docstring_ids(tree) | _not_label_ids(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                    and id(node) not in skip:
                s = node.value
                if len(s) > 200 or "\n" in s or _not_a_label(s):
                    continue
                if "{" in s and "}" in s:
                    parts = re.split(r"\{[^{}]*\}", s)
                    if _letters(parts) < 4:
                        continue
                    patterns.append(re.compile(
                        ".+?".join(re.escape(_norm(x)) if x.strip() else re.escape(x)
                                   for x in parts)))
                exact.add(_norm(s))
                # the same label without its leading glyph ("Box mode")
                exact.add(_norm(_without_glyph(s)))
            elif isinstance(node, ast.JoinedStr):
                parts, fixed = [], []
                for v in node.values:
                    if isinstance(v, ast.Constant):
                        parts.append(re.escape(v.value))
                        fixed.append(str(v.value))
                    else:
                        parts.append(".+?")
                if _letters(fixed) >= 4 and not _not_a_label("".join(fixed)):
                    patterns.append(re.compile("".join(parts)))
    return out


@pytest.fixture(scope="module")
def by_file():
    return _collect_by_file()


@pytest.fixture(scope="module")
def names(by_file):
    exact, patterns = set(), []
    for e, pats in by_file.values():
        exact |= e
        patterns += pats
    return exact, patterns, len(by_file)


def _allowed():
    out = set()
    for ln in ALLOWED_FILE.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            out.add(ln)
    return out


def _knows(exact, patterns, name) -> bool:
    n = _norm(name)
    # the raw name too: a trailing " …" stands for a filled-in value
    return n in exact or any(p.fullmatch(n) or p.fullmatch(name) for p in patterns)


def unknown_bold_names(path, names, by_file=None):
    """[(card title, name)] of the bold names no source and no allow-list
    entry knows.  For a guide in ``GUIDE_SOURCES`` (with ``by_file``), a
    name its own panels lack but another file holds comes back as
    ``"NAME (found only in FILE, ...)"``."""
    exact, patterns, _n = names
    allowed = _allowed()
    own = GUIDE_SOURCES.get(Path(path).name) if by_file is not None else None
    out = []
    parsed = hq.parse_quick_blocks(Path(path).read_text(encoding="utf-8"))
    for card in parsed.cards:
        for name in sorted(hq.bold_names(card)):
            if name in allowed:
                continue
            if own is None:
                if not _knows(exact, patterns, name):
                    out.append((card.title, name))
                continue
            if any(_knows(*by_file[f], name) for f in own if f in by_file):
                continue
            elsewhere = sorted(f for f, (e, pats) in by_file.items()
                               if f not in own and _knows(e, pats, name))
            out.append((card.title, f"{name} (found only in {', '.join(elsewhere)})"
                        if elsewhere else name))
    return out


def test_the_sources_are_read(names):
    exact, patterns, n_files = names
    assert n_files >= 20
    for real in ("Place box", "Place markers", "Update as I click",
                 "Look for nuclei"):
        assert real in exact, real


def test_every_bold_name_in_a_shipped_card_is_on_screen(names, by_file):
    bad = {}
    for p in hq.shipped_guides(GUIDES):
        miss = unknown_bold_names(p, names, by_file)
        if miss:
            bad[p.name] = miss
    assert not bad, (
        "bold names no on-screen constant holds (guide: [(card, name)]); "
        "name the control as the page does, or add a key / symbol to "
        "fixtures/help_card_names_allowed.txt: " + repr(bad))


def _guide(tmp_path, steps):
    p = tmp_path / "step9_names.md"
    p.write_text("# Names\n\n<!-- quick card -->\n**Names card**\n\n"
                 "> Press the buttons.\n\n" + steps + "\n<!-- /quick -->\n",
                 encoding="utf-8")
    return p


def test_a_made_up_name_is_caught_with_its_guide_and_card(tmp_path, names):
    p = _guide(tmp_path, "1. Press **Frobnicate the cells**.\n"
                         "2. Press **Place box**, then **Shift+click**.\n"
                         "3. Press **Accept (n)** and **Update as I click**.")
    assert unknown_bold_names(p, names) == [("Names card", "Frobnicate the cells")]


def test_the_guide_source_map_names_real_files_and_guides(by_file):
    for guide, files in GUIDE_SOURCES.items():
        if guide in GUIDES_NOT_WRITTEN_YET:
            continue
        assert (GUIDES / guide).is_file(), guide
        for f in files:
            assert f in by_file, f
    for f in _STEP1_SOURCES:
        assert f in by_file, f


def test_a_guide_not_written_yet_comes_off_the_set_when_it_lands():
    """The set holds only Step 1 guides still missing: once the writer adds
    one, its name must leave the set (so its row is checked)."""
    for guide in GUIDES_NOT_WRITTEN_YET:
        assert guide in GUIDE_SOURCES, guide
        assert not (GUIDES / guide).is_file(), (
            f"{guide} is written now: remove it from GUIDES_NOT_WRITTEN_YET")


def test_a_label_with_a_leading_glyph_is_named_by_its_words(tmp_path, names,
                                                            by_file):
    """Step 1's buttons carry a glyph ("📦 Box mode", "+ Add step",
    "↻ Preview this region"); a card bolds the words.  The glyphed form
    still matches, a word the page does not have still fails, and a glyph
    alone is never a name."""
    p = tmp_path / "step1_draw_extract.md"
    p.write_text("# Draw\n\n<!-- quick card -->\n**Place boxes**\n\n"
                 "> Put boxes on the image.\n\n"
                 "1. Press **Box mode**, then **Add box**.\n"
                 "2. Or press **📦 Box mode** and **Add step**.\n"
                 "3. Press **Preview this region**, then **Box moder**.\n"
                 "<!-- /quick -->\n", encoding="utf-8")
    got = unknown_bold_names(p, names, by_file)
    assert got == [("Place boxes", "Box moder")], got
    assert _without_glyph("📦 Box mode") == "Box mode"
    assert _without_glyph("+ Add") == "Add"
    assert _without_glyph("↺") == "↺"
    assert _without_glyph("Accept (5)") == "Accept (5)"


def test_a_name_from_another_panel_fails_with_that_file(tmp_path, names, by_file):
    # the QC plot's guide naming the Add dock's button: the name exists, but
    # not on the QC plot's panels
    p = tmp_path / "step3_curation_qc_plot.md"
    p.write_text("# QC Plot\n\n<!-- quick card -->\n**Names card**\n\n"
                 "> Press the buttons.\n\n1. Press **Place markers**.\n"
                 "2. Press **Assign**, then **Ctrl+Z**.\n<!-- /quick -->\n",
                 encoding="utf-8")
    got = unknown_bold_names(p, names, by_file)
    assert len(got) == 1 and got[0][0] == "Names card", got
    assert got[0][1].startswith("Place markers (found only in "), got
    assert "advanced_features_widget.py" in got[0][1], got
    # without the map any file still counts
    assert unknown_bold_names(p, names) == []


def test_a_placeholder_literal_matches_its_filled_name(tmp_path, names):
    exact, patterns, _ = names
    assert any(p.fullmatch("Accept (5)") for p in patterns)


# --------------------------------------------------------------------------- #
# the recorded-at mark
# --------------------------------------------------------------------------- #
CARD = """# G

<!-- quick card -->
**Clip card**

> A card with a recorded clip.

1. Press **Place box**.
2. Press **Preview**.

![The clip.](media/a-clip.gif{mark})
<!-- /quick -->
"""


def test_the_mark_is_read_in_single_quotes():
    g = hq.parse_quick_blocks(CARD.format(mark=" 'rec:0123abc'"))
    (c,) = g.cards
    assert c.rec == "0123abc" and c.media == "media/a-clip.gif"
    assert hq.bold_names(c) == {"Place box", "Preview"}


def test_a_double_quoted_mark_is_refused_with_the_reason():
    g = hq.parse_quick_blocks(CARD.format(mark=' "rec:0123abc"'))
    assert g.cards == []
    assert "single quotes" in g.refusals[0].reason


def _git(cwd, *args):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.org")
    _git(tmp_path, "config", "user.name", "t")
    g = tmp_path / "step9_g.md"
    g.write_text(CARD.format(mark=""), encoding="utf-8")
    _git(tmp_path, "add", "step9_g.md")
    _git(tmp_path, "commit", "-q", "-m", "recorded")
    return tmp_path, g, _git(tmp_path, "rev-parse", "--short", "HEAD")


def test_no_warning_when_the_bold_names_are_unchanged(repo):
    root, g, sha = repo
    g.write_text(CARD.format(mark=f" 'rec:{sha}'").replace(
        "A card with", "Still a card with"), encoding="utf-8")
    out = io.StringIO()
    hq.check([str(g)], out=out)
    assert "WARNING" not in out.getvalue(), out.getvalue()


def test_a_warning_when_the_bold_names_changed_since_the_mark(repo):
    root, g, sha = repo
    g.write_text(CARD.format(mark=f" 'rec:{sha}'").replace(
        "**Preview**", "**Place markers**"), encoding="utf-8")
    out = io.StringIO()
    code = hq.check([str(g)], out=out)
    text = out.getvalue()
    assert "WARNING: card 1 (Clip card): its bold names changed" in text, text
    assert "added: Place markers; removed: Preview" in text
    # a warning, not an error: only the missing clip fails here
    assert "ERROR: card 1 (Clip card): clip MISSING" in text and code == 1


_SOURCE = '''"""Docstring Only Name."""
def f(w, n):
    """Another Docstring Name."""
    w.setObjectName("objectNameOnly")
    w.setStyleSheet("QLabel { color: red; }")
    print("[HELP] Log Line Name")
    w.setText(f"Piece Of Fstring {n} tail")
    return "A Real Label"
'''


def test_docstrings_object_names_sheets_and_logs_are_not_names(tmp_path):
    src = tmp_path / "pkg"
    src.mkdir()
    (src / "panel_widget.py").write_text(_SOURCE, encoding="utf-8")
    exact, patterns, n = _collect_names(("pkg/*widget*.py",), tmp_path)
    assert n == 1
    assert "A Real Label" in exact
    for gone in ("Docstring Only Name.", "Another Docstring Name.",
                 "objectNameOnly", "QLabel { color: red; }",
                 "[HELP] Log Line Name", "Piece Of Fstring"):
        assert _norm(gone) not in exact, gone
    assert any(p.fullmatch("Piece Of Fstring 3 tail") for p in patterns)
