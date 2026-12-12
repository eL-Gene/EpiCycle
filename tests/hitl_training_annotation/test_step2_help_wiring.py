"""Step 2's ``?`` buttons and the words the panel shows (help brick H0 + W1).

- Every ``?`` opens the guide and the how-to (``card=``) of one table,
  ``hitl_training_annotation/_step2_help.py``; the run row's ``?`` opens the
  Runs guide (it opened the Train guide); the four Session ``?`` open four
  how-tos; View and Curation progress share a guide on different how-tos;
  the launched windows and the Loss curves block carry their own ``?``.
- Step 2's colour is a name, ``theme.STEP2_ACCENT`` (the Build gold).
- The panel shows the ``_step2_text`` constants the words moved into, with
  the fixed sentences (Diameter Auto, learning rate, weight decay, Recompute
  flows, the Cellprob threshold's name, the Starting model).

Qt-backed (offscreen).  Run one file at a time with ``-o addopts=""``.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

ROOT = Path(__file__).resolve().parents[2]
GUIDES = ROOT / "docs" / "guides"


def _H():
    from napari_epicycle.hitl_training_annotation import _step2_help as H
    return H


def _T():
    from napari_epicycle.hitl_training_annotation.ui import _step2_text as T
    return T


# -- the table (Qt-free) -------------------------------------------------------

def test_every_question_mark_names_a_planned_how_to_of_a_real_guide():
    H = _H()
    for key, (guide, card) in H.HELP.items():
        assert (GUIDES / guide).is_file(), (key, guide)
        assert card in H.CARD_PLAN[guide], (key, guide, card)


def test_the_how_to_titles_keep_the_card_grammar():
    """At most 32 characters and unique in their guide: a card title the
    guide writer cannot use would leave the ``?`` on card 1."""
    for guide, titles in _H().CARD_PLAN.items():
        assert len(set(titles)) == len(titles), guide
        for t in titles:
            assert len(t) <= 32, (guide, t, len(t))
            assert '"' not in t, t


def test_the_run_row_opens_the_runs_guide():
    H = _H()
    assert H.HELP["run_row"] == ("step2_run_management.md", "Start a run")
    from napari_epicycle.hitl_training_annotation.ui import (
        _step2_curation as C)
    assert C.GUIDE_RUN == "step2_run_management.md"


def test_the_four_session_question_marks_open_four_how_tos():
    H = _H()
    keys = ("session_workspace", "session_patch_folder", "session_patches",
            "session_run_summary")
    assert {H.HELP[k][0] for k in keys} == {"step2_session.md"}
    assert [H.HELP[k][1] for k in keys] == list(H.CARD_PLAN["step2_session.md"])


def test_view_and_progress_share_a_guide_on_different_how_tos():
    H = _H()
    assert H.HELP["view"][0] == H.HELP["progress"][0]
    assert H.HELP["view"][1] != H.HELP["progress"][1]
    assert H.HELP["diag_system"][0] == H.HELP["diag_log"][0]
    assert H.HELP["diag_system"][1] != H.HELP["diag_log"][1]


def test_a_guide_with_how_tos_has_every_how_to_a_question_mark_names():
    """Once the writer gives a guide its how-tos, each ``card=`` must find
    its how-to there (by title or slug); a guide with none yet opens as
    plain text, so it is skipped here."""
    from napari_epicycle.ui_shell import _help_quick as HQ
    H = _H()
    missing = []
    for key, (guide, card) in H.HELP.items():
        cards = HQ.parse_quick_blocks(
            (GUIDES / guide).read_text(encoding="utf-8")).cards
        if not cards:
            continue
        if not any(card in (c.title, c.slug) for c in cards):
            missing.append((key, guide, card))
    assert not missing, missing


def test_step2_s_colour_is_a_name_for_the_build_gold():
    from napari_epicycle.ui_shell import _help_card as HC, theme
    assert theme.STEP2_ACCENT == theme.PANEL_GOLD
    assert HC.band_for_guide("step2_session.md") == ("Step 2",
                                                     theme.STEP2_ACCENT)
    assert HC.band_for_guide("annotator_2d_quick_annotate.md") == (
        "Step 2", theme.STEP2_ACCENT)
    rows = {p: acc for p, _c, acc in HC._STEP_BY_PREFIX}
    assert rows["step2_"] is theme.STEP2_ACCENT
    assert rows["annotator_2d_"] is theme.STEP2_ACCENT


def test_the_2d_annotator_question_mark_takes_its_how_to():
    """The 2D annotator's ``?`` reads its guide and how-to from the table
    (its build needs three napari viewers, so this reads the source)."""
    import inspect

    from napari_epicycle.annotator.curation_2d_widget import (
        Curation2DAnnotator)
    src = inspect.getsource(Curation2DAnnotator._build_draw_group)
    assert 'guide_and_card("annotator_2d")' in src
    assert "card=_card" in src
    assert _H().HELP["annotator_2d"] == ("annotator_2d_quick_annotate.md",
                                         "Segment a slice")


# -- the panel's buttons (Qt) -----------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    from qtpy.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def widget(qapp):
    """The Step 2 widget the layout tests' way: no controller."""
    from qtpy.QtWidgets import QWidget

    from napari_epicycle.hitl_training_annotation.ui.main_widget import (
        TrainingAnnotationHITL2D)
    w = TrainingAnnotationHITL2D.__new__(TrainingAnnotationHITL2D)
    QWidget.__init__(w)
    w.viewer = None
    w.setLayout(w._create_main_layout())
    w._apply_theme()
    yield w
    w.deleteLater()
    qapp.processEvents()


@pytest.fixture
def opened(monkeypatch):
    from napari_epicycle.ui_shell import theme
    calls = []

    def fake(parent, title, path, accent=None, **kw):
        calls.append((title, Path(str(path)).name, accent, kw))

    monkeypatch.setattr(theme, "themed_help_dialog", fake)
    return calls


def _help_buttons(root):
    from qtpy.QtWidgets import QPushButton
    return [b for b in root.findChildren(QPushButton)
            if b.property("guide") is not None]


def test_every_panel_question_mark_opens_its_guide_on_its_how_to(widget,
                                                                 opened):
    from napari_epicycle.ui_shell import theme
    H = _H()
    seen = {}
    for b in _help_buttons(widget):
        opened.clear()
        b.click()
        assert len(opened) == 1, b.toolTip()
        title, guide, accent, kw = opened[0]
        assert accent == theme.STEP2_ACCENT, (title, accent)
        assert guide == b.property("guide")
        assert kw == {"card": b.property("card")}, (title, kw)
        seen.setdefault((guide, kw["card"]), []).append(title)
    panel_keys = ("session_workspace", "session_patch_folder",
                  "session_patches", "session_run_summary", "run_row",
                  "curation_patches", "slices", "view", "progress", "model",
                  "training_setup", "staged", "diag_system", "diag_log",
                  "loss_curves")
    for k in panel_keys:
        assert H.HELP[k] in seen, (k, sorted(seen))


def test_the_run_row_button_opens_the_runs_guide(widget, opened):
    widget.run_help_button.click()
    assert opened[-1][1] == "step2_run_management.md"
    assert opened[-1][3] == {"card": "Start a run"}


def test_the_session_question_marks_open_their_own_how_tos(widget, opened):
    T = _T()
    for b in _help_buttons(widget.session_lock_line.parentWidget()):
        b.click()
    got = {(t, kw["card"]) for t, _g, _a, kw in opened}
    assert got == {
        (T.SESSION_WORKSPACE_HEADER, "Open a workspace"),
        (T.SESSION_PATCH_FOLDER_HEADER, "Read patches from another folder"),
        (T.SESSION_PATCHES_HEADER, "See where each patch stands"),
        (T.RUN_SUMMARY_HEADER, "Read the run summary"),
    }


def test_the_loss_curves_block_has_its_question_mark(widget, opened):
    loss = widget.training_foot.loss
    assert loss.help_btn is not None
    loss.help_btn.click()
    assert opened[-1][0] == _T().LOSS_TITLE
    assert opened[-1][1] == "step2_round_run.md"
    assert opened[-1][3] == {"card": "Read the loss curves"}


def test_the_loss_header_does_not_grow_for_its_question_mark(widget):
    """The ``?`` is never the tallest item of the Loss header row."""
    loss = widget.training_foot.loss
    assert loss.help_btn.sizeHint().height() <= max(
        loss.toggle_btn.sizeHint().height(),
        loss.view_combo.sizeHint().height() if loss.view_combo else 0)


# -- the launched windows --------------------------------------------------------

def _dialogs(parent, tmp_path):
    from napari_epicycle.hitl_training_annotation._import_external_pairs_dialog import (  # noqa: E501
        ImportExternalPairsDialog)
    from napari_epicycle.hitl_training_annotation._import_pairs_dialog import (
        ImportPairsDialog)
    from napari_epicycle.hitl_training_annotation._manage_runs_panel import (
        ManageRunsPanel)
    from napari_epicycle.hitl_training_annotation._new_run_dialog import (
        NewRunDialog)
    from napari_epicycle.hitl_training_annotation._training_history_dialog import (  # noqa: E501
        TrainingHistoryDialog)
    runs = [{"run_id": "cell", "display_name": "Cell",
             "lateral_round_count": 0, "axial_round_count": 0,
             "archived": False, "is_active": True}]
    return {
        "new_run": NewRunDialog(parent=parent),
        "manage_runs": ManageRunsPanel(run_summaries=runs,
                                       active_run_id="cell", parent=parent),
        "import_pairs": ImportPairsDialog(
            active_run_id="cell", run_summaries=runs,
            list_run_rounds_callback=lambda *_: [],
            list_source_pairs_callback=lambda *_: [], parent=parent),
        "import_external": ImportExternalPairsDialog(active_run_id="cell",
                                                     parent=parent),
        "training_history": TrainingHistoryDialog(
            workspace=str(tmp_path), run_id="cell", parent=parent),
    }


def test_each_launched_window_has_its_question_mark(qapp, opened, tmp_path):
    from qtpy.QtWidgets import QWidget
    H = _H()
    host = QWidget()
    try:
        for key, dlg in _dialogs(host, tmp_path).items():
            btn = dlg.help_btn
            assert dlg.isAncestorOf(btn), key
            opened.clear()
            btn.click()
            (title, guide, _accent, kw), = opened
            assert (guide, kw["card"]) == H.HELP[key], key
            dlg.close()
            dlg.deleteLater()
        qapp.processEvents()
    finally:
        host.deleteLater()
        qapp.processEvents()


# -- the words the panel shows -------------------------------------------------------

def test_the_panel_shows_the_moved_words(widget):
    T = _T()
    w = widget
    pairs = [
        (w.run_picker_combo.toolTip(), T.RUN_PICKER_TIP),
        (w.new_run_button.toolTip(), T.NEW_RUN_TIP),
        (w.import_pairs_button.toolTip(), T.IMPORT_PAIRS_TIP),
        (w.import_external_button.toolTip(), T.IMPORT_EXTERNAL_TIP),
        (w.manage_runs_button.toolTip(), T.MANAGE_RUNS_TIP),
        (w.status_run_value.toolTip(), T.RUN_SUMMARY_RUN_TIP),
        (w.train_patch_refresh_button.toolTip(), T.SESSION_REFRESH_TIP),
        (w.model_source_combo.toolTip(), T.MODEL_SOURCE_TIP),
        (w.auto_update_model_cb.toolTip(), T.AUTO_UPDATE_TIP),
        (w.inference_preset_combo.toolTip(), T.PRESET_TIP),
        (w.inference_channel1_combo.toolTip(), T.INFER_CHANNEL1_TIP),
        (w.inference_channel2_combo.toolTip(), T.INFER_CHANNEL2_TIP),
        (w.inference_flow_thresh.toolTip(), T.FLOW_THRESHOLD_TIP),
        (w.inference_cellprob_thresh.toolTip(), T.CELLPROB_THRESHOLD_TIP),
        (w.inference_diameter_sb.toolTip(), T.DIAMETER_TIP),
        (w.inference_niter_dynamics.toolTip(), T.NITER_TIP),
        (w.inference_normalize_cb.toolTip(), T.INFER_NORMALIZE_TIP),
        (w.inference_rescale_cb.toolTip(), T.INFER_RESAMPLE_TIP),
        (w.inference_invert_cb.toolTip(), T.INFER_INVERT_TIP),
        (w.apply_inference_params_button.toolTip(), T.APPLY_INFERENCE_TIP),
        (w.accept_annotation_button.toolTip(), T.ACCEPT_TIP),
        (w.stage_current_view_button.toolTip(), T.FINALIZE_TIP),
        (w.unstage_selected_button.toolTip(), T.REVERT_TIP),
        (w.model_selector.toolTip(), T.STARTING_MODEL_TIP),
        (w.starting_checkpoint_path.toolTip(), T.STARTING_FILE_TIP),
        (w.lr_db.toolTip(), T.ADV_LEARNING_RATE_TIP),
        (w.wd_db.toolTip(), T.ADV_WEIGHT_DECAY_TIP),
        (w.minmask_sb.toolTip(), T.ADV_MIN_OBJECTS_TIP),
        (w.chan1_combo.toolTip(), T.ADV_CHANNEL1_TIP),
        (w.chan2_combo.toolTip(), T.ADV_CHANNEL2_TIP),
        (w.norm_cb.toolTip(), T.ADV_NORMALIZE_TIP),
        (w.rescale_cb.toolTip(), T.ADV_RESCALE_TIP),
        (w.flow_cb.toolTip(), T.ADV_FLOWS_TIP),
        (w.training_history_button.toolTip(), T.HISTORY_TIP),
        (w.training_mode_combo.toolTip(), T.MODE_TIP),
        (w.inference_rescale_cb.text(), T.INFER_RESAMPLE),
        (w.inference_diameter_sb.specialValueText(), T.AUTO_WORD),
        (w.apply_inference_params_button.text(), T.APPLY_INFERENCE_BTN),
        (w.save_and_set_config_button.text(), T.SAVE_CONFIG_BTN),
        (w.load_config_button.text(), T.LOAD_CONFIG_BTN),
    ]
    bad = [(got[:60], want[:60]) for got, want in pairs if got != want]
    assert not bad, bad
    items = [w.model_source_combo.itemText(i)
             for i in range(w.model_source_combo.count())]
    assert items == list(T.MODEL_SOURCE_ITEMS)
    items = [w.inference_preset_combo.itemText(i)
             for i in range(w.inference_preset_combo.count())]
    assert items == list(T.PRESET_ITEMS)


def test_the_labels_the_cards_bold_are_on_the_page(widget):
    from qtpy.QtWidgets import QLabel
    T = _T()
    texts = {lb.text() for lb in widget.findChildren(QLabel)}
    for word in (T.FLOW_ROUTING, T.PRESET_LABEL, T.FLOW_THRESHOLD_LABEL,
                 T.CELLPROB_THRESHOLD_LABEL, T.DIAMETER_LABEL, T.NITER_LABEL):
        assert word in texts, word


def test_the_fixed_sentences_say_what_step2_does():
    T = _T()
    # Auto is the model's own size, not an estimate from the data
    assert "estimates" not in T.DIAMETER_TIP
    assert "the size the model was trained on" in T.DIAMETER_TIP
    # Step 2's values, and Cellpose's own defaults, each said right
    assert "0.01" in T.ADV_LEARNING_RATE_TIP and "0.005" in T.ADV_LEARNING_RATE_TIP
    assert "SGD" in T.ADV_LEARNING_RATE_TIP and "AdamW" in T.ADV_LEARNING_RATE_TIP
    assert "0.0001" in T.ADV_WEIGHT_DECAY_TIP
    assert "0.00001" in T.ADV_WEIGHT_DECAY_TIP
    # the tick does nothing in Step 2
    assert "no effect in Step 2" in T.ADV_FLOWS_NOTE
    assert T.ADV_FLOWS_TIP == T.ADV_FLOWS_NOTE
    # one name for the threshold
    assert T.CELLPROB_THRESHOLD_TIP.startswith("Cellprob threshold")
    assert "Cell probability threshold" not in T.CELLPROB_THRESHOLD_TIP
    # the retired word is gone from the Model tooltip
    assert "Base Model" not in T.MODEL_SOURCE_TIP
    assert "Starting model in Training setup" in T.MODEL_SOURCE_TIP


def test_the_panel_defaults_match_the_tooltips(widget):
    """The learning rate and weight decay the tooltips name are the
    spin boxes' own defaults."""
    assert widget.lr_db.value() == pytest.approx(0.01)
    assert widget.wd_db.value() == pytest.approx(0.0001)
