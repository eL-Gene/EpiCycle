"""A run made with Initialization = Pretrained trains its first round from
that Cellpose built-in, whatever the Training setup's Starting model holds.

Before the fix the run's pick reached only the Segment (inference) model:
round 0 trained from the Starting model box (default ``scratch``) while the
round's manifest said "Cellpose pretrained: <pick>".  Rounds after the first
are unchanged: they read the Starting model (or the last round) as before.
"""
import json
from pathlib import Path

import numpy as np

from napari_epicycle.hitl_training_annotation import _paths as P
from napari_epicycle.hitl_training_annotation import _run_management as RM
from napari_epicycle.hitl_training_annotation.controller.training_manager import (
    TrainingManager,
)
from packages.epicycle_io.step2_run_manifest import (
    init_spec_pretrained,
    init_spec_scratch,
)
from packages.epicycle_training.cellpose_trainer import CELLPOSE_MODEL_TYPES

from .test_training_round_flow import _ListWidget, _make_train_ctrl


def _recording_backend(calls, *, refuse_unknown=False):
    """A trainer backend that records what it was given and writes a weights
    file where the adapter would (so the round's manifest is written)."""

    def trainer_backend(**kwargs):
        cfg = dict(kwargs["config"])
        calls.append({"model_type": cfg.get("model_type"),
                      "pretrained_model": kwargs.get("pretrained_model")})
        if refuse_unknown and kwargs.get("pretrained_model") is None:
            base = str(cfg.get("model_type", "scratch"))
            if base != "scratch" and base not in CELLPOSE_MODEL_TYPES:
                raise ValueError(f"Unknown base_model '{base}'. "
                                 f"Available options: "
                                 f"{', '.join(CELLPOSE_MODEL_TYPES)}")
        out = Path(kwargs["save_path_override"])
        out.mkdir(parents=True, exist_ok=True)
        weights = out / kwargs["weights_filename"]
        weights.write_text("weights", encoding="utf-8")
        return {"checkpoint_path": str(weights), "losses": [0.9, 0.5],
                "mode": "custom_backend", "view_type": kwargs["view_type"],
                "new_layout": True, "weights_lifted": True}

    return trainer_backend


def _run_ctrl(tmp_path, init_spec, *, starting_model, calls,
              round_lateral=0, refuse_unknown=False):
    RM.create_run_on_disk(tmp_path, "pilot", display_name="pilot",
                          init_spec=init_spec)
    RM.add_run_to_state_json(tmp_path, "pilot", activate=True)
    ctrl = _make_train_ctrl(
        tmp_path, layout="none",
        config={"model_name": "epi", "model_type": starting_model,
                "epochs": 5, "starting_checkpoint": ""},
        training_manager=TrainingManager(
            backend_trainer=_recording_backend(
                calls, refuse_unknown=refuse_unknown)),
    )
    ctrl.active_run_id = "pilot"
    ctrl.training_mode = "from_scratch" if round_lateral else "cumulative"
    ctrl.current_round = round_lateral
    ctrl.current_round_by_view = {"lateral": round_lateral, "axial": 0}
    ctrl.loaded_patch_name = "stackxy"
    xy = "stackxy_XY_3"
    ctrl.segmentation_manager.set(
        xy, np.random.rand(2, 16, 16).astype(np.float32),
        np.ones((16, 16), dtype=np.uint16))
    ctrl._touch_sample(xy, status="staged", view="XY")
    ctrl.ui.data_to_add_list = _ListWidget([xy])
    return ctrl


def _manifest(tmp_path, round_idx=0):
    path = P.model_dir(tmp_path, "pilot", "lateral", round_idx) / "manifest.json"
    assert path.is_file(), f"no round manifest at {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_round0_of_a_pretrained_run_trains_from_the_pick_not_scratch(tmp_path):
    calls = []
    ctrl = _run_ctrl(tmp_path, init_spec_pretrained(pretrained_name="nuclei"),
                     starting_model="scratch", calls=calls)
    ctrl._train_model()
    assert calls, "nothing was trained"
    assert calls[0]["pretrained_model"] is None
    assert calls[0]["model_type"] == "nuclei", calls


def test_round0_of_a_pretrained_run_ignores_another_starting_model(tmp_path):
    calls = []
    ctrl = _run_ctrl(tmp_path, init_spec_pretrained(pretrained_name="nuclei"),
                     starting_model="cyto3", calls=calls)
    ctrl._train_model()
    assert calls[0]["model_type"] == "nuclei", calls
    # The run's pick changes only what the trainer is given, never the
    # Training setup's own value.
    assert ctrl.current_config.get("model_type") == "cyto3"


def test_round1_of_a_pretrained_run_is_unchanged(tmp_path):
    calls = []
    ctrl = _run_ctrl(tmp_path, init_spec_pretrained(pretrained_name="nuclei"),
                     starting_model="cyto3", calls=calls, round_lateral=1)
    ctrl._train_model()
    assert calls[0]["model_type"] == "cyto3", calls


def test_round0_of_a_scratch_run_still_reads_the_starting_model(tmp_path):
    calls = []
    ctrl = _run_ctrl(tmp_path, init_spec_scratch(),
                     starting_model="cyto2", calls=calls)
    ctrl._train_model()
    assert calls[0]["model_type"] == "cyto2", calls


def test_round0_manifest_names_the_model_that_trained(tmp_path):
    calls = []
    ctrl = _run_ctrl(tmp_path, init_spec_pretrained(pretrained_name="nuclei"),
                     starting_model="scratch", calls=calls)
    ctrl._train_model()
    init = _manifest(tmp_path)["init"]
    assert calls[0]["model_type"] == "nuclei"
    assert init["mode"] == "pretrained"
    assert init["path"] == "nuclei"
    assert init["init_combo_text"] == "Cellpose pretrained: nuclei"


def test_a_pick_the_trainer_refuses_fails_and_never_falls_back(tmp_path):
    """A name outside the trainer's list reaches the trainer unchanged, so
    its "Unknown base_model" refusal stops the round; nothing trains from
    the Starting model instead."""
    calls = []
    ctrl = _run_ctrl(tmp_path, init_spec_pretrained(pretrained_name="bogus"),
                     starting_model="cyto3", calls=calls, refuse_unknown=True)
    ctrl._train_model()
    assert [c["model_type"] for c in calls] == ["bogus"]
    text = "\n".join(ctrl.ui.training_log_output.lines)
    assert "Unknown base_model 'bogus'" in text, text
    assert ctrl.current_round_by_view["lateral"] == 0


def test_round0_manifest_names_a_start_file_that_won_over_the_pick(tmp_path):
    """The start-from-a-file box, when it holds a real file, is what round 0
    trains from (the same order as for every other Initialization); the
    manifest then names that file, never the pick that did not train."""
    calls = []
    start = tmp_path / "my_start_model"
    start.write_text("weights", encoding="utf-8")
    ctrl = _run_ctrl(tmp_path, init_spec_pretrained(pretrained_name="nuclei"),
                     starting_model="scratch", calls=calls)
    ctrl.current_config["starting_checkpoint"] = str(start)
    ctrl._train_model()
    assert calls[0]["pretrained_model"] == str(start)
    init = _manifest(tmp_path)["init"]
    assert init["path"] == str(start)
    assert "nuclei" not in init["init_combo_text"], init
    assert "my_start_model" in init["init_combo_text"], init


def test_round0_hint_of_a_pretrained_run_names_the_pick(tmp_path):
    """The Training setup's round-0 line says the run fixes the start and
    greys the Starting model (severity "override"); with the run's real
    spec it names the pick, not just the word "pretrained"."""
    from napari_epicycle.hitl_training_annotation.ui import _step2_text as _T
    from .test_init_transparency import _controller_with_full_ui

    ctrl = _controller_with_full_ui(tmp_path)
    ctrl.current_round_by_view = {"lateral": 0, "axial": 0}
    ctrl._init_spec_for_active_bucket = (
        lambda: init_spec_pretrained(pretrained_name="nuclei"))
    severity, text = ctrl._compute_init_hint()
    assert severity == "override"
    assert text == _T.hint_text("round0_locked", display="pretrained: nuclei")
