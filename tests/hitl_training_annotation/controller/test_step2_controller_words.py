"""The controller's boxes and log lines read their words from ``_step2_text``.

The re-segment question (a slice you drew on, a slice you finished), the
Discard question with a finalized slice selected, and the failed-round lines
and box: each is a ``_step2_text`` constant, so the guides can quote them and
the parity test holds them.  Qt-free fakes; the real methods are bound to them.
"""
from __future__ import annotations

from napari_epicycle.hitl_training_annotation.controller import (
    training_annotation_controller as tac,
)
from napari_epicycle.hitl_training_annotation.controller.training_annotation_controller import (  # noqa: E501
    TrainingAnnotationController,
)
from napari_epicycle.hitl_training_annotation.ui import _step2_text as T


class _Log:
    def __init__(self):
        self.lines = []

    def append(self, text):
        self.lines.append(text)


class _UI:
    def __init__(self):
        self.training_log_output = _Log()


class _Box:
    Yes = 1
    No = 0

    def __init__(self):
        self.calls = []

    def question(self, parent, title, body, buttons=None, default=None):
        self.calls.append((title, body))
        return self.No


def _ctrl(records):
    c = TrainingAnnotationController.__new__(TrainingAnnotationController)
    c.ui = _UI()
    c.sample_records = records
    c._append_ui_log = TrainingAnnotationController._append_ui_log.__get__(c)
    return c


def test_the_resegment_questions_are_the_constants(monkeypatch):
    box = _Box()
    monkeypatch.setattr(tac, "QMessageBox", box)
    c = _ctrl({"p_XY_z0001": {"status": "curating"},
               "p_XY_z0002": {"status": "accepted"}})
    c._touch_sample = lambda *a, **k: None
    c._confirm_resegment("p_XY_z0001")
    c._confirm_resegment("p_XY_z0002")
    assert box.calls == [
        (T.RESEGMENT_DRAWN_TITLE,
         T.RESEGMENT_DRAWN_BODY.format(slice_label="p_XY_z0001")),
        (T.RESEGMENT_DONE_TITLE,
         T.RESEGMENT_DONE_BODY.format(slice_label="p_XY_z0002",
                                      status="accepted")),
    ]
    log = c.ui.training_log_output.lines
    assert T.RESEGMENT_DRAWN_KEPT.format(slice_label="p_XY_z0001") in log
    assert T.RESEGMENT_DONE_KEPT.format(slice_label="p_XY_z0002",
                                        status="accepted") in log


def test_the_discard_question_is_the_constant(monkeypatch):
    import qtpy.QtWidgets as qw
    box = _Box()
    monkeypatch.setattr(qw, "QMessageBox", box)
    c = _ctrl({"p_XY_z0001": {"status": "staged"}})
    c._parse_all_selected_sample_ids = lambda: ["p_XY_z0001", "p_XY_z0002"]
    c._reject_annotation()
    assert box.calls == [(T.DISCARD_FINALIZED_TITLE,
                          T.DISCARD_FINALIZED_BODY.format(n=2))]


def test_the_failed_round_lines_are_the_constants():
    c = _ctrl({})
    c._use_sync_training = True        # headless: no box
    c._report_failed_views({
        "failed_views": [
            {"view_type": "axial", "stage": "training", "error": "CUDA OOM"},
        ]
    }, successful_buckets={"lateral"})
    assert c.ui.training_log_output.lines == [
        T.TRAIN_FAILED_LINE.format(bucket="axial", view_type="axial",
                                   stage="training", error="CUDA OOM"),
        T.TRAIN_FAILED_SUMMARY.format(
            buckets="axial",
            outcome=T.TRAIN_FAILED_ONLY.format(buckets="lateral")),
    ]


def test_the_failed_round_says_so_when_no_model_was_trained():
    c = _ctrl({})
    c._use_sync_training = True
    c._report_failed_views({"failed_views": [
        {"view_type": "xy", "stage": "training", "error": "x"}]})
    assert c.ui.training_log_output.lines[-1] == T.TRAIN_FAILED_SUMMARY.format(
        buckets="lateral", outcome=T.TRAIN_FAILED_NONE)


def test_the_failed_round_box_reads_the_constants():
    """The words of the box (shown only with a screen) are constants with
    the placeholders the code fills."""
    assert T.TRAIN_FAILED_TITLE == "Training incomplete"
    assert T.TRAIN_FAILED_TEXT.format(buckets="axial") == (
        "Training failed for the axial view(s).")
    assert T.TRAIN_FAILED_INFO.format(outcome="X.").startswith("X. ")
    import inspect
    src = inspect.getsource(TrainingAnnotationController._report_failed_views)
    for name in ("TRAIN_FAILED_TITLE", "TRAIN_FAILED_TEXT",
                 "TRAIN_FAILED_INFO"):
        assert f"_T2.{name}" in src, name
