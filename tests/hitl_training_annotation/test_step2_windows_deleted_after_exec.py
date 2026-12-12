"""Step 2's modal run windows are deleted once they return.

New Run, Import Pairs, Import External Pairs and Manage Runs are built with
the Step 2 panel as their parent and run with ``exec_()``.  A window nothing
deletes stays a hidden child of the panel for the whole session, one more
per opening, with the callbacks it holds.  The controller reads the answer
first, then ``deleteLater()``s the window.  Qt-backed (offscreen); the
windows are replaced by stand-ins that return at once.
"""
from __future__ import annotations

import gc
import os
import weakref

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QCoreApplication, QEvent  # noqa: E402
from qtpy.QtWidgets import QApplication, QDialog, QWidget  # noqa: E402

from napari_epicycle.hitl_training_annotation.controller.training_annotation_controller import (  # noqa: E402
    TrainingAnnotationController,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _flush(app):
    # two turns: the window goes in the first, and anything PyQt holds for
    # it (slots deleted later themselves) in the second
    for _ in range(2):
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        app.processEvents()
        gc.collect()


def _stand_in(made, accepted):
    class _Win(QDialog):
        def __init__(self, *a, parent=None, **_k):
            super().__init__(parent)
            made.append(weakref.ref(self))

        def exec_(self):
            return 1 if accepted else 0

        def get_result(self):
            return None          # an accepted window without a result stops

        def set_summaries_provider(self, _fn):
            pass

    return _Win


def _controller(tmp_path, panel):
    c = TrainingAnnotationController.__new__(TrainingAnnotationController)
    c.working_dir = str(tmp_path)
    c.ui = panel
    c.active_run_id = "cell"
    c._list_runs_for_ui = lambda: [
        {"run_id": "cell", "display_name": "Cell", "archived": False,
         "is_active": True},
        {"run_id": "nuclei", "display_name": "Nuclei", "archived": False,
         "is_active": False},
    ]
    c._refresh_run_picker = lambda: None
    c._append_ui_log = lambda *_a, **_k: None
    return c


@pytest.mark.parametrize("accepted", [False, True])
def test_new_run_is_gone_after_exec(app, tmp_path, monkeypatch, accepted):
    from napari_epicycle.hitl_training_annotation import _new_run_dialog

    made = []
    monkeypatch.setattr(_new_run_dialog, "NewRunDialog",
                        _stand_in(made, accepted))
    panel = QWidget()
    try:
        c = _controller(tmp_path, panel)
        c._layout_allows_new_run = lambda: True
        c._snapshot_viewer_channels = lambda: []
        c._step2_write_target = lambda: "run"
        c._on_new_run_button_clicked()
        assert len(made) == 1
        _flush(app)
        assert made[0]() is None, "the New Run window was never deleted"
    finally:
        panel.deleteLater()
        _flush(app)


def test_manage_runs_is_gone_after_exec(app, tmp_path, monkeypatch):
    from napari_epicycle.hitl_training_annotation import (
        _manage_runs_panel, _paths,
    )

    made = []
    monkeypatch.setattr(_manage_runs_panel, "ManageRunsPanel",
                        _stand_in(made, False))
    monkeypatch.setattr(_paths, "is_new_layout_state", lambda _ws: True)
    panel = QWidget()
    try:
        c = _controller(tmp_path, panel)
        c._on_manage_runs_clicked()
        assert len(made) == 1
        _flush(app)
        assert made[0]() is None, "the Manage Runs window was never deleted"
    finally:
        panel.deleteLater()
        _flush(app)


@pytest.mark.parametrize("module_name,class_name,handler", [
    ("_import_pairs_dialog", "ImportPairsDialog", "_on_import_pairs_clicked"),
    ("_import_external_pairs_dialog", "ImportExternalPairsDialog",
     "_on_import_external_clicked"),
])
@pytest.mark.parametrize("accepted", [False, True])
def test_an_import_window_is_gone_after_exec(app, tmp_path, monkeypatch,
                                             module_name, class_name,
                                             handler, accepted):
    import importlib

    from napari_epicycle.hitl_training_annotation import _paths

    mod = importlib.import_module(
        f"napari_epicycle.hitl_training_annotation.{module_name}")
    made = []
    monkeypatch.setattr(mod, class_name, _stand_in(made, accepted))
    monkeypatch.setattr(_paths, "is_new_layout_state", lambda _ws: True)
    panel = QWidget()
    try:
        c = _controller(tmp_path, panel)
        c._require_run = lambda *_a, **_k: True
        c._step2_word = lambda name: name
        c._get_run_display_name = lambda rid: rid
        getattr(c, handler)()
        assert len(made) == 1
        _flush(app)
        assert made[0]() is None, f"the {class_name} window was never deleted"
    finally:
        panel.deleteLater()
        _flush(app)
