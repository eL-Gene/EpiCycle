"""Step 3 says when "Remove specks smaller than" emptied a result.

A patch's Reconstruct result carries what the specks step removed
(``speck_filter``).  When it removed more than half of what the model found,
or every object, the log gets the sentence for that patch and the finished
run's status line shows the first one (amber) instead of the bare count.  A
normal result says nothing.  The knob shows its unit, and its tooltip adds
the size at the voxel size of the patch the cell width line names.

The handlers run on a stand-in (the folder's ``Bare`` pattern); the knob on
the real panel.  Run one file at a time with ``-o addopts=""``.
"""
from __future__ import annotations

import os
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
np = pytest.importorskip("numpy")

from napari_epicycle.fusion_reconstruction import _step3_pr_text as P  # noqa: E402
from napari_epicycle.fusion_reconstruction import controller as C  # noqa: E402

CTL = C.FusionReconstructionController


@pytest.fixture(scope="module")
def app():
    from qtpy.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


class Bare:
    """A controller stand-in: the two handlers and the note run for real;
    any other attribute is a MagicMock; the log and the status line are
    recorders."""

    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.log = []
        self.status = []
        self._append_log = self.log.append
        self._pr_status = lambda text, kind="neutral": self.status.append(
            (text, kind))
        self._pr_done_kind = CTL._pr_done_kind
        self._note_speck_loss = types.MethodType(CTL._note_speck_loss, self)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        m = MagicMock(name=name)
        self.__dict__[name] = m
        return m


def _speck(before, after, n=10000):
    return {"min_size": n, "voxels_before": before, "voxels_after": after,
            "voxels_removed": before - after}


def _run(results):
    """One Reconstruct of the patches *results* ({name: (speck, n_cells)})."""
    b = Bare(_serial_recon_launch_epoch=None, _run_epoch=0,
             _pipeline_patch_count=len(results), _pipeline_errors=0,
             _pipeline_start_time=0.0, _recon_speck_lines=[])
    for name, (speck, n) in results.items():
        CTL._on_serial_recon_patch_done(b, name, {
            "run_id": "r", "speck_filter": speck,
            "result": types.SimpleNamespace(stats={"num_cells_final": n})})
    CTL._on_serial_recon_complete(b)
    return b


def _sentence(name, pct, k, n="10,000"):
    return " ".join((P.S3_SPECKS_DROPPED.format(
        name=name, n=n, pct=pct, k=k), P.S3_SPECKS_LOWER))


def test_a_patch_emptied_by_the_specks_step_is_said():
    b = _run({"nuc.tif": (_speck(80_000, 0), 0)})
    line = _sentence("nuc.tif", 100, "80,000")
    assert line in b.log
    assert b.status[-1] == (line, "warn")


def test_more_than_half_removed_is_said_and_the_first_patch_shows():
    b = _run({"a.tif": (_speck(10_000, 9_500), 30),          # normal
              "b.tif": (_speck(10_000, 2_000), 3),
              "c.tif": (_speck(500, 0, n=200), 0)})
    first = _sentence("b.tif", 80, "8,000")
    assert first in b.log
    assert _sentence("c.tif", 100, "500", n="200") in b.log
    assert not any(line.startswith("a.tif:") for line in b.log)
    assert b.status[-1] == (first, "warn")


def test_a_normal_run_keeps_its_done_line():
    b = _run({"a.tif": (_speck(10_000, 9_000), 30),
              "old.tif": (None, 0)})              # made before the record
    assert not any("Remove specks" in line for line in b.log)
    text, kind = b.status[-1]
    assert "Remove specks" not in text and kind == "neutral"


# ------------------------------------------------------------- the knob


@pytest.fixture
def w(app):
    from napari_epicycle.fusion_reconstruction.ui import (
        FusionReconstructionCuration,
    )
    widget = FusionReconstructionCuration(viewer=None)
    yield widget
    timer = getattr(widget.controller.state_manager, "_save_timer", None)
    if timer is not None:
        timer.stop()
    widget.deleteLater()
    app.processEvents()


def test_the_knob_shows_its_unit(w):
    sb = w.post_small_obj_sb
    assert sb.suffix() == P.S3_SPECKS_SUFFIX
    assert sb.text() == "10000" + P.S3_SPECKS_SUFFIX
    assert sb.toolTip() == P.S3_HELP_LINES["post_small_obj_sb"]


def test_the_size_line_names_the_patch_spacing(w, tmp_path):
    import json
    import tifffile
    from napari_epicycle.data_preparation._paths import step1_state_path
    ws = tmp_path / "ws"
    c = w.controller
    c.working_dir = str(ws)
    c.state_manager.active_run_id = "default"
    c.state_manager.load(str(ws))
    folder = ws / "patches"
    folder.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(folder / "A.tif"), np.zeros((4, 8, 8), np.uint8))
    c.loaded_stack_dir = str(folder)
    c.state_manager._state["patches"] = {"A.tif": {"status": "unprocessed"}}
    c.state_manager._state["ticked"] = ["A.tif"]
    path = step1_state_path(str(ws))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema_version": 2,
        "sources": [{"source_id": "sa", "path": "D:/a.tif",
                     "voxel_size": [2.0, 0.5, 0.5]}],
        "patches": [{"patch_name": "A", "relative_path": "patches/A.tif",
                     "sidecar_path": "patches/A.json", "source_id": "sa",
                     "source_kind": "raw"}]}), encoding="utf-8")
    c._refresh_patch_state_list()
    c._update_cell_width_line()
    sb = w.post_small_obj_sb
    line = P.S3_HELP_LINES["post_small_obj_sb"]
    assert sb.toolTip() == line + "\n" + P.S3_SPECKS_SIZE.format(
        n="10,000", um3="5,000", z="2", y="0.5", x="0.5", d="21.2")
    sb.setValue(0)
    assert sb.toolTip() == line
