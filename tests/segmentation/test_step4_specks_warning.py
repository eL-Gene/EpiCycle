"""Step 4 says when "Remove specks smaller than" emptied a result.

A Reconstruct's result carries what the specks step removed
(``speck_filter``).  When it removed more than half of what the model found,
or every object, the log gets the sentence, the done line shows it instead
of the bare count, and the row keeps a note (``speck_loss`` on the record)
until a later Reconstruct says otherwise.  A normal result says nothing.

Qt-free controller on the folder's fakes; the panel test is Qt-backed.
"""
from __future__ import annotations

import pytest

from napari_epicycle.segmentation import _step4_rows as R
from napari_epicycle.segmentation import _step4_text as T

from ._step4_fakes import controller


def _speck(before, after, n=10000):
    return {"min_size": n, "voxels_before": before, "voxels_after": after,
            "voxels_removed": before - after}


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    w.mkdir()
    (w / "stack.tif").write_bytes(b"12345")
    return w


def _reconstructed(ctrl, ws, speck, n_cells):
    run = ws / "artifacts" / "step4" / "runs" / "r1"
    run.mkdir(parents=True, exist_ok=True)
    labels = run / "labels_3d.tif"
    labels.write_bytes(b"x")
    ctrl._begin_run("reconstruct", [{"stack_name": "stack.tif"}])
    ctrl._on_stack_completed("stack.tif", {
        "labels_path": str(labels), "source_stack_path": str(ws / "stack.tif"),
        "made_with": None, "num_cells_final": n_cells,
        "speck_filter": speck})
    ctrl._on_all_stacks_completed()


def _sentence(pct, k, n="10,000"):
    return " ".join((T.SEG_SPECKS_DROPPED.format(
        name="stack.tif", n=n, pct=pct, k=k), T.SEG_SPECKS_LOWER))


def test_a_result_emptied_by_the_specks_step_is_said(ws):
    ctrl = controller(ws)
    _reconstructed(ctrl, ws, _speck(1_200_000, 0), 0)
    line = _sentence(100, "1,200,000")
    assert line in ctrl.ui.log_output.lines
    # the done line: short and amber, the whole sentence as its tooltip
    assert ctrl.ui.run_status_label.text() == T.SEG_DONE_SPECKS.format(pct=100)
    assert ctrl.ui.seg_status["warn"] is True
    assert ctrl.ui.seg_status["tip"] == line
    rec = ctrl.state_manager.get_record("stack.tif")
    assert rec["n_cells"] == 0
    assert rec["speck_loss"]["pct"] == 100
    row = R.build_row({"name": "stack.tif"}, rec)
    note = T.ROW_WARN_SPECKS.format(pct=100)
    assert note in row["warns_wide"] and note in row["warns_narrow"]


def test_most_of_the_mask_removed_is_said_with_objects_left(ws):
    ctrl = controller(ws)
    _reconstructed(ctrl, ws, _speck(10_000, 3_000), 4)
    line = _sentence(70, "7,000")
    assert line in ctrl.ui.log_output.lines
    assert ctrl.ui.run_status_label.text() == T.SEG_DONE_SPECKS.format(pct=70)
    assert ctrl.ui.seg_status["tip"] == line


def test_a_normal_result_says_nothing(ws):
    ctrl = controller(ws)
    _reconstructed(ctrl, ws, _speck(10_000, 9_000), 40)
    log = ctrl.ui.log_output.text()
    assert "Remove specks" not in log
    assert "Remove specks" not in ctrl.ui.run_status_label.text()
    rec = ctrl.state_manager.get_record("stack.tif")
    assert "speck_loss" not in rec
    row = R.build_row({"name": "stack.tif"}, rec)
    assert not any("specks" in w for w in row["warns_wide"])


def test_an_old_result_without_the_record_says_nothing(ws):
    ctrl = controller(ws)
    _reconstructed(ctrl, ws, None, 0)
    assert "Remove specks" not in ctrl.ui.log_output.text()


def test_a_later_normal_reconstruct_drops_the_note(ws):
    ctrl = controller(ws)
    _reconstructed(ctrl, ws, _speck(5_000, 0), 0)
    assert "speck_loss" in ctrl.state_manager.get_record("stack.tif")
    _reconstructed(ctrl, ws, _speck(5_000, 4_900), 12)
    assert "speck_loss" not in ctrl.state_manager.get_record("stack.tif")
    assert "Remove specks" not in ctrl.ui.run_status_label.text()


# ------------------------------------------------------------- the knob


@pytest.fixture
def w(qapp, tmp_path):
    from ._step4_panel import close, make_workspace, panel
    ws = make_workspace(tmp_path, patches=("P1.tif",))
    w = panel(qapp, ws)
    yield w
    close(w)


def test_the_knob_shows_its_unit(w):
    sb = w.post_small_obj_sb
    assert sb.suffix() == T.SEG_SPECKS_SUFFIX
    assert sb.text() == "10000" + T.SEG_SPECKS_SUFFIX


def test_the_size_line_follows_the_voxel_size_and_the_value(w):
    sb = w.post_small_obj_sb
    line = T.STEP4_HELP_LINES["post_small_obj_sb"]
    assert sb.toolTip() == line                 # no voxel size: the line only
    w.set_specks_spacing([1.0, 0.3, 0.3])
    assert sb.toolTip() == line + "\n" + T.SEG_SPECKS_SIZE.format(
        n="10,000", um3="900", z="1", y="0.3", x="0.3", d="12.0")
    sb.setValue(200)
    assert sb.toolTip().endswith(T.SEG_SPECKS_SIZE.format(
        n="200", um3="18", z="1", y="0.3", x="0.3", d="3.25"))
    sb.setValue(0)                              # the step is off
    assert sb.toolTip() == line
    w.set_specks_spacing(None)
    sb.setValue(10000)
    assert sb.toolTip() == line
