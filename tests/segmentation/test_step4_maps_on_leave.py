"""The Workbench's maps are written when the loaded stack is left.

Marks are written as they are made, so Save stays grey after Measure, a
PCA / UMAP and marking; the maps (the EDA state: PCA, UMAP, t-SNE, the
ticks and the seed) were written only by Save or Finalize, and a switch to
another segmentation dropped them.  Now they are written, under the keyed
name of the segmentation they were made on, at every leave the marks are
written at (a load, a segmentation switch, a workspace change, leaving
Step 4, closing EpiCycle) -- never with unsaved label edits (Save or Discard
decides those), never under a Step 4 job, never when nothing was computed.
Save's help line says why it is grey.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from napari_epicycle.fusion_reconstruction.qc_features import load_eda_state
from napari_epicycle.segmentation import _step4_region as R
from napari_epicycle.segmentation import _step4_text as T

from .test_step4_target_switch import _load, _new, _settle_load, copied  # noqa: F401


def _with_nuclei_result(ws, c):
    """P1.tif gets a nuclei result too, so a switch opens it again."""
    with c.state_manager.for_target("nuclei"):
        rec = c.state_manager.get_record("P1.tif")
        rec["target"], rec["target_kind"] = "nuclei", "nuclei"
        lab = np.zeros((3, 6, 6), np.uint32)
        lab[0:2, 1:4, 1:4] = 1
        sid = R.segment_into_region(str(ws), rec, lab)[0]
        c.state_manager.set_stack_status(
            "P1.tif", "reconstructed",
            region={"stack_id": sid, "target": "nuclei"})


def _table(n=2):
    return pd.DataFrame({"label": np.arange(1, n + 1),
                         "area": np.arange(1, n + 1, dtype=float),
                         "qc_tier": [""] * n})


def _maps_on(c):
    """A Workbench with a UMAP computed on the loaded stack's table."""
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )
    df = _table()
    c._qc_features_df = df
    wb = c._analysis_widget
    if wb is None:
        wb = c._analysis_widget = AnalysisControlsWidget()
    wb.set_feature_data(df)
    wb.qc_plot_widget.set_features(df)
    umap = np.arange(len(df) * 2, dtype=float).reshape(len(df), 2) + 0.5
    wb.qc_plot_widget._umap_cache = umap
    wb._cluster_seed_spin.setValue(4321)
    return df, umap


def _files(c, key):
    d = c._eda_dir()
    return (d / f"{key}_eda.npz").is_file(), (d / f"{key}_eda.json").is_file()


def test_a_switch_keeps_the_maps_without_save(qapp, copied):  # noqa: F811
    ws, c = copied
    _new(c)
    _with_nuclei_result(ws, c)
    _load(qapp, c)
    df, umap = _maps_on(c)
    assert not c._has_unsaved_changes            # Save is grey
    assert c._switch_target("nuclei")
    _settle_load(qapp, c)
    # written under the cells name; nothing under the nuclei name
    assert _files(c, "P1.tif") == (True, True)
    assert c._current_stack_name == "P1.tif"     # the nuclei result
    assert c._keyed("P1.tif") == "P1.tif__nuclei"
    assert _files(c, "P1.tif__nuclei") == (False, False)
    # back to cells: nothing was computed on nuclei, nothing is written
    assert c._switch_target("cells")
    _settle_load(qapp, c)
    assert _files(c, "P1.tif__nuclei") == (False, False)
    # the restore of the cells stack finds the maps made before the switch
    c._qc_features_df = df
    c._cached_eda_state = None
    c._restore_eda_state()
    got = c._cached_eda_state
    assert got is not None
    assert np.array_equal(got["umap_cache"], umap)
    assert got["ui_state"]["cluster_seed"] == 4321


def test_a_load_of_another_stack_keeps_the_maps(qapp, copied):  # noqa: F811
    ws, c = copied
    _load(qapp, c)
    _, umap = _maps_on(c)
    assert c._settle_unsaved("a load")
    res = load_eda_state(c._eda_dir(), c._keyed("P1.tif"), df=_table())
    assert res is not None and np.array_equal(res["umap_cache"], umap)


def test_unsaved_label_edits_are_not_written_at_a_switch(qapp, copied):  # noqa: F811
    """The maps of edited, unsaved cells follow Save or Discard: Discard
    drops them with the edits."""
    ws, c = copied
    _new(c)
    _load(qapp, c)
    _maps_on(c)
    c._labels_dirty = True
    c._ask_unsaved = lambda stack: "discard"
    assert c._switch_target("nuclei")
    _settle_load(qapp, c)
    assert _files(c, "P1.tif") == (False, False)


def test_nothing_computed_writes_nothing(qapp, copied):  # noqa: F811
    ws, c = copied
    _load(qapp, c)
    c._qc_features_df = _table()                   # measured, no map
    assert c._settle_unsaved("a load")
    assert _files(c, "P1.tif") == (False, False)


@pytest.mark.parametrize("flag", ["_measure_running", "_save_in_flight"])
def test_never_under_a_job(qapp, copied, flag):  # noqa: F811
    ws, c = copied
    _load(qapp, c)
    _maps_on(c)
    setattr(c, flag, True)
    try:
        c._flush_maps_now("closing EpiCycle")
    finally:
        setattr(c, flag, False)
    assert _files(c, "P1.tif") == (False, False)


def test_a_restore_not_yet_shown_is_not_written_over(qapp, copied):  # noqa: F811
    """A restored set still waiting for the Workbench is on disk already:
    the plot's half-filled caches never overwrite it."""
    ws, c = copied
    _load(qapp, c)
    _maps_on(c)
    c._cached_eda_state = {"pca_result": None, "umap_cache": None}
    c._flush_maps_now("a load")
    assert _files(c, "P1.tif") == (False, False)


def test_leaving_step4_writes_the_maps(qapp, copied):  # noqa: F811
    ws, c = copied
    _load(qapp, c)
    _, umap = _maps_on(c)
    assert c.on_step_exit() is not False
    res = load_eda_state(c._eda_dir(), c._keyed("P1.tif"), df=_table())
    assert res is not None and np.array_equal(res["umap_cache"], umap)


def test_closing_epicycle_writes_the_maps(qapp, copied):  # noqa: F811
    ws, c = copied
    _load(qapp, c)
    _, umap = _maps_on(c)
    assert c.on_app_close() is True
    res = load_eda_state(c._eda_dir(), c._keyed("P1.tif"), df=_table())
    assert res is not None and np.array_equal(res["umap_cache"], umap)


def test_saves_help_line_says_why_it_is_grey():
    line = T.STEP4_HELP_LINES["save_tiers_btn"]
    assert line == T.SAVE_LINE_HEAD + " " + T.SAVE_GREY_WHY
    assert "maps" in T.SAVE_GREY_WHY and "leave" in T.SAVE_GREY_WHY


def test_the_grey_save_button_carries_its_reason(qapp, tmp_path):
    from ._step4_panel import close, make_workspace, panel
    w = panel(qapp, make_workspace(tmp_path, patches=("P1.tif",)))
    try:
        assert not w.save_tiers_btn.isEnabled()
        assert w.save_tiers_btn.toolTip().endswith(T.SAVE_GREY_WHY)
    finally:
        close(w)
