"""Several segmentations per stack in the Step 4 state (Qt-free).

A segmentation has a fixed handle (the folder name of its results), a name
on screen that can change, a kind word and its own settings; every stack
keeps one result per segmentation.  The accessors act on the active one,
or on the one a ``for_target`` block names.
"""
import json

import pytest

from napari_epicycle.segmentation import _step4_text as T
from napari_epicycle.segmentation import _targets as TG
from napari_epicycle.segmentation.state_manager import (
    StackStateManager, step4_state_path,
)


@pytest.fixture
def sm(tmp_path):
    m = StackStateManager()
    m.load(str(tmp_path))
    return m


def test_a_fresh_state_has_one_segmentation_named_cells(sm):
    assert sm.target_order() == ["cells"]
    assert sm.active_target == "cells"
    assert sm.target_name() == "cells"
    assert sm.target_kind() == "cells"


def test_add_makes_a_handle_from_the_name_unique_ignoring_case(sm):
    t = sm.add_target("nuclei", "nuclei")
    assert t == "nuclei"
    assert sm.target_order() == ["cells", "nuclei"]
    assert sm.active_target == "cells"            # adding never switches
    t2 = sm.add_target("cells", "Cells")
    assert t2.casefold() not in {"cells", "nuclei"}
    assert sm.target_name(t2) == "Cells"
    # a name with spaces: the handle keeps only the allowed characters
    t3 = sm.add_target("cells", "cells wound v2")
    assert t3 == "cells_wound_v2"
    assert sm.target_kind(t3) == "cells"


def test_add_honours_folders_already_taken_on_disk(sm):
    t = sm.add_target("nuclei", "nuclei", taken=["nuclei"])
    assert t != "nuclei"


def test_a_kind_is_a_free_word(sm):
    t = sm.add_target("hcr puncta", "puncta")
    assert sm.target_kind(t) == "hcr puncta"
    assert TG.model_desc(sm.target_kind(t)) == \
        "The model that finds the hcr puncta."


def test_results_are_kept_per_segmentation(sm):
    sm.set_stack_status("A.tif", "finalized", n_cells=9)
    nuc = sm.add_target("nuclei", "nuclei")
    assert sm.result_status("A.tif", nuc) == "unprocessed"
    with sm.for_target(nuc):
        sm.set_stack_status("A.tif", "reconstructed", n_cells=40)
        assert sm.get_record("A.tif")["n_cells"] == 40
    assert sm.get_stack_status("A.tif") == "finalized"
    assert sm.get_record("A.tif")["n_cells"] == 9
    sm.set_active_target(nuc)
    assert sm.get_stack_status("A.tif") == "reconstructed"
    assert sm.get_status_counts()["reconstructed"] == 1


def test_stack_facts_are_shared(sm):
    sm.set_stack_status("A.tif", "reconstructed",
                        spacing={"zyx": [1, 0.5, 0.5]})
    nuc = sm.add_target("nuclei", "nuclei")
    sm.set_active_target(nuc)
    assert sm.get_record("A.tif")["spacing"] == {"zyx": [1, 0.5, 0.5]}


def test_settings_are_kept_per_segmentation(sm):
    sm.set_active_model({"kind": "refined", "lateral": "cells.pt"})
    sm.set_session_metadata(start_from="step3")
    nuc = sm.add_target("nuclei", "nuclei")
    sm.set_target_settings(nuc, channels=[1, 0], cell_width_um=6.0)
    sm.set_active_target(nuc)
    assert sm.get_active_model() is None
    assert sm.get_session_metadata()["start_from"] is None
    assert sm.target_settings()["channels"] == [1, 0]
    assert sm.target_settings("cells")["active_model"]["lateral"] == "cells.pt"


def test_rename_changes_only_the_name(sm):
    sm.set_stack_status("A.tif", "reconstructed")
    sm.rename_target("cells", "cell outlines")
    assert sm.target_order() == ["cells"]
    assert sm.target_name("cells") == "cell outlines"
    assert sm.get_stack_status("A.tif") == "reconstructed"


def test_name_taken_ignores_case_and_the_row_itself(sm):
    t = sm.add_target("nuclei", "Nuclei")
    assert sm.name_taken("nuclei")
    assert sm.name_taken("CELLS")
    assert not sm.name_taken("nuclei", but=t)
    assert not sm.name_taken("NUCLEI", but=t.lower())
    assert TG.name_problem(sm, "  ") == T.NEW_TARGET_NAME_EMPTY
    assert TG.name_problem(sm, "cells") == \
        T.NEW_TARGET_NAME_TAKEN.format(target="cells")
    assert TG.name_problem(sm, "membrane") == ""


def test_the_last_segmentation_cannot_be_removed(sm):
    with pytest.raises(ValueError):
        sm.remove_target("cells")


def test_remove_drops_only_its_results_and_moves_the_active_one(sm):
    sm.set_stack_status("A.tif", "finalized", n_cells=9)
    nuc = sm.add_target("nuclei", "nuclei")
    with sm.for_target(nuc):
        sm.set_stack_status("A.tif", "reconstructed")
    sm.set_active_target(nuc)
    sm.remove_target(nuc)
    assert sm.target_order() == ["cells"]
    assert sm.active_target == "cells"
    assert sm.get_stack_status("A.tif") == "finalized"
    assert sm.get_record("A.tif")["n_cells"] == 9


def test_the_scope_falls_back_to_the_active_one(sm):
    with sm.for_target("gone"):
        assert sm.scope_target == "cells"
    with sm.for_target(None):
        assert sm.scope_target == "cells"


def test_a_scope_block_nests_and_restores(sm):
    nuc = sm.add_target("nuclei", "nuclei")
    with sm.for_target(nuc):
        with sm.for_target("cells"):
            assert sm.scope_target == "cells"
        assert sm.scope_target == nuc
    assert sm.scope_target == "cells"


def test_saved_and_read_back(sm, tmp_path):
    sm.set_stack_status("A.tif", "finalized")
    nuc = sm.add_target("nuclei", "Nuclei DAPI")
    with sm.for_target(nuc):
        sm.set_stack_status("A.tif", "reconstructed")
    sm.set_active_target(nuc)
    assert sm.save()
    data = json.loads(step4_state_path(str(tmp_path)).read_text("utf-8"))
    assert data["target_order"] == ["cells", "Nuclei_DAPI"]
    assert data["session"]["active_target"] == "Nuclei_DAPI"
    assert data["targets"]["Nuclei_DAPI"]["kind"] == "nuclei"
    assert data["targets"]["Nuclei_DAPI"]["display_name"] == "Nuclei DAPI"
    sm2 = StackStateManager()
    sm2.load(str(tmp_path))
    assert sm2.active_target == "Nuclei_DAPI"
    assert sm2.get_stack_status("A.tif") == "reconstructed"
    assert sm2.result_status("A.tif", "cells") == "finalized"


def test_counts_and_words():
    k, n, m = TG.counts(["finalized", "qc_extracted", "reconstructed",
                         "predicted", "unprocessed", "failed"])
    assert (k, n, m) == (3, 6, 2)
    assert TG.row_line2(5, 6, 4) == \
        "5 of 6 stacks reconstructed · 4 measured"
    assert TG.combo_item("cells", 5, 6, active=True) == \
        "● cells  (5 of 6 stacks)"
    assert TG.combo_item("nuclei", 0, 1, active=False) == \
        "nuclei  (0 of 1 stack)"


def test_the_row_line_shows_from_the_second_segmentation_on():
    assert TG.row_targets_line([("cells", "finalized")]) == ""
    line = TG.row_targets_line([("cells", "finalized"),
                                ("nuclei", "unprocessed")])
    assert line.startswith("cells ●")
    assert line.endswith("nuclei ○")
    assert " · " in line


def _earlier_result(labels="x/labels_3d.tif"):
    return {"status": "reconstructed",
            "legacy_paths": {"labels_path": labels}}


def test_only_the_first_segmentation_waits_for_the_copy():
    from napari_epicycle.segmentation.state_manager import needs_layout_copy
    other = {"stacks": {"s1": {"results": {"nuclei": _earlier_result()}}}}
    first = {"stacks": {"s1": {"results": {"cells": _earlier_result()}}}}
    for converted in (True, False):
        assert not needs_layout_copy(other, converted=converted)
        assert needs_layout_copy(first, converted=converted)


def test_another_segmentation_holding_an_earlier_result_is_freed_at_load(
        sm, tmp_path):
    sm.set_stack_status("A.tif", "reconstructed")
    sm.add_target("nuclei", "nuclei")
    sm.set_active_target("nuclei")
    assert sm.save()
    path = step4_state_path(str(tmp_path))
    data = json.loads(path.read_text("utf-8"))
    (rec,) = data["stacks"].values()
    rec["results"]["nuclei"] = _earlier_result(str(tmp_path / "l.tif"))
    path.write_text(json.dumps(data), encoding="utf-8")
    again = StackStateManager()
    again.load(str(tmp_path))
    assert not again.layout_pending
    assert again.result_status("A.tif", "nuclei") == "unprocessed"
    assert again.result_status("A.tif", "cells") == "reconstructed"
    assert again.take_logs() == [T.STATE_ADOPTED_DROPPED.format(
        target="nuclei", results="1 earlier-version result")]
    # a result of this version's own (a region) is never dropped
    rec["results"]["nuclei"] = {"status": "reconstructed",
                                "region": {"stack_id": "A", "target": "nuclei"}}
    path.write_text(json.dumps(data), encoding="utf-8")
    third = StackStateManager()
    third.load(str(tmp_path))
    assert third.result_status("A.tif", "nuclei") == "reconstructed"
    assert third.take_logs() == []


def test_an_earlier_versions_run_is_adopted_into_the_first_one_only(tmp_path):
    """Before the copy: an unreferenced run of the earlier version becomes a
    result of the first segmentation, never of another one."""
    from .test_step4_layout_copy import _v2_workspace
    ws = _v2_workspace(tmp_path)
    run = ws / "artifacts" / "step4" / "runs" / "20261101T000000Z"
    m = StackStateManager()
    m.load(str(ws))
    assert m.layout_pending
    nuc = m.add_target("nuclei", "nuclei")
    manifests = [{"labels_path": str(run / "labels_3d.tif"),
                  "source_stack_path": str(ws / "P2.tif")}]
    cache = ws / "artifacts" / "step4" / "prediction_cache"
    with m.for_target(nuc):
        assert m.reconcile_with_disk(cache_dir=cache,
                                     manifests=manifests) == {}
        assert m.get_stack_status("P2.tif") == "unprocessed"
    changes = m.reconcile_with_disk(cache_dir=cache, manifests=manifests)
    assert "re-adopted" in changes["P2.tif"]
    assert m.result_status("P2.tif", "cells") == "reconstructed"
    assert m.result_status("P2.tif", nuc) == "unprocessed"
