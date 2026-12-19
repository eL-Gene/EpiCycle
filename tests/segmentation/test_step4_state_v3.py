"""step4_state.json schema 3: stacks keyed by stack id, results per
segmentation, the schema-2 file read and converted in memory only."""
import json
from pathlib import Path

import pytest

from napari_epicycle.segmentation.state_manager import (
    StackStateManager, migrate_v2_to_v3, needs_layout_copy,
    step4_state_path, step4_v2_copy_path,
)


def _v2(ws, stacks, session=None, active=None):
    data = {"schema_version": 2, "workspace_root": str(ws), "stacks": stacks,
            "session": session or {}, "active_stack": active,
            "last_updated": "2026-11-01T10:00:00", "migrated_from_legacy_at": None}
    p = step4_state_path(str(ws))
    p.write_text(json.dumps(data), encoding="utf-8")
    return p, data


def test_round_trip_schema3(tmp_path):
    sm = StackStateManager()
    sm.load(str(tmp_path))
    sm.set_stack_status("Stack A.tif", "reconstructed", n_cells=4,
                        stack_shape=[3, 4, 5], region={"stack_id": "x"})
    sm.set_ticked(["Stack A.tif"])
    sm.set_active_model({"kind": "x"})
    sm.set_session_metadata(start_from="pretrained", stack_folders=["f"])
    sm.active_stack = "Stack A.tif"
    assert sm.save()
    data = json.loads(step4_state_path(str(tmp_path)).read_text("utf-8"))
    assert data["schema_version"] == 3
    (sid, rec), = data["stacks"].items()
    assert sid == "Stack_A"
    assert rec["display_name"] == "Stack A.tif"
    assert rec["stack_shape"] == [3, 4, 5]                 # a stack fact
    assert rec["results"]["cells"]["n_cells"] == 4          # a result key
    assert data["session"]["ticked"] == [sid]
    assert data["active_stack"] == sid
    assert data["targets"]["cells"]["settings"]["active_model"] == {"kind": "x"}
    assert data["targets"]["cells"]["settings"]["start_from"] == "pretrained"
    sm2 = StackStateManager()
    sm2.load(str(tmp_path))
    assert sm2.get_stack_status("Stack A.tif") == "reconstructed"
    assert sm2.get_record("stack a.TIF")["n_cells"] == 4
    assert sm2.get_record(sid)["stack_id"] == sid
    assert sm2.get_ticked() == ["Stack A.tif"]
    assert sm2.active_stack == "Stack A.tif"
    assert sm2.get_active_model() == {"kind": "x"}
    assert sm2.get_session_metadata()["start_from"] == "pretrained"
    assert sm2.get_session_metadata()["stack_folders"] == ["f"]
    assert sm2.converted_from is None and not sm2.layout_pending


def test_stack_ids_unique_ignoring_case(tmp_path):
    sm = StackStateManager()
    sm.load(str(tmp_path))
    sm.register_stacks(["a.tif", "A.tiff", "a b.tif"])
    ids = {sm.get_record(n)["stack_id"] for n in ("a.tif", "A.tiff", "a b.tif")}
    assert len({i.casefold() for i in ids}) == 3


def test_v2_converted_in_memory_without_a_write(tmp_path):
    p, _ = _v2(tmp_path, {
        "b.tif": {"status": "qc_extracted", "labels_path": str(tmp_path / "x.tif"),
                  "qc_features_csv": str(tmp_path / "q.csv"), "n_cells": 3,
                  "spacing": {"zyx": [1, 1, 1]}},
        "a.tif": {"status": "unprocessed"},
    }, session={"ticked": ["b.tif"], "active_model": {"k": 1},
                "start_from": "s", "stack_folders": ["d"]}, active="b.tif")
    before = p.read_bytes()
    sm = StackStateManager()
    sm.load(str(tmp_path))
    assert p.read_bytes() == before                       # nothing written
    assert not step4_v2_copy_path(str(tmp_path)).exists()
    assert sm.converted_from == 2
    assert sm.layout_pending                               # b has a result
    rec = sm.get_record("b.tif")
    assert rec["legacy_key"] == "b.tif"
    assert rec["display_name"] == "b.tif"
    assert rec["labels_path"].endswith("x.tif")            # earlier layout read
    assert rec["legacy_paths"]["qc_features_csv"].endswith("q.csv")
    assert rec["spacing"] == {"zyx": [1, 1, 1]}
    assert sm.get_ticked() == ["b.tif"]                    # M5: ticks migrated
    assert sm.active_stack == "b.tif"
    assert sm.get_active_model() == {"k": 1}
    assert sm.get_session_metadata()["start_from"] == "s"
    # the read-only mode: every save refused, the file untouched
    assert sm.save() is False
    assert p.read_bytes() == before


def test_v2_without_results_saves_as_v3_and_keeps_a_v2_copy(tmp_path):
    p, _ = _v2(tmp_path, {"a.tif": {"status": "unprocessed"}})
    before = p.read_bytes()
    sm = StackStateManager()
    sm.load(str(tmp_path))
    assert sm.converted_from == 2 and not sm.layout_pending
    assert sm.save()
    copy2 = step4_v2_copy_path(str(tmp_path))
    assert copy2.read_bytes() == before                    # byte copy first
    assert json.loads(p.read_text("utf-8"))["schema_version"] == 3
    # never overwritten
    sm.update_record("a.tif", n_cells=1)
    assert sm.save()
    assert copy2.read_bytes() == before


def test_layout_copy_save_is_allowed(tmp_path):
    _v2(tmp_path, {"b.tif": {"status": "reconstructed",
                             "labels_path": str(tmp_path / "x.tif")}})
    sm = StackStateManager()
    sm.load(str(tmp_path))
    assert sm.layout_pending
    state = sm.state_copy()
    sid = next(iter(state["stacks"]))
    state["stacks"][sid]["results"]["cells"]["region"] = {"stack_id": sid, "target": "cells"}
    sm.apply_layout_copy(state)
    assert not sm.layout_pending
    assert sm.save(layout_copy=True)
    assert step4_v2_copy_path(str(tmp_path)).exists()
    rec = sm.get_record("b.tif")
    assert "labels_path" not in rec                        # the region owns it
    assert rec["legacy_paths"]["labels_path"].endswith("x.tif")


def test_migrate_v2_to_v3_is_pure_and_sorted():
    v2 = {"schema_version": 2, "stacks": {"z.tif": {"status": "predicted"},
                                          "Z.tiff": {"status": "unprocessed"}},
          "session": {}, "active_stack": None}
    out = migrate_v2_to_v3(v2)
    assert v2["stacks"]["z.tif"] == {"status": "predicted"}    # not mutated
    again = migrate_v2_to_v3(v2)
    assert list(out["stacks"]) == list(again["stacks"])        # stable ids
    assert {r["legacy_key"] for r in out["stacks"].values()} == {"z.tif", "Z.tiff"}
    assert needs_layout_copy(out)


def test_known_region_ids_are_kept(tmp_path):
    (tmp_path / "regions" / "kept_id").mkdir(parents=True)
    (tmp_path / "regions" / "kept_id" / "stack.json").write_text(json.dumps(
        {"input": {"legacy_key": "a.tif"}}), encoding="utf-8")
    _v2(tmp_path, {"a.tif": {"status": "predicted"}})
    sm = StackStateManager()
    sm.load(str(tmp_path))
    assert sm.get_record("a.tif")["stack_id"] == "kept_id"


@pytest.mark.parametrize("schema", [4, 9])
def test_newer_than_3_is_read_only(tmp_path, schema):
    p = step4_state_path(str(tmp_path))
    p.write_text(json.dumps({"schema_version": schema, "stacks": {}}), encoding="utf-8")
    sm = StackStateManager()
    sm.load(str(tmp_path))
    assert sm.newer_schema == schema
    assert sm.save() is False


def test_v3_is_not_newer(tmp_path):
    sm = StackStateManager()
    sm.load(str(tmp_path))
    sm.register_stacks(["a.tif"])
    assert sm.save()
    sm2 = StackStateManager()
    sm2.load(str(tmp_path))
    assert sm2.newer_schema is None and sm2.loaded_from == "new"


def test_restore_record_keeps_other_targets(tmp_path):
    sm = StackStateManager()
    sm.load(str(tmp_path))
    sm.set_stack_status("a.tif", "reconstructed", n_cells=2)
    sid = sm.get_record("a.tif")["stack_id"]
    sm._state["stacks"][sid]["results"]["nuclei"] = {"status": "predicted"}
    rec = sm.get_record("a.tif")
    sm.update_record("a.tif", n_cells=9)
    sm.restore_record("a.tif", rec)
    assert sm.get_record("a.tif")["n_cells"] == 2
    assert sm._state["stacks"][sid]["results"]["nuclei"] == {"status": "predicted"}


def test_recovery_offer_for_a_set_aside_v3(tmp_path):
    """H6: an earlier EpiCycle set the schema-3 file aside and wrote a
    schema-2 one; the set-aside one is offered back, never put back silently."""
    (tmp_path / "regions").mkdir()
    sm = StackStateManager()
    sm.load(str(tmp_path))
    sm.set_stack_status("a.tif", "reconstructed", region={"stack_id": "a", "target": "cells"})
    sm._state["last_updated"] = "2026-12-14T00:00:00"
    v3_bytes = json.dumps(sm._state)
    aside = Path(str(step4_state_path(str(tmp_path))) + ".corrupt-20261214")
    aside.write_text(v3_bytes, encoding="utf-8")
    p, _ = _v2(tmp_path, {"a.tif": {"status": "reconstructed",
                                    "labels_path": str(tmp_path / "x.tif")}})
    sm2 = StackStateManager()
    sm2.load(str(tmp_path))
    assert sm2.recovery_candidate is not None
    assert sm2.recovery_candidate[0] == aside
    assert json.loads(p.read_text("utf-8"))["schema_version"] == 2   # not silent
    assert sm2.restore_recovery()
    assert json.loads(p.read_text("utf-8"))["schema_version"] == 3
    assert list(tmp_path.glob("step4_state.json.v2-after-v3-*"))     # kept
    sm3 = StackStateManager()
    sm3.load(str(tmp_path))
    assert sm3.get_record("a.tif")["region"] == {"stack_id": "a", "target": "cells"}


def _v3_set_aside(tmp_path, stamp="2026-12-14T00:00:00"):
    (tmp_path / "regions").mkdir(exist_ok=True)
    sm = StackStateManager()
    sm.load(str(tmp_path))
    sm.set_stack_status("a.tif", "reconstructed",
                        region={"stack_id": "a", "target": "cells"})
    sm._state["last_updated"] = stamp
    aside = Path(str(step4_state_path(str(tmp_path))) + ".corrupt-20261214")
    aside.write_text(json.dumps(sm._state), encoding="utf-8")
    return aside


def test_recovery_offered_when_the_older_file_is_dated_later(tmp_path):
    """The real round trip: the older EpiCycle sets the schema-3 file aside
    and THEN saves its schema-2 file, so the schema-2 file is always the
    later one; the set-aside file is still offered."""
    aside = _v3_set_aside(tmp_path, "2026-12-14T00:00:00")
    p, data = _v2(tmp_path, {"a.tif": {"status": "reconstructed",
                                       "labels_path": str(tmp_path / "x.tif")}})
    data["last_updated"] = "2026-12-15T09:30:00"          # written after
    p.write_text(json.dumps(data), encoding="utf-8")
    sm = StackStateManager()
    sm.load(str(tmp_path))
    assert sm.recovery_candidate is not None
    assert sm.recovery_candidate[0] == aside
    assert json.loads(p.read_text("utf-8"))["schema_version"] == 2


def test_recovery_offered_when_the_older_version_saved_nothing(tmp_path):
    """The older EpiCycle set the file aside and never saved: no main file;
    the set-aside one is offered, nothing is put back silently."""
    aside = _v3_set_aside(tmp_path)
    assert not step4_state_path(str(tmp_path)).exists()
    sm = StackStateManager()
    sm.load(str(tmp_path))
    assert sm.recovery_candidate is not None
    assert sm.recovery_candidate[0] == aside
    assert not step4_state_path(str(tmp_path)).exists()
    assert sm.restore_recovery()
    again = StackStateManager()
    again.load(str(tmp_path))
    assert again.get_record("a.tif")["region"] == {"stack_id": "a",
                                                   "target": "cells"}


def test_no_recovery_offer_without_a_set_aside_file(tmp_path):
    (tmp_path / "regions").mkdir()
    _v2(tmp_path, {"a.tif": {"status": "predicted"}})
    sm = StackStateManager()
    sm.load(str(tmp_path))
    assert sm.recovery_candidate is None
    other = tmp_path / "other"
    (other / "regions").mkdir(parents=True)
    sm2 = StackStateManager()
    sm2.load(str(other))
    assert sm2.recovery_candidate is None
