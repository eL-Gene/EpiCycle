"""Each segmentation's own Step 4 files, and the switch's loose ends.

On the fakes, with a workspace whose P1.tif has a cells result and a nuclei
result in ``regions/``.  Step 4 keeps three things per stack outside the
region store: the Workbench cache, the removed border cells and the exported
meshes.  One rule names them: the first segmentation (``cells``) keeps the
name a workspace written before segmentations existed already uses, every
other segmentation gets ``{name}__{target}`` beside it.  Deleting one
segmentation's files never reaches the other's, and a segmentation's first
result deletes nothing of the earlier version.  The switch reads the open
stack before the unsaved-edits question (a Discard opens it again too) and
checks the newly active segmentation against the disk.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from napari_epicycle.segmentation import _targets as TG

from .test_step4_target_deletes import _nuclei_result, two  # noqa: F401
from .test_step4_target_switch import (  # noqa: F401
    _load, _new, _settle_load, copied,
)


def test_the_one_naming_rule():
    assert TG.keyed_name("P1.tif", "cells") == "P1.tif"
    assert TG.keyed_name("P1.tif", None) == "P1.tif"
    assert TG.keyed_name("P1.tif", "nuclei") == "P1.tif__nuclei"
    assert TG.keyed_name("s0001", "cells-2") == "s0001__cells-2"


def test_the_three_places_follow_the_segmentation(qapp, two):
    ws, c, sid = two
    sm = c.state_manager
    rec = {"stack_id": sid}
    with sm.for_target("cells"):
        cells = (c._mesh_dir("P1.tif"), c._keyed("P1.tif"),
                 c._border_dir(rec))
    with sm.for_target("nuclei"):
        nuclei = (c._mesh_dir("P1.tif"), c._keyed("P1.tif"),
                  c._border_dir(rec))
    # cells: the names a workspace of the earlier version already uses
    assert cells[0] == Path(ws) / "artifacts" / "step4" / "meshes" / "P1.tif"
    assert cells[1] == "P1.tif"
    assert cells[2].name == sid
    # nuclei: siblings, never inside the cells folders
    assert nuclei[0] == cells[0].parent / "P1.tif__nuclei"
    assert nuclei[1] == "P1.tif__nuclei"
    assert nuclei[2] == cells[2].parent / f"{sid}__nuclei"
    # the Export window names the active segmentation's mesh folder
    assert c._mesh_folder_text("P1.tif") == "artifacts/step4/meshes/P1.tif/"
    sm.set_active_target("nuclei")
    assert c._mesh_folder_text("P1.tif") == \
        "artifacts/step4/meshes/P1.tif__nuclei/"


def _derived(ws, c):
    eda = c._eda_dir()
    eda.mkdir(parents=True, exist_ok=True)
    meshes = Path(ws) / "artifacts" / "step4" / "meshes"
    for name in ("P1.tif", "P1.tif__nuclei"):
        (eda / f"{name}_eda.json").write_text("{}")
        (meshes / name).mkdir(parents=True, exist_ok=True)
        (meshes / name / "1.obj").write_text("o")
    return eda, meshes


def test_deleting_one_segmentations_files_leaves_the_other(qapp, two):
    ws, c, sid = two
    sm = c.state_manager
    eda, meshes = _derived(ws, c)
    with sm.for_target("nuclei"):
        c._delete_derived_files("P1.tif", sm.get_record("P1.tif"))
    assert not (eda / "P1.tif__nuclei_eda.json").exists()
    assert not (meshes / "P1.tif__nuclei").exists()
    assert (eda / "P1.tif_eda.json").is_file()
    assert (meshes / "P1.tif" / "1.obj").is_file()
    _derived(ws, c)
    with sm.for_target("cells"):
        c._delete_derived_files("P1.tif", sm.get_record("P1.tif"))
    assert not (eda / "P1.tif_eda.json").exists()
    assert not (meshes / "P1.tif").exists()
    assert (eda / "P1.tif__nuclei_eda.json").is_file()
    assert (meshes / "P1.tif__nuclei" / "1.obj").is_file()


def test_a_first_result_deletes_nothing_of_the_earlier_version(qapp,
                                                              copied):
    """A new segmentation's first result has no old record: the earlier
    version's marks file (``qc/{stack}_features.csv``), which the empty
    record would name, and the cells meshes stay."""
    ws, c = copied
    _new(c)
    sm = c.state_manager
    qc = Path(ws) / "artifacts" / "step4" / "qc"
    qc.mkdir(parents=True, exist_ok=True)
    marks = qc / "P2.tif_features.csv"
    marks.write_text("label,tier\n1,good\n")
    mesh = Path(ws) / "artifacts" / "step4" / "meshes" / "P2.tif"
    mesh.mkdir(parents=True, exist_ok=True)
    (mesh / "1.obj").write_text("o")
    with sm.for_target("nuclei"):
        old = dict(sm.get_record("P2.tif"))
        assert not c._is_region(old) and not old.get("labels_path")
        c._on_region_stack_completed(
            "P2.tif", {"labels_path": "", "source_stack_path": "",
                       "region": {"stack_id": "s9", "target": "nuclei"}},
            old)
        assert sm.get_stack_status("P2.tif") == "reconstructed"
    assert marks.read_text() == "label,tier\n1,good\n"
    assert (mesh / "1.obj").is_file()


def test_the_switch_checks_the_new_segmentation_against_the_disk(qapp,
                                                                two):
    ws, c, sid = two
    sm = c.state_manager
    assert sm.result_status("P1.tif", "nuclei") == "reconstructed"
    shutil.rmtree(Path(ws) / "regions" / sid / "nuclei")    # by hand
    assert c._switch_target("nuclei")
    _settle_load(qapp, c)
    assert sm.result_status("P1.tif", "nuclei") != "reconstructed"
    assert sm.result_status("P1.tif", "cells") == "reconstructed"


def test_discard_opens_the_stack_again_like_save(qapp, two):
    ws, c, sid = two
    _load(qapp, c)
    c._has_unsaved_changes = True
    c._ask_unsaved = lambda stack: "discard"
    assert c._switch_target("nuclei")
    _settle_load(qapp, c)
    assert c._current_stack_name == "P1.tif"
    assert c._labels_volume is not None and c._labels_volume.max() == 1


def test_a_held_marks_write_is_matched_by_its_segmentation(qapp, two):
    """Reconstruct skips a stack whose marks write is held only when it is
    THIS segmentation's marks."""
    ws, c, sid = two
    sm = c.state_manager

    class Held:
        stack = "P1.tif"
        key = ""
    with sm.for_target("nuclei"):
        Held.key = c._result_folder_key(sm.get_record("P1.tif"))
    c._held_marks = lambda: [Held()]
    sm.set_active_target("cells")
    (cfg,) = c._skip_held_marks([{"stack_name": "P1.tif"}])
    assert cfg is not None                       # cells' marks are not held
    sm.set_active_target("nuclei")
    assert c._skip_held_marks([{"stack_name": "P1.tif"}]) == []


def test_the_export_file_carries_the_name_the_window_shows(qapp, copied):
    ws, c = copied
    _new(c)
    c.state_manager.rename_target("cells", "Cell walls")
    assert c._export_default_name("2026-12-15", 2) == \
        "features_Cell_walls_2026-12-15_2stacks.csv"
    assert TG.file_word("  ") == "cells"
    assert TG.file_word("a/b:c d") == "abc_d"
