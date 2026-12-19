"""The New segmentation / Rename window: the name follows what it finds
until the user types one; a name already in use greys Create and says why
under the form; Rename asks the name only; the answers are what was chosen.
"""
from __future__ import annotations

import pytest
from qtpy.QtWidgets import QWidget

from napari_epicycle.segmentation import _step4_text as T
from napari_epicycle.segmentation._new_target_dialog import NewTargetDialog


@pytest.fixture
def host(qapp):
    w = QWidget()
    yield w
    w.deleteLater()


def _taken(name):
    return T.NEW_TARGET_NAME_TAKEN.format(target="cells") \
        if name.strip().casefold() == "cells" else ""


def test_the_name_follows_the_kind_until_typed(qapp, host):
    d = NewTargetDialog(host, mode="new", kind="nuclei", check_name=_taken)
    assert d.name_edit.text() == "nuclei"
    assert d.ok_btn.isEnabled()
    d.kind_combo.setCurrentIndex(d.kind_combo.findData("cells"))
    assert d.name_edit.text() == "cells"
    assert not d.ok_btn.isEnabled()
    assert d.note.text() == T.NEW_TARGET_NAME_TAKEN.format(target="cells")
    d.name_edit.setText("cells_wound")             # typed: kept
    d.kind_combo.setCurrentIndex(d.kind_combo.findData("nuclei"))
    assert d.name_edit.text() == "cells_wound"
    assert d.ok_btn.isEnabled() and d.note.isHidden()
    d.deleteLater()


def test_the_answers(qapp, host):
    d = NewTargetDialog(host, mode="new", kind="nuclei",
                        start_choices=[("cells", "cells")], check_name=_taken)
    assert [d.how_combo.itemText(i) for i in range(d.how_combo.count())] == \
        list(T.NEW_TARGET_HOW_ITEMS)
    assert d.start_combo.itemText(1) == \
        T.NEW_TARGET_START_FROM.format(target="cells")
    d.start_combo.setCurrentIndex(1)
    d.activate_cb.setChecked(False)
    assert d.answers() == {"name": "nuclei", "kind": "nuclei",
                           "backend": "cellpose_useg3d",
                           "start_from": "cells", "activate": False}
    d.deleteLater()


def test_rename_asks_the_name_only(qapp, host):
    d = NewTargetDialog(host, mode="rename", name="nuclei",
                        check_name=_taken)
    assert d.windowTitle() == T.RENAME_TARGET_TITLE
    assert d.ok_btn.text() == T.RENAME_TARGET_OK
    for wdg in (d.kind_combo, d.how_combo, d.start_combo, d.activate_cb):
        assert wdg.isHidden()
    assert d.name_edit.text() == "nuclei" and d.ok_btn.isEnabled()
    d.deleteLater()


def test_it_opens_on_the_name_all_selected(qapp, host):
    d = NewTargetDialog(host, mode="rename", name="cells", check_name=_taken)
    d.show()
    for _ in range(5):
        qapp.processEvents()
    assert d.focusWidget() is d.name_edit
    assert d.name_edit.selectedText() == "cells"
    d.hide()
    d.deleteLater()


def test_an_emptied_name_says_why(qapp, host):
    def check(name):
        return T.NEW_TARGET_NAME_EMPTY if not name.strip() else ""
    d = NewTargetDialog(host, mode="new", kind="nuclei", check_name=check)
    assert d.note.isHidden()                       # opening: a name
    d.name_edit.setText("")
    assert not d.ok_btn.isEnabled()
    assert not d.note.isHidden()
    assert d.note.text() == T.NEW_TARGET_NAME_EMPTY
    d.deleteLater()


def test_every_kind_word_taken_starts_with_an_empty_name(qapp, host):
    def check(name):
        return T.NEW_TARGET_NAME_EMPTY if not name.strip() else _taken(name)

    d = NewTargetDialog(host, mode="new", kind="cells", check_name=check,
                        prefill=False)
    assert d.name_edit.text() == ""
    assert not d.ok_btn.isEnabled()
    assert d.note.isHidden()                      # nothing said before typing
    d.deleteLater()


def test_the_new_window_offers_a_free_kind_word_or_none(qapp, monkeypatch):
    """The controller prefills the first kind word no segmentation uses,
    and nothing when both are used (Create is never grey at first paint
    for a name it chose)."""
    import napari_epicycle.segmentation._new_target_dialog as ND
    from ._step4_fakes import controller
    seen = []

    class _Dlg:
        def __init__(self, parent, **kw):
            seen.append(kw)

        def exec_(self):
            return 0

        def deleteLater(self):
            pass

    monkeypatch.setattr(ND, "NewTargetDialog", _Dlg)
    c = controller(None)
    assert c._ask_new_target() is None
    assert seen[-1]["kind"] == "nuclei" and seen[-1]["prefill"]
    c.state_manager.add_target("nuclei", "nuclei")
    c._ask_new_target()
    assert not seen[-1]["prefill"]
