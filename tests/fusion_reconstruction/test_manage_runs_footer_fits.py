"""Both Manage Runs windows keep every footer button whole at their minimum width.

Step 3's footer has up to seven buttons; a fixed minimum width below what
they need let the window narrow until the buttons overlapped and Close sat
past the right edge.  At the window's minimum size every visible footer
button must be at least as wide as its own minimum, inside the window, and
clear of its neighbours.  Qt-backed (offscreen).
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QPoint, QRect  # noqa: E402
from qtpy.QtWidgets import QApplication, QWidget  # noqa: E402

from napari_epicycle.fusion_reconstruction._manage_runs_panel import (  # noqa: E402
    ManageRunsPanel as Step3Panel,
)
from napari_epicycle.hitl_training_annotation._manage_runs_panel import (  # noqa: E402
    ManageRunsPanel as Step2Panel,
)

_SUMMARIES = [
    {"run_id": "default", "display_name": "Default", "target": "cells",
     "archived": False, "patch_counts": {}},
    {"run_id": "old_cells", "display_name": "Old cells", "target": "cells",
     "archived": True, "patch_counts": {}},
]

_FOOTER = ("_switch_btn", "_edit_btn", "_archive_btn", "_unarchive_btn",
           "_delete_btn", "_clean_btn", "_convert_btn", "_close_btn")


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def parent(qapp):
    w = QWidget()
    yield w
    w.deleteLater()


def _ok(*_a, **_k):
    return True


def _step3(parent):
    return Step3Panel(
        _SUMMARIES, "default", on_switch=_ok, on_edit=_ok, on_archive=_ok,
        on_unarchive=_ok, on_delete=_ok, on_clean_intermediates=_ok,
        find_dependents_callback=lambda s: [], on_convert_layout=_ok,
        is_unified=False, parent=parent,
    )


def _step2(parent):
    return Step2Panel(
        run_summaries=_SUMMARIES, active_run_id="default", on_switch=_ok, on_edit=_ok, on_archive=_ok,
        on_unarchive=_ok, on_delete=_ok,
        find_dependents_callback=lambda s: [], parent=parent,
    )


def _check_footer_at_minimum(panel, qapp):
    panel.show()
    qapp.processEvents()
    panel.resize(panel.minimumWidth(), panel.minimumHeight())
    qapp.processEvents()
    width = panel.width()
    buttons = [getattr(panel, n) for n in _FOOTER
               if hasattr(panel, n) and not getattr(panel, n).isHidden()]
    assert len(buttons) >= 5
    def in_panel(b):
        # a button may sit in a group box: compare in the window's frame
        return QRect(b.mapTo(panel, QPoint(0, 0)), b.size())

    for b in buttons:
        g = in_panel(b)
        assert g.width() >= b.minimumSizeHint().width(), f"{b.text()!r} is cut"
        assert g.left() >= 0 and g.right() < width, f"{b.text()!r} is outside"
    for i, a in enumerate(buttons):
        for b in buttons[i + 1:]:
            assert not in_panel(a).intersects(in_panel(b)), (
                f"{a.text()!r} overlaps {b.text()!r}"
            )
    panel.close()


@pytest.mark.parametrize("factory", [_step3, _step2], ids=["step3", "step2"])
def test_the_footer_fits_at_the_minimum_width(qapp, parent, factory):
    panel = factory(parent)
    _check_footer_at_minimum(panel, qapp)


@pytest.mark.parametrize("factory", [_step3, _step2], ids=["step3", "step2"])
def test_the_footer_fits_with_an_archived_run_selected(qapp, parent, factory):
    panel = factory(parent)
    # an archived run selected: "Unarchive" stands where "Archive" was
    panel._archive_btn.setVisible(False)
    panel._unarchive_btn.setVisible(True)
    _check_footer_at_minimum(panel, qapp)
