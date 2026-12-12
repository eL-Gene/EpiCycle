"""The New Run dialogs' dropdown lists are painted, not see-through.

A row container inside each dialog used to carry a selector-less
``background: transparent`` rule.  Such a rule reaches every descendant,
including a combo box's popup list, so the open list showed the dialog
underneath through its items.  The rule is now scoped to the container
by object name; the popup keeps the dialog's opaque list background.
Qt-backed (offscreen); the dialogs are built, never shown or run.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtGui import QPalette  # noqa: E402
from qtpy.QtWidgets import QApplication, QWidget  # noqa: E402

from napari_epicycle.fusion_reconstruction._new_run_dialog import (  # noqa: E402
    NewRunDialog as Step3NewRunDialog,
)
from napari_epicycle.hitl_training_annotation._new_run_dialog import (  # noqa: E402
    NewRunDialog as Step2NewRunDialog,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def parent(qapp):
    w = QWidget()
    yield w
    w.deleteLater()


def _popup_background(combo):
    view = combo.view()
    view.ensurePolished()
    view.viewport().ensurePolished()
    return view.viewport().palette().color(QPalette.Window)


def _no_transparent_rule_reaches(widget, dialog):
    """No ancestor below the dialog carries a selector-less transparent rule."""
    w = widget.parentWidget()
    while w is not None and w is not dialog:
        sheet = w.styleSheet().strip()
        assert not sheet.startswith("background"), (
            f"{w.objectName() or type(w).__name__} has an unscoped rule: {sheet!r}"
        )
        w = w.parentWidget()


@pytest.mark.parametrize(
    "factory, combos",
    [
        (Step2NewRunDialog, ["_target_combo", "_pretrained_combo"]),
        (Step3NewRunDialog, ["_target_combo", "_pretrained_combo"]),
    ],
    ids=["step2", "step3"],
)
def test_the_dropdown_lists_are_opaque(parent, factory, combos):
    dlg = factory(parent=parent)
    for name in combos:
        combo = getattr(dlg, name)
        colour = _popup_background(combo)
        assert colour.alpha() == 255, f"{name}: popup background is see-through"
        _no_transparent_rule_reaches(combo, dlg)
