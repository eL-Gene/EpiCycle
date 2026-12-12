"""The built navigator's Volume header carries its units tooltip (a real
CurationLabelNavigator, offscreen, the pattern of
test_navigator_select_survives_rebuild.py)."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")


@pytest.fixture(scope="module")
def qapp():
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_the_built_header_carries_the_tooltip(qapp):
    from napari_epicycle.annotator import curation_label_navigator as N

    nav = N.CurationLabelNavigator()
    item = nav._table.horizontalHeaderItem(N._COL_AREA)
    assert item.text() == "Volume"
    assert item.toolTip() == N.VOLUME_HEADER_TIP
    nav.close()
    nav.deleteLater()
    qapp.processEvents()
