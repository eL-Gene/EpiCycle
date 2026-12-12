"""Step 2's launched windows keep every word and badge in view at their minimum.

Import Pairs: a pair card's status badge stays inside the list, however long
the pair's name.  Import External: the "Source channel axis:" label keeps its
width.  Training History: Refresh and Close wear the dialog's secondary button
style and show their whole word.  Qt-backed (offscreen).
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qtpy.QtCore import QPoint  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QApplication, QLabel, QStyle, QStyleOptionButton, QWidget,
)

from napari_epicycle.hitl_training_annotation._import_external_pairs_dialog import (  # noqa: E402
    ImportExternalPairsDialog,
)
from napari_epicycle.hitl_training_annotation._import_pairs_dialog import (  # noqa: E402
    ImportPairsDialog,
)
from napari_epicycle.hitl_training_annotation._training_history_dialog import (  # noqa: E402
    TrainingHistoryDialog,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def parent(qapp):
    w = QWidget()
    yield w
    w.deleteLater()


def _at_minimum(dlg, qapp):
    dlg.show()
    qapp.processEvents()
    assert dlg.width() >= dlg.minimumWidth()
    dlg.resize(dlg.minimumWidth(), dlg.minimumHeight())
    qapp.processEvents()


class _Geometry:
    """A screen's free area, read like a ``QRect`` (its top-left at 0, 0)."""

    def __init__(self, h):
        self._h = h

    def height(self):
        return self._h

    def width(self):
        return 1280

    def x(self):
        return 0

    def y(self):
        return 0


class _Screen:
    def __init__(self, h):
        self._h = h

    def availableGeometry(self):
        return _Geometry(self._h)


def _host_on_screen(available_height):
    """A parent window that reports a screen with ``available_height`` px
    of room (the dialog sizes itself for its parent's screen)."""
    class _Host(QWidget):
        def screen(self):
            return _Screen(available_height)
    return _Host()


_RUNS = [
    {"run_id": "cell", "display_name": "Cell", "lateral_round_count": 1,
     "axial_round_count": 0, "archived": False, "is_active": False},
    {"run_id": "nuclei", "display_name": "Nuclei", "lateral_round_count": 0,
     "axial_round_count": 0, "archived": False, "is_active": True},
]


def _rounds(_run_id):
    return [{"round_id": "round_00", "bucket": "lateral", "round_idx": 0,
             "pair_count": 2}]


def _pairs(_run_id, _bucket, _round_idx):
    return [{"label": f"WholeScale_patch_10_XY_z00{i}_with_a_long_tail",
             "img_path": "missing.tif", "mask_path": "missing_mask.tif",
             "status": "committed", "size_bytes": 675_000} for i in (1, 2)]


def test_import_pairs_badges_stay_inside_the_list(qapp, parent):
    dlg = ImportPairsDialog(
        active_run_id="nuclei", run_summaries=_RUNS,
        list_run_rounds_callback=_rounds, list_source_pairs_callback=_pairs,
        parent=parent,
    )
    _at_minimum(dlg, qapp)
    lst = dlg._pair_list
    viewport = lst.viewport()
    assert lst.count() == 2
    for row in range(lst.count()):
        card = lst.itemWidget(lst.item(row))
        badges = [lab for lab in card.findChildren(QLabel)
                  if lab.text() == "Finalized (trained)"
                  and lab is not card._meta_label]
        assert badges, "the status badge is missing"
        badge = badges[0]
        right = badge.mapTo(viewport, QPoint(badge.width(), 0)).x()
        assert right <= viewport.width(), (
            f"badge ends at {right}, the list shows {viewport.width()}")
    dlg.close()


def test_import_external_keeps_the_channel_axis_label(qapp, parent):
    dlg = ImportExternalPairsDialog(active_run_id="nuclei", parent=parent)
    _at_minimum(dlg, qapp)
    labels = [lab for lab in dlg.findChildren(QLabel)
              if lab.text().startswith("Source channel axis")]
    assert labels
    lab = labels[0]
    assert lab.isVisible()
    assert lab.width() >= lab.minimumSizeHint().width(), (
        f"label is {lab.width()} px, needs {lab.minimumSizeHint().width()}")
    dlg.close()


def test_history_buttons_are_styled_and_whole(qapp, parent, tmp_path):
    from napari_epicycle.ui_shell.theme import (
        _DIALOG_BTN_CANCEL, SECONDARY_BTN_STYLE,
    )
    dlg = TrainingHistoryDialog(workspace=str(tmp_path), run_id="cell",
                                parent=parent)
    _at_minimum(dlg, qapp)
    # Refresh is a body action (the small secondary button), Close the foot's
    assert dlg._refresh_btn.styleSheet() == SECONDARY_BTN_STYLE
    assert dlg._close_btn.styleSheet() == _DIALOG_BTN_CANCEL
    for btn in (dlg._refresh_btn, dlg._close_btn):
        opt = QStyleOptionButton()
        btn.initStyleOption(opt)
        rect = btn.style().subElementRect(QStyle.SE_PushButtonContents, opt, btn)
        assert btn.fontMetrics().horizontalAdvance(btn.text()) <= rect.width()
    dlg.close()



def test_import_external_fits_a_short_screen_and_scrolls(qapp):
    """On a screen with 900 px of room the window is no taller than that,
    Import and Cancel stay inside it, and the form scrolls instead."""
    host = _host_on_screen(900)
    dlg = ImportExternalPairsDialog(active_run_id="nuclei", parent=host)
    dlg.show()
    qapp.processEvents()
    assert dlg.height() <= 900
    for btn in (dlg._import_btn, dlg._cancel_btn):
        bottom = btn.mapTo(dlg, QPoint(0, btn.height())).y()
        assert 0 < bottom <= dlg.height(), (btn.text(), bottom, dlg.height())
    bar = dlg._body_scroll.verticalScrollBar()
    assert bar.maximum() > 0, "the form does not scroll"
    dlg.close()


def test_import_external_on_a_tall_screen_needs_no_scrolling(qapp):
    host = _host_on_screen(5000)
    dlg = ImportExternalPairsDialog(active_run_id="nuclei", parent=host)
    dlg.show()
    qapp.processEvents()
    assert dlg._body_scroll.verticalScrollBar().maximum() == 0
    dlg.close()



def test_import_external_sizes_for_the_screen_its_parent_is_on(qapp):
    """The window opens on its parent's screen, so it is sized for THAT
    screen's room (a short second monitor), not the primary screen's."""
    host = _host_on_screen(700)
    dlg = ImportExternalPairsDialog(active_run_id="nuclei", parent=host)
    dlg.show()
    qapp.processEvents()
    assert dlg.height() <= 700
    bottom = dlg._import_btn.mapTo(dlg, QPoint(0, dlg._import_btn.height())).y()
    assert bottom <= dlg.height()
    dlg.close()
    host.deleteLater()


def test_import_external_form_fits_the_viewport_width(qapp):
    """At the window's minimum width the form is not wider than the scroll
    area's viewport (it never scrolls sideways, so nothing may be cut)."""
    host = _host_on_screen(900)
    dlg = ImportExternalPairsDialog(active_run_id="nuclei", parent=host)
    dlg.show()
    qapp.processEvents()
    dlg.resize(dlg.minimumWidth(), dlg.height())
    qapp.processEvents()
    body = dlg._body
    viewport = dlg._body_scroll.viewport()
    assert body.minimumSizeHint().width() <= viewport.width(), (
        body.minimumSizeHint().width(), viewport.width())
    assert body.width() <= viewport.width()
    dlg.close()
