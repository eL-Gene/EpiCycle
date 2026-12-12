"""The session history dock starts hidden, opens from napari's Window menu,
wears the panel family's look and logs one line per press.

Qt-backed (offscreen), on a real ``QMainWindow`` standing in for napari's
window: the shell's dock methods run unchanged against it.
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtCore import QCoreApplication, QEvent, Qt  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QApplication, QDockWidget, QLabel, QMainWindow, QMenu, QPushButton,
    QWidget,
)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class _Window:
    """napari's ``viewer.window``: its Qt window, ``add_dock_widget`` and
    the Window menu."""

    def __init__(self):
        self._qt_window = QMainWindow()
        self._qt_window.setCentralWidget(QLabel("canvas"))
        self.window_menu = QMenu("&Window", self._qt_window)
        self.added = []

    def add_dock_widget(self, widget, *, name="", area="right"):
        dock = QDockWidget(name, self._qt_window)
        dock.setWidget(widget)
        self._qt_window.addDockWidget(Qt.RightDockWidgetArea, dock)
        self.added.append(dock)
        return dock


class _Viewer:
    def __init__(self):
        self.window = _Window()


def _dock_methods_class():
    """The shell's own dock methods, unchanged, on a plain object: a
    shell made with ``__new__`` is no QObject, and Qt refuses to connect a
    signal to it."""
    from napari_epicycle.ui_shell.workflow_shell import EpiCycleWorkflowShell
    names = ("_ensure_aux_docks_attached", "_cleanup_duplicate_docks",
             "_find_docks_by_title", "_resolve_sidebar_dock",
             "_resolve_history_dock", "_attach_sidebar_dock",
             "_attach_history_dock", "_place_history_dock",
             "_place_history_below_host", "_set_default_history_split",
             "_history_window_menu", "_hook_history_window_menu",
             "_ensure_history_menu_entry", "_position_sidebar_top_left")
    return type("_DockMethods", (),
                {n: EpiCycleWorkflowShell.__dict__[n] for n in names})


def _shell(app):
    from napari_epicycle.ui_shell.workflow_shell import (
        HISTORY_DOCK_TITLE, _HistoryDrawer,
    )
    _DockMethods = _dock_methods_class()
    viewer = _Viewer()
    qt_main = viewer.window._qt_window
    host = QDockWidget("EpiCycle Plugin", qt_main)
    host.setWidget(QLabel("the step panel"))
    qt_main.addDockWidget(Qt.RightDockWidgetArea, host)
    qt_main.resize(1200, 800)
    qt_main.show()
    app.processEvents()

    shell = _DockMethods()
    shell.viewer = viewer
    shell._aux_docks_ready = False
    shell._closing = False
    shell._sidebar_dock_name = "EpiCycle Workflow Sidebar"
    shell._history_dock_name = HISTORY_DOCK_TITLE
    shell._sidebar_container = None
    shell._sidebar_dock = None
    shell._history_dock = None
    shell.history_drawer = _HistoryDrawer()
    # the shell is built with __new__ (no QWidget): its host dock is given
    shell._find_host_dock = lambda: host
    return shell, viewer, host


def _flush_deletes(app):
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def _done(app, viewer):
    """Close the stand-in window and delete it (its docks and the drawer
    with it), so no test leaves a window behind."""
    qt_main = viewer.window._qt_window
    qt_main.close()
    qt_main.deleteLater()
    _flush_deletes(app)


def test_the_dock_is_hidden_on_start_up_and_listed_in_the_window_menu(app):
    from napari_epicycle.ui_shell.workflow_shell import HISTORY_DOCK_TITLE

    shell, viewer, host = _shell(app)
    shell._ensure_aux_docks_attached()
    app.processEvents()

    dock = shell._resolve_history_dock()
    assert dock is not None
    assert dock.widget() is shell.history_drawer
    assert dock.isHidden(), "a fresh start-up shows no history dock"

    menu = viewer.window.window_menu
    action = dock.toggleViewAction()
    assert action in menu.actions()
    assert action.text() == HISTORY_DOCK_TITLE
    assert not action.isChecked()

    # the Window menu entry opens it, below the step panel ...
    action.trigger()
    app.processEvents()
    assert dock.isVisible()
    qt_main = viewer.window._qt_window
    assert qt_main.dockWidgetArea(dock) == qt_main.dockWidgetArea(host)
    assert dock.geometry().top() >= host.geometry().bottom()
    # ... and hides it again
    action.trigger()
    app.processEvents()
    assert dock.isHidden()
    _done(app, viewer)


def test_the_entry_is_listed_once_however_often_the_menu_opens(app):
    shell, viewer, _host = _shell(app)
    shell._ensure_aux_docks_attached()
    menu = viewer.window.window_menu
    for _ in range(3):
        menu.aboutToShow.emit()
    action = shell._resolve_history_dock().toggleViewAction()
    assert menu.actions().count(action) == 1
    _done(app, viewer)


def test_after_its_x_the_window_menu_still_opens_it(app):
    """napari's X removes the dock (and its menu entry with it): the next
    opening of the Window menu docks the list again, hidden, with its
    entry, and the history kept so far is still in it."""
    shell, viewer, _host = _shell(app)
    shell._ensure_aux_docks_attached()
    shell.history_drawer.add_event("Pressed Predict Selected")
    dock = shell._resolve_history_dock()
    qt_main = viewer.window._qt_window
    # what napari's X does (``remove_dock_widget``)
    dock.widget().setParent(None)
    qt_main.removeDockWidget(dock)
    dock.deleteLater()
    _flush_deletes(app)
    assert shell._resolve_history_dock() is None

    menu = viewer.window.window_menu
    menu.aboutToShow.emit()
    app.processEvents()
    again = shell._resolve_history_dock()
    assert again is not None
    assert again.widget() is shell.history_drawer
    assert again.isHidden()
    assert again.toggleViewAction() in menu.actions()
    assert shell.history_drawer.history_list.count() == 1
    _done(app, viewer)


def test_a_dock_already_there_keeps_what_the_user_left(app):
    """A second shell in the same window finds the dock already docked:
    it neither shows nor hides it."""
    shell, viewer, _host = _shell(app)
    shell._ensure_aux_docks_attached()
    dock = shell._resolve_history_dock()
    dock.show()
    app.processEvents()
    shell._aux_docks_ready = False
    shell._ensure_aux_docks_attached()
    app.processEvents()
    assert shell._resolve_history_dock() is dock
    assert dock.isVisible()
    assert len(viewer.window.added) == 1
    _done(app, viewer)


def test_a_window_without_a_window_menu_is_left_alone(app):
    shell, viewer, _host = _shell(app)
    del viewer.window.window_menu
    shell._ensure_aux_docks_attached()       # no error
    assert shell._resolve_history_dock().isHidden()
    _done(app, viewer)


def test_the_drawer_wears_the_panel_family_look(app):
    from napari_epicycle.ui_shell import theme
    from napari_epicycle.ui_shell.workflow_shell import (
        HISTORY_CAPTION, HISTORY_CLEAR_TIP, _HistoryDrawer,
    )

    d = _HistoryDrawer()
    assert d.caption_label.text() == HISTORY_CAPTION.upper()
    assert d.caption_label.styleSheet() == theme.PANEL_CARD_HEADER_STYLE
    assert d.clear_button.styleSheet() == theme.SECONDARY_BTN_STYLE
    assert d.clear_button.toolTip() == HISTORY_CLEAR_TIP
    assert d.history_list.styleSheet() == theme.list_style(theme.AMBER)
    # the selection follows the step's accent
    d.set_accent("#5ba4cf")
    assert d.history_list.styleSheet() == theme.list_style("#5ba4cf")
    d.set_accent("not a colour")
    assert d.history_list.styleSheet() == theme.list_style("#5ba4cf")
    # the list is not capped below the dock's own room
    assert d.history_list.maximumHeight() > 1000
    d.add_event("Opened step: 3D Reconstruction & Curation")
    d.clear_button.click()
    assert d.history_list.count() == 0
    d.deleteLater()
    _flush_deletes(app)


def test_the_shared_cancel_button_logs_one_line_per_press(app):
    """Predict and Reconstruct share one Cancel button: one press is one
    line (it was two, a "pause" for each)."""
    from napari_epicycle.ui_shell.workflow_shell import (
        EpiCycleWorkflowShell, _HistoryDrawer,
    )

    step3 = QWidget()
    cancel = QPushButton("Cancel", step3)
    step3.prediction_pause_btn = cancel
    step3.reconstruction_pause_btn = cancel
    step3.segment_button = QPushButton("Predict Selected", step3)
    shell = EpiCycleWorkflowShell.__new__(EpiCycleWorkflowShell)
    shell._step_widgets = {"reconstruct_curate_3d": step3}
    shell.history_drawer = _HistoryDrawer()
    shell.refresh_global_state = lambda: None
    EpiCycleWorkflowShell._wire_button_history(shell)

    cancel.click()
    step3.segment_button.click()
    rows = [shell.history_drawer.history_list.item(i).text()
            for i in range(shell.history_drawer.history_list.count())]
    assert len(rows) == 2
    assert rows[0].endswith("Pressed Predict Selected")
    assert rows[1].endswith("Pressed Cancel (Predict / Reconstruct)")
    assert not any("triggered" in r for r in rows)
    step3.deleteLater()
    shell.history_drawer.deleteLater()
    _flush_deletes(app)
