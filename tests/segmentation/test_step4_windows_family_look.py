"""Step 4's launched windows wear the settings-dialog family in Step 4's green.

Extract Features (opened by Measure cells...) has a fixed title row and a
fixed button row with the whole form scrolling between them, so on a screen
643 px tall several feature groups show and the buttons stay in view; the
question asked when the stacks' columns differ is a family window with the
same answers; the closing question is the family Yes / No, No the default;
What is measured? opens the Workbench guide in the help window; the model
picker is asked for Step 4's green.  Qt-backed (offscreen).
"""
from __future__ import annotations

import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")


class _Screen:
    def __init__(self, height, width=1280):
        self._h, self._w = height, width

    def availableGeometry(self):
        from qtpy.QtCore import QRect
        return QRect(0, 0, self._w, self._h)

    def geometry(self):
        return self.availableGeometry()


def _pump(app, n=6):
    for _ in range(n):
        app.processEvents()


def _is_glyph(ch: str) -> bool:
    """An arrow, a geometric shape, a symbol, a dingbat or an emoji."""
    cp = ord(ch)
    return (0x2190 <= cp <= 0x23FF or 0x25A0 <= cp <= 0x27BF
            or 0x2B00 <= cp <= 0x2BFF or cp == 0xFE0F
            or 0x1F000 <= cp <= 0x1FAFF)


def _extract(qapp, monkeypatch, screen_h, **kw):
    from napari_epicycle.fusion_reconstruction.qc_features import PCA_PRESETS
    from napari_epicycle.segmentation import extract_dialog as E
    from napari_epicycle.segmentation.feature_registry import (
        get_feature_manifest,
    )
    monkeypatch.setattr(E.ExtractFeaturesDialog, "screen",
                        lambda self: _Screen(screen_h))
    args = dict(was_smoothed=True, has_saved_border_cells=True)
    args.update(kw)
    d = E.ExtractFeaturesDialog(
        None, feature_manifest=get_feature_manifest(
            checked_channels=[{"index": 0, "prefix": "membrane"}]),
        n_labels=12, pca_presets=PCA_PRESETS, **args)
    d.show()
    _pump(qapp)
    return d


def _close(qapp, d):
    from qtpy.QtCore import QCoreApplication, QEvent
    d.close()
    d.deleteLater()
    # processEvents() never runs a deleteLater: flush it
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    _pump(qapp, 2)


def _address(w) -> int:
    """The C++ object's address (a Python wrapper's id can change)."""
    from qtpy import sip
    return sip.unwrapinstance(w)


# --------------------------------------------------------------- Extract

def test_extract_wears_the_green_family_sheet(qapp, monkeypatch):
    from napari_epicycle.segmentation import extract_dialog as E
    from napari_epicycle.ui_shell import theme

    d = _extract(qapp, monkeypatch, 1032)
    try:
        sheet = d.styleSheet()
        assert theme.settings_dialog_style(theme.STEP4_ACCENT) in sheet
        assert theme.dialog_popup_style(theme.STEP4_ACCENT) in sheet
        assert (f"QScrollArea#{E._SCROLL_OBJECT} {{ background: "
                "transparent; }") in sheet
        assert d._extract_btn.styleSheet() == \
            theme.dialog_confirm_btn_style(theme.STEP4_ACCENT)
        assert d._cancel_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
        assert d._extract_btn.isDefault()
        assert [d._cancel_btn.text(), d._extract_btn.text()] == [
            "Cancel", "Extract Features"]
        assert d._title_label.styleSheet() == theme.DIALOG_TITLE_STYLE
        assert d._smooth_note.styleSheet() == theme.PANEL_WARN_STYLE
        assert d._border_note.styleSheet() == theme.PANEL_HELP_STYLE
        assert d._options_group.objectName() == theme.DIALOG_GROUP_OBJECT
    finally:
        _close(qapp, d)


def test_extract_buttons_answer_as_before(qapp, monkeypatch):
    from qtpy.QtWidgets import QDialog

    for btn_name, result in (("_extract_btn", QDialog.Accepted),
                             ("_cancel_btn", QDialog.Rejected)):
        d = _extract(qapp, monkeypatch, 1032)
        try:
            getattr(d, btn_name).click()
            assert d.result() == result, btn_name
        finally:
            _close(qapp, d)


def test_extract_title_and_buttons_stay_out_of_the_scrolling_form(
        qapp, monkeypatch):
    d = _extract(qapp, monkeypatch, 643)
    try:
        body = d._scroll.widget()
        for w in (d._title_label, d.catalogue_help_btn, d._cancel_btn,
                  d._extract_btn):
            assert not body.isAncestorOf(w), w
        # the feature groups and the options are in the form
        for gw in d._group_widgets.values():
            assert body.isAncestorOf(gw)
        assert body.isAncestorOf(d._skip_prob_cb)
    finally:
        _close(qapp, d)


def test_extract_fits_a_643_px_screen_with_several_groups_in_view(
        qapp, monkeypatch):
    from napari_epicycle.segmentation import extract_dialog as E

    d = _extract(qapp, monkeypatch, 643)
    try:
        assert d.height() + E._FRAME_ROOM <= 643, d.height()
        for btn in (d._cancel_btn, d._extract_btn):
            assert btn.isVisible()
            tl = btn.mapTo(d, btn.rect().topLeft())
            br = btn.mapTo(d, btn.rect().bottomRight())
            assert d.rect().contains(tl) and d.rect().contains(br)
        vp = d._scroll.viewport()
        in_view = [gw for gw in d._group_widgets.values()
                   if 0 <= gw.mapTo(vp, gw.rect().topLeft()).y()
                   and gw.mapTo(vp, gw.rect().bottomLeft()).y() < vp.height()]
        assert len(in_view) > 1, len(in_view)
    finally:
        _close(qapp, d)


def test_extract_shows_the_whole_form_on_a_tall_screen(qapp, monkeypatch):
    d = _extract(qapp, monkeypatch, 1032)
    try:
        assert d._scroll.verticalScrollBar().maximum() == 0
    finally:
        _close(qapp, d)


def test_extract_foot_buttons_are_wider_than_their_words(qapp, monkeypatch):
    d = _extract(qapp, monkeypatch, 643)
    try:
        for btn in (d._cancel_btn, d._extract_btn):
            words = btn.fontMetrics().horizontalAdvance(btn.text())
            assert btn.minimumWidth() > words, btn.text()
            assert btn.width() > words, btn.text()
    finally:
        _close(qapp, d)


def test_extract_draws_no_glyph_and_its_chevrons_are_icons(qapp, monkeypatch):
    from qtpy.QtWidgets import QAbstractButton, QComboBox, QLabel, QWidget

    d = _extract(qapp, monkeypatch, 1032)
    try:
        strings = [d.windowTitle()]
        for w in d.findChildren(QWidget):
            if isinstance(w, (QLabel, QAbstractButton)):
                strings.append(w.text())
            if isinstance(w, QComboBox):
                strings.extend(w.itemText(i) for i in range(w.count()))
        bad = sorted({s for s in strings if any(_is_glyph(c) for c in s)})
        assert not bad, bad
        gw = next(iter(d._group_widgets.values()))
        assert gw._arrow.pixmap() is not None
        assert not gw._arrow.pixmap().isNull()
        closed = gw._arrow.pixmap().toImage()
        gw._toggle_expand()
        _pump(qapp, 2)
        assert gw._feature_container.isVisible()
        assert gw._arrow.pixmap().toImage() != closed
    finally:
        _close(qapp, d)


def test_extract_leaves_no_parentless_window_and_no_unscoped_rule(
        qapp, monkeypatch):
    from qtpy.QtWidgets import QApplication, QWidget

    before = {_address(w) for w in QApplication.topLevelWidgets()}
    d = _extract(qapp, monkeypatch, 1032)
    try:
        new = [w for w in QApplication.topLevelWidgets()
               if _address(w) not in before and w is not d
               and w.parent() is None]
        assert not new, [type(w).__name__ for w in new]
        # a selector-less rule on a widget with children reaches them all,
        # a dropdown's list included
        for w in d.findChildren(QWidget):
            sheet = w.styleSheet().strip()
            if sheet and w.findChildren(QWidget):
                assert "{" in sheet, (type(w).__name__, w.objectName())
    finally:
        _close(qapp, d)


def test_extract_skip_probability_still_greys_the_probability_group(
        qapp, monkeypatch):
    d = _extract(qapp, monkeypatch, 1032)
    try:
        prob = d._group_widgets["Probability"]
        assert d._skip_prob_cb.isChecked()          # after a smoothing
        assert not prob.isEnabled()
        d._skip_prob_cb.setChecked(False)
        assert prob.isEnabled()
        assert d.skip_probability() is False
        # ticked again by hand: greyed again (the signal's bare int under
        # PyQt6 must not decide it)
        d._skip_prob_cb.setChecked(True)
        assert not prob.isEnabled()
        assert d.skip_probability() is True
    finally:
        _close(qapp, d)


# --------------------------------------------------- columns differ

_PER_STACK = {"a.tif": {"area", "x", "ch2"}, "b.tif": {"area", "x"}}


def _columns_dialog(qapp):
    from napari_epicycle.segmentation import _export_columns_dialog as X
    from qtpy.QtWidgets import QWidget
    parent = QWidget()
    dlg, cb = X.build_export_columns_dialog(
        parent, {"area", "x"}, {"ch2"}, _PER_STACK)
    return parent, dlg, cb


def test_columns_words_are_the_agreed_sentences():
    from napari_epicycle.segmentation import _export_columns_dialog as X
    from napari_epicycle.segmentation import _step4_text as S4T
    text = X.export_columns_message({"area", "x"}, {"ch2"}, _PER_STACK)
    assert text == "\n".join([
        S4T.EXPORT_COLS_SHARED.format(n=2),
        S4T.EXPORT_COLS_NOT_SHARED.format(n=1),
        S4T.EXPORT_COLS_MISSING_FROM.format(col="ch2", stacks="b.tif"),
        S4T.EXPORT_COLS_RULE])


def test_columns_window_is_green_parented_and_family_shaped(qapp):
    from napari_epicycle.segmentation import _step4_text as S4T
    from napari_epicycle.ui_shell import theme

    parent, dlg, cb = _columns_dialog(qapp)
    try:
        assert dlg.parent() is parent
        assert theme.settings_dialog_style(theme.STEP4_ACCENT) in \
            dlg.styleSheet()
        assert dlg._export_btn.styleSheet() == \
            theme.dialog_confirm_btn_style(theme.STEP4_ACCENT)
        assert dlg._cancel_btn.styleSheet() == theme._DIALOG_BTN_CANCEL
        assert dlg._export_btn.isDefault()
        assert dlg._export_btn.text() == S4T.EXPORT_COLS_EXPORT_BTN
        assert cb.text() == S4T.EXPORT_COLS_SHARED_ONLY and cb.isChecked()
        dlg.show()
        _pump(qapp)
        assert dlg._cancel_btn.x() < dlg._export_btn.x()   # Cancel left
        assert dlg.height() + 40 <= 643
        for btn in (dlg._cancel_btn, dlg._export_btn):
            words = btn.fontMetrics().horizontalAdvance(btn.text())
            assert btn.minimumWidth() > words, btn.text()
    finally:
        dlg.close()
        parent.deleteLater()
        _pump(qapp, 2)


@pytest.mark.parametrize("press, tick, expected", [
    ("export", True, True),
    ("export", False, False),
    ("cancel", True, None),
    ("cancel", False, None),
])
def test_columns_answers_are_the_old_decisions(qapp, monkeypatch, press,
                                               tick, expected):
    from qtpy.QtWidgets import QDialog, QWidget
    from napari_epicycle.segmentation import _export_columns_dialog as X

    def _exec(self):
        self.findChildren(X.QCheckBox)[0].setChecked(tick)
        btn = self._export_btn if press == "export" else self._cancel_btn
        btn.click()
        return self.result()

    monkeypatch.setattr(QDialog, "exec_", _exec)
    parent = QWidget()
    try:
        assert X.ask_export_columns_differ(
            parent, {"area", "x"}, {"ch2"}, _PER_STACK) is expected
    finally:
        parent.deleteLater()
        _pump(qapp, 2)


def test_the_export_method_asks_through_the_lifted_function():
    import inspect
    from napari_epicycle.segmentation import controller as ctl
    src = inspect.getsource(ctl)
    assert "ask_export_columns_differ(" in src
    assert "QDialogButtonBox" not in src


# --------------------------------------------------------------- closing

def test_the_closing_question_is_the_green_family_yes_no(monkeypatch):
    from napari_epicycle.segmentation.controller import (
        SegmentStackController as C,
    )
    from napari_epicycle.ui_shell import theme

    asked = []
    monkeypatch.setattr(
        theme, "themed_question",
        lambda parent, title, message, **kw: asked.append(
            (parent, title, kw)) or False)
    fake = MagicMock()
    fake._settle_unsaved = MagicMock(side_effect=RuntimeError("boom"))
    assert C.on_app_close(fake) is False
    assert asked == [(fake.ui, "Closing EpiCycle",
                      {"accent": "green", "default": "no"})]


# ------------------------------------------------------ What is measured?

def test_what_is_measured_opens_the_workbench_guide(monkeypatch):
    import inspect
    from napari_epicycle.segmentation import _step4_text as S4T
    from napari_epicycle.segmentation import controller as ctl
    from napari_epicycle.segmentation.controller import (
        SegmentStackController as C,
    )
    from napari_epicycle.ui_shell import theme

    calls = []
    monkeypatch.setattr(
        theme, "themed_help_dialog",
        lambda parent, title, path, accent=None, **kw: calls.append(
            (parent, title, str(path), accent, kw)))
    fake = MagicMock()
    C._show_feature_reference(fake)
    # no window of its own is built any more
    assert "QDialog" not in inspect.getsource(C._show_feature_reference)
    assert len(calls) == 1
    parent, title, path, accent, kw = calls[0]
    assert parent is fake.ui
    assert title == S4T.FEATURE_REFERENCE_TITLE
    assert path.replace("\\", "/").endswith("docs/guides/step4_workbench.md")
    assert accent == theme.STEP4_ACCENT
    assert kw.get("section") == ctl.FEATURE_REFERENCE_SECTION
    assert not hasattr(ctl, "_FEATURE_REFERENCE_HTML")


def test_the_workbench_guide_has_the_section_it_is_opened_at():
    from napari_epicycle.segmentation import controller as ctl
    from napari_epicycle.ui_shell._guides import guide_path
    text = guide_path("step4_workbench.md").read_text(encoding="utf-8")
    assert "\n## The Features tab" in text
    assert ctl.FEATURE_REFERENCE_SECTION == "the-features-tab"
