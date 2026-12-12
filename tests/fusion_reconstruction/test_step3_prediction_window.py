"""The prediction window (``PredictionPreviewDialog``) on its own.

* Its words are constants (``PRED_TEXTS``); it does no file I/O, connects
  no lambda or partial, parents every widget and deletes itself on close.
* It opens on the XY tab and says it is loading; a tab change hands
  ``on_choice`` the tab ("xy" / "xz" / "yz" / "all") and says the maps are
  loading (the tabs stay live), unless the window still holds that tab's
  maps; each slider moves its own axis and keeps its place across tabs.
* Three equal cards: what the model saw (every channel it was given, one
  chip each), the object probability, the flows.  Each well is a square of
  the card's inner width, the same on every tab; the plane's long side
  fits it at its true aspect, centred on the dialog's ground (no frame),
  with a 1 px outline just outside the picture.  The colour bar spans the
  inner width on every tab and keeps its ends and its mark under 240 px.
  The sentences wrap, never cut short.
* All three: the orthogonal-views cross in each well, one scale, never
  drawing the median object under 10 px (it scrolls instead), three
  sliders.
* The size: 1180 wide and as tall as its content; never taller than its
  content at its width, never under 720 x 520, the same on every tab.
* Every picture reaches Qt contiguous, with its row stride, copied; a big
  plane is stepped through before it is coloured; slider moves are drawn
  once per event-loop turn.
* "Model details…" at the left of the foot (hidden with no made-by
  record), Close at the right.

Run one file at a time with ``-o addopts=""``.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from napari_epicycle.fusion_reconstruction import _prediction_preview as PP  # noqa: E402
from napari_epicycle.fusion_reconstruction import _step3_pr_text as T  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
_DLG = _REPO / "napari_epicycle" / "fusion_reconstruction" / \
    "_prediction_preview_dialog.py"
SP = (2.0, 0.5, 0.5)



from tests.fusion_reconstruction._platform import windows_font_metrics

@pytest.fixture(scope="module")
def qapp():
    from qtpy.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _pump(app, n=3):
    from qtpy.QtCore import QCoreApplication, QEvent
    for _ in range(n):
        app.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


class Calls:
    __slots__ = ("choices", "details", "__weakref__")

    def __init__(self):
        self.choices, self.details = [], 0

    def choice(self, view):
        self.choices.append(view)

    def on_details(self):
        self.details += 1


def _pass_map(pass_, shape, seed=1):
    rng = np.random.default_rng(seed)
    z, y, x = shape
    prob = (np.arange(z * y * x) % 251).astype(np.uint8).reshape(shape)
    return {"pass": pass_, "shape": shape, "prob": prob,
            "comps": rng.normal(0, 1, (2,) + shape).astype(np.float16),
            "lo": 0.1, "hi": 2.0}


def _all_map(shape):
    return {"pass": "all", "shape": shape,
            "passes": {p: _pass_map(p, shape, k)
                       for k, p in enumerate(PP.PASSES)}}


def _payload(shape=(5, 9, 7), mode="seg", codes=(1, 0), diameter=None):
    z, y, x = shape
    seg = (np.arange(z * y * x) % 251).astype(np.uint8).reshape(shape)
    image = {"mode": mode, "seg": seg,
             "helper": seg[::-1].copy() if mode == "pair" else None,
             "shape": shape, "codes": codes}
    return {"lines": {"line1": "default · cyto3 (built-in) · predicted x",
                      "line2": "channel to segment 1: red · helper 0: none"},
            "image": image, "caption": PP.left_caption(image),
            "map": _pass_map("xy", shape), "shape": shape,
            "shape_changed": False, "diameter_px": diameter}


def make(qapp, details=True, spacing=None):
    from qtpy.QtWidgets import QWidget

    from napari_epicycle.fusion_reconstruction._prediction_preview_dialog \
        import PredictionPreviewDialog
    host = QWidget()
    calls = Calls()
    dlg = PredictionPreviewDialog(
        host, title=T.PRED_TITLE.format(patch="p.tif"), texts=T.PRED_TEXTS,
        on_choice=calls.choice, on_details=calls.on_details,
        details=details, spacing=spacing)
    return host, dlg, calls


def _close(qapp, host, dlg):
    try:
        dlg.close()
    except RuntimeError:
        pass
    host.deleteLater()
    _pump(qapp)


# ------------------------------------------------------------- the code

def test_the_window_words_are_constants():
    for key in ("window_title", "title", "pass_xy", "pass_xz", "pass_yz",
                "view_names", "view_all", "meta", "meta_voxel",
                "meta_no_voxel", "cap_input", "cap_prob", "cap_flows",
                "ramp_low", "ramp_high", "bar_low", "bar_high", "bar_mark",
                "bar_title", "bar_tip", "flow_line", "flow_swatch_tip",
                "sent_input", "sent_prob", "sent_flows", "scale_bar",
                "slider_count", "readout", "loading", "loading_map",
                "loading_all", "failed", "shape_changed", "help_crumb",
                "details", "close"):
        assert key in T.PRED_TEXTS, key
    for key, value in T.PRED_TEXTS.items():
        assert any(value is v for k, v in vars(T).items()
                   if k.isupper() and k != "PRED_TEXTS"), key
    assert T.PRED_TEXTS["details"] is T.S3_MODEL_DETAILS
    # the probability's words: logits, the bar's title and its long form
    assert T.PRED_BAR_TITLE == "Cellpose cellprob, in logits"
    assert T.PRED_BAR_TIP.startswith("Cellpose's cell probability")


#: the words retired with the two dropdowns and the two panes (the Pass /
#: Map labels, the right pane's title and keys, the reading lines)
RETIRED = ("PRED_PASS_LABEL", "PRED_MAP_LABEL", "PRED_MAP_PROB",
           "PRED_MAP_FLOWS", "PRED_RIGHT", "PRED_LEFT_CONTRAST",
           "PRED_SLIDER", "PRED_PROB_KEY", "PRED_FLOWS_KEY", "PRED_READING",
           "PRED_READING_FLOWS")
RETIRED_KEYS = ("pass_label", "map_label", "map_prob", "map_flows", "left",
                "right", "left_contrast", "slider", "reading",
                "reading_flows", "prob_key", "flows_key")


def test_the_retired_words_stay_retired():
    for name in RETIRED:
        assert not hasattr(T, name), name
    for key in RETIRED_KEYS:
        assert key not in T.PRED_TEXTS, key
    src = _DLG.read_text(encoding="utf-8")
    for word in ("pass_combo", "map_combo", "QComboBox", "PANE_PX",
                 "MAX_W", "_reading_room"):
        assert word not in src, word


def test_the_dialog_does_no_file_io():
    tree = ast.parse(_DLG.read_text(encoding="utf-8"))
    calls = {getattr(n.func, "attr", getattr(n.func, "id", ""))
             for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for io in ("open", "load", "imread", "read_text", "write_text", "save",
               "read_header", "load_map", "load_open", "load_image",
               "load_pass", "load_all", "load_view"):
        assert io not in calls, io


def test_no_lambda_or_partial_is_connected():
    for path in (_DLG, _REPO / "napari_epicycle" / "ui_shell" /
                 "_map_keys.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "attr", "") == "connect"):
                for arg in node.args:
                    assert not isinstance(arg, ast.Lambda), ast.dump(node)
                    assert not (isinstance(arg, ast.Call) and getattr(
                        arg.func, "id", getattr(arg.func, "attr", ""))
                        == "partial"), ast.dump(node)
        assert not any(isinstance(n, ast.Lambda) for n in ast.walk(tree))


def test_every_widget_is_parented_and_close_deletes(qapp):
    from qtpy.QtCore import QEvent, Qt
    from qtpy.QtWidgets import QApplication
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    before = QApplication.topLevelWidgets()
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload())
        dlg.set_view("all")
        dlg.set_map(_all_map((5, 9, 7)))
        _pump(qapp)
        new = [w for w in QApplication.topLevelWidgets()
               if not any(w is b for b in before)]
        assert {id(w) for w in new} == {id(host), id(dlg)}, \
            [type(w).__name__ for w in new]
        assert dlg.parent() is host
        assert dlg.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        destroyed = []
        dlg.destroyed.connect(destroyed.append)
        dlg.show()
        _pump(qapp)
        dlg.close_btn.click()
        _pump(qapp)
        assert destroyed
    finally:
        host.deleteLater()
        _pump(qapp)


# ------------------------------------------------------------- opening

def test_it_opens_on_xy_and_says_loading(qapp):
    host, dlg, calls = make(qapp)
    try:
        assert dlg.windowTitle() == "Prediction — p.tif"
        assert dlg.current_choice() == "xy"
        assert dlg.tab_row.current() == "xy"
        assert [t.text() for t in dlg.tab_row.tabs.values()] == [
            T.PRED_PASS_XY, T.PRED_PASS_XZ, T.PRED_PASS_YZ, T.PRED_VIEW_ALL]
        for well in dlg.wells.values():
            assert well.message() == T.PRED_LOADING
        assert [dlg.captions[k].text() for k in ("input", "prob", "flows")] \
            == [T.PRED_CAP_INPUT.upper(), T.PRED_CAP_PROB.upper(),
                T.PRED_CAP_FLOWS.upper()]
        assert [dlg.sentences[k].text() for k in ("input", "prob", "flows")] \
            == [T.PRED_SENT_INPUT, T.PRED_SENT_PROB, T.PRED_SENT_FLOWS]
        assert dlg.bar_title.text() == T.PRED_BAR_TITLE
        assert dlg.bar_title.toolTip() == T.PRED_BAR_TIP
        assert dlg.details_btn.text() == T.S3_MODEL_DETAILS
        assert dlg.close_btn.text() == T.PRED_CLOSE
        assert calls.choices == []
    finally:
        _close(qapp, host, dlg)


def test_the_first_answer_fills_the_three_cards_and_the_slider(qapp):
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload())
        meta = dlg.meta_label.text()
        assert meta.startswith("default · cyto3")
        assert meta.endswith(T.PRED_META_VOXEL.format(z="2", y="0.5",
                                                      x="0.5"))
        assert dlg.keys["input"].channel_names() == ["1 red"]
        assert dlg.sliders["z"].maximum() == 4
        assert dlg.sliders["z"].value() == 2
        assert dlg.slider_counts["z"].text() == "2 / 4"        # from 0
        assert dlg.sliders["z"].isVisibleTo(dlg)
        assert not dlg.sliders["y"].isVisibleTo(dlg)
        for kind in ("input", "prob", "flows"):
            assert not dlg.wells[kind].picture_rect().isNull(), kind
        # XY of 9 x 7 voxels at 0.5 / 0.5 µm: taller than wide
        side = dlg.geometry_report()["well"]
        assert dlg.last_left.shape == (side, round(7 * side / 9), 3)
        assert dlg.last_right.shape == dlg.last_left.shape
        assert dlg.last_flows.shape == dlg.last_left.shape
    finally:
        _close(qapp, host, dlg)


def test_no_voxel_size_says_so_and_draws_no_scale_bar(qapp):
    host, dlg, _ = make(qapp, spacing=None)
    try:
        dlg.set_image(_payload())
        assert dlg.meta_label.text().endswith(T.PRED_META_NO_VOXEL)
        assert dlg.wells["prob"].scale_bar_um() == 0
    finally:
        _close(qapp, host, dlg)


# ------------------------------------------------------------- tabs

def test_a_tab_change_asks_for_that_pass_and_shows_the_input_at_once(qapp):
    host, dlg, calls = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload())
        dlg.sliders["y"].setValue(4)
        _pump(qapp)
        dlg.tab_row.tabs["xz"].click()
        assert calls.choices == ["xz"]
        assert dlg.current_choice() == "xz"
        msg = T.PRED_LOADING_MAP.format(view="XZ side view")
        assert msg == "Loading the XZ side view…"
        assert dlg.wells["prob"].message() == msg
        assert dlg.wells["flows"].message() == msg
        # what the model saw is in memory: drawn at once, XZ z down (10 µm
        # of z over 3.5 µm of x: the long side down fits the well)
        side = dlg.geometry_report()["well"]
        assert dlg.last_left.shape[0] == side
        assert dlg.last_left.shape[1] == round(3.5 * side / 10)
        assert dlg.sliders["y"].isVisibleTo(dlg)
        assert not dlg.sliders["z"].isVisibleTo(dlg)
        assert dlg.sliders["y"].value() == 4            # its own place
        assert all(t.isEnabled() for t in dlg.tab_row.tabs.values())
        dlg.set_map(_pass_map("xz", (5, 9, 7)))
        assert dlg.wells["prob"].message() == ""
        assert dlg.last_right.shape == dlg.last_left.shape
        dlg.tab_row.tabs["yz"].click()
        assert calls.choices[-1] == "yz"
        assert dlg.slider_counts["x"].text() == "3 / 6"
    finally:
        _close(qapp, host, dlg)


def test_a_tab_the_window_holds_is_shown_without_a_read(qapp):
    host, dlg, calls = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload())
        dlg.tab_row.tabs["all"].click()
        assert calls.choices == ["all"]
        assert dlg.wells["prob"].message() == T.PRED_LOADING_ALL
        dlg.set_map(_all_map((5, 9, 7)))
        dlg.tab_row.tabs["xz"].click()              # held: no read
        assert calls.choices == ["all"]
        assert dlg.wells["prob"].message() == ""
        assert set(dlg._maps) == {"xz"}             # the others let go
        dlg.tab_row.tabs["xy"].click()
        assert calls.choices == ["all", "xy"]
    finally:
        _close(qapp, host, dlg)


def test_an_older_answer_for_another_tab_keeps_only_what_is_needed(qapp):
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload())
        dlg.set_view("xz")
        dlg.set_map(_all_map((5, 9, 7)))
        assert set(dlg._maps) == {"xz"}
    finally:
        _close(qapp, host, dlg)


# ------------------------------------------------------------- all three

def test_all_three_draws_the_cross_in_every_card(qapp):
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        shape = (81, 64, 64)
        dlg.set_image(_payload(shape=shape, diameter=17))
        dlg.set_view("all")
        dlg.set_map(_all_map(shape))
        _pump(qapp)
        for axis in ("z", "y", "x"):
            assert dlg.sliders[axis].isVisibleTo(dlg), axis
        for kind in ("input", "prob", "flows"):
            pics = dlg.last_cross[kind]
            assert set(pics) == {"xy", "xz", "yz"}
            xy, yz, xz = pics["xy"], pics["yz"], pics["xz"]
            assert yz.shape[0] == xy.shape[0]           # YZ shares y
            assert xz.shape[1] == xy.shape[1]           # XZ shares x
            assert yz.shape[1] == xz.shape[0]           # one z length
        before = dlg.last_cross["prob"]["xy"].copy()
        dlg.sliders["z"].setValue(10)
        _pump(qapp)
        assert not np.array_equal(before, dlg.last_cross["prob"]["xy"])
    finally:
        _close(qapp, host, dlg)


def test_all_three_scrolls_rather_than_shrink_under_the_floor(qapp):
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    from napari_epicycle.ui_shell import _map_keys as MK
    shape = (81, 256, 256)
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=shape, diameter=17))
        assert dlg.object_size() == pytest.approx(8.5)    # 17 px x 0.5 µm
        dlg.set_view("all")
        dlg.set_map(_all_map(shape))
        dlg.show()
        _pump(qapp, 4)
        # it scrolls exactly when a fit would draw the object under 10 px
        side = dlg.geometry_report()["well"]
        lay = MK.cross_layout(shape, SP, side, 8.5)
        assert dlg.wells["prob"].is_scrolling() == lay["scroll"]
        assert lay["scroll"] == (lay["object_px_fit"] < 10.0)
        assert not MK.cross_layout(shape, SP, 356, 8.5)["scroll"]
        dlg.resize(D.MIN_W, D.MIN_H)
        _pump(qapp, 4)
        for kind in ("input", "prob", "flows"):
            assert dlg.wells[kind].is_scrolling(), kind
        # the median object stays 10 px across: the scale is the floor
        xy = dlg.last_cross["prob"]["xy"]
        assert xy.shape[1] == round(128 * 10 / 8.5)
        # the three wells scroll together
        dlg.wells["prob"].hbar.setValue(30)
        assert dlg.wells["input"].hbar.value() == 30
        assert dlg.wells["flows"].hbar.value() == 30
    finally:
        _close(qapp, host, dlg)


# ------------------------------------------------------------- the size

def test_the_window_opens_at_1180_and_as_tall_as_its_content(qapp):
    """It is never taller than its content at its width (no empty band
    above the foot), never under 720 x 520, the same on every tab."""
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=(81, 64, 64)))
        dlg.show()
        _pump(qapp, 4)
        room = dlg.screen().availableGeometry()
        assert dlg.width() == min(D.DEFAULT_W, room.width() - 20)
        assert dlg.height() == min(dlg.content_height(dlg.width()),
                                   room.height() - 40)
        assert dlg.geometry_report()["spare_above_foot"] == 0
        assert dlg.minimumWidth() == D.MIN_W
        assert dlg.minimumHeight() == D.MIN_H
        sizes = set()
        for view in ("xz", "yz", "all", "xy"):
            dlg.set_view(view)
            _pump(qapp)
            sizes.add((dlg.width(), dlg.height(),
                       dlg.geometry_report()["well"]))
        assert len(sizes) == 1, sizes
        # a request taller than the content gets the content's height
        dlg.resize(900, 700)
        _pump(qapp, 4)
        assert dlg.width() == 900
        assert dlg.height() == min(dlg.content_height(900),
                                   room.height() - 40) < 700
        assert dlg.geometry_report()["spare_above_foot"] == 0
        dlg.resize(D.MIN_W - 100, 300)                  # under the minimum
        _pump(qapp, 4)
        assert (dlg.width(), dlg.height()) == (D.MIN_W, D.MIN_H)
    finally:
        _close(qapp, host, dlg)


def test_three_equal_cards_and_a_square_well(qapp):
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=(81, 64, 64)))
        dlg.show()
        _pump(qapp, 4)
        g = dlg.geometry_report()
        widths = {c.width() for c in dlg.cards.values()}
        heights = {c.height() for c in dlg.cards.values()}
        assert len(widths) == 1 and len(heights) == 1
        assert g["well"] == g["inner"] == \
            dlg.wells["prob"].well_rect().width()
        for kind, well in dlg.wells.items():
            wr = well.well_rect()
            assert wr.width() == wr.height() == g["well"], kind
            # the well starts at card + 8 (its widget 1 px before, the
            # outline's edge)
            assert well.x() + well.well_rect().x() == 8
            assert well.well_rect().width() == g["well"]
            assert dlg.sentences[kind].x() == 8
            assert dlg.captions[kind].x() == 8
    finally:
        _close(qapp, host, dlg)


@pytest.mark.parametrize("view, tall", [("xy", False), ("xz", True),
                                        ("yz", False)])
def test_the_long_side_fits_the_well(qapp, view, tall):
    shape = (81, 64, 64)                        # 162 x 32 x 32 µm
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=shape))
        dlg.set_view(view)
        dlg.set_map(_pass_map(view, shape))
        dlg.show()
        _pump(qapp, 4)
        side = dlg.geometry_report()["well"]
        r = dlg.wells["prob"].picture_rect()
        assert max(r.width(), r.height()) == side
        assert (r.height() > r.width()) == tall
        # centred in the well
        wr = dlg.wells["prob"].well_rect()
        assert abs(r.x() - wr.x() - (side - r.width()) // 2) <= 1
        assert abs(r.y() - wr.y() - (side - r.height()) // 2) <= 1
    finally:
        _close(qapp, host, dlg)


def test_no_frame_around_the_well_and_the_outline_outside_the_picture(qapp):
    from qtpy.QtGui import QColor

    from napari_epicycle.ui_shell import _map_keys as MK
    shape = (81, 64, 64)
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=shape))
        dlg.set_view("xz")
        dlg.set_map(_pass_map("xz", shape))
        dlg.show()
        _pump(qapp, 4)
        well = dlg.wells["prob"]
        img = well.grab().toImage()
        ground = QColor(MK.GROUND)
        wr = well.well_rect()
        assert img.pixelColor(wr.x(), wr.y()) == ground   # no frame
        assert img.pixelColor(wr.right(), wr.center().y()) == ground
        r = well.picture_rect()
        edge = img.pixelColor(r.x() - 1, r.y() + r.height() // 2)
        assert edge == QColor(MK.PIC_EDGE)          # 1 px just outside
        inside = img.pixelColor(r.x() + 1, r.y() + r.height() // 2)
        lut_rgb = dlg.last_right[r.height() // 2, 1]
        assert (inside.red(), inside.green(), inside.blue()) == \
            tuple(int(v) for v in lut_rgb)
    finally:
        _close(qapp, host, dlg)


def test_the_bar_spans_the_inner_width_on_every_tab(qapp):
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=(81, 64, 64)))
        dlg.show()
        _pump(qapp, 4)
        for view in ("xy", "xz", "yz", "all"):
            dlg.set_view(view)
            _pump(qapp)
            assert dlg.keys["prob"].width() == \
                dlg.geometry_report()["inner"], view
        dlg.resize(1100, 600)
        _pump(qapp, 4)
        assert dlg.keys["prob"].width() >= 240
        assert [v for v, _x in dlg.keys["prob"].ticks()] == \
            [-6, -3, 0, 3, 6]
    finally:
        _close(qapp, host, dlg)


def test_at_the_minimum_the_bar_drops_minus_3_and_3(qapp):
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=(81, 64, 64)))
        dlg.show()
        dlg.resize(D.MIN_W, D.MIN_H)
        _pump(qapp, 4)
        assert dlg.keys["prob"].width() < 240
        assert [v for v, _x in dlg.keys["prob"].ticks()] == [-6, 0, 6]
        assert not dlg.keys["flows"].shows_swatch()
    finally:
        _close(qapp, host, dlg)


@pytest.mark.parametrize("width", [1180, 900, 720])
def test_the_sentences_wrap_and_are_never_cut_short(qapp, width):
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=(81, 64, 64)))
        dlg.show()
        dlg.resize(width, 520)
        _pump(qapp, 4)
        for kind, label in dlg.sentences.items():
            assert label.wordWrap(), kind
            assert label.height() >= label.heightForWidth(label.width()), (
                kind, label.height(), label.heightForWidth(label.width()))
            card = dlg.cards[kind]
            assert label.geometry().bottom() < card.height()
    finally:
        _close(qapp, host, dlg)


# ------------------------------------------------------------- failures

def test_failures_are_said_in_the_cards(qapp):
    host, dlg, _ = make(qapp)
    try:
        sentence = PP.too_large_sentence((200, 1024, 1024))
        dlg.set_failed(sentence)
        for well in dlg.wells.values():
            assert well.message() == sentence
        assert not any(t.isEnabled() for t in dlg.tab_row.tabs.values())
        host2, dlg2, _ = make(qapp)
        dlg2.set_image(_payload())
        dlg2.set_map_failed(T.PRED_FAILED, "OSError: x")
        assert dlg2.wells["prob"].message() == T.PRED_FAILED
        assert "Error" not in T.PRED_FAILED and "{" not in T.PRED_FAILED
        assert dlg2.wells["prob"].toolTip() == "OSError: x"
        assert dlg2.wells["flows"].message() == T.PRED_FAILED
        assert dlg2.wells["input"].message() == ""
        # a failed card hides its key and its sentence; the others keep them
        assert dlg2.keys["prob"].isHidden() and dlg2.bar_title.isHidden()
        assert dlg2.sentences["flows"].isHidden()
        assert not dlg2.keys["input"].isHidden()
        assert not dlg2.sentences["input"].isHidden()
        # the next answer brings them back
        dlg2.set_view("xz")
        dlg2.set_map(_pass_map("xz", (5, 9, 7)))
        assert not dlg2.keys["prob"].isHidden()
        assert dlg2.wells["prob"].toolTip() == ""
        _close(qapp, host2, dlg2)
    finally:
        _close(qapp, host, dlg)


def test_a_shape_change_shows_the_maps_only(qapp):
    host, dlg, _ = make(qapp)
    try:
        payload = _payload()
        payload.update(image=None, caption="", shape_changed=True)
        dlg.set_image(payload)
        assert dlg.wells["input"].message() == T.S3_PRED_SHAPE_CHANGED
        assert dlg.last_left is None and dlg.last_right is not None
        assert dlg.keys["input"].isHidden()
        assert dlg.sentences["input"].isHidden()
    finally:
        _close(qapp, host, dlg)


# ------------------------------------------------------------- pictures

@pytest.mark.parametrize("codes", [(2, 1), (1, 2)])
def test_each_channel_is_drawn_in_the_colour_its_code_names(qapp, codes):
    """Channel 1 is red and channel 2 green whatever their role (to
    segment, or the helper); the chip carries the role in its tooltip."""
    host, dlg, _ = make(qapp)
    try:
        dlg.set_image(_payload(mode="pair", codes=codes))
        ramp = dlg.keys["input"]
        names = {1: "1 red", 2: "2 green"}
        colours = {1: (255, 0, 0), 2: (0, 255, 0)}
        assert ramp.channel_names() == [names[c] for c in codes]
        assert ramp.channel_colours() == [colours[c] for c in codes]
        assert ramp.channel_tips() == [
            T.PRED_CHIP_TIP.format(role=T.PRED_ROLE_SEGMENT,
                                   item=T.S3_CHAN1_ITEMS[codes[0]]),
            T.PRED_CHIP_TIP.format(role=T.PRED_ROLE_HELPER,
                                   item=T.S3_CHAN2_ITEMS[codes[1]])]
        # the composite: red is channel 1's plane, green channel 2's
        z = dlg.plane_index("xy")
        side = dlg.geometry_report()["well"]
        seg = dlg._image["seg"][z]
        helper = dlg._image["helper"][z]
        ch1, ch2 = (seg, helper) if codes[0] == 1 else (helper, seg)
        left = dlg.last_left
        assert left[..., 2].max() == 0                  # no channel 3
        from napari_epicycle.ui_shell import _map_keys as MK
        w = left.shape[1]
        want_r = MK.resize_axes(np.repeat(ch1[..., None], 3, -1), w, side)
        want_g = MK.resize_axes(np.repeat(ch2[..., None], 3, -1), w, side)
        assert np.array_equal(left[..., 0], want_r[..., 0])
        assert np.array_equal(left[..., 1], want_g[..., 0])
    finally:
        _close(qapp, host, dlg)


def test_one_channel_and_all_channels_are_grey_chips(qapp):
    host, dlg, _ = make(qapp)
    try:
        dlg.set_image(_payload(mode="one"))
        ramp = dlg.keys["input"]
        assert ramp.channel_names() == [T.PRED_CHIP_ONLY_CHANNEL]
        assert ramp.channel_colours() == [(255, 255, 255)]
        assert ramp.note() == ""
        left = dlg.last_left
        assert np.array_equal(left[..., 0], left[..., 1])
        host2, dlg2, _ = make(qapp)
        dlg2.set_image(_payload(mode="avg", codes=(0, 2)))
        assert dlg2.keys["input"].channel_names() == [
            T.PRED_CHIP_ALL_CHANNELS]
        assert dlg2.keys["input"].note() == T.PRED_CHIP_AVERAGED
        _close(qapp, host2, dlg2)
    finally:
        _close(qapp, host, dlg)


def test_the_chip_note_wraps_and_is_never_cut_short(qapp):
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    host, dlg, _ = make(qapp)
    try:
        payload = _payload(codes=(1, 0))
        payload["image"]["guessed"] = True
        dlg.set_image(payload)
        ramp = dlg.keys["input"]
        assert ramp.note() == T.PRED_CHIP_GUESSED.format(n=1)
        dlg.show()
        dlg.resize(D.MIN_W, D.MIN_H)
        _pump(qapp, 4)
        inner = dlg.geometry_report()["inner"]
        lines = ramp.text_lines(inner)
        assert lines >= 2                              # wrapped, not elided
        assert ramp.height() == ramp.height_for(inner) == \
            36 + 12 * (lines - 1)
        assert dlg.geometry_report()["key_h"] == ramp.height()
        # the line under the bar and the sentences move down with it
        assert dlg.bar_title.y() >= ramp.y() + ramp.height()
        assert dlg.sentences["input"].y() > ramp.y() + ramp.height()
    finally:
        _close(qapp, host, dlg)


def test_a_big_plane_is_stepped_through_before_it_is_coloured(qapp,
                                                             monkeypatch):
    """A 2048 x 2048 plane is coloured at about twice its drawn size, so a
    slider move costs the same at any size."""
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    seen = []
    real = D.PP.render_prob

    def spy(plane, lut):
        seen.append(plane.shape)
        return real(plane, lut)

    monkeypatch.setattr(D.PP, "render_prob", spy)
    host, dlg, _ = make(qapp)
    try:
        dlg.set_image(_payload(shape=(3, 2048, 2048)))
        side = dlg.geometry_report()["well"]
        assert seen and max(seen[-1]) <= 2 * side + 1
        assert dlg.last_right.shape == (side, side, 3)
        assert dlg.last_left.shape == (side, side, 3)
    finally:
        _close(qapp, host, dlg)


def test_closing_drops_the_arrays(qapp):
    host, dlg, _ = make(qapp)
    try:
        dlg.set_image(_payload())
        dlg.show()
        _pump(qapp)
        dlg.close()
        assert dlg._image is None and dlg._maps == {}
        assert dlg.last_left is None and dlg.last_right is None
        assert dlg.last_flows is None and dlg.last_cross == {}
    finally:
        host.deleteLater()
        _pump(qapp)


def test_the_picture_keeps_its_rows_at_an_odd_width(qapp):
    from napari_epicycle.fusion_reconstruction._prediction_preview_dialog \
        import to_pixmap
    rng = np.random.default_rng(5)
    rgb = rng.integers(0, 256, size=(31, 243, 3)).astype(np.uint8)
    img = to_pixmap(rgb[:, :, :]).toImage()
    assert (img.width(), img.height()) == (243, 31)
    for r in range(31):
        c = (r * 37) % 243
        col = img.pixelColor(c, r)
        assert (col.red(), col.green(), col.blue()) == tuple(rgb[r, c]), r
    # a non-contiguous view is copied first
    view = np.asfortranarray(rgb)
    img2 = to_pixmap(view).toImage()
    col = img2.pixelColor(242, 30)
    assert (col.red(), col.green(), col.blue()) == tuple(rgb[30, 242])


def test_slider_moves_are_drawn_once_per_turn(qapp, monkeypatch):
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D)
    host, dlg, _ = make(qapp)
    try:
        dlg.set_image(_payload())
        n = []
        real = D.PP.render_composite

        def counting(*a, **k):
            n.append(1)
            return real(*a, **k)

        monkeypatch.setattr(D.PP, "render_composite", counting)
        for v in (0, 1, 2, 3, 4, 3):
            dlg.sliders["z"].setValue(v)
        assert n == []                       # nothing drawn inside the drag
        _pump(qapp)
        assert len(n) == 1
    finally:
        _close(qapp, host, dlg)


# ------------------------------------------------------------- the foot

def test_model_details_at_the_left_close_at_the_right(qapp):
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    host, dlg, calls = make(qapp)
    try:
        dlg.show()
        _pump(qapp)
        assert dlg.details_btn.isVisible()
        d, c = dlg.details_btn.geometry(), dlg.close_btn.geometry()
        assert (d.width(), d.height()) == (c.width(), c.height()) == \
            (D.BUTTON_W, D.FOOT_H)
        assert d.x() == D.MARGIN_L
        assert c.right() + 1 == dlg.width() - D.MARGIN_R
        assert d.y() == c.y() == dlg.height() - D.MARGIN_B - D.FOOT_H
        dlg.details_btn.click()
        assert calls.details == 1
    finally:
        _close(qapp, host, dlg)
    host, dlg, calls = make(qapp, details=False)
    try:
        dlg.show()
        _pump(qapp)
        assert not dlg.details_btn.isVisible()
    finally:
        _close(qapp, host, dlg)


def test_the_help_button_opens_the_windows_own_section(qapp):
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    from napari_epicycle.ui_shell._guides import guide_path
    assert guide_path(D.GUIDE).is_file()
    text = guide_path(D.GUIDE).read_text(encoding="utf-8")
    # the window's own section: a ## heading since the guide's UX1 cut
    assert "\n## The prediction window\n" in text
    host, dlg, _ = make(qapp)
    try:
        assert dlg.help_btn.parent() is dlg
        assert dlg.help_btn.width() == 22
    finally:
        _close(qapp, host, dlg)


def test_the_magma_table_runs_dark_to_light():
    from napari_epicycle.fusion_reconstruction._prediction_preview_dialog \
        import magma_lut
    lut = magma_lut()
    assert lut.shape == (256, 3) and lut.dtype == np.uint8
    assert int(lut[0].sum()) < 30 and int(lut[255].sum()) > 600


# ------------------------------------------------------------- the design

def _fixture():
    import json
    path = Path(__file__).resolve().parent / "fixtures" / \
        "prediction_window_geometry.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", ["xy_default", "xz_default", "yz_default",
                                  "xy_900x700", "xz_900x700", "xy_min",
                                  "xz_min"])
def test_the_measured_design_holds(qapp, monkeypatch, case):
    """The design's measured renders (a pinned copy): the width, the well,
    every picture's place and size, the bar's span and numbers, the
    buttons -- on a screen with room for the window."""
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    fx = _fixture()
    want = fx["cases"][case]
    monkeypatch.setattr(D.PredictionPreviewDialog, "_screen_room",
                        lambda self: (3000, 2000))
    shape = tuple(fx["patch_shape"])
    host, dlg, _ = make(qapp, spacing=tuple(fx["spacing"]))
    try:
        dlg.set_image(_payload(shape=shape, mode="one"))
        if want["tab"] != "xy":
            dlg.set_view(want["tab"])
            dlg.set_map(_pass_map(want["tab"], shape))
        dlg.show()
        _pump(qapp, 4)
        w, h = want["asked"]
        if h:
            dlg.resize(w, h)
        _pump(qapp, 4)
        g = dlg.geometry_report()
        assert dlg.width() == want["window"][0]
        assert g["card"][0] == want["card"][0]
        assert g["inner"] == want["inner"]
        assert g["spare_above_foot"] == 0
        if want["well"] == want["inner"]:
            assert g["well"] == want["well"]
        else:
            # at the minimum the well is what the height leaves, which
            # depends on how the sentences wrap in the screen's font: never
            # more than the design's, the pictures fitted to it
            assert g["well"] <= want["well"]
            from napari_epicycle.ui_shell import _map_keys as MK
            fx_pass = want["tab"]
            w_, h_, _s = MK.fit_well(MK.plane_extent(
                shape, tuple(fx["spacing"]), fx_pass), g["well"])
            for k in want["pictures"]:
                want["pictures"][k][2:] = [w_, h_]
                want["pictures"][k][0] = None
        assert dlg.height() == dlg.content_height(dlg.width()) or \
            dlg.height() == D.MIN_H
        for k, kind in enumerate(("input", "prob", "flows")):
            well = dlg.wells[kind]
            r = well.picture_rect()
            at = well.mapTo(dlg, r.topLeft())
            card = dlg.cards[kind]
            got = [at.x() - D.MARGIN_L, at.y() - card.y(), r.width(),
                   r.height()]
            exp = want["pictures"][str(k)]
            if exp[0] is None:
                got[0] = None
                exp[1] = got[1]
            assert got == exp, (kind, got)
        bar = dlg.keys["prob"]
        x0 = bar.mapTo(dlg, bar.rect().topLeft()).x() - D.MARGIN_L
        assert [x0, x0 + bar.width()] == want["bar_span"]
        assert [v for v, _x in bar.ticks()] == want["bar_ticks"]
        for btn in (dlg.details_btn, dlg.close_btn):
            assert [btn.width(), btn.height()] == fx["buttons"]
    finally:
        _close(qapp, host, dlg)


def test_the_outline_shows_on_all_four_sides_of_a_well_filling_picture(
        qapp):
    """XY fills its well: the 1 px outline just outside it is drawn on the
    card's edge, on all four sides (not clipped by the well)."""
    from qtpy.QtGui import QColor

    from napari_epicycle.ui_shell import _map_keys as MK
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=(81, 64, 64)))
        dlg.show()
        _pump(qapp, 4)
        well = dlg.wells["prob"]
        img = well.grab().toImage()
        r = well.picture_rect()
        assert r.size() == well.well_rect().size()      # it fills the well
        edge = QColor(MK.PIC_EDGE)
        mx, my = r.center().x(), r.center().y()
        assert img.pixelColor(r.left() - 1, my) == edge
        assert img.pixelColor(r.right() + 1, my) == edge
        assert img.pixelColor(mx, r.top() - 1) == edge
        assert img.pixelColor(mx, r.bottom() + 1) == edge
    finally:
        _close(qapp, host, dlg)


def test_a_readout_wider_than_its_corner_sits_on_its_backing(qapp):
    """With no voxel size a thin patch's z side is narrow: the readout
    keeps a corner of the well on its backing, never cut."""
    host, dlg, _ = make(qapp, spacing=None)
    try:
        shape = (6, 200, 200)
        dlg.set_image(_payload(shape=shape))
        dlg.set_view("all")
        dlg.set_map(_all_map(shape))
        dlg.show()
        _pump(qapp, 4)
        well = dlg.wells["prob"]
        assert not well.is_scrolling()
        assert well.readout_backed()
        ov = well.overlay
        assert well.well_rect().contains(ov.geometry())
        host2, dlg2, _ = make(qapp, spacing=SP)
        dlg2.set_image(_payload(shape=(30, 32, 32)))
        dlg2.set_view("all")
        dlg2.set_map(_all_map((30, 32, 32)))
        dlg2.show()
        _pump(qapp, 4)
        assert not dlg2.wells["prob"].readout_backed()   # it fits its corner
        _close(qapp, host2, dlg2)
    finally:
        _close(qapp, host, dlg)


def test_the_minimum_follows_a_small_screen(qapp, monkeypatch):
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    monkeypatch.setattr(D.PredictionPreviewDialog, "_screen_room",
                        lambda self: (1300, 476))       # a 516 px screen
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.show()
        _pump(qapp, 4)
        assert dlg.minimumHeight() == 476 < D.MIN_H
        assert dlg.height() <= 476
    finally:
        _close(qapp, host, dlg)



def test_an_answer_for_a_tab_no_longer_shown_is_dropped(qapp):
    """A slow All-three read (or its refusal) arriving after the user went
    back to a held pass changes nothing on that pass."""
    host, dlg, calls = make(qapp, spacing=SP)
    try:
        shape = (5, 9, 7)
        dlg.set_image(_payload(shape=shape))
        dlg.set_view("all")                         # a read starts
        dlg.set_view("xy")                          # held: no read
        assert calls.choices == ["all"]
        assert dlg.wells["prob"].message() == ""
        dlg.set_map_failed(PP.too_large_sentence(shape, "all"), "",
                           view="all")
        assert dlg.wells["prob"].message() == ""
        assert "xy" in dlg._maps
        dlg.set_map(_all_map(shape), view="all")
        assert set(dlg._maps) == {"xy"}
        # an answer for the tab shown still lands
        dlg.set_map_failed(T.PRED_FAILED, "x", view="xy")
        assert dlg.wells["prob"].message() == T.PRED_FAILED
    finally:
        _close(qapp, host, dlg)


@windows_font_metrics
def test_every_well_is_centred_when_its_maps_arrive(qapp):
    """All three in a small window: the input card is drawn first, the two
    map cards when their read lands -- all three end centred on the
    crosshairs, at the same scroll place."""
    from napari_epicycle.fusion_reconstruction import (
        _prediction_preview_dialog as D,
    )
    shape = (81, 256, 256)
    host, dlg, _ = make(qapp, spacing=SP)
    try:
        dlg.set_image(_payload(shape=shape, diameter=17))
        dlg.show()
        dlg.resize(D.MIN_W, D.MIN_H)
        _pump(qapp, 4)
        dlg.set_view("all")                         # the maps are loading
        assert dlg.wells["input"].is_scrolling()
        assert dlg.wells["prob"].message() == T.PRED_LOADING_ALL
        dlg.set_map(_all_map(shape), view="all")    # they arrive
        _pump(qapp, 4)
        h = {k: (w.hbar.value(), w.vbar.value())
             for k, w in dlg.wells.items()}
        assert len(set(h.values())) == 1, h
        # centred on the crosshairs (clamped at the cross's edge): the
        # crosshair point sits in the middle of the viewport, or the well
        # is scrolled as far as it goes
        well = dlg.wells["prob"]
        vp = well.scroll.viewport()
        lay = well._cross
        cy = 1 + (shape[1] // 2 + 0.5) * lay["xy_h"] / shape[1]
        want_v = min(max(round(cy - vp.height() / 2), 0), well.vbar.maximum())
        assert h["prob"][1] == want_v > 0
    finally:
        _close(qapp, host, dlg)


def test_the_question_mark_opens_the_windows_section(qapp, monkeypatch):
    from napari_epicycle.ui_shell import theme
    seen = []

    def fake(parent, title, path, **kw):
        seen.append((str(path), kw))

    monkeypatch.setattr(theme, "themed_help_dialog", fake)
    host, dlg, _ = make(qapp)
    try:
        dlg.help_btn.click()
        assert len(seen) == 1
        path, kw = seen[0]
        assert path.endswith("step3_predict_reconstruct_patch_state.md")
        assert kw.get("section") == "the-prediction-window"
        assert kw.get("crumb") == T.PRED_HELP_CRUMB
        assert dlg.help_btn.toolTip() == f"Help: {T.PRED_WINDOW_TITLE}"
    finally:
        _close(qapp, host, dlg)
