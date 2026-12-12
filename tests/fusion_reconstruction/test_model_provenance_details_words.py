"""The Model details window speaks plain words.

A record with a raw ISO time, ``snake_case`` keys in ``extra`` and a
missing fact shows a local date and time ("YYYY-MM-DD HH:MM", no seconds,
no zone), the keys in words ("Cell size", "Stain batch · Lot id"), "not
recorded" for the missing fact -- and no raw key anywhere on screen.  A
file's path is elided in the middle with its full path in the tooltip and
on "Copy path"; it is drawn in the dialogs' ice-blue monospace.  Both
views on one model say so once; the raw record waits, folded, at the foot.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from napari_epicycle.fusion_reconstruction import _model_provenance as P
from napari_epicycle.fusion_reconstruction import _step3_pr_text as PT

STAMP = "2026-10-27T05:48:58.985671+00:00"


def _local(stamp: str) -> str:
    return datetime.fromisoformat(stamp).astimezone().strftime(
        "%Y-%m-%d %H:%M")


def odd_block() -> dict:
    """A record as a later version might write it: a foreign snake_case key
    at each level, a raw time inside ``extra``, a fact left blank."""
    lat = {
        "backend": "cellpose", "kind": "refined", "name": "wound-v2",
        "path": "artifacts/step3/runs/wound/refinement/models/wound-v2/"
                "lateral",
        "run_id": "wound", "round": None, "fingerprint": None,
        "trained_channels": None,
        "extra": {
            "bundle": "wound-v2", "bucket": "lateral",
            "created_at": STAMP,
            "cell_size": 12.5,
            "stain_batch": {"lot_id": "A-17"},
            "training": {"n_train_pairs": 37, "n_val_pairs": 4,
                         "n_epochs": 100},
            "final_loss": {"train": 0.4213, "val": None},
        },
    }
    return {"schema": 1, "recorded_at": STAMP,
            "views": {"lateral": lat, "axial": dict(lat, name="wound-v2 ax")},
            "notes": "", "imaging_site": "Bench 3"}


# ── the pure half ──────────────────────────────────────────────────────────


def test_a_time_is_local_with_no_seconds_and_no_zone():
    got = P.local_time(STAMP)
    assert got == _local(STAMP)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", got)
    assert P.local_time("not a time") is None
    assert P.plain_value(STAMP, empty="x") == got


def test_a_key_in_words():
    assert P.humanise_key("cell_size") == "Cell size"
    assert P.humanise_key("extra.stain_batch.lot_id") == \
        "Stain batch · Lot id"
    assert P.humanise_key("omnipose_flow_mode") == "Omnipose flow mode"


def test_a_value_in_words():
    e = PT.PROV_NOT_RECORDED
    assert P.plain_value(None, empty=e) == e
    assert P.plain_value("", empty=e) == e
    assert P.plain_value(True, empty=e) == PT.PROV_YES
    assert P.plain_value(0.919828891754, empty=e) == "0.9198"
    assert P.plain_value(["a", None], empty=e) == f"a · {e}"


def test_channels_in_the_channel_boxes_words():
    e = PT.PROV_NOT_RECORDED
    assert P.channels_text([2, 1], empty=e) == \
        "channel to segment 2: green · helper 1: red"
    assert P.channels_text([1, 0], empty=e) == \
        "channel to segment 1: red · helper 0: none"
    assert P.channels_text(None, empty=e) == e
    assert PT.PRED_HELPER_UNUSED in P.channels_text([0, 2], empty=e)


def test_the_rows_of_an_odd_record():
    rows = P.view_rows(odd_block()["views"]["lateral"])
    by_key = {k: (label, value, kind) for k, label, value, kind in rows}
    assert by_key["extra.created_at"][:2] == ("Date trained", _local(STAMP))
    assert by_key["extra.cell_size"][:2] == ("Cell size", "12.5")
    assert by_key["extra.stain_batch.lot_id"][:2] == \
        ("Stain batch · Lot id", "A-17")
    assert by_key["trained_channels"][1] == PT.PROV_NOT_RECORDED
    assert by_key["made_in"][1] == \
        "Step 3 run “wound”, refined model “wound-v2”, lateral view"
    assert by_key["extra.training.n_val_pairs"][:2] == \
        ("Validation slices", "4")
    assert by_key["path"][2] == P.ROW_PATH
    for _k, label, value, _kind in rows:
        assert value, label                       # never a blank
        assert "_" not in label, label            # no raw key as a label
    assert not any(v.endswith("+00:00") for _k, _l, v, _t in rows)


def test_a_built_in_model_has_no_file_and_no_made_in():
    rows = P.view_rows({"backend": "cellpose", "kind": "pretrained",
                        "name": "nuclei", "path": "nuclei", "extra": {},
                        "fingerprint": None, "trained_channels": None})
    keys = [k for k, *_ in rows]
    assert "made_in" not in keys and "fingerprint" not in keys
    assert dict((k, v) for k, _l, v, _t in rows)["path"] == \
        PT.PROV_BUILTIN_FILE


# ── the window ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _pump(app, n=6):
    for _ in range(n):
        app.processEvents()


def _open(qapp, block, workspace=""):
    from qtpy.QtWidgets import QWidget

    from napari_epicycle.fusion_reconstruction._model_provenance_dialog \
        import ModelProvenanceDialog
    host = QWidget()
    dlg = ModelProvenanceDialog(
        host, block, title=PT.PROV_TITLE.format(patch="p.tif"),
        texts=PT.DIALOG_TEXTS, on_save=lambda notes: True,
        workspace=workspace)
    dlg.show()
    _pump(qapp)
    return host, dlg


def _screen_words(dlg) -> str:
    from qtpy.QtWidgets import QGroupBox, QLabel, QPushButton
    words = [w.text() for w in dlg.findChildren(QLabel)]
    words += [w.title() for w in dlg.findChildren(QGroupBox)]
    words += [w.text() for w in dlg.findChildren(QPushButton)]
    return "\n".join(words)


def test_the_window_shows_words_not_keys(qapp):
    host, dlg = _open(qapp, odd_block())
    try:
        text = _screen_words(dlg)
        for needle in ("Cell size", "Stain batch · Lot id", "Imaging site",
                       "Bench 3", "Date trained", _local(STAMP),
                       PT.PROV_RECORDED_WHEN.format(when=_local(STAMP)),
                       PT.PROV_NOT_RECORDED, PT.PROV_RECORD):
            assert needle in text, needle
        for raw in ("recorded_at", "trained_channels", "run_id",
                    "cell_size", "stain_batch", "imaging_site", "extra",
                    "+00:00", ".985671", "n_train_pairs"):
            assert raw not in text, raw
    finally:
        dlg.close()
        host.deleteLater()
        _pump(qapp)


def test_a_path_is_elided_copied_and_keeps_its_colour(qapp, tmp_path):
    from qtpy.QtWidgets import QApplication

    from napari_epicycle.ui_shell import theme
    host, dlg = _open(qapp, odd_block(), workspace=str(tmp_path))
    try:
        pv = dlg.path_values[0]
        full = os.path.normpath(os.path.join(
            str(tmp_path), odd_block()["views"]["lateral"]["path"]))
        assert pv.full_path() == full
        assert pv.label.toolTip() == full
        assert pv.label.full_text() == \
            odd_block()["views"]["lateral"]["path"]
        # a path is drawn in the dialogs' ice-blue monospace, at 10 px
        assert pv.label.styleSheet() == theme.DIALOG_PATH_SMALL_STYLE
        assert theme.DIALOG_PATH_COLOR == "#aaccee"
        assert "#aaccee" in theme.DIALOG_PATH_SMALL_STYLE
        assert "10px" in theme.DIALOG_PATH_SMALL_STYLE
        assert "monospace" in theme.DIALOG_PATH_SMALL_STYLE
        pv.label.setFixedWidth(80)
        _pump(qapp)
        assert "…" in pv.label.text()             # elided in the middle
        pv.copy_btn.click()
        assert QApplication.clipboard().text() == full
        assert dlg.status_label.text() == PT.PROV_PATH_COPIED
    finally:
        dlg.close()
        host.deleteLater()
        _pump(qapp)


def test_one_model_on_both_views_is_said_once(qapp):
    from qtpy.QtWidgets import QGroupBox, QLabel
    view = {"backend": "cellpose", "kind": "pretrained", "name": "cyto3",
            "path": "cyto3", "extra": {}}
    host, dlg = _open(qapp, {"schema": 1, "recorded_at": STAMP,
                             "views": {"lateral": view, "axial": dict(view)},
                             "notes": ""})
    try:
        axial = next(g for g in dlg.findChildren(QGroupBox)
                     if g.title() == PT.PROV_VIEW_AXIAL)
        assert [lb.text() for lb in axial.findChildren(QLabel)] == \
            [PT.PROV_SAME_AS_LATERAL]
        assert not any(s == "axial" for s, _k, _v in dlg.shown_items())
    finally:
        dlg.close()
        host.deleteLater()
        _pump(qapp)


def test_the_raw_record_is_folded_at_the_foot(qapp):
    host, dlg = _open(qapp, odd_block())
    try:
        assert dlg.raw_edit.isHidden() and dlg.raw_edit.isReadOnly()
        assert dlg.raw_btn.text() == PT.PROV_RAW_SHOW
        raw = dlg.raw_edit.toPlainText()
        for key in ("recorded_at", "stain_batch", "imaging_site", STAMP):
            assert key in raw, key
        dlg.raw_btn.click()
        _pump(qapp)
        assert not dlg.raw_edit.isHidden()
        assert dlg.raw_btn.text() == PT.PROV_RAW_HIDE
    finally:
        dlg.close()
        host.deleteLater()
        _pump(qapp)


def test_a_backfilled_record_says_so(qapp):
    host, dlg = _open(qapp, P.unknown_block(now=STAMP))
    try:
        assert PT.PROV_BACKFILLED in dlg.meta_label.text()
        assert "Backfilled" not in _screen_words(dlg)
    finally:
        dlg.close()
        host.deleteLater()
        _pump(qapp)


def test_no_record_has_no_raw_fold_and_no_time_line(qapp):
    host, dlg = _open(qapp, {})
    try:
        assert dlg.raw_btn is None and dlg.meta_label.isHidden()
    finally:
        dlg.close()
        host.deleteLater()
        _pump(qapp)


def test_at_its_minimum_width_nothing_is_cut(qapp):
    """Dragged as narrow as it goes, every value and every Copy path button
    is inside the listing's viewport, and each row's label is whole."""
    from qtpy.QtWidgets import QLabel, QPushButton

    from napari_epicycle.fusion_reconstruction._model_provenance_dialog \
        import MIN_W
    from tests.fusion_reconstruction.test_model_provenance_dialog import (
        sample_block,
    )
    host, dlg = _open(qapp, sample_block(), workspace="C:/ws")
    try:
        dlg.resize(1, dlg.height())
        _pump(qapp, 10)
        assert dlg.width() == dlg.minimumWidth() >= MIN_W
        assert dlg.minimumWidth() >= \
            dlg.scroll.widget().minimumSizeHint().width()
        viewport = dlg.scroll.viewport()
        body = dlg.scroll.widget()
        right = body.mapTo(viewport, body.rect().topRight()).x()
        assert right <= viewport.width(), (right, viewport.width())
        for w in body.findChildren((QLabel, QPushButton)):
            if not w.isVisibleTo(dlg):
                continue
            x = w.mapTo(viewport, w.rect().topRight()).x()
            assert x <= viewport.width(), (w.text(), x, viewport.width())
        for btn in body.findChildren(QPushButton):
            if btn.isVisibleTo(dlg):
                assert btn.width() >= \
                    btn.fontMetrics().horizontalAdvance(btn.text())
        for k in dlg._key_labels:
            if not k.wordWrap():
                assert k.width() >= \
                    k.fontMetrics().horizontalAdvance(k.text()), k.text()
    finally:
        dlg.close()
        host.deleteLater()
        _pump(qapp)


# ── the review's cases ─────────────────────────────────────────────────────


def _rows_by_key(view):
    return {k: (label, value, kind) for k, label, value, kind in
            P.view_rows(view)}


def test_a_started_from_row_shows_once_when_its_sentence_is_blank():
    """A legacy-migrated bundle writes ``{"mode": "?", "init_combo_text":
    None}``: one "Started from" row, "not recorded"."""
    rows = P.view_rows({"kind": "refined", "name": "b", "path": "x/lateral",
                        "extra": {"init": {"mode": "?",
                                           "init_combo_text": None}}})
    started = [r for r in rows if r[1] == "Started from"]
    assert len(started) == 1, rows
    assert started[0][2] == PT.PROV_NOT_RECORDED


@pytest.mark.parametrize("mode,words", [
    ("cross_bucket", "from another view's run"),
    ("custom", "a model file you picked"),
    ("cellpose", "a Cellpose built-in"),
    ("?", PT.PROV_NOT_RECORDED),
    ("inherited", "an earlier round, or another run"),
])
def test_every_start_mode_in_words(mode, words):
    by_key = _rows_by_key({"kind": "bootstrap", "name": "m", "path": "p",
                           "extra": {"init": {"mode": mode}}})
    assert by_key["extra.init.mode"][1] == words


def test_a_bare_model_name_is_text_not_a_path():
    by_key = _rows_by_key({"kind": "refined", "name": "b", "path": "x/y",
                           "extra": {"init": {"mode": "pretrained",
                                              "path": "cyto3"}}})
    assert by_key["extra.init.path"][1:] == ("cyto3", P.ROW_TEXT)


@pytest.mark.parametrize("field", ["kind", "backend"])
def test_a_list_where_a_word_belongs_reads_not_recorded(field):
    view = {"kind": "bootstrap", "name": "m", "path": "p", "backend": "x",
            "extra": {"init": {"mode": ["a"]}}}
    view[field] = ["odd"]
    by_key = _rows_by_key(view)                   # never raises
    key = "kind" if field == "kind" else "backend"
    assert by_key[key][1] == PT.PROV_NOT_RECORDED
    assert by_key["extra.init.mode"][1] == PT.PROV_NOT_RECORDED


def test_times_sizes_and_the_device():
    naive = "2026-10-27T05:48:58"
    assert P.local_time(naive) == "2026-10-27 05:48"   # already local
    assert P.local_time(0) is None
    assert P.local_time(None) is None
    by_key = _rows_by_key({
        "kind": "bootstrap", "name": "m", "path": "p",
        "fingerprint": {"size": 52000, "mtime_ns": 0},
        "extra": {"environment": {"device": "cuda:0"}}})
    assert by_key["fingerprint.size"][1] == PT.PROV_SIZE_KB.format(kb="52")
    assert by_key["fingerprint.mtime_ns"][1] == PT.PROV_NOT_RECORDED
    assert by_key["extra.environment.device"][1] == \
        PT.PROV_DEVICE_GPU.format(device="cuda:0")
    big = _rows_by_key({"kind": "bootstrap", "name": "m", "path": "p",
                        "fingerprint": {"size": 26562495}})
    assert big["fingerprint.size"][1] == "26.6 MB"


def test_a_backfilled_record_claims_no_time_and_no_same_model(qapp):
    from qtpy.QtWidgets import QGroupBox, QLabel
    host, dlg = _open(qapp, P.unknown_block(now=STAMP))
    try:
        assert dlg.meta_label.text() == PT.PROV_BACKFILLED
        assert "was not recorded" in PT.PROV_BACKFILLED
        assert _local(STAMP) not in _screen_words(dlg)
        axial = next(g for g in dlg.findChildren(QGroupBox)
                     if g.title() == PT.PROV_VIEW_AXIAL)
        texts = [lb.text() for lb in axial.findChildren(QLabel)]
        assert PT.PROV_SAME_AS_LATERAL not in texts
    finally:
        dlg.close()
        host.deleteLater()
        _pump(qapp)


def test_two_unknown_views_are_not_called_the_same_model(qapp):
    from qtpy.QtWidgets import QGroupBox, QLabel
    unknown = {"kind": "unknown", "name": None, "path": None, "extra": {}}
    host, dlg = _open(qapp, {"schema": 1, "recorded_at": STAMP,
                             "views": {"lateral": dict(unknown),
                                       "axial": dict(unknown)},
                             "notes": ""})
    try:
        axial = next(g for g in dlg.findChildren(QGroupBox)
                     if g.title() == PT.PROV_VIEW_AXIAL)
        assert PT.PROV_SAME_AS_LATERAL not in [
            lb.text() for lb in axial.findChildren(QLabel)]
    finally:
        dlg.close()
        host.deleteLater()
        _pump(qapp)
