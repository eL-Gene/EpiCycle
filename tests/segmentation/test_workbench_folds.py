"""Fold all · Open all above the feature table, and the folds kept with
the maps (``ui_state["collapsed_groups"]``, additive: a file without the
key keeps the folds the dock holds)."""
from __future__ import annotations

import numpy as np
import pytest

from napari_epicycle.segmentation import _workbench_text as T

from ._wb_features_tab import close, dock, feature_rows, shown_features
from ._workbench_ctrl import pump, wired


@pytest.fixture
def wb():
    w = dock()
    yield w
    close(w)


def test_the_links_say_fold_all_and_open_all(wb):
    from qtpy.QtGui import QTextDocument

    doc = QTextDocument()
    doc.setHtml(wb.fold_links_label.text())
    assert doc.toPlainText() == T.FOLD_LINKS == "Fold all · Open all"


def test_fold_all_folds_every_group_and_open_all_opens_them(wb):
    t = wb.feature_table
    ticks = wb.get_selected_features()
    wb.fold_links_label.linkActivated.emit("fold://")
    assert wb._collapsed == set(wb._category_rows)
    assert shown_features(wb) == set()
    for cat, (row, _n) in wb._category_header_rows.items():
        assert not t.isRowHidden(row)
        assert t.item(row, wb.COL_CHECK).text().startswith("▸ ")
    wb.fold_links_label.linkActivated.emit("open://")
    assert wb._collapsed == set()
    assert shown_features(wb) == set(feature_rows(wb))
    assert wb.get_selected_features() == ticks


def test_restore_collapsed_ignores_a_name_the_table_lacks(wb):
    wb.restore_collapsed(["Morphology", "No such group"])
    assert wb._collapsed == {"Morphology"}
    assert wb.collapsed_groups() == ["Morphology"]
    assert all(wb.feature_table.isRowHidden(r)
               for r in wb._category_rows["Morphology"])
    wb.restore_collapsed(None)            # nothing saved: keep what is held
    assert wb._collapsed == {"Morphology"}


@pytest.fixture
def cw(tmp_path):
    c, w = wired(tmp_path)
    yield c, w
    w.deleteLater()
    pump()


def _save_and_read(c):
    from napari_epicycle.fusion_reconstruction.qc_features import (
        load_eda_state,
    )

    c._last_pca_projected = np.zeros((len(c._qc_features_df), 2))
    c._analysis_widget.qc_plot_widget._umap_cache = np.zeros(
        (len(c._qc_features_df), 2))
    c._save_eda_state()
    got = load_eda_state(c._eda_dir(), c._current_stack_name,
                         df=c._qc_features_df)
    assert got is not None
    return got


def test_a_save_and_load_bring_the_folds_back(cw):
    c, w = cw
    cats = sorted(w._category_rows)
    assert len(cats) >= 2
    w.restore_collapsed(cats[:2])
    got = _save_and_read(c)
    assert got["ui_state"]["collapsed_groups"] == cats[:2]
    w.open_all()
    c._cached_eda_state = got
    c._inject_or_compute_eda()
    assert w._collapsed == set(cats[:2])


def test_a_file_without_the_key_keeps_the_folds_held(cw):
    c, w = cw
    cats = sorted(w._category_rows)
    got = _save_and_read(c)
    got["ui_state"].pop("collapsed_groups", None)
    w.restore_collapsed(cats[:1])
    c._cached_eda_state = got
    c._inject_or_compute_eda()
    assert w._collapsed == set(cats[:1])


def test_a_save_writes_only_the_groups_this_table_has(wb):
    wb._collapsed = {"Morphology", "A group of an older stack"}
    assert wb.collapsed_groups() == ["Morphology"]
