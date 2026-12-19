"""The Map tab's layout and its odd-value line.

Each Compute button sits under its own form, in the right half of its row
(BUSY_ONE in the PCA row's left half); a 1 px rule between the PCA, UMAP
and t-SNE sections; every control kept with its words.  The amber line
under the PCA form names a TICKED feature with an odd value and links its
label, which selects the cell through the controller.
"""
from __future__ import annotations

import os

import pytest

from napari_epicycle.segmentation import _workbench_text as T

_APP = []


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication

    a = QApplication.instance() or QApplication([])
    _APP.append(a)
    return a


@pytest.fixture
def wb(app):
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    w = AnalysisControlsWidget()
    w.resize(578, 900)
    w.show()
    w._tabs.setCurrentIndex(w._tabs.indexOf(w._map_scroll))
    for _ in range(3):
        app.processEvents()
    yield w
    w.hide()
    w.deleteLater()


def _page_items(wb):
    lay = wb._map_scroll.widget().layout()
    return [lay.itemAt(i) for i in range(lay.count())]


def test_each_compute_sits_under_its_own_form(wb):
    from qtpy.QtWidgets import QFrame

    items = _page_items(wb)
    widgets = [it.widget() for it in items]
    rows = [wb._pca_btn_row, wb._umap_btn_row, wb._tsne_btn_row]
    for row, btn in zip(rows, (wb.compute_pca_btn, wb.compute_umap_btn,
                               wb.compute_tsne_btn)):
        assert btn.parent() is row
    i_pca, i_umap, i_tsne = (widgets.index(r) for r in rows)
    assert i_pca < i_umap < i_tsne
    # a form (a grid) right above the UMAP and t-SNE buttons
    assert items[i_umap - 1].layout() is not None
    assert items[i_tsne - 1].layout() is not None
    rules = [w for w in widgets
             if isinstance(w, QFrame) and w.frameShape() == QFrame.HLine]
    assert len(rules) == 2
    r1, r2 = (widgets.index(r) for r in rules)
    assert i_pca < r1 < i_umap < r2 < i_tsne
    assert all(r.height() == 1 for r in rules)


def test_the_buttons_are_half_width_and_right_aligned(wb, app):
    for row, btn in ((wb._pca_btn_row, wb.compute_pca_btn),
                     (wb._umap_btn_row, wb.compute_umap_btn),
                     (wb._tsne_btn_row, wb.compute_tsne_btn)):
        w = row.width()
        assert abs(btn.width() - (w - 10) / 2) <= 2, (btn.width(), w)
        assert abs(btn.geometry().right() - (w - 1)) <= 1


def test_busy_one_sits_beside_the_pca_button(wb, app):
    wb.set_map_running("UMAP")
    app.processEvents()
    lab = wb._map_why_label
    assert lab.text() == T.BUSY_ONE.format(map="UMAP")
    assert not lab.isHidden()
    assert wb._pca_btn_row.isAncestorOf(lab)
    assert not wb.compute_pca_btn.isEnabled()
    wb.set_map_running(None)
    assert lab.isHidden() and wb.compute_pca_btn.isEnabled()
    # the button keeps its half with the line gone
    app.processEvents()
    assert wb.compute_pca_btn.width() < wb._pca_btn_row.width() * 0.6


def test_the_result_lines_sit_right_under_compute_pca(wb):
    """The error, stale, maps-old and status lines speak of the PCA: they
    sit right under its Compute row, before the first rule."""
    from qtpy.QtWidgets import QFrame

    widgets = [it.widget() for it in _page_items(wb)]
    i_pca = widgets.index(wb._pca_btn_row)
    lines = [wb._map_error_label, wb._pca_stale_label, wb._maps_old_label,
             wb.status_label]
    at = [widgets.index(x) for x in lines]
    assert at == list(range(i_pca + 1, i_pca + 1 + len(lines)))
    first_rule = min(i for i, w in enumerate(widgets)
                     if isinstance(w, QFrame) and w.frameShape() == QFrame.HLine)
    assert max(at) < widgets.index(wb._odd_map_label) < first_rule


def test_every_compute_keeps_its_words(wb):
    assert wb.compute_pca_btn.text() == T.COMPUTE_PCA_BTN
    assert wb.compute_umap_btn.text() == "Compute UMAP"
    assert wb.compute_tsne_btn.text() == "Compute t-SNE"


# ── the odd-value line ──

def _ticked(wb, feats):
    wb._feature_names = list(feats) + ["other"]
    wb._selected_features = set(feats)


def test_hidden_with_no_odd_value(wb):
    assert wb._odd_map_label.isHidden()


def test_a_ticked_odd_feature_is_said_with_its_label_link(wb):
    _ticked(wb, ["ellipsoid_solidity"])
    wb.odd_values = {"ellipsoid_solidity": (1, [412])}
    lab = wb._odd_map_label
    assert not lab.isHidden()
    link = T.ODD_MAP_LINK.format(id=412)
    plain = T.ODD_MAP_ONE.format(feat="ellipsoid_solidity", stretch="",
                                 link=link)
    text = lab.text()
    # the whole "Select label 412" is the link
    assert f'href="select://412" style="color:#d4a843;">{link}</a>' in text
    from qtpy.QtGui import QTextDocument
    doc = QTextDocument()
    doc.setHtml(text)
    assert doc.toPlainText() == plain
    # several: the plural, the first label linked
    wb.odd_values = {"ellipsoid_solidity": (3, [412, 9, 10])}
    doc.setHtml(lab.text())
    assert doc.toPlainText() == T.ODD_MAP.format(
        feat="ellipsoid_solidity", n="3", stretch="", link=link)


def test_the_remedy_names_the_clip_row_as_it_is_on_screen(wb):
    """The amber line's remedy quotes the Clip extremes row: its label,
    its tick's word and the spin box's default."""
    assert ">Clip extremes<" in wb._lab_clip.text()
    word = wb._winsorize_cb.text()
    default = wb._winsorize_spin.value()
    for tpl in (T.ODD_MAP, T.ODD_MAP_ONE):
        assert "Clip extremes" in tpl
        assert f"“{word}”" in tpl
        assert f"{default:g} by default" in tpl


def test_an_unticked_odd_feature_says_nothing(wb):
    _ticked(wb, ["area"])
    wb.odd_values = {"ellipsoid_solidity": (1, [412])}
    assert wb._odd_map_label.isHidden()


def test_ticking_follows(wb):
    _ticked(wb, ["area"])
    wb._feature_names.append("ellipsoid_solidity")
    wb.odd_values = {"ellipsoid_solidity": (2, [412, 9])}
    assert wb._odd_map_label.isHidden()
    wb._selected_features.add("ellipsoid_solidity")
    wb.feature_ticks_changed.emit()
    assert not wb._odd_map_label.isHidden()
    wb._selected_features.discard("ellipsoid_solidity")
    wb.feature_ticks_changed.emit()
    assert wb._odd_map_label.isHidden()


def test_the_link_selects_through_the_controller(tmp_path):
    from ._workbench_ctrl import pump, table, wired

    c, w = wired(tmp_path, table(n=30))
    c._step4_active = True
    c._wb_connect_cells(w)
    feat = w.get_selected_features()[0]
    w.odd_values = {feat: (1, [17])}
    assert not w._odd_map_label.isHidden()
    w._odd_map_label.linkActivated.emit("select://17")
    assert c._selected_label_ids == [17]
    assert w.qc_selection_label.text() == T.SEL_ONE.format(id=17)
    assert w.qc_plot_widget.selected_label_ids() == [17]
    c._stop_cells_ranking(wait=True)
    w.deleteLater()
    pump()
