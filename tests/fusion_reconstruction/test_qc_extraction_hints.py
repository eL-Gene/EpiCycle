"""The QC Settings dialog's Extraction parameters each carry one dim line
under them saying what they do, in the field column, with the sentence
from the text module (the Features guide quotes it)."""
from __future__ import annotations

import pytest

from napari_epicycle.fusion_reconstruction import _step3_pr_text as T

pytest.importorskip("qtpy")


@pytest.fixture(scope="module")
def app():
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _dialog(app, runs=()):
    from napari_epicycle.fusion_reconstruction.qc_extraction_dialog import (
        QCExtractionDialog,
    )

    d = QCExtractionDialog(None, match_runs=list(runs), match_patch="p")
    d.show()
    for _ in range(3):
        app.processEvents()
    return d


def _x(dlg, w) -> int:
    return w.mapTo(dlg, w.rect().topLeft()).x()


def _y(dlg, w) -> int:
    return w.mapTo(dlg, w.rect().topLeft()).y()


HINTS = (
    ("erosion_hint", "QC_EROSION_HINT", "erosion_iters_sb"),
    ("radius_hint", "QC_RADIUS_HINT", "max_radius_sb"),
    ("exclude_border_hint", "QC_EXCLUDE_BORDER_HINT", "exclude_border_cb"),
    ("invert_z_hint", "QC_INVERT_Z_HINT", "invert_z_cb"),
)


@pytest.mark.parametrize("attr,const,control", HINTS)
def test_each_parameter_has_its_line_under_it_in_the_field_column(
        app, attr, const, control):
    dlg = _dialog(app)
    hint = getattr(dlg, attr)
    ctl = getattr(dlg, control)
    assert hint.text() == getattr(T, const)
    assert hint.wordWrap() and not hint.isHidden()
    # indented to the field column: same left edge as its control, under it
    assert _x(dlg, hint) == _x(dlg, ctl)
    assert _y(dlg, hint) > _y(dlg, ctl)
    dlg.close()


def test_the_compare_with_line_is_indented_like_the_others(app):
    dlg = _dialog(app, [("nuclei", "Nuclei")])
    assert _x(dlg, dlg.match_hint) == _x(dlg, dlg.match_combo)
    assert _x(dlg, dlg.match_hint) == _x(dlg, dlg.erosion_hint)
    dlg.close()


def test_the_sentences_are_plain_and_short():
    for name in ("QC_EROSION_HINT", "QC_RADIUS_HINT",
                 "QC_EXCLUDE_BORDER_HINT", "QC_INVERT_Z_HINT"):
        s = getattr(T, name)
        assert s.endswith(".") and "{" not in s and len(s) < 160


def test_the_border_line_names_every_face_of_the_stack(app):
    """compute_border_cells flags a label on any of the six faces, so
    the line and the box's tooltip must not say top or bottom only."""
    # the PCA never fits on them; the tick only moves the zscore score's
    # median and spread
    assert T.QC_EXCLUDE_BORDER_HINT == (
        "Objects touching any face of the stack never set the PCA; with "
        "this ticked they also stay out of the score's median and spread, "
        "then are scored like the rest.")
    dlg = _dialog(app)
    tip = dlg.exclude_border_cb.toolTip()
    assert "z=0 or z=max" not in tip
    assert "any face" in tip and "never set the PCA" in tip
    dlg.close()


def test_the_clustering_and_map_tooltips_say_what_runs(app):
    """The Cluster button is shown; the metric reaches UMAP and t-SNE only
    (compute_clusters takes none: every algorithm runs euclidean); the map
    times are measured."""
    dlg = _dialog(app)
    assert "currently hidden" not in dlg.auto_cluster_cb.toolTip()
    metric = " ".join(dlg.metric_combo.toolTip().split())
    assert metric.startswith(
        "Used by UMAP and t-SNE; clustering always runs euclidean.")
    for cb in (dlg.compute_umap_cb, dlg.compute_tsne_cb):
        tip = " ".join(cb.toolTip().split())
        assert ("The first run of a session takes about a minute; later "
                "ones about 20 s.") in tip
        assert "30-60" not in tip and "10-30" not in tip
    dlg.close()
