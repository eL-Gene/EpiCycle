"""An odd value said on its feature's row.

``find_odd_values``: a bounded feature is odd outside [-0.5, 2]; any other
feature when its robust z on the feature's rescale is beyond 20 (MAD 0:
none; NaN skipped).  The Workbench measures it beside the profiles (one
[WB-PERF] line) over the active labels, fills ``odd_values`` = {feature:
(count, labels[:3])} and tags the name: an amber " · n odd values" after it
(a long name loses its middle, never the tag), the value, the middle half
and the two ways on in its tooltip.  A rescale change on any path measures
the changed features again.
"""
from __future__ import annotations

import numpy as np
import pytest

from napari_epicycle.segmentation import _workbench_text as T
from napari_epicycle.segmentation.analysis_widget import ODD_TAG_ROLE
from napari_epicycle.segmentation.feature_stats import find_odd_values

from ._wb_features_tab import close, dock, feature_rows, pump, table


def _plain(tip: str) -> str:
    """A rich tooltip's words on one line (its breaks as spaces)."""
    import html
    import re

    text = re.sub(r"<br\s*/?>", " ", tip)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", text)).split())


def test_one_broken_fit_among_small_values_is_tagged():
    rng = np.random.RandomState(0)
    v = rng.uniform(0.2, 1.06, size=500)
    v[123] = 1.7e7
    assert find_odd_values(v, "some_ratio", "auto") == (1, [123])


def test_a_uniform_feature_tags_none():
    v = np.random.RandomState(1).uniform(0, 1, size=500)
    assert find_odd_values(v, "x", "auto") == (0, [])


def test_mad_zero_tags_none_and_nan_is_skipped():
    v = np.ones(200)
    v[5] = 1e9
    assert find_odd_values(v, "x", "raw") == (0, [])
    w = np.random.RandomState(2).normal(10, 1, size=200)
    w[:20] = np.nan
    assert find_odd_values(w, "x", "raw") == (0, [])


def test_a_bounded_feature_is_odd_outside_minus_half_to_two():
    v = np.random.RandomState(3).uniform(0.5, 1.0, size=300)
    v[[4, 9]] = [1.5, -0.4]               # inside the band: not odd
    v[[5, 6]] = [2.0, -0.5]               # the band's own ends: not odd
    assert find_odd_values(v, "ellipsoid_solidity") == (0, [])
    v[[10, 20, 30, 40]] = [1.7e7, 2.5, -0.6, 3e3]
    n, pos = find_odd_values(v, "ellipsoid_solidity")
    assert n == 4 and pos == [10, 40, 20]


def test_inertia_elongation_near_1e8_is_tagged():
    rng = np.random.RandomState(4)
    v = rng.lognormal(0.7, 0.3, size=2000)
    v[77] = 1.0e8
    n, pos = find_odd_values(v, "inertia_elongation", "auto")
    assert n == 1 and pos == [77]


def test_merged_cells_and_crowded_cells_are_not_odd():
    rng = np.random.RandomState(5)
    area = rng.lognormal(9.0, 0.4, size=3000)
    area[:15] *= 10                       # merges: ten times a cell
    assert find_odd_values(area, "area", "auto")[0] == 0
    nb = rng.poisson(12, size=3000).astype(float)
    nb[:5] = 36                           # labels with 36 neighbours
    assert find_odd_values(nb, "neighbor_count", "auto")[0] == 0


def test_the_robust_z_is_on_the_rescale_it_is_given():
    rng = np.random.RandomState(6)
    v = rng.lognormal(0, 1, size=1000)
    v[3] = 1e6
    assert find_odd_values(v, "x", "raw")[0] >= 1
    assert find_odd_values(v, "x", "rank")[0] == 0


# -- on the dock ------------------------------------------------------------

@pytest.fixture
def spiked():
    df = table(n=300)
    df["inertia_elongation"] = np.random.RandomState(7).lognormal(
        0.7, 0.3, size=300)
    df.loc[41, "inertia_elongation"] = 1.0e8        # label 42
    return df


def test_the_dock_fills_odd_values_and_says_how_long_it_took(spiked, capsys):
    w = dock(spiked)
    try:
        out = capsys.readouterr().out
        assert "[WB-PERF] odd values:" in out
        assert w.odd_values["inertia_elongation"] == (1, [42])
        assert "area" not in w.odd_values
    finally:
        close(w)


def test_the_name_carries_the_amber_tag_and_its_tooltip(spiked):
    w = dock(spiked)
    try:
        row = feature_rows(w)["inertia_elongation"]
        item = w.feature_table.item(row, w.COL_NAME)
        assert item.text() == "  inertia_elongation"
        assert item.data(ODD_TAG_ROLE) == T.ODD_TAG_ONE == " · 1 odd value"
        tip = _plain(item.toolTip())
        assert "inertia_elongation is 100,000,000 for label 42" in tip
        assert "e+" not in tip
        assert "middle half of objects is" in tip and "not a real object" in tip
        assert "tick “at ±” on the Clip extremes row" in tip
        assert "then press Compute PCA again" in tip and "label 42" in tip
        other = w.feature_table.item(feature_rows(w)["area"], w.COL_NAME)
        assert other.data(ODD_TAG_ROLE) is None
    finally:
        close(w)


def test_a_long_name_loses_its_middle_never_the_tag(spiked):
    from qtpy.QtWidgets import QStyleOptionViewItem

    from napari_epicycle.segmentation.analysis_widget import _NameDelegate

    w = dock(spiked)
    try:
        t = w.feature_table
        row = feature_rows(w)["inertia_elongation"]
        index = t.model().index(row, w.COL_NAME)
        opt = QStyleOptionViewItem()
        opt.initFrom(t)
        w._name_delegate.initStyleOption(opt, index)
        opt.rect = t.visualRect(index)
        fm = opt.fontMetrics
        tag = index.data(ODD_TAG_ROLE)
        name = "  a_very_long_membrane_boundary_interior_ratio_name"
        opt.rect.setWidth(fm.horizontalAdvance(name) // 2
                          + fm.horizontalAdvance(tag))
        shown, x, rect = _NameDelegate.layout(opt, name, tag)
        assert shown != name and "…" in shown
        assert x + fm.horizontalAdvance(tag) <= rect.right() + 1
        wide = t.visualRect(index)
        opt.rect = wide.adjusted(0, 0, 4 * fm.horizontalAdvance(name), 0)
        shown, _x, _r = _NameDelegate.layout(opt, "  area", tag)
        assert shown == "  area"
    finally:
        close(w)


def test_a_removed_label_is_not_tagged(spiked):
    spiked["label_status"] = "active"
    spiked.loc[41, "label_status"] = "deleted"
    w = dock(spiked)
    try:
        assert "inertia_elongation" not in w.odd_values
        item = w.feature_table.item(feature_rows(w)["inertia_elongation"],
                                    w.COL_NAME)
        assert item.data(ODD_TAG_ROLE) is None
    finally:
        close(w)


def test_the_tip_names_the_segmentation_s_kind(spiked):
    w = dock(spiked)
    try:
        w.set_kind_word("nuclei")
        tip = w._odd_tip("inertia_elongation")
        assert "middle half of nuclei is" in tip
        assert "not a real nucleus" in tip
    finally:
        close(w)


def test_two_odd_values_say_the_plural(spiked):
    spiked.loc[10, "inertia_elongation"] = 5.0e7        # label 11
    w = dock(spiked)
    try:
        item = w.feature_table.item(feature_rows(w)["inertia_elongation"],
                                    w.COL_NAME)
        assert item.data(ODD_TAG_ROLE) == " · 2 odd values"
        assert "the farthest are labels 42, 11." in _plain(item.toolTip())
    finally:
        close(w)


def test_the_odd_tooltip_wraps_in_short_lines(spiked):
    """Rich text broken into lines of at most 60 characters (a plain tip
    is drawn on one line as wide as the screen); its numbers have
    thousands separators, never an exponent."""
    import re

    spiked.loc[41, "inertia_elongation"] = 17_436_134.0
    w = dock(spiked)
    try:
        item = w.feature_table.item(feature_rows(w)["inertia_elongation"],
                                    w.COL_NAME)
        tip = item.toolTip()
        assert tip.startswith("<qt>") and tip.endswith("</qt>")
        lines = re.split(r"<br\s*/?>", re.sub(r"</?(qt|p)[^>]*>", "", tip))
        assert len(lines) > 3
        assert max(len(ln) for ln in lines) <= 60
        assert "17,436,134" in _plain(tip)
        assert "e+" not in tip and "2e7" not in tip
    finally:
        close(w)


def _tag(w, feat):
    return w.feature_table.item(feature_rows(w)[feat],
                                w.COL_NAME).data(ODD_TAG_ROLE)


def test_a_rescale_change_measures_the_tag_again(spiked, capsys):
    w = dock(spiked)
    try:
        feat = "inertia_elongation"
        assert _tag(w, feat)
        capsys.readouterr()
        w._on_transform_changed(feat, feature_rows(w)[feat], "rank")
        assert feat not in w.odd_values and _tag(w, feat) is None
        assert "[WB-PERF] odd values again: 1 features" in \
            capsys.readouterr().out
        w._on_transform_changed(feat, feature_rows(w)[feat], "auto")
        assert w.odd_values[feat] == (1, [42]) and _tag(w, feat)
        w.restore_transforms({feat: "rank"})
        assert _tag(w, feat) is None
        w._auto_transform_all()
        assert _tag(w, feat)
    finally:
        close(w)


# -- the tooltip's numbers line and the label's size ------------------------

def test_the_tip_has_the_numbers_line(spiked):
    spiked.loc[5, "inertia_elongation"] = np.nan
    w = dock(spiked)
    try:
        vals = spiked["inertia_elongation"].to_numpy(float)
        fin = vals[np.isfinite(vals)]
        med, q1, q3 = np.percentile(fin, [50, 25, 75])
        fmt = T.format_number
        want = T.ODD_TIP_NUMBERS.format(
            median=fmt(med), q1=fmt(q1), q3=fmt(q3),
            measured="299 objects", missing="1")
        assert want.startswith("median ") and "299 objects, 1 missing" in want
        item = w.feature_table.item(feature_rows(w)["inertia_elongation"],
                                    w.COL_NAME)
        tip = _plain(item.toolTip())
        assert want in tip
        # under the name and its description, before the value's sentence
        assert tip.index(want) < tip.index("inertia_elongation is ")
        w.set_kind_word("nuclei")
        assert "299 nuclei, 1 missing" in w._odd_numbers("inertia_elongation")
    finally:
        close(w)


def test_the_tip_says_the_labels_size(spiked):
    spiked["area"] = 500.0
    spiked.loc[41, "area"] = 19.0
    w = dock(spiked)
    try:
        tip = w._odd_tip("inertia_elongation")
        assert T.ODD_TIP_SIZE.format(id=42, size="19", thin="") in tip
        w.set_units("voxels", "voxels")
        assert "Label 42 is 19 voxels." in w._odd_tip("inertia_elongation")
    finally:
        close(w)


def test_a_flat_label_is_one_voxel_thin(spiked):
    spiked["area"] = 500.0
    spiked.loc[41, "area"] = 19.0
    spiked["axis_minor_length"] = 3.0
    spiked.loc[41, "axis_minor_length"] = 0.0
    w = dock(spiked)
    try:
        w.set_units("voxels", "voxels")
        assert "Label 42 is 19 voxels, one voxel thin." in \
            w._odd_tip("inertia_elongation")
        assert T.ODD_TIP_THIN == ", one voxel thin"
    finally:
        close(w)


def test_no_size_column_no_size(spiked):
    w = dock(spiked.drop(columns=["area"]))
    try:
        tip = w._odd_tip("inertia_elongation")
        assert tip and "Label 42 is" not in tip
    finally:
        close(w)


# -- the Map tab's line: the stretch only when the map does stretch ---------

def _pca(w, scores):
    w._pca_result = {"projected": np.asarray(scores, float),
                     "loadings": np.zeros((2, 1)),
                     "explained_variance_ratio": np.array([0.5, 0.3]),
                     "feature_names": ["area"]}


def _map_line(w):
    from qtpy.QtGui import QTextDocument

    doc = QTextDocument()
    doc.setHtml(w._odd_map_label.text())
    return doc.toPlainText()


def test_the_map_line_says_stretch_only_for_an_extreme_score(spiked):
    w = dock(spiked)
    try:
        # the line names the ticked feature with the most odd values:
        # only this one is ticked
        w._selected_features = {"inertia_elongation"}
        rng = np.random.RandomState(1)
        scores = rng.normal(size=(300, 2))
        link = T.ODD_MAP_LINK.format(id=42)
        # no PCA: nothing claimed
        w._pca_result = None
        w._refresh_odd_map_line()
        assert _map_line(w) == T.ODD_MAP_ONE.format(
            feat="inertia_elongation", stretch="", link=link)
        assert "stretches" not in _map_line(w)
        # label 42's scores in the crowd: still nothing claimed
        scores[41] = [0.1, -0.2]
        _pca(w, scores)
        w._refresh_odd_map_line()
        assert "stretches" not in _map_line(w)
        # far out on PC 2: the map does stretch to it
        scores[41] = [0.1, 40.0]
        _pca(w, scores)
        w._refresh_odd_map_line()
        assert _map_line(w) == T.ODD_MAP_ONE.format(
            feat="inertia_elongation", stretch=T.ODD_MAP_STRETCH_ONE,
            link=link)
        # scores not row-aligned with the table: nothing claimed
        _pca(w, scores[:100])
        w._refresh_odd_map_line()
        assert "stretches" not in _map_line(w)
    finally:
        close(w)


def test_the_stretch_rule_is_five_robust_deviations(spiked):
    w = dock(spiked)
    try:
        scores = np.zeros((300, 2))
        scores[:, 0] = np.linspace(-1, 1, 300)
        mad = np.median(np.abs(scores[:, 0] - np.median(scores[:, 0])))
        sd = 1.4826 * mad
        scores[41, 0] = 4.9 * sd
        _pca(w, scores)
        assert not w._map_stretches_to([42])
        scores[41, 0] = 5.1 * sd
        _pca(w, scores)
        assert w._map_stretches_to([42])
        assert w.ODD_MAP_STRETCH_Z == 5.0
    finally:
        close(w)


def test_a_new_pca_says_the_line_again(spiked):
    w = dock(spiked)
    try:
        w._selected_features = {"inertia_elongation"}
        w._refresh_odd_map_line()
        assert "inertia_elongation" in _map_line(w)
        assert "stretches" not in _map_line(w)
        scores = np.random.RandomState(2).normal(size=(300, 2))
        scores[41, 0] = 60.0
        res = {"projected": scores, "loadings": np.zeros((2, 1)),
               "explained_variance_ratio": np.array([0.5, 0.3]),
               "feature_names": ["area"]}
        w.show_pca_result(res)
        assert T.ODD_MAP_STRETCH_ONE in _map_line(w)
        w.clear_map_results()
        assert "stretches" not in _map_line(w)
    finally:
        close(w)


def test_the_plural_stretch_words():
    assert T.ODD_MAP.format(feat="f", n="3", stretch=T.ODD_MAP_STRETCH,
                            link="L").startswith(
        "f has 3 odd values, and the map stretches to fit them. Tick")
    assert T.ODD_MAP.format(feat="f", n="3", stretch="", link="L"
                            ).startswith("f has 3 odd values. Tick")
