"""What sets a selection apart, Qt-free.

Cliff's delta from midranks (ties count half), the medians on both sides,
features with fewer than ten values on either side left out, position and
bookkeeping columns never compared; the cells nearest
the selection's centre in the PCA scores (typical) and the unselected ones
nearest it (similar); the card's "stand out" words; the centroid columns
Go to reads.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from napari_epicycle.segmentation import _workbench_text as T
from napari_epicycle.segmentation._workbench_rank import (
    STANDS_OUT_MIN_DELTA,
    centroid_columns,
    cliffs_delta,
    compared_rows,
    lasso_note,
    rank_differences,
    rankable,
    run_ranking,
    short_name,
    stands_out_sentence,
    typical_and_similar,
)


def _brute_delta(a, b):
    gt = sum(1 for x in a for y in b if x > y)
    lt = sum(1 for x in a for y in b if x < y)
    return (gt - lt) / (len(a) * len(b))


def test_cliffs_delta_matches_the_pair_count_with_ties():
    rng = np.random.RandomState(1)
    a = rng.randint(0, 6, size=23).astype(float)
    b = rng.randint(0, 6, size=31).astype(float)
    assert cliffs_delta(a, b) == pytest.approx(_brute_delta(a, b))


def test_cliffs_delta_extremes_and_a_constant_feature():
    assert cliffs_delta(np.array([5.0, 6.0]), np.array([1.0, 2.0])) == 1.0
    assert cliffs_delta(np.array([1.0, 2.0]), np.array([5.0, 6.0])) == -1.0
    assert cliffs_delta(np.full(12, 3.0), np.full(40, 3.0)) == 0.0


def _frame(n=400, seed=0):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "label": np.arange(1, n + 1),
        "area": rng.normal(100, 10, n),
        "flat": np.full(n, 2.0),
        "noise": rng.normal(0, 1, n),
        "smaller": rng.normal(50, 5, n),
    })
    sel = np.zeros(n, bool)
    sel[:40] = True
    df.loc[sel, "area"] += 60          # the selection is much larger
    df.loc[sel, "smaller"] -= 12       # and a bit smaller here
    return df, sel


def test_the_shifted_feature_ranks_first_with_its_sign():
    df, sel = _frame()
    rows = rank_differences(df, sel, ["noise", "flat", "smaller", "area"])
    names = [r[0] for r in rows]
    assert names[0] == "area" and rows[0][1] > 0.9
    assert names[1] == "smaller" and rows[1][1] < -0.5
    # sorted by |delta|
    assert [abs(r[1]) for r in rows] == sorted(
        (abs(r[1]) for r in rows), reverse=True)
    feat, delta, med_in, med_out, n_in, n_out = rows[0]
    assert med_in == pytest.approx(np.median(df.loc[sel, "area"]))
    assert med_out == pytest.approx(np.median(df.loc[~sel, "area"]))
    assert (n_in, n_out) == (40, 360)
    flat = [r for r in rows if r[0] == "flat"][0]
    assert flat[1] == 0.0


def test_a_feature_with_fewer_than_ten_measured_selected_is_left_out():
    df, sel = _frame()
    df.loc[np.where(sel)[0][:31], "area"] = np.nan    # 9 left
    names = [r[0] for r in rank_differences(df, sel, ["area", "smaller"])]
    assert "area" not in names and "smaller" in names


def test_at_most_twelve_rows():
    rng = np.random.RandomState(2)
    df = pd.DataFrame({f"f{i:02d}": rng.rand(100) for i in range(20)})
    sel = np.zeros(100, bool)
    sel[:30] = True
    assert len(rank_differences(df, sel, list(df.columns))) == 12


def test_a_cancel_stops_early():
    df, sel = _frame()
    assert rank_differences(df, sel, ["area", "smaller"],
                            cancelled=lambda: True) == []


def test_compared_rows_leave_out_border_and_removed_cells():
    df = pd.DataFrame({
        "label": [1, 2, 3, 4, 5],
        "is_border_cell": [False, True, False, False, False],
        "label_status": ["active", "active", "deleted", "active", None],
    })
    mask = compared_rows(df)
    assert mask.tolist() == [True, False, False, True, True]
    assert compared_rows(pd.DataFrame({"label": [1, 2]})).tolist() == [
        True, True]


def test_typical_and_similar_on_a_2d_pca():
    # selection: a ring around (0, 0) with five cells right at the centre;
    # unselected: a far cloud plus five cells just off the centre
    labels, scores, sel = [], [], []
    lid = 1
    for ang in np.linspace(0, 2 * np.pi, 20, endpoint=False):
        labels.append(lid); scores.append([3 * np.cos(ang), 3 * np.sin(ang)])
        sel.append(lid); lid += 1
    centre = []
    for d in (0.01, 0.02, 0.03, 0.04, 0.05):
        labels.append(lid); scores.append([d, 0.0]); sel.append(lid)
        centre.append(lid); lid += 1
    near = []
    for d in (0.5, 0.6, 0.7, 0.8, 0.9):
        labels.append(lid); scores.append([0.0, d]); near.append(lid)
        lid += 1
    for _ in range(30):
        labels.append(lid); scores.append([50.0, 50.0]); lid += 1
    typ, sim = typical_and_similar(np.array(scores), np.array(labels),
                                   set(sel), k=5)
    assert sorted(typ) == centre
    assert sorted(sim) == near
    assert set(typ) <= set(sel) and not set(sim) & set(sel)


def test_typical_and_similar_skip_rows_without_scores():
    scores = np.array([[0.0, 0.0], [np.nan, 0.0], [1.0, 1.0], [5.0, 5.0]])
    typ, sim = typical_and_similar(scores, np.array([1, 2, 3, 4]), {1, 2},
                                   k=10)
    assert typ == [1]
    assert sim == [3, 4]


def test_centroid_columns():
    assert centroid_columns(["centroid-0", "centroid-1", "centroid-2",
                             "area"]) == ["centroid-0", "centroid-1",
                                          "centroid-2"]
    assert centroid_columns(["centroid_z_vox", "centroid_y_vox",
                             "centroid_x_vox"]) == [
        "centroid_z_vox", "centroid_y_vox", "centroid_x_vox"]
    assert centroid_columns(["centroid-0", "centroid-1"]) is None
    assert centroid_columns(["area"]) is None


def _rows(*pairs):
    return [(f, d, 1.0, 1.0, 10, 10) for f, d in pairs]


def test_the_card_words_for_three_known_deltas():
    got = stands_out_sentence(
        "1,204", _rows(("area", 0.81), ("solidity", -0.62),
                       ("sphericity", 0.55), ("noise", 0.2)))
    assert got == T.LASSO_STANDS_OUT.format(
        count="1,204", note="",
        what="a higher area and sphericity, a lower solidity")


def test_the_card_words_for_one_direction_and_three_names():
    got = stands_out_sentence(
        "50", _rows(("a", -0.9), ("b", -0.8), ("c", -0.7), ("d", -0.6)))
    assert got == T.LASSO_STANDS_OUT.format(count="50", note="",
                                            what="a lower a, b and c")


def test_fewer_names_when_fewer_reach_the_threshold():
    got = stands_out_sentence(
        "50", _rows(("a", 0.5), ("b", STANDS_OUT_MIN_DELTA - 0.01)))
    assert got == T.LASSO_STANDS_OUT.format(count="50", note="",
                                            what="a higher a")


def test_nothing_stands_out_below_a_medium_effect():
    assert STANDS_OUT_MIN_DELTA == pytest.approx(0.47)
    assert stands_out_sentence("50", _rows(("a", 0.3), ("b", -0.46))) == ""
    assert stands_out_sentence("50", []) == ""


def test_a_feature_with_fewer_than_ten_others_is_left_out():
    """Both sides need ten values: one measured other would give ±1."""
    df, sel = _frame()
    others = np.where(~sel)[0]
    df.loc[others[9:], "area"] = np.nan              # 9 others left
    names = [r[0] for r in rank_differences(df, sel, ["area", "smaller"])]
    assert "area" not in names and "smaller" in names


def test_position_and_bookkeeping_columns_are_never_compared():
    keep = rankable(["centroid-0", "centroid-1", "centroid_z_vox",
                     "centroid_y_um", "volume_vox", "volume_um3", "bbox_z0",
                     "bbox-3", "label", "label_status", "match_id",
                     "match_score", "qc_tier", "cluster_id",
                     "is_border_cell", "sphericity", "volume"])
    assert keep == ["sphericity", "volume"]
    # a lasso of one region: its position would "stand out" first
    df, sel = _frame()
    df["centroid-1"] = np.where(sel, 0.0, 100.0)
    res = run_ranking({"frame": df, "selected": list(df.loc[sel, "label"]),
                       "features": ["centroid-1", "area"], "ticked": []})
    assert [r[0] for r in res["rows"]] == ["area"]
    assert res["selected"] == [int(i) for i in df.loc[sel, "label"]]


def test_long_names_are_shortened_in_the_middle():
    long = "contact_weighted_neighbor_size_ratio"
    short = short_name(long)
    assert len(short) == 22 and "…" in short
    assert short.startswith("contact_we") and short.endswith("size_ratio")
    assert short_name("area") == "area"
    got = stands_out_sentence("50", _rows((long, 0.9)))
    assert long not in got and short in got


def test_the_card_line_names_only_what_fits():
    """Fitted to one line: whole names while they fit, the last one named
    cut with "…", never fewer than one name; "More…" always kept."""
    rows = _rows(("nearest_neighbor_distance", 0.9),
                 ("mid_axis_y", -0.8), ("max_contact_fraction", -0.7))
    full = stands_out_sentence("50", rows, fits=lambda s: True)
    assert "nearest_neighbor_distance" in full and "…" not in full[:-5]
    for limit in (len(full) - 1, len(full) - 12, 60, 50):
        got = stands_out_sentence("50", rows, fits=lambda s: len(s) <= limit)
        assert len(got) <= limit, (limit, got)
        assert got.endswith(T.STANDS_MORE)
        assert "a higher near" in got
    # two whole names, the third cut
    cut = stands_out_sentence("50", rows,
                              fits=lambda s: len(s) <= len(full) - 6)
    assert "mid_axis_y" in cut and "max_contact" in cut
    assert "max_contact_fraction" not in cut and cut.count("…") == 2
    # nothing fits: the one name keeps one letter
    tiny = stands_out_sentence("50", rows, fits=lambda s: False)
    assert tiny == T.LASSO_STANDS_OUT.format(count="50", note="",
                                             what="a higher n…")


def test_the_lasso_line_keeps_what_it_added():
    assert lasso_note("Lasso: 50 cells (10 added).") == " (10 added)"
    assert lasso_note("Lasso: 50 cells.") == ""
    got = stands_out_sentence(T.kind_count(50, "nuclei"),
                              _rows(("area", 0.9)), note=" (10 removed)")
    assert got == T.LASSO_STANDS_OUT.format(
        count="50 nuclei", note=" (10 removed)", what="a higher area")


def test_the_kind_word_has_its_one_form():
    assert T.kind_count(1, "cells") == "1 cell"
    assert T.kind_count(1, "nuclei") == "1 nucleus"
    assert T.kind_count(2, "nuclei") == "2 nuclei"
    assert T.kind_count(1234, "cells") == "1,234 cells"
    assert T.kind_count(1, "spheroids") == "1 spheroid"
