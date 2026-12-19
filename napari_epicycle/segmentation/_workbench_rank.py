"""What sets a Workbench selection apart -- pure, Qt-free.

The Cells tab compares the selected cells with every other compared cell,
one feature at a time, by Cliff's delta: the share of (selected, other)
pairs where the selected value is higher, minus the share where it is
lower.  It is computed from midranks (``scipy.stats.rankdata``), so ties
count half and a constant feature gives 0; no p-values, an effect size
only.  The rows compared are the active cells (not removed) off the
border; a feature is compared only with at least ten finite values on each
side.  Where a cell is (centroids, boxes) and the table's bookkeeping
columns are not features and are never compared.

Also here: the cells nearest the selection's centre in the stored PCA
scores (Typical: selected ones; Similar: unselected ones), the card's
"they stand out by ..." words, the centroid columns Go to reads, and the
whole job the Cells tab's worker runs (:func:`run_ranking`).
"""
from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from napari_epicycle.segmentation import _workbench_text as T

#: A feature is compared only with this many finite values on EACH side
#: (the selected and the others).
MIN_SELECTED = 10
#: The comparison table's most rows.
TOP_ROWS = 12
#: A difference "stands out" on the card from a medium effect up
#: (|Cliff's delta| >= 0.47; 0.33 is a small one).
STANDS_OUT_MIN_DELTA = 0.47
#: The card names at most this many features.
STANDS_OUT_NAMES = 3
#: Typical / Similar list this many cells.
PICK_K = 10
#: With no width to fit (a caller that cannot measure), the card names a
#: feature in at most this many characters (a middle ellipsis).
CARD_NAME_CHARS = 22
#: An elided last name keeps at least this many characters before its
#: "…" while another full name could take its place.
ELIDED_NAME_MIN_CHARS = 4
#: Columns that are never compared: ids, marks, groups, status.
_NOT_FEATURES = frozenset({"label", "qc_tier", "cluster_id", "label_status",
                           "is_border_cell", "target"})

#: (feature, delta, median selected, median others, n selected, n others)
RankRow = Tuple[str, float, float, float, int, int]


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta of ``a`` against ``b`` (finite values, both
    non-empty): P(a > b) - P(a < b), ties counted half, from midranks."""
    from scipy.stats import rankdata

    n1, n2 = len(a), len(b)
    ranks = rankdata(np.concatenate([a, b]))      # midranks for ties
    u1 = float(ranks[:n1].sum()) - n1 * (n1 + 1) / 2.0
    return float(2.0 * u1 / (n1 * n2) - 1.0)


def compared_rows(df: pd.DataFrame) -> np.ndarray:
    """The rows a comparison uses: active cells (no ``label_status`` or
    "active"; a missing status counts as active) that are not on the
    border."""
    n = len(df)
    mask = np.ones(n, bool)
    if "label_status" in df.columns:
        mask &= (df["label_status"].fillna("active").astype(str)
                 == "active").to_numpy()
    if "is_border_cell" in df.columns:
        mask &= ~df["is_border_cell"].fillna(False).astype(bool).to_numpy()
    return mask


def rankable(features: Iterable[str]) -> List[str]:
    """The features a comparison may use: not where a cell is
    (``centroid*``, ``bbox*``), not the table's bookkeeping columns (the
    voxel / micron identity columns), not an id or a status (``label``,
    ``label_status``, ``match_*``, the mark, the group)."""
    try:
        from packages.epicycle_io.regions import BOOKKEEPING_COLUMNS
    except Exception:      # noqa: BLE001 -- the names below still hold
        BOOKKEEPING_COLUMNS = frozenset()
    out = []
    for f in features:
        name = str(f)
        if (name in _NOT_FEATURES or name in BOOKKEEPING_COLUMNS
                or name.startswith(("centroid", "bbox", "match_"))):
            continue
        out.append(f)
    return out


def rank_differences(df: pd.DataFrame, selected_mask: np.ndarray,
                     features: Sequence[str], *,
                     min_selected: int = MIN_SELECTED,
                     top: int = TOP_ROWS,
                     cancelled: Optional[Callable[[], bool]] = None,
                     ) -> List[RankRow]:
    """Every feature of ``features`` with at least ``min_selected`` finite
    values among the selected AND among the others, ranked by |delta|
    (largest first, then by name); at most ``top`` rows.  ``df`` holds the compared
    rows only; ``selected_mask`` marks the selected ones among them.
    ``cancelled()`` true between two features stops with no rows."""
    sel = np.asarray(selected_mask, bool)
    out: List[RankRow] = []
    for feat in features:
        if cancelled is not None and cancelled():
            return []
        if feat not in df.columns:
            continue
        x = pd.to_numeric(df[feat], errors="coerce").to_numpy(float)
        fin = np.isfinite(x)
        a = x[sel & fin]
        b = x[~sel & fin]
        if len(a) < min_selected or len(b) < min_selected:
            continue
        out.append((str(feat), cliffs_delta(a, b), float(np.median(a)),
                    float(np.median(b)), int(len(a)), int(len(b))))
    out.sort(key=lambda r: (-abs(r[1]), r[0]))
    return out[:top]


def typical_and_similar(scores: np.ndarray, labels: np.ndarray,
                        selected: Iterable[int], *, k: int = PICK_K,
                        ) -> Tuple[List[int], List[int]]:
    """In the PCA ``scores`` (one row per label of ``labels``): the ``k``
    selected labels nearest the selected cells' mean (Typical) and the
    ``k`` unselected labels nearest it (Similar), nearest first.  Rows with
    a missing score are left out; no scored selected cell gives two empty
    lists."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels).astype(np.int64)
    if scores.ndim == 1:
        scores = scores[:, None]
    sel_set = {int(i) for i in selected}
    ok = np.all(np.isfinite(scores), axis=1)
    is_sel = np.array([int(lid) in sel_set for lid in labels], bool)
    inside = ok & is_sel
    if not inside.any():
        return [], []
    centre = scores[inside].mean(axis=0)
    dist = np.sqrt(((scores - centre) ** 2).sum(axis=1))

    def nearest(mask):
        idx = np.where(mask)[0]
        order = idx[np.lexsort((labels[idx], dist[idx]))]
        return [int(labels[i]) for i in order[:k]]

    return nearest(inside), nearest(ok & ~is_sel)


def centroid_columns(columns: Iterable[str]) -> Optional[List[str]]:
    """The table's (z, y, x) voxel-index centroid columns: ``centroid-0/1/2``,
    else ``centroid_{z,y,x}_vox``; None when neither set is complete."""
    cols = set(columns)
    for names in (["centroid-0", "centroid-1", "centroid-2"],
                  ["centroid_z_vox", "centroid_y_vox", "centroid_x_vox"]):
        if all(n in cols for n in names):
            return names
    return None


def _join_names(names: List[str]) -> str:
    if len(names) == 1:
        return names[0]
    return T.STANDS_SEP.join(names[:-1]) + T.STANDS_AND + names[-1]


def stands_out(rows: Sequence[RankRow]) -> List[Tuple[str, int]]:
    """The card's features: the top ``STANDS_OUT_NAMES`` by |delta| that
    reach ``STANDS_OUT_MIN_DELTA``, each with its direction (+1 / -1)."""
    picked = [r for r in rows if abs(r[1]) >= STANDS_OUT_MIN_DELTA]
    picked.sort(key=lambda r: (-abs(r[1]), r[0]))
    return [(r[0], 1 if r[1] > 0 else -1)
            for r in picked[:STANDS_OUT_NAMES]]


def short_name(name: str, limit: int = CARD_NAME_CHARS) -> str:
    """``name`` in at most ``limit`` characters: the head and the tail kept
    around a middle ellipsis ("contact_wei…size_ratio")."""
    name = str(name)
    if len(name) <= limit:
        return name
    head = (limit - 1) // 2
    tail = limit - 1 - head
    return name[:head] + "…" + name[-tail:]


def lasso_note(line: str) -> str:
    """The lasso line's own parenthesis (" (10 added)"), or ""."""
    import re
    m = re.search(r"(\s\([^)]*\))\.?\s*$", str(line or ""))
    return m.group(1) if m else ""


def stands_out_sentence(count: str, rows: Sequence[RankRow],
                        note: str = "", fits=None) -> str:
    """LASSO_STANDS_OUT for a lasso of ``count`` (already worded, "30
    cells"), or "" when no feature reaches a medium effect.  The higher
    names and the lower names are grouped, the group of the largest
    difference first.

    ``fits(sentence) -> bool`` says whether a sentence fits the card's
    ONE line: the sentence then names as many features as fit, whole, and
    the last one it names may lose its end to a "…" (never fewer than one
    name, never a second line).  Without ``fits`` every name is at most
    ``CARD_NAME_CHARS`` characters."""
    picked = stands_out(rows)
    if not picked:
        return ""
    if fits is None:
        return _stands_words(count, note,
                             [(short_name(f), s) for f, s in picked])
    for k in range(len(picked), 0, -1):
        whole = _stands_words(count, note, picked[:k])
        if fits(whole):
            return whole
        # the k-th name cut to what fits, when enough of it is left to
        # read; with one name it is cut as far as it takes
        floor = ELIDED_NAME_MIN_CHARS if k > 1 else 1
        name, sign = picked[k - 1]
        lo, hi, best = floor, len(name) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = _stands_words(count, note, picked[:k - 1]
                                 + [(name[:mid] + "…", sign)])
            if fits(cand):
                best, lo = cand, mid + 1
            else:
                hi = mid - 1
        if best is not None:
            return best
    name, sign = picked[0]
    return _stands_words(count, note, [(name[:1] + "…", sign)])


def _stands_words(count: str, note: str, names) -> str:
    """LASSO_STANDS_OUT naming ``names`` ((name, sign) pairs), grouped by
    direction in their order."""
    groups: List[Tuple[int, List[str]]] = []
    for feat, sign in names:
        for g_sign, g_names in groups:
            if g_sign == sign:
                g_names.append(feat)
                break
        else:
            groups.append((sign, [feat]))
    parts = [(T.STANDS_HIGHER if sign > 0 else T.STANDS_LOWER).format(
        names=_join_names(g)) for sign, g in groups]
    return T.LASSO_STANDS_OUT.format(count=count, note=note,
                                     what=T.STANDS_SEP.join(parts))


# ---------------------------------------------------------------------------
# The worker's whole job
# ---------------------------------------------------------------------------

def _mark_word(tier) -> str:
    from napari_epicycle.fusion_reconstruction.qc_plot_widget import (
        wb_tier_bucket,
    )
    return wb_tier_bucket(tier)


def _group_word(cid) -> str:
    try:
        c = int(cid)
    except (TypeError, ValueError):
        return ""
    return T.NOISE_WORD if c == -1 else T.GROUP_WORD.format(n=c + 1)


def run_ranking(inputs: dict, cancelled: Optional[Callable[[], bool]] = None,
                ) -> dict:
    """The Cells tab's comparison of one selection, on a copy.

    ``inputs``: ``frame`` (a copy of the columns read), ``selected``
    (label ids), ``features`` (to compare), ``ticked`` (the table's
    feature columns), and optionally ``pca_scores`` / ``pca_labels``
    (row-aligned: ``pca_labels[i]`` is the label of score row ``i``) with
    ``pca_state`` ("ok", "none" or "stale").  Position and bookkeeping
    columns in ``features`` are dropped (:func:`rankable`).
    """
    df: pd.DataFrame = inputs["frame"]
    selected = [int(i) for i in inputs.get("selected") or ()]
    sel_set = set(selected)
    labels = df["label"].to_numpy() if "label" in df.columns else np.array([])
    is_sel = np.isin(labels.astype(np.int64), np.array(sorted(sel_set),
                                                       dtype=np.int64))
    cmp_mask = compared_rows(df)
    active = np.ones(len(df), bool)
    if "label_status" in df.columns:
        active = (df["label_status"].fillna("active").astype(str)
                  == "active").to_numpy()
    m = int((is_sel & active).sum())
    k = int((is_sel & cmp_mask).sum())
    n_others = int((~is_sel & cmp_mask).sum())

    rows: List[RankRow] = []
    if k >= MIN_SELECTED:
        sub = df.loc[cmp_mask]
        rows = rank_differences(sub, is_sel[cmp_mask],
                                rankable(inputs.get("features") or ()),
                                cancelled=cancelled)

    typical: List[int] = []
    similar: List[int] = []
    pca_state = inputs.get("pca_state", "none")
    scores = inputs.get("pca_scores")
    if pca_state == "ok" and scores is not None:
        p_labels = np.asarray(inputs.get("pca_labels"))
        keep = np.isin(p_labels.astype(np.int64),
                       labels[active].astype(np.int64))
        typical, similar = typical_and_similar(
            np.asarray(scores)[keep], p_labels[keep], sel_set)

    columns, table_rows, total = selection_table(
        df, selected, inputs.get("ticked") or ())
    return {"m": m, "k": k, "n": n_others, "rows": rows,
            "selected": selected,
            "typical": typical, "similar": similar, "pca_state": pca_state,
            "table_columns": columns,
            "table_rows": table_rows, "table_total": total,
            "cancelled": bool(cancelled is not None and cancelled())}


def selection_table(df: pd.DataFrame, selected, ticked):
    """The selection's own table: ``(columns, rows, total)`` -- label,
    mark, group, then each ticked feature the table has; one row per
    selected active label, by label (every selected label, no cap)."""
    ticked = [f for f in ticked or () if f in df.columns]
    labels = df["label"].to_numpy() if "label" in df.columns else np.array([])
    is_sel = np.isin(labels.astype(np.int64),
                     np.array(sorted({int(i) for i in selected or ()}),
                              dtype=np.int64))
    if "label_status" in df.columns:
        is_sel &= (df["label_status"].fillna("active").astype(str)
                   == "active").to_numpy()
    shown = df.loc[is_sel].sort_values("label")
    table_rows = []
    tiers = (shown["qc_tier"].tolist() if "qc_tier" in shown.columns
             else [""] * len(shown))
    groups = (shown["cluster_id"].tolist() if "cluster_id" in shown.columns
              else [None] * len(shown))
    values = (shown[ticked].apply(pd.to_numeric, errors="coerce")
              .to_numpy(float) if ticked else np.zeros((len(shown), 0)))
    for i, lid in enumerate(shown["label"].tolist()):
        table_rows.append([int(lid), _mark_word(tiers[i]),
                           _group_word(groups[i])]
                          + [float(v) for v in values[i]])
    return (list(T.CELLS_TABLE_COLS) + ticked, table_rows,
            int(len(shown)))
