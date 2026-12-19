"""A real Workbench dock with a known table, for the Features-tab tests
(the find box, the group tick boxes, the folds, the keys, the selection
in the shapes, the units, the odd-value tag)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

_APP = []

#: Features of several groups, two channels, and one the table does not
#: know (the "Other" group).
FEATURES = (
    "area", "extent", "equivalent_diameter", "aspect_ratio", "z_span",
    "solidity", "true_sphericity", "major_axis_z_angle", "inertia_elongation",
    "surface_area", "neighbor_count", "nearest_neighbor_distance",
    "prob_mean", "membrane_intensity_mean", "nuclei_intensity_mean",
    "a_feature_nobody_knows",
)


def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from qtpy.QtWidgets import QApplication

    a = QApplication.instance() or QApplication([])
    if not _APP:
        _APP.append(a)
    return a


def pump(k=3):
    a = app()
    for _ in range(k):
        a.processEvents()


def table(n=120, seed=0, border=None):
    rng = np.random.RandomState(seed)
    cols = {"label": np.arange(1, n + 1)}
    for f in FEATURES:
        cols[f] = rng.lognormal(size=n)
    cols["solidity"] = rng.uniform(0.6, 1.0, size=n)
    cols["true_sphericity"] = rng.uniform(0.5, 0.95, size=n)
    cols["qc_tier"] = [""] * n
    cols["is_border_cell"] = (np.zeros(n, bool) if border is None
                              else np.asarray(border, bool))
    return pd.DataFrame(cols)


def dock(df=None, *, show=True):
    app()
    from napari_epicycle.segmentation.analysis_widget import (
        AnalysisControlsWidget,
    )

    wb = AnalysisControlsWidget()
    wb.resize(578, 900)
    if show:
        wb.show()
    wb.set_feature_data(table() if df is None else df)
    pump()
    return wb


def close(wb):
    wb.hide()
    wb.deleteLater()
    pump()


def feature_rows(wb):
    """``{feature: row}`` of every feature row."""
    from qtpy.QtCore import Qt

    t = wb.feature_table
    out = {}
    for r in range(t.rowCount()):
        it = t.item(r, wb.COL_CHECK)
        if it is not None and it.flags() & Qt.ItemIsUserCheckable:
            out[it.data(Qt.UserRole)] = r
    return out


def shown_features(wb):
    t = wb.feature_table
    return {f for f, r in feature_rows(wb).items() if not t.isRowHidden(r)}


def header_row(wb, category):
    return wb._category_header_rows[category][0]
