"""The Clear Edits refusal while a Reshape result is open names the Reshape
result (not the old 'split mode'), and the Refinement guide quotes it."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_clear_edits_refusal_names_the_reshape_result():
    pytest.importorskip("qtpy")
    from napari_epicycle.annotator import curation_3d_widget as W
    assert W.CLEAR_EDITS_RESHAPE_OPEN == (
        "Use Discard to leave the Reshape result.")
    guide = (ROOT / "docs" / "guides" / "annotator_3d_refinement.md"
             ).read_text(encoding="utf-8")
    assert f'"{W.CLEAR_EDITS_RESHAPE_OPEN}" (Clear Edits)' in guide
    assert "split mode" not in guide
