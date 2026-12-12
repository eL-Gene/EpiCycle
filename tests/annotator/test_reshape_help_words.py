"""The Reshape tab's words say what the engine does (round-2 wording):
the count and small-piece merges go to the neighbour a piece touches most,
Despeckle is a median filter's width, Raw brightness is the channel after
local contrast, the blob size is the largest tried, and Wall required is a
percentile, on the page and in the guide."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "guides" / "annotator_3d_reshape.md"


@pytest.fixture(scope="module")
def W():
    pytest.importorskip("qtpy")
    from napari_epicycle.annotator import advanced_features_widget as W
    return W


def test_the_merges_name_the_neighbour_touched_most(W):
    assert W.HELP_LINES["split_target_count_cb"].startswith(
        "If more pieces come out, the smallest piece joins the neighbour it "
        "touches most until the count matches.")
    assert W.HELP_LINES["split_refine_merge_small_cb"].startswith(
        "Pieces smaller than the size below are folded into the neighbour "
        "they touch most.")
    for text in W.HELP_LINES.values():
        assert "weakest joins" not in text
        assert "biggest neighbour" not in text


def test_despeckle_blob_size_and_raw_brightness(W):
    assert W.HELP_LINES["split_seed_denoise_sb"].startswith(
        "Despeckle: the width, in voxels, of a median filter.")
    assert W.HELP_LINES["split_max_sigma_sb"] == (
        "The blob finders only: the largest blob size tried (sigma; reaches "
        "radii up to about 1.7 × sigma).")
    assert W.ITEM_HELP["split_walls_from_combo"][4] == (
        "The channel after local contrast, with no ridge filter.")


def test_wall_required_is_a_percentile_in_the_guide():
    text = GUIDE.read_text(encoding="utf-8")
    assert "**Wall required (percentile)**" in text
    assert "Wall required (%)" not in text
