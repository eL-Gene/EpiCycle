"""The Add tab's dark-space and outline words say what the engine does:
Dark below is a multiple of the patch's Otsu threshold, dark space is dim
in every channel, and the outline bridges gaps up to about its width."""
from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def W():
    pytest.importorskip("qtpy")
    from napari_epicycle.annotator import advanced_features_widget as W
    return W


def test_the_add_dark_and_bridge_words(W):
    """Dark below is a multiple of the patch's Otsu threshold; dark space
    is dim in every channel; the outline bridges gaps up to about its
    width, a little more after the blur."""
    from packages.epicycle_annotator import add_preview as AP
    assert AP.ADD_HELP_DARK_BELOW.startswith(
        "Signal below this multiple of the patch's Otsu threshold counts as "
        "dark space (0.50 = half of it).")
    assert AP.ADD_HELP_DARK_BELOW_NUCLEI.startswith(
        "Signal below this multiple of the patch's Otsu threshold counts as "
        "dark space (0.50 = half of it); it sets the shrink-wrap outline.")
    dark = ("Dark space (dim in every channel, below Dark below) stops the "
            "fill, like the box edges. Untick it if dim cells come out empty.")
    assert AP.ADD_HELP_DARK_OUTSIDE == dark
    assert W.ADD_HELP_LINES["add_dark_outside_cb"] == dark
    assert AP.ADD_HELP_BRIDGE.startswith(
        "The tissue outline closes over gaps up to about this wide, a little "
        "wider after its blur.")
