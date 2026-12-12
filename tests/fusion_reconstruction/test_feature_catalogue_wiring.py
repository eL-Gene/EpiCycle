"""The feature catalogue's two doors: the `?` beside QC Settings' QC Score
method (Step 3, on the score's own section) and the `?` on Step 4's Extract
Features title (the same guide, on its top, in Step 4's colour and band).

The click is caught at ``theme.themed_help_dialog`` (``help_button`` looks it
up at click time), the pattern of ``test_step3_session_panel_a2.py``.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("qtpy")


@pytest.fixture(scope="module")
def app():
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _catch(monkeypatch):
    from napari_epicycle.ui_shell import theme

    calls = []

    def fake(parent, title, path, accent=None, **kw):
        calls.append((title, str(path), accent, kw))

    monkeypatch.setattr(theme, "themed_help_dialog", fake)
    return calls


def _guide():
    from napari_epicycle.fusion_reconstruction import _step3_pr_text as T
    from napari_epicycle.ui_shell._guides import guides_dir

    return guides_dir() / T.QC_CATALOGUE_GUIDE


def test_the_catalogue_has_both_sections_the_doors_name():
    from napari_epicycle.fusion_reconstruction import _step3_pr_text as T
    from napari_epicycle.ui_shell import _help_quick as HQ

    text = Path(_guide()).read_text(encoding="utf-8")
    slugs = list(HQ.heading_slugs(text))
    slugs = [s if isinstance(s, str) else s[-1] for s in slugs]
    assert T.QC_CATALOGUE_QC_SCORE_SECTION in slugs, slugs[:6]
    assert T.QC_CATALOGUE_TOP_SECTION in slugs, slugs[:6]


def test_qc_settings_question_mark_opens_the_qc_score_section(
        app, monkeypatch):
    from napari_epicycle.fusion_reconstruction import _step3_pr_text as T
    from napari_epicycle.fusion_reconstruction.qc_extraction_dialog import (
        QCExtractionDialog,
    )

    calls = _catch(monkeypatch)
    dlg = QCExtractionDialog(None, match_runs=[], match_patch="p")
    btn = dlg.qc_score_help_btn
    assert btn.parentWidget() is not None
    assert btn.toolTip() == T.QC_CATALOGUE_TIP
    btn.click()
    assert calls == [(T.QC_CATALOGUE_TITLE, str(_guide()), "#d4a843",
                      {"section": T.QC_CATALOGUE_QC_SCORE_SECTION})]
    dlg.close()
    dlg.deleteLater()


def test_qc_settings_question_mark_sits_on_the_method_row(app):
    from napari_epicycle.fusion_reconstruction.qc_extraction_dialog import (
        QCExtractionDialog,
    )

    dlg = QCExtractionDialog(None, match_runs=[], match_patch="p")
    dlg.show()
    for _ in range(3):
        app.processEvents()
    btn, combo = dlg.qc_score_help_btn, dlg.composite_method_combo
    assert btn.isVisible()
    # the same row as the method box, to its right
    assert btn.parentWidget() is combo.parentWidget()
    assert btn.x() > combo.x() + combo.width()
    dlg.close()
    dlg.deleteLater()


def test_step4_extract_question_mark_opens_the_catalogue_in_step4(
        app, monkeypatch):
    from napari_epicycle.fusion_reconstruction import _step3_pr_text as T
    from napari_epicycle.segmentation import extract_dialog as E
    from napari_epicycle.ui_shell.theme import STEP4_ACCENT

    calls = _catch(monkeypatch)
    dlg = E.ExtractFeaturesDialog(
        None, feature_manifest={"Shape": ["area", "solidity"]}, n_labels=3)
    btn = dlg.catalogue_help_btn
    assert btn.parentWidget() is dlg
    btn.click()
    assert calls == [(T.QC_CATALOGUE_TITLE, str(_guide()), STEP4_ACCENT,
                      {"section": T.QC_CATALOGUE_TOP_SECTION,
                       "crumb": "Step 4"})]
    dlg.close()
    dlg.deleteLater()


def test_the_real_window_opens_the_card_less_catalogue_on_the_section(
        app, monkeypatch):
    """A guide with no quick card opens in the plain window unless a
    ``section=`` is asked for: the door's section routes it to the card
    window, which scrolls to that heading (the plain one cannot)."""
    from napari_epicycle.fusion_reconstruction import _step3_pr_text as T
    from napari_epicycle.ui_shell import theme

    seen = {}

    def fake_open(parent, title, md_path, accent, crumb, **kw):
        seen.update(title=title, path=str(md_path), accent=accent,
                    crumb=crumb, section=kw.get("section"))
        return object()

    from napari_epicycle.ui_shell import _help_card
    monkeypatch.setattr(_help_card, "open_card_dialog", fake_open)
    theme._OPEN_HELP_DIALOGS.pop(str(_guide()), None)
    theme.themed_help_dialog(None, T.QC_CATALOGUE_TITLE, str(_guide()),
                             accent=theme.STEP4_ACCENT,
                             section=T.QC_CATALOGUE_TOP_SECTION,
                             crumb="Step 4")
    assert seen == {"title": T.QC_CATALOGUE_TITLE, "path": str(_guide()),
                    "accent": theme.STEP4_ACCENT, "crumb": "Step 4",
                    "section": T.QC_CATALOGUE_TOP_SECTION}
