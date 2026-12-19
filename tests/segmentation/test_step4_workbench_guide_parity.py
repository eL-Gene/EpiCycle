"""The Workbench guide quotes only what the dock says (docs/guides/step4_workbench.md).

The guide shows the dock's own sentences in italics (``*Lasso: 30 cells.*``),
and may quote a word in straight double quotes.  Every straight-double-quoted
string, and every italic span that reads as a screen line (three words or
more, or one that ends a sentence), must match a template from
``_workbench_text`` (its constants; a ``title|body`` sentence counts as its
two halves), ``_step4_text`` or the shared pipeline block of
``ui_shell/theme.py``.  ``{placeholders}`` become ``.+?``; a count
placeholder (``{n}``, ``{m}``, ``{k}``…) matches a number only; a template
whose fixed text is short lets its text placeholders hold one word only.
Whitespace is normalised.

Two composed forms are templates too: the Map tab's odd-value line with its
stretch phrase filled in (``ODD_MAP`` + ``ODD_MAP_STRETCH``, and the
one-value pair).  A quote that ends in " …" quotes the opening of a longer
line: it must equal the first sentence(s) of a template, cut at a sentence
end.

A reworded constant turns this test red until the guide follows: change the
guide, verbatim to the constant.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from napari_epicycle.segmentation import _step4_text as T
from napari_epicycle.segmentation import _workbench_text as W

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs" / "guides" / "step4_workbench.md"
SHORT_FIXED = 5
#: The guide's screen lines matched on 2026-12-18: 34.  The floor sits just
#: under, so a guide that drops its screen lines (or a parser that stops
#: finding them) fails.
FLOOR = 32
#: count placeholders: a number, never a phrase
NUMERIC = {"n", "k", "m", "g", "r", "b", "u", "i", "s", "p", "id",
           "z", "y", "x", "um", "px", "pct"}
#: The trailing mark of a quote that gives only a line's opening.
CUT = " …"


def _norm(s: str) -> str:
    return " ".join(str(s).split())


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield from _strings(v)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)


def sentences() -> list:
    from napari_epicycle.ui_shell import theme as th
    out = []
    for mod in (W, T):
        for k, v in vars(mod).items():
            if k.isupper():
                for s in _strings(v):
                    out.extend(s.split("|"))
    for k, v in vars(th).items():
        if k.startswith(("PIPE_", "ROW_", "MODEL_")) and isinstance(v, str):
            out.append(v)
    out.append(W.ODD_MAP.replace("{stretch}", W.ODD_MAP_STRETCH))
    out.append(W.ODD_MAP_ONE.replace("{stretch}", W.ODD_MAP_STRETCH_ONE))
    return [_norm(s) for s in out if s and s.strip()]


def openings(s: str) -> list:
    """The template's first sentence, first two sentences, …, each ending at
    a full stop that ends a sentence (not the whole line)."""
    cuts = [m.end() for m in re.finditer(r"[.?!…](?= )", s)]
    return [s[:c] for c in cuts]


def template(s: str):
    """A constant as a regex.  A count placeholder matches a number only; a
    text placeholder matches any text, unless the template's fixed text is
    short, when it matches one word at most."""
    names = re.findall(r"\{([^{}]*)\}", s)
    parts = re.split(r"\{[^{}]*\}", s)
    fixed = "".join(parts)
    text_hole = ".+?" if len(fixed.strip()) >= SHORT_FIXED else r"\S+?"
    out = re.escape(parts[0])
    for name, part in zip(names, parts[1:]):
        out += (r"[0-9][0-9.,:]*" if name in NUMERIC else text_hole)
        out += re.escape(part)
    return re.compile("^" + out + "$")


@pytest.fixture(scope="module")
def templates():
    return [template(s) for s in sentences()]


@pytest.fixture(scope="module")
def cut_templates():
    return [template(o) for s in sentences() for o in openings(s)]


_ITALIC = re.compile(r"(?<![*\w])\*(?!\*)([^*\n]+?)\*(?![*\w])")


def screen_line(span: str) -> bool:
    """An italic span the guide shows as the dock's words: three words or
    more, or a span that ends a sentence.  One or two words in italics
    (*cells*, *(log scale)*) are emphasis."""
    span = _norm(span)
    return len(span.split()) >= 3 or span.endswith((".", "…", "?", "!"))


def quotes(text: str) -> list:
    straight = [_norm(q) for q in re.findall(r'"([^"]+)"', text)]
    italic = [_norm(q) for q in _ITALIC.findall(text) if screen_line(q)]
    return straight + italic


def matches(q, templates, cut_templates=()) -> bool:
    if q.endswith(CUT):
        head = q[: -len(CUT)].rstrip()
        return any(t.match(head) for t in cut_templates)
    return any(t.match(q) for t in templates)


def guide_quotes():
    return quotes(GUIDE.read_text(encoding="utf-8"))


def test_the_guide_exists_and_shows_its_screen_lines(templates,
                                                     cut_templates):
    assert GUIDE.exists()
    hits = [q for q in guide_quotes()
            if matches(q, templates, cut_templates)]
    assert len(hits) >= FLOOR, (
        f"only {len(hits)} screen lines of the guide match the page "
        f"(floor {FLOOR})")


def test_every_screen_line_is_a_real_constant(templates, cut_templates):
    bad = [q for q in guide_quotes()
           if not matches(q, templates, cut_templates)]
    assert not bad, "step4_workbench.md shows what the dock does not say:\n" \
        + "\n".join(bad)


def test_a_reworded_line_fails(templates, cut_templates):
    """Teeth: the guide's own lines, one word changed, match nothing."""
    assert matches("Select cells first, then mark them.", templates)
    assert not matches("Select cells first, and then mark them.", templates)
    assert matches("Lasso: 30 cells (12 added).", templates)
    # "Lasso: {count}." takes any count phrase, so the sentence's own end
    # is what a rewording must keep
    assert not matches("Lasso: 30 cells (12 added)", templates)
    assert not matches("Lasso: 30 cells added.", [template(W.LASSO_ADDED)])
    assert matches("Back to all 30", templates)
    assert not matches("Back to all of them", templates)
    assert not matches("UMAP needs at least three cells.", templates)
    text = ("The page says *Select cells first, then mark them now.* and "
            "\"Nothing to undo.\"")
    bad = [q for q in quotes(text) if not matches(q, templates)]
    assert bad == ["Select cells first, then mark them now."]


def test_a_cut_quote_must_open_a_real_line(templates, cut_templates):
    ok = "ellipsoid_solidity has 3 odd values, and the map stretches to " \
         "fit them. …"
    assert matches(ok, templates, cut_templates)
    assert not matches("ellipsoid_solidity has 3 strange values, and the "
                       "map stretches to fit them. …", templates,
                       cut_templates)
    # the cut is at a sentence end only, never mid-sentence
    assert not matches("ellipsoid_solidity has 3 odd values …",
                       templates, cut_templates)


def test_emphasis_is_not_a_screen_line():
    assert quotes("Each point is one *cell*, coloured *(log scale)*.") == []
    assert quotes("*Saved a.png.*") == ["Saved a.png."]


def test_short_templates_do_not_match_longer_sentences():
    assert matches("Back to all 30", [template(W.CELLS_BACK)])
    assert not matches("Back to all 30 cells", [template(W.CELLS_BACK)])
    assert not matches("Press the big red button to map everything.",
                       [template(s) for s in sentences()])
