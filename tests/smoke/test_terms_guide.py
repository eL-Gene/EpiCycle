"""The Step 3 terms guide stays a short glossary (Qt-free).

``docs/guides/step3_terms.md`` is the page every Step 3 guide links to for
its words.  Each ``###`` heading is one term, with a definition of at most
40 words; a trailing ``See [Guide](file.md#slug).`` sentence is a pointer,
not part of the definition.  Every link must reach a file and a heading
that exist, the page stays under 2,500 words and 25 ``##`` groups, the
first sentence of every group fits the folded row, it holds no double
quote (nothing on it is quoted from the screen), and every bold run is a
name the panels really show.
"""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = ROOT / "docs" / "guides"
TERMS = GUIDES / "step3_terms.md"

MAX_DEFINITION_WORDS = 40
MAX_WORDS = 2500
MAX_GROUPS = 25
MAX_INTRO_WORDS = 30
MAX_SUMMARY_CHARS = 60


def _load(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


hq = _load("_epicycle_help_quick_under_test",
           ROOT / "napari_epicycle" / "ui_shell" / "_help_quick.py")

_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_SEE_RE = re.compile(r"\s*See \[[^\]]+\]\([^)\s]+\)\.\s*$")
_HEAD_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")


def _text():
    return TERMS.read_text(encoding="utf-8")


def _visible(text):
    """Links read as their labels (a target is not a word)."""
    return _LINK_RE.sub(lambda m: m.group(1), text)


def _sections(text):
    """[(level, heading, body)] for every heading, body up to the next one."""
    out, cur = [], None
    for ln in text.splitlines():
        m = _HEAD_RE.match(ln)
        if m:
            cur = [len(m.group(1)), m.group(2), []]
            out.append(cur)
        elif cur is not None:
            cur[2].append(ln)
    return [(lvl, head, "\n".join(body).strip()) for lvl, head, body in out]


def _terms(text):
    return [(h, b) for lvl, h, b in _sections(text) if lvl == 3]


def _definition(body):
    return _SEE_RE.sub("", body).strip()


def _first_sentence(body):
    para = body.split("\n\n")[0].replace("\n", " ").strip()
    m = re.match(r"(.+?[.!?])(\s|$)", para)
    return m.group(1) if m else para


def test_the_guide_is_a_shipped_guide_without_cards():
    assert TERMS in hq.shipped_guides(GUIDES)
    parsed = hq.parse_quick_blocks(_text())
    assert parsed.cards == [] and parsed.refusals == []
    assert hq.validate_guide(TERMS) == []


def test_the_title_and_the_intro():
    text = _text()
    assert text.splitlines()[0] == "# Terms used in Step 3"
    intro = _visible(_sections(text)[0][2])
    assert 0 < hq.count_words(intro) <= MAX_INTRO_WORDS, intro


def test_every_term_has_a_short_definition():
    terms = _terms(_text())
    assert len(terms) >= 40, len(terms)
    long = {}
    for head, body in terms:
        n = hq.count_words(_visible(_definition(body)))
        assert n > 0, f"{head}: no definition"
        if n > MAX_DEFINITION_WORDS:
            long[head] = n
    assert not long, f"definitions over {MAX_DEFINITION_WORDS} words: {long}"


def test_terms_are_unique():
    heads = [h.lower() for h, _b in _terms(_text())]
    assert len(heads) == len(set(heads)), heads


def test_the_groups_fold_into_a_quick_index():
    secs = _sections(_text())
    groups = [(h, b) for lvl, h, b in secs if lvl == 2]
    assert 2 <= len(groups) < MAX_GROUPS, len(groups)
    assert groups[-1][0] == "Related"
    for head, body in groups:
        first = _first_sentence(_visible(body))
        assert first and not first.startswith("#"), head
        assert len(first) <= MAX_SUMMARY_CHARS, (head, first)
    # every term sits inside a group
    assert secs[1][0] == 2


def test_the_word_ceiling():
    n = hq.count_words(_visible(_text()))
    assert n < MAX_WORDS, n


def test_every_link_reaches_a_file_and_a_heading():
    text = _text()
    own = {s for _l, _t, s in hq.heading_slugs(text)}
    bad = []
    links = _LINK_RE.findall(text)
    assert links
    for label, target in links:
        path, _, slug = target.partition("#")
        if not path:
            if slug not in own:
                bad.append(target)
            continue
        f = GUIDES / path
        if not f.is_file():
            bad.append(target)
            continue
        if slug:
            slugs = {s for _l, _t, s in hq.heading_slugs(
                hq.strip_quick_blocks(f.read_text(encoding="utf-8")))}
            if slug not in slugs:
                bad.append(target)
    assert not bad, f"links to a missing file or heading: {bad}"


def test_no_double_quotes_and_no_rule_lines():
    text = _text()
    for q in ('"', "“", "”"):
        assert q not in text, f"a double quote {q!r} in the terms guide"
    assert not any(ln.strip() == "---" for ln in text.splitlines())


@pytest.fixture(scope="module")
def screen_names():
    names = _load("_epicycle_bold_names_under_test",
                  ROOT / "tests" / "smoke" / "test_help_card_bold_names.py")
    exact, patterns, _n = names._collect_names()
    return names, exact, patterns


def test_every_bold_run_is_a_name_on_screen(screen_names):
    names, exact, patterns = screen_names
    allowed = names._allowed()
    bold = sorted({m.strip() for m in _BOLD_RE.findall(_text())})
    assert bold
    unknown = [b for b in bold
               if b not in allowed and not names._knows(exact, patterns, b)]
    assert not unknown, f"bold runs that are not on-screen names: {unknown}"


def test_the_checks_catch_a_long_definition_and_a_dead_link(tmp_path):
    body = " ".join(["word"] * (MAX_DEFINITION_WORDS + 1))
    assert hq.count_words(_definition(body)) > MAX_DEFINITION_WORDS
    see = "Short. See [Session](step3_session.md#no-such-heading)."
    assert _definition(see) == "Short."
    slugs = {s for _l, _t, s in hq.heading_slugs(
        (GUIDES / "step3_session.md").read_text(encoding="utf-8"))}
    assert "no-such-heading" not in slugs
