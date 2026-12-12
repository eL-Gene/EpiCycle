"""The Step 1 guides quote only what the page says (scaffold).

Every straight-double-quoted string in ``docs/guides/step1_*.md`` must
match a template from ``data_preparation/_step1_text.py`` (every
upper-case constant, dict values included).  ``{placeholders}`` become
``.+?``, a count placeholder matches a number only, a template with almost
no fixed text lets a placeholder hold one word only; whitespace is
normalised.  Modelled on ``tests/fusion_reconstruction/
test_step3_pr_guide_parity.py``.

Scaffold: the guides are being rewritten, so

* ``FLOORS`` (the fewest quotes a guide must carry) is empty until the
  guides exist in their new shape;
* the quotes that do not match the page today are listed, by guide, in
  ``fixtures/step1_guide_parity_pending.txt``.  A quote that drifts and is
  not on that list fails; a listed quote that matches now (or is gone from
  its guide) fails too, so the list only shrinks.  The writer empties it.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES_DIR = ROOT / "docs" / "guides"
PENDING_FILE = Path(__file__).resolve().parent / "fixtures" / \
    "step1_guide_parity_pending.txt"
#: guide name -> the fewest quotes it must carry (set once the guides exist)
FLOORS: dict = {
    "step1_load_source.md": 27,
    "step1_load_voxel.md": 25,
    "step1_session.md": 24,
    "step1_load_preprocess.md": 20,
    "step1_draw_extract.md": 12,
    "step1_review_library.md": 18,
}
SHORT_FIXED = 5
NUMERIC = {"n", "n2", "k", "m", "i", "s", "px", "um", "count", "total",
           "exported", "n_layers", "n_ch", "n_levels", "n_already",
           "n_dropped", "n_staged", "lo", "hi", "z0", "z1"}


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
    from napari_epicycle.data_preparation import _step1_text as S1
    out = []
    for k, v in vars(S1).items():
        if k.isupper():
            out.extend(_strings(v))
    return [_norm(s) for s in out if s and s.strip()]


def template(s: str):
    s = s.replace("{{", "\0").replace("}}", "\1")
    names = re.findall(r"\{([^{}]*)\}", s)
    parts = re.split(r"\{[^{}]*\}", s)
    parts = [p.replace("\0", "{").replace("\1", "}") for p in parts]
    fixed = "".join(parts)
    text_hole = ".+?" if len(fixed.strip()) >= SHORT_FIXED else r"\S+?"
    out = re.escape(parts[0])
    for name, part in zip(names, parts[1:]):
        bare = re.split(r"[!:]", name)[0]
        out += (r"[0-9][0-9.,:]*" if bare in NUMERIC else text_hole)
        out += re.escape(part)
    return re.compile("^" + out + "$")


def _has_words(s: str) -> bool:
    """A template made only of placeholders and punctuation matches any
    short phrase, so it is left out (a fixed string still counts)."""
    if not re.search(r"\{[^{}]*\}", s):
        return True
    return bool(re.search(r"[^\W\d_]", "".join(re.split(r"\{[^{}]*\}", s))))


@pytest.fixture(scope="module")
def templates():
    return [template(s) for s in sentences() if _has_words(s)]


def guides():
    return sorted(GUIDES_DIR.glob("step1_*.md"))


def quotes(path: Path):
    return [_norm(q) for q in re.findall(r'"([^"]+)"',
                                         path.read_text(encoding="utf-8"))]


def matches(q, templates) -> bool:
    return any(t.match(q) for t in templates)


def pending() -> dict:
    """{guide name: {quote}} from the fixture (``guide<TAB>quote``)."""
    out: dict = {}
    if not PENDING_FILE.is_file():
        return out
    for ln in PENDING_FILE.read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        guide, _, q = ln.partition("\t")
        out.setdefault(guide, set()).add(_norm(q))
    return out


def test_the_step1_guides_are_found():
    names = {g.name for g in guides()}
    for must in ("step1_session.md", "step1_load_voxel.md",
                 "step1_load_preprocess.md"):
        assert must in names


@pytest.mark.parametrize("guide", guides(), ids=lambda g: g.stem)
def test_the_guide_carries_its_floor(guide):
    assert len(quotes(guide)) >= FLOORS.get(guide.name, 0)


@pytest.mark.parametrize("guide", guides(), ids=lambda g: g.stem)
def test_every_quoted_sentence_is_a_real_constant(templates, guide):
    known = pending().get(guide.name, set())
    bad = [q for q in quotes(guide)
           if not matches(q, templates) and q not in known]
    assert not bad, (
        f"{guide.name} quotes what the page does not say (fix the quote, or "
        "the constant):\n" + "\n".join(bad))


def test_the_pending_list_only_shrinks(templates):
    """A listed quote that now matches, or that left its guide, comes off
    the list."""
    stale = []
    for name, qs in pending().items():
        path = GUIDES_DIR / name
        here = set(quotes(path)) if path.is_file() else set()
        for q in qs:
            if q not in here or matches(q, templates):
                stale.append(f"{name}\t{q}")
    assert not stale, "remove from the pending list:\n" + "\n".join(stale)


def test_a_made_up_sentence_matches_nothing(templates):
    assert not matches("Press the big red button to segment everything.",
                       templates)
    # the old words S1-0 replaced
    assert not matches("No sources yet — Browse a folder of TIFFs.",
                       templates)
    assert not matches("Bleach correction", templates)


def test_a_placeholder_line_matches_its_filled_example(templates):
    from napari_epicycle.data_preparation import _step1_text as S1
    assert matches(_norm(S1.SOURCES_EMPTY), templates)
    assert matches("Even out depth brightness is measured across the slices "
                   "it can see — 16 here, 200 in the whole stack — "
                   "so the correction differs: this region is too small to "
                   "show this step honestly — the whole volume will "
                   "look different.", templates)
