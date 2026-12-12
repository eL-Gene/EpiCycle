"""The quick-card format of the help guides (Qt-free).

``_help_quick.py`` is loaded by file path, so this file never imports the
napari stack and runs in the Qt-free CI step.
"""
import importlib.util
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = ROOT / "docs" / "guides"
MEDIA = GUIDES / "media"


def _load():
    name = "_epicycle_help_quick_under_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "napari_epicycle" / "ui_shell" / "_help_quick.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


hq = _load()

# --------------------------------------------------------------------------- #
# a guide with two good cards; each refusal case breaks card 1 only
# --------------------------------------------------------------------------- #
CARD_A = """<!-- quick card | first-section -->
**First card**

> Fill a box with new objects, many at once.

1. Press **Place box**, then pick **Nuclei**.
2. Press **Preview** and look at the result,
   then untick what you do not want.
3. Press **Accept (n)**, then **Done**.

Tip: **Undo all** takes every new object back.

![Place the box, then size it.](media/a-clip.gif)

Related: [Second card](#second-section) · [Other guide](step9_other_guide.md)
<!-- /quick -->"""

CARD_B = """<!-- quick card | second-section -->
**Second card**

> Click only the objects you want.

1. Press **Place markers**.
2. Click once on each object.
<!-- /quick -->"""

TAIL = """
Some intro words.

---

## First section

Words.

## Second section

More words.
"""


def _guide(a=CARD_A, b=CARD_B, head="# A test guide\n\n"):
    return head + a + "\n\n" + b + "\n" + TAIL


def _swap(old, new, card=CARD_A):
    assert old in card, old
    return card.replace(old, new, 1)


def test_a_good_block_gives_every_field():
    g = hq.parse_quick_blocks(_guide())
    assert g.refusals == []
    assert g.h1 == "A test guide"
    a, b = g.cards
    assert a.index == 1 and a.title == "First card" and a.slug == "first-section"
    assert a.lead == "Fill a box with new objects, many at once."
    assert a.steps[1] == ("Press **Preview** and look at the result, "
                          "then untick what you do not want.")
    assert len(a.steps) == 3
    assert a.tip == "**Undo all** takes every new object back."
    assert a.media == "media/a-clip.gif" and a.is_clip
    assert a.caption == "Place the box, then size it."
    assert a.related == [("Second card", "#second-section"),
                         ("Other guide", "step9_other_guide.md")]
    assert b.title == "Second card" and b.tip == "" and b.media == ""


def test_no_block_gives_no_card():
    g = hq.parse_quick_blocks("# Plain\n\nJust words.\n")
    assert g.cards == [] and g.refusals == [] and g.n_blocks == 0


def test_continuation_lines_are_joined():
    a = _swap("> Fill a box with new objects, many at once.",
              "> Fill a box with new objects,\n> many at once.")
    a = a.replace("Tip: **Undo all** takes every new object back.",
                  "Tip: **Undo all** takes every\nnew object back.")
    a = a.replace("Related: [Second card](#second-section) · [Other guide]"
                  "(step9_other_guide.md)",
                  "Related: [Second card](#second-section) ·\n[Other guide]"
                  "(step9_other_guide.md)")
    card = hq.parse_quick_blocks(_guide(a)).cards[0]
    assert card.lead == "Fill a box with new objects, many at once."
    assert card.tip == "**Undo all** takes every new object back."
    assert len(card.related) == 2


_CASES = {
    "straight quote in the title": (
        "**First card**", '**First "card"**', "double quote"),
    "curly quote in a step": (
        "Press **Place box**", "Press “Place box”", "double quote"),
    "six steps": (
        "3. Press **Accept (n)**, then **Done**.",
        "3. A.\n4. B.\n5. C.\n6. D.", "6 steps"),
    "121 words": (
        "Tip: **Undo all** takes every new object back.",
        "Tip: " + " ".join(["word"] * 29) + "\n\n" + "",
        None),
    "step out of order": ("2. Press **Preview**", "3. Press **Preview**",
                          "out of order"),
    "missing blank line": (
        "   then untick what you do not want.\n3. Press **Accept (n)**, then **Done**.\n\nTip:",
        "   then untick what you do not want.\n3. Press **Accept (n)**, then **Done**.\nTip:",
        "blank line is missing"),
    "a line that is no part": (
        "Tip: **Undo all** takes every new object back.",
        "Note: this is not a part.", "no part"),
    "a nested list": (
        "   then untick what you do not want.",
        "   - then untick what you do not want.", "nested"),
    "a --- inside a block": (
        "Tip: **Undo all** takes every new object back.\n\n",
        "Tip: **Undo all** takes every new object back.\n\n---\n\n",
        "---"),
    "two leads": ("1. Press **Place box**",
                  "> A second lead.\n\n1. Press **Place box**", "two lead"),
    "two tips": ("Tip: **Undo all** takes every new object back.",
                 "Tip: One.\n\nTip: Two.", "two tips"),
    "two media": ("![Place the box, then size it.](media/a-clip.gif)",
                  "![One.](media/a-clip.gif)\n\n![Two.](media/b-clip.gif)",
                  "two clips"),
    "a link in a step": ("Press **Place box**",
                         "Press [Place box](#x)", "a link in the step 1"),
    "a backtick": ("Press **Place box**", "Press `Place box`", "backtick"),
    "a snake_case word": ("Press **Place box**", "Press place_box now",
                          "code word"),
    "a snake word with digits in the caption": (
        "![Place the box, then size it.]",
        "![The model lands in refined_01.]", "code word (refined_01)"),
    "an underscore media name": ("media/a-clip.gif", "media/a_clip.gif",
                                 "lower-case-with-hyphens"),
    "five related links": (
        "· [Other guide](step9_other_guide.md)",
        "· [B](#b) · [C](#c) · [D](#d) · [E](#e)", "5 related links"),
    "a title over 32 characters": (
        "**First card**", "**A first card with a very long title**",
        "characters"),
    "an unclosed block": ("<!-- /quick -->", "", "no <!-- /quick -->"),
    "the opener of the mockup": (
        "<!-- quick card | first-section -->",
        '<!-- quick card="First card" -->', "double quote"),
    "a malformed opener": (
        "<!-- quick card | first-section -->",
        "<!-- quick card: first-section -->", "the opener must read"),
    "spaced keys": ("Press **Place box**", "Shift + click **Place box**",
                    "Shift+click"),
    "HTML": ("Press **Place box**", "Press <b>Place box</b>", "HTML"),
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_each_rule_broken_refuses_that_card_only(case):
    old, new, reason = _CASES[case]
    if case == "121 words":
        # every part within its own limit, the card over 120:
        # lead 8 + steps 3 x 35 + tip 6 + caption 6 = 125
        steps = "\n".join(f"{k}. " + " ".join(["word"] * 35) + "."
                          for k in (1, 2, 3))
        start = CARD_A.index("1. Press")
        end = CARD_A.index("\n\nTip:")
        a = CARD_A[:start] + steps + CARD_A[end:]
        reason = "words (at most 120"
    else:
        a = _swap(old, new)
    g = hq.parse_quick_blocks(_guide(a))
    if case == "an unclosed block":
        # the unclosed block runs into card 2's opener: card 1 refused,
        # card 2 is no longer under the title chain
        assert g.cards == []
        assert any(reason in r.reason for r in g.refusals), g.refusals
        return
    assert [c.title for c in g.cards] == ["Second card"], (case, g.refusals)
    (r,) = g.refusals
    assert r.index == 1
    assert reason in r.reason, r.reason
    assert r.line("x.md").startswith("[HELP] quick card refused: x.md card 1: ")


def test_a_duplicate_title_refuses_the_second():
    b = CARD_B.replace("**Second card**", "**First card**")
    g = hq.parse_quick_blocks(_guide(b=b))
    assert [c.title for c in g.cards] == ["First card"]
    (r,) = g.refusals
    assert r.index == 2 and "a second card titled" in r.reason


def test_a_block_not_under_the_title_is_refused():
    text = "# T\n\nSome words first.\n\n" + CARD_B + "\n"
    g = hq.parse_quick_blocks(text)
    assert g.cards == []
    assert "not directly under" in g.refusals[0].reason


def test_more_than_twelve_cards_refuses_the_rest():
    blocks = [CARD_B.replace("**Second card**", f"**Card {k}**")
              for k in range(1, 14)]
    g = hq.parse_quick_blocks("# T\n\n" + "\n\n".join(blocks) + "\n")
    assert len(g.cards) == 12
    assert "more than 12" in g.refusals[0].reason


def test_a_block_inside_fenced_code_is_no_block():
    text = "# T\n\nWords.\n\n```\n" + CARD_A + "\n```\n"
    g = hq.parse_quick_blocks(text)
    assert g.n_blocks == 0 and g.cards == [] and g.refusals == []
    assert hq.strip_quick_blocks(text) == text


@pytest.mark.parametrize("caption", [
    "Set spacing…: the amber row turns grey.",
    "Ctrl+click two rows, then press Train (2 patches).",
])
def test_a_caption_of_plain_words_is_accepted(caption):
    a = _swap("Place the box, then size it.", caption)
    g = hq.parse_quick_blocks(_guide(a))
    assert g.refusals == [] and g.cards[0].caption == caption


def test_a_snake_case_link_target_is_accepted():
    a = _swap("(step9_other_guide.md)", "(step9_other_guide.md#some_slug)")
    g = hq.parse_quick_blocks(_guide(a))
    assert g.refusals == []
    assert g.cards[0].related[1][1] == "step9_other_guide.md#some_slug"


def test_strip_keeps_the_title_and_every_rule():
    text = _guide()
    full = hq.strip_quick_blocks(text)
    assert full.startswith("# A test guide\n\n")
    assert "quick card" not in full and "**First card**" not in full
    assert full.count("\n---\n") == text.count("\n---\n") == 1
    assert "## First section" in full and "Some intro words." in full


# --------------------------------------------------------------------------- #
# words, escaping, slugs
# --------------------------------------------------------------------------- #
CLICKING = """# G

<!-- quick card | clicking -->
**Clicking**

> With **Place markers** on, click in a side view. Shift, Alt and Ctrl change what a click does.

1. **Click** a nucleus or a cell: a new object starts, and its row turns bold.
2. **Shift+click** adds a marker to the bold object; it grows from all its markers.
3. **Alt+click** an object, or click its row, to make it the bold one.
4. **Ctrl+click** a ball to remove that marker.
5. **Undo last** or **Ctrl+Z** takes back the last marker; **Esc** leaves no object bold.

Tip: A hollow red ball did not touch its object. Click it plainly to start a new object.

![Shift adds a lobe, Alt picks an object, Ctrl removes a ball.](media/add-shift-alt-ctrl-click.gif)

Related: [Nuclei: at my markers](#nuclei-at-the-markers-you-place) · [Cells: click markers](#click-markers)
<!-- /quick -->
"""


def test_the_clicking_example_counts_114_words():
    (card,) = hq.parse_quick_blocks(CLICKING).cards
    assert card.words == {"lead": 18, "steps": 67, "tip": 17, "caption": 12,
                          "total": 114}
    assert card.words["total"] <= hq.MAX_WORDS


def test_marks_and_symbols_are_not_words():
    assert hq.count_words("**Place box** ▸ ↺ → × · +") == 2
    assert hq.count_words("don't half-size it's") == 3
    assert hq.count_words("Shift+click") == 2


def test_escaping_comes_before_the_emphasis():
    html = hq.to_rich_text("sizes < 3 µm & **more** > less, *one* word")
    assert "sizes &lt; 3 µm &amp; " in html
    assert "&gt; less" in html
    assert "font-weight:600;\">more</span>" in html
    assert "<i>one</i>" in html


@pytest.mark.parametrize("heading, slug", [
    ("Cells — Markers", "cells--markers"),
    ("The two presets — What are you adding?",
     "the-two-presets--what-are-you-adding"),
    ("Cells: the whole patch", "cells-the-whole-patch"),
    ("The **bold** `code` word", "the-bold-code-word"),
])
def test_github_slugs(heading, slug):
    assert hq.github_slug(heading) == slug


def test_heading_slugs_number_repeats_and_skip_fences_and_rules():
    md = ("# T\n\n## Notes\n\ntext\n\n```\n## Not a heading\n```\n\n"
          "- an item\n---\n\n### Notes\n\n## Notes\n")
    got = hq.heading_slugs(md)
    assert got == [(2, "Notes", "notes"), (3, "Notes", "notes-1"),
                   (2, "Notes", "notes-2")]


# --------------------------------------------------------------------------- #
# the shipped guides
# --------------------------------------------------------------------------- #
def test_the_readme_is_not_a_guide(tmp_path):
    (tmp_path / "README.md").write_text(
        "# How to write a card\n\n```\n" + CARD_B + "\n```\n", encoding="utf-8")
    (tmp_path / "step9_a.md").write_text("# A\n", encoding="utf-8")
    assert [p.name for p in hq.shipped_guides(tmp_path)] == ["step9_a.md"]


def test_every_shipped_guide_validates():
    guides = hq.shipped_guides(GUIDES)
    assert len(guides) >= 30
    bad = {p.name: hq.validate_guide(p, GUIDES) for p in guides}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, bad


def _card_media_names():
    names = set()
    for p in hq.shipped_guides(GUIDES):
        for c in hq.parse_quick_blocks(p.read_text(encoding="utf-8")).cards:
            if c.media:
                names.add(c.media.split("/", 1)[1])
    return names


def test_the_media_folder_holds_exactly_the_clips_the_cards_use():
    """The clips the cards name, plus each clip's optional sidecar (the
    click times on its seek bar); a sidecar never outlives its clip."""
    present = set(os.listdir(MEDIA)) if MEDIA.is_dir() else set()
    names = _card_media_names()
    sidecars = {n for n in present if n.endswith(hq.SIDECAR_EXT)}
    assert present - sidecars == names
    for s in sidecars:
        assert any(Path(n).stem == Path(s).stem for n in names), s


def test_every_media_file_is_git_tracked_and_unmodified():
    if not MEDIA.is_dir() or not os.listdir(MEDIA):
        pytest.skip("no media yet")
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    for name in sorted(os.listdir(MEDIA)):
        rel = f"docs/guides/media/{name}"
        r = subprocess.run(["git", "ls-files", "--error-unmatch", rel],
                           cwd=ROOT, capture_output=True)
        assert r.returncode == 0, f"{rel} is not git-tracked: the export would drop it"
        r = subprocess.run(["git", "diff", "--quiet", "--", rel], cwd=ROOT)
        assert r.returncode == 0, f"{rel} has uncommitted changes"


def test_the_media_budget_of_the_shipped_folder():
    if not MEDIA.is_dir():
        pytest.skip("no media yet")
    total = sum((MEDIA / n).stat().st_size for n in os.listdir(MEDIA))
    assert total <= hq.MAX_MEDIA_FOLDER_BYTES
    problems = [p for n in sorted(os.listdir(MEDIA))
                for p in hq.media_problems(MEDIA / n)]
    assert not problems, problems


# --------------------------------------------------------------------------- #
# the clip rules on synthetic files
# --------------------------------------------------------------------------- #
def _gif(path, size=(600, 300), frames=60, ms=100, loop=None):
    Image = pytest.importorskip("PIL.Image")
    imgs = [Image.new("RGB", size, ((k * 4) % 256, 40, 90)) for k in range(frames)]
    kw = {"save_all": True, "append_images": imgs[1:], "duration": ms,
          "disposal": 1}
    if loop is not None:
        kw["loop"] = loop
    imgs[0].save(path, **kw)
    return path


def test_a_play_once_clip_passes(tmp_path):
    p = _gif(tmp_path / "ok-clip.gif")
    f = hq.media_facts(p)
    assert (f["width"], f["height"], f["frames"]) == (600, 300, 60)
    assert f["seconds"] == 6.0 and f["loop"] is None
    assert hq.media_problems(p) == []


def test_a_looping_short_wide_clip_is_refused(tmp_path):
    p = _gif(tmp_path / "bad-clip.gif", size=(640, 500), frames=20, loop=0)
    got = " | ".join(hq.media_problems(p))
    for word in ("640 px wide", "500 px high", "2.0 s", "loops"):
        assert word in got, got


def test_a_heavy_gif_is_refused(tmp_path):
    p = tmp_path / "heavy-clip.gif"
    p.write_bytes(b"GIF89a" + b"\0" * (hq.MAX_GIF_BYTES + 10))
    got = hq.media_problems(p)
    assert got and "MiB (a GIF may hold 1.5 MiB)" in got[0], got


def _sidecar(clip, **data):
    import json
    p = hq.sidecar_path(clip)
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_a_clip_sidecar_is_read_and_passes(tmp_path):
    clip = _gif(tmp_path / "ok-clip.gif", frames=60, ms=100)
    side = _sidecar(clip, duration_ms=6000,
                    frames_ms=[k * 100 for k in range(60)],
                    clicks_ms=[1200, 3400])
    assert side.name == "ok-clip.json"
    assert hq.read_sidecar(clip)["clicks_ms"] == [1200, 3400]
    assert hq.media_problems(side) == []


def test_no_sidecar_reads_as_none(tmp_path):
    clip = _gif(tmp_path / "ok-clip.gif")
    assert hq.read_sidecar(clip) is None
    hq.sidecar_path(clip).write_text("not json", encoding="utf-8")
    assert hq.read_sidecar(clip) is None


@pytest.mark.parametrize("field", ["keys", "cursor"])
def test_a_sidecar_that_carries_keys_or_the_pointer_is_refused(tmp_path, field):
    clip = _gif(tmp_path / "ok-clip.gif", frames=60, ms=100)
    side = _sidecar(clip, duration_ms=6000, frames_ms=[k * 100 for k in range(60)],
                    clicks_ms=[1200], **{field: [{"t_ms": 100, "key": "A"}]})
    got = hq.media_problems(side)
    assert len(got) == 1 and f"holds a '{field}' field" in got[0], got
    # the same sidecar without it passes
    _sidecar(clip, duration_ms=6000, frames_ms=[k * 100 for k in range(60)],
             clicks_ms=[1200], region=[0, 0, 800, 500], screen="S", fps=15,
             hand_driven=True)
    assert hq.media_problems(side) == []


def test_a_sidecar_that_does_not_fit_its_clip_is_refused(tmp_path):
    clip = _gif(tmp_path / "ok-clip.gif", frames=60, ms=100)
    side = _sidecar(clip, duration_ms=9000, frames_ms=[0, 100],
                    clicks_ms=[9500])
    got = " | ".join(hq.media_problems(side))
    for word in ("2 frame times for a clip of 60 frames",
                 "9000 ms for a clip of 6.0 s",
                 "clicks_ms is not a list of times inside the clip"):
        assert word in got, got
    orphan = tmp_path / "no-clip.json"
    orphan.write_text("{}", encoding="utf-8")
    assert "a sidecar with no clip" in hq.media_problems(orphan)[0]


# --------------------------------------------------------------------------- #
# the check command
# --------------------------------------------------------------------------- #
def _folder(tmp_path, card=CARD_B, with_clip=False):
    (tmp_path / "step9_other_guide.md").write_text("# O\n\n## Part\n",
                                                   encoding="utf-8")
    g = tmp_path / "step9_guide.md"
    g.write_text("# G\n\n" + card + "\n" + TAIL.replace(
        "## Second section", "## Second section\n\n## First section x"),
        encoding="utf-8")
    if with_clip:
        (tmp_path / "media").mkdir()
        _gif(tmp_path / "media" / "a-clip.gif")
    return g


def test_check_passes_a_good_guide(tmp_path):
    g = _folder(tmp_path)
    out = io.StringIO()
    assert hq.check([str(g)], out=out) == 0, out.getvalue()
    text = out.getvalue()
    assert "guides folder in use:" in text
    assert "card 1: Second card" in text and "OK" in text
    assert "#second-section" in text


def test_check_fails_a_refused_card_and_names_the_reason(tmp_path):
    g = _folder(tmp_path, card=CARD_B.replace("2. Click", "3. Click"))
    out = io.StringIO()
    assert hq.check([str(g)], out=out) == 1
    assert "out of order" in out.getvalue()


def test_check_fails_a_missing_clip_and_names_the_folder(tmp_path):
    a = CARD_A.replace("<!-- quick card | first-section -->",
                       "<!-- quick card | second-section -->")
    g = _folder(tmp_path, card=a)
    out = io.StringIO()
    assert hq.check([str(g)], out=out) == 1
    text = out.getvalue()
    assert "MISSING" in text and str(tmp_path / "media") in text


def test_check_passes_when_the_clip_is_there(tmp_path):
    a = CARD_A.replace("<!-- quick card | first-section -->",
                       "<!-- quick card | second-section -->")
    g = _folder(tmp_path, card=a, with_clip=True)
    out = io.StringIO()
    assert hq.check([str(g)], out=out) == 0, out.getvalue()
    assert "600x300, 6.0 s" in out.getvalue()


def test_check_needs_the_check_word():
    assert hq.main([]) == 2
    assert hq.main(["lint", "x.md"]) == 2


def test_a_quote_refusal_names_the_card_and_reads_plainly():
    a = _swap("Press **Place box**", 'Press "Place box"')
    (r,) = hq.parse_quick_blocks(_guide(a)).refusals
    assert r.title == "First card"
    assert r.reason == "a double quote; write on-screen names in bold, not in quotes"


def test_a_byte_order_mark_and_trailing_spaces_are_tolerated():
    text = "﻿" + _guide().replace(
        "<!-- quick card | first-section -->",
        "<!-- quick card | first-section -->  ").replace(
        "<!-- /quick -->", "<!-- /quick --> ", 1)
    g = hq.parse_quick_blocks(text)
    assert g.refusals == [] and [c.title for c in g.cards] == [
        "First card", "Second card"]
    assert hq.strip_quick_blocks(text).startswith("# A test guide\n\n")
