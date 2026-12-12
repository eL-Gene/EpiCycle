"""The quick-card format of the help guides: parser, checks and a check command.

A guide may open, right under its ``# Title`` line, with one or more QUICK
BLOCKS.  Each block is the card a ``?`` shows first: a title, one lead
sentence, at most five steps, an optional tip, an optional clip or still and
up to four related links.  The rest of the file is the full guide.

    <!-- quick card | the-heading-slug-the-fold-opens-at -->
    **Card title**

    > One sentence: what this is for.

    1. A step, the on-screen name in **bold**.
    2. A long step wraps onto the next line,
       indented by three spaces.

    Tip: one or two short sentences.

    ![A short caption.](media/a-clip-name.gif)

    Related: [Label](other_guide_3.md) · [Label](#a-heading-slug)
    <!-- /quick -->

One blank line separates the title and every part; the closing comment sits
on the line right after the last part.  A block that breaks a rule is
refused alone (its reason is returned, never raised); the guide's other cards
stay.  Blocks inside fenced code are examples, not blocks.

This module imports only the standard library (Pillow optionally, for the
clip figures), so the format tests can load it by file path without the
napari stack.  ``python -m napari_epicycle.ui_shell._help_quick check
GUIDE.md ...`` (or ``python _help_quick.py check ...``) prints every card,
its word counts, its clip and links, and every refusal; it exits 1 on any
error.
"""

import ast
import importlib.util
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------- limits
MAX_STEPS = 5
MAX_WORDS = 120          # lead + steps + tip + caption
MAX_LEAD_WORDS = 25
MAX_TIP_WORDS = 30
MAX_CAPTION_WORDS = 15
MAX_TITLE_CHARS = 32
MAX_CARDS = 12
MAX_RELATED = 4

#: clip rules: the media folder's budget and each file's frame
MEDIA_DIR = "media"
MAX_GIF_BYTES = int(1.5 * 1024 * 1024)
MAX_WEBP_BYTES = 3 * 1024 * 1024
MAX_MEDIA_FOLDER_BYTES = 15 * 1024 * 1024
CLIP_WIDTH = 600
CLIP_MAX_HEIGHT = 450
CLIP_MIN_SECONDS = 5.0
CLIP_MAX_SECONDS = 15.0
CLIP_EXTS = (".gif", ".webp")
STILL_EXTS = (".png",)
#: a clip's sidecar: ``<name>.json`` beside ``<name>.gif``, written by the
#: recorder; the player puts a tick on its seek bar at each recorded click
SIDECAR_EXT = ".json"
#: fields a shipped sidecar may never hold: what was typed and where the
#: pointer went while recording (a hand-recorded take logs both)
PRIVATE_SIDECAR_KEYS = ("keys", "cursor")

#: the guides README describes the format; it is not a guide
NOT_A_GUIDE = frozenset({"README.md"})

# ------------------------------------------------------------------- patterns
_OPEN_RE = re.compile(r"^<!-- quick card(?: \| ([a-z0-9][a-z0-9_-]*))? -->\s*$")
_OPEN_LIKE_RE = re.compile(r"^\s*<!--\s*quick\b")
_CLOSE_RE = re.compile(r"^<!-- /quick -->\s*$")
_CLOSE_LIKE_RE = re.compile(r"^\s*<!--\s*/\s*quick\b")
_TITLE_RE = re.compile(r"^\*\*([^*]+)\*\*$")
_STEP_RE = re.compile(r"^(\d+)\. (\S.*)$")
_STEP_CONT_RE = re.compile(r"^   (\S.*)$")
_MEDIA_RE = re.compile(
    r"^!\[([^\]]*)\]\(([^)\s]+)(?: '(rec:[0-9a-f]{7,40})')?\)$")
_REC_DOUBLE_RE = re.compile(r'^!\[[^\]]*\]\([^)\s]+ "rec:')
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MEDIA_NAME_RE = re.compile(r"^media/[a-z0-9]+(?:-[a-z0-9]+)*\.(?:gif|webp|png)$")
_LINK_RE = re.compile(r"^\[([^\]]+)\]\(([^)\s]+)\)$")
_TARGET_RE = re.compile(
    r"^(?:(?P<file>[A-Za-z0-9][A-Za-z0-9_-]*\.md)(?:#(?P<fslug>[\w-]+))?"
    r"|#(?P<slug>[\w-]+))$")
_ANY_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")
_HTML_RE = re.compile(r"<[A-Za-z/!]")
#: a code word: a snake name, digits too (``refined_01``)
_SNAKE_RE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")
_SPACED_KEY_RE = re.compile(r"\b(?:Shift|Alt|Ctrl) \+ ")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_ATX_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")
_QUOTES = ('"', "“", "”")
_RELATED_SEP = " · "

# part kinds, in the order a block holds them
LEAD, STEPS, TIP, MEDIA, RELATED = "lead", "steps", "tip", "media", "related"
_ORDER = (LEAD, STEPS, TIP, MEDIA, RELATED)


def _part_kind(line: str):
    """The part a line OPENS, or None."""
    if line.startswith("> ") or line == ">":
        return LEAD
    if _STEP_RE.match(line):
        return STEPS
    if line.startswith("Tip:"):
        return TIP
    if line.startswith("!["):
        return MEDIA
    if line.startswith("Related:"):
        return RELATED
    return None


# --------------------------------------------------------------------- model
@dataclass
class QuickCard:
    """One valid quick block.  ``index`` counts every block, refused or not,
    from 1, in file order."""
    index: int
    title: str
    slug: str | None
    lead: str
    steps: list
    tip: str = ""
    media: str = ""          # the path as written, ``media/name.gif``
    caption: str = ""
    rec: str = ""            # the commit the clip was recorded at, or ""
    related: list = field(default_factory=list)   # [(label, target)]
    words: dict = field(default_factory=dict)     # per part + "total"

    @property
    def is_clip(self) -> bool:
        return self.media.lower().endswith(CLIP_EXTS)


@dataclass
class Refusal:
    index: int               # the block's number, from 1
    title: str | None        # its TITLE when one could be read
    reason: str

    def line(self, guide: str) -> str:
        return f"[HELP] quick card refused: {guide} card {self.index}: {self.reason}"


@dataclass
class ParsedGuide:
    h1: str
    cards: list
    refusals: list
    n_blocks: int

    def card_by_title(self, title):
        for c in self.cards:
            if c.title == title:
                return c
        return None

    def card_by_slug(self, slug):
        for c in self.cards:
            if c.slug == slug:
                return c
        return None


# ------------------------------------------------------------------- helpers
def count_words(text: str) -> int:
    """Words as the limits count them: ``**`` / ``*`` removed; symbols
    (``+ · ▸ ↺ → ×``) are not words; a hyphen or apostrophe inside a word
    keeps it one word."""
    text = text.replace("**", "").replace("*", "")
    return len(_WORD_RE.findall(text))


def bold_names(card) -> set:
    """Every ``**bold**`` run of a card's visible text (lead, steps, tip,
    caption): the on-screen names it promises.  The title line and the
    Related labels are not names."""
    out = set()
    for text in (card.lead, *card.steps, card.tip, card.caption):
        out.update(m.strip() for m in _BOLD_RE.findall(text or ""))
    return out


def plain_text(text: str) -> str:
    """The visible words with the emphasis marks removed (chip labels)."""
    return text.replace("**", "").replace("*", "")


def to_rich_text(text: str, strong_color: str = "#ececec") -> str:
    """Card text as Qt rich text: ``&``, ``<``, ``>`` become entities FIRST,
    then ``**bold**`` and ``*italic*`` become spans."""
    text = (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))
    text = re.sub(
        r"\*\*(.+?)\*\*",
        lambda m: (f'<span style="color:{strong_color}; font-weight:600;">'
                   f"{m.group(1)}</span>"), text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    return text


def github_slug(heading: str) -> str:
    """GitHub's heading id: inline marks stripped, lower case, every
    character that is not a word character, a space or a hyphen deleted,
    each space a hyphen.  (Repeats are numbered by ``heading_slugs``.)"""
    s = heading.replace("**", "").replace("*", "").replace("`", "")
    s = s.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)
    return s.replace(" ", "-")


def _fence_mask(lines):
    """[True for a line inside (or opening / closing) fenced code]."""
    mask, fence = [], None
    for ln in lines:
        m = _FENCE_RE.match(ln)
        if fence is None:
            if m:
                fence = m.group(1)
                mask.append(True)
                continue
            mask.append(False)
        else:
            mask.append(True)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                    and not ln.strip()[len(m.group(1)):].strip():
                fence = None
    return mask


def heading_slugs(markdown: str, levels=(2, 3)):
    """[(level, text, slug)] of the ATX headings at *levels*, in order,
    fenced code skipped.  Repeats get ``-1``, ``-2`` ... counted over every
    ATX heading, as GitHub counts them.  A ``---`` line is never read as a
    setext underline."""
    lines = markdown.splitlines()
    mask = _fence_mask(lines)
    seen: dict = {}
    out = []
    for ln, fenced in zip(lines, mask):
        if fenced:
            continue
        m = _ATX_RE.match(ln)
        if not m:
            continue
        level, text = len(m.group(1)), m.group(2)
        base = github_slug(text)
        n = seen.get(base, 0)
        slug = base if n == 0 else f"{base}-{n}"
        seen[base] = n + 1
        if level in levels:
            out.append((level, text.replace("**", "").replace("`", ""), slug))
    return out


# ------------------------------------------------------------- the blocks
@dataclass
class _Block:
    index: int
    open_at: int             # line index of the opener
    close_at: int | None     # line index of the closer, None when unclosed
    slug: str | None
    opener_ok: bool


def _find_blocks(lines, mask):
    """Every block opener outside fenced code, with its closer."""
    blocks = []
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]
        if mask[i] or not _OPEN_LIKE_RE.match(ln):
            i += 1
            continue
        m = _OPEN_RE.match(ln)
        close_at = None
        j = i + 1
        while j < n:
            if not mask[j] and _OPEN_LIKE_RE.match(lines[j]):
                break
            if not mask[j] and (_CLOSE_RE.match(lines[j])
                                or _CLOSE_LIKE_RE.match(lines[j])):
                close_at = j
                break
            j += 1
        blocks.append(_Block(len(blocks) + 1, i, close_at,
                             m.group(1) if m else None, m is not None))
        i = (close_at + 1) if close_at is not None else j
    return blocks


def _h1_index(lines, mask):
    for k, ln in enumerate(lines):
        if mask[k] or not ln.strip():
            continue
        return k if re.match(r"^# \S", ln) else None
    return None


def _visible_problem(text: str, what: str):
    """The visible-text rules (title, lead, steps, tip, caption, labels)."""
    if _ANY_LINK_RE.search(text):
        return f"a link in the {what}: links belong on the Related: line only"
    if "`" in text:
        return f"a backtick in the {what}: write on-screen names in **bold**"
    if _HTML_RE.search(text):
        return f"HTML in the {what}: write plain words"
    m = _SNAKE_RE.search(text)
    if m:
        return f"a code word ({m.group(0)}) in the {what}: write plain words"
    if _SPACED_KEY_RE.search(text):
        return (f"a key spelt with spaces in the {what}: write Shift+click, "
                f"Alt+click, Ctrl+click (no spaces), as the page does")
    return None


def _parse_block(lines, blk: _Block):
    """(QuickCard, None) or (None, Refusal)."""
    title = None

    def refuse(reason):
        return None, Refusal(blk.index, title, reason)

    nxt = lines[blk.open_at + 1] if blk.open_at + 1 < len(lines) else ""
    tm0 = _TITLE_RE.match(nxt.rstrip())
    if tm0:
        title = tm0.group(1).strip()      # named in every refusal below
    if blk.close_at is None:
        return refuse("the block has no <!-- /quick --> line")
    body = lines[blk.open_at:blk.close_at + 1]
    for ln in body:
        if _REC_DOUBLE_RE.match(ln):
            return refuse("write the recorded-at mark in single quotes, "
                          "'rec:SHA': a double quote would be read as a "
                          "sentence quoted from the screen")
        if any(q in ln for q in _QUOTES):
            return refuse("a double quote; write on-screen names in bold, "
                          "not in quotes")
    if not blk.opener_ok:
        return refuse("the opener must read <!-- quick card --> or "
                      "<!-- quick card | heading-slug -->")
    if not _CLOSE_RE.match(lines[blk.close_at]):
        return refuse("the closer must read <!-- /quick -->")
    inner = lines[blk.open_at + 1:blk.close_at]
    if not inner:
        return refuse("an empty block")
    tm = _TITLE_RE.match(inner[0])
    if not tm:
        return refuse("the line after the opener must be the bold title, "
                      "**Like this**")
    title = tm.group(1).strip()
    if len(title) > MAX_TITLE_CHARS:
        return refuse(f"the title has {len(title)} characters "
                      f"(at most {MAX_TITLE_CHARS})")
    prob = _visible_problem(title, "title")
    if prob:
        return refuse(prob)
    rest = inner[1:]
    if not rest:
        return refuse("no lead line and no steps")
    if rest[0].strip():
        return refuse("a blank line is missing after the title")
    if not rest[-1].strip():
        return refuse("a blank line before <!-- /quick -->: the closer goes "
                      "right after the last part")
    # groups of lines between single blank lines
    groups, cur = [], []
    for ln in rest[1:]:
        if ln.strip():
            if ln != ln.rstrip():
                ln = ln.rstrip()
            cur.append(ln)
        else:
            if not cur:
                return refuse("two blank lines in a row: one blank line "
                              "separates the parts")
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    found = {}
    last_rank = -1
    for g in groups:
        head = g[0]
        if head.strip() in ("---", "***", "___"):
            return refuse("a --- line inside a block")
        kind = _part_kind(head)
        if kind is None:
            if re.match(r"^\s*([-*+]|\d+\.)\s", head):
                return refuse("a nested or bulleted list: steps are "
                              "1. 2. 3. at the start of the line")
            return refuse(f"a line that is no part: {head.strip()[:40]}")
        if kind in found:
            if kind == STEPS:
                return refuse("a blank line between two steps: the steps "
                              "follow each other with no blank line")
            return refuse({LEAD: "two lead lines", TIP: "two tips",
                           MEDIA: "two clips or stills",
                           RELATED: "two Related: lines"}[kind])
        rank = _ORDER.index(kind)
        if rank < last_rank:
            return refuse("the parts are out of order: lead, steps, Tip:, "
                          "the clip, Related:")
        last_rank = rank
        # a part marker inside the group means a missing blank line
        for ln in g[1:]:
            other = _part_kind(ln)
            if kind == STEPS and other == STEPS:
                continue
            if kind == LEAD and other == LEAD:
                continue
            if other is not None:
                return refuse(f"a blank line is missing before "
                              f"{ln.strip()[:12]}")
        found[kind] = g

    if LEAD not in found:
        return refuse("no lead line (> One sentence.)")
    if STEPS not in found:
        return refuse("no steps")

    # lead
    lead_parts = []
    for ln in found[LEAD]:
        if not ln.startswith("> "):
            return refuse("a lead line that does not start with > and a space")
        lead_parts.append(ln[2:].strip())
    lead = " ".join(lead_parts)

    # steps
    steps = []
    for ln in found[STEPS]:
        m = _STEP_RE.match(ln)
        if m:
            if int(m.group(1)) != len(steps) + 1:
                return refuse(f"step {m.group(1)} is out of order: number the "
                              f"steps 1, 2, 3 ...")
            steps.append(m.group(2).strip())
            continue
        c = _STEP_CONT_RE.match(ln)
        if c:
            if re.match(r"^([-*+]|\d+\.)\s", c.group(1)):
                return refuse("a nested or bulleted list: steps are "
                              "1. 2. 3. at the start of the line")
            steps[-1] += " " + c.group(1).strip()
            continue
        if re.match(r"^\s*([-*+]|\d+\.)\s", ln):
            return refuse("a nested or bulleted list: steps are "
                          "1. 2. 3. at the start of the line")
        return refuse("a step's next line must be indented by 3 spaces")
    if len(steps) > MAX_STEPS:
        return refuse(f"{len(steps)} steps (at most {MAX_STEPS})")

    # tip
    tip = ""
    if TIP in found:
        g = found[TIP]
        if not g[0].startswith("Tip: "):
            return refuse("the tip must start with Tip: and a space")
        tip = " ".join([g[0][5:].strip()] + [ln.strip() for ln in g[1:]])

    # media
    media = caption = rec = ""
    if MEDIA in found:
        g = found[MEDIA]
        if len(g) > 1:
            return refuse("the clip line is one line: ![caption](media/name.gif)")
        m = _MEDIA_RE.match(g[0])
        if not m:
            return refuse("the clip line must read ![caption](media/name.gif)")
        caption, media = m.group(1).strip(), m.group(2)
        rec = (m.group(3) or "")[4:]
        if not _MEDIA_NAME_RE.match(media):
            return refuse(f"the clip name {media} breaks the rule: "
                          f"media/lower-case-with-hyphens.gif, .webp or .png")

    # related
    related = []
    if RELATED in found:
        g = found[RELATED]
        if not g[0].startswith("Related: "):
            return refuse("the related line must start with Related: and a space")
        joined = " ".join([g[0][9:].strip()] + [ln.strip() for ln in g[1:]])
        items = [s.strip() for s in joined.split(_RELATED_SEP)]
        if len(items) > MAX_RELATED:
            return refuse(f"{len(items)} related links (at most {MAX_RELATED})")
        for it in items:
            lm = _LINK_RE.match(it)
            if not lm:
                return refuse(f"a related link that is not [Label](target): "
                              f"{it[:40]} (separate links with ·)")
            label, target = lm.group(1).strip(), lm.group(2)
            if not _TARGET_RE.match(target):
                return refuse(f"a related target that is not file.md, "
                              f"file.md#slug or #slug: {target}")
            related.append((label, target))

    # visible text rules
    for what, text in (("lead", lead), ("tip", tip), ("caption", caption)):
        prob = _visible_problem(text, what)
        if prob:
            return refuse(prob)
    for k, s in enumerate(steps, 1):
        prob = _visible_problem(s, f"step {k}")
        if prob:
            return refuse(prob)
    for label, _t in related:
        prob = _visible_problem(label, "related label")
        if prob:
            return refuse(prob)

    words = {"lead": count_words(lead),
             "steps": sum(count_words(s) for s in steps),
             "tip": count_words(tip), "caption": count_words(caption)}
    words["total"] = sum(words.values())
    if words["lead"] > MAX_LEAD_WORDS:
        return refuse(f"the lead has {words['lead']} words "
                      f"(at most {MAX_LEAD_WORDS})")
    if words["tip"] > MAX_TIP_WORDS:
        return refuse(f"the tip has {words['tip']} words "
                      f"(at most {MAX_TIP_WORDS})")
    if words["caption"] > MAX_CAPTION_WORDS:
        return refuse(f"the caption has {words['caption']} words "
                      f"(at most {MAX_CAPTION_WORDS})")
    if words["total"] > MAX_WORDS:
        return refuse(f"the card has {words['total']} words "
                      f"(at most {MAX_WORDS} over lead, steps, tip and caption)")
    return QuickCard(index=blk.index, title=title, slug=blk.slug, lead=lead,
                     steps=steps, tip=tip, media=media, caption=caption,
                     rec=rec, related=related, words=words), None


def parse_quick_blocks(text: str) -> ParsedGuide:
    """Every quick block of a guide: the valid cards and one refusal per
    refused block.  Never raises on a malformed guide."""
    lines = text.lstrip("\ufeff").splitlines()
    mask = _fence_mask(lines)
    h1_at = _h1_index(lines, mask)
    h1 = lines[h1_at][2:].strip() if h1_at is not None else ""
    blocks = _find_blocks(lines, mask)
    cards, refusals = [], []
    expected = (h1_at + 2) if h1_at is not None else None
    chain_ok = expected is not None
    titles = set()
    for blk in blocks:
        in_place = (chain_ok and blk.open_at == expected
                    and not lines[blk.open_at - 1].strip())
        if not in_place:
            chain_ok = False
            reason = ("the block is not directly under the # Title line "
                      "(one blank line after the title, one between blocks)"
                      if h1_at is not None else
                      "the guide has no # Title line above its blocks")
            # still read its title for the message, when it has one
            nxt = lines[blk.open_at + 1] if blk.open_at + 1 < len(lines) else ""
            tm = _TITLE_RE.match(nxt)
            refusals.append(Refusal(blk.index, tm.group(1) if tm else None, reason))
            continue
        if blk.close_at is not None:
            expected = blk.close_at + 2
        else:
            chain_ok = False
        card, ref = _parse_block(lines, blk)
        if ref is not None:
            refusals.append(ref)
            continue
        if card.title in titles:
            refusals.append(Refusal(blk.index, card.title,
                                    f"a second card titled {card.title}"))
            continue
        if len(cards) >= MAX_CARDS:
            refusals.append(Refusal(blk.index, card.title,
                                    f"more than {MAX_CARDS} cards in one guide"))
            continue
        titles.add(card.title)
        cards.append(card)
    return ParsedGuide(h1=h1, cards=cards, refusals=refusals,
                       n_blocks=len(blocks))


def strip_quick_blocks(text: str) -> str:
    """The full guide: every closed block (opener to closer, plus the blank
    line after it) removed, nothing else.  The ``# Title`` line and every
    ``---`` stay; fenced examples stay."""
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = text.splitlines(keepends=True)
    bare = [ln.rstrip("\r\n") for ln in lines]
    mask = _fence_mask(bare)
    drop = set()
    for blk in _find_blocks(bare, mask):
        if blk.close_at is None:
            continue
        end = blk.close_at
        if end + 1 < len(bare) and not bare[end + 1].strip():
            end += 1
        drop.update(range(blk.open_at, end + 1))
    return "".join(ln for k, ln in enumerate(lines) if k not in drop)


# ------------------------------------------------------------------ media
def media_facts(path) -> dict:
    """What a clip or still is: bytes, and with Pillow the size, the length
    in seconds, the frame count and the loop setting (``None`` = no loop
    extension = plays once)."""
    p = Path(path)
    facts = {"path": str(p), "bytes": p.stat().st_size}
    try:
        from PIL import Image
    except Exception:
        return facts
    with Image.open(p) as im:
        facts["width"], facts["height"] = im.size
        n = getattr(im, "n_frames", 1)
        facts["frames"] = n
        loop = im.info.get("loop")
        total = 0
        if n > 1:
            for k in range(n):
                im.seek(k)
                total += int(im.info.get("duration", 0) or 0)
        facts["seconds"] = round(total / 1000.0, 2)
        facts["loop"] = loop
    return facts


def media_problems(path) -> list:
    """The clip rules a file breaks (empty = fine)."""
    p = Path(path)
    out = []
    ext = p.suffix.lower()
    if ext == SIDECAR_EXT:
        return sidecar_problems(p)
    size = p.stat().st_size
    if ext == ".gif" and size > MAX_GIF_BYTES:
        out.append(f"{p.name}: {size / 2**20:.2f} MiB (a GIF may hold 1.5 MiB)")
    if ext == ".webp" and size > MAX_WEBP_BYTES:
        out.append(f"{p.name}: {size / 2**20:.2f} MiB (a WebP may hold 3 MiB)")
    try:
        f = media_facts(p)
    except Exception as exc:
        out.append(f"{p.name}: cannot be read as an image ({exc})")
        return out
    if ext in CLIP_EXTS and "width" in f and f.get("frames", 1) > 1:
        if f["width"] != CLIP_WIDTH:
            out.append(f"{p.name}: {f['width']} px wide (clips are {CLIP_WIDTH} px)")
        if f["height"] > CLIP_MAX_HEIGHT:
            out.append(f"{p.name}: {f['height']} px high (at most {CLIP_MAX_HEIGHT})")
        if not (CLIP_MIN_SECONDS <= f["seconds"] <= CLIP_MAX_SECONDS):
            out.append(f"{p.name}: {f['seconds']} s (clips run 5-15 s)")
        loop = f.get("loop")
        plays_once = (loop is None) if ext == ".gif" else (loop == 1)
        if not plays_once:
            out.append(f"{p.name}: loops (loop={loop}); a clip plays once "
                       f"(ffmpeg: -loop -1)")
    return out


def sidecar_path(clip) -> Path:
    """Where a clip's sidecar lives: the clip's name with ``.json``."""
    return Path(clip).with_suffix(SIDECAR_EXT)


def read_sidecar(clip):
    """A clip's sidecar as a dict, or None when it is absent or unreadable.

    The sidecar holds ``duration_ms`` (the clip's length), ``frames_ms``
    (when each frame of the written file starts) and ``clicks_ms`` (when
    each recorded click happens), all in the clip's own time."""
    p = sidecar_path(clip)
    try:
        if not p.is_file():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _clip_of_sidecar(path: Path):
    for ext in CLIP_EXTS:
        c = path.with_suffix(ext)
        if c.is_file():
            return c
    return None


def sidecar_problems(path) -> list:
    """What is wrong with a clip's sidecar (empty = fine): it is not a JSON
    object, its clip is missing, or its times do not fit its clip."""
    p = Path(path)
    clip = _clip_of_sidecar(p)
    if clip is None:
        return [f"{p.name}: a sidecar with no clip of the same name"]
    data = read_sidecar(clip)
    if data is None:
        return [f"{p.name}: not a JSON object"]
    out = []
    # a sidecar ships with the guides: it holds times only, never what was
    # typed or where the pointer went while the clip was recorded
    for key in PRIVATE_SIDECAR_KEYS:
        if key in data:
            out.append(f"{p.name}: holds a {key!r} field (a sidecar ships with the "
                       f"guides; keys and pointer positions stay with the recording)")
    dur = data.get("duration_ms")
    frames = data.get("frames_ms")
    clicks = data.get("clicks_ms")
    nums = (int, float)
    if not isinstance(dur, nums) or dur <= 0:
        out.append(f"{p.name}: duration_ms is missing or not positive")
        return out
    if not isinstance(frames, list) or not all(isinstance(t, nums) for t in frames):
        out.append(f"{p.name}: frames_ms is not a list of times")
    if not isinstance(clicks, list) or not all(
            isinstance(t, nums) and 0 <= t <= dur for t in clicks):
        out.append(f"{p.name}: clicks_ms is not a list of times inside the clip")
    try:
        f = media_facts(clip)
    except Exception:
        f = {}
    if isinstance(frames, list) and "frames" in f and len(frames) != f["frames"]:
        out.append(f"{p.name}: {len(frames)} frame times for a clip of "
                   f"{f['frames']} frames (record it again)")
    if "seconds" in f and abs(f["seconds"] * 1000 - dur) > 50:
        out.append(f"{p.name}: {dur} ms for a clip of {f['seconds']} s "
                   f"(record it again)")
    return out


# --------------------------------------------------------------- the guides
def guides_folder() -> Path:
    """The folder the app reads guides from (``_guides.guides_dir``), loaded
    by file path so the napari stack is never imported."""
    here = Path(__file__).resolve().parent / "_guides.py"
    spec = importlib.util.spec_from_file_location("_epicycle_guides", here)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.guides_dir()


def shipped_guides(folder) -> list:
    """Every guide file in *folder* (the README excluded by name)."""
    folder = Path(folder)
    return sorted(p for p in folder.glob("*.md") if p.name not in NOT_A_GUIDE)


def _slugs_of(path: Path):
    text = path.read_text(encoding="utf-8")
    return {s for _l, _t, s in heading_slugs(strip_quick_blocks(text))}


def validate_guide(path, folder=None) -> list:
    """Every error of a guide's quick blocks: refusals, a SLUG or a Related
    target that does not resolve, a clip that is not in the media folder
    under its exact name, a clip that breaks the clip rules.  Empty = fine."""
    path = Path(path)
    folder = Path(folder) if folder is not None else path.parent
    text = path.read_text(encoding="utf-8")
    parsed = parse_quick_blocks(text)
    errors = [f"card {r.index}: {r.reason}" for r in parsed.refusals]
    own = {s for _l, _t, s in heading_slugs(strip_quick_blocks(text))}
    media_dir = folder / MEDIA_DIR
    try:
        present = set(os.listdir(media_dir))
    except OSError:
        present = set()
    for c in parsed.cards:
        tag = f"card {c.index} ({c.title})"
        if c.slug and c.slug not in own:
            errors.append(f"{tag}: the opener's slug #{c.slug} is no ## or ### "
                          f"heading of this guide")
        for label, target in c.related:
            m = _TARGET_RE.match(target)
            if m.group("slug"):
                if m.group("slug") not in own:
                    errors.append(f"{tag}: Related {label} -> {target}: no such "
                                  f"heading in this guide")
                continue
            tfile = folder / m.group("file")
            if m.group("file") not in os.listdir(folder):
                errors.append(f"{tag}: Related {label} -> {target}: no file "
                              f"{m.group('file')} in {folder}")
                continue
            fslug = m.group("fslug")
            if fslug and fslug not in _slugs_of(tfile):
                errors.append(f"{tag}: Related {label} -> {target}: no such "
                              f"heading in {m.group('file')}")
        if c.media:
            name = c.media.split("/", 1)[1]
            if name not in present:
                errors.append(f"{tag}: clip MISSING: {name} is not in {media_dir}")
            else:
                errors.extend(f"{tag}: {p}" for p in media_problems(media_dir / name))
    return errors


def _add_test_word_lists(repo_root: Path):
    """The banned words and retired phrases of the Add guide's parity test,
    read from the test file itself (so they never drift); None outside a
    repo checkout."""
    test = repo_root / "tests" / "annotator" / "test_add_guide_parity.py"
    if not test.is_file():
        return None
    tree = ast.parse(test.read_text(encoding="utf-8"))
    banned, retired = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name == "test_the_guide_names_no_banned_word":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.For) and isinstance(sub.iter, ast.Tuple):
                        banned += [e.value for e in sub.iter.elts
                                   if isinstance(e, ast.Constant)]
            if node.name == "test_a_retired_claim_is_not_back":
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call) and len(dec.args) == 2 \
                            and isinstance(dec.args[1], ast.List):
                        retired += [e.value for e in dec.args[1].elts
                                    if isinstance(e, ast.Constant)]
    return banned, retired


def _git(cwd, *args):
    import subprocess
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def rec_warning(path, card):
    """None when the card's bold names are the same as in the guide at the
    commit its clip was recorded at; else a sentence saying what changed (or
    why it could not be compared).  The clip may show controls the card no
    longer names."""
    path = Path(path).resolve()
    tag = f"card {card.index} ({card.title})"
    top = _git(path.parent, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        return f"{tag}: not in a git checkout; the clip mark rec:{card.rec} is not checked"
    root = Path(top.stdout.strip())
    try:
        rel = path.relative_to(root.resolve()).as_posix()
    except ValueError:
        return (f"{tag}: {path} is outside the checkout {root}; the clip mark "
                f"rec:{card.rec} is not checked")
    old = _git(root, "show", f"{card.rec}:{rel}")
    if old.returncode != 0:
        return (f"{tag}: cannot read {rel} at rec:{card.rec} "
                f"({old.stderr.strip()[:80]})")
    then = parse_quick_blocks(old.stdout)
    before = then.card_by_title(card.title)
    if before is None:
        same = [c for c in then.cards if c.index == card.index]
        before = same[0] if same else None
    if before is None:
        return (f"{tag}: no such card in {rel} at rec:{card.rec}; check the "
                f"clip still shows what the card says")
    now, was = bold_names(card), bold_names(before)
    if now == was:
        return None
    added = ", ".join(sorted(now - was)) or "none"
    gone = ", ".join(sorted(was - now)) or "none"
    return (f"{tag}: its bold names changed since the clip was recorded at "
            f"rec:{card.rec} (added: {added}; removed: {gone}); check the clip "
            f"still shows them, or record it again")


def _card_text(c: QuickCard) -> str:
    return " ".join([c.title, c.lead, *c.steps, c.tip, c.caption,
                     *(lbl for lbl, _t in c.related)])


def check(paths, out=None) -> int:
    """The check command: 0 when every named guide is clean, else 1."""
    out = out or sys.stdout
    try:
        folder_in_use = guides_folder()
        installed = folder_in_use.parent.name == "napari_epicycle"
        print(f"guides folder in use: {folder_in_use} "
              f"({'the installed copy' if installed else 'the repo folder'})",
              file=out)
    except Exception as exc:                      # pragma: no cover
        print(f"guides folder in use: unknown ({exc})", file=out)
    repo_root = Path(__file__).resolve().parents[2]
    lists = _add_test_word_lists(repo_root)
    bad = 0
    for raw in paths:
        p = Path(raw)
        print(f"\n== {p}", file=out)
        if not p.is_file():
            print(f"  ERROR: no such file", file=out)
            bad += 1
            continue
        text = p.read_text(encoding="utf-8")
        parsed = parse_quick_blocks(text)
        print(f"  # {parsed.h1}  ({parsed.n_blocks} blocks, "
              f"{len(parsed.cards)} cards)", file=out)
        for c in parsed.cards:
            w = c.words
            print(f"  card {c.index}: {c.title}  [{w['total']}/{MAX_WORDS} words: "
                  f"lead {w['lead']}, steps {w['steps']}, tip {w['tip']}, "
                  f"caption {w['caption']}]  opens at #{c.slug or '(top)'}",
                  file=out)
            if c.media:
                mp = p.parent / c.media
                if c.media.split("/", 1)[1] in (os.listdir(p.parent / MEDIA_DIR)
                                                if (p.parent / MEDIA_DIR).is_dir()
                                                else ()):
                    f = media_facts(mp)
                    print(f"    clip {c.media}: {f.get('width', '?')}x"
                          f"{f.get('height', '?')}, {f.get('seconds', '?')} s, "
                          f"{f['bytes'] / 2**20:.2f} MiB, loop={f.get('loop')}",
                          file=out)
                else:
                    print(f"    clip {c.media}: MISSING (searched "
                          f"{p.parent / MEDIA_DIR})", file=out)
            for label, target in c.related:
                print(f"    related {label} -> {target}", file=out)
        errors = validate_guide(p, p.parent)
        for c in parsed.cards:
            if c.rec:
                warn = rec_warning(p, c)
                if warn:
                    print(f"  WARNING: {warn}", file=out)
        if lists is not None:
            banned, retired = lists
            for c in parsed.cards:
                low = _card_text(c).lower()
                hits = [w for w in banned if w in f" {low} "]
                hits += [ph for ph in retired if ph in _card_text(c)]
                for h in hits:
                    msg = f"card {c.index} ({c.title}): the Add guide's test refuses {h.strip()!r}"
                    if p.name == "annotator_3d_add.md":
                        errors.append(msg)
                    else:
                        print(f"  note: {msg}", file=out)
        print("  headings:", file=out)
        for level, t, s in heading_slugs(strip_quick_blocks(text)):
            print(f"    {'#' * level} {t}  ->  #{s}", file=out)
        for e in errors:
            print(f"  ERROR: {e}", file=out)
        if errors:
            bad += 1
        else:
            print("  OK", file=out)
    return 1 if bad else 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] != "check" or len(argv) < 2:
        print("usage: python -m napari_epicycle.ui_shell._help_quick check "
              "GUIDE.md [GUIDE.md ...]", file=sys.stderr)
        return 2
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass
    return check(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
