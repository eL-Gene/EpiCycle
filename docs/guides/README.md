# Writing the help guides and their how-tos

This folder holds the guides the `?` buttons open, one Markdown file per
button, and `media/`, the short clips and stills the how-tos show.  This page
is not a guide: no `?` opens it, and the guide checks skip it.

A guide can open with one or more **how-tos**: a title, one sentence, at
most five steps, a tip, a clip and up to four links.  The `?` window opens on
the first how-to; **Read the full guide** under it shows the rest of the file.
A guide with no how-to opens as plain text, as before.

**What a reader sees behind the fold.**  The full guide opens folded by
`##` section: each section shows one row, its heading with a word count at
the right and its first sentence under it, cut to one line.  Only the first
`##` section and the one the how-to points at (its SLUG, or the section a
link names) are open on arrival.  A click on a row, or Tab to its heading
and Enter, opens or folds that section; the list at the left, **On this
page**, lights the open sections, opens the one you click and folds the one
it opened before, and has **Expand all** for reading the whole file.  So
write the first `##` section as the short account of how the tool works,
and start every `##` section with a sentence that says what it is for: that
sentence is all a folded section shows.  The text is set at 11 pt with
generous line spacing, and a `---` line draws nothing: the window draws a
thin line above every open section itself.  What the rest of the Markdown
turns into is under *The full guide's look* below.

## Where the how-tos go

Directly under the guide's `# Title` line: one blank line after the title,
one blank line between how-tos, then the rest of the guide.  Each how-to is
one block (the code still calls it a quick card, hence the opener):

```
<!-- quick card | the-heading-slug -->
**How-to title**

> One sentence: what this is for.

1. A step, the on-screen name in **bold**.
2. A long step goes on over the next line,
   indented by three spaces.

Tip: one or two short sentences.

![A short caption.](media/a-clip-name.gif 'rec:1a2b3c4')

Related: [A label](#a-heading-slug) · [Another guide](step3_curation_curate.md)
<!-- /quick -->
```

- **The opener** is `<!-- quick card -->` or `<!-- quick card | SLUG -->`.  The
  SLUG is the heading **Read the full guide** opens at: the heading's id as
  GitHub writes it (lower case, punctuation dropped, spaces as hyphens, so
  `## Cells — Markers` is `cells--markers`).  The check command lists every
  heading's slug.
- **The title** is the bold line right after the opener: at most 32
  characters, unique in the guide.  It is the how-to's chip in the window.
- **The parts**, in this order, one blank line before each: the lead line
  (`> `, exactly one), the steps (`1.` to `5.`, numbered in order, no blank
  line between them), `Tip:` (none or one), the clip or still (none or one,
  one line), `Related:` (none or one, one to four links separated by ` · `).
  The closer `<!-- /quick -->` goes on the line right after the last part.
- **A line that goes on** over the next line: a step's next line is indented
  by three spaces, the lead's next line starts with `> `, the tip's and
  Related's next lines are not indented.

## The rules every how-to keeps

1. **No double quotes** (straight or curly), anywhere in the block.  Every
   sentence a guide puts in double quotes is checked against the words the
   page really shows, so a quote in a how-to would have to be one of them.
   Write on-screen names in **bold** instead.  Apostrophes are fine.
2. **Every bold name is a real control on the guide's own page**: a button,
   a row label, a menu item, a tab, as the page spells it (**Place box**,
   **Accept (n)**, **Save Curation**).  A test reads the page's code and fails
   on a bold name it cannot find.  Keys and clicks (**Shift+click**,
   **Ctrl+Z**, **Esc**) and the symbols the screen shows (↺ ▸ → ×) are
   allowed.  When a control is renamed, its how-to changes in the same change.
3. **Keys and clicks are written as the page's hint line writes them**:
   `Shift+click`, `Alt+click`, `Ctrl+click`, `Ctrl+Z`, no spaces.
4. **Plain words only** in the visible text: no link outside `Related:`, no
   backtick, no HTML, no `snake_case` word.
5. **Limits**: at most 5 steps; at most 120 words over the lead, the steps,
   the tip and the caption (the title and the Related labels do not count);
   the lead at most 25 words, the tip 30, the caption 15; at most 12 how-tos in a
   guide.  A word is a run of letters or digits (a hyphen or an apostrophe
   inside keeps it one word); `**`, `*` and symbols are not words.
6. **One bad how-to is refused alone.**  The window leaves it out and shows
   the others; in a repository checkout the window's top band says which
   one and why.  The check command and the tests fail on the same reason,
   so a refused how-to never ships.
7. **Links**: `[Label](#slug)` is a heading of this guide (or, when another
   how-to of this guide has that slug, that how-to), `[Label](guide.md)` another
   guide, `[Label](guide.md#slug)` a heading of another guide.  Every target
   must exist.  A new guide's file name keeps a digit in its first word
   (`step3_…`, `annotator_3d_…`).

## Write for the tissue first

The reader is a biologist with the tissue on screen, reading cold.  Every
help sentence, in a how-to, a guide or a tooltip on the page, goes in this
order:

1. **The action in the view**: what you click, press or drag, and where.
2. **What happens to the tissue**: the object that appears, splits, grows
   or goes away.
3. **Where the page shows it**, naming the element the first time it comes
   up: *the marker list at the bottom of the tab*, not *the list*.

No state word on its own: *bold*, *amber*, *greyed* or *ticked* always comes
with the thing it belongs to (*the object's row turns bold in the marker
list*).  Say what happens before saying how the page marks it; never build a
step on a state the reader has not been shown.  Read every how-to aloud, and
have someone who did not write it read it cold before it ships.  When the
awkward sentence is the page's own (a tooltip, a hint line, a status line),
change the page's words, and the guide's quote with them.

**The word for what you segmented is objects.**  People segment cells,
nuclei or anything else, so the catch-all word is *objects*, written once in
each guide, on first use, as *your objects (cells, nuclei, whatever you
segmented)*, and plain *objects* after that.  *Label* is kept only where it
names a thing the screen names: a *label ID* or *label number*, the
*labels layer*, the *Label Navigator*, the controls **Delete Label**,
**+ New Label** and **Merge Into Label**, and any sentence quoted from the
screen.  Use *cell* or *nucleus* only where the tool is about that one (a
Cells preset, a nuclei run).

**Step 4 says cells.**  Its four guides, `step4_session.md`,
`step4_segment.md`, `step4_measure_tidy.md` and `step4_workbench.md`, follow
a panel that says *cells* on every control, so they write *cells*, defined
once per guide as *your cells (or nuclei, if your model finds nuclei: Step 4
calls everything it segments a cell)*; *object* appears only in links into
Step 3's pages.

## Three examples

The Add guide's markers how-to:

```
<!-- quick card | nuclei-at-the-markers-you-place -->
**Nuclei: at my markers**

> Click only the nuclei you want. Debris and the nuclei you skip are left out.

1. Pick **Nuclei** and its **Channel**, then press **Place box** or
   **Whole patch**.
2. Set **Look for nuclei** to **At the markers I place**.
3. Press **Place markers**, then click once on each nucleus in a side view.
   A coloured ball marks each click.
4. **Shift+click** a lobe the nucleus missed: the nucleus you clicked last
   grows to take it in.
5. Each nucleus shows in its ball's colour as you click. Press
   **Accept (n)**, then **Done**.

Tip: That needs **Update as I click** (in **Advanced**), on by default. With it off, press **Preview** to see the nuclei.

![Click three nuclei: each one shows as it is clicked.](media/add-markers-click.gif 'rec:909c170f')

Related: [Click to place markers](#clicking) · [Cells: click markers](#click-markers) · [Refine](annotator_3d_refine.md)
<!-- /quick -->
```

The Add guide's Click to place markers how-to (six actions in five steps:
step 5 carries two):

```
<!-- quick card | clicking -->
**Click to place markers**

> With **Place markers** on, each click in a side view places a coloured ball: a marker.

1. **Click** a nucleus or a cell: its ball starts a new object.
2. **Shift+click** another part of it: the object grows from both balls.
3. **Alt+click** another object, or click its row in the marker or **Result**
   list: Shift+click now adds to it.
4. **Ctrl+click** a ball to remove it.
5. **Undo last** or **Ctrl+Z** removes the last ball. After **Esc**, the
   next Shift+click starts a new object.

Tip: Shift+click adds to the object with the bold row. A hollow red ball missed its object: click it with no key for a new one.

![Shift adds, Alt switches, Ctrl removes.](media/add-shift-alt-ctrl-click.gif 'rec:b5389d16')

Related: [Nuclei: at my markers](#nuclei-at-the-markers-you-place) · [Cells: click markers](#click-markers) · [Annotator controls](annotator_3d_main.md#select-an-object-by-right-click)
<!-- /quick -->
```

The QC plot's lasso how-to:

```
<!-- quick card | selection -->
**Lasso and see the selection**

> Draw a loop on the plot to pick out a group of objects. The viewer then shows only those objects.

1. Turn on **Lasso** above the plot, then drag a loop around the points you want.
2. The viewer shows the loop's objects alone. The status text above the plot says how many.
3. The **Selection** tab under the plot opens: the object count, a bar of their tiers, each tier's count.
4. Its last line gives the tier totals of the whole patch.
5. Press **✕ Clear** to drop the selection. The viewer shows every object again.

Tip: A click without dragging picks one object. The viewer goes to it but hides nothing.

![Lasso a group: it shows alone in the viewer, then takes a tier.](media/qc-plot-lasso.gif 'rec:4fbcc7b3')

Related: [Selection](#selection) · [Assigning a tier](#assigning-a-tier) · [Common workflows](#common-workflows)
<!-- /quick -->
```

## The full guide's look

The window styles the full guide from plain Markdown; you type nothing
special.  What each thing becomes, and the few rules that decide it:

- **Sections.**  `##` starts a section: a thin line above it while it is
  open, its heading in the step's colour (amber for Steps 2 and 3, blue
  for Step 1, green for Step 4) while open, plain while folded.  `###` is a
  smaller heading inside a section, with no line; `####` a small label in
  capitals.  Never type `---`: the line is drawn for you.
- **Control names.**  A bold run outside a table, `**Preview**`, is a
  control's name and gets a faint rounded tint in the step's colour.  A
  bold run that ends a sentence or a clause (`**Undo.**`,
  `**Object:**`), or runs to seven words or more, stays plain bold: end an
  emphasis with a full stop to keep it plain.  A colon outside the bold
  (`**Name**:`) does not count: that run is a control's name.  Code
  inside the bold (`` **Run `epicycle` now** ``) belongs to the run.
  Quote marks inside the bold (`**"Use another folder"**`) stay bold but
  outside the tint.  In a table, bold stays plain bold.
- **Keys.**  `**Ctrl+click**`, `**Shift+Z**`, `**Esc**`, `**Space**`,
  `**Enter**`, `**Tab**`, `**Delete**`, the arrows, `**F1**` to `**F12**`,
  `**Right-click**` draw as key caps.  A lone letter or digit in bold is a
  key only when its PARAGRAPH says *key* somewhere ("the **2** key") or its
  table's first header cell is *Key*; otherwise it is a control's name
  (**X** and **Y** are the names of two fields).
- **Callout boxes.**  A paragraph that starts `Tip:` (a box in the step's
  colour), `Note:` or `Important:` (grey), or `Warning:` (red) is drawn as
  a tinted box with a bar on its left.  Only a plain paragraph: the lead
  word does nothing in a list item, a table cell or code, and it is read
  as written (`warning:` in lower case is no box).
- **Quotes.**  A `>` quote is a grey Note box; one whose text starts with
  the warning sign (⚠) is a red Warning box.  Two quotes in a row become one
  box: put a paragraph between two quotes that must stay apart.
- **Tables.**  No frame: a tinted header row, a thin line under each row,
  every second row faintly tinted, and the table as wide as the text.
- **Images.**  An image wider than the text shrinks to fit, keeping its
  shape.  An image alone in a paragraph is centred, with a little room
  above and below (a drawn equation sits on its own line).
- **Links** are drawn in the step's colour.

## Checking a guide

From the repository folder:

```
python napari_epicycle/ui_shell/_help_quick.py check docs/guides/annotator_3d_add.md
```

(`python -m napari_epicycle.ui_shell._help_quick check …` works too, but
loads the whole plugin first.)  It prints the guides folder the app reads,
then per how-to: the title, the words per part against 120, the clip as found
(size, length, file size, whether it loops) or **MISSING** with the folder it
looked in, each related link, every refusal; then the slug of every heading.
It ends with `OK`, or exits with an error for anything a test would refuse.
Run it on every guide you changed before a release.

**Which folder the app reads.**  An installed copy of the plugin reads its
own copy of the guides, not this folder; a file dropped into a clone is read
only when the plugin runs from that clone.  To see the folder in use:

```
python -c "from napari_epicycle.ui_shell._guides import guides_dir; print(guides_dir())"
```

## Clips

A how-to shows one clip (`.gif`, or `.webp` for a moving 3D view) or one still
(`.png`), from `media/`, under a name **of the move, not of the guide**, in
lower case with hyphens (`add-markers-click.gif`); several how-tos may share a
clip.  A clip must be:

- 600 px wide and at most 450 px high, 5 to 15 seconds long including a
  short still at the start and a hold at the end;
- **played once**: no loop (the window ignores the file's loop setting, but
  the check refuses a looping file);
- at most **1.5 MiB** for a GIF, **3 MiB** for a WebP, and the whole `media/`
  folder at most **15 MiB** (every install downloads it; the release refuses
  more).

In the window the clip starts when it comes into view and plays over and
over (the file itself plays once; the window loops it).  **Pause** /
**Resume** and **Replay** sit inside its frame, Space or a click on the clip
toggles it, and the thin bar at its foot jumps on a click, with a tick at
each mouse click the clip shows (read from the clip's `.json` beside it,
when there is one).  A clip the how-to names but the folder lacks shows a dim
frame reading *Clip not found: media/NAME.gif*.

### Recording your own clip

1. **Record** the screen with any recorder (Snipping Tool's video, OBS,
   ShareX) to an mp4.  Frame only the tool and the thing it changes, at most
   1200 px wide and no taller than three quarters of the width.  The mouse
   pointer is in the recording, so nothing else is needed.
2. **Install ffmpeg** into the environment once (no admin rights):
   `pip install imageio-ffmpeg`.
3. **Make the clip** from the repository folder:

   ```
   python scripts/help/make_clip.py rec.mp4 add-markers-click --start 2 --end 14 --crop 1200:800:0:0
   ```

   `--start` / `--end` cut the recording (seconds); `--crop` cuts a part out
   of it first (width:height:left:top, in pixels of the recording).  The
   clip goes to `docs/guides/media/add-markers-click.gif`, 600 px wide, 10
   frames a second, no loop.  When it is over 1.5 MiB the script tries fewer
   frames and fewer colours; if it still does not fit, it keeps nothing and
   says what to cut.  It then prints the clip as the check command does.
4. **Close the help window first** on Windows: an open clip keeps its file
   open, so it cannot be replaced while its how-to is showing.  Then press `?`.
5. **Keep it**: the clip ships only when it is committed (through a branch,
   like any change).  A clip left uncommitted works in your clone and is
   missing from the release; a test refuses an uncommitted clip.

### The recorded-at mark

A clip line may end with the commit the clip was recorded at, in single
quotes: `![caption](media/x.gif 'rec:1a2b3c4')`.  (Single quotes: a
double-quoted title would read as a sentence quoted from the screen.)  The
check command compares the how-to's bold names with the same how-to at that
commit.  When they differ it prints a **WARNING** naming the names added and
removed: the clip may show controls the how-to no longer names.  Record the
clip again (and move the mark to the new commit), or drop the clip line.  A
warning does not fail the check.
