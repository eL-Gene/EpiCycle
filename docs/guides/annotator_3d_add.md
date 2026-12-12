# Adding many objects to a cleared region

<!-- quick card | the-quick-version -->
**Add in five steps**

> Add fills empty space in the tissue with new nuclei or cells, many at once.

1. Delete the bad objects first: **Delete Label** in the Label Navigator.
2. In **Adding**, pick **Nuclei** or **Cells with a membrane stain**, then
   press **Place box** or **Whole patch**.
3. Size the box with **S**, **M** or **L**. Set up your preset, Nuclei or
   Cells: see their how-tos.
4. Press **Preview**: the new objects show in the views and in the
   **Result** list. Untick the ones you do not want.
5. Press **Accept (n)** to write them into the patch, then **Done** and
   **Save Curation**.

Tip: Before **Done**, **Undo all** in the review takes every new object back out.

![Place the box, size it with L, press Preview: cells appear.](media/add-box.gif 'rec:b5389d16')

Related: [Click to place markers](#clicking) · [The whole patch](#the-whole-patch) · [After Accept: the review](#after-accept--the-review)
<!-- /quick -->

<!-- quick card | nuclei--brightness -->
**Nuclei: anywhere in the box**

> Every bright blob in the box becomes a new nucleus. Touching blobs are split apart.

1. Pick **Nuclei**, then press **Place box** or **Whole patch**.
2. Leave **Look for nuclei** on **Anywhere in the box**.
3. Pick the **Channel** the nuclei are bright in.
4. On the histogram, drag the red line to the dip between background and
   nuclei, or press **Auto**. Voxels at or above the line count as nucleus.
5. Press **Preview**: each nucleus shows in its own colour. Untick wrong ones
   in the **Result** list, then press **Accept (n)** and **Done**.

Tip: Turn on **Local contrast** for a box that is unevenly lit.

Related: [The tissue outline](#nuclei-the-tissue-outline) · [Nuclei: inside each cell](#nuclei-inside-each-cell-of-another-run) · [Nuclei: at my markers](#nuclei-at-the-markers-you-place)
<!-- /quick -->

<!-- quick card | nuclei-inside-each-cell-of-another-run -->
**Nuclei: inside each cell**

> Finds the nucleus inside each cell of your cells run, another segmentation of this patch.

1. Open this patch in your nuclei run. Pick **Nuclei** and the nuclei's
   **Channel**.
2. In **Look for nuclei**, pick **Inside each cell of run ▸ …** with your
   cells run's name.
3. Press **Whole patch**. Objects already there? Press **Clear objects**: new
   nuclei go only into empty space.
4. Press **Preview**: a nucleus shows inside each cell. Untick wrong ones in
   the **Result** list, then press **Accept (n)** and **Done**.
5. Press **Save Curation**. In QC Features, press **Settings...**, set
   **Compare with** to the cells run, then press **Extract**.

Tip: No other run of this patch? That item is grey: hover it to read how to make one.

Related: [Nuclei: anywhere in the box](#nuclei--brightness) · [Comparing with another run](step3_curation_qc_features.md#comparing-with-another-run)
<!-- /quick -->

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

<!-- quick card | cells--markers -->
**Cells: from a run or nuclei**

> Each new cell grows from a marker, a starting spot, until it meets a wall in the membrane channel.

1. Pick **Cells with a membrane stain**, then press **Place box** or
   **Whole patch**.
2. Under **From**, pick where the markers come from: **Objects from run ▸ …**
   or **Nuclei masks from a channel**. For nuclei masks, also set **Nuclei
   channel** and **Threshold**.
3. Under **Walls**, pick the membrane **Channel**.
4. Also under **Walls**, keep or change **Tissue outline**: new cells grow
   only inside it.
5. Press **Preview**: each cell shows in its own colour. Untick wrong ones in
   the **Result** list, then press **Accept (n)** and **Done**.

Tip: Look before you accept: two touching nuclei can give one marker, so one cell.

Related: [Cells: click markers](#click-markers) · [Walls](#cells--walls) · [The tissue outline](#the-tissue-outline)
<!-- /quick -->

<!-- quick card | click-markers -->
**Cells: click markers**

> Place each cell's marker yourself: one click inside each cell.

1. Pick **Cells with a membrane stain**, then press **Place box** or
   **Whole patch**.
2. Under **Walls**, pick the membrane **Channel**. Under **From**, pick
   **Click markers**.
3. Press **Place markers**, then click inside each cell in a side view.
   Each click places a coloured ball.
4. **Shift+click** another part of the last cell: it grows from both balls.
   **Ctrl+click** a ball to remove it.
5. When each cell shows in its ball's colour, press **Accept (n)**, then
   **Done**.

Tip: Cells show as you click while **Update as I click** (in **Advanced**) is on. Off, or when the status line asks, press **Preview**.

![A membrane click grows a bad object: Ctrl+click it, click inside.](media/add-bad-click-fix.gif 'rec:186bb364')

Related: [Click to place markers](#clicking) · [Cells: from a run or nuclei](#cells--markers)
<!-- /quick -->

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

![Shift+click adds, Alt+click switches.](media/add-shift-alt-ctrl-click.gif 'rec:b5389d16')

Related: [Nuclei: at my markers](#nuclei-at-the-markers-you-place) · [Cells: click markers](#click-markers) · [Annotator controls](annotator_3d_main.md#select-an-object-by-right-click)
<!-- /quick -->

This tab fills empty space with new objects, many at once. An object is
one cell or one nucleus: whatever you segmented. Clear the objects that
came out wrong and put a box over the space they left. The tool fills it,
and nothing is added until you press **Accept**.

## The quick version

The whole flow, from a wrong region to new objects.

1. Delete the objects that came out wrong: **Delete Label** in the Label
   Navigator, or **Clear objects** here (step 4).
2. Scroll the side views until the crosshair sits in the empty space.
3. In **Adding**, pick **Nuclei** or **Cells with a membrane stain**. Press
   **Place box** and size it with **S**, **M** or **L**, or press **Whole
   patch**.
4. Set up the preset under **What are you adding?**. Objects still in the
   way? Press **Clear objects**, left of **Preview**.
5. Press **Preview**. With click markers they show as you click. Each new
   object shows in its own colour, with a row in the **Result** list.
   Objects at the box edge, or very small, start unticked: **All** ticks
   them.
6. Untick what you do not want. **Accept (n)** writes the ticked objects
   into the patch; n is how many.
7. Look them over in the review. **Done** keeps them; **Undo all** takes
   them all back out.

Two promises hold everywhere on this tab:

- **Objects you keep never lose or gain a voxel.** New objects go only
  where there is no object yet. That is why you clear first.
- **Nothing is added until you press Accept.** Preview only shows you what
  would be added.

**Clear objects** is the one exception: it removes objects at once. Only
the main Undo button brings them back (see *Clear objects*).

Even after Accept nothing is on disk. The new objects live in the session
until you press **Save Curation**.

## The two presets — What are you adding?

The **Adding** drop-down chooses how empty space is filled.

It starts on the preset you used last in this workspace, Nuclei the very
first time. A preset only sets the starting values: a setting you changed
in this session stays as you set it.

A run, named below, is one segmentation of the patch. A patch can have
several.

| | **Nuclei** | **Cells with a membrane stain** |
|---|---|---|
| Use it for | A nuclear stain, or anything bright inside and dark around it. | A membrane stain that outlines the cells instead of filling them. |
| What it needs | The channel the nuclei are bright in, and a threshold: open ▸ **Brightness**. | Where each cell starts, under ▸ **Markers**, and the membrane channel, under ▸ **Walls**. |
| How objects form | Voxels at or above a threshold form blobs, and touching blobs are split apart. **Look for nuclei** offers two other ways. | Each object grows from a **marker** across the wall picture. It stops at a wall, dark space or the box edge. |

The two other ways of Nuclei have their own sections: *Nuclei inside each
cell of another run* and *Nuclei at the markers you place*.

Cells works in microns, from the patch's voxel size (see *The voxel
size*). Its ▸ **Markers** and ▸ **Walls** appear once a box is placed.
On both presets **Advanced** waits for a box too.

The method behind each step, by name, is at the top of *Under the hood*.

## The box

The box marks the space the new objects may fill.

| Control | What it does |
|---|---|
| **Place box** | Drops the box where the crosshair is, so scroll the side views to the empty space first. |
| **Whole patch**, **Whole** | Make the box the whole patch (see *The whole patch*). |
| **S**, **M**, **L** | Make each side about an eighth, a quarter or a half of the patch's side. On Cells they stop at 4 million voxels, so L on a large patch is less than half. A Cells Preview of that size took 12 to 20 s. |
| **Size & position…** | Opens a small window, *Size & position*, with the box's centre and size on each axis as sliders. **S**, **M** and **L** never undo a size you set here. |
| **⌖** | Recenter: moves the box so its centre is where the crosshair is now. |
| **Shift+arrow keys** | Nudge the box one voxel at a time. Click the side view first. Plain arrow keys still step through objects and slices. |

Drag the outline in any side view to move the box. Press on the
rectangle's line itself and drag; the pointer turns into a move cursor over
the line. A drag started inside the box pans the view as usual.

The outline is bright on the slices it covers and faint on the others.
Scroll to a bright slice to drag it: a faint outline cannot be grabbed. The
box keeps its size against the patch edge: it slides back inside.

The first line, at the top of the tab, gives the box's size, for example
"Box 40 × 125 × 125 voxels (0.6 million) · 85 % of it is empty space". A box
that is mostly taken has little room to fill. On Cells the line also names
the limit: "Box 40 × 125 × 125 voxels (0.6 million; the limit for cells is
100 million) · 85 % of it is empty space".

The box is a drawing, not a layer. It never shows in the layer list, so it
cannot be painted on or saved by accident. The 3D view shows it as a
wireframe.

## The whole patch

The whole patch can be your box.

**Whole patch**, beside **Place box**, and **Whole**, on the row of sizes,
do the same: "Use the whole patch as the box." Neither is ever grey.
Whether the tab can fill the patch depends on what is picked, and
**Preview** says so.

Once pressed, the first line reads, for example,
"Whole patch 81 × 512 × 512 voxels (21.2 million) · 64 % of it is empty space".

| | On a whole patch |
|---|---|
| What works | Every **Look for nuclei** item and every Cells marker source, as in a box. |
| Markers | **Place markers** stays as it was. A click anywhere in the patch places a marker, and markers placed on the box stay. |
| The faces | A patch face is the end of the data, not a cut. So no object is marked **edge**, and the two edge rows of **Advanced** are hidden. |
| Cells | Filled in one step, with tissue far from every marker kept empty (see *Cells: the whole patch*). |
| Moving it | It does not move: **⌖** is grey, a drag on the outline pans the view, and Shift+arrow keys do nothing. |
| **Clear objects** | Offers only **Every object in the patch…**. |

**Leaving the whole patch.** **S**, **M** or **L**, or a slider in **Size &
position…**, make an ordinary box again. Picking another preset, run or
Look for nuclei item keeps the whole patch. The box comes back where it was
before; with no box before, it sits at the centre of the patch.

With markers placed, it asks first, in a window titled *Leaving the whole
patch*: "Leaving the whole patch removes its 3 markers." **Go back** keeps
the whole patch and its markers. **Remove them** makes the box and removes
every marker. With no marker placed nothing is asked.

**A whole patch takes longer.** When you press Preview, the patch is read
first: the first line says "Reading the patch…". A large patch says so in
amber before you press Preview. **Accept** takes a moment too: the first
line says, for example, "Adding 812 objects…" while the grey line under
the busy bar says "Writing the new objects...".

With **Update as I click** on, Nuclei ▸ **At the markers I place** needs no
Preview on a whole patch too: each click updates the objects. The first
update reads the patch once, so it takes longest. Later clicks are quick.

### Cells: the whole patch

On Cells, the whole patch fills in one step.

Every marker grows at once until the walls stop it. Neighbouring cells meet
at the membrane between them.

One thing differs from a box. A box edge cuts through tissue, but a patch
edge is the end of the data. So tissue far from every marker is left empty,
as background.

The line at the top of **Advanced** says so: "Filled from every marker at
once; far tissue stays empty (click markers there). A patch edge is the end
of the data; a box edge cuts through tissue."

**Grow by** works as on a box (see *How cells grow*). Your pick here is
also what your next box grows by.

| **Grow by** | How the patch fills | Rows shown |
|---|---|---|
| **Fill to the walls (as before)** | Each cell fills to its walls. | Only **New cells include the membrane at their edge**. The summary reads "filled to the walls · membrane included" or "filled to the walls · membrane left out". |
| **Spread from each marker** | "Spread from each marker grows every cell of the whole patch at once; each stops at a wall, where a neighbour got there first, or at its growth limit. Tissue no cell gets to stays empty." | **Wall cost**, **Growth limit** and the membrane tick. |

With **Update as I click** on, a small whole patch with click markers fills
as you click instead, the way a box does. Far tissue then fills too.
*Update as I click*, under *Advanced*, says when.

**Tissue far from every marker stays empty.** Each marker gets a reach,
set by how close its neighbours are. Space beyond its nearest marker's
reach becomes background. The reach is 0.75 × the distance to the nearest
neighbour's centre, at least 6 µm.

The background marker floods the wall picture along with the cells. Where
the walls are even, a cell ends about halfway to it.

The rule reads only where the markers are, never a channel. Its 6 µm
assumes the voxel size is set. At a stand-in 1.0 µm on 0.5 µm voxels, it
is 3 µm of real tissue.

So look before you Accept. A cell the other run missed can be shared out
between its marked neighbours. A tall cell whose marker sits half way up
can come out short. Fill such gaps later with a box and **Click markers**.

With **Click markers**, click one marker in each cell of the area you want,
not one here and there. A lone marker can make a large cell that reaches
into the empty space around it.

**Markers.** A source picked on a box stays picked on the whole patch. A
run is never picked for you: with nothing picked, **Preview** is grey.

**The size limit.** A whole patch can be filled up to 100 million voxels.
Above that **Preview** is grey and the first line says, for example, "This
patch is 150.0 million voxels; a whole patch can be filled up to 100
million. Press S, M or L for a box."

**Stop.** While the fill runs, the bar counts the steps and the grey line
names each one. **Stop** acts between the steps, also while the grey line
says *"Finding markers..."*. It acts inside "Building the wall picture..."
too. The fill itself, "Filling the empty space...", cannot be cut short: a
Stop lands when it ends, and nothing is added.

## Clear objects

**Clear objects** removes old objects to make room.

It sits left of **Preview** while a box is placed and no result is on
screen. It is back after **Discard**, and not in the review. Click it for
its two items:

- **Objects mostly inside this box…** takes every object with more than
  half of its voxels in the box. It takes such an object whole, parts
  outside the box too.
- **Every object in the patch…** takes every object in the patch.

The tool first counts what it would take: "Counting the objects to clear…".
**Stop** drops the count and clears nothing. Then a red window titled
*Clear objects* asks, for example, "Clear the 12 objects that sit mostly
inside this box?" or "Clear all 746 objects in this patch?". For one object
it asks "Clear the object that sits mostly inside this box?".

Two more lines show when they apply: "3 of them stick out of the box; those
parts go too." and "5 of them are marked Curated or Good." Clearing takes
good objects as readily as bad ones, so check that number. **Go back**
clears nothing; **Clear** clears them.

The window's last line is the undo rule: "The main Undo button brings them
back after you close the box, until you switch patches, run Extract or
Commit Triage, or use Reset to Predicted."

After a box Clear the first line says, for example, "Cleared 12 objects.
The main Undo button brings them back once this box is closed." The box
stays, so you can go straight on to Preview.

**Undo.** A Clear is undone only by the main **Undo** button, in the
Curation section next to Save:

- One Clear is one Undo step, however many objects it took. It puts the
  objects and their QC table rows back exactly as they were.
- While a box is placed every Undo is refused. Press **Close box** or
  **Done** first.
- **Close box**, **Discard** and **Undo all** never bring cleared objects
  back.
- The steps survive **Save Curation**. They are emptied when you switch
  patches, run **Extract** or **Commit Triage**, or use Reset to Predicted.
- The main Undo keeps the last 20 steps. A Clear with 20 later edits on top
  of it cannot be undone.
- Save keeps one backup of the mask, one save behind. After a Clear, a
  Save and a patch switch, the cleared objects cannot come back.

A Clear stays *in force* while its objects are gone, even when Undo can no
longer reach it. The tissue outline's default follows the Clears in force
(see *The tissue outline*).

## Nuclei — Brightness

▸ **Brightness** sets which voxels count as nucleus.

They are the voxels at or above a threshold, in one channel.

| Control | What it does |
|---|---|
| **Channel** | The channel the nuclei are bright in. |
| **Look for nuclei** | Where to look: see below. |
| **Local contrast** | Evens out bright and dim parts of the box before the threshold. It is off by default: turn it on for an unevenly lit box. |
| The **histogram** | How bright the box is, with a red line at the threshold. Voxels at or above the line count as nucleus. Drag the line to the dip between background and nuclei. |
| **Threshold** | The same value, typed: in the channel's own values, or from 0 to 1 with Local contrast on. |
| **Auto** | Puts the threshold at the box's [Otsu threshold](step3_terms.md#otsu-threshold): the level that best splits its histogram in two. |

Until you touch the threshold, the red line follows **Auto** after each
change. Once you drag it or type a value, it stays where you put it.
Turning Local contrast on or off changes the histogram's scale, and the
line goes back to Auto.

The histogram and **Auto** are measured in the background whenever the box,
the channel or Local contrast changes. Meanwhile **Auto** is grey and
▸ Brightness says "Measuring the box for Auto…".

Over a million voxels, they are measured on an even sample of at most a
million, so this stays quick. The Preview then reads every voxel. If the
measurement fails, **Auto** stays grey.

**Local contrast** is [contrast-limited adaptive histogram
equalisation](step3_terms.md#clahe). Here it runs in 3D on the whole box.
The box is scaled to 0 to 1, then evened out in tiles of about an eighth
of each side. Cells' wall pictures use the same method, one Z slice at a
time, at a fixed clip limit of 0.01.

**Local contrast strength**, under Advanced, is its clip limit (0.01): how
far it may stretch any brightness. Higher lifts dim regions more, and
their noise too.

**What a Preview does with it.** It keeps the empty voxels at or above the
threshold. With **Separate touching objects** ticked (Advanced, the
default), it then splits touching blobs at their necks:

1. Each voxel gets its [distance](step3_terms.md#euclidean-distance-transform)
   to the nearest voxel outside the blobs, in µm on each axis.
2. That distance map is blurred by one voxel, so a flat-topped blob has one
   peak.
3. Peaks at least **Spacing** voxels apart (3 by default) seed a
   [watershed](step3_terms.md#watershed) that cuts the blobs between them.

Unticked, each connected blob is one object. Spacing counts voxels on
every axis. On slices twice as thick as a pixel is wide, it reaches twice
as far in depth. The distance map uses the voxel size; with none set, it
treats voxels as cubes.

**Look for nuclei**, under Channel, picks where to look. Its tooltip reads:
"Where to look for nuclei: anywhere in the box by brightness, inside each
cell of another run of this patch, or at the markers you place, one click
per nucleus." It starts on "Anywhere in the box", the brightness finder
above. The other two items have the next two sections.

With "At the markers I place" the histogram folds away: your clicks pick
the nuclei, and the threshold only sets where each one's edge is.
**Threshold**, **Auto** and **Local contrast** stay.

## Nuclei inside each cell of another run

Finds the nucleus inside each cell of another run.

A run is one segmentation of the patch, and a patch can have several.
Another run may hold your cells, curated or not. This item finds **the
nucleus inside each of those cells**, and skips the bright blobs outside
them.

Pick it under **Look for nuclei**. There is one item per other run, for
example "Inside each cell of run ▸ default · cells": the run's name, then
its target. It adds *(reconstruction, not curated)* when that run has no
curated mask yet. It is never picked for you.

▸ Brightness says what it does: "Finds each nucleus by its own edge in this
channel, then gives it to the cell of that run that holds most of it. Needs
a nuclear stain. The threshold is not used here; nuclei outside every cell
are left out." So the histogram, the threshold, **Auto** and **Local
contrast** go away.

It counts that run's cells instead: "Counting that run's cells in the
box…", then for example "312 cells of that run in the box." On a whole
patch it reads, for example, "812 cells of that run in the patch." That run
is only ever read: never changed, and never shown as a layer.

The how-to *Nuclei: inside each cell* gives the usual way. It runs from
**Whole patch** and **Clear objects** to **Compare with** in QC Features.

**No cells run yet?** The item is then grey: "Inside each cell of another
run (no other run of this patch)". Hover it in the open list. Its tooltip
says how to make one: "No other run of this patch holds cells yet. To find
nuclei inside your cells: in Step 3 press New Run (a nuclei model), Predict
+ Reconstruct this patch, open it in that run, and pick your cells run
here."

Each nucleus is found by its own edge, from its brightest point down to
the cytoplasm around it. So dim and bright nuclei both come out at their
own size. The method is under *Under the hood*.

**How it gives nuclei to cells.**

- Each nucleus goes whole to the cell that holds most of it. A nucleus
  less than half inside the cells is left out.
- Two cells may share one nucleus when the second has no other. It must
  hold 30 % or more of the nucleus. The nucleus is then split between them
  at their border.
- Each nucleus is cut at its own cell's border. One that loses over a
  quarter of itself there is marked *cut at edge*.
- Two nuclei in one cell stay apart only if the pass between them is dim.
  The brightest point of that pass must be below **Gap that splits two
  nuclei** × the dimmer one's peak. Otherwise they become one.
- Two kept apart are both marked *two in a cell*. A second nucleus under
  40 µm³ is dropped.
- A cell with no nucleus yet is searched once more, inside itself. A cell
  that holds an object you keep is skipped.
- Each nucleus is tidied: holes filled, an
  [opening](step3_terms.md#opening-and-closing) of 0.5 µm, its largest
  piece kept. Nuclei under 12.5 µm³ are dropped.

New nuclei go only into empty space, so a nucleus a quarter or more on an
object you keep is left out. **Smooth the added objects** (Advanced) starts
off here: the finder already tidies each nucleus.

Every length here is in µm. With no voxel size set, it runs on a stand-in of
1.0 µm. An amber line says so (see *The voxel size*).

## Nuclei at the markers you place

Only the nuclei you click become new objects.

Use it when you want a few particular nuclei, or when the box holds bright
debris. Pick **Look for nuclei ▸ At the markers I place**, then click once
on each nucleus you want. Debris and the nuclei you skip are left out.

▸ **Markers** opens under ▸ Brightness. It has the same controls as
Cells' click markers: **Place markers**, **Ball** (the ball's radius in
µm), **Undo last** and **Remove all**. Under them sits the marker list. The
clicks and keys are the same on both presets: see *Clicking*.

It works the same on a box and on a whole patch. The first line then
reads, for example, "Whole patch 81 × 512 × 512 voxels · 3 objects marked".

**What a click finds.** Each click drops a ball of radius **Ball** on the
tissue. The nucleus is the bright piece under that ball, at or above the
threshold. **Local contrast** applies if it is on. A click just beside a
nucleus still counts, as long as its ball touches it.

A ball on two bright pieces takes the one under the click. Just off the
stain, it takes the piece that fills more of the ball.

**Touching nuclei: one click, one nucleus.** With **Separate touching
objects** ticked (under Advanced, the default), one click in a group of
touching nuclei gives only the nucleus you clicked. About a third of such
clicks still come back joined to a neighbour. Nuclei pressed together with
no pinch between them cannot be told apart: click each one of them.

How the cut works: only the pieces you clicked are cut. Their distance map
is blurred by one pixel. Its peaks, at most one per **Spacing**, mark
candidate nuclei. A marker takes a neighbouring basin only across a high
ridge, at least 0.8 of the lower top. Basins behind a deeper dip are left
out.

Unticked, each click takes its whole bright blob, so one click on two
touching nuclei gives one object. Click each of them to split them at the
neck. Either way, two plain clicks in one nucleus give two objects, split
unevenly. So click each nucleus once, and Shift+click to add to one.

**A missed lobe.** Shift+click the lobe. The current nucleus (its row is
bold) grows to take it in, in the same colour, if the lobe touches it.
**Alt+click** another nucleus to make it current.

**Thick slices.** Your Z step may be two or three times the pixel width.
Then unticking Separate touching objects can split a clicked group a little
better. One click on one nucleus of a group still works better ticked.

**A click that finds nothing.** A ball that misses the stain makes nothing.
While new objects show, the marker list is hidden. After a Discard its row
in the marker list is drawn dim, and its tooltip says why (see
*Messages*).

Over a result, the line under the **Result** list counts such markers. The
marks go when you change the preset or Look for nuclei.

Each new nucleus takes its marker's number and colour. A clicked nucleus at
the box edge, or a small one, starts unticked like any new object.

**Separate touching objects** is one tick shared with Anywhere in the box.
Unticking it lasts until **Close box** or **Done**.

While it is ticked, the markers have their own **Spacing**: 5 voxels
across by default, against Anywhere's 3 voxels. It is how far apart the
centres of two nuclei must be to count as two. Unlike Anywhere's, it is the
same distance in µm along Z.

Unticked, Spacing is hidden; the next box starts ticked again, at 5.

Place markers turns itself off when you change tab, preset, source or Look
for nuclei. The markers stay, with their numbers and ticks, when you switch
to Cells: they are Cells' click markers there. On another Look for nuclei
item they are hidden until you pick the markers again.

## Clicking

Clicks and keys that place markers in the side views.

Click markers work the same on Nuclei ▸ At the markers I place and on Cells
▸ Click markers. Each click in a side view drops a small ball on the
tissue: a marker. Each new object grows from its markers. The clicks and
keys below work while **Place markers** is on.

**The current object.** A Shift+click always adds to one object: the
current object. It is the object you clicked last, unless you picked
another with Alt+click. Its row is bold in the marker list, under **Undo
last** and **Remove all**. Once new objects show, it is bold in the
**Result** list.

Under the marker list, two lines say how a click works, also over a result:
"Click: new object · Shift+click: add to the current one · Alt+click it or
its row: make it current · Ctrl+click: remove · Ctrl+Z: undo".

- A click on a nucleus or a cell drops a ball in its own colour. A new
  object starts from it and becomes the current object.
- **Shift+click** adds another marker to the current object, wherever you
  click. Its ball takes that object's colour. The object grows from all
  its markers, its seeds, with nothing cut between them. Use it when a
  nucleus came out too small or is missing a lobe. With no current object,
  Shift+click starts a new object.
- **A seed that does not touch its object** makes nothing. The marker stays,
  drawn as a hollow red ball, and the first line says "That spot is not
  touching #12 — click it plainly for a new object, or extend from a spot
  that touches." The rest of the result is unchanged. Click the hollow ball
  plainly for a new object, or press **Undo last**.
- **Alt+click** an object's coloured voxels, or its ball, to make it the
  current object. A click on its row in the list does the same,
  whatever your computer does with Alt. Neither places a marker.
- **Ctrl+click** on a ball removes that marker.
- **Undo last**, or **Ctrl+Z** in the side view you last clicked in, takes
  back the last marker. If it was the current object's only marker, the
  object goes. Neither ever undoes a paint of the curated objects.
- **Esc** makes no object current, so the next Shift+click starts a new
  object. The tooltip of **Place markers** names it with the other keys.

**One row per object.** The list has one row for each object, not for each
marker. An object of one marker shows where it sits (z / y / x). An object
grown from several shows how many, for example *Object 412 · 3 seeds*.

Every marker of the object shows its number and colour. Ticking its row
ticks every marker of it.

Counts are of objects too: two objects made of three markers read "2
placed" in the **Markers** title. The first line reads, for example, "Box
40 × 125 × 125 voxels · 2 objects marked".

**What each seed made.** After a result, a small gold word before a row's
*edge* or *small* chip names a seed of that object that made nothing. The
row's tooltip spells the word out:

- "apart" (not connected): a Shift+click on a piece or a cell that does not
  touch the object's own. Its ball is the hollow red one.
- "dim" (nothing bright here): a marker on stain below the threshold.
- "on kept" (inside a kept object): a marker on an object you kept.

## Cells — Markers

A marker is where a new cell starts from.

The cell grows out from it until it meets a wall. Each marker from a run
or from the nuclei makes one object; with click markers, each plain click
starts one. The **From** drop-down offers three sources:

| Source | What it gives |
|---|---|
| **Objects from run ▸ …** | The objects of another run of this patch, a curated run listed first. Each is shrunk by **Shrink run objects** (Advanced, 1.0 µm), so neighbours do not touch, and becomes one marker. Only its part over empty space can start a new object. |
| **Nuclei masks from a channel** | Anywhere in the box's finder on a second channel: a threshold, then the split of touching blobs. Spacing is 3 voxels, with no Local contrast. Each nucleus becomes one marker. Pick the **Nuclei channel**; the **Threshold** beside it has its own **Auto**. |
| **Click markers** | You click each marker yourself (see *Click markers* below). |

For a run, ▸ Markers counts the markers, for example "14 in the box · 9
over empty space become markers." Until the count is in it reads
"Counting the run's objects in the box…". A run that is not curated is
marked *(reconstruction, not curated)*. With no other run of this patch the
item is grey: *Objects from another run (no other run of this patch)*.

With nuclei masks, two touching nuclei can still come out as one marker,
so one cell: look before you Accept. In densely packed tissue a nucleus can
also leave an extra small object, usually with the *small* chip. A nucleus
piece with no voxel at least 1 µm from an object you kept is skipped as a
sliver.

The source you pick stays picked for the next box or whole patch on this
patch, after Close box, Done or Undo all too. It goes back to the default
when you switch patch or run, or close the annotator.

**On a patch with only one channel** the nuclei source is grey: *Nuclei
masks (needs a second channel)*. When the run source is grey too, ▸ Markers
shows an amber line: "No automatic marker works on a membrane stain alone.
Click once inside each object you want. If dim cells come out empty, lower
Dark below or untick Treat dark space as outside." Click markers are the way
there. A whole patch leaves that line off: Click markers are already
picked there.

### Click markers

Turn on **Place markers**, then click once inside each cell you want, in
any side view. Each click drops a small ball in that cell's own colour,
drawn in every view. The keys are the same as on Nuclei: see *Clicking*.

**Ball**, beside Place markers, is the ball's radius: 1.0 µm by default
(a ball about 2 µm across), at most 5 µm. **Undo last** removes the last
marker and **Remove all** removes them all. **Ctrl+click** on a ball
removes that one. The **Markers** title counts the objects placed:
"7 placed · 5 ticked" when some are unticked.

With **Grow by ▸ Spread from each marker**, each marker grows its own
reach, so a second marker can make the cell larger.

**The marker list.** Under **Undo last** and **Remove all**, every object
gets a row: *Object 412* and where its marker sits, or its seed count. Each
row has a colour swatch and the number the object will get. After Preview
the new object has the same number and colour, so a marker and its cell
read as one.

The row's tooltip: "Each object has a row in its colour, with its seed
count when it grows from several markers. The bold row is the current
object, the one Shift + click adds to. Click a row to make it current;
untick one and the next Preview grows nothing from it."

- Untick a row and its ball leaves the views. Unticking a marker leaves a
  gap in the numbering; the other colours do not change. Removing a marker
  in the middle leaves a gap too. Undo last gives its number back.
- Colours repeat every 49 numbers, which is why each row shows the number.
- The list shows three rows and scrolls. While new objects show, the
  **Result** list takes its place, in the same colours. The marker list
  comes back, ticks and all, after **Discard**.
- With every marker unticked, Preview is grey (see *Messages*). With some
  unticked, the first line says so, for example "Box 40 × 125 × 125
  voxels · 7 objects marked · 5 of 7 ticked".

To leave an object out of this Accept, untick it in the **Result** list. To
fill the box without it, Discard, untick its marker and Preview again.

**Where a click counts.** A click must land on empty space inside the box.
A quick click on the box outline still places a marker: only a press that
moves becomes a drag. A double click places one marker; its second click
lands inside the first and is ignored.

**Ctrl+click** reaches only the balls on screen, so tick an unticked
marker again before removing it. Moving the box keeps the markers still
inside it and removes the others. Leaving a whole patch for a box asks
first (see *The whole patch*).

## Cells — Walls

Walls names the membrane channel cells grow up to.

| Control | What it does |
|---|---|
| **Channel** | The channel the membrane is bright in. It must differ from the nuclei channel. Each name has a swatch of its layer's colour. |
| **Prepare the channel first** | Cleans the channel before the tool reads it: see below. |
| **Wall type** | What the edge between two cells looks like: see below. |
| **Tissue outline** | Where new cells may grow (see *The tissue outline*). A help line under it says what the pick does. |
| **Show the tissue outline** | Shown when an outline is picked. Draws the outline's edge in the main view and in the three side views, over a result too. |

**Prepare the channel first** has four ticks, run in this order:

- **Even out depth**, ticked by default: scales each Z slice so its mean
  brightness matches the brightest slice's. Deep, dim slices then match the
  shallow ones.
- **Remove haze**: a white top-hat on each slice, with a disk of radius 15
  pixels, as in a rolling-ball filter. Smooth glow wider than that goes.
- **Lift dim signal**: a gamma of 0.5, which brightens faint signal more
  than bright signal.
- **Despeckle**: a median filter of size 2 on every axis, against
  salt-and-pepper noise.

The 15 and the 2 count pixels and voxels, not µm.

Local contrast is not used when the tool is looking for walls. Prepare has
no such item: every wall type already applies local contrast, slice by
slice.

The **Wall type** is how the tool builds its [wall
picture](step3_terms.md#wall-picture). Every type starts with local
contrast, one Z slice at a time, at a clip limit of 0.01.

| **Wall type** | What the wall picture is |
|---|---|
| **Membrane sheets** | Local contrast, then a Gaussian blur of one pixel, the same width in µm along Z: bright walls stay bright. The default, for an ordinary membrane stain. Unlike Reshape's, it adds no ridge filter here. |
| **Intensity edges** | The gradient magnitude after local contrast and a one-pixel blur: bright where the brightness changes fastest. It peaks on both flanks of a thin membrane. |
| **Raw brightness** | The channel after local contrast, with no blur and no ridge filter. |
| **Vessel ridges** | Local contrast, then the Frangi ridge filter, for rounded, tube-like walls. Slow, and needs more memory. |
| **Thin-faint ridges** | Local contrast, then the Meijering ridge filter, for weak, thin walls. Slow, and needs more memory. |

The two [ridge filters](step3_terms.md#ridge-filters) run at several
scales, which is why they are slow.

On a large region the two ridge types say in amber how long a Preview may
take (see *Messages*).

## How cells grow

**Grow by** picks how each marker becomes a cell.

It sits under **Advanced**, on Cells only, and works on a box and on a
whole patch alike. Its tooltip says it in short: "Fill: the fill runs to
the walls, the box edges and dark space, as before. Spread: each marker
grows along its easiest path and stops where a neighbour got there first,
at a wall, or at the growth limit. Pick Spread when the fill leaks through
a gap in the walls or merges neighbours."

| **Grow by** | How a cell grows | Pick it when |
|---|---|---|
| **Fill to the walls (as before)** | The fill runs to the walls, the box edges and dark space. The default on a box. | Most of the time. |
| **Spread from each marker** | Each marker grows along its easiest path. Crossing a bright wall is costly, so a cell stops at its membrane, where a neighbour got there first, or when its growth limit is spent. | The fill leaks through a gap in the walls, or two neighbours come out merged. |

**Fill to the walls (as before)** is a marker-controlled
[watershed](step3_terms.md#watershed) of the wall picture over the whole
box. Three kinds of marker flood it: the new markers, each kept object
shrunk by 1 µm, and one outside marker. The 1 µm is **Shrink run objects**,
shown with the run source.

The outside is the six box faces plus the dark space, or what lies outside
the tissue outline. Each voxel goes to the marker whose flood reaches it
first. Kept objects keep every voxel: only new objects on empty voxels are
written, one piece per marker.

**Spread from each marker** is a race of least path cost. Each marker
spreads to its 26 neighbours, step by step. Every µm a path crosses costs
1 + **Wall cost** × the wall picture there (0 to 1). Each voxel goes to the
marker that reaches it most cheaply, within the **Growth limit**. A tie
goes to the lower number.

With Spread picked, three more rows appear:

- **Wall cost**: "How costly a bright membrane is to cross. Higher keeps
  cells inside their walls; too high and cells stop short. 0 ignores the
  walls: each cell is the space closest to its marker." 40 by default (0
  to 100).
- **Growth limit**: "How far a cell may spread: a budget, not a distance.
  Plain cytoplasm uses it up about 6 µm from the marker; a bright membrane
  costs nearly the whole limit per µm, so a cell stops in its wall. Lower
  it if cells grow past their walls." 28 by default (2 to 40). In very dark
  cytoplasm the same limit lets a cell go further, about 10 µm.
- **New cells include the membrane at their edge**, ticked by default:
  "New cells include the strip of membrane at their edge (up to 1 µm).
  Untick it if your cells are drawn without their membrane." Neighbouring
  new cells then touch across the membrane. A new cell next to an object
  you kept stops one voxel short of it.

Ticked, the membrane step takes the unclaimed voxels within 1 µm of a new
cell. Each goes to the nearest new cell, if it is 0.25 or more on the wall
picture.

**The numbers behind the defaults.** One µm of bright membrane costs 41,
more than the whole budget, so even a thin membrane stops a cell. Typical
cytoplasm costs about 4.75 per µm, so the budget of 28 runs out about 6 µm
from the marker. These µm assume the voxel size is set.

The 28 was measured against a model's labelling of one patch. It matched
the cells better than 14 did: median overlap 0.72 against 0.66. The price
is a little more spill past the walls. Wall cost 40 is a working default.

The first Spread on a computer, or the first whole patch that includes the
membrane, sets up the cell-growth engine once. Meanwhile the first line
says "Preparing the cell-growth engine for its first run on this computer —
about 10 s, once." Where this install cannot run it, the item is grey:
*Spread from each marker (not available here)*. The Advanced help line says
why (see *Messages*).

**No outline, and dark space not outside.** Then nothing stops a Spread
cell in open background but its growth limit. The Advanced help line says
so: "With no tissue outline and dark space not treated as outside, Spread
grows each cell into open background until the growth limit stops it."

On a whole patch filled to the walls, only the background stops a cell
there. The amber line under the first one says so: "Dark space is not
treated as outside and there is no tissue outline, so cells grow a few µm
into open background — tick it in Advanced, or pick a Tissue outline under
Walls."

## The tissue outline

The tissue outline keeps new cells inside the tissue.

It is the **Tissue outline** row under ▸ Walls: new cells grow only
inside it. It removes nothing and is never written: an object you kept
outside it stays as it is.

| Item | What it does |
|---|---|
| **Outline of the objects you cleared** | "New cells stay inside the outline of the objects you cleared on this patch." The shape of every object the Clears in force removed, [closed](step3_terms.md#opening-and-closing) with a ball of radius 3 µm. Gaps up to about 6 µm close. It is grey, as *Outline of the objects you cleared (clear some first)*, until a Clear is in force. |
| **Shrink-wrap around the stain** | "New cells stay inside a smooth outline around the stained tissue. Gaps narrower than Bridge gaps (Advanced) are closed over." It is measured from every channel at once, with **Dark below** deciding what counts as stain: see below. |
| **No outline** | "Only the box edges and dark space stop the cells." Your pick is kept for every box and the whole patch until you leave the tab. |

The default, on a box and a whole patch alike, is the outline of the
objects you cleared while a Clear is in force, else the shrink-wrap. Undo
the last Clear while its outline is picked and the pick falls back to the
shrink-wrap.

**How the shrink-wrap is measured.** Each channel is scaled by the patch's
own 1st and 99.5th percentiles. The brightest channel at each voxel is kept,
and that picture is blurred by 2 µm. Tissue is what reaches **Dark below**
× its [Otsu threshold](step3_terms.md#otsu-threshold): half of Otsu at 0.50.

A [closing](step3_terms.md#opening-and-closing) with a ball of radius
**Bridge gaps** ÷ 2 then seals narrow gaps.

Every piece of 1000 µm³ or more is kept, so both sides of a wound stay.
Holes are not filled, so a lumen or a cyst stays open. The shrink-wrap is
built on every second voxel in each axis, then scaled back up. These µm
assume the voxel size is set.

**Bridge gaps up to**, under Advanced, is 10 µm by default and 16 µm on a
patch with one channel. That is a closing of radius 5 or 8 µm. The blur
before the cut widens what it bridges: at the default, about 12 µm on
0.5 µm voxels.

A faint basal face can break the shrink-wrap: raise Bridge gaps, or lower
**Dark below**.

The outline is measured once per patch, in the background. A box gets its
part of that one outline, so two boxes side by side agree at their shared
face. While it is measured the first line says "Measuring the tissue
outline…" and Preview waits.

**Markers outside the outline.** An automatic marker 70 % or more outside is
skipped, and counted under the result: "3 markers lay outside the tissue
outline and were skipped". When over 5 % lie outside, an amber line warns
before you Preview. When all do, the Preview is refused (see *Messages*).

**The outline decides what is outside.** So under an outline **Treat dark
space as outside** and **Dark space reach** are grey. The Advanced help line
says "The tissue outline decides what is outside, so Treat dark space as
outside and Dark space reach are not used. Dark below still sets the
outline."

**Show the tissue outline** draws the outline's edge, a thin skin about a
micron thick, in the main view and in the three side views. In the main
view it is a faint, see-through cyan.

In a side view the edge is painted cyan where the skin crosses the slice.
So you can see where the outline runs before you Preview.

On a slice along the top or the bottom of the tissue, the skin lies flat in
that slice. So the whole tissue there takes a cyan tint instead of showing a
thin edge; scroll a few slices on and the edge comes back.

The line under the tick says "Measuring the tissue outline…" until the skin
is measured, "Drawing the tissue outline…" while it is drawn, and "Drawn in
the main view and the three side views." once it is. The outline stays on
screen over a result. It goes when you untick it, pick No outline, Accept,
Close box, switch patches or close the annotator.

### Nuclei: the Tissue outline

On Nuclei the tissue outline is an option, off by default: nuclei come
out as before unless you pick one.

▸ **Tissue outline** sits under ▸ Brightness, with **Anywhere in the box** or
**At the markers I place**, on a box or a whole patch, before a result. It
is not offered on **Inside each cell of …**, where the cells already keep
each nucleus in. It opens closed, its title saying the choice: *Tissue
outline: none*.

Its own **Tissue outline** row and **Show the tissue outline** tick are
apart from Cells': a pick here does not change Cells' pick. Its default is
always **No outline**. Each item's tooltip says what it does:

- **Outline of the objects you cleared**: "New nuclei are kept only inside
  the outline of the objects you cleared on this patch." Grey until a Clear
  is in force.
- **Shrink-wrap around the stain**: "New nuclei are kept only inside a
  smooth outline around the stained tissue. With a nuclear stain alone,
  lone nuclei can fall outside it. Gaps narrower than Bridge gaps
  (Advanced) are closed over."
- **No outline**: "Nothing is left out for lying outside the tissue, as
  before."

It is one outline for both presets, with the same **Dark below** and
**Bridge gaps**, so it is not measured again when you switch preset.

- **Anywhere in the box**: a nucleus with 70 % or more of it outside the
  outline is left out, and the others are cut to it. The count under the
  result says how many: "1 nucleus lay outside the tissue outline and was
  left out".
- **At the markers I place**: the outline only cuts. A nucleus you clicked
  is never left out for lying mostly outside, only trimmed. A marker whose
  whole nucleus lies outside makes nothing; its row says "At the last
  Preview this marker's nucleus lay outside the tissue outline and was left
  out."

## Preview, Stop and the grey line

Preview shows what would be added; Stop ends it.

**Preview** sits just above the two buttons at the bottom, so it is always
in reach. It reads **Preview again** once a result is on screen. **Clear
objects** sits to its left while a box is placed.

Beside it are **Stop**, a busy bar and one grey line saying what runs now:
"Reading the box...", "Finding markers...", "Building the wall
picture...", "Filling the empty space..." (Spread: "Spreading from each
marker..."), "Smoothing the new objects..." (Nuclei: "Finding bright
objects..."). The strip is always drawn, dimmed while nothing runs, so the
tab never jumps.

While nothing runs, the grey line says what **Clear objects** is for:
"Clear makes room by deleting old objects."

The bar says what kind of wait it is:

| The bar | What it means |
|---|---|
| Moving to and fro | The work runs in the background and napari stays usable: a preview, or something being read ("Measuring the box...", "Measuring the patch...", "Measuring the tissue outline...", "Reading the run's objects..."). While something is only read, **Stop** stays grey. |
| Still | The tab itself works, and napari is frozen for a moment: "Writing the new objects...", "Drawing the new objects...", "Clearing the objects...", "Taking the objects back...", "Taking the result off the screen...", "Drawing the wall picture...", "Drawing the markers..." (the first marker of a box). |
| Stepping | On a whole patch the tab counts the parts of a long wait, one step at a time. It never shows full while napari is still frozen. |

**Stop** throws the run away: "Stopped. Nothing from this box was added."
Nothing is written, and the box stays. While a preview runs, Stop is the
one way out: **Close box** is grey until it has finished or stopped.

While a preview runs, every change is refused rather than half-applied:
moving the box, a click, a preset or channel change, the Advanced settings.
The first line says "Wait for the preview to finish, or press Stop."

## The result

**Result** lists every new object.

Each row shows a tick, *Object 1234*, its size in voxels, and
sometimes a chip. It shows four rows at a time: scroll for more. Rows
with a chip come first, in this order:

| Chip | What it means | Starts |
|---|---|---|
| **two in a cell** | Inside each cell: that cell of the other run got two nuclei. Hover the row: "Cell 812 of that run holds 2 nuclei here. It may be two cells drawn as one, a dividing cell, or a neighbour's nucleus poking in. Each is added on its own; untick any you do not want." | Ticked |
| **cut at edge** | Inside each cell: "The border of cell 812 cuts off more than a quarter of this nucleus. The border may run through the nucleus — check it." | Ticked |
| **edge** | The object has a voxel in the box's outer 3 layers (**Edge zone**): the box probably cut it. A lone object is never marked. | Unticked |
| **small** | Under a fifth of the median size of the objects in this result. *Small* is relative to this result, not a fixed size. | Unticked |

Unticking is a suggestion, not a rule: tick anything you want. **All** and
**None** tick or untick every row. Ticking changes the colours only, and
nothing is computed again.

An unticked object stays in the three side views, drawn faintly in its
row's colour. The main view shows only the ticked ones, exactly what
**Accept** will write.

The first line counts what was found, for example "12 new objects found · 3
left unticked (at the box edge)". When every row started unticked, it names
the button: "12 new objects found · none ticked (at the box edge) — press
All, or tick the ones to add".

Below the list, one grey line counts what the tool set aside, for example
"2 markers fell in dark space and were skipped · 1 object vanished when
smoothed and was left out". When it is cut short, hover it to read it
whole; the same text is in the log.

**Show what the tool sees** (Cells only) shows the wall picture the fill
followed, in the main view. It shows one slice of it, at the depth of the
XY view, moving as you scroll that view. Drawing it takes a moment: the
first line says "Drawing the wall picture…" meanwhile. On Nuclei it is
grey: "Nuclei builds no wall picture — the walls are a Cells idea."

**Show candidates as outlines** draws the new objects as outlines in the
three side views, so the membrane under them stays visible. The 3D view
cannot show outlines. The tick is kept when you Discard and preview again
in the same box.

A new object never reuses the number of an object you deleted or cleared.

## Accept, Discard, Close box

The two buttons at the bottom never move.

The second has one word for each meaning, and one grey line under the two
says what they do:

| When | The two buttons | The line under them |
|---|---|---|
| No box | A grey **Accept** and a grey **Close box**. | "Place a box to start." |
| A box is up | **Accept**, grey until a result is on screen. **Close box** removes the box and its markers; nothing is added. | "Close box ends this box; nothing is added." After a Clear: "Close box removes the box; what you cleared stays cleared until you Undo." |
| A result is on screen | **Accept (n)** writes the ticked objects, only into empty space, and opens the review. **Discard** throws the result away; the box and your markers stay. | "Accept keeps the ticked objects. Discard throws this result away; the box stays." |
| The review | **Done** and **Undo all**: see *After Accept — the review*. | |
| A preview runs | The second button is grey: **Stop** is the way out. | |

On a box, Accept takes a moment: the first line says, for example, "Adding
4 objects…" while the new objects are written.

Reshape and Refine end with **Discard**. Add ends a box with **Close box**
instead, because here Discard only throws a result away and keeps the box.

A result goes stale as soon as you change what it was made from: the box,
the markers, a setting. It is then taken down, and the tab asks for
another Preview.

Closing this window with its **X** only hides it. The session stays open,
with its box, markers and result, and **Advanced Features...** in the
annotator brings the tab back. Until you finish the box, switching run in
Step 3 or starting Batch Refine is refused.

## After Accept — the review

The tab turns into a review of this session's work.

The first line counts it, for example "Added 12 objects · 34,567 voxels",
over the **Added this session** list. Rows with a *two in a cell* or
*cut at edge* chip come first, so they are in view.

When cells got two of the new nuclei, the first line says how to find them
later: "Added 14 objects · 2,345 voxels · 2 cells hold two nuclei — after
Save, run Extract and pick that run under Compare with to find them."
**Compare with** is the run drop-down in the **Settings...** window of QC
Features.

| Button | What it does |
|---|---|
| **Refine all ▸** | Opens Batch Refine with every object added this session as its target, *Added this session (N)*. Pick a recipe saved on the Refine tab and run it on all of them. |
| **Refine ▸** | Takes the one object selected in the list to the Refine tab. It is grey until exactly one row is selected. |
| **+ Add another** | Starts again in the same box, with the same preset and marker source; click markers are cleared. The line then says, for example, "Close box ends this box and goes back to the 12 objects already added." |

The two buttons at the bottom come with the line "Done keeps the 12
objects. Undo all takes back every Accept since the first box.":

- **Done** closes the session and keeps everything. After it, the main
  Undo button takes the objects back, one Accept at a time.
- **Undo all** takes back every object added this session, newest first.
  It asks first: "Take back all 12 objects added this session?", with
  **Take them back** and **Keep them**. It never undoes a Clear.

The main **Undo** still works during the review, because the review is not
an open edit. Objects it takes back leave the list. When none is left, the
review closes.

**A batch on the new objects.** If you ran Batch Refine on them and
accepted it, that batch sits on top of them, so **Undo all** stops at it.
Press the main Undo to take the batch back, then **Undo all** again.

While Batch Refine runs, or waits for its Accept or Reject, Add refuses to
place a box, preview, accept, add another or undo. Rejecting a batch puts
the objects back as they were before it, so anything added meanwhile would
be lost.

## The panel, top to bottom

Where everything sits on the Add tab.

The Add tab has the same slots as the other tools of this dock. What you
cannot use yet is hidden, not greyed: a setting appears once it means
something.

| Slot | What it holds | When it shows |
|---|---|---|
| The chevron line | *Fills empty space inside a box with new objects — many at once.* Click it for the Clear exception and what each preset does. | Always |
| **Status** | The first line, with a coloured dot: what the box holds, what was found, or why **Preview** is grey. Under it, room for one amber line. | Always |
| The box | **Place box** and **Whole patch**; with a box, **S**, **M**, **L**, **Whole**, **Size & position…** and **⌖**, and a grey line on how to move it. | Always |
| **What are you adding?** | The **Adding** drop-down and the subsections under it, one open at a time. Nuclei: **Brightness**, then **Markers** and **Tissue outline** when they apply. Cells: **Markers** and **Walls**. | Cells' subsections once a box is placed |
| **Result** | The new objects with their ticks, and one line counting what was set aside. | Once a Preview found something |
| **Advanced** | The rows that apply, closed, with a one-line summary. | Once a box is placed |
| The pinned strip | **Clear objects**, **Preview**, **Stop**, the busy bar and the grey line. | Always, just above the buttons |
| The two buttons | **Accept (n)** or **Done**, and **Close box**, **Discard** or **Undo all**, with one grey line under them. | Always |

After **Accept** the review takes the place of everything between the
first line and the pinned strip.

## Advanced

Advanced holds the rarer settings of each preset.

It sits at the bottom of the tab, closed, with a one-line summary of the
current values. It appears once a box is placed. A row that cannot apply is
hidden, not greyed, and the summary leaves it out too.

**Cells.** Distances in µm (see *The voxel size*). Each row: what it does
for the cells, how, its range, when to change it.

| Row | What it does | Default |
|---|---|---|
| **Grow by**, and with Spread **Wall cost**, **Growth limit**, **New cells include the membrane at their edge** | How each marker becomes a cell: see *How cells grow*. On a whole patch a line above them says what fills the patch. | Fill to the walls |
| **Shrink run objects** | Keeps neighbouring markers apart. Each run object loses every voxel this close to its edge before it becomes a marker. One too small to survive is skipped. With Fill to the walls, your kept objects also compete from a core this much smaller; they keep every voxel. That holds while the row is hidden too. 0 to 5 µm. Raise it if two touching run objects grow one cell. | 1.0 µm, a working default |
| **Treat dark space as outside** | Stops new cells at dark space, the way the box edges stop them. An object next to open space does not spill into it. Dark space sits below **Dark below**: dark in every channel. An automatic marker half or more in dark space is skipped; a click never is. It is always so under a tissue outline. Untick it if dim cells come out empty. | Ticked |
| **Dark space reach** | How far a new cell may reach into dark space at its edge. The dark space is shrunk by a ball of this radius before it stops the fill. It is also cleared this far around each click. 0 to 10 µm. Raise it if cells stop short of their dim edge. | 2.0 µm, a working default |
| **Dark below** | How dim counts as dark space; it also sets the shrink-wrap outline. Below **Dark below** × the patch's [Otsu threshold](step3_terms.md#otsu-threshold) is dark, so 0.50 is half of Otsu. A factor, 0.05 to 1. Lower it if dim cells come out empty. | 0.50, a working default |
| **Bridge gaps up to** | With the shrink-wrap: "The tissue outline closes over gaps up to about this wide, a little wider after its blur. Keep it below the narrowest fold, lumen or wound you want left open." A closing of radius half this; 0 to 30 µm. Raise it if a faint face breaks the outline. | 10 µm; 16 µm with one channel |

**Dark below** cuts the same picture as the shrink-wrap (see *The tissue
outline*). Its Otsu threshold is taken once per patch, on an even sample of
at most a million voxels.

**Treat dark space as outside** is remembered for this workspace. Under a
tissue outline it and **Dark space reach** are grey; **Dark below** stays
live.

**Nuclei.** On Anywhere in the box and At the markers I place:

| Row | What it does | Default |
|---|---|---|
| **Separate touching objects** | "Splits objects that touch, so a marker takes the nucleus it sits on, not its neighbours. Off: one object per bright blob; at the markers, two clicks in one blob still split it." One tick for both; unticked, it stays off until **Close box** or **Done**. | Ticked |
| **Spacing** | How close two nuclei may sit and still come out as two. On Anywhere, the least distance between two seeds of the split, in voxels on every axis, 1 to 30. On the markers, their own box (see below). Shown while Separate touching objects is ticked. Lower it if touching nuclei come out joined. | 3 voxels; 5 voxels across on the markers |
| **Local contrast strength** | How hard Local contrast evens the box out. It is the clip limit: how far it may stretch any brightness. 0.001 to 1. Raise it if dim nuclei stay under the threshold; lower it if noise turns into specks. | 0.01, the library's own default |

The markers' Spacing has its own tooltip: "How far apart the middles of two
nuclei must be for them to count as two, in voxels of the full-size image
across (the same distance in microns between slices). The default suits
most nuclei; much higher joins close neighbours to the nucleus you click;
much lower can let a click spread through rough, uneven stain."

With ▸ Tissue outline's **Shrink-wrap around the stain**, Nuclei
adds two rows above these. **Dark below** here sets the shrink-wrap and
nothing else. Lower it if dim tissue falls outside the outline. **Bridge
gaps up to** works as on Cells: it is one outline for both presets.

**Nuclei, inside each cell.** In µm, in place of the three above:

| Row | What it does | Default |
|---|---|---|
| **Nucleus radius** | "The usual radius of a nucleus. It sets the size of the bright spots the finder starts from." 1 to 10 µm. | 2.5 µm |
| **Nucleus edge** | "Where each nucleus's edge is drawn: this share of the way from the cytoplasm up to the nucleus's own brightest point. Lower draws bigger nuclei." A share, 0.05 to 0.90. | 0.25 |
| **Gap that splits two nuclei** | "Two nuclei in one cell stay separate only when the darkest point between them is below this share of the dimmer one; otherwise they become one nucleus." A share, 0.30 to 0.95. | 0.70 |

*Under the hood* says how the finder uses all three. The darkest point
between two nuclei is, more exactly, a saddle. It is the darkest point on
the brightest path from one to the other.

**Both presets:**

| Row | What it does | Default |
|---|---|---|
| **Untick objects at the box edge**, **Edge zone** | Leaves the objects the box probably cut unticked. An object with a voxel in the box's outer **Edge zone** layers starts unticked; a lone object stays ticked. Voxels, 0 to 20. Hidden on the whole patch. Lower it if whole objects near a face start unticked. | Ticked; 3 voxels, a working default |
| **Smallest object** | Leaves out specks: objects smaller than this many voxels. 0 keeps every one; up to 1,000,000. Raise it if debris comes out as objects. | 0 voxels |
| **Smooth the added objects**, **Smoothing** | Rounds off each new object's surface. Its [signed-distance map](step3_terms.md#signed-distance-map) is blurred by a Gaussian. The object is then redrawn where the map crosses zero. σ is the blur's width in voxels of the full-size image, the same on every axis: 0.1 to 10. Lower it if small objects vanish. | Ticked, off on Inside each cell; 1.5 voxels |
| **Update as I click**, **Always update as I click** | See below. | On; off |

Smoothing happens in the preview, so what you see is exactly what Accept
writes. Smoothing is in voxels of the full-size image: 1.5 is gentle. It
can make a very small object vanish: that object is left out and counted.
A half-size session (the patch opened at half size, under Curate)
smooths a little less: see *Under the hood*.

### Update as I click

**Update as I click** shows the objects as you click, on Nuclei ▸ At the
markers I place and Cells ▸ Click markers. It is on by default: "Finds the
objects again after every click and setting change, so you see the result
without pressing Preview. Preview still works."

**Where it updates.** Nuclei markers always update as you click, on a box
and on a whole patch. On Cells it depends on the region, its size and its
walls:

| Cells region | Size | Wall type and Grow by | As you click |
|---|---|---|---|
| A box | Up to 1 million voxels | Any | Updates; with other walls or Spread, the whole box is filled again |
| A box | 1 to 20 million voxels | **Membrane sheets** or **Intensity edges**, **Fill to the walls (as before)** | Updates |
| A whole patch | Up to 20 million voxels | The same | Updates, filled the way a box is |
| A box over 1 million voxels, or a whole patch | Up to 20 million voxels | Any other | Waits for Preview |
| A box or a whole patch | Over 20 million voxels | Any | Waits for Preview |

The objects are found again a moment after each marker you place or
remove. Those on screen stay until the new ones replace them, and nothing
on the tab goes grey. A setting you change clears the result until the next
update draws it. A Preview pressed when the result already matches does
nothing.

**Accept while it updates** waits for the last click. The first line says
"Accepting once the last click is drawn." and the button reads
**Accepting…**. No new marker can be placed until it is done.

The first update of a Cells region prepares it, so it takes longest. After
that, the quick update floods the wall picture again only in a window
around each click. The tooltips call it the quick fill.

A flat spot is a few touching voxels with exactly the same value in the
wall picture. Two cells can reach it at the same moment. The quick update
may then give it to the other cell than a Preview would.

So the update steps aside when such spots are more than a stray few: over
one pair per 100,000 voxels, or any one spot over 3 voxels.

Ties at the picture's darkest and brightest values do not count. A region
of up to a million voxels is then filled whole, in under a second; a larger
one waits for Preview.

At the never-set spacing, the line under the tick names the default spacing
instead. It does so with or without a tissue outline: the true voxel size
may remove the flat spots. One known cause is the outline's smallest piece,
1000 µm³. At a stand-in 1.0 µm, specks in the dark can count as tissue.

On a Nuclei whole patch, turning the tick on or off can move a few voxels.
They lie inside a nucleus with several markers, where two of them meet.
Nuclei's per-click shortcut takes no outline, so with a tissue outline each
click runs the full finder.

When a region waits, the first line asks for a Preview. A short grey line
under the tick names what would lift the wait (see *Messages*).

A whole patch filled as you click is filled the way a box is: tissue far
from every marker fills too, and the membrane tick is not applied. The line
at the top of Advanced says "Filled as you click, the way a box is: tissue
far from every marker fills too. To keep it empty, untick Update as I click
and press Preview." The summary reads "filled to the walls".

When the quick update cannot take such a patch, the line reads "Filled on
Preview, the way a box is: tissue far from every marker fills too. To keep
it empty, untick Update as I click and press Preview." With **Always update
as I click** on it reads "Filled a moment after your clicks (Always update
as I click is on), the way a box is: tissue far from every marker fills
too."

On Cells, the quick update is made ready once per session, a few seconds
after the first box. A click on a region over a million voxels before then
waits: "Preparing the fill — your clicks will be drawn in a moment." The
cells appear by themselves once it is ready. Nuclei never waits for it.

**Always update as I click**, on Cells ▸ Click markers, shows while Update
as I click is on. It is off by default, and off again each time napari
starts: "Runs the quick fill even where its flat spots could place a few
tied voxels differently from Preview, and where the quick fill cannot run
at all, redoes the region a moment after you stop clicking. That may take
minutes on a large region or a slow Wall type; the first line says how
long." It lifts the 20 million, Wall type and Grow by limits, at two
costs. The 100 million Preview limit and the preparing wait still apply.

- **Flat spots.** Where two cells grow into the same flat spot, a few
  voxels can go to the other cell than a Preview would give them. A Preview
  pressed with the tick on still fills the region exactly.
- **A slower update.** Where the quick update cannot run at all, the region
  is filled whole, as a Preview fills it, a moment after your last click.
  The first line says roughly how long, for example "Updating the region —
  about a minute here." **Stop** stays live and stops it.

## The voxel size

Cells and two of Nuclei's ways measure in µm, so they need the voxel size.

The click balls, the shrinking of run objects and the reach into dark space
are all in microns. Cells uses the patch's own voxel size when it has one.
Otherwise it uses Step 3's own **Spacing**, set under QC Features →
Settings… in Step 3: the **Settings…** button beside **Extract**, row
**Spacing**.

A voxel size counts as set when it comes from **Set spacing…** on the
Session list, from Step 1 or from the file. QC Features → Settings… counts
only when you change its Spacing fields there, by typing in them. Pressing
OK with them left at 1 / 1 / 1 does not count.

A 1 / 1 / 1 typed in counts as set only until you open another workspace
or patch folder.

Never set, it is the default 1.0 µm, and Cells runs on it anyway:
nothing is refused and nothing is grey. An amber line says so: "Spacing is
the default 1.0 µm here — if your voxels are smaller, set their size with
Set spacing… in the Session list, so the µm knobs mean what they say."

On voxels of about half a micron, every µm setting then acts at about half
its size. A **Ball** of 1 µm has a radius of 0.5 µm in the tissue. Spread's
reach of about 6 µm is about 3 µm. The outline's 1000 µm³ floor is
125 µm³. So set it once. **Set spacing…** works while a box is placed.

**In µm, converted per axis:** these need the voxel size, and hold on
anisotropic voxels.

- **Ball**, **Shrink run objects** and **Dark space reach**.
- **Wall cost** and **Growth limit**, both priced per µm of path, and the
  membrane step's 1 µm.
- The 2 µm blur behind **Dark below**, **Bridge gaps up to** and the
  outline's 1000 µm³ floor.
- The whole patch's 6 µm background floor.
- **Nucleus radius** and every length of Inside each cell.
- The wall picture's blur, and the markers' **Spacing**: both set in
  voxels across, held to the same µm in depth.

**In voxels, the same number on every axis:** these ignore the voxel size.
On slices twice as thick, they reach twice as far in depth.

- Anywhere's **Spacing**, **Edge zone** and **Smallest object**.
- **Smoothing**, in voxels of the full-size image.
- **Remove haze** (a disk of radius 15 pixels, per slice) and **Despeckle**
  (size 2).

Nuclei ▸ Anywhere in the box needs no voxel size: its settings count voxels,
and only its distance map uses one. Nuclei ▸ At the markers I place (its
**Ball**) works in µm. So do Nuclei ▸ Inside each cell and a Cells whole
patch, and they show the same line. Nothing in Add refuses because the
spacing was never set.

## Closing the annotator

The panel's × closes at once, without asking.

When the annotator window is asked to close with Add work on screen, it
asks first, in a window titled *Uncommitted Work*. That work is a preview
running, new objects not yet accepted, or click markers placed. **Go
Back** keeps everything; **Discard** throws it away and closes.

**Be aware:** the × on the title bar of the annotator's panel in napari is
the one that does not ask. The preview and your markers go with it.
Nothing unaccepted was ever written, and objects you accepted stay. Press
**Accept** or **Close box** before you close.

While a box is open, the patch and the run cannot be switched. With any
other edit open, **Switch**, **Place box** and **Whole patch** say "Accept
or reject the open edit first." and do nothing.

## Under the hood

The methods, sizes, timings and what the tool keeps, for the curious.

### What each preset computes

The methods, in the order they run. Each name links to its entry in
[Terms used in Step 3](step3_terms.md).

**Nuclei ▸ Anywhere in the box:**

1. **Local contrast**, when ticked: [contrast
   equalisation](step3_terms.md#clahe) of the box, in 3D.
2. A threshold: yours, or **Auto**, the box's [Otsu
   threshold](step3_terms.md#otsu-threshold).
3. Touching blobs are split by a [watershed](step3_terms.md#watershed) on
   their [distance transform](step3_terms.md#euclidean-distance-transform).
4. Objects under **Smallest object** are left out, and the rest smoothed.

**Cells with a membrane stain:**

1. The membrane channel becomes the [wall
   picture](step3_terms.md#wall-picture): a map from 0 to 1, bright on
   walls.
2. Dark space, or a tissue outline, marks where no cell may grow.
3. The [markers](step3_terms.md#marker) come from another run, from
   nuclei in a second channel, or from your clicks.
4. The markers grow: a watershed of the wall picture, or a race of least
   path cost (see *How cells grow*).
5. Each marker keeps one piece, and the pieces are smoothed.

### Sizes, times and what is kept

**Sizes and limits.** On Cells a Preview fills a box or a whole patch of up
to 100 million voxels. Nuclei ▸ Anywhere in the box has the same limit on a
whole patch.

**Time.** A whole-patch Preview takes longer the bigger the patch. With
**Membrane sheets** on a fast computer it took about 2 minutes on a 24
million voxel patch, and about 13 near the 100 million limit. Above 20
million voxels an amber line gives a rough figure first.

**The ridge wall types.** **Vessel ridges** and **Thin-faint ridges** build
their wall picture slowly. On a fast computer that takes about a minute per
6 million voxels, on top of the rest. A whole-patch Preview took about 6
minutes on a 24 million voxel patch, 4 of them for the wall picture.

They need two to three times the memory of **Membrane sheets**, roughly 20
GB near the 100 million voxel limit. The figures above 24 million voxels
are estimates, not measured. Their amber line shows on a box of 2 million
voxels or more. On a whole patch it names the memory once that is 8 GB or
more.

**The kept wall picture.** A whole patch builds its wall picture once, at
the first Preview, even a refused one. It is kept for the next Previews on
the same patch and run, after Close box or Done too.

It is built again when the wall channel, its preparation, the wall type or
the spacing change, or after a patch switch. A box of up to 20 million
voxels keeps its own wall picture the same way, until it is moved or
resized. A larger box builds it at every Preview.

**What else is kept.** The tissue outline is kept for the next box on the
same patch and run, after Close box, Done or **+ Add another** too. It is
measured again when Bridge gaps, Dark below or the channels change, when
the Clears in force change, or after a patch switch.

Nuclei masks found on a whole patch are kept for its next Preview. They are
found again when the objects, the Clears in force, the nuclei channel, its
threshold, the voxel size or the half size change.

numba is a package in EpiCycle's environment that makes the cell growth
fast. A Cells whole patch and Spread from each marker need it. Its check is
made once per napari session; a Preview that finds it cannot run says so
and is not tried again. The full reason goes to the log.

**One amber line at a time.** The tab has one amber slot under the first
line. When a line about the outline, one channel, half size or a slow patch
shows, the spacing and dark-space lines give way: they move into the
Advanced help line.

**Numbers.** New object numbers are kept through **Save Curation** and
**Extract**, and after you close and reopen napari.

**Half-size sessions.** A half-size session opens the patch at half size:
the **Downsample patches 2× on load** tick in Step 3's **Curate** section,
read when a patch is next opened. The other run is shrunk to match before
it is read. The micron settings still mean microns.

In a half-size session, objects come out slightly larger, and **Smallest
object** means about eight times more full-size voxels. Smoothing counts
voxels of the full-size image. A new object is smoothed a little less than
at full size. At half size a Smoothing of about 1.2 or below does nothing.

Smallest object, Edge zone and Anywhere's Spacing count voxels of the
half-size image. A Smallest object of 100 is about 800 full-size voxels.

**Inside each cell.** The other run is read again for each new box, and
dropped when you change the preset or leave Add.

How it finds each nucleus. Every length is in µm, converted per axis, so it
holds at any voxel size, anisotropic included.

- The channel is blurred by 0.5 µm. The [Otsu
  threshold](step3_terms.md#otsu-threshold) of that blur, measured once
  for the whole patch, is the reference level.
- The background is measured per Z slice: the median of the dim part
  inside the cells. So dimming with depth is followed slice by slice.
- Centres: a [Laplacian of Gaussian](step3_terms.md#laplacian-of-gaussian)
  at 0.5 and 0.7 × **Nucleus radius** finds round bright spots. A centre
  closer than 0.6 × the radius to a stronger one is dropped.
- Edge: each nucleus gets its own level, background + **Nucleus edge** ×
  (its peak − background). The nucleus is its voxels at or above that
  level, joined to its centre. So dim and bright nuclei both come out at
  their own size.

The finder's brightness levels are measured once for the whole patch and
used for every box. Which cell a nucleus goes to is still decided inside
the box, so a nucleus near the box edge can go to a cell lying mostly
outside it.

Its grey line names each step (see *Messages*). **Stop** acts between the
steps and every 200 cells or nuclei. Drawing the edges is one step it cannot
cut short.

## Messages

The lines the tab shows, what they mean and what to do.

They show in the first line, at the top of the tab, unless the row says
where. The grey line under the
busy bar says what runs now.

### The box and the whole patch

| When you see it | What it means | What to do |
|---|---|---|
| "Place a box over the space to fill, or press Whole patch." in the first line | No box yet. | Press **Place box** or **Whole patch**. |
| "The box is the whole patch, so it does not move. S, M or L make it a box again." | You tried to move the whole patch. | Press **S**, **M** or **L** for a box. |
| "The markers placed on the whole patch were removed — place new ones in the box." | You left the whole patch and chose **Remove them**. | Place markers in the new box. |
| "The box is no longer the whole patch; for cells it was shrunk to the 100 million voxel limit." | A Cells box cannot be larger. | Nothing; or use **S**, **M** or **L**. |
| "This patch is 73.0 million voxels; a Preview may take about 9 minutes, longer on a slower computer. Stop acts between steps." in amber, or "This patch is 73.0 million voxels; a Preview may take several minutes or longer. Stop acts between steps." | A large whole patch is slow. The wait words follow the preset: *under a minute* on Anywhere in the box, a rough figure on Cells, *several minutes or longer* on the other Nuclei ways. | Use a box, or press **Preview** and wait. |
| "This patch is 73.0 million voxels; the first update reads it once and may take a while. Later clicks are quick." in amber | Nuclei markers on a large whole patch: the first click reads the patch. | Click, and wait for the first update. |
| "Measuring the patch…" | The patch is being measured. | Wait a moment. |
| "Reading the patch…" in the first line, "Reading the patch..." in the grey line | The patch is read before the Preview, or before the first update. | Wait. |
| "Working on the patch…" | A whole-patch Preview runs. | Wait, or press **Stop**. |
| "Stop takes effect when this step ends." in the grey line | You pressed **Stop** during a step that cannot be cut. | Wait: nothing is added. |
| "Stopped. Nothing from this patch was added." | The Preview was stopped. | Change what you need and press **Preview**. |
| "Showing the result…", with "Drawing the new objects..." in the grey line | The new objects of a whole patch are being drawn. | Wait a moment. |
| "An earlier preview is still finishing in the background. Wait for it to end, then press Preview again." | A stopped whole-patch fill is still ending. | Wait: the line goes by itself, then press **Preview**. |
| "Pick a run, Nuclei masks or Click markers under Markers ▸ From — a whole patch grows its cells from those markers." | A Cells whole patch has no marker source. | Pick one under **From**. |
| "This patch has no other run — pick Nuclei masks or Click markers under Markers ▸ From." | No run can give markers. | Pick **Nuclei masks from a channel** or **Click markers**. |
| "14000 in the patch · 12500 over empty space become markers." | The other run's objects, counted over the patch. "Counting the run's objects in the patch…" shows until it is in. | Nothing. |
| "12 markers were under 10 µm³" under the Result list | Some nuclei markers are very small. | Look at them before you Accept. |
| "Cells fills a whole patch only with the numba package, which is missing from this install. Use boxes." | This install lacks numba. | Use boxes, or reinstall EpiCycle's environment. |
| "Cells fills a whole patch only with the numba package, which cannot write its cache folder here. Use boxes." | numba cannot save its compiled code here. | Use boxes, or point numba's cache at a folder you can write, as the Spread line below says. |
| "Accept or reject the open edit first." | A Reshape, Refine, interpolation preview or merge is open. Rejecting it later would put back its old copy over the new objects. | Accept or reject it, then press **Place box** again. |
| "Wait for the preview to finish, or press Stop." | A preview runs, so every change is refused. | Wait, or press **Stop**. |
| "Stopped. Nothing from this box was added." | You pressed **Stop**. The box stays. | Change what you need and press **Preview**. |

### Clearing objects

| When you see it | What it means | What to do |
|---|---|---|
| "Some stuck out of the box — grow the box, or place another, to fill their space." after a Clear | Parts of cleared objects lay outside the box. | Grow the box, or place another. |
| "No object sits mostly inside this box — nothing to clear." | Nothing has over half of itself in the box. | Use **Every object in the patch…**, or move the box. |
| "This patch has no objects — nothing to clear." | The patch is empty. | Nothing. |
| "The box changed while counting — pick Clear objects again." | The box or volume moved before your answer. | Pick **Clear objects** again. |
| "The clear failed — the reason is in the log. Nothing was changed." | The write failed. | Read the log. |

### Nuclei

| When you see it | What it means | What to do |
|---|---|---|
| "Auto is measured once a box is placed." under ▸ Brightness | There is no box to measure yet. | Place a box. |
| "Nothing to separate in this box — every voxel has the same brightness." | The box is flat in this channel. | Move the box, or pick another **Channel**. |
| "This channel cannot be used to find nuclei — the reason is under Look for nuclei." in the first line | The channel has nothing bright in it: empty, or the wrong one. | Pick another **Channel**; it is measured again. |
| "Reading that run's objects…" in the first line | Inside each cell: the other run is being read. | Wait a moment. |
| "That run is marked as nuclei, so this run probably holds the cells. To find the nucleus inside each of these cells, open this patch in that nuclei run and pick this run under Look for nuclei." under **Look for nuclei** | The run you picked has a target with *nucle* in it (Nuclei, nucleus, nuclear…), so it is taken as nuclei. | Open this patch in the nuclei run and pick this run there. Do not clear your cells. |
| "Nuclei were found, but every one sits on an object already here — open the nuclei run." | The same mix-up, found at Preview. | Open the nuclei run. |
| "Only 12 % of the box is empty — new nuclei go only into empty space. Clear objects first, or open the nuclei run." before you Preview | Most of the box is taken. | **Clear objects**, or open the nuclei run. |
| "The nuclei follow that run's cells; there is no wall picture to show." on **Show what the tool sees** | Inside each cell builds no wall picture. | Nothing. |
| "Half-size session: the other run is shrunk to match, so its small or very thin objects can disappear, and new objects are saved back at full size in 2-voxel steps. For best results, press Close box, untick Downsample patches 2× on load under Curate, and open the patch again." in amber | The patch is open at half size, and the markers or cells come from another run. | For best results, do what it says. |
| "At the last Preview this marker sat on stain below the threshold, so it made nothing — move it onto the nucleus or lower Threshold under Brightness." on a dim marker row | That ball missed the stain. | Move the marker, or lower **Threshold**. |
| "At the last Preview this marker's nucleus was below Smallest object or vanished when smoothed." on a dim marker row | Its nucleus was too small to keep. | Lower **Smallest object** or the smoothing in Advanced. |
| "1 marker sat on stain below the threshold and made nothing" under the Result list | The same, counted over a result. | As above. |

### Inside each cell's grey line

On Inside each cell, the grey line names the finder's steps in turn:

- *"Reading the cells and the objects already here..."*
- *"Smoothing the nuclear channel..."*
- *"Measuring the patch's brightness..."*
- *"Finding nuclei..."*
- *"Drawing each nucleus's edge (Stop takes effect after this step)..."*
- *"Giving each nucleus to a cell..."*
- *"Splitting nuclei shared by two cells..."*
- *"Checking cells that hold two nuclei..."*
- *"Looking again inside empty cells..."*
- *"Tidying the nuclei..."*
- *"Leaving out what is already here..."*

Inside the long steps it counts, for example *"Cell 200 of 760 with a
nucleus · Checking cells that hold two nuclei..."*, *"Empty cell 200 of 275
· Looking again inside empty cells..."* or *"Nucleus 400 of 812 · Tidying
the nuclei..."*.

### Click markers and the marker list

| When you see it | What it means | What to do |
|---|---|---|
| "Tick at least one object to grow from — all 3 are unticked." | Every marker is unticked, so **Preview** is grey. | Tick at least one row in the marker list. |
| "That spot belongs to object 12 — markers go in empty space." | You clicked on an object that is already there. | Click in empty space, or clear that object first. |
| "Click inside the box." | The click landed outside the box. | Click inside it, or move the box. |
| "That spot is already inside marker 12 — click a little further away." | Two markers that close would give one object. | Click further away, or Shift+click to add a seed. |
| "That spot is inside unticked marker 12 — tick it in the list to see it, or click a little further away." | An unticked marker, not on screen, sits there. | Tick it in the list, or click further away. |
| "3 markers were outside the moved box and were removed." | Moving the box removes the markers left outside it. | Place them again inside the box. |
| "At the last Preview this marker sat inside a kept object, so it made nothing — remove it and click in empty space." on a dim marker row | Its ball ended up inside an object you kept. | Remove it and click in empty space. |
| "The object numbers moved up by 3 — something else took the old ones." | Objects were added elsewhere, so every marker's number moved; the colours follow. | Nothing. |
| "The object number moved up by 3 — something else took the old one." | The same, for one marker. | Nothing. |
| "The object numbers moved down by 3 — the lower ones are free again." | Objects were deleted elsewhere, so the numbers moved down. | Nothing. |
| "The object number moved down by 3 — the lower one is free again." | The same, for one marker. | Nothing. |

### Cells, walls and the tissue outline

| When you see it | What it means | What to do |
|---|---|---|
| "No automatic marker works on a membrane stain alone. Click once inside each object you want. If dim cells come out empty, lower Dark below or untick Treat dark space as outside." in amber | One channel and no other run, so neither automatic marker source can run. | Pick **Click markers**. |
| "Dark space is not treated as outside and there is no tissue outline, so cells grow a few µm into open background — tick it in Advanced, or pick a Tissue outline under Walls." in amber | A Cells whole patch with nothing to stop cells in open background. | Tick **Treat dark space as outside**, or pick a **Tissue outline**. |
| "Spacing is the default 1.0 µm here — if your voxels are smaller, set their size with Set spacing… in the Session list, so the µm knobs mean what they say." in amber | The voxel size was never set (see *The voxel size*). | Use **Set spacing…**. Add runs on the default anyway. |
| "Vessel ridges is slow on a whole patch: a Preview takes about 6 minutes here, most of it building the wall picture. Membrane sheets is much faster." in amber | A ridge wall type on a whole patch, before its wall picture is kept. | Wait, or pick **Membrane sheets**. |
| "Thin-faint ridges is slow on a whole patch: a Preview takes about 29 minutes here, most of it building the wall picture, and needs about 19 GB of memory. Membrane sheets is much faster." in amber | The same on a large patch, with the memory it needs. | Pick **Membrane sheets**, or use a box. |
| "Vessel ridges is slow on a box this large: its wall picture is built once, then kept for this box. Membrane sheets is much faster." in amber | A large box: the first Preview is slow, the next ones are not. | Wait, or pick **Membrane sheets**. |
| "Vessel ridges is slow on a box this large: its wall picture is built again at every Preview. Membrane sheets is much faster." in amber | A box over 20 million voxels keeps no wall picture. | Make the box smaller, or pick **Membrane sheets**. |
| "Spread from each marker cannot run here: the numba package it needs is missing from this install, so Cells fills boxes only. Reinstall EpiCycle's environment to get it back." in the Advanced help line | This install lacks numba. | Use **Fill to the walls (as before)**, or reinstall the environment. |
| "Spread from each marker cannot run here: numba, the package it needs, cannot write its compiled code to its cache folder (this install's folder may be read-only), so Cells fills boxes only. Point the cache at a folder you can write: set the NUMBA_CACHE_DIR environment variable to it, then restart napari." in the Advanced help line | numba cannot save its compiled code, often in a lab install. | Do what it says, then restart napari. |
| "Only one channel. If it is the nuclear stain, pick Grow by ▸ Spread from each marker under Advanced and set Wall cost to 0 and Bridge gaps to 16 µm — walls read from nuclei squeeze cells down to their nuclei." in amber | One channel, and markers from another run. | If that channel is the nuclei, do what it says. |
| "The objects you cleared are back, so there is no outline of them any more — Tissue outline is now Shrink-wrap around the stain." | You undid the last Clear while its outline was picked. | Nothing, or pick another outline. |
| "The tissue outline could not be measured — the reason is in the log. Pick another Tissue outline under Walls." | The outline failed. | Pick another **Tissue outline**. |
| "12 % of the markers lie outside the tissue outline and will make nothing — raise Bridge gaps, lower Dark below, or pick another outline." in amber | Over 5 % of the automatic markers lie outside the shrink-wrap. | Raise **Bridge gaps up to** or lower **Dark below**. |
| "Every marker left lay outside the tissue outline — raise Bridge gaps or lower Dark below under Advanced, or pick another outline." | Preview refused: no marker is inside. | The same. |
| "12 % of the markers lie outside the outline of the objects you cleared and will make nothing — pick another Tissue outline under Walls if they should make cells." in amber | The same, on the outline of the objects you cleared. | Pick another outline if they should make cells. |
| "Every marker left lay outside the outline of the objects you cleared — pick another Tissue outline under Walls." | Preview refused, on that outline. | Pick another **Tissue outline**. |
| "Drawn in the main view; the side views could not show it (the reason is in the log)." under **Show the tissue outline** | The side views could not take the outline. | Read the log. |
| "Not drawn: the outline could not be measured." under **Show the tissue outline** | No outline to draw. | Pick another **Tissue outline**. |
| "The tissue outline could not be measured — the reason is in the log. Pick another Tissue outline." on Nuclei | The outline failed. | Pick another **Tissue outline**. |
| "4 nuclei lay outside the tissue outline and were left out" under the Result list | Anywhere in the box left them out. | Nothing, or pick **No outline**. |
| "Every nucleus found lay outside the tissue outline — raise Bridge gaps or lower Dark below under Advanced, or pick No outline." | Preview refused on Nuclei. | Do what it says. |
| "Every nucleus found lay outside the outline of the objects you cleared — pick another Tissue outline." | The same, on that outline. | Pick another **Tissue outline**. |

### Why Preview is grey

| When you see it | What it means | What to do |
|---|---|---|
| "Measuring the box…" | The box is measured in the background after a change. | Wait a second or two. |
| "This box is 120.0 million voxels; the limit for cells is 100 million. Shrink it with Size & position… or pick S, M or L." | A Cells box over the limit. Switching from Nuclei never resizes the box. | Make the box smaller. |
| "This patch is 150.0 million voxels; a whole patch can be filled up to 100 million. Press S, M or L for a box." | A whole patch over the limit, on Cells or on Nuclei ▸ Anywhere in the box. | Use a box. |
| "Pick the channel the nuclei are bright in, under Brightness." | No **Channel** yet. | Pick it under ▸ Brightness. |
| "Pick the membrane channel under Walls." | No wall channel yet. | Pick **Channel** under ▸ Walls. |
| "Pick the nuclei channel under Markers." | Nuclei masks need their channel. | Pick **Nuclei channel**. |
| "The nuclei and wall channels must be different." | ▸ Brightness and ▸ Walls name one channel. | Pick two different channels. |
| "Place at least one marker: turn on Place markers, then click inside the box." | Click markers, or Nuclei at the markers: none placed. | Turn on **Place markers** and click. |
| "Place at least one marker: click inside the box in a side view." | The same, with **Place markers** already on. | Click inside the box. |
| "Tick at least one object to find its nucleus — all 3 are unticked." | Nuclei at the markers: every marker is unticked. | Tick a row in the marker list. |
| "Tick the object to find its nucleus — it is unticked." | The same, for one marker. | Tick its row. |
| "That run has no object in this box — move the box, or pick another run." | Markers from a run: none in this box. | Move the box, or pick another run. |
| "That run has no object in this patch — pick another run." | The same, on a whole patch. | Pick another run. |
| "None of that run's objects here can be a marker: each is in dark space, on a kept object, or too small. Move the box, or Clear objects." | The run's objects all fall on objects already here, or in dark space. | Move the box, or **Clear objects**. |
| "None of that run's objects can be a marker: each is in dark space, on an object already here, or too small. Clear objects to make room." | The same, on a whole patch. | **Clear objects**. |
| "None of that run's objects here can be a marker: each is in dark space or too small. Turn off Treat dark space as outside under Advanced." | The box holds no object yet, and every marker fell in dark space. | Untick **Treat dark space as outside**. |
| "None of that run's objects can be a marker: each is in dark space or too small. Turn off Treat dark space as outside under Advanced." | The same, on a whole patch. | The same. |
| "None of that run's objects here can be a marker: each is in dark space or too small. Move the box." | The same, with that tick off or a tissue outline deciding. | Move the box. |
| "None of that run's objects can be a marker: each is in dark space or too small." | The same, on a whole patch. | Pick another source. |
| "That run has no cell in this box — move the box or pick another run." | Inside each cell: that run has no cell here. | Move the box, or pick another run. |
| "That run has no cell in this patch — pick another run." | The same, on a whole patch. | Pick another run. |
| "That run cannot be used on this patch — the reason is under Look for nuclei." | Inside each cell: the run cannot be read here. | Read the reason under **Look for nuclei**. |
| "Dark space is not treated as outside, so objects run to the box faces wherever there is no wall — tick it in Advanced if objects come out open at the top or bottom." in amber | **Treat dark space as outside** is unticked. | Tick it if objects come out open. |
| "Batch Refine is working on these cells — Accept or Reject it first." | Batch Refine runs or waits. | Accept or Reject the batch first. |
| "The tissue outline is not measured yet — wait for it, then press Preview." | Preview was pressed before the outline was in. | Wait, then press **Preview**. |
| "Nothing to add yet — press Preview first." | **Accept** with no result on screen. | Press **Preview**. |

### What a Preview found

| When you see it | What it means | What to do |
|---|---|---|
| "Nothing found — lower the threshold or grow the box." | Nuclei: nothing above the threshold. | Lower the threshold, or grow the box. |
| "No marker sits on stain above the threshold — lower Threshold, or move the markers onto the nuclei." | Nuclei at the markers: every ball missed the stain. | Lower **Threshold**, or move the markers. **Auto** puts it back. |
| "Every marker now sits inside a kept object — remove them and click in empty space." | Nuclei at the markers. | Remove them and click in empty space. |
| "No nucleus was found inside that run's cells — check the channel, and Nucleus radius under Advanced." | Inside each cell found nothing. | Check **Channel** and **Nucleus radius**. |
| "Nuclei were found, but every one sits on an object already here — Clear objects first, or open the nuclei run." | Inside each cell: the cells are full. | **Clear objects**, or open the nuclei run. |
| "No marker was left to grow from — every marker fell in dark space, over kept objects, or was too small to use. (Nothing was changed.)" | Cells: no marker could start a cell. | Move the box, clear, or untick **Treat dark space as outside**. |
| "Every new object was below Smallest object or vanished when smoothed — lower them under Advanced." | Every object was too small to keep. | Lower **Smallest object** or **Smoothing**. |
| "The preview failed — the reason is in the log. Nothing from this box was added." | An unexpected error stopped the run or its start, not one of the refusals here (they name their reason). Also after an update as you click. | Read the log. |
| "14 new objects found · 2 cells hold two nuclei" | Inside each cell: some cells got two nuclei. | Look at the **two in a cell** rows. |
| "16 new objects found · 2 left unticked (at the box edge) · 2 cells hold two nuclei" | The same, with unticked rows. | The same. |
| "16 new objects found · 2 cells hold two nuclei · none ticked (at the box edge) — press All, or tick the ones to add" | The same, with every row unticked. | Press **All**, or tick rows. |
| "None is ticked — tick the objects to add, or press All." | You unticked every row, or pressed **None**. | Tick rows, or press **All**. |
| "1 marker now sits inside a kept object and made nothing" under the Result list | A click marker's ball ended up inside an object you kept. "2 markers now sit inside kept objects and made nothing" for more. | Remove it and click in empty space. |
| "3 cells already held a nucleus and were skipped · 5 cells had no nucleus · 2 nuclei were split between two cells at their border · 4 nuclei outside every cell were left out" | Inside each cell: what you may want to act on. | Look at those cells. |
| "4 run objects lay mostly over kept objects and were skipped" | Cells: run markers over objects you kept. | Nothing, or clear those objects. |
| "2 markers sat on stain below the threshold and made nothing" | Nuclei at the markers: balls that missed the stain. | Move them, or lower **Threshold**. |
| "Taking the result off the screen…" | **Discard**, or a preset switch over a result. | Wait a moment. |
| "The box changed after this preview — press Preview again." | At Accept: the box changed after the result was made. | Press **Preview** again. |
| "Those voxels are already taken — move or grow the box and try again." | At Accept, the space was no longer empty. | Move or grow the box, and preview again. |
| "The label volume has no free ids left for this many objects. (Nothing was changed.)" | The patch has run out of object numbers. | Add fewer objects at a time. |

### Updating as you click

| When you see it | What it means | What to do |
|---|---|---|
| "Wait — Accept is finishing; place more markers after it." | Accept waits for the last click. | Wait. |
| "Accept was cancelled — the result changed before it was drawn; press Accept again." | The result changed while Accept waited. | Press **Accept** again. |
| "Wait — the last click is still being drawn; Clear once it appears." | **Clear objects** waits for the update. | Wait, then clear. |
| "Preparing the patch..." then "Building the wall picture..." in the grey line | The first update of a Cells whole patch. | Wait: later clicks are quick. |
| "This patch is 18.0 million voxels; the first update prepares it once and may take a while. Later clicks are quick." in amber | A Cells whole patch over 5 million voxels, not yet prepared. | Click, and wait for the first update. |
| "Press Preview to see the cells — this box is over 20 million voxels." | Too large to update as you click. | Press **Preview**, or tick **Always update as I click**. |
| "Press Preview to see the cells — this patch is over 20 million voxels." | The same, on a whole patch. | The same. |
| "This box is 25.0 million voxels; a Preview may take about a minute, longer on a slower computer. Stop acts between steps." in amber | Such a box fills in one go at Preview. | Press **Preview** and wait. |
| "Press Preview to see the cells — this box is not updated as you click." | Another Wall type, Spread, or flat spots in a box over a million voxels. | Press **Preview**. |
| "Press Preview to see the cells — this patch is not updated as you click." | The same, on a whole patch. | Press **Preview**. |
| "Press Preview to see the cells — at the default 1.0 µm spacing this box is not updated as you click; Set spacing… in the Session list may change that." | The flat spots may come from the never-set spacing. | Set the voxel size with **Set spacing…**. |
| "Not live over 20 million — tick Always update as I click." under the tick | The region is too large. | Tick **Always update as I click**, or press **Preview**. |
| "Not live here: Wall type — tick Always update as I click." under the tick | Walls other than Membrane sheets or Intensity edges. | The same. |
| "Not live here: Grow by — tick Always update as I click." under the tick | Grow by is on Spread from each marker. | The same. |
| "Not live here: flat spots — tick Always update as I click." under the tick | The walls have flat spots. | The same. |
| "Not live here: default spacing — Set spacing… may help." under the tick | Flat spots at the never-set spacing; the true voxel size may remove them (see *Update as I click*). | Use **Set spacing…**. |
| "Not live here: the quick fill could not run — press Preview." under the tick | The quick update failed; the console says why. | Press **Preview**. |
| "Preparing the fill…" under the tick | The quick update is being made ready. | Keep clicking: the cells appear by themselves. |
| "Updating the region — about 35 s here." | Always update as I click is filling the region whole. "Updating the region — this takes a few seconds here." under ten seconds. | Wait, or press **Stop**. |

### The review

| When you see it | What it means | What to do |
|---|---|---|
| "Taking back 12 objects…" | **Undo all** is working. | Wait. |
| "The main Undo took back the last objects added here; they are off the list." | The main Undo took back an Accept. | Nothing. |
| "The main Undo took back the objects added here, so the review is closed." | Nothing is left in the review. | Nothing. |
| "Commit Triage or a new extraction made the objects added here permanent; the review is closed." | The main Undo was emptied; the objects stay. | Nothing. |
| "Nothing was taken back — a later edit is in the way. Undo it first, or use the main Undo button." | A later edit, such as an accepted batch, sits on top. | Press the main Undo first, then **Undo all**. |
| "Took back 4 of 12 added objects — a later edit is in the way of the rest." | Only the newer objects could be taken back. | The same. |
| "The objects you cleared are still cleared — the main Undo button brings them back." | **Undo all** never undoes a Clear. | Use the main Undo for the Clear. |
| "Added 12 objects · 34,567 voxels. Select one object in the list to refine it." | The review, with no row selected. | Select one row, then press **Refine ▸**. |
| "The objects are in the volume, but recording them failed — the reason is in the log. Undo all cannot take them back." | At Accept: the objects were written, but the review could not record them. | Read the log. |

## Problems

What to check when Add does not do what you expect.

### Preview stays grey

The first line of the tab always says why, in amber. Find that line under
*Messages*. The usual reasons are a channel not picked, no marker placed, a
box over the limit, or a measurement still running.

### Dim cells come out empty

Their inside is so faint that it reads as dark space. It sits below **Dark
below** × the patch's Otsu threshold: dark in every channel. Lower **Dark
below** under Advanced, or untick **Treat dark space as outside**. Unticked,
the box edges alone stop the fill. Then an object next to open space may
spill into it, so look at those before you Accept.

### Cells leak through a gap

The fill ran through a gap in the walls, into a neighbour's space or out of
the tissue. Pick **Grow by ▸ Spread from each marker** (see *How cells
grow*). With Spread, a lower **Growth limit** or a higher **Wall cost**
keeps cells closer to their markers. A **Tissue outline** also keeps cells
inside the tissue.

### Two touching nuclei came out as one

On Nuclei, keep **Separate touching objects** ticked, and click each nucleus
once. On Anywhere in the box, a lower **Spacing** splits more. With **Nuclei
masks from a channel**, two touching nuclei can give one marker, so one
cell. Untick it in the **Result** list, then fill its space with a box and
**Click markers**.

### Objects come out open at the top

With **Treat dark space as outside** unticked, objects run to the box faces
wherever there is no wall, and an amber line says so. Tick it again in
Advanced.

### Markers were lost when the panel closed

The × on the title bar of the annotator's panel closes without asking.
Unaccepted markers and results go with it. Press **Accept** or **Close
box** before you close (see *Closing the annotator*).

## Related

The dock's other tools, and where you clear objects first.

- [Reshaping an object](annotator_3d_reshape.md): cut one merged object into
  several.
- [Refining the shape of one object](annotator_3d_refine.md): fix one new
  object's outline after Accept.
- [Label Navigator](annotator_3d_navigator.md): **Delete Label** clears the
  bad objects first.
- [3D Curation Tools](annotator_3d_main.md): the side views, the keys and
  the brush.
- [Terms used in Step 3](step3_terms.md): what each word in these guides
  means.