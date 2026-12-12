# Refining the shape of one object

<!-- quick card | fix-one-objects-shape -->
**Fix one object's shape**

> When the shape of one of your objects (cells, nuclei, whatever you segmented) is wrong, fix it here.

1. Click the object's row in the Label Navigator, the floating table of
   objects. **Selected**, near the top of this tab, shows its number.
2. Pick from the **Method** list what fits the fault.
3. A **Channel** row appears? Pick the stain the method should read.
4. Press **Preview**: the object takes its new shape in the 3D view and the
   three side views (XY, XZ, YZ).
5. **Accept** keeps the new shape; **Discard** restores the old one.

Tip: **Save Curation**, under **Curate** in the Step 3 panel, saves to file. **Undo**, beside it, takes an Accept back until you change patch or run.

Related: [Which method for which problem](#which-method-for-which-problem) · [Reshape](annotator_3d_reshape.md) · [Add](annotator_3d_add.md)
<!-- /quick -->

<!-- quick card | smooth-a-staircase -->
**Smooth a staircase**

> An object drawn or filled in slice by slice has a staircase down its sides. Smooth rounds it off.

1. Select the object in the Label Navigator. Set **Method** to
   **Smooth (signed distance)**.
2. Raise **Blur through depth**: the outline evens out from one slice to the
   next, and the steps go.
3. Raise **Blur within a slice**: the outline rounds off inside each slice,
   and jagged corners go.
4. Press **Preview**: the new shape shows in every view.
5. Look at the XZ or YZ view, which cut through depth: the sides should run
   smooth. Press **Accept**, or **Discard**.

Tip: A big blur can wipe out a thin object: **Accept** then reads **Delete object N**, N being its number. Press **Discard** and lower the blur.

Related: [Settings: Smooth](#smooth-signed-distance) · [Chain several steps](#chain-several-steps)
<!-- /quick -->

<!-- quick card | settle-onto-the-wall -->
**Settle onto the wall**

> Settle moves an outline just off the membrane onto the wall the tool finds in your membrane stain.

1. Select the object in the Label Navigator. Set **Method** to
   **Settle onto the wall signal**.
2. Pick your membrane stain in **Channel**. Leave **Wall type** on
   **Membrane sheets**.
3. Set **Edge may move**: the furthest, in microns, the outline may go.
4. Press **Preview**: outline facing background, where no object is, slides
   onto the wall. Outline touching a neighbour stays: Settle trades voxels
   only with background.
5. **Result**, under the settings, gives the share of outline facing
   background: only that part could move.

Tip: Brightness differs inside and out, but no wall shows? Use **Active contour** (a sliding outline) with **Inside vs outside brightness**.

Related: [Channel settings](#channel-and-preparation) · [Nothing moved](#nothing-moved)
<!-- /quick -->

<!-- quick card | chain-several-steps -->
**Chain several steps**

> Some objects need two fixes, say a smooth then a hole fill. One Accept keeps them all.

1. Pick a **Method** and press **Preview**. It now reads
   **Preview again**.
2. Pick the next **Method** and press **Preview again**. It works on the
   new shape.
3. The status line counts the steps. **Accept** now reads **Accept (n)**,
   n steps.
4. To keep the chain as a recipe, a saved chain of steps: open **Recipes**,
   beside **Preview**. Pick its Save item and type a name.
5. Press **Accept (n)** to keep every step, or **Discard** to undo them all.

Tip: Save before Accept; afterwards the steps cannot be saved. A recipe reads the tab's **Channel** when it runs.

![Chain three steps, save a recipe: Accept (3) keeps all.](media/annotator-refine-chain.gif 'rec:41718cf3')

Related: [Run a recipe on many objects](#run-a-recipe-on-many-objects) · [Smooth a staircase](#smooth-a-staircase)
<!-- /quick -->

<!-- quick card | run-a-recipe-on-many-objects -->
**Run a recipe on many objects**

> Run one saved recipe on many objects at once.

1. In the QC plot, draw a lasso around the objects' dots. Press
   **⚙ Batch Refine…** in the Label Navigator.
2. In its window, pick your recipe under **Refine-tab recipe**. If a step
   reads a stain, pick its **Channel**.
3. After a lasso the window starts on **Plot selection (N)**, else on
   **All active (N)**. For a QC tier pick **By tier**.
4. Press **Preview on object 149** (the navigator's selected object), look,
   then press **Reject**.
5. Press **Run on N objects**. Check a few in the views, then press **Accept**,
   or **Reject** to restore them all.

Tip: **Reject** here is the tab's **Discard**. **Undo** takes the whole batch back.

![Lasso, Batch Refine…, a recipe, Run, Accept.](media/annotator-refine-batch.gif 'rec:5923529f')

Related: [Chain several steps](#chain-several-steps) · [Tiers](annotator_3d_navigator.md#marks-and-deletes) · [Problems](#problems)
<!-- /quick -->

<!-- quick card | nothing-moved -->
**Fix a preview that moves nothing**

> When a Preview changes nothing, the status line near the top of the tab says why.

1. Read the reason the status line gives after Nothing moved.
2. Settle: check in the side views that some outline faces background, the
   only part it moves.
3. **Active contour**: amber No effect line under **Push outward**? Raise the
   push, or lower **Edge gate**, the level it must beat.
4. The reason says every move went past **Edge may move**? Raise it, then
   press **Preview** again.
5. **Flood Fill**: scroll the side views until the crosshair sits in a closed
   gap touching the object.

Tip: Cannot press **Preview**? The status line names what is missing: an object, or a **Channel**. **Edge gate** is in **Advanced**, at the tab's bottom.

Related: [Problems](#problems) · [Settings](#settings)
<!-- /quick -->

<!-- clip for the how-to Run a recipe on many objects (optional): annotator-refine-batch.gif | Lasso in the plot, Batch Refine, Plot selection, pick the recipe, Run. -->

## How Refine works

Refine fixes the shape of one of your objects (cells, nuclei, whatever
you segmented) that is already in the patch. No other object ever loses a
voxel: every method writes only into empty voxels and the object's own.

The tab is split into subsections, top to bottom:

- The status line, at the top under the one-line description, beside a
  coloured dot. It always says what happened last, or what is missing.
- **Object.** Its **Selected** row shows the object's number and size.
  Select the object first: click its row in the Label Navigator, the
  floating table of objects. Or right-click it in a side view.
- **Method.** Pick from the **Method** list; the grey line under it says
  what the method does. The method's settings follow. **Active contour**
  and **Settle onto the wall signal** also show **Channel**: the stain they
  read.
- **Result.** It opens under the method's settings after a Preview, and
  says what changed. A red line in it is a warning.
- **Advanced**, the last row of the tab's scrolling part: settings you
  rarely need. Click it to open it.

Below the scrolling part, **Preview** stays in place, with **Stop** and
**Recipes** beside it. Under them are **Accept** and **Discard**.

The side views are the three slice views of the annotator: XY, and XZ and
YZ, which cut through depth.

**Preview** changes the object in the patch at once. The new shape shows
in the 3D view and the side views. **Accept** keeps it and gives the
object the QC tier *curated*. A QC tier is the triage mark set in the
Label Navigator: curated, good, review, bad or garbage. See
[Marks and deletes](annotator_3d_navigator.md#marks-and-deletes).
**Discard** puts the object back as it was before the first Preview.
Before any Preview that button reads **Cancel**, and is grey.

**Active contour** and Settle take a few seconds. While they work, **Stop**
shows beside **Preview**: it puts the object back as it was before the
first step.

Nothing is saved to file until **Save Curation**, under **Curate** in the
Step 3 panel. **Undo**, beside it, takes an Accept back. It works until you
open another patch or run, or leave Step 3: Step 3 empties it then.

**Units.** A setting shown in µm is converted axis by axis with the
patch's [voxel size](step3_terms.md#voxel-size). So it spans the same
distance in depth as across. On a stack of 2 µm slices with 0.5 µm pixels,
2 µm is one slice deep and four pixels wide. A setting counted in voxels is
not converted, so on that stack it reaches four times further in depth than
across. Without a voxel size, the µm settings count voxels too, and
**Result** says so.

### Which method for which problem

| What is wrong with the object | Try |
|---|---|
| A staircase from slice-by-slice drawing | **Smooth** |
| The outline sits off a wall you can see | **Settle** (fast), or **Active contour → Snap to edges** |
| A dim inside with a bright shell | **Active contour → Inside vs outside brightness** |
| A little too big or too small all over | **Dilate/Erode** |
| An open top or bottom | **Guided Grow** (needs the probability map) |
| A hollow core, or holes | **Fill Holes** |
| One pocket of empty space against it | **Flood Fill** |
| Two objects glued together | The **Reshape** tab |

## Fix one object's shape

Select the object, pick a method, preview, then keep or drop the result.

1. Click the object's row in the Label Navigator, or right-click it in a
   side view. The **Selected** row shows its number.
2. Pick a **Method** from the table above.
3. A **Channel** row appears? Pick the stain the method should read.
4. Press **Preview**. The object takes its new shape in every view, and the
   button now reads **Preview again**.
5. Press **Accept** to keep the new shape, or **Discard** to restore the old
   one.

**Check the result.** **Result** names the method and counts the
voxels that changed. Read any red line there before **Accept**.

**If it goes wrong:** [Nothing moved](#nothing-moved) ·
[Object gone](#a-step-removed-the-whole-object)

## Smooth a staircase

An object drawn or filled in slice by slice has a staircase down its
sides. Smooth rounds it off.

Smooth works on the object's
[signed-distance map](step3_terms.md#signed-distance-map): for every
voxel, its distance to the outline, one sign inside, the other outside. It
blurs that map with a Gaussian. The new outline is where the blurred map
crosses zero, so a step one slice high is evened out over several slices.
**Blur through depth** sets the blur across slices, **Blur within a slice**
along Y and X. Both count voxels, and the voxel size is never read. With
slices far apart, a small blur through depth reaches far. On 2 µm slices
with 0.5 µm pixels, the defaults blur 6 µm through depth and 0.75 µm
within a slice.

1. Select the object in the Label Navigator. Set **Method** to
   **Smooth (signed distance)**.
2. Raise **Blur through depth** to take out the steps. It starts at 3.0,
   twice the blur within a slice, because the staircase runs through
   depth.
3. Raise **Blur within a slice** to round off jagged corners. It starts at
   1.5.
4. Press **Preview**, then **Accept**.

**Keep the object in one piece**, on by default, guards a thin waist. If
the blur would cut the object into more pieces than it had, its 3D
skeleton is added back to join the halves. The skeleton is the
one-voxel-thin line along the object's middle, widened here by one voxel.
It can also bring back thin spurs where the skeleton branches. Whatever the
tick, loose specks left after the blur are dropped, and only the biggest
connected piece stays. So an object that was already in two pieces keeps
only the larger one.

**Check the result.** In the XZ and YZ views, the sides run smooth through
depth.

**If it goes wrong:** [Object gone](#a-step-removed-the-whole-object)

## Settle onto the wall

Settle moves the outline onto the nearest wall, no further than you allow.
A wall is the membrane line the tool finds in your membrane stain.

1. Select the object in the Label Navigator. Set **Method** to **Settle onto
   the wall signal**.
2. Pick your membrane stain in **Channel**. Leave **Wall type** on
   **Membrane sheets**: its picture peaks on the membrane itself. Intensity
   edges peaks on the membrane's two flanks, so the outline would stop
   beside it.
3. Set **Edge may move**: how far, in microns, the outline may go, in or
   out. It starts at 2.0, a working default.
4. Press **Preview**, then **Accept**.
5. Brightness differs inside and out, but no wall shows? Use **Active
   contour** with **Inside vs outside brightness**.

**How it decides.** Settle re-decides a band around the outline. The band
reaches **Edge may move** on each side of the outline. Outside the band,
three kinds of [marker](step3_terms.md#marker) stay fixed: the object's
core, each neighbour's core and the background. Inside it, the solver
picked in **Solve with** shares the band out between those markers, on the
[wall picture](step3_terms.md#wall-picture). **Sharp edge (default)** is a
[watershed](step3_terms.md#watershed). **Soft edge** is a
[random walker](step3_terms.md#random-walker), which eases onto a faint
wall. **Diffused edge (needs u-Segment3D)** is u-Segment3D's label
diffusion, started from the watershed. With the watershed, a flood rises
from every marker at once. Two floods meet on the highest wall between
them, and that is where the new outline sits.

Only outline that faces background moves: background is where no object
is. The object takes band voxels that were background, and gives up only
those the background won. Settle trades voxels with background only, never
with another object. So where two objects touch, their shared outline
stays where it is. That keeps the tab's rule that no other object loses a
voxel. Then only the piece or pieces still touching the starting object
stay.

Where background lies between this object and a neighbour, the tool grows
the neighbour too, in its working copy. The two meet on the wall in that
gap, and this object takes only its side. Only this object is changed.

**Check the result.** **Result** gives the share of the outline
facing background: only that part could move. A red line there
says when the outline reached the **Edge may move** limit.

**If it goes wrong:** [Grew too big](#settle-made-the-object-much-bigger) ·
[Nothing moved](#nothing-moved)

## Slide the outline onto an edge

The outline slides, a voxel per step, onto an edge in the image. This is
**Active contour**, an [active contour](step3_terms.md#active-contour) with
two modes.

1. Select the object in the Label Navigator. Set **Method** to **Active
   contour**, and pick the stain in **Channel**.
2. Pick **Mode**: **Snap to edges** for a wall you can see, **Inside vs
   outside brightness** for a dim inside with a bright shell.
3. Set **Edge may move**, in microns. It starts at 3.0, a working default.
4. Leave **Orientation** on **3D**, or pick a plane for a quicker run.
5. Press **Preview**, then **Accept**.

**Snap to edges** slides the outline until it rests on the strongest wall
nearby. It is a morphological geodesic active contour on the wall picture.
Each step also smooths the outline twice, so it stays round rather than
following noise. **Push outward** adds a balloon force, a steady push that
inflates (+) or deflates (−) the outline. The push acts only away from
walls, where the wall picture is fainter than **Edge gate** allows for that
push. So it stops at any wall strong enough to cross that level. A push no
bigger than the gate acts nowhere. The formulas are in
[Advanced](#advanced).

**Inside vs outside brightness** is morphological Chan-Vese, and needs no
wall. In a band **Edge may move** wide on each side of the outline, it
takes the mean brightness inside the object and outside it. A voxel at the
outline joins whichever side its brightness is closer to; the two Weights
tip the balance. See [Active contour](step3_terms.md#active-contour). The
band matters: on a membrane stain the whole inside is as dark as the
background. Without the band, the bright rim would count as the object.

Both modes then apply two rules. The outline never takes a neighbour's
voxel. And no voxel may end up further than **Edge may move** from the
starting outline, in or out: one that does is put back. The limit is in
microns, but each step moves the outline about one voxel. So on deep slices
the outline reaches the **Edge may move** limit in fewer steps through
depth than across. **Steps** caps the number of steps; the limit then
trims the result.

In a plane (**XY**, **XZ** or **YZ**), the contour runs in 2D on a sample
of slices, picked in **Slices**. The object between them is rebuilt as
[Fill between slices](annotator_3d_refinement.md#how-the-fill-works)
rebuilds it, by blending the signed-distance maps of each traced pair. The
rebuilt shape is then smoothed through the traced slices by **Smooth the
join**, and both rules are applied again. A traced slice that comes out
empty keeps the object's own outline there. **Stop** acts between two
slices; a 3D run stops only when it ends.

**Check the result.** **Result** counts the voxels that moved out and in,
and gives the average and the largest move in microns.

**If it goes wrong:** [Nothing moved](#nothing-moved)

## Chain several steps

Any method can follow any other on the same object. One **Accept** keeps
every step.

1. Pick a **Method** and press **Preview**.
2. Pick the next **Method**, adjust its settings, and press **Preview
   again**. It works on the shape the last step left.
3. Repeat as needed. The status line counts the steps, and **Accept** reads
   **Accept (3)** for three.
4. To reuse the chain, save it as a recipe before you accept. Open
   **Recipes**, choose **Save the 3 staged steps as…** and type a name.
5. Press **Accept (3)** to keep every step, or **Discard** to undo them
   all.

A recipe is a saved chain of steps: the methods and their settings. It
keeps no channel: when it runs, it reads the **Channel** set on the tab.
**Flood Fill** cannot go in a recipe: it works from the crosshair, which
moves.

A recipe also records whether the patch had a voxel size. With one, its
micron settings, such as **Edge may move**, are real microns. Without one,
the same numbers count voxels. So a recipe runs only on patches like the
one it was saved on, with or without a voxel size.

A step that changes nothing is not added; the steps before it stay. Select
another object and press **Preview**, and the status line asks you to
**Accept** or **Discard** first.

To run a recipe, select an object, open **Recipes** and click the recipe's
name. Each step runs as a Preview would. The line under **Preview** shows
how far it has got. Then press **Accept (3)** or **Discard**. If you have
already previewed steps on this object, the recipe's steps go after them,
once you confirm. **Load into the panel** puts a recipe's first step on
the tab without running it.

**Check the result.** **Result** lists the steps in order, joined
by arrows.

**If it goes wrong:** [Recipe stopped](#a-recipe-stopped-early)

## Run a recipe on many objects

**Batch Refine** runs one recipe, saved on this tab, on many objects at
once.

1. In the QC plot, draw a lasso around the objects' dots. Then press
   **⚙ Batch Refine…** in the Label Navigator: the Batch Refine window
   opens.
2. Pick the recipe under **Refine-tab recipe**. If a step reads a stain,
   pick it under **Channel**.
3. The window starts on **All active (N)**: every object now in the patch.
   For your lasso, pick **Plot selection (N)**. **Selected (N)** takes the
   navigator's selection, **By tier** one or more QC tiers.
4. Press **Preview on object 149** to try the recipe on the object selected
   in the navigator, 149 here. Look at it, then press **Reject**.
5. Press **Run on N objects**. Check a few in the views, then press
   **Accept**, or **Reject** to put every one back.

This window says **Reject** where the Refine tab says **Discard**: same
act, two windows. Refined objects get the QC tier *curated*, unless **Keep
original QC tier (don't mark curated)** is ticked. The whole batch is one
change: **Undo**, beside **Save Curation**, takes it all back.

**Check the result.** The window's summary counts the objects and voxels
changed. It names any object that stopped part-way.

**If it goes wrong:** [Messages](#messages)

## Accept, and undoing it

Accept keeps the previewed shape; **Undo** beside **Save Curation** reverses it.

- While a step runs, or waits for **Accept** or **Discard**, saving,
  switching run or patch and painting are locked; Preview refuses another
  object.
- **Stop** puts the object back as it was before the first step.
- A *3D* Active contour and Settle stop only when they finish.

## Settings

Each setting, its unit, its method, its default.

µm settings follow the voxel size and voxel settings do not: see Units in
[How Refine works](#how-refine-works).

### Smooth (signed distance)

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Blur through depth** | The Gaussian's σ across slices, on the signed-distance map, in voxels. For the same blur in µm on every axis: **Blur within a slice** × the pixel size ÷ the slice step. | 3.0 | Staircase left: raise. |
| **Blur within a slice** | The Gaussian's σ along Y and X, in voxels. | 1.5 | Jagged corners: raise. Fine detail lost: lower. |
| **Keep the object in one piece** | If the blur splits the object, its skeleton, widened by one voxel, joins the pieces. Only the biggest piece is kept either way. | on | Off lets the blur cut a thin bridge; the smaller side goes. |

### Active contour

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Mode** | **Snap to edges**: geodesic active contour on the wall picture. **Inside vs outside brightness**: Chan-Vese on the prepared channel. | Snap to edges | Dim inside, no clean wall. |
| **Orientation** | *3D* runs once on the whole region. A plane traces a sample of slices in 2D and rebuilds the rest. | 3D | Quicker, or Stop between slices: a plane. |
| **Slices**, **Share**, **Slices traced** | Which slices a plane traces, evenly spread, first and last always in: a share (never fewer than 5), a fixed number, or every slice. At most 60. | 25 % | Rough rebuild between slices: raise. |
| **Edge may move** | A limit on both sides, in µm: no voxel ends up further than this from the starting outline, out or in. Also the width of the Chan-Vese band. | 3.0 µm | Wall further out: raise. |
| **Steps** | The number of contour steps, each about one voxel. | 100 | Stops short: raise. |
| **Push outward** | The balloon force: + inflates, − deflates, 0 follows the edges only. Acts only where g is above **Edge gate** ÷ the size of the push. | 0 | Stuck inside: raise. |
| **Weight inside**, **Weight outside** | Chan-Vese's λ₁ and λ₂. A voxel at the outline joins the inside when λ₁ × (its brightness − the inside mean)² is less than λ₂ × (its brightness − the outside mean)². Raise **Weight inside** to shrink the object, **Weight outside** to grow it. | 1.0 | Wrong size. |

### Dilate/Erode, Guided Grow, Fill Holes, Flood Fill

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Radius** | Dilate/Erode: steps of one voxel to the 6 face neighbours (3D) or the 4 in the plane, + to grow, − to shrink. In voxels. Growth fills only empty voxels. | 2 | As needed. |
| **Orientation** | *3D*, or one plane, each slice changed on its own. | 3D | Fill Holes: a plane also fills a hole open above or below. |
| **Max radius** | Guided Grow: the most one-voxel growth steps, in voxels. At most 15, the margin of the region read. | 5 | Gap still open: raise. |
| **Confidence needed** | Guided Grow: the probability map, rescaled from 0 to 1 over the region around the object; a voxel must reach this to be taken. | 0.50 | Too little grows: lower. |
| **Max size** | Flood Fill: a safety limit on the gap, in voxels. The gap must also touch the object and stay inside the region read. | 50,000 | Refused as too big: raise. |

### Settle onto the wall signal

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Wall type** | Which wall picture the band is split on (see below). The probability map needs no channel. | Membrane sheets | No membrane stain: Probability map. |
| **Solve with** | How the band is shared out between the markers: see How it decides in [Settle onto the wall](#settle-onto-the-wall). | Sharp edge | Faint wall: Soft edge. |
| **Edge may move** | The band's half-width, in µm on each side of the outline. | 2.0 µm | Wall further out: raise. |
| **Steps** | Diffused edge: the number of label-diffusion rounds. | 10 | Rarely. |

### The wall picture

Active contour's Snap mode and Settle read a wall picture: a map from 0
to 1, bright where a wall is. **Wall type** picks how it is made.

- **Membrane sheets**: [CLAHE](step3_terms.md#clahe) slice by slice, a
  Gaussian blur, then the Sato [ridge filter](step3_terms.md#ridge-filters),
  averaged half and half with the blurred channel. Bright on the membrane
  itself.
- **Membrane sheets plus shape**: 0.6 × Membrane sheets + 0.4 × Pinch
  points, so the object's shape backs up a faint wall.
- **Intensity edges**: CLAHE, then the gradient magnitude, which is bright
  where brightness changes fastest: on both flanks of a thin membrane.
- **Raw brightness**: the channel after CLAHE, with no filter.
- **Vessel ridges**: CLAHE, then the Frangi filter, for rounded,
  tube-like walls.
- **Thin-faint ridges**: CLAHE, then the Meijering filter, for weak thin
  walls.
- **Probability map (from the reconstruction)**: one minus the
  reconstruction's probability, rescaled: bright where it was least sure.
- **Pinch points (shape)** and **Between the spines**: the object's own
  shape, through its [distance transform](step3_terms.md#euclidean-distance-transform)
  or its distance from its skeleton. They read no channel, and give Settle
  nothing to stop on.

The blur is **Blur** in **Advanced** for Active contour, and one pixel's
width for Settle. The ridge filters look at scales of 1 to 9 voxels (Sato,
1 and 2), not microns. So on deep slices the filter looks four times
further in depth than across, on 2 µm slices with 0.5 µm pixels.

### Channel and preparation

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Channel** | The image read. Remembered by name. | blank | Always, when shown. |
| **Prepare the channel first** | Always in this order: **Even out depth** scales each slice so its mean matches the brightest slice. **Remove haze** subtracts a smooth background, slice by slice (a white top-hat with a disk of radius 15 pixels, like ImageJ's rolling ball). **Lift dim signal** takes a square root (gamma 0.5). **Despeckle** is a median filter, 2 voxels wide. **Local contrast** is CLAHE slice by slice, for the brightness mode only: a wall picture runs its own. | none | Deep slices dim. |

### Advanced

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Hold the outline** | Diffused edge: u-Segment3D's clamp, how much of each voxel's starting label is put back at every diffusion round. 1 holds it exactly; 0 lets it dissolve. | 0.50 | Dissolves: raise. |
| **Balance** | Sharp and Diffused edge: the watershed's compactness, which pulls toward a rounder shape over following the wall. Soft edge ignores it. | 0 | Spikes: raise. |
| **Edge gate** | Snap: the push acts only where g, the edge-stopping value, is above the gate ÷ the size of the push. g is near 0.01 on a strong wall and near 1 on background. | 0.30 | No push: lower. |
| **Blur** | Snap with Membrane sheets (plus shape) or Intensity edges: the Gaussian's σ on the channel before the walls are measured, in µm. | 2.0 µm | Noisy walls: raise. |
| **Edge sharpness** | Snap: the wall picture E, from 0 to 1, becomes the edge-stopping value g = 1 / (1 + k·E²), with k this setting. The outline settles where g is lowest. Higher stops it harder at a faint wall. At 100, background stays near 1 and a strong wall drops near 0.01, so any **Edge gate** between 0 and 1 tells them apart. | 100 | Slides past: raise. |
| **Smooth the join** | A plane: the Gaussian's σ, in µm along the axis the slices are stacked on, on the rebuilt object's distance map. | 1.5 µm | Ridges: raise. |
| **Show the probability map** | Shows the map around the object, in every view. | off | Rarely. |
| **Show what the tool sees** | In **Result**: adds the wall picture the last step read, as a layer. | off | To see why. |

## Messages

The lines the tab shows, what each one means and what to do. Numbers vary; the words do not.

| When you see it | What it means | What to do |
|---|---|---|
| "Select an object first." (Preview) | No object is selected. | — |
| "Pick a channel first." (Preview) | The method reads a stain, and no **Channel** is picked. | — |
| "Still working - wait, or press Stop." (Preview) | A step is still running. | Wait. |
| "Chaining needs the same object. Accept or Discard first." (Preview) | The previewed steps belong to another object. | — |
| "Stopped. The object is unchanged." (Stop) | Stop ended the step; nothing changed. | — |
| "Voxel size unknown - these numbers are in voxels, not microns." (Result) | The patch has no voxel size. | Set it in Step 3. |
| "38 % of this object's border faces background; the rest touches neighbours and was left alone." (Settle) | Only that share of the outline could move. | — |
| "Shape-based walls are for splitting. For Settle, pick a channel wall type or the probability map, or with the default solver the outline will grow to the limit." (Wall type) | A shape wall type gives Settle nothing to stop on. | — |
| "Local contrast is not used when the tool is looking for walls." (Prepare) | That preparation is skipped for walls: the wall picture runs its own. | — |
| "Guided Grow (needs a probability map)" (Method list) | The patch has no probability map. | — |
| "Nothing moved. The empty space at the crosshair does not touch this object." (Flood Fill) | The empty space at the crosshair is not next to the object. | Move the crosshair. |
| "Nothing moved. The crosshair is outside the region around this object. Put the crosshair on or next to this object." (Flood Fill) | The crosshair is too far from the object. | — |
| "Nothing moved. The empty space at the crosshair runs out past the region around this object, so it is open background, not a gap in it." (Flood Fill) | The space at the crosshair is open background. | — |
| "Nothing moved: the blur was too small to change this object's shape at all." (Smooth) | The blur is too small to change the shape. | — |
| "Nothing moved: the outline is already where the image puts it." (Contour) | The outline already fits the image. | — |
| "Nothing moved: this object is boxed in by its neighbours on every side." (Dilate/Erode) | Neighbours touch the object on every side. | — |
| "Nothing moved: no neighbouring voxel is above the probability threshold. Lower it, or raise 'Max radius'." (Guided Grow) | No voxel next to the object passes the threshold. | — |
| "Nothing moved: this object has no enclosed cavity." (Fill Holes) | The object has no hole. | — |
| "Nothing moved: there is no empty space connected to the crosshair, or it is bigger than 'Max size'." (Flood Fill) | No closed gap sits at the crosshair. | — |
| "Nothing moved: this object's outline already touches its neighbours everywhere, and Settle only moves edges that face background." (Settle) | No part of the outline faces background. | — |
| "Nothing moved: the wall signal already runs along this object's outline." (Settle) | The outline already sits on the wall. | — |
| "Nothing moved. 'Push outward' is 0.2 and the Edge gate is 0.30 — below ±0.30 the push does nothing anywhere. Lower Edge gate under Advanced, or push harder." (Contour) | The push is below **Edge gate**. | — |
| "Nothing moved: every move the outline tried went further than 3.0 um, so all were undone. Raise 'Edge may move'." (Contour) | Every move went past **Edge may move**. | — |
| "Nothing moved: every move the outline tried was into a neighbouring object, and no other object ever loses a voxel." (Contour) | Every move ran into a neighbour. | — |
| "Object 149 - nothing is left of it" (Status line) | The step would empty the object. | — |
| "This removes the whole object. Nothing would be left of object 149. The object is 3 slices thick. Accept only if that is what you want - otherwise lower 'Blur through depth', or press Discard." then "Object 149 is held until you Accept or Discard, so it has not left the list yet." (Result) | **Accept** would delete the object. | — |
| "This method does not use a wall picture." (Wall picture) | The method reads no wall. | — |
| "The last step does not use a wall picture, so there is nothing to show." (Wall picture) | The last step read no wall. | — |
| "Replace the saved recipe 'tidy' (Smooth -> Settle) with these 3 steps?" (Recipes) | A recipe of that name exists. | — |
| "Add 'tidy' (3 steps) after the 2 steps already staged on object 149? Discard would then undo all 5." (Recipes) | Steps are already previewed on the object. | — |
| "Stopped at 2/3 · Fill Holes — 'tidy'" (Recipes) | The recipe stopped at that step; the steps before it stay, waiting for Accept or Discard. | Accept or Discard. |
| "The recipes file could not be read." (Recipes) | The saved recipes file is damaged. | Move the file aside. |
| "→ Lasso or click points in the QC plot first" (Batch) | Nothing is selected on the plot. | — |
| "→ No QC plot for this patch yet — extract QC features first." (Batch) | The patch has no QC plot yet. | — |
| "→ The QC plot shows another patch — open this patch's plot first." (Batch) | The plot belongs to another patch. | — |
| "Select one object in the viewer or the navigator to preview on." (Batch) | No object is picked for the preview. | — |
| "Review the result, then Accept or Reject." (Batch) | The batch ran and waits for you. | — |
| "Step 2 (Settle) uses Diffused edge, which needs too much memory to run on many objects at once. Save a copy of the recipe with Sharp edge or Soft edge on the Refine tab." (Batch) | That step needs too much memory for a batch. | — |
| "Step 1 (Active contour) works in 3D, about 15–25 s per object — at most 20 objects in one batch. Pick fewer, or save the recipe with Orientation XY." (Batch) | A 3D contour batch takes at most 20 objects. | — |
| "The probability map does not match this patch's size (it may be from before a downsample), so steps that read it cannot run here." (Batch) | The map was made at another size. | — |
| "The channel does not match this patch's size, so steps that read it cannot run here. Pick another channel." (Batch) | The channel has another size than the patch. | — |
| "Cancelling… a Settle step cannot stop halfway; the objects already started finish and are thrown away." (Batch) | Settle steps already started finish first. | Wait. |
| "Batch Refine is already open — Accept, Reject or Cancel it there first." (Batch) | Another batch is open. | — |
| "The last batch is still stopping — try again in a moment." (Batch) | The last batch is still stopping. | Wait. |
| "Step 3 is busy with another job — try again when it finishes." (Batch) | Another Step 3 job is running. | Wait. |
| "Accept or Discard the change on screen first." (Batch) | A change on the tab waits for you. | — |

## Problems

What to do when the tab's own line is not enough.

### Nothing moved

A Preview that changes nothing leaves the object as it was. The status line
says why, in a sentence that starts Nothing moved.

- **Settle onto the wall signal** moves only outline that faces background.
  An object touched by neighbours all round has nothing to move.
- **Active contour**: is the line under **Push outward** amber, starting No
  effect? Then the push does not beat **Edge gate**. Raise **Push outward**,
  or lower **Edge gate** in **Advanced**.
- **Edge gate** is the level the push must beat before it acts at all. A
  push no bigger than the gate acts nowhere. The formula is under
  [Advanced](#advanced).
- Every move went past **Edge may move**, so all were undone. Raise it.
- **Flood Fill** fills the empty space at the crosshair. Scroll the side
  views until the crosshair sits in that space. It must touch the object
  and be closed in on every side.
- In a chain, only that step is dropped. The steps before it stay.

The table above lists every reason.

### A step removed the whole object

A step can leave nothing of the object, most often a big blur on a thin
one. As a rule of thumb, keep **Blur through depth** under about half the
object's depth in slices. The object is not deleted yet: **Accept** reads
**Delete object N**, N being its number. A red line in **Result**
says so. To keep the object, press **Discard**, then lower the blur or the
radius. Settle never empties an object: it changes nothing instead.

### Preview cannot be pressed

**Preview** stays grey until it can run, and the status line says what is
missing. With no object selected, it reads "Select an object first." When
the method reads a stain and no **Channel** is picked, it reads "Pick a
channel first." While a step or a recipe runs, **Preview** waits: press
**Stop** to end it. Hovering over a grey button shows nothing, so read the
status line.

### Settle made the object much bigger

**Wall type** is a shape type. Its picture is bright everywhere outside
the object, so the watershed finds no wall in the band and the outline
runs to **Edge may move**. Pick a channel type or the probability map.

### A recipe stopped early

The line under **Preview** says where. The steps before it stay, waiting
for **Accept** or **Discard**.

## Related

The other tools that change an object, and the window that runs a recipe on many.

- [Reshaping an object](annotator_3d_reshape.md): cut one object into several.
- [Fill between slices](annotator_3d_refinement.md): draw a few slices and fill the ones between.
- [Adding many objects](annotator_3d_add.md): fill empty space with new objects.
- [Label Navigator](annotator_3d_navigator.md): pick the object, and open **⚙ Batch Refine…**.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
