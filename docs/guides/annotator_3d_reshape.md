# Reshaping an object — the Reshape tab

<!-- quick card | split-a-merged-object -->
**Split a merged object**

> Cut one object that is really two cells or more: one marker in each cell.

1. Click the object's row in the Label Navigator, then press **Start**. It
   shows alone.
2. In a 2D side view, drag to paint a small blob inside the first cell:
   that blob is its marker.
3. Press **Add marker**, then paint a blob inside the next cell.
4. Press **Preview**: one piece per marker, each in its own colour.
5. Press **Accept** to make the pieces new objects. Then press **Save
   Curation**, under Curate in the Step 3 panel.

Tip: **Discard** puts the object back whole. To untick pieces before Accept, set **Walls from** to anything but **Pinch points (shape)**.

![Paint two markers, Preview: two pieces appear.](media/annotator-reshape-split.gif 'rec:e205398a')

Related: [Change the markers](#change-the-markers) · [Refine](annotator_3d_refine.md) · [Curate](step3_curation_curate.md) · [Annotator controls](annotator_3d_main.md#select-an-object-by-right-click)
<!-- /quick -->

<!-- quick card | change-the-markers -->
**Change the markers**

> A cut you do not like is not final. Change the markers, then preview again.

1. Press **Edit markers**: the pieces leave the object and your markers
   come back on it.
2. To paint more of one marker, click its row in the marker list, under
   **Add marker**, then paint.
3. Or press **Add marker** and paint a new one.
4. Or untick a marker's row: its blob leaves the views, and the row stays,
   unticked.
5. Press **Preview** to cut again with the new markers.

Tip: **Add marker** and an untick take the pieces off too, as does any change under **Walls** or **How to cut**.

![Press Edit markers and add one in the missed object: Preview cuts again.](media/annotator-reshape-loop.gif 'rec:e205398a')

Related: [Split a merged object](#split-a-merged-object) · [The marker list](#one-list-whichever-way-they-came)
<!-- /quick -->

<!-- quick card | find-markers-in-a-channel -->
**Find markers in a channel**

> Let the tool place one marker on each nucleus, from a nuclear stain.

1. Click the object's row in the Label Navigator and press **Start**. Click
   the ▸ Sources line below **Start**, then **Markers**.
2. Set **Markers from** to **Find them in an image channel**, and
   **Channel** to your nuclear stain.
3. Leave **Find by** on **Nucleus peaks**. Press **Find markers**: a
   coloured marker lands on each nucleus found.
4. Each marker gets a row in the marker list, under **Add marker**. Untick
   a marker that is not on a nucleus.
5. Press **Preview**: one piece per ticked marker. **Accept (n)** makes the
   n ticked pieces new objects.

Tip: Two markers in one nucleus? Raise **Min marker gap (um)** in **Advanced**, the last row above **Preview**.

Related: [Where the markers come from](#where-the-markers-come-from) · [Settings](#settings)
<!-- /quick -->

<!-- quick card | cut-only-at-a-wall -->
**Cut only at a wall**

> Cut only where a membrane shows between the markers. No membrane, no cut: a dividing cell stays whole.

1. After **Start**, click the ▸ Sources line, then **Walls**. Set **Walls
   from** to **Membrane sheets**.
2. Pick your membrane stain in **channel**.
3. Click **How to cut** and tick **Only cut where I can see a wall**. That
   tick appears only for walls read from a stain.
4. Press **Preview**. Pieces with no membrane between them join back, and
   an amber line in **Result** says so.
5. Disagree? Press **Split anyway** in **Result**, then
   **Accept (n)**. They are recorded as cut by you.

Tip: **Wall required (percentile)** in **Advanced** sets how strong a membrane must be. Lower it if the cut skips visible membranes.

Related: [What the cut follows](#what-the-cut-follows) · [Seeing what the tool sees](#seeing-what-the-tool-sees)
<!-- /quick -->

<!-- quick card | preview-came-back-empty -->
**Fix an empty preview**

> When Preview makes no pieces, most often no marker sits inside the object.

1. Read the status line at the top of the tab. The red line at the bottom
   of **Result** says the same.
2. No markers found? Hand-painted: paint one inside the object. Found by
   the tool: press **Find markers**.
3. A marker outside the object is ignored. Paint it inside.
4. Markers from another run or a mask file that only touch the
   object are left out. Press **Find markers**, then tick the ones you want.
5. Kept whole instead? That is a result: no membrane was found. Press
   **Split anyway**, or untick **Only cut where I can see a wall**.

Tip: Until **Accept**, **Discard** puts the object back whole.

Related: [Problems](#problems) · [Split a merged object](#split-a-merged-object)
<!-- /quick -->


## How Reshape works

Reshape cuts one merged object into the cells it holds. It works on one of
your objects (cells, nuclei, whatever you segmented).

Click the object's row in the Label Navigator and press **Start**. The
object is lifted out of the patch and shown alone. It sits on a temporary
layer named *Refine*, not to be confused with the Refine tab. The other
objects hide until you press **Accept** or **Discard**.

The cut needs two inputs. [Markers](step3_terms.md#marker) say where the new
objects are, one marker in each. Walls say where their edges go. The tool
turns the walls into a [wall picture](step3_terms.md#wall-picture): a volume
scaled 0 to 1, bright where a boundary is. By default the walls are
**Pinch points (shape)**, the object's own narrowest neck.

The ▸ Sources line below **Start** says where both come from. It reads, for
example, *▸ Sources - markers: painted · walls: shape*. Click it to open its
**Markers**, **Walls** and **How to cut** subsections. Your markers are
listed in the marker list, under **Add marker**.

**Preview** grows one piece from each marker. Each piece spreads over the
wall picture, dark parts first. Where two pieces meet, on the brightest
ridge between them, is the cut. With the default **Sharp cut** this is a
[watershed](step3_terms.md#watershed). The pieces show in the 3D view and
the three side views, each in its own colour.

With hand-painted or **Shape thickness peaks** markers with **Pinch points
(shape)**, **Accept** makes every piece a new object. With any other
markers or walls, **Result**, under the marker list, lists the pieces.
Untick one there and it stays part of the original object. The button then
reads **Accept (n)**: n is how many pieces are ticked.

**Discard** puts the object back whole. Both buttons sit at the bottom of
the tab, with a line under them that says what each will do. **Advanced**
is the last row of the tab, just above **Preview**.

Nothing is on disk until **Save Curation**, under **Curate** in the Step 3
panel. **Undo**, beside it, takes an Accept back.

A run is one Step 3 segmentation of the patch: **New Run** in the Step 3
panel makes one. Reshape can take its markers from another run of the
same patch.

The status line at the top of the tab always says what to do next.

## Split a merged object

Paint one marker per cell, preview, then accept the pieces.

1. Select the merged object: click its row in the Label Navigator, or
   right-click it in a side view. Press **Start**.
2. Painting is on as soon as Start is pressed. In a 2D side view, drag to
   paint a small blob inside the first cell: that blob is its marker. The
   brush is one voxel wide.
3. Press **Add marker** and paint a blob inside the next cell. Each marker
   takes its own colour and gets a row in the marker list. The **Undo**
   beside **Add marker** removes the last marker.
4. Press **Preview** once there are two markers. The pieces replace the
   markers on the object, each in its own colour.
5. Press **Accept**: every piece becomes a new object, with a new number.
   The original object's number is retired. Then press **Save Curation**.

To keep only some of the pieces, set **Walls from** to anything but
**Pinch points (shape)** before **Preview**. **Result** then lists
the pieces, and an unticked one stays part of the original object, under
its old number.

**Check the result.** The status line counts the pieces and their voxels.

**If it goes wrong:** [Empty Preview](#preview-came-back-empty) ·
[Lost object](#the-object-is-gone)

## Change the markers

A cut is not final: change the markers, then preview again.

1. Press **Edit markers**. The pieces leave the object at once, and your
   markers are painted back on it.
2. To paint more of one marker, click its row in the marker list, then
   paint. **Edit markers** picks the last marker you painted.
3. Or press **Add marker** and paint a new one.
4. Or untick a marker's row: its blob leaves the views, and the row stays,
   unticked. Tick it again to put it back.
5. Press **Preview** again.

**Add marker**, an untick and a change under **Walls** or **How to cut**
take the pieces off the same way. Each time **Result** closes and
**Accept** turns grey until the next Preview.

**Check the result.** Before a Preview the object shows your markers.
After it, the object shows the pieces.

**If it goes wrong:** [Preview gone](#the-preview-vanished-when-a-marker-changed)

## Find markers in a channel

The tool reads a channel and marks each nucleus.

1. Select the object and press **Start**. Click the ▸ Sources line below
   **Start**, then **Markers**.
2. Set **Markers from** to **Find them in an image channel**.
3. Pick your nuclear stain in **Channel**. Leave **Find by** on **Nucleus
   peaks**.
4. Press **Find markers**. Untick any marker that is not on a nucleus.
5. Press **Preview**, then **Accept (n)**.

**Nucleus peaks** marks the brightest point of each nucleus after a light
blur. Every finder and its method is in the table under
[Where the markers come from](#where-the-markers-come-from).

Press **Find markers** and the tool looks now, without cutting. Each marker
it finds lands on the object in its own colour, with a row in the marker
list. The line beside the button counts them, for example "Found 9
markers".

Markers from another run or a mask file are also checked for
how much of them lies inside. Those that only touch it
start unticked, and the line says so, for example "2 markers kept, 3
touching ones left unticked".

**Preview** without a Find looks for the markers itself. From a run or a
mask it leaves the touching ones out. A grey line at the bottom of
**Result** says so: "2 touching markers left out - press Find markers
to see them and tick any you want."

When every marker only touches, nothing is cut. The red line there reads: "Every marker only touches
this object - press Find markers and tick the ones you want, or paint one."

Change any marker setting under ▸ **Markers** and the list empties.
Press **Find markers** again, or **Preview** to find them fresh.

**Check the result.** Each row shows the marker's colour, and its size in
voxels or where it sits.

**If it goes wrong:** [Two markers](#two-markers-in-one-object)

## Cut only at a wall

With the wall check on, the tool cuts only at a membrane.

1. Click the ▸ Sources line, then **Walls**. Set **Walls from** to a kind
   that reads a stain, such as **Membrane sheets**, and pick its
   **channel**.
2. Click **How to cut** and tick **Only cut where I can see a wall**.
3. Press **Preview**. Where no membrane runs between two markers, those
   pieces join back. With no membrane at all, the object stays whole.
4. You disagree? Press **Split anyway** in **Result**: the cut is
   made again without the check. Then press **Accept (n)**.

Six **Walls from** kinds read a stain. They are **Membrane sheets**,
**Membrane sheets plus shape**, **Intensity edges**, **Raw brightness**, **Vessel
ridges** and **Thin-faint ridges**. Only with these does the tick in
step 2 appear. The other three use the object's shape alone, and a cut
cannot be tested against the shape that made it.

The check runs after the cut, on each pair of touching pieces. It takes
the voxels within 1 µm of the cut, on both sides. It reads the median of
the wall picture there.

The cut stands when that median reaches a percentile of the wall picture
over the whole object. The percentile is **Wall required (percentile)**
under **Advanced**, 75 by default. At 75 the cut must be at least as bright
as three quarters of the object's voxels. The bar is relative, so a bright
object raises its own bar.

**Even out depth** on the wall channel scales every Z slice to the
brightest slice's mean. A membrane lying flat in one slice can be flattened
by it, so the tool warns when both are on.

Kept whole is an answer: two nuclei with no membrane between them may be
one dividing cell. An amber line in **Result** says so.

Accept records the answer on the object. A kept-whole object is marked
*dividing*. After **Split anyway**, each new object is marked
*split-override*: a cut you made, not one a membrane showed. A cut kept on a
faint wall, under the 90th percentile, is marked *low-evidence*.

The mark goes
in the *reshape_flag* column of the patch's QC features table, which
**Save Curation** writes to disk. No panel shows it yet.

**Check the result.** A kept-whole object says so in **Result**.

**If it goes wrong:** [Ignored edge](#the-cut-ignored-an-edge-you-can-see)

## Where the markers come from

**Markers from** says where the markers come from.

- **Hand-painted markers** — the default: one painted blob per new object.
  **Find from shape** can place them for you. It marks the local maxima of
  the object's [distance transform](step3_terms.md#euclidean-distance-transform):
  the thick parts, measured in voxels. Peaks closer than **Min dist**
  voxels count as one. A line on a small histogram of peak heights drops
  the low ones.
- **Shape thickness peaks** — thick parts of the object, in µm; a peak
  must rise **Prominence** above its surroundings.

  It sees only shape, so it can cut a tall object into stacked discs. It
  refuses above 32 markers, the sign of a hollow or very thin object.
  It needs a wall kind other than **Between the spines** or **No wall
  (midline only)**.
- **Markers from another run of this patch** — each object of another run
  inside the object becomes a marker.

  An object counts when it covers a tenth of the object, or lies mostly
  inside. Others start unticked, marked *touching*: "It touches the object
  by 240 voxels, 3.3 % of this object."

  Either half of that rule alone fails one way. A real nucleus can cover
  under 2 % of a large cell. A real cell rarely lies half inside a
  nucleus. The mostly-inside half skips objects under 20 voxels, so a speck
  cannot grow a whole piece.
- **Markers from a mask file** — the same, from a TIFF. Press **Browse...**,
  then **Load mask**.
- **Find them in an image channel** — the tool reads a channel, usually
  a nuclear stain. **Find by** picks the finder:

| **Find by** | How it finds a marker | When it suits |
|---|---|---|
| **Nucleus peaks** | Local maxima after a Gaussian blur, at least **Min marker gap (um)** apart, above half the Otsu level. No prominence test. | Round, evenly stained nuclei. The default. |
| **Prominent peaks** | h-maxima: only maxima that rise **Prominence** above their surroundings. | Textured nuclei that give two peaks each. |
| **Round-blob finder** | [Laplacian of Gaussian](step3_terms.md#laplacian-of-gaussian), five scales from σ 1 voxel to **Largest nucleus (um)**. | Touching nuclei of mixed brightness. |
| **Round-blob finder (fast)** | Difference of Gaussians, a quicker approximation of the same. | The same, on large objects. |
| **Bright-object centres** | Otsu threshold (or **Marker threshold**), then one marker at each bright piece's centroid. | Bright blobs well apart; touching ones merge. |
| **Membrane-enclosed interiors** | h-minima of a membrane channel: one marker per dim basin, the object's edge counted as wall. | A membrane stain only; thin or flat cells. |

### One list, whichever way they came

Every marker lands in one tickable list. Preview cuts with the ticked ones.

- Unticking lifts a marker off the object. Nothing is deleted.
- **All** and **None** tick and untick the lot.

## What the cut follows

**Walls from** sets the wall picture the cut follows.

Three shape kinds read no image. Six image kinds read the wall
channel: the better choice when a membrane parts two similar halves.

| **Walls from** | The wall picture | When it suits |
|---|---|---|
| **Pinch points (shape)** | The negative [distance transform](step3_terms.md#euclidean-distance-transform) of the object: bright where it is thin, so a neck is a ridge. The default. | Two cells joined at a neck; no stain needed. |
| **Membrane sheets** | CLAHE per slice (**Wall clip**), a Gaussian blur (**Wall blur**), then the Sato [ridge filter](step3_terms.md#ridge-filters). Blur and Sato are averaged 50/50. | A membrane stain with thin bright sheets. |
| **Membrane sheets plus shape** | `0.6 × Membrane sheets + 0.4 × Pinch points`: the shape backs a faint wall. | A membrane that fades in places. |
| **Intensity edges** | CLAHE, then the Gaussian gradient magnitude: bright where brightness changes fastest. | An edge between a bright and a dark region. |
| **Raw brightness** | CLAHE only: the stain itself is the wall. | A clean, bright wall stain. |
| **Vessel ridges** | CLAHE, then the Frangi vesselness filter. | Rounded, tube-like walls. |
| **Thin-faint ridges** | CLAHE, then the Meijering neuriteness filter. | Weak, thin walls. |
| **Between the spines** | Distance from the object's skeleton (its medial axis): bright far from every spine. | Two long objects side by side. |
| **No wall (midline only)** | Flat: each voxel joins the marker it reaches in fewest steps, a Voronoi split. | Markers alone decide; a halfway cut. |

The ridge filters' σ are in voxels: Sato 1 and 2, Frangi and Meijering 1
to 9. **Haze size** counts pixels of a slice; **Wall blur** is round in
µm. Pinch points and Between the spines measure µm on the full path; Pinch
points measures voxels on the quick path.

**Pinch points (shape)** needs no stain, and two merged cells often join at
a neck: a good first try. Two long objects side by side meet along a seam
with no neck; **Between the spines** is for that case. It does not help
objects stacked end to end, whose seam crosses the shared spine.

**Intensity edges** is bright on both flanks of a thin bright membrane, so
the cut can sit beside it.

Hand-painted or **Shape thickness peaks** markers with **Pinch points
(shape)** take a quick path. It is one watershed on the negative distance
map, in voxels, with no piece list.

**Accept** writes every piece, and **Smoothing** applies. Every other
pairing runs the full engine. It measures distances in µm from the
[voxel size](step3_terms.md#voxel-size) and lists the pieces. It also runs the
steps under **How to cut** and **Advanced**.

**Solve with**, under **How to cut**, picks how the cut is placed:

- **Sharp cut (watershed)** floods from the markers and cuts on the
  brightest ridge. Where the picture is flat it cuts near the midline.
- **Soft cut (random walker)** gives each voxel to the marker a
  [random walk](step3_terms.md#random-walker) from it most likely reaches
  first. Walls slow the walk, so the cut eases onto a faint or gapped wall.
- **Settle onto the wall signal (label diffusion)** starts from the sharp
  cut. It then diffuses the labels over the wall picture, with u-Segment3D.
  If a piece would vanish, the sharp cut is kept.

**Snap to the wall signal** runs a guided filter (u-Segment3D) on each
piece after the cut. The filter smooths the piece's mask, steered by the
prepared wall channel, so its edge slides onto the membrane. A voxel two
pieces both claim keeps its label from the cut. It needs an image wall kind.

**I expect exactly** only merges pieces; it never adds a cut. While there
are too many, the smallest piece joins the neighbour it touches most.
With too few, the tab says so and forces nothing.

## Seeing what the tool sees

Two ticks help you see the object and its walls.

**Show this object as an outline** draws the object as a thin edge in the
three side views. The 3D view is unchanged.

After a Preview, **Show what the tool sees** adds the picture the cut
followed, as a layer named *guide_walls*. It is not on the quick path. The line under
the tick says how to read it. For **Pinch points (shape)** bright is thin;
for **Between the spines** the spines are dark. For an image kind, bright is
an edge.

## The preview and the piece list

Preview shows the pieces, listed above the two buttons.

**Stop waiting** abandons a running Preview. An unticked piece stays with the
original object. **Refine Fragments...** writes the ticked pieces, then lets
you shape them one at a time.

The status line gives the share of the object assigned to a piece. Voxels
left over stay with the original object when you Accept.

Under the list, in grey, the tool reports what it saw. The line worth reading
is "Wall contrast 0.12-0.81.": the 5th to the 95th percentile of the wall
picture inside the object. It shows for image walls only. A narrow range
means the channel gave little to cut on.

### The amber block above the list

One amber line per problem; none stops Accept. See the
[messages](#messages).

Four checks write them:

- a marker that got no piece;
- under 98 % of the object assigned to a piece;
- a piece under a fifth of the median piece's size, unticked for you;
- fewer pieces than you expected.

## Accept, and undoing it

Accept writes the ticked pieces; **Undo** takes them back.

**Undo** sits beside **Save Curation**, under **Curate** in the Step 3 panel.

- A neighbour never loses a voxel: pieces are written only where the
  object was.
- While a split is open, Step 3 cannot save, switch patch or leave the step.

## Settings

Every control of the tab, with its method, unit and default.

A working default is a value with no stated reason behind it: a starting
point, not a rule.

### Markers

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Markers from** | Where markers come from. | Hand-painted markers | To have them found. |
| **Channel** | The channel the markers are found in. | blank | Always, with a finder. |
| **Find by** | The finder; see [Where the markers come from](#where-the-markers-come-from). | Nucleus peaks | Two markers per nucleus: Prominent peaks. |
| **Prepare the channel first** | Filters run before the search, always in this order: Even out depth, Remove haze, Lift dim signal, Despeckle, Local contrast. | Local contrast | Deep slices dim: Even out depth. |
| **Min dist** | **Find from shape**: least gap between two distance peaks, in voxels. | 5 | An object missed: lower it. |
| **Bins** | **Find from shape**: bins of the peak-height histogram you set the line on. | 15 | Rarely. |
| **Show distance heatmap** | The distance transform, in voxels: bright is far from an edge. | off | To see one marker per bright lobe. |

**Even out depth** scales each Z slice so its mean matches the brightest
slice's: light lost with depth comes back. **Remove haze** is a white top-hat
per slice, the image minus its opening, like ImageJ's rolling ball.

### Walls

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Walls from** | The wall picture; see [What the cut follows](#what-the-cut-follows). | Pinch points (shape) | A membrane parts them: Membrane sheets. |
| **channel** | The wall channel. Image kinds only. | blank | Always, with an image kind. |
| **Prepare the channel first** | The marker filters, without Local contrast: each wall kind runs its own CLAHE. **Same as markers** copies the marker ticks. | none | Deep slices dim: Even out depth. |

### How to cut

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Solve with** | Watershed, random walker, or watershed then label diffusion. | Sharp cut (watershed) | Faint or gapped membrane: Soft cut. |
| **Snap to the wall signal** | A guided filter slides each edge onto the wall channel. Image walls only; needs u-Segment3D. | off | Edges sit beside the membrane. |
| **Only cut where I can see a wall** | The wall check: a cut stands only on a bright enough wall. | off | Dividing cells. |
| **I expect exactly** | Merges the smallest piece into the neighbour it touches most, until the count is met. | off, 2 | Too many pieces. |

### Advanced

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Prominence** | h, on a 0-to-1 scale. Prominent peaks and Shape thickness peaks read it as a peak's rise. Membrane-enclosed interiors reads a basin's depth; the blob finders, their threshold. Nucleus peaks and Bright-object centres ignore it. | 0.15, a working default | Too many markers: raise it. |
| **Marker blur** | Gaussian σ before the search, in voxels of the finest axis, scaled per axis to be round in µm. | 2.0, a working default | Too many markers: raise it. |
| **Min marker gap (um)** | Nucleus peaks: closer maxima count as one. Converted with the finest axis, so stricter in depth. | 5.0, a working default | Two per nucleus: raise it, under one nucleus diameter. |
| **Largest nucleus (um)** | Blob finders: the largest σ tried. A 3D blob of radius r answers best near σ = r/√3. | 6.0, a working default | The default 6 reaches a radius of about 10 µm; set it to radius ÷ 1.7. |
| **Marker threshold** | Nucleus peaks keeps maxima above half of it; Bright-object centres cuts at it. The scales differ by finder. | automatic (Otsu) | Rarely. |
| **Local contrast strength** | The CLAHE clip limit on the marker channel. Higher stretches more and lifts more noise. | 0.02 | Faint nuclei missed: raise it. |
| **Lift dim signal**, **Lift amount** | gentle: each value raised to the amount (0.5 = square root); strong: log(1 + value). | gentle, 0.5 | Rarely. |
| **Haze size**, **Despeckle size** | The top-hat's disc radius in pixels, bigger than a nucleus; the median filter's width in voxels. | 15 (a working default), 2 (1 would do nothing) | Haze above a nucleus. |
| **Wall clip** | The CLAHE clip limit on the wall channel, scikit-image's own default. | 0.01 | Faint walls: raise it. |
| **Wall blur** | Gaussian σ before the ridge filter, finest-axis voxels, round in µm. Membrane sheets (plus shape) and Intensity edges only. | 1.0, a working default | Speckled walls: raise it. |
| **Sheet-ridge filter** | Adds the Sato filter to Membrane sheets (plus shape); off uses the blurred brightness alone. | on | Rarely. |
| **Wall required (percentile)** | The wall check's percentile: the cut's median wall must reach it, within this object. The low-evidence mark uses 90. | 75 and 90, working defaults | Real walls rejected: lower it. |
| **Search padding (voxels)** | Voxels added on each side of the object's bounding box. Read at **Start**. | 15, the value it was fixed at before it became a setting | Rarely. |
| **Soft cut: wall resistance** | The [random walker](step3_terms.md#random-walker)'s β, scikit-image's default. Higher holds the cut harder to walls. | 130 | Cut drifts off the wall: raise it. |
| **Balance** | Watershed compactness: 0 is the plain watershed; higher pulls toward equal, rounder pieces. | 0 | A starved sliver: raise it. |
| **Snap radius**, **Snap strength** | The guided filter's radius in voxels, and its ε: lower follows the wall more closely. | 4, 0.01, working defaults | Rarely. |
| **Absorb slivers below**, **Sliver size** | A piece under this many voxels with no marker of its own joins the neighbour it touches most. | on, 20: the original tool's size, kept at the owner's request | Rarely. |
| **Smoothing**, **σ_z**, **σ_xy** | Quick path only: a Gaussian on each piece's [signed-distance map](step3_terms.md#signed-distance-map), σ in voxels. | Smooth pieces, 3.0, 1.5 | Thin pieces vanish: Keep the object. |
| **Auto-advance after accept** | Next object in the triage list after Accept. | on | Rarely. |
| **Pieces kept in view after Accept** | New pieces left isolated; above this, only the largest. | 10 | Rarely. |

Some settings count voxels and ignore the voxel size. They are **Min
dist**, **Despeckle size**, **Search padding (voxels)**, **Snap radius**
and the σ of **Smoothing**. With a 2 µm Z step and 1 µm pixels, they reach
twice as far in depth.

The µm settings use the finest axis. At 0.5 µm pixels, a **Min marker gap
(um)** of 5 is 10 voxels. With a 2 µm Z step, those 10 voxels span 20 µm in
depth.

**Keep the object**, under **Smoothing**, lets the cuts between pieces
move, never across a painted marker. It loses no voxel. **Smooth pieces**
smooths each piece on its own, so a thin one can shrink away.

## Messages

The lines the tab shows, what each one means and what to do. Numbers vary; the words do not.

| When you see it | What it means | What to do |
|---|---|---|
| "Object 139 - 3 pieces from 3 markers. 94 % assigned. Scroll up to change the markers and Preview again." | A preview is up; 94 % of the object went to a piece. | — |
| "2 markers kept, 3 touching ones left unticked" | Three objects only touch this one. | Tick the real ones. |
| "It touches the object by 240 voxels, 3.3 % of this object." | A touching row. | Tick it if it is real. |
| "2 touching markers left out - press Find markers to see them and tick any you want." | Touching objects were skipped. | — |
| "Every marker only touches this object - press Find markers and tick the ones you want, or paint one." | Nothing was cut. | — |
| "Tick at least one of the touching markers, or paint one." | Every marker is unticked. | — |
| "None of the 3 markers covers enough of this object - tick the ones you want, or paint one." | No marker covers enough of the object. | — |
| "Markers changed - Find again, or Preview to find them fresh." | A marker setting changed, so the old list no longer applies. | — |
| "No markers found in this object -- lower the prominence, change the marker source, or paint one. (Nothing was changed.)" | No marker inside. | — |
| "3 of 5 markers lie outside this object -- ignored." | Markers outside the object were dropped. | Paint them inside. |
| "1 piece -- boundary refined." | Only one piece came out, so nothing was cut. | Add a marker. |
| "kept whole - no wall between the markers (possibly dividing)" | The wall check found no wall. | Split anyway, if wrong. |
| "some proposed cuts had no wall behind them and were put back together" | Some pieces joined back. | Split anyway, if wrong. |
| "Wall contrast 0.12-0.81." | The 5th to 95th percentile of the wall picture inside the object. | Narrow: little to cut on. |
| "1 marker did not get a piece of its own -- two markers probably landed in the same object. Raise 'Min marker gap' or 'Marker blur', or untick the spare marker and Preview again." | Two markers, one piece. | — |
| "6 % of the object was not given to any piece. Those voxels stay with object 149 when you Accept -- nothing is lost. If it is more than a few percent, try 'Soft cut', or turn 'Snap to the wall signal' off." | Some of the object went to no piece. | — |
| "Piece 3 is very small (410 voxels) -- unticked for you. Tick it if it really is an object. If one marker keeps getting starved, raise 'Balance' under Advanced." | A very small piece. | — |
| "You expected 3 objects; 2 came out. Nothing was forced. Add another marker, or lower 'Prominence' under Advanced." | Fewer pieces than asked for. | — |
| "Markers - before the cut. Decides what the cut is made from." | The marker list. | — |
| "Pieces - after the cut. Decides what Accept writes." | The piece list. | — |
| "No other run of this patch has labels to trust" | No other run to read. | Use a mask file. |

## Problems

What to do when the tab's own line is not enough.

### Preview came back empty

A Preview that makes no pieces changes nothing: the object waits as it
was. The status line at the top of the tab says why. So does the red line
at the bottom of **Result**.

- **No markers found.** No ticked marker sits inside the object. With
  hand-painted markers, paint one inside the object in a side view. With
  markers the tool finds, press **Find markers**; that button shows only
  for those.
- **Markers outside the object.** They are ignored, and a grey line in
  **Result** counts them. Paint them again inside the object.
- **Markers that only touch the object.** Markers from another run or a
  mask file are left out when they only touch it. Press **Find markers**,
  then tick the ones you want.
- **Every marker unticked.** The status line asks you to tick at least one.
  Tick one in the marker list.
- **Kept whole.** That is a result, not an empty Preview: no membrane was
  found between the markers. Press **Split anyway**, or untick **Only cut
  where I can see a wall**.

Until **Accept**, **Discard** puts the object back whole.

### Two markers in one object

Raise **Min marker gap (um)** or **Marker blur**, or untick the spare marker.
With **Nucleus peaks** on textured nuclei, **Prominent peaks** is often the
cleaner answer.

### The preview vanished when a marker changed

Press **Preview** again.

### The cut ignored an edge you can see

Tick **Show what the tool sees**. Bright there: add a marker on each side.
Dark there: try another wall kind or channel, or raise **Wall clip**.

### A mask at half size lost markers

In a [half-size session](step3_terms.md#half-size-session) the mask is
pooled 2 × 2 × 2 to match. Each block takes roughly its majority label. An
object about one voxel thick can merge or vanish. Turn downsampling off in
QC Settings and reload the patch.

### Refine Fragments... is missing

Every piece is unticked, or the object was kept whole. Tick a piece.

### The run drop-down is empty

**The run drop-down says "No other run of this patch has labels to trust".** Your
own run is never offered. Choose *Markers from a mask file* instead.

### The markers are gone after Accept

**Markers from the last object are not carried to the next one.** Accept
clears the list.

### Fewer objects than you asked for

**I expect exactly** only merges down. Add a marker. With **Prominent
peaks**, the blob finders or **Shape thickness peaks**, lower **Prominence**
to find more.

### The object is gone

Press **Discard**. Closing the annotator also puts it back.

### Accept is grey

Run **Preview** first, or wait for another Step 3 job.

## Related

Tools that change an object, and the table that picks it.

- [Refining the shape of one object](annotator_3d_refine.md): fix one object's outline instead of cutting it.
- [Adding many objects](annotator_3d_add.md): fill empty space with new objects.
- [Label Navigator](annotator_3d_navigator.md): pick the object to split, and **Merge Into…**.
- [Curate](step3_curation_curate.md): **Save Curation** keeps the pieces.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
