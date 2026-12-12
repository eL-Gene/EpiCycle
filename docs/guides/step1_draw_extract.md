# Draw & Extract

<!-- quick card | placing-boxes -->
**Place boxes**

> A box marks a 3D region of the image. Each box you extract becomes one patch.

1. Load a source in Load & Adjust, then press **Box mode**.
2. In the 2D view, pan and zoom to the tissue you want. Pick a size: **S**, **M** or **L**.
3. Press **Add box**. A box lands at the middle of the view, the whole stack deep.
4. Or tick **Click-to-place** and click a slice: a box lands at the pointer.
5. Tick the boxes in the box list and press **Extract checked**.

Tip: A faint box shows where the next one will land. Each row is named as its patch will be.

Related: [Placing boxes](#placing-boxes) · [Size and move a box](#the-geometry-fields) · [Extract patches](#extracting)
<!-- /quick -->

<!-- quick card | the-geometry-fields -->
**Size and move a box**

> Set a box's exact place and size, in voxels, in **Geometry** on the right.

1. Click the box's row in the box list. Its numbers fill **Center** and **Size**.
2. Drag a slider or type a value. **Center** moves the box; **Size** resizes it.
3. Lower **D** to keep fewer slices. A box starts the whole stack deep.
4. Tick **lock** to freeze this box against any change.

Tip: The buttons 128³, 256³, 512³ and **Set** choose the next box's width and height. They leave the selected box as it is.

Related: [The geometry fields](#the-geometry-fields) · [Keep a box inside the image](#at-the-edge) · [Voxels and microns](#voxels-and-microns)
<!-- /quick -->

<!-- quick card | at-the-edge -->
**Keep a box inside the image**

> Choose what happens when you push a box past the edge of the image.

1. Find **At edge** in **Geometry**, under the size buttons.
2. **Shrink**, on at first: the box is cut to fit inside the image. The voxels it covers do not change.
3. **Keep size**: the box keeps its size and slides back inside. It then covers voxels further from the edge.
4. The choice applies the next time you move or resize a box.

Tip: Shrink keeps the region you drew. Pick Keep size when every patch must have the same size.

Related: [At the edge](#at-the-edge) · [Size and move a box](#the-geometry-fields)
<!-- /quick -->

<!-- quick card | channels -->
**Choose the channels to keep**

> Pick which channels each patch carries, and in which order.

1. Under **Channels**, tick the channels to keep. All are ticked at first.
2. **Select all** ticks every channel; **Deselect all** clears them, so you can tick just one.
3. Move a channel with the up and down arrows at the end of its row.
4. The line under the rows lists the ticked channels in the order the patch will hold them.

Tip: Later steps pick a channel by its place in this order. Keep one order for every patch of a project.

Related: [Channels](#channels) · [What later steps read](#what-later-steps-read)
<!-- /quick -->

<!-- quick card | extracting -->
**Extract patches**

> Write each ticked box to the workspace as a patch.

1. In the box list, tick the boxes to extract. A new box is ticked.
2. Read the line under **Extract checked**: it says raw or processed.
3. Press **Extract checked**. It turns into **Cancel** while the patches are written.
4. Each patch is saved at once. Review & Library opens and lists it.
5. Its box leaves the box list, unless another box has the same outline.

Tip: A box already extracted is skipped, so a second press never writes the same patch twice.

Related: [Extracting](#extracting) · [The files](#the-files) · [Choose raw or processed](step1_load_preprocess.md)
<!-- /quick -->

<!-- quick card | the-box-list -->
**Remove boxes**

> Take boxes out of the list before you extract.

1. Click a box's row, then press **Delete box**.
2. **Clear** removes every box in the list.
3. To keep a box but leave it out of this extract, untick its row.

Tip: Removing a box never touches a patch already on disk. Delete a patch in Review & Library.

Related: [The box list](#the-box-list) · [Delete a patch](step1_review_library.md)
<!-- /quick -->

Draw & Extract turns regions of a loaded source into patches. You choose the channels, place 3D boxes, then extract. Each box becomes a patch file in the workspace, which the later steps train and segment on.

## How drawing and extracting works

Boxes are placed in 2D; each one runs the whole stack deep.

1. Under **Channels**, tick the channels a patch should carry and put them in order.
2. Press **📦 Box mode**. Pan and zoom the 2D view to the tissue you want.
3. Press **➕ Add box**, or tick **⌖ Click-to-place** and click a slice. Each box gets a row in the box list.
4. Click a row to edit its box in **Geometry**: its centre, its size, how many slices it keeps.
5. Tick the boxes to keep, then press **Extract checked**. Each box is written to the workspace as a patch, and Review & Library opens.

The first line of the section says it: "Draw boxes, tick the ones to keep, then Extract checked: each patch is written to the workspace at once." There is no later export step.

## Channels

Channels picks the channels a patch carries, in order.

Each channel has one row. It holds a tick, the channel's colour in the viewer and its name. Then come its number in the file (ch0, ch1, …) and two arrows. All channels are ticked when a source loads. A channel you untick is left out of every patch you extract.

**Select all** ticks every channel. **Deselect all** clears them, so you can tick just the one you want. The arrows move a channel up or down; their tooltips read *Stack earlier* and *Stack later*.

The line under the rows lists the ticked channels in the order a patch will hold them, top to bottom. With none ticked it reads "No channels ticked — the extract needs at least one."

Note: Later steps pick a channel by its place in the patch, such as the first or second channel. Keep the same channels in the same order for every patch of a project.

## Placing boxes

A box is a 3D region of the image.

It is a rectangle in X and Y and a range of slices.

Press **📦 Box mode** first. It needs a loaded source on screen. It adds no layer to the viewer: the boxes are drawn on the image. The selected box is drawn in amber, the others in blue.

There are two ways to place a box. Both place it in the 2D view and make it the whole stack deep:

- **➕ Add box** drops a box at the middle of the 2D view. Pan and zoom there first. Pressed in 3D, it uses the last 2D view.
- **⌖ Click-to-place**: tick it, then click a slice. A box lands with its centre at the pointer. Ticking it switches the viewer to 2D. A drag pans the view and places nothing.

A faint box shows where **➕ Add box** will land, at the size it will have. It follows the view as you pan.

Turning **📦 Box mode** off hides that faint box only. The placed boxes stay visible and can still be edited in **Geometry**.

### Sizes for the next box

The size buttons set the width and height of the next box you place.

- **S**, **M** and **L** make it 1/8, 1/4 or 1/2 of the image across, in X and in Y. **M** is the size until you pick another.
- **128³**, **256³** and **512³** make it that many voxels across, square. The box beside **Set** takes any other number; press **Set** to use it.

The last one you press wins. None of them changes a box already placed: resize that one in **Geometry**. They do nothing while **📦 Box mode** is off.

The ³ is nominal: a new box is always the whole stack deep. Narrow its depth with **D** in **Geometry**.

### Voxels and microns

A box is measured in voxels, the image's own grid. Every number in **Geometry** counts voxels, not µm.

The viewer draws the image in µm when the voxel size is known, so boxes show at their true proportions. A wrong voxel size changes how a box looks, never which voxels it covers. See [Voxel size](step1_load_voxel.md).

## The geometry fields

**Geometry** shows the selected box's place and size, in voxels.

Click a box's row in the box list to select it. Its numbers fill the fields; until then, the line at the top reads "no box selected" and the fields are grey.

| Field | Axis | What it sets |
|---|---|---|
| **Center** **X** | X | The box's centre, from the left edge. |
| **Center** **Y** | Y | The box's centre, from the top edge. |
| **Center** **Z** | Z | The middle slice of the box. |
| **Size** **W** | X | The width. |
| **Size** **H** | Y | The height. |
| **Size** **D** | Z | The depth: how many slices the box keeps. |

Each field has a slider and a number box: drag the slider, or type an exact value. The sliders run to the image's own size along each axis. A change shows at once on the box, and its row shows the new size as depth × height × width.

The hint "keys ←/→ nudge 1 vx · shift 10" is about a slider you have clicked: ← and → move it one voxel.

Note: Editing one box never changes another. Selecting a box always loads its own numbers.

### At the edge

**At edge** decides what happens to a box pushed past the edge of the image.

- **Shrink**, the default, cuts the box to fit inside the image. The voxels it covers stay the same, and the slider follows the box as drawn.
- **Keep size** keeps the box's size and slides it back inside. It then covers voxels further from the edge.

The choice applies the next time you move or resize a box. **Shrink** keeps the region you drew; **Keep size** suits a set of patches that must all have the same size.

### Locking a box

**lock** freezes the selected box: its fields turn grey and nothing moves or resizes it until you untick it.

A lock belongs to one box. A new box starts unlocked; a locked box stays locked when you select another.

## The box list

The box list holds the boxes not yet extracted.

Each row's name is the name its patch will get, such as skin_patch_4, followed by its size. The tick decides whether **Extract checked** writes it; a new box is ticked. The tick at the top of the list, *all*, ticks or unticks every row.

Drag rows to change their order. Boxes are extracted top to bottom, so the order sets the patch numbers.

- **🗑 Delete box** removes the selected box.
- **Clear** removes every box in the list.

Neither touches a patch already on disk. To delete a patch, use its row in Review & Library: see [Delete a patch](step1_review_library.md).

## Extracting

**Extract checked** writes each ticked box as a patch.

Each patch goes into the workspace. It runs in the background. The button turns into **Cancel**, and the bar under it counts the patches as they are written. Each patch is saved the moment it is written, so a cancelled run keeps the ones already done.

When it ends:

- The extracted boxes leave the box list; their patches are in Review & Library now. Two boxes with the same outline in X and Y, at different depths, both stay: remove them yourself.
- Review & Library opens and lists the new patches.
- The status line at the foot of Review & Library counts the patches written and the boxes skipped.

### Raw or processed

The switch under **Raw / Processed**, in Load & Adjust, decides which voxels a patch takes.

The line under **Extract checked** repeats it: "— extracts from raw · saved to disk right away", or the same with processed. With **Processed** showing, a patch takes the voxels the recipe made, as 16-bit values. With **Raw** showing, it takes the file's own values. See [Choose raw or processed](step1_load_preprocess.md#switching-between-raw-and-processed).

Note: A patch cut from a processed image held in memory records no voxel size. Steps 3 and 4 then measure it in voxels: set its size in Step 3 with **Set spacing…**.

### What is skipped

Extract writes only boxes that are ticked, new and inside the image.

- A box that matches an extracted patch, in X, Y and depth, is skipped. Pressing **Extract checked** twice never writes the same patch twice.
- A box that falls outside the image, or covers no voxels, is skipped and counted.
- An unticked box stays in the list for later.

## Under the hood

What an extract writes, and what later steps read.

### The files

Each patch is two files in the workspace folder `artifacts/step1/patches/`:

- `<name>.tiff`: the voxels, channels first (channel, Z, Y, X), in the order of **Channels**.
- `<name>_metadata.json`: the patch's name and channel names, the source's shape and the patch's shape. It also holds the slices the patch keeps and its box in the source.

The patch is also added to the workspace's Step 1 state file. Its row names its source, and whether it was cut from raw or processed voxels.

### The name

A patch is named after its source's short name: `<name>_patch_<n>`, such as skin_patch_4. The short name is the **Name** you gave the source under Session. A source left unnamed uses its file name without the extension.

*n* is the next free number in the workspace. The name is fixed when the file is written. If its number was taken meanwhile, the next free one is used. Session shows the next names: "Patches will be named skin_patch_4, skin_patch_5, …".

### What later steps read

Steps 2, 3 and 4 open the patch file and its channel names. The patch file holds no voxel size: Step 1 records it with the source, as [Voxel size](step1_load_voxel.md#where-the-size-goes) explains.

Note: Trimming or deleting a patch that later steps use breaks their work. Review & Library asks first: see [A patch that later steps already use](step1_review_library.md).

## Messages

The lines Extract can show.

A refused Extract shows nothing in Draw & Extract. Its line is in the right column of Review & Library, at the foot. Only a successful Extract opens that section, so open it yourself to read a refusal.

| When you see it | What it means | What to do |
|---|---|---|
| "No boxes yet — turn on Box mode, then Add box or Click-to-place." | The box list is empty. | Place a box. |
| "No boxes ticked — tick at least one in the box list." | Every box is unticked. | Tick the boxes to extract. |
| "No new ROIs to extract — 2 box(es) already captured. Draw a new ROI first." | Every ticked box was extracted before. | Place a new box. |
| "Skipped 1 empty / out-of-bounds box(es)." | A box lies outside the image or covers no voxels. | Move it onto the image. |
| "No valid bounding boxes to extract." | No ticked box lies on the image. | Move the boxes onto the image. |
| "No channels ticked — the extract needs at least one." | Every channel is unticked. | Tick a channel under **Channels**. |
| "No channels — load a source in Load & Adjust." | No source is loaded. | Load a source. |
| "Cancelled — wrote 2 of 5 patch(es) to the library." | You pressed **Cancel**. | The written patches are kept; extract the rest later. |
| *Click Load to view the source before extracting.* | The source is loaded but not on screen, after you came back to Step 1. | Press **Load** in Load & Adjust. |

## Problems

What to check when a box or an extract goes wrong.

### Box mode does nothing

No source is on screen. Load one in Load & Adjust, then press **📦 Box mode** again.

### A size button does not resize my box

The size buttons set the next box only. Resize a placed box with **Size** in **Geometry**. They also do nothing while **📦 Box mode** is off.

### Click-to-place places nothing

The click must be a plain click on a slice in the 2D view: a drag pans instead. Check **⌖ Click-to-place** is ticked.

### The Geometry fields are grey

No box is selected, or the selected box is locked. Click its row; untick **lock** if needed.

### A patch has the wrong channels

**Channels** decides them at the moment you extract. Delete the patch in Review & Library, fix the ticks and the order, and extract again.

### The patch was cut from the wrong version

The line under **Extract checked** said raw or processed. Delete the patch, set **Raw / Processed** in Load & Adjust, and extract again.

## Related

The guides around this one.

- [Preprocess](step1_load_preprocess.md): the recipe and the raw or processed switch.
- [Voxel size](step1_load_voxel.md): the spacing recorded with each source, and what later steps read.
- [Review & Library](step1_review_library.md): the patches, trimming, the capture view, deleting.
- [Session](step1_session.md): the workspace, the sources and their short names.
- [Terms used in Step 3](step3_terms.md): patch, voxel size and other shared words.
