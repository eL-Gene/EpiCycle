# Review & Library

<!-- quick card | the-patch-library -->
**Find a patch and its origin**

> Every patch in the workspace is listed here. Find one, and see where it came from in its source.

1. Type part of a name in **Search…**. The list keeps the patches that match.
2. Sort by name with the menu beside it.
3. Click a patch's eye to draw its box on the loaded source.
4. Tick **Show locations** to draw every patch's box at once.
5. Click a row: its depth plot and its details appear on the right.

Tip: Boxes are drawn only for patches cut from the loaded source. A patch from another source shows greyed.

Related: [The patch library](#the-patch-library) · [Showing where a patch came from](#showing-where-a-patch-came-from)
<!-- /quick -->

<!-- quick card | trimming-empty-slices -->
**Trim empty slices**

> Cut the empty slices off the top and bottom of a patch, so later steps skip them.

1. Click the patch's row. The plot shows each channel's brightness at each depth.
2. Press **snap**: the range jumps to the slices that carry signal.
3. Or drag the shaded edges on the plot, or type the two numbers beside **snap**.
4. Press **Trim**, then confirm. The patch file keeps only that range.

Tip: Trim cannot be undone. Extract the box again if you need a slice back.

Related: [Trimming empty slices](#trimming-empty-slices) · [How snap picks the range](#how-snap-picks-the-range) · [A patch that later steps already use](#a-patch-that-later-steps-already-use)
<!-- /quick -->

<!-- quick card | the-capture-view -->
**Inspect a patch in 3D**

> Open a patch in its own window: three cut planes and a 3D view, at true proportions.

1. Press the camera button on the patch's row. A window opens with the patch.
2. In **Point mode**, click a plane: the other two move to that point.
3. Press it for **Scrub mode**: the wheel steps through depth, a drag slides the plane.
4. Pick **3D: Attenuated** or **3D: MIP**; untick **Cut planes** to hide the planes in 3D.
5. Untick a channel to hide it. Press **Close** when done.

Tip: The window saves nothing. For a picture of the main view, use **Snapshot**.

Related: [The capture view](#the-capture-view) · [Save a figure of the view](#snapshot-and-scale-bar)
<!-- /quick -->

<!-- quick card | snapshot-and-scale-bar -->
**Save a figure of the view**

> Save the main viewer as a picture, with a scale bar in microns.

1. Press **Scale bar** to show a bar in the viewer.
2. Its arrow opens the settings. Untick **Auto length** to fix the length.
3. Open the arrow beside **Snapshot** and set the **scale factor**: 2 makes the picture twice the screen's size.
4. Press **Snapshot** and choose where to save the TIFF.

Tip: The picture is the view exactly as shown. Frame the tissue and set the contrast first.

Related: [Snapshot and scale bar](#snapshot-and-scale-bar) · [Voxel size](step1_load_voxel.md)
<!-- /quick -->

<!-- quick card | deleting-a-patch -->
**Delete a patch**

> Remove a patch from the workspace for good.

1. Press the bin button on the patch's row.
2. Read the question, then confirm.
3. The patch leaves the list, and its files leave the disk.
4. If later steps use the patch, a warning names them, and **Cancel** is the default.

Tip: Its region is free again: a box drawn there can be extracted anew.

Related: [Deleting a patch](#deleting-a-patch) · [A patch that later steps already use](#a-patch-that-later-steps-already-use)
<!-- /quick -->

Review & Library lists every patch saved in the workspace. You check each one, trim its empty slices, look at it in 3D, and save figures. A patch is on disk from the moment you extract it.

## How the library works

Draw & Extract writes the patches; this section shows them.

1. After an extract, this section opens and lists the new patches.
2. Click a row. The right side shows the patch's depth plot, the **Z-truncate** range and its details.
3. Trim empty slices from the top or bottom, if there are any.
4. Open the patch in the capture view to check it in 3D.
5. Delete a patch you do not want.

The line under the title says it: "Every patch extracted from this workspace, saved on disk. Select one to see its depth profile, trim it, or open the capture view."

## The patch library

The list on the left holds one row per patch.

Each row has a small picture of the patch, its name and three buttons:

| Button | What it does |
|---|---|
| The eye | Draws this patch's box on the loaded source, or hides it. |
| The camera | Opens the patch in the capture view. Its tooltip reads "Open this patch in the capture view". |
| The bin | Deletes the patch, after a question. |

The coloured square at the start of a row sets the look of that patch's box. Click it to pick a colour and a style.

**Search…** keeps the rows whose name contains what you type. The menu beside it sorts the list by name, *name A–Z* or *name Z–A*. The count above the list says how many rows show.

The list holds the patches of every source in the workspace. A patch cut from a source that is not loaded shows greyed: its buttons need its source on screen. Load that source in Load & Adjust to use them.

With no patch yet, the list reads "No patches yet — draw boxes in Draw & Extract, then Extract."

### Showing where a patch came from

**Show locations** draws every patch's box on the loaded source. You then see which part of the tissue each patch came from. A row's eye shows or hides one patch's box.

**Show locations** is ticked when every box shows, half-ticked when some do, empty when none do. The boxes are drawn on the viewer, not as layers, and only for the loaded source's patches.

### The details

Under the plot, three lines describe the selected patch:

- *size*: its depth, height and width.
- *from*: the source it was cut from.
- *status*: "saved on disk".

## The depth plot

The plot shows how bright each channel is at each slice.

It loads in the background when you click a row. Its caption reads "signal at each depth". There is one curve per channel of the selected patch: the mean brightness of each slice. Each curve is scaled so its dimmest slice is 0 and its brightest 1.

A patch usually has empty slices above and below the tissue. They show as the low ends of the curves. The band on the plot is the range **Trim** keeps; the shaded parts outside it are the slices it drops.

## Trimming empty slices

**Trim** cuts a patch down to the range of slices you choose.

1. Click the patch's row and wait for the plot.
2. Set the range in **Z-truncate**: press **snap**, drag the shaded edges on the plot, or type the two numbers.
3. Press **Trim**. A question names the patch and the range, such as "Trim 'skin_patch_3' to Z 4–38? This overwrites the patch and can't be undone."
4. Confirm. The patch file is rewritten with those slices only, and the status line reads "Trimmed 'skin_patch_3' to Z 4–38."

Slices are numbered from 0, the top of the patch. The range runs from the first number up to, not including, the second. So 4 to 38 keeps slices 4 to 37. The line under **details** repeats it: "Selected Z-range: 4 to 38".

Warning: Trim overwrites the patch file and cannot be undone. Steps 2, 3 and 4 then see fewer slices.

A trimmed patch still knows where it sits in its source. Its record holds the slices it keeps, counted in the source. So its location box stays right, and trimming it again works the same way.

### How snap picks the range

**snap** looks for the slices that carry signal, channel by channel.

For each channel it takes each slice's median brightness. It scales those so the dimmest slice is 0 and the brightest 1. Then it finds the first and last slice above 0.1. The range covers every channel's slices together, and its second number is one past the last of them, so **Trim** keeps that slice.

Note: The plot shows each slice's mean; snap uses the median, which ignores a few bright specks. So snap can end a little inside the plot's tails.


## The capture view

The capture view shows one patch in its own window.

Use it to check a patch and to make figures.

Press the camera button on a row. The window *Capture — skin_patch_3* opens with four panels. XY sits at the top left, YZ at the top right, XZ at the bottom left. The 3D view takes the fourth corner.

| Control | What it does |
|---|---|
| **Point mode** | A click in a plane moves the crosshair there; the other planes follow. |
| **Scrub mode** | The same button, pressed. The wheel steps a plane through depth; a drag slides it, with the crosshair held in the middle. |
| **Z** | A slider for the slice shown in the XY plane. |
| The channel ticks | Show or hide each channel. |
| **3D: Attenuated** / **3D: MIP** | How the 3D view is drawn: attenuated, with deep voxels fainter so depth reads, or the plain brightest-voxel projection. |
| **Cut planes** | Shows the three planes, see-through, in the 3D view. On at first. |
| **Close** | Closes the window. |

The title line gives the patch's name, its shape as (C, Z, Y, X) and the voxel under the crosshair.

Each channel's contrast is set once, from the 1st and 99th percentile of the whole patch. So the planes keep the same brightness as you move through them.

The planes are drawn at the patch's true proportions, from its voxel size. A Z step over 20 times the pixel size is drawn at 20 to 1, and the window says "aspect limited to 20:1". With no voxel size it says "Z unknown · square voxels".

Note: The capture view saves nothing. The camera button stays lit while the patch's window is open.

## Snapshot and scale bar

**Snapshot** saves the main viewer as a TIFF, exactly as shown.

**Scale bar** shows a scale bar in the main viewer. It reads µm from the voxel size, or pixels when there is none. Its arrow opens the settings:

| Setting | What it sets | Starts at |
|---|---|---|
| **Auto length** | Lets the viewer pick a round length. Untick it to fix one. | on |
| *length* | The fixed length, in the bar's units. | 50 |
| *font size* | The size of the bar's label. | 10 |
| *units* | auto, µm, nm, mm or pixel. *auto* follows the voxel size. | auto |
| *colour* | light or dark. | light |
| **Box background**, **Ticks** | A box behind the bar; ticks at its ends. | |
| *corner* | Where the bar sits in the viewer. | |

The arrow beside **Snapshot** holds the **scale factor**, 1 to 8, 2 at first. The picture is drawn at that many times the screen's size. A very large factor is cut back to what the graphics hardware can draw, and the status line says so.

Press **Snapshot**, choose a file, and the status line names the file, such as "Saved snapshot → D:\figures\patch3.tif". A scale bar on screen is in the picture, at the same size relative to the image.

## Deleting a patch

The bin button on a row deletes that patch.

A question first: "Delete 'skin_patch_3'? This removes it from disk and the library — it cannot be undone." **No** is the default. Confirm, and the patch leaves the list, its two files leave the disk, and its box leaves the viewer.

The region is free again: a box drawn over the same place can be extracted as a new patch.

## A patch that later steps already use

Step 1 checks before a trim or a delete.

Trimming renumbers a patch's slices; deleting removes it. Either can break work done on it later.

Step 2 may have curated slices from the patch, or Step 3 or Step 4 may hold work on it. Then a different question comes up: *This patch is already used later*. It names that work, and **Cancel** is the default.

**Step 1 never changes or deletes anything in Steps 2, 3 or 4.** If you go ahead:

- After a trim, the Step 2 slices you curated no longer line up with the patch. Redo the affected slices yourself.
- After a delete, the later work stays on disk but points at a patch that no longer exists. To clear it out, delete that patch's run in Step 3 and its slices in Step 2 yourself. Step 4's results stay in the workspace under its own folder.

A patch no later step uses gets the plain question.

## Under the hood

What Trim and delete change on disk.

A patch is two files in `artifacts/step1/patches/`: the TIFF and `<name>_metadata.json`. A row in the workspace's Step 1 state file lists it.

**Trim** rewrites the TIFF with the kept slices. It updates two entries of the metadata file: the patch's shape, and the slices it keeps, counted in the source.

Both new files are written beside the old ones first. The old TIFF is kept as `<name>.tiff.bak` until the new one is in place, then removed. A failed write puts the old TIFF back.

**Delete** removes the patch's row from the state file first, then its two files. If the state file cannot be saved, nothing is removed.

The depth plot and **snap** read the patch file in the background. The panel stays responsive on a large patch.

## Messages

The lines in the status line at the foot of this section.

| When you see it | What it means | What to do |
|---|---|---|
| "No patches yet — draw boxes in Draw & Extract, then Extract." | The workspace holds no patch. | Extract one in Draw & Extract. |
| "Still reading this patch — click Snap again in a moment." | The plot is still loading. | Wait, then press **snap** again. |
| "No sample signal detected in this patch — nothing to snap to." | No slice stands out in any channel. | Set the range by hand, or keep the patch whole. |
| "Couldn't detect a sample range for this patch." | snap failed on this patch. | Set the range by hand. |
| "No Z-range selected — drag the band or type a range first." | No range is set. | Set one, then press **Trim**. |
| "That range keeps the whole stack — nothing to trim." | The range covers every slice. | Narrow it first. |
| "Invalid Z range 40–12 for this patch" | The first number is not below the second, or the range runs past the patch. | Fix the numbers. |
| "Please wait for the current operation to finish, then delete." | Another Step 1 job is running. | Wait for it to end. |
| "Please wait for the current operation to finish, then open the capture view." | Another Step 1 job is running. | Wait for it to end. |
| "This napari build has no screenshot — cannot snapshot." | The installed viewer cannot save pictures. | Update napari. |

## Problems

What to check when a button or a patch looks wrong.

### A row's buttons are greyed

The patch was cut from a source that is not loaded. Load that source in Load & Adjust.

### Show locations draws nothing

The boxes are drawn on the loaded source only, and only for its own patches. Load the patch's source.

### The capture view looks squashed

The patch has no voxel size, or a wrong one, so the planes are drawn with square voxels. Check its source in **Voxel size**. See [Voxel size](step1_load_voxel.md).

### The snapshot has no scale bar

The picture is the view as shown. Press **Scale bar** before **Snapshot**.

## Related

The guides around this one.

- [Draw & Extract](step1_draw_extract.md): where patches are made.
- [Preprocess](step1_load_preprocess.md): the recipe a processed patch carries.
- [Voxel size](step1_load_voxel.md): the spacing the capture view and the scale bar read.
- [Session](step1_session.md): the workspace and its sources.
- [Terms used in Step 3](step3_terms.md): patch, voxel size and other shared words.
