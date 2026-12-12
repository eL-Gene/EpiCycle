# Patches — pick the patch to curate

<!-- quick card | loading-a-patch -->
**Load a patch**

> Click a patch in Curation's Patches list: its image loads into the viewer, with your masks.

1. In Curation, click a row in the **Patches** list.
2. A thin bar under the right column sweeps while the patch loads. napari stays usable.
3. The loaded row gets an amber bar on its left edge and a faint glow.
4. With the list focused, the Up and Down keys load the next patch.
5. **Slices** then lists the patch's slices in the current view.

Tip: Hold Up or Down to skip ahead: a patch loads only once you rest on it.

Related: [Loading a patch](#loading-a-patch) · [Go to a slice](step2_slices.md)
<!-- /quick -->

<!-- quick card | opening-the-2d-annotator -->
**Open the 2D annotator**

> Press Open 2D annotator: the loaded patch opens in three linked views, with the drawing tools.

1. Load a patch: click its row in **Patches**.
2. Press **Open 2D annotator**, the amber button at the foot of the right column.
3. The annotator docks beside the viewer, with an XY, an XZ and a YZ view.
4. Segment, fix and accept slices there. The panel's lists follow.
5. With the annotator open, a click on another patch switches the annotator to it.

Tip: No patch loaded, or no run yet? Step 2 says which, and what to do first.

Related: [Opening the 2D annotator](#opening-the-2d-annotator) · [Segment a slice](annotator_2d_quick_annotate.md)
<!-- /quick -->

<!-- quick card | what-a-row-shows -->
**Read a patch's counts**

> Read how far each patch has come in the current view from the counts on its row.

1. Each row shows the patch's picture, its name, then its axes, size and channels.
2. Icons and numbers count its slices: predicted, curating, accepted, finalized, trained.
3. The counts follow the **Lateral (XY)** and **Axial (XZ/YZ)** switch; the picture does not.
4. A grey not started means the patch has no slice in this run.
5. Dimmed icons mean all its slices are in the other view.

Tip: Hover over a row for the patch's voxel size.

Related: [What a row shows](#what-a-row-shows) · [Switch between lateral and axial](step2_curation_progress.md)
<!-- /quick -->

Curation's Patches list is where you pick the patch to work on. Its rows count each patch's slices in the current view, so you can see which patch needs work next.

## How Patches works

A patch is the 3D image you curate, slice by slice.

A patch is a 3D crop of your image stack, cut in Step 1 and saved as one file with its channels.

Step 2 does not train on whole patches but on single 2D slices of them, per view: see [How the two views work](step2_curation_progress.md#how-the-two-views-work).

You work on one patch at a time. Loading it puts its channels into the napari viewer as image layers, with a labels layer for your masks. **Slices** then lists that patch's slices, and the 2D annotator opens on it.

The line under the "Patches" title says how: "Click a patch to load it. Up / Down load too." The same patches, with more detail and no clicking, are in Session.

## Loading a patch

A click, or the Up and Down keys, loads a patch.

1. Click a row. The file is read in the background, so napari stays usable.
2. Meanwhile the bar at the foot of the right column sweeps, and the stage line under it says what loads.
3. The patch's channels replace the viewer's image layers, and your masks for the current view are drawn back.
4. The row gets the loaded mark: an amber bar on its left edge and a faint amber glow.
5. **Slices** lists the patch's slices in the current view.

The labels layer of the other view is built the first time you switch to it, so that first switch takes a moment. Your masks for that view come back with it.

**Up and Down.** With the list focused, the arrow keys move along the list. The patch loads once you rest on a row for a quarter of a second, so holding a key skips patches without loading each one. A patch already loaded is not loaded again, nor is the one you started from.

With the 2D annotator open, a click switches the annotator to the new patch. That takes a few seconds more, as the three views are rebuilt.

**Remembered per run.** Step 2 keeps the last patch of each run. Switching runs, or opening the project again, loads it back.

## What a row shows

Each row is one patch, counted in the current view.

| Part of the row | What it tells you |
|---|---|
| The picture, on the left | The patch's middle slice, the same in both views. |
| The name | The file name without its extension, shortened in the middle; its end is always kept. |
| The second line | Axes, size in Z × Y × X and channels, as `CZYX · 81 × 240 × 240 · 2 ch`. |
| The third line | One icon and number per status, in the current view. |
| The strip along the foot | The same counts, as shares of all the patch's slices in this view. |

**The counts.** Each status has its colour and icon: predicted amber, curating purple, accepted green, finalized cyan, trained blue-violet. A narrow row leaves out the statuses at zero, so the line fits. See [How a slice travels](step2_slices.md#how-a-slice-travels).

**Not started.** A patch with no slice in this run shows a grey "not started" in place of the counts. A patch whose slices are all in the other view shows its icons dimmed.

**The hover.** Over a row it shows the voxel size, for example "0.52 × 0.52 × 0.52 µm (from Step 1)". With none set it reads "No voxel size — features are measured in voxels. Set one in Step 1 (Project Setup)." Step 2 trains in pixels and does not use it.

An empty list says "No patches yet." and "Pick a workspace in Session."

In a short panel, under 700 px tall, the pictures shrink to make room for a row of **Slices**.

## Opening the 2D annotator

The 2D annotator is where you predict and fix slices.

Press **Open 2D annotator**, the one amber button at the foot of the right column. It opens on the loaded patch, in the current view, as a dock titled EpiCycle 2D Training Annotator.

It shows an XY, an XZ and a YZ view of the patch, with the drawing tools and its Quick Annotate buttons. See [Segment a slice](annotator_2d_quick_annotate.md).

It needs a run and a loaded patch:

- With no run yet, Step 2 asks in a window titled "No run yet": "Step 2 keeps your slices and models in a run; make one, then press Open 2D annotator again."
- With no patch loaded, a window asks you to pick one from the Patches list first.
- When the loaded patch's file has gone, a window asks you to pick a patch again.

## While a round trains

A training round locks the patch list. Curation's amber line reads, for example, "Round 3 (lateral) is training — slices and the model are read-only until it finishes." See [Train and Cancel](step2_round_run.md#train-and-cancel).

## Under the hood

What loading a patch reads and writes.

- A click writes nothing but the run's last patch, in `step2_state.json`.
- The list's rows come from the patch folder Session names. A row's second line comes from the file's header, read in the background; the pixels are read only when you load the patch.
- The pictures are kept in `artifacts/step2/thumbs/patches`, one 128 px PNG per patch, shared by every run. A picture is drawn again when its file changes. Deleting the folder is safe.
- Your masks are not kept in the patch file. Each slice you predict, draw or accept is saved in the run as an image and mask pair, and drawn back into the labels layer when the patch loads.

## Messages

What the patch list and its foot can say.

| When you see it | What it means | What to do |
|---|---|---|
| "Ready · no patch loaded" | No patch is loaded yet. | Click a row. |
| "Ready · WholeScale_patch_4 · lateral · no slice selected" | The patch is loaded; no slice row is selected. | Click a row in **Slices**, or open the 2D annotator. |
| "Step 2 keeps your slices and models in a run; make one, then press Open 2D annotator again." | The project has no run yet. | Press **New Run…** in the same window. |
| "No picture: The patch file is missing." | The patch's file was moved or deleted. | Press **Refresh** in Session, or put the file back. |
| "No picture: The patch's axes are not ZYX, CZYX or ZCYX, so no picture is drawn." | The file's axes do not fit a picture. | The patch can still load; check its axes in Step 1. |

## Problems

What to check when a patch will not load.

### A click does nothing

A round is training: the list is locked. Wait for it, or cancel it in Training. If no patch folder is set, the log in Diagnostics asks for one: pick a workspace in Session.

### The patch does not load

A window names the patch and the error. Its file was most likely moved or deleted. Press **Refresh** in Session to read the folder again, then pick the patch.

### The first switch to axial is slow

The axial labels layer is built on that first switch. Later switches are quick.

### The counts look wrong

They follow the view switch above the Model block. Switch to **Lateral (XY)** or **Axial (XZ/YZ)** to see the other view's counts.

## Related

The guides around the patch list.

- [Session](step2_session.md): the patch folder and every patch's progress.
- [Slices](step2_slices.md): the slices of the loaded patch, and the buttons under them.
- [View and Curation progress](step2_curation_progress.md): the two views, and the counts for the whole run.
- [Quick Annotate](annotator_2d_quick_annotate.md): predict, fix and accept slices in the 2D annotator.
- [Terms used in Step 3](step3_terms.md): the words Steps 2 and 3 share.
