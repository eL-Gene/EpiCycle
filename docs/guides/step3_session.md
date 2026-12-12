# Session — the workspace and the patch list

<!-- quick card | the-workspace -->
**Open another workspace**

> The workspace is the project folder every step reads and writes. Steps 1, 2 and 4 share it.

1. The field under Workspace shows the project folder in use.
2. Press **Browse** and pick another project folder.
3. Step 3 first asks about unsaved edits; a save still goes to the old folder.
4. With the 3D annotator open, Step 3 asks before closing it. Saved work stays where it is.
5. Step 3 then forgets the patch in view and reads the new folder.

Tip: **Browse** is greyed while a Step 3 job runs. Wait for the job to finish.

Related: [Changing the folder](#changing-the-folder) · [Pick a patch](#what-a-row-shows)
<!-- /quick -->

<!-- quick card | what-a-row-shows -->
**Pick a patch**

> Choose the patch Step 3 works on: a 3D crop of your image stack, cut in Step 1.

1. Click a row to make it the active patch. Nothing loads yet.
2. The word on the right is its stage in this run: unprocessed, predicted, reconstructed, curating, accepted or finalized.
3. A run is one pair of models, with the predictions, reconstructions and curation made with them.
4. **New Run**, at the top of Predict + Reconstruct, makes another run. Each run keeps its own stages.
5. Next, tick the patch in Predict + Reconstruct to find your objects (cells, nuclei, whatever you segmented) in it.

Tip: To read another folder of .tif patches, press **Use another folder…** under the list.

Related: [Set the voxel size](#set-spacing) · [Pick the two models](step3_predict_reconstruct_model_source.md)
<!-- /quick -->

<!-- quick card | set-spacing -->
**Set the voxel size**

> Give a patch its voxel size, one voxel's depth, height and width, so cell widths and measurements read in µm.

1. The row's third line shows it and its source. Amber voxels means none is set.
2. Open the row's ⋯ menu, or right-click the row, and pick **Set spacing…**.
3. For several patches, highlight their rows: **Ctrl+click** adds a row, **Shift+click** a range.
4. Type Z (the step between slices), Y and X in µm. Press **OK**: the row ends with set by you.
5. Features already measured go out of date: Step 3 asks first. Extract them again in Curation.

Tip: Your size wins over Step 1's and the file's. Step 4 reads it too.

![Set spacing…: the amber row turns grey.](media/session-set-spacing.gif 'rec:07acce7d')

Related: [The voxel size](#the-voxel-size) · [Pick a patch](#what-a-row-shows)
<!-- /quick -->

<!-- quick card | a-patch-whose-file-is-gone -->
**Forget a missing patch**

> Delete a patch's file and its row stays. Forget clears the row and moves the patch's results to a trash folder.

1. The row of a deleted file says, in amber, that the patch file is missing.
2. Open the row's ⋯ menu, or right-click the row, and pick **Forget this patch…**.
3. A window lists what moves: this run's predictions, 3D objects, features, saved edits and training slices for it.
4. Press **Forget**. The row goes; the files wait in the workspace's trash folder, to put back by hand.

Tip: Unsaved edits on this patch? Step 3 asks you to save or discard them first. Other runs' files stay.

Related: [Pick a patch](#what-a-row-shows) · [Patches](step3_predict_reconstruct_patch_state.md)
<!-- /quick -->


Session shows the project folder and the patches Step 3 works on. Click a patch in the list to make it the active one.

## How Session works

Session is where Step 3 finds its patches.

The workspace is the project folder all steps share. In Step 1 you cut patches from your stack into it. A patch is a 3D crop of the stack. Session lists every patch it finds there.

Click a row to make that patch the active one. A click only selects it: no image is read until you view, predict or open the patch, so the list stays quick on a large folder. When the patch's predictions are on disk, the status line of **Predict + Reconstruct** says "Predictions cached for P1.tif".

The rows have no tick. You tick the patches to predict and reconstruct in **Predict + Reconstruct**. To load a patch's features, the measurements of each object, into the QC plot, click it in **Curation**'s list.

A run keeps its own predictions, reconstructions and curation, apart from other runs. It uses one pair of Cellpose models at a time: a lateral model for the top-down (XY) slices and an axial model for the side (XZ, YZ) slices. **Change…** in **Predict + Reconstruct** swaps them within the run. **New Run**, at the top of **Predict + Reconstruct**, makes another run: use one to compare two pairs of models on the same patches without either overwriting the other. A patch's status belongs to the run you are in.

## The workspace

Which folder Step 3 reads, and how to change it.

The field under the "Workspace" title shows the folder in use. Every step reads this same folder, as the line above the field says: "The project folder every step reads and writes. Shared with Steps 1, 2 and 4." Press **Browse** to open another one.

To read the patches from another folder of .tif files, press "Use another folder…" under the patch list. The faint line beside it then names that folder, for example "Using my_patches." Hover over the name for the full path. With Step 1's own patches it says "Using the patches from Project Setup."

### Changing the folder

Before you start, let any Step 3 job finish: both buttons are greyed until then. Accept or reject any open edit too, a result in the 3D annotator still waiting.

1. Press **Browse** or **Use another folder…** and pick a folder.
2. An open edit refuses the change here, before anything else.
3. Step 3 asks about unsaved edits. If you save, they go to the old folder.
4. If the 3D annotator is open, Step 3 asks before closing it. Saved work stays.
5. Step 3 forgets the patch in view and reads the new folder.

## The patch list

The list holds every patch Step 3 can work on.

The line under the "Patches" title says where the rows come from and where you tick them: "Patches you extracted in Step 1 (Project Setup). Each row shows the patch's voxel size; you tick patches in Predict + Reconstruct."

A count sits under it, for example "10 patches · 3 curating · 1 finalized · 1 without a voxel size". A part that is zero is left out. The last part is amber: those patches still need a voxel size.

An empty list says "No patches yet." Inside the list it adds "Patches you extract in Step 1 appear here." and "You have not extracted any yet — or use a folder of .tif patches."

Hover over the list to read: "The patches Step 3 reads, with a picture of each one's middle slice. Click a patch to make it the active one."

## What a row shows

Each row is one patch and what Step 3 knows about it.

| Part of the row | What it is for |
|---|---|
| The picture, on the left | Which patch it is. |
| The name, and the status on the right | How far the patch has come in this run. |
| The second line | The patch file's axes, size and channels. |
| The third line | The voxel size and where it came from. |
| The tier counts | How many objects sit in each tier. |
| The eye, on the right | Shows the reconstruction in the viewer. |
| The **⋯** menu, on the right | **"Set spacing…"**, and on a missing patch "Forget this patch…". |

**The status words.** They move on as you work on the patch:

- *unprocessed*: nothing has run on it yet in this run.
- *predicted*: its 2D predictions are on disk.
- *reconstructed*: its 3D objects are built from them, by [u-Segment3D](step3_terms.md#u-segment3d-reconstruction).
- *curating*: you opened it in the 3D annotator.
- *accepted*: you pressed **Accept Volume** in **Curation**.
- *finalized*: its objects are training data for Model Refinement.

Predict and Reconstruct skip accepted and finalized patches, so your objects stay.

**The second line.** It reads, for example, `ZCYX · 81×256×256 · 2 ch · 1,650 labels`. That is the axis order, the size in [Z × Y × X](step3_terms.md#z--y--x) (depth first: 81 slices of 256 × 256 pixels), the channels and, once reconstructed, the objects. ZCYX means depth, channels, height and width. A part Step 3 does not know is left out, never guessed.

**The third line.** It reads "1.00 × 0.33 × 0.33 µm (from Step 1)", "1.00 × 0.33 × 0.33 µm (from the file)" or "1.00 × 0.33 × 0.33 µm (set by you)". With no voxel size it shows the amber word "voxels". See *The voxel size*.

**The tier counts.** They appear once the patch's features are extracted and triaged. Triage, in **Curation**, gives each object a [tier](step3_terms.md#tier). Curated means you checked or edited it by hand. Good, review, bad and garbage come from your marks, or from its [QC score](step3_terms.md#qc-score) through the tier lines.

Hover over the line: "Labels per tier in this patch's saved features: curated, good, review, bad, garbage. They change when the features on disk change." The counts change when an extraction finishes, after **Commit Triage** or **Save Curation**, and when the folder is read again. Dragging the tier lines in the plot does not change them. A narrow row leaves the last tiers out ("…").

The **eye** shows on a reconstructed patch: "View this patch's reconstruction in the viewer (the same as View in Predict + Reconstruct)." Viewing closes the curation, so Step 3 first asks about unsaved curation edits. While a save, a load or an extraction runs, the eye is dimmed. A click then says why, under the list. During Predict or Reconstruct it still works.

The Patches rows of Predict + Reconstruct carry the same eye. There, a predicted patch opens its prediction window instead.

## The voxel size

The voxel size turns voxel counts into µm.

Every patch has its own voxel size: one voxel's depth, height and width, in Z × Y × X order. At 1.00 × 0.33 × 0.33 µm a voxel is three times deeper than it is wide: the patch's [anisotropy](step3_terms.md#anisotropy). Step 3 uses it wherever it measures in µm. That is the cell width, the features and the Reshape, Refine and Add tools.

**What it changes.** The voxel size reaches the segmentation in one place only: **Typical cell width** in Settings, typed in µm, becomes Cellpose's width in pixels. With the width on Auto, Predict and Reconstruct give the same objects whatever the voxel size: Reconstruct works in voxels and never resamples the patch to cubic voxels. What the voxel size does change is every measurement in µm, µm² and µm³.

Step 3 takes the first of these it finds:

1. The size you set with **Set spacing…**. It always wins.
2. Step 1's size for the source the patch was cut from.
3. The size written in the patch file's header: an OME-TIFF's physical sizes, else ImageJ's Z spacing and the X and Y resolution, in the file's unit. It is read in the background when the patch is predicted or measured.
4. None: the row shows the amber "voxels". See *Problems*.

Step 3 looks again when it reads the folder, when you switch runs and when you come back to Step 3. The size belongs to the workspace, not to a run, and Step 4 shares it.

Step 1 ignores an X or Y size over 50 µm in a file's header. Such a size is almost always the dots per inch a figure was saved at, not a microscope's calibration: 72 dpi reads as about 353 µm per pixel. Step 3 does not apply this check to a size it reads from a patch file's own header, as for patches from **Use another folder…**. If a size looks far too large, use **Set spacing…**.

### Z assumed

If a file gives no Z step, the distance between slices, Step 1 fills one in. Such a size shows in amber, for example "Z assumed · 0.33 × 0.33 × 0.33 µm (from Step 1)". A wrong Z makes every volume wrong by the ratio of the true Z step to the assumed one, and stretches or squashes every shape along Z: confirm it before you measure.

Hover over the row for what to do: "The file gave no Z step. Z was filled in: the pixel size, or ImageJ's default depth of 1 unit. If that is right, press Enter in Step 1's Z field to confirm it. If your slices are further apart, type the Z step there, or use Set spacing…."

### Features out of date

Features measured at another voxel size go out of date. Volumes, surfaces and lengths are computed in µm from the voxel size, so they are wrong at the new size, not merely old. The row then ends in amber, for example `· measured at 1.00 × 0.25 × 0.25 µm`, here and in **Curation**. Extract them again to update them.

Features measured in voxels have no µm size to compare with, so they show no amber tail. **Set spacing…** still lists them, and the notice says the spacing changed *from voxel units*.

### Set spacing…

Set spacing… gives a patch the voxel size you type, and it always wins.

Pick **Set spacing…** in the row's **⋯** menu, or right-click the row. For several patches, highlight their rows first with **Ctrl+click** or **Shift+click**. The window asks for Z, Y and X in µm. **OK** gives every highlighted patch that size, marked *set by you*.

If any of them have measured features, Step 3 asks first: "Changing this makes the measured features of P1.tif out of date. Extract them again to update them." They keep their old numbers until you extract them again.

While Predict or Reconstruct runs, the item is grey, and the line under the list says "Locked while Predict or Reconstruct runs; set it when the run ends."

## The picture

The picture shows which patch a row is.

It is the middle slice of the raw patch image. Once the patch is reconstructed in this run, its objects are drawn over it as soft fills with thin outlines.

| Channels in the file | Colours |
|---|---|
| One | Inferno: dark purple through orange to pale yellow |
| Two | Channel 0 magenta, channel 1 green |
| Three or more | A third channel adds blue; later ones are not drawn |

By EpiCycle's convention, channel 0 holds the nuclei and channel 1 the membrane. So nuclei look magenta and outlines green. The colour follows the channel's place in the file, not what it holds. Each channel is stretched on its own, from its 1st percentile (black) to its 99th (full colour).

**Channel numbers.** Session counts the file's channels from 0; the channel drop-downs in Settings count from 1. See [Two ways of counting channels](step3_predict_reconstruct_settings.md#inference-settings-open).

Hover over the picture to read it in words: "The middle slice of the raw patch: channel 0 magenta, channel 1 green, a third channel blue; one channel in inferno, dark purple to yellow."

While it is being drawn, the row shows a dark square, and the tooltip says "The picture of this patch is being drawn."

When no picture can be drawn, the square stays and the tooltip says why. For example: "No picture: The patch file could not be read." or "No picture: The patch's axes do not fit the file."

## A patch whose file is gone

Forget clears away a patch whose file was deleted.

A deleted file's row stays until the folder is read again. It says in amber "The patch file is missing." Its **⋯** menu offers "Forget this patch…", and so does the Patches list of **Predict + Reconstruct**.

The window that opens lists what moves: this run's 3D objects, features, curation, prediction cache and refinement pairs (the [training pairs](step3_terms.md#training-pair) cut for Model Refinement). Press **Forget** and they move to the workspace's trash folder. You can put them back from there by hand. The snapshots, the training archive and other runs' files stay.

While a job runs in Step 3, Forget is grey. If the patch has unsaved curation, Forget asks about it first.

## Pipeline status

Pipeline status counts the patches of the active run.

Under the "Pipeline status" title, each status has its count. The counts follow the run you are in, as the line under the title says: "Patch counts in this run." Then come *Last activity* and *Resume*, a link to the patch you were curating.

While a prediction or reconstruction runs, the rows dim. You can still click them and view with the eye. Only **Set spacing…** is refused.

## Under the hood

Where Step 3 keeps what it draws and reads.

- The voxel sizes live in `patch_spacing.json` at the top of the project folder. Step 4 reads and writes it too.
- Step 3 never opens a patch file just to fill a row. The size written in a file is read in the background, at Predict or Extract.
- The pictures are kept in `artifacts/step3/thumbs`, one small PNG per patch, shared by every run. Deleting the folder is safe: they are drawn again.
- A picture is redrawn when its file changes. One that failed is not tried again this session unless the file changes.
- Forget moves files to `artifacts/step3/.trash` in the workspace.
- While Step 3 opens a folder in an older layout it writes nothing into it; its pictures go to a temporary folder meanwhile.

## Messages

What each Session refusal and warning means.

| When you see it | What it means | What to do |
|---|---|---|
| "Your edits could not be saved, so nothing was changed. Close any program that has the file open, then try again." In the status lines and the log. | The save before a move failed, so nothing moved. Moves that save first: a patch, run or folder change, a layout conversion in **Manage**, leaving Step 3 and closing napari. | Close the program holding the file, or free disk space. Try again. |
| "Accept or reject the open edit first." | A Reshape, Refine, Add, interpolation or merge result still waits for Accept or Reject in the 3D annotator. Step 3 will not leave the patch. | Accept or reject it in the annotator. |
| "Edits for P1.tif were not written: they belong to another patch than the one in view. Open P1.tif to save them, or discard them." Under the QC plot. | The edits on screen belong to P1.tif, not to the patch a save would name. Nothing was written. | Open P1.tif and save, or discard. |
| "A job is running in Step 3. Change the folder when it has finished." | **Browse** or **Use another folder…** was pressed during a job. | Wait for the job. |
| "The 3D Curation Annotator is open. Changing the folder closes it. Work you saved stays where it is." | A question before a folder change. | Press **Change folder**, or cancel. |
| "Locked while Predict or Reconstruct runs; set it when the run ends." | **Set spacing…** waits for the run. | Set it when the run ends. |
| "Save or discard this patch’s curation first." In the **Predict + Reconstruct** status line. | Forget asked about unsaved curation. You cancelled, or the save failed. | Save or discard, then Forget again. |

## Problems

What to check when a row or a close looks wrong.

### A row says voxels in amber

The patch has no voxel size. Hover over the row to read why: "Step 1's patch files carry no voxel size of their own. Set it on the source in Step 1, or here with Set spacing…."

Until then its measurements are in voxels, unless QC Features' **Settings...** in **Curation** has a fallback size. Features in voxels and in µm do not compare, so give every patch its size before you compare or pool patches. Step 3 looks for a size set in Step 1 when it reads the folder. It looks again when you switch runs or come back to Step 3.

### Features went out of date after Set spacing

The features were measured at the old voxel size, or in voxels. They keep their old numbers. Press **Extract** in **Curation** to measure them again.

### The window will not close

Closing napari asks about unsaved tier and object edits, as a patch switch does. Cancel keeps the window open, and so does a failed save. An open edit in the 3D annotator also keeps it open: accept or reject it, then close again.

## Related

The other Step 3 guides that use this patch list.

- [Patches](step3_predict_reconstruct_patch_state.md): tick patches, predict and reconstruct them.
- [Model](step3_predict_reconstruct_model_source.md): the run row and the two models.
- [Settings](step3_predict_reconstruct_settings.md): how the models run, and the cell width in µm.
- [Curate](step3_curation_curate.md): open a reconstructed patch and fix its objects.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
