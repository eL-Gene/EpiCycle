# Patches

<!-- quick card | the-buttons -->
**Predict, then reconstruct**

> Predict outlines your objects (cells, nuclei, whatever you segmented) on every slice. Reconstruct joins them into 3D objects to check and fix (curate).

1. Tick the patches in Patches. **Tick all unprocessed** ticks every one not yet predicted.
2. Press **Predict Selected**. The two models outline each slice in all three views; the row's word becomes predicted.
3. Click the row's eye to check the prediction.
4. Press **Reconstruct Selected**. The 2D outlines join into 3D objects; the row's word becomes reconstructed.
5. Click a row and press **View** to see its 3D objects. Fix them in Curation.

Tip: Accepted and finalized patches are protected: you cannot tick them, and Predict skips any still ticked.

![Predict, check the eye, then Reconstruct: View shows the 3D objects.](media/pr-predict-reconstruct.gif 'rec:07acce7d')

Related: [Check a prediction](#the-prediction-window) · [Curate](step3_curation_curate.md) · [What a run is](step3_session.md)
<!-- /quick -->

<!-- quick card | the-prediction-window -->
**Check a prediction**

> See what the model saw and found before you reconstruct. A wrong channel shows here.

1. Click a predicted row's eye: the prediction window opens on **XY (top-down)**.
2. **What the model saw**: its channels, each in its drop-down's colour (1 red, 2 green).
3. **Object probability**: how sure the model is a voxel is inside an object. One bright blob per object is good.
4. **Flows**: each voxel's direction to its object's centre, as colour. Look for one tidy swirl per object.
5. Move the slider. **All three** shows the three views crossing: scroll to their corner.

Tip: A smear? Change **Channel to segment** in Settings and predict again. Reconstructed row? Right-click it for **Show prediction…**.

![Open the eye, move the slider, press All three.](media/pr-prediction-window.gif 'rec:e9cd52dc')

Related: [Predict, then reconstruct](#the-buttons) · [Pick the channels](step3_predict_reconstruct_settings.md#inference-settings-open)
<!-- /quick -->


## How it works

The patch list holds the patches Step 3 runs on.

It sits in the left column of **Predict + Reconstruct**, under **Model**. It lists your workspace's patches: the 3D crops Step 1 cut from your image stack.

The line under its title says "Ticked patches are the ones Predict and Reconstruct run on." Selected, on the buttons, means ticked.

**Predict Selected** runs Cellpose on every slice from three directions: top-down (XY) and two sides (XZ, YZ). It uses the two models picked under **Model**: one for the top-down slices, one for the side slices. For each pixel it returns a [cell probability](step3_terms.md#cell-probability) for your objects (cells, nuclei, whatever you segmented) and [flows](step3_terms.md#flows), not outlines.

**Reconstruct Selected** joins the three directions into 3D objects, from those two outputs: the reconstruction. [Settings](step3_predict_reconstruct_settings.md#all-settings) describes each step.

Each row's status word moves on after each step: unprocessed, predicted, reconstructed, curating, accepted, finalized. A finalized patch is curated, protected and kept as training data.

A run keeps its own predictions, reconstructions and curation, apart from other runs. It uses one pair of models at a time; **Change…** swaps them within the run (see [Session](step3_session.md)). Each run keeps its own status words and ticks.

Quoted sentences (in straight double quotes) are exactly what the page says.

## The buttons

The two buttons under the list run the ticked patches.

**Predict Selected** predicts them in 2D; **Reconstruct Selected** then builds them in 3D.

1. Tick the patches in the patch list. **Tick all unprocessed**, under the list, ticks every patch not yet predicted.
2. Press **Predict Selected**. The row's status word becomes predicted.
3. Click the eye at the right of the row: it opens the prediction, or shows the 3D objects once built. Check the prediction (see [The prediction window](#the-prediction-window)).
4. Press **Reconstruct Selected**. The status word becomes reconstructed.
5. Click the row, then press **View**. The reconstruction shows over the patch's image in the viewer.

**Cancel** stops a Predict after its current slice, and a Reconstruct after its current patch.

**Check the result.** Two lines under the list count what the buttons will run on, for example "Predict: 3 ticked" and "Reconstruct: 2 ready of 3 ticked".

**If it goes wrong.** A grey button has its reason on the status line under the buttons: see [The status line under the buttons](#the-status-line-under-the-buttons).

### Predicting a patch again

If some ticked patches already have results, **Predict Selected** asks first and names each one. Predicting again replaces the prediction, and the status word goes back to predicted. The reconstruction and its curation stay until the next **Reconstruct Selected**, which asks first too.

## What a row shows

Each row shows one patch and how far it has come.

From left to right: a tick, a picture, the name and status word, the [axis order](#axis-order-per-patch), an eye. The picture shows the reconstruction over the patch once there is one.

Under the name, a line gives the patch's size and channel count, and its object count once reconstructed. The next line gives its voxel size: one voxel's depth, height and width. A patch with none shows the amber word "voxels" there.

| Status | Colour | Meaning |
|---|---|---|
| **unprocessed** | gray | Nothing has run on the patch yet. |
| **predicted** | blue | The 2D prediction exists. The patch is ready to reconstruct. |
| **reconstructed** | teal | The reconstruction exists. The patch is ready to curate. |
| **curating** | amber | You opened the patch in the 3D annotator and have not accepted it yet. |
| **accepted** | light green | You pressed **Accept Volume** in Curation. The patch is protected. |
| **finalized** | dark green | You pressed **Finalize Labels**. The patch is training data for Model Refinement, and protected. |

The **eye**, at the right of the row:

- on a predicted row, it opens the prediction window;
- on a reconstructed, curating, accepted or finalized row, it shows the reconstruction, as **View** does;
- on an unprocessed row, it is dimmed: there is nothing to show yet.

While a run goes, the eye still works. If a click is refused, the line under the list says why.

## Choosing the patches to run

Tick a row to add the patch. Clicking the row itself only highlights it, one row at a time: the highlighted patch is what **View** shows. **Ctrl+A** in the list ticks every patch that can be ticked; **Untick all**, under the list, clears every tick. Each run keeps its own ticks.

**Protected patches.** Accepted and finalized patches are protected from Predict and Reconstruct, so a new run cannot overwrite your curated objects. Their row says "protected", and they cannot be ticked.

To work on one again, open it in the 3D annotator with **Open 3D Curation Annotator**, in Curation. It goes back to curating and can be ticked again. **Reset to Predicted**, in Curation, also lifts the protection, but it deletes the reconstruction and its curation.

**Patches with curation.** A ticked patch that is being curated carries the chip "has curation". Running it again replaces that curation.

## The prediction window

The prediction window shows what the model saw and found.

Check it before you reconstruct: a wrong channel shows here.

1. Click the eye on a predicted row. On a reconstructed row, the eye shows the reconstruction instead: right-click the row and choose "Show prediction…".
2. The window opens on its "XY (top-down)" tab. Its title names the patch, for example "Prediction — b.tif".
3. Read the three pictures from left to right: "What the model saw", "Object probability" and "Flows".
4. Drag the slider under the pictures to move through the slices.
5. Open the "All three" tab to see the three directions cross at one point.

**Check the result.** The object probability shows one bright blob per object. In the flows, each object shows one full ring of colours around a single centre. Two centres in one object mean Reconstruct will likely split it in two; colours running smoothly across two objects, with no centre between them, mean it will likely join them.

**If it goes wrong.** A smear in the object probability suggests the wrong channel. Change **Channel to segment** in Settings and predict again.

**The line under the title.** It names the run, the model and the date, for example "Default · cyto3 (built-in) · predicted 2026-10-26 22:34". It ends with the voxel size the pictures are drawn to, for example "voxel 2 × 0.5 × 0.5 µm (z · y · x)".

Without a voxel size, the line ends with "voxel size not set: voxels drawn as cubes, no scale bar (Set spacing… in Session)". An older patch reads "Default · predicted before EpiCycle recorded its settings".

Hover over the line for the channels used, for example "channel to segment 1: red · helper 0: none". For a one-channel patch, the tooltip says "one-channel image · ran as 0: gray".

**The tabs.** They are the three directions, "XY (top-down)", "XZ (side)" and "YZ (side)", and "All three", where amber crosshairs mark where they cross. The All three tab's empty corner says where, for example "z 40 · y 128 · x 128".

Every picture is drawn to the patch's voxel size, so thick slices look as deep as they are. Each picture has a scale bar at its bottom-left, usually "20 µm".

"What the model saw" is the patch as Cellpose received it. Each channel is drawn in the colour its channel drop-down names: 1 red, 2 green, 3 blue. Chips under it name the channels; the key's tooltip gives their roles, for example "2: green (segment) + 1: red (helper)".

In What the model saw, a one-channel patch is grey, with the chip "only channel". With 0: gray, the chips read "all channels" and "averaged". With no record, they say "not recorded: showing channel 1".

The line under the picture: "Brightness is stretched over the whole patch; Cellpose stretches each slice on its own." So a dim slice looks dim here but not to the model, which maps each slice's 1st percentile to 0 and its 99th to 1.

"Object probability" shows how likely each voxel is to lie inside an object, from dark to bright. The bar under it runs from "background" to "object".

The bar's numbers are Cellpose's raw score, "Cellpose cellprob, in logits": 0 is even odds, 6 almost surely inside an object, −6 almost surely outside. (In probabilities, 6 is 0.998 and −6 is 0.002.) The amber mark at 0 is the "cut-off", Cellpose's own cut for its 2D masks.

Reconstruct does not use that cut. It joins the three views first and sets its own threshold on the joined map (see [Combine the probabilities](step3_predict_reconstruct_settings.md#combine-the-probabilities)), so a voxel a little below 0 in one view can still end inside an object.

The line under the picture: "One bright blob per object is good; a smear suggests the wrong channel."

"Flows" are Cellpose's arrows: each voxel points towards the centre of its object. The key reads "Flow direction (hue) and strength (brightness)": colour gives the direction, brightness the strength.

On a wide window, a second colour wheel shows one good object: "A well-predicted object: one full ring of colours around its centre." The line under the picture: "Each object should show one tidy swirl of colours."

The window closes by itself when you change folder, run or workspace, leave Step 3, or predict the patch again.

## The status line under the buttons

This line says why a button is grey.

The status line sits under the buttons and their progress bar. When a button is grey, it gives the first reason that applies, checked in this order:

1. "Pick a model first." One of the two models is missing: pick it under **Model**.
2. "Pick the channel to segment." **Channel to segment** in Settings is empty, and a ticked patch that can run has more than one channel.
3. "Tick a patch to run." Nothing is ticked.
4. "Every ticked patch is protected." Only accepted or finalized patches are ticked.

When Predict can run, the line reads "Ready · 2 ticked". While none of the ticked patches is predicted, it adds "Predict the ticked patches first.", and Reconstruct stays grey.

During a run, the line follows it: patch, direction, time left. A run where some patches failed ends on an amber line; one where none succeeded, on a red one.

**While something runs.** An amber line at the top of **Predict + Reconstruct** says what, for example "Predicting — Cancel stops it after the current slice. The run, the ticks, the model and the settings are locked."

While it runs, **Cancel** and **View** stay live, and the line under the list says "You can still click rows and use View on finished patches."

While an edit waits in the annotator, the amber line says where to finish it, for example "A refine step is staged in the annotator — Accept or Discard it there."

## Which model made a patch

A chip on each predicted row names its model.

Once a patch is predicted, the chip names the top-down model that predicted it, for example "made by cyto3".

An amber border means another model is now chosen under **Model**: predicting again would give a different result. The chip then reads, for example, "made by nuclei — not the active model".

A patch predicted before October 2026 reads "made by: unknown (predicted before 2026-10)". Once the patch is reconstructed, the chip names the model behind the reconstruction.

Right-click the row and choose "Model details…" for everything recorded about the model. The window, titled for example "The model that made b.tif", has one subsection per model: "Lateral model (XY)" and "Axial model (XZ, YZ)". Each lists the model's name, type, file, origin and training channels.

Type notes in the **Notes** field and press "Save notes"; the window says "Notes saved." The notes stay with the patch's prediction and its reconstruction. While Predict or Reconstruct runs, they can be read but not saved.

## A patch whose file is gone

A deleted patch file leaves its row dimmed.

The row stays, with the amber line "The patch file is missing." It cannot be ticked. To clear it, right-click the row and choose "Forget this patch…": see [Forget a missing patch](step3_session.md#a-patch-whose-file-is-gone) in Session's guide.

## Axis order (per patch)

Each row shows its patch's axis order.

The axis order is the layout of the image file. EpiCycle reads it from each file's own axes tag, written by ImageJ, Fiji or an OME-TIFF writer, so a folder that mixes layouts works. A file without one is read by its shape: the shorter of the first two axes is taken as the channels.

| Shown | Meaning |
|---|---|
| **CZYX** | A 4D stack, channels first (channel, depth, height, width). EpiCycle's own extracted patches use this layout. |
| **ZCYX** | A 4D stack, depth first (depth, channel, height, width). Some microscopes and exports write this. |
| **ZYX** | A 3D stack with one channel (depth, height, width). |

If an axis order looks wrong, the TIFF file may be damaged or oddly saved. The guess by shape fails on a stack with fewer slices than channels. A wrong order swaps channels and depth, so every prediction on that patch is wrong. Step 3 has no switch for it: save the file again with its axes written (in Fiji, as an ImageJ TIFF with channels and slices set), or extract the patch again in Step 1.

## The refinement loop

Predict, curate, train: each round needs less fixing.

1. Predict and reconstruct your patches, then curate and finalize a few in Curation.
2. Train a refined model in Model Refinement, from the finalized patches.
3. Predict again with the refined model on the patches still at reconstructed.
4. Curate those, finalize them and train again. Repeat.

## Controls

This table lists every control and its tooltip.

| Control | What it does |
|---|---|
| The patch list | "Tick the patches to run on; Ctrl+A ticks every patch that can be ticked. Click a row to highlight it for View. Its eye shows what the patch has so far; right-click a row for its prediction and model details." |
| **Tick all unprocessed** | "Ticks every patch that has not been predicted yet." |
| **Untick all** | "Clears every tick in the list." |
| The made-by chip | "The model that predicted this patch. An amber border means it is not the model now active above. Right-click for the model details." |
| The eye, on a predicted row | "Shows what the model saw and predicted for this patch." |
| The eye, on a reconstructed row | "Shows this patch’s labels in the viewer." |
| **Predict Selected** | "Runs the 2D model on every slice of the ticked patches in all three views and saves the cell probability and flows. Accepted and finalized patches are skipped." |
| **Reconstruct Selected** | "Joins the slices' probability maps and flows into 3D objects (u-Segment3D). A patch must be predicted first." |
| **Cancel** | "Stops a Predict after the slice it is working on, and a Reconstruct after the patch it is working on." |
| **View** | "Shows the highlighted patch’s 3D labels over its image in the viewer." |

## Messages

This table explains the lines Patches and its windows show.

Each row gives the line, what it means and what to do.

| When you see it | What it means | What to do |
|---|---|---|
| "Nothing to show yet — predict it first." on the status line under the buttons | The patch has no prediction yet. | Press **Predict Selected**. |
| "No voxel size — cell width falls back to pixels." in amber under the cell width box | The width is a number, not Auto, and a ticked patch has no voxel size, so that patch runs it as pixels. | Set the patch's voxel size with **Set spacing…** in Session, or set the width to Auto. |
| "1 protected (finalized) is skipped" at the foot of the list | A ticked patch is accepted or finalized, so Predict and Reconstruct leave it out. | Nothing: the run goes on without it. |
| "b.tif is being predicted. Wait for it to finish." on the line under the list | Predict is still working on the patch. | Wait for Predict. |
| "The prediction of b.tif is no longer on disk." on the line under the list | The prediction files were removed. | Predict the patch again. |
| "This patch is too large to show its prediction here: 200 × 1024 × 1024 voxels. The window shows up to 200 million." on the line under the list | The patch is over the window's size limit. | — |
| "Too large for All three: 200 × 1024 × 1024 voxels, over its 60 million limit. Use the XY, XZ or YZ tab." in the All three tab | All three has a smaller limit than one view. | — |
| "The patch has changed since it was predicted, so only the prediction is shown." in the prediction window | The patch's size or channels no longer match its prediction. | Predict the patch again. |
| "Could not read this prediction's files." in the prediction window | A file of the prediction cannot be opened. | Hover over a picture to read why. |
| "No model was recorded for this patch: it was predicted before 2026-10. Notes saved here are kept with it." in the model details window | Older predictions did not record their model. | — |
| "Notes cannot be saved while Predict or Reconstruct runs; they can be read." in the model details window | The notes are read-only while a job runs. | Save the notes after the run. |
| "The patch file is missing." on a missing row, here and in Curation | The patch file was moved or deleted. | Put the file back, or forget the patch. |
| "Wait for the running work to finish first." after "Forget this patch…" | A job is running. | Wait for the running job. |
| "Save or discard this patch’s curation first." after "Forget this patch…" | The patch has unsaved curation. | Save or discard the patch's edits in Curation. |

## Problems

Check these when a patch will not run, tick or show.

### Predict Selected is grey

Read the status line under the buttons: see [The status line under the buttons](#the-status-line-under-the-buttons).

### A patch cannot be ticked

It is accepted or finalized, so it is protected, or its file is missing. See Protected patches, under [Choosing the patches to run](#choosing-the-patches-to-run).

### The prediction window does not open

Predict is still working on the patch, its prediction is gone, or the patch is too large. The line under the list says which; see Messages above.

### The chip has an amber border

The patch was predicted with another model than the one now chosen under **Model**.

### A patch's status seems stuck

Predict or Reconstruct may have failed on it, leaving it at the stage before. Predicting a patch again first clears its old prediction, so a failed Predict leaves it at unprocessed. Run it again, and read the error in the Diagnostics section of the Step 3 panel.

### A patch is missing from the list

Step 3 reads the .tif, .tiff and .npy files directly in its folder, not in subfolders. With no folder picked, that folder holds the patches Step 1 extracted; the faint line beside **Use another folder…**, in Session, names it. If the log says *Set a stack directory first* (the folder of patches), press **Use another folder…** to pick one.

## Related

These guides sit next to this one.

- [Model](step3_predict_reconstruct_model_source.md): the two models Predict Selected runs.
- [Settings](step3_predict_reconstruct_settings.md): how they run, in the right column above the buttons.
- [Curate](step3_curation_curate.md): what to do once a patch is reconstructed.
- [Patch Selection](step3_model_refinement_patch_selection.md): Model Refinement works on finalized patches only.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
