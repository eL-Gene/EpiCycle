# Settings

<!-- quick card | inference-settings-open -->
**Pick the channels**

> Tell the models which channel to read. A wrong channel spoils your objects (cells, nuclei, whatever you segmented).

1. The channel drop-downs count channels as Cellpose does: 1 is the first, 2 the second.
2. In **Channel to segment**, pick the outline stain for a cell model, or the nuclear stain for nuclei.
3. For cells, set **Helper channel** to the nuclear stain, or leave 0: none. 0: gray averages all.
4. Tick a patch, press **Predict Selected**.
5. The row's eye then shows **What the model saw**. Wrong channel? Change it and predict again.

Tip: A Step 2 or Model Refinement model fills both drop-downs itself. A one-channel patch is read as 0: gray.

![Pick both channels, predict: the eye shows what the model saw.](media/pr-pick-channels.gif 'rec:abd6dcbb')

Related: [Check a prediction](step3_predict_reconstruct_patch_state.md#the-prediction-window) · [Start from](#start-from)
<!-- /quick -->

<!-- quick card | start-from -->
**Start from a standard set**

> Start from ready values instead of setting each one by hand. Most patches need no change here.

1. Open **Start from** and pick **EpiCycle defaults**: EpiCycle's standard values.
2. Or pick **This run’s last reconstruction** to reuse this run's last 3D build settings.
3. **Typical cell width** is in µm, so it needs the voxel size set in Session. Auto uses the cell size the model learned.
4. Change any setting by hand and **Start from** reads **Custom**. Each run keeps its choice and its channels.
5. If you are not sure, leave **Advanced** closed. Hover over any setting to read its help line.

Tip: The top settings shape Predict's 2D outlines. **Advanced** shapes how **Reconstruct Selected** joins them into 3D objects.

Related: [Pick the channels](#inference-settings-open) · [What a run is](step3_session.md)
<!-- /quick -->


## How it works

**Settings** is the right column of **Predict + Reconstruct**, above its four buttons. Its settings apply to every ticked patch.

**Predict Selected** runs Cellpose on every slice from three directions: top-down (XY) and two sides (XZ, YZ). For each pixel it returns a [cell probability](step3_terms.md#cell-probability), how likely the pixel is inside one of your objects (cells, nuclei, whatever you segmented), and [flows](step3_terms.md#flows), arrows towards that object's centre.

**Reconstruct Selected** joins the three directions into 3D objects, from those two outputs only: the reconstruction, built by [u-Segment3D](step3_terms.md#u-segment3d-reconstruction).

The settings at the top shape Predict; **Advanced**, closed at first, shapes Reconstruct. Each group under [All settings](#all-settings) ends with a short note on its method and units.

Each run keeps its own settings. A run keeps its own predictions, reconstructions and curation, apart from other runs. It uses one pair of models at a time; **Change…** swaps them within the run (see [Session](step3_session.md)).

You can leave every setting as it is. Hover over a setting to read its help line; the tables below quote them all.

Quoted sentences (in straight double quotes) are exactly what the page says.

## Start from

Use **Start from**, the list at the top of the column, to fill every setting at once. Most patches need nothing more.

1. Open **Start from**.
2. Pick "EpiCycle defaults" for EpiCycle's standard values. A new run starts there.
3. Or pick "This run’s last reconstruction" to reuse the settings of this run's newest reconstruction. It is listed once this run has reconstructed a patch.
4. Or pick "u-Segment3D defaults (without its flow filter)" for u-Segment3D's own standard values.
5. Change any setting by hand if you need to. The list then reads "Custom".

The line under the Settings title says which starts are offered: "Start from this run’s last reconstruction, or from a standard set." Before this run has reconstructed a patch, it reads "Start from a standard set, then change what you need; any change makes it Custom."

**Remove specks and nuclei.** For Cellpose's built-in nuclei model, "EpiCycle defaults" sets **Remove specks smaller than** to 100 voxels. Every other model keeps 10,000. This clean-up acts on the joined foreground, before it is cut into objects. Each separate nucleus is a small piece of that foreground. At 10,000 voxels, most nuclei would be deleted.

In µm, at a voxel size of 1 × 0.33 × 0.33 µm: 10,000 voxels is about 1,090 µm³, a ball about 13 µm across. A nucleus 7 µm across is about 1,650 voxels.

**An old reconstruction.** A reconstruction from October 2026 on gives back every setting, its two channels included. An older one gives back only part. A grey line under **Start from** then says "Settings that run did not record are EpiCycle’s defaults."

**What a run remembers.** Each run keeps its **Start from** choice, its two channels and its **Remove specks smaller than**. Switching runs fills in that run's set again. A run left on "Custom" keeps the values on screen.

## Inference settings (open)

Pick the channels here, in the open group at the top of the column.

1. In **Channel to segment**, pick the channel that shows what the model finds. That is the membrane stain for a cell model, the nuclear stain for a nuclei model.
2. For a cell model, set **Helper channel** to the nuclear stain. Otherwise leave it at 0: none.
3. Tick a patch in the patch list, in the left column, and press **Predict Selected**.
4. Click the eye at the right of the patch's row. The prediction window opens.

The two drop-downs hold Cellpose's channel codes, not your layer names. 1 is the patch's first channel, 2 the second, 3 the third. 0: gray averages every channel into one image. On a patch with several channels, 0: gray mixes a nuclear stain with the membrane. Pick the stain's own number.

**Two ways of counting channels.** These codes count from 1; Session's pictures count the file's channels from 0. With EpiCycle's usual layout, nuclei in channel 0 and membrane in channel 1, a cell model segments 2: green with the helper 1: red. That is [2, 1], Model Refinement's default.

A new run on a Step 2 or Step 3 model fills both drop-downs with that model's training channels. A Cellpose built-in model does not say which channel it reads. **Channel to segment** then starts empty, showing "pick a channel" in grey.

A patch with only one channel is read as 0: gray, whatever the drop-downs say. They keep your choice for the other patches.

**Check the result.** The window's first picture shows what the model saw, each channel in the colour its drop-down names.

**If it goes wrong.** A smear in the middle picture, Object probability, suggests the wrong channel. Change **Channel to segment** and predict again.

## Cell width and the voxel size

**Typical cell width** is in µm; Cellpose calls it the diameter. Cellpose resizes each slice so an object this wide matches the size its network was trained at: 30 pixels for a cell model, 17 for the nuclei model. Objects far from that size tend to come out split or merged.

On Auto, Step 3 gives Cellpose no width, and Cellpose does not estimate one. With **Rescale** ticked, the default, each slice goes in at its own size. Unticked, Cellpose assumes your objects are as wide in pixels as the ones the model was trained on; for cyto3 and nuclei that changes nothing.

**From µm to pixels.** The width is divided by the mean of the patch's Y and X voxel size, then rounded. That is the voxel size on the patch's row in Session's patch list; a patch without one uses the voxel size typed in QC Settings (in Curation), if any. This is the only way the voxel size reaches the segmentation.

The same pixel number goes to all three directions, so side slices keep the patch's [anisotropy](step3_terms.md#anisotropy). With a Z step three times the pixel size, a round cell 24 pixels wide spans about 8 slices. That is one reason side slices have a [model](step3_predict_reconstruct_model_source.md#the-two-models) of their own.

A grey line under the field shows the result, for example "≈ 24 pixels at 0.33 µm per pixel". It shows the patch you clicked, or else the first ticked patch with a voxel size.

A patch with no voxel size at all is predicted with your number taken as pixels. While the width is not Auto, an amber line under the field warns of it. Give the patch its size with **Set spacing…** in Session.

## All settings

Each setting in **Advanced** shows a plain name, with the program's own name in small grey letters under it. If you are not sure, leave **Advanced** closed.

### The open group

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Start from** | "Fill the settings below in one go: EpiCycle’s defaults, u-Segment3D’s defaults, or this run’s last reconstruction. You can still change any of them; the list then says Custom." | "EpiCycle defaults" | To reuse "This run’s last reconstruction" |
| **Channel to segment** | "The channel that shows what this model finds: cell outlines for a cell model, nuclei for a nuclei model. As Cellpose’s code: 0 gray (all channels averaged), 1 red, 2 green, 3 blue." | The model's training channel; empty for a built-in model | When the prediction window shows the wrong stain |
| **Helper channel** | "An optional second channel that helps a cell model tell touching cells apart, usually the nuclei; 0 means none. A nuclei model needs none. With Channel to segment on 0: gray, this drop-down is not used." | The model's training helper; 0: none for a built-in model | For a cell model on a patch with a nuclear stain |
| **Typical cell width** | "About how wide one cell is, in micrometres; the model looks for cells near this size." | Auto | When your objects are far from the size the model was trained on |
| **Batch size (slices at once)** | "How many 224 × 224 tiles go to the graphics card together. This version does not pass it on yet, so changing it has no effect." | 128 | Not used by Step 3's Predict today: see below |
| **Even out brightness** | "Stretch each slice’s brightness before the model sees it." | On | Keep it on |
| **Rescale** | "Used only when no cell width is set. Ticked: the image goes to the model at its own scale. Unticked: the model resizes it by its own trained cell size. The rule used is recorded with the result." | On | Only with the width on Auto |

**Batch size.** Cellpose cuts each slice into tiles of 224 × 224 pixels and sends them to the graphics card in batches. Step 3's Predict does not pass this field on: Cellpose sends 8 tiles at a time, whatever the field says.

**Even out brightness.** Cellpose rescales each slice, channel by channel, so its 1st percentile becomes 0 and its 99th becomes 1. Its models were trained on images scaled that way, so keep it on.

### Worth changing in Advanced

- **Smooth the cell maps**: tick it when objects step from slice to slice.
- **Blur across slices**: raise it when stripes show between slices.
- **Step fade**: raise it for long, thin objects.
- **Remove specks smaller than**: lower it when small objects, such as nuclei, go missing.
- **Skip the size limits**: untick it to drop objects outside the size range.

### Advanced: the two settings at the top

| Setting | What it does | Default |
|---|---|---|
| **How 2D becomes 3D** | "The way the three views are joined into 3D cells. Only Direct is offered." | Direct |
| **CPU cores** | "How many processor cores the flow-consistency check uses; nothing else reads it, and that check is off by default." | 6 |

**CPU cores** reaches only u-Segment3D's flow check, which EpiCycle leaves off, so by default it changes nothing. **Use several cores**, under Follow the flows, runs on every core but one; that is what can slow napari while it reconstructs. Seven closed groups follow, under **Joining slices into cells**.

### Smooth before joining

| Setting | What it does | Default |
|---|---|---|
| **Smooth the cell maps** | "Blur each view's cell-probability map before the views are joined, so cells do not step from slice to slice." | Off |
| **Smooth the flows** | "Blur each view's flows before the views are joined." | Off |
| **Blur across slices** | "How far the blur reaches across the slices of each view; higher removes stripes between slices." | 3.0 |
| **Blur within a slice** | "How far the blur reaches within a slice; keep it low to keep detail." | 1.0 |
| **Ignore flows below** | "Flows where the cell probability is below this are set to zero. Used only with Smooth the flows." | 0.20 |
| **Weigh flows by cell probability** | "Scale the smoothed flows by how likely each voxel is inside a cell. Used only with Smooth the flows." | On |

The blurs remove stripes between slices, since each view's slices were predicted one at a time. Both are Gaussian with σ in voxels: across slices along the direction each view was cut in, within a slice along the other two. **Ignore flows below** is a probability from 0 to 1.

### Follow the flows

| Setting | What it does | Default |
|---|---|---|
| **Step fade** | "How fast each step shrinks as voxels follow the flows; higher suits long, thin cells." | 0.001 |
| **Steps** | "How many steps each voxel takes along the flows." | 25 |
| **Momentum** | "How much of the previous step each step keeps (0 to 1). Rarely changed." | 0.98 |
| **Rescale the flows at each step** | "Set the flows back to unit length at every step." | On |
| **Use several cores** | "Cut the volume into pieces and follow the flows on several cores at once." | On |
| **Piece depth** | "The depth of the pieces the volume is cut into for several cores. Used only with Use several cores." | 128 |
| **Piece height** | "The height of those pieces. Used only with Use several cores." | 256 |
| **Piece width** | "The width of those pieces. Used only with Use several cores." | 256 |
| **Piece overlap** | "How much neighbouring pieces overlap, as a fraction. Used only with Use several cores." | 0.25 |

Each mask voxel moves along the flows, at most one voxel per step, until an object's voxels gather at its centre. 25 **Steps** reach the centre of an object about 50 voxels across; raise it for larger objects. **Momentum** mixes each step with the one before, and **Step fade** shortens step k by 1 / (1 + k × fade).

The pieces are in voxels, Z × Y × X; each keeps only the voxels that start at least half the overlap inside it (16 along Z at the defaults).

### Combine the probabilities

| Setting | What it does | Default |
|---|---|---|
| **Neighbourhood size** | "The width, in voxels, of the window the local variance is measured in when the three views' probabilities are joined into 3D." | 25 |
| **Balance between views** | "A small count added before pooling so no single view dominates; higher evens the views out more." | 0.50 |
| **Smooth the joined mask** | "Blur the joined 3D cell mask before it is cut." | 0.8 |
| **Threshold level** | "Which automatic cut level decides whether a voxel is a cell; 0 is the lowest, and it must be below Number of levels minus 1." | 1 |
| **Number of levels** | "How many bands the automatic threshold splits the probabilities into; there is one fewer level to choose from." | 3 |
| **Fixed cell threshold** | "Set the cell-or-not cut by hand, from 0 to 1. Auto uses the two levels above." | Auto |
| **Lowest cell threshold** | "The automatic cut never goes below this." | 0.00 |
| **Round the threshold down to 0.1** | "Round the automatic cut down to one decimal place." | On |

The three views' probabilities are averaged voxel by voxel, with less weight for a view that flickers there. A view's weight is 1 / (its variance in a cube **Neighbourhood size** voxels wide + **Balance between views**); at 0.50 the weights differ by at most 1.5×. The blurred result is the [probability map](step3_terms.md#probability-map).

The cut between object and background comes from the joined map itself: a multi-level [Otsu threshold](step3_terms.md#otsu-threshold) splits its values into **Number of levels** classes and cuts at boundary **Threshold level**, by default the upper of two. The cut is rounded down to one decimal (0.47 → 0.4) and kept at or above **Lowest cell threshold**.

**Clean the mask** (always run, as part of Reconstruct)

| Setting | What it does | Default |
|---|---|---|
| **Remove specks smaller than** | "Pieces of the 3D mask with fewer voxels than this are removed." Hover over the box for that size in µm³ at the patch's voxel size. | 10,000 voxels; 100 under "EpiCycle defaults" with Cellpose's built-in nuclei model |
| **Fill holes** | "Fill holes inside the 3D mask." | On |
| **Close gaps** | "Close small gaps in the mask; the number is the radius of the tool, in voxels." | 1 |
| **Grow the mask** | "Grow the mask outwards by this many voxels." | 1 |
| **Shrink the mask** | "Shrink the mask by this many voxels after the steps above." | 0 |

The steps run in this order: **Close gaps**, **Remove specks smaller than**, **Grow the mask**, **Fill holes**, **Shrink the mask**. Closing and growing use a ball of that radius, in voxels; for the specks, voxels that touch by a face or an edge are one piece.

### Combine the flows

| Setting | What it does | Default |
|---|---|---|
| **Neighbourhood size** | "The width, in voxels, of the window the local variance is measured in when the three views' flows are joined into 3D." | 25 |
| **Balance between views** | "A small count added before pooling so no single view dominates." | 0.50 |
| **Smooth the 2D flows first** | "Blur each view's flows before they are joined." | 1.5 |
| **Smooth the joined flows** | "Blur the 3D flows after they are joined. Not read by the installed u-Segment3D 0.1.1, so it has no effect." | 0.5 |

Each flow direction is seen by two views (X by XY and XZ, Y by XY and YZ, Z by XZ and YZ), and each pair is joined like the probabilities. The installed u-Segment3D blurs the Z pair by 1 voxel whatever **Smooth the 2D flows first** says, and it does not read **Smooth the joined flows**.

### Group into cells

| Setting | What it does | Default |
|---|---|---|
| **Smallest cluster** | "Drops clusters of this many voxels or fewer instead of making them into cells. Not read by the installed u-Segment3D 0.1.1, so it has no effect." | 5 voxels |
| **Density cut** | "Where points count as crowded: the average density plus this many spreads." | 0.0 |
| **Density blur** | "How much the point density is blurred before clusters are found." | 1.0 |

Voxels whose flows end at the same place become one object. The end points are counted and blurred (σ = **Density blur** voxels), and places denser than the mean plus **Density cut** standard deviations become centres; the mean is over the joined mask, or the whole volume with **Use several cores** off. The installed u-Segment3D does not read **Smallest cluster**, so it changes nothing.

### Size limits

| Setting | What it does | Default |
|---|---|---|
| **Skip the size limits** | "When ticked (the default), the final clean-up after the 3D build does not run, so the size limits below drop nothing. Untick it to apply them." | On |
| **Smallest cell** | "Cells with fewer voxels than this are dropped." | 200 voxels |
| **Largest cell** | "Cells with more voxels than this are dropped." | No limit |
| **Largest vs typical** | "With the tick below: a cell larger than the average size plus this many spreads is dropped." | 10.0 |
| **Drop cells far from the typical size** | "Drop cells much larger than the typical cell, by the rule above." | On |

With **Skip the size limits** unticked, the clean-up drops objects under **Smallest cell** or over **Largest cell**, keeps each object's largest connected piece, then drops objects larger than the mean object volume plus **Largest vs typical** standard deviations. Sizes are in voxels: at 1 × 0.33 × 0.33 µm, 200 voxels is about 22 µm³.

## Messages

The lines these settings show, what each one means and what to do.

| When you see it | What it means | What to do |
|---|---|---|
| "Pick the channel to segment." on the status line under the buttons | The run has no channel to segment yet. | Pick one in **Channel to segment**. |
| "A built-in model does not say which channel it reads. After creating the run, pick the channel to segment in Settings." in the New Run window, under its built-in models | A built-in model names no channel. | Pick the channel once the run exists. |
| "No voxel size — cell width falls back to pixels." in amber, under **Typical cell width** | The patch has no voxel size, so the width is read in pixels. | Give the patch a voxel size with **Set spacing…** in Session, or set the width to Auto. |
| "Wound_patch_5.tiff: one channel, runs as 0: gray." on the status line under the buttons | The patch has one channel only. | Nothing: the patch runs as gray on its own. |
| "nuclei.tif: Remove specks smaller than 10,000 voxels removed 100 % of what the model found (1,180,000 voxels)." in amber, and in the log | The clean-up deleted every object, or most of what the model found. | Lower **Remove specks smaller than**, then reconstruct again. |
| "Lower it in Advanced ▸ Clean the mask to keep smaller objects." after the line above | Small separate objects, such as nuclei, are under that size. | Lower the number in **Advanced**, then press **Reconstruct Selected**. |

## Problems

What to check when a prediction or a reconstruction does not come out as expected.

### Predict Selected is grey

Read the status line under the buttons. If **Channel to segment** is empty, pick the channel that holds your stain. For the other reasons, see [the status line](step3_predict_reconstruct_patch_state.md#the-status-line-under-the-buttons) in the Patches guide.

### The prediction looks like a smear

The model probably read the wrong channel. Change **Channel to segment** and predict again.

### Reconstruct found nothing, or far fewer objects than the model showed

The patch reads 0 labels, or the status line names **Remove specks smaller than**. That clean-up deletes every separate piece of the 3D mask under its size. At 10,000 voxels, small separate objects such as nuclei all go. Lower it in **Advanced**, under Clean the mask, and reconstruct again. Hover over the box to see the size in µm³ at your patch's voxel size.

### Predict stops with “CUDA out of memory”

The graphics card ran out of memory. **Batch size (slices at once)** does not reach Step 3's Predict, so lowering it does not help. Close other programs that use the graphics card, such as a second napari window, and predict again.

### The size limits drop nothing

**Skip the size limits** is ticked by default. Untick it to apply the limits.

### The list says Custom though nothing changed

The run was made before the choice was remembered. Pick a set in **Start from** once; the run keeps it from then on.

### The channels changed with another model

The run has no saved channels and has not predicted yet. Its channel drop-downs follow its model until you change a channel or predict.

### Cellpose's flow and cellprob thresholds are missing

They only shape Cellpose's own 2D masks. Reconstruct never reads those masks: it reads the cell probability and the flows. Flows are Cellpose's arrows, pointing each voxel towards the centre of its object. A grey note under the Even out brightness and Rescale ticks says so: "Outline tolerance and cell confidence are not used by the 3D build, so they are not shown."

## Related

The guides next to this one, and the Step 4 section that shares its settings.

- [Patches](step3_predict_reconstruct_patch_state.md): the patch list, the buttons and the prediction window.
- [Model](step3_predict_reconstruct_model_source.md): the two models these settings run.
- [Session](step3_session.md): runs, and each patch's voxel size.
- [Segment](step4_segment.md): Step 4's Segment section uses the same settings and defaults.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
- Methods: Cellpose (Stringer et al., 2021); Cellpose 3 and its cyto3 model (Stringer and Pachitariu, 2025); u-Segment3D (Zhou et al., 2025); Otsu's threshold (Otsu, 1979).
