# Segment

<!-- quick card | model -->
**Pick the model**

> Choose the trained model every ticked stack runs with: yours from Step 2 or Step 3, a Cellpose built-in, or a file.

1. Press **Change…** on the model card. The window lists every Step 3 run's refined models, Step 2's models and Cellpose's.
2. Pick one and press **Use for re-prediction**.
3. **Active:** names it. One name in green is a model file; one in blue is a Cellpose built-in.
4. One name means both views carry the same name. Two names, in amber, mean they differ.
5. The dim line under it names the channels the model was trained on.

Tip: Every row's chip and channel warning follow the new model at once.

Related: [Model](#model) · [What the Active line tells you](#what-the-active-line-tells-you)
<!-- /quick -->

<!-- quick card | the-buttons -->
**Predict, then reconstruct**

> Run the model on every ticked stack, then join its 2D outlines into 3D cells.

1. Tick the stacks in the list. The line under it counts them and names any that run in voxels.
2. Press **Predict Selected**: the model outlines cells slice by slice in XY, XZ and YZ. This is the slow part.
3. Press **Reconstruct Selected**: the three views are joined into 3D cells.
4. **Cancel** stops after the stack being worked on. Finished stacks are kept.
5. Click a row and press **View** to see its result, even while other stacks run.

Tip: Reconstructing again replaces a stack's cells: the old ones and their measurements go to its trash folder, your marks set aside. Step 4 asks first when measured.

Related: [The buttons](#the-buttons) · [Read the made-by chip](#the-made-by-chips) · [Measure & tidy](step4_measure_tidy.md)
<!-- /quick -->

<!-- quick card | the-made-by-chips -->
**Read the made-by chip**

> Each row's chip names the model that made its result. It tells you whether that is the model now active.

1. Made by, then a model: the 3D cells were built from that model's 2D outlines.
2. 2D by, then a model: only the 2D predictions exist so far.
3. Amber, with not the active model: another model made it. A new Reconstruct would give different cells.
4. Amber, 2D made with other axes: the axis order changed in **Set spacing…**. Predict the stack again.
5. To bring a stack in line, press **Predict Selected**, then **Reconstruct Selected**.

Tip: An amber chip is not an error. Do not pool results from two models as one.

Related: [The made-by chips](#the-made-by-chips) · [Pick the model](#model)
<!-- /quick -->

<!-- quick card | start-from -->
**Fill the settings**

> Fill every setting from your Step 3 run, or from a standard set, in one go.

1. Open **Start from:** at the top of Settings.
2. Pick your Step 3 run to reuse what its latest reconstruction used.
3. Or pick **EpiCycle defaults**, or the u-Segment3D defaults.
4. Change any field by hand and the box reads **Custom**.
5. Then check the channels and the cell width under it.

Tip: The Step 3 run item appears only when the active Step 3 run has reconstructed something.

Related: [Start from](#start-from) · [Choose the channels and width](#inference-settings-open)
<!-- /quick -->

<!-- quick card | inference-settings-open -->
**Choose the channels and width**

> Tell the model which channel to read, and roughly how wide your cells are.

1. Set **Channel to segment**: the cell outlines for a cell model, the nuclear stain for a nuclei model.
2. Set **Helper channel**, usually the nuclei, or 0: none.
3. Leave **Typical cell width** on **Auto**: Cellpose gets no width, estimates none and resizes nothing.
4. Type the width in µm when this stack's pixel size differs from your training patches'. Each stack converts it with its own voxel size.
5. Keep **Even out brightness** and **Rescale** ticked, the defaults.

Tip: The channels count as Cellpose does: 0 is gray, every channel averaged; 1 is the first channel.

Related: [Inference settings](#inference-settings-open) · [Settings in Step 3](step3_predict_reconstruct_settings.md)
<!-- /quick -->

<!-- quick card | advanced-closed -->
**Leave Advanced alone**

> Advanced holds the 3D engine's own settings. Start from fills them, and most runs need no change.

1. Open **Advanced** to read a setting: hover over it for its help line.
2. **Skip the size limits** is ticked by default. **Remove specks smaller than** still drops pieces under 10,000 voxels.
3. Untick it to drop cells outside **Smallest cell** and **Largest cell**.
4. **Batch size (slices at once)** and **CPU cores** change nothing in Step 4 today.
5. **Smooth the joined flows** and **Smallest cluster** are not read by the installed u-Segment3D.

Tip: Step 3 builds cells with the same defaults. The same models give both steps the same cells.

Related: [Advanced](#advanced-closed) · [Settings that change nothing](#settings-that-change-nothing) · [Settings in Step 3](step3_predict_reconstruct_settings.md#all-settings)
<!-- /quick -->

Segment turns whole 3D stacks into your cells (or nuclei, if your model finds nuclei: Step 4 calls everything it segments a cell). It uses your trained model, in the same two passes as Step 3.

**Predict Selected** runs the model on every slice of a stack, in all three views (XY, XZ and YZ), and keeps the 2D outlines. **Reconstruct Selected** joins those 2D outlines into 3D cells.

You choose the model once, at the top, and every ticked stack runs with it. Each stack's row then says which model made its result. So you can always tell whether a result matches the model you have now.

## How Segment works

Segment runs your model on whole stacks, in two passes.

1. **Predict Selected** runs the [Cellpose 2D model](step3_terms.md#cellpose-2d-model) on one slice at a time, in XY, XZ and YZ. It keeps the [flows](step3_terms.md#flows) and the [cell probability](step3_terms.md#cell-probability) of each slice, on disk.
2. **Reconstruct Selected** joins the three views into 3D cells with [u-Segment3D](step3_terms.md#u-segment3d-reconstruction). It reads the 2D results already made and never runs the model again.

[What Predict does](#what-predict-does) and [What Reconstruct does](#what-reconstruct-does) take each pass step by step.

The section has two columns. The left column holds the model and the stacks. The right column holds the settings. Pinned at its foot are the four buttons, the bar and the status line.

The right column scrolls on its own, so opening Advanced never pushes the buttons out of sight. You can drag the divider between the two columns.

## The Segmentation row

The Segmentation row names the segmentation Segment works on.

At the top, across both columns, is **Segmentation:** with one entry per segmentation, for example "● cells  (5 of 6 stacks)": the dot marks the active one, and the count is how many of the listed stacks it has reconstructed. A stack can hold several segmentations, such as cells and nuclei. Each keeps its own model, settings and results; the stacks, the ticks and the voxel sizes are shared.

Pick another entry to make it the active one; the mouse wheel over the closed box scrolls the page and never picks. Measure & tidy shows the same segmentation, so picking another here also closes the stack open there (with the unsaved-edits question first, if any). New segmentations, renames and deletes are in Session's Segmentations block; the help line says so.

Its help line: "Segment and Measure & tidy show the same segmentation: picking another here also closes the stack open in Measure & tidy. Segmentations are made, renamed and deleted in Session."

## Model

The model card names the model every stack runs with.

Its line names what the active segmentation finds: "The model that finds the cells." For a nuclei segmentation: "The model that finds the nuclei."

**Active:** names the model in use, and **Change…** picks another. Change…'s help line: "Pick the model to run — your Step 2 and Step 3 models, Cellpose’s built-in ones, or a file."

**Change…** opens the same model window as Step 3. It lists:

- the refined models of **every** Step 3 run in this project, each named with its run;
- the models trained in Step 2;
- Cellpose's built-in models (cyto3 and nuclei);
- a model file anywhere on disk: **Browse…** for each view, then **Apply external paths**.

Pick one and press **Use for re-prediction**. The card, every row's chip and every row's channel warning update at once.

In the list, **Created** is in your computer's local time; *not recorded* means the model's files hold no such fact, and a dash means the column does not apply (Step 4 does not read a model's Init). **Copy path** puts the selected model's full path on the clipboard.

### What the Active line tells you

The Active line's colour says what kind of model it is.

- **One name in green:** the lateral (XY) and the axial (XZ, YZ) sides carry the same name. A refined Step 3 bundle shows its lateral and axial pair this way, as one green name.
- **One name in blue:** a Cellpose built-in model.
- **Two names in amber:** the two sides carry different names, for example models from two different bundles.
- "(no model loaded — click Change… to pick)" in grey: no model yet. Predict is grey until you pick one.
- "The active model’s files are missing. Pick it again with Change…" in amber. The model files were deleted or moved, for example with a deleted Step 3 run. Predict is grey until you pick a model whose files exist.

Under it, a dim line names the channels the model learned, for example "Trained on segment 2: green, helper 1: red.", the same words as the Model card in Step 3.

Each channel is named the way the channel boxes below name it, so with a stack shown it reads its layer names, for example segment 2: Membrane, helper 1: DAPI.

A model trained with gray, every channel averaged into one image, reads "Trained on one grayscale image (all channels averaged)." If the model does not say, the line reads "The channels this model was trained on are not recorded."

## Stacks

The stack list is Session's list, with the same ticks.

Its line: "Ticked stacks are the ones Predict and Reconstruct run on — the same ticks as in Session."

Tick a stack here and it is ticked there too. Predict Selected and Reconstruct Selected act on the **ticked** stacks, not on the highlighted row.

### What a row shows

Each row shows a stack's stage, size, units and model.

- at the left, the tick (centred on the row, filled with green when ticked) and a small picture (80 px) of the stack's middle slice, with its 3D cells over it once it has them;
- line 1: the status icon in its colour, and the name;
- line 2: the status word with its dots (see [Status words and colours](step4_session.md#status-words-and-colours)), then at the right the axis order and an eye ("Show or hide this stack in the viewer.");
- line 3, dim: the size and channels, for example 212×1024×1024 · 2 ch, plus the cell count once reconstructed;
- line 4, mono: the voxel size and where it came from, or the amber word "voxels" when the stack has none;
- then a chip naming the model that made the result, or an amber warning.

### The “made by” chips

Each row's chip names the model that made its result.

The chip's help line: "The model that made this stack’s result; amber when it is not the model now active, so a new Reconstruct would not match it."

- "made by wound-v2 · run A": the 3D cells were built from this model's 2D outlines.
- "2D by wound-v2 · run A": only the 2D predictions exist so far, made by this model.
- "made by cyto3 — not the active model" (amber): a different model made the 3D cells. That is not an error. But a new Reconstruct would give different cells, so do not compare the two as one.
- "2D by cyto3 — not the active model" (amber): the same, for the 2D predictions. Predict the stack again before you reconstruct it.
- "made before models were recorded" and "2D made before models were recorded": the result is older than this version of EpiCycle, which did not record the model.
- "2D made with other axes: Predict again" (amber): you changed the stack's axis order in Set spacing… after it was predicted. Reconstruct refuses it until you predict it again.

### Warnings on a row

An amber line says why a stack cannot run, or what to know first.

- "Channels don’t fit this model: it needs 2, this stack has 1." The stack cannot run with the active model. Its tick and name are grey.
- "No voxel size — runs in voxels." The stack runs, but its cell width and every later number are in voxels. See *Inference settings* and the Session guide.
- "Another stack already has this name." Only one of the two files can be used. This one cannot be ticked.
- "The stack file changed since it was predicted." Reconstruct refuses the stack until you predict it again.
- "The last Reconstruct failed; the earlier result is kept." A run failed on a stack that already had a result. The old result is still there and still used. The reason is in Diagnostics.
- "100 % of what the model found was removed as specks." **Remove specks smaller than** deleted most of the cells the model found. See [Problems](#reconstruct-found-nothing-or-far-fewer-objects-than-the-model-showed).

### The line under the list

The line under the list counts the ticks and warns you.

- "4 ticked", or "4 ticked · 1 cannot run" when some ticked stacks cannot run with this model. Those stay ticked and are skipped. You can untick such a stack (its tick is grey but still clickable to take it off); you cannot tick it again while it cannot run.
- then, after a dot and in amber, "Wound_patch_2.tiff runs in voxels" for the first ticked stack with no voxel size. With more than one: "2 stacks run in voxels".

While a job runs, the line reads "You can still click rows and use View on finished stacks."

## Settings

Settings decide how the model reads each slice.

Its line: "Start from the settings your Step 3 run used, or from a standard set."

### Start from

Start from fills every setting below in one go.

**Start from:** has the help line "Fill the settings below from your Step 3 run or from a standard set; you can still change any of them."

- "Step 3 run “wound-v2”": the settings the **active** Step 3 run used for its latest reconstruction. Only the settings Step 3 recorded are filled; the rest stay as they are. This item appears only when that run has reconstructed something.
- "EpiCycle defaults": EpiCycle's standard values.
- "u-Segment3D defaults (without its flow filter)": the standard values of u-Segment3D, the program that joins the slices into 3D cells.
- u-Segment3D's own last clean-up, a filter that drops cells whose flows disagree, is not offered here, so this item leaves it off. It is the flow-consistency check that **CPU cores** names.
- "Custom": appears by itself once you change any setting by hand after a preset.

### Inference settings (open)

These decide how the model reads each slice.

**Channel to segment** and **Helper channel** are the channel the model segments (the cell outlines for a cell model, the nuclear stain for a nuclei model), and an optional helper channel (or none).

The help line of the first: "The channel that shows what this model finds: the cell outlines for a cell model, the nuclei for a nuclei model. A loaded or previewed stack shows its layer names here; hover an item to see whether this model was trained on it. Counted as Cellpose does: 0 gray (all channels averaged), then 1 for the first channel."

The help line of the second: "An optional second channel that helps a cell model tell touching cells apart, usually the nuclei, or none. A loaded or previewed stack shows its layer names here."

The first box starts with 0: gray, every channel averaged into one image; the second with 0: none. Then comes one item per channel of the largest ticked stack.

With no stack shown, or for a channel layer that still has the name Step 4 gave it, the items read as in Step 3: 1: red, 2: green and 3: blue (past the third channel, 4: ch3).

When you load a stack in Measure & tidy, or preview one with View or the eye, the items take that stack's channel layer names from the viewer after the number, for example 1: DAPI for its first channel. The names always come from one stack, the loaded one first.

Rename a channel layer in the viewer and the item follows; the channel you picked does not change.

When the model records what it uses a channel for, hover the item in the open list to see it: "This model was trained to segment this channel." on the channel it segments, "This model was trained with this channel as its helper." on its helper channel.

A model trained in Step 2 or Step 3 also picks its own channel to segment and helper channel for you.

- Both steps now count as Cellpose does: 0 is gray (or none), 1 the first channel, 2 the second. So 2: green here is the same channel as 2: green in Step 3. The same pick gives Cellpose the same numbers in both steps.
- A stack with one channel offers 0: gray and 1; both read its one channel.
- **If the model did not record its channels, the Channel to segment box starts empty.** It stays empty until you pick one: Step 4 will not guess. Predict is grey meanwhile, and the status line says "Pick the channel to segment."

The other settings:

- **Typical cell width**, in µm: "About how wide one cell is, in micrometres; the model looks for cells near this size." 0 shows as Auto: Step 4 gives Cellpose no width, and Cellpose does not estimate one. With Rescale ticked, the default, each slice goes in at its own size.
  - A dim line under it gives the width in pixels for the highlighted stack, for example "≈ 24 pixels at 0.33 µm per pixel".
  - Each stack converts the width with its own voxel size when it runs. So stacks imaged at different resolutions all look for cells of the same real size.
  - A stack with no voxel size uses the pixel number shown, and the log says so. For example: "Wound_patch_2.tiff: no voxel size; cell width taken as 24 px."
- **Even out brightness**: "Stretch each slice’s brightness before the model sees it."
- **Rescale**: "Used only when no cell width is set: when ticked, the image is passed to the model at its own scale; when unticked, the model resizes it by its own trained cell size. The factor used is recorded with the result."

  When a cell width is set, the model always resizes the image from that width, and this tick has no effect.

### Advanced (closed)

Advanced holds the 3D engine's own settings.

Each setting shows a plain name, with the program's own name in small grey letters under it. The grey name helps if you look a setting up in the Cellpose or u-Segment3D documentation.

Hover over a setting for its help line, quoted below with the default in brackets. If you are not sure, leave Advanced alone: **Start from** gives sensible values.

The three settings at the top:

- **Batch size (slices at once)** (128): "How many 224 × 224 tiles go to the graphics card together. This version does not pass it on yet, so changing it has no effect."
- **How 2D becomes 3D** (Direct): "The way the three views are joined into 3D cells. Only Direct is offered."
- **CPU cores** (6): "How many processor cores the flow-consistency check uses; nothing else reads it, and that check is off by default."

Cellpose's own mask thresholds are not shown, because the 3D build does not use them.

**Joining slices into cells.** "u-Segment3D, the engine that builds the 3D cells. Each group keeps its own help lines." Seven groups follow, each closed until you open it.

**Smooth before joining** (the same settings and defaults as Step 3):

- **Smooth the cell maps** (off): "Blur each view's cell-probability map before the views are joined, so cells do not step from slice to slice."
- **Smooth the flows** (off): "Blur each view's flows before the views are joined."
- **Blur across slices** (3.0): "How far the blur reaches across the slices of each view; higher removes stripes between slices."
- **Blur within a slice** (1.0): "How far the blur reaches within a slice; keep it low to keep detail."
- **Ignore flows below** (0.20): "Flows where the cell probability is below this are set to zero. Used only with Smooth the flows."
- **Weigh flows by cell probability** (on): "Scale the smoothed flows by how likely each voxel is inside a cell. Used only with Smooth the flows."

**Follow the flows:**

- **Use several cores** (on): "Cut the volume into pieces and follow the flows on several cores at once."
- **Step fade** (0.001): "How fast each step shrinks as voxels follow the flows; higher suits long, thin cells."
- **Steps** (25): "How many steps each voxel takes along the flows."
- **Momentum** (0.98): "How much of the previous step each step keeps (0 to 1). Rarely changed."
- **Rescale the flows at each step** (on): "Set the flows back to unit length at every step."
- **Piece depth** (128): "The depth of the pieces the volume is cut into for several cores. Used only with Use several cores."
- **Piece height** (256): "The height of those pieces. Used only with Use several cores."
- **Piece width** (256): "The width of those pieces. Used only with Use several cores."
- **Piece overlap** (0.25): "How much neighbouring pieces overlap, as a fraction. Used only with Use several cores."

**Combine the probabilities:**

- **Neighbourhood size** (25): "The width, in voxels, of the window the local variance is measured in when the three views' probabilities are joined into 3D."
- **Balance between views** (0.50): "A small count added before pooling so no single view dominates; higher evens the views out more."
- **Smooth the joined mask** (0.8): "Blur the joined 3D cell mask before it is cut."
- **Threshold level** (1): "Which automatic cut level decides whether a voxel is a cell; 0 is the lowest, and it must be below Number of levels minus 1."
- **Number of levels** (3): "How many bands the automatic threshold splits the probabilities into; there is one fewer level to choose from."
- **Fixed cell threshold** (Auto): "Set the cell-or-not cut by hand, from 0 to 1. Auto uses the two levels above."
- **Lowest cell threshold** (0.00): "The automatic cut never goes below this."
- **Round the threshold down to 0.1** (on): "Round the automatic cut down to one decimal place."

**Clean the mask** (these always run, as part of the 3D build):

- **Remove specks smaller than** (10000 voxels): "Pieces of the 3D mask with fewer voxels than this are removed." Hover over the box to see that size in µm³ and as a ball's width. It uses the highlighted stack, else the first ticked stack with a voxel size.
- **Fill holes** (on): "Fill holes inside the 3D mask."
- **Close gaps** (1): "Close small gaps in the mask; the number is the radius of the tool, in voxels."
- **Grow the mask** (1): "Grow the mask outwards by this many voxels."
- **Shrink the mask** (0): "Shrink the mask by this many voxels after the steps above."

**Combine the flows:**

- **Neighbourhood size** (25): "The width, in voxels, of the window the local variance is measured in when the three views' flows are joined into 3D."
- **Balance between views** (0.50): "A small count added before pooling so no single view dominates."
- **Smooth the 2D flows first** (1.5): "Blur each view's flows before they are joined."
- **Smooth the joined flows** (0.5): "Blur the 3D flows after they are joined. Not read by the installed u-Segment3D 0.1.1, so it has no effect."

**Group into cells:**

- **Smallest cluster** (5 voxels): "Drops clusters of this many voxels or fewer instead of making them into cells. Not read by the installed u-Segment3D 0.1.1, so it has no effect."
- **Density cut** (0.0): "Where points count as crowded: the average density plus this many spreads."
- **Density blur** (1.0): "How much the point density is blurred before clusters are found."

**Size limits:** "Cells outside this size range are dropped by the final clean-up after the 3D build, which runs only while “Skip the size limits” is unticked."

- **Skip the size limits** (on), at the top of the group: "When ticked (the default), the final clean-up after the 3D build does not run, so the size limits below drop nothing. Untick it to apply them." While it is ticked, an amber note sits under it: "Size limits are off while this is ticked."
- **Smallest cell** (200 voxels): "Cells with fewer voxels than this are dropped."
- **Largest cell** (no limit): "Cells with more voxels than this are dropped."
- **Largest vs typical** (10.0): "With the tick below: a cell larger than the average size plus this many spreads is dropped."
- **Drop cells far from the typical size** (on): "Drop cells much larger than the typical cell, by the rule above."

**With the defaults, the size limits drop nothing.** The final clean-up is skipped unless you untick Skip the size limits. This is also Step 3's default, so both steps build cells the same way. **Remove specks smaller than**, under Clean the mask, still drops pieces under 10,000 voxels.

### Settings that change nothing

Four settings are shown but change nothing in this version.

- **Batch size (slices at once)** is not passed to Cellpose, which sends 8 tiles at a time.
- **CPU cores** reaches only u-Segment3D's flow-consistency check, which Step 4 never turns on.
- **Smooth the joined flows** and **Smallest cluster** are not read by the installed u-Segment3D 0.1.1.

## The buttons

Four buttons run, stop and show the work.

### Predict Selected

Predict Selected makes the 2D outlines of every ticked stack.

Its help line: "Make the 2D outlines, slice by slice in all three views, for every ticked stack; the slow part, on the graphics card."

- It runs every ticked stack that can run, one after another, in list order.
- Each stack is read with its own axis order, its own channels and its own voxel size.
- A ticked stack that cannot run is skipped, and the log names it.
- The model is recorded on each stack as it finishes. Its chip then reads 2D by … .
- On a stack that already has 3D cells, it asks first: "WholeScale_patch_1.tiff already has 3D cells. Predicting again replaces its 2D outlines; the 3D cells stay until you Reconstruct." The stack keeps its status. Its chips then show both the old 3D model and the new 2D one.

### Reconstruct Selected

Reconstruct Selected joins the 2D outlines into 3D cells.

Its help line: "Join each ticked stack’s 2D outlines into 3D cells; needs Predict first, and uses the 2D outlines already made."

- It runs every ticked stack whose 2D predictions are complete and up to date. It never runs the model again.
- A stack without them is skipped, and the log says why (see *Messages*).
- The “made by” chip is copied from the 2D predictions, since the 3D cells are built from them.
- **Reconstructing a stack that already has 3D cells replaces its old result.** In a project whose results are in `regions/`, the old cells and their measurements move to the stack's trash folder (`.trash/` in the stack's folder) and your marks are renamed aside (`annotations.gen1.csv` and so on) when the new cells are written; if the run fails or is cancelled, the old cells and your marks stay. Tidied outlines, saved maps and the exported 3D meshes folder of that segmentation are deleted; another segmentation of the stack is never touched. In a project not copied yet, the old result is deleted.
- If another program has a ticked stack's marks file (`annotations.csv`) open, Reconstruct skips that stack and says so in the log.
- If the stack was measured or finalized, it asks first: "WholeScale_patch_1.tiff is finalized. Reconstructing it again replaces its cells segmentation: the cells and their measurements move to the trash, the tidied outlines, saved maps and exported 3D meshes are deleted, and the marks and tags are set aside, not moved onto the new cells."

### Cancel

Cancel stops the job after the stack being worked on.

Its help line: "Stop after the stack being worked on; finished stacks are kept."

Cancel is honest about when it stops. The stack being worked on runs to its end, then the job stops. The status line says "Cancelling... will stop after current stack completes".

### View

View shows the highlighted stack's result in the viewer.

Its help line: "Show the highlighted stack’s result in the viewer (the highlighted row, not the ticks); works while a run is going."

View shows the result of the row you clicked, whatever is ticked. It stays live during a run, so you can look at finished stacks while others work.

### The status line

The status line says what is ready, and what is running.

When nothing runs, it reads "Ready · 4 stacks ticked", counting only the ticked stacks that will run (with one stack, it says 1 stack, not 1 stacks). If Reconstruct is grey, the reason follows on the same line after a dot: for example, Ready · 4 stacks ticked · Predict the ticked stacks first.

If View is grey, the highlighted row's own status word already says it has no result. With nothing ticked it says "Tick a stack to run." If the model is missing, the model card says why and the status line adds nothing.

During a run it uses Step 3's sentences, with “stack” in place of “patch”. A long sentence wraps onto a second line; if it is longer still, the second line is cut short and the whole sentence is in the tooltip:

- "Segmenting 3 stacks (1,120 slices)..." when Predict starts;
- "Segmenting stack 2/3: Wound_patch_2.tiff — XZ (412/768)  [6:02 | ~5:40 remaining]" per view. The running row adds · XZ 412 / 768 to its third line.
- "Reconstructing 3 stacks..." and "Reconstructing 2/3: Wound_patch_2.tiff...  [2:31]" during Reconstruct;
- "Postprocessing Wound_patch_2.tiff...  [0:42]" after the 3D build, only when the final clean-up runs;
- at the end, "Segmentation complete: 3/3 stacks  [11:44]" or "Reconstruction complete: 2/3 stacks (1 failed)  [7:38]". The (1 failed) part appears only when a stack failed, so the count is always true.
- after a Reconstruct whose clean-up deleted most of the cells, the specks sentence instead. See [Messages](#messages).

The running row reads "segmenting..." or "reconstructing..." in grey, with an hourglass. A finished stack changes its word at once.

## What Predict does

Predict turns each slice into two maps for the 3D build.

It reads the stack file and cuts it three ways. The lateral model gets the XY slices; the axial model gets the XZ and YZ slices. Each model is loaded, run, then let go, so only one sits on the graphics card.

For each slice:

1. **The channels.** On 0: gray, Cellpose averages every channel into one image. Otherwise it takes the channel to segment and, if set, the helper channel.
2. **The brightness.** With **Even out brightness** ticked, each channel is stretched so its 1st percentile becomes 0 and its 99th becomes 1. Cellpose's models were trained on slices scaled this way, so keep it ticked.
3. **The size.** With a cell width set, Cellpose resizes the slice so a cell that wide matches its training size. That is the size the model records: 30 pixels for cell models, 17 for nuclei. On Auto, Cellpose gets no width and estimates none.
4. **The two maps.** For each pixel, the model returns a [cell probability](step3_terms.md#cell-probability) and the two parts of its [flow](step3_terms.md#flows) within the slice. Cellpose's own 2D outlines are not made: the 3D build does not read them.

**From µm to pixels.** The width is divided by the mean of the stack's Y and X voxel size, then rounded. All three views get that pixel number. This is the only way the voxel size reaches the segmentation.

**Memory.** Each view gives three numbers per voxel: the probability and two flow parts. Predict holds all nine for the whole stack as 32-bit numbers, 36 bytes per voxel. A 212 × 1024 × 1024 stack needs at least 8 GB for them. Copies made while the views are put together add more. The saved copy is half the size.

## What Reconstruct does

Reconstruct joins the three views into 3D cells.

It reads the saved maps and never runs the model again. Every number it uses is in voxels: no step reads the voxel size. The settings named below are under **Advanced**.

1. **Smooth before joining** has two ticks, both off by default. **Smooth the cell maps** blurs each view's cell probability; **Smooth the flows** blurs its flows. Both use **Blur across slices** along the view's cutting axis and **Blur within a slice** along the other two.

   With **Smooth the flows**, the flows are then set to zero where the cell probability is below **Ignore flows below**. **Weigh flows by cell probability** also scales them by that probability.
2. **From score to probability.** Cellpose's raw score becomes a [cell probability](step3_terms.md#cell-probability) from 0 to 1.
3. **Join the probabilities.** The three views are averaged voxel by voxel, each with a weight. A view's weight is 1 / (its variance in a cube **Neighbourhood size** voxels wide + **Balance between views**). So a view that flickers in a place counts less there. The result is blurred by **Smooth the joined mask**.
4. **Cut cell from background.** A multi-level [Otsu threshold](step3_terms.md#otsu-threshold) splits the joined values into **Number of levels** bands. The cut is boundary **Threshold level**, by default the upper of two. **Round the threshold down to 0.1** floors it, so 0.47 becomes 0.4. **Lowest cell threshold** is its floor; **Fixed cell threshold** replaces all of this.
5. **Clean the mask**, in this order: **Close gaps**, **Remove specks smaller than**, **Grow the mask**, **Fill holes**, **Shrink the mask**. Closing, growing and shrinking use a ball of that radius, in voxels.
6. **Join the flows.** Two views see each direction. X is seen by XY and XZ, Y by XY and YZ, Z by XZ and YZ. Each pair is blurred by **Smooth the 2D flows first**, then joined like the probabilities. The Z pair is always blurred by 1 voxel instead.

   After the join, u-Segment3D blurs the joined flows by 1 voxel and sets them to unit length.
7. **Follow the flows.** Each voxel inside the mask moves along the joined flows for **Steps** steps, at most one voxel a step. **Momentum** mixes each step with the one before. **Step fade** shortens step k by 1 / (1 + k × fade).
8. **Group into cells.** Voxels whose paths end at the same place become one cell. The end points are counted and blurred by **Density blur**. Places denser than the mean plus **Density cut** standard deviations become cell centres. With **Use several cores**, the default, the mean is taken inside the mask; without it, over the whole volume.
9. **Size limits**, only with **Skip the size limits** unticked. Cells under **Smallest cell** or over **Largest cell** go, and each cell keeps its largest piece. The **Smallest cell** step also fills holes inside each cell. **Drop cells far from the typical size** then removes cells over the mean volume plus **Largest vs typical** standard deviations.

At 25 **Steps**, voxels reach the centre of a cell about 50 voxels across. Raise it for larger cells.

Four settings change nothing: see [Settings that change nothing](#settings-that-change-nothing).

**Same as Step 3.** Step 3's Predict and Reconstruct run the same code. The same stack, models and settings give the same cells in both steps.

## When things are grey

A grey control shows no tooltip, so the page says why.

| Control | Grey when | Where the reason is |
|---|---|---|
| **Predict Selected** | no model is chosen | the model card: "(no model loaded — click Change… to pick)" |
| **Predict Selected** | the model's files are missing | the model card, amber: "The active model’s files are missing. Pick it again with Change…" |
| **Predict Selected** | nothing is ticked | the status line: "Tick a stack to run." |
| **Predict Selected** | the channel to segment is empty | the status line: "Pick the channel to segment." |
| **Predict Selected** | no ticked stack can run with this model | the status line: "No ticked stack can run with this model." |
| **Reconstruct Selected** | no ticked stack has complete, current 2D predictions | the status line, after the idle words: "Predict the ticked stacks first." |
| **View** | the highlighted stack has no result | the highlighted row's own status word (unprocessed or predicted) |
| **Cancel** | nothing runs | (nothing to cancel) |
| a row's tick | the stack cannot run | the row's amber line |

**While a job runs,** an amber line at the top of the section names it. The same line shows in Session and in Measure & tidy. For example: "Reconstructing — Cancel stops it after the current stack. The workspace, the ticks, the model, the settings, Measure & tidy and the other steps are locked."

- The Segmentation row, Change…, the ticks, Start from, every setting and both run buttons are grey. The **?** buttons and the Advanced disclosures stay live, so you can still read the settings and their guide.
- Cancel and View stay live during a Predict or a Reconstruct. You can still click rows to highlight them and use the eye.
- During any other Step 4 job (loading a stack, Measure, Smooth, Save, an export), Predict, Reconstruct and View are grey too, the eyes are dimmed, and the status line is blank: the amber line is the reason.
- The other steps of EpiCycle are locked too, so a step change cannot lose a Predict's results.

## Diagnostics

Diagnostics keeps the log of every run.

Diagnostics, the last section of the panel, has no **?** of its own.

- **System** shows the graphics card Step 4 found.
- **Log Output**, "Segmentation run events and output status.", keeps the history of each run.

The log holds the details the panel keeps short. An on-screen sentence ending “The log in Diagnostics says why.” always has its reason here. Typical lines:

- "Predicting 3 selected stacks · model lat: wound-v2 · run A | ax: wound-v2 · run A". The model part is the same text as the Active line.
- "WholeScale_patch_2.tiff: 2D predictions, 212 slices × 3 views (38 s)"
- "Wound_patch_2.tiff: no voxel size; cell width taken as 24 px."
- "Reconstructing 3 selected stacks"
- "  Done: 4,410 cells, saved to labels_3d.tif"
- "[ERROR] Prediction failed for Wound_patch_2.tiff: CUDA out of memory", in amber.
- "[ERROR] Reconstruction failed for Wound_patch_2.tiff: out of memory in gradient descent", in amber.

## Under the hood

Where Segment keeps its files in the project folder.

- The 2D maps are in `artifacts/step4/prediction_cache/`: a flows file and a probability file per view. They are named after the stack file and kept at half precision.
- A small `_cache_meta.json` file is written last. A half-written set has none, so Reconstruct refuses it.
- **The 3D cells** are in `artifacts/step4/runs/`, one folder per Reconstruct. Each folder is named by its start time in UTC, to the second.
- That folder holds `labels_3d.tif` and `manifest.json`, which records every setting the run used.
- Beside them, named after the stack: `<stack>_probabilities.npy`, the joined [probability map](step3_terms.md#probability-map), `<stack>_mask.tif` and `<stack>_binary.npy`.
- Measure reads that probability map for the probability features.

## Messages

What each Segment message means, and what to do.

| When you see it | What it means | What to do |
|---|---|---|
| "Wound_patch_2.tiff: the 2D predictions are incomplete. Predict it again first." In the log. | Reconstruct skipped the stack: its Predict did not finish. | Press **Predict Selected** for it, then reconstruct. |
| "Wound_patch_2.tiff: the 2D predictions were made with other axes. Predict it again first." In the log. | The axis order changed in Set spacing… after the Predict. | Predict it again. |
| "Wound_patch_2.tiff: the stack file changed since it was predicted. Predict it again first." In the log. | The file on disk is not the one predicted, for example trimmed in Step 1. | Predict it again. |
| "Wound_patch_2.tiff could not be shown. The log in Diagnostics says why." | View could not open the stack's result. | Read the reason in Diagnostics. |
| "The last Reconstruct failed; the earlier result is kept." On a row. | A run failed on a stack that already had cells; they are still used. | Read the reason in Diagnostics, then reconstruct again. |
| "Specks removed 100 % of what the model found. Lower Remove specks smaller than." On the status line, in amber; hover it for the whole sentence. | The clean-up deleted every cell, or most of what the model found. | Lower **Remove specks smaller than** in **Advanced**, then reconstruct again. |
| "nuclei.tif: Remove specks smaller than 10,000 voxels removed 100 % of what the model found (1,180,000 voxels)." In the log, and the status line's tooltip. | The clean-up deleted every cell, or most of what the model found. | Lower **Remove specks smaller than** in **Advanced**, then reconstruct again. |
| "Lower it in Advanced ▸ Clean the mask to keep smaller objects." After the line above. | Small separate objects, such as nuclei, are under that size. | Lower the number, then press **Reconstruct Selected**. |
| "100 % of what the model found was removed as specks." On a row. | The same, kept with the stack's result. | The same; a later Reconstruct clears it. |
| "Pick the channel to segment." | The model did not record its channels, so Step 4 will not guess. | Pick **Channel to segment**. |
| "No ticked stack can run with this model." | None of the ticked stacks can run with the active model. | Read each row's amber line; pick another model with **Change…**, or tick other stacks. |
| "Predict the ticked stacks first." | No ticked stack has complete, current 2D predictions. | Press **Predict Selected** first. |
| "Nothing was reconstructed: another program has the marks file (annotations.csv) of every ticked stack open. Close it there, then reconstruct again. The log in Diagnostics names them." | A spreadsheet or another program holds each ticked stack's marks file, so Reconstruct would lose the marks. | Close the file there, then press **Reconstruct Selected** again. |

## Problems

What to check when a run fails or a result looks wrong.

### A stack failed

With no earlier result, its row turns red **failed**, and the done line counts it, as in (1 failed). With an earlier result, that result is kept, and the row says "The last Reconstruct failed; the earlier result is kept." The reason is in Diagnostics.

### Predict stops with “CUDA out of memory”

The graphics card ran out of memory (“CUDA out of memory” in the log). Close other programs that use the graphics card, then predict again. Lowering **Batch size (slices at once)** does not help: see [Settings that change nothing](#settings-that-change-nothing).

### Predict fills the computer's memory

Predict keeps 9 numbers for every voxel of the stack in memory: the flows and cell probability of three views. See [What Predict does](#what-predict-does). Cut the stack smaller in Step 1.

### Reconstruct runs out of memory

The computer's own memory ran out during the 3D build. Close other programs, or cut the stack smaller in Step 1, and reconstruct again. **CPU cores** does not help: see [Settings that change nothing](#settings-that-change-nothing).

### Reconstructing again deletes the old cells

Reconstructing a stack that has 3D cells replaces the old cells, measurements and marks (they move to the stack's trash folder) and deletes its tidied outlines and exported 3D meshes. A confirmation asks first when the stack was measured or finalized. There is no undo in Step 4.

### Reconstruct found nothing, or far fewer objects than the model showed

The row reads 0 cells, or the status line names **Remove specks smaller than**. That clean-up deletes every separate piece of the 3D mask under its size. At 10,000 voxels, small separate objects such as nuclei all go. Lower it in **Advanced**, under Clean the mask, then press **Reconstruct Selected** again. Hover over the box to see the size in µm³ at your stack's voxel size.

### A chip is amber

A different model made the result. Predict and Reconstruct the stack again if it should match the active model.

A stack with no voxel size or with channels that do not fit: see [Session's Problems](step4_session.md#problems). Export refusals and kept marks: see [Measure & tidy's Problems](step4_measure_tidy.md#problems).

## Related

The other Step 4 guides, and the Step 3 pages they share.

- [Session](step4_session.md): the stacks, their ticks and their voxel sizes.
- [Measure & tidy](step4_measure_tidy.md): measure, mark, tidy, finalize and export.
- [Settings in Step 3](step3_predict_reconstruct_settings.md): the same settings, with more on each.
- [Terms used in Step 3](step3_terms.md): flows, cell probability, u-Segment3D and the voxel size, shared by Step 4.
