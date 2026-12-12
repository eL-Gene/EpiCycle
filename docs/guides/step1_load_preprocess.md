# Preprocess

<!-- quick card | how-the-recipe-runs -->
**Build a recipe**

> Clean each channel before it is cut into patches: soften noise, remove haze, even out contrast.

1. Load a source. **Preprocess** shows one column per channel.
2. Press **+ Add step** at the foot of a column and pick a step, such as
   **White top-hat (remove haze)**.
3. Type its setting in the box on its row, such as **blur σ** for a Gaussian.
4. Move a step with ▲ or ▼; its **✕** removes it. Steps run top to bottom.
5. Press **Preview this region** to judge the recipe on a small region.

Tip: Each channel keeps its own steps. A nuclear stain and a membrane stain rarely want the same cleanup.

Related: [How the recipe runs](#how-the-recipe-runs) · [The steps](#the-steps) · [Preview a region](#preview-a-region)
<!-- /quick -->

<!-- quick card | the-shared-resample-step -->
**Set the shared resample**

> Put every channel on one even voxel grid, so a voxel is as deep as it is wide.

1. Press **+ Add step** in any column and pick **Isotropic rescale**.
2. A blue step appears at the same place in every column.
3. Press its **⚙**. Choose **Isotropic** and a **Target** in µm, or **Per-axis** and three factors.
4. Pick a **Method**, then press **Done**.
5. Move it with ▲ or ▼: steps above it run on the original grid.

Tip: The target starts at 1.0 µm. A slice whose pixels are smaller than 1 µm then shrinks.

Related: [The shared resample step](#the-shared-resample-step) · [A typical recipe](#a-typical-recipe) · [Voxel size](step1_load_voxel.md)
<!-- /quick -->

<!-- quick card | preview-a-region -->
**Preview a region**

> Run the recipe on a small piece of the image to judge it in seconds.

1. Press **Place a region to preview**. A box lands at the middle of the view.
2. In **Region editor**, press **Recenter**, **S**, **M** or **L**, or drag
   **X position**, **Y position**, **Z position** and **Z depth**.
3. Press **Preview this region**. The processed region replaces the channel in the viewer.
4. Read the line under the button: amber lines name a step the region cannot show fairly.
5. Press **Exit preview** to remove the box and bring the original back.

Tip: Judge the middle of the region. A blur or a top-hat has nothing beyond the box edge to work with.

Related: [Preview a region](#preview-a-region) · [When the preview cannot show a step](#when-the-preview-cannot-show-a-step)
<!-- /quick -->

<!-- quick card | reading-the-before-and-after-plot -->
**Read the before and after plot**

> The plot under the recipe shows how the region's brightness spreads, before and after the recipe.

1. Preview a region. Two curves appear: the grey one before, the coloured one after.
2. Pick a channel with the buttons at the left of the plot's row.
3. The height is voxels per million voxels, so a resize step does not lower a curve.
4. **Log Y**, on at first, keeps faint bright tails visible.
5. **Raw DN** labels the brightness axis in the detector's counts.

Tip: The detector counts are exact for the before curve only. Most steps change the brightness scale.

Related: [Reading the before and after plot](#reading-the-before-and-after-plot) · [The working window](#how-the-recipe-runs)
<!-- /quick -->

<!-- quick card | process-the-whole-volume -->
**Process the whole stack**

> Run the recipe over every channel and every slice, and see the result in the viewer.

1. Press **Process whole volume** under the columns.
2. The bar at the foot of Load & Adjust names the step running and, for most steps, the time left.
3. The button turns into **Cancel** while it runs.
4. When it ends, the viewer shows the processed image, and **Processed** under **Raw / Processed** is lit.

Tip: The result is held in memory, not saved; a prepared stack's result is written into the workspace. A patch keeps it when extracted with **Processed** showing.

Related: [Process the whole volume](#process-the-whole-volume) · [Choose raw or processed](#switching-between-raw-and-processed)
<!-- /quick -->

<!-- quick card | switching-between-raw-and-processed -->
**Choose raw or processed**

> One switch decides what the viewer shows and what Extract cuts.

1. Press **Process whole volume** first: **Processed** stays grey until then.
2. Press **Raw** to see the original image, **Processed** for the result.
3. Or press the \\ key in the viewer to flip between them.
4. Under **Extract checked** in Draw & Extract, a line names the one Extract will cut.

Tip: Flipping never reloads the image, so it is instant even on a large stack.

Related: [Switching between raw and processed](#switching-between-raw-and-processed) · [Extract patches](step1_draw_extract.md)
<!-- /quick -->

A recipe is a short list of cleanup steps for each channel. You try it on a small region, then run it over the whole stack. A patch cut with **Processed** showing carries the result.

## How the recipe runs

Each channel runs its own column, top to bottom.

Every channel first goes through one hidden step, the *working window*. The darkest 0.1 % and the brightest 0.5 % of the channel's voxels are clipped. The rest is stretched to run from 0 to 1. The window is measured over the whole image, or a sample of it on a large one.

The clip keeps a few hot pixels or a dark border from setting the scale. Every step after it reads and writes values from 0 to 1.

Then come the steps you add, in the column's order. The shared resample, if you added one, sits at the same place in every column. Steps above it run on the original grid; steps below it run on the resampled grid.

At the end the 0-to-1 values are written as 16-bit numbers: 0 becomes 0 and 1 becomes 65535. The scale is fixed, not stretched per channel, so a step that dims a channel keeps it dim.

Note: A processed patch therefore holds rescaled 16-bit values, not the detector's counts. A raw patch keeps the file's own values.

## The steps

**+ Add step** offers five steps, in groups.

| Menu group | Step | What it does | Setting on its row | Starts at |
|---|---|---|---|---|
| Geometry · all channels | **Isotropic rescale** | Resamples every channel onto one grid (below). | **⚙** | target 1.0 µm, Linear |
| Denoise | Gaussian | Blurs each voxel with its neighbours, softening noise. | **blur σ** (px) | 1.5 px |
| Contrast | CLAHE | Evens out contrast region by region, so dim parts lift. | **clip**, **kernel size** (px) | 0.01, 64 px |
| Background | **White top-hat (remove haze)** | Removes everything broader than a ball and keeps smaller bright detail. | **radius** (px) | 15 px |
| Depth / bleach | **Even out depth brightness** | Brightens deep, dim slices and dims bright ones. | **model**, **monotone** | exp, skip |

A setting in px counts voxels, the same number along Z as across a slice. Take a stack with 2 µm slices and 0.5 µm pixels. A **blur σ** of 1.5 px spans 3 µm in depth but 0.75 µm across.

Put the shared resample first when a step should cover the same distance in every direction.

### Gaussian

The Gaussian replaces each voxel with a weighted mean of its neighbours. **blur σ** is the spread of that weighting, in voxels.

1.5 px is a working default: it softens single-voxel noise and keeps membranes a few voxels wide. Raise it for grainy images; a large σ blurs thin walls away.

### CLAHE

Contrast-limited adaptive histogram equalisation evens out brightness tile by tile. It splits the stack into tiles of **kernel size** voxels, evens out the brightness within each, and blends the tiles. It works in 3D: a tile is as deep as it is wide. Where the stack is smaller than a tile, the tile is cut to fit.

**clip** limits how far it boosts a tile, so noise in a dark tile is not blown up. 0.01 is the image library's own default; 64 px is a working default.

CLAHE is usually the slowest step: each channel is processed whole, in one go.

### White top-hat (remove haze)

This step removes slowly varying haze and keeps bright detail. It subtracts a smoothed copy of the image: the image after a grey opening with a ball of **radius** voxels. Detail that fits inside the ball survives; anything broader is removed.

Warning: Keep the **radius** above your largest nucleus radius, in voxels. A smaller ball removes the middle of a nucleus and leaves a hollow ring.

15 px is a working default, larger than a nucleus at 0.3 to 0.5 µm voxels. The ball is built from a sequence of small shapes, which makes the step fast. The result differs from a perfect ball by about 0.02 on the 0-to-1 scale.

### Even out depth brightness

Deep slices often come out dimmer, from bleaching or scattering. This step measures each slice's mean brightness and fits an exponential fall with depth (the **model**, exp). It then scales every slice to the mean of the fitted levels, so dim slices rise and bright ones drop.

**monotone** decides what happens when the slices do not get dimmer with depth. *skip*, the default, leaves the channel unchanged. *flatten* applies the correction anyway, so a stack that brightens with depth is flattened too.

## The shared resample step

The resample is the one step shared by every channel.

Resampling changes the voxel grid, and every channel has to stay on the same grid. So there is only one resample step. It is drawn as a blue step in every column, tagged "⇄ linked · all channels". Adding, moving or removing it in one column does the same in all.

Confocal stacks are usually *anisotropic*: the slices are further apart than the pixels within a slice. See [Anisotropy](step3_terms.md#anisotropy). An even grid keeps a 3D shape from being squashed along Z.

Press **⚙** on the blue step. The window *Resample — shared across all channels* opens:

| Setting | What it sets | Starts at |
|---|---|---|
| **Isotropic** | One **Target** voxel size in µm, the same on every axis. | on, 1.0 µm |
| **Per-axis** | Three **Factors**, Z, Y and X: 2 doubles that axis, 0.5 halves it. | 1, 1, 1 |
| **Method** | How new voxel values are made: **Nearest** copies the nearest voxel, **Linear** blends neighbours, **Cubic** is smoother, **Area-average** averages blocks when shrinking. | Linear |

With **Isotropic**, each axis is scaled by its voxel size over the target. A Z step of 2 µm and a target of 1 µm doubles the number of slices. A pixel of 0.3 µm and the same target keeps about a third of the pixels across.

Warning: The 1.0 µm target is a working default, not a recommendation. On an image with pixels under 1 µm it throws away detail within each slice. Set the target to your pixel size to keep it.

**Linear** is the safe choice. **Cubic** can overshoot at sharp edges; the steps after it clip that back. **Area-average** only averages when every factor shrinks; otherwise it falls back to Linear.

Note: **Area-average** averages whole blocks of voxels, the block size rounded from one over the factor. A factor of 0.75 rounds to a block of 1, so nothing shrinks; 0.5 averages pairs.

The resample reads the voxel size from **Voxel size**, so a wrong voxel size gives a wrong grid. See [Voxel size](step1_load_voxel.md).

## A typical recipe

A common order: Gaussian, resample, top-hat.

It suits a fluorescence channel.

When the first channel's column starts with exactly those three, the foot of the columns reads "order = Fiji default". It names the order this sequence is usually run in, in Fiji. Any order is allowed; the hint only says when yours matches. Only the first channel's column is checked.

## Preview a region

Preview runs the recipe on a small region first.

1. Press **▭ Place a region to preview**. A box lands at the middle of the view, a quarter of the image across and the whole stack deep.
2. **Region editor** opens under the button. **⌖ Recenter** moves the box to the middle of the view and keeps its size. **S**, **M** and **L** make it 1/8, 1/4 or 1/2 of the image across.
3. **X position** and **Y position** move it across. **Z depth** sets how many slices it spans. **Z position** wakes up once the box is thinner than the stack.
4. Press **↻ Preview this region**. The region is processed in the background.
5. **✕ Exit preview** removes the box and the preview layers, and brings the original layers back.

When the preview is ready, the processed region is drawn as ⟨preview⟩ layers. The channel's own layer is hidden while the preview is up, so you see the processed voxels alone.

Moving the box clears the preview. Changing a step greys the plot and shows "recipe changed — re-Preview". Press **↻ Preview this region** again.

Tip: Pick a region typical of your data: dense nuclei, a fold, a dim corner. A region of background alone says little.

The preview uses the whole image's working window, not the region's own. So the region's brightness is what the whole-stack run will give it.

### Reading the before and after plot

The plot under the columns shows how the region's voxels spread over brightness.

The grey curve, *raw (unclipped)* in the legend, is before the recipe. The coloured one, *processed*, is after. The height is voxels per million voxels, not a count. A resize step changes how many voxels there are. A plain count would lower the after curve for that reason alone.

**Log Y**, on at first, stretches the low part of the height axis. Faint bright tails then stay visible next to the tall pile of background voxels.

The plot shows one channel at a time: the buttons at the left of its row pick it. **Raw DN**, off at first, labels the brightness axis in the detector's own counts instead of 0 to 1. The curves do not move; only the numbers under them change.

Note: The detector counts are exact for the before curve only. CLAHE, the top-hat and the depth step change the brightness scale. An after value then maps to no single detector count.

The line under the plot gives the numbers, such as "raw 112–3480 (p0.1/p99.5) · clipped 0.1%↓ 0.5%↑ · median 0.21→0.18 · preview region only". It gives the working window's ends in detector counts, and the share of voxels clipped at each end. Last comes the median, before and after.

### When the preview cannot show a step

A region is smaller than the stack, so some steps give a different result there.

The ready line always ends: "Edges of the region and any resize step still differ on the whole volume." A blur or a top-hat has nothing beyond the box edge to work with, so the box's outer rim is not what those voxels will become. A resample over a region is not the whole stack's resample either.

Two steps get an amber line of their own:

- **Even out depth brightness** fits its curve over the slices it can see. With 16 slices of 200 it reads: "Even out depth brightness is measured across the slices it can see — 16 here, 200 in the whole stack — so the correction differs: this region is too small to show this step honestly — the whole volume will look different." Deepen the region to judge it.
- **CLAHE** works in tiles of **kernel size** voxels. A region thinner than one tile along an axis is one tile there, nothing like the whole stack's tiling. Make the region larger than **kernel size** on each axis.

## Process the whole volume

**Process whole volume** runs the recipe on the whole stack.

It runs over every channel at full resolution, in the background. The bar at the foot of Load & Adjust names the current step, such as "Removing background" or "Boosting contrast (CLAHE)". For most steps it adds a rough time left, such as "~3 min left". The button turns into **Cancel**; pressing it stops the run and changes nothing.

When it ends, the viewer shows the processed image. The line under the button reads "Processed whole volume — held in memory (not yet saved to disk)." Your image file is never changed.

Note: The result is not saved. A patch keeps it only when you extract with **Processed** showing; in a later session, process again. A prepared stack is the exception: see below.

### A stack too large for memory

Before it starts, the run estimates its peak memory. Above 60 % of the free memory it refuses and asks you to prepare the image for large-data viewing first.

A source prepared with **Prepare for large-data viewing** is processed in blocks instead. Memory stays bounded however large the stack is, and the result is written into the workspace, not held in memory. Running the same recipe again reuses it.

Warning: A prepared source cannot run CLAHE, **Even out depth brightness** or a resample that changes the grid today. Each needs the whole image at once. A recipe with one of them is refused before anything runs, and Preview warns you as soon as you preview it.

**Load** always opens a prepared source's prepared copy, so the whole stack cannot be sent through memory instead. To judge one of those steps on such a stack, use Preview on a region.

## Switching between raw and processed

**Raw / Processed** sits under **Voxel size**.

After **Process whole volume**, the viewer shows the processed image and **Processed** is lit. Press **Raw** for the original image and **Processed** for the result, or press the **\\** key in the viewer. One version shows at a time, with no blending.

**Processed** stays grey until there is a processed version of the loaded source. Flipping never reloads the image, so it is instant even on a large stack.

The switch also decides what Extract cuts, which is why it reads "sets view + extract". With **Processed** showing, a patch takes the processed voxels; with **Raw** showing, the original ones. Draw & Extract repeats the choice under **Extract checked**, for example "— extracts from processed · saved to disk right away".

## Under the hood

Where the recipe is kept, and how the result is made.

The recipe is saved with its source in the workspace's Step 1 state file as you edit it. Each channel's list holds its steps by name with their settings. The resample is stored once, with its place in the columns. Loading the source again restores the recipe.

A recipe edited with no source selected is held until you pick one. It is then kept with that source when the channel counts match, and dropped when they do not.

The steps call standard image libraries: the Gaussian and the resample come from SciPy, CLAHE and the top-hat from scikit-image. The depth step is EpiCycle's own: a straight-line fit to the log of each slice's mean.

The working window is the 0.1st and 99.5th percentile of each channel. The 16-bit result maps 0 to 1 onto 0 to 65535 on a fixed scale.

## Messages

The lines Preprocess shows under its buttons.

| When you see it | What it means | What to do |
|---|---|---|
| "Load a source with channels first, then Preview." | No source is loaded. | Load a source under **Source**. |
| "Load a source with channels first, then Process whole volume." | No source is loaded. | Load a source under **Source**. |
| The tooltip "Place a preview region first" on a grey **↻ Preview this region** | No preview box is placed. | Press **▭ Place a region to preview**. |
| "recipe changed — re-Preview" | A step changed after the last preview. | Press **↻ Preview this region**. |
| "degenerate intensity range — normalize collapses this region to 0 (preview region only)" | The region holds one flat brightness, often empty background. | Move the box onto tissue. |
| "Still finishing the previous processing — try again in a moment." | A run is still stopping. | Wait a few seconds. |
| "Processed whole volume — held in memory (not yet saved to disk)." | The run finished. | Judge it; extract with **Processed** showing to keep it. |
| "This recipe includes a contrast (CLAHE), depth-brightness, or resize step that can't stream yet — that's coming in the next update. For now, drop that step, or use a region Preview to see it on a smaller crop." | A prepared image is processed in blocks, which these steps cannot use. | Drop the step for this stack, or judge it with Preview on a region. |
| "That recipe includes a step that can't stream yet — nothing was changed." | The same refusal, during a run. | As above. |
| "Select a source in the list to keep this recipe with it." | You edited a recipe with no source selected. | Pick its source in the list. |
| "The unsaved recipe was built for 3 channels and skin has 2 — it was discarded rather than trimmed." | The held recipe does not fit the source you picked. | Build the recipe again for this source. |

## Problems

What to check when a step or a button looks wrong.

### Nuclei look hollow after the top-hat

The ball is smaller than the nuclei, so their middles count as haze. Raise **radius** above the largest nucleus radius, in voxels, and preview again.

### The processed image looks squashed or stretched in depth

The resample used a wrong voxel size. Check **Voxel size** against your acquisition settings, then process again. See [Voxel size](step1_load_voxel.md).

### Process whole volume is grey

No source with channels is loaded, or the original image file cannot be found. Its tooltip says which. For a moved file, see [Session](step1_session.md).

### Processed is grey

There is no processed version of the loaded source yet. Press **Process whole volume**.

### The preview and the whole stack look different

Read the amber lines under **↻ Preview this region**. The region's edges, a resample, the depth step on a thin region and CLAHE on a small region all differ. Judge the middle of a deep, typical region.

## Related

The guides around this one.

- [Voxel size](step1_load_voxel.md): the spacing the resample reads.
- [Draw & Extract](step1_draw_extract.md): where patches are cut, raw or processed.
- [Review & Library](step1_review_library.md): trimming and deleting a patch.
- [Session](step1_session.md): the workspace, the sources and a moved image file.
- [Terms used in Step 3](step3_terms.md): voxel size, anisotropy and other shared words.
