# Patch Selection

<!-- quick card | ticks-are-the-extraction-scope -->
**Pick the patches to extract**

> Tick finished patches to cut into training pairs: 2D slices, each with your objects (cells, nuclei, whatever you segmented) on it.

1. Only patches you pressed **Finalize Labels** on, in Curation, are listed here.
2. Tick each patch to cut. **All** ticks every patch; **None** takes every tick off.
3. Press **Extract Training Pairs**. Each row then counts its lateral (top-down) and axial (side) pairs.
4. The line under the list adds up every pair on disk.
5. Then set up the round in **Training Configuration** and **Fine-Tuning**.

Tip: Ticks only choose what Extract cuts. Training reads every pair on disk, ticked or not.

Related: [Read a row's counts](#what-a-row-shows) · [Set the train / validation split](#train--validation-split) · [Fine-Tuning](step3_model_refinement_fine_tuning.md)
<!-- /quick -->

<!-- quick card | what-a-row-shows -->
**Read a row's counts**

> Each row says how many training pairs the patch has, and whether they are out of date.

1. A new row reads no pairs yet. Extract the patch to make its pairs.
2. Then the row counts its lateral pairs (top-down slices) and axial pairs (side slices).
3. The lateral count turns amber under 20: that patch adds little to the lateral model.
4. An amber Stale line under the row: you curated the patch after extracting. Tick it and extract again.
5. An amber Mixed settings line: it was cut with other **Extraction Settings**. Extract it again.

Tip: Hover over a row to read its whole line. Extracting a patch again replaces its pairs.

Related: [Pick the patches to extract](#ticks-are-the-extraction-scope) · [Extraction settings](#extraction-settings) · [Messages](#messages)
<!-- /quick -->

<!-- quick card | train--validation-split -->
**Set the train / validation split**

> Some slices never train. The loss on them shows how the model does on slices it has not seen.

1. Open **Extraction Settings** under the list. **Train / Validation Split** is inside.
2. **Train fraction** is the share that trains: 0.8 keeps one slice in five back.
3. Leave **Keep neighbouring slices together** ticked. Slices next to each other are near copies.
4. **Chunk size** is how many neighbouring slices go to one side together: 10 by default.
5. The split is made when you press **Start Training**, so no new extraction is needed.

Tip: With **Fine-tune Both**, the lateral and axial models each get their own split.

Related: [Extraction settings](#extraction-settings) · [The split in detail](step3_model_refinement_training_config.md#train--val-split)
<!-- /quick -->

Pick the finalized patches to cut into training pairs, and see what is already on disk to train on. The training words used here are defined in [Terms used in Step 3](step3_terms.md#training).

## What “finalized” means

Only finalized patches are listed, and why.

**Finalize Labels**, in Curation, saves a patch's 3D objects as the ones training reads. Patches still accepted, curating or earlier are not listed. Half-curated objects would teach the model your unfinished errors. **Accept Volume** first is optional; Finalize does not need it.

If none is finalized yet, the list says:

"No finalized patch yet."

"Finalize a patch in Curation to train on it. Accepted and curating patches are not listed."

## What a row shows

A row's picture, name, status and pair counts.

Each row has a tick, a small picture of the patch, its name and its status. The picture is the one the Session and Curation lists show. Two small chips count its [training pairs](step3_terms.md#training-pair):

| The chip says | Meaning |
|---|---|
| "no pairs yet" | No pairs on disk for this patch. |
| "3 lateral" | How many lateral (XY) pairs **Extract Training Pairs** wrote for it. The chip turns amber under 20; hover the row for the whole sentence. |
| "900 axial" | How many axial (XZ and YZ) pairs it wrote for it. |

The amber mark under 20 lateral pairs is a working default, not a measured threshold. Such a patch adds little next to the others.

Two more amber lines can appear under a row. Hover the row for the whole sentence.

| The line says | Meaning |
|---|---|
| "⏱ Stale — re-extract before training." | You curated the patch again after its pairs were extracted, so the pairs on disk are older than its objects. |
| "⚠ Mixed settings — re-extract to match." | The patch was extracted with other settings than those in **Extraction Settings** now. |

Extracting again replaces the patch's pairs.

## Ticks are the extraction scope

Ticks choose what Extract cuts, never what trains.

The line under **Patch Selection** says it in short: "Finalized patches. Ticked patches are the ones Extract Training Pairs runs on; every extracted pair trains."

Tick the patches **Extract Training Pairs** should run on. Training reads every pair on disk, from every patch that has pairs, ticked or not.

- **All** ticks every patch; **None** takes every tick off. Ctrl+A in the list ticks every patch too.
- Under the buttons a count reads like this: "2 of 5 ticked".
- Under the count, one line says what training would read: "Will train on: 543 lateral + 1,280 axial pairs on disk, from 3 patches." With nothing extracted it says "Will train on: nothing yet."
- Under 100 lateral pairs on disk, an amber block follows: "⚠ Lateral pairs are few (40) — the lateral model may barely change." That 100 is a working default too.
- With no tick, **Extract Training Pairs** says why: "Extract needs a ticked finalized patch."

## How to pick

Pick patches that span the tissue you will predict on.

No number of patches is known to be enough for every tissue. Pick patches that differ in what matters for your data: depth in the epithelium, region, staining brightness. The two amber marks above are the panel's only counts.

Validation pairs come from these same patches. The validation loss therefore cannot tell you how the model does on tissue unlike them.

## Extracting training pairs

Why the pairs are 2D planes, and what Extract writes.

Cellpose is a 2D segmenter, but your data is 3D. Refinement trains two separate 2D models: one for top-down (XY, lateral) planes, one for side (XZ, YZ, axial) planes. The 3D reconstruction then combines their predictions.

The side planes get their own model because cells look different there. One axis of a side plane runs along Z, sampled at the Z step. That step is usually larger than the XY pixel size, and the microscope blurs more along Z. Cells there look squashed or stretched, and softer, than from the top.

**Extract Training Pairs** cuts every XY, XZ and YZ plane of each ticked patch. It keeps the planes that pass the knobs below and cleans each plane's objects. It then saves each plane as an image and mask pair of TIFF files.

The image keeps every channel of the patch. Planes are cut from the full-size patch at its own voxel grid; nothing is resampled.

Under the hood:

- Each patch gets a folder under `artifacts/step3/refinement/pairs/`, inside the run's own `refinement` folder in a named run.
- In it, lateral pairs sit in a folder named `spatial` (an older name), side pairs in `axial`.
- Files are named by view and plane number: `xy_0012_img.tif` with `xy_0012_mask.tif`.
- A `manifest.json` in the `refinement` folder records every setting and each patch's counts. Later you can tell exactly how the pairs were made.

## Extraction settings

Where the extraction knobs and the split live.

**Extraction Settings**, under the list, is a folded block; click its title to open it. It holds a one-line summary of the current settings, the **Configure per-orientation params…** button and **Train / Validation Split**. The **Extract Training Pairs** and **Clear…** row, with its bar and line, stays pinned at the foot of the column.

**Configure per-orientation params…** opens a window with two columns, **Lateral (XY)** and **Axial (XZ + YZ)**. A side plane is only as tall as the patch is deep, so it holds fewer, smaller objects. Its defaults are therefore lower. **Save** keeps the values for this workspace; **Reset to defaults** restores the defaults below.

## The knobs (each appears in both columns)

Which planes become pairs, and how objects are cleaned.

Each knob appears once in each column. The defaults:

| Knob | Lateral | Axial |
|---|---|---|
| **Min labels per slice** | 3 | 2 |
| **Edge buffer** | 5 | 20 |
| **Slices per patch (0 = all)** | 0 | 0 |
| **Min distance** | 3 | 5 |
| **Remove boundaries** | on | on |
| **Relabel components** | on | on |
| **Min region size (px)** | 100 | 50 |
| **Smoothing disk size** | 1 | 1 |
| **Expand labels (px)** | 0 | 0 |

### Min labels per slice

A plane is kept only if at least this many objects cross it, counted before cleaning. Planes with few objects teach little about telling neighbours apart. A side plane is only as tall as the patch is deep, so it holds fewer, smaller objects. The axial default is therefore lower.

### Edge buffer

Planes within this many planes of the patch's edge are skipped, along the axis the view cuts. Objects there are often cut off by the patch boundary. Lateral planes are cut along Z, often under 100 planes deep, so the lateral default is small. Side planes are cut along Y or X, usually far longer.

### Slices per patch

The most planes kept per view of each patch; 0 keeps every plane that passes. Above 0, the planes are picked evenly across the stack, not from one end. A cap of 50 among 200 valid planes keeps every fourth one.

The cap counts per view. Axial covers XZ and YZ, so an axial cap of N keeps up to 2N planes per patch. For exactly 100 axial planes per patch, set 50. Lateral has one view, so its cap is exact.

### Min distance

The smallest step between two kept planes of one view. At the default **Slices per patch (0 = all)**, 0, it does nothing.

It applies only when **Slices per patch (0 = all)** is above 0 and below the number of valid planes. Even then, it acts only if the even picks fall closer than this. Those extra picks are dropped, so fewer planes than the cap are kept.

### Mask cleaning

Each kept plane's objects are cleaned before saving, in this order. The image itself is not changed.

1. **Remove boundaries** clears each object's outermost ring of pixels. Each of two touching objects loses its ring, so they end 2 pixels apart.
2. **Relabel components** gives each separate piece of an object its own number.
3. **Min region size (px)** drops pieces smaller than this many pixels.
4. **Smoothing disk size** opens, then closes, each object with a disk of this radius in pixels. Radius 1 trims 1-pixel spurs and fills 1-pixel notches, such as the steps of objects curated at half size.
5. **Expand labels (px)** grows each object outward by this many pixels. Growth stops where it meets a neighbour, so objects never merge.

### Remove boundaries over several rounds

**Remove boundaries** is meant for a first round on raw Cellpose output. Its cost: the model learns objects 1 pixel smaller all round than you drew them. Its predictions seed the next round's objects, so the shrink compounds unless you correct every boundary.

Cellpose itself needs no gap: it tells objects apart by their numbers.

Two fixes, then: untick **Remove boundaries** once your objects are curated, or give the pixel back with **Expand labels (px)**. The window's own advice is 1 when **Smoothing disk size** is 0, and 2 when it is 1 or more. Higher values make objects bigger than you drew them, growing into the background only.

## Worked example: 100 axial slices per patch?

How the axial knobs add up on one patch.

Take a patch of 80 × 512 × 512 voxels (Z × Y × X). In the **Axial (XZ + YZ)** column, set **Slices per patch (0 = all)** to 100. Leave **Min labels per slice** at 2 and **Edge buffer** at 20.

| Step | XZ planes (cut along Y) | YZ planes (cut along X) |
|---|---|---|
| Every plane | 512 | 512 |
| After an edge buffer of 20 | 472 | 472 |
| With at least 2 objects (say 80 %) | about 378 | about 378 |
| After a cap of 100 | 100, evenly spread | 100, evenly spread |

That makes about 200 axial pairs from this patch. With the cap at 0, every valid plane stays: about 756. The **Lateral (XY)** column counts on its own.

## Re-extraction is patch-safe

Extracting again touches only the ticked patches.

Only the ticked patches are extracted again. Other patches keep their pairs on disk, and the manifest keeps their counts.

If you change the settings between extractions, the patches you did not extract again keep the old ones. An amber line, "⚠ Mixed settings — re-extract to match.", appears under their rows. A window warns you the next time you extract.

## Running extraction (the button)

What Extract shows while it runs and when it ends.

Tick the patches in **Patch Selection**, then click **Extract Training Pairs**. With no tick, the line under the button says "Extract needs a ticked finalized patch."

While it runs, the button becomes **Cancel Extraction**, which stops it within a moment. The bar and the line under it show the progress: "Extracting slice 12/40… [0:12 | 0:30]". The ticks, the list and every setting are locked until it finishes.

When extraction finishes:

- The line under the bar reads like this: "Training pairs ready [0:30] · 3,200 lateral + 1,280 axial = 4,480 pairs from 3 patches"
- Each row's chips count that patch's pairs, and the Will-train-on line under the list follows.
- **Clear…**, next to the extract button, deletes every patch's pairs from disk after a confirmation. Use it after a big change to the cleaning settings.

A patch that has no pairs yet says so on that line: "WholeScale_patch_3.tiff has no pairs yet; Extract makes them. Last extraction: never."

## Train / validation split

Which extracted pairs train the model, and which score it.

**Train / Validation Split** sits in **Extraction Settings**, below the summary. It holds **Train fraction**, **Chunk size** and **Keep neighbouring slices together**. It decides which pairs train the model and which are held back to give the [validation loss](step3_terms.md#validation-loss).

Validation pairs come from the same patches as training pairs, in chunks of neighbouring planes. The validation loss therefore measures new planes of tissue the model has seen, not new patches. [The split in detail](step3_model_refinement_training_config.md#train--val-split) explains each control.

## Messages

What each line in this section means, and what to do.

| When you see it | What it means | What to do |
|---|---|---|
| "Extract needs a ticked finalized patch." under the extract button | No patch in the list is ticked. | Tick a patch, or press **All**. |
| "⏱ Stale — re-extract before training." under a row | The patch's 3D objects were saved again since the last extraction, so its pairs miss the new edits. | Tick the patch and extract it again before training. |
| "⚠ Mixed settings — re-extract to match." under a row | The patch was extracted with other settings than those on screen. The model would train on objects cleaned two ways. | Extract the patch again with the current settings, or accept the mix in the window that asks when you extract. |
| "⚠ Lateral pairs are few (40) — the lateral model may barely change." under the list | Fewer than 100 lateral pairs are on disk. | Finalize and extract more patches. |
| "No lateral pairs on disk — the lateral model has nothing to train on." under the list | Only axial pairs are on disk. | Extract a patch, or set **Mode** to **Fine-tune Axial**. |

## Problems

What to check when the list or the extraction misbehaves.

### No patches show up

No patch is finalized yet. In **Curation**, finish a patch and click **Finalize Labels**; **Accept Volume** first is optional. If a patch should be listed but is not, read its status word in the **Predict + Reconstruct** patch list. It should read `finalized`.

### Nothing extracted

**Min labels per slice** may be higher than your planes allow. Or **Edge buffer** may cover the whole stack along one axis. The console, the terminal napari runs in, prints each view's candidate and valid plane counts per patch.

## Related

The other Model Refinement guides, and where to finalize.

- [Training Configuration](step3_model_refinement_training_config.md): preset, epochs, learning rate, batch size and the Cellpose settings.
- [Fine-Tuning](step3_model_refinement_fine_tuning.md): what happens after the extracted pairs are ready.
- [Accept and finalize](step3_curation_curate.md#accept-and-finalize): how a patch gets finalized, so it shows in this list.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
