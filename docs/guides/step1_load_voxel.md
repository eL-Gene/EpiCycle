# Voxel size — the physical size of one voxel

<!-- quick card | how-the-voxel-size-works -->
**Check the voxel size**

> One voxel's depth, height and width in µm. Every length, area and volume measured later depends on it.

1. Pick the source in Sources. The **Z**, **Y** and **X** boxes show its size.
2. The line under the boxes says where the numbers came from.
3. Compare them with your microscope's settings: **Z** is the step between slices, **Y** and **X** the pixel size.
4. Right: nothing to do. Wrong: type the real values.

Tip: A wrong size stops nothing. It skews every later measurement by the same factor, so check it once per source, before you extract.

Related: [Where the numbers come from](#where-the-numbers-come-from) · [Type the real values](#typing-a-value) · [Voxel size in Terms, Step 3](step3_terms.md#voxel-size)
<!-- /quick -->

<!-- quick card | z-assumed -->
**Confirm an assumed Z**

> The file gave no step between slices, so Z was filled in. Every depth and volume measured later depends on it.

1. The line under the boxes says Z assumed.
2. Compare **Z** with your acquisition settings.
3. If it is wrong, type the real step in **Z** and press **Enter**.
4. If it is right, click in **Z** and press **Enter**. The line then says it is your value.

Tip: **Tab** only moves on: it never confirms Z. Once you confirm, Steps 3 and 4 stop marking the size as Z assumed.

Related: [Z assumed](#z-assumed) · [Where the numbers come from](#where-the-numbers-come-from)
<!-- /quick -->

<!-- quick card | typing-a-value -->
**Type the real values**

> Your own values replace the file's for this source. Steps 3 and 4 read them for its patches.

1. Click in **Z**, **Y** or **X** and type the value in µm.
2. Press **Enter** or **Tab**, or click elsewhere: the values are saved for this source.
3. The line under the boxes then says it is your value.
4. To go back to the file's values, press **↺**, right of the **X** box.

Tip: Steps 3 and 4 take the new size when they next read the folder. Features they measured at the old size go out of date there.

Related: [Typing a value](#typing-a-value) · [Where the size goes](#where-the-size-goes) · [Set spacing in Step 3](step3_session.md#set-spacing)
<!-- /quick -->

<!-- quick card | the-file-changed -->
**Take the file's new values**

> The file now gives another size than the one recorded, for example after you re-saved it calibrated.

1. The line under the boxes says file now says, then the file's numbers.
2. The recorded values stay in use until you choose.
3. Press **↺**, right of the **X** box, to take the file's values.
4. The line then says detected from file.

Tip: A new size over 50 µm a pixel is a print resolution, not a microscope's: ↺ does not offer it.

Related: [The file changed](#the-file-changed) · [Messages](#messages)
<!-- /quick -->

Voxel size holds one voxel's depth (Z), height (Y) and width (X) in µm, for the source picked in Sources. Step 1 reads it from the file; you check it, and correct it when it is wrong.

## How the voxel size works

One voxel's size turns voxel counts into µm.

A voxel is the 3D pixel of your stack. **Z** is the step between two slices; **Y** and **X** are the pixel size within a slice. Most microscopes step further between slices than the pixel size, so Z is usually the largest.

The line under the boxes says by how much, for example "aspect ratio: Z is 3× coarser than XY": the stack's [anisotropy](step3_terms.md#anisotropy).

Picking a source in Sources fills the boxes with its size, before any Load. The line under the boxes always says where it came from; see *Where the numbers come from*.

**What it changes in Step 1.** The viewer draws the image at its true proportions, and the scale bar reads µm. Boxes stay in voxels: the size only draws them in proportion.

The shared resample step in Preprocess works from it, and a prepared copy keeps it. The capture view in Review & Library draws each patch at the size Steps 3 and 4 would use.

**What it changes later.** Steps 3 and 4 read the source's size for every patch cut from it. Their volumes, surfaces, lengths and widths in µm all scale with it. A Z twice too small makes every object look half as tall.

Quoted sentences (in straight double quotes) are exactly what the page says.

## Where the numbers come from

Which size the boxes show, and how a file gives one.

Step 1 shows the first of these that the source has:

1. **Your value**: a size you typed or confirmed.
2. The recorded size: a size read from the file earlier and recorded for the source.
3. A prepared copy's size, while the source is shown from its copy: the size it was prepared with.
4. **The file's header.**
5. **Nothing**: the source is unknown.

**Reading the header.** Step 1 reads the header only, never the pixels, and once per file until the file's date changes. OME metadata (an OME-TIFF) comes first: the physical sizes of Z, Y and X, each in its own unit. Otherwise Z comes from ImageJ's slice spacing, and Y and X from the TIFF resolution tags.

Those tags count only in a real length unit: ImageJ's unit, else the TIFF's centimetres, millimetres, micrometres or nanometres. A resolution in inches, or with no unit, gives no size: it is a print setting, not a microscope's.

**When the header has no Z.** A stack ImageJ or Fiji saved with more than one slice and no slice spacing has a Z of 1 unit: ImageJ leaves the spacing out when it is 1. The line then says "detected from file (Z assumed)".

Otherwise a missing Z is filled with the pixel size, and the line says "detected from file (Z assumed = XY)". This is rarely right for a confocal stack.

**The 50 µm ceiling.** A pixel size over 50 µm read from a header is never used or recorded. It is almost always a print resolution: 72 dots per inch read as centimetres is 352.8 µm a pixel. The boxes keep their placeholder, and the line says so. A value you type has no ceiling.

**No size at all.** The boxes show 1, 1 and 1 and the line says "— unknown (1 µm assumed)". The viewer and the scale bar then work in pixels.

## Z assumed

A Z the file did not measure, and how to confirm it.

Z assumed means the file gave no step between slices: Z is ImageJ's default of 1 unit, or the pixel size. Steps 3 and 4 show the size in amber with the words Z assumed, until you confirm or correct it here.

Hover over the line under the boxes for what to do. For ImageJ's default it says, for example, "The file records no slice spacing, so Z is ImageJ's default of 1 µm. If your slices are a different distance apart, type the Z step; if 1 µm is right, press Enter in the Z box to confirm it."

For a Z set to the pixel size, it says: "Z was set equal to the pixel size. Type the Z step, or press Enter in the Z box to confirm it."

**To confirm.** Click in **Z** and press **Enter**, even with the same number. The size becomes yours: the line says "your value · ↺ to restore detected", and Steps 3 and 4 drop Z assumed. A digit, an arrow key or the mouse wheel in **Z** counts too.

**What does not confirm.** **Tab** through the box, or a click elsewhere, leaves Z assumed: passing through a box is not a decision.

Warning: A wrong Z makes every volume wrong by the ratio of the true step to the assumed one, and stretches or squashes every shape along Z.

## Typing a value

Your values, saved for this source.

Click in **Z**, **Y** or **X** and type a value in µm, from 0.001 to 1000, to 3 decimals. While you type, the line says "edited by hand · ↺ to restore detected". Press **Enter** or **Tab**, or click elsewhere: Step 1 saves the three values for this source, and the line says "your value · ↺ to restore detected".

Your values replace whatever was there, the file's included, and come back each time you pick the source.

Typing 1, 1 and 1 saves no size: the source is then unknown, not 1 µm. The next time you pick it, Step 1 reads the file's size again and records it.

**↺** (the round-arrow button right of the X box) puts back the file's values and drops yours. It reads the file's header again; for a source opened from a prepared copy, it puts back the size that copy was made with.

When the file cannot be read, a size read from it earlier stays; with none, the boxes go back to unknown.

The viewer, the boxes and any preview region follow a new size at once.

## The file changed

When the file now gives another size than the one recorded.

A size read from the file is recorded for the source. Steps 3 and 4 use the recorded one. The file may later give another size, after a calibrated re-save in Fiji, for example. The recorded size then stays in use.

The line under the boxes adds "file now says 0.5/0.2/0.2 µm, ↺ to use it".

Press **↺** to take the file's new size. When the new size has no Z of its own either, the line names only its pixel size: "file now says 0.2 × 0.2 µm (Z assumed), ↺ to use it".

When the file cannot be read now (moved, or its tags removed), the line says "recorded for this source": the recorded size is still the one your patches use.

## Where the size goes

What the size is recorded with, and who reads it.

**On the source.** The size is saved on the source's record in the workspace, with where it came from: read from the file, typed by you, or unknown. The patch files carry no size of their own.

**When a file's size is recorded.** At the first extract from a new source, Step 1 records the size the boxes show. For a source you have already worked with that has none yet, it records the file's size as soon as you pick it.

Neither ever changes a size the source already has: to change it, type the new value or press **↺**.

**Extract after picking another source.** The boxes follow the source picked in Sources, which may not be the one loaded. Extract then records the loaded image's own size, never the boxes'.

**Steps 3 and 4.** They look up the source's size for each patch when they read the folder, and show where it came from (*from Step 1*). A size set there with **Set spacing…** wins over Step 1's.

A size you change here reaches them the next time they read the folder; their features measured at the old size go out of date.

**Processed patches.** A patch cut from the processed image does not take the source's size. What it gets depends on where the processed image lives:

- Processed in memory (a source loaded whole): no processed copy is written, so the patch has no size at all. Steps 3 and 4 run it in voxels. Give it its size in Step 3 with **Set spacing…**.
- Processed for a prepared source (streamed to disk): the patch takes the processed copy's size, the one the boxes showed at that Process, after any resample. Changing the size here does not reach it. **Process whole volume** with the same recipe shows that same copy again, still at the old size. Set the size in Step 3 with **Set spacing…**.

**Prepared copies.** **Prepare for large-data viewing** writes the size the boxes show into the copy. Check it before you prepare.

## Under the hood

What Step 1 stores, field by field.

- The source's record in `step1_state.json` (schema version 2) holds `voxel_size`, as `[z, y, x]` in µm, and `voxel_size_source`: `detected` (read from the file), `user` (typed or confirmed) or `unknown`.
- `voxel_z_from_xy` is true when the file did not measure Z: filled from the pixel size, or ImageJ's default. Steps 3 and 4 show Z assumed only for a `detected` size with this mark.
- Earlier versions saved a size read from the file as typed. The first time you pick such a source, Step 1 reads its header once. When the two agree to 3 decimals, the size is marked as read from the file again, and may then show Z assumed in Steps 3 and 4.
- A size typed or confirmed is marked checked, so that one-time check never touches it.
- The tifffile library writes the same ImageJ mark into its files as ImageJ does, under its own version 1.11a, with no rule about a missing spacing. Step 1 therefore applies ImageJ's depth of 1 unit only to files whose mark is not 1.11a; the others keep Z = XY.
- Steps 3 and 4 keep the sizes set with **Set spacing…** in `patch_spacing.json`, at the top of the workspace.

## Messages

What the line under the boxes says, and what to do.

| When you see it | What it means | What to do |
|---|---|---|
| "— load a source to read spacing" | No source is picked yet. | Pick one in Sources. |
| "detected from file" | Read from the file's header. | Compare with your microscope's settings. |
| "detected from file (Z assumed)" | An ImageJ or Fiji stack with no slice spacing: Z is ImageJ's default depth of 1 unit, not a measured step. | Type the real Z, or confirm it with **Enter** in **Z**. |
| "detected from file (Z assumed = XY)" | No slice spacing: Z was set to the pixel size. | Type the real Z, or confirm it with **Enter** in **Z**. |
| "file now says 0.5/0.2/0.2 µm, ↺ to use it" | The recorded size stays in use; the file now gives another. | Press **↺** to take it, or leave it. |
| "recorded for this source" | The file gives no size now; the size read from it earlier still holds. A *Z assumed ·* before it means its Z was not measured. | Nothing, unless the size is wrong. |
| "read from file: a pixel size over 50 µm, likely print resolution — not recorded; type the real values" | The header gives a print resolution. Nothing was recorded; **Enter** on the boxes as they are keeps nothing. | Type all three real values. |
| "recorded for this source · the file now says a pixel size over 50 µm, likely print resolution" | The recorded size still holds; ↺ does not offer the file's. | Nothing. |
| "the file's Z step (2000 µm) is out of range — type the values" | The pixel size is usable, but the Z step is outside 0.001-1000 µm, so nothing was taken. | Type all three values. |
| "your value is over 50 µm — likely a print resolution; type the real values" | A size an older version saved as typed that looks like a print resolution. It is still used. | Type the real values. |
| "your value · ↺ to restore detected" | Typed or confirmed by you, now or earlier. | Nothing. |
| "edited by hand · ↺ to restore detected" | You are changing the values now. | Leave the box to save them. |
| "— unknown (1 µm assumed)" | The file records no size. Patches from it measure in voxels. | Type the real values if you know them. |

## Problems

What to check when a size looks wrong.

### The image is squashed or stretched in depth

Z is wrong. Compare it with your acquisition settings and type the real step.

### The size is in the hundreds of µm

The file gives a print resolution. Step 1 does not take it; type the real values.

### Steps 3 and 4 still say Z assumed

The size was never confirmed: **Tab** and clicking elsewhere do not confirm. Click in **Z** here and press **Enter**.

### Step 3 shows voxels in amber for a patch

The patch's source has no size in Step 1. Type it here; Step 3 reads it when it next reads the folder. See [the voxel size in Step 3](step3_session.md#the-voxel-size).

### I changed the size, but Step 3 still shows the old one

Step 3 reads Step 1's size when it reads the folder, when you switch runs and when you come back to Step 3. A size set with **Set spacing…** in Step 3 wins over Step 1's.

## Related

The guides that use the voxel size.

- [Load a source](step1_load_source.md): load a stack and prepare a large one.
- [Preprocess](step1_load_preprocess.md): the shared resample works from the voxel size.
- [Session in Step 3](step3_session.md#the-voxel-size): how Step 3 picks each patch's size.
- [Terms used in Step 3](step3_terms.md#voxel-size): voxel size and anisotropy.
