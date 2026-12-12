# Source — load an image stack

<!-- quick card | loading-a-source -->
**Load a source**

> Bring a source onto the canvas, one image layer per channel, to check it, process it and draw boxes.

1. Pick the stack in **Source**. It lists the sources added in Session.
2. Check **Order**: CZYX means channels first, ZCYX depth first.
3. Press **Load**. While the file is read, the button reads **Cancel**.
4. The line under the buttons names what loaded and how many channels it has.
5. **Unload** takes the image off the canvas again.

Tip: A stack prepared for large-data viewing opens from its prepared copy, without reading the whole file again.

Related: [Loading a source](#loading-a-source) · [Fix a scrambled image](#the-axis-order) · [Voxel size](step1_load_voxel.md)
<!-- /quick -->

<!-- quick card | the-axis-order -->
**Fix a scrambled image**

> A stack whose channels and depth are swapped looks scrambled: channels flicker past where slices should be.

1. Read the line beside **Order**. Guessed means Step 1 worked the order out from the stack's dimensions alone.
2. Pick the other order in **Order**: CZYX or ZCYX.
3. Press **Load** again.
4. Step 1 keeps your choice for this source, next session too.

Tip: A stack with one channel needs no order. The line beside **Order** then says single channel.

Related: [The axis order](#the-axis-order) · [Load a source](#loading-a-source)
<!-- /quick -->

<!-- quick card | a-stack-larger-than-memory -->
**Open a stack too big for memory**

> A stack larger than 60 % of the free memory, once decompressed, is not loaded whole: that would freeze napari.

1. Press **Load**. A window says the stack is larger than memory.
2. An uncompressed file offers **Load memory-mapped**: the file stays on disk and only what you view is read.
3. A compressed file offers only **Cancel load**.
4. For a compressed file, press **Prepare for large-data viewing** instead.

Tip: The source's row in Session shows its size in amber when it will not fit.

Related: [A stack larger than memory](#a-stack-larger-than-memory) · [Prepare a large stack](#prepare-for-large-data-viewing)
<!-- /quick -->

<!-- quick card | prepare-for-large-data-viewing -->
**Prepare a large stack**

> Convert a big stack once into a copy built for viewing. It pans and zooms smoothly and needs little memory.

1. Pick the stack in **Source**, check **Order** and the voxel size. No Load is needed first.
2. If you want, set the cores and memory it may use in **Large-data settings…**.
3. Press **Prepare for large-data viewing**. It runs in the background; the button reads **Cancel** meanwhile.
4. The copy then opens on the canvas. Boxes and Extract work on it.
5. Later, **Load** opens the copy directly.

Tip: The copy is kept in the workspace and can be large. Your original file is never changed.

Related: [Prepare for large-data viewing](#prepare-for-large-data-viewing) · [Large-data settings](#large-data-settings)
<!-- /quick -->

<!-- quick card | 3d-detail -->
**See finer 3D on big data**

> In 3D, napari draws a prepared stack at its coarsest level. The 3D detail slider sharpens it.

1. Switch the viewer to 3D with napari's 2D/3D button, bottom left.
2. Drag the **3D detail** slider left for a sharper level, right for a lighter one.
3. The line under the slider gives that level's size in voxels.
4. The far left loads the full stack into graphics memory.

Tip: **Progressive 3D (experimental)** streams detail in as you zoom instead. It is off by default: leave it off unless you need it.

Related: [3D detail](#3d-detail) · [Prepare a large stack](#prepare-for-large-data-viewing)
<!-- /quick -->

Source, at the top of Load & Adjust, loads one of your sources onto the canvas. For a stack too big for memory it makes a copy built for viewing.

## How loading works

Load reads a source into memory and shows it.

Pick a source in **Source** and press **Load**. Step 1 reads the file in the background, so napari stays responsive, and **Load** turns into **Cancel** until the read ends. The image then appears as one image layer per channel, drawn at its true proportions from the [voxel size](step1_load_voxel.md).

A load also fills the rest of Step 1: the recipe columns in Preprocess get one column per channel, Draw & Extract lists the channels, and Review & Library shows this source's patches.

A stack too big for memory is never read whole. Step 1 offers to read it in place, or you prepare it once for large-data viewing: a copy in the workspace that loads only what is on screen.

Quoted sentences (in straight double quotes) are exactly what the page says.

## Loading a source

Pick, check, load: the three controls at the top of Source.

1. **Source** lists the sources you added in Session, by the name you gave them. Picking one here picks it in Session too.
2. **Order** tells Step 1 which of the file's first two axes holds the channels. See *The axis order*.
3. **Load** reads the file. **Cancel**, while it reads, stops it and leaves the canvas as it was.

When the read ends, the line under the buttons says, for example, "✔ Loaded wound_d3 (2 channels) (transposed ZCYX→CZYX)". The end is there when Step 1 swapped the axes to put channels first. Each channel becomes a layer named after the source, for example `wound_d3_ch0`.

**Unload** removes the source's layers from the canvas and says "Source data unloaded". Loading another source unloads the first one.

**Leaving Step 1.** Opening another step takes the image off the canvas; see [Leaving Step 1](step1_session.md#leaving-step-1-and-coming-back).

**From a prepared copy.** A source already prepared for large-data viewing loads from its copy, without reading the file: "✔ Loaded wound_d3 from prepared large-data store (4 levels)". The copy is used only while it still matches the file; see *Prepare for large-data viewing*.

## The axis order

Which axis holds the channels, and how to fix a wrong guess.

A stack with several channels is stored with four axes. Step 1 needs to know which comes first: the channels (CZYX: channel, depth, height, width) or the depth (ZCYX). A wrong order mixes channels and slices, so the image looks scrambled.

Step 1 fills in **Order** when you pick a source, from the file's header alone:

- **Detected.** The file names its axes, as files saved by Fiji or with OME metadata do. Step 1 trusts that.
- **Guessed.** The file does not name them. Step 1 takes an axis of 8 or fewer as the channels and the larger one as the depth. When both are small or both are large, the smaller one is the channels; equal sizes give CZYX.
- **Single channel.** A stack with three axes has one channel and needs no order.

The line beside **Order** says which, with the order and the channel count, and asks you to confirm. It reads "not detected — confirm" while nothing has been read yet, or after you change the order.

Change **Order** and press **Load** again to fix a scrambled image. The line beside **Order** then reads, for example, *your choice: ZCYX*. Your choice is saved with the source and wins over every later guess, next session too. It also orients **Prepare for large-data viewing**, which needs no Load first.

Tip: Hover over **Order** for the same advice: "Axis order of the file. If the loaded image looks scrambled, change this and load again."

## A stack larger than memory

What Step 1 does with a stack that will not fit.

Before reading, Step 1 compares the stack's decompressed size with the free memory. Up to 60 % of the free memory, it reads the stack whole. Above that, it stops and opens a window titled "This stack is larger than memory". The line under the buttons says "⚠ Too large to load whole — see the dialog".

The window gives the numbers, for example "Decompressed it is 48 GB, and processing it would peak near 96 GB — more than this machine has free. Loading it whole would freeze napari." The peak counts four times one channel's size: processing works one channel at a time, on a 32-bit working copy.

**An uncompressed file.** The window says "It is stored uncompressed, so it can be read memory-mapped: pages stay on disk and only what you look at is paged in. No conversion needed." Press **Load memory-mapped** to view it that way.

**A compressed file.** The window says "It is compressed, so it cannot be memory-mapped, and Step 1 cannot load it whole on this machine." Only **Cancel load** is offered. Prepare the stack for large-data viewing instead.

The source's row in Session warns ahead: its size line turns amber when the stack will not fit.

## Prepare for large-data viewing

A copy of a big stack that loads only what is on screen.

**Prepare for large-data viewing** converts the source into a multiscale image: the full-resolution stack plus smaller copies, each half the size of the one before. The copy is cut into blocks, so a slice reads only the blocks it crosses.

In 2D napari shows the level that suits your zoom; in 3D it shows the coarsest, unless you sharpen it with **3D detail**.

The button works as soon as a source is picked: no Load first. Step 1 orients the copy from **Order** and writes the voxel size shown in Voxel size into it, so check both first. The conversion runs in the background; the button reads **Cancel** meanwhile, and the bar at the foot of Load & Adjust shows the progress.

When it ends, the copy opens on the canvas: "✔ Loaded wound_d3 for large-data viewing — 4 levels". Boxes, Extract, Preprocess and Review & Library all work on it. Your original file is never changed.

**Preparing again.** Pressing the button for a source whose copy is still current just opens the copy: "✔ Already prepared — loaded wound_d3 (4 levels)".

**When the file changes.** The copy remembers the file's size and date. Load then decides which to read:

| What it says | What it means |
|---|---|
| "⚠ This image file has changed since it was prepared — Step 1 is reading the original file, not the prepared copy." | The file's size changed: it was edited or re-saved. Step 1 reads the file. Prepare again to get the fast copy back. |
| "⚠ This image file has a new date but the same contents — Step 1 is still using the prepared copy." | Only the date moved, as after a copy or a sync. Nothing to redo. |
| "⚠ This image file may have changed since it was prepared — Step 1 is reading the original file to be safe. Re-Prepare to get the fast copy back." | Step 1 could not check the copy against the file. |

**Without the original file.** A prepared source still opens from its copy when its file is missing. You can draw, extract and trim, but Prepare and **Process whole volume** stay grey until you use **Find the original file…**. Its tooltip says "Point Step 1 back at the original image file first (“Find the original file…”)".

Note: Process whole volume on a prepared copy streams the result to disk, but cannot yet stream every recipe step. See [Preprocess](step1_load_preprocess.md).

### Large-data settings

How much of your computer the conversion uses, saved per workspace.

Press **Large-data settings…** to open the window. The line under its title gives your machine, for example "Detected: 20 cores · 512 GB RAM (480 GB free)". Then: "Choose how much of your machine to use when converting a big stack for smooth viewing. A faster preset uses more cores and memory."

| Setting | What it does | Default |
|---|---|---|
| **Preset** | **Safe** uses 1 worker; **Balanced** up to 4 cores; **Fast** every core; **Custom** lets you set the rest by hand. All write the same copy. | **Balanced** |
| **Parallel workers** | How many blocks are converted at once. More is faster and uses more memory. | from the preset |
| **Block size** | The block's depth × height × width, in voxels. Shallow, wide blocks keep scrolling through slices fast. | 32 × 128 × 128 |
| **Coarsening factor** | How much each smaller level shrinks, 2 to 4. | 2 |
| **Smallest overview (min size)** | Levels stop once an axis would fall below this many voxels. | 256 |

The line under the settings estimates the peak memory. A preset never plans more workers than fit in a quarter of the free memory; the line then says how many cores it holds back. Press **OK** to keep the settings for this workspace.

## 3D detail

Sharpen the 3D view of a prepared stack.

In 3D, napari draws a multiscale image at its coarsest level, so it looks blurred. With a prepared stack shown in 3D, a **3D detail** slider appears under the buttons.

Left is sharper and needs more graphics memory; right is coarser and lighter. The line under it gives the level's size, for example `241×512×512 voxels`, and warns at the sharpest level that it loads the full volume into graphics memory.

The slider acts on 3D only: in 2D napari picks the level for your zoom, as before.

**Progressive 3D (experimental).** Ticked, it streams sharper detail into the 3D view as you zoom, instead of one fixed level. It is off by default and the 3D detail slider is the proven way. With it on, a **Zoom depth** list sets how much of the depth the sharpened region covers.

## Under the hood

What loading and preparing read and write.

- A load reads the TIFF on a background thread. A memory-mapped load reads the file in place, page by page.
- The decision to read whole uses the header only: decompressed size against 60 % of the free memory.
- A prepared copy is an OME-Zarr folder in `artifacts/step1/largedata/`, named after the source, with zstd compression. It records the source file's size and date, and the voxel size it was made with.
- **Order** is saved on the source's record as its axis order; Load and Prepare both read it.
- One Step 1 job runs at a time: while a load or a Prepare runs, the rest of Load & Adjust is locked.

## Messages

What each Source line means, and what to do.

| When you see it | What it means | What to do |
|---|---|---|
| "⚠ No file selected" | No source is picked. | Pick one in **Source**. |
| "⚠ File not found" | The file is gone and the source has no prepared copy. | Use **Find the original file…**. |
| "⚠ Failed to read: …" | The file could not be read; the end gives the reason. | Check the file opens in Fiji. |
| "⚠ Too large to load whole — see the dialog" | The stack is larger than memory. | Choose in the window. |
| "⚠ Set a workspace first — large-data stores live under it" | Prepare needs a workspace. | Pick one in Session. |
| "⚠ Set a workspace to save large-data settings" | The settings are saved per workspace. | Pick one in Session. |
| "⚠ Failed to prepare: …" | The conversion stopped with an error. | Read the reason; check the disk space. |
| "⚠ Prepared but could not open store: …" | The copy was written but did not open. | Prepare again. |
| "Cancelling — finishing the current write…" | You pressed **Cancel** during a Prepare. | Wait a moment. |

## Problems

What to check when a source looks wrong.

### The image looks scrambled

Channels and depth are swapped. Change **Order** and press **Load** again.

### The image is squashed or stretched in depth

The voxel size is wrong, most often Z. See [Voxel size](step1_load_voxel.md).

### Prepare for large-data viewing is grey

No source is picked, a Step 1 job is running, or the source's original file is missing (then use **Find the original file…**).

### The 3D view is blurred

Napari shows the coarsest level in 3D. Drag **3D detail** to the left. The slider shows only for a prepared stack, in 3D, with **Progressive 3D (experimental)** off.

## Related

The guides around Source.

- [Session](step1_session.md): the workspace, adding and naming sources, a moved file.
- [Voxel size](step1_load_voxel.md): check the size of one voxel before you prepare or extract.
- [Preprocess](step1_load_preprocess.md): build a recipe and process the stack.
- [Draw and extract](step1_draw_extract.md): draw boxes and cut patches.
