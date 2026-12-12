# Session — the workspace and your sources

<!-- quick card | the-workspace -->
**Open or start a workspace**

> The workspace is the project folder every step reads and writes. Your patches and their records go in it.

1. Press **Browse** under Workspace and pick a folder. An empty folder starts a new project.
2. The line under the field says what Step 1 found in the folder.
3. Steps 2 to 5 take the same folder the first time you open them.
4. When napari opens again, Step 1 opens this folder by itself.

Tip: Keep the workspace apart from your raw images. Step 1 writes only into the workspace, never into your image files.

Related: [The workspace](#the-workspace) · [What the folder holds](#under-the-hood) · [Add your image stacks](#sources)
<!-- /quick -->

<!-- quick card | sources -->
**Add your image stacks**

> A source is one of your image stacks, listed in this project. Adding one copies nothing and cuts nothing.

1. Press **+ Add** beside Sources and pick a folder of TIFF files.
2. Each TIFF in the folder gets a row: its name, its file, its dimensions and its patch count.
3. A row with 0 patches is normal: you cut patches later, in Draw & Extract.
4. Click a row to pick that source, then load it in Load & Adjust.

Tip: Only sources you work with come back next session: named, given a voxel size, order or recipe, prepared or extracted.

Related: [Sources](#sources) · [Load a source](step1_load_source.md)
<!-- /quick -->

<!-- quick card | naming-a-source -->
**Name a source**

> The name you give a source starts the name of every patch cut from it.

1. Click the source's row under Sources.
2. Type a short name in **Name**, then press **Enter** or click elsewhere.
3. The line under the field shows the next patch names, numbered on from the patches already on disk.
4. The file keeps its own name. Only the label in Step 1 changes.

Tip: Patches already extracted keep their names. Pick a name you will still recognise in a figure months from now.

Related: [Naming a source](#naming-a-source) · [Sources](#sources)
<!-- /quick -->

<!-- quick card | find-the-original-file -->
**Reattach a moved image file**

> Point a source back at its image file after the file was moved, renamed or left behind in a copy.

1. A source whose file is gone says source moved, in amber, in its row.
2. Press **Find the original file…** under **Load**, or right-click the row.
3. Pick the file. With the same dimensions it is reattached at once.
4. Other dimensions but the same file size: Step 1 asks first. Neither: it is refused.

Tip: A prepared source still opens from its copy, but **Prepare for large-data viewing** and **Process whole volume** stay grey.

Related: [Find the original file](#find-the-original-file) · [Moving a project](#moving-a-project-to-another-computer)
<!-- /quick -->

<!-- quick card | session-summary -->
**Read the box counters**

> Three counters under Session Summary. They update after an extract, a snap, a trim or a delete.

1. **staged**: the patches your last Extract wrote. They are on disk.
2. **captured**: the other patches in the Review & Library list, on disk too.
3. **new**: the boxes in the Draw & Extract list, minus the staged ones.
4. Adding a box does not update them; the next extract does.

Tip: Every patch is saved the moment Extract writes it. Boxes you never extracted are gone when napari closes.

Related: [Session Summary](#session-summary) · [Leaving Step 1](#leaving-step-1-and-coming-back)
<!-- /quick -->

Session holds the project folder, the image stacks you work from and three counters for your boxes. Pick the workspace first: every later step reads it.

## How Session works

Session is where a Step 1 project starts.

The workspace is the project folder. Everything Step 1 writes goes inside it: the patches you extract, a small record beside each one saying where it came from, and Step 1's own record of your sources and settings. Steps 2 to 5 read the same folder.

A source is one of your original image stacks, as a TIFF file. Step 1 lists it and remembers how you set it up; the file itself is never copied or changed. A [patch](step3_terms.md#patch) is a 3D crop you cut from a source with a box. Patches are what the later steps segment.

The usual order runs down the panel:

1. **Session**: pick the workspace, add your stacks, name each one.
2. **Load & Adjust**: load a source, check its voxel size, process it if you want.
3. **Draw & Extract**: draw boxes and extract them as patches.
4. **Review & Library**: look over the patches on disk and trim their depth.

Quoted sentences (in straight double quotes) are exactly what the page says.

## The workspace

Which folder the project lives in, and what its line says.

Press **Browse** and pick a folder: that folder is the workspace. The folder window can make a new, empty folder too. Step 1 writes into an `artifacts` folder inside it, made at your first extract.

The line under the field says what Step 1 found:

| What it says | What it means |
|---|---|
| "✔ Existing workspace — 12 patch(es), 12 metadata file(s)" | The folder holds patches. Step 1 counts the .tif and .tiff files at the top of the folder and in its patches folder, each name once, and the small record files beside them. |
| "✔ Existing workspace — no patches yet" | Step 1 has worked here before (its record file or patches folder is there), but no patch is on disk yet. |
| "✔ Directory exists — empty (ready for export)" | Step 1 has never written here. A fresh workspace reads like this. |
| "⚠ Directory does not exist — will be created on export" | The path typed into the field is not on disk. Check it for a typo, or press **Browse**. |

Pick one workspace per project and stay in it. A step pointed at another folder will not find your patches.

### One folder for every step

Press **Browse** in any step and the other steps take that folder the first time you open them, with their field already filled in. You never pick the same folder five times.

Pressing **Browse** is the only thing that changes a step's folder. A step you pointed somewhere else by hand keeps its folder. The line under that step's title then turns amber; hover over it to see both folders.

The line under each step's title says where that step works:

| Colour | What it says | What it means |
|---|---|---|
| Red | *Choose a workspace folder to begin.* | Step 1 has no folder yet. Nothing will load. |
| Green | *Workspace: … (shared across steps)* | This step uses the shared folder. |
| Amber | *Workspace: … (different from the shared workspace)* | You pressed **Browse** in this step earlier; the shared folder has moved since. |
| Red | *That workspace folder is no longer where it was.* | The folder was moved, renamed or deleted. Press **Browse** and point at its new place. |

### Changing the workspace

A new workspace is a new project. Step 1 first closes the one you leave: the image comes off the canvas with its boxes and outlines, and the Sources list is rebuilt from the new folder's records.

Step 1 refuses the change while one of its jobs runs: a source being read, a Prepare, a whole-volume Process, an extract or a trim. The line under the field then says "Finish or cancel the running job before changing the workspace." The field keeps the old folder.

### Opening the last workspace

When napari opens, Step 1 opens the folder you used last, as if you had pressed **Browse**. Your sources are listed again; no image loads until you press **Load**. While it opens, the line at the top says *Opening* and the folder's name.

Only a folder that already holds an EpiCycle workspace opens by itself. One that needs a repair or the old-layout update is named in the line at the top instead: press **Browse** to open it, and Step 1 repairs it or asks before updating. A moved folder, or a network path with no drive letter, leaves the field empty.

## Sources

The stacks this project works from, and what each row says.

Press **+ Add** beside the Sources title and pick a folder. Every TIFF in it gets a row, and the status line in Load & Adjust says, for example, "Found 3 TIFF file(s)". Adding a source extracts nothing: a source with 0 patches is normal.

**What a row shows.** The source's name in bold; its file name after ↳; its dimensions and patch count, for example `61×2×1024×1024 • 4 patch(es)`; then its size, pixel type and axes. The size turns amber when the stack is larger than the free memory. A row whose file is gone adds "⚠ source moved — relocate".

**What is kept.** Step 1 keeps a source's record once you work with it: a name, a voxel size, an axis order or a recipe, a Prepare or an extract. Those sources come back next session. A source you only added or clicked on is listed for this session only; loading it does not keep it either.

**Before any source.** The list says "No sources yet — press + Add and pick a folder of TIFFs."

**Channels.** The line under **Name** lists the loaded source's channels, for example "Channels: ▪wound_d3_ch0 ▪wound_d3_ch1 · named in Draw & Extract". You name and order the channels in Draw & Extract.

## Naming a source

The name you give a source becomes its patches' first word.

Click the source's row, type a short name in **Name** and press **Enter** or click elsewhere: Step 1 saves it. A source left unnamed uses its file name without the extension.

The line under the field shows the names to come, for example "Patches will be named wound_d3_patch_5, wound_d3_patch_6, …". Numbering goes on from the highest patch of that name already on disk, so no patch is overwritten.

Renaming is safe. Step 1 knows the source by its file, not by its name, and patches already extracted keep the names they were written under. Only new patches take the new name.

## Session Summary

Three counters for your boxes and patches.

| Counter | What it counts |
|---|---|
| **staged** | The patches the last Extract wrote. Each new Extract starts this count again. |
| **captured** | The other patches listed in Review & Library: earlier extracts, this session or before. |
| **new** | The boxes in the Draw & Extract list, minus the staged patches. |

All staged and captured patches are on disk: Extract writes each one to the workspace at once. The two words only say which Extract wrote it.

The counters update after an extract, a snap, a trim or a delete. Adding a box does not update them, so **new** can lag until the next of those.

Draw & Extract starts empty every session. Boxes you drew and did not extract are not kept: extract them before you close napari.

## Leaving Step 1 and coming back

What happens to the image when you open another step.

Opening another step puts your image away: it leaves the canvas. Nothing is lost. Your sources, recipes and patches stay, and Review & Library keeps working.

Back in Step 1, the line under **Load** says "Source unloaded when you left Step 1 — click Load to view it again." Drawing boxes and extracting need the image, so they wait for that Load.

## Find the original file

Point a source back at its image file when the file moved.

Use it when a file was renamed, moved to another drive, or left behind when the workspace was copied. Press **Find the original file…** under **Load** in Load & Adjust, or right-click the source's row and pick the same words.

1. Pick the file in the window that opens.
2. Same dimensions as the source (depth, height and width): Step 1 reattaches it at once. The line under **Load** starts "✔ Now using" and names the file.
3. Other dimensions but the same file size: Step 1 asks "Is this the same image?" and says why. **No** is the default and changes nothing.
4. Neither the dimensions nor the size agree: Step 1 refuses with "That doesn't look like the same image — it's a different size."

A file that already has its own row with work behind it is refused too: "That file is already registered as wound_d3 — choose it in the list instead."

Warning: Pick the same image. A different file with the same dimensions is accepted, and the source's prepared copy and patches would then sit beside the wrong pixels.

### Moving a project to another computer

Copy the whole workspace to another computer, and carry on there.

**With the images too.** Add their new folder with **+ Add** and load as usual. At **Load**, Step 1 reattaches a file by itself when it has the same file name, size and dimensions as a source whose file is gone. Your patches stay linked to it. A renamed file needs **Find the original file…**, which asks first.

The file name has to match because size and dimensions are not enough: two stacks from one microscope and one setting often share both.

**Without the images.** A source you had prepared still opens, from the prepared copy inside the workspace. The line under **Load** says "⚠ Can't find the original image file — showing the prepared copy of wound_d3. You can still cut out patches, but you can't re-run preprocessing until you point Step 1 back at the original file."

You can still draw, extract and trim. **Prepare for large-data viewing** and **Process whole volume** stay grey: both read the original file.

## Under the hood

What Step 1 keeps in the workspace folder.

- `step1_state.json`, at the top of the folder: Step 1's record (schema version 2). For each source: its file, its name, its axis order, its voxel size and where that came from, its recipe and its prepared copy. For each patch: its name, its file, its source, whether it was cut from the raw or the processed image, and when.
- `artifacts/step1/patches/`: one `.tiff` per patch and a small `_metadata.json` beside it, with the channel names, the box and the depth range. Steps 2 and 3 read patches from here. The patch files carry no voxel size; see [Where the size goes](step1_load_voxel.md#where-the-size-goes).

- `artifacts/step1/largedata/`: the prepared copies and streamed processed results, as `.zarr` folders. They can be large.
- `artifacts/step1/state_backup/`: the previous `step1_state.json`, kept before every save.
- `artifacts/step1/exports/`: the folder the snapshot window offers first for a saved view, made at the first save there.

Note: An older project may have a `step1_state.json.bak` at the top of the folder. Step 1 ignores it; delete it if you like.

**Size on disk.** Patches are image data: one 3-channel patch of 256×256×60 voxels at 16 bits is about 24 MB. Local disks are much faster than network drives for reading and writing stacks.

**Saving.** A name, voxel size, order or recipe change is saved about half a second after you make it, and at once before a load, a source switch or a workspace change. If the save fails (a full disk, no permission), Step 1 keeps the change and tries again.

## Messages

What each Session line means, and what to do.

| When you see it | What it means | What to do |
|---|---|---|
| "Finish or cancel the running job before changing the workspace." | A Step 1 job still writes into the current folder. | Wait for it, or press its Cancel, then press **Browse** again. |
| "No sources yet — press + Add and pick a folder of TIFFs." | This project has no source yet. | Press **+ Add**. |
| "⚠ source moved — relocate" | The source's file is not where Step 1 last saw it. | Press **Find the original file…**. |
| "Set a workspace first, then find the original file." | **Find the original file…** needs a workspace. | Press **Browse** first. |
| "Load a source first, then find its original file." | No source is picked or loaded. | Pick its row, then try again. |
| "That doesn't look like the same image — it's a different size." | Neither the dimensions nor the file size agree. | Pick the right file. |
| "That file is already registered as wound_d3 — choose it in the list instead." | The file has its own row. | Pick that row in Sources. |

## Problems

What to check when Session looks wrong.

### My sources are missing after a restart

Step 1 lists again by itself only the sources you worked with, with their names, voxel sizes, orders and recipes. A source you only clicked on was not kept: press **+ Add** and pick its folder again.

### The workspace reads empty though I worked in it

Check the path: a different folder with a similar name reads "✔ Directory exists — empty (ready for export)". Patches live in `artifacts/step1/patches`, which Step 1 counts too.

### Prepare and Process whole volume are grey

The source opened from its prepared copy because its original file is missing. Press **Find the original file…**.

## Related

The guides for the rest of Step 1.

- [Load a source](step1_load_source.md): load a stack, its axis order, large stacks.
- [Voxel size](step1_load_voxel.md): check and correct the size of one voxel.
- [Preprocess](step1_load_preprocess.md): build a recipe and process the stack.
- [Draw and extract](step1_draw_extract.md): draw boxes and cut patches.
- [Review and library](step1_review_library.md): look over, trim and delete patches.
- [Session in Step 3](step3_session.md): how Step 3 lists the patches you cut here.
