# Session

<!-- quick card | workspace -->
**Open another workspace**

> The workspace is the project folder every step reads and writes. Step 4 keeps its stacks and results in it.

1. The box under Workspace shows the folder in use.
2. Press **Browse** and pick another project folder.
3. If the loaded stack has unsaved edits, Step 4 asks first: **Save**, **Discard** or **Stay**.
4. **Stay** keeps the old folder. After **Save** or **Discard**, the new folder opens and the stack is unloaded.
5. Step 4 then lists the new folder's stacks, each with its stage and voxel size.

Tip: **Browse** is grey while a Step 4 job runs. Wait for the job to finish.

Related: [Workspace](#workspace) · [Where Step 4 keeps its state](#where-step-4-keeps-its-state)
<!-- /quick -->

<!-- quick card | where-the-stacks-come-from -->
**Pick the stacks to run**

> Tick the 3D stacks Segment should run on. Every patch you cut in Step 1 is listed by itself.

1. A grey tick means the stack cannot run with the active model. Its amber line says why.
2. For stacks from elsewhere, press **Add a folder…** and pick a folder of .tif files.
3. Tick the stacks you want.
4. The count under the list says how many stacks are ticked.
5. Next, press **Predict Selected** in Segment.

Tip: A tick here is a tick in Segment's list too, and the other way round.

Related: [Stacks](#stacks) · [Fix an amber row](#warnings-on-a-row) · [Segment](step4_segment.md)
<!-- /quick -->

<!-- quick card | what-a-row-shows -->
**Read a stack's row**

> Each row is one stack: its picture, its stage, its size and its voxel size.

1. The word at the right is its stage: unprocessed, predicted, reconstructed, measured or finalized.
2. The dim second line gives the axis order, the size in Z × Y × X and the channels.
3. The third line is the voxel size and where it came from. Amber voxels means none is set.
4. A measured stack adds a line counting its good, bad and unmarked cells.
5. The eye shows the stack in the viewer. The ⋯ menu, or a right-click on the row, offers **Set spacing…** and **Clear 2D predictions…**.

Tip: Once a stack is reconstructed, its cells are drawn over its picture in the viewer's colours.

Related: [What a row shows](#what-a-row-shows) · [Status words and colours](#status-words-and-colours)
<!-- /quick -->

<!-- quick card | set-spacing -->
**Set the voxel size**

> Give a stack its voxel size, one voxel's depth, height and width, so every measurement reads in µm.

1. Tick the stacks, then press **Set spacing…** under the list. For one stack, use its row's ⋯ menu.
2. Type Z, Y and X in µm. Z is the step between two slices.
3. Change **Z orientation** if the tissue lies basal side up. Change **Axes** if the axis order was read wrong.
4. Press **OK**. The row's voxel line ends with set by you.
5. If measurements or predictions go out of date, Step 4 asks first. **Change it** applies the change.

Tip: Your size wins over Step 1's and the file's. Step 3 reads the same size.

Related: [Voxel sizes](#voxel-sizes) · [Set spacing…](#set-spacing)
<!-- /quick -->

<!-- quick card | warnings-on-a-row -->
**Fix an amber row**

> An amber line on a row says why its stack cannot run, or what to know first.

1. Channels don't fit this model: pick a model with enough channels with **Change…** in Segment.
2. Another stack already has this name: rename one of the two files.
3. The stack file changed since it was predicted: press **Predict Selected** for it again.
4. The amber word voxels: the stack runs, in voxels. Use **Set spacing…** to get µm.
5. To throw away a stack's 2D predictions, pick **Clear 2D predictions…** in its ⋯ menu.

Tip: A stack that cannot run keeps a tick you gave it earlier. You can untick it, but not tick it again.

Related: [Warnings on a row](#warnings-on-a-row) · [Problems](#problems)
<!-- /quick -->

<!-- quick card | segmentations -->
**Add a nuclei segmentation**

> A stack can hold several segmentations, such as cells and nuclei. Each keeps its own model, settings and results.

1. Under Segmentations, press **New segmentation…**.
2. Keep or change the name, pick what it finds (cells or nuclei), and what its settings start from.
3. Press **Create**. With **Make it the active segmentation** ticked, it becomes the active one, marked by the dot.
4. Segment and Measure & tidy now show it: pick its model with **Change…** and run it.
5. Double-click a row, or select it and press Enter, to make another segmentation active.

Tip: **Delete…** moves a segmentation's results to the trash; the last one cannot be deleted. **Rename…** changes only its name.

Related: [Segmentations](#segmentations) · [Segment](step4_segment.md)
<!-- /quick -->

Session is where Step 4 starts. It shows the project folder you work in and lists the 3D stacks you can segment. You tick the stacks to run here; the **Segment** section below runs on the same ticks.

Step 4 finds your cells, your nuclei or both: each is a segmentation (see Segmentations). Measure & tidy calls every object it measures a cell. It measures them in real units when a stack has a **voxel size**, how many micrometres one voxel covers in Z, Y and X. Session holds that size. The model is chosen in Segment, above its stack list.

## How Session works

Session lists the stacks and gives each one its units.

The flow hint at the top of the panel says the whole of Step 4 in one line: "Stacks → predict → reconstruct → measure & tidy → export". Under it: "Run your trained model on whole stacks, then measure the cells."

1. **Session**: pick the stacks, check their voxel sizes, and choose what to segment (Segmentations).
2. **Segment**: **Predict Selected**, then **Reconstruct Selected**.
3. **Measure & tidy**: measure, mark, tidy, then **Save** and **Finalize**.
4. **Export…**: one table of cells from every finalized stack.

## Workspace

The workspace is the project folder every step shares.

The line under its title says so: "The project folder every step reads and writes. Shared with Steps 1–3."

The box shows the folder, and **Browse** changes it. Its help line: "Choose the project folder. Every step reads and writes it."

- Step 4 keeps a record of every stack inside the project folder: its status, the model that made it, its voxel size. A project copied to another computer keeps all of it.
- **Unsaved work first.** If the stack loaded in Measure & tidy has unsaved edits, Browse asks first: **Save**, **Discard** or **Stay**. Stay cancels the Browse, and the folder is not changed. After Save or Discard, the new folder opens and the stack is unloaded.
- **While a Step 4 job runs** (a Predict, a Measure, a Save…), Browse is grey. Changing the project mid-job would send the results to the wrong place.

## Stacks

The stack list holds every stack Step 4 can run.

The line under its title: "Stacks you prepared in Step 1 are listed here. Ticked stacks are the ones Segment runs on."

### Where the stacks come from

Stacks come from Step 1 by themselves, or from a folder you add.

- **Step 1 patches, automatically.** Every patch you extracted in Step 1 appears here on its own. You do not point Step 4 at a folder for them, and a patch is never listed twice.
- **Any other folder of stacks.** **Add a folder…** adds every .tif or .tiff file in a folder you choose. Its help line: "Add every .tif stack in a folder to the list." Added folders are remembered. Only TIFF stacks are listed.

With nothing to list, the line above the list reads "No stacks yet." The list itself says "Stacks you prepared in Step 1 appear here." and "You have not prepared any yet — or add a folder of .tif stacks."

With stacks, it counts them and those with a voxel size, for example *6 stacks · 5 with voxel size · 1 in voxels*. The last part is amber: those stacks will give numbers in voxels (see *Voxel sizes* below).

### What a row shows

Each row reads, left to right:

- **the tick,** centred on the row; a ticked box fills with green. Its help line: "Ticked stacks are the ones Predict Selected and Reconstruct Selected run on; the two lists share the ticks." A tick here is also a tick in Segment, and the other way round.
- a picture of the middle slice (128 px square). It is made in the background, so the panel never waits for it. Until it is ready you see a plain grey square.
- The picture is kept on disk, so next time it appears at once. Once a stack has 3D cells, they are drawn over the picture: each cell in the colour the viewer gives it, as a soft fill with a thin outline.
- **the name,** and at the right the **status word** in its colour (see *Status words and colours*).
- **a dim second line:** the axis order (for example ZCYX), the size (Z × Y × X), the number of channels and, once it has 3D cells, how many cells.
- a third line, the voxel size and its source. For example: "1.00 × 0.33 × 0.33 µm (from Step 1)", "0.80 × 0.25 × 0.25 µm (from the file)" or "0.80 × 0.25 × 0.25 µm (set by you)". With no voxel size, the amber word "voxels".
- To set the voxel size, use the row's **⋯** menu or right-click the row and choose Set spacing…; there is no button on the row itself. A size whose Z the image file did not give starts with Z assumed, in amber (see *Z assumed*).
- on a measured stack, a line of counts: a coloured dot, a number and the word for good, bad and unmarked cells, as the stack's saved table says. They change when the table on disk changes (a Measure, a Save, a Finalize), not while you mark cells in the Workbench.
- sometimes an amber warning line (see *Warnings on a row*).
- an **eye**, "Show or hide this stack in the viewer.", and a **⋯** menu.

At the right of the buttons under the list, a count says how many stacks are ticked, for example "5 ticked".

### The ⋯ menu of a row

The ⋯ menu holds the two actions on one stack.

- "Set spacing…" opens the voxel-size window for that one stack.
- "Clear 2D predictions…" deletes the stack's 2D predictions, the slow part of Segment. A red confirmation asks first: "Delete the 2D predictions of Wound_patch_2.tiff? It goes back to unprocessed and needs Predict again." The stack goes back to **unprocessed**.
  - On a stack that already has 3D cells, the item is grey. Its own text says why: "Clear 2D predictions (it has a 3D result)". A menu item's tooltip is only seen with the menu open, so the reason is in the text.

### Warnings on a row

An amber line says why a stack cannot run, or what to know first.

- "Channels don’t fit this model: it needs 2, this stack has 1." The model chosen in Segment was trained on more channels than this stack has. The tick is grey: the stack cannot run with this model. Pick another model in Segment, or leave the stack out.
- The amber word "voxels" on the voxel-size line (no warning line): Step 4 found no voxel size for this stack. It still runs; see *Voxel sizes* below.
- An amber voxel-size line starting with **Z assumed** (no warning line): the stack has Step 1's voxel size, but the image file gave no Z step. It runs; see *Z assumed* below.
- "Another stack already has this name." Two different files share a name (or differ only by .tif and .tiff). Step 4 keeps its records by file name, so only one can be used. The other is listed but cannot be ticked. Rename one of the files.
- "The stack file changed since it was predicted." The file on disk is not the one Segment predicted, for example because you trimmed the patch in Step 1. Segment will not reconstruct it until you predict it again. Step 1 also warns you, before a Trim or a Delete, that Step 4 uses the patch.

## Voxel sizes

A voxel size turns pixel counts into micrometres.

Most of what Step 4 measures (volume, surface, width) is in µm when the stack has a [voxel size](step3_terms.md#voxel-size). Without one, it is in voxels. Distances to neighbours and positions are always in voxels.

**What it changes.** Measure uses it most: volumes come in µm³, surfaces in µm², most lengths in µm. The segmentation reads it once, when Segment turns **Typical cell width** into pixels. Reconstruct never reads it. So with the width on Auto, a wrong voxel size changes the numbers, not the cells.

Step 4 looks for the voxel size in this order, and the row says which source it used:

1. **(set by you)**: a value you typed in Set spacing…. Step 4 never replaces it.
2. **(from Step 1)**: the voxel size of the source in Step 1, read from the image file or typed there. If Step 1's preprocessing resized the source, Step 4 uses the resized size. When the file gave no Z step the line starts with **Z assumed**, in amber.
3. **(from the file)**: the size written inside the TIFF file itself.
4. **voxels** (amber): none of the above. Nothing is refused: the stack runs and is measured, with every number in voxels.

**Print resolutions.** A file header can hold a print setting instead of a pixel size. In inches it gives no size at all. In cm, mm, µm or nm it reads as hundreds of µm. Step 1 never takes an X or Y size over 50 µm from a header. Such a patch runs in voxels.

A stack from an added folder is read as its file says, so check its row. Type the real values on the source in Step 1, or here with Set spacing….

A voxel size of 1 × 1 × 1 counts as none. That is what a file says when nobody recorded its size.

The voxel size you set is kept in one file at the top of the project folder, `patch_spacing.json`, which Step 3 uses too.

A size set for a stack in Step 3 shows here as (set by you), and one set here shows the same way in Step 3, as long as both steps point at the same TIFF file.

If the two disagree when Step 4 first meets a stack, the value in that file wins and the log in Diagnostics says so.

Step 4 looks again each time it lists the stacks. A measured stack keeps its numbers. A new voxel size marks them out of date until you measure again.

### Z assumed

A Z assumed size has a Z step that Step 1 filled in.

If the image file gave no Z step, the distance between slices, Step 1 fills one in. The row then shows the size in amber, for example "Z assumed · 0.33 × 0.33 × 0.33 µm (from Step 1)". A wrong Z stretches or squashes every shape along Z, so confirm it before you measure.

Hover over the line for what to do: "The file gave no Z step, so Z was filled in (the pixel size, or ImageJ's default depth of 1 unit). If that is right, press Enter in the Z box of the source in Step 1 to confirm it; if your slices are further apart, type the Z step there, or here with Set spacing…."

If Z really equals the pixel size, press Enter in the Z box of the source in Step 1, and the amber mark goes.

### Set spacing…

Set spacing… gives the ticked stacks the voxel size you type.

**Set spacing…** opens a small window for the ticked stacks, or for one stack from its row's ⋯ menu. Its help line: "Set the voxel size, the Z direction and the axis order of the ticked stacks." The window has:

- Z, Y and X in µm: the voxel size;
- **Z orientation**: which way up the tissue lies in the stack (basal side down or up). Measure reads it for the features that depend on the Z direction: the [Cross-Section](step3_feature_catalogue.md#cross-section) features, such as apical_area and basal_area. The basal and apical neighbour counts and the Z turnover ignore it. They always take low Z as basal;
- **Axes**: the order of the dimensions in the file, for example ZCYX or CZYX. Use it when Step 4 guessed a stack's order wrong. The row's axis column shows the order in use.

OK saves the values on each stack. The row then says (set by you).

When the button is grey, the line under it says why:

- "Set spacing needs at least one stack."
- "Tick a stack, or use a row’s ⋯ menu."

**Changing a voxel size can make earlier work out of date.** A new voxel size or Z orientation makes a measured stack's measurements out of date. A new axis order makes a predicted stack's 2D predictions out of date.

Before OK applies such a change, a confirmation names what goes out of date. For example: "Changing this makes the measurements out of date for 2 stacks. They will need Measure again." Or: "Changing this makes the 2D predictions out of date for 3 stacks. They will need Predict again." Afterwards:

- a measured stack shows "Voxel size changed since the last Measure." in Measure & tidy, until you measure it again;
- a predicted stack's chip in Segment reads "2D made with other axes: Predict again". Reconstruct refuses it until you do.

## Segmentations

Segmentations lists what you segment in these stacks.

Its line: "What you segment in these stacks, such as cells or nuclei. Each keeps its own model, settings and results; the stacks and their voxel sizes are shared."

A new workspace has one segmentation, cells. Each row shows a dot on the active one, the name, what it finds (cells or nuclei) when the name does not already say it, and, dim under it, its results over the listed stacks, for example "5 of 6 stacks reconstructed · 2 measured". The list shows two rows; with more segmentations it scrolls.

Two models for the same thing are two segmentations of one kind, for example cells-cyto3 and cells-wound, each with its own results.

- **Double-click** a row, or select it and press Enter, to make it the active one. A single click only selects it, for Rename… and Delete…. Segment and Measure & tidy show the active one, and Predict, Reconstruct, Measure, Save, Finalize, Reset and Export act on it only. The other one's results are never touched. Segment's and Measure & tidy's Segmentation rows switch too.
- **New segmentation…** opens a small window: a name, what it finds, how it is made (Cellpose, then u-Segment3D) and what its settings start from ("EpiCycle defaults", or the settings of another segmentation). With "Make it the active segmentation" ticked, it becomes the active one. The name starts as the first of cells / nuclei that no segmentation uses yet, and empty when both are used. A name another segmentation has is refused under the form: "A segmentation is already named cells; pick another name."
- **Rename…** renames the selected row; its results stay where they are.
- **Delete…** deletes the selected row (the active one when none is selected). It asks first: "Delete the nuclei segmentation? Its cells, measurements, marks and tags on 3 stacks move to each stack's trash folder; its tidied outlines, saved maps and exported 3D meshes are deleted." A segmentation with 2D predictions but no 3D cells yet asks: "Delete the nuclei segmentation? It has no 3D cells yet; its 2D predictions are set aside in the prediction cache's .deleted folder." When it has both, the first question ends with the same news: "Its 2D predictions are set aside in the prediction cache's .deleted folder." Only a segmentation nothing was made for (no stack past unprocessed, no 2D predictions) asks just: "Delete the nuclei segmentation? It has no results yet." While the results move, Step 4 is locked and the amber line says so: "Deleting the nuclei segmentation. Wait for it to finish. Step 4 and the other steps are locked." When a file of one stack is open in another program, that stack's result stays, and so does the segmentation (see *Messages*).
- **Delete…** is grey while only one segmentation is left. Its reason is under the buttons: "The last segmentation cannot be deleted; rename it instead."

From the second segmentation on, each stack's row in the list above adds a line naming every segmentation and its stage dots, for example “cells ●●● · nuclei ○”.

A switch first asks about unsaved edits of the stack open in Measure & tidy (**Save**, **Discard** or **Stay**). The stack is then closed, and Segment is filled with the other segmentation's model and settings (a new segmentation starts from what you picked under Start from when you made it: EpiCycle's defaults, Advanced included, or a copy of another segmentation's settings). The same stack opens again when the other segmentation has a result for it; otherwise the stack that segmentation had open when you left it opens again.

## Pipeline status

Pipeline status counts the stacks at each stage.

Its line names the active segmentation: "Stack counts for the cells segmentation."

**Pipeline status** is a row of counts: Unprocessed · Predicted · Reconstructed · Measured · Finalized. Each number is in its status colour. A red **Failed** count appears only while some stack has failed.

The last line of the section is a pointer: "The model is chosen in Segment, above its stack list."

## Status words and colours

Every row shows its stack's stage in one word.

The same words and colours appear on every row: in Session, Segment, Measure & tidy and the Export window. The first three are Step 3's [status words](step3_terms.md#status-words) and colours, because they mean the same thing there.

| Word | Colour | Dots | Meaning |
|---|---|---|---|
| **unprocessed** | grey, open circle | ○ | Nothing has been run on the stack yet. |
| **predicted** | teal (blue-green), tick | ● | The 2D predictions exist; ready for Reconstruct. |
| **reconstructed** | amber, cube | ●● | The 3D cells exist; ready to measure. |
| "segmenting..." / "reconstructing..." | grey, hourglass | none | Being worked on right now. |
| **measured** | purple, scatter plot | ●● | Every cell has been measured. |
| **finalized** | light cyan, diamond | ●●● | Saved and marked done; Export takes it. |
| **failed** | red, crossed circle | none | The last Predict or Reconstruct failed, and there is no earlier result. |

A stack that failed but still has an earlier result keeps its old word. It gets an amber line instead (see the Segment guide).

A stack an older EpiCycle marked *segmented* had a Reconstruct that never finished. Its word is read from what it still has: **measured** if it has measurements, **reconstructed** if it has a 3D result, and **failed** only if it has neither.

## When things are grey

A grey control shows no tooltip, so the page says why.

- **While a Step 4 job runs,** an amber line at the top of this section names the job. The same line shows in Segment and in Measure & tidy. For example: "Predicting — Cancel stops it after the current stack. The workspace, the ticks, the model, the settings, Measure & tidy and the other steps are locked."
- Browse, Add a folder…, Set spacing…, the ticks and the Segmentations block (its list, New segmentation…, Rename… and Delete…) are then grey until it ends. The ⋯ menus and the eyes are dimmed and do not open. The eye still works during a Predict or a Reconstruct, so you can look at stacks while they run.
- Session scrolls. Its stack list shows at most four rows, and is a little shorter while the amber line shows. Below it is the Segmentations block (its list shows at most two rows and scrolls beyond), and Pipeline status sits below that: scroll Session down to reach it.
- **Set spacing…** is grey with no stacks or no ticks. Its reason is under it (above).
- **Delete…** is grey while only one segmentation is left. Its reason is under it: "The last segmentation cannot be deleted; rename it instead."
- A row's tick is grey when the stack cannot run. The row's amber line says why. A grey row you ticked earlier keeps its tick, and you can take it off; you cannot tick a grey row.
- **Clear 2D predictions** is grey on a stack with 3D cells. The item's own text says why.

## Where Step 4 keeps its state

Step 4 keeps its records in the project folder.

Step 4 remembers your stacks, ticks, model and results in `step4_state.json` at the root of the project folder, beside `step1_state.json`, `step2_state.json` and `step3_state.json`. It makes a backup copy at every save, in `artifacts/step4/state_backup/`.

A project made with an earlier build kept the file in `artifacts/step4/`. The first time Step 4 opens such a project it moves the file to the root. It keeps the old copy there as `step4_state.json.moved-` followed by the date and time.

The file can be damaged, for example by a crash during a save. Step 4 then does not silently start over. It sets the damaged file aside under a new name, and tells you what it did (see *Messages*). A file saved by a newer EpiCycle is never set aside: Step 4 shows nothing from it and changes nothing in it.

Each stack's results live in `regions/`, one folder per stack and, inside it, one folder per segmentation (`cells`, `nuclei`): its cells, their measurements and your marks. A deleted segmentation's folders move to the stack's `.trash/` folder. Step 4's own file only names them. Step 4's own files of a stack (the Workbench's saved maps, the removed border cells, the exported 3D meshes) are kept per segmentation: the first one, cells, uses the stack's name (`artifacts/step4/meshes/P1.tif/`), every other one adds its own (`artifacts/step4/meshes/P1.tif__nuclei/`).

A project an earlier version saved kept its results in `artifacts/step4/`. When you choose such a project with **Browse**, Step 4 asks to copy them into `regions/` (**Copy now** or **Later**); a project opened in another step is asked at its first change in Step 4. The copy runs while Step 4 and the other steps are locked, keeps `step4_state.v2.json` as the earlier file, and deletes nothing. If you choose **Later**, Step 4 shows the results but changes nothing until they are copied, and asks again at each change. Ticks and settings you change in the meantime are not kept.

## Under the hood

The files and rules behind the rows and their voxel sizes.

- `patch_spacing.json`, at the project root, holds one entry per stack that has a size. Each is keyed by the TIFF's path inside the project folder, or its full path for a file outside it.
- Each write rereads that file and changes one entry, so Steps 3 and 4 never overwrite each other's sizes.
- **What a file header can give.** Step 4 reads an OME-TIFF's sizes first, then ImageJ's. A plain TIFF's resolution counts only in cm, mm, µm or nm; an inch unit gives no size at all.
- **Step 1's patches** carry no size in their own files. Their size comes from Step 1's records.
- The pictures on the rows are kept in `artifacts/step4/thumbs/`, so they appear at once next time.

## Messages

What each Session message means, and what to do.

| When you see it | What it means | What to do |
|---|---|---|
| "The voxel size could not be saved. The log in Diagnostics says why." | Set spacing… could not write the new size. | Read the reason in Diagnostics, then set the size again. |
| "Step 4's saved state could not be read. It was kept as step4_state.json.corrupt-20260928-141502, and Step 4 started from its last backup." | The state file was damaged. Step 4 set it aside and used its backup. | Check that the stacks and their stages look right. |
| "Step 4's saved state could not be read. It was kept as step4_state.json.corrupt-20260928-141502, and Step 4 started from the older state file." | The same, with the state file of an earlier build as the fallback. | Check the stacks and their stages. |
| "Step 4's saved state could not be read. It was kept as step4_state.json.corrupt-20260928-141502, and Step 4 started with no stacks." | No backup could be read. | Step 1's patches are listed again by themselves; add your other folders again. |
| "Step 4 cannot save: its state file could not be set aside. Close other programs using it, then reopen the workspace." | Another program holds the damaged file open, so Step 4 refuses to save rather than overwrite it. | Close that program, then open the workspace again with **Browse**. |
| "Step 4 could not save its state. The log in Diagnostics says why." | A save failed for another reason. | Read the reason in Diagnostics. |
| "A newer EpiCycle saved Step 4 in this workspace. This version changes nothing in it; install the newer one to work on it here, or Browse to another workspace." | The project was last saved by a later release, whose state file this version cannot read. Step 4 lists nothing and refuses every action, so nothing in the project changes. | Install that release with the README's install steps, or open the project on the computer where it was saved; **Browse** opens another workspace. |
| "An older EpiCycle wrote Step 4 results after this one moved to its new state file. Those results are not shown here." | An older copy of EpiCycle wrote to the same project. Shown once. | Use one version of EpiCycle on a project. |
| "These results were saved by an earlier EpiCycle. Step 4 shows them but changes nothing until it copies them into the project's regions folder; each change you make asks to copy them first." | The project was saved by an earlier version and you chose **Later** when Step 4 asked to copy its results. | Make the change again and choose **Copy now**. |
| "Copying the Step 4 results into the project's regions folder (2 of 5 stacks). Wait for it to finish. Step 4 and the other steps are locked." | The one-time copy is running. | Wait; the line goes when it is done. |
| "Step 4 is copying the results of an earlier version. Close EpiCycle again when the copy is done." | You closed EpiCycle while the copy was writing; the window stays open so the copy finishes. | Close EpiCycle again when the amber line goes. |
| "The results were copied into the project's regions folder, but Step 4 could not save its own file. The log in Diagnostics says why; Step 4 tries again at your next change." | The copy finished, then saving Step 4's state file failed. | Read the reason in Diagnostics. |
| "The results were not copied: another EpiCycle has this workspace open. Close it there, then try again." | Another EpiCycle window or computer holds the project. Nothing was copied. | Close the project there, then open it again with **Browse**. |
| "The results were not copied; nothing was lost, and the next try picks up where this one stopped. The log in Diagnostics says why." | The copy stopped part way. The earlier files are untouched. | Read the reason in Diagnostics, then open the project again with **Browse**. |
| "An older EpiCycle changed 2 stacks after their results were copied; this copy brought those changes in." | An older copy of EpiCycle edited those stacks in the earlier layout after the first copy, and you copied again. | Check those stacks; use one version of EpiCycle on a project. |
| "Deleting the nuclei segmentation. Wait for it to finish. Step 4 and the other steps are locked." | Delete… is moving that segmentation's results to each stack's trash folder. | Wait; the line goes when it is done. |
| "1 stack of the nuclei segmentation could not be moved to the trash: a file is open in another program (Excel?). Close it there, then Delete again." | A file of that segmentation's result is open in another program. The other stacks' results were moved; the segmentation stays, with what was left. | Close the file there, then press **Delete…** again. |
| "Set spacing needs at least one stack." | The list is empty. | Extract a patch in Step 1, or add a folder. |
| "Tick a stack, or use a row’s ⋯ menu." | No stack is ticked. | Tick a stack, or open one row's ⋯ menu. |

## Problems

What to check when a stack or a row looks wrong.

### A stack has no voxel size

It runs anyway, with every number in voxels. The row says "voxels", Segment says the stack runs in voxels, and the exported table marks it. To get µm, use **Set spacing…** before you measure.

### A stack's channels do not fit the model

Its tick is grey and its row says so. Choose a model with the right number of channels in Segment, or leave the stack out.

### Reconstruct refuses a trimmed stack

The stack file changed after it was predicted, for example trimmed in Step 1. Its row warns you, and Reconstruct refuses it until you predict it again.

A failed run or what Reconstruct again deletes: see [Segment's Problems](step4_segment.md#problems). Export refusals and kept marks: see [Measure & tidy's Problems](step4_measure_tidy.md#problems).

## Related

The other Step 4 guides, and the shared words.

- [Segment](step4_segment.md): the model, Predict Selected and Reconstruct Selected.
- [Measure & tidy](step4_measure_tidy.md): measure, mark, tidy, finalize and export.
- [Workbench](step4_workbench.md): the plot and the maps where you mark cells.
- [Terms used in Step 3](step3_terms.md): voxel size, anisotropy and the status words, shared by Step 4.
- [Session in Step 3](step3_session.md): the same voxel sizes, seen from Step 3.
