# Measure & tidy

<!-- quick card | stacks -->
**Load a stack**

> Click a reconstructed stack to load its cells into the viewer, ready to measure and tidy.

1. Click a row in the Stacks list. Only stacks with 3D cells are listed.
2. Step 4 reads the stack in the background; an amber line at the top says it is loading.
3. If the loaded stack has unsaved edits, Step 4 asks first: **Save**, **Discard** or **Stay**.
4. The loaded row gets a green bar on its left edge.
5. The card under the list gives the stack's size, its cell count and its units.

Tip: The card's pill says whether your work is saved. Amber means something waits for **Save**.

Related: [Stacks](#stacks) · [The stack card](#the-stack-card)
<!-- /quick -->

<!-- quick card | measure -->
**Measure every cell**

> Measure every cell's size, shape, brightness and neighbours, in µm when the stack has a voxel size.

1. Press **Measure cells…**. The **Extract Features** window opens.
2. Pick a **PCA Preset**, or tick the features for the first map. Every feature is measured.
3. Tick **Remove border cells from final results** to take the cells touching the stack's edge out.
4. Press **Extract Features**. The measuring runs in the background, with the time left on the status line.
5. When it ends, the Workbench opens on a map of the cells.

Tip: Measuring again keeps your good and bad marks on the same cells.

Related: [Measure](#measure) · [Feature catalogue](step3_feature_catalogue.md) · [Mark cells good or bad](#the-workbench)
<!-- /quick -->

<!-- quick card | the-workbench -->
**Mark cells good or bad**

> Look at the measured cells in the Workbench and mark the odd ones good or bad.

1. Press **Open Workbench**. Its plot shows one point per cell.
2. Turn on **Lasso** and drag a loop around a group of points. The card under the plot counts them.
3. Press **Mark good** or **Mark bad**.
4. The Review chip counts the marks, and the stack card says the marks are not saved.
5. Press **Save** to keep the marks.

Tip: The Workbench has its own Undo for marks, apart from the Undo of Review.

Related: [The Workbench](#the-workbench) · [Workbench guide](step4_workbench.md) · [Remove the bad cells](#review)
<!-- /quick -->

<!-- quick card | review -->
**Remove the bad cells**

> Take the cells you marked bad out of the stack.

1. Mark the bad cells in the Workbench first. The Review chip counts them.
2. Press **Remove bad cells**. A red confirmation says how many go.
3. Press **Remove**. The status line says how many cells are left, not saved.
4. Changed your mind? **Undo** brings them back, until you **Save**.
5. Then **Save**, measure again (the marks are kept) and **Finalize**.

Tip: Removing cells clears the Workbench's maps. Undo goes back one step: the last Remove or Smooth.

Related: [Review](#review) · [Smooth the outlines](#tidy)
<!-- /quick -->

<!-- quick card | tidy -->
**Smooth the outlines**

> Round off the jagged outlines of every cell.

1. Pick a strength in the box under Tidy: **Light**, **Medium** or **Strong**.
2. Press **Smooth outlines**. It runs in the background on a copy of the cells.
3. The status line says how many voxels changed, not saved.
4. A cell too thin to survive is kept as it was; the Tidy chip counts it.
5. To keep each cell whole, tick **Keep each cell in one piece** under **Advanced**.

Tip: **Undo** takes the smoothing back until you **Save**. Measure again afterwards: the old measurements describe the old outlines.

Related: [Tidy](#tidy) · [Advanced](#advanced-closed)
<!-- /quick -->

<!-- quick card | finish-this-stack -->
**Save and finalize**

> Write the stack's work to disk, then mark it done so the export takes it.

1. Press **Save**: the cells, measurements, marks and maps are written to disk.
2. After a Save, **Undo** cannot go back further.
3. After a Remove or a Smooth, press **Measure again…** too: the marks are kept.
4. Press **Finalize**: it saves the stack and marks it finalized. If it is grey, the amber line under it says why.
5. A finalized stack can still be edited. Measure and finalize it again before you export it.

Tip: Unsaved marks never grey Finalize: Finalize saves them.

Related: [Finish this stack](#finish-this-stack) · [Editing after Finalize](#editing-after-finalize)
<!-- /quick -->

<!-- quick card | the-export-window -->
**Export one table**

> Write one table of every cell from all your finalized stacks, ready for your notebooks.

1. Press **Export…**, at the right of the progress bar. The export window opens beside the panel.
2. Finalized stacks are ticked. A grey row says in amber why it cannot go.
3. Press **Export features** and choose where the table goes.
4. For surfaces, load a stack and press **Export 3D meshes…**: one file per cell.
5. Press **Close** to hide the window.

Tip: The table leaves out removed and border cells. Its columns name each cell's stack, model and units.

Related: [The Export window](#the-export-window) · [Export features](#export-features)
<!-- /quick -->

Measure & tidy is where a reconstructed stack becomes a table of cells you can trust. Your cells (or nuclei, if your model finds nuclei: Step 4 calls everything it segments a cell) are measured here, one stack at a time.

You load a stack and **measure** every cell: size, shape, brightness and neighbours, in real units when the stack has a voxel size. You look at the cells in the **Workbench** and mark the bad ones. You **remove** them, and **smooth** the outlines if you want.

Then you **finish** the stack: Save writes your work to disk, and Finalize also marks the stack done. When your stacks are finalized, **Export…** writes one table of every cell from all of them, ready for your notebooks.

## How Measure & tidy works

Measure & tidy turns one stack at a time into a table.

1. Click a stack to load it.
2. **Measure cells…**, then **Open Workbench** to mark cells good or bad.
3. **Remove bad cells** and **Smooth outlines**, as you need (**Undo** takes the last one back).
4. After a Remove or a Smooth: **Save**, then **Measure again…** (the marks are kept).
5. **Finalize**.
6. **Export…**: one table from every finalized stack.

The section has two columns, like Segment. The **left** column is the stack list, with a card for the loaded stack at its foot. The **right** column holds four blocks, Measure · Review · Tidy · Fix by hand, and a closed **Advanced**. It scrolls on its own.

Pinned under the right column are **Finish this stack** (Save · Finalize), the progress bar with **Export…** at its right, and a one-line status line.

## Stacks

The stack list loads one stack at a time.

Its line: "Click a stack to load it. Only reconstructed stacks are listed."

- Every stack with 3D cells on disk is listed, with its [status word](step4_session.md#status-words-and-colours), size, cell count and “made by” chip (see the Segment guide). A stack whose last run failed but which kept an earlier result is listed too.
- There are no ticks here: this list is for loading. Each row has the stack's picture (80 px, with its cells over it), its size, its voxel size and a line of counts (a dot, a number and the word) for good, bad and unmarked cells from the saved table.
- **Click a row to load that stack.** Its help line: "Load this stack to measure and tidy it; if the loaded stack has unsaved edits you are asked first."
- Loading reads the stack in the background, so the panel stays responsive. Meanwhile an amber line sits at the top of the section: "Loading WholeScale_patch_2.tiff. Wait for it to finish. The stack list, the edits, Save, Finalize, Export and the other steps are locked."
- **If the loaded stack has unsaved edits or marks,** a window titled "Unsaved edits" says "WholeScale_patch_2.tiff has edits that are not saved." It offers **Save**, **Discard** or **Stay**. Stay keeps your stack loaded. If you choose Save and the save fails, the new stack is not loaded either.
- The loaded row carries a green bar on its left edge and a faint green glow, apart from the highlight of the row you clicked, so you can tell which stack is in the viewer. While it has unsaved work, it carries the amber line "Edited, not saved".
- **Painting cells by hand counts as unsaved work.** After a brush stroke on the labels in the viewer the row reads "Edited, not saved" and the card reads "Unsaved edits · measurements stale". Loading another stack, a Browse or leaving Step 4 then asks first.
- While a stack loads, a Measure or a Smooth runs, the labels cannot be painted: a stroke then would be thrown away when the job lands.
- Leaving Step 4 with unsaved work asks whether to save now, with **Save & Leave** or **Leave Without Saving**. If the save fails, you stay in Step 4 and a window says so (see *Messages*).
- Under the list, a dim line names what is missing. For example "Wound_patch_1.tiff is not reconstructed yet; it appears here after Reconstruct." or "2 stacks are not reconstructed yet; they appear here after Reconstruct."

### The stack card

The stack card describes the loaded stack.

At the foot of the left column, a small card describes the loaded stack:

- **line 1:** its name;
- **line 2:** a pill telling you the state of your work:
  - "Unsaved edits · measurements stale" (amber): cells were removed or smoothed and not saved. The measurements no longer describe them.
  - "Unsaved edits" (amber): the last Measure took the border cells out of the stack and has not been saved yet. The measurements describe the cells as they are now.
  - "Unsaved marks" (amber): only good or bad marks changed. Nothing needs measuring again.
  - "Measurements stale" (amber): the cells or the voxel size changed since the last Measure.
  - "Measuring…" (grey): a Measure is running.
  - "Saved" (grey): nothing is waiting to be saved.
- **line 3, dim:** size, cells and units. For example "212×1024×1024 · 4,616 cells · µm 1.00 × 0.33 × 0.33 (from Step 1)". Without a voxel size: "160×768×768 · 2,540 cells · in voxels", the last words amber.

If the voxel size changed in Session since the last Measure, the card also says "Voxel size changed since the last Measure."

With nothing loaded, the card reads "No stack loaded."

## Measure

Measure gives every cell its numbers.

Its line: "Measure every cell — size, shape, brightness, neighbours — in real units."

The chip at the right of the title says when the stack was last measured, and how many cells there were:

- "14:02 · 4,653 cells";
- "stale · 14:02 · 4,653 cells" in amber, when the cells or the voxel size changed since;
- "not measured".

The big button reads "Measure cells…" the first time and "Measure again…" after. Its help line: "Measure every cell of the loaded stack. The Workbench opens when it is done."

- It opens the Extract Features window. Every feature is measured; the window's **PCA Preset** and ticks only choose the features of the first map. The measuring then runs in the background.
- **Skip probability features (recommended after smoothing)** leaves out the features read from the model's probability map, which no longer lines up with smoothed outlines.
- Step 4 measures the same [features](step3_feature_catalogue.md) as Step 3.
- Measurements use the stack's voxel size: µm, or voxels when the stack has none. The voxel size used is recorded with them. So the exported table always states the units the numbers were made in.
- Cells cut by the stack's edge, touching any of its six faces, are marked border cells. Measure removes them from the stack only when **Remove border cells from final results** is ticked; the tick starts ticked after a smoothing.
- Once border cells were set aside, every later Measure removes them again, whatever the tick says. The export always leaves them out, and the maps are fitted without them.
- **Measuring again keeps your marks.** Every good or bad mark is carried over to the same cell. Cells that no longer exist drop out, and new cells start unmarked.
- When it ends the status line says, for example, "Measured 4,616 cells of WholeScale_patch_2.tiff." followed by how many marks were kept, for example "1,180 marks kept."
- Measuring a finalized stack asks first: "WholeScale_patch_1.tiff is finalized. Measuring again takes it out of Export until you Finalize it again." Afterwards it reads **measured** again, until you finalize it.

**Open Workbench**: "Open the Workbench to look at the cells and mark them good or bad." See *The Workbench* below.

**What is measured?**: "List every measurement and what it means." It opens the [Workbench guide](step4_workbench.md#the-features-tab) in the help window, at *The Features tab*: the table of every measured feature; the [Feature catalogue](step3_feature_catalogue.md) defines each one.

### What Measure computes

Measure reads the cells, the stack's image and the probability map.

1. **The features.** Every feature in the [Feature catalogue](step3_feature_catalogue.md), except Overlap with other run, which compares two Step 3 runs. Brightness is measured on the channels ticked under **Channels to measure**.
2. The probability features read the joined [probability map](step3_terms.md#probability-map) Reconstruct saved, unless **Skip probability features** is ticked.
3. **The Z direction.** **Z orientation**, set in Session, tells the [Cross-Section](step3_feature_catalogue.md#cross-section) features which end of a cell is basal.
4. **Border cells** are measured with the rest, so their neighbours' features count them. With **Remove border cells from final results** ticked, they are then taken out and kept in a file.
5. **The QC score.** Each cell gets the [QC score](step3_feature_catalogue.md#the-qc-score): its mean distance from typical, in [robust z-scores](step3_terms.md#robust-z-score), signs dropped. It uses the 15 features Step 3 ticks by default, or 12 without the probability features.
6. While the border cells stay, the score's typical values are worked out without them. With **Remove border cells from final results** ticked, they join that fit and are then removed.
7. **The first map.** A PCA of the features the window ticks, coloured by the QC score.

**No tiers in Step 4.** Step 3 sorts its objects into tiers by the score. Step 4 marks nothing by itself: every cell starts unmarked until you mark it.

### While Measure runs

Measure runs in the background and locks the stack.

- An amber line sits at the top of Session, Segment and this section: "Measuring — wait for it to finish. The stack list, the edits, Save, Finalize, Export and the other steps are locked."
- The stack list cannot be clicked: loading another stack would swap it out from under the measurement.
- Everything in the right column is grey except **What is measured?**, which still opens the Workbench guide, and the four **?** buttons, which still open this guide.
- If the Export window is open, its buttons are grey too, and its status line shows the same sentence as the running job (an export's own line is "Exporting… the window’s buttons wait until it ends.").
- The bar shows the progress, for example "Measuring · 62%".
- The status line gives the time left, worked out from the progress so far, for example "about 1 min left".
- A Measure cannot be cancelled in this release. It usually takes minutes.

## Review

Review counts your marks and removes the bad cells.

Its line: "Cells you mark good or bad in the Workbench are counted here."

The chip counts the marks, for example "1,204 good · 0 bad · 3,412 unmarked": good in green, bad in red, unmarked in grey. Step 4 has only two marks, good and bad. Every other cell is **unmarked**.

**Remove bad cells**: "Remove the cells marked bad. Undo can bring them back until you Save."

- A red confirmation asks first, for example "Remove 12 bad cells from WholeScale_patch_2.tiff? Undo can bring them back until you Save."
- Afterwards the status line says, for example, "Removed 12 cells (4,604 left, not saved). Save keeps it."
- Remove sets the bad cells' voxels to 0. Their rows stay in the table, marked removed. The export leaves them out; the Workbench's **Removed** toggle draws them hollow.
- Before the first Remove, Step 4 keeps a copy of the stack's table with every cell in it.
- The removed cells' neighbours keep their old numbers, so the measurements are stale until you measure again.
- Removing cells clears the maps in the Workbench (PCA, UMAP and t-SNE), because those were made from the old cells.

**Undo**: "Take back the last Remove or Smooth, until you Save. The maps are not brought back: compute them again."

- Undo goes back **one** step: the last Remove bad cells or Smooth outlines, whichever came last. A second edit replaces the first.
- If you painted cells by hand after a Smooth, Undo would throw your painting away, so it refuses: "Undo is off: cells were painted by hand after the smoothing."
- It then says, for example, "Undid the last Remove bad cells."
- The Undo slot is emptied by Save, Measure, Reset, loading another stack and changing the project folder.
- With nothing to undo, pressing it says "Nothing to undo."
- Marks have their own Undo, in the Workbench.

## Tidy

Tidy rounds off jagged outlines.

Its line: "Round off jagged outlines. A cell too thin to survive is kept as it was."

The chip says when the stack was last smoothed, and how many cells were too thin to smooth. For example "14:12 · 3 thin kept", or "not smoothed".

**Strength**: Light, Medium (the default) or Strong. Its help line: "How strongly to round off the outlines." Light is half of Medium, and Strong is double. If you change the numbers under Advanced by hand, the box reads Custom.

**Smooth outlines**: "Smooth every cell’s outline. A cell too thin to survive is kept as it was."

- Each cell's shape is blurred along Z and across, then cut back to a sharp edge (a [signed-distance map](step3_terms.md#signed-distance-map)). Where two cells meet, the lower ID wins.
- It runs in the background on a copy of the cells, with the same method as Step 3's Batch Refine. The result is swapped in when it is done.
- The status line then says, for example, "Smoothed 4,616 cells (18,402 voxels changed, not saved). Save keeps them."
- **Thin cells are kept, not deleted.** A cell so thin that smoothing would make it vanish is left exactly as it was. The chip counts it.
- **Outlines differ slightly from older versions of EpiCycle.** Smoothing now works in a wider region around each cell. It also starts every cell from the same picture. The log says so on every run. A stack smoothed with an older version will not match voxel for voxel.
- While it runs, the amber line reads, for example, "Smoothing WholeScale_patch_2.tiff. Wait for it to finish. The stack list, the edits, Save, Finalize, Export and the other steps are locked."

### How Smooth works

Smooth rounds off each cell on its own, then writes them all back.

1. Each cell is cut out with a margin of 2 + ⌈4σ⌉ voxels on each axis.
2. Its [signed-distance map](step3_terms.md#signed-distance-map) is blurred with a Gaussian, more along Z than across, as **Strength** sets. The new outline is where the blurred map crosses zero.
3. With **Keep each cell in one piece**, a cell the blur would split is rejoined along its widened skeleton. Either way, only its largest piece is kept.
4. Cells are written back lowest ID first, each only into empty voxels. So where two cells reach for the same voxel, the lower ID gets it.
5. A cell the blur would erase is left as it was, and the chip counts it.

**Voxels, not µm.** **Strength** sets the blur in voxels. Medium is 3.0 slices up and down and 1.5 pixels across, on every stack. The µm shown are those voxels times the voxel size. So on thicker slices, Medium reaches further in µm.

## Fix by hand

Fix by hand comes after the release.

The chip reads "after the release". The line under it reads "Opens the 3D curator on this stack. After the release." The button **Fix by hand in 3D…** is always grey in this release. Its help line: "Fix cells by hand in 3D. This comes after the release."

## Advanced (closed)

Advanced holds the smoothing reach, the channels and Reset.

The hint beside it reads "smoothing in µm · Reset".

- The two smoothing distances: "How far the smoothing reaches, up and down / across." One is along Z (up and down), one within each slice (across).
  - They are in µm when the stack has a voxel size, and in voxels when not.
  - Medium is 3.0 voxels up and down and 1.5 across. Changing them turns the strength box to Custom.
- **"Keep each cell in one piece"** (a tick): "Keep each cell in one piece: if smoothing would split a cell, it is reconnected."
- **Channels to measure**: "Tick the channels whose brightness is measured; the names head the brightness columns of the table." One row per channel of the loaded stack, each with a tick labelled Measure and a name you can edit. Measure reads them.
- **Reset** (red): "Put back the cells Reconstruct made. Your edits, measurements and exported 3D meshes are deleted."
  - A red confirmation asks first, for example "Reset WholeScale_patch_2.tiff to the cells Reconstruct made? Your edits, measurements and exported 3D meshes for it are deleted."
  - Reset puts back the cells exactly as Reconstruct made them. The status line then says, for example, "Reset WholeScale_patch_2.tiff to the cells Reconstruct made (4,653 cells)."
  - It **deletes** everything made from the edited cells: the measurements, your good and bad marks, the neighbour table, the saved maps, the border cells, the smoothed outlines and the stack's exported 3D meshes folder.
  - The stack goes back to **reconstructed**, and the Undo slot is emptied.
  - Reset needs the copy of the original cells that Step 4 keeps the first time a stack is loaded. Without one, the status line says, for example, "There is no original result to go back to for WholeScale_patch_2.tiff."

## Finish this stack

Save writes the stack to disk; Finalize also marks it done.

Its line: "Finalize saves this stack and marks it done, so Export takes it. It locks nothing."

**Save**: "Write this stack’s cells and measurements to disk; after this, Undo cannot go back further."

- Save asks first: "Write WholeScale_patch_2.tiff’s cells, measurements, marks and maps to disk?" On a finalized stack it adds " This takes it out of Export until it is finalized again."
- When it is done: "Saved WholeScale_patch_2.tiff."
- Save writes to a temporary file first, then replaces the old one. A crash during a save never leaves a broken file.
- While it runs: "Saving WholeScale_patch_2.tiff. Wait for it to finish. The stack list, the edits, Save, Finalize, Export and the other steps are locked."

**Finalize** saves the stack and marks it **finalized**, so the Export window takes it. It asks first: "Save WholeScale_patch_2.tiff and mark it finalized, so Export takes it?" and then says "Finalized WholeScale_patch_2.tiff." You can still edit it later; see *Editing after Finalize* below.

When Save or Finalize is grey, the page says why:

- Save, with nothing loaded: the stack card says "Load a stack to save it."
- Save, with nothing to save: the stack card's pill says "Saved".
- Finalize, never measured: the amber line under the two buttons says "Measure this stack first."
- Finalize, measurements out of date: "Save and re-measure first." The cells or the voxel size changed since the last Measure. The measurements would not describe the cells you are finalizing.

Unsaved **marks** never grey Finalize: Finalize saves them.

### Editing after Finalize

A finalized stack can still be edited.

Finalize locks nothing. You can still remove, smooth or reset a finalized stack. It keeps the word **finalized**, but its Measure chip turns stale.

The Export window then refuses it until you measure and finalize it again, because its measurements no longer describe its cells. Step 4 knows by comparing the stack's files with the ones it saw at Finalize.

### The bar and the status line

The bar shows the running job; the line, the last message.

The progress bar under Finish this stack carries Measure, Smooth, Save and both exports. After a job it reads "Done". **Export…** sits at its right. The status line under it shows the section's last message, cut to one line.

## The Export window

The Export window writes the tables and the meshes.

**Export…** opens it. Its help line: "Opens the export window: features from every finalized stack, 3D meshes for the loaded stack."

- Export… works whether or not a stack is loaded. It is grey only while a Step 4 job runs.
- The window stays open beside the panel while you work. **Close** hides it.

Its title is "Export — the end of Step 4". Top to bottom it reads:

- "Workspace-wide: works on every finalized stack, whichever stack is loaded."
- a count of the stacks that can go, for example "3 of 5 stacks can go into Export features:"
- a list of the reconstructed stacks, one line each: tick, status, name, and, at the right in amber, why a stack cannot go. The tick's help line: "Finalized stacks that go into Export features; a stack that cannot go says why."

In that list:

- Finalized stacks are ticked. You can untick one to leave it out of **this** export only. Next time the window opens, it is ticked again.
- "finalize it first": measured, not finalized. The row is grey and cannot be ticked.
- "measure and finalize it first": reconstructed, not measured. Grey, and cannot be ticked.
- "edited after Finalize: measure and finalize it again": its cells or voxel size changed after Finalize (see *Editing after Finalize*). Grey, and cannot be ticked.
- "in voxels, not µm": a stack with no voxel size. It still goes and stays ticked. Its rows in the table say voxels.
- "changed after Finalize: finalize it again": only its measurements file changed after Finalize (for example marks saved since). Grey until you finalize it again.
- "its unsaved edits are not in the table": the loaded stack has edits you have not saved. It goes as it was finalized.
- "finalized before its files were recorded": finalized with an older EpiCycle, and its files are unchanged since. It goes; finalize it again to be sure.
- "measured before units were recorded: measure and finalize it again": measured with an older EpiCycle, so the table cannot say its units. It goes, and its rows say unknown in `meta_units`.
- If the list changes while the window is open, it updates itself. If you press Export features just as a ticked stack stops qualifying, nothing is written and the status line says "The list changed; check the ticks and export again."

### Export features

Export features writes one table of every finalized cell.

The button reads, for example, "Export features (3 stacks)". Its help line: "Write one table of every cell from the finalized stacks, ready for your notebooks." Under it: "One table of every active cell; removed and border cells are left out, and a column names the stack and the model."

- It first opens a save window, so you choose where the table goes. It suggests the project's artifacts\step4\exports\ folder.
- The table holds each stack as it was when you finalized it. Unsaved edits of the loaded stack are not in it; a Save after Finalize takes the stack out of Export until you measure and finalize it again.
- If only some measurements exist on every stack, you are asked which ones to keep.
- The file is offered in artifacts\step4\exports\, named with the date and the number of stacks, for example features_2026-09-29_3stacks.csv, so a new export never overwrites an earlier one. You can change the name or the folder.
- When it ends, the status line says, for example, "Exported 3 stacks (11,512 cells) to features_2026-09-29_3stacks.csv".
- The window then shows the last export, for example "Last exported 15:31 · 3 stacks · features_2026-09-29_3stacks.csv". The full path is in the log, and in the status line's tooltip.
- The log also says how many removed or border cells were left out.

The table has one row per cell and one column per measurement, plus these columns:

- `stack_name`: the stack each cell comes from;
- `meta_model`: the model that made the stack's cells (empty for a stack made before models were recorded);
- `meta_units`: um, voxels, or unknown (measured before units were recorded);
- `meta_spacing_z`, `meta_spacing_y`, `meta_spacing_x`: the voxel size the measurements were made with (empty for a stack in voxels).

The `meta_` columns describe the cells; they are not measurements. Leave them out, and the label and the 0/1 flag columns too, when you choose numeric columns for an analysis, such as a PCA or a UMAP in your notebooks.

Stacks in µm and stacks in voxels can share one table. The `meta_units` column tells them apart: do not compare their numbers directly.

When the button is grey, the window's status line says why:

- "Finalize a stack first." (no stack is finalized);
- "Tick a stack to export." (you unticked every stack);
- "Exporting… the window’s buttons wait until it ends." (an export is running).

### Export 3D meshes…

Export 3D meshes… saves each cell of the loaded stack as a surface.

Its help line: "Save each cell of the loaded stack as a 3D surface file for rendering or printing."

- It works on the stack loaded in Measure & tidy, named beside the button, for example "the loaded stack, WholeScale_patch_2.tiff".
- With nothing loaded, the button is grey and the line reads "Load a stack in Measure & tidy first."
- "Saves first if there are unsaved edits, then writes one surface file per cell to artifacts\step4\meshes\WholeScale_patch_2.tiff\." The folder is named after the stack's file.
- With unsaved edits, a window says so first: "WholeScale_patch_2.tiff has edits that are not saved. The meshes are made from the saved cells, so it is saved first."
- If that save fails, no meshes are written. Meshes are never made from old cells.
- When it ends: "Exported 4,616 meshes to WholeScale_patch_2.tiff/".
- A cell smaller than 10 voxels is too small to have a surface and gets no mesh. The line then counts them, for example "Exported 693 meshes to Wound_patch_1.tiff/ (8 cells under 10 voxels: no mesh)", and the log in Diagnostics lists their numbers.
- Each mesh is a plain text .obj file (UTF-8, one vertex or face per line), which any 3D viewer or Python library can open.

While either export runs, the window's buttons are grey, but Close stays live. The amber line at the top of the panel's sections reads "Exporting. Wait for it to finish. The stack list, the edits, Save, Finalize, Export and the other steps are locked."

## The Workbench

The Workbench is where you look at the cells and mark them.

**Open Workbench** opens the EDA Workbench, a dock beside the panel; it also opens by itself when a Measure finishes. Marks show at once in the Review chip, and **Save** keeps them. While a Step 4 job runs, its mark buttons are grey.

The [Workbench guide](step4_workbench.md) explains the plot, the marks and its three tabs.

## When things are grey

A grey control shows no tooltip, so the page says why.

| Control | Grey when | Where the reason is |
|---|---|---|
| **Measure cells…** | no stack is loaded | the stack card: "No stack loaded." |
| **Open Workbench** | the stack is not measured | the Measure chip: "not measured" |
| **Remove bad cells** | no cell is marked bad | the Review chip (0 bad) |
| **Undo** | never, outside a running job | pressing it with nothing to undo says "Nothing to undo." |
| **Smooth outlines**, Strength | no stack is loaded | the stack card: "No stack loaded." |
| **Save** | no stack is loaded | the stack card: "Load a stack to save it." |
| **Save** | nothing to save | the stack card's pill: "Saved" |
| **Finalize** | not measured, or measurements out of date | the amber line under the buttons: "Measure this stack first." or "Save and re-measure first." |
| **Fix by hand in 3D…** | always, in this release | the chip "after the release" and the line under it |
| **Reset** | no stack is loaded, or there is no copy of the original cells | nothing says so |
| **Export…** | only while a Step 4 job runs | the amber line at the top |
| **Export features** | nothing finalized / nothing ticked / an export runs | the window's status line |
| **Export 3D meshes…** | nothing loaded / an export runs | the line beside it / the window's status line |

**While a Step 4 job runs** (in Segment or here), one amber line names it. The same line sits at the top of Session, Segment and this section, and says what is locked. The other steps of EpiCycle are locked too until it ends.

## Under the hood

Where Measure & tidy keeps each stack's files.

- **The cells** are `labels_3d.tif`, in the stack's folder under `artifacts/step4/runs/`. The first load copies it as `labels_3d_original.tif`, which **Reset** puts back.
- Border cells set aside by Measure go to `border_cells.tif`, in the same folder.
- **The table** is in `artifacts/step4/qc/`, named after the stack file and ending `_features.csv`.
- Beside it, the file ending `_adjacency.csv` lists every pair of cells within 5 voxels of each other. Each cell is grown one voxel at a time to find them. Each pair's contact is counted from the lower ID's side. The copy kept before the first Remove ends `_features_raw.csv`.
- **Measure** writes its table under a temporary name. It replaces the saved table only if the run ends without an error. The same stack must still be loaded, with its cells unchanged.
- **Finalize** records the size and the time stamp of the cells file and the table. A later change to either takes the stack out of Export.
- **The maps** are in `artifacts/step4/eda/`: see the [Workbench guide](step4_workbench.md#under-the-hood).
- **Exports** go to `artifacts/step4/exports/` by default, and meshes to `artifacts/step4/meshes/`, one folder per stack.

## Messages

What each Measure & tidy message means, and what to do.

| When you see it | What it means | What to do |
|---|---|---|
| "WholeScale_patch_2.tiff could not be loaded. The log in Diagnostics says why." | The stack's files could not be read. | Read the reason in Diagnostics. |
| "Measuring WholeScale_patch_2.tiff failed. The log in Diagnostics says why." | The measuring stopped with an error. | Read the reason in Diagnostics, then measure again. |
| "Smoothing WholeScale_patch_2.tiff failed. Nothing was changed. The log in Diagnostics says why." | The smoothing stopped; the cells are as they were. | Read the reason, then smooth again. |
| "Saving WholeScale_patch_2.tiff failed. Nothing was overwritten. The log in Diagnostics says why." | The save stopped; the files on disk are the last good ones. | Close any program holding the files, or free disk space, then save again. |
| "Saving WholeScale_patch_2.tiff failed, so you are still in Step 4. Your edits are kept; the log in Diagnostics says why." The status line keeps the short form: "Saving WholeScale_patch_2.tiff failed; still in Step 4." | The save before leaving Step 4 failed, so the step did not change. | Read the reason, save, then leave. |
| "Resetting WholeScale_patch_2.tiff failed. Nothing was changed. The log in Diagnostics says why." | Reset could not put the original cells back. | Read the reason in Diagnostics. |
| "There is no original result to go back to for WholeScale_patch_2.tiff." | Step 4 has no copy of the cells Reconstruct made. | Reconstruct the stack again in Segment to start over. |
| "Undo is off: cells were painted by hand after the smoothing." | Undo would throw your painting away. | Your painting stays. To go back further, Reset puts back the cells Reconstruct made. |
| "Nothing to undo." | Save, Measure, Reset or a load emptied the Undo slot. | Nothing to do. |
| "The feature export failed. The log in Diagnostics says why." | The table could not be written. | Read the reason, then export again. |
| "The mesh export failed. The log in Diagnostics says why." | The surface files could not be written. | Read the reason, then export again. |
| "The list changed; check the ticks and export again." | A ticked stack stopped qualifying as you pressed Export features. Nothing was written. | Check the ticks, then export again. |

## Problems

What to check when a stack, a save or an export goes wrong.

### A stack is missing from the list

Only reconstructed stacks are listed. A stack whose last run failed appears once it is reconstructed, or with its earlier result if it kept one.

### Export refuses a finalized stack

The stack was edited after it was finalized. It keeps the word finalized, but the Export window refuses it with "edited after Finalize: measure and finalize it again". Measure it again, then Finalize.

### Measuring again keeps your marks

Marks are carried over to the same cells. Only cells that no longer exist lose theirs.

### Undo cannot go back after Save

Save empties the Undo slot. After that, Reset is the only way back, and it goes all the way back to the cells Reconstruct made.

### Unsaved work stops a change of stack, folder or window

Loading another stack or changing the project folder asks you to Save, Discard or Stay. Closing napari asks the same question. Stay keeps the window open, and so does a save that fails.

A stack with no voxel size: see [Session's Problems](step4_session.md#problems). What Reconstruct again deletes: see [Segment's Problems](step4_segment.md#problems).

## Related

The other Step 4 guides, and where each feature is defined.

- [Workbench](step4_workbench.md): the plot, the maps and the marks.
- [Segment](step4_segment.md): Predict and Reconstruct, and what Reconstruct again deletes.
- [Session](step4_session.md): the stacks and their voxel sizes.
- [Feature catalogue](step3_feature_catalogue.md): every feature Measure makes, with its equation.
- [Terms used in Step 3](step3_terms.md): the QC score, PCA, UMAP and the signed-distance map, shared by Step 4.
