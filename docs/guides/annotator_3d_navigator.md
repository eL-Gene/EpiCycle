# Label Navigator

<!-- quick card | find-the-next-object -->
**Find the next object**

> Your objects (cells, nuclei, whatever you segmented) have tiers: curated, good, review, bad, garbage. A tier says how far to trust one.

1. Above the table, untick the tier ticks **C** (curated), **G** (good) and **Ga** (garbage). Only the doubtful review and bad rows stay.
2. The objects stay shown in the views. Click the top row: the annotator's XY, XZ and YZ side views jump to that object.
3. Fix it in the annotator, or press a Mark button right of the table.
4. Press **▶**, under **Merge Into…**, for the next row, **◀** for the one before.

Tip: Tick **Auto-advance**, under ▾ Display options: each Mark or Delete Label then selects the next review or bad row below.

Related: [Sort and filter](#sort-and-filter) · [QC score](step3_curation_qc_features.md#extract) · [Reshape](annotator_3d_reshape.md) · [Refine](annotator_3d_refine.md)
<!-- /quick -->

<!-- quick card | marks-and-deletes -->
**Mark or delete**

> Mark how far you trust an object, or delete it. Commit Triage, under QC Features, deletes every garbage object.

1. Click the object's row. The buttons right of the table act on the row you clicked last.
2. Press **Mark Good**, **Mark Review**, **Mark Bad**, **Mark Garbage** or **Mark Curated**. The Tier column changes; the object stays in the views.
3. Press **Delete Label** to delete the object now. It leaves the views and the table.
4. To join neighbours to it, press **Merge Into…**. In the Merge window, tick them, press **Merge Selected**, then **Accept**.
5. Press **Save Curation**, under **Curate** in the Step 3 panel, to keep the changes.

Tip: **Undo**, beside **Save Curation**, takes back the last mark, delete or merge.

Related: [Marks and deletes](#marks-and-deletes) · [Commit Triage](step3_curation_curate.md#commit-triage)
<!-- /quick -->

<!-- quick card | show-only-some-objects -->
**Show only some objects**

> Hide every other object, to see one object, or a few, without their neighbours in the way.

1. Click a row, then tick **Isolate**, under ▾ Display options at the bottom of this window. Every other object hides, in the 3D view and the side views.
2. **Ctrl+click** more rows to add them. The views wait for **Render Selected**, in the row under **Isolate**.
3. Press **Render Selected**. The selected objects show together, in every view.
4. Untick **Isolate** to see every object again.

Tip: **Isolate while painting** shows only the object your next paint stroke adds to. Right-click an object in a side view to select it; see the annotator's ? for every control.

Related: [Settings](#settings) · [Annotator controls](annotator_3d_main.md#select-an-object-by-right-click)
<!-- /quick -->

<!-- quick card | sort-and-filter -->
**Sort and filter**

> Put the rows in the order you want. Hide the rows you are not working on, so the table stays short.

1. In **Sort**, at the right end of the row above the table, pick an order. Desc puts the largest first, asc the smallest.
2. Untick a tier tick to hide its rows: **C** curated, **G** good, **R** review, **B** bad, **Ga** garbage.
3. Type label IDs in the Find ID(s) field, separated by commas. Only those rows show, whatever the tier ticks say.
4. Press **Esc** in that field to empty it.

Tip: **Score (asc)** puts the objects least like the rest at the bottom. The objects stay shown in the views whatever the table hides.

Related: [The table](#the-table) · [Find the next object](#find-the-next-object) · [QC score](step3_curation_qc_features.md#extract)
<!-- /quick -->

## How it works

The Label Navigator is a floating window of the 3D annotator. It lists your objects (cells, nuclei, whatever you segmented), one row each.

Every object has a tier, saying how far to trust it: curated, good, review, bad or garbage. **Extract**, under QC Features on the Step 3 panel, measures each object. It gives each one a [QC score](step3_terms.md#qc-score) and, from that score, a tier: see [QC tiers](step3_curation_qc_features.md#qc-tiers). Your marks change the tier.

The table stays empty until you press **Extract**. Then the window opens by itself if any object is review, bad or garbage. It does so again each time the annotator opens a patch. Otherwise press **Label Navigator...**, under Tools on the annotator panel.

From the top, the window holds:
- the header, with the window's ? at its right;
- the count line;
- the Find ID(s) field;
- the five tier ticks, with **Sort** at the right end of their row;
- the table, with a column of buttons on its right;
- ▾ Display options at the bottom, with **Isolate**, **Render Selected** and the other ticks under it.

The header names the object your next paint stroke adds to (*Painting:*) and the row you clicked last (*Editing:*).

## The table

The columns are a colour swatch, **ID**, **Volume**, **Z**, **Score** and **Tier**. The swatch is the object's colour in the views. ID is the object's label ID. Volume is its size in 3D, read from the volume in the feature table. Z is the slice of its centroid, the mean position of its voxels. Score is its QC score: the higher, the less like the rest. An object not measured yet shows a dash in the Score column.

**Volume's units.** On a patch with a voxel size, Volume is in µm³. An object changed since the last **Extract** (painted, split or refined) shows a voxel count instead, until the next **Extract**; in a half-size session, a count of half-size voxels. Hover over the column's header for the same rule. So the column can mix the two: press **Extract** before you sort by it or compare sizes.

A click on a row selects that object. The annotator's XY, XZ and YZ side views jump to slices through it. Your next paint stroke adds to it. In the table, **Down** and **Up** step like ▶ and ◀.

The count line, under the header, counts every object by tier, hidden rows included. An object you painted yourself has an empty Tier until you mark it. Its row is in italics on a dark band. No tier tick hides it, and the count line leaves it out.

## Find the next object

Step through the review and bad rows, one object at a time.

1. Untick the tier ticks C (curated), G (good) and Ga (garbage). Only the review and bad rows stay in the table.
2. Click the top row. The side views jump to slices through that object.
3. Fix it in the annotator, or press one of the Mark buttons right of the table.
4. Press ▶ for the next row and ◀ for the one before. They sit under **Merge Into…**, and wrap round at the ends.
5. Type an object's ID in the Find ID(s) field and press **Enter** to jump to it.

With **Auto-advance** ticked, each Mark or Delete Label selects the next review or bad row below. With several rows selected, ▶ and ◀ step through those rows only.

**Check the result.** The side views move to the selected object, and the header names it.

**If it goes wrong.** A row click does nothing while a Reshape, a Refine or an interpolation is open. An interpolation is the fill between two painted slices, under Fill between slices on the annotator panel. The header says *Accept or reject the open edit first.* Accept or reject the edit, then click again.

## Sort and filter

**Sort**, at the right end of the row above the table, orders the rows. In its choices, (asc) means smallest first and (desc) largest first. Tier puts curated first and garbage last. Volume (desc) puts the largest first. Z (asc) starts at the first slice. ID (asc) goes from the lowest ID up. Score (asc) puts the objects least like the rest last, then the objects with no score yet.

The five tier ticks, left of **Sort**, are C (curated), G (good), R (review), B (bad) and Ga (garbage). Unticking one hides its rows from the table. The objects stay shown in the views.

The Find ID(s) field takes label IDs separated by commas. Only those rows show, whatever the tier ticks say. **Enter** with one ID selects that object, as a click would. With several IDs it selects them all, ready for **Render Selected**. **Esc** empties the field.

## Marks and deletes

Mark how far you trust an object, or delete it.

1. Click the object's row. The buttons right of the table act on the row you clicked last.
2. Press **Mark Good**, **Mark Review**, **Mark Bad**, **Mark Garbage** or **Mark Curated**.
3. To delete the object from the patch, press **Delete Label**.
4. To join neighbours to it, press **Merge Into…**. In the Merge window, tick them, press **Merge Selected**, then **Accept**.
5. Press **Save Curation**, under **Curate** in the Step 3 panel, to keep the changes on disk.

A Mark changes only the Tier column; the object stays in the views. Good, review and bad are notes for you: no later step acts on them. Model Refinement trains on every object left in a finalized patch, whatever its tier, so fix or delete a bad object rather than only marking it. **Commit Triage**, under QC Features on the Step 3 panel, deletes every garbage object. Bad objects are never deleted.

A Mark acts on one object. To mark many at once, draw a loop round them on the Step 3 panel's QC plot (a lasso). Then assign a tier there: see [Lasso](step3_curation_qc_plot.md#selection).

**Delete Label** deletes the object from the patch at once: it leaves the views and the table. While **Isolate** or **Isolate while painting** hides the other objects, the rule changes. It deletes the object named after *Painting:* in the header, if that object is shown.

**Merge Into…** opens the Merge window, titled *Merge Into Label* and the ID. It lists the object's neighbours, those within 3 voxels of it: touching ones first, then those 2 and 3 voxels away. The distance is in voxels, so along Z it reaches further in µm than across. Tick the ones to join; the views show them with it. **Merge Selected** joins them, and **Accept** keeps the result. **Cancel** closes the window and undoes the join. The object whose row you clicked keeps its ID, and its tier becomes curated. The joined objects' rows leave the table.

**+ New Label** picks an unused ID for your next paint stroke. Its row joins the table once you paint, with an empty Tier.

**⚙ Batch Refine…** sits at the bottom of the button column. It opens the Batch Refine window: one Refine recipe on many objects. See [Run a recipe on many objects](annotator_3d_refine.md#run-a-recipe-on-many-objects).

**Check the result.** The Tier column or the list of rows changes at once.

**If it goes wrong.** **Undo**, beside **Save Curation**, takes back the last mark, delete or merge.

## Show only some objects

Hide every other object, to see one object, or a few, without their neighbours in the way.

1. Click a row, then tick **Isolate**, under ▾ Display options at the bottom of the window. Every other object hides, in the 3D view and the side views.
2. **Ctrl+click** more rows to add them, or **Shift+click** to add a run of rows.
3. Press **Render Selected**, in the row under **Isolate**, to show all the selected objects.
4. Untick **Isolate** to see every object again.

With **Isolate** ticked, a click on one row shows that object alone at once. After a Ctrl+click or a Shift+click the views wait. **Render Selected** can be pressed while the selected rows differ from what the views show.

**Isolate while painting** shows only the object your next paint stroke adds to. **Right-click → select** picks an object by right-clicking it in a side view. A right-click selects nothing while a Reshape, Refine, Add or interpolation waits for its Accept. The Merge and Batch Refine windows pause it too; the tick stays on.

**Check the result.** Only the chosen objects show, in the 3D view and the side views.

**If it goes wrong.** A tick on **Isolate** springs back while a Reshape, a Refine or an interpolation is open. The header says *Accept or reject the open edit first.* Accept or reject the edit, then tick **Isolate** again.

## Settings

The ticks under ▾ Display options, at the bottom of the window.

| Setting | What it does | Default | When to change |
|---|---|---|---|
| **Isolate** | Shows only the selected objects, in the 3D view and the side views | Off | To look at one object alone |
| **Isolate while painting** | Shows only the object your next paint stroke adds to | Off | While you build up a new object |
| **Render Selected** | Shows all the selected objects at once | Grey until **Isolate** is ticked and two or more selected rows differ from the views | After Ctrl+click on several rows |
| **Right-click → select** | A right-click on an object in a side view selects its row | On | Untick it if it gets in your way |
| **Auto-advance** | After a Mark or Delete Label, selects the next review or bad row below | Off | When you work down a list |

## Problems

What to check when the table, a click or a button does not respond.

### The table is empty

The objects are not measured yet. Press **Extract** under QC Features.

### A row click does nothing

A Reshape, a Refine or an interpolation is open. Accept or reject it first.

### A right-click selects nothing

A Reshape, Refine, Add or interpolation waits for its Accept, or **Right-click → select** is unticked. Finish the edit first.

### + New Label, Delete Label and Merge Into… are grey

A Reshape, Refine, Add or interpolation waits for its Accept, or the Batch Refine window is open. **+ New Label** and **Delete Label** are also grey while the Merge window is open.

After you paint, **+ New Label** and **Delete Label** stay grey until you click another row. Until then **Clear Edits** can still put your strokes back, and the two buttons wait for that.

### A marked object is still in the views

A Mark changes only the tier. **Commit Triage**, under QC Features, deletes the garbage objects. Bad objects are never deleted.

### A mark changed by itself

The tier lines on the QC score histogram sort objects into tiers: see [Tier lines](step3_curation_qc_plot.md#histogram). Moving a line sets every tier again from the QC score, your marks included. Only curated objects keep their tier. Press **Mark Curated** on an object you have checked by hand.

### The 3D view is empty after Render Selected

A known fault. After one object was shown alone, Render Selected with three or more objects can leave the 3D view empty. The side views show them.

## Related

The guides of the tools the table leads to.

- [3D Curation Tools](annotator_3d_main.md): right-click, the channel keys and the brush.
- [QC Plot](step3_curation_qc_plot.md): the lasso and the tier lines, for many objects at once.
- [Curate](step3_curation_curate.md): **Save Curation** and **Commit Triage**.
- [Refining the shape of one object](annotator_3d_refine.md): one recipe on many objects with **⚙ Batch Refine…**.
- [Reshaping an object](annotator_3d_reshape.md): split an object the table found.
- [Fill between slices](annotator_3d_refinement.md): redraw an object on a few slices.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
