# Workbench

<!-- quick card | the-plot -->
**Read the map after Measure**

> After a Measure, the plot shows one point per cell. It starts as a PCA map, coloured by the QC score.

1. Each point is one cell. A point far from the cloud is a cell unlike most others in the stack.
2. Pick another layout above the plot: **Scatter**, **PCA**, **UMAP**, **t-SNE** or **Violin**.
3. Pick a feature or the marks in **Colour by**. A feature adds **Scale** and **Colours**.
4. Tick **Colours in viewer** to paint the cells in the viewer with the plot's colours.
5. The line at the top counts the cells and the selection, and names the colouring.

Tip: On the Rank scale, red is the top few percent of this stack. That is not a bad cell for sure.

Related: [The plot](#the-plot) · [Reading the maps](step3_curation_qc_plot.md#reading-the-maps) · [The QC score](step3_feature_catalogue.md#the-qc-score)
<!-- /quick -->

<!-- quick card | selection -->
**Select cells**

> Pick out a group of cells on the plot, to look at them or mark them.

1. Turn on **Lasso** and drag a loop around the points you want.
2. Or click one point, or click a colour in the legend under the plot.
3. Or click a feature on the Features tab, press **Gate** and drag a range on its histogram.
4. The card under the plot counts the selected cells and shows their marks.
5. Press **✕ Clear**, or **Esc**, to drop the selection.

Tip: Another plot type keeps the selection. Follow a lasso from the PCA onto the UMAP.

Related: [Selection](#selection) · [Mark good or bad](#marks)
<!-- /quick -->

<!-- quick card | marks -->
**Mark good or bad**

> Mark the selected cells good or bad. The marks join the stack's table when you save.

1. Select cells first.
2. Press **Mark good** or **Mark bad**. With the Workbench focused, the **G** and **B** keys do the same.
3. **Unmark** returns the selected cells to unmarked.
4. **↶ Undo**, or **Ctrl+Z** with the Workbench focused, takes back the last mark.
5. Press **Save** in Measure & tidy to keep the marks.

Tip: Marking keeps the maps and the groups. You can go on marking while a UMAP is computed.

Related: [Marks](#marks) · [Remove the bad cells](step4_measure_tidy.md#review)
<!-- /quick -->

<!-- quick card | the-features-tab -->
**Choose the features**

> Tick the features that feed the PCA, the UMAP, the t-SNE and the groups.

1. Open the **Features** tab. Each row is one feature, with its shape and its skew.
2. Tick or untick a feature. **Defaults** ticks the default set again.
3. **Rescale** says how a feature is transformed first: log for a long right tail, none for bounded ones.
4. **Auto rescale** sets every feature's rescale by that rule.
5. Click a row for its histogram, then **Colour plot by this** to colour the plot by it.

Tip: After a change, the Map tab says the PCA is out of date. Press **Compute PCA** again.

Related: [The Features tab](#the-features-tab) · [Feature catalogue](step3_feature_catalogue.md)
<!-- /quick -->

<!-- quick card | the-map-tab -->
**Make a UMAP or t-SNE**

> Lay the cells out by how alike they are: a PCA first, then a UMAP or a t-SNE.

1. Open the **Map** tab. **Compute PCA** makes the PCA from the ticked features.
2. Under UMAP, set **Neighbours** and **Spacing**, then press **Compute UMAP**.
3. Or press **Compute t-SNE** under t-SNE.
4. **Start from** picks the PCA components, the default, or the rescaled features.
5. The busy strip shows the time left. **■ Stop** drops the run and keeps the last map.

Tip: A UMAP takes about 45 s for 3,000 cells. The first one of a session can take longer while it warms up.

Related: [The Map tab](#the-map-tab) · [Reading the maps](step3_curation_qc_plot.md#reading-the-maps)
<!-- /quick -->

<!-- quick card | the-groups-tab -->
**Find groups**

> Colour the cells by groups of similar cells. Marks are not changed.

1. Open the **Groups** tab and pick a **Method**: **Leiden**, **HDBSCAN**, **K-means** or GMM.
2. Set the method's own field, such as **Resolution** or **Number of groups**.
3. Leave **Seed** as it is to get the same groups again.
4. Press **Cluster**. The plot is coloured by group: G1, G2 and so on.
5. Click a group in the legend under the button to select its cells.

Tip: HDBSCAN leaves stragglers out of every group. The legend calls them noise.

Related: [The Groups tab](#the-groups-tab) · [Cluster](step3_terms.md#cluster)
<!-- /quick -->

The Workbench is a dock beside the Step 4 panel. It plots the measured cells of the loaded stack, so you can find the odd ones and mark them good or bad.

Step 4 calls everything it segments a cell: your cells, or nuclei if your model finds nuclei. The Workbench words follow the panel: *cells*, *marks*, *good*, *bad* and *unmarked*.

## How the Workbench works

The Workbench plots the cells of one stack at a time.

It opens by itself when a Measure finishes, and **Open Workbench** in Measure & tidy brings it back. It always shows the stack loaded in Measure & tidy. Top to bottom it holds:

1. The line at the top: how many cells, how many are selected, what the colours mean, and the **Colours in viewer** tick.
2. **The plot**, with its legend.
3. **The selection card**: the selected cells, their marks and the mark buttons.
4. **The busy strip**, only while a map is computed.
5. **The divider**, then three tabs: **Features**, **Map** and **Groups**.

The maps are made in this order. The ticked features are rescaled one by one, then scaled together, then turned into a PCA. UMAP, t-SNE and the groups start from the PCA by default.

The scaling and the PCA are fitted without the border cells, the cells touching a face of the stack, then every cell is placed on the same axes.

Marks change only a column of the stack's table. The maps, the groups and the selection stay. **Save** in Measure & tidy writes the marks, the ticked features and the maps with the stack, so the Workbench comes back as you left it when you load the stack again.

## The plot

The plot shows one point per cell.

After a Measure the plot is the PCA of the measured features, coloured by the [QC score](step3_terms.md#qc-score) on the Rank scale. The QC score says how unusual each cell is next to the rest of the stack; see [The QC score](step3_feature_catalogue.md#the-qc-score).

The row above the plot picks the layout:

| Button | What it shows |
|---|---|
| **Scatter** | Any two features against each other, in their own units. |
| **PCA** | Two [principal components](step3_terms.md#pca) of the ticked features; the axes row picks which two. |
| **UMAP** / **t-SNE** | A map that keeps each cell's nearest neighbours close ([UMAP](step3_terms.md#umap), [t-SNE](step3_terms.md#t-sne)). Empty until you compute it on the Map tab. |
| **Violin** | The spread of one feature, one violin per group of cells. |

Three toggles follow. **Lasso** selects with a loop. **Density** draws contour lines where cells are packed densely. **Removed** shows cells removed in earlier edits as hollow grey points, which cannot be selected; it is off at first.

**Colour by** colours the points by the marks (QC tier), a group, the border cells or any measured feature. With a feature, **Scale** (Linear, Log or Rank) and **Colours** appear, and a bar under the plot shows the feature's range. On the Rank scale, colours follow the percentile within this stack.

The legend under the plot counts the cells of each colour. A click on a colour selects those cells.

**Colours in viewer** paints the cells in the napari viewer with the plot's colours, for every choice of Colour by, Scale and Colours. Removed cells get no colour. Untick it to give the viewer napari's own label colours back.

### Reading the maps

A distance on PCA means something; on UMAP and t-SNE, much less.

A cell far from the cloud on the PCA is far from typical in its features. UMAP and t-SNE keep who is near whom, and little else: the gaps between islands and the islands' sizes are not distances.

Use those two maps to see groups, and the PCA or a scatter to find outliers. Step 3's QC plot guide explains this at length in [Reading the maps](step3_curation_qc_plot.md#reading-the-maps).

## Selection

A selection is the group of cells the marks act on.

- **Lasso**: turn it on and drag a loop around points. A click without dragging selects one cell.
- A legend colour: click it to select every cell of that colour.
- **Gate**: in a feature's detail panel on the Features tab, press **Gate** and drag a range on the histogram. The cells whose value falls inside it are selected.
- **✕ Clear**, or the **Esc** key, drops the selection. It never changes a mark.

The selection card under the plot says how many cells are selected, or the label ID of a single cell. A bar shows their mix of marks, with a count for each. The last line gives the totals of the whole stack: good, bad and unmarked.

Another plot type keeps the selection. On a violin, the lasso does not work: click a group to select it.

## Marks

Step 4 has two marks: good and bad.

Every other cell is unmarked. A Step 3 tier read as garbage counts as bad here, and review or curated count as unmarked.

- **Mark good** and **Mark bad** mark every selected cell. With the Workbench focused, the **G** and **B** keys do the same.
- **Unmark** returns the selected cells to unmarked.
- **↶ Undo** (or **Ctrl+Z**, with the Workbench focused) takes back the last mark, one mark at a time.

The message line of the card says what each press did. The Review chip in Measure & tidy counts the marks at once, and the stack card there reads unsaved marks until you press **Save**.

The marks' history belongs to the loaded stack. It is cleared by Save, Measure, Remove bad cells, Reset and loading another stack.

Marking never clears a map or the groups, and you can mark while a map is computed. To remove the cells you marked bad, press **Remove bad cells** in Measure & tidy.

## The Features tab

The Features tab chooses what the maps are made from.

The table has one row per measured feature, grouped by category, with these columns:

| Column | What it shows |
|---|---|
| tick | Whether the feature feeds the PCA, the UMAP, the t-SNE and the groups. |
| **Feature** | Its name. The [Feature catalogue](step3_feature_catalogue.md) defines each one. |
| **Shape** | A small histogram of its values after its rescale. |
| **Skew** | How lopsided the values are, as an arrow and a number. |
| **Bell** | A filled dot when the values look bell-shaped: small skew and ordinary tails. |
| **Rescale** | How the values are transformed before the maps: auto, none, log, square root, rank, z-score or clip ends. |

A click on a category header folds or unfolds it; **Ctrl+click** ticks or unticks every feature in it.

Under the table, **All** and **None** tick every feature or none, **Defaults** ticks the default set and sets every rescale back to auto, and **Auto rescale** applies the auto rule to every feature now. A line counts the features used for the maps.

**The auto rule.** A feature whose skew is above 1, a long tail of large values, is log-transformed. A bounded feature, such as sphericity or solidity, is never logged.

**The Bell column** judges by skew and tail weight, not by a normality test. With thousands of cells, a test says not normal for almost any feature. The test's p-value stays in the detail panel.

Click a row to open its detail panel: the histogram, its numbers, **Gate** and **Colour plot by this**. **Colour plot by this** colours the plot, and the viewer under the tick, by that feature; press it again to go back to the colours you had.

When the dock is wide, about 1,000 pixels, the feature panel moves into a column on the left and the Features tab hides.

## The Map tab

The Map tab makes the PCA, UMAP and t-SNE maps.

### PCA

The PCA is the map every other map starts from.

- **Method**: PCA, or Residual PCA, which first removes the effect of cell size from every feature. **Remove the effect of** names the size features it regresses out.
- **Components**: how many principal components to keep, 10 by default. UMAP, t-SNE and the groups start from these.
- **Scaling**: Standard (mean and spread), the default, or Robust (median and MAD), which outliers pull less. Switch to Robust when a few extreme cells or long-tailed features squeeze the rest together. Robust is the [robust z-score](step3_terms.md#robust-z-score) that Step 3's QC score uses.
- **Clip extremes**: off by default. On, it caps every value more than a set number of spreads from the centre, 10 by default, before the PCA.

Press **Compute PCA**. The results card lists every ticked feature against every component, sorted by PC1: green pushes a cell up a component, red down. The bar over each column is its share of the variation.

Cells removed with **Remove bad cells** still join the scaling and the PCA until you measure again. Measure again drops their rows.

When you change the ticks, a rescale, the scaling or the clip, an amber line says the PCA is out of date. The maps on screen stay until you compute them again.

### UMAP

UMAP lays out the cells so near neighbours stay together.

- **Neighbours**: how many nearby cells it looks at, 15 by default. More shows broader structure.
- **Spacing**: how tightly it packs similar cells, 0.1 by default.
- **Start from**: the PCA components (the default) or the rescaled features.
- **Distance**: euclidean (the default), cosine or correlation.

From the PCA, UMAP takes the components as they are. From the features, it transforms and scales them first, as the PCA does.

Press **Compute UMAP**. The random start is fixed, so the same settings give the same map.

### t-SNE

t-SNE is another map of near neighbours.

- **Perplexity**: roughly how many neighbours it balances for each cell, 30 by default.
- **Start from**: the PCA components or the rescaled features.

Press **Compute t-SNE**. It has no Distance field: it always uses straight-line distance, with a fixed random start.

### While a map runs

A map runs in the background while you keep working.

The busy strip under the selection card says what is computed and about how long it takes. Marks, the selection and the plot controls stay live; the other Compute buttons and **Cluster** wait.

**■ Stop** drops the run and keeps the last map. A UMAP or t-SNE cannot be cut short, so the strip says it is stopping until the run ends. A map that lands while you look at another plot type does not take the plot: the Map tab says it is ready.

## The Groups tab

The Groups tab colours the cells by groups of similar cells.

- **Method**: **Leiden** (the default) finds communities in a neighbour graph; **HDBSCAN** finds dense clumps and leaves stragglers out; **K-means** and GMM split the cells into a set number of groups.
- The form shows only the method's own fields: **Resolution** and **Neighbours** for Leiden (1 and 15), **Smallest group** for HDBSCAN, **Number of groups** for K-means and GMM.
- **Smallest group** and **Number of groups** are one value, 5 by default: changing one changes what the other method gets.
- **Start from**: the PCA components, the UMAP or the rescaled features.
- **Distance**: euclidean, cosine or correlation.
- **Seed**: the random start, 42 by default. HDBSCAN has none, so its seed is grey.

Press **Cluster**. The groups are named G1, G2 and so on, each with its count in the legend under the button; click one to select its cells. HDBSCAN's stragglers belong to no group: its result line calls them unassigned, the legend noise. They are not the same as unmarked cells.

**Distance reaches two methods only.** UMAP and Leiden read it. HDBSCAN, K-means and GMM always use straight-line distance, whatever the field says.

Step 3's QC plot groups with no distance setting at all. So Step 3 and Step 4 can group the same cells differently: compare their groups with care. See [Cluster](step3_terms.md#cluster).

## The divider

The divider shares the height between plot and tabs.

Drag it up or down to give the plot or the tabs more room. A double click sets the plot back to its default height.

## When things are grey

A grey control shows no tooltip, so here is each reason.

| Control | Grey when |
|---|---|
| **Mark good**, **Mark bad**, **Unmark** | No cell is selected. A key press then says to select cells first. |
| **↶ Undo** | No mark to take back. |
| **✕ Clear** | Nothing is selected. |
| **Compute PCA**, **Compute UMAP**, **Compute t-SNE**, **Cluster** | A map is being computed. |
| **Seed** | The method is HDBSCAN. |
| Every mark and map button | A Step 4 job runs (a load, Measure, Smooth, Save or an export), or Step 4 is not the open step. The card's message line says which. |

## Under the hood

Where the maps are kept, and how they start.

- **Saved maps.** **Save** writes two files per stack to `artifacts/step4/eda/`: the PCA and maps, and the ticks and settings.
- On a load, they come back only if the stack has the same cells, by count and IDs. Otherwise they are dropped.
- **Fixed starts.** UMAP and t-SNE always start from seed 42. Leiden, K-means and GMM take **Seed**.

## Messages

What the Workbench's lines mean, and what to do.

The Workbench's sentences are shown here in italics.

| When you see it | What it means | What to do |
|---|---|---|
| *Select cells first, then mark them.* | A mark button or key was pressed with nothing selected. | Select cells, then mark them. |
| *The feature list or scaling changed. Press Compute PCA to update the map.* | The maps on screen were made from other features or another scaling. | Press **Compute PCA**. |
| *The UMAP and t-SNE were made from the previous PCA. Compute them again to match.* | A new PCA landed; the other maps are older. | Compute the UMAP or t-SNE again. |
| *Tick at least two features to compute a PCA.* | Fewer than two features are ticked. | Tick more features. |
| *Wait for UMAP to finish, or press Stop.* | One map at a time. | Wait, or press **■ Stop**. |
| *UMAP ready: made from PCA (10 components). Pick UMAP in the plot type to see it.* | The map landed while you looked at another plot. | Press **UMAP** above the plot. |
| *UMAP could not be computed. The log has the reason.* | The run failed. | Read the reason in Diagnostics' log. |
| *UMAP needs at least 3 cells.* | Too few cells to lay out. | Nothing to map. |
| *Compute a UMAP first, or group from PCA or the features.* | **Start from** is UMAP, and there is none. | Compute a UMAP, or start from the PCA. |
| *A Step 4 job is running (Measure). Marking and maps wait until it ends.* | The panel is busy. | Wait for the job to end. |
| *Step 4 is not open. Go back to Step 4 to mark cells.* | The dock was opened from napari's Window menu in another step. | Go back to Step 4. |
| *Reopened as last saved; maps made since the last Save were not kept.* | The dock was closed with its X, then built again from the saved state. | Compute the lost maps again. |
| *The lasso works on maps and scatters. On a violin, click a group to select it.* | Lasso was turned on over a violin. | Click a violin's group instead. |

## Problems

What to check when a map or a mark looks wrong.

### The first UMAP takes a minute

The first UMAP of a session compiles its code first, so the busy strip says it is warming up. Later UMAPs take seconds to tens of seconds, by the number of cells.

### The maps vanished after an edit

Remove bad cells, Measure, Reset and loading another stack change the cells, so the maps made from the old cells are cleared. A map still running is dropped. Compute the maps again.

### The map does not match the ticks

The amber line on the Map tab says so. The UMAP, t-SNE and groups go on using the last PCA until you press **Compute PCA** again.

### The marks are gone after loading another stack

Marks are written with the stack only by **Save** in Measure & tidy. A load with unsaved marks asks first: Save, Discard or Stay.

### Step 3 and Step 4 group the same cells differently

The Workbench's Distance reaches UMAP and Leiden, and Step 4 scales with Standard by default. Step 3's grouping reads no distance setting, and its PCA is robust-scaled. Set the same method, start and scaling before you compare.

## Related

The other Step 4 guides, and the Step 3 map pages.

- [Measure & tidy](step4_measure_tidy.md): Measure, Remove bad cells, Save and Finalize.
- [QC plot in Step 3](step3_curation_qc_plot.md#reading-the-maps): reading PCA, UMAP and t-SNE.
- [Feature catalogue](step3_feature_catalogue.md): every feature, with its equation, and the QC score.
- [Terms used in Step 3](step3_terms.md): PCA, UMAP, t-SNE, cluster and the QC score.
