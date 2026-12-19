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
4. The card under the plot counts the selected cells and shows their marks. **◎ Go to** moves the viewer to them.
5. Press **✕ Clear**, or **Esc**, to drop the selection.

Tip: Another plot type keeps the selection. Follow a lasso from the PCA onto the UMAP.

Related: [Selection](#selection) · [Mark good or bad](#marks)
<!-- /quick -->

<!-- quick card | marks -->
**Mark good or bad**

> Mark the selected cells good or bad. Each mark is saved to the stack's marks file as you make it.

1. Select cells first.
2. Press **Mark good** or **Mark bad**. With the Workbench focused, the **G** and **B** keys do the same.
3. **Unmark** returns the selected cells to unmarked.
4. **↶ Undo**, or **Ctrl+Z** with the Workbench focused, takes back the last mark.
5. No Save is needed: each mark reaches the stack's marks file within about a second.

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

<!-- quick card | grow-or-shrink-a-selection -->
**Grow or shrink a selection**

> Hold a key as you drag a lasso to add cells to the selection or take them out, instead of starting again.

1. Turn on **Lasso** above the plot.
2. Hold **Ctrl** as you drag a loop: the cells inside join the selection.
3. Hold **Alt** as you drag, or Ctrl+Shift, and the cells inside leave it.
4. The card under the plot says how many cells were added or removed.
5. Double-click a point to select that one cell and move the viewer to it.

Tip: Rest the mouse on a point for a moment to read its label, its mark and its values.

Related: [Grow or shrink a selection](#grow-or-shrink-a-selection) · [Go to the selected cells](#go-to-the-selected-cells)
<!-- /quick -->

<!-- quick card | find-a-feature -->
**Find and fold features**

> Find a feature by its name, and fold away the groups you do not need.

1. Type a few letters in **Find a feature** above the table: only features whose name or description holds them stay.
2. Press **Esc** in the box to show every feature again.
3. The tick box in a group's header ticks or unticks the whole group, or only its shown rows while a find is on.
4. **Fold all** and **Open all** fold or open every group. A click on a header folds that group.
5. In the table, the arrow keys step through the features, **Space** ticks one, **Enter** colours the plot by it.

Tip: The folds are kept with the maps when you leave the stack or save it.

Related: [Find a feature](#find-a-feature) · [Fold and tick groups](#fold-and-tick-groups) · [Keys in the table](#keys-in-the-feature-table)
<!-- /quick -->

<!-- quick card | pinned-features -->
**Pin the features you use**

> Pin a feature to list it again at the top of the table, for every stack of this workspace.

1. Point at a feature's row on the Features tab: a hollow star shows at the right of its name.
2. Click the star. The feature is listed again in **★ Pinned**, the table's first group, and keeps its row in its own group.
3. Click the filled star to unpin it.
4. A pinned feature this stack did not measure shows grey, with no tick box.

Tip: The pins belong to the workspace: every stack you load opens with the same features at the top.

Related: [Pinned features](#pinned-features)
<!-- /quick -->

<!-- quick card | odd-values -->
**Find odd values**

> An amber tag after a feature's name counts its values far outside the rest.

1. On the Features tab, look for an amber tag such as 1 odd value after a feature's name.
2. Point at the name: the tooltip names the label, its value and its size.
3. On the **Map** tab, an amber line names the ticked feature with the most odd values; its link selects the label.
4. Tick **at ±** on the **Clip extremes** row and press **Compute PCA** again: the value no longer stretches the map.
5. Or move the viewer to the label with **◎ Go to**, and fix or remove it.

Tip: Such a value is usually a broken fit on a tiny or thread-like label, not a real cell.

Related: [Odd values](#odd-values) · [Go to the selected cells](#go-to-the-selected-cells)
<!-- /quick -->

<!-- quick card | the-cells-tab -->
**See what sets them apart**

> The fourth tab compares the selected cells with the others, feature by feature.

1. Select ten cells or more, then open the fourth tab, named for what you segmented.
2. Its table lists the features that differ most: a green bar is higher in the selection, an amber bar lower.
3. **Typical 10** selects the selected cells nearest the selection's centre in the PCA; **Similar 10** selects other cells near it.
4. **▶** and **◀** step through that list one cell at a time, and the viewer moves to each.
5. The table at the bottom lists every selected cell. Click a column header to sort it.

Tip: After a lasso, the card under the plot names the features that stand out. **More…** opens this tab.

Related: [The Cells tab](#the-cells-tab)
<!-- /quick -->

<!-- quick card | save-the-plot -->
**Save the plot as a picture**

> Write the plot to a PNG or SVG file, with the stack, the counts and the colouring under it.

1. Set up the plot: the layout, the axes and **Colour by**.
2. On a **Scatter**, press **Rescaled** to draw each axis in its feature's rescale, with the ticks in the feature's own units.
3. Press **Save plot…** in the line at the top of the Workbench.
4. Pick a folder, a name and PNG or SVG. The picture is twice the size of the plot on screen.
5. The card under the plot says Saved with the file's name.

Tip: The picture has no legend. The second line under it names the colouring.

Related: [Save the plot](#save-the-plot) · [Rescaled axes](#rescaled-axes)
<!-- /quick -->

The Workbench is a dock beside the Step 4 panel. It plots the measured cells of the loaded stack, so you can find the odd ones and mark them good or bad.

This guide calls everything Step 4 segments a cell: your cells, or nuclei if your model finds nuclei. The Workbench words follow the panel: *cells*, *marks*, *good*, *bad* and *unmarked*. Some of its lines name what your segmentation finds instead, so on a nuclei segmentation they say *nuclei*. They are the card's lasso and gate lines, the selection key above the feature table, and the fourth tab.

## How the Workbench works

The Workbench plots the cells of one stack at a time.

It opens by itself when a Measure finishes, and **Open Workbench** in Measure & tidy brings it back. It always shows the stack loaded in Measure & tidy. Top to bottom it holds:

1. The line at the top: the cell count, the selection and the colouring. Then **Save plot…**, the **Colours in viewer** tick and the `?`.
2. **The plot**, with its legend.
3. **The selection card**: the selected cells, their marks and the mark buttons.
4. **The busy strip**, only while a map is computed.
5. **The divider**, then four tabs: **Features**, **Map**, **Groups**, and a fourth named for what you segmented (**Cells**, or **Nuclei**).

The maps are made in this order. The ticked features are rescaled one by one, then scaled together, then turned into a PCA. UMAP, t-SNE and the groups start from the PCA by default.

The scaling and the PCA are fitted without the border cells, the cells touching a face of the stack, then every cell is placed on the same axes.

Marks change only a column of the stack's table. The maps, the groups and the selection stay. Each mark is written to the stack's marks file at once; The ticked features and the maps are written when you leave the stack, and by **Save** in Measure & tidy. The Workbench then comes back as you left it when you load the stack again.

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

**Violin** draws one violin per group of the Colour by. With **Cluster** that is one per group, else one per mark (good, bad, unmarked). Coloured by a feature, the violins are still split by mark, and the feature's colour bar stays under the legend.

### Hover over a point

Rest the mouse on a point for a moment, and a tip describes that cell.

The first line gives its label ID, its mark and its group, if the cells are grouped. The second gives its two values on the axes: the two features on a scatter, its position on a map. When the plot is coloured by a feature, a third line gives that feature's value. The tip shows only for a point within a few pixels of the mouse. It never shows on a violin, or while you draw a lasso.

### Rescaled axes

On a **Scatter**, **Rescaled** draws each axis in its feature's rescale from the Features tab.

A feature on log or square root keeps its axis ticks in its own units: µm³ for area (the volume). The values stay readable while the points spread out. A feature on rank, z-score or clip ends gets plain ticks. The axis title adds the rescale, such as *(log scale)*. Rescaled changes the plot only: the viewer's colours and the PCA stay as they are. The button shows on a scatter only; the maps and the violin draw as before.

### Save the plot

**Save plot…**, in the line at the top, writes the plot to a picture file.

It offers a name from the stack, the plot type and the axes, such as embryo1_Scatter_area_sphericity.png. Pick PNG for a picture, or SVG for a drawing you can edit. The file type you pick wins over the name's ending. The picture is twice the size of the plot on screen, with two lines of text under it. The first names the stack, the plot type, what its axes show, the counts and the EpiCycle version. The second gives the date and time, the colouring, and the counts of good, bad and unmarked cells. The picture has no legend, so the second line is the only key to its colours.

The button is grey until the plot has drawn something. When the file is written, the card under the plot says so. When it cannot be, the card says why, such as a locked folder or a file open in another program.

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
- A double-click on a point selects that one cell and moves the viewer to it.
- On the fourth tab, **Typical 10**, **Similar 10** and the arrows select cells too; see [The Cells tab](#the-cells-tab).

The selection card under the plot says how many cells are selected, or the label ID of a single cell. A bar shows their mix of marks, with a count for each. The last line gives the totals of the whole stack: good, bad and unmarked.

Another plot type keeps the selection. On a violin, the lasso does not work: click a group to select it.

A click far from every point selects nothing.

### Grow or shrink a selection

Hold a key as you start a lasso to change the selection instead of replacing it.

- A loop with no key replaces the selection.
- Hold **Ctrl** as you drag: the cells inside the loop join the selection.
- Hold **Alt** as you drag: the cells inside leave it. If your desktop keeps Alt+drag for moving windows, hold Ctrl+Shift instead.

The key you hold when you press the mouse button counts for the whole drag. The card's line says how many cells the loop added or removed, such as *Lasso: 30 cells (12 added).* The loop adds to, or takes from, whatever the plot shows selected.

**What stands out.** A moment after a lasso, the card's line may name the features that set the selection apart, such as *Lasso: 30 cells. They stand out by a higher area. More…*  It names up to three features with a clear difference, as many as fit on the line. Its tooltip holds the whole sentence. **More…** opens the fourth tab with the full comparison.

### Go to the selected cells

**◎ Go to**, on the card's first line, moves the napari viewer to the selected cells.

The view centre and the slice go to the middle of the selected cells. The zoom stays as you set it. A double-click on a point goes to its cell the same way. So does each arrow step on the fourth tab. The button shows only while cells are selected, and it is grey outside Step 4.

## Marks

Step 4 has two marks: good and bad.

Every other cell is unmarked. A Step 3 tier read as garbage counts as bad here, and review or curated count as unmarked.

- **Mark good** and **Mark bad** mark every selected cell. With the Workbench focused, the **G** and **B** keys do the same.
- **Unmark** returns the selected cells to unmarked.
- **↶ Undo** (or **Ctrl+Z**, with the Workbench focused) takes back the last mark, one mark at a time.

The message line of the card says what each press did. The Review chip in Measure & tidy counts the marks at once. The marks need no Save: each one is written to the stack's marks file within about a second. If another program (a spreadsheet) has that file open, the mark is kept in Step 4, and Measure & tidy's status line says so beside a **Retry marks** button.

The marks' history belongs to the loaded stack. It is cleared by Measure, Remove bad cells, Reset and loading another stack; a Save keeps it.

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

A click on a category header folds or unfolds it; **Ctrl+click** ticks or unticks every feature in it. The groups are Morphology, Shape, Orientation, Surface, Probability, Neighbors, Neighbor layers and the rest, then one group per channel.

Under the table, **All** and **None** tick every feature or none, **Defaults** ticks the default set and sets every rescale back to auto, and **Auto rescale** applies the auto rule to every feature now. A line counts the features used for the maps.

**The auto rule.** A feature whose skew is above 1, a long tail of large values, is log-transformed. A bounded feature, such as sphericity or solidity, is never logged.

**The Bell column** judges by skew and tail weight, not by a normality test. With thousands of cells, a test says not normal for almost any feature. The test's p-value stays in the detail panel.

Click a row to open its detail panel: the histogram, its numbers, **Gate** and **Colour plot by this**. **Colour plot by this** colours the plot, and the viewer under the tick, by that feature; press it again to go back to the colours you had.

When the dock is wide, about 1,000 pixels, the feature panel moves into a column on the left and the Features tab hides.

### Find a feature

**Find a feature**, the box above the table, keeps only the features whose name or description holds your letters.

The count beside it says how many features match. With no match, the table empties and a line says so. **Esc** in the box shows every feature again. A find changes no tick and no rescale: **All**, **None** and **Defaults** still act on every feature.

### Fold and tick groups

Each group header folds its group, and its tick box ticks the group.

- A click on a header folds or unfolds that group. **Fold all** and **Open all**, beside the find box, fold or open every group.
- The tick box at the left of a header ticks every feature of the group. When all are ticked, it unticks them all. While a find is on, it acts only on the rows the find shows.
- A folded group stays folded during a find, even when it holds a match.

The folds are saved with the maps when you leave the stack or save it. They come back when you load it again.

### Keys in the feature table

Click a row of the table, then use the keys.

| Key | What it does |
|---|---|
| ↑ ↓ | Step to the next feature row and show its detail panel. A step drops a gate's selection, as a click does. |
| **Space** | Tick or untick the feature. |
| **Enter** | Colour the plot by the feature, as **Colour plot by this** does. |

The arrows skip group headers, rows a fold or a find hides, and pinned features this stack did not measure. While **Colour plot by this** is pressed, the plot follows each feature you step to, once the arrow rests.

### Pinned features

A star at the right of each feature's name pins it.

The star shows hollow when the mouse is on the row. Click it, and the feature is listed again in **★ Pinned**, the table's first group, in the order you pinned. It keeps its row in its own group too. A tick or a rescale on either row is the same on both. Click the filled star to unpin it. A click on the star does not open the feature's detail.

The pins belong to the workspace: one list for every stack and every segmentation, kept in Step 4's state file. A pinned feature this stack did not measure shows grey, with no tick box. Point at it to read *not measured on this stack*. Its star still unpins it.

### The selection in the shapes

While cells are selected, the Features tab shows where they sit.

Each Shape histogram gets a white tick at the selected cells' median and a white bar under their middle half. The detail panel's histogram gets a white outline of the selected cells' own counts. A line above the table says how many of the selected cells are in the shapes. Border cells are left out of the shapes, as they are out of the PCA.

### Units

A feature on log or square root speaks its own units in the detail panel.

The histogram's axis is labelled in the feature's own values, µm³ for area (the volume), while its bars stay rescaled. A line under the numbers gives the median, the middle half and the range in those units. A gate on such a feature names its bounds in both, such as *Gate: 12 cells with area between 150 and 900 µm³ (log 5.02 to 6.80).* The unit is µm, µm² or µm³ when the stack was measured with a voxel size, voxels when it was not.

### Odd values

An amber tag after a feature's name, such as *· 3 odd values*, counts its values far outside the rest.

A value is odd when it sits far from the middle of its feature. For a feature bounded between 0 and 1, such as solidity, an odd value is below -0.5 or above 2. No healthy cell gives such a value. For any other feature, it is a value more than 20 robust spreads from the median, after the feature's rescale. A feature whose values barely vary has none. Only interior cells that are not removed count.

Point at the name to read the farthest label, its value against the cells' middle half, and its size. The tooltip also offers two ways on. Such a value is usually a broken fit on a tiny or thread-like label, not a real cell. Either clip it: tick **at ±** in the Map tab's **Clip extremes**, then press **Compute PCA**. The value no longer stretches the map. Or select the label, move the viewer to it with **◎ Go to**, and fix or remove it.

A label one voxel thin has no ellipsoid solidity and no inertia elongation. Both are left blank (not measured), not given a huge value.

## The Map tab

The Map tab makes the PCA, UMAP and t-SNE maps.

### PCA

The PCA is the map every other map starts from.

- **Method**: PCA, or Residual PCA, which first removes the effect of cell size from every feature. **Remove the effect of** names the size features it regresses out.
- **Components**: how many principal components to keep, 10 by default. UMAP, t-SNE and the groups start from these.
- **Scaling**: Standard (mean and spread), the default, or Robust (median and MAD), which outliers pull less. Switch to Robust when a few extreme cells or long-tailed features squeeze the rest together. Robust is the [robust z-score](step3_terms.md#robust-z-score) that Step 3's QC score uses.
- **Clip extremes**: off by default. On, it caps every value more than a set number of spreads from the centre, 10 by default, before the PCA.

Press **Compute PCA**. The results card, at the top of the tab, lists every ticked feature against every component, sorted by PC1. Green pushes a cell up a component, red down. The bar over each column is its share of the variation. It shows ten rows at a time. When it holds more, a line under it counts the features; scroll inside it for the rest. A click on a row colours the plot by that feature.

When a ticked feature has odd values, an amber line under **Compute PCA** names the one with the most. It says whether the map stretches to fit them. Its link selects the first such label. See [Odd values](#odd-values).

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

## The Cells tab

The fourth tab says what sets the selected cells apart from the rest.

Its name is what your segmentation finds: **Cells**, or **Nuclei**. It compares the selected cells with every other cell, feature by feature, and lists them. Marks are made on the card, not here.

### What sets them apart

The table lists up to twelve features that differ most between the selected cells and the others.

- **Difference** is a bar from the middle. It runs green to the right when the selected cells are higher, amber to the left when lower. Its number runs from -1 (always lower) to +1 (always higher); 0 is no difference.
- **Median, selected** and **Median, others** are the middle values of each side.

Every measured feature is compared, ticked or not; positions, IDs and marks are not. Border cells are left out on both sides. A feature needs at least ten values among the selected cells and ten among the others. A selection of fewer than ten cells shows only its list. The comparison runs in the background; the line at the top says so while it runs.

### Typical and Similar

**Typical 10** and **Similar 10** pick cells by the PCA.

- **Typical 10**: the ten selected cells nearest the middle of the selection on the PCA.
- **Similar 10**: the ten other cells nearest that middle, cells like the selection that you did not select.

A click selects them, in the plot and the viewer. The line at the top then says the page was built from your earlier selection. Its link goes back to all of it. **◀** and **▶** step through the last picked list, or else the table below in its current order. Each step selects one cell and moves the viewer to it. Typical and Similar are grey without a PCA, or with a PCA older than the ticks.

### The selected cells

The bottom table lists every selected cell: its label, mark and group, and its value for each ticked feature.

Click a column header to sort by it. A mark made on the card shows in the Mark column at once. A tick on the Features tab adds or drops its column.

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
| **◎ Go to** | Step 4 is not the open step, or the stack's table has no cell positions. It is hidden while nothing is selected. |
| **Save plot…** | The plot has drawn nothing yet. |
| **Rescaled** | Hidden on every plot type but Scatter. |
| **Typical 10**, **Similar 10** | There is no PCA, or the ticks or settings changed since the last one. |
| A pinned feature's row | This stack did not measure the feature. |
| Every mark and map button | A Step 4 job runs (a load, Measure, Smooth, Save or an export), or Step 4 is not the open step. The card's message line says which. |

## Under the hood

Where the maps are kept, and how they start.

- **Saved maps.** Two files per stack are written to `artifacts/step4/eda/`. One holds the PCA and maps; the other the ticks, settings and folded groups. They are written when you leave the stack: another stack, the other segmentation, leaving Step 4 or closing EpiCycle. **Save** and **Finalize** write them too. Maps of cells with unsaved edits wait for Save.  A second segmentation of the same stack keeps its own two files beside the first one's.
- **Pins.** The pinned features are kept in Step 4's state file in the workspace, one list for every stack.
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
| *Lasso: 30 cells.* | A loop with no key held replaced the selection with the cells inside it. | Nothing. Hold Ctrl to add cells, Alt to take them out. |
| *Lasso: 30 cells (12 added).* | A lasso with Ctrl held added cells to the selection. | Nothing: Alt takes cells out the same way. |
| *Lasso: 30 cells. They stand out by a higher area. More…* | The selected cells differ clearly in those features. | Press **More…** for the full comparison. |
| *Gate: 12 cells with area between 150 and 900 µm³ (log 5.02 to 6.80).* | A gate selected the cells in that range, in the feature's own units and in its rescale. | Nothing. Drag another range to change it. |
| *No feature matches “…”.* | The find box's letters are in no feature's name or description. | Type fewer letters, or press **Esc**. |
| *Saved embryo1_Scatter_area_sphericity.png.* | The plot was written to that file. | Nothing. |
| *Could not save the plot: the folder plots cannot be written to, or the file is open in another program.* | The file could not be written. | Close the file in the other program, or pick another folder. |
| *ellipsoid_solidity has 3 odd values, and the map stretches to fit them. …* | A ticked feature has values far outside the rest, and they pull the PCA. | Tick **at ±** in Clip extremes and press **Compute PCA**, or untick the feature. |
| *6 cells selected: too few to compare; the table below lists them.* | Fewer than ten cells are selected. | Select more cells to compare. |
| *No feature has enough values on both sides to compare.* | Too few values among the selected cells or the others. | Select more cells. |
| *8 cells selected; 3 of them are compared (border cells are left out).* | Border cells are not compared, so fewer than ten are left. | Select more cells away from the faces of the stack. |
| *Select cells on the plot (a lasso, a click, a legend colour or a gate) to see here what sets them apart.* | The fourth tab with nothing selected. | Select cells. |
| *Built from your selection of 30 cells; 10 of them picked.* | **Typical 10** or **Similar 10** changed the selection; the tab still shows the earlier comparison. | Click *Back to all 30* to select the earlier cells again. |
| *not measured on this stack* | A pinned feature is missing from this stack's table. | Measure it, or unpin it. |
| *The pinned features changed on screen only: the change stays unsaved, as Step 4 cannot write its state file now.* | In Diagnostics' log: the pin shows, but Step 4 could not write its state file. | If the log says the state file is newer, update EpiCycle. Else check the workspace folder can be written to. |

## Problems

What to check when a map or a mark looks wrong.

### The first UMAP takes a minute

The first UMAP of a session compiles its code first, so the busy strip says it is warming up. Later UMAPs take seconds to tens of seconds, by the number of cells.

### The maps vanished after an edit

Remove bad cells, Measure, Reset and loading another stack change the cells, so the maps made from the old cells are cleared. A map still running is dropped. Compute the maps again.

### The map does not match the ticks

The amber line on the Map tab says so. The UMAP, t-SNE and groups go on using the last PCA until you press **Compute PCA** again.

### The marks are gone after loading another stack

They are not gone: each mark was written to the stack's marks file when you made it, and loading the stack again shows it. Only a mark that could not be written is missing: it is kept in Step 4 until Retry marks writes it, and lost if you leave without it or EpiCycle closes or stops unexpectedly.

### One point stretches the whole map

A cell with a value far outside the rest pulls the PCA towards it and squeezes every other cell together. The Features tab tags such a feature as having odd values, and the Map tab names it. Clip extremes, or fix the label: see [Odd values](#odd-values).

### The fourth tab compares nothing

A feature is compared only with ten values among the selected cells and ten among the others. Border cells are not compared, so a selection near the faces of the stack may fall short. Select more cells, away from the faces.

### A thin label has blank values

A label one voxel thin has no ellipsoid to fit, so its ellipsoid solidity and inertia elongation are blank. The merge signal and shape abnormality scores, which use them, are blank too. It is usually a broken fit, not a real cell: select it, press **◎ Go to**, and fix or remove it.

### Step 3 and Step 4 group the same cells differently

The Workbench's Distance reaches UMAP and Leiden, and Step 4 scales with Standard by default. Step 3's grouping reads no distance setting, and its PCA is robust-scaled. Set the same method, start and scaling before you compare.

## Related

The other Step 4 guides, and the Step 3 map pages.

- [Measure & tidy](step4_measure_tidy.md): Measure, Remove bad cells, Save and Finalize.
- [QC plot in Step 3](step3_curation_qc_plot.md#reading-the-maps): reading PCA, UMAP and t-SNE.
- [Feature catalogue](step3_feature_catalogue.md): every feature, with its equation, and the QC score.
- [Terms used in Step 3](step3_terms.md): PCA, UMAP, t-SNE, cluster and the QC score.
