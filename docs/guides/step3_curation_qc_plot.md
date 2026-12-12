# QC Plot

<!-- quick card | the-plot -->
**Plot two features**

> Plot two features of your objects (cells, nuclei, whatever you segmented) against each other, to spot unusual ones. Each point is one object.

1. Press **Scatter** above the plot.
2. Pick one feature in **X** and another in **Y**. The points move to their new places.
3. Hold the pointer over an entry in **X** or **Y** to read what it measures.
4. Turn on **Density** to draw contour lines where points crowd together, and a ring round each lone point.
5. **Ghosts**, on at first, shows objects you deleted or replaced earlier as small grey crosses.

Tip: Points far from the main cloud are the unusual objects. Draw a lasso round them to see them in the viewer.

![Turn on Density: contours mark the crowds.](media/step3-qc-scatter.gif 'rec:00645239')

Related: [The plot](#the-plot) · [Ghosts](#ghosts) · [QC Features](step3_curation_qc_features.md)
<!-- /quick -->

<!-- quick card | the-plot -->
**Colour the points**

> Colour the points by a feature, a tier or a cluster. The viewer's objects can take the same colours.

1. When a patch opens, points show the QC score: blue is typical, red most unusual.
2. Pick another feature in **Colour by**, above the plot. **Rank** under **Scale** spreads colours evenly.
3. Pick **QC tier** or **Cluster** to colour by tier or group.
4. The legend under the plot counts each colour. Click one to see its objects alone; **Ctrl+click** adds another.
5. **Colours in viewer**, ticked at first, paints the viewer's objects the same. Unticked, each object has its own colour.

Tip: Hover over a **Colour by** entry to read what it colours by.

![Change Colour by: the points and the viewer's objects recolour.](media/step3-qc-colour-by.gif 'rec:00645239')

Related: [The plot](#the-plot) · [The line at the top](#the-line-at-the-top)
<!-- /quick -->

<!-- quick card | the-plot -->
**Read the maps: PCA, UMAP, t-SNE**

> A map places objects with similar features close together. The odd objects sit apart from the crowd.

1. Press **PCA** above the plot. It is ready as soon as the objects are measured.
2. UMAP and t-SNE maps are made on request: first press **UMAP** or **tSNE** under QC Features.
3. A UMAP can take a minute or more; the busy bar under the plot runs meanwhile.
4. Then press the button of the same name above the plot, **UMAP** or **t-SNE**, to show that map.

Tip: The maps use the features ticked in **Settings...**. Colour a map by **Cluster** to see where each group falls.

![Compute UMAP, then show it: the objects regroup into a map.](media/step3-qc-umap.gif 'rec:00645239')

Related: [The plot](#the-plot) · [Choose the features](step3_curation_qc_features.md#settings)
<!-- /quick -->

<!-- quick card | histogram -->
**Move the tier lines**

> Three lines on the QC score histogram sort the objects into tiers: good, review, bad or garbage.

1. Open the **Histogram** tab under the plot, and set **Triage by** to the QC score.
2. Left of green is good, then review up to orange, bad up to red, and garbage beyond red.
3. Drag a line: each object moves to the tier its score now falls in, even one tiered by hand.
4. Curated objects stay put: those checked with **Mark Curated** or edited in the annotator.
5. **Undo assign** takes back a drag. **Reset lines** puts them at this patch's quartiles.

Tip: An object keeps its tier, not who gave it: drag the lines before tiering by hand.

![Drag the orange line: objects change tier.](media/step3-qc-tier-lines.gif 'rec:00645239')

Related: [Histogram](#histogram) · [Assigning a tier](#assigning-a-tier)
<!-- /quick -->

<!-- quick card | the-plot -->
**Compare groups with a violin**

> A violin shows how one feature spreads within each group of objects, such as each tier.

1. Press **Violin** above the plot, then pick the feature in **Feature**.
2. Pick the groups in **Colour by**: **QC tier**, **Cluster** or **Border cell**. With a feature there, the violins split by QC tier.
3. Click a violin, or its colour in the legend, to select that group's objects.
4. The viewer shows them alone, and the **Selection** tab under the plot counts them.

Tip: **Lasso** and **Density** are greyed here: a violin draws no points to loop round or contour.

![Draw violins by tier and click one: the review objects are selected.](media/step3-qc-violin.gif 'rec:00645239')

Related: [The plot](#the-plot) · [Selection](#selection)
<!-- /quick -->

<!-- quick card | selection -->
**Lasso and see the selection**

> Draw a loop on the plot to pick out a group of objects. The viewer then shows only those objects.

1. Turn on **Lasso** above the plot, then drag a loop around the points you want.
2. The viewer shows the loop's objects alone. The status text above the plot says how many.
3. The **Selection** tab under the plot opens: the object count, a bar of their tiers, each tier's count.
4. Its last line gives the tier totals of the whole patch.
5. Press **✕ Clear** to drop the selection. The viewer shows every object again.

Tip: A click without dragging picks one object. The viewer goes to it but hides nothing.

![Lasso a group: it shows alone in the viewer, then takes a tier.](media/qc-plot-lasso.gif 'rec:4fbcc7b3')

Related: [Selection](#selection) · [Assigning a tier](#assigning-a-tier) · [Common workflows](#common-workflows)
<!-- /quick -->

<!-- quick card | histogram -->
**Select a range with a gate**

> Gate selects every object whose value of one feature falls inside a band, such as the smallest objects.

1. Open the **Histogram** tab under the plot. Set **Triage by** to any feature except the QC score.
2. Tick **Gate**: a blue band appears. On the QC score the tier lines take its place.
3. Drag the band, or its edges. The objects inside light up on the plot as you drag.
4. Let go: the viewer shows those objects alone, and the **Selection** tab counts them.
5. To give them a tier, pick it in the list beside **Assign**, then press **Assign**.

Tip: Gate keeps the Histogram tab open, so you can keep moving the band.

![Drag the band: every object inside it is selected.](media/step3-qc-gate.gif 'rec:00645239')

Related: [Histogram](#histogram) · [Assigning a tier](#assigning-a-tier)
<!-- /quick -->

<!-- quick card | assigning-a-tier -->
**Assign, undo, keep**

> Give the selected objects a tier, undo it if needed, then save the tiers with the patch.

1. Select objects: a lasso, a legend colour, a violin or the **Gate**.
2. Pick a tier in the list beside **Assign**, at the foot of the plot column, then press **Assign**.
3. **Undo assign** takes back the last tier change: an assignment, a line drag or **Reset lines**.
4. Press **Save Curation** to keep the tiers with the patch.
5. Or press **Commit Triage** to delete every garbage object. It asks nothing first, and no Undo brings them back.

Tip: **Commit Triage** also saves the tiers of the objects it keeps.

![Lasso, pick a tier, Assign: the objects change colour.](media/step3-qc-assign.gif 'rec:4fbcc7b3')

Related: [Assigning a tier](#assigning-a-tier) · [Tier changes are lost on reload](#tier-changes-are-lost-on-reload)
<!-- /quick -->

<!-- quick card | common-workflows -->
**Judge one cluster at a time**

> See one cluster's objects alone in the viewer. If the whole group is wrong, or fine, give it one tier.

1. Set **Colour by** to **Cluster**. No such entry? Press **Cluster** under QC Features first.
2. Click one cluster's colour in the legend: the viewer shows only its objects.
3. With **Colours in viewer** ticked, the objects wear their cluster's colour. Unticked, each object has its own.
4. To tier the whole cluster, pick a tier beside **Assign** and press **Assign**. The cluster stays selected.
5. **Undo assign** takes the tier back. **✕ Clear** shows every object again.

Tip: To go through the clusters, click each colour in the legend in turn.

![Click one cluster in the legend: it shows alone, then goes to review.](media/step3-qc-clusters.gif 'rec:4fbcc7b3')

Related: [Common workflows](#common-workflows) · [Find clusters](step3_curation_qc_features.md#pca-cluster-umap-and-tsne)
<!-- /quick -->

<!-- quick card | common-workflows -->
**Fix the review and bad objects**

> Tiers only sort the objects. Fix, keep or delete the review and bad ones in the 3D annotator.

1. In **Curate**, press **Open 3D Curation Annotator**. Its Label Navigator lists every object and its tier.
2. In the navigator, untick the tier ticks C, G and Ga to list only review and bad objects.
3. Click a row to go to that object. If it is fine, press **Mark Good**.
4. Wrong shape: fix it in the annotator, which makes it curated. Junk, not a real object: press **Delete Label**.
5. Press **Save Curation** when you are done.

Tip: **Auto-advance**, ticked in the navigator, jumps to the next review or bad object after each mark.

![Mark one object good, delete the next: it disappears.](media/navigator-mark-delete.gif 'rec:e20dcee1')

Related: [Label Navigator](annotator_3d_navigator.md) · [Curate](step3_curation_curate.md) · [Common workflows](#common-workflows)
<!-- /quick -->

The QC plot shows your objects (cells, nuclei, whatever you segmented) in one patch as points. Find the objects whose features are unlike the rest, and look at them in the viewer. Then give each a tier: how far you trust it, such as good, review or garbage.

## How it works

Each point on the plot is one object.

The points are the objects of the patch loaded in the list on the left. The plot sits on the right of Curation. Under it is the triage histogram, and at the bottom a row that assigns the selected objects to a tier.

The five tiers are curated, good, review, bad and garbage. The qc_score is one score per object for how unusual it is next to the rest of the patch. 0 is the median on every feature; an ordinary object scores about 0.8.

The higher, the more atypical: often a wrong object, but a rare real one scores high too. [The QC score](step3_curation_qc_features.md#the-qc-score) gives the recipe.

The first Extract cuts the score at its 25th, 50th and 75th percentiles. So a patch starts with about a quarter of its objects in each tier, garbage included, however clean it is.

Tier changes are not saved until you press **Save Curation** or **Commit Triage**. **PCA**, **Cluster**, **UMAP** and **tSNE** under QC Features also save the feature table, tiers included.

## The line at the top

The line at the top counts what the plot shows.

For example, "842 labels · 403 selected · 837 ghosts": the objects, how many are selected, and the ghosts. Ghosts are objects you deleted or replaced earlier. They are counted even while the **Ghosts** toggle hides them. What the points are coloured by is in **Colour by**.

On its right is the status: what just happened. With nothing selected it reads "Lasso or click points to select." After a lasso it tells you what the viewer shows ("Viewer: 97 labels shown alone").

After an assignment the status gives a receipt ("Assigned 15 labels to review." or "Undid the last assignment."). A problem is written in gold, a failure in red ("Isolation failed — toggle Isolate off and retry.").

The **Colours in viewer** tick paints the objects in the napari viewer with the plot's colours. Untick it and the viewer goes back to napari's own object colours.

Before a patch is loaded the line reads "No patch loaded.", and while one loads "Loading {patch}…". For a patch whose features were never measured it reads "No QC features yet."

Before a patch is loaded, the plot itself says "Load a patch to see its QC plot." Without features it says "No QC features for this patch yet." and "Press Extract under QC Features."

## The plot

The words above the plot choose how objects are laid out.

| Button | What it shows |
|---|---|
| **Scatter** | Any two features against each other (pick them in **X** and **Y**), in their own units. |
| **PCA** | The first two [principal components](step3_terms.md#pca) of the ticked features. PC1, across, is the direction along which the objects spread most; PC2, up, is the next. See *Reading the maps* below. |
| **UMAP** / **t-SNE** | A 2D map that keeps each object's nearest neighbours close ([UMAP](step3_terms.md#umap), [t-SNE](step3_terms.md#t-sne)). Before one has been made the plot says "No UMAP yet." with "Press UMAP under QC Features. The first run of a session takes about a minute; later ones about 20 s." (and "No t-SNE yet." for t-SNE). |
| **Violin** | The spread of one feature (pick it in **Feature**), one violin per group of objects. See *Violin* below. |

Three toggles follow: **Lasso** (drag a loop to select), **Density** (contour lines of how crowded the points are, below) and **Ghosts**.

**Colour by** colours the points by a tier, a cluster, the border objects, or any measured feature. With a feature, **Scale** (Linear, Log or Rank) and **Colours** appear. A bar under the plot shows the feature's range.

After a patch loads the plot is coloured by qc_score, Coolwarm, [Rank](step3_terms.md#rank-scale). Rank colours by percentile within this patch: with Coolwarm, red is the top few percent here, not a bad object.

Hold the pointer over an entry of **X**, **Y** or **Colour by** to read what it is. A measured feature shows its one-line description, the same one the QC Extraction window shows.

Most group entries appear only when the table has what they need. In the **Topology** line, the Euler number counts an object's pieces and enclosed hollows, less its tunnels: 1 for one solid piece. Their help lines:

| Entry | What it colours by |
|---|---|
| **QC status** | "Whether each label passed the old threshold filter: pass, flagged, or excluded as too small. That filter is no longer in the panel, so a new table shows every label grey; colour by QC tier instead." Offered only when the table has QC status values. |
| **QC tier** | "Each label's triage tier: curated, good, review, bad or garbage, from the tier lines on qc_score or from your own assignments. A label with no tier yet is unassigned." |
| **Cluster** | "The group each label fell into the last time you pressed Cluster under QC Features. Labels that fit no group are noise." |
| **Patch** | "Which patch each label comes from, one colour per patch. With a single patch, every label has the same colour." |
| **Border cell** | "Whether a label touches an edge of the patch. A label cut by the edge is missing part of its shape, so its measurements are less reliable." |
| **Topology** | "The label's shape from its Euler number: Solid, Has cavity (a hollow inside, or a label in more than one piece), Has tunnel (a hole right through) or Complex (several tunnels)." |
| **Overlap with …** | "Colour by what the other run says about each object: no match, one, several, or a match shared with another object." |

The legend under the plot counts the objects of each colour. Click a colour in the legend to select those objects; click it again to deselect them. **Ctrl+click** another colour to add its objects, or to take them out again. Changing the plot type keeps what you selected.

### Reading the maps

What a distance on each map means, and where it misleads.

**PCA** turns the robust-scaled ticked features onto new axes; it bends nothing. Its centre is the patch's typical point, and its unit is one robust spread. So an object far from the cloud here is far from typical in its features. The reverse need not hold: an object odd only along later components can sit inside the cloud.

The axes do not say how much of the spread they hold. One long-tailed feature can take over PC1. The fit leaves out the objects touching a face of the patch, then places them on the same axes.

**UMAP** and **t-SNE** bend the space to keep each object's nearest neighbours close. They keep who is near whom, and little else. The gaps between islands, the islands' sizes and the empty space are not distances. An object that sits far out on PCA can sit inside an island here.

Another **N neighbors**, **Min dist** or **Perplexity** under QC Features' **Settings...** can split or join islands. Use these two maps to see groups. Look for outliers on **PCA** or a **Scatter**.

### Colour scales and density

How a feature's values become colours, and how the density lines are drawn.

**Scale** turns a feature's values into colours:

- *Linear*: the lowest value to the highest, evenly.
- *Log*: log(1 + x) first, then lowest to highest. It suits a feature with a long tail. Values below 0 count as 0.
- *Rank*, the default: each object's rank among the objects, over their number (rank / n). The colours then spread evenly over the objects, not over the values. One extreme object cannot squash the rest into one end. The price: with Coolwarm the reddest points are this patch's top few percent, whatever their values. A clean patch has red points too; switch to *Linear* to see how far apart the values really are.

**Density** rings the places where points crowd. Each point is spread into a small bell-shaped bump, and the bumps are summed on a grid over the plot. Up to ten contour lines then follow the 5th, 15th and on to the 95th percentile of the grid's values. The inner lines ring the crowd.

The outer lines trace the sparse fringe where atypical objects sit. A lone point gets a ring of its own. The bumps' width comes from the points' own spread, so the lines describe this plot only. The method is a Gaussian kernel density estimate.

### Violin

A violin shows how one feature spreads within a group of objects.

The groups are what **Colour by** names: a tier, a cluster, the border objects or the topology. QC status counts too, when the table has it. With a measured feature, such as qc_score after a load, the groups are the QC tiers. The line next to **Feature** then says so, for example *area by QC tier*.

Each violin is a smoothed histogram of the feature over its group, mirrored. It runs from the group's lowest value to its highest.

The box inside spans the 25th to the 75th percentile, and the white bar is the median. Every violin is drawn to the same greatest width. So a wide violin is not a big group; the legend gives the counts. A group with one value, or with all values equal, is only its median bar.

On Violin the viewer keeps the **Colour by** colours. The legend shows the groups, with the feature's colour bar under it when **Colour by** is a feature. Ghosts are never a group.

Click a violin, or its colour in the legend, to select its objects. If no object has a value for the feature the plot says "No values for area on this patch." with "Pick another feature next to Feature."

On **Violin** there are no points to loop around, so **Lasso** and **Density** are greyed. The status reads "Click a violin to select its group." A colour in the legend selects a group too. A **Lasso** you left on comes back on when you leave the violin.

### Ghosts

Ghosts are objects you deleted or replaced in earlier edits, drawn as small grey crosses behind the others. They are counted ("ghosts" in the legend) but cannot be selected. The **Ghosts** toggle hides them in the plot and in the histogram.

## The divider

Between the plot and the area under it is a divider. Drag it to give the plot or the histogram more room; double-click it to put it back. The plot never gets smaller than 150 px, and the area under it never smaller than its histogram needs.

## Histogram and Selection

The area under the plot shows one of two views.

The two word-tabs **Histogram** and **Selection** switch between them. The area also switches on its own. A lasso, a legend click or a selection kept across a plot change shows **Selection**; **✕ Clear** shows **Histogram**.

A single click never switches the view. Nor does a selection made in the Label Navigator or the viewer, or the histogram's **Gate**. They only update the selection summary and the count on the Selection tab.

### Histogram

**Triage by** picks the feature along the bottom; **Colour bars by** splits each bar, for example by tier. After a comparison with another run it also offers the plot's **Overlap with** entry. Its bars stack in the plot's match colours (see QC Features).

The bars span the feature's range, between 10 and 50 of them, about one for every five objects.

With no patch the histogram reads "No QC data yet."; a feature with nothing measured reads "No values for {feature} on this patch."

On qc_score three lines sort the objects into tiers (a higher qc_score is more atypical):

- left of the green line → good
- between green and orange → review
- between orange and red → bad
- right of the red line → garbage

At the first Extract the lines sit at the 25th, 50th and 75th percentiles of qc_score. That is a ranking, not a quality threshold.

On a clean patch the histogram is often one hump with a thin tail to the right. Drag the red line to where that tail starts: the garbage tier then holds the tail, not a fixed quarter.

A line under the histogram reminds you that "Dragging a line re-sorts every label that is not curated, hand assignments included." When every object is curated it says "All {n} labels are curated; the lines change nothing."

Curated objects never move. **Reset lines** puts the three lines at the quartiles of qc_score on this patch. Each drag, and each Reset lines, can be taken back with **Undo assign**.

On any other feature, tick **Gate**: a blue band appears, from the 10th to the 90th percentile of that feature. Drag it or its edges: the objects whose values fall inside it are selected, as a lasso selects them.

### Selection

The selection summary shows what is selected: "15 labels selected", a bar with the mix of tiers, and the count per tier.

A line in the summary says where the selection came from:

| How you selected | The line |
|---|---|
| A lasso | "Lasso: 15 labels." |
| A click on a point | "Click: label 42." |
| A colour in the legend | "Legend: review, 12 labels." |
| A violin, or a legend colour on Violin | "Violin: review, 12 labels." |
| The histogram's **Gate** | "Gate: 402 labels with area between 1,020 and 3,400." |
| The Label Navigator or the viewer | "From the Label Navigator or the viewer: 3 labels." |
| A selection kept across a plot change | "Kept from the last plot: 15 labels." |

The summary ends with the totals of the whole patch, for example "All labels: curated 842 · good 0 · review 0 · bad 0 · garbage 0, plus 837 ghosts".

With nothing selected it says "No labels selected. Drag a lasso, click a point, click a colour in the legend, or tick Gate under Histogram (any feature but qc_score)."

## Assigning a tier

The row at the bottom gives the selected objects a tier.

It reads **Assign 15 selected to** (**Assign selected to** with nothing selected), a tier list, **Assign**, **Undo assign** and **✕ Clear**. It stays there in both views.

1. Select objects (lasso, click, a legend colour, or the **Gate**).
2. Pick the tier in the list.
3. Press **Assign**. The status says "Assigned 15 labels to review." until you select something else or change the plot. A legend selection stays on the same objects after they change tier.

**Undo assign** takes back the last tier change: an assignment, a line drag or Reset lines ("Undid the last assignment."). After a drag the lines go back too. It only works on the patch the change was made on: loading another patch forgets it.

**✕ Clear** deselects everything; the tiers are not changed.

**Assign** needs a selection, **Undo assign** something to undo, and both a loaded patch. A row marked as being recomputed is skipped; only an older table carries that mark. If every selected object is, nothing is assigned. The summary then says "All {n} selected labels are being recomputed; none was assigned."

## While an operation is running

Some controls grey out while Step 3 is busy.

Step 3 is busy while it runs anything: a patch load, Extract, a map, a save, Predict or training. The histogram's controls and lines, and the row at the bottom, are greyed then. The two tabs, the divider and **Colours in viewer** stay live, so you can still look.

## Common workflows

These three ways sort many objects into tiers at once.

### Bulk garbage triage
1. Colour by qc_score (the default after a load) on **PCA**. Or put area against solidity on a **Scatter**. Objects unlike the rest sit at the edge of the cloud there.
2. Lasso the obvious garbage. Fragments sit at the low end of area and neighbor_count. Hollow shells sit at low solidity, or under **Topology**'s *Has cavity*.
3. The viewer shows the loop's objects alone: look at them before you assign.
4. Pick garbage, press **Assign**.
5. **Commit Triage** (in the left column) deletes them from the volume.

Lasso outliers on PCA or a Scatter, not on UMAP. An island on UMAP is a group of similar objects, not a set of outliers.

### Per-cluster review
1. Run **Cluster** under QC Features.
2. Colour by cluster, click a cluster's colour in the legend.
3. Look through its objects in the viewer. Give the whole cluster one tier only when every object you check shares the fault. Otherwise lasso the ones that do.

With leiden, check first that the cluster is stable: see [Settings...](step3_curation_qc_features.md#settings).

### Moving the tier lines
1. Histogram view, Triage by qc_score. Find where the hump ends and the right tail starts.
2. Drag a line; the points recolour as you drag.
3. Not what you wanted? Press **Undo assign**.

## Problems

These fix an empty plot, a failed selection or lost tiers.

### The plot says "No QC features for this patch yet."
The patch has no measured features. Press **Extract** under QC Features.

### A lasso selects nothing
Make sure **Lasso** is on and the loop closes around some points. The count shows on the Selection tab and on the top line.

### Assign stays grey
Nothing is selected, or Step 3 is busy (look at the status line under the busy bar).

### A Mark button in the navigator says it was refused
While **Commit Triage** is saving, the table is being written and a mark would be lost. The line under the plot says "Mark refused: Commit Triage is still saving. Try again when it has finished." Mark again once the save is done.

### Tier changes are lost on reload
Tier changes live in memory until you press **Save Curation** or **Commit Triage**, or a button that saves the feature table (**PCA**, **Cluster**, **UMAP**, **tSNE**). Switching to another patch asks first whether to save them; choosing Discard drops them.

## Related

These guides sit next to this one.

- [QC Features](step3_curation_qc_features.md): measures the features the plot shows.
- [Curate](step3_curation_curate.md): **Save Curation** keeps the tiers; **Commit Triage** deletes the garbage objects and saves the tiers.
- [Label Navigator](annotator_3d_navigator.md): marks and deletes, one object at a time.
- [Feature catalogue](step3_feature_catalogue.md): every feature you can plot, with its equation.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
