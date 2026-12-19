# QC Features

<!-- quick card | extract -->
**Measure every object**

> Extract measures the shape and brightness of all your objects (cells, nuclei, whatever you segmented). Each becomes one point on the QC plot.

1. If you edited objects, press **Save Curation** first. Otherwise Extract warns and does not start.
2. Press **Extract**. The busy bar under the plot runs while the objects are measured.
3. The plot fills as a PCA map coloured by QC score: blue is typical, red unusual. The score sets the tiers too.
4. The QC score is how far an object's features sit from the typical object's, on average over the ticked features.

Tip: Extract again after edits or a new voxel size. A message first says: tiers stay, clusters go.

![Press Extract: each object appears as a point.](media/step3-qc-extract.gif 'rec:00645239')

Related: [Extract](#extract) · [Re-extract behavior](#re-extract-behavior) · [QC Plot](step3_curation_qc_plot.md)
<!-- /quick -->

<!-- quick card | settings -->
**Choose the features**

> Choose which features make up each object's QC score and its place on the maps.

1. Press **Settings...** next to **Extract**. The **QC Extraction & Settings** window opens.
2. In the QC score section, click a group to open it. Its amber N in PCA count shows how many are ticked.
3. Tick or untick features. **Select all** ticks every one; **Reset defaults** restores the standard set.
4. Press OK. Every QC score is worked out again, and the PCA map redraws.
5. Clusters, UMAP and t-SNE stay as they were: press **Cluster**, **UMAP** or **tSNE** to redo them.

Tip: Extract still measures every feature. The ticks only choose what feeds the score, maps and clusters.

![Untick two features: the count drops, then OK.](media/step3-qc-settings.gif 'rec:00645239')

Related: [Settings...](#settings) · [Common workflows](#common-workflows) · [Maps in the plot](step3_curation_qc_plot.md#the-plot)
<!-- /quick -->

<!-- quick card | pca-cluster-umap-and-tsne -->
**Find clusters**

> Cluster sorts the objects into groups with similar features, so you can judge a whole kind of object at once.

1. Press **Settings...**. Under **Clustering**, the **Algorithm** starts as leiden; a grey line says what each one does.
2. Press OK, then **Cluster** under QC Features. Objects are grouped from the features already measured.
3. Set **Colour by**, above the plot, to **Cluster**. The legend under the plot names each cluster C0, C1, C2 and on.
4. With hdbscan, objects that fit no cluster are listed as noise.

Tip: A new Extract drops the clusters. Tick **Auto-run clustering after Extract** in **Settings...** to cluster each time.

![Press Cluster and colour by Cluster: each group takes a colour.](media/step3-qc-cluster.gif 'rec:00645239')

Related: [Recompute row](#pca-cluster-umap-and-tsne) · [Clusters gone after re-extract](#clusters-gone-after-re-extract) · [Common workflows](step3_curation_qc_plot.md#common-workflows)
<!-- /quick -->

<!-- quick card | comparing-with-another-run -->
**Compare with another run**

> Count the objects of another run that overlap each object, such as the nuclei inside a cell.

1. Press **Settings...**. **Compare with** shows only when another run of this patch is segmented.
2. Pick that run in **Compare with**, press OK, then press **Extract**.
3. In **Colour by**, pick **Overlap with …** followed by that run's name, such as Overlap with Nuclei.
4. Each object reads no match, one match, several matches, shared match or too small to judge. Shared match: its match also overlaps a neighbour. A cell holding two nuclei reads several matches.
5. Click a legend word to see those objects alone.

Tip: A check, not an edit: neither run's objects change.

![Colour by the other run: cells with two nuclei stand out.](media/step3-qc-compare.gif 'rec:00645239')

Related: [Comparing with another run](#comparing-with-another-run) · [QC Plot](step3_curation_qc_plot.md)
<!-- /quick -->

QC Features measures each of your objects (cells, nuclei, whatever you segmented) in the patch. Each object gets over 50 numbers on its size, shape, brightness, neighbours and the model's confidence. The numbers do not say an object is wrong. They say which objects are unlike the rest of the patch, so you look at those first.

## How it works

Extract measures each object once. The other buttons reuse those numbers.

1. If you edited objects, press **Save Curation**. Extract reads the saved objects, not the ones in the viewer.
2. Press **Extract**. It measures every object: its size, shape, brightness and neighbours. Each number is a *feature*, such as the object's volume in µm³.
3. Each object gets a *QC score*: how unlike the rest of the patch its ticked features are. 0 is the median on every feature; an ordinary object scores about 0.8. A higher score is less typical: often wrong, but not always. See [The QC score](#the-qc-score).
4. The first Extract sorts the objects into four tiers by that score, about a quarter in each. A tier is how far you trust an object. See [QC tiers](#qc-tiers).
5. The QC plot shows each object as a point on a [PCA](step3_terms.md#pca) map. PCA turns the ticked features onto new axes. PC1 is the axis along which the objects spread most.
6. **PCA**, **Cluster** (groups of similar objects), **UMAP** and **tSNE** (two maps that keep near neighbours close) reuse the same numbers. Nothing is measured again.

Every object is judged against its own patch. One tissue's ordinary cell is another tissue's outlier. A score made within the patch needs no threshold tuned for each tissue. The price: every patch has a least typical quarter, even a clean one.

Press **Extract** again after you edit objects, or change what is measured, such as the voxel size or the channels. The tiers stay, matched by label number.

## The buttons

Extract measures; the other buttons reuse its numbers.

**Settings...** chooses what is measured and how the numbers are used. **PCA**, **Cluster**, **UMAP** and **tSNE** redo one map or the clusters.

### Extract

**Extract** measures every object of the patch in view, from the saved objects and the image. It runs in the background, with the busy bar under the plot. When it finishes, the QC plot fills.

Press **Save Curation** first. With unsaved edits, Extract does not start, and the status at the top of the QC plot says "Extract refused: this patch has unsaved curation edits. Save Curation first, or switch patch and choose Discard."

After a finished Extract, the **Undo** buttons start over. The edits they could take back belong to the old table.

### Settings...

**Settings...** opens the **QC Extraction & Settings** window. **OK** keeps your changes and **Cancel** drops them. The settings are saved with your workspace.

The window scrolls through five parts:

| Part | What it sets |
|---|---|
| **Extraction parameters** | **Spacing**, **Erosion iters**, **Neighbor radius**, **Exclude border cells from composite/PCA fitting**, **Invert Z axis (flip apical/basal)**, and **Compare with** when another run has objects. |
| **Intensity channels** | Which channels to measure brightness in. |
| **QC Score (qc_score)** | **Method**, and which features feed the score and the maps. |
| **Clustering** | **Algorithm** and its settings, **PCA dimensions**, **Distance metric**, **Auto-run clustering after Extract**. |
| **Nonlinear Dimensionality Reduction** | **Compute UMAP** and **Compute t-SNE**. |

Every setting starts at these values in a new workspace:

| Setting | Starts at | What it does |
|---|---|---|
| **Spacing** | 1 / 1 / 1, read as no voxel size | The voxel size for a patch with none of its own (below). |
| **Erosion iters** | 2 voxels | How thick the boundary shell is that the brightness features compare with the inside. |
| **Neighbor radius** | 5 voxels | How far each object is grown, one voxel at a time, to find its neighbours. |
| **Exclude border cells from composite/PCA fitting** | off | Keeps edge objects from setting the score's typical values (below). |
| **Invert Z axis (flip apical/basal)** | off | Reads the top slice as the apical side. |
| Intensity channels | none ticked | Which channels get brightness features. |
| **Method** | zscore | How the QC score is made. |
| Features used in qc_score | the standard 15 | What feeds the score, the PCA, the clusters and the maps. |
| **Algorithm** | leiden | How clusters are found. |
| **Resolution** | 1.0 | leiden: higher gives more, smaller clusters. |
| **N neighbors** | 15 | How many nearest objects leiden and UMAP link each object to. |
| **Min cluster size** | 15 | hdbscan: the smallest group it calls a cluster. |
| **N clusters** | 5 | kmeans and gmm: how many clusters to make. |
| **PCA dimensions** | 5 | How many principal components the clusters, the two maps and the *pca* score use. |
| **Distance metric** | euclidean | How UMAP and t-SNE measure likeness. |
| **Auto-run clustering after Extract** | off | Clusters as soon as Extract finishes. |
| **Compute UMAP**, **Compute t-SNE** | off | Draw those maps at each Extract. |
| **Min dist** | 0.10 | UMAP: how tightly it packs a group. |
| **Perplexity** | 30 | t-SNE: roughly how many neighbours it balances for each object. |

Each extraction parameter has one grey line under it:

| Setting | Its line |
|---|---|
| **Erosion iters** | "How many voxel layers count as the boundary of each object when the intensity features split it into boundary and interior." |
| **Neighbor radius** | "How far, in voxels, to look for neighbours when counting them and measuring the nearest one." |
| **Exclude border cells from composite/PCA fitting** | "Objects touching any face of the stack never set the PCA; with this ticked they also stay out of the score's median and spread, then are scored like the rest." |
| **Invert Z axis (flip apical/basal)** | "Tick when the apical side is at the top slice instead of the bottom, so apical/basal features read the right way round." |

**Method** picks how the QC score is made from the ticked features. *zscore* weighs every ticked feature the same. *pca* weighs most the features that vary together, through the principal components they share. A grey line under **Method** says which; [The QC score](#the-qc-score) gives both recipes.

Under **Features used in qc_score**, click a group to open it, then tick features. Its header counts the ticked ones, such as *● 3 in PCA*. The ticked features feed the QC score, PCA, UMAP and t-SNE.

**Reset defaults** goes back to the standard 15. They were picked to cover size, box fill, elongation, surface shape, concavity, tilt, neighbours, branching and the model's confidence. Three of them (area, equivalent_diameter, surface_area) all follow size. None measures brightness: tick a channel's features to let brightness count. The [Feature catalogue](step3_feature_catalogue.md#the-qc-score) lists the 15.

A [cluster](step3_terms.md#cluster) is a group of objects with similar features. Every algorithm works on the same numbers: each object's place on the first **PCA dimensions** principal components. The widest components weigh most. **Algorithm** picks how the groups are found, and only its own settings show:

| Algorithm | How it groups | Its settings | Where it misleads |
|---|---|---|---|
| *leiden* (the default) | Links each object to its nearest objects, closer links weighing more. It then splits that web into communities linked more tightly inside than chance would give. Every object is placed, and the data sets the number of clusters. | **Resolution** (higher: more, smaller clusters), **N neighbors** | It has no fixed seed in Step 3. Press **Cluster** twice, and the numbers, sometimes the groups, can change; a group that changes is not a stable one. It also cuts an even cloud into pieces. |
| *hdbscan* | Keeps the regions where objects crowd more densely than around them. It finds the number of clusters itself. Objects in sparse regions are *noise*. | **Min cluster size** | With fewer objects than **Min cluster size**, every object is noise. On one even cloud, most are. |
| *kmeans* | Puts each object with the nearest of a set number of centres. The centres are placed to keep each group tight (the best of 10 starts). | **N clusters** | It always returns exactly that many groups, round and of similar spread, whether or not the patch has them. |
| *gmm* | Fits that number of bell-shaped clouds, each with its own spread and tilt. So a group may be stretched. | **N clusters** | A fixed count too. One cloud can be spent on a handful of outliers. |

kmeans, gmm and hdbscan give the same groups each time from the same table and settings. Read a cluster as a place to look. Check its objects in the viewer before you give the whole cluster one tier.

**PCA dimensions** is how many principal components the clusters, UMAP, t-SNE and the *pca* score use. **Distance metric** sets how UMAP and t-SNE measure likeness. *manhattan* adds up the differences feature by feature, so one extreme feature pulls less. *cosine* and *correlation* compare the pattern of the features, not their size.

Clustering ignores **Distance metric** and always measures straight-line (euclidean) distance. **Auto-run clustering after Extract** clusters as soon as Extract finishes.

[UMAP](step3_terms.md#umap) and [t-SNE](step3_terms.md#t-sne) draw a 2D map that keeps each object's nearest neighbours close. Both start from the first **PCA dimensions** components and a fixed seed, so the same settings give the same map. UMAP reads **N neighbors**, shared with leiden, and **Min dist**. t-SNE reads **Perplexity**. What the two maps keep and lose is under [Reading the maps](step3_curation_qc_plot.md#reading-the-maps).

**Compute UMAP** and **Compute t-SNE** draw them at each Extract, and each adds time. The first UMAP of a session takes about a minute, and later ones about 20 s. A t-SNE takes about 20 s. **N neighbors** also shows when **Compute UMAP** is ticked, since UMAP uses it. PCA is always computed.

### The voxel spacing is a fallback

Extract measures each patch at its own voxel size. That size shows on the patch's row in **Session**. It comes from Step 1, from the file, or from **Set spacing…**.

The **Spacing** here is only for a patch with no size of its own. The line under it says "Used for patches with no voxel size of their own; set one per patch in Session."

Above that line, the window shows which size the next Extract will use for the patch in view. It also says where that size comes from. An amber line means the patch has none: its file is read first, then this fallback. With no spacing anywhere, features are measured in voxels.

Change a patch's voxel size after Extract and its features go out of date. A notice says so when you open the patch. Press **Extract** again.

### Intensity channels

One row per channel of the patch: tick a row to measure that channel's brightness inside every object. A one-channel patch has no rows.

Channels count from 0. A row also names the channel's role in the active run. It reads *Channel 0 (channel to segment)*, *Channel 1 (helper channel)*, or plain *Channel 2* when unused. No role shows when the run segmented **0: gray**, all channels averaged.

Channel 0 is **1: red** in the channel drop-downs, Channel 1 is **2: green**, and so on.

Hold the pointer over a row to see its columns: channel 0's start with ch0_, channel 1's with ch1_. The patch files carry no channel names, so the rows cannot name your stains.

### PCA, Cluster, UMAP and tSNE

These four buttons, the Recompute row, work on the features already measured. Nothing is measured again and the image is not read. Each runs in the background, with the busy bar under the plot. When it finishes, it saves the feature table, tiers included.

Use them after a change to how the numbers are used, such as **Algorithm** or **PCA dimensions**. After a change to what is measured, such as **Spacing** or the channels, press **Extract** instead.

## What gets computed

Extract measures over 50 features for every object.

| Kind of measure | Examples | What it tells you |
|---|---|---|
| size and roundness | volume (µm³), surface area (µm², from a mesh laid over the surface), sphericity (1 for a ball), compactness | How big the object is and how round. |
| shape | elongation, aspect ratio, solidity (its volume over that of its convex hull) | How stretched or dented it is. |
| brightness | mean, median and spread of brightness | How bright it is, once per ticked channel. |
| membrane | the boundary shell's brightness over the inside's | How bright its edge is against its inside. |
| neighbours | neighbour count, and the gap to the nearest neighbour: how far the object must grow to touch it, in voxels (1 when touching) | How crowded it is. |
| holes and branches | Euler number, skeleton branches and nodes | Whether it is one solid piece, and how it branches. |
| probability | the reconstruction's probability, 0 to 1, inside the object and at its edge | How sure the model was, voxel by voxel, when the reconstruction saved a probability file. |
| QC score | the score itself | How unlike the rest of the patch its ticked features are. |

These are kinds of measure, not the group names of **Settings...**. That window sorts the features under its own groups, such as Morphology, Shape, Surface and Neighbors.

Lengths, areas and volumes are in µm, µm² and µm³ when the patch has a voxel size. Without one, they are in voxels. Counts, ratios and probabilities have no unit. A few features, such as the gap to the nearest neighbour, are always counted in voxels.

The Euler number is 1 for one solid piece. A tunnel through the object lowers it; a hollow inside or a stray piece raises it. The skeleton is the object thinned to a line.

The QC score uses the ticked features, 15 by default (12 without a probability file). Hold the pointer over a feature under **Settings...** to read its definition, with the formula where that helps. Step 4's EDA Workbench shows the same lines.

The Feature catalogue gives every feature's equation, unit and meaning, under the same groups: [Morphology](step3_feature_catalogue.md#morphology), [Shape](step3_feature_catalogue.md#shape), [Orientation](step3_feature_catalogue.md#orientation), [Surface](step3_feature_catalogue.md#surface), [Probability](step3_feature_catalogue.md#probability), [Neighbors](step3_feature_catalogue.md#neighbors), [Neighbor layers](step3_feature_catalogue.md#neighbor-layers), [Skeleton](step3_feature_catalogue.md#skeleton) and the brightness [Channel groups](step3_feature_catalogue.md#channel-groups).

## The QC score

How unlike the rest of its patch each object is.

The score compares each object with the patch, feature by feature, and averages. The recipe for the default *zscore* method:

1. Size-like features and the gap to the nearest neighbour are logged first, as log(1 + x). So is any other feature strongly right-skewed in this patch. Features bounded to 0 to 1 never are.
2. Each value becomes a [robust z-score](step3_terms.md#robust-z-score): how many spreads it sits from the patch median. In symbols, z = (x − median) / (1.4826 × MAD). A feature with no spread (a MAD of 0) uses a spread of 1 raw unit. A missing value counts as the median, and z is clipped to −10 … 10.
3. The score is the mean of |z| over the ticked features.

An object at the median on every feature would score 0; almost none does. With bell-shaped features an ordinary object scores about 0.8. The [Feature catalogue](step3_feature_catalogue.md#the-qc-score) explains each step and works an example.

Two things to keep in mind when you read the score:

- Size counts about three times. Three of the 15 default features (area, equivalent_diameter, surface_area) all follow size. So an unusually large or small object scores high readily, even a good one.
- A fault on one feature alone is diluted by the mean. One feature 4 spreads out adds about 0.2 to the score, or about 0.3 with 12 features. That is enough to change tier, not enough to stand out. To find those, colour the plot by that feature or put it on a **Scatter**.

The *pca* method turns the same robust z values into principal components. Its score is the object's straight-line distance from the patch's typical point, over the first **PCA dimensions** components. The patch's smallest such distance is then taken off.

The components keep their own spread, so PC1, the widest, dominates. Features that vary together share a component and weigh most. An oddity seen only in later components does not count.

## QC tiers

Every object carries one of five tiers.

A tier is how far you trust an object. Three tier lines on the QC score set four of them. You set the fifth, curated, and can assign any tier by hand.

The first Extract puts the lines at the score's 25th, 50th and 75th percentiles. So each tier starts with about a quarter of the objects, garbage included, however clean the patch is. The first tiers are a ranking, not a verdict. A patch of fewer than four objects gets no tiers.

After that, the lines stay where you drag them, and a new Extract keeps the tiers you have.

| Tier | Meaning |
|---|---|
| **curated** | You checked it: with **Assign** after a lasso, or in the 3D annotator. **Assign** can set the other tiers too. |
| **good** | A score at or below the first tier line: the most typical quarter at first. |
| **review** | Scores between the first and second tier lines. |
| **bad** | Scores between the second and third lines. |
| **garbage** | A score above the third line: the least typical quarter at first. **Commit Triage** deletes this tier, so look through it first. |

The tier lines sit on the histogram under the QC plot. Open its **Histogram** tab and set **Triage by** to the QC score. Drag a line to move objects between tiers. The note under the histogram warns: "Dragging a line re-sorts every label that is not curated, hand assignments included." **Undo assign** takes a drag back.

A tier is a note for triage. Model Refinement reads no tier: it trains on every object left in a finalized patch. So fix or delete a bad object rather than only marking it. **Commit Triage** is what acts on a tier: it deletes the garbage objects.

## Comparing with another run

Check each object against the objects of another run.

A patch can carry more than one run, such as cells from the membrane channel and nuclei from DAPI. For each object of the run you curate, the check finds the other run's objects that share its voxels.

A cell with no nucleus or with two then stands out in the QC plot. So does a nucleus across two cells. You can colour, sort and lasso them there. It is a check, not an edit: neither run's objects change.

### Picking the other run

When another run of the patch has objects, **Settings...** shows a row "Compare with:" with one line under it: "Finds, for each object of this run, the objects of the chosen run it overlaps, and adds match columns and a Colour by entry named after that run."

Pick the run there and press **Extract**. Leave it at *(none)* to skip the comparison. With no other run that has objects, the row is hidden.

Each patch keeps its own pick, for every Extract, until you change it. If the compared run was archived or deleted, the row shows *(none)*.

### The five match columns

Extract adds five columns to the feature table. They read the same whichever run you curate. Curate cells and the matches are nuclei; curate nuclei and they are cells.

| Column | What it says |
|---|---|
| `match_count` | How many objects of the other run are linked to it |
| `match_id` | The linked object sharing the most voxels (0: none, too small, or not measured). A label number, never offered as a plot axis |
| `match_overlap` | Voxels shared with that best match, over the smaller one's size (0 to 1) |
| `match_shared` | The most objects of this run linked to any one of its matches (2 or more: a shared match) |
| `match_minor_ratio` | Voxels shared with the second match over those with the first (0 to 1; empty under two matches). About 0.2: a fragment beside the real match. About 0.7: an object split almost evenly |

### The rule

"Two objects are linked when their shared voxels are at least 0.20 of the smaller one." The number is the same seen from either run.

An object much smaller than the typical object of its run is never linked, on either side. Much smaller means under a tenth of the median size, in voxels.

### Colouring by it

In the QC plot, **Colour by** offers an entry named after the compared run, such as "Overlap with Nuclei". It reads "Overlap with the Default run" for the Default run, and "Overlap with other run" when the name is unknown.

Each object takes the colour of what the other run says about it. The legend lists the words in this order:

- "no match": no object of the other run is linked, such as a cell with no nucleus. Border cells often read this, their match lying outside the patch: colour by **Border cell** to tell them apart.
- "one match": exactly one, and that match is linked to nothing else. The two runs agree.
- "several matches": two or more, such as a cell holding two nuclei: a likely merge. One of them may also be shared.
- "shared match": one match, also linked to another object of this run, such as a nucleus across two cells: a likely split.
- "too small to judge", in dark grey: the object is under its run's size floor.
- "not measured", in light grey: the values were blanked after an edit, or the object was deleted.

Click a legend word to select its objects.

The match numbers can also go on X or Y. To colour by them, use the **Overlap with** entry. An unmeasured object then shows light grey, not the low end of a scale.

The triage histogram's **Colour bars by** offers the same entry. It stacks each bar by the six words, in the legend's colours, with deleted objects in the grey ghost stack.

### What it cannot tell you

The check has limits:

"One match means the two runs agree, not that the cell is right, and not that they are the same size: an object nested inside a much larger one still counts as one match. A merge where both runs merged, or where the second nucleus mostly lies in the neighbour, is invisible to this check. Interior membrane brightness is the signal that still catches it."

### When the values are out of date

While you colour by the **Overlap with** entry, up to two lines can show under the legend. The match columns' tooltips repeat them and name the other run.

- "Run 'Nuclei' has changed since these match values were measured. Extract again to refresh them." The other run's objects were saved again after this Extract.
- "Match values predate your edits. Extract again to refresh them." You painted, split, merged, smoothed, refined or deleted since that Extract, or the saved objects are newer than it.

After your own edits, every object you edited reads *not measured* at once, and so do new objects. Their neighbours' values may have moved too, so Extract again for fresh numbers.

Neither line stops you working. Both go away after the next Extract.

### When Extract skips the comparison

Extract leaves the match columns out when the two runs' segmentations differ in size, or come from different stack files. It does the same when the other run's file cannot be read or compared.

Everything else is still measured, and the log says why, for example "The match columns were skipped: run 'Nuclei' was made from a different stack file (wound_2.tif, this run: wound_1.tif)."

When the comparison runs, the log says so in one line: "Compared with run 'Nuclei': 412 links."

The match columns are not in the catalogue file the features are listed from. They need two runs of one patch. They stay out of the standard PCA features, the QC score and Step 4.

## Re-extract behavior

What a second Extract keeps and what it drops.

A window, *Re-extract QC features?*, asks first and lists what follows:

- The tiers you set stay, matched by label number.
- Objects you deleted or merged away leave the table.
- The new table is saved at once.
- The clusters are dropped. The window says so when the patch has clusters.

## Common workflows

Three common rounds with the QC Features buttons.

### Initial extraction on a freshly reconstructed patch

1. Press **Settings...**, check the settings, then press OK.
2. Press **Extract** and wait for the busy bar under the plot to stop.
3. Look at the QC plot.

### Tuning the clustering algorithm

1. Press **Settings...** and change **Algorithm**, for example from leiden to kmeans.
2. Press OK, then **Cluster**. The objects are grouped again from the measured features.
3. Set **Colour by** to **Cluster** to see the groups.
4. Not happy? Change a setting and press **Cluster** again.

### Changing which features feed the QC score and PCA

1. Press **Settings...**. Under **QC Score (qc_score)**, open a group such as Shape and tick or untick features.
2. Press OK. A patch already measured gets its QC score worked out again at once.
3. The PCA map on the plot redraws from the new ticks, with no button.
4. **PCA** updates the PC choices in **Colour by**; the map itself already redrew. **Cluster**, **UMAP** and **tSNE** use the new ticks when you press them.

## Under the hood

Where the numbers are kept, and what the maps share.

Extract saves one table per patch, with its tiers and clusters. It is `artifacts/step3/qc/{patch}_features.csv` in the workspace. A named run keeps it under `artifacts/step3/runs/{run}/qc/`.

The table also holds the first **PCA dimensions** principal components, as the columns PC1, PC2 and on. The clusters, the two maps and the *pca* score all read those columns, so they share one set of axes. If you raise **PCA dimensions**, the table is short of columns: press **PCA** or **Extract** to fit them again.

The PCA is fitted on the robust z-scores of the ticked features. Only the objects that touch no face of the patch take part. The edge objects are then placed on the same axes.

## Messages

The lines Extract and its buttons can show.

| When you see it | What it means | What to do |
|---|---|---|
| "Extract refused: this patch has unsaved curation edits. Save Curation first, or switch patch and choose Discard." at the top of the QC plot | The patch has unsaved edits. Extract reads only saved objects. | Press **Save Curation**, then **Extract**. Hold the pointer over it, or read the log, for the whole line. |
| *Extract features first.* in the log, after **PCA**, **Cluster**, **UMAP** or **tSNE** | The patch has no measured features yet. | Press **Extract** first. |
| The window *Re-extract QC features?* before an Extract | The patch was measured before. The window lists what stays and what goes. | Press **Re-extract**, or **Cancel** to keep the old table. |

## Problems

What to check when Extract is slow or a button will not run.

### Extract takes a long time

Extract measures over 50 features for every object, so a large patch can take minutes. Unticking features under **QC Score (qc_score)** does not speed it up: every feature is measured anyway.

Unticking rows under **Intensity channels** does help. **Compute UMAP** and **Compute t-SNE** each add time, so leave them off if you do not need them.

### *Extract features first* warning when clicking PCA / Cluster

The patch has no measured features yet, so **PCA**, **Cluster**, **UMAP** and **tSNE** have nothing to work on. Press **Extract** first.

### Cluster button greyed out

It is greyed only while another Step 3 job runs: an Extract, a prediction, a reconstruction or a training run. Wait for that job to finish.

### Clusters gone after re-extract

A new Extract drops the clusters; the window says so before it starts. Press **Cluster** after it, or tick **Auto-run clustering after Extract** in **Settings...**.

## Related

The guides that use these measurements.

- [QC Plot](step3_curation_qc_plot.md): the plot where you triage the objects.
- [Curate](step3_curation_curate.md): where you save the curated masks that Extract reads.
- [Patch Selection](step3_model_refinement_patch_selection.md): Model Refinement uses finalized patches only. Triage helps you pick them.
- [Feature catalogue](step3_feature_catalogue.md): every feature Extract measures, with its equation.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.

Every feature's formula, and what an unusual value means, is in [QC_FEATURE_REFERENCE.md](https://github.com/eL-Gene/EpiCycle/blob/main/docs/research/QC_FEATURE_REFERENCE.md). A plain-language version is in [QC_FEATURES_BIOLOGIST_GUIDE.md](https://github.com/eL-Gene/EpiCycle/blob/main/docs/research/QC_FEATURES_BIOLOGIST_GUIDE.md).
