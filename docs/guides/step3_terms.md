# Terms used in Step 3

The words the Step 3 guides use, each in a few lines. Open a group to read its terms. Features are defined in the [Feature catalogue](step3_feature_catalogue.md), not here.

## Objects and labels

What the patch holds, and the words for its parts.

### Object

One thing you segmented: a cell, a nucleus, or whatever your stain shows. The guides say object in prose. The Curation panel, the Label Navigator and the QC plot say label for the same thing.

### Label

An object as the data stores it: every voxel that carries one label ID. The panel counts labels, the QC plot selects labels, and the Label Navigator lists one row per label.

### Label ID

The whole number written in every voxel of one object; 0 means background. An object keeps its ID through edits and saves. New pieces from a split, and added objects, get new IDs.

### Labels layer

The napari layer that holds a patch's 3D labels, one colour per label ID. The 3D annotator shows it in the main view and in the XY, XZ and YZ side views. Painting on it changes the labels.

### Run

A named set of predictions, reconstructions, curation and feature tables, made with one pair of models and kept apart from other runs of the same patches. **Change…** swaps the pair within a run. See [Model](step3_predict_reconstruct_model_source.md#the-run-row).

### Patch

A 3D crop that Step 1 cut from your image stack, saved as one file with its channels. Step 3 predicts, reconstructs and curates each patch on its own, and keeps its voxel size.

### Box and whole patch

The box is the 3D region the Add tab fills, set with **Place box**. Objects reaching its sides are marked edge, since the box probably cut them. **Whole patch** makes the patch the box; a patch face cuts nothing. See [Add](annotator_3d_add.md#the-box).

### Half-size session

Curating a half-size copy, ticked with **Downsample patches 2× on load**. The image is averaged over 2 × 2 × 2 blocks; labels take a near-majority vote. Saving scales back, so outlines step by two voxels and thin objects can vanish. See [Curate](step3_curation_curate.md#open-and-save).

## Status words

Where each patch stands, shown on its row.

### Unprocessed

Nothing has run on the patch in this run yet.

### Predicted

The 2D predictions exist for all three views. The patch is ready to reconstruct.

### Reconstructed

The reconstruction exists: 3D labels, ready to curate.

### Curating

The patch was opened in the 3D annotator and not accepted yet. **Open 3D Curation Annotator** sets any patch back to curating, accepted and finalized ones included.

### Accepted

You pressed **Accept Volume**. The patch is protected: new Predict and Reconstruct runs skip it.

### Finalized

You pressed **Finalize Labels**. The patch is protected, and Model Refinement lists it: its labels become training data. See [Curate](step3_curation_curate.md#accept-and-finalize).

### Curated or curating

Curated is a tier of one object: you checked or edited it, and the tier lines never move it. Curating is a status of a whole patch: open in the annotator, not yet accepted.

## Prediction and reconstruction

How Predict and Reconstruct turn an image into 3D labels.

### Cellpose 2D model

A neural network that reads one 2D image and returns, for every pixel, the flows and the cell probability. Step 3 runs it slice by slice. It may be a Cellpose built-in, such as cyto3, or a model you refined. See [Model](step3_predict_reconstruct_model_source.md#the-two-models).

### Lateral and axial

Lateral means the top-down XY slices; axial means the side slices, XZ and YZ, pooled together. Each run predicts with two models: a lateral one and an axial one, since side slices look different when the Z step is larger.

### Flows

Cellpose's two arrows per pixel: the slope of a heat map that peaks at each cell's centre. Following the flows leads every pixel of a cell to the same centre, which is how pixels are grouped into cells.

### Cell probability

Cellpose's per-pixel score for inside a cell, given as a logit: 0 means 50 %, positive means more likely inside. It turns into a probability with `p = 1 / (1 + e^(−x))`.

### Probability map

After Reconstruct, the three views' cell probabilities joined into one 3D map from 0 to 1, saved as the probability file. The probability features and Refine's **Probability map (from the reconstruction)** walls read it. See [Feature catalogue](step3_feature_catalogue.md#probability).

### u-Segment3D reconstruction

The program Reconstruct runs. It joins the three views' cell probabilities into a 3D mask and their flows into 3D flows. Voxels follow the flows; those that end together become one label. It never reads Cellpose's 2D outlines. See [Settings](step3_predict_reconstruct_settings.md#all-settings).

### Voxel size

One voxel's depth, height and width in µm, kept per patch. Step 3 takes the first it finds: **Set spacing…**, then Step 1's size for the source, then the file's header. Without one, sizes stay in voxels. See [Session](step3_session.md#the-voxel-size).

### Anisotropy

A voxel deeper than it is wide, as in most confocal stacks. Step 3 converts every micron setting per axis, so a 1 µm blur spans fewer slices than pixels across.

### Z × Y × X

The order Step 3 gives every size in: depth (slices), height, width. A box of 40 × 125 × 125 voxels is 40 slices deep. With channels, the file adds C, usually first. See [Patches](step3_predict_reconstruct_patch_state.md#axis-order-per-patch).

## Quality control

The numbers Extract measures, and how they rank objects.

### Feature

One number measured for each object at **Extract**, such as volume, sphericity or neighbour count; over 50 in all. Each has its equation in the catalogue. See [Feature catalogue](step3_feature_catalogue.md#how-to-read-this).

### QC score

How unusual an object is next to the others in its patch: by default the mean distance, in robust z-scores, of its ticked features from typical. 0 is typical. It ranks objects; it does not judge them. See [Feature catalogue](step3_feature_catalogue.md#the-qc-score).

### Tier

One of five grades per object: curated, good, review, bad, garbage. The first Extract sets the last four at the QC score's quartiles, lowest quarter good. You then move the tier lines or assign tiers by hand. See [QC Features](step3_curation_qc_features.md#qc-tiers).

### Robust z-score

How many spreads a value sits from the patch's typical value: `z = (x − median) / (1.4826 × MAD)`, MAD being the median absolute deviation. Size-like features are logged first, and z is held between −10 and 10.

### Rank scale

The default **Scale** of the QC plot's colours. Each value is replaced by its rank among the objects over their count, `rank / n`, so the colours spread evenly whatever the feature's shape. See [QC plot](step3_curation_qc_plot.md#the-plot).

### PCA

Principal component analysis: new axes, each a mix of the ticked features' robust z-scores, ordered by how much the objects vary along them. The PCA map plots the first two; clusters use the first few, set by **PCA dimensions**.

### UMAP

A 2D map of the ticked features in which objects with similar features sit close together. Close neighbours are kept; distances between far groups mean little. **N neighbors** sets how local it is.

### t-SNE

Another 2D map of the same features, built a different way. Like UMAP, it keeps close neighbours close, and its large distances mean little. The QC plot's button reads tSNE.

### Cluster

A group of objects with similar features, found on the first PCA axes by leiden (the default), hdbscan, kmeans or gmm. Clusters are named C0, C1 and on; hdbscan calls objects that fit none noise. See [QC Features](step3_curation_qc_features.md#the-buttons).

## Editing methods

The methods behind Reshape, Refine, Add and the fill.

### Marker

A seed: a point or small region from which one object grows, or one piece of a split forms. You click markers, or a tool finds them in a channel, in the object's shape or in another run.

### Wall picture

A 0 to 1 map, bright where objects should part, made from a channel, as with **Membrane sheets** (local contrast and a blur, plus a Sato ridge filter in Reshape and Refine), or from shape, as with **Pinch points (shape)**. See [Reshape](annotator_3d_reshape.md#what-the-cut-follows).

### Euclidean distance transform

For each voxel inside an object, the straight-line distance to the nearest voxel outside it, in µm where the tool uses the voxel size. The **Pinch points (shape)** walls use its negative: a neck between two cells becomes a ridge.

### Signed-distance map

The distance transform taken inside and outside an object, with opposite signs, so the outline is where it crosses zero: `SDF = EDT(outside) − EDT(inside)`. Blurring it smooths the outline; this is **Smooth (signed distance)**.

### SDF interpolation

The fill between drawn slices. Each drawn outline becomes a signed-distance map; the maps are blended in proportion to the distance from each slice, and the new outline is where the blend crosses zero. See [Fill between slices](annotator_3d_refinement.md#how-the-fill-works).

### Watershed

Floods the wall picture from the markers, lowest first. Where two floods meet, on the highest ridge between them, becomes the border. **Sharp cut (watershed)** in Reshape; Add's Cells fill works the same way.

### Random walker

For each voxel, the chance that a random walk, held back by walls, reaches each marker first; the voxel joins the likeliest. It places a softer border where the wall is faint. **Soft cut (random walker)** in Reshape.

### Otsu threshold

The brightness level that splits a histogram into a dark and a bright class with the least spread within each. Add's **Dark below** multiplies the patch's Otsu level; Reconstruct's automatic cell threshold uses several Otsu levels.

### CLAHE

Contrast-limited adaptive histogram equalisation, on screen **Local contrast**. It evens out contrast tile by tile, lifting dim deep slices: per Z slice in wall pictures, on the whole box in 3D for Add's Nuclei. The limit stops it boosting noise.

### Ridge filters

Filters that light up thin bright lines or sheets, from how sharply brightness curves across them. Sato is in **Membrane sheets** in Reshape and Refine, not in Add; Frangi is **Vessel ridges**; Meijering is **Thin-faint ridges**.

### Opening and closing

Opening shrinks a shape by a radius and grows it back, removing specks and threads thinner than the radius. Closing grows then shrinks, filling narrow gaps and dents. Reconstruct's **Close gaps** and the fill's tidy step use closing.

### Active contour

An outline that moves step by step to fit the image. **Snap to edges** (morphological geodesic active contour) stops on strong walls; **Inside vs outside brightness** (Chan-Vese) settles where the brightness inside differs most from outside. See [Refine](annotator_3d_refine.md#how-refine-works).

### Laplacian of Gaussian

A blur followed by the sum of the second derivatives, which peaks at the centre of a bright round blob about the blur's size. The **Round-blob finder** and Add's Inside each cell use it to find nuclei.

## Training

How Model Refinement trains a model on your curation.

### Training pair

One image slice and its mask slice, cut from a finalized patch and saved as two TIFF files. Model Refinement takes a spread of slices per patch and leaves out slices with too few objects. See [Patch Selection](step3_model_refinement_patch_selection.md#extracting-training-pairs).

### Lateral and axial pairs

Lateral pairs are XY slices and train the lateral model. Axial pairs are XZ and YZ slices, pooled, and train the axial model. On disk the lateral folder is still called spatial.

### Train / validation split

The share of pairs held back to score the model, 20 % by default. With the neighbouring-slices tick on, pairs go over in chunks of 10 neighbouring slices, so near-copies rarely land on both sides. Each training run splits afresh. See [Training Configuration](step3_model_refinement_training_config.md#train--val-split).

### Epoch

One pass over every training pair. The model sees each slice once, as a 224 × 224 pixel crop after a random turn and resize, so no two epochs look quite alike. **Epochs** sets how many; the default is 100.

### Batch size

How many crops the model sees per learning step; the default is 16. A larger batch takes fewer steps per epoch and needs more graphics-card memory.

### Learning rate

The size of each learning step, 0.01 by default. Cellpose ramps it up from 0 over the first 10 epochs. Above 100 epochs it also halves several times near the end; at 100 or fewer it stays flat.

### Weight decay

A small pull of every weight towards zero at each step, so the model does not fit a small training set too closely; the default is 0.00001. Raise it when the validation loss climbs while the training loss falls.

### Momentum

How much of the steps before it each learning step carries on, which smooths the learning. The default is 0.9. Only SGD uses it.

### SGD or AdamW

The method that turns the loss into changes of the model. **Use SGD (instead of AdamW)** is ticked by default: stochastic gradient descent with momentum. Unticked, Cellpose uses AdamW, which sets its own step size for each weight.

### Loss

How far the model's output is from your masks; lower is better. `loss = ½ × MSE(flows, 5 × target flows) + BCE(cell probability, inside an object)`: MSE is the mean squared error, BCE the binary cross-entropy. See [Fine-Tuning](step3_model_refinement_fine_tuning.md#watching-the-loss-plot).

### Validation loss

The same loss on the held-back pairs, which the model never learns from. Cellpose measures it at epoch 0, 5 and every 10th epoch. A validation loss rising while the training loss falls means the model is memorising.

### Init and starting model

**Init** picks where training starts: the model from your Step 2 rounds, a model refined earlier, a Cellpose built-in, a model file, or from scratch. With **Fine-tune Both**, the lateral and axial models may start from different places. See [Training Configuration](step3_model_refinement_training_config.md#init-in-fine-tuning).

### Refined model

A model trained in Model Refinement on your finalized patches. **View Refined Models…** lists those of the run you are in, beside the Step 2 models, to predict with or to start the next round from. See [Fine-Tuning](step3_model_refinement_fine_tuning.md#when-training-finishes).

### Bundle

The folder one training writes, named after the model, in the run's refinement folder. It holds the lateral and axial models it trained, their loss files, the settings used and a manifest.

## Related

The guides these terms come from.

- [Session](step3_session.md): patches, the voxel size.
- [Model](step3_predict_reconstruct_model_source.md) and [Patches](step3_predict_reconstruct_patch_state.md): runs, models, status words.
- [Settings](step3_predict_reconstruct_settings.md): Predict and Reconstruct.
- [Curate](step3_curation_curate.md), [QC Features](step3_curation_qc_features.md) and [QC plot](step3_curation_qc_plot.md): tiers, the QC score, maps.
- [Feature catalogue](step3_feature_catalogue.md): every feature and its equation.
- [Patch Selection](step3_model_refinement_patch_selection.md), [Fine-Tuning](step3_model_refinement_fine_tuning.md) and [Training Configuration](step3_model_refinement_training_config.md): training.
- [Reshape](annotator_3d_reshape.md), [Refine](annotator_3d_refine.md) and [Add](annotator_3d_add.md): the editing methods.
