# Model — the model and settings Segment uses

<!-- quick card | use -->
**Pick the model Segment uses**

> Choose the Cellpose model that draws the first masks when you press Segment in the 2D annotator.

1. In Curation, under **Model**, open **Use** and pick **Auto (Recommended)**.
2. Auto takes this run's newest round model for the view. With no round yet, it takes **Pretrained**.
3. Before the first round, pick **cyto3** in **Pretrained** for cells, or **nuclei** for nuclei.
4. The Active line under **Use** names the model each view uses now.
5. Press **Segment XY** in the 2D annotator: masks appear on the slice.

Tip: This picks the model for Segment only. Where training starts is **Starting model**, in Training setup.

Related: [Use](#use) · [Pretrained](#pretrained) · [Training setup](step2_training_setup.md)
<!-- /quick -->

<!-- quick card | use -->
**Use your own model file**

> Segment with a Cellpose model file made elsewhere: another project, another tool, Step 3.

1. Open **Use** and pick **External model file**.
2. A path row appears. Press **Browse** and pick the model file.
3. The Active line names the file, for both views.
4. Press **Segment XY**, **Segment XZ** or **Segment YZ** in the 2D annotator.

Tip: The file is kept with this run. A Train never writes over it.

Related: [Problems](#problems) · [Everything here belongs to the run](#everything-here-belongs-to-the-run)
<!-- /quick -->

<!-- quick card | inference-parameters -->
**Find more or fewer objects**

> Change how readily Cellpose counts a pixel as inside an object, and how much shape error it allows.

1. Open **Inference parameters** under **Model**.
2. Lower **Cellprob threshold** (to -1, say) to find dim objects. Raise it to drop faint ones.
3. Raise **Flow threshold** to keep oddly shaped objects. Lower it to keep only clean shapes.
4. A **Preset** fills both: **Balanced** is 0.4 and 0.0.
5. Press **Segment XY** again on the slice and compare.

Tip: Segment reads these fields each time you press it. **Apply Inference Params** is not needed first.

Related: [Inference parameters](#inference-parameters) · [The presets](#the-presets)
<!-- /quick -->

<!-- quick card | diameter -->
**Set the object size**

> Tell Cellpose how wide your objects (cells, nuclei, whatever you segmented) are, in pixels of the slice.

1. Open **Inference parameters** and find **Diameter (px)**.
2. At **Auto**, Cellpose assumes the size the model was trained on: 30 px for cyto3, 17 for nuclei.
3. Estimate a typical object's width in pixels. The viewer's status bar shows the pointer's position.
4. Type it in **Diameter (px)**. Cellpose resizes the slice so that width matches its model.
5. Press **Segment XY** again and compare.

Tip: Objects cut in pieces? The number is too small. Objects merged? Too large. A **Preset** sets **Diameter (px)** back to **Auto**.

Related: [Diameter](#diameter) · [Problems](#problems)
<!-- /quick -->

<!-- quick card | channels -->
**Pick the channels**

> Tell Cellpose which stain holds your objects, and which stain helps it split touching ones.

1. Under **Model**, set **Channel to segment** to your objects' stain: the membrane stain for cells.
2. Set **Helper channel** to the nuclear stain, or to **0: none**.
3. With a patch loaded, the lists show your channel names.
4. A one-channel patch uses **0: gray** and **0: none** by itself.

Tip: The numbers are positions in the file: 1 is its first channel, 2 its second. Training reads the same two channels.

Related: [Channels](#channels) · [Training setup](step2_training_setup.md)
<!-- /quick -->

<!-- quick card | use-the-newest-round-model-after-each-train -->
**Keep the newest round model**

> After each round, Segment can switch to the model that round made.

1. Under **Model**, leave **Use the newest round model after each Train** ticked (the default).
2. Press **Train** in Training. When the round ends, **Use** turns to **Round model**.
3. The Active line names the new round's model.
4. Untick it to keep **Cellpose pretrained** or **External model file** after a Train.

Tip: With **Auto (Recommended)**, the newest round model is used either way.

Related: [After each Train](#use-the-newest-round-model-after-each-train) · [Train a round](step2_round_run.md)
<!-- /quick -->

The Model block, in Curation's right column, picks the Cellpose model and the settings Segment uses in the 2D annotator. It never changes where training starts. The words are defined in [Terms used in Step 3](step3_terms.md#prediction-and-reconstruction).

## How Segment works

What happens when you press Segment on a slice.

This block sets what **Segment XY**, **Segment XZ** and **Segment YZ** use in the 2D annotator.

Note: Below about 700 pixels of panel height, the block shows only **Use** and the Active line. Make the panel taller to see **Inference parameters** and the rest.

Segment sends the one slice on screen to a Cellpose 3 [2D model](step3_terms.md#cellpose-2d-model), never the whole patch. For each pixel the model predicts two [flows](step3_terms.md#flows), pointing towards the centre of its object, and a [cell probability](step3_terms.md#cell-probability).

First Cellpose resizes the slice, so your objects (cells, nuclei, whatever you segmented) match the model's own size. Then every pixel above **Cellprob threshold** follows the flows. Pixels that end at the same centre become one object. An object whose flows disagree with its shape by more than **Flow threshold** is dropped.

The masks land on the slice, and the slice turns predicted in the Slices list. Segment reads every field of this block when you press it.

Note: Segment on a slice you drew on, or one you accepted, asks first. A new prediction would replace your work.

## Use

Which model Segment uses, view by view.

| Choice | What Segment uses |
|---|---|
| **Auto (Recommended)** | This run's newest round model for the view. With none, the External model file if one is set; otherwise the Pretrained model. The best default. |
| **Round model** | Only this run's newest round model for the view. Before the first round there is none, and Segment makes no masks. |
| **External model file** | A Cellpose model file you Browse to, used for both views. It is kept with the run; a Train never writes over it. |
| **Cellpose pretrained** | A model that ships with Cellpose, picked in Pretrained. |

The Active line under **Use** says what each view uses now, for example "Active: lat: Cell · round 3 | ax: Cell · round 2". Lateral and axial can differ: each view has its own round models.

At the start of a run, use a Cellpose pretrained model. After the first Train, Auto takes your own model by itself.

## Pretrained

The Cellpose model used before your first round.

**Pretrained** lists the models that ship with Cellpose 3. **cyto3** is the general model for cells and the usual start. **nuclei** is for nuclear stains. Most names ending in cp3 are specialist models: tissue sections, LIVECell, yeast, bacteria.

It is used with **Cellpose pretrained**, and by **Auto (Recommended)** for a view with no round model yet. When it does not apply, it is greyed. The line under it says why, for example "Not used with an external file."

## Use the newest round model after each Train

What happens to Use when a round ends.

"Use the newest round model after each Train" is ticked by default. When a round ends, **Use** switches to "Round model", so Segment uses the model that round just made. It switches only when the new model file is really on disk; otherwise the log says so and nothing changes.

Untick it to keep a **Cellpose pretrained** or **External model file** choice. That lets you compare the old model with the new one. With **Auto (Recommended)** the newest round model is used either way.

## Channels

Which stains Cellpose reads.

"Channel to segment" is the stain whose objects you want. For cells that is the membrane or cytoplasm stain; for nuclei, the nuclear stain (DAPI, Hoechst). "Helper channel" is optional. For cells it is usually the nuclear stain, which helps split touching cells. A nuclei model needs none: pick **0: none**.

The numbers are Cellpose's channel codes, counted from 1 by position in the file. **1: red** is the file's first channel, **2: green** its second, **3: blue** its third. The colour words say nothing about your stains. **0: gray** averages every channel into one picture. With a patch loaded, the lists show your channel names instead.

The defaults are **2: green** to segment, helped by **1: red**. A one-channel patch switches to **0: gray** and **0: none** by itself.

These two lists and the two in Training setup's **Advanced** are one setting: change one pair and the other follows. A model then trains on the channels it segments with.

## Inference parameters

The closed block of Segment's settings, under the channels.

Click **Inference parameters** to open it. While it is closed, a grey line under it sums up the values.

| Field | Default | What it does |
|---|---|---|
| **Preset** | Balanced | Fills the two thresholds and resets the size; see [The presets](#the-presets). |
| **Flow threshold** | 0.4 | The largest error allowed between an object's flows and the flows its shape would give. Higher keeps more objects, odd shapes included; lower keeps only clean ones. |
| **Cellprob threshold** | 0.0 | A pixel counts as inside an object when its cell probability is above this. Lower finds dim objects and widens outlines; higher drops faint objects. |
| **Diameter (px)** | Auto | The width of a typical object, in pixels; see [Diameter](#diameter). |
| **Dynamics iterations** | Auto | How many steps each pixel follows the flows. Auto is 200, scaled with the object size while Resample dynamics is ticked. Raise it when long or large objects break into pieces. |
| **Normalize** | ticked | Stretches each channel so its 1st percentile becomes 0 and its 99th becomes 1. One setting with **Normalize** in Training's Advanced: ticking one ticks the other. |
| **Resample dynamics** | ticked | Follows the flows at your slice's own pixel size, not at the resized one. Outlines are smoother; Segment is a little slower. One setting with **Rescale** in Training's Advanced: ticking one ticks the other. |
| **Invert image** | unticked | Swaps bright and dark first, for dark objects on a bright background. |

**Apply Inference Params** keeps the values and writes them to the log. Segment does not need it: it reads the fields each time.

The cell probability is a score, not a percentage: 0 means even odds. The field runs from -10 to 10. Steps of 0.5 or 1 change the masks visibly.

### The presets

A preset fills **Flow threshold** and **Cellprob threshold**. It also sets **Diameter (px)** to **Auto** and ticks **Normalize** and **Resample dynamics**.

| Preset | Flow threshold | Cellprob threshold |
|---|---|---|
| **Balanced** | 0.4 | 0.0 |
| **Conservative** | 0.7 | 0.2 |
| **Aggressive** | 0.2 | -0.2 |

Conservative raises Cellprob threshold, so fewer pixels count as inside. It also raises Flow threshold, which keeps more misshapen objects. Aggressive does the reverse on both. The two changes pull in opposite directions, so judge a preset on your own slices. **Custom** shows when your values match no preset.

### Diameter

How Cellpose matches your objects to its model's size.

At **Auto**, Cellpose assumes your objects are the size the model was trained on. That is 30 pixels across for cyto3, 17 for nuclei. For one of your round models, it is the mean width of the objects in its training pairs. Auto is not an estimate from your slice.

Set a number when your objects are much larger or smaller than that. Cellpose then resizes the slice so your number matches the model's size. A number below the real width cuts objects into pieces. One above it merges them, or misses small ones.

## Adjust or train again?

When to change a threshold, and when to curate more.

If the masks are mostly right but a little too eager or too shy, change the thresholds. If Cellpose misses whole kinds of objects, or draws structures no threshold removes, curate more slices and train a round. See [Train a round](step2_round_run.md).

## Everything here belongs to the run

What changes when you switch runs.

Each run keeps its own **Use** choice, external file, **Pretrained** pick, channels and inference fields. Switching runs swaps them for that run's own. A training config loaded from another run keeps none of that run's model paths; the log says so.

## Problems

What to check when Segment does not give what you expect.

### Segment makes no masks

**Use** is on **Round model** and this view has no round yet: pick **Auto (Recommended)**. Otherwise check **Channel to segment**. A model reading the wrong stain finds nothing.

### Objects are cut in pieces, or merged

**Diameter (px)** does not fit your objects. Cut in pieces: the number is below their real width, or Auto with objects much larger than the model's size. Merged: the number is too large. Set it to a typical width.

### Dim objects are missing

Lower **Cellprob threshold**, to -1 say, and press Segment again.

### A window says the segmentation failed

The model file could not be read, or the channels do not fit the patch. The window names the model and the channels. Diagnostics' **Log output** has the detail.

## Related

The guides around this block.

- [Quick Annotate](annotator_2d_quick_annotate.md): segment, fix and accept slices.
- [Training setup](step2_training_setup.md): where training starts, which is separate from this block.
- [Train a round](step2_round_run.md): make the round models Auto picks up.
- [Terms used in Step 3](step3_terms.md): flows, cell probability and the other words.
