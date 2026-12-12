# Training setup — where a round starts and how long it runs

<!-- quick card | mode -->
**Choose where a round starts**

> Each round either builds on the last round's model or starts again from the Starting model.

1. In Training, open **Mode** in **Training setup**.
2. **Continue from the last round (cumulative)**: each round fine-tunes the model the round before made.
3. **Start again from the starting model (from scratch)**: every round starts from **Starting model** again.
4. Both train on every pair of the view so far: earlier rounds' pairs and the new finalized ones.
5. The line under **Mode** says where the next round starts.

Tip: Lateral and axial each keep their own **Mode**. The first round starts from **Starting model**, unless New Run fixed it.

Related: [Mode](#mode) · [Starting model](#starting-model)
<!-- /quick -->

<!-- quick card | starting-model -->
**Start from a model or a file**

> Pick the weights that the first round, and every from-scratch round, start from.

1. Open **Starting model**: **cyto3** for cells, **nuclei** for nuclei.
2. **scratch** starts from random weights. It needs far more curated slices.
3. To start from a model of your own, press **Browse** beside **Start from a file (optional)…**.
4. A file wins over **Starting model**.
5. The line under **Mode** names the model the next round starts from.

Tip: Pick **scratch**, **cyto3**, **nuclei**, **cyto** or **CPx**. A round started from another name fails at once.

Related: [Starting model](#starting-model) · [Problems](#problems)
<!-- /quick -->

<!-- quick card | epochs-batch-size-device -->
**Set how long a round trains**

> Set how many passes over your pairs a round makes, and how many crops each learning step sees.

1. Set **Epochs**: 500 by default. In one epoch the model sees every pair once.
2. Set **Batch size**: 8 crops of 224 by 224 pixels per learning step.
3. Pick **GPU** under **Device**. **CPU** works, but far more slowly.
4. Press **Train** and watch **Loss curves**.
5. Loss still falling at the end? Raise **Epochs** next round.

Tip: Out of graphics card memory? Lower **Batch size**: 4, then 2.

Related: [Epochs, Batch size, Device](#epochs-batch-size-device) · [Read the loss curves](step2_round_run.md#loss-curves)
<!-- /quick -->

<!-- quick card | advanced -->
**Change the advanced settings**

> Most rounds need none of these. Change one at a time, then compare the loss curves.

1. Click **Advanced** under **Device** to open it.
2. **Learning rate**: 0.01. Lower it, to 0.001 say, when the loss jumps up and down.
3. **Weight decay**: 0.0001. It pulls every weight towards zero, so the model memorises less.
4. **Fewest objects per image**: 5. A pair with fewer objects is left out.
5. Leave **Normalize** and **Rescale** ticked. **Recompute flows** has no effect.

Tip: The two channel lists here are the same setting as those in **Model**.

Related: [Advanced](#advanced) · [How a round trains](#how-a-round-trains)
<!-- /quick -->

<!-- quick card | save-config-and-load-config -->
**Save or load the settings**

> Keep the settings in a file, to reuse them in another run or project.

1. Open **Advanced** and press **Save Config**.
2. The file picker opens in this run's folder. Name the file and save it.
3. Later, press **Load Config** and pick the file. The fields take its values.
4. A model path that belongs to another run is not loaded. The log says so.

Tip: Step 2 keeps your settings with the run anyway. A saved file is only for reuse.

Related: [Save Config and Load Config](#save-config-and-load-config) · [Advanced](#advanced)
<!-- /quick -->

<!-- quick card | history -->
**See past rounds**

> **History** shows every round of this run, lateral and axial, and how each was made.

1. Press **History** beside **Training setup**.
2. Each dot is a round. The top line counts the pairs; the bottom line follows the model.
3. A break in the bottom line: that round started again instead of continuing.
4. Hover a dot for its start, channels, pairs and epochs. Click it to show its rows below.
5. A click in the view you train also copies its epochs, mode and start here.

Tip: The other view's rounds only show. Switch **View** in Curation to copy one of them.

Related: [History](#history) · [Mode](#mode)
<!-- /quick -->

Training setup, the right column of Training, sets up the round that **Train** runs: where it starts, how long it runs and how it learns. The training words are defined in [Terms used in Step 3](step3_terms.md#training).

## How a round trains

What Cellpose does with your pairs when you press Train.

The line under the title reads "What the next Train writes, where it starts and how long it runs." Nothing here starts a round. Every field is read once, when you press **Train**; a change during a round changes nothing.

A round trains one model, for the view shown in Curation. XY slices train the lateral model. XZ and YZ slices are pooled, and train the axial model ([lateral and axial pairs](step3_terms.md#lateral-and-axial-pairs)). Its [training pairs](step3_terms.md#training-pair) are every pair of that view so far. That is the earlier rounds' pairs and the newly finalized ones, each slice once.

Each [epoch](step3_terms.md#epoch), the model sees every pair once, as one random 224 × 224 pixel crop. Each crop is turned, flipped and resized at random first. **Batch size** crops make one learning step.

Cellpose works out the target flows from your masks once, before the first epoch. The [loss](step3_terms.md#loss) adds the flows' error to the cell-probability error. Training steps with [SGD](step3_terms.md#sgd-or-adamw), momentum 0.9; Step 2 has no AdamW choice.

The [learning rate](step3_terms.md#learning-rate) ramps up from 0 over the first 10 epochs, then holds. Near the end it decays:

| Epochs | The last epochs |
|---|---|
| 100 or fewer | No decay: the rate holds to the end. |
| 101 to 300 | Over the last 50 epochs it halves every 5 epochs, ten times. |
| Over 300 (the default, 500) | Over the last 100 epochs it halves every 10 epochs, ten times. |

No pairs are held back to score the model, so a round has no validation loss. The loss curves show the training loss only. Model Refinement, in Step 3, holds back a share.

Note: The terms guide gives Model Refinement's defaults (100 epochs, batch 16, weight decay 0.00001). Step 2's are on this page.

## Writes

Which model file the next Train makes.

"Writes:" names the model file the next round will make, with its round number: `Cell_lateral_round_03 · round 3`, say. Rounds are numbered as on disk, so a run's first round is `round_00`. The other view shows in grey, for example "axial: not in this round", because a round trains one view.

## Mode

Which weights each round starts from.

Both modes train on the same pairs: every pair of the view so far. They differ only in the starting weights.

| Mode | What it means |
|---|---|
| "Continue from the last round (cumulative)" | Each round fine-tunes the model the round before made, so it keeps what it learned and settles faster. The usual choice, and the default. |
| "Start again from the starting model (from scratch)" | Each round starts again from **Starting model**, or from its file, instead of the round before. Useful for a clean retraining when the last model drifted. |

Starting again does not mean fewer pairs. A line under **Mode** says what will happen.

In the first mode it reads, for example, "Starts from Cell_lateral_round_02 — round 2’s lateral model." In the second, "Starts from cyto3 again, every round. Earlier rounds’ pairs are still used." That line is amber, because it overrides the usual chaining.

Lateral and axial each keep their own **Mode**. The first round of a view starts from **Starting model**, whichever mode is set, unless the run's New Run settings fixed it.

## Starting model

The model a round starts from when it does not continue.

"Starting model" is used for the first round of a view, and for every round of the from-scratch mode. A note under the file row repeats that. When a round continues from the last one, the model and file are greyed, and a line says why. The small grey word under its name is Cellpose's own name for the setting.

- **scratch** starts from random weights, so everything is learned from your pairs. It needs far more curated slices than a fine-tune.
- **cyto3**, **nuclei**, **cyto** and **CPx** fine-tune that Cellpose model.
- **Start from a file (optional)…** with **Browse** starts from a model file instead: another run's round model, or a Step 3 model. A file wins over the name; it is not the same as scratch.

Warning: Training starts only from **scratch**, **cyto3**, **nuclei**, **cyto** or **CPx**. The list holds more names, but a round started from one of them fails at once.

A new run can fix where its first round starts, in the Create New Training Run window: a Cellpose built-in, a run model, a Step 3 refined model or a file. **Starting model** is then not used for that first round, and the line under **Mode** says so.

This choice is for training only. **Use**, in Curation's **Model** block, picks what Segment uses; the two are separate.

## Epochs, Batch size, Device

How long a round runs, and on what.

- **Epochs**: how many passes over every pair; 500 by default (Cellpose's own default is 2000). More lets the model learn finer detail. On a small set it ends up memorising your slices instead.
- **Batch size**: how many crops make one learning step; 8 by default, as in Cellpose. A larger batch takes fewer steps per epoch and needs more graphics card memory.
- **Device**: **GPU** (the default) or **CPU**. Training on the CPU is many times slower. Diagnostics' **System** line says whether a graphics card was found.

A crop is always 224 × 224 pixels, so the size of your slices hardly changes the memory a round needs.

## Advanced

The rarely changed settings of Cellpose's training.

**Advanced** is a closed block under **Device**; a grey line sums up its values. Each setting shows a plain name, with Cellpose's own name in small grey letters under it.

| Setting | Default | What it does |
|---|---|---|
| **Learning rate** | 0.01 | The size of each learning step, at its peak. 0.01 suits SGD; Cellpose's own default, 0.005, is for AdamW. Lower it when the loss jumps up and down. |
| **Weight decay** | 0.0001 | A pull of every weight towards zero at each step ([weight decay](step3_terms.md#weight-decay)), so the model fits a small set less closely. Cellpose's own default, and Model Refinement's, is 0.00001. |
| **Fewest objects per image** | 5 | As Cellpose's default. A pair with fewer objects is left out of the round; the log counts them. |
| **Channel to segment**, **Helper channel** | 2: green, 1: red | The same setting as in **Model**: change one pair and the other follows. |
| **Normalize** | ticked | Stretches each channel of each pair so its 1st percentile becomes 0 and its 99th becomes 1. It is one setting with **Normalize** in Model's Inference parameters: ticking one ticks the other. |
| **Rescale** | ticked | Resizes each pair so its objects match the starting model's size (30 pixels for cell models, 17 for nuclei), then by a random 0.75 to 1.25. Unticked, no size match; the random factor spans 0.5 to 1.5. It is one setting with **Resample dynamics** in Model's Inference parameters: ticking one ticks the other. |
| **Recompute flows** | ticked | No effect in Step 2. |

The note under the ticks reads "An image with fewer objects than this is left out of training." for "Fewest objects per image". The one under "Recompute flows" reads "Recompute flows: no effect in Step 2; the flows are always worked out once, before training." "Helper channel" and "Channel to segment" are the Model block's two lists.

Because the two **Normalize** ticks are one setting, the model sees one brightness scale in training and in Segment.

## Save Config and Load Config

Keep your settings in a file, to reuse them.

**Save Config** writes the settings to a file you name; the picker opens in this run's folder. **Load Config** reads one back: the training fields, the Model block's inference fields and **Pretrained** take its values. A model path in the file from another run of this project is dropped. The log says so.

Step 2 keeps your settings with the run by itself. They come back when you open the project or switch runs. A config file is only for reuse elsewhere.

## History

Every round of this run, and how it was made.

**History**, beside the title, opens the Training History window. It stays open beside the panel. It has one part for lateral and one for axial.

In each part, every round is a dot on two lines. The top line is the pairs, which only ever grow. The bottom line is the model; it breaks where a round started again instead of continuing.

Hover a dot for its round, its start, channels, pair count, epochs and finish time. Under the lines, each part shows one round as rows: at first its latest round, then the one you click, its dot ringed. The rows give how it started, its channels, pairs, epochs, finish time (your computer's time), duration, Cellpose version, weights file and manifest file. **Copy path** puts the manifest file's full path on the clipboard. A fact the round did not record reads "not recorded".

A click on a round of the view you train also copies its settings here. Its epochs, **Mode** and start fill Training setup; press **Train** to repeat that recipe. A click in the other view's part only shows its details. **Refresh** reads the rounds again; **Close** closes the window.

## While a round trains

What the column does during a round.

An amber line heads the section: "Round 3 (lateral) is training — the staged list and the setup are read-only until it finishes." Every field here is greyed until the round ends or you press **Cancel**. What else locks is in [Train a round](step2_round_run.md#while-a-round-trains).

## What a round writes

Where the new model and its records go.

Each round writes a folder `artifacts/step2/runs/<run>/<view>/round_NN/model/` in the project, `<view>` being lateral or axial. It holds:

- the model file named on the **Writes** line;
- its training loss, one value per epoch (`_train_loss.npy`);
- the settings Cellpose used (`_training_config.json`);
- `manifest.json`, how the round was made: its start, settings, pairs, times and versions. History reads it.

## Messages

The lines this column can show, and what they mean.

"The last round’s model is missing — starts from cyto3 instead." The model file of the round before is gone, so the next round starts from **Starting model**. Its pairs are still used.

"The run’s setup fixes where the first round starts (pretrained) — the starting model and file are not used. Create a new run to change it." The run was made with its first start chosen in New Run.

With a Cellpose built-in, a run model, a Step 3 refined model or a file, round 0 starts from it. Only a Scratch run reads **Starting model** for round 0.

"Not used this round — the line above says where it starts." Under **Starting model**, when the round continues from the last one.

"That file was not found — the starting model is used instead." The path in **Start from a file (optional)…** is not a file.

## Problems

What to do when a round does not go as expected.

### A round fails at once with Unknown base_model

**Starting model** holds a name training cannot start from. Pick **scratch**, **cyto3**, **nuclei**, **cyto** or **CPx**, or start from a file.

### Training stops with CUDA out of memory

The graphics card ran out of memory. Lower **Batch size** (4, then 2) and train again.

### The loss jumps up and down

The steps are too large. Lower **Learning rate**, to 0.001 say, and train again.

### The loss is flat from the first epochs

The first 10 epochs warm up from a learning rate of 0, so judge after them. Still flat: check **Channel to segment** and **Helper channel**.

### Fewer pairs trained than finalized

Pairs with fewer objects than **Fewest objects per image** were left out; the log names how many. Lower it, or curate those slices more fully.

## Related

The guides around this column.

- [Train a round](step2_round_run.md): the staged list, Train, Cancel and the loss curves.
- [Model](step2_model.md): what Segment uses, which is separate from where training starts.
- [Terms used in Step 3](step3_terms.md#training): epoch, batch, learning rate and the other training words.
- [Training Configuration](step3_model_refinement_training_config.md): Step 3's training, for comparison.
