# Training Configuration

<!-- quick card | preset -->
**Set the round's size**

> Pick how long and how fast the model learns from your objects (cells, nuclei, whatever you segmented). The defaults suit a first round.

1. Pick a **Preset**. The line under it says what it sets.
2. Press **Apply**: it fills **Epochs**, **Learning rate**, **Batch size** and the Advanced values, over what was there.
3. Pick **quick** to check that new curated objects helped, or **thorough** for a final model.
4. Pick **finetune** to keep more of the starting model: smaller steps, more epochs.
5. Press **Save Config** to keep your numbers for this workspace. **Load Config** brings them back.

Tip: A preset never picks where training starts. That is **Init**, in **Fine-Tuning**.

Related: [Preset](#preset) · [Save Config](#save-config--load-config) · [Fine-Tuning](step3_model_refinement_fine_tuning.md)
<!-- /quick -->

<!-- quick card | epochs -->
**Read the loss, then adjust**

> After a round, open **Loss curves** under **Start Training**. Then change one number at a time.

1. Train loss still falling at the last epoch? Raise **Epochs**.
2. Validation loss (the loss on the slices kept out of training) climbing while train loss falls? The model memorised your slices.
   Lower **Epochs** or raise **Weight decay** (it holds the model back from memorising).
3. Loss jumping up and down? Lower **Learning rate**, to 0.001 say.
4. Out of graphics card memory? Lower **Batch size**: 8, then 4.
5. Loss flat from the first epoch? Check **Channel to segment** in **Advanced Parameters**.

Tip: Leave the rest of **Advanced Parameters** at the defaults.

Related: [Epochs](#epochs) · [Learning rate](#learning-rate) · [Advanced Parameters](#the-other-advanced-parameters)
<!-- /quick -->

<!-- quick card | mode-in-fine-tuning -->
**Pick the models to train**

> Prediction uses two models: lateral for top-down slices, axial for side slices. **Mode**, in the **Fine-Tuning** column, picks which ones train.

1. Open **Mode**, at the top of **Fine-Tuning**.
2. **Fine-tune Lateral** trains the top-down (XY) model only.
3. **Fine-tune Axial** trains the side (XZ, YZ) model only.
4. **Fine-tune Both** trains lateral, then axial, and saves both under one name.
5. The line under **Mode** says where each model starts and the name it is saved as.

Tip: **Fine-tune Both** takes about twice as long. Train one view and the other keeps its current model.

Related: [Mode](#mode-in-fine-tuning) · [Init](#init-in-fine-tuning) · [Fine-Tuning](step3_model_refinement_fine_tuning.md)
<!-- /quick -->

How the model learns from your training pairs: how long, how fast, and from which channels. Every value is read once, when you press **Start Training**; editing a field during a run changes nothing. The training words used here are defined in [Terms used in Step 3](step3_terms.md#training).

## Mode (in Fine-Tuning)

Which of the two models trains.

The **Mode** drop-down sits at the top of **Fine-Tuning**:

| Choice | What it trains |
|---|---|
| **Fine-tune Lateral** | The model for top-down (XY) planes only |
| **Fine-tune Axial** | The model for side (XZ and YZ) planes only |
| **Fine-tune Both** | The lateral model, then the axial one, saved in one bundle |

Train both unless one view already predicts well. Side planes look different from top-down ones, so each model learns from its own planes ([lateral and axial pairs](step3_terms.md#lateral-and-axial-pairs)). The hint under **Mode** says where each model starts and the name it is saved as.

## Preset

A preset fills the main numbers in one go.

The line under **Training Configuration** reads "Use a preset or set the numbers yourself." Pick a **Preset** and press **Apply**.

Apply overwrites **Epochs**, **Learning rate**, **Batch size**, **Weight decay** and **Momentum**. It also ticks **Normalize input**, **Rescale to training diameter** and **Use SGD (instead of AdamW)**. Press **Save Config** first to keep your own numbers. A preset never picks where training starts; that is **Init**.

The line under the **Preset** drop-down says what each preset sets:

| Preset | What it sets |
|---|---|
| default | "100 epochs, learning rate 0.01, batch 16. The numbers the panel opens with; a safe pick when no other preset fits." |
| quick | "100 epochs, learning rate 0.01, batch 32. Half the weight updates of default, so it is faster and learns less: a check before a long run." |
| thorough | "1000 epochs, learning rate 0.01, batch 16. A long run for a final model; it is slow, so use it sparingly." |
| finetune | "500 epochs, learning rate 0.001 (ten times lower). Small steps keep what the starting model already knows; pair it with an Init that starts from a trained model." |
| Dense tissue | "750 epochs, batch 8. A smaller batch needs less memory on crowded slices; Min train masks stays 0, so every pair trains." |
| Stratified epithelia | "500 epochs, learning rate 0.01, channels green (segment) and red (helper). Changes nothing if you have not moved the channel defaults." |

These numbers are EpiCycle's working defaults, not Cellpose's. Cellpose 3.1's own training window uses learning rate 0.1 for 100 epochs.

What three of the presets change in practice:

- **quick** sees the same crops in half the weight updates of batch 16. It is a little faster and learns less: a check, not a model.
- **Dense tissue** sets **Min train masks** to 0, already the panel's default. Only a value you raised changes.
- **Stratified epithelia** sets the channel defaults the panel already opens with.

## Channels (in Advanced Parameters)

Which channels of each training pair the model reads.

**Channel to segment** is the stain whose objects the model outlines. For a cell model that is the membrane or cytoplasm stain; for a nuclei model, the nuclear stain (DAPI, Hoechst). **Helper channel** is optional. For a cell model it is usually the nuclear stain, which helps tell touching cells apart. A nuclei model needs none: pick `0: none`.

The numbers are Cellpose's channel codes, counted from 1 by position in the file. `1: red` is the file's first channel, `2: green` its second, `3: blue` its third. The colour names say nothing about the stain. `0: gray` averages every channel into one picture.

The default is `2: green` to segment and `1: red` as the helper. By EpiCycle's convention that is the membrane (the second channel), helped by the nuclei (the first). For one-channel data, pick `0: gray` and `0: none`.

Train with the channels you will predict with. **Use for Re-Prediction** copies them to the channel drop-downs in **Settings**.

## The other Advanced Parameters

The rarely changed knobs of Cellpose's training.

**Advanced Parameters** is a folded block under **Batch size**; click its title to open it. Besides the two channel drop-downs it holds:

| Control | Default | What it does |
|---|---|---|
| **Weight decay** | 0.00001 | The pull of every weight towards zero ([weight decay](step3_terms.md#weight-decay)). With SGD it is added to the gradient; with AdamW it shrinks the weights directly. Raise it (to 0.0001, say) when the validation loss climbs while the training loss falls. |
| **Momentum** | 0.9 | See [momentum](step3_terms.md#momentum). Used only while **Use SGD (instead of AdamW)** is ticked. 0.9 is Cellpose's default. |
| **Min train masks** | 0 | Leaves out training pairs with fewer objects than this, counted on the cleaned masks. 0 keeps every pair; Cellpose's own default is 5. Validation pairs are never left out. |
| **Seed** | 0 | Changes nothing you can see in Cellpose 3.1. Cellpose resets its random numbers to the epoch number at every epoch, so crops, flips and turns repeat anyway. Runs still differ: the train / validation split is drawn afresh. Seed also does not set the starting weights of **From scratch**. |
| **Normalize input** | ticked | Stretches each channel of each pair so its 1st percentile becomes 0 and its 99th becomes 1. Match it to **Even out brightness** in Predict + Reconstruct's **Settings**. The model then sees one scale in training and prediction. |
| **Rescale to training diameter** | ticked | Resizes each pair so its objects' median diameter matches the model's reference: 30 pixels for cell models, 17 for nuclei. A trained model keeps its starting value. A random factor of 0.75 to 1.25 goes on top. Unticked: no size match; the factor spans 0.5 to 1.5. Leave it ticked: prediction with a **Typical cell width** resizes to that reference. |
| **Use SGD (instead of AdamW)** | ticked | Ticked, SGD; unticked, AdamW ([SGD or AdamW](step3_terms.md#sgd-or-adamw)). The default learning rate, 0.01, was set for SGD. For AdamW, Cellpose's training function defaults to 0.005; its window recommends 0.001. |
| **Recompute flows** | unticked | Has no effect in this version. Cellpose works out each mask's flows once, before the first epoch, ticked or not. It then turns and flips them with each crop. |
| **Device** | **GPU** | **GPU** or **CPU**. Training on the CPU is much slower; use it only on a computer without a suitable graphics card. |

## Init (in Fine-Tuning)

Where training starts: which weights the model begins with.

**Init** sits under **Mode** in **Fine-Tuning** and offers five choices:

| Choice | When to use it |
|---|---|
| **Trained on your 2D slices** | Start from a model your Step 2 rounds produced; **Source** picks which. The usual first refinement. |
| **Refined on your 3D patches** | Start from a model you refined earlier; **Source** lists them. Use it to pick up where the last round left off. |
| **Built-in Cellpose** | Start from one of Cellpose's general models (cyto3, nuclei and others), picked in **Pretrained**. With none picked, cyto3 is used. The model already knows what cells look like; training adapts it to your tissue. |
| **A model file** | Start from a Cellpose model file on disk; **Browse…** to it. |
| **From scratch** | Start from random weights, so everything is learned from your pairs. That needs far more curated data than a refinement. Starting from scratch by accident is refused: pick a **Source**, or choose **From scratch** on purpose. |

With **Fine-tune Both** each choice has an **Axial** row of its own. The two models can then start from different places. See [Init and starting model](step3_terms.md#init-and-starting-model).

## Epochs

How many times the model sees every training pair.

**Epochs** sets how many [epochs](step3_terms.md#epoch) training runs. In each, every training pair enters once, as one random 224 × 224 crop, turned, flipped and resized.

The default, 100, is a working default for refining a model that already knows cells. Cellpose's training function defaults to 2000 epochs, which suits training from scratch.

Read the loss curves under **Start Training**. If the training loss still falls at the last epoch, raise **Epochs**. If both curves flatten early, set fewer epochs next time. A cancel keeps no model from the pass it stops; with **Fine-tune Both**, a finished lateral pass stays.

Too many epochs on a small training set lets the model memorise it. The validation loss then rises while the training loss falls.

## Learning rate

The size of each weight update, and how it changes in a run.

**Learning rate** is the peak [learning rate](step3_terms.md#learning-rate). It ramps up from 0 over the first 10 epochs, then holds until the last epochs. There the schedule depends on **Epochs**:

| Epochs | The last epochs |
|---|---|
| 100 or fewer | No decay: the rate holds to the end. |
| 101 to 300 | Over the last 50 epochs the rate halves every 5 epochs, ten times. |
| Over 300 | Over the last 100 epochs the rate halves every 10 epochs, ten times. |

Ten halvings end at about a thousandth of the peak. So **thorough**, **finetune** and the two tissue presets end with that decay; **default** and **quick** never decay.

The default 0.01 and **finetune**'s 0.001 are working defaults. A smaller rate moves a starting model less at each step, so it keeps more of what that model knew. Lower the rate when the loss jumps up and down.

## Batch size

How many crops go into one weight update.

**Batch size** counts crops, one per training pair, not whole slices ([batch size](step3_terms.md#batch-size)). With 800 training pairs and batch 16, an epoch makes 50 weight updates. Batch 32 halves that, so the same **Epochs** take half as many steps.

Graphics-card memory grows with the batch size. The size of your planes hardly matters, since each is cropped to 224 × 224. On `CUDA out of memory`, lower **Batch size**: 8, then 4.

## Train / val split

How some pairs are held back to measure the model.

The split's controls are under **Extraction Settings** in **Patch Selection**: **Train fraction**, **Chunk size** and **Keep neighbouring slices together**. The split is drawn when you press **Start Training**, afresh on every run. Two runs on the same pairs therefore hold back different planes. Their validation losses are not strictly comparable.

**Train fraction** 0.8 trains on about 80 % of the pairs and holds back the rest. The held-back pairs give the [validation loss](step3_terms.md#validation-loss); the model never learns from them.

Starting from a model refined on these patches, the validation loss reads low: many held-back planes trained the starting model.

### Keep neighbouring slices together

Neighbouring planes of a patch are near copies: the same cells, one voxel apart. If plane 200 trains and plane 201 validates, the model has in effect seen its validation data. The validation loss then reads too low.

Ticked (the default), the pairs are cut into chunks of **Chunk size** consecutive pairs, 10 by default. Each whole chunk goes to training or to validation. Most validation planes then sit several planes from any training plane; only a chunk's two ends touch one.

The chunks run along one list of every patch's pairs. Patches come in name order. Within a patch, lateral planes run by Z; axial planes run XZ first, then YZ. A chunk can straddle two patches, which does no harm.

Axial pairs mix XZ and YZ planes, which cross each other, so the axial validation loss reads somewhat low.

Validation is held out by chunks of planes, not by patch. The validation loss measures unseen planes of tissue the model trained on, not a new patch. To test on new tissue, predict a patch you did not extract, in a **New Run**.

### Worked example: two patches, lateral only

Patch A gives 50 lateral pairs, Z 10 to 59, with no plane skipped. Patch B gives 40, Z 8 to 47. **Fine-tune Lateral** lists A's 50 pairs, then B's 40: 90 in all.

With **Chunk size** 10 that makes 9 chunks. **Train fraction** 0.8 gives round(9 × 0.8) = 7 training chunks and 2 for validation. Say chance picks chunks 4 and 6 for validation:

| List positions | Chunk | Goes to | Planes |
|---|---|---|---|
| 0 to 9 | 0 | training | A, Z 10 to 19 |
| 10 to 19 | 1 | training | A, Z 20 to 29 |
| 20 to 29 | 2 | training | A, Z 30 to 39 |
| 30 to 39 | 3 | training | A, Z 40 to 49 |
| 40 to 49 | 4 | validation | A, Z 50 to 59 |
| 50 to 59 | 5 | training | B, Z 8 to 17 |
| 60 to 69 | 6 | validation | B, Z 18 to 27 |
| 70 to 79 | 7 | training | B, Z 28 to 37 |
| 80 to 89 | 8 | training | B, Z 38 to 47 |

That is 70 training pairs (40 from A, 30 from B) and 20 for validation (10 from each). A's validation chunk touches training only at Z 49; patch A has no pair above Z 59. B's chunk touches training at Z 17 and Z 28.

### Fine-tune Both: two splits

With **Fine-tune Both**, each pass draws its own split over its own pairs, lateral first. The two splits are unrelated, so a region held back from the lateral model may train the axial one. That leaks nothing: each model learns only from its own view's pairs.

### With the tick off

Unticked, each pair goes to training or validation on its own, at random. Neighbouring planes then land on both sides, and the validation loss reads too low. Keep it ticked.

## Model name

The name the new bundle is saved under.

**Model name** is optional. Left empty, the field reads "refined_NN if empty". The bundle then takes the next free two-digit number in this run's models folder: `refined_01`, `refined_02` and so on.

Type your own name to keep a domain model apart, for example `wound_membrane`. It is used as typed, and a name already taken in this run is refused. With **Fine-tune Both** one name covers both models.

## Save Config / Load Config

Keep your training numbers from one session to the next.

**Save Config** writes the current settings to `artifacts/step3/refinement/refinement_config.json` in your workspace. There is one saved config per workspace, shared by every run. **Load Config** brings them back. A project that saved its config before that folder existed kept it loose in the workspace folder. That older file is still read, and left where it is.

## Problems

What to do when training does not go as expected.

### Apply changed my numbers

**Apply** overwrites the main numbers and three ticks with the preset's. **Load Config** brings back the settings you last saved with **Save Config**.

### Training stops with `CUDA out of memory`

The graphics card ran out of memory. Lower **Batch size** (8, then 4) and train again. Once there are more pairs than the batch, fewer pairs would not help: each batch holds the same crops.

### Validation loss climbs while train loss falls

The model is memorising its training pairs. Lower **Epochs**, or raise **Weight decay** (to 0.0001, say).

### The loss jumps up and down

The steps are too large for this data. Lower **Learning rate**, to 0.001 say, and train again.

### The loss is flat from the first epoch

The model probably reads the wrong channel. Check **Channel to segment** and **Helper channel** under **Advanced Parameters**.

## Related

The other two Model Refinement guides.

- [Fine-Tuning](step3_model_refinement_fine_tuning.md): once these settings are set, press **Start Training** there.
- [Patch Selection](step3_model_refinement_patch_selection.md): the patches whose training pairs this round trains on.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
