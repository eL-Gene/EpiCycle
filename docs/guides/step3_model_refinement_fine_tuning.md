# Fine-Tuning

<!-- quick card | choosing-what-to-train -->
**Train on your curated patches**

> Teach the models from your corrected objects (cells, nuclei, whatever you segmented), so their next predictions need less fixing.

1. In Curation, press **Finalize Labels** on each finished patch. It then shows in **Patch Selection**.
2. Tick them and press **Extract Training Pairs**: 2D slices of the image, each with its objects.
3. Under **Fine-Tuning**, pick the **Mode**: lateral (top-down), axial (side) or Both.
4. **Init** picks the model training starts from. The line under **Mode** names it and the new model.
5. Press **Start Training**. When the line under the bar starts with Complete, read **Model Output**.

Tip: **Cancel** stops it within ten epochs, passes over all the slices. Train one view and the other keeps its model.

![Tick, extract, pick Both, press Start Training.](media/mr-train-both.gif 'rec:cddf4188')

Related: [Read the result](#when-training-finishes) · [Accept and finalize](step3_curation_curate.md#accept-and-finalize) · [What a run is](step3_session.md)
<!-- /quick -->

<!-- quick card | when-training-finishes -->
**Read the result and use it**

> Predict your other patches with the new model, so they start closer to right.

1. **Model Output** lists what it trained on, its start model, loss, time and folder.
2. Loss: how far the model's output is from your objects; lower is better. Validation loss uses held-back slices.
3. Validation rising while train falls means it memorised your slices: raise **Weight decay**.
4. Press **Use for Re-Prediction**: it becomes this run's model, sets the channel drop-downs, opens Predict + Reconstruct.
5. Tick patches, press **Predict Selected**, then **Reconstruct Selected**. Protected patches are skipped.

Tip: In a later session: **View Refined Models…**, pick it, **Use for re-prediction**. To compare, make a **New Run**.

![Pick the refined model, Use for re-prediction: the next prediction uses it.](media/mr-use-refined.gif 'rec:192f91d4')

Related: [Train on your curated patches](#choosing-what-to-train) · [Patches](step3_predict_reconstruct_patch_state.md#the-buttons)
<!-- /quick -->

Train a new model on the objects you finalized, then use it to predict. The line under the **Fine-Tuning** title reads "Which models to train and where they start from."

The training words used here are defined in [Terms used in Step 3](step3_terms.md#training).

## Choosing what to train

Pick which model trains, where it starts and its name.

- **Mode** picks the model. **Fine-tune Lateral** trains the top-down (XY) model, **Fine-tune Axial** the side (XZ, YZ) one, **Fine-tune Both** both. Both trains the lateral model first, then the axial one, and saves them under one name.
- A one-sentence hint under **Mode** says what will happen. With **Fine-tune Both** it reads "Starts from the HITL model (lateral) and cyto3 (axial). Saves as refined_03 — one name for both models."
- With one model the hint reads "Starts from the HITL model (lateral). Saves as refined_03." The HITL model is the model trained in Step 2.
- **Init** picks where training starts. **Trained on your 2D slices** starts from the Step 2 model. The others start from an earlier refined model, a Cellpose model, a model file, or nothing (**From scratch**).
- The **Source**, **Pretrained** or **Import** row that fits appears under **Init**. With **Fine-tune Both**, each has an **Axial** row too, so the two models can start from different places.
- **Model name** is optional. Left empty, the bundle is named `refined_NN`: the next free two-digit number in this run's models folder. Type your own name to keep a domain model apart, for example `wound_membrane`. A name already taken in this run is refused.

## Before you click

What must be in place before training can start.

1. Training pairs extracted for at least one view, in **Patch Selection**. The line under each row, and the Will-train-on line under the list, say what is ready.
2. The two channel drop-downs set, under **Advanced Parameters** in **Training Configuration**. The default `[2, 1]` segments the file's second channel, helped by its first. By EpiCycle's convention that is the membrane, helped by the nuclei.

If nothing is extracted yet, **Start Training** does not run, and the line under the bar says why:

"Nothing to train on yet — finalize a patch in Curation, then extract its pairs."

When it can run, that line reads like this: "Ready · both models · 4,480 pairs". Other refusals are written there too, in amber:

"Busy — finish the current operation before training."

"The name refined_03 is taken in this run — change Model name."

"No source for lateral: it would start from scratch — pick a Source or choose From scratch."

## What happens when you click Start Training

How a run reads your pairs and trains, step by step.

The bar steps through the epochs, and the fields lock. An amber line at the top of the section says what is locked. **Cancel** next to the button turns live. The button keeps the name **Start Training**.

For each model in turn, the run:

1. Reads every training pair of that view into memory, from every patch that has pairs.
2. Splits them into training and validation, afresh, by **Train / Validation Split** under **Extraction Settings**.
3. Starts Cellpose's training with the channels, **Init** and numbers of **Training Configuration**, as they were at the click.
4. Works out each mask's flows once, then trains for **Epochs** epochs on random 224 × 224 crops.
5. Saves the weights in the bundle folder `models/<name>/`, in this run's `refinement` folder under `artifacts/step3/`.

With **Fine-tune Both**, the lateral model trains first and the axial one follows on its own. The bar names the pass and the epoch (`lateral 20 / 100`). It moves at the epochs Cellpose reports: 5 and every 10th. The line under the bar names the pass that runs:

"Training lateral… (loss 0.52, val 0.58) [0:41 | 5:02] · axial next"

## Watching the loss plot

How far the output is from targets made from your objects.

For each pixel, Cellpose predicts two [flow](step3_terms.md#flows) components and a cell-probability score. Targets for both are made from your objects. The [loss](step3_terms.md#loss) adds the flows' error to the cell-probability error; its formula is in Terms. Lower is better. It never compares outlines directly.

The [validation loss](step3_terms.md#validation-loss) is the same measure on the held-back pairs, which the model never learns from.

**Loss curves**, below the status line, plots the live run; click its title to open it. The training loss is a solid line, the validation loss a dashed one of the same colour. Cellpose reports the loss only at epoch 0, epoch 5 and every 10th epoch, so both lines are points joined.

Each training point is the mean over the crops seen since the previous point. Each validation point is one pass over every held-back pair. Those pairs are cropped the same way every time, so their points compare within a run. With no validation pairs the dashed line is not drawn.

The first 10 epochs warm up from a learning rate of 0, so the first points move little. In epoch 0 the rate is 0, so the epoch-0 point is the starting model's loss.

| What you see | What it means | What to do |
|---|---|---|
| Both lines fall steadily | The model is still learning. | Let it finish. |
| Both lines flatten early | The model has learned what these pairs hold. | Set fewer **Epochs** next time. |
| Training falls, validation climbs | The model is memorising its training pairs (overfitting). | Lower **Epochs**, or raise **Weight decay** (to 0.0001, say), and train again. |
| The loss jumps up and down | The steps are too large. | **Cancel**, lower **Learning rate**, and train again. |
| Flat over the whole run | The model is not learning, usually from the wrong channels. | Check the two channel drop-downs. |

Before a run, the plot says:

"Loss curves appear here while it trains — train and validation, one pair per model."

## Cancelling

Stop a run that has gone wrong.

Click **Cancel** next to **Start Training** at any time. The run checks for a cancel each time Cellpose reports a loss, so it stops within ten epochs.

A cancel keeps no model from the pass it stops; with **Fine-tune Both**, a finished lateral pass stays. **View Refined Models…** lists that bundle, with its lateral model only.

A cancel is not a rollback: the pass that was running leaves its weights folder in the bundle. Delete that folder if you do not want it.

## When training finishes

The status line and **Model Output** show the result.

The line reads, for example, "Complete: refined_03 · both models (lateral 0.41, axial 0.38) [24:10]". Each number is that model's mean training loss over its last epoch. The plot's last point may differ: it averages the epochs since the previous report. If a pass fails, the line turns red and names it:

"Training failed in the lateral pass at epoch 412: CUDA out of memory. Details in Diagnostics."

**Model Output** shows the result summary: "The model this run just trained." It lists what the model trained on and where it started from. Then come each model's loss, how long it took and its folder. The loss there is the last epoch's training loss and the last validation point.

These losses are not an accuracy score; to compare models, see [The iteration loop](#the-iteration-loop). Before anything is trained, **Model Output** says "No model trained in this run yet." Two buttons sit under it.

### Use for Re-Prediction

Makes the new model this run's model for the next prediction. After a Both run that is both models; otherwise the one you trained. It also sets the two channel drop-downs in **Settings** to the channels it was trained on. Then Predict + Reconstruct opens.

There, tick the patches, press **Predict Selected**, then **Reconstruct Selected** to rebuild their 3D objects. Their predictions are replaced. Accepted and finalized patches are protected and skipped, so your curated objects stay. A view you did not train keeps its model.

### View Refined Models…

Opens the list of this run's refined models, with the Step 2 models beside them. Pick one for prediction, or as the start of the next round.

To try a model without touching this run's patches, make a **New Run** in Predict + Reconstruct. Pick the model there. The sentence under the buttons says so: "To try it on the curated patches without touching them, make a New Run in Predict + Reconstruct and pick refined_03 there."

## The iteration loop

Refine, predict, curate, and refine again.

Each round feeds the next:

1. Finalize the curated patches in Curation.
2. Extract their training pairs in **Patch Selection**.
3. Train here.
4. Press **Use for Re-Prediction**, then predict and reconstruct more patches.
5. Curate those, finalize them, and start again.

EpiCycle computes no accuracy score, such as average precision against your objects. The loss is not one either: a lower loss on another split does not prove a better model. To compare two models, predict the same patches, unseen by both, in two runs. Then compare how much each needs fixing.

There is no fixed number of rounds. A rule of thumb, not a measured one: stop when a round no longer cuts your edits per patch.

## Problems

What to check when training fails or the model is no better.

### Training crashes with `CUDA out of memory`

Lower **Batch size** in **Training Configuration** (8, then 4). Cellpose trains on 224 × 224 crops, so graphics-card memory depends on the batch size. Once there are more pairs than the batch, their number and size do not change it. More pairs cost ordinary memory instead, since every pair is loaded at the start.

### Trained model is worse than the starting model

Judge it on patches neither model trained on, not on the loss. Then check:

- Too few training pairs. Under 100 lateral pairs the panel already warns; finalize and extract more patches.
- Too many epochs. The model memorised its pairs; lower **Epochs** and train again.
- Wrong channels. Check that the two channel drop-downs match your stains.
- Errors in the curation. If your finalized objects are consistently too small or merged, the model learned that. Fix them in Curation and train again.
- Shrinking objects over rounds. **Remove boundaries** shaves 1 pixel off every object at each extraction; see [Patch Selection](step3_model_refinement_patch_selection.md#mask-cleaning).

### Loss plot stays flat from epoch 1

The model is not learning. The usual cause: the channel drop-downs do not match your data. For example, **Channel to segment** reads the nuclear stain while you train a cell model. Cancel, fix the channels in **Training Configuration**, and start again. The first 10 epochs warm up from a learning rate of 0, so judge after them.

## Related

The other Model Refinement guides, and where models predict.

- [Patch Selection](step3_model_refinement_patch_selection.md): the finalized patches, and the training pairs extracted from them.
- [Training Configuration](step3_model_refinement_training_config.md): the knobs that govern how training runs.
- [Patches](step3_predict_reconstruct_patch_state.md): predict and reconstruct with the new model.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
