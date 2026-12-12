# Model

<!-- quick card | the-picker-change -->
**Pick the two models**

> The models find your objects (cells, nuclei, whatever you segmented), so they decide how much fixing comes later.

1. Under Model, two grey lines name the top-down (XY) model, lat, and the side (XZ, YZ) model, ax.
2. Press **Change…**, beside **Active**, to open the Select model window.
3. Click a refined model, or a Cellpose built-in. Press **Use for re-prediction**: each view it has changes.
4. For a file on disk: **Browse…** under **Browse external paths**, then **Apply external paths**.
5. A built-in model leaves **Channel to segment** empty: pick it in Settings.

Tip: Cellpose is the program that predicts; cyto3, its general cell model, is a good start. Results stay until you predict again.

![Pick the refined model under Change…: it takes over.](media/pr-change-model.gif 'rec:b2ba367a')

Related: [What a run is](step3_session.md) · [How to pick](#how-to-pick) · [Settings](step3_predict_reconstruct_settings.md)
<!-- /quick -->


**Model** names the Cellpose models that predict your patches. Cellpose reads one 2D slice at a time. For each pixel it returns how likely the pixel is inside one of your objects (cells, nuclei, whatever you segmented) and an arrow towards that object's centre. The line under its title says: "Two models predict the cells in 2D: one for top-down (XY) slices, one for side (XZ, YZ) slices."

## The two models

**Model** names the two models this run predicts with.

It sits at the top of the left column of **Predict + Reconstruct**. Reconstruct then joins what the two models predict, in all three directions, into 3D objects.

**Why two models.** A top-down slice (XY) is sampled at the pixel size both ways. A side slice (XZ, YZ) is sampled at the Z step one way, often three or more times coarser, and the microscope blurs more along Z. So objects in side slices look squashed and smeared along Z, which a top-down model has rarely seen: the lateral model reads XY, the axial model XZ and YZ.

Its **Active:** row has **Change…** beside it. Hover over **Change…**: "Pick the two models: a refined model, a Cellpose built-in, or a model file on disk."

Under it, one plain grey line names each model:

| Line | The model |
|---|---|
| "lat: wound-v2" | The top-down (XY, lateral) model. |
| "ax: wound-v2" | The side (XZ, YZ, axial) model. |

A refined model shows its own name. A Cellpose built-in shows *Pretrained:* before its name, for example *lat: Pretrained: cyto3*. A model that has not been picked yet reads "lat: none" or "ax: none".

A long name is shortened in the middle, so its beginning and its end stay readable. The end often holds the round number. Hover over the line to see the full name or path.

While either model is missing, **Predict Selected** stays grey and the status line under the buttons says "Pick a model first."

Session points here: "The model is chosen in Predict + Reconstruct, above its patch list."

### The trained-on line

A third grey line says which channels the models were trained to read. For example: "Trained on segment 2: green, helper 1: red · Step 2 run “wound-v2”."

Segment is Cellpose's first input channel, the stain whose objects the model finds: the membrane for a cell model, the nuclei for a nuclei model. Helper is its optional second input, usually the nuclei for a cell model. When both models come from Step 2, the line also names their run.

Each channel is named the way the channel drop-downs in Settings name it. A long line wraps onto a second line; hover over it to read it whole.

Some models make the line read differently. The first row that fits wins:

| When | What you see |
|---|---|
| A Cellpose built-in is active, no model or only one is picked, or a model file is gone | Nothing: the line is not shown. A built-in records no channels. |
| Either model has no record of its channels, for example a model file from elsewhere, or a Step 2 or refined model whose record is missing | "The channels this model was trained on are not recorded." It never guesses. |
| The two models were trained on different channels | Both sets: "Trained on lateral segment 2: green, helper 1: red · axial segment 1: red. Step 2 runs “a” / “b”." |
| The models were trained with the channel drop-down's 0: gray, which averages every channel into one image and ignores the helper | "Trained on one grayscale image (all channels averaged) · Step 2 run “wound-v2”." It names no channel. |

A new run made with **New Run** copies its model's training record along with the model. So this line and the channel drop-downs in Settings read the channels it was trained on.

The workspace's first run reads its model's training record too. So does any run that has no channels saved yet and has not predicted. In both, the channel drop-downs show the channels the model was trained on, until you change one or predict.

A new run on a Cellpose built-in model starts with **Channel to segment** empty. Pick it in Settings before Predict (see **Settings**).

## The run row

The run row sits above the two columns, full width.

A run keeps its own predictions, reconstructions and curation, apart from other runs. It uses one pair of models at a time; **Change…** swaps them within the run, and the results already made stay until you predict again. Use a second run to compare two pairs of models on the same patches, without either overwriting the other.

| Control | What it does |
|---|---|
| **Step 3 run** | "The run you are working in: one pair of models at a time (Change… swaps them), with its own predictions, reconstructions and curation. Switch to work on another run without disturbing the others." |
| **New Run** | "Make a new run with its own model and results." |
| **Manage** | "Rename, archive or delete the runs of this workspace." |

## The picker (Change…)

The picker is where you choose the two models.

Press **Change…** to open it: a window titled Select model.

| Choice | What it means |
|---|---|
| **Refined model** | A model you trained on your own curated patches (this plugin's **Model Refinement** section, or Step 2). |
| **Cellpose built-in** | One of Cellpose's named pretrained models, such as cyto3 or nuclei. A good start if you have never trained on your tissue. |
| **Browse external paths** | A model file somewhere on disk, shared by a colleague or trained elsewhere. Pick the **Lateral** file, the **Axial** file or both with their **Browse…** buttons. Then press **Apply external paths** to make them the active models. A field left empty keeps the model it had. |

The top-down (lateral) and side (axial) models can differ: a Cellpose built-in for one, a trained model for the other.

To use a refined model or a Cellpose built-in, click its row in the list and press **Use for re-prediction**. A built-in replaces both models. A refined or Step 2 model replaces only the views it holds a model for: one trained for both replaces both, one trained for one view leaves the other as it was.

The list's **Created** column shows when a model was made, in your computer's local time. A cell that reads *not recorded* means the model's files hold no such fact (an older model, or one made elsewhere); a dash means the column does not apply to that row. **Copy path** puts the selected model's full path on the clipboard: a refined model's folder, a Step 2 model's file.

## How to pick

Pick by how far you have come with this tissue.

### First time on a new tissue
- Start with cyto3, the general cell model of Cellpose 3 (version 3.1 here), for both lateral and axial. For a nuclear stain, start with nuclei. The picker offers these two.
- Predict and reconstruct one patch, then open it in Curation. If many objects need a split, a merge or a redraw, refine a model on a few curated patches (see [Fine-Tuning](step3_model_refinement_fine_tuning.md)).

### After running Model Refinement at least once
- Click **Use for Re-Prediction** in the Model Refinement section. It fills in the freshly trained models for you.
- Or open **Change…** and pick the refined model from the list.

### For published or shared models
- Use **Change…**, press **Browse…** under **Browse external paths** and pick the model file. Then press **Apply external paths**.
- A model transfers best when its input looks like yours: the same stain in the same channels, and objects of a similar width in pixels. The trained-on line shows the channels; a width far off can be made up with **Typical cell width** in Settings. Species and organ matter mainly through how the tissue looks under the stain.

Each run keeps its two models for the next session.

## Problems

This says why Predict is grey or a model line is missing.

### Predict Selected is grey

While either model is missing, **Predict Selected** stays grey and the status line under the buttons says "Pick a model first." Press **Change…** and pick both models.

### A model file on disk is not used

A file picked under **Browse external paths** is not used until you press **Apply external paths**.

### Channel to segment is empty

A new run on a Cellpose built-in model starts with **Channel to segment** empty: pick it in Settings before Predict.

### The trained-on line is missing

The line is hidden with a Cellpose built-in active, which records no channels. It is also hidden with no model picked, with only one of the two picked, or with a model file that is gone.

## Related

These guides sit next to this one.

- [Patches](step3_predict_reconstruct_patch_state.md): the patches these models run on, and the Predict / Reconstruct buttons.
- [Settings](step3_predict_reconstruct_settings.md): how the models are run and how the slices are joined into cells.
- [Fine-Tuning](step3_model_refinement_fine_tuning.md): where you train a custom model from your curated patches.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
- Methods: Cellpose (Stringer et al., 2021); Cellpose 3 and its cyto3 model (Stringer and Pachitariu, 2025).
