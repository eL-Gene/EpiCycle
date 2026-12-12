# Train a round

<!-- quick card | how-a-round-trains -->
**Train a round**

> Teach the model from the slices you finalized, so its next masks need less fixing.

1. Before the first Train, set **Starting model** in **Training setup** to **cyto3** or **nuclei**. It starts on **scratch**: random weights.
2. In Curation, press **Finalize accepted**: the view's accepted slices move to **Staged for training**.
3. A line under that list counts the round's pairs. **Writes** names the model file it makes.
4. Press **Train**. The bar and the line under it follow the epochs.
5. When it ends, the slices it used turn trained, and Segment can use the new model.

Tip: A round trains one view: the one set in Curation's **View**, lateral or axial.

Related: [How a round trains](#how-a-round-trains) · [Training setup](step2_training_setup.md) · [Keep the newest round model](step2_model.md#use-the-newest-round-model-after-each-train)
<!-- /quick -->

<!-- quick card | train-and-cancel -->
**Stop a round**

> Stop a round that has gone wrong. The stopped round makes no model.

1. Press **Cancel** beside **Train** while the round runs.
2. The round stops at Cellpose's next loss report: within ten epochs.
3. Its slices stay finalized, in **Staged for training**.
4. Earlier rounds' models are untouched. Segment goes on using them.
5. Fix the cause, then press **Train** again.

Tip: Cancel waits for the next report, so on a slow computer it can take a minute or more.

Related: [Train and Cancel](#train-and-cancel) · [Problems](#problems)
<!-- /quick -->

<!-- quick card | loss-curves -->
**Read the loss curves**

> The loss says how far the model's output is from targets made from your masks. Lower is better.

1. **Loss curves**, at the foot of Training, opens by itself while a round runs.
2. Pick **Overlay**, **Current round** or **Per round** in the list beside its title.
3. Lateral rounds are amber, axial rounds blue-grey. The newest round is the bold line.
4. A healthy round falls fast, then flattens.
5. Jumping up and down? Lower **Learning rate** in **Advanced**.

Tip: No slices are held back, so this is the training loss only. A low loss does not prove the model works on new slices.

Related: [Loss curves](#loss-curves) · [Advanced](step2_training_setup.md#advanced)
<!-- /quick -->

<!-- quick card | training-one-view-at-a-time -->
**Train the other view**

> Lateral (XY) and axial (XZ, YZ) slices train two separate models, one round at a time.

1. In Curation, switch **View** to **Axial (XZ/YZ)**.
2. Set **Use** to **Auto (Recommended)**. On **Round model**, with no axial round yet, Segment makes no masks.
3. In the 2D annotator, press **Segment XZ** or **Segment YZ**, fix the slice, and accept it.
4. Press **Finalize accepted**, then **Train**. It makes the axial round's model.
5. Switch **View** back to **Lateral (XY)** to train lateral again.

Tip: Each view counts its own rounds, so lateral round 3 can sit beside axial round 0.

Related: [Training one view at a time](#training-one-view-at-a-time) · [Quick Annotate](annotator_2d_quick_annotate.md)
<!-- /quick -->

<!-- quick card | problems -->
**When a round fails**

> A window says what failed. Your finalized slices are never lost.

1. A window titled Training incomplete names the view that failed. The other view may have trained.
2. The failed view's slices stay finalized, ready for another Train.
3. Open Diagnostics and read **Log output**: each failure has a TRAIN FAILED line.
4. Out of graphics card memory? Lower **Batch size** in **Training setup**, then press **Train**.
5. A window titled Training did not start: nothing ran. Read its sentence, then press **Train** again.

Tip: A round that fails at once naming an unknown base model: set **Starting model** to **cyto3**, **nuclei**, **cyto**, **CPx** or **scratch**.

Related: [Messages](#messages) · [Problems](#problems) · [Diagnostics](step2_diagnostics.md)
<!-- /quick -->

Training's left column lists the slices the next round adds. Its foot holds **Train**, **Cancel** and the loss curves. Where a round starts and how long it runs are set in [Training setup](step2_training_setup.md).

## How a round trains

What happens between pressing Train and the new model.

1. Step 2 saves your work, then collects the round's pairs: every pair of the view so far. That is the earlier rounds' pairs and the slices in **Staged for training**, each slice once.
2. Cellpose trains in the background; the window stays usable. The slices, the model and the setup are read-only until the round ends.
3. Cellpose reports the loss at epoch 0, epoch 5 and every 10th epoch. Each report moves the bar and the loss curve.
4. When the last epoch ends, the model is saved in the run's folder. Its name is on the **Writes** line, for example `Cell_lateral_round_03`.
5. The new model predicts the round's slices once more, into the round's predictions folder.
6. The staged slices the round really used turn trained. If **Use the newest round model after each Train** is ticked in **Model**, Segment switches to the new model.

The method is set out in [How a round trains](step2_training_setup.md#how-a-round-trains). Rounds are numbered as on disk: a run's first round is `round_00`.

A finalized slice with no image or mask to train from is named in the log and stays finalized. A pair with fewer objects than **Fewest objects per image** is left out, and the log counts it. Only the slices that really trained turn trained.

## Staged for training

The slices the next round adds.

The line under the title reads "Finalized lateral slices the next Train adds, from every patch. Each thumbnail is the slice with its labels." The list shows the slices you finalized in Curation that no round has used yet, from every patch, for the view set in Curation.

Each row is a picture of the slice with its objects (cells, nuclei, whatever you segmented) drawn on it.

Beside it are its name (for example `XY slice 26`), the patch, its size, channels and object count. The pictures are drawn in the background. An empty tile means the picture is not ready or could not be drawn; hover it to see why.

A count under the list tells you what the round really trains on, for example "13 new · round 3 trains on 41 lateral pairs in all (28 from rounds 0–2)." Earlier rounds' pairs are always included.

The other view gets a sentence of its own, because a round trains one view. It reads "Axial: nothing finalized. Switch the view in Curation to train axial." or names the finalized axial slices this round leaves out.

## Train and Cancel

The two buttons at the foot, and the line under them.

**Train**, the amber button, starts the round; it greys while a round runs. **Cancel** lights up only while a round runs. It asks the round to stop at Cellpose's next loss report, so the round stops within ten epochs. On slow hardware that can take a while.

A cancelled round makes no model. Its slices stay finalized, earlier rounds' models are untouched, and the round number is used again by the next Train.

The line under the bar says what will happen, or what is happening:

- Ready: "Ready · Train writes Cell_lateral_round_03 from 41 lateral pairs (run Cell). Cancel works while a round trains." The count is every pair the round trains on: earlier rounds' and the new ones.
- Nothing finalized yet: "Ready · nothing staged yet". **Train** then only writes a line to the log.
- Running: "Cell · lateral round 4 · epoch 412 / 1000 · loss 0.81". The bar reads the epoch too, for example 412 / 1000.

## While a round trains

What stays open and what is locked until the round ends.

A round trains in the background, and the window stays usable. Step 2 locks everything the round reads, so nothing changes under it. Each locked section shows an amber line at its top:

- Session: "Round 3 (lateral) is training — the workspace and the patch list are read-only until it finishes."
- Curation: "Round 3 (lateral) is training — slices and the model are read-only until it finishes." Its foot reads "Locked · round 3 (lateral) is training · cancel it in Training".
- Training: "Round 3 (lateral) is training — the staged list and the setup are read-only until it finishes."

In the 2D annotator, every view is read-only: you can look and move through slices, but not draw. **Cancel** stays live. When the round ends, or is cancelled, everything unlocks.

## Loss curves

How far the model's output is from your masks, per epoch.

For each pixel, the model predicts two [flows](step3_terms.md#flows) and a [cell probability](step3_terms.md#cell-probability). Targets for both are worked out from your masks. The [loss](step3_terms.md#loss) adds the flows' error to the cell-probability error; lower is better. It never compares outlines directly.

The Loss curves block sits at the foot of the section. It opens by itself while a round runs and closes again when it ends. Closed, its header still gives the latest result, for example "last: lat r3 · train 0.62 · 5 rounds".

The list beside it picks what to draw: "Overlay" (every round together), "Current round" or "Per round".

The x axis is the epoch; the y axis is the loss. Cellpose reports only at epochs 0, 5 and every 10th, so the curve is points joined. The first 10 epochs warm up from a learning rate of 0, so the first points move little.

- **Lateral** rounds are amber, **axial** rounds blue-grey.
- Within a colour the newest round is the bold solid line. Older rounds are thinner and fainter: dashed, then dotted.
- The view you train is drawn at full strength; the other view's lines are faint.
- Once a round ends, the y axis fits the later epochs, so the first, very high points are cut off at the top.

The plot starts fresh when you switch runs: each run has its own history. Drag the handle above the foot upwards to give the plot more room.

Note: No slices are held back to score the model, so there is no validation curve. A falling curve shows the model fits your pairs; it does not prove it works on new slices. Judge a round by how much its next masks need fixing.

| What you see | What it means | What to do |
|---|---|---|
| Falls fast, then flattens | The model has learned what these pairs hold. | Curate more slices, or set fewer **Epochs** next time. |
| Still falling at the last epoch | The model was still learning. | Raise **Epochs** next round. |
| Jumps up and down | The steps are too large. | Lower **Learning rate** in **Advanced**. |
| Flat over the whole round | The model is not learning, usually from the wrong channel. | Check **Channel to segment** in **Model**. |
| Flattens high | The pairs disagree, or are too few. | Check your masks, and curate more slices. |

## Training one view at a time

Why lateral and axial train separately.

Top-down slices (XY) and side slices (XZ, YZ) look different, so each trains its own model. XY slices train the lateral model; XZ and YZ slices are pooled and train the axial model. Each view counts its own rounds.

Switch **View** in Curation, finalize slices of that view, then press **Train**. A common pattern: curate about thirty lateral slices and train lateral. Then switch to axial, curate about thirty axial slices of the same patches, and train axial. Step 3 then has both models.

## Messages

The windows and lines a round can show.

"Training incomplete": "Training failed for the axial view(s)." Its second line says what did train, for example "Only the lateral model was trained this round." The failed view's slices stay finalized and its round number does not move on. Each failure has a TRAIN FAILED line in **Log output**.

A window titled "Training did not start" means Step 2 could not save your work first, so nothing ran. Its sentence gives the reason; press **Train** again.

"Training could not read this project's list of runs, so nothing was trained. Your staged slices are unchanged." The project's run list could not be read; keep the folder as it is and ask for help.

A window titled Training failed, with one line of error, means the round stopped on an error. The full error is in **Log output**.

## Problems

What to check when a round does not give a better model.

### Training stops with CUDA out of memory

The graphics card ran out of memory. Lower **Batch size** in **Training setup** (4, then 2) and train again.

### The round fails at once naming an unknown base model

**Starting model** holds a name training cannot start from. Pick **scratch**, **cyto3**, **nuclei**, **cyto** or **CPx**.

### Train does nothing

Nothing is finalized in this view: the line reads "Ready · nothing staged yet". Accept slices, press **Finalize accepted** in Curation, then **Train**.

### The new model is no better

- Too few slices: curate more, and of the kinds the model gets wrong.
- Errors in your masks: the model learns them. Fix and accept those slices again.
- Wrong channels: check **Channel to segment** and **Helper channel** in **Model**.
- Too many epochs on a few slices: the model memorised them. Set fewer **Epochs**.

## Related

The guides around Training.

- [Training setup](step2_training_setup.md): where a round starts, how long it runs, and how it learns.
- [Model](step2_model.md): which model Segment uses after a round.
- [Slices](step2_slices.md): accept, finalize and take slices back.
- [Diagnostics](step2_diagnostics.md): the graphics card and the log.
- [Terms used in Step 3](step3_terms.md#training): the training words.
