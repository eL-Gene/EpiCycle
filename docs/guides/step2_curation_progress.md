# View and Curation progress — the two views

<!-- quick card | the-view-switch -->
**Switch between lateral and axial**

> Press Lateral (XY) or Axial (XZ/YZ): Step 2's lists, counts and Train follow that view.

1. In Curation's right column, press **Lateral (XY)** or **Axial (XZ/YZ)**.
2. **Patches** counts, and **Slices** lists, that view's slices.
3. The viewer turns to the view. The Model block shows the model it predicts with.
4. Training stages and trains that view only.
5. The switch is locked while a round trains.

Tip: Axial pools the XZ and YZ slices: one axial model learns from both.

Related: [The view switch](#the-view-switch) · [How the two views work](#how-the-two-views-work)
<!-- /quick -->

<!-- quick card | curation-progress -->
**Read the progress table**

> Read how many slices of the whole run sit at each status, per view.

1. **Curation progress** has one row per status and one column per view.
2. Its numbers count every patch of the active run.
3. The current view's column is bold.
4. The note under it names the rounds trained so far and each view's next round.
5. In a short panel, one line of icons and counts replaces the table. Hover over it for the table.

Tip: Trained means in a round model already. Finalized means waiting for the next Train.

Related: [Curation progress](#curation-progress) · [How a slice travels](step2_slices.md#how-a-slice-travels)
<!-- /quick -->

<!-- quick card | curating-both-views -->
**Curate both views**

> Train the lateral model, then the axial one: each view keeps its own slices and rounds.

1. With **Lateral (XY)** on, segment, fix and accept XY slices. Press **Finalize accepted**, then **Train**.
2. After that round, **Use** in the Model block reads **Round model**. The axial view has none yet.
3. Press **Axial (XZ/YZ)**, then set **Use** to **Auto (Recommended)** before you segment.
4. Segment, fix and accept XZ and YZ slices. Press **Finalize accepted**, then **Train**.
5. Go round again in each view while its predictions still need much fixing.

Tip: After each Train, **Use the newest round model after each Train**, ticked at first, sets **Use** to **Round model**.

Related: [Curating both views](#curating-both-views) · [Train a round](step2_round_run.md)
<!-- /quick -->

Two blocks in Curation's right column: the **View** switch chooses which view you curate and train, and **Curation progress** counts how far the whole run has come.

## How the two views work

Step 2 trains one model per view.

A patch can be cut into 2D slices three ways: top-down XY slices, and side XZ and YZ slices. Side slices look different from top-down ones, stretched when the step between slices is larger than a pixel.

So each run trains two Cellpose models: a lateral one on XY slices, an axial one on XZ and YZ slices pooled. See [Lateral and axial](step3_terms.md#lateral-and-axial).

The hint above the sections says the rule: "Routing: XY → lateral, XZ/YZ → pooled axial." Step 2 calls each view's set of slices a bucket; the line under the "View" title says so: "Which bucket you curate and train. XY → lateral; XZ + YZ → pooled axial."

Step 3 then predicts each patch with both models and joins their predictions into 3D objects. A run needs both models before Step 3 can use it.

## The view switch

The two-part switch picks the view Step 2 works in.

Press **Lateral (XY)** or **Axial (XZ/YZ)**. The switch changes, at once:

- the counts on the **Patches** rows and the slices in **Slices**;
- the viewer, which turns to an XY slice, or a side slice for axial;
- the model Predict uses, shown on the Model block's Active line;
- the slices **Finalize accepted** takes, and the staged list in Training;
- the round **Train** writes, and the **Pairs already trained on** column of the Run summary.

The 2D annotator, if open, follows the switch. Your masks in the other view are kept; they come back when you switch back.

While a round trains the switch is greyed: a round trains one view, and changing view under it would mix them.

## Curation progress

The progress table counts the whole run's slices by status.

The line under the title: "Slices in this run, all patches, by status." The table has a row per status, Predicted, Curating, Accepted, Finalized and Trained, and a column per view, "Lateral (XY)" and "Axial (XZ/YZ)". The current view's column is bold; zeros are grey.

The numbers count every patch of the active run, not only the loaded one. They change as you predict, draw, accept, finalize, revert, discard, import or train.

The note under the table keeps two easily mixed words apart, for example: "Trained = in a round model already (lateral rounds 0–2). Finalized = waiting for the next Train. Next round: lateral 3, axial 2."

The rounds in brackets are the current view's trained rounds. Before any round, the brackets say no round yet. Rounds are numbered as on disk, so a run's first round is round 0, in the folder `round_00`.

### In a short panel

Below 700 px of panel height, the table gives way to one line: an icon and a count per status, for the current view. Hover over the line to read the whole table and the note. The **View** and **Curation progress** titles are hidden then; the `?` beside the view switch opens this guide.

## Curating both views

Each view trains on its own, so curate them in turn.

A Train trains the current view only. Training's staged list says what waits in the other view, for example "Axial: 4 finalized — this Train does not use them. Switch the view in Curation to train axial."

The two views keep separate rounds: lateral can be at round 3 while axial is at round 1. Each round starts where **Mode:** in Training setup says, for that view. See [Training setup](step2_training_setup.md).

After each Train, while **Use the newest round model after each Train** is ticked, Step 2 sets **Use** in the Model block to **Round model** for the whole run. A view with no round model yet then gets no masks from **Segment XZ** or **Segment YZ**.

Set **Use** back to **Auto (Recommended)** before you segment that view. Auto takes the view's round model where there is one, else the external model file if set, else the Cellpose built-in.

Step 3 builds 3D objects from both models, so both views need training. A working order: start with lateral, where slices are sharpest in most stacks. Accept slices from several patches, finalize, train, and predict again with the new model. Then do the same in axial. Stop a view when its predictions need little fixing.

## Under the hood

Where the view and the counts come from.

- The current view is saved with the run, in `step2_state.json`, and comes back when you switch to the run.
- Each run keeps one folder per view, `lateral` and `axial`. Older projects call the lateral folder `spatial`.
- An axial slice remembers whether it is an XZ or a YZ slice; both train the one axial model.

## Messages

What the view and progress blocks can say.

| When you see it | What it means | What to do |
|---|---|---|
| "Round 3 (lateral) is training — slices and the model are read-only until it finishes." | A round trains, so the switch and the slices are locked. | Wait, or press **Cancel** in Training. |
| "Axial: nothing finalized. Switch the view in Curation to train axial." | Nothing waits in the other view. | Nothing to do, unless you meant to train axial. |
| "Axial: 4 finalized — this Train does not use them. Switch the view in Curation to train axial." | Slices wait in the other view; this Train leaves them. | Switch the view, then press **Train** for them. |
| "Trained = in a round model already (no round yet). Finalized = waiting for the next Train. Next round: lateral 0, axial 0." | No round has trained in this run yet. | Finalize slices and press **Train**. |

## Problems

What to check when a view or its counts look wrong.

### The switch is greyed

A round is training. Wait for it, or cancel it in Training.

### My slices are missing

They are in the other view. Press the other half of the switch.

### The table and the Patches rows disagree

The table counts every patch of the run; a Patches row counts one patch. Both use the same statuses.

### Train trained the wrong view

Train trains the current view. Switch the view before you press **Train**.

## Related

The guides around the two views.

- [Slices](step2_slices.md): the five statuses and the buttons that move a slice.
- [Patches](step2_patches.md): load a patch and read its counts.
- [Train a round](step2_round_run.md): train the current view's finalized slices.
- [Session](step2_session.md): the Run summary per view.
- [Terms used in Step 3](step3_terms.md#lateral-and-axial): lateral and axial.
