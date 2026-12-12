# Slices — accept and finalize training slices

<!-- quick card | what-a-row-shows -->
**Go to a slice**

> Click a slice's row: the viewer turns to that slice's view and moves to it.

1. Load a patch in **Patches**. **Slices** lists its slices in the current view.
2. Click a row. The viewer turns to the slice's view and goes to that slice.
3. Each row shows the slice with its masks, its name and its status.
4. **Shift+click** selects a range of rows; **Ctrl+click** adds or drops one.
5. **Accept**, **Discard** and **Revert** act on the selected rows.

Tip: No slices yet? Open the 2D annotator and press **Segment XY**, or draw on a slice.

Related: [What a row shows](#what-a-row-shows) · [Load a patch](step2_patches.md)
<!-- /quick -->

<!-- quick card | filter-by-status -->
**Show slices by status**

> Press a status chip above the list: only slices with that status stay in it.

1. The chips above the list count the loaded patch's slices in the current view.
2. Press **Predicted**, **Curating**, **Accepted** or **Finalized** to show that status only.
3. Press more chips to add their slices too.
4. **Finalized** also shows the trained slices.
5. Press **All** to show every slice again.

Tip: The order stays the same: trained first, predicted last.

Related: [Filter by status](#filter-by-status) · [How a slice travels](#how-a-slice-travels)
<!-- /quick -->

<!-- quick card | accept -->
**Accept slices**

> Select the slices whose masks are right and press Accept: each is saved as a training pair.

1. In **Slices**, select the slices whose masks are right.
2. Press **Accept** at the foot of the right column.
3. Step 2 saves each slice's image and mask as a pair. The rows turn accepted, in green.
4. A slice with an empty mask is skipped, and the log says so.
5. In the 2D annotator, **Accept XY**, **Accept XZ** or **Accept YZ** accepts the slice in view.

Tip: The next Train leaves accepted slices out; **Finalize accepted** adds them. In every later round, accepted slices of earlier rounds train too.

Related: [Accept](#accept) · [Finalize slices for training](#finalize-accepted)
<!-- /quick -->

<!-- quick card | finalize-accepted -->
**Finalize slices for training**

> Press Finalize accepted: every accepted slice of the current view joins the next Train.

1. Accept the slices you want to train on.
2. Press **Finalize accepted**. It takes every accepted slice of this view, in every patch.
3. The rows turn finalized, in cyan. Training lists them under **Staged for training**.
4. Press **Train** in Training to train a round on them.
5. After the round they turn trained, with the round's chip.

Tip: Finalize works on one view. Switch the view to finalize the other view's slices.

Related: [Finalize accepted](#finalize-accepted) · [Train a round](step2_round_run.md)
<!-- /quick -->

<!-- quick card | revert -->
**Take a slice back**

> Revert reopens a finished slice for editing; Discard throws a slice away.

1. Select the slices in **Slices**.
2. **Revert** turns accepted or finalized slices back to curating, ready to edit.
3. Reverting a trained slice asks first. The model already trained keeps what it learned.
4. **Discard** clears the slices' masks and deletes their saved pairs.
5. Discard asks first for finalized or trained slices, and cannot be undone.

Tip: To change an accepted slice, Revert it, draw, then Accept it again.

Related: [Revert](#revert) · [Discard](#discard)
<!-- /quick -->

The Slices list holds the slices of the loaded patch in the current view. Here each slice moves from a prediction to a training pair.

## How Slices works

Step 2 learns from single 2D slices you correct.

A slice is one 2D plane of the patch: a top-down XY slice in the lateral view, a side XZ or YZ slice in the axial view. The model predicts the outlines of your objects (cells, nuclei, whatever you segmented) on a slice. You fix them, and the corrected slice teaches the next round.

Each slice moves through five statuses. Predict, in the 2D annotator's **Segment XY**, **Segment XZ** or **Segment YZ**, makes it predicted. Drawing on it makes it curating. **Accept** saves its image and mask as a training pair. **Finalize accepted** queues it for the next Train, and the Train makes it trained.

Each view keeps its own slices, statuses and rounds: see [How the two views work](step2_curation_progress.md#how-the-two-views-work). The list shows one view at a time: switch it with **Lateral (XY)** and **Axial (XZ/YZ)** in the right column.

## How a slice travels

The five statuses, in the order a slice reaches them.

```
predicted → curating → accepted → finalized → trained
```

| Status | Colour and icon | What it means |
|---|---|---|
| **predicted** | amber, stacked layers | The model drew masks on the slice; you have not changed them. |
| **curating** | purple, pencil | You drew on the slice but have not accepted it. |
| **accepted** | green, tick in a circle | You accepted it: its image and mask are saved as a pair. |
| **finalized** | cyan, diamond | You finalized it: the next Train of this view uses it. |
| **trained** | blue-violet, brain | A round model has trained on it. |

The list runs from trained at the top to predicted at the bottom. **Revert** sends a slice back to curating from any later status.

A slice can also arrive accepted without being drawn here: pairs imported from another run or from outside EpiCycle. See [Import pairs](step2_run_management.md#import-pairs).

### What a Train uses

A Train of a view uses that view's finalized slices, plus every accepted, finalized or trained pair saved for an earlier round. A slice accepted but not finalized is left out of the round it was accepted in, then trains in every round after. Predicted and curating slices never train.

## What a row shows

Each row is one slice of the loaded patch.

| Part of the row | What it tells you |
|---|---|
| The picture | The slice as you saw it, with its masks drawn over it. |
| The name | The view and the slice's number in the patch, as "XY slice 31". |
| The status, on the right | Its icon and word, in the status colour. |
| The chips | The round a trained slice is in, as `round_01`; `imported` on a copied pair. |

**The picture.** Hover over it: "The slice as you saw it, with its labels drawn over it; one channel in inferno, two or three magenta / green / blue." A side slice is wide and flat, so its picture is a strip. It is drawn from the image and mask saved for the slice, so it shows what training sees.

A picture is drawn once and kept. It is drawn again when the slice's mask changes. While you paint, the pictures wait until you pause, so they do not flicker. Meanwhile the hover says "The slice is being saved; its picture follows."

**The header.** Above the chips, the Slices title names the loaded patch and the view, as `WholeScale_patch_4 · lat`.

An empty view says "No slices in this view yet." and "Open the 2D annotator and Predict, or draw one."

## Filter by status

The chips above the list choose which statuses it shows.

Each chip carries its count for the loaded patch in the current view, for example `All 7`, `Predicted 3`, `Curating 1`, `Accepted 1`, `Finalized 2`. **All** is on by default. Pressing a status chip turns **All** off and shows that status; more chips add theirs. **Finalized** also covers the trained slices. With no chip on, the list shows everything.

## The buttons at the foot

Four buttons under the right column act on slices.

They sit under **Open 2D annotator**, always in view. **Accept**, **Discard** and **Revert** act on the rows you select; **Finalize accepted** acts on every accepted slice of the view.

Below them the stage line says what is ready, for example "Ready · WholeScale_patch_4 · lateral · 1 slice selected", or "Ready · no slices in this view yet" when the view has none.

### Accept

Accept saves the selected slices as training pairs.

For each selected slice, Step 2 reads its mask from the labels layer and saves the slice's image and mask as a pair. The row turns accepted. A slice whose mask is empty is skipped, and the log says so: a pair with no objects teaches nothing.

If a pair cannot be written, the slice keeps the status it had, and Step 2 says so. See *Messages*.

### Finalize accepted

Finalize accepted queues every accepted slice of the view for the next Train.

It needs no selection: it takes every accepted slice of the current view, in every patch of the run. They turn finalized and appear under **Staged for training** in Training. The next **Train** of this view trains a round on them, together with the earlier rounds' accepted, finalized and trained pairs.

Each view finalizes on its own. Switch the view to finalize the other view's accepted slices.

### Revert

Revert makes the selected slices editable again.

An accepted or finalized slice goes straight back to curating. A trained slice goes back too, but only after a question: the round model already learned from the old mask. Your new edits only reach later rounds. Predicted and curating slices are already editable, so Revert leaves them alone.

The 2D annotator does not let you paint over an accepted or finalized slice by accident. Revert it here first, edit it, then **Accept** it again.

### Discard

Discard throws the selected slices away.

It clears each slice's mask in the labels layer, deletes its saved image and mask files, and drops the slice from the list. If any selected slice is finalized or trained, Step 2 asks first, in a window titled "Discard finalized slices?": "3 slice(s) selected, some are finalized. Discarding will remove them from the training set. Continue?"

Discard cannot be undone. A model that already trained on a slice keeps what it learned.

## While a round trains

A training round greys the four slice buttons. Curation's amber line reads, for example, "Round 3 (lateral) is training — slices and the model are read-only until it finishes." See [Train and Cancel](step2_round_run.md#train-and-cancel).

## Under the hood

Where slices and their pairs are kept.

- Each slice's status is kept in the run's state, in `step2_state.json`. On disk, finalized is written `staged` and trained `committed`.
- The pairs are TIFF files in the run's folder, under the view and the round the next Train writes: `artifacts/step2/runs/` and the run, then for example `lateral/round_02/accepted/`.
- A pair is named after the patch, the view and the slice, as `WholeScale_patch_4_XY_z0031_img.tif` and `WholeScale_patch_4_XY_z0031_mask.tif`.
- Step 2 saves predicted and drawn slices as pairs too, as you go; while you draw, it saves in the background after a pause. A predicted or curating slice never trains, even with its pair on disk.
- Finalize accepted writes each pair again and changes its status; the files stay in the same folder.
- The pictures are kept in `artifacts/step2/thumbs/slices`, and drawn again when a mask changes.

## Messages

What the slice buttons and the 2D annotator can say.

| When you see it | What it means | What to do |
|---|---|---|
| "This slice could not be saved, so it is only on screen. Press Accept again; if it fails again, check that the workspace folder is still there." | The pair could not be written; the slice keeps its old status. The same holds for Finalize accepted and Predict. | Press the button again. If it fails again, check the workspace folder and the disk. |
| "Your drawing could not be saved, so it is only on screen; check that the workspace folder is still there." | A drawing could not be saved as you drew. | Check the workspace folder, then draw or accept again. |
| "Step 2 keeps your slices and models in a run; make one, then press Accept again." | The project has no run yet, so nothing is saved. | Press **New Run…** in the same window. |
| "Replace the drawing on this slice?" | You pressed Predict on a slice you drew on. Predicting again replaces your drawing. | Cancel to keep it; discard the slice first for a fresh prediction. |
| "Replace a slice you already finished?" | You pressed Predict on an accepted, finalized or trained slice. | Cancel to keep your mask. |
| "Discard finalized slices?" | Some selected slices are finalized or trained; discarding takes them out of training. | Press **Yes** only if you mean it. |

## Problems

What to check when a slice will not move on.

### Accept does nothing for a slice

Its mask is empty: the log in Diagnostics says it was skipped. Draw the objects, then accept again.

### Finalize accepted finds nothing

No slice of the current view is accepted. Accept slices first, or switch the view: Finalize works on one view at a time.

### I cannot paint on a slice

It is accepted or finalized, so the 2D annotator protects it. Press **Revert**, edit it, then **Accept** it again. While a round trains, every slice is locked.

### A picture stays empty

Hover over it: it says why, for example "No picture: The slice's image file is missing." The slice keeps its status; accept it again to write its pair.

## Related

The guides around the slice list.

- [Patches](step2_patches.md): load a patch and open the 2D annotator.
- [View and Curation progress](step2_curation_progress.md): the two views, and the counts for the whole run.
- [Quick Annotate](annotator_2d_quick_annotate.md): predict, fix and accept slices in the 2D annotator.
- [Train a round](step2_round_run.md): train on the finalized slices.
- [Runs](step2_run_management.md): bring finished pairs in from another run.
