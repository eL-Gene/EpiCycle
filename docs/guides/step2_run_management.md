# Runs — make, switch and fill training runs

<!-- quick card | new-run -->
**Start a run**

> Press New Run and name the run: Step 2 makes its folders and switches to it.

1. In the run row at the top of Curation, press **New Run**.
2. Type a **Run handle**: letters, digits, _ or -. It names the run's folder.
3. Under **Initialization**, a Cellpose built-in, a model from another run, from Step 3 or from a file fixes where the first round starts.
4. Press **Create + Activate**: Step 2 makes the run and switches to it.
5. **Create only** makes the run but keeps you on the current one.

Tip: For a Scratch run, set **Starting model** in Training setup before the first Train (cyto3 or nuclei); it starts as scratch.

Related: [New Run](#new-run) · [The first run](#the-first-run) · [Load a patch](step2_patches.md)
<!-- /quick -->

<!-- quick card | the-run-picker -->
**Switch runs**

> Pick another run after Run: and Step 2 saves this run, then loads the other's patch and slices.

1. Open the picker after **Run:** at the top of Curation.
2. Each item shows a run's name, target, last round per view and its pairs.
3. Pick a run. Step 2 saves the current run first.
4. The new run's last patch loads. An open 2D annotator closes and reopens on it.
5. A switch waits while a round trains: let it finish, or cancel it.

Tip: Archived runs sit at the foot of the picker, marked archived. You can still switch to them.

Related: [The run picker](#the-run-picker) · [Read the run summary](step2_session.md#run-summary)
<!-- /quick -->

<!-- quick card | import-pairs-from-another-run -->
**Bring pairs from another run**

> Copy finished pairs from another run of this project into the active run, to seed it.

1. Open **Manage ▾** and pick **Import pairs from another run…**.
2. Pick the **Source run** and its **Source round / bucket**.
3. Tick the pairs to copy, or press **Select All**.
4. Keep **Target bucket** on the source's view. Set **Target round index** to the run's next round.
5. Press **Import**. The pairs arrive as accepted slices, marked imported.

Tip: Press **Finalize accepted** in Curation to train them in the next round. Copying across views asks first.

Related: [Import pairs from another run](#import-pairs-from-another-run) · [Finalize accepted](step2_slices.md#finalize-accepted)
<!-- /quick -->

<!-- quick card | import-external-pairs -->
**Import external pairs**

> Bring image and mask files made in another tool into the active run as training pairs.

1. Open **Manage ▾** and pick **Import external pairs…**.
2. Press **Browse** and pick the folder holding your images and masks.
3. Set **Image suffix** and **Mask suffix**, or press **Auto** to guess them.
4. Pick the **Source channel axis**, the **Target bucket** and the **Target round index**.
5. Press **Import**, then confirm the view the pairs were cut in.

Tip: Lateral pairs are XY slices; axial pairs are XZ or YZ. Pairs in the wrong view train a broken model.

Related: [Import external pairs](#import-external-pairs) · [Finalize accepted](step2_slices.md#finalize-accepted)
<!-- /quick -->

<!-- quick card | manage-runs -->
**Archive or delete a run**

> Move an old run to the foot of the picker, or out of the project, in the Manage Runs window.

1. Open **Manage ▾** and pick **Manage runs…**.
2. Click a run's row. The active run can only be edited.
3. **Archive** moves it to the foot of the picker. Step 3 still sees its models.
4. **Delete** moves its folder to a trash folder in the project, after a question.
5. **Edit Metadata** changes a run's display name, target and description.

Tip: A run that another run started from cannot be deleted. Delete that other run first.

Related: [Manage runs](#manage-runs) · [Under the hood](#under-the-hood)
<!-- /quick -->

A run is one line of training: its slices, pairs, rounds and models, kept apart from the project's other runs. The run row at the top of Curation makes runs, switches between them and brings pairs into them.

## How runs work

A run keeps one model's training apart from the rest.

Step 2 trains two Cellpose models per run, a lateral one on XY slices and an axial one on XZ and YZ slices. See [Lateral and axial](step3_terms.md#lateral-and-axial).

A run holds both views' rounds and every slice you predicted, drew, accepted or finalized in it. It also holds its model choice, its inference and training settings, the view, the patch folder and the last patch.

Use a second run to train a separate model without touching the first:

- another target: nuclei beside your whole-cell model;
- another style: a strict and a loose outline on the same patches;
- other channels: one run on the nuclear stain alone, one with the membrane too;
- another start: the same slices trained from another model.

Switching runs swaps all of it at once: the patch counts, the slice statuses, the models, the training history and the loss curves. The **Run summary** in Session always shows the active run.

### No run yet

A new project has no run, and Step 2 saves nothing in it until you make one. Until then the Run picker reads "No run yet — click New Run to start training."

Predict, Accept, Finalize accepted, Train, the 2D annotator, History and both imports stop and ask, in a window titled "No run yet": "Step 2 keeps your slices and models in a run; make one, then press Accept again." **New Run…** opens the New Run window; **Not now** closes the question.

## The run row

The run row holds every run action of Step 2.

It sits at the top of Curation: "Run:", the Run picker, "New Run", "Manage ▾" and the `?` that opens this guide. **Manage ▾** opens a short menu: "Manage runs…", then a grey caption, "Bring training pairs into this run", over "Import pairs from another run…" and "Import external pairs…".

With no run yet, the picker, both imports and **Manage runs…** are greyed. **New Run** is greyed only when Step 2 cannot use the project's list of runs, or the project still has the layout from before runs.

## New Run

New Run makes a run and, by default, switches to it.

The window, **Create New Training Run**, has four parts: Identity, Initialization, Channels and Preview.

### Identity

- **Run handle** names the run's folder and cannot change later. It takes 1 to 64 letters, digits, underscores and hyphens, and starts with a letter or a digit. The line under it says whether the handle is free, and suggests another when it is taken.
- Two handles that differ only in case, such as Nuclei and nuclei, count as the same: Windows and macOS folders ignore case.
- **Display name** is the name the picker shows, suggested from the handle. **Target** names what the run segments; pick a word or type your own. **Description** is free text. Cellpose is the only **Backend** for now.

### Initialization

The five choices set where each view's first round, round 0, starts:

| Choice | The first round starts from |
|---|---|
| Scratch | The **Starting model** in Training setup. |
| Run model | A model another run of this project trained. |
| Step 3 refined | A model Step 3's Model Refinement made. |
| Pretrained | The Cellpose built-in picked here, for example cyto3 or nuclei. **Starting model** is not used for that round. |
| Browse | Any Cellpose model file you pick. |

With Scratch, set **Starting model** in Training setup before the first Train, for example to cyto3 or nuclei. It starts as scratch: random weights.

With Run model, Step 3 refined or Browse, the model's file is the start. With Pretrained, the built-in is.

Training setup then shows, for example, "The run’s setup fixes where the first round starts (browse: nuclei_v2.model) — the starting model and file are not used. Create a new run to change it." Rounds after the first start as **Mode:** in Training setup says. See [Training setup](step2_training_setup.md).

### Channels and Preview

**Channels** lists the channels in the viewer now, for the run's record. **Preview** shows the folders the run will get.

### The buttons

**Create + Activate** makes the run and switches to it; it is the default. **Create only** makes it and keeps you on the current run, to prepare runs ahead; it shows only while a run is active. **Cancel** makes nothing.

### The first run

A project's first run is made without leaving the screen.

Nothing closes: the patch you have open stays, in the same view and on the same slice. Your slices from before the run, and the channel, model and training settings you set, go into it.

Press **Accept** again on a slice you drew before, and it is saved in the run. A model you chose in the New Run window wins over the one in the panel.

With no active run, as for the first run, the new run is always switched to, so **Create only** is not offered. Every later run switches as *The run picker* describes.

## The run picker

The Run picker lists the runs; picking one switches.

Each item reads, for example, `Cell (whole cell · lat 2 · ax 1 · 83 pairs)`: the display name, the target, the last trained round of each view (a dash before the first) and the pairs saved in the run. Archived runs come last, after a line, with `[archived]` before their name.

### What a switch does

1. A round that is training stops the switch: a window says why. Finish or cancel the round first.
2. With the 2D annotator open, Step 2 asks before it closes it.
3. Step 2 saves the drawing in progress and the current run's state. If either fails, the switch stops and says why.
4. The viewer's patch layers close. The new run's state loads: its statuses, settings and view.
5. The patch that run was last on loads. If the annotator was open, it reopens on it.

While this runs, the stage line under Curation reads, for example, "Switching to 'Cell' …". A run with no last patch leaves the annotator closed: pick a patch in the Patches list.

### When none is active

A project can have runs but none active, for example after the active run's folder was removed. The picker then reads "No run is active — pick one below, or click New Run." and the Run summary says "None active".

Picking a run then is an ordinary switch, with one question.

If slices or a drawing are on screen, Step 2 asks in a window titled, for example, "Switch to the run 'Cell'?": "Your slices from before a run was active are not kept; make a New Run to keep them, or switch and lose them." **Switch** goes ahead; to keep them, cancel and press **New Run**.

## Import pairs

Imports copy finished pairs into the active run.

A pair is one slice's image and its mask, saved as two TIFF files. See [Training pair](step3_terms.md#training-pair). Both imports copy files; the originals are never changed. Both wait while a round trains.

Imported pairs arrive as accepted slices of the active run, unless that slice is already finalized or trained there. They train like your own accepted pairs: see [How a slice travels](step2_slices.md#how-a-slice-travels). In the Slices list each one carries the chip `imported`, and its hover names the source.

### Import pairs from another run

Use it to seed a new run with slices you already curated well in another.

1. **Source run** and **Source round / bucket** pick where the pairs come from.
2. **Show pairs at status** filters the source pairs. **Finalized only (staged + committed)**, the default, shows pairs finalized or trained there. **Accepted + finalized** adds accepted ones; **All (incl. still-curating)** adds those still being drawn.
3. Tick the pairs, or use **Select All** and **Select None**.
4. **Target bucket** is the view the copies join; **Target round index** the round folder they go into. Use the run's next round, shown in the Run summary.
5. Press **Import**.

A pair whose name is already in the target round is skipped, unless **Overwrite existing pairs (default: skip duplicates)** is ticked.

Copying lateral pairs into axial, or back, asks first, in the window **Cross-bucket import — are you sure?** Top-down and side slices train different models, so mixing them corrupts the training set without any warning. **Cancel** is the default; **Proceed anyway** copies them.

### Import external pairs

Use it for pairs made outside EpiCycle, in another tool or by hand.

1. **Browse** picks the source folder.
2. **Image suffix** and **Mask suffix** pair the files by name: with `_img.tif` and `_mask.tif`, `cell_42_img.tif` pairs with `cell_42_mask.tif`. **Auto** guesses both from the folder.
3. **Source channel axis**: **Channels first (C, H, W)**, the default, **Channels last (H, W, C)**, or **2D / grayscale (no channel axis)**. Channels-last images are turned to channels first as they are copied.
4. **Detected pairs** lists what was found, with each pair's size. Tick the pairs to copy.
5. Pick **Target bucket** and **Target round index**, then press **Import**.

**Rename pairs to EpiCycle's filename convention (recommended)** is on by default: copies are named like `ext_cell_42_XY_z0000_img.tif`, so the Slices list can read them. Untick it only if your files already use EpiCycle's names.

Before it copies, Step 2 asks you to confirm the view, in the window **Confirm Orientation**. **Cancel** is its default; pairs imported into the wrong view train a broken model.

## Manage runs

Manage runs edits, archives and deletes the project's runs.

Open it with **Manage ▾** → **Manage runs…**. The **Manage Runs** window lists the runs, the active one marked with an amber dot, each with its handle, display name, rounds, pairs and an active or archived badge.

- **Filter:** shows **Active**, **Archived** or **All** runs; **Search:** filters by handle, name or target. **Refresh** reads the runs again.
- **Switch to** makes the selected run the active one, as the picker does. A double-click does the same.
- **Edit Metadata** changes the display name, target and description. The handle and backend stay.
- **Archive** moves a run to the foot of the picker, marked archived; **Unarchive** brings it back. Step 3 still finds an archived run's models.
- The **Delete** button removes a run from Step 2, after a question naming its rounds.

The active run cannot be archived or deleted: switch to another run first.

### What Delete does

Delete moves the run's folder to `artifacts/step2/.trash/`, under the run's handle and the time. It disappears from every list at once, but no file is erased. Nothing empties `.trash` for you: delete it there to free the disk space.

To bring a run back, move its folder back under `artifacts/step2/runs/`, named by its handle again. Its pairs, rounds and models return. Its slice statuses and settings, kept in `step2_state.json`, were removed with it and do not.

A run that another run started from cannot be deleted. The window **Cannot delete — other runs depend on this** lists those runs. Delete them first.

## When Step 2 cannot use the list of runs

Step 2 refuses to save when its list of runs is unusable.

The list of runs is `step2_state.json` at the top of the project folder. In four cases Step 2 saves nothing there. The Run picker says why (hover over it for the whole sentence), and so does the Run summary in Session:

| The picker says | What happened | What to do |
|---|---|---|
| "Step 2 could not read this project's list of runs, so it saves nothing here. Nothing was deleted; keep the folder as it is and ask for help." | The file is damaged. Step 2 keeps a copy beside it, `step2_state.json.corrupt-` and the time, and never writes over it. | Keep the folder as it is and ask for help. |
| "This project has old-layout Step 2 data beside a folder of runs, so Step 2 saves nothing here. Press Browse and pick this same folder to update it." | Data from before runs sits beside a folder of runs. | Press **Browse** in Session, pick the same folder and accept the update. |
| "This project has Step 2 run folders but no list of runs, so Step 2 saves nothing here. Nothing was deleted; keep the folder as it is and ask for help." | Run folders exist without their list. | Keep the folder as it is and ask for help. |
| "The run list could not be opened just now (another program may hold it); close and reopen the project, or press Browse and pick it again." | A backup, sync tool or virus scanner held the file when the project opened. | Close and reopen the project, or Browse to it again. |

A file another program holds for a moment while you work is not damaged. That one save is refused and said once; Step 2 tries again at your next change. A lock never makes Step 2 think no run is active: a switch first checks that the list opens, before anything closes.

## Under the hood

Where runs live on disk, and how Step 2 keeps them apart.

- `step2_state.json`, at the top of the project, holds the active run's handle and one entry per run with its state. An empty handle means no run.
- A project from before runs kept one state in `hitl_state.json`. Updating it makes that state a run named `default`, after a backup.
- Each run has a folder, `artifacts/step2/runs/` and its handle, with `run_manifest.json` (the handle, names, target, description and start) and one folder per view, `lateral` and `axial`.
- Each round has its own folder, as `lateral/round_00`, holding the accepted pairs, the round's predictions and its model.
- An imported pair's source, the run, view, round and name, is recorded in the target round's `round_metadata.json`.
- When a save fails at close, or when you Browse away, Step 2 writes what it could not save to `artifacts/step2/rescue/`, named by the time. It never reads that file back by itself.

## Messages

What the run actions' refusals mean.

| When you see it | What it means | What to do |
|---|---|---|
| "A folder for the run 'nuclei' is already there. Pick another name." | A run folder of that handle exists, in any case. | Type another handle. |
| "The run could not be made: PermissionError: access denied." | The folders could not be written. | Check the project folder and the disk, then press **New Run** again. |
| "Another program had the run list open for a moment, so nothing was made. Press New Run again." | The list of runs was held by another program. | Press **New Run** again. |
| "The run 'nuclei' was made, but Step 2 could not switch to it: PermissionError: access denied. Pick it in the Run picker." | The run exists; the switch failed. | Pick it in the Run picker. |
| "Step 2 could not save the current run, so the switch was cancelled: access denied; check that the workspace folder is still there." | The save before a switch failed; nothing changed. | Check the folder, then switch again. |
| "Step 2 could not save your drawing, so the switch was cancelled: the run's folder could not be used; check that the workspace folder is still there." | The drawing in progress could not be saved. A second button offers "Switch anyway (the drawing is lost)". | Fix the folder and switch again, or switch and draw it again. |
| "The run 'Cell' has no folder any more. Pick another run." | The run's folder was moved or deleted. | Pick another run, or move the folder back. |
| "The switch to the run 'Cell' failed: OSError: disk full." | The switch raised an error. | Read the log in Diagnostics, fix the cause, switch again. |
| "The run 'Cell' was not switched to: the slices on screen belong to no run and could not be asked about." | The question could not be shown, so nothing changed. | Make a **New Run** to keep the slices, then switch. |

## Problems

What to check when runs behave unexpectedly.

### My run is not in the picker

Archived runs come last, after a line. If it is not there either, open **Manage runs…**, set **Filter:** to **All**, and press **Refresh**.

### Delete or Archive is greyed

The selected run is the active one. Switch to another run first, then manage this one.

### Imported pairs did not train in the next round

Imported into the next round's folder, they arrive accepted, and that round trains only finalized slices. Press **Finalize accepted** in the right view before **Train**. Pairs imported into an earlier round's folder train from the next Train on. Check that **Target bucket** matched the view you train.

### I deleted the wrong run

Its folder is in `artifacts/step2/.trash/`. Move it back under `artifacts/step2/runs/` with its handle as the name, then press **Refresh** in **Manage runs…**.

Its pairs and models are back, but not its slice statuses: its slices do not show, and its pairs do not train. To reuse them, copy them into a run with **Import pairs from another run…**, showing **Accepted + finalized**.

### New Run is greyed

Step 2 cannot use the project's list of runs, or the project still has the layout from before runs. See *When Step 2 cannot use the list of runs*.

## Related

The guides around runs.

- [Session](step2_session.md): the project folder and the Run summary.
- [Slices](step2_slices.md): accept and finalize slices, imported ones too.
- [Training setup](step2_training_setup.md): where each round starts.
- [Train a round](step2_round_run.md): train the finalized pairs.
- [Terms used in Step 3](step3_terms.md): the words Steps 2 and 3 share.
