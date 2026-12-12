# Session — the workspace and the patches

<!-- quick card | the-workspace -->
**Open a workspace**

> Press Browse under Workspace and pick a project folder: Step 2 reads its patches and opens its active run.

1. Under **Workspace**, press **Browse** and pick the project folder you used in Step 1.
2. Step 2 lists the folder's patches and opens its active run.
3. The patch you last worked on in that run loads again.
4. No run yet? Press **New Run** in Curation.
5. Steps 1, 3 and 4 read the same folder.

Tip: When you come to Step 2, it takes the folder the other steps use. Browse only to change it.

Related: [The workspace](#the-workspace) · [Start a run](step2_run_management.md)
<!-- /quick -->

<!-- quick card | the-patch-folder -->
**Read patches from another folder**

> Pick another folder of patch files: the patch lists and the 2D annotator then read from it.

1. By default, **Patch folder** holds the patches Step 1 cut into the workspace.
2. To use other patches, press **Browse** beside **Patch folder** and pick their folder.
3. Step 2 lists every .tif, .tiff and .npy file in it.
4. After a new extraction in Step 1, press **Refresh** to list the new patches.

Tip: If your folder goes missing, Step 2 falls back to Step 1's patches. Your choice returns with the folder.

Related: [The patch folder](#the-patch-folder) · [Load a patch](step2_patches.md)
<!-- /quick -->

<!-- quick card | what-a-row-shows -->
**See where each patch stands**

> Read a patch's progress in the active run from its row in the Session list.

1. The picture is the patch's middle slice. The line beside it gives axes, size and channels.
2. That line ends with how many slices you have curated in the current view.
3. The next line is the voxel size. The amber word voxels means none is set.
4. Icons and numbers count its slices by status: predicted, curating, accepted, finalized, trained.
5. The coloured strip under the row shows the same counts.

Tip: This list only shows. Click a patch in the **Patches** list of Curation to work on it.

Related: [What a row shows](#what-a-row-shows) · [How a slice travels](step2_slices.md#how-a-slice-travels)
<!-- /quick -->

<!-- quick card | run-summary -->
**Read the run summary**

> Check what the next Train writes and what it learns from, per view of the active run.

1. The first line names the active run, its description and the pairs saved in it.
2. **Last round** is the round trained last; **Next round** is the one Train writes next.
3. **Pairs already trained on** counts the pairs earlier rounds used, in the current view.
4. **Last model** names the model the last round made.
5. Switch or make runs with the run row at the top of Curation.

Tip: A dash means no round yet. Rounds count from 0, as their folders do.

Related: [Run summary](#run-summary) · [Switch runs](step2_run_management.md#the-run-picker)
<!-- /quick -->

Session shows the project folder, where the patches come from, how far each patch has come, and what the active run trains next. Nothing here changes your data.

## How Session works

Session is where Step 2 finds its folder and patches.

The workspace is the project folder all steps share. In Step 1 you cut patches from your image stack into it. A patch is a 3D crop of the stack, saved as one file with its channels. Step 2 lists every patch here, read-only, and again in Curation, where you pick one to work on.

Step 2 trains two [Cellpose 2D models](step3_terms.md#cellpose-2d-model), lateral and axial: see [How the two views work](step2_curation_progress.md#how-the-two-views-work). A slice's image and its corrected mask, saved together, make one training pair.

Everything Step 2 saves belongs to a run: your slices, their pairs, the rounds and the models. A new project has no run until you make one with **New Run** in Curation. Until then Step 2 saves nothing in the folder. Predict, Accept, Finalize accepted, Train and the 2D annotator ask you to make a run first.

The **Run summary**, the last block, says what the active run trains next. Its numbers change with the view switch in Curation.

## The workspace

Which project folder Step 2 reads and writes.

The line under the "Workspace" title says what the folder is for: "The project folder every step reads and writes. Shared with Steps 1, 3 and 4." With no folder yet, the field reads "Pick the project folder…".

When you come to Step 2, it takes the folder the other steps already use, without asking anything. When you Browse in another step, Step 2 follows, unless you picked a folder here yourself.

### Opening another folder

1. Press **Browse** under **Workspace** and pick a folder.
2. Step 2 saves the project you leave, then closes its patch and the 2D annotator.
3. A folder from before runs existed gets an offer to update its layout. **Migrate Now** makes a backup, then updates it.
4. Step 2 reads the folder's active run and reloads the patch you last worked on in it.
5. A folder with no run shows a short welcome, then opens **New Run**. You may cancel; nothing is saved until a run exists.

The other steps then use the folder you picked.

## The patch folder

Where the patch lists and the 2D annotator read patches.

The line under the "Patch folder" title says so: "Where the patch list and the 2D annotator read patches from." Before a workspace is picked it reads "Pick a workspace first; then Step 1's patches are used unless you Browse."

You normally leave it alone. Step 2 uses the patches Step 1 extracted, in `artifacts/step1/patches` of the workspace, once that folder holds a .tif file. A faint line under the field then says so, for example "Using the patches from Project Setup · 15 patches."

**Browse** points Step 2 at another folder. Step 2 lists every .tif, .tiff and .npy file there and remembers the folder with the run. If that folder goes missing, as on a copied project or an unplugged drive, Step 2 shows Step 1's patches again. Your choice is kept and wins again when the folder is back.

**Refresh** reads the folder again. Press it after you extract more patches in Step 1; nothing else changes.

## The patch list

The Session list holds every patch in the patch folder.

The line under the "Patches" title says what it is for: "Patches you extracted in Step 1 (Project Setup), with where each one stands. You pick the patch to curate in Curation."

A count sits above the rows, for example "15 patches · 4 in a trained round · 2 finalized · 8 in progress · 1 not started". Each patch counts once, in the first of these that fits, over both views:

- *in a trained round*: at least one of its slices trained a round model.
- *finalized*: at least one slice waits for the next Train.
- *in progress*: it has slices, none finalized or trained.
- *not started*: it has no slice in this run.

An empty list says "No patches yet." and "Pick a workspace, or Browse to a patch folder." The list shows two to four rows and scrolls inside itself.

## What a row shows

Each row is one patch and its progress in the active run.

| Part of the row | What it tells you |
|---|---|
| The picture, on the left | Which patch it is. |
| The name | The patch file's name. |
| The second line | Axes, size in Z × Y × X, channels, and how far it is curated. |
| The third line | The voxel size and where it came from. |
| The status counts | How many of its slices sit at each status. |
| The chips | Slices per view, and its newest trained round. |
| The strip along the foot | The status counts as shares of all its slices. |

**The second line.** For example `CZYX · 124 × 240 × 240 · 2 ch · 2 of 124 lateral slices curated`. CZYX is the axis order: channels, depth, height, width. The patch is 124 slices of 240 × 240 pixels, in 2 channels.

A slice counts as curated once you have drawn on it or moved it further; a slice Cellpose only predicted does not. In the lateral view the total is the number of Z slices. In the axial view it is the height plus the width: every XZ and every YZ slice.

**The third line.** It reads, for example, "0.52 × 0.52 × 0.52 µm (from Step 1)", "0.52 × 0.52 × 0.52 µm (from the file)" or "0.52 × 0.52 × 0.52 µm (set by you)". Step 2 trains in pixels and does not use it.

With no voxel size it shows the amber word "voxels". Hover over the row: "No voxel size — features are measured in voxels. Set one in Step 1 (Project Setup)."

**The status counts.** One icon and number per status the patch has, in the view you are on. A patch with no slice in this run says "no records yet" instead. A patch with slices only in the other view shows its icons dimmed. The five statuses and their colours are in [How a slice travels](step2_slices.md#how-a-slice-travels).

**The chips.** `lat 2` and `ax 5` count the slices with a status in each view, both always shown. A round chip, such as `round_01`, names the newest round one of its slices trained, in the current view. The other view's round carries its view, as in `ax round_00`.

**The picture.** Hover over it: "The middle slice of the raw patch: channel 0 magenta, channel 1 green, a third channel blue; one channel in inferno." It is the same in both views and every run, and has no masks on it. While it is drawn the hover says "The picture of this patch is being drawn."

## Run summary

The Run summary is the active run in numbers, per view.

The line under the title: "The active run: what the next round writes and what it trains on." Then the run's name, its description and the pairs saved in it. A table follows, one column per view, "Lateral (XY)" and "Axial (XZ/YZ)":

| Row | What it tells you |
|---|---|
| Last round | The round trained last in that view; a dash before the first. |
| Next round | The round the next Train in that view writes. |
| Pairs already trained on | The pairs earlier rounds of the current view used. |
| Last model | The last round's model, as the run's name and its round. |

Rounds are numbered as on disk: a run's first round is round 0, its folder `round_00`. **Pairs already trained on** is counted for the current view only. The other column shows a dash; hover over it: "Shown for the active view."

The foot points elsewhere: "Switch or create runs with the run row at the top of Curation. Slice counts by status are in Curation → Curation progress; the GPU is in Diagnostics."

### The run's name

With no folder yet, the block reads "No workspace yet." and "Pick one above, then make a run with New Run in Curation." In its place the run's name can read:

| Name | What it means |
|---|---|
| "No run yet" | The project has no run. Make one with **New Run** in Curation. |
| "None active" | The project has runs, but none is active. Pick one in the Run picker. |
| "Run list unreadable" | Step 2 cannot read the project's list of runs, so it saves nothing. |
| "Old layout, update with Browse" | Data from before runs sits beside a folder of runs. |
| "Run folders without a run list" | Run folders exist, but their list is missing. |
| "Run list busy" | Another program held the list of runs when the project opened. |

The Runs guide says what to do in each case: [When Step 2 cannot use the list of runs](step2_run_management.md#when-step-2-cannot-use-the-list-of-runs).

## While a round trains

A training round makes Session read-only. Its amber line reads, for example, "Round 3 (lateral) is training — the workspace and the patch list are read-only until it finishes." See [Train and Cancel](step2_round_run.md#train-and-cancel).

## Under the hood

Where Step 2 keeps what Session shows.

- `step2_state.json`, at the top of the workspace, is the list of runs and each run's state: slice statuses, the model choice, the settings, the view, the patch folder you picked and the last patch.
- A project from before runs kept its state in `hitl_state.json`. **Migrate Now** turns it into a run, after a backup.
- Each run's slices, pairs, rounds and models live in `artifacts/step2/runs/` under the run's name.
- The pictures are kept in `artifacts/step2/thumbs/patches`, one small PNG per patch, shared by every run. Deleting the folder is safe: they are drawn again. A .npy patch gets no picture.
- Step 2 reads only a patch file's header to fill its row, in the background. The pixels load when you pick the patch in Curation.
- The voxel sizes come from `patch_spacing.json` at the top of the workspace, which Steps 1, 3 and 4 write.

## Messages

What Session's refusals and warnings mean.

| When you see it | What it means | What to do |
|---|---|---|
| "No run yet — click New Run to start training." | The project has no run, so Step 2 saves nothing in it. | Press **New Run** in Curation. |
| "Pick a workspace first." | An action needs a project folder. | Press **Browse** under **Workspace**. |
| "Step 2 could not save its state just now; your work is still open. It will try again at your next change." | A save of the run's state failed; what you did is still in memory. | Keep working. If it repeats, check the workspace folder and disk space. |
| "Step 2 could not save the project you left, so its unsaved state was put in artifacts/step2/rescue/20261211T101500123456Z.json." | Browse left a project whose save failed. Its unsaved state went to a rescue file. | Keep the file. Reopen that project, check what is missing, and ask for help to put it back. |
| "Step 2 could not save the project you left, and the rescue copy failed too; its unsaved changes are lost." | Neither the save nor the rescue copy worked. | Reopen that project and check its last changes. |
| "A drawing that could not be saved was not kept." | A drawing that failed to save stayed behind in the project you left. | Draw it again in that project. |

## Problems

What to check when Session looks wrong.

### The patch list is empty

Step 1 has not extracted a patch into this workspace yet, or the patch folder is wrong. Extract patches in Step 1 and press **Refresh**, or **Browse** to your folder of .tif patches.

### A row says voxels in amber

The patch has no voxel size. Step 2 trains in pixels, so its rounds are not affected. Set the size in Step 1 before you measure in Steps 3 and 4; Step 3's **Set spacing…** works too.

### A row has no picture

Hover over the dark square: it says why. A file whose axes do not fit says "No picture: The patch's axes are not ZYX, CZYX or ZCYX, so no picture is drawn." A .npy patch never gets one.

### Browse is greyed

A round is training. Wait for it, or press **Cancel** in Training.

## Related

The other Step 2 guides that build on Session.

- [Runs](step2_run_management.md): make, switch, import into and archive runs.
- [Patches](step2_patches.md): load a patch and open the 2D annotator.
- [Slices](step2_slices.md): the five statuses, Accept and Finalize accepted.
- [View and Curation progress](step2_curation_progress.md): the two views and the counts.
- [Terms used in Step 3](step3_terms.md): the words Steps 2 and 3 share.
