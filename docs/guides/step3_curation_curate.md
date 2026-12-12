# Curate

<!-- quick card | how-it-works -->
**Curate in five moves**

> Fix your objects (cells, nuclei, whatever you segmented) that look wrong, so the patch trains a better model.

1. In Curation, click your patch under **Curate**, top left. It loads into the 3D view.
2. Under **QC Features**, press **Extract**. Each object gets a QC score and a tier.
3. Press **Open 3D Curation Annotator**. In its Label Navigator, click a review or bad row: the views go there.
4. Fix it under **Advanced Features...**: **Reshape** splits joined objects, **Refine** corrects outlines. Junk? Press **Delete Label**.
5. Press **Save Curation**. When it greys out again, your changes are in the file.

Tip: Tiers run curated (checked by you), good, review, bad, garbage. A higher QC score means less like the rest.

Related: [Fix the review and bad objects](step3_curation_qc_plot.md#common-workflows) · [Five moves in full](step3_curate_five_moves.md) · [Open and save](#open-and-save)
<!-- /quick -->

<!-- quick card | open-and-save -->
**Open and save**

> Edit a patch's objects in the 3D annotator, then save them: only saved changes last.

1. Click the patch in the list under **Curate**. It loads into the 3D view.
2. Press **Open 3D Curation Annotator**. Three side views (XY, XZ, YZ) open with its panel of tools.
3. On that panel, **Label Navigator...** opens the table of objects. **Advanced Features...** opens Reshape, Refine and Add.
4. Accept an edit, set a tier or delete an object: **Save Curation** turns clickable. The change is not in the file yet.
5. Press **Save Curation**. It writes the objects and their tiers to file, then greys out again.

Tip: Switching patch with unsaved changes asks first: Save, Discard or Cancel. Reopening a patch brings back what you saved.

Related: [Accept and finalize](#accept-and-finalize) · [Label Navigator](annotator_3d_navigator.md)
<!-- /quick -->

<!-- quick card | accept-and-finalize -->
**Accept and finalize**

> Sign off a finished patch. Accept keeps it safe from new runs; Finalize also makes it training data.

1. Press **Accept Volume** when you are done editing. It saves, and the patch's row reads accepted.
2. An accepted patch is protected: new Predict and Reconstruct runs skip it, so your objects stay.
3. To train on these objects, press **Finalize Labels**. It saves, and the row reads finalized. Accept first is optional.
4. The patch now shows in the list of Model Refinement, the next section of the Step 3 panel. It is protected too.

Tip: Neither button locks the patch. Opening it in the annotator sets its row back to curating, unprotected. It leaves Model Refinement until you finalize again.

Related: [Open and save](#open-and-save) · [Reset and undo](#reset-and-undo)
<!-- /quick -->

<!-- quick card | reset-and-undo -->
**Reset and undo**

> Take back your last change with **Undo**. Or, if the 3D objects are past fixing, rebuild them.

1. Press **Undo**, beside **Save Curation**: it takes back the last edit, delete or navigator mark.
2. A Reshape, Refine or Add result waits for Accept or Discard? **Undo** does nothing until you press one.
3. To start over, click the patch's row and press **Reset to Predicted**. A question window lists what is lost.
4. Press Yes. The 3D objects, your edits and the feature table with tiers are deleted, unsaved changes too.
5. Only the 2D predictions stay. Run Reconstruct again in Predict + Reconstruct.

Tip: **Undo** has nothing left to take back after a patch switch, Extract, **Commit Triage** or Reset. Nothing undoes a Reset.

Related: [Accept and finalize](#accept-and-finalize) · [Messages](#messages)
<!-- /quick -->

<!-- quick card | commit-triage -->
**Commit the triage**

> Delete every garbage object in one go, so junk is gone before the patch becomes training data.

1. Press **Open 3D Curation Annotator**. Its Label Navigator lists every object with its tier.
2. Untick the navigator's tier ticks C, G, R and B: curated, good, review, bad. Only garbage objects stay.
3. Click each row: the views go to that object. A real one? Press **Mark Good**, or **Mark Bad** to fix it later.
4. Press **Commit Triage**, at the bottom of Curation's left column. It asks nothing first.
5. The garbage objects leave the views. Bad objects are never deleted.

Tip: Check first: the first Extract puts the quarter with the highest QC score in garbage. A higher score means less like the rest.

Related: [Move the tier lines](step3_curation_qc_plot.md#histogram) · [Mark or delete](annotator_3d_navigator.md#marks-and-deletes) · [Reset and undo](#reset-and-undo)
<!-- /quick -->

## How it works

Curate is where you fix your objects (cells, nuclei, whatever you segmented) in one patch by hand. A finalized patch becomes 3D training data for Model Refinement, so what you leave in it is what the next model learns. Click a patch in the list, open it in the 3D annotator, edit, and save. Accept and finalize come last. Each step is its own button; the saved objects, tiers and status words live in the workspace folder and come back when you reopen it.

The list holds patches that have a reconstruction: the 3D objects built from the 2D predictions in Predict + Reconstruct. The status word on each row moves from reconstructed (built, not opened yet) to curating (opened in the annotator). Then it moves to accepted (signed off) and finalized (training data).

Every object has one of five tiers: curated, good, review, bad or garbage. Curated means checked by you, or edited in the annotator. The first Extract sets the tiers from the [QC score](step3_terms.md#qc-score), at its quartiles: see [QC tiers](step3_curation_qc_features.md#qc-tiers). A higher QC score means less like the rest. A later Extract keeps the tiers you have. A mark is a tier you set in the Label Navigator, with **Mark Good**, **Mark Bad** and the like.

## Open and save

Edit a patch's objects in the 3D annotator, then save them: only saved changes last.

1. Click the patch in the list under **Curate**. It loads into the 3D view. With the annotator open, a click on another row switches patch, and you are asked about unsaved changes first.
2. Press **Open 3D Curation Annotator**. The three side views (XY, XZ, YZ) and the annotator's panel of tools open. The row now reads curating.
3. On the annotator panel, press **Label Navigator...** for the table of objects, with their tiers, marks and deletes. Press **Advanced Features...** for the dock with **Reshape**, **Refine** and **Add**. Each has its own `?`.
4. Edit. Accept an edit, set a tier or delete an object: **Save Curation** turns clickable. The change is not in the file yet.
5. Press **Save Curation**. It writes the objects and the feature table to file. The feature table holds each object's QC features, score and tier. Press it as often as you like.

The Label Navigator opens by itself when the patch has review, bad or garbage objects. Otherwise, press **Label Navigator...**.

**Check the result.** **Save Curation** greys out again once everything is written. The row tags then include ed: edits saved in this session.

**If it goes wrong.** Outlines in 2-voxel steps, or thin objects gone after a save? **Downsample patches 2× on load**, above the list, was ticked. It curates a copy at half size, and Save writes it back at full size. The copy merges every block of 2 × 2 × 2 voxels into one. The image takes the block's mean. The objects take the middle of the block's eight sorted label IDs, a quick stand-in for the majority. An object that fills five or more of the eight voxels always keeps its block; a thinner one may lose it. Save copies each half-size voxel back into a 2 × 2 × 2 block, hence the 2-voxel steps. Objects only a voxel or two thick can vanish, and their rows read deleted. To smooth the outlines, reopen at full size. Then run a Smooth recipe with **⚙ Batch Refine…** in the Label Navigator.

## Accept and finalize

Sign off a finished patch. Accept keeps it safe from new runs; Finalize also makes it training data.

1. Press **Accept Volume** when you are done editing. It saves any unsaved changes, then the row reads accepted. An accepted patch is protected: new Predict and Reconstruct runs skip it. This step is optional.
2. Press **Finalize Labels** to make the objects training data. It saves too, then the row reads finalized. It also works on a patch you never opened, which makes the reconstruction, uncurated, training data: do that only for a patch you trust as it is.

The status line under the busy bar, at the foot of the plot column, says the same. It reads *Accepted: …* or *Finalized: …*.

**Check the result.** A finalized patch is listed in Model Refinement, the next section of the Step 3 panel. There its objects train a model. It is protected too: its Predict + Reconstruct row reads *protected*.

**What training reads.** Model Refinement cuts its training slices from the finalized patch's saved objects, whatever their tiers: a tier is a note for you, not a filter. Review and bad objects are trained on as they stand, so fix or delete them before you finalize. Only **Commit Triage** removes garbage.

**If it goes wrong.** Neither button is a lock. **Open 3D Curation Annotator** sets the row back to curating, and the patch is no longer protected. It also leaves Model Refinement's list. Edit, then finalize again.

## Reset and undo

Take back your last change with **Undo**. Or, if the 3D objects are past fixing, rebuild them.

1. Press **Undo**, beside **Save Curation**, to take back the last edit, delete or navigator mark. It goes back up to 20 steps. **Undo assign** takes back tier changes made on the plot: **Assign**, or a tier line dragged on the histogram.
2. To start over, click the patch's row and press **Reset to Predicted**. Ctrl+click adds more rows.
3. A question window lists what will be lost. Press Yes.
4. Run Reconstruct again in Predict + Reconstruct before you curate the patch.

**Reset to Predicted** deletes the patch's reconstruction, its edits and its feature table, tiers included. Unsaved changes are lost too: Reset does not save first. The patch goes back to predicted: 2D predictions only, no 3D objects. It leaves this list.

**Check the result.** The row is gone from this list. In Predict + Reconstruct, the patch reads predicted.

**If it goes wrong.** After a patch switch, an Extract, **Commit Triage** or a Reset, **Undo** has nothing to take back. Nothing undoes a Reset. While an open edit waits for Accept or Discard, **Undo** does nothing. The status text above the plot says "Accept or reject the open edit first." Ctrl+Z in a side view undoes only napari's own stroke, and Step 3 never sees it. Use **Undo**.

## Commit Triage

Delete every garbage object in one go, so junk is gone before the patch becomes training data.

1. Open the patch in the annotator. Its Label Navigator lists every object with its tier.
2. In the navigator, untick the tier ticks C, G, R and B: curated, good, review, bad. They sit under the Find ID(s) field. Only garbage objects stay listed.
3. Click each row to see that object. Keep any real one: press **Mark Good**, or **Mark Bad** to fix it later.
4. Press **Commit Triage**, at the bottom of Curation's left column.

Check the garbage list before step 4. The first Extract puts the quarter of objects with the highest QC score in garbage. A higher score means less like the rest, not worse by itself: on a clean patch, most of that quarter are real objects.

**Commit Triage** deletes every object in the garbage tier from the patch. Then it writes the objects and the feature table, unsaved edits and tiers included. It asks nothing first, and it clears **Undo** and **Undo assign**. Bad objects are never deleted.

**Check the result.** The garbage objects leave the views and the Label Navigator. While it runs, the status line under the busy bar reads *Committing triage (removing garbage, saving)…*.

**If it goes wrong.** Nothing brings the objects back. Check the garbage list before you press it.

## The list

The list shows the patches that are reconstructed, curating, accepted or finalized. Each row has the patch picture, its name, its status and its object count per tier. The row tags follow the status. ✔QC means the patch has a feature table from **Extract**. The tag ed means you saved edits to it in this session. The patch loaded in the 3D view has an amber bar on its left.

A patch whose file is gone keeps its row, with the amber line *The patch file is missing.* A click on that row loads nothing. Right-click any other row for **Show prediction…** and **Model details…**.

## Messages

The status text above the plot says why a button cannot run now. Each message, what it means and what to do:

| When you see it | What it means | What to do |
|---|---|---|
| "Reset waits for the running job. Try again after it." in the status text above the plot | **Reset to Predicted** was pressed while a long job runs. | Press it again when the busy bar stops. |
| "Accept or reject the open edit first." in the status text above the plot | An edit waits for Accept or Discard in the annotator. | Accept or Discard it, then press the button again. |
| "Extract refused: this patch has unsaved curation edits. Save Curation first, or switch patch and choose Discard." on the plot | The patch has unsaved edits, and Extract reads the saved file. | Press **Save Curation**, then **Extract**. |

## Problems

What to check when a button does nothing or your edits seem lost.

### A button does nothing

An edit is still open in the annotator, or a job is running. Read the status text above the plot. Then press Accept or Discard on the edit, or wait for the job.

While a long job runs, the Curate buttons grey out, and so do the QC Features buttons and the plot. Long jobs are loading a patch, Extract, **PCA**, **Cluster**, **UMAP** and **tSNE**, saving, Commit Triage, predicting and training. The busy bar under the plot runs, and the status line under it names the job. **Reset to Predicted** stays clickable, but the status text above the plot says "Reset waits for the running job. Try again after it."

An open edit is one that waits for Accept or Discard in the annotator. It can be a Reshape split, a Refine step or a fill between slices. A merge, an Add box and Batch Refine count too. While one is open, six buttons do nothing: **Save Curation**, **Commit Triage**, **Undo**, **Accept Volume**, **Finalize Labels**, **Reset to Predicted**. The status text above the plot says "Accept or reject the open edit first." Panning, zooming and rotating stay live.

### Extract asks you to save first

The plot says "Extract refused: this patch has unsaved curation edits. Save Curation first, or switch patch and choose Discard." Press **Save Curation**, then **Extract**.

### Edits are gone after reopening

They were not saved. Press **Save Curation** before you leave the patch. A patch switch asks first; Discard drops the changes.

### Objects vanished after saving

The patch was opened with **Downsample patches 2× on load** ticked. See Open and save above.

## Related

The guides for measuring, sorting and fixing the objects, and for what finalized patches are for.

- [Curate a patch in five moves](step3_curate_five_moves.md): one patch, start to finish.
- [QC Features](step3_curation_qc_features.md): measures the objects you plot.
- [QC Plot](step3_curation_qc_plot.md): sorts objects into tiers with the plot, the histogram and **Assign**.
- [Feature catalogue](step3_feature_catalogue.md): every measured feature, with its equation.
- [Label Navigator](annotator_3d_navigator.md): the table of objects, with marks and deletes.
- [3D Curation Tools](annotator_3d_main.md): the annotator's side views, keys and brush.
- [Patch Selection](step3_model_refinement_patch_selection.md): Model Refinement, what finalized patches are for.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
