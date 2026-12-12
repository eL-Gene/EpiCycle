# Curate a patch in five moves

One patch, start to finish: find your objects (cells, nuclei, whatever you segmented) that look wrong, fix them, and save. Once finalized, the patch is 3D training data, so what you leave in it is what the next model learns. Every button is named where it sits.

**1. Load the patch and measure it.** In the Curation section, **Curate**, at the top left, lists your reconstructed patches. Click yours: it loads into the 3D view. Under **QC Features**, press **Extract**, and wait until the busy bar under the plot stops. Each object is now one point on the QC plot. It also has a [QC score](step3_terms.md#qc-score): a higher score means less like the rest. And it has a tier, one of curated (checked by you), good, review, bad or garbage. The first Extract sets the tiers at the score's quartiles: see [QC tiers](step3_curation_qc_features.md#qc-tiers).

**2. Find the objects that look wrong.** The plot colours each point by its QC score: blue is typical, red least like the rest. The colours follow the score's [rank](step3_terms.md#rank-scale) within the patch, so red marks the last few percent of this patch, not a fixed bad value. Turn on **Lasso** above the plot and drag a loop round the red points. The 3D view then shows those objects alone. To give them a tier, pick it in the list beside **Assign**, at the foot of the plot column. Then press **Assign**. **Undo assign** takes it back. Careful: dragging a tier line on the **Histogram** tab, under the plot, re-sorts every object that is not curated. That includes objects you tiered by hand.

**3. Open the annotator.** Press **Open 3D Curation Annotator**. The three side views (XY, XZ, YZ) open, and the Label Navigator lists every object with its tier. Untick the tier ticks C (curated), G (good) and Ga (garbage): only review and bad objects stay. Pick **Score (asc)** to sort by QC score, lowest first. The objects least like the rest end up at the bottom, followed by any not scored yet: click the last scored row and step up with ◀. Click a row: the views go to that object. If it is fine, press **Mark Good**. If it is not a real object, press **Delete Label**.

**4. Fix the shape.** Click the object's row in the navigator first. Then press **Advanced Features...** on the annotator panel for the dock with the tools.

- Two objects joined in one: on the **Reshape** tab, press **Start**. Paint a blob inside one of them, press **Add marker**, then paint one in the other. Press **Preview**, then **Accept**. **Discard** puts the object back whole. The [Reshape guide](annotator_3d_reshape.md) has the details.
- A wrong outline: on the **Refine** tab, pick a **Method**, press **Preview**, then **Accept** or **Discard**. See the [Refine guide](annotator_3d_refine.md).
- A shape to draw by hand: press `2` to paint. Draw the right outline on two or more slices of one side view. A closed outline fills itself. Under Fill between slices on the annotator panel, press **Preview**: it turns each drawn outline into a signed-distance map and blends them, slice by slice ([SDF interpolation](step3_terms.md#sdf-interpolation)). Only the slices between your strokes fill in, and no voxel of another object changes. Then press **Accept**, or **Reject** (your strokes stay), or **Clear Edits** (back to the old shape). See [Fill between slices](annotator_3d_refinement.md).

**5. Save.** Press **Save Curation**, under the patch list. When it greys out again, the objects and their tiers are saved to file.

## What saves what

Which button writes what to file, and what each Undo takes back.

- **Save Curation** writes your edits and your tiers to file.
- **Commit Triage** deletes every object in the garbage tier, then saves. Nothing brings them back. Bad objects are never deleted.
- **Accept Volume** saves, then sets the patch to accepted: new Predict and Reconstruct runs skip it. It is not a lock: **Open 3D Curation Annotator** sets the patch back to curating. You need neither **Accept Volume** nor **Finalize Labels** to keep your edits: **Save Curation** keeps them.
- **Finalize Labels** saves, then lists the patch in Model Refinement as training data.
- **Undo**, beside **Save Curation**, takes back the last edit, delete or navigator mark, one at a time. It does nothing while an edit still waits for Accept or Discard.
- Ctrl+Z in a side view undoes only napari's own stroke, and Step 3 never sees it. Use **Undo**.
- The **Undo** on the Reshape tab removes only the last marker.
- **Undo assign**, under the plot, takes back tier changes made on the plot. Any edit in the annotator clears it.

## Related

The full guides of the buttons and tools these moves use.

- [Curate](step3_curation_curate.md): open, save, accept, finalize, reset and undo.
- [QC Plot](step3_curation_qc_plot.md): the lasso, the tiers and **Assign**.
- [Label Navigator](annotator_3d_navigator.md): the table of objects, marks and deletes.
- [Reshaping an object](annotator_3d_reshape.md): split two objects joined in one.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
