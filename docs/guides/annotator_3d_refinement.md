# Fill between slices — 3D Annotator

<!-- quick card | fill-between-two-slices -->
**Fill between two slices**

> Fix a badly shaped object by drawing only a few slices. Preview fills the ones between.

1. In Curation, press **Open 3D Curation Annotator**. In its Label Navigator, click the object's row; press **2**.
2. In a 2D view (XY, XZ or YZ), draw round the object's edge. Let go: the inside fills.
3. Scroll a few slices on in that view. Press **2**, draw again.
4. Press **Preview**, under Fill between slices. The slices between your drawn ones fill in.
5. Press **Accept** to keep it, or **Refine Further...** to touch it up first.

Tip: Preview only adds to the object you drew on, never over a neighbour. **Save Curation** writes it.

![Draw two outlines, Preview: the gap fills.](media/annotator-interpolate.gif 'rec:41718cf3')

Related: [Reject or clear](#reject-or-clear) · [How it works](#how-the-fill-works) · [Refine](annotator_3d_refine.md)
<!-- /quick -->

<!-- quick card | reject-or-clear -->
**Reject or clear**

> When a fill looks wrong, take back the fill, or every stroke you drew on this object.

1. After a Preview, press **Reject**. The fill goes; your drawn slices stay.
2. Draw one more slice where the fill was wrong, then press **Preview** again.
3. To start the object again, press **Clear Edits**. Its shape before your first stroke comes back.
4. Already accepted? Press **Undo**, beside **Save Curation** in the Step 3 panel.

Tip: **Clear Edits** is grey while a fill waits for **Accept** or **Reject**, and after you select another object.

Related: [Fill between two slices](#fill-between-two-slices) · [The buttons](#the-buttons)
<!-- /quick -->

## How the fill works

Draw an object on a few slices of one 2D view (XY, XZ or YZ). Preview fills the slices between.

Each slice you draw on counts with the object's whole outline there: what you drew plus what was already there.

The method is [SDF interpolation](step3_terms.md#sdf-interpolation). Each drawn slice's outline becomes a 2D [signed-distance map](step3_terms.md#signed-distance-map). For every pixel of that slice, it holds the distance to the outline, one sign inside, the other outside. Between two drawn slices, the two maps are mixed in proportion to how near each one is. A slice a quarter of the way from A to B takes three quarters of A's map and a quarter of B's. Its new outline is where the mix crosses zero. Drawn slices are taken in order, in pairs. Drawings on slices 10, 20 and 30 fill 11 to 19 from the first pair, and 21 to 29 from the second.

Because the mix is linear, the outline changes at an even rate from one drawn slice to the next. A neck, a bulge or a branch between them is invisible to it: draw the slice where the shape changes. The distances are counted in pixels, not microns. In XZ and YZ a pixel through depth counts the same as a pixel across, whatever the voxel size.

The gap between drawn slices is a distance in the tissue. In XY each slice is one Z step. At 2 µm per slice, drawings on slices 10 and 20 leave the mix to fill nine slices across the 20 µm between them. A side slice shows the object's full depth, so you draw its depth profile directly.

The fill only adds. It writes into empty voxels and the object's own, never into a neighbour. Then two tidy steps run over the whole object, on every slice, not only the filled ones. A 3D hole fill closes any cavity sealed on every side. One small [closing](step3_terms.md#opening-and-closing) fills cracks and dents a voxel or two wide. Both only add, into empty voxels, so a Preview can add a few voxels on slices you never drew. To make an object smaller, press the **1** key and erase it on each slice. Or use the Refine tab: **Dilate/Erode** with a negative radius, or **Smooth**.

It reads the outlines you drew, not the image. A smooth shape fills well from two or three slices. A branch or a thin neck needs a slice where it changes.

To cut an object in two, use the Reshape tab. To join two, use **Merge Into…** in the Label Navigator.

## Fill between two slices

Draw on two or more slices of one view, then let Preview fill the gap.

1. In Curation, press **Open 3D Curation Annotator**. In its Label Navigator, click the object's row: the views go to it. Press the **2** key for the brush.
2. In one 2D view (XY, XZ or YZ), draw round the object's edge on one slice. When you let go, the inside of the loop fills.
3. Scroll a few slices on in the same view. Press the **2** key again (the brush stops after each loop) and draw it again. Slices side by side leave no gap to fill.
4. Press **Preview**, under Fill between slices on the annotator panel. The slices between your drawn ones fill in. The line under the buttons says how many.
5. Press **Accept** to keep the fill. Or press **Refine Further...** to open the Refine tab on it first.

You can draw in two views: each view with two or more drawn slices fills on its own, XY first, then XZ, then YZ. A later view reads its drawn slices as the earlier fill left them, and every fill only adds.

**Check the result.** Scroll through the slices in each 2D view. In a view across the filled slices, a straight mix shows as roughly straight sides between the drawn slices.

**After Accept.** The object's tier in the Label Navigator becomes curated. The brush moves on to a number not yet used in this patch. So a stray stroke cannot add to the object you just accepted: a new stroke starts a new object. Click a row to keep working on one. **Save Curation** writes the change to the file; until then **Undo** takes it back.

**If it goes wrong:** [Messages](#messages)

## Reject or clear

Reject takes back the fill; Clear Edits takes back your strokes as well.

1. Press **Reject** after a Preview. The fill goes; your drawn slices stay.
2. Draw more slices if needed, then press **Preview** again.
3. Press **Clear Edits** to take back every stroke on this object since you selected it. Its shape before your first stroke comes back. An object you drew from nothing goes from the Label Navigator.

**Check the result.** The line under the buttons says what was taken back.

**After Refine Further.** On the Refine tab, **Discard** takes back the fill and the refine together. Your drawn slices stay.

**If it goes wrong:** [Messages](#messages)

## The buttons

Each button works only when it has something to act on.

| Button | What it does | Works when |
|---|---|---|
| **Preview** | Fills the slices between your drawn ones, then runs the hole fill and the closing over the whole object. | Always, except during Refine Further. With fewer than two slices in one view, it says so. |
| **Accept** | Keeps the fill and moves the brush to a number not yet used in this patch. | After a Preview. |
| **Reject** | Takes back the fill and the tidy steps; your drawn slices stay. | After a Preview. |
| **Refine Further...** | Opens the Refine tab on the filled object. Its Accept keeps both; Discard takes both back. | After a Preview. |
| **Clear Edits** | Takes back every stroke on this object since you selected it. | After your first stroke, until you select another object. Grey while a Preview waits. |

With **Auto-advance** ticked in the Label Navigator, Accept also selects the first review, bad or garbage row in its list.

## Messages

The line under the buttons says what happened. Each message, what it means and what to do:

| When you see it | What it means | What to do |
|---|---|---|
| "Drawing on label 12. Preview to interpolate, or Clear Edits to undo." | You drew on object 12; nothing is filled yet. | Draw another slice in the same view, then Preview. |
| "Label 12: draw it on two slices of one 2D view first." | Preview needs two drawn slices in one view. | Draw a second slice of the same object, in the same 2D view. |
| "Label 12: 9 slices filled. Accept, Reject or Refine Further." | The fill is shown and waits for you. | Accept, Reject or Refine Further. |
| "Accepted label 12. Now on label 13." | The fill is kept, and the brush moved on. | A new stroke now starts object 13. Click a row to edit another object. |
| "Interpolation rejected. Your strokes are kept; Clear Edits removes them." | The fill is gone; your strokes stay. | Draw more, or Clear Edits. |
| "Edits cleared for label 12. Original shape restored." | Your strokes are taken back. | — |
| "Refine mode: label 12. Use the Refine tab → Accept or Discard." | Refine Further opened the Refine tab on the fill. | Finish on the Refine tab. |
| "Accepted refined label 12." | The fill and the refine are kept. | — |
| "Fill and refine taken back. The slices you drew stay." | Discard on the Refine tab took both back. Your drawn slices stay. | Preview again, or Clear Edits. |
| "Accept or reject the open edit first." | A Reshape, Refine, Add or Merge waits for its Accept. | Finish it there. |
| "Finish refine first (Accept or Discard in the Refine tab)." | A Refine Further step waits. | Accept or Discard there. |
| "Finish or close Batch Refine first." | Batch Refine is open. | Finish it. |
| "Use Reject to undo interpolation preview." (Clear Edits) | A fill preview waits. | Press Reject. |
| "Use Discard to leave the Reshape result." (Clear Edits) | A Reshape waits for its Accept. | Discard it on the Reshape tab. |
| "Use Discard to undo the refine preview." (Clear Edits) | A Refine step waits for its Accept. | Discard it there. |
| "No edits to clear." | Nothing drawn on this object since you selected it. | — |
| "Label pinned to 13." | A patch was opened: the brush is set to a number not yet used in this patch, so a stroke starts a new object. | — |

## Problems

What to check when the fill comes out wrong.

### A fill looks blobby

The two drawn outlines are too far apart, or too different, for a straight mix. The mix changes the outline at an even rate, so it cannot follow a neck, a bulge or a turn between them. Draw a slice midway, where the shape changes. Or draw in a side view, where the object's profile through depth is visible.

### The fill added voxels on slices I never drew

That is the tidy step: the 3D hole fill and the one closing run over the whole object. They only add, into empty voxels, and close small cracks and dents. Press **Reject** to take them back with the fill.

## Related

The other tools that change one object's shape.

- [Refining the shape of one object](annotator_3d_refine.md): the Refine tab, which **Refine Further...** opens.
- [Reshaping an object](annotator_3d_reshape.md): cut one object in two or more.
- [3D Curation Tools](annotator_3d_main.md): the brush, the eraser and the keys.
- [Label Navigator](annotator_3d_navigator.md): pick the object, and **Merge Into…**.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
