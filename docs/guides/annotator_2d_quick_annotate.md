# Quick Annotate — 2D HITL Annotator

<!-- quick card | segment-and-accept -->
**Segment a slice**

> Let the model draw a first guess of every object (cell, nucleus, whatever you segmented) on one slice.

1. In Curation, load a patch and press **Open 2D annotator**.
2. In the XY view, move to a slice with clear objects: Ctrl+scroll, or the slider under the view.
3. Press **Segment XY**. Masks appear on the slice, and it turns predicted in **Slices**.
4. For a side slice, move the XZ or YZ view and press **Segment XZ** or **Segment YZ**.
5. The model is the one **Model** picks in Curation.

Tip: Segment on a slice you drew on asks first, because it would replace your drawing.

Related: [Segment and Accept](#segment-and-accept) · [Model](step2_model.md)
<!-- /quick -->

<!-- quick card | drawing-and-the-keys -->
**Fix a mask**

> Correct the masks in the three small views. The big napari canvas only shows them.

1. Press the **2** key for paint. Draw around a missing object: when you let go, it fills as a new object.
2. To add to an object, point at it and press R. Your next outline fills as part of it.
3. Point at a wrong object and press X: it is erased from this slice.
4. Press the **1** key for the eraser, for a few stray pixels. The brush is always 1 pixel wide.
5. Press the 4 key for the fill bucket, to fill a hole.

Tip: Ctrl+Z does not bring back an object erased with X. Draw it again, or Segment the slice again.

Related: [Drawing and the keys](#drawing-and-the-keys) · [Which views you can draw in](#which-views-you-can-draw-in)
<!-- /quick -->

<!-- quick card | segment-and-accept -->
**Accept a slice**

> Mark a corrected slice as done, so it can go to training.

1. Fix every object on the slice first.
2. Press **Accept XY**, **Accept XZ** or **Accept YZ**, for the view you fixed.
3. The slice turns accepted in **Slices**, and locks: it can no longer be drawn on.
4. In Curation, **Finalize accepted** sends the view's accepted slices to training.
5. To edit an accepted slice again, select it in **Slices** and press **Revert**.

Tip: A slice with no object on it is refused. Draw at least one.

Related: [Segment and Accept](#segment-and-accept) · [Train a round](step2_round_run.md)
<!-- /quick -->

<!-- quick card | layers-and-the-a-s-d-f-keys -->
**Show or hide layers**

> Show or hide each image channel and the masks, one key each.

1. Press the **A** key: the first image channel hides, or shows again.
2. The **S** and **D** keys do the same for the next layers: image channels first, then the masks.
3. With three channels, the F key toggles the masks.
4. The keys work in the big canvas and in the three views.
5. Untick **Crosshair** to hide the lines that mark the same point in every view.

Tip: In axial, the masks key toggles the XZ and the YZ masks together.

Related: [Layers and the A S D F keys](#layers-and-the-a-s-d-f-keys) · [Crosshair](#crosshair)
<!-- /quick -->

<!-- quick card | overlay -->
**See the probability or the flows**

> Look at what the model saw on a slice you segmented, to judge its masks.

1. Segment the slice first. A slice with no stored prediction shows no overlay.
2. Set **Overlay** to **Probability**: the cell probability, red where high, blue where low.
3. Or set it to **Flow**: the colour is the direction towards each object's centre, the brightness how strong.
4. Set **Opacity** to taste. It is 55 % by default.
5. Set **Overlay** to **Off** to hide it.

Tip: The overlay shows in the three small views only, not in the big canvas.

Related: [Overlay](#overlay) · [Model](step2_model.md#how-segment-works)
<!-- /quick -->

<!-- quick card | patch-and-switch -->
**Go to another patch**

> Move to another patch without closing the 2D annotator.

1. Open the **Patch** list at the top of the annotator and pick a patch.
2. Press **Switch**. The annotator loads the new patch; that takes a few seconds.
3. Your drawing on the old patch is saved first.
4. Curation's **Patches** list follows the switch.

Tip: Clicking a patch in Curation's **Patches** list does the same.

Related: [Patch and Switch](#patch-and-switch) · [Patches](step2_patches.md)
<!-- /quick -->

The 2D annotator is where you segment and correct one slice at a time. **Open 2D annotator**, in Curation, opens it beside napari's canvas: three views of the loaded patch and the Quick Annotate panel.

## How the 2D annotator works

One slice at a time: Segment, fix, Accept.

The annotator shows the loaded patch three ways. XY is a top-down slice; XZ and YZ are side slices. You work in these three small views. The big napari canvas shows your work, but cannot be drawn on.

Each slice goes the same way. **Segment** lets the model draw its masks on the slice; you fix them; **Accept** marks the slice done. Then, in Curation, **Finalize accepted** sends accepted slices to training, and **Train** teaches the model from them.

Work goes slice by slice, never object by object. XY slices train the lateral model; XZ and YZ slices are pooled and train the axial model.

### Which views you can draw in

Curation's **View** decides it. With **Lateral (XY)**, only the XY view can be drawn on, and the side views' masks are hidden. With **Axial (XZ/YZ)**, the XZ and YZ views can be drawn on. **Segment XZ** or **Segment YZ** switches **View** to axial by itself; **Segment XY** switches it to lateral.

A slice you accepted, finalized or trained is locked: it shows, but cannot be drawn on. Press **Revert** in Curation to edit it again. While a round trains, every view is read-only.

## The three views

Three slices through the same point of the patch.

| View | What it shows | Its colour |
|---|---|---|
| **XY** | A top-down slice, at one depth | yellow |
| **XZ** | A side slice, along the patch's Y position | cyan |
| **YZ** | A side slice, along the patch's X position | magenta |

Ctrl+scroll in a view, or drag the slider under it, to move through its slices. The **Crosshair** lines in each view show where the other two cut it, in their colours.

## Segment and Accept

One row of two buttons per view.

Under **Annotate**, each view has a row: **Segment XY** and **Accept XY**, **Segment XZ** and **Accept XZ**, **Segment YZ** and **Accept YZ**. The row of the view you are drawing in is tinted in that view's colour.

**Segment** sends the slice on screen in that view to the model, and draws its masks on the slice. **Model**, in Curation, picks the model. The big canvas switches to 2D first, so the masks draw fast; switch it back to 3D yourself. Segment on a slice you drew on, or one you accepted, asks first.

**Accept** takes the slice's masks as they are and marks the slice accepted. Its image and mask are saved into the run. The tooltip on Accept XY reads "Register the current slice annotation as accepted for training." A slice with no object is refused. An accepted slice locks; it trains after **Finalize accepted** and **Train** in Curation.

## Drawing and the keys

How to correct a mask.

The annotator starts in paint mode. Draw an outline around an object: when you let go, the outline closes and fills, and becomes a new object. The next outline gets a new number, so each one is a separate object.

To change an existing object, point at it and press R: it becomes the paint colour, and paint mode is on. Your next outline fills with that object's number, so it adds to it. After each fill the number moves on, so the outline after that is a new object again.

| Key | What it does |
|---|---|
| **2** (or **P**) | Paint. An outline fills when you let go. |
| **1** (or **E**) | Erase, one pixel at a time. |
| **4** | Fill: a click fills an area with the paint colour. |
| **5** | Pick: a click takes an object's colour. |
| **6** (or **Z**) | Pan and zoom, no drawing. Holding **Space** pans for a moment. |
| **X** | Erase the object under the pointer from this slice. Ctrl+Z does not bring it back. |
| **R** | Take the object under the pointer as the paint colour, and paint. |
| **A**, **S**, **D**, **F** | Show or hide the layers, in order; see below. |

The keys act on the view under the pointer. If a key does nothing, click once in one of the three views first.

### The brush is 1 pixel wide

Every drawing layer in EpiCycle has a brush of exactly 1 pixel; a larger size snaps back to 1. That keeps all views in step with one another. Draw outlines and let them fill, rather than painting areas.

## Layers and the A S D F keys

One key per layer, to show or hide it.

**A**, **S**, **D** and **F** show or hide the layers in order: the image channels first, then the masks. With two channels, **A** and **S** are the channels and **D** the masks. They work in the big canvas and in the three views.

In axial, the masks key toggles the XZ and the YZ masks together. **F** is a layer key only when there are four layers, for example three channels and the masks. Then the fill bucket is on **4** only; with fewer layers, **F** is napari's fill bucket too.

## Overlay

What the model saw, laid over the slice.

**Overlay** draws one of the model's outputs over a slice you segmented. Its tooltip reads "Subviewer-only overlay from cached segmentation outputs.": it shows in the three small views only.

| Choice | What it shows |
|---|---|
| **Off** | Nothing. The default. |
| **Probability** | The [cell probability](step3_terms.md#cell-probability), red where high and blue where low. Pixels above **Cellprob threshold** count as inside an object. |
| **Flow** | The [flows](step3_terms.md#flows): the colour is the direction towards each object's centre, the brightness how strong. Where colours meet at a point, Cellpose finds a centre. |

**Opacity**, 55 % by default, sets how strongly the overlay covers the image. Neither changes the masks.

## Crosshair

The lines that tie the three views together.

**Crosshair** is ticked by default. Each view shows where the other two cut it, in their colours. Untick it to hide the lines during fine drawing.

## Patch and Switch

Move to another patch from inside the annotator.

The **Patch** list holds the patches of the patch folder. Pick one and press **Switch**: your drawing on the old patch is saved, and the annotator loads the new one. Curation's **Patches** list follows. Clicking a patch in that list does the same.

## Problems

What to check when the annotator does not respond.

### Drawing does nothing

- You are drawing in the big canvas, which only shows. Draw in one of the three small views.
- The view is not the one Curation's **View** allows: XY for lateral, XZ and YZ for axial.
- The slice is accepted, finalized or trained, so it is locked. Press **Revert** in Curation.
- A round is training: every view is read-only until it ends.
- The masks layer is hidden by its key: press it again.

### A key does nothing

The keyboard is on another window, such as the panel. Click once in one of the three views, then press the key.

### Segment makes no masks

The model has nothing to segment with: **Use**, in **Model**, is on **Round model** before the first round. Pick **Auto (Recommended)**. See [Model](step2_model.md#problems).

### The overlay stays empty

The slice has no stored prediction. Press Segment on it first.

## Related

The guides of the panel this annotator belongs to.

- [Model](step2_model.md): the model Segment uses, and its settings.
- [Slices](step2_slices.md): accept, finalize, discard and revert slices.
- [Train a round](step2_round_run.md): train on the slices you finalized.
- [Curation progress](step2_curation_progress.md): lateral and axial views.
