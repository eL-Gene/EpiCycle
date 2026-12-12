# 3D Curation Tools — Annotator

<!-- quick card | select-an-object-by-right-click -->
**Select an object by right-click**

> Right-click one of your objects (cells, nuclei, whatever you segmented) to paint it next and to jump to it.

1. **Right-click** the object in a side view: the XY, XZ or YZ slice. Keep the
   mouse still.
2. If the Label Navigator, a table of every object, is not open, this right-click
   opens it.
3. Your next paint stroke now adds to that object.
4. Its row is selected in the Label Navigator. The three side views jump to
   slices through it.
5. If **Isolate** is ticked in the Label Navigator, every other object hides.

Tip: Right-click does nothing while a Reshape, Refine, Add or interpolation waits for its Accept. It also needs **Right-click → select** ticked.

Related: [Keyboard shortcuts](#keyboard-shortcuts) · [Problems](#problems) · [Label Navigator](annotator_3d_navigator.md)
<!-- /quick -->

<!-- quick card | the-channel-keys -->
**Hide channels and objects**

> Hide all the objects, or one stain's image channel, to check an object's edge against the raw image.

1. Click once in the 3D view, so it takes the keys. Each key acts on every
   view.
2. **A** hides the lowest image channel in napari's layer list. **S** hides
   the next one up.
3. The objects take the next key: with two image channels, **D** hides all
   the objects.
4. Press the same key again to show it again.
5. While **Isolate** shows one object alone, the objects' key hides that object.
   In a Reshape, it hides the markers and pieces instead.

Tip: In an Add, the objects' key also hides the new objects and their marker balls.

Related: [The channel keys](#the-channel-keys) · [Keyboard shortcuts](#keyboard-shortcuts)
<!-- /quick -->

<!-- quick card | paint-erase-and-undo -->
**Paint, erase, undo**

> Fix an object's shape by hand: paint or erase it voxel by voxel in the side views.

1. Select the object: right-click it in a side view, or click its row in the
   Label Navigator.
2. Drag to paint the object. Paint lands only where no other object is.
3. Draw a closed loop: when you let go, its inside fills on that slice.
4. Press **1**, then drag to erase. Only the selected object is removed. Press
   **2** to paint again.
5. Still on this object? **Clear Edits**, under Fill between slices on the
   annotator panel, removes your strokes. Later, use **Undo**, beside **Save Curation**.

Tip: Ctrl+Z in a side view undoes napari's stroke only, and Step 3 never sees it. Use **Undo**.

Related: [Paint, erase and undo](#paint-erase-and-undo) · [Problems](#problems)
<!-- /quick -->

<!-- quick card | patch--scroll-step -->
**Move through the patch**

> Each side view shows one slice. Step through the slices to reach any object.

1. Drag the thin coloured slider beside a side view to move through its
   slices.
2. The Left or Right arrow moves the side view you last used by **Scroll
   Step** slices. Set it on the annotator panel.
3. Press the Up or Down arrow to select the next object in the Label
   Navigator. The views jump to it.
4. **Ctrl** with the mouse wheel moves one slice. The wheel alone zooms.
5. For another patch, choose it in the **Patch** list at the top of the
   annotator panel, then press **Switch**.

Tip: A crosshair line marks where another view cuts, in that view's colour: yellow XY, cyan XZ, magenta YZ.

Related: [Patch + Scroll Step](#patch--scroll-step) · [Keyboard shortcuts](#keyboard-shortcuts)
<!-- /quick -->

The 3D annotator adds three slice views (XY, XZ, YZ) beside napari's 3D view, and a control panel on the right. This guide covers the panel's top section and the keyboard shortcuts. **Fill between slices** (interpolation Preview/Accept/Reject) has its own `?` button next to that section header.

The Label Navigator and the Advanced Features dock open from this panel, and each has its own guide. The Label Navigator's is [Label Navigator](annotator_3d_navigator.md); each tab of Advanced Features (Reshape, Refine, Add) has its own `?`.

## The three views at a glance

The annotator shows the patch as three slices, one per side view.

| View | Crosshair color | Shows |
|---|---|---|
| **XY** | Yellow | One section at a fixed depth: X across, Y down. |
| **XZ** | Cyan | A vertical section at a fixed Y: X across, depth down. |
| **YZ** | Magenta | A vertical section at a fixed X: depth across, Y down. |

All three views edit one label volume, so a stroke in one view shows in another wherever that view's slice crosses it.

The side views draw one screen pixel per voxel, whatever the [voxel size](step3_terms.md#voxel-size). On 2 µm slices with 0.5 µm pixels, XZ and YZ show the tissue four times flatter through depth than it is. A round nucleus looks like a flat oval. The voxels and every edit are the same; only the picture is squeezed.

## Keyboard shortcuts

These keys and clicks select, paint and move through your objects. The side views are the three slice views, XY, XZ and YZ, beside the annotator panel. The 3D view is napari's own canvas. The keys go to the view you last clicked or painted in.

| Key | What it does |
|---|---|
| **Right-click** an object in a side view | Selects that object. Your next stroke paints it, its row is selected in the Label Navigator, and the side views jump to it. |
| **2** | The brush. A drag in a side view paints the selected object where no other object is, on that slice. The side views start with the brush. |
| **1** | The eraser. A drag removes the selected object only, never a neighbour. |
| **A** / **S** / **D** | Hide or show one image channel each, then all the objects, in every view. See The channel keys below. |
| **Space** (held) | Drag to move the picture while held. Letting go brings back the brush or the eraser. |
| **Left** / **Right** | Move the side view you last used by **Scroll Step** slices. |
| **Ctrl** + mouse wheel | Move the side view under the pointer by one slice. The wheel alone zooms. |
| **Up** / **Down** | Select the previous or next object in the Label Navigator. With several rows selected, it steps through those rows only. |

While the annotator is open, the arrow keys are switched off in the 3D view, so its camera never moves by accident.

### Select an object by right-click

Right-click an object in a side view to select it, the same as clicking its row in the Label Navigator. Your next paint stroke adds to that object. Its row is selected in the Label Navigator. The three side views jump to slices through the object. With **Isolate** ticked, every other object hides.

If the Label Navigator is not open, or you closed it, a right-click opens it. Its **Right-click → select** tick must be on. A right-button drag zooms instead. During a Reshape, Refine, Add or interpolation, right-click does nothing: see Problems below.

### The channel keys

**A**, **S** and **D** each hide or show one image channel, or all the objects. Each press acts on all four views. The image channels come first, from the lowest in napari's layer list up. The objects take the next key. With one image channel, **A** is the image and **S** the objects. With two, **D** is the objects.

While **Isolate** shows objects alone, the objects' key hides those objects. In a Reshape it hides the markers and the pieces. In an Add it hides the new objects and their marker balls too. The image keys always hide only their own channel.

### Paint, erase and undo

The brush stays one voxel wide so every view paints exactly the same voxels. To cover an area, draw round it.

- A drag paints the selected object only where no other object is. It never paints over a neighbour.
- When you let go, the stroke's points are joined end to start. The shape they enclose fills on that slice, again only where no object is. So a loop that ends near its start fills its inside.
- The eraser removes the selected object only. To change a neighbour, right-click it first.
- **Clear Edits**, under Fill between slices on the annotator panel, removes every stroke on this object since you selected it. After you select another object, it can no longer remove them.
- **Undo**, beside **Save Curation** under **Curate** in the Step 3 panel, takes back the last object's strokes. One press takes them all, even after you have moved on. It keeps the last 20 changes.
- Ctrl+Z in a side view undoes napari's stroke only. Step 3's **Undo** never sees it, so use **Undo** instead.
- To draw a new object, press **+ New Label** in the Label Navigator. Your next stroke paints it.

## Patch + Scroll Step

The top of the panel picks the patch and sets how far the arrow keys move.

| Control | What it does |
|---|---|
| **Patch** dropdown | Lists every patch in the current workspace |
| **Switch** | Loads the selected patch into the annotator. With an edit open (Reshape, Refine, an interpolation preview, Add, Batch Refine or a merge) it does nothing and says *"Accept or reject the open edit first."* The edit is never thrown away silently. |
| **Scroll Step** | How many slices the Left/Right arrows skip per press (1–100). Default 1. Counted in slices, not microns: in XY at 2 µm per slice, 5 moves 10 µm through depth. Useful for big patches — set to 5 or 10 to cross a large depth quickly. |

Switching patches closes the dock briefly and reopens it on the new patch. If the patch you leave has unsaved edits, a box titled Unsaved Curation Edits asks first. Save writes them to the patch's file, Discard drops them, Cancel stays on this patch.

## Tools section (launchers)

Two buttons at the bottom of the panel — each opens a separate floating dock or window:

| Button | What it opens |
|---|---|
| **Label Navigator...** | The triage table: every object in this patch with its thumbnail, QC tier, colour and status, filtered by tier, so the next object to fix is one click away. |
| **Advanced Features...** | Floating dock with three curation tools, each on the same layout: **Reshape** (cut one over-merged object into several), **Refine** (change one object's outline: signed-distance smoothing, dilation or erosion, hole filling, an active contour, settling onto a wall) and **Add** (build an object the reconstruction missed). Each tab has its own `?`. |

Each of these has its own window and its own guide: see Related below.

## Problems

What to check when a click, a key or the brush does not do what you expect.

- **Painting in the 3D view does nothing.** The 3D view turns, pans and zooms, but cannot be painted. You paint in the three side views, one slice per stroke.
- **Up and Down do nothing on a fresh launch.** They step through the rows of the Label Navigator, so it must have been opened. Press **Label Navigator...** first.
- **Right-click selects nothing.** One of these is the reason:
  - An interpolation waits for **Accept** or **Reject**, or a Reshape or Refine waits for its Accept. Finish it, then right-click again.
  - An Add counts from **Place box** or **Whole patch** until its **Accept**.
  - The Batch Refine window or the Merge window is open. Close it first.
  - **Right-click → select** is unticked in the Label Navigator.
  - The mouse moved during the click. A right-button drag zooms instead.
  - The click landed on empty space, not on an object.
- **Right-click moves the views but selects no row.** The object's row is hidden in the Label Navigator. Its tier tick at the top (C curated, G good, R review, B bad, Ga garbage) may be off. Or the Find ID(s) field hides it, or it has no measurements yet. The views still jump to the object, but your next stroke does not paint it.
- **A row click or Isolate does nothing during a Reshape, Refine or interpolation.** The edited object stays selected. Clicking another row, or ticking **Isolate** or **Isolate while painting**, changes nothing. The navigator header says *"Accept or reject the open edit first."* The selected row returns to the edited object. One exception: after **Refine Fragments...** in a Reshape, row clicks still pick the pieces.
- **Deleting the isolated object brings the whole patch back.** The **Isolate** tick stays on. With **Auto-advance** off, the next row you click shows alone. With it on, the next row shows alone at once.
- **The brush will not paint over a neighbour.** The brush paints only where no object is, and the eraser removes the selected object only. To change a neighbour, right-click it first.
- **F turns the brush into a fill tool.** In a side view, napari keeps F for its bucket fill. It fills the connected area under a click. Press the **2** key to paint again.
- **Clear Edits is grey.** It only removes strokes on the object you are painting now. After you select another object, use **Undo**, beside **Save Curation**, instead.
- **Ctrl+Z seems to undo, but Undo then disagrees.** Ctrl+Z in a side view undoes napari's stroke only. Use **Undo** under **Curate** in the Step 3 panel.
- **Left and Right skip slices.** With **Scroll Step** above 1, each press jumps that many slices. For one slice at a time, hold **Ctrl** and turn the mouse wheel.
- **Round objects look flat in XZ and YZ.** The side views draw one pixel per voxel, so deep slices look thin. The data is not changed. See [The three views at a glance](#the-three-views-at-a-glance).

## Related

The guides of the other parts of the annotator, and of the Step 3 panel.

- [Fill between slices](annotator_3d_refinement.md): the section below this one on the panel.
- [Label Navigator](annotator_3d_navigator.md): the table of objects, marks and deletes.
- [Reshaping an object](annotator_3d_reshape.md), [Refining the shape of one object](annotator_3d_refine.md) and [Adding many objects](annotator_3d_add.md): the three tabs of Advanced Features.
- [Curate](step3_curation_curate.md): open, save and finalize a patch from the Step 3 panel.
- [Terms used in Step 3](step3_terms.md): what each word in these guides means.
