# Seams: Welds, Folds and Allowance

## Weld a Sewn Seam

On a tailored pair the setting is called **Bends as One**. It keeps the stitch and adds bending across it. The
pieces may start apart. Once the seam closes, it resists folding like the cloth
around it. The toggle is also in the **Tailor** panel, under a seam that is a **Stitch**.

- Stretch across the seam stays a soft stitch, so **Stitch Stiffness** still applies.
- Every seam of the pair needs stride 1. Otherwise **Merge Pairs** and
  **Transfer** say *seam 'X' ties only some of its vertices, and Bends
  as One needs every one*.
- The bending starts as the gap falls below one edge length. It is full below half.

### Fold

A welded seam rests flat. **Fold** in the **Tailor** panel gives the active seam
another angle, for a collar, a cuff, a hem or a pressed pleat. <!-- [feature] prop:MergePairItem.seam_fold -->

```{figure} ../images/tailor/fold_angle.svg
:alt: Cross sections of a seam folded by 0, 90 and 180 degrees.
:width: 640px
```

- 0 is flat. 180 lays the two pieces on each other.
- A positive angle folds toward the front of piece A, where its face normals point.
- An arc at the middle of the seam shows the side. In [Tailor Mode](tailor.md#a-sewn-seam)
  drag it to set the angle. Click it, or press **Flip Fold**, to fold the other way. <!-- [feature] op:object.tailor_flip_fold -->
- **Fold from Start Pose** reads the angle from the pieces as they are placed.
  It warns when the angle varies along the seam. <!-- [feature] op:object.tailor_fold_from_pose -->
- Each seam of a pair has its own angle.
- With **Bends as One** off, the angle is kept but has no effect. A seam set to **Weld**
  or **When Closed** folds either way.
- Both runs must lie on the cut edges of their pieces.
- The faces of piece A along the seam must point to one side.

```{figure} ../images/snap_merge/tailor_fold_panel.png
:alt: Tailor panel with Weld on. The active seam has a Fold row with the angle, a flip button and a button that reads the start pose.
:width: 360px

**Fold** of the active seam, with its two buttons.
```

```{figure} ../images/snap_merge/tailor_fold_mark.png
:alt: Two patches with stitch lines between them and a green arc with an arrowhead that rises from the seam over one patch.
:width: 560px

The arc shows where piece B goes.
```

### Seam Allowance

On a real garment, cloth lies double or more along a seam, so a seam bends less
than plain cloth. **Allowance** of the active seam says how the cloth beyond the
seam lies. The simulation makes the strip along the seam as stiff as its layers. <!-- [feature] prop:MergePairItem.seam_allowance -->

It is the stiffness of the layers, not a flap that hangs or lifts. The layers
add no weight. **Bends as One** may be on or off.

```{figure} ../images/tailor/allowance.svg
:alt: Cross sections of the four allowances: none, pressed open, to one side and felled.
:width: 100%
```

| ![](../images/snap_merge/icons/allowance.png){width=22px} **Allowance** | Layers | Held by | Harder to bend | Harder to stretch |
| --- | --- | --- | --- | --- |
| **None** | 1 on each side | | 1 | 1 |
| **Pressed Open** | 2 on each side | the thread of the seam | 2.3 | 2 |
| **To One Side** | 3 on one piece | the thread of the seam | 3.9 | 3 |
| **Felled** | 4 on one piece | thread at both edges | 51 | 4 |

- **Allowance Width** is how far the layers reach from the seam. 10 mm is usual. <!-- [feature] prop:MergePairItem.seam_allowance_width -->
- **Allowance Side** is the piece the layers lie on, for **To One Side** and **Felled**. A and B are the two pieces above it. <!-- [feature] prop:MergePairItem.seam_allowance_on -->
- A strip narrower than the triangles still counts with its width. Triangles as
  small as the strip show it best.
- It multiplies what the group's sliders, their keyframes and a
  [spatial material map](params/material.md#spatial-material-maps) give.
- The [finished view](tailor_finished.md) shows the cloth there as thick as its layers.

### Fold Lines

A piece can also fold inside, along its own edges: a pleat, a pressed crease or
a turned lapel. It must be in a **Shell** group. No seam or **Weld** is needed.

1. In Edit Mode, select the edges of the line.
2. In **Fold Lines** of the **Tailor** panel, set **Angle** (default 170). <!-- [feature] prop:State.fold_line_angle -->
3. Press **Fold** (**Fold Selected Edges**). <!-- [feature] op:object.tailor_set_fold_lines -->

- 0 is no fold line. 180 lays the cloth on itself.
- A positive angle folds toward the front, where the face normals point. The arc
  in the viewport shows the side.
- The panel lists the lines of the active piece, one row for each angle. The
  buttons of a row are **Flip Fold Lines**, **Select Fold Lines** and **Remove
  Fold Lines**. <!-- [feature] op:object.tailor_flip_fold_lines --> <!-- [feature] op:object.tailor_select_fold_lines --> <!-- [feature] op:object.tailor_remove_fold_lines --> <!-- [feature] prop:_FoldRowOperator.angle -->
- MCP `select_fold_lines` selects the lines of one angle in Edit Mode. <!-- [feature] tool:select_fold_lines -->
- These edges keep their angle whatever the **Rest Angle** of the group is. The
  **Bend Stiffness** of the group says how firmly.
- The lines are stored on the mesh. They stay with their edges when you add or
  remove points.
- An edge needs cloth on both sides. The panel warns, and **Transfer** stops,
  when an edit removed one side. On a cut edge, use the fold of the seam.
- **Finished View** keeps the lines sharp, as pressed.
- **Hide all snaps** also hides the lines and arcs.

```{figure} ../images/snap_merge/tailor_fold_lines_panel.png
:alt: Tailor panel with the Fold Lines section open, listing two rows, -90 degrees with 12 edges and 90 degrees with 9 edges, each with flip, select and remove buttons.
:width: 360px

**Fold Lines** of the active piece.
```

```{figure} ../images/snap_merge/tailor_fold_lines_mark.png
:alt: A pleated strip with a green line along each fold and a green arc with an arrowhead at the middle of each line.
:width: 560px

The fold lines, each with the arc that shows its side.
```

*Select the edges to fold* means that no edge is selected. <!-- [feature] msg:OBJECT_OT_TailorSetFoldLines.select_the_edges_to_fold -->

```python
solver.set_fold_lines(group.uuid, "Skirt", [[4, 14, 24], [7, 17, 27]], angle=168)
solver.set_fold_lines(group.uuid, "Skirt", "9-12", angle=90, side="back")
solver.get_fold_lines(group.uuid, "Skirt")
solver.set_fold_lines(group.uuid, "Skirt", [], replace=True)   # removes all lines
```

MCP: `set_fold_lines` and `list_fold_lines`. In the node editor, use the **Fold
Lines** node, one for each angle.
<!-- [feature] api:_Solver.set_fold_lines --> <!-- [feature] api:_Solver.get_fold_lines --> <!-- [feature] tool:set_fold_lines --> <!-- [feature] tool:list_fold_lines -->

For a seam inside one mesh, use the group's
[**Weld Stitches**](params/material.md#weld-stitches).

The build refuses, naming the objects, a seam:

- whose stitched vertices start farther apart than a quarter of the shortest
  edge beside them;
- with vertices on one side that the other side lacks;
- where more than two triangles would meet at one edge.

To go back to a soft stitch, turn **Weld** off, move one object slightly away and
click **Re-snap**. The two sides may not start on each other without a weld.

**Weld** needs **Transfer** and a run from the start. After **Update Params on
Remote**, a run saved with the other setting cannot be resumed.
