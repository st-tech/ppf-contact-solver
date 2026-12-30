# Trimmings

## Fasten a Trimming

A button, a buckle or a label can sit on the cloth and follow it on every frame.
Make it as its own object, with its Z axis pointing away from the cloth. It rests
on its back, wherever its origin is. Join its parts into one object: one with child objects is refused.
Leave it out of every group.

1. Select the trimming.
2. Press ![](../images/snap_merge/icons/fasten.png){width=22px} **Fasten** in the **Tailor** panel. <!-- [feature] op:object.tailor_fasten -->
3. Click a place on the cloth. The trimming follows the pointer until then, and it
   and the piece under it are outlined.
   **Esc** or a right-click puts it back.

The button shows in Object Mode once the scene has a **Shell** piece, sewn or not. It is gray unless the active object is a trimming.
The click takes the first visible mesh under the pointer, so hide what stands in front of the cloth.
The piece needs a UV map that lays it flat.

It is drawn on the cloth and takes no part in the simulation. The place is a
point of the piece's pattern, its UV map, so it holds when the piece gets a new mesh.
A piece without a UV map that is made flat is its own pattern, in meters. Unwrap any other first.
Press **Fasten** again to move it. A copy sits at the same place until you move it.

```{figure} ../images/snap_merge/fasten_panel.png
:alt: Tailor panel with a button selected. The Fasten button is pressed in, with the Bend with Cloth and trash icons beside it and the Lift and Turn fields below.
:width: 360px

A fastened button is selected.
```

```{figure} ../images/snap_merge/fasten_view.png
:alt: A square patch of cloth with three round buttons in a column and a row of short stitches beside one edge.
:width: 560px

Three fastened buttons, and a row of stitches that bends with the cloth.
```

| Setting | Effect |
| --- | --- |
| **Lift** | Height above the cloth, default 0. |
| **Turn** | Turn about the way the cloth faces, default 0. |
| ![](../images/snap_merge/icons/fasten_bend.png){width=22px} **Bend with Cloth** | Lays every point on the cloth, as for a print or a row of stitches. It goes on over a seam onto the piece sewn there; points past any other edge are left out. Off (default), the trimming stays rigid and rests on the cloth below it. <!-- [feature] op:object.tailor_fasten_bend --> |
| ![](../images/snap_merge/icons/trash.png){width=22px} **Unfasten** | Takes it off, back to where it was made. <!-- [feature] op:object.tailor_unfasten --> |
| **Simulate** | Makes it a rigid body sewn to the cloth. See [below](#simulated-trimmings). <!-- [feature] op:object.tailor_fasten_simulate --> |

(simulated-trimmings)=

## Simulated trimmings

A fastened button or buckle is only drawn on the cloth. With **Simulate** it takes
part in the run: it hangs with its own weight, touches every layer and holds what
it is sewn through. Press it again to draw it on the cloth only.

**Setting one up**

- It must be a closed mesh, and not **Bend with Cloth**.
- It joins a **PDRD** group named *Trims*, one for each density, which is made for it.
- **Keep Place** leaves the object where you put it, such as a frame threaded on a
  belt. Each point is sewn to the cloth nearest to it. <!-- [feature] prop:OBJECT_OT_TailorFastenSimulate.keep_place -->
- **Material** and **Sewing Points** are in the box that opens after the press. <!-- [feature] prop:OBJECT_OT_TailorFastenSimulate.material --> <!-- [feature] prop:OBJECT_OT_TailorFastenSimulate.tacks -->
  Scripts and MCP can give the weight in grams.

**Sewing points and thread**

- Scripts and MCP also set the sewing vertices, a second piece it holds (`also`),
  the pull of each point and the contact gap. A heavy buckle needs about 2 mm
  of gap and a stiffness of 3.
- **Thread** sets how long its stitches are, as `thread=` does in meters. With
  **As Placed**, the default, each is as long as its point starts from the cloth.
  A buckle placed over a hanging strap then drops by that much. A shorter
  thread lets it sag by no more than about its length. 0 draws it as
  tight as a seam. <!-- [feature] op:object.tailor_trim_thread --> <!-- [feature] prop:OBJECT_OT_TailorTrimThread.as_placed --> <!-- [feature] prop:OBJECT_OT_TailorTrimThread.length -->

**Parts and moves**

- A drawn part can hang on a simulated trimming, such as a prong on a buckle.
  Call `solver.fasten("Prong", "Buckle")`. It follows rigidly from where it is.
- A simulated trimming stays where it is when the pattern or the start pose moves.
  Turn **Simulate** off and on to place it again.

Clicking the back of a face puts the trimming on that side. Scripts and MCP say `inside` instead, for the side towards the body.

Fasten one object to one piece. With **Bend with Cloth** it reaches the pieces
sewn to that one, such as a belt loop over a back seam. It goes no further than
those, and only over seams made with **Sew**. Fasten it again after changing a seam. With the [finished view](tailor_finished.md) on, heights count from its outer face.
Without it, they count from the piece's surface.
If the piece is deleted, the trimming returns to where it was made, and the panel says *Its piece was deleted*.

From a script, give `at` (a vertex or a `(u, v)`). Without it, a fastened object keeps its place.
A new one with `bend` and no `at` is drawn on the pattern itself.

A drawing over the whole pattern needs no click. Draw it at the U and V of the piece,
with Z as the height, and call `fasten` with `bend` and no place.

### Topstitch

A row of stitches one can see, as beside the seams of jeans. It is thread drawn on
the cloth: it takes no part in the simulation and holds nothing.

1. In Edit Mode, select the edges to stitch beside, such as a seam or a hem. To stitch across the cloth, click vertices one after another instead: the row goes straight from each to the next.
2. Press ![](../images/snap_merge/icons/topstitch.png){width=22px} **Topstitch** in the **Tailor** panel. <!-- [feature] op:object.tailor_topstitch -->
3. Set the row in the panel of the last operation.

| Setting | Effect |
| --- | --- |
| **Offset** | How far the row is from the edges, default 2 mm. Along a cut edge it runs inside the cloth, elsewhere to the left. A negative value is the other side, and 0 runs right through the vertices. <!-- [feature] prop:OBJECT_OT_TailorTopstitch.offset --> |
| **Stitch Length** | Length of one stitch, default 3 mm. It is fitted a little, so that whole stitches fill the row and meet at each corner. <!-- [feature] prop:OBJECT_OT_TailorTopstitch.length --> |
| **Stitch Gap** | Space between two stitches. At first it is 0.2 mm, as a sewing machine leaves. With 1 mm or more the row looks sewn by hand. <!-- [feature] prop:OBJECT_OT_TailorTopstitch.gap --> |
| **Thread** | Diameter of the thread, default 0.4 mm. Half of it sinks into the cloth. <!-- [feature] prop:OBJECT_OT_TailorTopstitch.thread --> |

Beside edges the row follows the smooth line the **Finished View** draws them in. Only
a corner of 60 degrees or more stays a corner. A stitch in a curve is straight.

:::{note}
The gap was 1 mm at first in earlier versions. A saved row keeps its look. A script
that gives no `gap` gets the new one: pass `gap=0.001` for the old look. A row laid
again also sits deeper, half in the cloth instead of a quarter.
:::

The row is an object of its own, fastened to the piece with **Bend with Cloth**. Give
it a material as any other, and delete it to take it off. It is drawn on the flat
pattern, so it needs the UV map that **Fasten** needs. It keeps its place when the
piece gets a new mesh.

*Select the edges to stitch beside, or vertices one after another* means that no edge is selected, or fewer than two vertices. Vertices selected with a box have no order; click them. <!-- [feature] msg:OBJECT_OT_TailorTopstitch.select_the_edges_to_stitch_beside -->
*Topstitched ... stitches* tells how many stitches the row has. <!-- [feature] msg:OBJECT_OT_TailorTopstitch.topstitched_with_stitches -->

From Python, name a seam of the piece or give a run of its vertices. Or give a `path`,
points of its flat pattern: the row follows it across the mesh. The `name` of a
row that is there makes that one again:

```python
for k, offset in enumerate((0.002, 0.008)):       # a double row
    solver.topstitch("Yoke", "Yoke seam", offset=offset, name=f"Yoke row {k}", material="Orange thread")
solver.topstitch("Pocket", solver.get_edge_run("Pocket", "0-40")[0]["vertices"])
a, b, c, d = (0.0, 0.0), (0.03, 0.0), (0.03, 0.04), (0.0, 0.04)
solver.topstitch("Strap", path=[a, b, c, d, a, c, d, b])     # a box with a cross
solver.topstitch("Bib", path=[a, b, c, d, a], lift=0.001)    # through a layer 1 mm thick on top
```

A [stitch line](constraints/stitch_lines.md) is a row that pulls the cloth in the simulation.
`stitch_line="Line 1"` draws the stitches on it, so that the cloth puckers beside them.

A stitch that would not lie wholly on the piece is left out. `off_cloth` in the answer
says how many.

### Bar Tack

A short dense zigzag, as at the corners of a pocket or on a belt loop. It is thread
drawn on the cloth, like a topstitched row, and holds nothing.

1. In Edit Mode, select two vertices: the ends of the bar tack.
2. Press ![](../images/snap_merge/icons/bar_tack.png){width=22px} **Bar Tack** in the **Tailor** panel. <!-- [feature] op:object.tailor_bar_tack -->

| Setting | Effect |
| --- | --- |
| **Width** | How wide the zigzag is, default 2 mm. It is at least two threads. <!-- [feature] prop:OBJECT_OT_TailorBarTack.width --> |
| **Thread** | Diameter of the thread, default 0.4 mm. <!-- [feature] prop:OBJECT_OT_TailorBarTack.thread --> |

*Select two vertices, the ends of the bar tack* means that more or fewer are selected. <!-- [feature] msg:OBJECT_OT_TailorBarTack.select_two_vertices_the_ends_of -->
*Bar tack on ...* names the piece it lies on. <!-- [feature] msg:OBJECT_OT_TailorBarTack.bar_tack_on -->

From Python, the ends are points of the flat pattern, so it need not end at a vertex:

```python
solver.bar_tack("Pocket", (0.0, 0.14), (0.01, 0.14), material="Orange thread")
```

### Buttonhole

A worked buttonhole: threads side by side round a slit that is a little open and
dark. The cloth is not cut, and the buttonhole holds nothing. **Fasten** the button,
and join the two pieces with a **Tack**.

1. In Edit Mode, click the vertex where the button sits. Then <kbd>Shift</kbd>-click the one at the other end.
2. Press ![](../images/snap_merge/icons/buttonhole.png){width=22px} **Buttonhole** in the **Tailor** panel. <!-- [feature] op:object.tailor_buttonhole -->

| Setting | Effect |
| --- | --- |
| **Eye** | On by default. Begins with a round eye, as on a coat or jacket. Off, a bar closes both ends, as on a shirt. <!-- [feature] prop:OBJECT_OT_TailorButtonhole.eye --> |
| **Width** | How far the threads reach on each side of the slit, at least two threads, default 1.6 mm. The slit and the eye grow with it. About 1.6 mm suits a coat, 1 mm a shirt. <!-- [feature] prop:OBJECT_OT_TailorButtonhole.width --> |
| **Thread** | Diameter of the thread, default 0.4 mm. About 0.4 mm suits a coat, 0.25 mm a shirt. <!-- [feature] prop:OBJECT_OT_TailorButtonhole.thread --> |

The slit is usually 2 to 3 mm longer than the button is wide. Give the thread a
material a touch lighter than the cloth. Thread of the same color looks darker,
as its shadow falls between the threads. With **Handmade** the threads get uneven.

*Click two vertices, the place of the button first* means that more or fewer are selected, or not one by one. <!-- [feature] msg:OBJECT_OT_TailorButtonhole.click_two_vertices_the_place_of -->
*Buttonhole on ...* names the piece it lies on.
One that is too short for its width, or lies partly beside the piece, is refused.

From Python, the ends are points of the flat pattern, so it need not end at a vertex:

```python
solver.buttonhole("Front L", (0.02, 0.30), (0.048, 0.30), material="Coat thread")
solver.buttonhole("Placket", (0.0, 0.1), (0.0, 0.115), eye=False, width=0.001, thread=0.00025)
```

MCP `bar_tack` and `buttonhole` take two points `a` and `b`, or two `vertices`.
For a buttonhole, the first vertex is where the button sits.

### Turned Edges

A hem, a neckline, a cuff or the edge of a collar is turned back, so the cloth lies
double there. The finished view can show that. The cloth is thicker over a width,
mostly on the side that does not show. It ends in a round edge, and the pattern
runs round it. A faint step shows where the turned part ends.

1. In Edit Mode, select the cut edges.
2. Press ![](../images/snap_merge/icons/turned_edge.png){width=22px} **Turned Edge** in the **Tailor** panel. <!-- [feature] op:object.tailor_turn_edge -->
3. Set it in the panel of the last operation.

| Setting | Effect |
| --- | --- |
| **Width** | How wide the part that is turned back is: 20 to 30 mm for a hem, 5 mm for the edge of a collar. Default 25 mm. <!-- [feature] prop:OBJECT_OT_TailorTurnEdge.width --> |
| **Layers** | How many times as thick as the cloth it is, default 2. <!-- [feature] prop:OBJECT_OT_TailorTurnEdge.layers --> |
| **Stiffen in Solve** | The simulation makes the cloth as stiff there as its layers, as the **Allowance** of a seam does for a cloth folded at one edge. Off (default), only the finished view changes. <!-- [feature] prop:OBJECT_OT_TailorTurnEdge.stiffen --> |
| **Turned Over** | For a collar: the piece is turned over and shows its inside. The step is then faint on that side. For a lapel, press it for the part above the break and again, off, for the part below. The edge changes sides evenly over 30 mm there. <!-- [feature] prop:OBJECT_OT_TailorTurnEdge.turned_over --> |
| ![](../images/snap_merge/icons/trash.png){width=22px} **Remove Turned Edge** | Makes the selected edges plain cut edges again. <!-- [feature] op:object.tailor_plain_edge --> |

It shows while **Thickness** is above 0, and the simulation is not changed. The
edges are held on the mesh, so they stay when you add points. Where a turned edge
meets a plain cut edge, it ends flat.

*Select the cut edges to turn* means that no edge is selected. <!-- [feature] msg:_TurnOperator.select_the_cut_edges_to_turn -->

```python
solver.turn_edge("Skirt front", solver.get_edge_run("Skirt front", "0-40")[0]["vertices"])   # a hem of 25 mm
solver.turn_edge("Collar", width=0.005, layers=1.6, turned_over=True)   # every cut edge that no seam joins
print(solver.get_turned_edges("Collar"))
```
