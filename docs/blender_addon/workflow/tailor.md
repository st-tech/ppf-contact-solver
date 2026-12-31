# 🧵 Tailor Mode

A seam sews a run of edges of one shell to a run of edges of another, edge by
edge. Ties follow arc length, so the two runs meet in step. Open the **Tailor**
panel. <!-- [feature] panel:TAILOR_PT_Tailor -->

```{figure} ../images/tailor/flow.svg
:alt: Six steps in a row: Cloth and Body, Sew, Arrange, Check, Simulate, Finished View.
:width: 100%
```

Built by the example scripts, shown in the [finished view](tailor_finished.md) before any simulation:

| Dress | Trousers | Apron | Tote bag | Umbrella |
| --- | --- | --- | --- | --- |
| ![Dress in the finished view](../images/tailor/garment_dress.png) | ![Trousers in the finished view](../images/tailor/garment_trousers.png) | ![Apron in the finished view](../images/tailor/garment_apron.png) | ![Tote bag in the finished view](../images/tailor/garment_tote.png) | ![Umbrella in the finished view](../images/tailor/garment_umbrella.png) |

| Page | What is in it |
| --- | --- |
| This page | Cloth and body, sewing, pleats, ease, arranging |
| [Seams](tailor_seams.md) | Welds, folds, seam allowance, fold lines |
| [Fit on the Figure](tailor_fitting.md) | Start from a solved frame, hold a waist, sew first, tacks |
| [Trimmings](tailor_trimmings.md) | Buttons, topstitching, bar tacks, buttonholes, turned edges |
| [Finished View](tailor_finished.md) | The sewn garment as one piece of cloth |
| [Tailor Messages](tailor_messages.md) | What each message means and what to do |

```{toctree}
:hidden:

tailor_seams
tailor_fitting
tailor_trimmings
tailor_finished
tailor_messages
```

## Cloth and Body

1. Select the flat pieces and press ![](../images/snap_merge/icons/make_cloth.png){width=22px} **Cloth** (**Make Cloth**). <!-- [feature] op:object.tailor_make_cloth -->
2. Select the figure and press ![](../images/snap_merge/icons/make_body.png){width=22px} **Body** (**Make Body**). <!-- [feature] op:object.tailor_make_body -->

- **Cloth** makes a **Shell** group with the **Cotton Poplin** preset. **Body** makes a **Static** group.
- Each object leaves its other group. Each press is one undo step.
- MCP: `make_cloth` and `make_body`. <!-- [feature] tool:make_cloth --> <!-- [feature] tool:make_body -->
- The ![](../images/snap_merge/icons/fabric.png){width=22px} menu below is the [fabric](params/fabric_presets.md).
- **Cotton Poplin** needs a UV map for the thread directions. A flat piece without one gets **Cut**, warp up.
- A curved piece without one gets **Cotton**, and the message names it. Unwrap it, then choose **Cotton Poplin**. <!-- [feature] msg:OBJECT_OT_TailorMakeCloth.so_the_fabric_is_cotton_for -->
- Deleting a piece removes its seams; Undo restores them. During a bake, capture or transfer they stay until it ends.

## Tailor Mode

Press **Tailor Mode** in the panel to pick seams in the viewport. It needs
Object Mode and at least one **Shell** piece. <!-- [feature] op:object.tailor_mode -->

Its keys and clicks work while the pointer is over the 3D view itself; over the
sidebar or another editor they act as usual. The mode ends on Edit or Sculpt
Mode, on a scene switch, and when its 3D view closes or changes.

```{figure} ../images/snap_merge/tailor_mode_preview.png
:alt: Two curved pieces, Front and Back, an orange and a blue border joined by green tie lines, a small bar with lengths and ease above them, and one row of icons at the bottom left.
:width: 720px

Run A (orange), run B (blue) and the ties. The bar shows both lengths and the ease.
```

The three steps are at the bottom left. The one to do is framed, finished ones
carry a tick. Beside them are the tools that work now, and no others. Hover one
for a sentence and its key.

1. Click a border of piece A. What a click picks lights up first, in the color
   of the side it sets, with its length.
2. Click a border of piece B. The ties show at once; green is typical, amber
   and red are much shorter or longer. The ease bar turns amber past 5 %
   and red past 10 %. <!-- [feature] prop:OBJECT_OT_TailorSewSelected.ease --> <!-- [feature] prop:OBJECT_OT_TailorSetEase.ease -->
3. Press Enter (Space and the numpad Enter work too), or the green **Sew**. Nothing moves.

- A click picks the border of a piece, a dart or a seam or sharp line, within 15 pixels. Covered lines are not picked.
- **Alt** picks a line inside the piece.
- **Undo** and **Redo** are Blender's own: each pick, notch and seam change is one step.
- The cursor shows what a click does: eyedropper picks, hand takes a seam or fold, crosshair notches.

### Find Matching Borders

```{figure} ../images/snap_merge/tailor_mode_suggest.png
:alt: A skirt front and back around a figure with dashed lines between four pairs of matching borders: green ticks on the two sides, grey rings on the waist and the hem; a side is hovered and its two borders are orange and blue.
:width: 720px

**F** shows the borders that match. The pointer is on a side: its two borders light up. Waist and hem are left open.
```

What is found starts ticked. Borders with a body between them, as at a waist or a
hem, start with a grey ring: they are openings. Without a body the tool cannot tell
a hem from a side seam. Click a ring to drop a match or to take it back.
Enter sews the ticked ones.

### A Sewn Seam

```{figure} ../images/snap_merge/tailor_mode_sewn.png
:alt: A selected side seam with its orange and blue borders, its name and ease above it, a green fold arc marked 90 degrees, and the tools for a seam beside the steps.
:width: 720px

A selected seam: its two runs, its ease and its fold arc.
```

A seam is selected when it is sewn, and by a click on its ties or its border. It
is then also the active seam of the panel, and a seam clicked in the panel's list
is selected in the view. The tools change it at once.

- Drag the arc to set the fold. Hold **Shift** for single degrees. Click the arc to
  fold the other way.
- **Fold** turns **Bends as One** on for the pair, because a stitched seam rests at an
  angle only then. When the last fold of the pair is off, it goes back to
  what it was. A seam set to **Weld** or **When Closed** leaves it as it is.
- Click beside the pieces, or press Enter, to let the seam go.
- To sew a seam anew, pick its two runs again. The new seam replaces the old one
  and keeps its name and fold.

**Keys and tools:**

````{toggle}
```{table}
:align: left

| Icon | Label | Key | Action |
| --- | --- | --- | --- |
| ![find_seams](../images/snap_merge/icons/find_seams.png){width=24px} | Find | **F** | Show the borders that match, to keep or drop |
| ![sew](../images/snap_merge/icons/sew.png){width=24px} | Sew | Enter | Sew the two runs, or the ticked seams |
| ![notch](../images/snap_merge/icons/notch.png){width=24px} | Notch | **N** | Pair a vertex of A with its match on B |
| ![notch_auto](../images/snap_merge/icons/notch_auto.png){width=24px} | Auto Notch | **K** | Notch the corners both runs share |
| ![reverse](../images/snap_merge/icons/reverse.png){width=24px} | Reverse | **R** | Reverse B |
| ![ease_uniform](../images/snap_merge/icons/ease_uniform.png){width=24px} | Ease | **E** | Next ease: uniform, middle, start, end. The icon shows which |
| ![pleat](../images/snap_merge/icons/pleat.png){width=24px} | Pleats | **P** | Tie a pleated run A where it lies ([Pleated Seams](#pleated-seams)) |
| ![swap](../images/snap_merge/icons/swap.png){width=24px} | Swap | **S** | Swap A and B, before sewing |
| ![fold](../images/snap_merge/icons/fold.png){width=24px} | Fold | **D** | Fold the selected seam, or lay it flat |
| ![bring_together](../images/snap_merge/icons/bring_together.png){width=24px} | Join | **B** | Bring the pieces of the selected seam to the solver's safe start gap |
| ![trash](../images/snap_merge/icons/trash.png){width=24px} | Remove | **X** | Remove the seam under the pointer, or the selected one |
| ![clear](../images/snap_merge/icons/clear.png){width=24px} | Clear | Backspace | Clear the picks or the found seams |
| ![leave](../images/snap_merge/icons/leave.png){width=24px} | Exit | **Esc** | Leave. A right click clears first |
| ![select](../images/snap_merge/icons/select.png){width=24px} | - | Click, Alt+Click, Shift+Click | Pick what is lit, pick a line inside the piece, extend the picked run |
```

Without a palette button:

| Input | Action |
| --- | --- |
| Click | Pick the run under the cursor |
| Shift+Click | Extend the picked run. An edge that does not continue it is refused |
| **X** or **Del** | Remove the seam under the cursor |
| Right click | Clear the picks, ghosts or notch mode. With none of them, leave |

**N** again leaves notch mode. Join needs a sewn seam.

```{table}
:align: left

| Icon | Label | Meaning |
| --- | --- | --- |
| ![run_a](../images/snap_merge/icons/run_a.png){width=24px} | Pick A | Click a border |
| ![run_b](../images/snap_merge/icons/run_b.png){width=24px} | Pick B | Click a border of another piece, or the other side of a dart |
| ![sew](../images/snap_merge/icons/sew.png){width=24px} | Sew | Ready: press Enter |
| ![gap_close](../images/snap_merge/icons/gap_close.png){width=24px} | Too close | Pieces start too close |
| ![gap_far](../images/snap_merge/icons/gap_far.png){width=24px} | Far apart | Pieces start far apart |
| ![ease_heavy](../images/snap_merge/icons/ease_heavy.png){width=24px} | Heavy ease | Ease is heavy |
| ![ease_mismatch](../images/snap_merge/icons/ease_mismatch.png){width=24px} | Mismatch | The runs hardly match |
```

```{figure} ../images/snap_merge/tailor_mode_panel.png
:alt: Tailor panel while Tailor Mode runs: the Tailor Mode button is pressed, above the Finished View button, one seam and the active seam's settings.
:width: 720px

The panel in Tailor Mode: the **Tailor Mode** button is pressed.
```
````

**Darts.** Click one side of the dart, then the other side on the same piece.
The two sides may meet at the tip. They may not share an edge. A picked run
clicked again is let go. If that was A and B is on the same piece, B becomes A.

What went wrong is said above the steps. Fix it, then click again. Errors are listed [below](tailor_messages.md).

## Sewing Selected Edges

Without the mode:

1. Put both pieces in Edit Mode together (select both, press Tab).
2. Select a run of connected edges on each piece.
3. Press the big **Sew** icon of the **Sew** section. It shows only in Edit Mode.

```{figure} ../images/snap_merge/tailor_panel.png
:alt: Tailor panel: Cloth and Body with the fabric menu below them, Tailor Mode and Find Seams, the Sew section of Edit Mode, Check, Finished View, Topstitch, Bar Tack, Buttonhole, Turned Edge, Sew First, one seam row with its settings, and Fold Lines.
:width: 360px

The **Tailor** panel, from top to bottom as the work goes: cloth and body, sew, check, look, simulate, seams. Here it is in Edit Mode, with the picked runs and **Sew**.
```

The panel is made of icons. Hover one for its tip. Red marks a problem. A button that cannot act now is not shown.

**What the icons of the panel mean:**

````{toggle}
**Mode, check and simulation**

```{table}
:widths: auto

| Icon | Meaning |
| --- | --- |
| ![](../images/snap_merge/icons/tailor_mode.png){width=22px} ![](../images/snap_merge/icons/find_seams.png){width=22px} | Tailor Mode and, with two pieces or more, Find Seams. |
| ![](../images/snap_merge/icons/check.png){width=22px} | Check the start pose, as [Check Start Pose](sim/simulating.md) does. A green tick when it is ready, else in red how many triangles cross, are too close or are stretched too far. A change to a checked object takes the answer away. |
| ![](../images/snap_merge/icons/hold.png){width=22px} ![](../images/snap_merge/icons/slides.png){width=22px} | [Hold](tailor_fitting.md#hold-a-waist) an edge on the body. Under **Check**: the garment would slide this far down, and **Hold** beside it stops that. |
| ![](../images/snap_merge/icons/sew_first.png){width=22px} | [Sew First](tailor_fitting.md#sew-first), with its frames. In red, the body that moves before they are over. |
| ![](../images/snap_merge/icons/warn.png){width=22px} | The widest [open seam](tailor_fitting.md#sew-first) of the simulation: how far, and at which piece. |
```

**The seam itself**

```{table}
:widths: auto

| Icon | Meaning |
| --- | --- |
| ![](../images/snap_merge/icons/seam.png){width=22px} ![](../images/snap_merge/icons/weld.png){width=22px} ![](../images/snap_merge/icons/weld_closed.png){width=22px} | How the seam is held: **Stitch**, **Weld** from the start, or welded **When Closed**. |
| ![](../images/snap_merge/icons/bend_one.png){width=22px} | **Bends as One**: the stitched seam resists folding like the cloth around it. **Stiffness** beside it is that of the stitches. |
| ![](../images/snap_merge/icons/run_a.png){width=22px} ![](../images/snap_merge/icons/run_b.png){width=22px} | Piece A (orange) and piece B (blue), with the run length. |
| ![](../images/snap_merge/icons/ease_matched.png){width=22px} ![](../images/snap_merge/icons/ease_ok.png){width=22px} ![](../images/snap_merge/icons/ease_heavy.png){width=22px} ![](../images/snap_merge/icons/ease_mismatch.png){width=22px} | Ease grade: matched, ease, heavy, mismatch. Heavy and mismatch are red, for they will pull. They are amber where pleats, an ease gathered at one place or **Ease In** takes the difference up. |
| ![](../images/snap_merge/icons/tie.png){width=22px} | Number of ties. |
| ![](../images/snap_merge/icons/reverse.png){width=22px} ![](../images/snap_merge/icons/select.png){width=22px} ![](../images/snap_merge/icons/trash.png){width=22px} | Reverse, select the edges, remove the seam. |
| ![](../images/snap_merge/icons/eye_on.png){width=22px} ![](../images/snap_merge/icons/rebuild.png){width=22px} | Show the tie lines. Rebuild the seams of the pair. |
```

**Gap, stride, ease, fold and pleats**

```{table}
:widths: auto

| Icon | Meaning |
| --- | --- |
| ![](../images/snap_merge/icons/gap_close.png){width=22px} ![](../images/snap_merge/icons/gap_far.png){width=22px} ![](../images/snap_merge/icons/bring_together.png){width=22px} | The pieces start too close or too far apart. The last icon moves A to the safe gap. A welded seam is never too close. |
| ![](../images/snap_merge/icons/stride.png){width=22px} | Stride 1 to 4, or the plus and minus buttons. |
| ![](../images/snap_merge/icons/ease_uniform.png){width=22px} ![](../images/snap_merge/icons/ease_middle.png){width=22px} ![](../images/snap_merge/icons/ease_start.png){width=22px} ![](../images/snap_merge/icons/ease_end.png){width=22px} | Where the ease gathers. With 2, 3 or 4, how sharply. |
| ![](../images/snap_merge/icons/fold.png){width=22px} ![](../images/snap_merge/icons/fold_flip.png){width=22px} ![](../images/snap_merge/icons/fold_pose.png){width=22px} | With **Weld** on: the [fold](tailor_seams.md#fold) of the seam, flip it, read it from the start pose. |
| ![](../images/snap_merge/icons/pleat.png){width=22px} | **Pleats**, **Off** or **On**. **On** hides the ease and notch rows. |
```

**Trimmings and notches**

```{table}
:widths: auto

| Icon | Meaning |
| --- | --- |
| ![](../images/snap_merge/icons/fasten.png){width=22px} ![](../images/snap_merge/icons/fasten_bend.png){width=22px} ![](../images/snap_merge/icons/trash.png){width=22px} | [Fasten](tailor_trimmings.md#fasten-a-trimming) a trimming, bend it with the cloth, unfasten it. |
| ![](../images/snap_merge/icons/notch.png){width=22px} ![](../images/snap_merge/icons/notch_auto.png){width=22px} ![](../images/snap_merge/icons/clear.png){width=22px} | Add a notch (Edit Mode), notch the shared corners or the middle, clear the notches. |
```
````

Below them, one button is always the next step to the simulated garment, in this order:

1. **Arrange**, while a seam is still wide open.
2. **Capture Body**, for a body that moves or bends. It comes back when **Transfer** finds the body changed since.
3. **Connect**, **Start Server**, **Transfer**, **Simulate** and **Fetch**, the buttons of the
   [Solver](sim/simulating.md) panel.
4. **Finished View**, once the result is there.
5. **Start Over**, which clears the result.

The small icon beside a step is the one after it, to leave **Arrange** or **Finished View** out.
Beside **Simulate** it is **Transfer**, which sends a changed garment over again.
While the solver works, the row says what it does and its X stops it. An error is
written under it in red.

A row of the **Seams** list is one seam: its name, or the two pieces while it has
none, and how well the runs match. Click it to open its settings under the row.
**Bends as One** and **Stiffness** there apply to every seam of the two pieces. A warning
icon and a red rebuild button mark a seam that its pieces no longer fit.

**Sew** is the operator **Sew Selected Edges**. The seam joins the pair of the two
objects. The pair is made if there is none. Nothing moves. <!-- [feature] op:object.tailor_sew_selected -->

**Seam settings**

| Setting | What it does |
| --- | --- |
| **Ease** | When one run is longer, the extra length is spread along the seam. The panel shows it as a percent. |
| **Notches** | Pin one vertex of A to one vertex of B, as a tailor matches marks. The seam is matched between notches. <!-- [feature] op:object.tailor_add_notch --> <!-- [feature] op:object.tailor_clear_notches --> |
| **Stride** | Ties every n-th vertex of A. The ends are always tied. Click 1 to 4 (**Set Seam Stride**), or **-** and **+** (**Seam Stride**). <!-- [feature] op:object.tailor_set_stride --> <!-- [feature] prop:OBJECT_OT_TailorSetStride.pair_index --> <!-- [feature] prop:OBJECT_OT_TailorSetStride.seam_index --> <!-- [feature] prop:OBJECT_OT_TailorSetStride.stride --> <!-- [feature] prop:OBJECT_OT_TailorSewSelected.stride --> <!-- [feature] op:object.tailor_step_stride --> |
| **Reverse** | Flips B when its run goes against A. It is chosen for you unless you turn off **Auto Direction**, and the button **Reverse Seam** flips a made seam. <!-- [feature] prop:OBJECT_OT_TailorSewSelected.reverse --> <!-- [feature] prop:OBJECT_OT_TailorSewSelected.auto_direction --> |

**Working on made seams**

- **Select Seam**, **Remove Seam**, **Rebuild Seams**: pick a seam's edges,
  delete it, or tie it again after the meshes change. <!-- [feature] op:object.tailor_select_seam --> <!-- [feature] op:object.tailor_remove_seam --> <!-- [feature] op:object.tailor_reverse_seam --> <!-- [feature] op:object.tailor_rebuild_seams -->
- **Rename Seam** (pencil), **Remove Notch** (the X beside each listed notch) and **Remove All Seams of the Pair** (trash; Undo restores them). <!-- [feature] op:object.tailor_rename_seam --> <!-- [feature] prop:OBJECT_OT_TailorRenameSeam.pair_index --> <!-- [feature] prop:OBJECT_OT_TailorRenameSeam.seam_index --> <!-- [feature] prop:OBJECT_OT_TailorRenameSeam.name --> <!-- [feature] op:object.tailor_remove_notch --> <!-- [feature] prop:OBJECT_OT_TailorRemoveNotch.pair_index --> <!-- [feature] prop:OBJECT_OT_TailorRemoveNotch.seam_index --> <!-- [feature] prop:OBJECT_OT_TailorRemoveNotch.notch_index --> <!-- [feature] op:object.tailor_remove_pair_seams --> <!-- [feature] prop:OBJECT_OT_TailorRemovePairSeams.pair_index -->
- MCP `select_seam` makes a seam active and selects its edges on both pieces. <!-- [feature] tool:select_seam -->
- Clicking a seam in the list runs **Activate Seam**: it becomes the one the panel edits (**Active Seam**). <!-- [feature] op:object.tailor_activate_seam --> <!-- [feature] prop:OBJECT_OT_TailorActivateSeam.pair_index --> <!-- [feature] prop:OBJECT_OT_TailorActivateSeam.seam_index --> <!-- [feature] prop:OBJECT_OT_TailorStepStride.pair_index --> <!-- [feature] prop:OBJECT_OT_TailorStepStride.seam_index --> <!-- [feature] prop:OBJECT_OT_TailorStepStride.delta -->

**How seams are addressed and stored**

- Each seam operator takes the pair and the seam by number, and uses the
  selected ones when they are left out. <!-- [feature] prop:_SeamOperator.pair_index --> <!-- [feature] prop:_SeamOperator.seam_index --> <!-- [feature] prop:OBJECT_OT_TailorRebuildSeams.pair_index -->
- The seams of a pair are stored as text on the pair (**Seams JSON**), with the
  selected one next to it. <!-- [feature] prop:MergePairItem.seams_json --> <!-- [feature] prop:MergePairItem.seams_index -->

## Find Seams

**Find Seams** proposes the runs that belong together. It cuts each piece's
boundary at its corners. Then it scores each pair of runs of different pieces.
The score weighs the length (the ease), the corners they share and how near
their ends are. Each run is used once. Runs a seam already uses are left out.
A match needs a score of **Min Score** (0.6) and an ease within **Max Ease %** (10). With two or more cloth meshes selected, only those are searched. Otherwise
every **Shell** piece is. <!-- [feature] op:object.tailor_find_seams --> <!-- [feature] prop:OBJECT_OT_TailorFindSeams.min_score --> <!-- [feature] prop:OBJECT_OT_TailorFindSeams.max_ease_percent -->

- Without **Sew**, it only reports the best match. In Tailor Mode (**F**), it
  [shows the matches](#find-matching-borders) to keep or drop.
- **Find Seams** in the panel opens Tailor Mode with the matches shown (`find`), or
  shows them in the mode that runs. **Enter** sews them, also with the pointer still on the panel. <!-- [feature] prop:OBJECT_OT_TailorMode.find -->
- A match whose ties run through a body, as at a waist or a hem, starts switched
  off: it is an opening. Click its ring to keep it.
- With **Sew**, an option for scripts, it sews every match found but those openings. <!-- [feature] prop:OBJECT_OT_TailorFindSeams.sew -->
- Closed loops are not proposed.

## Pleated Seams

A pleated edge runs forward, back and forward along the band it is sewn to. Ties
by length would pull the pleats out of place. A pleated seam ties each vertex where
the pressed pleats put it. The layers of a pleat then meet the band at the same
points. <!-- [feature] op:object.tailor_set_pleated --> <!-- [feature] prop:OBJECT_OT_TailorSetPleated.pleated -->

```{figure} ../images/tailor/pleats.svg
:alt: A pleated edge seen from above, zigzagging over a straight band, with a dashed tie from each vertex down to the band.
:width: 640px
```

1. Fold the pleats. Place the piece where it sits on the band, or lay it flat
   anywhere, facing the way it will be worn.
2. Pick the pleated run first, then the band. For a piece laid away from the band,
   pick only the stretch the pressed edge covers, to within two edges of the band.
3. In Tailor Mode press **P** (**Pleats**), then **Enter**.

For a seam already made, set **Pleats** to **On** in the panel (**Pleated Seam**). With **Sew
Selected Edges**, turn on **Pleated**. From a script or MCP, pass `pleated=True`
to `sew_seam` or `update_seam`. <!-- [feature] prop:OBJECT_OT_TailorSewSelected.pleated -->

The places are read when the seam is made and then kept. Moving the pieces later
does not change the ties. A pleated seam takes no notches, direction or ease. Its
percent shows how much longer the pleated run is.

## Flatten to Pattern

A piece modeled curved has no flat pattern yet. Select it and press **Flatten to
Pattern** in the Tailor panel. It lays the piece flat with as little stretch as
possible and writes it, in meters, to the UV map **UVMap**. That map is
overwritten. <!-- [feature] op:object.tailor_flatten --> <!-- [feature] prop:OBJECT_OT_TailorFlatten.uv_map -->

The report gives the worst stretch in percent. Then set **Rest Shape** to
[Flat Pattern](params/material.md) with that map and a scale of 1. Flatten
before sewing, since seams are measured when they are made.

The piece must be one part with one outline. A closed surface, a tube or a piece
with a hole is refused. So is a piece that cannot lie flat without folding over,
or one with triangles too thin for a pattern.
Cut it into more pieces and sew them.

```python
worst = solver.flatten_to_pattern("Front", uv_map="UVMap")
```

MCP: `flatten_to_pattern`. In the node editor, an **Action** node runs it. <!-- [feature] tool:flatten_to_pattern --> <!-- [feature] api:_Solver.flatten_to_pattern --> <!-- [feature] msg:OBJECT_OT_TailorFlatten.laid_flat_in_worst_stretch -->

## Ease and Notches

**Ease** sets where the extra length of the longer run goes. **Uniform** spreads
it along the seam. **Middle** gathers it at the middle. **Start** and **End**
gather it at that end. **Strength** sharpens it. **Set Ease** changes a made seam. <!-- [feature] op:object.tailor_set_ease -->

```{figure} ../images/tailor/ease.svg
:alt: Four seams with a short run A and a long run B: the ties spread evenly, or crowd at the middle, start or end.
:width: 100%
```

**Notch Corners** adds a notch at each pair of corresponding corners, when both
runs have as many. Two runs without a corner get one notch at the middle, unless you set the angle. **Corner Angle** is the turn that makes a corner. Tick it while sewing, or press it on a made seam. <!-- [feature] op:object.tailor_auto_notch --> <!-- [feature] prop:OBJECT_OT_TailorSewSelected.auto_notches --> <!-- [feature] prop:OBJECT_OT_TailorAutoNotch.corner_degrees -->

```{figure} ../images/tailor/notch.svg
:alt: Without a notch the marks on A and B are tied to other points; with a notch they are tied to each other.
:width: 640px
```

The ease is graded, and a heavy or mismatched seam is reported as a warning:

| Grade | Ease |
| --- | --- |
| *matched* | to 0.5 percent |
| *ease* | to 5 percent |
| *heavy* | to 10 percent |
| *mismatch* | beyond |

### Changing and Re-sewing Seams

- Sewing the same two runs again, from either end, replaces that seam. Its name and
  fold stay.
- A seam belongs to the meshes as they were sewn. After vertices are added or
  removed it is refused; remove it and sew it again.
- Seams cannot be changed during a capture, bake, Render Animation, Transfer
  encode, Resolve Intersections run or pending Run, or on a linked scene.
- A run may go round corners: pass its vertices as one list.
- List every vertex of a run in order. Each step must follow an edge, so
  `[0, 2, 4]` across a mesh is refused. A seam saved that way before keeps working.

## Bring Pieces Together

A seam whose pieces start closer than the contact offsets stops the solver.
The seam reports its **gap** against the **keep gap**. The keep gap is the snap
rule: both pieces' contact gap and offset, summed, times 1.1.
**Bring Pieces Together** moves piece A so the seam starts at that gap, and ties
it again. Where the body lies in the way, the sewn pieces go round it, as
[Arrange](#arrange) does: the status bar shows the progress, and **Esc** cancels.
It is one undo step. The active seam shows *Too close* (nearer than
the keep gap) or *Far apart* (farther than the longer run) with a **Bring
together** button. In Tailor Mode press **B**. <!-- [feature] op:object.tailor_bring_together -->

## Arrange

Lay each piece roughly at its side of the body and sew. Then press
![](../images/snap_merge/icons/arrange.png){width=22px} **Arrange** in the **Tailor** panel. The pieces go round
the figure: nothing crosses, the seams are nearly shut, and the cloth has its cut
size. The status bar shows the progress, **Esc** cancels, and it is one undo step.
<!-- [feature] op:object.tailor_arrange --> <!-- [feature] tool:arrange_on --> <!-- [feature] api:_Solver.arrange_on -->

```{figure} ../images/tailor/pieces.png
:alt: A figure with the front, two back pieces and waistband of a skirt pulled apart, yellow seam ties joining their borders.
:width: 560px

The sewn pieces of the skirt example, pulled apart to show the ties.
```

If it finds no clean start, nothing is moved and the message says which pieces still
cross, and at what height. Lay those farther apart; a piece that crosses itself
before it is arranged has to be untangled first. From Python, MCP or the node editor, `layers`
says which piece lies on which, the inner one first.

A piece that lay flat keeps that shape as its cut: it becomes its
[flat pattern](params/material.md#rest-shape-per-object), in a UV map called `Cut`.
A pattern you chose stays. If a piece is too small for the figure, the message says
where and by how much. Cut it wider there, or turn on **Ease In** if the stretch is
under 50 %. **Check** then offers it as a button.
<!-- [feature] prop:OBJECT_OT_TailorArrange.clearance --> <!-- [feature] prop:OBJECT_OT_TailorArrange.objects --> <!-- [feature] prop:OBJECT_OT_TailorArrange.collider --> <!-- [feature] prop:OBJECT_OT_TailorArrange.layers -->

## Tailored Garments

The **Examples** panel builds these. Three small scenes each show one part of
sewing. The rest are whole garments around a static mannequin, each pattern
piece its own shell, sewn the way a tailor does.

**Small scenes**

| Example | Pieces and seams |
| --- | --- |
| `tailor-side-seam.py` | *Side seam with ease*: two panels on a rail, the front edge 8 percent longer |
| `tailor-sleeve-cap.py` | *Sleeve cap with notches*: a set-in sleeve sewn to an armhole |
| `tailor-closed-tube.py` | *Closed tube from two half-pipes*: two seams close a tube |

**Trousers and overalls**

| Example | Pieces and seams |
| --- | --- |
| `tailor-trousers.py` | Wool trousers cut from a flat pattern: pressed crease, fly, crotch curve, slant pockets, back welt pockets, one back dart per side, belt loops, waistband with overlap |
| `tailor-jeans.py` | Denim jeans: pointed yoke, scooped front pockets, coin pocket, patch pockets, orange topstitching, rivets, belt loops, waistband with button tab |
| `tailor-overalls.py` | Denim bib overalls: bib with chest pocket, straps with buckle plates, back patch pockets, rivets, contrast stitching |

**Skirts**

| Example | Pieces and seams |
| --- | --- |
| `tailor-skirt.py` | Pinstriped A-line skirt cut from a flat pattern: darted front and backs, stripes that meet at the side seams, invisible centre-back zip, buttoned waistband |
| `tailor-pencil-skirt.py` | Lined pencil skirt cut from a flat pattern: eight darts, shaped side seams, invisible centre-back zip over a lapped vent, buttoned waistband |
| `tailor-circle-skirt.py` | Full circle skirt cut from a flat pattern: a half ring and two quarters without darts, falls in deep flutes, invisible centre-back zip, buttoned waistband |
| `tailor-pleated-skirt.py` | Tartan skirt cut as a kilt from a flat pattern: knife pleats held by a pressed fold shape, stitched down to the hip, invisible centre-back zip, buttoned waistband |

**Tops, dress and apron**

| Example | Pieces and seams |
| --- | --- |
| `tailor-jacket.py` | Navy sack jacket drafted as flat pattern pieces: notch lapels turned on the roll line, two-part collar, side panels, two-piece set-in sleeves with cap ease, flap and breast pockets, waist darts and a centre vent. The figure wears a shirt and trousers and lowers its arms once the jacket is sewn; the finished view shows it with the seams joined |
| `tailor-vest.py` | Suit waistcoat cut from a flat pattern: worsted fronts with a V neck, points, long front darts and canvas along the edge, satin back with darts that a shorter strap gathers (**Ease In**), five buttons tied straight through, side vents. In the finished view the edges are turned in and topstitched, and welts, buttonholes, buttons and buckle are fastened to it |
| `tailor-shirt.py` | Cotton shirt: button placket, yoke, collar on its stand, set-in sleeves with plackets and cuffs, curved hem, patch pocket |
| `tailor-dress.py` | Princess-seam dress: seven bodice panels with armholes, shoulder seams, scooped neckline and facings, closed back zip, A-line skirt with curved hem |
| `tailor-apron.py` | Bib apron of cotton twill cut in one piece: neck strap with a slider, three patch pockets sewn on three sides, waist ties lapped and sewn at the back; nothing is pinned |

**Bags and umbrella**

| Example | Pieces and seams |
| --- | --- |
| `tailor-tote.py` | Soft leather tote on a plinth: front, back and two side gussets with a pressed fold, a base on a stiffener, two handles sewn on in boxes, a turned and faced top edge; it slumps over a book and a pouch |
| `tailor-bucket-bag.py` | Soft leather bucket bag on a plinth: two halves on a round base, a turned and faced top edge, a cord through sixteen real holes that draws the neck together, a strap of two layers sewn on; a pouch lies inside |
| `tailor-umbrella.py` | Walking umbrella lying open on the floor: eight pongee gores cut flat and a little small, sewn edge to edge and tied to curved steel ribs with **Hold** at the crown, the joints and the tips; a tie band hangs from one seam |
