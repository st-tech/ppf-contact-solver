# Tailor Messages

## Tailor Mode and Picking

| Message | When | What to do |
| --- | --- | --- |
| *Tailor mode is already running* | The mode is on. **Find Seams** also says it in a window that shows another scene than the mode's. | Press Esc first. <!-- [feature] msg:OBJECT_OT_TailorMode.tailor_mode_is_already_running --> |
| *Tailor mode ended: ...* | Its 3D view closed or changed, the scene switched, or Edit or Sculpt Mode came on. | Start it again. |
| *Tailor mode works in Object Mode* | Edit or Sculpt Mode is on. | Return to Object Mode. <!-- [feature] msg:OBJECT_OT_TailorMode.tailor_mode_works_in_object_mode --> |
| *No Shell pieces to sew: put the cloth meshes in a Shell group* | No piece is in a Shell group. | Select the meshes and press **Cloth**. <!-- [feature] msg:OBJECT_OT_TailorMode.no_shell_pieces_to_sew_put --> |
| *Pick a run on this piece first*, *That edge does not continue the run* | A Shift+Click could not extend. | Click an edge that continues the run. |
| *Pick two borders or click a seam first* | **N**, **K**, **R**, **E** or **P** with nothing to act on. | Pick A and B, or click a seam. |
| *Pick the two runs of the seam first* | Enter before both runs are picked. | Pick A and B. |
| *Click a vertex on the picked run* | A notch click missed the runs. | Click a vertex of run A or B. |
| *No matching borders found* | **F** found nothing. | Pick the runs by hand. |
| *Keep a found seam first* | Enter with every found seam dropped. | Click a ring to keep one. |
| *The two runs share an edge; pick the two sides of the seam* | Both picks are on one edge. | Pick the other side. |

## Sewing and Seam Changes

| Message | When | What to do |
| --- | --- | --- |
| *Select edges on exactly two meshes (edit both in multi-object edit mode); N found* | **Sew** found other than two meshes. | Edit exactly two pieces. <!-- [feature] msg:OBJECT_OT_TailorSewSelected.select_edges_on_exactly_two_meshes --> |
| *'X' needs exactly one run of selected edges; N found* | A piece has no run or several. | Select one connected run per piece. <!-- [feature] msg:OBJECT_OT_TailorSewSelected.needs_exactly_one_run_of_selected --> |
| *One run is a closed loop and the other is open* | Only one of the two runs is a loop. | Select two loops or two open runs. <!-- [feature] msg:OBJECT_OT_TailorSewSelected.one_run_is_a_closed_loop --> |
| *Sewed 'A' to 'B': N ties, ease X%* | A seam was made. | Check the ease. <!-- [feature] msg:OBJECT_OT_TailorSewSelected.sewed_to_ties_ease --> |
| *Only cloth can be sewn: 'X' is not in a Shell group* | A piece is in no **Shell** group. | Assign both pieces to one. |
| *This pair cannot be sewn* | The pair is not two **Shell** objects. | Fix the groups. <!-- [feature] msg:OBJECT_OT_TailorAddNotch.this_pair_cannot_be_sewn --> <!-- [feature] msg:OBJECT_OT_TailorSelectSeam.this_pair_cannot_be_sewn --> |
| *Reversed seam 'x': ease X%* | **Reverse Seam** ran. | None. <!-- [feature] msg:OBJECT_OT_TailorReverseSeam.reversed_seam_ease --> |
| *Reversed seam 'x': ease X%; notches cleared* | **Reverse Seam** ran on a seam with notches. | Place the notches again. <!-- [feature] msg:OBJECT_OT_TailorReverseSeam.reversed_seam_ease_notches_cleared --> |
| *Ease of seam is now* | **Set Ease** ran. | None. <!-- [feature] msg:OBJECT_OT_TailorSetEase.ease_of_seam_is_now --> |
| *Fold of seam is now* | **Fold from Start Pose** ran. | None. <!-- [feature] msg:OBJECT_OT_TailorFoldFromPose.fold_of_seam_is_now --> |
| *Fold of seam is X, the mean* | The angle in the start pose varies along the seam. | Check the angle, or type one. <!-- [feature] msg:OBJECT_OT_TailorFoldFromPose.fold_of_seam_is_the_mean --> |
| *Removed seam 'x'*, *Selected seam 'x'*, *Rebuilt N seams* | **Remove**, **Select** or **Rebuild** ran. | None. |
| *Rebuilt the stitch of A and B from N seams* | **Re-snap** ran on a pair with seams. | None. <!-- [feature] msg:_snap_pair_steps.rebuilt_the_stitch_of_and_from --> |
| *Moved 'X' to a gap of G from the seam* | **Bring Pieces Together** ran. | None. <!-- [feature] msg:OBJECT_OT_TailorBringTogether.moved_to_a_gap_of_from --> |

## Seam Problems

| Message | When | What to do |
| --- | --- | --- |
| *seam 'x' was sewn when 'X' had N vertices, and it has M now* | Vertices were added or removed. | Remove the seam and sew it again. |
| *This pair has no seam selected* | The pair has no seam to act on. | Select a seam in the list. <!-- [feature] msg:_resolve_target.this_pair_has_no_seam_selected --> |
| *This pair has no seams* | **Rebuild** found none. | Sew a seam first. <!-- [feature] msg:OBJECT_OT_TailorRebuildSeams.this_pair_has_no_seams --> |
| *No merge pair selected* | No pair is chosen. | Select a pair in the **Merge Pairs** box. <!-- [feature] msg:_resolve_target.no_merge_pair_selected --> <!-- [feature] msg:OBJECT_OT_TailorRebuildSeams.no_merge_pair_selected --> |
| *Seam 'x': the runs differ by X%* | The ease is heavy or a mismatch. | Check the two runs are one seam. <!-- [feature] msg:_warn_seam.seam_the_runs_differ_by_check --> |
| *Seam 'x' starts G apart, closer than the solver keeps (K)* | The pieces start inside the contact offsets. | Press **Bring Pieces Together**. <!-- [feature] msg:_warn_seam.seam_starts_apart_closer_than_the --> |
| *Seam cannot fold: its run lies on the face* | A folded seam is not on the cut edge of a piece. | Set **Fold** to 0. |
| *Seam cannot fold: the faces along it point to both sides* | The normals of piece A disagree along the seam. | Recalculate its normals. |
| *Seam cannot fold welded: the fronts of its two sides point to opposite sides* | A welded seam with a fold, and one piece faces the other way. | Flip the normals of one, or use **Stitch**. |

## Notches

| Message | When | What to do |
| --- | --- | --- |
| *Select exactly one vertex of seam 'x' on 'X'* | **Add Notch** needs one vertex. | Select one vertex on a seam run. <!-- [feature] msg:OBJECT_OT_TailorAddNotch.select_exactly_one_vertex_of_seam --> |
| *Added notch N to seam* | A notch was made. | None. <!-- [feature] msg:OBJECT_OT_TailorAddNotch.added_notch_to_seam --> |
| *Cleared the notches of seam* | **Clear Notches** ran. | None. <!-- [feature] msg:OBJECT_OT_TailorClearNotches.cleared_the_notches_of_seam --> |
| *N notches on seam 'x'* | **Notch Corners** ran. | None. <!-- [feature] msg:OBJECT_OT_TailorAutoNotch.notches_on_seam --> |
| *The two runs do not have the same corners; no notch was added* | The corner counts differ. | Place notches by hand. <!-- [feature] msg:OBJECT_OT_TailorAutoNotch.the_two_runs_do_not_have --> |

## Find Seams

| Message | When | What to do |
| --- | --- | --- |
| *Find Seams needs two or more cloth pieces* | Fewer than two **Shell** pieces. | Add pieces. |
| *No matching runs found; lower Min Score or raise Max Ease %* | **Find Seams** found none. | Lower **Min Score** or raise **Max Ease %**. <!-- [feature] msg:OBJECT_OT_TailorFindSeams.no_matching_runs_found_lower_min --> |
| *Found N seams, best 'a' to 'b' with ease X; turn on Sew to sew them* | **Find Seams** ran without **Sew**. | Turn on **Sew**. <!-- [feature] msg:OBJECT_OT_TailorFindSeams.found_seams_best_to_with_ease --> |
| *Sewed N of M found seams* | **Find Seams** ran with **Sew**. | None. <!-- [feature] msg:OBJECT_OT_TailorFindSeams.sewed_of_found_seams --> |

## Finished View Messages

| Message | When | What to do |
| --- | --- | --- |
| *Finished view: joined N seams of M pieces* | **Finished View** ran. | None. <!-- [feature] msg:OBJECT_OT_TailorFinishedView.finished_view_joined_seams_of_pieces --> |
| *Sew the pieces first: there is no seam to finish* | **Finished View** found no seam. | Sew a seam first, or select the cloth to show. |
| *Not in the finished view: ...* | No seam joins this cloth to the pieces shown. | Select it with the garment and press **Finished View** again. <!-- [feature] msg:OBJECT_OT_TailorFinishedView.not_in_the_finished_view_select --> |
| *A modifier of 'X' adds or removes vertices, so its seams cannot be joined* | **Finished View** met such a modifier on a piece. | Apply the modifier or turn it off. |
| *'X' is linked from another .blend* | **Finished View** met a linked piece, or an override of one. | Make the object local. |
| *The mesh of 'X' changed*, *The seams changed* or *A piece was deleted since the finished view was made* | The view is older than the garment. | Press the rebuild button. |
| *The finished view was deleted, and its pieces do not render* | The view object was deleted by hand. | Press **Finished View** to turn it off, or the rebuild button. |
| *Object 'X' is the finished view of sewn pieces, not cloth* | The view was added to a group. | Add the pieces. |

## Hold and Tack

| Message | When | What to do |
| --- | --- | --- |
| *There is no body to hold the cloth on* | No figure is in a Static group. | Select the figure and press **Body**. |
| *This edge is pinned already* | The edge has another pin. | Remove that pin, or leave it: it holds the edge. |
| *Click where two layers lie on each other* | **Tack** met one layer, or the second lies more than 10 cm below. | Turn the view, or lay the pieces on each other. <!-- [feature] msg:OBJECT_OT_TailorTack.click_where_two_layers_lie_on --> |
| *Tack 'X': the place on 'Y' is no longer on its pattern* | The piece got a smaller pattern. | Remove the tack and make it again. |

## Trimmings

| Message | When | What to do |
| --- | --- | --- |
| *Object 'X' is fastened to a piece and is never simulated* | A fastened trimming was added to a group. | **Unfasten** it first. |
| *'X' has child objects, which would stay behind* | **Fasten** was pressed for a parent object. | Join the children into it. |
| *Select the trimming first: an object that is in no group* | Tooltip of the gray **Fasten** button. | Select a trimming. |
| *Click a place on the cloth* | **Fasten** was clicked beside every piece. | Click on a piece. <!-- [feature] msg:OBJECT_OT_TailorFasten.click_a_place_on_the_cloth --> |
| *'X' has no UV map to say where on it* | **Fasten** met a piece that is not unwrapped. | Unwrap it flat. |
| *'X' is simulated. Take it out of its group first* | A script fastened a grouped object. | Remove it from its group. |
| *'X' is fastened itself* | The piece is a fastened object. | Name a piece of cloth. |
| *'X' is the finished view. Name the piece itself* | A script named the finished view. | Name the piece. |
| *'X' has no surface to fasten*, *has no faces to fasten to* or *is empty* | The object or piece cannot be used. | Use a mesh, curve, surface or text on a mesh. |
| *'X' is from another .blend file* | The trimming is linked. | Make it local. |
| *(u, v) is not on the pattern of 'X'* | `at` lies outside the UV map. | Give a place inside it. |
| *Say where on the piece* | A script gave no `at` for a rigid object. | Give `at`, or set `bend`. |
| *'X' is not drawn on the pattern* | Without `at`, x and y do not fall on the UV map. | Draw it at the piece's U and V. |
| *'X' is not fastened* | `unfasten` named a free object. | None. |

The row **Stitch**, **Weld**, **When Closed** says how the solver holds the
selected seam. <!-- [feature] op:object.tailor_weld_seam --> <!-- [feature] prop:OBJECT_OT_TailorWeldSeam.when -->

- **Stitch**, the default, sews it. The edges can slide along each other by about
  the contact gap.
- **Weld** joins the two edges vertex to vertex from the start, so they cannot
  slide. They must start together. The seam can fold where the fronts of both
  sides agree.
- **When Closed** sews the seam first, and joins its edges once they have met. The
  pieces may start apart. From then on the seam stretches and bends like the cloth
  beside it. It can fold where the fronts of both sides agree, and does so once closed.

For the last two, both edges must be divided alike. The two sides may be one
object.

```{figure} ../images/snap_merge/tailor_weld_closed.png
:alt: Tailor panel with Sew First on. The active seam has the buttons Stitch, Weld and When Closed, and When Closed is pressed.
:width: 360px

**When Closed**: sewn over the frames of **Sew First**, then one cloth.
```

**When Closed** needs [Sew First](tailor_fitting.md#sew-first): from its last frame on, each point
of the seam is joined as soon as its two ends have met. Without **Sew First** the
seam shows **Turn on Sew First**, which does so, and **Transfer** refuses it. The panel counts the welded points
during the run. After it, a seam with points left has the warning sign in the list.
Rest the mouse on it to read why: they did not close, they cannot become one cloth
there, or something is in between. Those points stay stitched.

Limits:

- Both objects are **Shell**. Other pairs are refused.
- The two sides may be one object, which sews a dart or a tube. Their runs share no edge.
- **Bends as One** may be on or off. See [Weld a Sewn Seam](tailor_seams.md#weld-a-sewn-seam).
- A pair holds many seams.

In Python and MCP the runs are named by vertex numbers, so no Edit Mode is
needed. `get_edge_run` turns edges into ordered runs.

```python
run_a = solver.get_edge_run("Sleeve", "selected")[0]["vertices"]
run_b = solver.get_edge_run("Body", "0-9")[0]["vertices"]
solver.sew_seam("Sleeve", run_a, "Body", run_b, notches=[(0, 0), (6, 8)])
solver.get_seams()                      # ties, lengths and ease per seam
solver.update_seam("Sleeve", "Body", 0, stride=2)
solver.set_merge_pair_properties(object_a="Collar", object_b="Stand", weld=True)
solver.update_seam("Collar", "Stand", 0, fold_angle=180)
solver.update_seam("Collar", "Stand", 0, fold_from_start=True)
solver.update_seam("Front", "Back", 0, allowance="felled", allowance_width=0.012, allowance_on="Back")
solver.remove_seam("Sleeve", "Body", 0)
solver.rebuild_seams("Sleeve", "Body")
solver.suggest_seams(["Front", "Back"])  # matching runs, best first
solver.sew_seam("Sleeve", run_a, "Body", run_b, ease="middle", auto_notches=True)
solver.sew_seam("Sleeve", run_a, "Body", run_b, weld=True, stitch_stiffness=5.0)
solver.bring_pieces_together("Sleeve", "Body", 0)
solver.arrange_on(["Front", "Back", "Pocket"], collider="Figure", layers=["Front", "Pocket"])
solver.add_finished_view(thickness=0.002)
solver.remove_finished_view()
solver.fasten("Button", "Front", at=120, lift=0.0005)
for one in solver.get_fastened():
    print(one["object"], one["piece"], one["at"])
solver.unfasten("Button")
```

<!-- [feature] prop:_SeamOperator.seam_index -->
The MCP tools, by task:

| Task | Tools |
| --- | --- |
| Seams | `get_edge_run`, `sew_seam`, `list_seams`, `update_seam`, `remove_seam`, `rebuild_seams`, `suggest_seams`, `bring_pieces_together`, `arrange_on` |
| Finished view | `add_finished_view`, `remove_finished_view` |
| Trimmings | `fasten`, `unfasten`, `list_fastened`; `sew_trimming` puts a simulated trimming's stitches back |
| Stitching and edges | `topstitch`, `bar_tack`, `buttonhole`, `turn_edge`, `list_turned_edges` |
| Tacks and holds | `tack`, `remove_tack`, `list_tacks`, `hold_edge`, `release_edge`, `list_held_edges` |
| Start frame | `start_from_frame`, `back_to_first_start` |

- `suggest_seams` takes `objects` (empty, or two or more) and `accept` (numbers,
  or `"all"`) to sew them.
- In the node editor, the **Sew Seam** node sews, and an **Action** node runs the
  other tools.
- Notches are pairs of positions along the runs, not vertex numbers.
- `fold_angle` is positive toward the front of the pieces. Where their fronts look
  to opposite sides, name the piece meant in `fold_side`.
