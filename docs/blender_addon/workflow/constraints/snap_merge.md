# 🧲 Snap and Merge

**Snap A to B** moves one object onto another and joins them with a soft stitch.
Use it to sew panels, close seams, or attach a rod to a cloth edge. One click:

1. Moves object A so the closest pair ends the applied gap apart (see
   [Gap Rules](#gap-rules)). If A is **Static**, B moves. Already-coincident
   objects are not moved.
2. Records a stitch for every source vertex in reach (see
   [What a Snap Records](#what-a-snap-records)).
3. Registers the two objects as a **merge pair**.

At **Transfer**, the stitches become a soft spring force. Rest length comes from
both **Contact Gap** values, and the meshes stay separate. Two **Shell** objects
can be [welded](#weld-two-shells) into one mesh instead. A pair made without a
snap has no stitch points (see
[Merge Pairs Without Snapping](#merge-pairs-without-snapping)).

:::{important}
**Snap is a set-level operation, not a single-vertex operation.** Every source
vertex in reach of the other object is stitched, and only those. Line up the
seam before you snap.

A vertex needs only the other surface in reach, not a vertex there. Rod targets
are measured to sampled rod points, so those points must line up.
:::

```{figure} ../../images/snap_merge/snap_set_level.svg
:alt: Two side-by-side panels. Left, "Edges aligned": a 4x4 patch A in blue on the left and patch B in green on the right, with A's right edge and B's left edge at the same four row heights; four short red dashed lines pair the seam vertices; a badge reads "4 / 4 edge pairs recorded". Right, "Edges misaligned": the same two patches with B shifted down so only A's bottom-right corner shares a row with B's top-left; one red dashed line connects that pair, three A-edge vertices are labeled as having no B match, and a badge reads "1 / 4 edge pairs recorded". A footer states that snap is a geometric alignment step, not a topology repair.
:width: 820px

Snap records a stitch for every source vertex within reach of the other
object, and for no other vertex. Left: matching subdivided patches produce
a full set of stitches in one pass. Right: a patch with only one corner
lining up with the other patch yields a single stitch, and the rest of the
seam stays unattached. In this schematic A is blue and B is green. The
reach is defined under [What a Snap Records](#what-a-snap-records).
```

## Snap and Merge Panel

<!-- [feature] panel:SNAPMERGE_PT_SnapAndMerge -->
In the 3D viewport sidebar (`N`), add-on tab, the **Snap and Merge** panel sits
below **Scene Configuration** and **Dynamics Groups**. It is **collapsed by
default** and holds:

- **Snap To Nearby Vertices**: **Object A (moves):** and **Object B (target):**
  pickers and **Snap A to B**.
- **Merge Pairs**, once a pair exists. <!-- [feature] list:OBJECT_UL_MergePairsList --> <!-- [feature] prop:State.merge_pairs_index -->
- The **Post Snap Exactly** checkbox.

<!-- [feature] msg:OBJECT_OT_PickSnapObject.is_not_a_snap_eligible_object -->
<!-- [feature] op:object.pick_snap_object -->
Each picker's eyedropper (**Pick from Selection**) sets the active object. It is
gray with none active. It accepts any mesh; an unlisted non-mesh is refused:
*is not a snap-eligible object*.

### Snap Two Objects

Before you snap:

- Put both objects in groups forming a
  [supported pair](#which-pairs-can-be-stitched). The pickers list a mesh once
  it is in a group, a curve only in a **Rod** group. Otherwise: *This object pair does not
  support stitching*. <!-- [feature] msg:_snap_pair_steps.this_object_pair_does_not_support -->
- Make library-linked objects local; they are rejected.
- Set the timeline to the **Starting Frame**. Snap reads the current frame's
  shape (modifiers and rig applied); **Transfer** reads the starting frame.
- Enable both objects in viewports and the view layer. Else: *'name' is disabled
  in viewports or excluded from the view layer*.
- Do not change frame during a snap. It stops with *The frame changed; nothing
  was moved*. <!-- [feature] msg:_snap_pair_steps.the_frame_changed_nothing_was_moved -->

To snap:

1. Choose **Object A (moves):** from the dropdown, or with the eyedropper.
2. Choose **Object B (target):** likewise.
3. Click **Snap A to B** (needs two different objects). The status bar reports,
   for example, *Stitched PatchA to PatchB (was 0.5000 apart, positioned at gap
   0.00221)*. It appears even if nothing was stitched. When the closest points
   coincide, nothing moves and it reads *Stitched PatchA to PatchB without
   moving either: the closest points coincide*.
4. Check the stitch lines and **Merge Pairs**. An error line about no stitch
   points means no source vertex was in reach. Move a source vertex closer and
   click **Re-snap**, or remove the pair.
5. Click **Transfer**, so the solver gets the moved geometry and new pair.

Snap changes only the object's location, not mesh data, and works with parented
objects.

```{figure} ../../images/snap_merge/panel.png
:alt: Snap and Merge panel expanded. The Snap To Nearby Vertices box shows Object A (moves) set to PatchA and Object B (target) set to PatchB, each with an eyedropper button, above the Snap A to B button. Below the box is the Post Snap Exactly checkbox, ticked.
:width: 500px

The **Snap To Nearby Vertices** box with **PatchA** chosen as Object A
(the object that moves) and **PatchB** as Object B (the target).
Clicking **Snap A to B** runs the snap on the pair set here.
```

```{figure} ../../images/snap_merge/snap_before.png
:alt: Before Snap A to B. Two identically subdivided square shell patches in the 3D viewport. PatchB (blue) sits at the origin and PatchA (magenta, selected) is shifted along the X axis only, with the same Y and the same Z plane. A clear gap separates PatchB from PatchA, and the patches are not joined.
:width: 520px

**Before.** Two identically subdivided patches, each in a **Shell**
group: **PatchB** (blue, at the origin, stays put) and **PatchA**
(magenta, shifted along the X axis only, same Y and same Z). A clear gap
separates them.
```

```{figure} ../../images/snap_merge/snap_after.png
:alt: After Snap A to B. The magenta PatchA has moved along the X axis and lies edge to edge with the blue PatchB in the same plane, so the two read as one 2x1 rectangle. The gap between them is too small to see at this scale.
:width: 520px

**After Snap A to B.** PatchA has moved along the X axis until its nearest
vertex sits the applied gap from PatchB (see [Gap Rules](#gap-rules)). The
patches are not welded: every seam vertex on PatchA is stitched to its
counterpart on PatchB by a recorded soft stitch, and the two stay separate
meshes. The gap is too small to see at this scale.
```
<!-- [feature] msg:OBJECT_OT_TailorBringTogether.moved_to_a_gap_of_from -->

### The Merge Pairs Box

```{figure} ../../images/snap_merge/merge_pairs.png
:alt: Snap and Merge panel after a snap. The Merge Pairs list holds PatchA and PatchB, selected, with its eye icon on. Re-snap, Remove and Stitch Stiffness 1.00 are below.
:width: 360px

The **Merge Pairs** box with one pair selected.
```
<!-- [feature] msg:OBJECT_OT_ResnapMergePair.no_merge_pair_selected -->

- A list of pairs as *A ↔ B*. The eye (**Show Stitch**) toggles stitch lines. An
  error icon means an object is missing from the file. <!-- [feature] prop:MergePairItem.show_stitch -->
- **Re-snap** repeats the snap on the selected pair: it moves A (or the
  non-Static object) and records stitches. Position objects first. Use it after
  mesh edits or [reported problems](#pairs-that-cannot-stitch).
- **Remove** deletes the selected pair and moves nothing.
- **Stitch Stiffness** shows for supported type pairs. It is grayed on a
  welded pair that was not sewn. <!-- [feature] prop:ObjectGroup.stitch_stiffness --> <!-- [feature] prop:MergePairItem.stitch_stiffness -->
- **Weld** shows for two **Shell** objects. See [Weld Two Shells](#weld-two-shells). <!-- [feature] prop:MergePairItem.weld -->
- A pair that cannot stitch shows the same reason **Transfer** gives.

**Re-snap** and **Remove** are disabled until a row is selected.

| UI control | Key | Default | Description |
| --- | --- | --- | --- |
| **Stitch Stiffness** field | `stitch_stiffness` | 1.0 | Scales the pair's stitch force. Minimum 0 (no force), soft maximum 10000. Raise to hold seams firmer. Apply with **Update Params**. |
| **Weld** | `weld` | off | Two cloth objects only. Makes the seam act like the cloth around it. See [Weld Two Shells](#weld-two-shells). |
| Eye icon in the pair's row (**Show Stitch**) | `show_stitch` | on | Toggles the pair's stitch lines. No effect on the solve. |

This is separate from the group's **Stitch Stiffness** in
[Material Parameters](../params/material.md), for loose edges within one object.

The keys are Blender property names, also taken by the MCP tool
`set_merge_pair_properties`. It and `resnap_merge_pair` take `object_a` and
`object_b`, in either order.

Stitches draw as yellow lines from an orange dot (vertex) to a yellow dot
(target point), following fetched positions. **Hide all snaps**
(**Visualization** panel) hides all of them.

```{figure} ../../images/snap_merge/stitch_overlay.png
:alt: Yellow stitch lines between the two subdivided patches. PatchA (magenta) has been moved straight down in Z after the snap, which stretches vertical yellow lines from every seam vertex of PatchA to the matching point on PatchB (blue). The patches were first shifted along the X axis only, so every vertex along PatchB's right edge has a counterpart on PatchA's left edge.
:width: 720px

The stitch overlay after **Snap A to B**. **PatchA** was moved straight
down in Z afterward so the lines are long enough to see. Each stitch stays
attached to the same vertex of PatchA and the same point on PatchB, so
moving PatchA stretches the lines.
```

A pair is removed automatically when an object is deleted or leaves its group.
That includes **Remove Object**, **Delete Group**, **Delete All Groups**, **Bake
Animation**, and **Bake Single Frame**.

### Weld Two Shells

**Weld** solves the seam as if it did not exist. The two vertices of each stitch
become one, so the cloth stretches and bends across the seam like a single mesh.
The Blender objects stay separate.

1. Give both sides of the seam the same number of vertices, at matching places.
2. Snap the two objects, or select their pair in **Merge Pairs**.
3. Turn on **Weld**.
4. Click **Re-snap**. It closes the gap, vertex onto vertex, and reports
   *Closed the seam of A and B (N vertices to weld)*.
5. Click **Transfer**.

To fold, ease or press a seam made with **Tailor Mode**, see [Weld a Sewn Seam](../tailor_seams.md#weld-a-sewn-seam).

### Post Snap Exactly

A global checkbox, **on by default**. It changes only the view of fetched frames,
not the solve.

- **On:** fetching moves the stitched vertices of a snapped pair onto their
  targets, and closes sewn seams (below). It also closes loose-edge seams within a **Shell** or **Solid**: ends closer than **Contact
  Offset** plus twice **Contact Gap** meet at their midpoint. **Rod** groups are
  not affected by this.
- **Off:** shows simulated positions, including the soft stitch's separation.

In a seam sewn in [Tailor](../tailor.md), a dart included:

- Both edges move and meet halfway. Where several seams meet, all the pieces
  meet in one point. The cloth beside the seam follows, so no row is stretched
  by the whole gap.
- A facing lies folded back behind the edge it is sewn to. There only the edges
  move, so the two layers do not pass through each other.
- A seam that is still open stays open. Closing reaches as far as the **Contact
  Gap** and **Contact Offset** of both pieces together. It fades out from there
  to twice that distance.
- A piece sewn onto the middle of another, such as a patch pocket, stays on top
  of it, as simulated.
- Closing takes no cloth through another layer. Where layers lie close, as at
  the front of a collar, they move apart to make room, by at most the reach
  above. Where there is no room, the seam stays open a little.

From Python or MCP it is `post_snap_exactly` (see
[Blender Python API and MCP](#blender-python-api-and-mcp)).

## Snap Rules

### Which Pairs Can Be Stitched

Supported: **Shell**-**Shell**, **Solid**-**Solid**, **Rod**-**Rod**,
**Shell**-**Solid**, **Rod**-**Shell**, **Rod**-**Solid**, and **Static** with a
**Shell**, **Solid**, or **Rod**. **PDRD**, **Sand**, two **Static** colliders,
and ungrouped objects cannot be stitched.

| Object A and Object B | Moves | Source (its vertices are stitched) | Target |
| --- | --- | --- | --- |
| **Shell** and **Shell** | A | A | B |
| **Solid** and **Solid** | A | A | B |
| **Rod** and **Rod** | A | A | B |
| **Shell** and **Solid**, either order | A | the Shell | the Solid |
| **Rod** and **Shell**, either order | A | the Rod | the Shell |
| **Rod** and **Solid**, either order | A | the Rod | the Solid |
| **Shell**, **Solid** or **Rod** with a **Static**, either order | the object that is not Static | the object that is not Static | the Static |

### Gap Rules

<!-- [feature] prop:ObjectGroup.contact_offset -->
The applied gap is 1.1 × (both objects' **Contact Gap** + **Contact Offset**) +
0.00001, in Blender units, for every pair type. It is 0 for a welded pair. So the closest pair starts just outside contact range,
even if both values are 0.

If the closest points already coincide (under 1e-9 Blender units), nothing moves
and no gap applies. Separate them slightly first.

The values are read from the groups when you click:

- the absolute **Contact Gap** and **Contact Offset**; or
- with **Use Object Bounding Box Diagonal** on, **Contact Gap Ratio** and
  **Contact Offset Ratio** × the object's bounding-box diagonal. <!-- [feature] prop:ObjectGroup.use_group_bounding_box_diagonal -->

**World Scaling** and [Local Gap Limit](../params/material.md#local-gap-limit) do
not change them.

### What a Snap Records

After moving, every source vertex within the **stitch reach** is stitched. The
reach is 2.5 × the applied gap, at least 0.0001 Blender units.

- Distance is to the nearest target surface point; for rods, the nearest sampled
  rod point.
- Stitches attach to the nearest point of a target triangle, so no target vertex
  is needed.
- Each stitch keeps its attachment point when objects move.
- It stays valid while both meshes keep their vertex counts.
- After adding, deleting, or reordering vertices, click **Re-snap**. Reordering
  is not detected; counts are checked for meshes only.

### Stitching to a Static Collider

A **Shell**, **Solid**, or **Rod** can be stitched to a **Static** collider, such
as a sleeve tacked to a mannequin.

The Static is always the target and never moves. The dynamic object moves into
place, keeping the gap. The stitch holds it there, following an animated Static.

## Merge Pairs Without Snapping

Pairs registered from Python or MCP without a snap have no stitch points, so
**Transfer** refuses them. Click **Re-snap** (see
[The Merge Pairs Box](#the-merge-pairs-box)) or remove the pair.

### Pairs That Cannot Stitch

**Transfer** stops with *Merge pair(s) that cannot stitch*, naming each pair and
reason. **Update Params** refuses them too, and **Merge Pairs** shows
the reason. The pair and stored stitch are kept.

| Reason | Cause | Remedy |
|---|---|---|
| **No stitch points** | No snap, or no vertex in reach (widely spaced rod points can miss all). | **Re-snap**, or remove. |
| **A mesh changed since the snap** | Vertex count differs. | **Re-snap**. |
| **The stored stitch is damaged** | Unreadable, incomplete, inconsistent, or names an object in no active group. | **Re-snap**. |
| **A Solid side has no recorded stitch points** | Snapped before Solids recorded them. | **Re-snap**. |
| **An object has no UUID** | The add-on's unique object ID is missing. | Remove the pair and snap again. |
| **An object is in no active dynamics group** | Not assigned. | Add it to a group, or remove the pair. |
| **An object is excluded from its group** | Excluded from simulation, so not sent. | Include it, or remove the pair. |
| **The two types cannot be stitched** | A group's **Type** changed to an [unsupported pair](#which-pairs-can-be-stitched). | Change it back, or remove the pair. |

<!-- [feature] tool:fasten --> <!-- [feature] tool:topstitch --> <!-- [feature] tool:bar_tack --> <!-- [feature] tool:buttonhole --> <!-- [feature] tool:turn_edge --> <!-- [feature] tool:list_turned_edges --> <!-- [feature] tool:tack --> <!-- [feature] tool:remove_tack --> <!-- [feature] tool:list_tacks --> <!-- [feature] tool:hold_edge --> <!-- [feature] tool:start_from_frame --> <!-- [feature] tool:back_to_first_start --> <!-- [feature] tool:release_edge --> <!-- [feature] tool:list_held_edges --> <!-- [feature] tool:unfasten --> <!-- [feature] tool:list_fastened --> <!-- [feature] tool:get_edge_run --> <!-- [feature] tool:sew_seam --> <!-- [feature] tool:list_seams --> <!-- [feature] tool:update_seam --> <!-- [feature] tool:remove_seam --> <!-- [feature] tool:rebuild_seams --> <!-- [feature] tool:suggest_seams --> <!-- [feature] tool:bring_pieces_together --> <!-- [feature] tool:add_finished_view --> <!-- [feature] tool:remove_finished_view -->
<!-- [feature] api:_Solver.fasten --> <!-- [feature] api:_Solver.topstitch --> <!-- [feature] api:_Solver.bar_tack --> <!-- [feature] api:_Solver.buttonhole --> <!-- [feature] api:_Solver.turn_edge --> <!-- [feature] api:_Solver.get_turned_edges --> <!-- [feature] api:_Solver.tack --> <!-- [feature] api:_Solver.remove_tack --> <!-- [feature] api:_Solver.get_tacks --> <!-- [feature] api:_Solver.hold_edge --> <!-- [feature] api:_Solver.start_from_frame --> <!-- [feature] api:_Solver.list_started_pieces --> <!-- [feature] api:_Solver.back_to_first_start --> <!-- [feature] api:_Solver.release_edge --> <!-- [feature] api:_Solver.get_held_edges --> <!-- [feature] api:_Solver.unfasten --> <!-- [feature] api:_Solver.get_fastened --> <!-- [feature] api:_Solver.get_edge_run --> <!-- [feature] api:_Solver.sew_seam --> <!-- [feature] api:_Solver.get_seams --> <!-- [feature] api:_Solver.update_seam --> <!-- [feature] api:_Solver.remove_seam --> <!-- [feature] api:_Solver.rebuild_seams --> <!-- [feature] api:_Solver.suggest_seams --> <!-- [feature] api:_Solver.bring_pieces_together --> <!-- [feature] api:_Solver.add_finished_view --> <!-- [feature] api:_Solver.remove_finished_view -->

## Blender Python API and MCP

Objects must already be in groups forming a supported pair. The import suits the
**User Default** repository; otherwise see
[Blender Python API: Import](../../integrations/python_api.md#import).

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

solver.create_group("Shirt", type="SHELL").add("Shirt")
solver.create_group("Mannequin", type="STATIC").add("Mannequin")

# Move the shirt next to the mannequin, leave the applied gap and record
# the stitch points. Also registers the merge pair.
solver.snap("Shirt", "Mannequin")

# Register a pair without moving anything. It forms no stitch until a snap
# records stitch points, and Transfer refuses it until then. Two objects
# whose group types cannot be stitched are refused.
solver.add_merge_pair("SleeveLeft", "BodyLeft")

# Iterate existing pairs.
for a, b in solver.get_merge_pairs():
    print(f"{a} <-> {b}")

# Remove a specific pair, or all of them.
solver.remove_merge_pair("Shirt", "Mannequin")
solver.clear_merge_pairs()
```

- `solver.snap` on an existing pair re-records its stitches.
- An unresolved name raises `ValueError`; a refused snap raises `RuntimeError`
  with the button's message.

MCP:

- `snap_to_vertices(object_a, object_b)` is **Snap A to B**: same moves (B when A
  is **Static**), stitches, pair, and gap.
- `add_merge_pair`, `remove_merge_pair`, `clear_merge_pairs` edit pairs without
  moving anything. <!-- [feature] tool:clear_merge_pairs -->
- `resnap_merge_pair`, `list_merge_pairs`, and `set_merge_pair_properties`
  (**Stitch Stiffness**, **Weld**, **Show Stitch**) cover the rest.
- During a deformation capture or bake, **Snap A to B** and **Re-snap** are
  grayed, and both tools are refused.

See the [MCP Tool Reference](../../integrations/mcp_reference.rst).

**Post Snap Exactly** is `solver.param.post_snap_exactly` in Python, or
`post_snap_exactly` in MCP `set_scene_parameters`. It takes effect at the next
fetch, with no new run.

:::{admonition} Under the hood
:class: toggle

**Closest pair and move**

- Snap finds the source vertex closest to the target's nearest triangle or rod
  segment (surface distance, not vertex).
- The moving object's location is translated until the closest pair is the gap
  apart.
- If the mover is the stitch target (Object A a Solid, stitched to a Shell), the
  translation is inverted.

**Stored stitch**

Each pair stores:

- source and target object identifiers;
- per source vertex, indices `[si, si, si, t0, t1, t2]` and weights `[1.0, 0.0,
  0.0, α, β, γ]`;
- per row, source and target positions at snap time (a **Solid** side needs
  them);
- mesh vertex counts, to detect changes.

The solver receives each row's three target vertices and weights. Only a rod
*target* collapses to one vertex with weight 1 (rod-to-rod). A rod paired with a
shell or solid is the source.

Pairs track object identifiers, so renames keep the link.
:::
