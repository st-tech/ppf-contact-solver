# 🧹 Mesh Cleaning

**Mesh Cleaning** scans selected meshes for geometry that stops a **Transfer**
or solve, and offers safe repairs. Scanning changes nothing.

Scan geometry you did not author (imports, downloads, boolean, mirror or merge
results) before **Transfer**. See
{ref}`Accepted geometry <accepted-geometry>`.

- [Where it lives](#where-it-lives)
- [Scanning a selection](#scanning-a-selection)
- [What the scan reports](#what-the-scan-reports)
- [The repairs](#the-repairs)
- [Symmetric Triangulate](#symmetric-triangulate)
- [Intersection Correction](#intersection-correction), including
  [Resolve All Intersections](#resolve-all-intersections)
- [What a vertex-count change invalidates](#what-a-vertex-count-change-invalidates)
- [Python / MCP API](#python--mcp-api)

## Where It Lives

In the sidebar (`N`), add-on tab, expand **Mesh Repair** (collapsed by default,
between **Snap and Merge** and **Visualization**). It holds four boxes: **Mesh
Cleaning**, [**Symmetric Triangulate**](#symmetric-triangulate),
[**Intersection Correction**](#intersection-correction) and
[**Resolve All Intersections**](#resolve-all-intersections).

All work in **Object Mode**:

| Box | Acts on |
| --- | ------- |
| **Mesh Cleaning**, **Symmetric Triangulate** | Selected mesh objects. |
| **Intersection Correction** | **Solid** and **PDRD** group objects. |
| **Resolve All Intersections** | Also **Shell** group objects. |

<!-- [feature] msg:_RepairBase.select_one_or_more_mesh_objects --> <!-- [feature] msg:MESH_OT_PPFScanMeshes.select_one_or_more_mesh_objects --> <!-- [feature] msg:OBJECT_OT_SymmetricTriangulate.select_one_or_more_mesh_objects -->
<!-- [feature] hint:draw_mesh_cleaning.select_one_or_more_mesh_objects --> <!-- [feature] hint:UTILITY_PT_UtilityTools.select_one_or_more_mesh_objects -->
<!-- [feature] prop:OBJECT_OT_ResolveIntersections.selected_only --> <!-- [feature] prop:OBJECT_OT_ResolveAllIntersections.selected_only --> <!-- [feature] prop:State.intersection_fix_selected_only -->
With **Selected Only**, the two intersection boxes move only selected objects.
In Edit Mode or with no mesh selected, scan and triangulate buttons are gray. A
label says *Switch to Object Mode* or *Select one or more mesh objects*.
Otherwise it reads *N mesh object(s) selected*.

:::{important}
**Every repair button applies to the whole selection, not just the object
whose report it sits under.** To fix one object, select it alone.
:::

## Scanning a Selection

**Mesh Cleaning** finds geometry the solver rejects or chokes on. <!-- [feature] hint:draw_mesh_cleaning.find_geometry_the_solver_rejects_or -->

1. In **Object Mode**, select meshes.
2. Press **Scan Selected Meshes**.

<!-- [feature] msg:MESH_OT_PPFScanMeshes.scanned_mesh_object_s_no_defects --> <!-- [feature] msg:MESH_OT_PPFScanMeshes.scanned_mesh_object_s_need_attention -->
The status line reads *Scanned N mesh object(s): no defects found* or *Scanned N
mesh object(s): M need attention*. The panel shows one box per object, and *N
object(s) not scanned yet* for the rest. Only
[errors](#what-the-scan-reports) count as *need attention*; notes-only objects
show **No defects found**.

### The Two Thresholds

The panel uses these defaults; use a [script](#python--mcp-api) for others.

| Field               | Default  | Unit                | What it does |
| ------------------- | -------- | ------------------- | ------------ |
| **Merge Distance**  | `0.0001` | local mesh units    | Vertex pairs closer than this are near-coincident. Matches Blender's **Merge by Distance** default. | <!-- [feature] prop:MESH_OT_PPFScanMeshes.merge_threshold --> <!-- [feature] prop:MESH_OT_PPFMergeByDistance.merge_threshold -->
| **Degenerate Area** | `0`      | local units squared | Faces at or below this area are degenerate. | <!-- [feature] prop:MESH_OT_PPFScanMeshes.area_eps -->

A **Merge Distance** wider than the vertex spacing is refused (*Merge Distance N
is wider than the spacing of the mesh's vertices*). Pass a smaller one by script
or MCP. Fix buttons use the scan's distance.

:::{note}
**A report is dropped when a fix button runs, or the vertex or polygon count
changes.** Hand edits that keep both counts, such as dragging a vertex, leave a
stale report. Re-scan after editing shapes.
:::

## What the Scan Reports

```{figure} ../../images/mesh_cleaning/scan_report.png
:alt: Mesh Repair panel after a scan of the object Crate. Rows report a near-coincident vertex pair with Merge by Distance, two isolated vertices with Remove Loose Vertices, an open surface, and faces with more than 3 corners with Triangulate.
:width: 360px

A scan report. Each finding with a repair has its button.
```

**Errors** can stop a **Transfer** or solve. **Notes** are not problems by
themselves; an open quad panel produces only notes.

Errors, with a fix button where safe:

| Finding                              | What it is | Fix offered | Vertex count |
| ------------------------------------ | ---------- | ----------- | ------------ |
| **Linked Duplicate of `<name>`**     | The object shares its mesh data with another object (an `Alt`-`D` copy). | none, see below | n/a |
| **Near-coincident vertex pair(s)**   | Two vertices closer than the **Merge Distance**, with the smallest gap in local and world units. | **Merge by Distance** | changes |
| **Isolated vertex(es), in no face**  | Points that belong to no face. | **Remove Loose Vertices** | changes |
| **Hanging seam vertex(es)**          | Faceless points partway along a sewing (loose) edge. | **Remove Loose Vertices** (cuts the seam, see below) | changes |
| **Duplicate face(s)**                | Two triangles sharing three vertices. A doubled quad counts as two. | **Delete Duplicate Faces** | unchanged |
| **Degenerate (zero-area) face(s)**   | Faces at or below the **Degenerate Area**. | **Dissolve Degenerate** | changes |
| **Inconsistently wound edge(s)**     | Neighboring faces traverse a shared edge in the same direction. | **Recalculate Outside** | unchanged |

For a **Linked Duplicate**, use **Object > Relations > Make Single User > Object
& Data**. The box says so, and that **Transfer** refuses a shared mesh datablock. <!-- [feature] hint:_draw_linked_duplicate.transfer_refuses_a_shared_mesh_datablock -->

:::{note}
**Degenerate tessellation counts but has no row.** **Transfer** refuses faces
with too-thin triangles. The scan counts them in *need attention*, so a box can
look empty. Repair with [Triangulate Faces](#triangulate-faces).
:::

Notes (info icon):

| Finding                                | What it means |
| -------------------------------------- | ------------- |
| **Boundary edge(s), surface is open**  | Open border. Fine for **Shell**; **Solid** and **PDRD** need a closed surface. No repair button: closing a border is modeling. | <!-- [feature] hint:_draw_surface.fine_for_a_shell_solid_and --> <!-- [feature] hint:_draw_surface.not_repaired_automatically_closing_a_boundary -->
| **Non-manifold edge(s)**               | More than two faces meet along one edge. |
| **Face(s) with more than 3 corners**   | Quads and n-gons, with the largest fold across the diagonal and how many pass the flip boundary. Offers **Triangulate**. |

:::{note}
**An open panel made of quads is ordinary cloth.** Both notes appear on almost
every **Shell**; there is nothing to fix.
:::

:::{note}
**A Sand particle mesh** (from **Convert To Solid Particle Mesh**) is checked
only for near-coincident vertices and shared mesh data.
:::

:::{note}
**A Rod edge mesh has no faces.** In a **Rod** group only a vertex on no edge
counts as loose, so a valid rod scans clean. The same edge mesh in a **Shell**
group, or in no group, still shows every vertex as an error.
:::

### Which Errors Transfer Also Refuses

A clean scan does not promise **Transfer** passes, and not every error blocks it.

| Finding | **Transfer** refuses it |
| ------- | ----------------------- |
| Linked Duplicate | On any assigned object. |
| Duplicate faces | On any assigned object except in a **Sand** group. |
| Isolated vertices | On **Static** only. On **Shell** or **Solid** the solver drops the vertex. Faceless **Rod** meshes pass. |
| Hanging seam vertices | On **Shell** or **Solid** only; pinned vertices are exempt on **Shell**, not **Solid**. On **Static**, it counts as isolated. |
| Degenerate tessellation and zero-area faces | On every group except **Sand**. **Shell** and TetGen **Solid** refuse any too-thin triangle; others only exactly zero area. The scan always uses the strict test. |
| Near-coincident vertex pairs, inconsistent winding, boundary and non-manifold edges, quad fold | Not by **Transfer**'s own checks. Only the scan reports them. |

The build after **Transfer** has more checks. For example, a TetGen **Solid**
needs a closed, manifold, consistently wound surface (see
{ref}`Accepted geometry <accepted-geometry>`). **Transfer** also refuses
non-geometry faults, such as an object in two groups (see
[Transfer or build rejects the mesh](../../troubleshooting.md#transfer-or-build-rejects-the-mesh)).

## The Repairs

<!-- [feature] msg:_RepairBase.nothing_to_repair_on_the_selected -->
Each repair acts on selected meshes and reports per object (*Merged 12 on Shirt
(12). Re-scan to confirm.*). With nothing to do, it says *Nothing to repair on
the selected meshes.* and cancels. Shared mesh data is repaired once. Three
repairs change the vertex count and
[ask first](#what-a-vertex-count-change-invalidates).

### Merge by Distance

Welds vertices closer than the **Merge Distance**. **Changes the vertex count.**

Near-coincident pairs can stop the solve with a message naming no geometry. The
dialog lets you adjust the **Merge Distance**, pre-filled from the scan.

:::{note}
**A mesh may fail only after switching tetrahedralizers.**
[fTetWild](https://github.com/wildmeshing/fTetWild), the **Solid** default, welds
such pairs away. [TetGen](https://www.wias-berlin.de/software/tetgen/) keeps
them. Scan a Solid that breaks after switching to TetGen.
:::

### Remove Loose Vertices

Deletes faceless vertices and their edges. **Changes the vertex count.**

On **Static**, such vertices make **Transfer** refuse (see
[Troubleshooting](../../troubleshooting.md#object--has-n-isolated-vertexes-the-message-says-isolated-vert)).
A hanging seam vertex has no mass and stops the simulation.

:::{important}
**For a hanging seam vertex, this button deletes the seam edges attached to
it, which cuts the seam.** To keep the seam, use **Mesh > Delete > Dissolve
Vertices** in Edit Mode, then re-scan.
:::

Kept:

- **Pinned vertices**, which the scan also skips. **Solid** pins do not count:
  such vertices are flagged and deleted.
- **Sand particle meshes**: the repair skips them.
- **Rod edge meshes**: only vertices on no edge go.

### Dissolve Degenerate

<!-- [feature] prop:MESH_OT_PPFDissolveDegenerate.merge_threshold -->
Collapses zero-area faces and edges shorter than the **Collapse Distance**.
**Changes the vertex count.** **Transfer** ignores short edges and a
**Degenerate Area** above zero.

The scan flags faces by **area**; the repair uses a distance, pre-filled from the
**Merge Distance**. If a face remains listed, raise **Collapse Distance** and
rerun.

Remove thin slivers too. On **Shell** or TetGen **Solid**, one sliver lowers the
[contact gap](../params/material.md#local-gap-limit) of neighboring triangles.
An fTetWild **Solid** is measured on its resampled surface instead.

### Delete Duplicate Faces

Deletes faces sharing all their vertices with another. **Leaves the vertex count
unchanged**, so pins and caches survive. Run **Transfer** again. **Transfer**
refuses duplicate faces. It often follows **Merge by Distance**.

### Triangulate

Triangulates faces with more than three corners. **Leaves the vertex count
unchanged**. Run **Transfer** again.

Blender re-chooses a quad's diagonal as it deforms, but the solver keeps the one
from **Transfer**. A folding quad can then look slightly penetrating though the
simulation is not. Triangulating prevents this. The scan reports fold (*"largest
fold 47.3 deg, 0 past the flip boundary"*).

### Recalculate Outside

Makes face winding consistent and outward. **Leaves the vertex count
unchanged**. It matters most for **Solid** groups.

With consistent winding already, the repair reports nothing to do and cancels.

The scan only finds disagreeing edges. On a closed, consistently inward mesh it
still turns faces outward, but reports *Nothing to repair on the selected
meshes.*

:::{note}
Winding is captured at **Transfer**; transfer again after this repair.
:::

### Triangulate Faces

When **Transfer** refuses too-thin triangles, the **Cannot Transfer This Mesh**
dialog names the object and faces. If another split fixes every flagged face, it
offers **Triangulate Faces**. Press it, then **Transfer** again.

- It splits only offending faces, on every included mesh of active groups except
  **Sand**, **Static** included.
- It uses the strict test, so it may split faces **Transfer** would accept.
- It judges the modeled mesh, ignoring deformers and shape keys.

Without the button (already a triangle, zero area, zero-length edge), move the
vertex, or use **Merge by Distance** or **Dissolve Degenerate**.

## Symmetric Triangulate

<!-- [feature] msg:OBJECT_OT_SymmetricTriangulate.symmetric_triangulated_object_s_mesh_data -->
**Symmetric Triangulate Selected** adds a center vertex to every face and fans
it: a quad becomes four triangles, a triangle three. The mirror-symmetric fan is what the button's line says. <!-- [feature] hint:UTILITY_PT_UtilityTools.poke_each_quad_into_a_4 --> The status bar reads
*Symmetric-triangulated N object(s) (M mesh data-block(s))*. Shared mesh data
changes once.

Use it for symmetric folding, since single diagonals make symmetric shapes buckle
sideways.

:::{warning}
**Symmetric Triangulate adds one vertex per face, and it does not ask
first.** It clears no caches. Re-run **Transfer**, and **Capture Deformation** on
colliders that had one (see
[what gets invalidated](#what-a-vertex-count-change-invalidates)).
:::

## Intersection Correction

The box reads *Push apart SOLID and PDRD objects that overlap.* <!-- [feature] hint:draw_intersection_correction.push_apart_solid_and_pdrd_objects -->
**Resolve Intersections** moves overlapping objects rigidly apart, without the
solver or a connection. Surfaces closer than their contact offsets also count as
overlapping.

1. Switch to Object Mode.
2. Optionally adjust the settings.
3. Click **Resolve Intersections**. The cursor shows progress, and the status bar
   reports the result. Then **Transfer** again.

| Setting | Default | What it does |
| ------- | ------- | ------------ |
| **Max Iterations** | `50` | Passes to spend. Range 1 to 1000 (slider stops at 200). | <!-- [feature] prop:OBJECT_OT_ResolveIntersections.max_iterations --> <!-- [feature] prop:OBJECT_OT_ResolveAllIntersections.max_iterations --> <!-- [feature] prop:State.intersection_fix_iterations -->
| **Clearance** | `1.0` | Separation beyond contact offsets, in contact gaps. Closer than half counts as overlapping. Range 0.1 to 10. | <!-- [feature] prop:OBJECT_OT_ResolveIntersections.clearance --> <!-- [feature] prop:OBJECT_OT_ResolveAllIntersections.clearance --> <!-- [feature] prop:State.intersection_fix_clearance -->
| **Selected Only** | off | Moves only selected objects, around the others. |

<!-- [feature] msg:OBJECT_OT_ResolveIntersections.needs_two_or_more_closed_objects -->
<!-- [feature] hint:draw_intersection_correction.needs_two_or_more_objects_in --> <!-- [feature] hint:draw_shell_intersection_correction.needs_a_shell_object_or_two -->
The button needs Object Mode and two or more **Solid** or **PDRD** objects. The
panel says *Switch to Object Mode*, *Needs two or more objects in SOLID or PDRD
groups*, or *N SOLID or PDRD object(s)*.

After a run:

| Line | What it means |
| ---- | ------------- |
| *Last run: no overlapping objects found* | Nothing needed to move. | <!-- [feature] hint:draw_intersection_correction.last_run_no_overlapping_objects_found --> <!-- [feature] msg:OBJECT_OT_ResolveIntersections.no_overlapping_objects_found -->
| *Last run: N overlapping pair(s) opened in P pass(es)* | All found pairs are separated. |
| *Last run: M of N pair(s) still overlap* | `M` of `N` pairs still overlap. |
| *N object(s) moved, by at most D* | `D` is the largest vertex travel, in scene units. |
| *N object(s) held in place* | See **What stays in place**. |
| *N object(s) left out: surface not closed* | Scan them with **Mesh Cleaning** above, then use **Recalculate Outside**. See **What it leaves out**. | <!-- [feature] hint:draw_intersection_correction.scan_them_with_mesh_cleaning_above -->

**What takes part.** Included meshes of active **Solid** and **PDRD** groups. For
**Shell**, use [**Resolve All Intersections**](#resolve-all-intersections).

**What it changes.** Only object position and rotation; meshes, pins and caches
are untouched. A run that moves anything clears violation highlights.

**What stays in place.** These do not move but still push others:

- Objects held by their group's pins.
- Objects driven by animation, driver, NLA strip or constraint, on them or a
  parent.
- Objects linked from another file.
- With **Selected Only**, unselected objects.

<!-- [feature] msg:OBJECT_OT_ResolveIntersections.every_solid_or_pdrd_object_is -->
If all are held, you see *Every SOLID or PDRD object is held in place*.
Overlapping held pairs stay reported.

**What it leaves out.** Open, non-manifold or inconsistently wound objects are
skipped; scan them and use **Recalculate Outside**. An object fully inside
another is not found. One passing completely through separates correctly only if
shallow.

The result is *No overlapping objects found*, *Moved N object(s) in P pass(es);
no overlap is left. Run Transfer again*, or *Moved N object(s); M pair(s) still
overlap after P pass(es)*. For remaining pairs:

- click again to continue;
- raise **Max Iterations**;
- or free a held object.

An object squeezed between two held objects cannot be freed.

**Undo** (`Ctrl+Z`) restores positions, not the cleared highlights.

### Resolve All Intersections

The box reads *Push apart SOLID and PDRD objects, then deform SHELL meshes.* <!-- [feature] hint:draw_shell_intersection_correction.push_apart_solid_and_pdrd_objects -->
It changes the cloth's vertex coordinates, and **Ctrl+Z** undoes it. <!-- [feature] hint:draw_shell_intersection_correction.the_cloth_s_vertex_coordinates_change -->

This does what **Resolve Intersections** does. It then reshapes **Shell** cloth
passing through itself, other cloth, or **Solid**, **PDRD** or **Static**
objects.

1. Switch to Object Mode.
2. Optionally adjust **Max Iterations**, **Clearance** and **Selected Only**,
   shared with the box above. **Max Iterations** limits only the rigid step.
3. Click **Resolve All Intersections**, then **Transfer** again.
   While it works, the box reads *Resolve All Intersections is running*. <!-- [feature] hint:draw_intersection_correction.resolve_all_intersections_is_running -->

**What it does.** **Solid** and **PDRD** objects move apart first. Then **Shell**
vertices are edited until no triangle is inside another's, or its own, contact
offsets. **Solid**, **PDRD** and **Static** objects stay put meanwhile. Finally the cloth
is pulled back toward its original shape without overlapping again. Vertex
order, groups, pins and UVs are kept.

**While it runs.** It runs in a separate process, so Blender stays usable:

- Both **Resolve** buttons gray out. The box shows the step (*Step 1 of 2:
  untangling*, *Step 2 of 2: restoring the shape*), a progress bar, iteration,
  time and **Abort**.
- Large or separate tangles also show *Round R, place K of N*.
- **Abort** keeps finished work. A part in step 1 stays as it was; a part in
  step 2 keeps its current state.
- Do not edit cloth meanwhile. An edited mesh is skipped: *NAME was edited while
  the run was going, so the result was not written. Run again*.

<!-- [feature] msg:OBJECT_OT_ResolveAllIntersections.opened_overlapping_pair_s_shell_object -->
**Results.** The status bar says *Opened N overlapping pair(s); K shell object(s)
moved by at most D. Run Transfer again*, or *Shells not resolved:* plus a reason.
The box shows:

| Line | What it means |
| ---- | ------------- |
| *Last run: no overlapping surfaces found* | Nothing needed to move. | <!-- [feature] hint:draw_shell_intersection_correction.last_run_no_overlapping_surfaces_found --> <!-- [feature] msg:OBJECT_OT_ResolveAllIntersections.no_overlapping_surfaces_found -->
| *Last run: N overlapping pair(s) opened in S s* | All found pairs are separated. |
| *Last run: M of N pair(s) still inside their margin* | `M` of `N` pairs are still closer than their contact offsets allow. |
| *Last run: aborted* | You pressed **Abort**. |
| *Rigid: N object(s) moved, M pair(s) still overlap* | Result of the rigid step. |
| *N shell object(s) moved, by at most D* | `D` is the largest vertex travel, in scene units. |
| *N shell object(s) held in place* | See **What stays in place**. |
| *N pair(s) of held triangles overlap and cannot be moved* | Two fixed parts overlap. Move one yourself. |

**What stays in place.** These still push the cloth:

- Pinned vertices.
- Whole cloth objects that are linked, share a mesh, have Shape Keys, are
  deformed at the starting frame (e.g. Armature), or have a non-invertible
  transform.
- With **Selected Only**, unselected objects.

The MCP result names each held object's reason.

**What it leaves out.** **Shell** objects with no triangles, **Rod**, **Sand**
and ungrouped objects. *Allow Intersections* settings are ignored.

**How long it takes.** Seconds to a minute for small scenes; several minutes for
a 100,000-triangle garment.

**When pairs remain.** A single uncleared tangle is left unchanged. Separate
tangles or very large scenes keep cleared parts and report *Shells not resolved:
N pair(s) are still inside their margin*. Click again to continue.

**Undo** (`Ctrl+Z`) reverts transforms and cloth vertices in one step, not the
cleared highlights.

## What a Vertex-Count Change Invalidates

<!-- [feature] hint:_draw_object_report.no_cache_or_pin_depends_on -->
**Merge by Distance**, **Remove Loose Vertices**, **Dissolve Degenerate** and
**Symmetric Triangulate** change the vertex count. The report lists what depends
on it under *"Changing the vertex count invalidates:"*, or says *"No cache or pin
depends on this vertex count."*

| What | Why the count matters | How to get it back |
| ---- | --------------------- | ------------------ |
| **Display cache (PC2)** | It stores one position per vertex, so it replays wrong points. | **Transfer**, **Run**, **Fetch All Animation** again. |
| **Capture Deformation cache** | **Transfer** refuses a recording whose vertex count differs. | [**Capture Deformation**](static_objects.md#the-capture-deformation-button) again. |
| **N pin group(s): membership may shift** | Pin vertex groups are **not** deleted; Blender remaps them. | Nothing, but see the pin note below. |

:::{important}
**Run Transfer again after any repair on this page.** Skip it after a count
change, and **Run**, **Resume** or **Fetch All Animation** warns *"Mesh topology
changed since last transfer"*, naming the groups. **Recalculate Outside** changes
no count but also needs **Transfer**. See
[Troubleshooting](../../troubleshooting.md#mesh-topology-changed-since-last-transfer).
:::

:::{note}
**A merge can move a pin's membership.** Welding a pinned vertex to an unpinned
one follows Blender's merge rules. Check your pins after a large weld. See
[Pins and Operations](../constraints/pins.md).
:::

### The Confirmation Dialog

The three count-changing repairs show:

1. **This repair changes the vertex count.** <!-- [feature] hint:_RepairBase.this_repair_changes_the_vertex_count -->
2. What it invalidates, or *"No capture cache, display cache, or pin is
   affected."* <!-- [feature] hint:_RepairBase.no_capture_cache_display_cache_or -->
3. **Merge Distance** (Merge by Distance) or **Collapse Distance** (Dissolve
   Degenerate).
4. **Clear invalidated caches** (only if needed, **on by default**). <!-- [feature] prop:_CountChangingRepair.clear_stale_caches -->
5. **I understand, apply anyway** (off by default; required). <!-- [feature] prop:_CountChangingRepair.acknowledge -->

The object's scan report warns first, listing what a vertex-count change invalidates, then *Each fix asks for confirmation first.* <!-- [feature] hint:_draw_object_report.each_fix_asks_for_confirmation_first -->
The dialog ends with *Re-run Transfer afterward. Pins are kept.* <!-- [feature] hint:_RepairBase.re_run_transfer_afterward_pins_are -->

Keep **Clear invalidated caches** on. Stale caches can slow the viewport and
persist in the `.blend`. Only objects whose count changed are cleared.

### When a Repair Changes Nothing

- *Switch ... to Object Mode before repairing*: leave Edit Mode on those objects. <!-- [feature] msg:MESH_OT_TriangulateDegenerateFaces.switch_to_object_mode_before_repairing -->
- *... is linked from another .blend*: make the objects local first.
- *'...' changed while it was being repaired*: run the repair again.
- *These caches no longer match the mesh and could not be deleted*: close what
  holds the files and clear them before **Transfer**. <!-- [feature] msg:_RepairBase.these_caches_no_longer_match_the -->

## Python / MCP API

MCP has thirteen tools for this page.

| Tool | What it does |
| ---- | ------------ |
| `scan_meshes` | Returns the panel's report, including what a count change would invalidate. |
| `merge_by_distance` | **Merge by Distance**. |
| `remove_loose_vertices` | **Remove Loose Vertices**. |
| `dissolve_degenerate_faces` | **Dissolve Degenerate**. |
| `delete_duplicate_faces` | **Delete Duplicate Faces**. <!-- [feature] tool:delete_duplicate_faces --> |
| `triangulate_for_solver` | **Triangulate**. <!-- [feature] tool:triangulate_for_solver --> |
| `recalculate_normals_outside` | **Recalculate Outside**. <!-- [feature] tool:recalculate_normals_outside --> |
| `symmetric_triangulate` | **Symmetric Triangulate**. <!-- [feature] tool:symmetric_triangulate --> |
| `get_mesh_scan_reports` | Reads held reports without rescanning, listing unscanned meshes in `unscanned`. <!-- [feature] tool:get_mesh_scan_reports --> |
| `triangulate_degenerate_faces` | **Triangulate Faces**. It takes no object list, and is refused if nothing is repairable. <!-- [feature] tool:triangulate_degenerate_faces --> |
| `resolve_intersections` | **Resolve Intersections**, [below](#resolve-intersections-arguments-and-returns). <!-- [feature] tool:resolve_intersections --> |
| `resolve_all_intersections` | **Resolve All Intersections**, [below](#resolve-all-intersections-arguments-and-returns). |
| `get_resolve_intersections_report` | Reads both resolve tools' last results, [below](#reading-the-last-resolve-results). |

The first eight take object names instead of the selection.

- Over MCP, the three count-changing repairs require `acknowledge: true`, or are
  refused, naming what would be invalidated.
- The report's `defects` table has every finding above plus
  `degenerate_tessellation`: `count`, thin `polygons` and `repairable_polygons`
  (fixable by **Triangulate Faces**). It counts toward `n_errors`.

### Resolve Intersections: Arguments and Returns

`resolve_intersections` is the tool for
[Intersection Correction](#intersection-correction).

<!-- [feature] api:_Solver.resolve_intersections -->
- Arguments: `object_names` (movable objects; omit for all free ones),
  `max_iterations` (default `50`, at least 1), `clearance` (default `1.0`, at
  least 0.1).
- Python:
  `solver.resolve_intersections(*object_names, max_iterations=50, clearance=1.0)`.
- Returns:
  - `moved`: names and largest vertex displacement;
  - `held`: names and reason (`pinned`, `driven`, `linked` or `unselected`);
  - `remaining_pairs`, `skipped`, `iterations` and counts.
- Refused for a missing or non-mesh name, out-of-range argument, or without two
  closed **Solid** or **PDRD** objects, one free. From Python, a `clearance`
  above 10 counts as 10.

### Resolve All Intersections: Arguments and Returns

`resolve_all_intersections` is the tool for
[Resolve All Intersections](#resolve-all-intersections).

<!-- [feature] api:_Solver.resolve_all_intersections -->
- Arguments as `resolve_intersections`; with names given, all others are held.
- Python:
  `solver.resolve_all_intersections(*object_names, max_iterations=50, clearance=1.0)`.
- Returns `rigid` (as above) and `shell`:
  - `resolved`, `moved`, `skipped`, pair counts, `held_pair_count`, `seconds`;
  - `held`: reason `pinned`, `linked`, `shared mesh`, `shape keys`, `deformed`,
    `transform` or `unselected`;
  - `pinned_vertices` (per object);
  - `detail`: why it failed.
- It runs in the foreground, holding Blender, and cannot be aborted.
- Refused for a missing or non-mesh name or out-of-range argument. Also refused
  with no deformable **Shell** and no movable closed **Solid** or **PDRD** pair.

### Reading the Last Resolve Results

`get_resolve_intersections_report` reads both tools' last results, as in the
**Last run** boxes.

- After a panel run, wait until `get_modal_job_status` shows it stopped.
- Each entry has its tool's return fields.
- Entries are `null` if no run was made on this file or the last press was
  refused.
- `running` is `true` during a background run.

### From Python

The eight object-list tools are also `solver` methods; `scan_meshes` returns the
report. No `acknowledge` is needed there. Both surfaces take
`clear_stale_caches` (on by default). See
[Import](../../integrations/python_api.md#import):

```python
report = solver.scan_meshes("Cloth")
solver.merge_by_distance("Cloth")

# The other repairs. Each takes one or more object names.
solver.remove_loose_vertices("Cloth")
solver.dissolve_degenerate_faces("Cloth")
solver.delete_duplicate_faces("Cloth")
solver.recalculate_normals_outside("Cloth")
solver.triangulate_for_solver("Cloth")     # Triangulate
solver.symmetric_triangulate("Cloth")      # Symmetric Triangulate

# Scan at non-default thresholds.
report = solver.scan_meshes("Cloth", merge_threshold=1e-3, area_eps=1e-8)

# Keep the caches instead, and expect the viewport overlay to read data
# sized for the old vertex count until the next Transfer rewrites it.
solver.merge_by_distance("Cloth", clear_stale_caches=False)
```
<!-- [feature] api:_Solver.scan_meshes --> <!-- [feature] api:_Solver.merge_by_distance --> <!-- [feature] api:_Solver.remove_loose_vertices --> <!-- [feature] api:_Solver.dissolve_degenerate_faces --> <!-- [feature] api:_Solver.delete_duplicate_faces --> <!-- [feature] api:_Solver.triangulate_for_solver --> <!-- [feature] api:_Solver.recalculate_normals_outside --> <!-- [feature] api:_Solver.symmetric_triangulate -->

`scan_meshes` takes `merge_threshold` and `area_eps` over MCP too, as does
`bpy.ops.object.scan_mesh_defects(merge_threshold=..., area_eps=...)`.

:::{admonition} Under the hood
:class: toggle

**Why a hair-thin gap is worse than a large defect**

The contact stiffness grows as `mass / gap^2`. Vertices nanometers apart make
the single-precision Newton matrix lose rank, stopping the solve at the first
iteration.

**Why a face-less vertex matters**

Vertex mass comes from faces, rod edges and tets, not sewing edges. A seam
vertex therefore has zero mass, making the solve singular. Pinned vertices are
exempt. On a **Static** collider the build stops instead. Other faceless
**Shell** or **Solid** vertices are dropped.

**Why the displayed quad and the simulated quad can disagree**

Blender splits a quad `(0,1,2) + (0,2,3)`, flipping to `(0,1,3) + (1,2,3)` past
90 degrees between normals. The solver keeps the split captured at **Transfer**.
The scan notes this under folded quads: Blender may split them differently
than the simulation. <!-- [feature] hint:_draw_resplittable.blender_may_split_these_differently_than -->

**Why winding is an error while an open boundary is a note**

TetGen refuses inconsistent winding, and fTetWild resamples it into something
else. It has a safe one-click repair; closing a boundary is a modeling choice.

**How Intersection Correction moves the objects**

One pass solves the smallest rigid motions that open every pair at once. Pairs
closer than their offsets plus half the clearance count as overlapping. They
open toward offsets plus the full clearance, ending at least half a clearance
beyond.

**Why a very small clearance is raised**

Single precision resolves about one part in eight million of the distance from
the origin. A clearance below 16 times that is raised. A 5 mm link 30 m from the origin with an 85 nm gap
gets about 0.06 mm.

**How Resolve All Intersections reshapes the cloth**

A part poked through a body is sent back to its own side. Two sheets through each
other are pulled apart whole. The shape is then restored while keeping the
margins.

**Separate tangles are solved separately**

Cloth objects whose bounding boxes, each grown by half its diagonal, do not meet
are solved separately. Very large scenes are solved place by place, growing the
movable region up to three times.

**Blender may split a quad the other way after it moved**

A folded quad may re-split and cross again. The button then re-solves on the new
triangles, up to four solves. The box says *Solve N: Blender triangulated the
cloth differently after the move*.

**Report caching**

A report is discarded when the vertex or polygon count changes. A successful
repair clears the last Transfer error from the panel.
:::
