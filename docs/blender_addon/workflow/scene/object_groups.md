# 📦 Object Groups

Objects reach the solver through **object groups**. A group has a *type*,
*material parameters* and *assigned objects*. **Shell**, **Solid** and **Rod**
also have a *material model*. A scene holds up to **32** groups, and only
created groups are sent.

**Allow Inter-Group Intersections** lets an object pass through other groups'
objects, not its own group's. See
[Allow Intersections](../params/material.md#allow-intersections).

## The Dynamics Groups Panel

The **Dynamics Groups** panel is in the 3D viewport sidebar (`N`). A top row
holds **Create Group** and **Delete All Groups**, with one **group box** per
group below. Each box contains, in order:

| Order | Part | What it holds |
| --- | --- | --- |
| 1 | **Header row** | Collapse triangle, type icon, name, duplicate button. |
| 2 | **Name** and color | **Name** field with type dropdown, then **Overlay Color** checkbox and swatch. |
| 3 | Object list | Each row has an **Include** checkbox. Below it: **Add Selected Objects** and **Remove Object**. |
| 4 | **Bake Animation**, **Bake Single Frame** | For the selected object once it has fetched animation. They remove the baked object from the group (see [Baking Animation](../sim/baking.md)). |
| 5 | Type-specific buttons | **Static** only: **Capture Deformation** / **Clear Deformation Cache** and a status line (see [Static Objects](static_objects.md)). **Sand** only: **Convert To Solid Particle Mesh** (see [Sand-Specific](../params/material.md#sand-specific)). Buttons gray out until usable. |
| 6 | **Delete Group** | |
| 7 | **Pins** section | See [Pins and Operations](../constraints/pins.md). It reads **Transform** on **Static** and **Pins & Motion** on **PDRD**. |
| 8 | **Stats** | Vertex (**#Vert**) and face (**#Face**) counts per included mesh. |
| 9 | **Material Params** | See [Material Parameters](../params/material.md). |

```{figure} ../../images/object_groups/panel_overview.png
:alt: Dynamics Groups panel with the Create Group and Delete All Groups buttons on the top row, then one group box with its header row and duplicate icon, Name field and Solid type dropdown, red Overlay Color row, an empty object list, the Add Selected Objects, Remove Object, Bake Animation, Bake Single Frame and Delete Group buttons, and collapsed Pins, Stats and Material Params sections
:width: 500px

The **Dynamics Groups** panel with one new group.
```

## Creating a Group

<!-- [feature] msg:OBJECT_OT_CreateGroup.maximum_number_of_groups_reached --> <!-- [feature] msg:_MakeMembers.maximum_number_of_groups_reached --> <!-- [feature] msg:OBJECT_OT_DuplicateGroup.maximum_number_of_groups_reached -->
Click **Create Group**. A **Solid** group with default materials appears, headed
**Group 1** (then **Group 2**, and so on) until you type a **Name**. It takes
the lowest free slot, so it can appear above existing boxes. With all 32 slots
used, you get *Maximum number of groups reached*. Put objects of the same type
and material into one group.

## Group Types

| Type       | Use it for                           | Default model    | Available models                           |
| ---------- | ------------------------------------ | ---------------- | ------------------------------------------ |
| **Shell**  | Thin surfaces (cloth, fabric)        | Baraff-Witkin    | Baraff-Witkin, ARAP                        |
| **Solid**  | Volumetric bodies                    | ARAP             | Stable NeoHookean, ARAP                    |
| **Rod**    | 1D structures (ropes, wires, hair)   | ARAP             | ARAP only                                  |
| **PDRD**   | Rigid bodies (props, rigid shells)   | n/a (rigid)      | n/a                                        |
| **Sand**   | Granular bodies (sand, loose grains) | n/a (granular)   | n/a                                        |
| **Static** | Collision objects the solver does not simulate (they can still move) | n/a              | n/a                                        |

The type sets which material parameters and models appear.

### Static

A **Static** group shows **Friction**, **Apply Soft Constraints**, **Contact**
rows and **Allow Intersections**. In place of pins it has a **Transform** box of
per-object **Move By** / **Spin** / **Scale** ops. See
[Static Objects](static_objects.md).

### PDRD

**PDRD** (Painless Differentiable Rotation Dynamics) moves a surface mesh as one
exactly rigid body: translation plus rotation. Use it for furniture, plates and
hard parts of a rig.

- The mesh must be a closed surface with consistently wound faces. Facing
  direction and size do not matter.
- **Transfer** refuses, naming the body, an open surface (*its surface is open*)
  or inconsistent winding (*its faces are not wound consistently*).
  **Recalculate Outside** in
  [Mesh Cleaning](mesh_cleaning.md#recalculate-outside) repairs winding.
- A closed part wound against the rest is a cavity, accepted only inside the
  rest.
- It collides and takes pins (**Pins & Motion**), but never bends or stretches.
- Its rows are **Density**, **Restitution**, **Friction**, a **Hinge** box, contact
  rows and [collision windows](#active-collision-windows).
- Below them are **Velocity (free launch)**, **Lock Translation**,
  **Allow Intersections** and **Force Field Weight**.

### Rod

**Rod** groups accept meshes, curves and Hair Curves.

- A **mesh** gives one rod element per edge; faces are ignored. Its
  **Wireframe** modifier is handled like this:
  - Assignment adds one (**Even Thickness** off) at the top of the stack,
    unless one exists.
  - **Fetch All Animation** turns **Even Thickness** off on every **Wireframe**
    modifier of a Rod mesh.
  - **Remove Object** and **Delete Group** keep the modifier; delete it in the
    **Modifiers** tab.
- A **Bezier** curve gives one rod vertex per control point. Add or remove
  points to set resolution.
- A **Poly** spline gives one rod vertex per point.
- A **NURBS** curve is sampled per arc at four `t` values. Each arc spans
  **Order** minus one points. **Transfer** refuses a spline with points past its
  last whole arc. **NURBS Circle** (order 3, eight points, cyclic) is fine. See
  [Pins on a Curve Rod](../constraints/pins.md#pins-on-a-curve-rod).
- A **Hair Curves** object (from Blender's hair tools or **Quick Fur**) gives
  one vertex per point and one segment per neighboring pair.
  Joining pins surface-attached roots; a group's first object also sets **Rest Angle** and **Contact Offset**. See [Hair Curves](hair_curves.md).

### Sand

**Sand** groups take only particle meshes, made with **Convert To Solid Particle
Mesh**. The conversion fixes the grain radius. See
[Sand-Specific](../params/material.md#sand-specific) for mass and friction.

### Material Rows

[Rows by Group Type](../params/material.md#rows-by-group-type) lists the
**Material Params** rows. Note:

- A **Rod** **Shrink** row (`length_factor`, under **Friction**) scales every
  segment's rest length.
- **Rod** and **Shell** share the `bend` property but scale it differently. A
  rod's **Bend** box starts at `1.0`, a shell at `10.0`.
- A **Rod** group has only absolute **Contact Gap** and **Contact Offset**. It has
  no ratio rows or **Use Object Bounding Box Diagonal** (see
  [Contact Gap and Contact Offset](../params/material.md#contact-gap-and-contact-offset)).

## Assigning Objects

1. Select objects in the viewport.
2. Click **Add Selected Objects** in the target group's box. It is grayed out
   while nothing is selected.

It accepts meshes, plus curves and Hair Curves for **Rod** groups. Other types
are skipped silently.

:::{tip}
Check resolution before the first **Transfer**. The recommended **average edge
length is 1–3 % of the object's bounding-box diagonal**. Finer costs more; coarser folds blocky. This
is not enforced. See
[Your First Simulation](../../getting_started/first_simulation.md) and
{ref}`Mesh Resolution: The 1–3 % Window <mesh-resolution-window>` for the MCP
tools that report it.
:::

These cases skip the object with a message; the rest of the selection proceeds:

| Case | Cause | Remedy |
| ---- | ----- | ------ |
| **Library-linked** (warning) | Comes from a linked library file. | Make it local. |
| **Not a particle mesh** (error) | Raw mesh added to a **Sand** group. | Run **Convert To Solid Particle Mesh**. |
| **Linked duplicate** (error) | Shares mesh data (an `Alt`-`D` copy). | **Object > Relations > Make Single User > Object & Data**. |
| **Duplicate faces** (error) | Two triangles share the same three vertices. | **Merge by Distance** or **Delete Duplicate Faces** (see [Mesh Cleaning](mesh_cleaning.md)). |
| **Already in another group** (warning) | Assigned to a different active group. | Remove it there first. |

An object already in *this* group is skipped silently.

With **Overlay Color** ticked, assignment tints the object's viewport color.
**Wireframe** and **All Edges** overlays are never changed.

:::{important}
**The solver simulates the mesh's own vertices and faces.** Modifiers that
change the vertex count (**Subdivision Surface**, **Mirror**, **Bevel**,
**Remesh**, **Solidify**, etc.) add no simulated geometry. To simulate them,
**Apply** them first (**Object > Apply > Visual Geometry to Mesh**, or **Apply**
in the modifier menu), then **Transfer**.

Deformers still count. **Transfer** sends vertex positions at the **Starting
Frame**, evaluated up to the first count-changing modifier. An **Armature**,
**Lattice** or Shape Key before a **Subdivision Surface** reaches the solve.
After it, a deformer affects display only.
:::

### The Object List
<!-- [feature] list:OBJECT_UL_AssignedObjectsList --> <!-- [feature] prop:ObjectGroup.assigned_objects_index -->

- Unticking **Include** leaves the object out of the next **Transfer** and
  resets its color to white.
- Double-click a name to rename the object. Its pins, merge pairs and **Allow
  Intersections** entries follow. MCP
  `rename_group_object(group_uuid, object_name, new_name)` refuses a taken name. <!-- [feature] tool:rename_group_object -->
- Deleting an object in Blender removes it from its group, with its pins,
  **Allow Intersections** entries and
  [merge pairs](../constraints/snap_merge.md). *(Missing)* rows are removed
  automatically.

**Remove Object** on the selected row:

- resets its viewport color to white;
- discards its fetched animation (fetch again to restore; `Ctrl`-`Z` does not);
- removes its pins, **Allow Intersections** entries and
  [merge pairs](../constraints/snap_merge.md);
- deletes its per-object settings, such as **Velocity Overwrite** keyframes,
  Static ops and collision windows.

It is refused while **Render Animation** is running.

```{figure} ../../images/object_groups/assigned_objects.png
:alt: Dynamics Groups panel with a Shell group named Cloth, green Overlay Color, and one Cloth object in the object list with its Include checkbox ticked
:width: 500px

A **Shell** group with one `Cloth` mesh. The list checkbox is **Include**.
```

## Active Collision Windows
<!-- [feature] list:OBJECT_UL_CollisionWindowsList --> <!-- [feature] prop:AssignedObject.collision_windows_index -->

On **Solid**, **Shell**, **Rod** and **PDRD** groups, contact can be limited to
frame ranges per object. Turn on **Collision Active Duration Windows** in
**Material Params**, below the **Contact Gap** rows. It is off by default, so
objects collide all the time.

- A dropdown beside **Active Windows** picks the object.
- **+** and **−** add and remove windows, up to **8** per object.
- A new window covers frames **1** to **60**, or 60 frames from the **Starting
  Frame** if later.
- Edit **Start Frame** and **End Frame**. **Transfer** refuses **End Frame** not
  after **Start Frame**, or **Start Frame** before the **Starting Frame**. It
  names the object and frames; nothing is clipped. <!-- [feature] prop:CollisionWindowEntry.frame_start --> <!-- [feature] prop:CollisionWindowEntry.frame_end -->

Contact is muted outside an object's windows.

- **An object with no windows always collides.** The list says *No entries = contact always active*. <!-- [feature] hint:_draw_collision_windows.no_entries_contact_always_active -->
- **Invisible colliders are not affected.** The box says *Invisible colliders always active*. <!-- [feature] hint:_draw_collision_windows.invisible_colliders_always_active --> They have their own **Active
  Duration** (see [Invisible Colliders](../constraints/colliders.md)).
- **Static groups have no collision windows.** Use **Transform** ops instead
  (see [Static Objects](static_objects.md)).

<!-- [feature] msg:OBJECT_OT_AddCollisionWindow.maximum_collision_windows_per_object -->
Unticking the toggle keeps the windows but ignores them. A ninth window gives
*Maximum 8 collision windows per object*. Profiles and duplication copy the
toggle, not the windows.

Use windows for catch-and-release (a hand grabs cloth, then lets go) or
sequential drops.

## Overlay Colors

**Overlay Color** tints a group's objects in the viewport. The checkbox toggles
it; the swatch (shown while ticked) picks the Object color.

:::{note}
The overlay color is **not a material**. It is never sent to the solver.
:::

- Unticking **Overlay Color** or an object's **Include** resets the color to
  white, not to its previous color.
- On **Rod** groups it also draws mesh rod segments as thin lines.
  **Hide all overlaid colors** does not hide these lines.
- Changing a group's type resets the color to the type's default.
- **Hide all overlaid colors** (**Visualization** panel) suppresses all tints.
- Tints show when Solid shading's **Color** is **Object**. **Add Selected
  Objects** sets this when **Overlay Color** is ticked. <!-- [feature] prop:ObjectGroup.color -->

```{figure} ../../images/object_groups/overlay_color_preview.png
:alt: Blender viewport with a cube tinted green
:width: 720px

The `Cloth` cube belongs to a **Shell** group with a green overlay.
```

Default colors:

| Type       | Default RGB           |
| ---------- | --------------------- |
| **Solid**  | red `(0.75, 0, 0)`    |
| **Shell**  | green `(0, 0.75, 0)`  |
| **Rod**    | yellow `(0.75, 0.75, 0)` |
| **PDRD**   | magenta `(0.75, 0, 0.75)` |
| **Sand**   | tan `(0.75, 0.375, 0)` |
| **Static** | blue `(0, 0, 0.75)`   |

## Duplicating a Group

<!-- [feature] op:object.duplicate_group -->
**Duplicate Group** (the header icon) makes an empty group with the same type,
overlay color and profile-stored material parameters.

- Objects, pins and pin operations are **not** copied.
- Padlocks, **Apply to All Objects** switches and lists, **Spatial Material
  Maps** rows and Sand **Grain Radius** start at default. See
  [Profile Buttons](../params/material.md#profile-buttons-open--clear--reload--save).
- Names increment: `Silk` → `Silk-1` → `Silk-2`.
- With no free slot, you get *Maximum number of groups reached*.

## Deleting Groups

- **Delete Group** removes one group, confirming first if it has objects. It
  whitens their color and removes pins and material keyframes. Vertex groups
  stay. [Merge pairs](../constraints/snap_merge.md) naming its objects are
  removed.
- **Delete All Groups** does the same for all groups, after confirmation. It is
  grayed out while no group exists.

<!-- [feature] op:solver.remove_stale_caches -->
Neither discards fetched animation. The **Solver** panel lists such objects as
stale caches (see [The Solver Panel](../sim/simulating.md#the-solver-panel)); **Remove Stale Cache** clears them. To drop an object's animation, use
**Remove Object**.

A legacy curve (Bezier, Poly) keeps playing its solve, also after you save and
reopen, and is listed the same way. **Remove Stale Cache** deletes its cache
file and puts its points back at rest. A Hair Curves object is listed through
its cache modifier.

## MCP Tools

[MCP](../../integrations/mcp.md) tools for the panel controls. `create_group`
returns `group_uuid`; `get_active_groups` lists groups.

| Panel control | Tool |
| ------------- | ---- |
| **Create Group** | `create_group(name, type)`; `type` is `SOLID`, `SHELL`, `ROD`, `STATIC`, `PDRD` or `SAND` |
| Type dropdown | `set_group_type(group_uuid, type)` |
| **Name** field | `rename_group(group_uuid, name)` | <!-- [feature] tool:rename_group -->
| **Overlay Color** | `set_group_overlay_color(group_uuid, r, g, b, a, show)`; channels run from 0 to 1, and `show` is the checkbox | <!-- [feature] tool:set_group_overlay_color -->
| **Add Selected Objects** | `add_objects_to_group(group_uuid, object_names)` |
| **Remove Object** | `remove_object_from_group(group_uuid, object_name)`, or `remove_all_objects_from_group(group_uuid)` |
| **Include** checkbox | `set_object_included(group_uuid, object_name, included)` | <!-- [feature] tool:set_object_included -->
| Duplicate icon | `duplicate_group(group_uuid)` | <!-- [feature] tool:duplicate_group -->
| **Delete Group**, **Delete All Groups** | `delete_group(group_uuid)`, `delete_all_groups()` | <!-- [feature] tool:delete_all_groups -->

`add_objects_to_group` adds nothing if any named object:

- is a linked duplicate or has duplicate faces;
- comes from a linked file or is a library override;
- is hidden, unselectable or outside the view layer;
- is not a particle mesh, for **Sand**.

## Blender Python API

[Import](../../integrations/python_api.md#import) `solver` first. Group methods
return the group for chaining, except `delete()`.

```python
# Create groups of each type.
cloth = solver.create_group("Cloth", "SHELL")
body  = solver.create_group("Body",  "STATIC")

# Assign Blender objects by name.
cloth.add("Shirt")
cloth.add("Skirt")
body.add("Character")

# Override the overlay color (RGBA, 0 to 1).
cloth.set_overlay_color(0.2, 0.8, 1.0, 0.75)

# Delete one group, or wipe them all.
cloth.delete()
solver.delete_all_groups()
```

Some operations have only [MCP](../../integrations/mcp.md) tools. A script calls
them as `solver.<tool>(...)` through
[Raw Operator Dispatch](../../integrations/python_api.md#fallback-raw-operator-dispatch).
For example:
`solver.set_object_included(group_uuid=cloth.uuid, object_name="Skirt", included=False)`.

- Dispatch returns only the operator status.
- `get_group_objects`, `list_collision_windows` and `duplicate_group` report
  data over MCP only. `duplicate_group` reports the new `group_uuid`; scripts
  use `solver.get_groups()`. <!-- [feature] tool:list_collision_windows -->

Group tools:

- `rename_group(group_uuid, name)`: an empty name becomes `Group N`.
- `duplicate_group(group_uuid)`: the duplicate icon.
- `set_object_included(group_uuid, object_name, included)`: **Include**.
- `remove_all_objects_from_group(group_uuid)`; `group.remove("Skirt")` removes
  one.
- `get_group_objects(group_uuid)`: each object's **Include**, locks, hinge,
  bending reference and tetrahedralizer settings. Also its counts of collision
  windows, static operations and velocity keyframes.

Writes to per-object pulldown settings are refused while **Include** is off.
These are velocity keyframes, collision windows, locks, hinge, bending
reference, rest shape and tetrahedralizer. Reading still works.

[Collision window](#active-collision-windows) tools:

- `set_use_collision_windows(group_uuid, enable)`: the toggle. <!-- [feature] tool:set_use_collision_windows -->
- `add_collision_window(group_uuid, object_name, frame_start, frame_end)`:
  frames at least 1, end after start, at most 8 per object. <!-- [feature] tool:add_collision_window -->
- `set_collision_window(group_uuid, object_name, index, frame_start, frame_end)`:
  edits a window; it must still end after it starts. <!-- [feature] tool:set_collision_window -->
- `remove_collision_window(group_uuid, object_name, index)`: zero-based `index`. <!-- [feature] tool:remove_collision_window -->
- `list_collision_windows(group_uuid, object_name)` and
  `clear_collision_windows(group_uuid, object_name)`. <!-- [feature] tool:clear_collision_windows -->

:::{admonition} Under the hood
:class: toggle

**32-slot model**

The slots are fixed scene properties (`object_group_0` to `object_group_31`).
Creating a group takes the first free one. The UI numbers groups sequentially,
so the display number is not the slot index.

**Library-linked rejection**

<!-- [feature] msg:OBJECT_OT_AddObjectsToGroup.object_is_library_linked_and_cannot --> <!-- [feature] msg:_MakeMembers.object_is_library_linked_and_cannot -->
The add-on stamps a UUID on each assigned object, which linked objects cannot
store.

**Modifier stack and the cache modifier**

The solve cuts the stack at the first count-changing modifier. In such stacks, a
**Geometry Nodes** modifier also cuts, even if it only moves vertices. Pin
**Capture Deformation** reads the same cut.

The **ContactSolverCache** Mesh Cache modifier sits at that cut. On a simulated
object without deformers, it takes the first slot. Otherwise it follows the
deformers, before the first count-changing modifier (always so on **Static**).
Later modifiers, such as Subdivision Surface, apply on top of the result.
:::
