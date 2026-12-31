# 🗿 Static Objects

A **Static** group holds meshes the solver does not deform: ground planes,
mannequins, props. They push on the simulation and use the same panel,
**Transfer** and bake flow as other groups. An object moves by exactly one of:
Static ops (**Move By**, **Spin**, **Scale**), Blender animation, or captured
deformation.

- [Creating a Static group](#creating-a-static-group)
- [Moving a Static object](#moving-a-static-object)
- [The Transform sub-box](#the-transform-sub-box)
- [Armature-driven Static objects](#armature-driven-static-objects)
- [Re-capturing every deformation at once](#re-capturing-every-deformation-at-once)
- [Contact parameters](#contact-parameters)
- [Baking behavior](#baking-behavior)
- [Snap and merge](#snap-and-merge)
- [Python / MCP API](#python--mcp-api)

## Creating a Static Group

1. Click **Create Group** on the **Dynamics Groups** panel.
2. Open the type dropdown next to **Name** and choose **Static**.
3. Select the meshes and click **Add Selected Objects**.

Differences from other types:

- Only meshes are accepted; curves belong in **Rod** groups.
- **Pins** is replaced by a collapsed **Transform** box of per-object
  [Static ops](#the-transform-sub-box), with a driver icon.
- **Material Params** holds only [contact parameters](#contact-parameters).
- The default overlay color is blue.

Duplicate, **Include**, removal and deletion work as for
[other groups](object_groups.md).

:::{note}
**A Static collider mesh must have no stray vertices.** A point in no face makes
**Transfer** stop with an "isolated vert" error. Fix it in one of these ways,
then **Transfer** again:

- Click **Remove Isolated Vertices** under the error.
- Run **Scan Selected Meshes** in **Mesh Repair > Mesh Cleaning**, then click
  **Remove Loose Vertices** (see [Mesh Cleaning](mesh_cleaning.md)).
- In Edit Mode, use **Select > Select All by Trait > Loose Geometry**, then
  **Mesh > Clean Up > Delete Loose**. This also removes faceless edges.

Over [MCP](../../integrations/mcp.md), `detect_isolated_static_vertices` lists
stray vertices and `remove_isolated_static_vertices` removes them. See also
[Transfer, run, fetch](../../troubleshooting.md#transfer-run-fetch).
:::

## Moving a Static Object

A Static mesh does not deform in the solve, but it can move:

1. **Static ops**: per-object **Move By**, **Spin** and **Scale** entries in the
   [Transform sub-box](#the-transform-sub-box), each with a time range. Use them
   for simple motion, such as a sliding floor plate or a turntable.
2. **Blender animation of the whole object**: Location, Rotation or Scale
   keyframes, or motion from a parent, constraint, driver or NLA strip. The
   add-on samples the world transform every frame, so easing and handles are
   preserved.
3. **Captured deformation**: for shape changes (**Armature**, **Lattice**,
   **Mesh Deform**, **Shape Keys**, **Geometry Nodes**). Click
   [**Capture Deformation**](#armature-driven-static-objects). Whole-object
   motion needs no capture.

:::{warning}
**An object follows one source of motion.**

- Own Location, Rotation or Scale keyframes that move the object during the
  solve override its Static ops. The **Transform** box shows *"Object has
  Blender keyframes"* as soon as such keyframes exist.
- A collider moved by a parent, constraint, driver or NLA strip cannot carry
  Static ops. **Transfer** refuses it; remove its ops or stop the other motion.
- A captured deformation overrides both, and already includes rigid parent
  motion. The **Transform** box then says the ops will be ignored, for a deformation cache or Blender keyframes. <!-- [feature] hint:_draw_static_ops.object_has_a_deformation_cache_these -->
:::

:::{note}
**A moving collider cannot be sheared.** **Transfer** refuses a sheared moving
collider, such as a rotated child of a non-uniformly scaled parent. It names the
object and first sheared frame. Give the parent a uniform scale, or
**Capture Deformation** the collider.
:::

:::{note}
**Shape Keys and other mesh-level animation work only through Capture
Deformation.** **Transfer** refuses such a mesh until you capture it.
:::

## The Transform Sub-Box

<!-- [feature] hint:_draw_static_ops.select_an_assigned_object_above -->
The **Transform** box edits the Static ops of the object selected in the group's
list. Select the object, then expand **Transform**. With no row selected it shows
*"Select an assigned object above"*. An object it cannot find shows *"Object
unresolved"*.

```{figure} ../../images/static_objects/transform_box.png
:alt: A Static group named Stirrer with the Transform box open. The ops list holds Spin and Move. The selected Spin shows Start 1, End 60, Transition Linear, Axis 0, 0, 1, Angular Velocity 360 and the line Center: object origin.
:width: 360px

The **Transform** box with two ops, **Spin** selected.
```

It holds a warning row, the ops list and the editor for the selected op:

1. **A warning row**, *"Object has Blender keyframes"*, when the object has its
   own transform keyframes. It says the ops will be ignored. <!-- [feature] hint:_draw_static_ops.object_has_blender_keyframes_these_ops -->
2. **The ops list**: each row shows the op, frame range and eye icon.
   - The eye (off by default) previews the op: an arrow (**Move By**), circle
     with sweep arc (**Spin**) or per-vertex arrows (**Scale**).
   - **Add Static Op** (plus) offers **Move By**, **Spin** and **Scale**. <!-- [feature] op:object.add_static_op -->
     **Remove Static Op** (minus) and **Move Static Op** (arrows) edit the list. <!-- [feature] list:OBJECT_UL_StaticOpsList --> <!-- [feature] prop:AssignedObject.static_ops_index -->
     They stay lit but do nothing without a target. <!-- [feature] op:object.remove_static_op --> <!-- [feature] op:object.move_static_op -->
   - [MCP](../../integrations/mcp.md)
     `set_viewport_preview(group_uuid, object_name, static_op_index, show)` sets
     an eye.
3. **The editor for the selected op**, described below.

### Op Fields

| Field | Op | Meaning |
| ----- | -- | ------- |
| **Start** / **End** | All | Blender frames, both inclusive. A new op spans frames 1 to 60, or 60 frames from the **Starting Frame** if later. **Transfer** refuses **End** not after **Start**, or **Start** before the **Starting Frame**. It names the object, op and frames. |
| **Transition** | All three show it | **Linear** (default) or **Smooth** (smoothstep). It affects **Move By** only. (A pin's **Scale** does honor it; see [Pins and Operations](../constraints/pins.md).) |
| **Delta (m)** | **Move By** | The `(x, y, z)` translation. |
| **Axis** / **Angular Velocity (°/s)** | **Spin** | Defaults `(0, 0, 1)` and 360. It turns about the object origin; negative reverses. **Transfer** refuses a `(0, 0, 0)` axis with nonzero velocity. |
| **Factor** | **Scale** | Uniform scale about the origin, default 1.0, minimum 0.01. |

**Spin** and **Scale** show *"Center: object origin"*.

Order and timing:

- A new op is added at the top and selected. Ops apply top to bottom, so order
  can change the result.
- Overlapping ops act at the same time. Edit ops in place; re-adding one moves
  it to the top.
- An op has no effect before **Start**. Its result persists after **End**.
- Ops on a keyframed object are kept, with a status bar warning. They apply once
  the keyframes are removed or do not move it.

**Press Transfer after any op change or new capture.** **Update Params
** is not enough.

## Armature-Driven Static Objects

Motion inside the mesh (**Armature**, **Lattice**, **Mesh Deform**, **Shape
Keys**) must be recorded onto the collider with **Capture Deformation**.

Select the object's row in the group's list; **Capture Deformation** and **Clear
Deformation Cache** act on it. **Clear Deformation Cache** stays gray until a
recording exists.

```{figure} ../../images/static_objects/armature_panel_pre_capture.png
:alt: Dynamics Groups panel showing a Static group "Mannequin" with the object Post assigned and its row selected. The Capture Deformation button is enabled, the Clear Deformation Cache button is grayed out, and a hint reads "Deforming modifier detected; capture to encode".
:width: 500px

A deforming post selected in a **Static** group: **Capture Deformation** is
enabled, and a hint asks you to capture.
```

With no row selected, the first line below applies. Otherwise, the first
matching one applies:

| Line under the buttons | The object | What to do |
| ---------------------- | ---------- | ---------- |
| *Deformable object(s) detected; select one from the list above to enable capture* | No row is selected, and an assigned mesh has a deforming modifier. | Click the object's row. | <!-- [feature] hint:DYNAMICS_PT_Groups.deformable_object_s_detected_select_one -->
| *Deforming modifier detected; capture to encode* | Its mesh changes shape. | Click **Capture Deformation**. **Transfer** refuses the object until you do. |
| *Animated mesh data detected; capture if it moves the mesh* | Drivers or keyframes act on the mesh, its Shape Keys or a modifier setting. | Click **Capture Deformation**. If the shape changes, **Transfer** refuses the object until captured; otherwise nothing is recorded. |
| *Parent or constraint motion transfers automatically; capture is optional* | A parent, constraint, driver or NLA strip moves it as a whole. | Nothing. A recording, if taken, replaces the sampled motion. |
| *Keyframe animation transfers automatically; capture is for deformers* | It has Location, Rotation or Scale keyframes of its own. | Nothing. **Capture Deformation** stays grayed out. |

Once recorded, the line shows the frame count instead.

### The Capture Deformation Button

**Capture Deformation** records the mesh shape frame by frame. It starts at the
**Starting Frame** and ends at the last keyframe found on:

- the object and its Shape Keys;
- its parents;
- objects its modifiers point to, such as an armature.

With no keyframes (drivers, constraints, scene-time Geometry Nodes), it runs for
the **Frame Count**.

A progress bar with **Abort** appears below **Transfer** and **Run** in the
**Solver** panel. The playhead moves, then returns. **Abort** saves nothing.

A capture also stops, writing nothing and saying why, when:

- the object is disabled in viewports at a captured frame;
- the vertex count changes partway;
- the object leaves its **Static** group;
- the active scene is switched (rerun on the original scene).

A capture needing over 4 GiB is refused; shorten the frame range.

Afterward the line shows *Deform cache: N frame(s)*.

```{figure} ../../images/static_objects/armature_panel_captured.png
:alt: The same Static group after a capture. Capture Deformation and Clear Deformation Cache are both enabled and the line below them reads "Deform cache: 60 frame(s)".
:width: 500px

After a capture: the recorded frame count and an enabled **Clear Deformation
Cache**.
```

:::{warning}
**Press Capture Deformation again whenever the animation changes.** The
recording is a snapshot. Capture again before **Transfer** after changing the
pose, keyframes, modifiers, rest mesh, parents or constraints.

A topology-changing modifier (Subdivision Surface, Remesh, Decimate) does not
stop a capture. It records the shape above that modifier, which the solver
collides against. That modifier and those below apply on top at playback. Put
deformers above Subdivision Surface, or the cloth will not feel them.
:::

### The Clear Deformation Cache Button

**Clear Deformation Cache** discards the selected object's recording. Use it to
return to a rigid collider, or when a vertex-count edit broke the recording.
The object's hint returns, and **Capture Deformation** stays enabled while it
still deforms.

## Re-capturing Every Deformation at Once

The **Solver** panel's **Deformations** box works across the scene:

- **Re-capture All Deformations** records every deforming Static collider, then
  every animated pin. Progress and **Abort** appear as for a single capture.
- **Clear All Deformations** deletes every recording, including those of
  removed or deleted objects. Armatures, Lattices and Shape Keys remain, so
  re-capture rebuilds them.

Use these after changes to many objects, or when unsure what is current.

Both are disabled during a capture or bake. **Re-capture All Deformations** also
grays out when nothing needs capture. **Clear All Deformations** grays out when
nothing is recorded.

## Contact Parameters

A Static group shows only contact-related settings, not density, moduli, bend,
shrink, strain limit and the like.

| UI label                             | Default | Description                                                                  |
| ------------------------------------ | ------- | ---------------------------------------------------------------------------- |
| **Friction**                         | 0.5     | Friction coefficient of the collider surface, from 0 to 1.                   |
| **Apply Soft Constraints**           | off     | Hold the collider with springs instead of locking it to its animation.       |
| **Stiffness**                        | 10.0    | Spring stiffness, shown while **Apply Soft Constraints** is on. Minimum 0.000001; slider 0.001 to 1000. |
| **Use Object Bounding Box Diagonal** | on      | On: contact distances are ratios of each object's own bounding-box diagonal. Off: they are absolute distances. |
| **Contact Gap Ratio**                | 0.001   | Gap as a fraction of the diagonal. Shown while the box above is on. |
| **Contact Offset Ratio**             | 0.0     | Offset as a fraction of the diagonal. Shown while the box above is on. |
| **Contact Gap**                      | 0.001   | Absolute gap in Blender units. Shown while the box above is off.     |
| **Contact Offset**                   | 0.0     | Absolute offset in Blender units. Shown while the box above is off.  |

See [absolute versus ratio distances](../params/material.md#contact-gap-absolute-vs-ratio)
and the [`Static`](../params/material.md#material-profiles) profile example.

[**Allow Intersections**](../params/material.md#allow-intersections) appears
below:

- Static surfaces are never checked against each other or themselves, so
  **Allow Self-Intersections** is ticked and grayed out.
- A collider's other boxes apply only if it is animated, soft-constrained or a
  cross-stitch end. Otherwise they are ignored, though shown.
- A simulated object can still pass through such a collider. Its own group needs
  **Allow Inter-Object Intersections**, **Allow Inter-Group Intersections** or
  **Allow Existing Intersections** on.

Use **Apply Soft Constraints** for folding rigs. An exact collider can trap
cloth where it closes, stopping the simulation. Springs let it yield and return.
See [Apply Soft Constraints](../params/material.md#apply-soft-constraints) to
choose a stiffness.

**Local Gap Limit** (default `25`) caps each face's gap at that share of the room
its neighbors leave. This stops **Use Object Bounding Box Diagonal** giving
large colliders oversized gaps. See
[Local Gap Limit](../params/material.md#local-gap-limit).

:::{note}
**Static groups have no collision windows.**
[Collision Active Duration Windows](object_groups.md#active-collision-windows)
are not shown, and **Include** cannot be keyframed. To stop a collider
mid-shot, move it away with **Move By**, or use an
[Invisible Collider](../constraints/colliders.md) with **Active Duration**.
Render and viewport visibility do not affect collision.
:::

## Baking Behavior

**Bake Animation** on the **Solver** panel processes all active groups, Static
included. The one in a group box processes only the selected object.

After **Fetch All Animation**, every moving Static collider has fetched
animation. **Bake Animation** turns it into Shape Keys and removes the object
from its group. A collider that never moves has nothing to bake, but the
scene-wide bake still removes it. The object's own keyframes stay. See
[Baking Animation](../sim/baking.md).

## Snap and Merge

Static objects can be **Snap and Merge** endpoints, such as a **Shell** garment
on a **Static** mannequin. The snap moves the garment just outside the body's
contact band and registers a merge pair for stitching. See
[Gap Rules](../constraints/snap_merge.md#gap-rules),
[Stitching to a Static collider](../constraints/snap_merge.md#stitching-to-a-static-collider)
and [Snap and Merge](../constraints/snap_merge.md).

## Python / MCP API

This import assumes the **User Default** repository. Otherwise, see
[Blender Python API: Import](../../integrations/python_api.md#import).

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

floor = solver.create_group("Floor", type="STATIC")
floor.add("Ground")
floor.param.friction = 0.8
```

### Property Keys

Keys for [Contact parameters](#contact-parameters):

| UI label                             | Key                               | Where it works                                           |
| ------------------------------------ | --------------------------------- | -------------------------------------------------------- |
| **Friction**                         | `friction`                        | `group.param`, a material profile, MCP                   |
| **Use Object Bounding Box Diagonal** | `use_group_bounding_box_diagonal` | `group.param`, a material profile, MCP                   |
| **Contact Gap**                      | `contact_gap`                     | `group.param`, a material profile, MCP                   |
| **Contact Offset**                   | `contact_offset`                  | `group.param`, a material profile, MCP                   |
| **Contact Gap Ratio**                | `contact_gap_rat`                 | `group.param`, a material profile, MCP                   |
| **Contact Offset Ratio**             | `contact_offset_rat`              | `group.param`, a material profile, MCP                   |
| **Apply Soft Constraints**           | `enable_soft_constraint`          | `group.param`, a material profile, MCP                   |
| **Stiffness**                        | `soft_constraint_stiffness`       | `group.param`, a material profile, MCP                   |
| **Allow Self-Intersections**         | `allow_self_intersection`         | Always on; MCP reports it and refuses a write            |
| **Allow Inter-Object Intersections** | `allow_inter_object_intersection` | `group.param`, a material profile, MCP                   |
| **Allow Inter-Group Intersections**  | `allow_inter_group_intersection`  | `group.param`, a material profile, MCP                   |
| **Allow Existing Intersections**     | `allow_existing_intersection`     | `group.param`, a material profile, MCP                   |
| **Allow Rest Proximity**             | `allow_rest_proximity`            | `group.param`, a material profile, MCP                   |
| **Distance**                         | `rest_proximity_distance`         | `group.param`, a material profile, MCP                   |

The MCP tool for all of them is `set_group_material_properties`.

### Scripting Static Ops

The `solver` API has no fluent Static-op methods. Use Blender
operators or MCP tools, also callable by
[Raw Operator Dispatch](../../integrations/python_api.md#fallback-raw-operator-dispatch).

*Blender operators* act like the **Transform** box buttons:

- `group_index` is the slot (0 to 31), not the panel position; the group proxy
  reports it as `.slot`.
- They act on the selected object row; set `assigned_objects_index` (0 is
  first, in the order added).
- With no row selected, `add_static_op` fails with *"No assigned object
  selected"*.

```python
import bpy

root = bpy.context.scene.zozo_contact_solver
slot = floor.slot  # the group created above
group = getattr(root, f"object_group_{slot}")
group.assigned_objects_index = 0  # the row of "Ground"

bpy.ops.object.add_static_op(group_index=slot, op_type="MOVE_BY")
bpy.ops.object.add_static_op(group_index=slot, op_type="SPIN")  # new top row, selected
bpy.ops.object.move_static_op(group_index=slot, direction=1)  # selected op down one row
bpy.ops.object.remove_static_op(group_index=slot)  # remove the selected op
```
<!-- [feature] tool:remove_static_op -->

`direction` is `-1` for up, `1` for down. Operators use default fields; set
fields through MCP.

*MCP handlers* take the object name and a zero-based op index in
`list_static_ops` order. `...` is your value; `|` separates per-type arguments.
Arguments after `op_type` or `index` are optional; omitted ones keep current or
default values.

```
add_static_op(group_uuid, object_name, op_type,
              frame_start=..., frame_end=..., transition=...,
              delta=[x,y,z] | spin_axis=[x,y,z], spin_angular_velocity=deg_per_s
                                                | scale_factor=f)
set_static_op(group_uuid, object_name, index,
              frame_start=..., frame_end=..., transition=...,
              delta=... | spin_axis=..., spin_angular_velocity=... | scale_factor=...)
move_static_op(group_uuid, object_name, index, new_index)
remove_static_op(group_uuid, object_name, index)
list_static_ops(group_uuid, object_name)
clear_static_ops(group_uuid, object_name)
```
<!-- [feature] tool:clear_static_ops -->

<!-- [feature] tool:move_static_op -->
`add_static_op` adds at the top. `set_static_op` keeps list order, so prefer it
to re-adding. `move_static_op` changes order, and thus motion. See the
[MCP Tool Reference](../../integrations/mcp_reference.rst).

*Ops reference:*

| Op        | Fields                                         | Notes                                                     |
| --------- | ---------------------------------------------- | --------------------------------------------------------- |
| `MOVE_BY` | `delta` (x, y, z)                              | Translates the object by `delta` over the range.          |
| `SPIN`    | `spin_axis` (x, y, z), `spin_angular_velocity` | Rotates about the object origin around `spin_axis`, in degrees per second. |
| `SCALE`   | `scale_factor`                                 | Uniform scale about the object origin; below 1 shrinks, above 1 grows. |

Every op also has `frame_start`, `frame_end`, `transition` (`LINEAR` or
`SMOOTH`) and `show_overlay` (eye icon). `transition` affects `MOVE_BY` only.

### Blender Animation and Captures

Animation has no add-on API. Animate as usual
(<kbd>I</kbd>, Graph Editor, parent, constraint, driver,
`obj.keyframe_insert(data_path="location", frame=...)`); **Transfer** reads it.

Scripts must finish captures before **Transfer**:

- MCP: `capture_static_deformation(group_uuid, object_name)`,
  `clear_static_deformation(group_uuid, object_name)`,
  `get_static_deformation_status(group_uuid, object_name)`,
  `recapture_all_deformations()` and `clear_all_deformations()`. <!-- [feature] tool:get_static_deformation_status -->
- Python: `solver.recapture_all_deformations()`,
  `solver.clear_all_deformations()` and `solver.is_capture_running()`.

In Python, `solver.recapture_all_deformations(wait=True)` returns when all is
captured, in `--background` too. Any other call returns once the first capture
starts, so wait before transferring:

- MCP: poll `get_modal_job_status` until the job's `running` is false, then read
  `last_outcomes`. During a re-capture,
  `get_static_deformation_status` shows the old `frame_count`; a failed capture
  keeps it.
- Python: poll `solver.is_capture_running()` from a timer.

Without `wait=True`, `--background` Blender runs no capture.

:::{admonition} Under the hood
:class: toggle

**Mutual exclusion**

For each Static object, the first match applies:

1. A deformation cache: sent as `static_deform_animation`, with identity
   transform (parent motion is already included).
2. A mesh that changes shape without a cache: refused.
3. Whole-object motion (own keyframes, or a parent, constraint, driver or NLA
   strip) that changes the world transform. It is sampled every frame as
   `(translation, quaternion, scale)`, linear between samples, and sent as
   `transform_animation`. A sheared matrix is refused, as are `static_ops` on an
   object moved by anything but its own keyframes.
4. Static ops: sent as `static_ops`, with frames as offsets from the starting
   frame and axes in solver orientation.
5. Otherwise: an unmoving rigid collider.

A turn over 180 degrees within one frame reads as the shorter turn the other
way.

**Time conversion**

UI and MCP frames are Blender frames. Solver seconds are
`(frame - starting frame) / fps`:

- The starting frame is the **Starting Frame** field, or the scene start while
  **Take Starting Frame from Scene** is on.
- `fps` is the scene's rate, or the **FPS** field while **Take FPS from Scene**
  is off. It is multiplied by **Time Scale** (see
  [Scene Parameters](../params/scene.md)).

Changing **Time Scale** or FPS needs only **Update Params**. Changing
any op field, the op list or the **Starting Frame** needs a full **Transfer**.

**Where ops are stored**

Ops belong to the object's entry in its group. Removing the object deletes
them. Clearing **Include** only leaves them out of the next transfer.
:::
