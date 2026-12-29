# 🍰 Baking Animation

Baking turns fetched animation into ordinary Blender animation that works
without the add-on: one shape key per frame for meshes, control-point keyframes
for curves. The playback modifier or cache is removed, and the object leaves its
dynamics group.

- **Bake Animation** keys **every** fetched frame, at **Starting Frame** plus the
  frame index (from frame 1 by default). Use it to hand the scene off.
- **Bake Single Frame** makes the current pose the object's new shape, such as
  a draped rest pose. It reads the pose at the playhead, then moves the playhead
  to the **Starting Frame**.

To keep iterating or use another application,
[export a USD or Alembic cache](exporting.md) instead.

:::{note}
Bake buttons are grayed out until the scene holds fetched animation. Run
**Transfer** → **Run** → **Fetch All Animation** first (see
[Running the Simulation](simulating.md)).
:::

## Baking Is Destructive: Duplicate the .blend First

A finished bake cannot be reversed: **Edit → Undo** cannot bring back the
deleted cache file. For every baked object the add-on:

- removes the mesh's `ContactSolverCache` modifier, or the rod's playback cache;
- **deletes every modifier above `ContactSolverCache`** (Armature, Lattice,
  MeshDeform and so on), which would re-deform the shape keys. A usual dynamic
  object has none above it;
- **deletes the object's cache file** from `<blend_dir>/data/<basename>/`;
- removes it from its group, with its pins, per-object settings (such as
  **Velocity Overwrite** keyframes), **Allow Intersections** entries and merge
  pairs. Mesh vertex groups stay, and viewport color resets to white.

Every bake button first opens a confirmation dialog, with **Bake** (one object)
or **Bake All** (**Solver** panel). It lists modifiers to delete under *These
deforming modifiers will also be removed:*. They fed the captured-deformation
cache. <!-- [feature] hint:_draw_bake_dialog.they_fed_the_captured_deformation_cache -->
Leaving them in would re-deform the baked shape keys at playback. <!-- [feature] hint:_draw_bake_dialog.would_re_deform_the_baked_shape -->

```{figure} ../../images/baking/bake_dialog.png
:alt: Bake Animation confirmation dialog asking "Bake animation for all objects in active groups?", with Cancel and Bake All buttons
:width: 420px

The **Solver** panel's **Bake Animation** dialog. Nothing changes until **Bake
All**.
```

:::{note}
**A captured deformation is not removed.** A deforming Static collider's or
animated pin's **Capture Deformation** recording stays on disk. **Clear
Deformation Cache** cannot reach it, since the object left its group. In the
**Solver** panel's **Deformations** box:

- **Clear All Deformations** deletes every recording, including these.
- **Re-capture All Deformations** re-records every deforming Static collider and
  animated pin.

See [Static Objects](../scene/static_objects.md).
:::

Data linked from another `.blend` (such as a library override) cannot be baked,
since Blender drops the pose on save. Use **Object → Relations → Make Local →
Selected Objects and Data** first. Pin keyframes, pin renames and mesh repairs
refuse such data too.

Always bake in a *copy* of your `.blend`:

1. **Save** the current `.blend` (`File → Save`).
2. **Duplicate the `.blend` on disk**, outside Blender (file manager or `cp
   project.blend project_baked.blend`). Do *not* use `File → Save As`: the cache
   files must stay paired with the original.
3. **Open the duplicate**. Its modifiers still point at
   `<blend_dir>/data/<old_basename>/`, so the **Solver** panel reports missing
   files:

   ```{figure} ../../images/baking/migrate_pc2_prompt.png
   :alt: Solver panel showing the missing-data notice, the Migrate data/project/ to data/project_baked/ button and the Missing files list after opening a duplicated .blend
   :width: 500px

   A freshly opened duplicate: *Data path: ... does not exist.*, the **Migrate
   data/project/ → data/project_baked/** button, and **Missing files (N)**.
   ```

4. **Press the Migrate button**. The **Migrate PC2 Cache** dialog shows *From*, <!-- [feature] op:solver.migrate_pc2_folder -->
   *To* and **Keep Copy** (on by default):

   ```{figure} ../../images/baking/migrate_dialog.png
   :alt: Migrate PC2 Cache dialog showing From data/project/, To data/project_baked/, the Keep Copy checkbox turned on, and Cancel and OK buttons
   :width: 420px

   The **Migrate PC2 Cache** dialog.
   ```

   With **Keep Copy** on, `data/<old>/` is copied to `data/<new>/` and each
   modifier's **File Path** is rewritten. The source `.blend` keeps working.
5. **Save** the duplicate again to store the paths.
6. **Bake** in the duplicate. Only `data/<new_basename>/` files are deleted.

:::{tip}
With **Keep Copy** off, the folder is moved, saving disk space but breaking the
source `.blend`. Do this only if you will abandon it.
:::

:::{warning}
The migration button appears only when every `ContactSolverCache` modifier points
into one existing `data/<old>/` folder inside the `data` folder. Otherwise only
the missing-file notice shows. Then copy `data/<old>/` to `data/<new>/` yourself
(file manager or `cp -r`) and reopen the `.blend`.
:::

## The Solver Panel (Bake All Objects)

This row, below **Fetch All Animation** and **Delete Remote Data**, bakes every
simulated object:

```{figure} ../../images/baking/solver_bake_row.png
:alt: Solver panel showing the Bake Animation and Bake Single Frame row
:width: 500px

**Bake Animation** (left) writes every fetched frame; **Bake Single Frame**
(right) writes the current pose.
```

```{figure} ../../images/baking/solver_bake_animation.png
:alt: Bake Animation button highlighted on the Solver panel
:width: 500px

**Bake Animation** opens the dialog, and **Bake All** starts the bake.
```

While it runs, Blender stays responsive and the panel shows progress and
**Abort** (see [Aborting a Bake](#aborting-a-bake)).

```{figure} ../../images/baking/solver_bake_single_frame.png
:alt: Bake Single Frame button highlighted on the Solver panel
:width: 500px

**Bake Single Frame** uses the same dialog, then applies the pose to every
simulated object at once and removes them from their groups.
```

<!-- [feature] msg:_refuse_unfetched_frames.unfetched_animation_frames_exist_fetch_all -->
Both need fetched animation. **Bake Animation** also refuses while frames are
unfetched (*Unfetched animation frames exist. Fetch all animation frames
first.*). **Bake Single Frame** does not check this.

During a bake, these are grayed out:

- **Transfer**, **Update Params on Remote**, **Run**, **Resume**, **Fetch All
  Animation**, **Clear Local Animation** and the bake buttons.
- **Transfer without Build** in **JupyterLab**. <!-- [feature] op:debug.transfer_without_build -->
- The **Deformations** and **Export** boxes.

<!-- [feature] op:debug.build -->
**Delete Remote Data** and **Build** stay enabled, as they act only on the solver
host.

## The Dynamics Groups Panel (Bake One Object)

Each group box has its own **Bake Animation** and **Bake Single Frame** row,
below **Add Selected Objects** and **Remove Object**. They bake only the object
selected in the group's list:

```{figure} ../../images/baking/dynamics_bake_row.png
:alt: Dynamics Groups panel showing per-group Bake Animation and Bake Single Frame buttons
:width: 500px

Enabled when the selected object has fetched animation and no solve, bake, capture or **Render Animation** is running.
The baked object leaves the group but keeps its keyframes.
```

This **Bake Animation** shows progress and **Abort** on the **Solver** panel, and
also refuses while frames are unfetched.

## What Ends Up on the Object

| Object type | What gets keyed | Removed |
| ----------- | --------------- | ------- |
| **Mesh** | One shape key per fetched frame, named `ContactSolverBake_NNNNN` after its Blender frame. Each key's **Value** is keyed 0 → 1 → 0 with constant interpolation, so one key is active per frame. | The `ContactSolverCache` modifier and the object's cache file. |
| **Curve** (rod) | Keyframes on every control point: position and handles (Bezier), position (poly, NURBS). Bezier handles become Free. | The playback cache and cache file. The curve keeps the baked pose. |
| **Hair Curves** | Nothing: Blender keeps no keyframes for hair points. | Nothing: modifier, cache file and group membership stay. |

A baked object leaves its **Dynamics Groups** list and plays its motion from its
own data. You can move, duplicate, append or farm-render it without the cache
file.

:::{warning}
**Bake Animation** refuses a mesh with shape keys other than **Basis** (*Remove
all shape keys except Basis before baking*), to avoid double-blending. Remove
them in **Object Data Properties** first.
:::

## Aborting a Bake

During **Bake Animation**, the **Solver** panel shows:

- `Baking <object> [N/total]`.
- A progress bar (`% (done/total)`).
- **Abort**, with an X icon.

**Abort** reverts everything written: added shape keys and value curves (and a
new shape-key block), curve keyframes, and Bezier handle types. Modifier, cache
file and group membership are removed only after all frames are keyed, so they
stay intact. You can bake again.

**Bake Single Frame** has no **Abort**. On the **Solver** panel, **Esc** or
right-click cancels a long run, and objects already baked stay baked.

## Status Bar Reports

Reports after a bake runs, then reports for a bake that is refused or stopped.

### Results

| Action | Report |
| ------ | ------ |
| **Bake Animation** (one object or all) | *Baked N frame(s) for M object(s)*. *Bake aborted* after **Abort**. |
| **Bake Single Frame** (one object) | *Baked the pose of frame F as the shape of 'Cloth'*, where F is the frame the playhead was on. *No animation data on 'Cloth'* without fetched animation. *No object selected* or *Object 'Cloth' not found* without a usable list selection. | <!-- [feature] msg:OBJECT_OT_BakeSingleFrame.baked_the_pose_of_frame_as -->
| **Bake Single Frame** (all) | *Baked single frame for N object(s)*. *UUID resolve failed for:* plus names of objects not matched to the add-on's record. | <!-- [feature] msg:SOLVER_OT_BakeAllSingleFrame.uuid_resolve_failed_for -->

### Refusals and Errors

| Action | Report |
| ------ | ------ |
| Any bake button | *Cannot bake, and nothing was changed:* with each object and why, such as *its cache holds 120 points and the object has 100* (mesh edited), an unreadable cache, or a solve still in a renamed `.blend`'s old `data` folder (migrate first). Otherwise restore the object, fetch again, or **Clear Local Animation**. |
| Either **Bake Animation** | *No bakeable objects* (no mesh or curve to queue: selection gone or wrong type, or no active group holds one). *Another bake job is in progress*. *Static-collider capture is in progress; wait for it to finish* (or the pin-capture one) during **Capture Deformation**. |
| Either **Bake Single Frame** | *'...' is disabled in viewports* (enable it) or *evaluates to N vertices where its mesh has M* (disable the modifier that changes the count). |
| Any bake button | *The object data of ... is linked* or *The mesh of ... is shared*: make it local or single-user. |
| Either **Bake Animation** | *... is no longer in the group it was queued from* or *Bake stopped by undo*: caches are kept, so bake again. |
| Any bake button | *Nothing was baked: the solver cache of '...' could not be deleted* or *The solver cache could not be cleaned up, and these objects stay in their groups*: close whatever holds the file, or fix permissions, and bake again. | <!-- [feature] msg:OBJECT_OT_BakeSingleFrame.nothing_was_baked_the_solver_cache --> <!-- [feature] msg:SOLVER_OT_BakeAllSingleFrame.nothing_was_baked_no_solver_cache -->

Per-group buttons need a selected object with fetched animation, and all bake
buttons gray out during a bake or capture. So *No bakeable objects*, *No
animation data on 'Cloth'*, *No object selected* and *Object 'Cloth' not found*
come only from scripts calling per-group operators. The in-progress messages are
safeguards.

## Bake Order and Static Groups

The **Solver** panel's **Bake Animation** bakes every object of each active
group, **Static** included, leaving those groups empty. For a Static object, see
[Static Objects → Baking behavior](../scene/static_objects.md#baking-behavior).
Mixed groups bake meshes to shape keys and curves to control-point keyframes.

Hair Curves objects are never baked:

- A bake of everything warns *N Hair Curves object(s) were not baked and keep
  their solver cache:* plus names. <!-- [feature] msg:_report_hair_curves_left_on_cache.hair_curves_object_s_were_not -->
- If hair is all there is, it stops with *No bakeable objects*. **Bake Single
  Frame** then leaves the playhead where it was.
- Baking one hair object stops with *'Fur' is a Hair Curves object and cannot be
  baked: Blender keeps no keyframes for hair points. Its animation stays on the
  solver cache.*

See [Hair Curves](../scene/hair_curves.md#what-hair-does-not-do).

## Blender Python API

```python
import bpy

# Scene-wide: bake every dynamic object.
bpy.ops.solver.bake_all_animation()          # runs in the background; returns at once
bpy.ops.solver.bake_all_single_frame()       # synchronous

# One object: the one selected in the group in slot group_index (0 to 31).
bpy.ops.object.bake_animation(group_index=0)
bpy.ops.object.bake_single_frame(group_index=0)

# Abort the running bake (raises RuntimeError when none is running).
bpy.ops.solver.bake_abort()
```

To migrate a renamed or duplicated file from MCP, call `get_cache_status` (its
`migration` names the folders), then `migrate_pc2_cache(keep_copy=True)`.

<!-- [feature] tool:bake_group_single_frame --> <!-- [feature] tool:bake_all_single_frame -->
The MCP handlers are `bake_all_animation`, `bake_all_single_frame`,
`bake_group_animation`, `bake_group_single_frame` and `abort_bake` (see
[MCP Server](../../integrations/mcp.md)). The animation bakes return once
started; `get_modal_job_status` reports progress. Tool names are the bare handler
names, without the `scene.` or `group.` module prefix.

Scripts and MCP calls skip the confirmation dialog. **Bake Animation** still
refuses unfetched frames, but **Bake Single Frame** never checks them. The
**Basis** shape-key check still applies.

:::{admonition} Under the hood
:class: toggle

**Operator names**

| Button | `bl_idname` |
| ------ | ----------- |
| Solver panel → **Bake Animation** | `solver.bake_all_animation` |
| Solver panel → **Bake Single Frame** | `solver.bake_all_single_frame` |
| Dynamics Groups → **Bake Animation** | `object.bake_animation` |
| Dynamics Groups → **Bake Single Frame** | `object.bake_single_frame` |
| In-progress bake → **Abort** | `solver.bake_abort` |

**Bake order**

The scene-wide bake walks slots `object_group_0` to `object_group_31`, queuing
every assigned mesh and curve of each active group.

**Shape key naming**

Keys are named `ContactSolverBake_<frame:05d>`, where `frame` is the Blender
frame it is active on. Each **Value** has keyframes `0` at `frame-1`, `1` at
`frame`, `0` at `frame+1`, all `CONSTANT`. So each frame shows exactly one key.

**Abort safety**

Before starting, the job records what abort needs:

- Meshes: existing shape-key names and whether the block existed. Abort removes
  only added keys, and a block the bake created.
- Curves: existing `(data_path, array_index)` channels and per-spline
  `(handle_left_type, handle_right_type)`. Abort removes new channels and
  restores handles set to `FREE`.

Modifier, `.pc2` and group cleanup runs only after keyframing completes.
:::
