# 🔄 Workflow

With a running solver and a live [connection](../connections/index.md), the
day-to-day loop has nine steps.

## Set Up the Scene

1. Make object groups: **Solid**, **Shell**,
   **Rod**, **PDRD**, **Sand**, or **Static**.
2. Set each group's material parameters.
3. Set scene parameters: **Gravity (m/s²)**, **Wind**, **Step Size**,
   **Frame Count**, **Air Drag**, and **Air Friction**. <!-- [feature] prop:State.air_density -->
4. Add pins and operations: **Move By**, **Spin**, **Scale**,
   or **Torque**. (Keyframing a pin by hand attaches **[Embedded] Move**;
   the Add menu does not offer it.)
5. *(Optional)* Add invisible colliders: infinite walls or parametric
   spheres (including bowl and inverted-sphere variants).
6. *(Optional)* Sew two objects with soft stitches in the
   **Snap and Merge** panel. **Snap A to B** moves one object next to the
   other and records the stitch.

## Solve and Keep the Result

7. **Transfer** geometry and parameters to the solver. The build starts
   automatically once the upload completes.
8. **Run** the simulation, then attach the frames to your objects with
   **Fetch All Animation**.
9. *(Optional)* **Bake Animation** writes the fetched animation as standard
   Blender keyframes, which play without the add-on. **Bake Single Frame**
   writes only the current pose.

```{figure} ../images/workflow/day_to_day_loop.svg
:alt: Nine numbered step boxes across two rows. Row one covers steps 1 through 5: object groups (Solid, Shell, Rod, PDRD, Sand, Static), material parameters, scene parameters, pins with operations (Move By, Spin, Scale, Torque), and the optional invisible colliders. Row two covers steps 6 through 9: the optional Snap and Merge, Transfer and Build, Run and Fetch, and the optional Bake. Scene-setup boxes are blue, solver boxes are orange, and the bake box is green. Optional steps have dashed borders.
:width: 900px

The same nine steps, laid out by phase. Optional steps have dashed borders.
```

- Scan imported geometry with [Mesh Cleaning](scene/mesh_cleaning.md) before
  step 7.
- **Run** also works from [JupyterLab](sim/jupyterlab.md) with Blender closed.
  **Fetch All Animation** still runs in Blender, after you reopen the file.
- The server keeps one upload per project name. A copy of the file may have
  transferred under that name since. **Fetch All Animation** is then refused.
  **Transfer** and **Run** again, or give the two files different names.
- With the server down, **Bake Animation** and the exporters still run. They
  warn if solved frames were never fetched. <!-- [feature] msg:warn_offline_unfetched_frames.solved_frames_never_fetched_they_are -->

## Chapters

- [Scene](scene/index.md): groups, colliders, mesh cleaning.
- [Parameters](params/index.md): parameters, presets, force fields.
- [Constraints](constraints/index.md): pins, colliders, snap and merge.
- [Simulation and Output](sim/index.md): solving, baking, export.
- [Node Interface](node_editor.md): the whole setup as a node graph.
- [Node Reference](node_reference.md): every node, formula and map recipe.

## Coordinate System

Blender is Z-up; the solver is Y-up. The add-on sends `(x, y, z)` as
`[x, z, -y]` and converts back. Pins, gravity arrows, overlays and baked
animation in Blender are Z-up. Raw solver output is Y-up.

```{figure} ../images/workflow/coordinate_system.svg
:alt: Side-by-side diagram of Blender's Z-up right-handed coordinate frame and the solver's Y-up right-handed frame, linked by arrows showing the conversion to the solver (x, y, z) -> [x, z, -y] and the conversion back on fetch [X, Y, Z] -> (X, -Z, Y)
:width: 640px

Both frames are right-handed.
```

:::{note}
Positions passed through the Python API (pin centers, operation pivots,
collider positions) are Blender world positions. Do not subtract an object's
origin.
:::

## Hiding Viewport Overlays

The **Visualization** panel (collapsed by default) hides overlays for the whole
scene. It changes only what is drawn, never what is simulated.

| Checkbox | What it hides |
| -------- | ------------- |
| **Hide all pins** | The pin vertex overlays of every group. |
| **Hide all directional arrows** | The gravity, wind and per-object velocity arrows. | <!-- [feature] prop:State.hide_arrows -->
| **Hide all overlaid colors** | The per-group object color tinting. |
| **Hide all snaps** | The snap correspondence lines and merge-pair markers. |
| **Hide all pin operations** | The pin operation overlays: spin circles, move and scale trajectories, torque arcs. |

All five are off by default. Eye icons in each item's own panel toggle single
items.

```{figure} ../images/tour/visualization.png
:alt: Visualization panel with its five Hide checkboxes
:width: 500px

The **Visualization** panel.
```

MCP tools:

- `get_visualization_settings` and `set_visualization_settings`: these five
  switches, plus `preview_gravity_direction` and `preview_wind_direction`.
- `get_viewport_previews` and `set_viewport_preview`: the single eye icons.
- `capture_viewport_image`: saves a picture of the 3D view, without these drawings.
  For the air of a Fluid Simulator, use `save_flow_pictures`.

## Buttons That Take a While

On a heavy scene, these buttons work in slices so Blender keeps redrawing:

- **Add Selected Objects**, **Scan Selected Meshes** and the mesh repairs
- **Snap A to B** and **Re-snap**
- **Make Keyframe**, **Delete All Keyframes** and the scene-wide
  **Bake Single Frame**
- **Check Start Pose**, **Resolve All Intersections** and **Save Flow Pictures**
- Tailor's **Arrange** and **Bring Pieces Together**

While one runs:

- The status bar shows progress, for example *Scan Selected Meshes: 40% (Esc to
  cancel)*. Playback stops until the run ends.
- You can still move around the viewport.
- Buttons and MCP calls that edit the scene are refused with *... is running;
  wait for it to finish or press Esc*.
- <kbd>Esc</kbd> or right-click cancels. Changes already made stay; Undo takes
  them back.

## Where Each Parameter Is Set

The [Tour of the UI](../getting_started/tour.md) lists what every panel holds.

### Connection and Scene

| Panel | What it holds | Docs |
| ----- | ------------- | ---- |
| **Backend Communicator** | Solver connection and status. | [Connections](../connections/index.md) |
| **Scene Configuration** | Gravity, step size, frame count, solver tolerances, air, auto-save. | [Scene Parameters](params/scene.md) |
| **Scene Configuration** *(keyframed sliders)* | Keyframed gravity, wind, air drag, air friction, vertex air damping, and step size. | [Dynamic Parameters](params/dynamic.md) |
| **Scene Configuration → Force Fields** | **Force**, **Wind**, **Vortex**, **Turbulence** objects and one Python script. | [Force Fields](params/force_fields.md) |
| **Scene Configuration → Invisible Colliders** | Walls and spheres with keyframed position and radius. | [Invisible Colliders](constraints/colliders.md) |
| **Fluid Simulator** | Air that pushes the objects and is pushed by them. | [Fluid Simulator](params/fluid_simulator.md) |
| **Fluid Simulator → Flow View** | How the 3D View draws the air. | [Flow View](sim/flow_view.md) |

### Groups and Constraints

| Panel | What it holds | Docs |
| ----- | ------------- | ---- |
| **Dynamics Groups** | Type, **Preset**, material, **Spatial Material Maps**, **Velocity Overwrite**, locks, color. | [Object Groups](scene/object_groups.md), [Material Parameters](params/material.md), [Fabric Presets](params/fabric_presets.md) |
| **Dynamics Groups → Pins** *(**Pins & Motion** on a PDRD group)* | Pins and the operations that move them. | [Pins and Operations](constraints/pins.md) |
| **Dynamics Groups → Transform** *(Static only)* | Per-object **Move By**, **Spin** and **Scale**. | [Static Objects](scene/static_objects.md) |
| **Snap and Merge** | Snap and merge pairs with optional stitch stiffness. | [Snap and Merge](constraints/snap_merge.md) |
| **Tailor** | Cut pieces sewn into garments: seams, finished view, trimmings. | [Tailor Mode](tailor.md) |
| **Stitch Lines** | Lines of thread on a shell with their own stiffness. | [Stitch Lines](constraints/stitch_lines.md) |
| **Rest Angle Maps** | Wrinkles a shell rests with, random or painted, still or keyed. | [Rest Angle Maps](constraints/rest_angle_maps.md) |
| **Mesh Repair** | **Mesh Cleaning**, **Symmetric Triangulate**, **Intersection Correction**, **Resolve All Intersections**. | [Mesh Cleaning](scene/mesh_cleaning.md) |

### Solving and Inspecting

| Panel | What it holds | Docs |
| ----- | ------------- | ---- |
| **Solver** | Transfer, run, fetch, bake. | [Running the Simulation](sim/simulating.md), [Baking Animation](sim/baking.md) |
| **Solver → Multi-Pass Cloth** | Simulate several times, with more triangles where the cloth needs them. | [Run in Passes](sim/refine.md) |
| **Visualization** | Overlay hiding. | [Hiding Viewport Overlays](#hiding-viewport-overlays) |
| **Object Statistics** | Read-only values for one object at the current frame. | [Reading Per-Frame Statistics](sim/simulating.md#reading-per-frame-statistics) | <!-- [feature] panel:STATISTICS_PT_Statistics -->

:::{note}
The [Blender Python API](../integrations/python_api_reference.rst) covers
everything on the **Scene Configuration** panel.
:::

## Blender Python API

[Import](../integrations/python_api.md#import) `solver`, then use
`solver.param`, `solver.create_group(...)`, `solver.add_wall(...)` and similar
calls:

```python
solver.param.gravity = (0, 0, -9.8)
cloth = solver.create_group("Cloth", "SHELL")
cloth.add("Shirt")
```

:::{admonition} Under the hood
:class: toggle

All add-on data hangs off `scene.zozo_contact_solver`:

| Stored on | What it holds |
| -------- | ------------- |
| `scene.zozo_contact_solver.state` | Global simulation parameters. |
| `scene.zozo_contact_solver.object_group_0…31` | Per-group settings. |
| `object_group_N.pin_vertex_groups` | Pins and operations (`MOVE_BY`, `SPIN`, `SCALE`, `TORQUE`, `EMBEDDED_MOVE`). |
| `scene.zozo_contact_solver.state.invisible_colliders` | Invisible walls and spheres. |
| `scene.zozo_contact_solver.state.merge_pairs` | Snap and merge pairs. |

Vertices are stored in untranslated object space (rotation and scale only),
with translation tracked separately. Encoding transforms Python API pin centers
and pivots into that space.
:::
