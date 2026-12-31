# 🧭 Tour of the UI

All panels are in the **3D Viewport** sidebar (<kbd>N</kbd>), on the **ZOZO's
Contact Solver** tab, listed here in order.

## Backend Communicator

Connect to a solver and watch its status.

```{figure} ../images/tour/backend_communicator.png
:alt: Backend Communicator panel with the Open Profile row, the Connection box set to SSH and its fields, an Advanced box, the Connect and Disconnect buttons, and the Connect button outlined in red
:width: 500px

The panel, with **Connect** outlined.
```

From top to bottom:

| Part | What it holds |
| ---- | ------------- |
| 1. Profile row | **Open Profile** loads a file; then a dropdown and open, clear, reload, and save icons show. See [Connection Profiles](../connections/profiles.md). |
| 2. Connection box | How to reach the solver (below). |
| 3. Status line (`Status:`) | A **Cancel** button shows during connect, server start, upload or build. |
| 4. Error lines | Errors, sometimes with **Force Terminate Process** (below). |
| 5. Other projects | A line naming their server work, with **Stop Other Solvers** for a leftover run (see [Running the Simulation](../workflow/sim/simulating.md)). <!-- [feature] op:solver.kill_other_solvers --> |
| 6. Tool buttons | **Update Stat**, **Show Console**, and **Debug Options** (below). |
| 7. Run information | As available: **Remote Hardware**, a progress bar, **Realtime Statistics** (**Average Statistics** after a run) and **Scene Info**. The bar has **Abort** where the operation can stop. Runs add **Save and Quit** and **Terminate**. <!-- [feature] prop:State.show_scene_info --> |

### Connection Box

The box is collapsible and holds:

- **Type**: **SSH**, **SSH Command**, **Docker**, **Docker over SSH**,
  **Docker over SSH Command**, **Windows Native**, **macOS Native**, or
  **Linux Native**.
- The type's fields. Native types show *Solver path valid* for a good
  **Solver Path**. See [Connections](../connections/index.md).
- Device controls: the **GPU** / **CPU** toggle (**Compute Device**),
  **GPU Backend** and the **GPU** picker. What shows depends on type and builds.
  See {ref}`Choosing the Build <choosing-the-build>` and
  {ref}`Picking a GPU <gpu-picker>`.
- **Project Name**; Docker types add **Docker Port**.
- Collapsed **Advanced**: **Stop Idle Server After (s)** and **Ping Interval
  (s)** ([Idle Server Stop](../connections/index.md#idle-server-stop)).
- **Connect**, **Disconnect**, **Start Server**, **Stop Server
  **, and a next-step hint.

### Force Terminate Process

The button appears beside the error, outside the Connection box, when:

- a native type fails to connect, or
- any type reports a port-in-use or already-running error, or a protocol
  version mismatch.

SSH and Docker types draw it only while connected. On native types it can end any
program on the server port, so read the line under it. See
[Port Already in Use](../connections/index.md#port-already-in-use).

### Tool Buttons

| Button | What it does |
| ------ | ------------ |
| **Update Stat** | Refreshes server status. It needs a connection, a running server, and no other operation but a build. |
| **Show Console** | Opens a **Text Editor** window on *ZOZO's Contact Solver*, scrolled to the newest lines, or scrolls an open one. It logs connection, server and install messages and full failure reports, each stamped `[YYYY-MM-DD HH:MM:SS]`. It keeps **Max Console Lines** lines (see [Console](../troubleshooting.md#console-max-console-lines-and-console-log-export)). |
| **Debug Options** | Unlocks [Debug Tools](#debug-tools). |
| **Open Session Folder** | Appears below after a solver failure (see [Simulation Failed](../troubleshooting.md#status-simulation-failed)). <!-- [feature] op:solver.open_session_folder --> <!-- [feature] msg:SOLVER_OT_OpenSessionFolder.no_session_folder_to_open --> |

## Solver

Buttons:

- **Transfer**, **Update Params** <!-- [feature] op:solver.update_params -->
- [**Check Start Pose**](../workflow/sim/simulating.md#check-start-pose)
- **Run**, **Resume** <!-- [feature] op:solver.resume --> <!-- [feature] op:solver.resume_from -->
- **Fetch All Animation**, **Delete Remote Data** <!-- [feature] op:solver.delete_remote_data -->
- **Bake Animation**, **Bake Single Frame** <!-- [feature] op:object.bake_animation --> <!-- [feature] op:object.bake_single_frame --> <!-- [feature] op:solver.bake_all_animation --> <!-- [feature] op:solver.bake_all_single_frame -->
- **Clear Local Animation**

<!-- [feature] hint:SOLVER_PT_SolverPanel.click_transfer_to_upload_data -->
A line below names the next step, such as *Click "Transfer" to upload data*.
See [Running the Simulation](../workflow/sim/simulating.md) and
[Baking Animation](../workflow/sim/baking.md).

Two always-visible boxes follow:

<!-- [feature] op:solver.clear_all_deformations -->
- **Deformations**: **Re-capture All Deformations** re-records every deforming <!-- [feature] op:solver.recapture_all_deformations -->
  Static collider and animated pin. **Clear All Deformations** deletes all
  recordings, including orphaned ones.
- **Export**: **Export USD** and **Export Alembic (ABC)** write point caches for <!-- [feature] op:solver.export_usd --> <!-- [feature] op:solver.export_alembic --> <!-- [feature] op:solver.jupyter_export -->
  other applications, once every frame is fetched. See
  [Exporting USD and Alembic Caches](../workflow/sim/exporting.md).

<!-- [feature] prop:State.show_jupyter -->
The collapsible **JupyterLab** and **MCP Server** sections are here too; see
[JupyterLab](../workflow/sim/jupyterlab.md) and
[MCP](../integrations/mcp.md).

```{figure} ../images/tour/solver.png
:alt: Solver panel with the Transfer, Update Params, Check Start Pose, Run, Resume, Fetch, Delete, Bake and Clear buttons, the Deformations and Export boxes, and the collapsed JupyterLab and MCP Server boxes
:width: 500px

The Solver panel before connecting.
```

## Scene Configuration

Scene-wide solver inputs:

| Settings | Notes |
| -------- | ----- |
| Profile row | For [scene presets](../workflow/params/scene.md). |
| **Time Scale**, **FPS**, **Starting Frame** | **Take FPS from Scene** and **Take Starting Frame from Scene** use the scene's value. <!-- [feature] prop:State.frame_start --> <!-- [feature] prop:State.use_scene_frame_start --> <!-- [feature] prop:State.frame_rate --> <!-- [feature] prop:State.time_scale --> |
| **Frame Count**, **Step Size**, **Min Newton Steps**, **Air Drag**, **Air Friction** | <!-- [feature] prop:State.step_size --> <!-- [feature] prop:State.min_newton_steps --> <!-- [feature] prop:State.air_friction --> <!-- [feature] prop:State.frame_count --> |
| **World Scaling**, **Gravity (m/s²)** | **Take Unit Scale from Scene** and **Take Gravity from Scene** use the scene's value. <!-- [feature] prop:State.gravity_3d --> <!-- [feature] prop:State.scene_gravity_display --> <!-- [feature] prop:State.world_scaling --> <!-- [feature] prop:State.use_scene_unit_scale --> <!-- [feature] prop:DynParamKeyframe.gravity_value --> |
| **Preview Direction**, **Inactive Momentum Frames** | **Inactive Momentum Frames** needs a Shell group. <!-- [feature] prop:ObjectGroup.preview_velocity --> <!-- [feature] prop:State.preview_gravity_direction --> <!-- [feature] prop:State.preview_wind_direction --> <!-- [feature] prop:State.inactive_momentum_frames --> <!-- [feature] prop:VelocityKeyframe.preview --> |

<!-- [feature] prop:State.show_wind --> <!-- [feature] prop:State.show_save_and_checkpoints --> <!-- [feature] prop:State.show_linear_system_solver -->
Six collapsible boxes follow: **Save and Checkpoints**, **Wind**, **Force
Fields** ([details](../workflow/params/force_fields.md)), **Invisible
Colliders** (walls and spheres), **Linear System Solver**, and **Advanced
Params**.

<!-- [feature] prop:ObjectGroup.show_parameters --> <!-- [feature] prop:State.show_advanced_parameters --> <!-- [feature] prop:State.vertex_air_damp --> <!-- [feature] prop:State.show_dyn_params -->
Six settings can be keyframed: **Gravity**, the **Wind** fields, **Air
Density**, **Air Friction**, **Vertex Air Damping** (in **Advanced Params**)
and **Step Size**. Hover and press <kbd>I</kbd>, or right-click and choose
**Insert Keyframe**. Animatable **Material Params** rows show a keyframe
button. See [Dynamic Parameters](../workflow/params/dynamic.md).

```{figure} ../images/tour/scene_configuration.png
:alt: Scene Configuration panel with the scene fields above collapsed boxes named Save and Checkpoints, Wind, Force Fields, Invisible Colliders, Linear System Solver, and Advanced Params
:width: 500px

The Scene Configuration panel.
```

## Dynamics Groups

<!-- [feature] op:object.delete_all_groups -->
Up to 32 groups, with **Create Group** and **Delete All Groups**. Each group box
has a duplicate button in its header, and:

| Part | What it holds |
| ---- | ------------- |
| Identity | **Name**, type (**Solid**, **Shell**, **Rod**, **Static**, **PDRD**, or **Sand**), and **Overlay Color**. <!-- [feature] prop:ObjectGroup.show_overlay_color --> |
| Object list | **Add Selected Objects** and **Remove Object**. <!-- [feature] op:object.remove_object_from_group --> |
| Actions | **Bake Animation** and **Bake Single Frame** for the selected object, and **Delete Group**. **Static** adds **Capture Deformation** and **Clear Deformation Cache**, for deforming colliders. <!-- [feature] op:object.delete_group --> <!-- [feature] op:object.capture_pin_deformation --> <!-- [feature] op:object.capture_static_deformation --> |
| Collapsible sections | **Pins** (**Transform** on Static, **Pins & Motion** on PDRD), **Stats**, and **Material Params**. Pin operations are **Move By**, **Spin**, **Scale**, and **Torque**. <!-- [feature] prop:ObjectGroup.show_stats --> <!-- [feature] prop:ObjectGroup.show_pin --> |

See [Object Groups](../workflow/scene/object_groups.md),
[Pins and Operations](../workflow/constraints/pins.md), and
[Material Parameters](../workflow/params/material.md).

```{figure} ../images/tour/dynamics_groups.png
:alt: Dynamics Groups panel with the Create Group button and a grayed-out Delete All Groups button
:width: 500px

The empty Dynamics Groups panel.
```

<!-- [feature] msg:OBJECT_OT_ConvertToParticleMesh.active_object_must_be_a_solid -->
<!-- [feature] prop:OBJECT_OT_ConvertToParticleMesh.grain_radius -->
A **Sand** group simulates grain centers. Its **Convert To Solid Particle
Mesh** button fills the active solid mesh with grains and discards the faces.
You set **Grain Radius** in the dialog. It is then fixed and shown grayed out.
See [Sand-Specific](../workflow/params/material.md#sand-specific).

## Fluid Simulator

Air that pushes the objects and is pushed by them. A list of simulators,
and the settings and emitters of the selected one. A group picks its simulator in
its **Material Params**. Collapsed by default.

See [Fluid Simulator](../workflow/params/fluid_simulator.md).

## Snap and Merge

Moves one object next to another; **Transfer** then stitches them. Collapsed by
default.

<!-- [feature] prop:State.snap_object_a --> <!-- [feature] prop:State.snap_object_b --> <!-- [feature] prop:MergePairItem.object_a --> <!-- [feature] prop:MergePairItem.object_b -->
<!-- [feature] op:object.snap_to_vertices -->
In **Snap To Nearby Vertices**, pick **Object A (moves)** and **Object B
(target)**, then press **Snap A to B**.

- **Snap A to B** moves A (or B, if A is a Static collider), undeformed, until a
  small contact gap remains.
- **Merge Pairs** lists pairs, with **Re-snap**, **Remove**, and a stitch <!-- [feature] op:object.remove_merge_pair --> <!-- [feature] op:object.resnap_merge_pair --> <!-- [feature] op:object.remove_collision_window --> <!-- [feature] op:object.remove_intersection_allowance_object --> <!-- [feature] op:object.remove_pin_vertex_group --> <!-- [feature] op:scene.remove_save_checkpoint --> <!-- [feature] op:object.remove_velocity_keyframe -->
  stiffness field where applicable.
- **Post Snap Exactly** shows every pair joined after a fetch. <!-- [feature] prop:State.post_snap_exactly -->

See [Snap and Merge](../workflow/constraints/snap_merge.md).

```{figure} ../images/snap_merge/panel.png
:alt: Snap and Merge panel with PatchA as Object A, PatchB as Object B, the Snap A to B button and the Post Snap Exactly checkbox
:width: 500px

The Snap and Merge panel.
```

## Mesh Repair

Collapsed by default.

- **Mesh Cleaning** scans selected meshes for rejected geometry and offers safe
  repairs:
  - **Merge by Distance**, **Remove Loose Vertices**, **Dissolve Degenerate** <!-- [feature] op:object.merge_by_distance --> <!-- [feature] op:object.remove_loose_vertices --> <!-- [feature] op:object.dissolve_degenerate -->
  - **Delete Duplicate Faces**, **Triangulate**, **Recalculate Outside** <!-- [feature] op:object.delete_duplicate_faces --> <!-- [feature] op:object.triangulate_for_solver --> <!-- [feature] op:object.recalc_normals_outside -->

  The first three change vertex count, so they confirm and offer to
  clear caches.
- **Symmetric Triangulate** fans each face so symmetric meshes fold <!-- [feature] op:object.symmetric_triangulate -->
  symmetrically. It adds a vertex per face without asking.
- **Intersection Correction** separates overlapping **Solid** and **PDRD**
  objects, so **Transfer** accepts them.
- **Resolve All Intersections** also reshapes intersecting **Shell** cloth. <!-- [feature] op:object.resolve_all_intersections -->

See [Mesh Cleaning](../workflow/scene/mesh_cleaning.md).

```{figure} ../images/tour/mesh_repair.png
:alt: Mesh Repair panel with the Mesh Cleaning, Symmetric Triangulate, Intersection Correction and Resolve All Intersections boxes
:width: 500px

The Mesh Repair panel before a scan.
```

## Examples

<!-- [feature] op:examples.refresh -->
Collapsed by default. Builds [Gallery](../gallery.md#scenes-built-by-a-python-script)
example scenes, with no download. Pick one by name from the menu; a sentence
below describes it. **Refresh Examples**
reads the scripts again. While they are read the first time, the panel says
*Reading the example scripts...*. <!-- [feature] hint:EXAMPLES_PT_Examples.reading_the_example_scripts -->
With none found, the panel says *No example scripts found*. <!-- [feature] hint:EXAMPLES_PT_Examples.no_example_scripts_found -->

```{figure} ../images/tour/examples.png
:alt: Examples panel with House of cards selected, its description, the Parameters box with one field per setting, the Target buttons New Scene and Current Scene, the Setup buttons Panels and Node Graph, and the Populate button
:width: 500px

**House of cards** selected.
```

### Settings

- **Parameters** shows the script's settings and defaults. **Reset to
  Defaults** restores them. An unticked checkbox lets the script choose. <!-- [feature] op:examples.reset_params -->
- **Target**: <!-- [feature] prop:EXAMPLES_PG_State.target --> <!-- [feature] prop:MaterialMapItem.target_value -->
  - **New Scene** (default): builds in a new scene; the current one is
    unchanged.
  - **Current Scene**: [resets](../integrations/python_api.md#reset) its add-on
    setup, then builds there.
- **Setup**: <!-- [feature] prop:EXAMPLES_PG_State.setup -->
  - **Panels** (default): edit the setup in the sidebar.
  - **Node Graph**: a [node graph](../workflow/node_editor.md) describes the setup and manages it.
### Populate

- **Populate** confirms, then builds. Same-named objects and meshes are <!-- [feature] op:examples.populate -->
  replaced in every scene, so the dialog offers **Save As...**.
- The dialog says the example is then built into this scene. <!-- [feature] hint:EXAMPLES_OT_Populate.the_example_is_then_built_into -->
  - A file never saved reads *This file has never been saved.* <!-- [feature] hint:EXAMPLES_OT_Populate.this_file_has_never_been_saved -->
  - Unsaved edits read *This file has unsaved changes.* <!-- [feature] hint:EXAMPLES_OT_Populate.this_file_has_unsaved_changes -->

  Both add *Save the file first to keep a copy of it as it is now.* <!-- [feature] hint:EXAMPLES_OT_Populate.save_the_file_first_to_keep -->

```{figure} ../images/tour/examples_populate.png
:alt: Populate confirmation dialog that names the new scene, warns that objects and meshes with the example's names are replaced in every scene, says whether the file is saved, and offers Save As, Populate and Cancel
:width: 500px

The **Populate** confirmation.
```
<!-- [feature] hint:EXAMPLES_OT_Populate.objects_and_meshes_with_the_example -->

- Before building, values are refused with a reason if out of range, unbuildable, or over the
  example's vertex or curve point limit.
- **Populate** is grayed out during a bake, deformation capture, scene encode,
  **Render Animation**, **Resolve Intersections**, or frame application. <!-- [feature] op:object.resolve_intersections --> <!-- [feature] op:debug.render_animation -->
- Nothing runs. Then connect, **Transfer**, **Run**, and **Fetch All
  Animation**.

<!-- [feature] tool:list_examples -->
Over MCP, `list_examples` returns examples with parameters and limits.
`populate_example` builds one, taking `target` (default `"NEW"`) and
`parameters`, without confirmation.

## Visualization

<!-- [feature] prop:State.hide_pins --> <!-- [feature] prop:State.hide_overlay_colors --> <!-- [feature] prop:State.hide_snaps -->
Viewport-only checkboxes, in a collapsed panel: **Hide all pins**, **Hide all
directional arrows**, **Hide all overlaid colors**, **Hide all snaps**, **Hide
all pin operations**.

```{figure} ../images/tour/visualization.png
:alt: Visualization panel with the checkboxes Hide all pins, Hide all directional arrows, Hide all overlaid colors, Hide all snaps and Hide all pin operations
:width: 500px

The Visualization panel.
```

### Viewport Overlays

The add-on draws these in the 3D viewport. The checkboxes above hide them.

| Overlay | What it shows | Switch |
| --- | --- | --- |
| Pins | A dot on each vertex of a pin vertex group. | **Hide all pins**. <!-- [feature] overlay:pins --> |
| Rods | The overlay of each rod object. | No checkbox. <!-- [feature] overlay:rods --> |
| Snaps | Yellow points on snap and merge vertices, with dashed lines between each pair. | **Hide all snaps**. <!-- [feature] overlay:snaps --> |
| Direction previews | An arrow for gravity and one for wind, labeled with the strength. | **Preview Direction** on each; **Hide all directional arrows**. <!-- [feature] overlay:direction_previews --> |
| Pin operations | The spin circle and the move-by and scale trajectories of a pin. Static ops with **Show Overlay** draw too. PDRD hinge axles draw even when this is hidden. | **Hide all pin operations**. <!-- [feature] overlay:operation_overlays --> |
| Invisible colliders | A wall as a blue grid with a normal arrow and dashed outlines, or a sphere, for each invisible collider. | **Preview** on each collider. <!-- [feature] overlay:invisible_collider_previews --> |
| Violations | The geometry the solver reported as violating a constraint. | Shown while the solver reports them. <!-- [feature] overlay:violation_highlights --> |
| Exempted intersections | The pairs **Allow Existing Intersections** let through. Drawn only on the frame the simulation starts from. | Go to the start frame. <!-- [feature] overlay:allow_existing_intersections --> |
| Initial velocity arrows | An arrow per object with an initial velocity, and glyphs for **Lock Translation** and **Lock Rotation**. | **Hide all directional arrows**. <!-- [feature] overlay:per_object_initial_velocity_arrows --> |
| Force field arrows | The arrows of a force field. | **Visualize** on the force field; **Hide all directional arrows**. <!-- [feature] overlay:force_field_arrows --> |
| Labels | Text beside direction previews, pin operations and velocity arrows. | Follows the overlay it labels. <!-- [feature] overlay:labels --> |

## Object Statistics

```{figure} ../images/tour/object_statistics.png
:alt: The Object Statistics panel showing the Object menu and the measured rows for the selected object on the current frame.
:width: 500px

Object Statistics after a fetched run.
```

<!-- [feature] prop:SCENE_OT_SelectStatisticsObject.object_uuid --> <!-- [feature] prop:ObjectGroup.velocity_object_selection --> <!-- [feature] prop:ObjectGroup.collision_window_object_selection --> <!-- [feature] prop:ObjectGroup.tet_object_selection --> <!-- [feature] prop:ObjectGroup.pdrd_hinge_object_selection --> <!-- [feature] prop:ObjectGroup.lock_translation_object_selection --> <!-- [feature] prop:ObjectGroup.bend_ref_object_selection --> <!-- [feature] prop:ObjectGroup.rest_shape_object_selection -->
Collapsed by default. Shows solver measurements for the current frame. The
**Object** menu lists objects in active groups, including Static colliders.

| Rows | Contents |
| ---- | -------- |
| **Frame**, **Time (s)** | Playhead frame and simulated time. | <!-- [feature] prop:FetchedFrameItem.value --> <!-- [feature] prop:CheckpointFrameItem.frame --> <!-- [feature] prop:SaveCheckpointFrameItem.frame --> <!-- [feature] prop:DynParamKeyframe.frame --> <!-- [feature] prop:InvisibleColliderKeyframe.frame --> <!-- [feature] prop:VelocityKeyframe.frame --> <!-- [feature] prop:MaterialMapSample.frame -->
| **Location (m)**, **Velocity (m/s)**, **Acceleration (m/s²)**, **Angular Velocity (rad/s)**, **Angular Axis** | Vectors, on every object. |
| **Volume (m³)**, **Surface Area (m²)**, **Rod Length (m)** | As geometry allows (solid or closed shell, faces, rod), each with percent of the first frame. |
| **Speed (m/s)**, **Acceleration Magnitude (m/s²)**, **Angular Speed (rad/s)** | Scalars. | <!-- [feature] prop:VelocityKeyframe.speed -->
| **Contact Count** | Last in the list. |

**Export CSV** writes one chosen value for every fetched frame to a `.csv` file. An object without
data reads *Statistics unavailable; rerun the simulation*. See
[Reading Per-Frame Statistics](../workflow/sim/simulating.md#reading-per-frame-statistics).

## Debug Tools

**Debug Options** on Backend Communicator reveals:

- Shell Calls, Data Transfer Tests, Options, Console Log Export
- GitHub Repo on Remote / Local, UUID Migration, Render
- Add-on Local Debug Server

See
[Debug Options](../troubleshooting.md#debug-options).

```{figure} ../images/tour/debug_options.png
:alt: Backend Communicator panel with Debug Options toggled on, Debug Options checkbox highlighted and the debug section expanded below
:width: 500px

**Debug Options** on, with the debug section below.
```
