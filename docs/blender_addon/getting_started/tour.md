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

1. **Profile row.** **Open Profile** loads a file; then a dropdown and open,
   clear, reload, and save icons show. See
   [Connection Profiles](../connections/profiles.md).
2. **Connection box** (collapsible):
   - **Type**: **SSH**, **SSH Command**, **Docker**, **Docker over SSH**,
     **Docker over SSH Command**, **Windows Native**, **macOS Native**, or
     **Linux Native**.
   - The type's fields. Native types show *Solver path valid* for a good
     **Solver Path**. See [Connections](../connections/index.md).
   - Device controls (below).
   - **Project Name**; Docker types add **Docker Port**.
   - Collapsed **Advanced**: **Stop Idle Server After (s)** and **Ping Interval
     (s)** ([Idle Server Stop](../connections/index.md#idle-server-stop)).
   - **Connect**, **Disconnect**, **Start Server on Remote**, **Stop Server on
     Remote**, and a next-step hint.
3. **Status line** (`Status:`). A **Cancel** button shows during connect,
   server start, upload or build.
4. **Error lines.** A **Force Terminate Process** button appears beside the
   error when:
   - a native type fails to connect, or
   - any type reports a port-in-use or already-running error, or a protocol
     version mismatch.

   It sits outside the Connection box. SSH and Docker types draw it only while
   connected. On native types it can end any program on the server port, so
   read the line under it. See
   [Port Already in Use](../connections/index.md#port-already-in-use).
5. A line naming other projects' server work, with **Stop Other Solvers** for a
   leftover run (see [Running the Simulation](../workflow/sim/simulating.md)).
6. **Update Stat**, **Show Console**, and **Debug Options**.
   - **Update Stat** refreshes server status. It needs a connection, a running
     server, and no other operation but a build.
   - **Show Console** opens a **Text Editor** window on *ZOZO's Contact Solver*,
     scrolled to the newest lines, or scrolls an open one. It logs connection,
     server and install messages and full failure reports, each stamped `[YYYY-MM-DD HH:MM:SS]`. It keeps **Max
     Console Lines** lines (see
     [Console](../troubleshooting.md#console-max-console-lines-and-console-log-export)).
   - **Debug Options** unlocks [Debug Tools](#debug-tools).
   - After a solver failure, **Open Session Folder** appears below (see
     [Simulation Failed](../troubleshooting.md#status-simulation-failed)).
7. As available: **Remote Hardware**, a progress bar, **Realtime Statistics**
   (**Average Statistics** after a run) and **Scene Info**. The bar has
   **Abort** where the operation can stop. Runs add **Save and Quit** and **Terminate**.

The device controls are the **GPU** / **CPU** toggle (**Compute Device**),
**GPU Backend** and the **GPU** picker. What shows depends on type and builds.
See {ref}`Choosing the Build <choosing-the-build>` and
{ref}`Picking a GPU <gpu-picker>`.

## Solver

Buttons:

- **Transfer**, **Update Params on Remote**
- **Run**, **Resume**
- **Fetch All Animation**, **Delete Remote Data**
- **Bake Animation**, **Bake Single Frame**
- **Clear Local Animation**

A line below names the next step, such as *Click "Transfer" to upload data*.
See [Running the Simulation](../workflow/sim/simulating.md) and
[Baking Animation](../workflow/sim/baking.md).

Two always-visible boxes follow:

- **Deformations**: **Re-capture All Deformations** re-records every deforming
  Static collider and animated pin. **Clear All Deformations** deletes all
  recordings, including orphaned ones.
- **Export**: **Export USD** and **Export Alembic (ABC)** write point caches for
  other applications, once every frame is fetched. See
  [Exporting USD and Alembic Caches](../workflow/sim/exporting.md).

The collapsible **JupyterLab** and **MCP Server** sections are here too; see
[JupyterLab](../workflow/sim/jupyterlab.md) and
[MCP](../integrations/mcp.md).

```{figure} ../images/tour/solver.png
:alt: Solver panel with the Transfer, Update Params on Remote, Run, Resume, Fetch, Delete, Bake and Clear buttons, the Deformations and Export boxes, and the collapsed JupyterLab and MCP Server boxes
:width: 500px

The Solver panel before connecting.
```

## Scene Configuration

Scene-wide solver inputs:

- A profile row for [scene presets](../workflow/params/scene.md).
- **Time Scale**, and toggles that use the scene's value: **Take FPS from
  Scene** (**FPS**), **Take Starting Frame from Scene** (**Starting Frame**).
- **Frame Count**, **Step Size**, **Min Newton Steps**, **Air Density
  (kg/m³)**, and **Air Friction**.
- **Take Unit Scale from Scene** (**World Scaling**) and **Take Gravity from
  Scene** (**Gravity (m/s²)**).
- **Preview Direction**, and **Inactive Momentum Frames** (needs a Shell
  group).

Six collapsible boxes follow: **Save and Checkpoints**, **Wind**, **Force
Fields** ([details](../workflow/params/force_fields.md)), **Invisible
Colliders** (walls and spheres), **Linear System Solver**, and **Advanced
Params**.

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

Up to 32 groups, with **Create Group** and **Delete All Groups**. Each group box
has a duplicate button in its header, and:

- **Name**, type (**Solid**, **Shell**, **Rod**, **Static**, **PDRD**, or
  **Sand**), and **Overlay Color**.
- Object list, with **Add Selected Objects** and **Remove Object**.
- **Bake Animation** and **Bake Single Frame** for the selected object, and
  **Delete Group**. **Static** adds **Capture Deformation** and **Clear
  Deformation Cache**, for deforming colliders.
- Collapsible **Pins** (**Transform** on Static, **Pins & Motion** on PDRD),
  **Stats**, and **Material Params**. Pin operations are **Move By**, **Spin**,
  **Scale**, and **Torque**.

See [Object Groups](../workflow/scene/object_groups.md),
[Pins and Operations](../workflow/constraints/pins.md), and
[Material Parameters](../workflow/params/material.md).

```{figure} ../images/tour/dynamics_groups.png
:alt: Dynamics Groups panel with the Create Group button and a grayed-out Delete All Groups button
:width: 500px

The empty Dynamics Groups panel.
```

A **Sand** group simulates grain centers. Its **Convert To Solid Particle
Mesh** button fills the active solid mesh with grains and discards the faces.
You set **Grain Radius** in the dialog. It is then fixed and shown grayed out.
See [Sand-Specific](../workflow/params/material.md#sand-specific).

## Snap and Merge

Moves one object next to another; **Transfer** then stitches them. Collapsed by
default.

In **Snap To Nearby Vertices**, pick **Object A (moves)** and **Object B
(target)**, then press **Snap A to B**.

- **Snap A to B** moves A (or B, if A is a Static collider), undeformed, until a
  small contact gap remains.
- **Merge Pairs** lists pairs, with **Re-snap**, **Remove**, and a stitch
  stiffness field where applicable.
- **Post Snap Exactly** applies to all pairs.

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
  - **Merge by Distance**, **Remove Loose Vertices**, **Dissolve Degenerate**
  - **Delete Duplicate Faces**, **Triangulate**, **Recalculate Outside**

  The first three change vertex count, so they confirm and offer to
  clear caches.
- **Symmetric Triangulate** fans each face so symmetric meshes fold
  symmetrically. It adds a vertex per face without asking.
- **Intersection Correction** separates overlapping **Solid** and **PDRD**
  objects, so **Transfer** accepts them.
- **Resolve All Intersections** also reshapes intersecting **Shell** cloth.

See [Mesh Cleaning](../workflow/scene/mesh_cleaning.md).

```{figure} ../images/tour/mesh_repair.png
:alt: Mesh Repair panel with the Mesh Cleaning, Symmetric Triangulate, Intersection Correction and Resolve All Intersections boxes
:width: 500px

The Mesh Repair panel before a scan.
```

## Examples

Collapsed by default. Builds [Gallery](../gallery.md#scenes-built-by-a-python-script)
example scenes, with no download. Pick one by name from the menu; a sentence
below describes it. **Refresh Examples**
reads the scripts again.

```{figure} ../images/tour/examples.png
:alt: Examples panel with House of cards selected, its description, the Parameters box with one field per setting, the Target buttons New Scene and Current Scene, and the Populate button
:width: 500px

**House of cards** selected.
```

- **Parameters** shows the script's settings and defaults. **Reset to
  Defaults** restores them. An unticked checkbox lets the script choose.
- **Target**:
  - **New Scene** (default): builds in a new scene; the current one is
    unchanged.
  - **Current Scene**: [resets](../integrations/python_api.md#reset) its add-on
    setup, then builds there.
- **Populate** confirms, then builds. Same-named objects and meshes are
  replaced in every scene, so the dialog offers **Save As...**.

```{figure} ../images/tour/examples_populate.png
:alt: Populate confirmation dialog that names the new scene, warns that objects and meshes with the example's names are replaced in every scene, says whether the file is saved, and offers Save As, Populate and Cancel
:width: 500px

The **Populate** confirmation.
```

- Before building, values are refused with a reason if out of range, unbuildable, or over the
  example's vertex or curve point limit.
- **Populate** is grayed out during a bake, deformation capture, scene encode,
  **Render Animation**, **Resolve Intersections**, or frame application.
- Nothing runs. Then connect, **Transfer**, **Run**, and **Fetch All
  Animation**.

Over MCP, `list_examples` returns examples with parameters and limits.
`populate_example` builds one, taking `target` (default `"NEW"`) and
`parameters`, without confirmation.

## Visualization

Viewport-only checkboxes, in a collapsed panel: **Hide all pins**, **Hide all
directional arrows**, **Hide all overlaid colors**, **Hide all snaps**, **Hide
all pin operations**.

```{figure} ../images/tour/visualization.png
:alt: Visualization panel with the checkboxes Hide all pins, Hide all directional arrows, Hide all overlaid colors, Hide all snaps and Hide all pin operations
:width: 500px

The Visualization panel.
```

## Object Statistics

```{figure} ../images/tour/object_statistics.png
:alt: The Object Statistics panel showing the Object menu and the measured rows for the selected object on the current frame.
:width: 500px

Object Statistics after a fetched run.
```

Collapsed by default. Shows solver measurements for the current frame. The
**Object** menu lists objects in active groups, including Static colliders.

| Rows | Contents |
| ---- | -------- |
| **Frame**, **Time (s)** | Playhead frame and simulated time. |
| **Location (m)**, **Velocity (m/s)**, **Acceleration (m/s²)**, **Angular Velocity (rad/s)**, **Angular Axis** | Vectors, on every object. |
| **Volume (m³)**, **Surface Area (m²)**, **Rod Length (m)** | As geometry allows (solid or closed shell, faces, rod), each with percent of the first frame. |
| **Speed (m/s)**, **Acceleration Magnitude (m/s²)**, **Angular Speed (rad/s)** | Scalars. |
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
