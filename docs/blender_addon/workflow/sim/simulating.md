# 🚀 Running the Simulation

Run a set-up scene from the **Solver** panel: **Transfer** → **Run** → **Fetch
All Animation**.

**Backend Communicator**, directly above, holds the status line, **Terminate**,
**Save and Quit**, **Abort** and most progress bars.

## The Solver Panel

The **Solver** panel is in the add-on tab of the 3D viewport sidebar (`N`).

```{figure} ../../images/simulating/solver_connected.png
:alt: Solver panel right after the server starts, with only Transfer and Check Start Pose enabled and the notice Click "Transfer" to upload data
:width: 500px

Right after the server comes up, only **Transfer** and **Check Start Pose** are
enabled.
```

Top to bottom: [the buttons](#the-buttons), notices, and a bake or capture
progress bar with **Abort**. Then come the **Deformations**, **Export**,
[JupyterLab](jupyterlab.md) and [MCP Server](../../integrations/mcp.md) boxes.

The notices are:

| Notice | What it means |
| ------ | ------------- |
| *cbor2 is missing; Transfer and Run cannot encode* | The `cbor2` package that encodes the scene is not installed. Install it from **Backend Communicator**. Drawn at the top of the button box. |
| *Click "Transfer" to upload data* | The solver host holds no scene yet. |
| *Clear local animation before running* | Fetched animation in the scene is the only thing keeping **Run** grayed out. Press **Clear Local Animation**. |
| *N frames unfetched. Press "Fetch All Animation".* | The solver host has more frames than the scene. |
| *Data path: ... does not exist.* | The fetched animation folder is missing, usually after renaming or copying the `.blend`. **Missing files (N):** lists the files. A button such as **Migrate data/project/ → data/project_baked/** appears when the old folder can be copied; see [Baking Animation](baking.md). |
| *Cannot list the data folder: ...* | The data folder exists but cannot be read (for example, permissions). The line gives the system's reason. |
| *Stale cache on 'Cube' (not in any group)* | A duplicate of a simulated object kept its `ContactSolverCache` modifier, or a curve still plays a solve after **Delete Group**. **Remove Stale Cache** deletes the modifiers and keeps their cache files. A curve's own cache file goes with its playback. |
| *No dynamics to simulate* | No active dynamic group holds an object, so **Transfer** is grayed out. Drawn below the button box. | <!-- [feature] hint:SOLVER_PT_SolverPanel.no_dynamics_to_simulate -->

## The Buttons

The **Solver** panel buttons, grouped by what they act on.

### Upload and Run

| Button | What it does | Enabled when |
| ------ | ------------ | ------------ |
| **Transfer** | Uploads geometry and parameters and builds the remote project, ending at *Ready to Run*. It removes simulated frames and saved states from the solver host, so **Resume** has nothing to offer. Still-valid cached results (such as tetrahedralization) are kept; **Delete Remote Data** removes them. | The server is running, nothing else is in progress, and an active dynamic group holds an object. |
| **Update Params** | Uploads only the parameters, then rebuilds. Simulated frames and saved states are kept. | After a **Transfer**, while no solve is running. |
| **Run** | Checks the scene against the last upload, refuses if geometry or parameters differ, then starts the solve. | Status is *Ready to Run*, *Resumable* or *Simulation Failed*, no solve or bake runs, and the scene holds no fetched animation (else **Clear Local Animation**). |
| **Resume** | Opens a picker of saved states and continues from the chosen one, without upload or rebuild. See [Resuming a Run](#resuming-a-run). | Status is *Resumable* or *Simulation Failed*, a saved state exists, and no fetched frames are still being applied. |
| **Fetch All Animation** | Downloads missing frames and applies them to the simulated objects. See [How Animation Plays Back](#how-animation-plays-back). | The solver host has simulated frames, and no solve or bake is running. |

### Results and Cleanup

| Button | What it does | Enabled when |
| ------ | ------------ | ------------ |
| **Clear Local Animation** | Removes fetched animation (`ContactSolverCache` modifiers and cache files), forgets fetched frames, and sets the playhead to the **Starting Frame**. Captured pin animation and the solver host are untouched. | The scene holds fetched animation and nothing is running. |
| **Delete Remote Data** | Wipes the project data on the solver host, cached results included. The next step is **Transfer**. | The solver host holds a project and nothing is running. |
| **Bake Animation** | Converts fetched animation to shape keys (meshes) or control-point keyframes (rods). See [Baking Animation](baking.md). | The scene holds fetched animation, and no solve or bake is running. |
| **Bake Single Frame** | Writes the current pose into the geometry and sets the playhead to the **Starting Frame**, without keyframes. See [Baking Animation](baking.md). | The scene holds fetched animation, and no solve or bake is running. |

### Deformations and Export

| Button | What it does | Enabled when |
| ------ | ------------ | ------------ |
| **Re-capture All Deformations** | Re-records every deforming **Static** collider, then every animated pin, with a progress bar and **Abort**. See [Static Objects](../scene/static_objects.md). | Something can be captured, and no capture or bake is running. |
| **Clear All Deformations** | Deletes every captured deformation, including those of deleted or ungrouped objects. In an unsaved file it spares captures that other sessions left in the temp folder. | A recording exists, and no capture or bake is running. |
| **Export USD**, **Export Alembic (ABC)** | Write fetched animation to a point cache. See [Exporting USD and Alembic Caches](exporting.md). | A simulated mesh is in the view layer, and no solve, bake or capture is running. |

A capture, **Render Animation** or **Resolve Intersections** also grays **Update
Params**, **Run**, **Resume**, **Fetch All Animation** and the bake
buttons.

### Buttons on Backend Communicator

These act on transfers, fetches and solves.

| Button | What it does | Drawn when |
| ------ | ------------ | ---------- |
| **Terminate** | Stops the solve at once, writing no state. Simulated frames stay on the solver host for fetching. Status becomes *Resumable* if a saved state exists, else *Ready to Run*. | A solve is running, or a refusal says an ended run's solver is still exiting. |
| **Stop Other Solvers** | After confirmation, stops solvers that are not this project's (left by a quit Blender session, or started outside the add-on). Until they end, the server starts no run beside them, nor acts for this project while tracking another's run. This project's run is never stopped. | The server reports such solvers. *Other solvers running on the server* shows the count, and the row under it names known projects. The count updates within a few seconds. |
| **Save and Quit** | Makes the running solve write a state and stop. Status becomes *Resumable*, and **Resume** lists the state. | A solve is running. |
| **Abort** | Interrupts the current transfer or fetch, not a running solve. | Data is being sent, received or fetched, under the progress bar. |
| **Cancel** | Interrupts the current transfer, like **Abort**. | Data is being sent or the scene is building, under the status line. |
| **Cancel** | Stops scene preparation at its next slice; nothing is sent. | The add-on is preparing the scene for **Transfer**, **Update Params**, **Run** or **Resume**, under that progress bar. |

**Terminate** and **Save and Quit** neither disconnect nor stop the server. **Stop
Server** stops the server.

```{figure} ../../images/simulating/solver_state_machine.svg
:alt: State diagram of the Solver panel showing which buttons are enabled in each state from Waiting for Data to fetched animation
:width: 820px

Enabled buttons along one run: blue is forward flow, purple dashed is loops and
recovery. **Complete** means nothing fetched yet; streamed frames change this
(see [Run](#run)).
```

### Status Bar Reports

Blender's status bar reports:

| Action | Report |
| ------ | ------ |
| **Fetch All Animation** | *Animation data fetch finished.* |
| **Delete Remote Data** | *Remote data deleted successfully.* | <!-- [feature] msg:DEBUG_OT_TransferWithoutBuild.remote_data_deleted_successfully --> <!-- [feature] msg:SOLVER_OT_DeleteRemoteData.remote_data_deleted_successfully -->
| **Save and Quit** | *Save and Quit requested.* | <!-- [feature] msg:SOLVER_OT_SaveAndQuit.save_and_quit_requested -->
| **Remove Stale Cache** | *Removed stale cache from Cube.*, naming each object, or *No stale caches to remove.* | <!-- [feature] msg:SOLVER_OT_RemoveStaleCaches.removed_stale_cache_from -->
| **Re-capture All Deformations** | *Re-captured deformation for 2 object(s), 1 pin(s)*, naming only captured parts. Otherwise *Re-capture aborted* (after **Abort**), *No deformations to capture*, *Nothing to capture*, or *Re-capture failed:* with the reason. |
| **Clear All Deformations** | *Cleared deformation cache for 2 object(s), 1 pin(s), 1 orphaned cache(s)*, naming only what was cleared. | <!-- [feature] msg:OBJECT_OT_ClearStaticDeformation.cleared_deformation_cache_for --> <!-- [feature] msg:SOLVER_OT_ClearAllDeformations.cleared_deformation_cache_for -->
| **Migrate data/old/ → data/new/** | *Migrated N modifier path(s); data/old/ copied to data/new/* (*moved* with **Keep Copy** off). *Target already exists and is non-empty, resolve manually:* with the path, if `data/new/` holds files. *Migration failed:* with the reason, if copying or moving fails. | <!-- [feature] msg:SOLVER_OT_MigratePC2Folder.target_already_exists_and_is_non --> <!-- [feature] msg:SOLVER_OT_MigratePC2Folder.migrated_modifier_path_s_data_to -->

## Visual Feedback During Each Stage

The status line reads, for example, *Status: Ready to Run*. This page names the
state alone.

### Status Line States

While these apply, other text replaces the state name:

- A working button's text: *Uploading scene...* (**Transfer**), *Updating
  parameters...* (**Update Params**), *Deleting Remote Data...*
  (**Delete Remote Data**). **Data Send** and **Data Receive** under **Debug
  Options** show *Uploading Test Data...* and *Downloading Test Data...*.
- During a build, the solver host's progress text, also on the progress bar.
  Examples: *Preparing build...*, *Loading scene data...*, *Building scene:
  assembling tetrahedra...*.
- During a solve, *Simulation Running, frame N/M* (*Saving, frame N/M* while
  writing a state). N and M are solver frame indices starting at 0. Frame N
  plays at **Starting Frame** plus N, and M is one less than **Total Frames**.

Otherwise, the line reads one of these states:

#### Connection and Server

| State | What it means | What to do |
| ----- | ------------- | ---------- |
| *Disconnected* | No connection is open. | Press **Connect**. |
| *Connecting...* | **Connect** is opening the connection. | Wait, or press **Cancel**. |
| *Waiting for Server Start...* | Connected, but the server is not running. | Press **Start Server**. |
| *Server Launching...* | Waiting up to 16 seconds for the server to answer. | Wait, or press **Cancel**. |
| *Stopping Server...* | **Stop Server** or **Force Terminate Process** is ending the server. | Wait. |
| *Protocol Version Mismatch* | Add-on and server speak different protocol versions. | See [Troubleshooting](../../troubleshooting.md#status-protocol-version-mismatch). |

#### Upload and Build

| State | What it means | What to do |
| ----- | ------------- | ---------- |
| *Waiting for Data* | The server holds no scene. | Press **Transfer**. |
| *Waiting for Build* | The uploaded scene has no successful build: after **Transfer without Build** (**JupyterLab** box) or a refused build ([Transfer](#transfer)). **Run** and **Resume** are grayed out. | Press **Build** in the **JupyterLab** box, or **Transfer** again. |
| *Building Scene...* | The solver host is building the scene; the line shows its progress. | Wait, or press **Cancel**. |
| *Ready to Run* | The scene is built. | Press **Run**. |
| *Server Busy with Another Project* | The server is building or running the project named below. **Transfer**, **Run** and **Resume** are grayed out. | Wait. For a run an earlier session left, press **Stop Other Solvers**. |

#### Solving

| State | What it means | What to do |
| ----- | ------------- | ---------- |
| *Resumable* | The scene is built and saved states exist. | Press **Resume**, or **Run** to start over. |
| *Loading Solver...* | **Run** or **Resume** is loading the solver program. | Wait. |
| *Initializing...* | The solver is setting up the scene before the first step. | Wait. |
| *Simulation Running...* | The solver is stepping; the line reads *Simulation Running, frame N/M*. | See [Run](#run). |
| *Saving In Progress...* | **Save and Quit** is writing the state before stopping. | Wait for *Resumable*. |
| *Simulation Failed* | The last run or build failed. Reads *Simulation Failed (Resumable)* while a saved state exists. | See [Recovery Scenarios](#recovery-scenarios), or [Transfer](#transfer) for a failed build. |

#### Fetching and Other Work

| State | What it means | What to do |
| ----- | ------------- | ---------- |
| *Fetching Animation...*, *Applying Downloaded Animation...* | **Fetch All Animation** is downloading, then applying, frames. | See [Fetch](#fetch). |
| *Data Receiving...* | A download with no text of its own. **Data Receive** (**Debug Options**), the panel's one such download, shows *Downloading Test Data...*. | Wait, or press **Abort**. |
| *Aborting...* | **Abort**, **Cancel** or **Terminate** is stopping the work or solve. | Wait. |
| *Executing Command...* | **Execute Shell Command on Remote** (**Debug Options**) is running. **Exec Command via Server** there shows *Communicating with Server...* instead. | Wait. |
| *Unknown Status* | Fallback name; no known condition leads to it. | Report it with the **Show Console** lines. |

### Check Start Pose

<!-- [feature] op:solver.check_start_pose --> <!-- [feature] tool:check_start_pose --> <!-- [feature] api:_Solver.check_start_pose -->
**Check Start Pose**, below **Transfer**, looks for what the build would refuse
in the first frame. It needs no connection and changes nothing in the scene. Go
to the **Starting Frame** first; on another frame it refuses.

#### What It Counts

| Finding | What it is |
| ------- | ---------- |
| **crossing** | Crossing triangles, of one object or of two, and a rod segment going through a triangle. |
| **too close** | Triangles or rod segments nearer than their two [Contact Offsets](../params/material.md) allow (none with the default offset of 0). A rod segment no longer than the rod's own Contact Offset is listed here too. |
| **off the pattern** | Shell triangles with an edge under half or over twice its length in the flat pattern, Strain Limit or not. |
| **over the Strain Limit** | Shell triangles over it, for a rest shape taken from a [flat pattern](../params/material.md#rest-shape-per-object). With [Ease In](../params/material.md#strain-limit) on, only those too far over it to ease in. |
| **squeezed** | A note (below). Patches of cloth cut from a flat pattern that start narrower than 95 % of it, over at least 8 connected triangles. The group's **Shrink** counts as part of the pattern. Under a Shrink map the squeeze is not checked. |
| **refused** pieces | A welded seam on cloth whose rest shape is animated. Turn the weld off, or set **Rest Shape** to **Starting Pose**. |
| **refused** seams | Welded stitches whose two vertices start more than a quarter of a triangle edge apart. Match the two sides, or turn **Weld** off. |
| **blocked** stitches | A layer lies across the way from one end to the other: the way is pierced, or passes closer than the two **Contact Offsets**. The layer is one of the two stitched pieces, or is held still by a pin or a collider. Such a stitch cannot close. |

Two lengths are refused whatever lies around them:

- A contact gap too small for the **Step Size** to solve, a moving collider's
  included. The smallest triangle of a mesh can force the gap that low.
- An edge shorter than the **Contact Offsets** of its two ends.

#### Notes

A note does not stop the report from being clean.

- A **squeezed** patch is only a note, since a gather or an eased cap is meant.
- A free third piece in a stitch's way can move aside. It is named.
- A shell that is sewn to nothing, while others of its group are sewn, is named
  too. A pin counts as a join. A scarf may lie loose.

#### Selecting and Fixing

<!-- [feature] op:solver.select_start_finding --> <!-- [feature] msg:_select_found.is_not_a_mesh_in_view -->
**Select What Was Found** selects such stitches or such a piece.

<!-- [feature] op:solver.select_squeezed -->
**Select Squeezed Patch** selects a squeezed patch in its mesh.

Move the pieces apart, or closer to their cut size, and check again.

#### Viewport Marks

<!-- [feature] overlay:what_check_start_pose_found -->
The viewport marks what it found, on the start frame, with a count for each:

| Finding | Color |
| ------- | ----- |
| Crossing | Red |
| Too close | Orange |
| Off the pattern | Purple |
| Over the Strain Limit | Yellow |

Go to the start frame first: the check reads the scene as it stands and never
moves the timeline. The button frames a mark when none is on screen. The marks go
with the next check, an edit or move of a checked object, fetched frames, or
opening a file. The panel lists the objects and triangles.

```{figure} ../../images/simulating/start_pose_marks.png
:alt: Viewport with two crossing sheets and the faulty triangles marked red with a count
:width: 640px

Two sheets that cross, after **Check Start Pose**.
```

#### What Is and Is Not Checked

Like the build, the check leaves out:

- pairs that an intersection allowance or **Allow Rest Proximity** covers;
- closeness to a **Static** object that never moves (only crossings count).

By object type:

| Object | How it is checked |
| ------ | ----------------- |
| Rigid (**PDRD**) bodies | Against cloth, the figure and each other as shells are. Two triangles of one rigid body may cross, since they never move against each other, but not lie inside their Contact Offsets. |
| **Rod** groups (mesh edges, curves, **Hair Curves**) | Checked too. Two segments of one rod can be too close. A rod keeps no distance from a **Static** object that never moves; only going through it counts. |
| **Solid** with **TetGen** | In full. TetGen keeps the mesh as the surface of the tetrahedra. It needs a closed mesh, and the Solid must hold no pin. It adds no surface detail, so the Solid is simulated at the mesh's own resolution. |
| **Solid** with **fTetWild** (default) | Each build makes a new surface, so the check cannot know it. It reports what it finds on the mesh and names the Solid as not fully checked. |

It does not check sand or invisible colliders, nor a Contact Offset or Strain
Limit map. A scene holding one of these is **not fully checked**, and the report
names it. The build has the last word.

#### From MCP or Python

`check_start_pose` returns:

- `clean`: true only when nothing was found and nothing was left out;
- the rows `crossing`, `too_close`, `off_pattern` and `over_strain`;
- `not_checked`, which names what was left out.

### Transfer

A progress bar on **Backend Communicator** shows these stages:

1. *Encoding scene geometry...*
2. *Encoding parameters...*
3. *Uploading scene...*, with the transfer rate on the status line.
4. *Building Scene...*, with the solver host's progress text.
5. *Ready to Run*.

```{figure} ../../images/simulating/solver_ready.png
:alt: Solver panel after a successful Transfer, with Transfer, Update Params, Check Start Pose, Run and Delete Remote Data enabled
:width: 500px

After **Transfer**: *Ready to Run*.
```

If a stage fails, an error line appears under the status line. The panel stays in
the pre-transfer state, so fix the problem and **Transfer** again. For example:

> Objects missing UUID: Cloth. Run UUID Migration first.

Some errors offer repair buttons; see
[Transfer, run, fetch](../../troubleshooting.md#transfer-run-fetch).

**When the build fails on the solver host.** The build can refuse the scene, for
example when two objects overlap in the first frame. Then:

- The status reads *Simulation Failed*.
- Blender's status bar reports *Build failed:* and the error's first line.
- That line also appears under the status line as *Remote: ...*.
- The full report, with traceback, is in **Show Console**; `server.log` on the
  solver host has the server's side.

**Update Stat** or reconnecting can then show *Waiting for Build*. Fix the scene
and **Transfer** again, or use **Update Params** after parameter edits.

**Transfer**, **Update Params** and **Build** report in the status bar:

- *Build completed successfully.* when the scene is ready. <!-- [feature] msg:report_build_outcome.build_completed_successfully -->
- *Build failed: ...* as above.
- *Build ended without a result: ...* plus the status text, for other stops such
  as a lost connection or stopped server. No built scene exists. <!-- [feature] msg:report_build_outcome.build_ended_without_a_result -->

### Run

1. A progress bar reads *Checking scene geometry...*, *Checking parameters...*
   and *Starting solver...*. If the scene differs from the last upload, the run
   stops with a message from
   [Mesh Topology Changed Warning](#mesh-topology-changed-warning).
2. While solving, the status line and progress bar read *Simulation Running,
   frame N/M*. **Save and Quit** and **Terminate** appear under the bar.
3. [Realtime Statistics](#realtime-and-average-statistics) and **Scene Info**
   update live.
4. Each status update shows the newest frame in the viewport, and once more when
   the run ends. Other frames stay on the solver host.
5. At the end, status returns to *Ready to Run*, or *Resumable* if a saved state
   exists. **Realtime Statistics** becomes **Average Statistics**, and *N frames
   unfetched. Press "Fetch All Animation".* appears. Fetch, bake and **Clear
   Local Animation** are enabled; **Run** stays grayed out until you clear.

```{figure} ../../images/simulating/solver_running.png
:alt: Solver panel during a simulation, with every button in the main block grayed out except Check Start Pose
:width: 500px

During a solve, the main and **Export** buttons are grayed out, except **Check
Start Pose**. **JupyterLab** and **MCP Server** stay available.
```

### Fetch

1. After the solve ends, press **Fetch All Animation**. The status reads
   *Fetching Animation...* with the rate (such as `12.30 MB/s`). Frames already
   in the scene are skipped.
2. It then reads *Applying Downloaded Animation...* while meshes update.
3. It returns to *Ready to Run* (or *Resumable*), goes to the scene's
   **Start**, and starts playback.

A run's live frames and **Fetch All Animation** never change the scene's
**Start**, and only raise its **End**, to the last fetched frame. The frames
stay where the **Starting Frame** puts them:

- A **Start** before the **Starting Frame** plays the starting pose until the
  simulation begins.
- A later **Start** skips the first frames of the simulation.
- Past the last frame the animation holds its final pose.

While a run is live, the playhead follows the newest frame, also one outside
your **Start** to **End**.

```{figure} ../../images/simulating/solver_fetched.png
:alt: Solver panel after a fetch, with Transfer, Update Params, Check Start Pose, Fetch All Animation, Delete Remote Data, the bake buttons and Clear Local Animation enabled, Run grayed out, and the notice Clear local animation before running
:width: 500px

After the fetch, **Run** waits for **Clear Local Animation**, and **Resume** for
*Resumable*.
```

### Aborting a Transfer or Fetch

**Cancel** and **Abort** stop a transfer, fetch, build or scene preparation. To
stop a solve, use **Terminate**. An aborted fetch discards downloaded but
unapplied frames; **Fetch All Animation** resumes from the first missing frame.

## Realtime and Average Statistics

**Realtime Statistics** (during a solve) and **Average Statistics** (after) are
collapsible boxes on **Backend Communicator**. Times read as `ms`, `s` or `m`.
Counts from 1000 use `k`, `M` or `B`. Ratios and `stretch` read as percentages.

| Row | Meaning | Realtime | Average |
| --- | ------- | -------- | ------- |
| `frame` | Timeline frame of the newest simulated frame. | Shown. | Not shown. |
| `time-per-frame` | Wall-clock time per frame. | Latest frame. | All frames. |
| `time-per-step` | Wall-clock time per solver step. | Latest step. | All steps. |
| `matrix-assembly` | Time to assemble the system matrix per Newton iteration. | Latest step average. | All iterations. |
| `num-contact` | Number of contacts. | Latest step's Newton average. | Peak: `num-contact (max)`. |
| `dyn-consumed` | Share of reserved contact-data memory in use. | Latest value. | Peak: `dyn-consumed (max)`. |
| `newton-steps` | Newton iterations (nonlinear solve rounds) per step. | Latest step. | Per step, two decimals. |
| `pcg-iter` | Linear solver (preconditioned conjugate gradient) iterations per Newton iteration. | Latest step average. | All iterations. |
| `pcg-linsolve` | Linear solve time per Newton iteration. | Latest step average. | All iterations. |
| `line-search` | Time of the line search (how far vertices can move without collision or strain-limit violation) per Newton iteration. | Latest step average. | All iterations. |
| `toi` | Fraction of the search direction the line search allowed; 100% is the full step. | Latest step average. | All iterations. |
| `toi-advanced` | Fraction of the target step size advanced. | Latest step. | All steps. |
| `stretch` | Largest shell and rod stretch, 100 × (ratio − 1). Drawn only for a positive ratio. | Latest step. | From the average per-step values. |
| `GPU Util`, `VRAM Usage`, `CPU Usage`, `RAM Usage` | Solver host usage. | When reported. | Not shown. |

Realtime rows read `N/A` until logged. **Average Statistics** omits rows
without data, and stays while the run's logs are on the solver host.

**Scene Info** appears only while a built scene is on the solver host:

| Row | What it shows |
| --- | ------------- |
| **Vertices**, **Triangles**, **Tetrahedra**, **Rod Edges** | Element counts. **Rod Edges** appears only with rods. |
| **Dynamic Objects**, **Static Objects** | Objects in non-**Static** groups, and in **Static** groups. |
| **Shared Shells**, **Shared Solids**, and so on | Per group type, when objects share an identical mesh (sent once). Each number, such as `(3,2)`, counts one shared mesh's objects. |
| **Total Frames** | Frames in the run (**Frame Count**). |
| **FPS** | Solver frame rate, including **Time Scale**. |
| **Simulated Frames** | Frames on the solver host. |
| **Last Saved** | Frame of the latest saved state, or `None`. |

**Last Saved**, **Resume** picker rows and the `frame` row are Blender timeline
frames, as used by **Save Checkpoints**. A checkpoint at frame 150 lists as Frame
150, whatever the **Starting Frame**.

## Update Params vs Transfer

Send what changed (see [The Buttons](#the-buttons) for what each removes):

### Edits That Need Transfer

| Edit | What to press |
| ---- | ------------- |
| Mesh topology change (add or remove vertices, edges, faces) | **Transfer** |
| Add an object to a group or remove it | **Transfer** |
| Change a group's type (for example Shell → Solid) | **Transfer** |
| Move, rotate or scale an assigned object (it becomes the new rest pose) | **Transfer** |
| Add a pin vertex group, or change which vertices a pin holds | **Transfer** |
| Edit a **Static** collider's operations, or re-capture its deformation | **Transfer** |

### Edits That Need Only an Update

| Edit | What to press |
| ---- | ------------- |
| Edit an existing pin's operations (Move By / Spin / Scale / Torque), **Duration** or **Pull** | **Update Params** |
| Change material parameters (density, stiffness, friction, ...) | **Update Params** |
| Change scene parameters (gravity, wind, air, step size, ...) | **Update Params** |
| Edit dynamic-parameter keyframes | **Update Params** |
| Add, remove or keyframe an invisible collider | **Update Params** |
| Add, remove or edit a merge pair (a snap also moves an object, which needs **Transfer**) | **Update Params** |
| Load a scene profile or material profile | **Update Params** |
| Toggle an overlay (a pin's eye, preview arrows) | Nothing; viewport only |

With frames or checkpoints saved, **Update Params** refuses an edit
that changes which objects are solved. The first operation on a fully pinned
object is one. Press **Transfer** instead.

If you press the wrong one, **Run** and **Resume** refuse and name the right one.
*Update Params* in their messages means **Update Params**.

If `pcg-iter` is high, try another **Preconditioner**: **Schwarz** or
**Multigrid**, instead of the default **Block Jacobi**. See
[Preconditioner](../params/scene.md#preconditioner).

## Mesh Topology Changed Warning

**Run**, **Resume** and **Fetch All Animation** can report:

```text
Mesh topology changed since last transfer (groups differing: SHELL_<group ID>).
Re-transfer to sync.
```

The names are group identifiers (type plus ID), not **Dynamics Groups** names.
The warning does not block the action. It appears after any of these changes
since the last **Transfer**:

- A group's vertex, polygon, edge or object count.
- A pin vertex group added or resized.
- A **Static** collider's captured deformation.

Press **Transfer** before running or fetching.

**Run** and **Resume** also refuse a scene that differs from the last upload:

| Change | **Run** says | **Resume** says |
| ------ | ------------ | --------------- |
| Geometry | *Geometry has changed since the last transfer. Click "Transfer" to re-upload before running.* | *Geometry has changed; resume is not possible. Click "Transfer" and "Run" for a fresh simulation.* |
| Parameters | *Parameters have changed since the last transfer. Click "Update Params" before running.* | *Parameters have changed since the last transfer. Click "Update Params" before resuming.* |

A file saved before its **Transfer** and reopened has no record of it. If its
geometry differs from the server's, **Run** says *This file has not transferred
what the server holds. Click "Transfer" before running.*

**Run** shows a warning sign once an object was edited, moved, added or taken out
since the last **Transfer**. Its tooltip names the object. <!-- [feature] prop:State.transfer_edits_json --> <!-- [feature] prop:State.pending_transfer_edits_json -->
An edit of a modifier, a keyframe or a material gives no sign; **Run** finds it when pressed.

A material edit triggers no topology warning, but still stops **Run** until
**Update Params**.

## How Animation Plays Back

After **Fetch All Animation**, scrubbing the timeline plays the result. Vertex
data is stored in `data/<blend_basename>/` next to the `.blend`. Meshes read it
through a `ContactSolverCache` modifier (in **Modifier Properties**); rods have their control points updated
each frame.

```{figure} ../../images/simulating/pc2_modifier.png
:alt: Blender Properties editor on the Modifier tab showing the ContactSolverCache modifier with Format PC2 and a File Path inside the data folder next to the .blend
:width: 500px

Deleting this modifier or its file removes the animation. To keep it as regular
animation, see [Baking Animation](baking.md).
```

:::{tip}
Save the `.blend` after fetching. Before the first save, cache files are in the
system temporary folder. Saving moves them into the `data` folder.
:::

## Reading Per-Frame Statistics

**Fetch All Animation** also downloads statistics per frame and object. The
**Object Statistics** panel (last in the sidebar, collapsed) shows them for the
playhead frame.

1. Open **Object Statistics**.
2. Choose from the **Object** menu, which lists included objects of active
   groups.
3. Scrub the timeline.

```{figure} ../../images/simulating/statistics.png
:alt: Object Statistics panel for the object Cloth at frame 8, listing time, location, velocity, acceleration, surface area and contact count, above the Export CSV menu
:width: 500px

**Object Statistics** at the last fetched frame.
```

The panel shows vectors in Blender's axes, which are Z up. An object at
`(0, 0, 1)` reads `[0, 0, 1]`. **Export CSV**, the MCP tools and Jupyter give
the solver's axes instead, which are Y up. There `X` is Blender's X, `Y` is
Blender's Z (height) and `Z` is minus Blender's Y. The same object reads
`[0, 1, 0]`.

Rows start with **Frame** and **Time (s)** (solver time):

| Row | Shown for |
| --- | --------- |
| **Location (m)**, **Velocity (m/s)**, **Speed (m/s)**, **Acceleration (m/s²)**, **Acceleration Magnitude (m/s²)**, **Angular Velocity (rad/s)**, **Angular Speed (rad/s)**, **Angular Axis** | Every object, **Static** included. Vectors read `[x, y, z]`. |
| **Surface Area (m²)** | An object with faces, and a **Sand** group. |
| **Volume (m³)** | An object built from tets or closed by its surface, and a **Sand** group. |
| **Rod Length (m)** | A rod. |
| **Contact Count** | Every object if recorded, else `N/A`. Large counts read as `12K` or `1.5M`. |

**Surface Area**, **Volume** and **Rod Length** add a percentage of the first
frame's value. `102%` area means 2 percent stretch.

- An unfetched frame reads `N/A`, and **Export CSV** is grayed out. <!-- [feature] prop:SOLVER_OT_ExportStatisticsCSV.channel -->
- **Clear Local Animation** deletes statistics. The panel reads *Statistics
  unavailable; rerun the simulation*, without **Export CSV**. **Run** and fetch
  again.

<!-- [feature] op:solver.export_statistics_csv -->
**Export CSV** opens a menu of the object's values. Pick one, then **Export
Statistics CSV** in the file browser. The default file is `<object>_<value>.csv`
(such as `Cloth_speed.csv`):

| Column | What is in it |
| ------ | ------------- |
| `frame` | Timeline frame (solver index plus **Starting Frame**). |
| `time_s` | Solver time in seconds. |
| `value` | The value. A vector is one `[x,y,z]` cell. Unmeasured frames are empty. |

Only fetched frames are written. Results:

- Success: *Exported statistics to* plus the path.
- Failure: *CSV export failed:* plus the reason (unwritable file or unreadable
  statistics).
- The panel reads *No dynamics objects* when no object is included in an active
  group. An unreadable statistics file shows its reason with an error icon.

### From MCP

After **Fetch All Animation**, MCP clients read statistics with three tools:

- `list_statistics_objects`: objects, their channels, a channel catalog with
  labels and units, and `start_frame`. All frame numbers count against it. <!-- [feature] tool:list_statistics_objects -->
- `get_object_statistics(object_name, frame)`: every channel at one Blender
  frame. Unwritten frames are refused. <!-- [feature] tool:get_object_statistics -->
- `get_object_statistics_series(object_name, channel, frame_start, frame_end)`:
  samples of `frame`, `time_s` and `value`. The bounds are optional, inclusive
  Blender frames. An unmeasured channel is refused, listing measured ones. <!-- [feature] tool:get_object_statistics_series -->

`object_name` is the name, or the listed UUID if the object left the scene.
Without statistics, tools refuse with *Statistics unavailable; rerun the
simulation*.

<!-- [feature] msg:SOLVER_OT_ExportStatisticsCSV.name_the_statistics_value_to_export -->
`export_statistics_csv(object_name, value, filepath)` writes the **Export CSV**
file. `value` is a menu value such as `SPEED`, `SURFACE_AREA` or
`CONTACT_COUNT`. `VELOCITY` is one value here, not three channels. `filepath`
ends in `.csv`, in an existing folder; existing files are overwritten.

Vector channels are per component (`LOCATION_X`, `LOCATION_Y`, `LOCATION_Z`).
Stretch channels are ratios to the first frame (`1.02` is `102%`). All ids are
under *Under the hood* below.

## Disconnecting While a Simulation Runs

The solve runs on the solver host. It continues after **Disconnect** or quitting
Blender. A workstation reboot spares it only when another machine is the solver
host. To collect it, see
[Recovery Scenarios](#recovery-scenarios).

If another program holds the server's port, see
[Port Already in Use](../../connections/index.md#port-already-in-use).

## Sessions and Recovery

Each **Connect** starts a session with its own ID, and saving the `.blend` while
connected stores it. After a reconnect, the Console (**Show Console**) logs
`Reconcile: previous session`. This is informational: nothing is blocked, and it
does not mean the animation is from another run.

If the solver host's project looks wrong (for example, other frame counts in
**Scene Info**), connect to the original host. Or **Transfer** to replace the
project with your scene.

## Auto-Save and Graceful Shutdown

**Resume** needs a saved state (a "saved checkpoint"). These write one:

- **Auto Save**, **Save Checkpoints** and **Save State on Finish** in the **Save
  and Checkpoints** box of **Scene Configuration**. See
  [Save and Checkpoints](../params/scene.md#save-and-checkpoints). A **Keep
  Saved States** value above 0 keeps only that many auto-saved states.
- **Save and Quit**, which also stops the solve.

**Terminate** writes no state.

## Resuming a Run

1. Press **Resume**. While frames are still being applied, it is grayed out,
   with the tooltip *The solver is fetching or applying frames; wait for it to
   finish*.
2. Before any picker opens, the add-on compares the scene with the last upload
   and refuses a changed one
   ([messages](#mesh-topology-changed-warning)):
   - Changed **geometry**: **Transfer**, then **Run**.
   - Changed **parameters** only: **Update Params** keeps saved
     states, then **Resume**.
   - A [Lock Translation](../params/material.md#lock-translation-and-lock-rotation)
     added or changed since the states were saved is refused.
3. The picker, *Resume from saved checkpoint:*, lists *Frame N* rows (Blender
   frames, as in **Last Saved**), latest preselected. With none, it reads *No
   saved checkpoints available.* Confirming without a selection reports *Select a
   checkpoint frame to resume from.* <!-- [feature] hint:SOLVER_OT_ResumeFrom.no_saved_checkpoints_available -->
4. Confirm. Earlier frames are kept; later frames are overwritten. The chosen
   state may be the last frame. A warning then says no frame is left. Raise
   **Frame Count** and press **Update Params** to go further.

## Recovery Scenarios

| What happened | What the solver host has | What to do next |
| ------------- | ------------------------ | --------------- |
| Blender closed or network lost mid-run; the solve continued. | Everything simulated so far. | Reopen the `.blend` and **Connect**. Wait for *Ready to Run* or *Resumable*, then **Fetch All Animation**. |
| You pressed **Terminate**. | Simulated frames and any saved states. | **Resume** from a saved state, or **Clear Local Animation** (if enabled) and **Run** to start over. |
| The run failed (non-converging frame or solver error). | Frames up to the failure, and any saved states. | **Resume** from an earlier state to get past the trouble spot, or fix the scene and **Run**. See [Status: "Simulation Failed"](../../troubleshooting.md#status-simulation-failed) for the crash report, **Show Console** and **Open Session Folder**. |
| The solver crashed (segfault, out of memory) or the host rebooted. | Saved states (if **Auto Save** was on) and written frames. | Reconnect, and **Start Server** if asked. **Resume** from a saved state, else **Run** again. |

## MCP Tools

A tool refuses, with the reason, when its button is grayed out. Long tools
return once started; see
[Tool Calls and Long-Running Tools](../../integrations/mcp.md#tool-calls-and-long-running-tools).

| In the sidebar | MCP tool | Then |
| -------------- | -------- | ---- |
| **Transfer** | `transfer_data` | Poll `get_remote_status` until the build has ended. |
| **Update Params** | `update_params` | Poll `get_remote_status`. |
| **Run** | `run_simulation` | Poll `get_remote_status`. |
| **Resume** | `resume_simulation` (the latest saved state), or `resume_simulation_from(frame)` with a frame from `list_checkpoint_frames` | Poll `get_remote_status`. | <!-- [feature] tool:list_checkpoint_frames -->
| **Fetch All Animation** | `fetch_animation` | `get_fetch_status` lists the frames that arrived and how the fetch ended. |
| **Clear Local Animation** | `clear_local_animation` | |
| **Delete Remote Data** | `delete_remote_data` | Poll `get_remote_status`. |
| **Terminate**, **Save and Quit** | `terminate_simulation`, `save_and_quit_simulation` | Poll `get_remote_status`. |
| **Stop Other Solvers** | `kill_other_solvers` | `get_remote_status` counts what is left as `other_solvers`. |
| **Abort**, **Cancel** (transfer, fetch, build or scene preparation) | `abort_operation` | Poll `get_remote_status`. |
| **Update Stat**, the status line, statistics and **Scene Info** | `update_remote_status`, `get_remote_status` | |
| The panel's missing-file, migration and stale-cache notices | `get_cache_status`, then `migrate_pc2_cache` or `remove_stale_caches` | |
| **Re-capture All Deformations**, **Clear All Deformations** | `recapture_all_deformations`, `clear_all_deformations` | `get_modal_job_status` follows a re-capture. |

See also [Baking](baking.md), [Exporting](exporting.md#python--mcp-api),
[JupyterLab](jupyterlab.md#python--mcp) and [statistics](#from-mcp).

## Blender Python API

This import is for the **User Default** repository; otherwise see
[Import](../../integrations/python_api.md#import).

These calls return at once, and the job then runs on Blender's event loop. A
call made before the previous job ends is refused. So chain them from a timer:

```python
import bpy
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

# Needs a running server and no fetched animation.
def core_loop():
    solver.transfer_data()
    while not bpy.ops.solver.run.poll():
        yield
    solver.run_simulation()
    while (bpy.ops.solver.terminate.poll()
           or not bpy.ops.solver.fetch_remote_data.poll()):
        yield
    solver.fetch_animation()

steps = core_loop()
bpy.app.timers.register(lambda: None if next(steps, "end") == "end" else 0.5)
```

A refused build or run leaves this timer waiting; read **Show Console**.

The other calls, each made once the previous job has ended:

```python
# Iterate on parameters without resending geometry.
solver.param.step_size = 0.002
solver.update_params()

# Continue from the latest saved state, or from a chosen frame.
solver.resume_simulation()
solver.resume_simulation_from(frame=40)

# Stop a running solve, one way or the other. Each is refused when its
# button is not shown.
solver.save_and_quit_simulation()   # write a state, then stop
solver.terminate_simulation()       # stop at once, no state written
solver.kill_other_solvers()         # stop solvers that are not this project's

# Clean up.
solver.clear_local_animation()
solver.delete_remote_data()
```

`resume_simulation_from` takes a frame from the **Resume** picker or MCP's
`list_checkpoint_frames`. The calls other than
`solver.param` are
[operator dispatch](../../integrations/python_api.md#fallback-raw-operator-dispatch).

:::{admonition} Under the hood
:class: toggle

**Operator names**

| Button | `bl_idname` |
| ------ | ----------- |
| Transfer | `solver.transfer` |
| Run | `solver.run` |
| Resume | `solver.resume_from` |
| Update Params | `solver.update_params` |
| Fetch All Animation | `solver.fetch_remote_data` |
| Clear Local Animation | `solver.clear_animation` |
| Delete Remote Data | `solver.delete_remote_data` |
| Remove Stale Cache | `solver.remove_stale_caches` |
| Re-capture All Deformations | `solver.recapture_all_deformations` |
| Clear All Deformations | `solver.clear_all_deformations` |
| Export USD | `solver.export_usd` |
| Export Alembic (ABC) | `solver.export_alembic` |
| Terminate | `solver.terminate` |
| Save and Quit | `solver.save_quit` |
| Abort | `ssh.abort` |

Other `solver.*` methods forward to `bpy.ops.zozo_contact_solver.<name>`, so
the Python names above are MCP handler names. `resume_simulation` runs `solver.resume`
(latest state). The **Resume** button runs `solver.resume_from`, which asks for a
frame.

**Statistics channel ids**

The MCP statistics tools accept these channel ids:

```text
LOCATION_X LOCATION_Y LOCATION_Z VOLUME SURFACE_AREA AREA_STRETCH ROD_LENGTH
LENGTH_STRETCH VELOCITY_X VELOCITY_Y VELOCITY_Z SPEED ACCELERATION_X
ACCELERATION_Y ACCELERATION_Z ACCELERATION_MAGNITUDE ANGULAR_VELOCITY_X
ANGULAR_VELOCITY_Y ANGULAR_VELOCITY_Z ANGULAR_SPEED ANGULAR_AXIS_X
ANGULAR_AXIS_Y ANGULAR_AXIS_Z VOLUME_STRETCH CONTACT_COUNT
```

**Mesh hash**

The per-group topology hash covers vertex, polygon, edge and object counts, pin
vertex groups and sizes, and captured static-deformation digests. Transforms and
material edits do not change it.

**Files on disk**

- `<blend_dir>/data/<blend_basename>/`: one `<object-uuid>.pc2` per simulated
  object, plus `statistics_manifest.cbor` and one `.stats` file per object.
  Saving the `.blend` moves them there.
- Solver host, under `session/`: per-frame `vert_N.bin` files and
  object-to-vertex maps. A fetch builds the local `.pc2` files from them.

**`ContactSolverCache` entry**

- The mesh modifier points at the object's `.pc2`, with `frame_start` at the
  **Starting Frame** (default 1).
- It sits in the **first modifier slot**, deforming the rest mesh first.
- If the object's deformers fed the solver (**Static** collider, or Armature or
  Lattice on a dynamic object), it goes after them. It stays before the first
  topology-changing modifier.
- Curves are updated directly and need no entry.
- Hair Curves get a Geometry Nodes **ContactSolverCache** before the first
  curve-generating modifier; see [Playback](../scene/hair_curves.md#playback).

**Session ID**

A 12-character hexadecimal string. Saving the `.blend` stores it on the scene.
`Reconcile` compares the saved ID with the new one.
:::
