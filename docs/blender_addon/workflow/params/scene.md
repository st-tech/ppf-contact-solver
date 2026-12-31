# 🌐 Scene Parameters

The **Scene Configuration** panel holds whole-simulation settings. Save them as a
[scene profile](#scene-profiles) to reuse them.

## Scene Configuration Panel

Press `N` in the 3D viewport and open the **ZOZO's Contact Solver** tab. **Scene
Configuration** is the third panel, below **Backend Communicator** and
**Solver**.

```{figure} ../../images/scene_params/panel_overview.png
:alt: Scene Configuration panel in its default state, top to bottom. An Open Profile row with a Save icon; a Take FPS from Scene box holding FPS and Time Scale; a Take Starting Frame from Scene box holding Starting Frame; Frame Count, Step Size, and Min Newton Steps; a Real Air box holding Air Drag and Air Friction; a Take Unit Scale from Scene box holding World Scaling; a Take Gravity from Scene box holding Gravity; Preview Direction and Inactive Momentum Frames; then the collapsed box headers Save and Checkpoints, Wind, Force Fields, Invisible Colliders, Linear System Solver and Advanced Params
:width: 500px

Default layout of the **Scene Configuration** panel. Top-down: the
profile row, the basic settings, and the collapsible box headers. A row
that does not apply to the scene's contents, such as **Inactive Momentum
Frames** in a scene without a **Shell** group, is grayed out.
```

From top to bottom:

- The [profile row](#scene-profiles).
- **Take FPS from Scene** (**FPS**, **Time Scale**) and **Take Starting Frame
  from Scene** (**Starting Frame**) boxes.
- The [Basic](#basic) settings.
- Six collapsible boxes, closed by default:

| Box | Contents |
|---|---|
| **Save and Checkpoints** | [Resumable states](#save-and-checkpoints). |
| **Wind** | [Direction and strength](#wind). |
| **Force Fields** | Field objects, sampling, script, **Visualize** (see [Force Fields](force_fields.md)). |
| **Invisible Colliders** | Walls and spheres ([Invisible Colliders](../constraints/colliders.md)). |
| **Linear System Solver** | [PCG solve settings](#linear-system-solver). |
| **Advanced Params** | [Damping, contact, and friction options](#advanced-params). |

**Step Size**, **Air Drag**, **Air Friction**, **Gravity**, wind, and **Vertex
Air Damping** can be [keyframed](dynamic.md) on their sliders. <!-- [feature] prop:DynParamKeyframe.scalar_value -->

## Scene Profiles

A **scene profile** saves scene settings under a name in a `.toml` file, which
holds any number of entries. The top row works like
[Connection Profiles](../../connections/profiles.md).

| State        | What the row shows                                          |
| ------------ | ----------------------------------------------------------- |
| No file open | An **Open Profile** button and the **Save Scene Profile** icon. |
| File open    | A **Profile** dropdown, followed by four icon buttons.      |

The `.blend` remembers the file location. If the file is moved or deleted,
**Open Profile** returns.

Hover over an icon to read its name.

| Icon            | Button                    | Effect                                                                                                         |
| --------------- | ------------------------- | -------------------------------------------------------------------------------------------------------------- |
| Folder          | **Open Scene Profile**    | Pick a `.toml` file. Entries are sorted by name; the first is applied.                                         | <!-- [feature] op:scene.open_scene_profile -->
| X               | **Clear Scene Profile**   | Stop using the file. Settings keep their values.                                                               |
| Circular arrows | **Reload Scene Profile**  | Re-read the file and apply the selected entry again.                                                           | <!-- [feature] op:scene.reload_scene_profile -->
| Floppy disk     | **Save Scene Profile**    | Overwrite the selected entry. With no file open, ask for a file and **Entry Name**.                            |

Choosing an entry applies it at once. An entry that cannot be applied (such as a
wrong value type) changes nothing. The dropdown keeps the last one, and the
reason shows in red and in the status bar.

### Saving a Profile

1. Set up the scene.
2. If a **Profile** dropdown shows, click **Clear Scene Profile**.
3. Click the **Save Scene Profile** icon.
4. Choose or type the `.toml` file (suggested `scene_profile.toml`). Choose an
   existing file to add an entry. Set **Entry Name** in the file browser's
   options (default `Default`; an existing name is replaced). Confirm.
5. The status bar reports `Saved to '<Entry Name>'`.

With a file open, the icon overwrites the selected entry at once, keeping other
entries. Saving rewrites the whole file, removing comments and formatting, so
back up hand-edited files. Unparseable files are refused and left unchanged.

### What a Profile Holds

A profile stores, under property names (**Gravity** as `gravity`):

- the [Basic](#basic), [Wind](#wind),
  [Linear System Solver](#linear-system-solver), and
  [Advanced Params](#advanced-params) settings;
- **Auto Save**, **Auto Save Interval**, **Keep Saved States**, **Save State on
  Finish**, [Post Snap Exactly](../constraints/snap_merge.md#post-snap-exactly); <!-- [feature] prop:State.show_auto_save --> <!-- [feature] prop:State.auto_save --> <!-- [feature] prop:State.auto_save_interval --> <!-- [feature] prop:State.keep_states -->
- invisible colliders;
- [fluid simulators](fluid_simulator.md) and their settings, without the emitters.

It does not store:

- **World Scaling**, **Take Unit Scale from Scene**, and `fix_xz` (scene-unit
  sizes), or the **Save Checkpoints** list;
- **Preview Direction** toggles and box open states;
- **Force Fields** settings;
- slider keyframes (they stay in the `.blend`);
- object groups, pins, or merge pairs. Groups use
  [material profiles](material.md#material-profiles), pin operations their own
  profiles, merge pairs the `.blend` only.

Applying an entry changes only the settings it names. Its colliders replace the
scene's; an entry with none keeps the current ones. See
[stored collider properties](../constraints/colliders.md#saving-with-a-scene-profile).
The same goes for its fluid simulators. One that the scene has under the same name
keeps its emitters and its groups.

An entry looks like this. Edit settings in the panel rather than the file:

```toml
[Default]
step_size = 0.01
min_newton_steps = 1
air_density = 0.001
real_air = false
real_air_density = 1.2
real_air_drag = 1.2
real_air_low_speed = 0.65
real_air_friction = 0.03
air_friction = 0.2
gravity = [0.0, 0.0, -9.8]
use_scene_gravity = false
frame_count = 180
frame_start = 1
use_scene_frame_start = false
frame_rate = 60
use_scene_fps = false
time_scale = 1.0
inactive_momentum_frames = 0
wind_direction = [0.0, 0.0, 0.0]
wind_strength = 0.0
vertex_air_damp = 0.0
auto_save = false
auto_save_interval = 10
line_search_max_t = 1.25
constraint_ghat = 0.001
cg_max_iter = 10000
cg_tol = 0.001
precond = "BLOCK_JACOBI"
schwarz_levels = "LEVEL_2"
include_face_mass = false
disable_contact = false
friction_mode = "MIN"
keep_states = 0
save_state_on_finish = false
post_snap_exactly = true

[[Default.colliders]]
collider_type = "SPHERE"
name = "Floor Bowl"
position = [0.0, 0.0, 0.0]
contact_gap = 0.001
friction = 0.0
thickness = 1.0
enable_active_duration = false
active_duration = 60
radius = 0.98
hemisphere = true
invert = true

[[Default.colliders.keyframes]]
frame = 1
```

## Basic

| UI label                           | Python property             | Default       | Description                                                                                                                     |
| ---------------------------------- | --------------------------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| **Take FPS from Scene**            | `use_scene_fps`             | `False`       | Use Blender's frame rate instead of **FPS**. Shows **FPS (from Scene)**.                                                        |
| **FPS**                            | `frame_rate`                | 60            | Simulation frame rate (time per frame). Minimum 1, soft max 240.                                                                |
| **Time Scale**                     | `time_scale`                | 1.0           | Animation speed in simulated time; `0.5` is half speed. Range 0.01 – 10. Cost grows as 1 / **Time Scale**.                      |
| **Take Starting Frame from Scene** | `use_scene_frame_start`     | `False`       | Use the scene's start frame. Shows **Starting Frame (from Scene)**.                                                             |
| **Starting Frame**                 | `frame_start`               | 1             | Blender frame of the first output; simulated time zero. Minimum 0.                                                              |
| **Frame Count**                    | `frame_count`               | 180           | Simulation length in frames. Minimum 10.                                                                                        |
| **Step Size**                      | `step_size`                 | 0.01          | Sub-step Δt in seconds, range 0.001 – 0.02. **Transfer** refuses a keyframed value above 0.02.                                  |
| **Min Newton Steps**               | `min_newton_steps`          | 1             | Minimum Newton iterations per step. A step whose pose has settled may end sooner. Range 1 – 64.                                 |
| **Air Drag**                       | `air_density`               | 0.001         | Range 0 – 0.01. See [Air Friction](#air-friction).                                                                              |
| **Real Air**                       | `real_air`                  | `False`       | Drag with the square of the speed. The next four stand in for **Air Drag** and its **Air Friction**. See [Real Air](#real-air). <!-- [feature] prop:State.real_air --> |
| **Air Density (kg/m³)**            | `real_air_density`          | 1.2           | With **Real Air**: how heavy the air is. Range 0.01 – 100. <!-- [feature] prop:State.real_air_density -->                       |
| **Drag Coefficient**               | `real_air_drag`             | 1.2           | With **Real Air**: 1.1 to 1.3 is a flat sheet. Range 0.1 – 3. <!-- [feature] prop:State.real_air_drag -->                       |
| **Low Speed Drag**                 | `real_air_low_speed`        | 0.65          | With **Real Air**: more drag for slow cloth. Range 0 – 10. <!-- [feature] prop:State.real_air_low_speed -->                     |
| **Air Friction**, **Real Air** on  | `real_air_friction`         | 0.03          | Takes the place of the next one with **Real Air**. Range 0 – 1. <!-- [feature] prop:State.real_air_friction -->                 |
| **Air Friction**                   | `air_friction`              | 0.2           | Sideways to head-on drag ratio, 0 – 1. See [Air Friction](#air-friction).                                                       |
| **Take Unit Scale from Scene**     | `use_scene_unit_scale`      | `False`       | Use Blender's **Unit Scale** as **World Scaling**. Shows **World Scaling (from Scene)**.                                        |
| **World Scaling**                  | `world_scaling`             | 1.0           | Uniform simulated size; results scale back. Range 0.001 – 1000. See [World Scaling](#world-scaling).                            |
| **Take Gravity from Scene**        | `use_scene_gravity`         | `False`       | Use Blender's scene **Gravity**; the field shows it, grayed out.                                                                |
| **Gravity (m/s²)**                 | `gravity_3d` (or `gravity`) | (0, 0, -9.8)  | Vector in Blender's Z-up frame.                                                                                                 |
| **Preview Direction** (gravity)    | `preview_gravity_direction` | `False`       | Viewport arrow only. See [Previewing Direction](#previewing-direction).                                                         |
| **Inactive Momentum Frames**       | `inactive_momentum_frames`  | 0             | Initial frames without velocity, gravity, wind, or force fields. Range 0 – 600.                                                 |

### Frame Rate and Playback Speed

- **Take FPS from Scene** reads the integer **FPS** of **Frame Rate** (Output
  properties, Format), ignoring **Base**. 24 with **Base** 1.001 (23.98 fps) runs
  at 24.
- **Time Scale** other than `1.0` shows **Animation at N% speed**.
- **Plays 2.5x slower** (or faster) shows when **FPS** is not the scene's frame rate:
  60 solved, 24 played. The factor includes **Time Scale**. For real speed, turn on
  **Take FPS from Scene**, or click the line, which is the same setting.

### Values Taken From the Scene

- **Take Unit Scale from Scene** reads **Unit Scale** (meters per unit). `1000`
  reads *1000 (1 unit = 1 km)*. The **Length** display unit is ignored.
- **Take Gravity from Scene**: add-on **Gravity** keyframes are unused. With the
  scene's **Gravity** off, `(0, 0, 0)` is used. The panel says *Gravity is
  turned off in the Scene Settings*.
- While a "from Scene" toggle is on, the replaced field keeps its value.

### Scene End

Editing **Frame Count**, **Starting Frame**, or **Take Starting Frame from
Scene** can raise the scene's **End**. It rises to the last solve frame (start +
**Frame Count** - 1). **End** is never lowered and **Start** never moves, so
shorten the timeline yourself. A run and **Fetch All Animation** follow the
same rule (see [Fetch](../sim/simulating.md#fetch)).
Python and [MCP](../../integrations/mcp.md) edits of `frame_count`,
`frame_start`, or `use_scene_frame_start` do the same.

### Inactive Momentum Frames

- It needs at least one **Shell** group; otherwise it is gray and not sent.
- Objects hold position during those frames, while pins act as usual.
- It takes no keyframe. An existing one stops **Transfer**, which names it, so delete it.
- [Sew First](../tailor_fitting.md#sew-first) of the **Tailor** panel
  (`sew_first_frames`) holds the cloth the same way while its seams draw together. With
  both set, the longer one counts.

### Real Air

Turn on **Real Air** for cloth that moves: a light cloth floats and trails behind,
a heavy one falls and swings less. The defaults are the air of a room, so the switch is
all it takes. The arrow beside it, **Show Values**, unfolds them. <!-- [feature] prop:State.show_real_air -->

- A surface facing the flow feels ½ × **Air Density** × **Drag Coefficient** × speed²,
  in newtons per square meter. Twice as fast is braked four times as hard.
- That is next to nothing for slow cloth, and a hem would go on trembling. **Low Speed Drag**
  brings it to rest: this value × speed, on top.
- It has an **Air Friction** of its own, `0.03`. Cloth is near 0.02 to 0.05: from experience,
  no measured source.
- **Air Drag**, its **Air Friction** and their keyframes wait, unused, until **Real Air**
  is off again.
- Give the cloth its real weight and size, or the air does not fit it.

```{figure} ../../images/scene_params/real_air.png
:alt: Scene Configuration panel with Real Air on and its values unfolded: Air Density 1.20, Drag Coefficient 1.20, Low Speed Drag 0.65 and Air Friction 0.03
:width: 500px

**Real Air** on: its own values stand in.
```

```python
solver.param.real_air = True
```

### Air Friction

**Air Friction** sets sideways air resistance relative to head-on:

- `0`: only motion into the air is resisted, so surfaces slide edgewise freely.
- `1`: sideways equals head-on.
- Default `0.2`.

Drag scales with vertex area and **Air Drag**:

- A surface facing the flow feels 100 × **Air Drag** × relative speed (m/s), in
  newtons per square meter.
- About `0.007` is like real air for cloth that moves at 1 m/s. The value is no
  density, though scripts and files call it `air_density`.
- **Step Size** and slow motion do not change it.
- At `0` there is no drag, so scene **Wind** has no effect.
- A vertex in no face has no area, so **Wind** and drag do not move rods or
  sand grains. **Gravity** and [force fields](force_fields.md) other than
  **Wind** push them.
- With the wind on and a rod or sand group in the scene, you get a warning.
  Transfer, Update Params, Run and Resume give it. So do the node editor's
  Check, Apply and Run Actions.

**Vertex Air Damping** (**Advanced Params**) is separate. It damps every vertex,
without area, **Air Drag**, or sideways weighting: 100 × its value × speed (m/s),
in newtons. **Air Friction** skips vertices in no face (such as rod vertices);
damping does not.

### World Scaling

The solver multiplies the scene by **World Scaling** and divides the result back,
so authored size is kept. At `0.1`, a 15 m mesh simulates as 1.5 m under the same
gravity.

| Scales with World Scaling | Does not change |
|---|---|
| Meshes, walls, spheres (radii, thicknesses) | **Gravity**, **Wind** |
| Pin moves and centers | Material parameters, **Air Drag** |
| Velocities (initial and keyframed) | A pin's **Torque** |
| **Contact Gap**, **Contact Offset** (absolute or ratio, keyframed too) | Angular velocity, **Friction**, time |
| Wall and sphere **Contact Gap**, **Constraint Gap**, **Fold Radius** | **Bend Friction** | <!-- [feature] prop:State.constraint_ghat -->

A contact that just touches at `1.0` does so at any setting.

**Rod** **Bend Stiffness** is relative to a 1 cm segment in solver units (after
scaling). At `1.0` that is 1 cm in Blender. See
[Material Parameters](material.md).

## Save and Checkpoints
<!-- [feature] list:SOLVER_UL_CheckpointFrames --> <!-- [feature] prop:State.checkpoint_frames_index --> <!-- [feature] list:SCENE_UL_SaveCheckpointFrames --> <!-- [feature] prop:State.save_checkpoint_frames_index -->

Save states to resume long simulations.

1. Expand **Save and Checkpoints**.
2. Tick **Save State on Finish** for the final frame. <!-- [feature] prop:State.save_state_on_finish -->
3. Tick **Auto Save** for periodic saves. Its row's triangle shows **Auto Save
   Interval** and **Keep Saved States** (gray until **Auto Save** is on).
4. For chosen frames, expand **Save Checkpoints**. Set the playhead and click
   **Add Frame N**. To delete, select a row and click **Remove**.

| UI label                 | Python property          | Default | Description                                                                                                            |
| ------------------------ | ------------------------ | ------- | ---------------------------------------------------------------------------------------------------------------------- |
| **Save State on Finish** | `save_state_on_finish`   | `False` | Save the final frame, so the result is resumable without **Auto Save**.                                                |
| **Auto Save**            | `auto_save`              | `False` | Save periodically during the run.                                                                                      |
| **Auto Save Interval**   | `auto_save_interval`     | 10      | Frames between saves. Minimum 1.                                                                                       |
| **Keep Saved States**    | `keep_states`            | 0       | Newest saved states to keep, listed checkpoints included; older ones are discarded. `0` keeps all.                     |
| **Save Checkpoints**     | `save_checkpoint_frames` | (empty) | Frames at which to save.                                                                                               |

Checkpoints work with or without **Auto Save**, using Blender frames. **Add
Frame** refuses duplicates and stores frames below 1 as 1. **Transfer** refuses
one at or before the **Starting Frame**, naming it.

All saved states appear under [Resume](../sim/simulating.md#resuming-a-run).

## Wind

1. Expand **Wind**.
2. Set **Direction** (XYZ) and **Strength (m/s)**.
3. Optionally tick [**Preview Direction**](#previewing-direction).

| UI label              | Python property          | Default   | Description                                                          |
| --------------------- | ------------------------ | --------- | -------------------------------------------------------------------- |
| **Direction**         | `wind_direction`         | (0, 0, 0) | Only its direction matters.                                          |
| **Preview Direction** | `preview_wind_direction` | `False`   | Viewport arrow only.                                                 |
| **Strength (m/s)**    | `wind_strength`          | 0.0       | Wind speed. Range 0 – 1000.                                          |

- **Strength** `0` means no wind. A zero **Direction** with nonzero **Strength**
  is refused by **Transfer**, for every keyframe too.
- Speed varies between 75% and 100% of **Strength** in gusts (period about
  0.21 s of video, whatever the **Playback Speed**).
- No wind during **Inactive Momentum Frames**.
- It acts through [air drag](#air-friction), so needs **Air Drag** above zero.
  Below **Air Friction** `1`, faces toward the flow get more.
- A [Wind force field](force_fields.md) adds airflow without gusts.

## Previewing Direction

Gravity and wind each have a **Preview Direction** checkbox. It draws an arrow
and translucent sphere in the viewport: gravity blue, wind green. A label reads,
for example, `Gravity: 9.8 m/s² (0.0, 0.0, -1.0)` or
`Wind: 5.0 m/s (0.0, 1.0, 0.0)`. With both on, the spheres sit side by side.

- Arrow length follows strength, up to 20.
- Sphere size is a fixed fraction of view distance.
- Previews follow the current frame.
- Zero gravity, or zero wind **Direction** or **Strength**, draws nothing.
- **Hide all directional arrows** in
  [Visualization](../../getting_started/tour.md#visualization) hides these,
  force-field, and velocity arrows.

They do not affect the simulation. Python:
`solver.param.preview_gravity_direction` and
`solver.param.preview_wind_direction` (see
[Blender Python API](#blender-python-api)).
[MCP](../../integrations/mcp.md): `set_visualization_settings`.

## Linear System Solver

Settings of the PCG linear solve.

| UI label               | Python property  | Default        | Description                                                                                                    |
| ---------------------- | ---------------- | -------------- | -------------------------------------------------------------------------------------------------------------- |
| **PCG Max Iterations** | `cg_max_iter`    | 10 000         | Iterations per solve, 100 – 100 000.                                                                           | <!-- [feature] prop:State.cg_max_iter -->
| **PCG Tolerance**      | `cg_tol`         | 0.001          | Relative stopping tolerance, 0.00001 – 0.1.                                                                    |
| **Preconditioner**     | `precond`        | `BLOCK_JACOBI` | **Block Jacobi** (`BLOCK_JACOBI`), **Schwarz** (`SCHWARZ`), **Multigrid** (`MULTIGRID`). See [Preconditioner](#preconditioner). |
| **Schwarz Levels**     | `schwarz_levels` | `LEVEL_2`      | Shown only for **Schwarz**: **Level 1** (`LEVEL_1`), **Level 2** (`LEVEL_2`).                                  | <!-- [feature] prop:State.schwarz_levels -->

### Preconditioner

All three reach the same **PCG Tolerance**; iterations, time, and memory differ.

| Choice | Behavior |
|---|---|
| **Block Jacobi** (default) | Treats each vertex on its own. Cheap iterations; one 3 x 3 block per vertex, so least likely to run out of memory with heavy contact. |
| **Schwarz** | Solves groups of nearby vertices. May need fewer iterations on mixed stiff and soft scenes. Costlier and more memory; heavy contact can run out. |
| **Multigrid** | Solves a coarse version of each mesh piece, then refines. Far fewer iterations, each several times costlier. Faster on large cloth and soft bodies; slower on small scenes and solid stacks or piles. |

Keep **Block Jacobi** if unsure. Try **Multigrid** for slow large cloth or soft
bodies. In our measurements it paid off on cloth from about 65,000 vertices
(NVIDIA GPU) and about 10,000 (Apple silicon). Use **Schwarz** only for slow
mixed stiff-soft convergence with spare memory.

**Multigrid** does not solve **PDRD** groups. With a **PDRD** group holding an
**Include**d object, the box shows *Multigrid does not solve PDRD groups;
Transfer will refuse*. **Transfer** stops, naming the group. Choose **Block
Jacobi** or **Schwarz**, delete the group, or uncheck **Include**.

### Schwarz Levels

- **Level 1**: one level.
- **Level 2** (default): adds a coarser level, lowering worst-case iterations on
  stiff multibody contact.

## Advanced Params

| UI label               | Python property     | Default     | Description                                                                                             |
| ---------------------- | ------------------- | ----------- | ------------------------------------------------------------------------------------------------------- |
| **Vertex Air Damping** | `vertex_air_damp`   | 0.0         | Damping of every vertex, 0 – 1. See [Air Friction](#air-friction).                                      |
| **Line Search Max T**  | `line_search_max_t` | 1.25        | Extends the collision time of impact, to avoid possible divergence. 0.1 – 10.                           |
| **Constraint Gap**     | `constraint_ghat`   | 0.001       | Gap where boundary-condition barriers activate; scene units, scaled by **World Scaling**. 0.0001 – 0.1. |
| **Include Face Mass**  | `include_face_mass` | `False`     | Include shell surface mass of **Solid** groups.                                                         | <!-- [feature] prop:State.include_face_mass -->
| **Repeatable Runs**    | `repeatable`        | `False`     | Give exactly the same result on every run of the same scene on the same machine, driver and release. Slower on a CUDA GPU, and it takes more GPU memory. The CPU always does. The Metal and ROCm solvers stop with a message when it is on. | <!-- [feature] prop:State.repeatable -->
| **Friction Mode**      | `friction_mode`     | `MIN`       | Combine friction: **Minimum** (`MIN`), **Maximum** (`MAX`), **Mean** (`MEAN`). See [Friction at a Contact](material.md#friction-at-a-contact). |
| **Disable Contact**    | `disable_contact`   | `False`     | Turn off all contact detection.                                                                         | <!-- [feature] prop:State.disable_contact -->

```{figure} ../../images/scene_params/advanced_expanded.png
:alt: Scene Configuration panel with the Advanced Params box expanded, showing Vertex Air Damping, Line Search Max T, Constraint Gap, Include Face Mass, Friction Mode and Disable Contact
:width: 500px

The **Advanced Params** box. **Linear System Solver** and **Save and
Checkpoints** are separate boxes.
```

## Fix XZ Above Height

<!-- [feature] prop:State.fix_xz -->
**Fix XZ Above Height** (`fix_xz`) has no panel row. Set it with
`solver.param.fix_xz` or MCP `set_scene_parameters`.

It is a height on Blender's Z axis, in scene units (scaled by **World Scaling**).
Above it, a force holds vertices back in X and Y. The hold ramps in over the first meter,
measured after scaling. Fixed-pinned vertices are unaffected. Use it for cloth
or rods hanging without a pin.

Default `0` is off. MCP refuses negatives; Python clamps them to `0`. It has no
keyframes; `get_scene_parameters` reports it.

## Update Params

**Update Params** (**Solver** panel) re-sends parameters without
geometry and rebuilds, faster than **Transfer**. Use it after changing scene or
material settings, keyframes, force fields, or colliders. Topology changes need
**Transfer**. See
[Update Params vs Transfer](../sim/simulating.md#update-params-vs-transfer).

It needs a connected, running server, no running simulation, and one prior
**Transfer**.

## Blender Python API

Use `solver.param`. The panel updates at once; the solver only after
`update_params()` or a new **Transfer**. The import suits the **User Default**
repository; otherwise see
[Blender Python API: Import](../../integrations/python_api.md#import).

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

solver.param.gravity = (0, 0, -9.8)
solver.param.frame_count = 180
solver.param.step_size = 0.001

# Ship the new values to the remote without re-sending geometry.
solver.update_params()
```

### MCP

The [MCP](../../integrations/mcp.md) tools for these settings:

#### Reading and setting

- `set_scene_parameters` and `get_scene_parameters` cover the settings above and
  [`fix_xz`](#fix-xz-above-height), but not **Preview Direction** or **Save
  Checkpoints**.
- They also carry [Post Snap Exactly](../constraints/snap_merge.md#post-snap-exactly)
  and the **Backend Communicator**'s **Project Name**.
- One call may set a switch and its field together.

#### What is refused

- `set_scene_parameters` refuses grayed or replaced fields:
  - scene-supplied values (**Take Gravity from Scene** and siblings);
  - **Auto Save** interval and retention while **Auto Save** is off;
  - **Inactive Momentum Frames** without a **Shell** group;
  - a new **Project Name** while work is in progress.

#### Checkpoints and values

- Checkpoints use `set_save_checkpoint_frames`, `list_save_checkpoint_frames`,
  and `clear_save_checkpoint_frames`; `solver.param` cannot set them. <!-- [feature] tool:set_save_checkpoint_frames --> <!-- [feature] tool:clear_save_checkpoint_frames --> <!-- [feature] tool:list_save_checkpoint_frames -->
- `precond` is `BLOCK_JACOBI`, `SCHWARZ`, or `MULTIGRID` (either case); others
  are refused.
- `schwarz_levels` is `1` or `2`; Python and profiles use `LEVEL_1`, `LEVEL_2`.
- `get_scene_parameters` reports `effective_fps` (before **Time Scale**) and
  `effective_start_frame`, after the "from Scene" toggles.

See [Dynamic Parameters](dynamic.md) for Python keyframing.

:::{admonition} Under the hood
:class: toggle

**FPS and Starting Frame from the Blender scene**

With **Take FPS from Scene** (`use_scene_fps`) on, `frame_rate` keeps its old
value. The rate in use is the **FPS (from Scene)** readout (MCP:
`effective_fps`), with **Time Scale** on top. **Take Starting Frame from Scene**
(`use_scene_frame_start`) likewise gives `effective_start_frame`.

**Air drag energy**

For one vertex, x⁰ is the position at step start and x¹ the one being solved. Δt
is the step size; w is the air velocity (scene wind plus Wind fields). The
relative velocity is v = (x¹ − x⁰) / Δt − w. Split v into a normal part v_n and sideways
part v_t. The vertex drag energy is

$$
E_\text{air} = \tfrac{1}{2}\,\bigl(v_n^{\,2} + \texttt{air\_friction}\,\lVert v_t \rVert^{2}\bigr)
$$

scaled by the vertex's area, by **Air Drag** and by Δt / (0.01 s). The force is
then the velocity over a fixed 0.01 s, whatever the step size. With **Real Air**,
½ × **Air Density** × **Drag Coefficient** × the speed at the step's start × 0.01 s
stands in for **Air Drag**. **Low Speed Drag** × 0.01 s is added to it.

**Scene profile shape**

- An entry is a flat block of setting keys, then one `[[<Entry>.colliders]]`
  table per collider.
- It can hold `[[<Entry>.dyn_params]]` keyframe tables, written from the
  keyframes of gravity, wind and air settings (see [Dynamic Parameters](dynamic.md)).
  Applying them replaces those settings' keyframes. **Step Size** keys are not
  written.

**Solver payload keys**

Settings are sent under solver-side names:

```
dt, min-newton-steps, air-density, air-friction, gravity[3], wind[3],
frames, fps, csrmat-max-nnz, constraint-ghat, cg-max-iter, cg-tol,
include-face-mass, disable-contact, inactive-momentum,
line-search-max-t, auto-save, ...
```

`frames` is **Frame Count** minus one. `fps` is the solver **FPS** × **Time
Scale**. **Update Params** re-sends this payload.
:::
