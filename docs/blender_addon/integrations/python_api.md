# 🐍 Blender Python API

Script Blender to create groups, pin vertex groups, keyframe spins, add
invisible colliders, snap meshes and more. Use it for procedural setup, batch
variants and regression tests.

:::{tip}
This page is a walkthrough. The
[Blender Python API Reference](python_api_reference.rst) lists every method.
:::

## Import

Install and enable the add-on. This import works from any extension repository:

```python
import addon_utils, importlib

name = next(m.__name__ for m in addon_utils.modules()
            if m.__name__.endswith(".ppf_contact_solver"))
solver = importlib.import_module(f"{name}.ops.api").solver
```

A remote-repository install
([Option A](../getting_started/install.md#install-the-add-on)) has a different
module name. In the **User Default** repository (**Install from Disk** or the
install script), a direct import works:

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver
```

Examples below assume `solver` is imported and build on each other. `cloth`
comes from [Groups](#groups), and `pin` from it. [Reset](#reset) deletes
groups, so use it at the top of a script.

## Scene Parameters

<!-- [feature] api:_SceneProxy --> <!-- [feature] api:_ParamProxy -->
`solver.param` reads and writes settings by Python name:

- **Scene Configuration** and **Force Fields** <!-- [feature] panel:SSH_PT_ObjectGroupsManager --> <!-- [feature] prop:State.show_force_field -->
- the **Backend Communicator** **Project Name** and
  [connection settings](#connection-settings)
- the **MCP Server** and **JupyterLab** **Port** fields

```python
solver.param.project_name = "shirt_drape"
solver.param.frame_count  = 180
solver.param.frame_rate   = 60             # the FPS field
solver.param.step_size    = 0.001
solver.param.gravity      = (0, 0, -9.8)   # alias for gravity_3d
solver.param.air_density  = 0.007          # Air Drag: like real air at 1 m/s
```

`gravity` is an alias for `gravity_3d`. These values are kept but unused while the
scene supplies them:

| Property | Ignored while | Simulation uses |
| --- | --- | --- |
| `frame_rate` | **Take FPS from Scene** (`use_scene_fps`) | scene frame rate | <!-- [feature] prop:State.use_scene_fps -->
| `gravity_3d` | **Take Gravity from Scene** (`use_scene_gravity`) | scene Gravity | <!-- [feature] prop:State.use_scene_gravity -->
| `world_scaling` | **Take Unit Scale from Scene** (`use_scene_unit_scale`) | scene Unit Scale |

Reads and writes follow these rules:

- An unknown name raises `AttributeError` on read, `RuntimeError` on write.
- Writes read values as `set_scene_parameters` does. Enums ignore case and
  spaces, integers accept whole floats, and project names take no line breaks.
- NaN or infinity raises `ValueError`. An out-of-range number is clamped to the
  limit.

See [Scene Parameters](../workflow/params/scene.md) for defaults and ranges.

### Dynamic Parameters
<!-- [feature] api:_DynParamBuilder -->

Gravity, wind, air drag, air friction, vertex air damping and step size can
change during the run. Keyframe the scene state property to see it on the
timeline and Graph Editor:

```python
import bpy

state = bpy.context.scene.zozo_contact_solver.state

# Flip gravity at frame 60: key the old value, then the new one a frame later.
state.gravity_3d = (0, 0, -9.8)
state.keyframe_insert(data_path="gravity_3d", frame=60)
state.gravity_3d = (0, 0, 9.8)
state.keyframe_insert(data_path="gravity_3d", frame=61)
```

The data path is `gravity_3d`, not the alias. See
[Dynamic Parameters](../workflow/params/dynamic.md) for supported properties,
**Constant** interpolation and **Transfer** refusals.

<!-- [feature] api:_SceneProxy.dyn -->
`solver.param.dyn()` keys the same sliders, in **frames** (the
[JupyterLab Python API](../../jupyterlab_api/index.rst)'s `session.param.dyn()`
uses seconds). Its first keyframe also keys the value at the **Starting
Frame**, and keys are **Linear**. So run this instead of the snippet above:

```python
# Flip gravity at frame 60: hold the initial value through 60, then switch at 61.
solver.param.dyn("gravity").time(60).hold().time(61).change((0, 0, 9.8))

# Start a wind gust at frame 30.
solver.param.dyn("wind").time(30).hold().time(31).change((0, 1, 0), strength=5.0)

# Scalars such as air_density take a float.
solver.param.dyn("air_density").time(100).change(0.005)

# Remove every gravity keyframe.
solver.param.dyn("gravity").clear()
```

- Keys: `"gravity"`, `"wind"`, `"air_density"`, `"air_friction"`,
  `"vertex_air_damp"`, `"step_size"`.
- The cursor starts at frame 1, and each `time()` must be later. `time(1)` and
  `time(30).time(30)` raise.
- `clear()` removes every keyframe of the setting. <!-- [feature] api:_DynParamBuilder.clear --> <!-- [feature] api:_Solver.clear -->

<!-- [feature] api:_DynParamBuilder.change -->
See [Dynamic Parameters](../workflow/params/dynamic.md) for `hold()` and
`change()`.

## Connection Settings

`solver.param` also sets the **Backend Communicator**, and `solver.connect()`
connects with these values:

```python
import os

solver.param.server_type        = "LINUX_NATIVE"
solver.param.linux_native_path  = os.path.expanduser("~/path/to/solver")
solver.param.native_device      = "CPU"            # or "GPU"
solver.param.native_gpu_backend = "AUTO"           # or "CUDA", "ROCM"
solver.param.docker_port        = 9090
solver.connect()
```

While connected or connecting, connection writes are refused. Call
`solver.disconnect()` first.

### Server Types

`server_type` takes these identifiers:

| Value                | Panel label                  |
| -------------------- | ---------------------------- |
| `CUSTOM`             | **SSH**                      |
| `COMMAND`            | **SSH Command**              |
| `DOCKER`             | **Docker**                   |
| `DOCKER_SSH`         | **Docker over SSH**          |
| `DOCKER_SSH_COMMAND` | **Docker over SSH Command**  |
| `WIN_NATIVE`         | **Windows Native**           |
| `MAC_NATIVE`         | **macOS Native**             |
| `LINUX_NATIVE`       | **Linux Native**             |

### Paths, Build and Port

- Native paths: `win_native_path`, `mac_native_path`, `linux_native_path`. Give
  an absolute path: a leading `//` resolves against the `.blend`, but `~` is
  not expanded.
- `native_device` and `native_gpu_backend` pick the solver **build**. Native
  types read them at **Connect**, others at server start. **macOS Native** reads
  only the device. A native **Connect** checks the folder holds the build. See
  {ref}`Choosing the build <choosing-the-build>`.
- `docker_port` is the server port for every type. The panel shows
  **Docker Port** only for Docker types.

### Connecting

`solver.connect()` returns at once; the connection completes on Blender's event
loop. A still-running script delays it.

It raises `RuntimeError` for:

- a connection already open or connecting
- an empty required field (**Solver Path** on native)
- an empty project name, or one with characters other than letters, digits,
  `.`, `-`, `_`

Connecting does not start the server: call `solver.start_remote_server()`
(**Start Server on Remote**) on an open connection.

A transfer right after `connect()` fails, since the connection is not open yet.
The Python API cannot report connection or server status. Transfer separately once the panel shows the connection.
Or poll [MCP](mcp.md)'s `get_connection_info`
(`connection_status.connected`) and `get_remote_status`.

### Connecting from MCP

MCP has `connect_ssh` (optional container for **Docker over SSH**),
`connect_docker`, `connect_win_native`, `connect_mac_native` and
`connect_linux_native`. Each sets the properties and connects. Set up
**SSH Command** and **Docker over SSH Command** in the panel or `solver.param`.

## Groups

```python
# type is one of: SOLID | SHELL | ROD | STATIC | PDRD | SAND
cloth = solver.create_group("Cloth", type="SHELL")
cloth.add("Shirt", "Pants")
cloth.param.shell_density       = 0.5
cloth.param.shell_young_modulus = 50.0
cloth.param.friction            = 0.3
cloth.param.bend                = 0.5
cloth.set_overlay_color(0.0, 0.75, 0.0, 0.75)         # rgba in [0, 1]

body = solver.create_group("Body", type="STATIC")
body.add("Mannequin")
```
<!-- [feature] api:_Solver.create_group -->

<!-- [feature] api:_Solver.get_group -->
`create_group` returns a group proxy. `solver.get_group(uuid)` finds one
(`KeyError` if none), and `get_groups` lists them. `create_group` raises
`ValueError` for an unknown type or when all 32 group slots are used:

```python
for g in solver.get_groups():
    print(g.uuid, g.param.friction)
```
<!-- [feature] api:_Solver.get_groups -->

### Group Surface

| Member                                                       | Purpose                                                                  |
| ------------------------------------------------------------ | ------------------------------------------------------------------------ |
| `add(*object_names)`                                         | Add mesh objects by name, and curve and Hair Curves objects to a **Rod** group | <!-- [feature] api:_Group.add -->
| `remove(object_name)`                                        | Remove one object                                                        | <!-- [feature] api:_Group.remove -->
| `set_overlay_color(r, g, b, a=1.0)`                          | Set and enable the viewport overlay color                                | <!-- [feature] api:_Group.set_overlay_color -->
| `set_velocity(object_name, direction, speed, frame=1, ...)`  | Add a velocity keyframe to an assigned object                            | <!-- [feature] api:_Group.set_velocity -->
| `set_hinge(object_name, pca_axis=None, enable=True)`          | Hinge a **PDRD** body on one principal axis (omitted keeps the axle it has, 2 until one is chosen) | <!-- [feature] api:_Group.set_hinge -->
| `create_pin(object_name, vertex_group_name, indices=None, weights=None)` | Pin a vertex group, the control points `indices` of a curve, or the points `indices` of a Hair Curves object, with `weights` for a weighted hair pin; returns a pin proxy. A pin the group already holds raises `ValueError`, unless `indices` rewrite its points | <!-- [feature] api:_Group.create_pin -->
| `get_pins()`                                                 | List every pin in this group as pin proxies                              | <!-- [feature] api:_Group.get_pins -->
| `delete()`                                                   | Delete this group and its pins; returns `None`                           | <!-- [feature] api:_Group.delete -->
| `.param.<name>`                                              | Material and contact parameters                                          | <!-- [feature] api:_Group.param -->
| `.uuid`                                                      | UUID string, stable across renames                                       | <!-- [feature] api:_Group.uuid -->
| `.name`, `.type`, `.slot`                                    | The group's name, its type, and its slot number in the scene, which can differ from its position in the panel | <!-- [feature] api:_Group.name --> <!-- [feature] api:_Group.slot --> <!-- [feature] api:_Group.type -->

`add` is MCP's `add_objects_to_group`. It raises `RuntimeError`, adding
nothing, for:

- a name matching no object
- an object the panel refuses (Linked Duplicate, duplicate faces, non-particle
  mesh for SAND)
- an unselectable or library-linked object
- a call that would add nothing, unless the group already holds every object

A wrong-type object, or one in another group, is skipped with a warning only.
Check the group when a script depends on it.

`.param` takes the `set_group_material_properties` set, including damping, warp
and weft bend, intersection allowances and static soft constraint. See
[Material Parameters](../workflow/params/material.md).

| Write | Result |
| --- | --- |
| Unknown name | `AttributeError` |
| Padlocked parameter | `ValueError`, nothing changes |
| Keyframed parameter (change the keys instead) | `ValueError`, nothing changes |
| Retired model, such as `shell_model = "STABLE_NEOHOOKEAN"` (kept for old files) | `ValueError`, nothing changes |
| NaN, infinity, beyond single precision | `ValueError` |
| Past the limits | clamped to the limit |

The NaN, infinity and precision refusal also applies to `solver.param`,
`add_wall` and `add_sphere` (position and radius). So do a collider's `.param`
and later keyframes. It covers `pull`, pin operations, `unpin` and
`create_curve` too. A frame that is `nan` or fractional raises `ValueError`.
A position is any three numbers: a list, a tuple or a `mathutils.Vector`. A `solver.param` write to a keyframed
scene setting is refused too (`ValueError`, nothing written). `solver.clear()` removes the keys.

`set_velocity` keys the object's **Velocity Overwrite** list:

```
set_velocity(object_name, direction, speed, frame=1,
             angular_axis="PC3", angular_speed=0.0, angular_axis_custom=(0, 0, 1),
             enable_translational=True, enable_angular=None)
```

- Frame 1 is the initial velocity; later frames build a schedule.
- `direction` is normalized; `speed` is m/s; `angular_speed` is deg/s.
- `angular_axis`: `"PC1"`, `"PC2"`, `"PC3"` (or `0`, `1`, `2`), `"X"`, `"Y"`,
  `"Z"`, `"CUSTOM"`. `"CUSTOM"` uses the world `angular_axis_custom`.
- `enable_translational=False` makes a pure spin key.
- `enable_angular` defaults to true only when `angular_speed` is nonzero.
- `ValueError`: object not in the group, or a key already at that frame.

See [Velocity Overwrite](../workflow/params/material.md#velocity-overwrite).

```python
ball = solver.create_group("Ball", type="SOLID")
ball.add("Sphere")
ball.set_velocity("Sphere", direction=(1, 0, 0), speed=2.3)                # initial velocity
ball.set_velocity("Sphere", direction=(0, 0, 1), speed=1.0, frame=30)      # a push at frame 30
```

`set_hinge` needs a **PDRD** group
([Hinge Joints](../workflow/params/material.md#hinge-joints)).

### Rods

A **Rod** group simulates curves. `solver.create_curve` builds a Bezier curve,
and `create_pin` takes control-point indices:

```python
import bpy

points = [(0.1 * i, 0.0, 0.0) for i in range(8)]   # eight control points

curve = solver.create_curve("Strands", bevel_depth=3e-3)
index = curve.add_spline(points)              # (n, 3) coordinates, n >= 2
curve.set_material(index, bpy.data.materials.new("Strand"))  # optional color
obj = curve.finalize()                        # links the curve object into the scene

rod = solver.create_group("Rod", type="ROD")
rod.add(obj.name)
rod.create_pin(obj.name, "left", indices=[0, 7])   # pin control points 0 and 7
```
<!-- [feature] api:_Solver.create_curve --> <!-- [feature] api:_CurveBuilder -->
`curve.name` is the name asked for. Blender adds a suffix in `finalize()` if it is taken. <!-- [feature] api:_CurveBuilder.name -->

<!-- [feature] api:_CurveBuilder.set_material -->
`create_curve` and the curve builder behave as follows:

- `create_curve` removes a same-named curve unless `clear_existing=False`. A
  grouped curve or a non-curve object raises `ValueError`.
- Other arguments: `bevel_resolution` (tube subdivisions, default 2),
  `resolution_u` (spline resolution, default 4), `dimensions` (`"3D"` default,
  or `"2D"`).
- `add_spline(points, *, closed=False)` returns the spline index for <!-- [feature] api:_CurveBuilder.add_spline -->
  `set_material(index, material)`.
- After `finalize()`, another `finalize()`, `add_spline` or `set_material` <!-- [feature] api:_CurveBuilder.finalize -->
  raises `RuntimeError`.
- `ValueError`, adding nothing: an empty, unreadable or overlong name; a
  non-finite or non-3D point; fewer than two points.
- `indices` on a mesh raises `ValueError`; meshes use vertex groups. See
  [Pins on a Curve Rod](../workflow/constraints/pins.md#pins-on-a-curve-rod).

### Hair Curves

A **Rod** group also takes Hair Curves. `create_pin(name, "Roots")` pins each
curve's first two points. `indices` writes and pins a point attribute.
`weights` (one per index, above 0, at most 1) makes pull fade along the strand:

```python
fur = solver.create_group("Fur", type="ROD")
fur.add("Fur")
hold = fur.create_pin("Fur", "Hold", indices=[2, 3, 4, 5],
                      weights=[0.8, 0.6, 0.4, 0.2])
hold.pull(strength=300.0)
```

`weights` raises `ValueError` for non-hair objects, without `indices`, for zero
weights or a length mismatch. See [Hair Curves](../workflow/scene/hair_curves.md).

## Reset

```python
solver.delete_all_groups()   # every active group and its pins
solver.clear()               # the add-on's state in this file
```
<!-- [feature] api:_Solver.delete_all_groups -->

`solver.clear()` restores default settings. It:

- deletes all groups and pins, merge pairs, invisible colliders, the
  dynamic-parameter list, **Save Checkpoints** frames and fetched frames; <!-- [feature] prop:State.show_checkpoints -->
- resets all scene and force field settings, and removes scene-setting and
  material keyframes;
- keeps the connection and its settings, **Project Name**, and the
  **Backend Communicator**, **MCP Server** and **JupyterLab** fields;
- removes the **ContactSolverCache** modifier and cache file from every mesh
  object, and the playback of curves and Hair Curves;
- deletes the vertex keyframes of keyframed pins.

The last two skip objects held by another scene's group (Linked Copy), whose
cache keeps playing.

:::{note}
Other mesh-data animation stays, such as the vertex keyframes of an ungrouped
mesh or of a grouped vertex no keyframed pin holds.
:::

## Pins and Operations

`group.create_pin(object_name, vertex_group_name)` returns a pin proxy. All its
methods but `delete()` return `self`:

```python
pin = cloth.create_pin("Shirt", "ShoulderPins")
pin.spin(axis=(0, 0, 1), angular_velocity=360, frame_start=1, frame_end=60)
pin.unpin(frame=90)

# A soft pin instead of a hard constraint.
cloth.create_pin("Shirt", "HemPins").pull(strength=2.0)

# Chain a scale and a spin on one pin.
(cloth.create_pin("Shirt", "CuffPins")
      .scale(factor=0.5, center_direction=(0, 0, -1), frame_start=1, frame_end=60)
      .spin(axis=(0, 1, 0), angular_velocity=180, center_vertex=42))

# A torque needs a pin with no move, spin or scale.
cloth.create_pin("Shirt", "BandPins").torque(magnitude=2.0, axis_component="PC1")
```

Pinning an already-pinned vertex group raises `ValueError`, unless `indices`
rewrite points. So does a vertex group whose name contains `][`. Get existing
proxies from `group.get_pins()`.

`move_by`, `spin`, `scale` and `torque` each add at the top of **Operations**.
The list order is the apply order, so the **last** call applies first (above,
the spin). Call them in reverse, or reorder in the panel. See
[Pins and Operations](../workflow/constraints/pins.md).

### Pin Surface

| Method                                                                  | Purpose                                                                   |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `pull(strength=1.0)`                                                    | Switch to a soft pull force                                               | <!-- [feature] api:_Pin.pull -->
| `move_by(delta, frame_start=1, frame_end=60, transition="LINEAR")`      | Ramp a translation over a frame range                                     | <!-- [feature] api:_Pin.move_by -->
| `spin(axis, angular_velocity, flip, center, center_mode, center_direction, center_vertex, frame_start=1, frame_end=60, transition)` | Rotate about a pivot, as in [Center-Mode Inference](#center-mode-inference-for-spin-and-scale) | <!-- [feature] api:_Pin.spin -->
| `scale(factor, center, center_mode, center_direction, center_vertex, frame_start=1, frame_end=60, transition)` | Scale from a pivot, as in [Center-Mode Inference](#center-mode-inference-for-spin-and-scale) | <!-- [feature] api:_Pin.scale -->
| `torque(magnitude, axis_component="PC3", flip, frame_start=1, frame_end=60)` | Torque about a principal axis of the pinned vertices                 | <!-- [feature] api:_Pin.torque -->
| `set_animation(positions)`                                              | Drive the pin through per-frame vertex positions, as **Capture Deformation** does | <!-- [feature] api:_Pin.set_animation -->
| `follow_surface(collider)`                                              | Move and turn with the skin of a **Static** collider, as [Follow Surface](../workflow/constraints/pins.md#follow-surface) does | <!-- [feature] api:_Pin.follow_surface -->
| `stop_following()`                                                      | Stop following a surface                                                  | <!-- [feature] api:_Pin.stop_following -->
| `unpin(frame)`                                                          | Release the pin after `frame` frames, counted from the solve's **Starting Frame** (the argument is a frame count, not a frame number) | <!-- [feature] api:_Pin.unpin -->
| `delete()`                                                              | Remove this pin from its group; returns `None`                            | <!-- [feature] api:_Pin.delete -->

Argument rules:

<!-- [feature] api:_Pin.object_name --> <!-- [feature] api:_Pin.vertex_group_name -->
- `transition`: `"LINEAR"` or `"SMOOTH"`, for `move_by` and `scale`. `spin`
  ignores it (constant angular velocity).
- `torque`'s `axis_component`: `"PC1"`, `"PC2"`, `"PC3"` (1st, 2nd, 3rd component).
- Read-only `object_name` and `vertex_group_name` (curve pin: its name)
  identify proxies:
  `[(p.object_name, p.vertex_group_name) for p in cloth.get_pins()]`.
- `frame_start` and `frame_end` are Blender frames, default 1 and 60. Pass both
  if **Starting Frame** is not 1.
- An operation with `frame_end` not after `frame_start` raises `ValueError`.
  **Transfer** refuses `frame_start` before **Starting Frame**.
- `torque` cannot mix with `move_by`, `spin` or `scale`: the call raises
  `ValueError`. **Transfer** refuses a torque pin with fewer than three
  vertices.

After `solver.clear()` or removing the group or pin, the proxy's methods raise
`ValueError` naming which is gone. So do a group proxy's `.param.<name>`,
`.name`, `.type` and `.slot`.

### `move_by` over a Frame Range

```python
pin = cloth.create_pin("Shirt", "SleevePins")
pin.move_by(delta=(0, 0, 0.5), frame_start=10, frame_end=30, transition="SMOOTH")
pin.unpin(frame=40)   # release after the move finishes
```

### Center-Mode Inference for `spin` and `scale`

The pivot argument picks the mode:

| Argument you pass    | Inferred `center_mode`        | Panel label of **Center** | <!-- [feature] prop:PinOperation.spin_center --> <!-- [feature] prop:PinOperation.spin_center_mode --> <!-- [feature] prop:PinOperation.scale_center --> <!-- [feature] prop:PinOperation.scale_center_mode -->
| -------------------- | ----------------------------- | ------------------------- |
| `center=(x, y, z)`   | `ABSOLUTE` (a world position) | **Fixed**                 |
| `center_direction=v` | `MAX_TOWARDS`                 | **Max Towards**           |
| `center_vertex=idx`  | `VERTEX`                      | **Vertex**                |
| none of the above    | `CENTROID`                    | **Centroid**              |

Give one of the three. Several raise `ValueError`, as does one that an explicit
`center_mode="..."` does not read. See
[Pins and Operations](../workflow/constraints/pins.md) for each mode.

```python
pin.spin(axis=(0, 0, 1), angular_velocity=360)                        # CENTROID
pin.spin(axis=(0, 0, 1), angular_velocity=360, center=(0, 0, 1))      # ABSOLUTE
pin.spin(axis=(0, 0, 1), angular_velocity=360, center_direction=(0, 0, -1))  # MAX_TOWARDS
pin.spin(axis=(0, 0, 1), angular_velocity=360, center_vertex=42)      # VERTEX
```

### `set_animation` from Per-Frame Positions

`set_animation(positions)` writes the **Capture Deformation** cache from an
array. It needs no deformer and works with `--background`.

- Shape `(n_frames, n_verts, 3)`: all mesh vertices, local coordinates, at
  least two frames.
- Row `k` is `k` frames after **Starting Frame**; row 0 is the current pose.
- Pinned vertices follow it; the rest is simulated.

```python
import numpy as np

pin = cloth.create_pin("Shirt", "WaistPins")
pin.set_animation(np.stack(frames))   # frames: list of (n_verts, 3) arrays
```

It raises `ValueError` when:

- the object is not a mesh, or its group is **Static**
- the pin has no vertex, or has a torque or manual vertex keyframes
- the group is **PDRD**
- `positions` has a wrong shape, too few frames or a non-finite value

## Snap and Merge

```python
solver.snap("Shirt", "Mannequin")                 # move Shirt next to Mannequin, register the pair

solver.add_merge_pair("SleeveLeft", "BodyLeft")   # register a pair without moving anything
solver.remove_merge_pair("Shirt", "Mannequin")
solver.get_merge_pairs()                          # returns [("Shirt", "Mannequin"), ...]
solver.clear_merge_pairs()

solver.sew_seam("Sleeve", [0, 1, 2], "Body", [5, 6, 7])   # shell seams, see Tailoring Seams
solver.set_merge_pair_properties("Sleeve", "Body", weld=True, stitch_stiffness=5.0)
solver.sew_seam("Skirt", top, "Band", low, pleated=True)   # pleats tie as they are pressed
worst = solver.flatten_to_pattern("Front")        # flat pattern in UVMap, worst stretch in %
solver.param.post_snap_exactly = True             # show stitched parts joined on fetch
solver.set_fold_lines(group.uuid, "Skirt", [[4, 14, 24]], angle=168)   # a pleat, see Fold Lines
solver.add_stitch_line("Shirt", [(-0.2, 0, 1.4), (0.2, 0, 1.4)], preset="GATHER")   # see Stitch Lines
solver.run_simulation(passes=3)   # more triangles where it needs them, see Run in Passes
solver.add_rest_angle_map("Shirt", height=0.004, size=0.1)   # weak wrinkles, see Rest Angle Maps
```
<!-- [feature] api:_Solver.add_merge_pair --> <!-- [feature] api:_Solver.remove_merge_pair --> <!-- [feature] api:_Solver.get_merge_pairs --> <!-- [feature] api:_Solver.clear_merge_pairs --> <!-- [feature] api:_Solver.set_merge_pair_properties -->

<!-- [feature] api:_Solver.snap -->
`solver.snap(a, b)` prepares a pair for **Transfer**:

- It moves `a` next to `b` with a small contact gap at the closest points
  ([Gap Rules](../workflow/constraints/snap_merge.md#gap-rules)).
- Coinciding points mean no move and no gap. A **Static** `a` makes `b` move.
- It records stitches within reach and registers the pair.
- Both objects must be in groups forming a supported pair.
- Snap reads the current frame, with modifiers; **Transfer** reads
  **Starting Frame**. Go there first (`bpy.context.scene.frame_set(...)`).

`add_merge_pair` only registers. **Transfer** refuses a pair without stitches,
so use `solver.snap(a, b)`
([Merge Pairs Without Snapping](../workflow/constraints/snap_merge.md#merge-pairs-without-snapping)).

Errors match MCP and the UI. An unknown name raises `ValueError`; a pair that
**Snap** refuses raises `RuntimeError`.

## Invisible Colliders

Walls and spheres return a chainable builder. A position is a list, a tuple or a `mathutils.Vector`. `.param` covers `friction`,
`contact_gap`, `thickness`, `enable_active_duration` and `active_duration`.

```python
# A ground plane with extra friction.
solver.add_wall(position=(0, 0, 0), normal=(0, 0, 1)).param.friction = 0.5

# An inverted hemispherical container (keeps the cloth inside a bowl).
(solver.add_sphere(position=(0, 0, 0), radius=0.98)
       .invert()
       .hemisphere())

# A sphere that shrinks at frame 61.
(solver.add_sphere(position=(0, 0, 0), radius=1.0)
       .time(60).hold()
       .time(61).radius(0.5))

# A wall that slides to a new position.
(solver.add_wall(position=(0, 0, 0), normal=(0, 1, 0))
       .time(60).hold()
       .time(61).move_to((0, 1, 0)))

solver.get_invisible_colliders()   # returns [("WALL", "Wall 1"), ("SPHERE", "Sphere 1"), ...]
solver.clear_invisible_colliders()
```
<!-- [feature] api:_Solver.add_wall --> <!-- [feature] api:_Solver.add_sphere --> <!-- [feature] api:_Solver.get_invisible_colliders --> <!-- [feature] api:_Solver.clear_invisible_colliders -->

<!-- [feature] prop:InvisibleColliderItem.show_preview -->
<!-- [feature] op:object.add_collision_window --> <!-- [feature] op:object.add_pin_vertex_group --> <!-- [feature] op:scene.add_save_checkpoint --> <!-- [feature] op:object.add_velocity_keyframe -->
A scripted collider starts with **Preview** on, as with the panel's **Add**.

### Builder Surface
<!-- [feature] api:_InvisibleWallBuilder --> <!-- [feature] api:_InvisibleSphereBuilder -->

| Method             | Wall | Sphere | Purpose                                              |
| ------------------ | :--: | :----: | ---------------------------------------------------- |
| `.time(frame)`     |  yes |  yes   | Advance the keyframe cursor (must be increasing)     | <!-- [feature] api:_InvisibleWallBuilder.time --> <!-- [feature] api:_InvisibleSphereBuilder.time --> <!-- [feature] api:_DynParamBuilder.time -->
| `.hold()`          |  yes |  yes   | Hold the previous value at the cursor                | <!-- [feature] api:_InvisibleWallBuilder.hold --> <!-- [feature] api:_InvisibleSphereBuilder.hold --> <!-- [feature] api:_DynParamBuilder.hold -->
| `.move_to(pos)`    |  yes |  yes   | Keyframe a new position                              | <!-- [feature] api:_InvisibleWallBuilder.move_to --> <!-- [feature] api:_InvisibleSphereBuilder.move_to -->
| `.move_by(delta)`  |  yes |        | Keyframe a position offset from the previous         | <!-- [feature] api:_InvisibleWallBuilder.move_by -->
| `.radius(r)`       |      |  yes   | Keyframe a new radius                                | <!-- [feature] api:_InvisibleSphereBuilder.radius -->
| `.transform_to(p, r)` |   |  yes   | Keyframe position and radius together                | <!-- [feature] api:_InvisibleSphereBuilder.transform_to -->
| `.invert()`        |      |  yes   | Flip inside-out (contact on the inside)              | <!-- [feature] api:_InvisibleSphereBuilder.invert -->
| `.hemisphere()`    |      |  yes   | Treat as a hemisphere                                | <!-- [feature] api:_InvisibleSphereBuilder.hemisphere -->
| `.param.*`         |  yes |  yes   | The five names below                                 | <!-- [feature] api:_ColliderParamProxy --> <!-- [feature] api:_InvisibleWallBuilder.param --> <!-- [feature] api:_InvisibleSphereBuilder.param -->
| `.delete()`        |  yes |  yes   | Remove this collider; returns `None`                 | <!-- [feature] api:_InvisibleWallBuilder.delete --> <!-- [feature] api:_InvisibleSphereBuilder.delete -->

The cursor starts at frame 1, so `time(1)` raises. **Transfer** refuses a later
key not after **Starting Frame**.

| `.param` name            | Panel label              | Meaning                                                                         |
| ------------------------ | ------------------------ | ------------------------------------------------------------------------------- |
| `friction`               | **Friction**             | Friction coefficient, 0 to 1                                                    | <!-- [feature] prop:ObjectGroup.sand_friction --> <!-- [feature] prop:ObjectGroup.friction --> <!-- [feature] prop:InvisibleColliderItem.friction -->
| `contact_gap`            | **Contact Gap**          | The barrier gap kept between the collider and dynamic geometry                  | <!-- [feature] prop:ObjectGroup.contact_gap --> <!-- [feature] prop:InvisibleColliderItem.contact_gap -->
| `thickness`              | **Thickness**            | Maximum penetration depth. Geometry that sinks deeper passes through the collider | <!-- [feature] prop:InvisibleColliderItem.thickness -->
| `enable_active_duration` | **Active Duration**      | `True` to limit how long the collider acts                                      | <!-- [feature] prop:InvisibleColliderItem.enable_active_duration -->
| `active_duration`        | **Active Until (frame)** | The first Blender frame at which the collider stops acting: a frame number, not a frame count | <!-- [feature] prop:InvisibleColliderItem.active_duration -->

See [Invisible Colliders](../workflow/constraints/colliders.md) for the
timeline.

## Force Fields

<!-- [feature] prop:SCENE_OT_ForceFieldChooseGroups.is_script --> <!-- [feature] prop:SCENE_OT_ForceFieldAddGroup.is_script --> <!-- [feature] prop:SCENE_OT_ForceFieldRemoveGroup.is_script --> <!-- [feature] prop:State.force_field_collection --> <!-- [feature] prop:State.force_field_script -->
**Force Fields** uses the same `solver.param`. Give the **Collection** and
**Script** as datablocks or names; `None` clears them.

```python
import bpy

solver.param.force_field_visualize    = True
solver.param.force_field_preview_resolution = (8, 8, 8)
# solver.param.force_field_collection = bpy.data.collections["Fields"]   # take fields from one collection only

text = bpy.data.texts.new("swirl.py")
text.from_string(
    "def eval(x, y, z, t):\n"
    "    return curl_noise(x, y, z, octaves=2, seed=1, time=t, frequency=0.5)\n"
)
solver.param.force_field_script = text

# Every function and constant a script may use, as the Built-in Functions
# button lists them: [{"section", "name", "signature", "description"}, ...]
print([row["signature"] for row in solver.get_force_field_builtins()])

# Compile the script on the running server, as Compile and Check does.
print(solver.check_force_field_script())
# {'ok': True, 'summary': '...'} or {'ok': False, 'error': ..., 'line': n}
```
<!-- [feature] api:_Solver.get_force_field_builtins -->

<!-- [feature] api:_Solver.check_force_field_script -->
`check_force_field_script()` needs a running server. It raises `RuntimeError`
with no script, no connection, or no answer within `timeout` seconds (default
60).

Fields are evaluated exactly at every vertex. So assigning
`force_field_padding`, `force_field_spacing`, `force_field_time_samples` or
`force_field_max_mb` raises `AttributeError`.

<!-- [feature] api:_Solver.get_force_fields -->
`get_force_fields()` lists the fields **Transfer** considers, without changing
anything:

| Key | Value |
| --- | --- |
| `object` | object name |
| `type`, `type_name` | Blender identifier (`"FORCE"`, `"FLUID_FLOW"`) and Physics tab name |
| `refused` | why **Transfer** would refuse, or `None` |
| `groups` | group uuids it is limited to, or `None` |
| `pushes` | simulated objects it reaches |
| `tracked`, `fluid` | `fluid` for Fluid Flow only |

```python
for field in solver.get_force_fields():
    if field["refused"]:
        print(field["object"], "is refused:", field["refused"])
```

Limit a field object, or `"SCRIPT"`, to some groups. `None` restores all. A
**Static** group or empty list raises `ValueError`:

```python
solver.set_force_field_targets("Turbulence", [cloth])
solver.set_force_field_targets("SCRIPT", None)
print(solver.get_force_field_targets("Turbulence"))   # [cloth.uuid]
```
<!-- [feature] api:_Solver.set_force_field_targets --> <!-- [feature] api:_Solver.get_force_field_targets -->

`force_field_weight` scales fields per group:

```python
cloth.param.force_field_weight = 0.0   # this group ignores every field
```

See [Force Fields](../workflow/params/force_fields.md) for field types and
scripts.

## Fluid Simulators

```python
solver.add_fluid_sim("Air", cell_size=0.03)
solver.set_fluid_emitter("Air", "Vent", velocity=(0.0, 0.0, 2.0))
cloth.param.fluid_sim = "Air"          # "" for none
nozzle = solver.add_air_nozzle("Air", location=(0.0, 0.0, 1.0), speed=8.0)
solver.aim_air_nozzle("Air", nozzle, (1.0, 0.0, 1.0))
solver.resize_air_nozzle("Air", nozzle, 0.08)
solver.set_fluid_sim("Air", vorticity=0.3)
for sim in solver.get_fluid_sims():
    print(sim["name"], [e["object"] for e in sim["emitters"]])
```

Take them out again:

```python
solver.remove_fluid_emitter("Air", "Vent")
solver.remove_fluid_sim("Air")
```

See [Fluid Simulator](../workflow/params/fluid_simulator.md) for every setting.

## Sand

<!-- [feature] op:ppf.convert_to_particle_mesh -->
`solver.convert_to_particle_mesh` (**Convert To Solid Particle Mesh**) replaces
a solid mesh with grains for a **Sand** group. It returns the grain count:

```python
n_grains = solver.convert_to_particle_mesh("Pile", grain_radius=0.01)
sand = solver.create_group("Sand", type="SAND")
sand.add("Pile")
sand.param.sand_particle_mass = 10.0   # grams per grain
```
<!-- [feature] api:_Solver.convert_to_particle_mesh -->

- `extra_spacing` (default `0.0`, **Extra Spacing**): room between grains. <!-- [feature] prop:OBJECT_OT_ConvertToParticleMesh.extra_spacing -->
- `rng_seed` (default `0`, **Random Seed**): a repeatable arrangement. <!-- [feature] prop:OBJECT_OT_ConvertToParticleMesh.rng -->
- The grain radius locks on conversion.
- `ValueError`: missing object, not a mesh, no faces, already particles,
  non-positive `grain_radius`, or no grain fits.

See [Sand-Specific](../workflow/params/material.md#sand-specific).

## Checking the Start Pose

`solver.check_start_pose()` is
[Check Start Pose](../workflow/sim/simulating.md#check-start-pose). It needs no
connection:

```python
report = solver.check_start_pose()
if not report["clean"]:  # faults, or something not tested
    print(report["crossing"], report["too_close"])
    print(report["off_pattern"], report["over_strain"])
print(report["not_checked"])   # what the check left out
```

`ValueError` is raised when:

- the timeline is off the **Starting Frame**;
- no object in an active group can be checked;
- a capture, bake or transfer is running.

## Deformation Captures

<!-- [feature] api:_Solver.recapture_all_deformations --> <!-- [feature] api:_Solver.clear_all_deformations -->
`solver.recapture_all_deformations()` is **Re-capture All Deformations**;
`solver.clear_all_deformations()` is **Clear All Deformations**.

<!-- [feature] api:_Solver.is_capture_running -->
`solver.recapture_all_deformations(wait=True)` returns when every capture is
written. Blender does not respond meanwhile. It also works in `--background`:

```python
solver.recapture_all_deformations(wait=True)
solver.transfer_data()
```

Without `wait`, captures run on Blender's event loop, and the call returns after
the first starts. A running script blocks the rest, and `--background` captures
nothing. So schedule dependent work from a timer, gated on
`solver.is_capture_running()`:

```python
import bpy

def transfer_when_captured():
    if solver.is_capture_running():
        return 0.1          # check again in 100 ms
    solver.transfer_data()
    return None

solver.recapture_all_deformations()
bpy.app.timers.register(transfer_when_captured)
```

Both raise `ValueError` with nothing to do, or while a capture or bake runs. See
[Static Objects](../workflow/scene/static_objects.md).

## More from Python

- [Tailoring Seams](../workflow/tailor.md):
  `sew_seam`, `get_seams`, `suggest_seams` and the finished view.
- [Mesh Cleaning](../workflow/scene/mesh_cleaning.md): `scan_meshes` returns its
  report; repairs take object names and return `solver`.
- [Exporting](../workflow/sim/exporting.md): `export_usd`, `export_alembic`,
  `get_unexportable_curves`.
- [Blender Python API Reference](python_api_reference.rst): every method.

## Fallback: Raw Operator Dispatch

An unknown `solver` attribute calls `bpy.ops.zozo_contact_solver.<name>`, or
raises `AttributeError` if there is no such operator:

```python
# Equivalent to bpy.ops.zozo_contact_solver.transfer_data()
solver.transfer_data()

# Keyword args are forwarded as the operator's properties.
solver.set(key="project_name", value="hero_shot")
```

### Setting One Property

<!-- [feature] prop:ZOZO_CTS_OT_Set.group_uuid -->
<!-- [feature] op:zozo_contact_solver.set -->
`solver.set` runs the buttonless **Set Property** operator. `value` is a string
converted to the type of property `key`. A float that is `nan`, `inf` or past
single precision is refused with a `RuntimeError`. With `group_uuid` (**Group UUID**) it
sets a group property; otherwise a scene or connection setting.

### MCP Tools as Operators

Every [MCP](mcp.md) tool has a matching operator, with these limits:

- It returns only the operator status. `get_*`, `list_*` and status tools give
  no data; use the fluent methods or MCP.
- List and dict arguments are JSON strings:

  ```python
  import json

  solver.add_objects_to_group(group_uuid=cloth.uuid, object_names=json.dumps(["Shirt"]))
  ```
- Numbers pass as single-precision floats, read as that float's decimal
  (`0.01`, not `0.0099999997`).
- Job tools (`connect`, `transfer_data`, `run_simulation`, `fetch_animation`)
  return once started; the job runs on the event loop. A refusal raises
  `RuntimeError`.

## See Also

- [Pins and Operations](../workflow/constraints/pins.md): `spin`, `scale`,
  `torque`, center modes.
- [Dynamic Parameters](../workflow/params/dynamic.md): keyframing and `.dyn()`.
- [Object Groups](../workflow/scene/object_groups.md): group types.
- [Snap and Merge](../workflow/constraints/snap_merge.md): merge pairs and
  stitches.
- [Invisible Colliders](../workflow/constraints/colliders.md): walls, spheres.
- [Force Fields](../workflow/params/force_fields.md): types, script, targets.
- [Mesh Cleaning](../workflow/scene/mesh_cleaning.md),
  [Exporting](../workflow/sim/exporting.md): repairs and exports.
- [MCP Server](mcp.md): the same surface for agents.

:::{admonition} Under the hood
:class: toggle

The fluent API is proxies that call operators and read scene state:

- Writing `solver.param` goes through `zozo_contact_solver.set`, hence
  `RuntimeError` for unknown names.
- An older file's keyframe list (`state.dyn_params`) becomes animation curves
  when the file is opened.
- A list entry with a later key at or before **Starting Frame** cannot
  convert. It stays, and **Transfer** refuses it by name.
- Collider `.time()` frames are tracked per builder and must strictly increase.

<!-- [feature] prop:SCENE_OT_ForceFieldAddGroup.group -->
<!-- [feature] api:_Group --> <!-- [feature] api:_Pin --> <!-- [feature] api:_Solver -->
For type hints, import from `ops.api`, for example (**User Default**)
`from bl_ext.user_default.ppf_contact_solver.ops.api import Group, Pin`. Public
names: `Solver`, `Group`, `Pin`, `Curve`, `SceneParam`, `GroupParam`,
`ColliderParam`, `DynParam`, `Wall`, `Sphere`. Proxy classes are private; rely
on the attributes and methods here, not `isinstance`.
:::
