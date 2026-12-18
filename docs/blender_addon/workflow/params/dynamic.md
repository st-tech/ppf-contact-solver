# ⏱️ Dynamic Parameters

<!-- [feature] list:SCENE_UL_DynParamsList --> <!-- [feature] list:SCENE_UL_DynParamKeyframesList -->
**Dynamic parameters** are settings that change mid-simulation. Keyframe their sliders in **Scene Configuration**.

## UI Walkthrough

1. Move the playhead to a frame.
2. Set the value, hover over the field and press `I`, or right-click and choose **Insert Keyframe**.
3. Move to another frame, change the value and key it again.

Retime or delete keys in the Graph Editor. With **Preview Direction** on, gravity and wind arrows show the value at the playhead.

[Material sliders](material.md#keyframes) are keyed the same way.

### Step Functions

**Constant** interpolation holds a key's value until the next key; smooth interpolation ramps. Example: gravity points down, then flips at frame 90.

1. At frame 60, key **Gravity** at, for example, `(0, 0, -9.8)`.
2. In the Graph Editor or Dope Sheet, select that key, press `T` and choose **Constant**.
3. At frame 90, set **Gravity** to `(0, 0, 9.8)` and key it.

Keys one frame apart behave the same with any interpolation.

## Supported Parameters

| Slider in Scene Configuration | Python property | Value |
| --- | --- | --- |
| **Gravity (m/s²)** | `gravity_3d` | XYZ vector |
| **Direction** and **Strength (m/s)** in the **Wind** box | `wind_direction`, `wind_strength` | XYZ vector and scalar; keying either animates the wind | <!-- [feature] prop:State.wind_strength --> <!-- [feature] prop:DynParamKeyframe.wind_strength_value -->
| **Air Density (kg/m³)** | `air_density` | scalar |
| **Air Friction** | `air_friction` | scalar |
| **Vertex Air Damping** in **Advanced Params** | `vertex_air_damp` | scalar |
| **Step Size** | `step_size` | scalar |

<!-- [feature] prop:State.line_search_max_t --> <!-- [feature] prop:State.cg_tol -->
Only these and animatable material sliders take keyframes. All other settings, including **PCG Tolerance**, **Line Search Max T** and **Inactive Momentum Frames**, are read once at the **Starting Frame**. The playhead does not affect **Transfer**.

**Transfer** stops on:

| Problem | Message names | Remedy |
| --- | --- | --- |
| A keyframe on a setting that offers none | data path | Delete it. |
| A driver on any add-on setting, the six above included | data path | Remove it and keyframe instead. |
| A keyframe inside an NLA strip | data path, strip, track | Move the keys into the scene's active action. |
| A wind keyframe with `(0, 0, 0)` **Direction** and nonzero **Strength** | frame | Give a direction, or zero strength. |

Only the scene's active action is sampled.

## Blender Python API

Key a setting on the add-on state with `keyframe_insert`, using the property names above:

```python
import bpy

state = bpy.context.scene.zozo_contact_solver.state

# Flip gravity at frame 60.
state.gravity_3d = (0, 0, -9.8)
state.keyframe_insert(data_path="gravity_3d", frame=60)
state.gravity_3d = (0, 0, 9.8)
state.keyframe_insert(data_path="gravity_3d", frame=61)

# Ramp the wind up between frames 30 and 60.
state.wind_direction = (0, 1, 0)
state.wind_strength = 0.0
state.keyframe_insert(data_path="wind_strength", frame=30)
state.wind_strength = 5.0
state.keyframe_insert(data_path="wind_strength", frame=60)
```

`keyframe_insert` uses Blender's default interpolation. To hold values, set the curve's key points to `CONSTANT`:

```python
anim = bpy.context.scene.animation_data
for layer in anim.action.layers:
    for strip in layer.strips:
        for fc in strip.channelbag(anim.action_slot).fcurves:
            if fc.data_path == "zozo_contact_solver.state.gravity_3d":
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"
```

### The `dyn()` Builder

`solver.param.dyn(...)` records keyframes in a list the panel does not show, not in animation curves.

- An animation curve on the same setting wins over the list.
- Adding a list keyframe to such a setting raises `ValueError`. Use one method per setting.
- On opening a `.blend`, entries with two or more keyframes become curves and leave the list. One exception is under **Keyframe list conversion** below.
- It accepts `gravity`, `wind`, `air_density`, `air_friction` and `vertex_air_damp`, not `step_size`.

Methods return `self`, so they chain:

- `time(f)` moves the cursor to frame `f`. It starts at 1 and must only move forward.
- `hold()` adds a keyframe repeating the previous value, making a step.
- `change(value)` adds a keyframe with a new value. For wind, use `change(direction, strength=...)`.

The first list keyframe is the value at the **Starting Frame**. **Transfer** refuses a later keyframe at or before the **Starting Frame**, or not after the previous one. The message names the parameter and frame.

The import below needs the add-on in the **User Default** repository. For a remote repository, see [Blender Python API: Import](../../integrations/python_api.md#import).

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

# Flip gravity at frame 60.
solver.param.dyn("gravity").time(60).hold().time(61).change((0, 0, 9.8))

# Turn wind on at frame 30.
solver.param.dyn("wind").time(30).hold().time(31).change((0, 1, 0), strength=5.0)

# Ramp air density to 0.005 by frame 100 (no hold -> linear).
solver.param.dyn("air_density").time(100).change(0.005)

# Remove the list entry for gravity, initial keyframe included.
solver.param.dyn("gravity").clear()
```

`clear()` empties only the list. For converted curves, use the Graph Editor.

:::{warning}
The builder takes **frames**, not seconds: in `.time(60)`, `60` is a frame. The notebook frontend's `session.param.dyn()` takes seconds.
:::

See the [Python API page](../../integrations/python_api.md#dynamic-parameters).

### From MCP

Three [MCP](../../integrations/mcp.md) tools key the sliders, like **Insert Keyframe**:

- `set_scene_keyframe(setting, frame, value)` sets and keys a value at `frame`, replacing any key there.
  - `setting` is `gravity`, `wind_direction`, `wind_strength`, `air_density`, `air_friction`, `vertex_air_damp` or `step_size`.
  - `gravity` and `wind_direction` take `vector` (`[x, y, z]`) instead of `value`.
  - `interpolation` is the Graph Editor's **Interpolation Mode** (`T`): `CONSTANT` for steps, or `LINEAR`, `BEZIER`, `SINE`, ... Omitted, Blender's default applies.
  - `easing` is the Graph Editor's **Easing** (`Ctrl+E`): `AUTO`, `EASE_IN`, `EASE_OUT` or `EASE_IN_OUT`. It needs an easing interpolation such as `SINE`; with `CONSTANT`, `LINEAR` or `BEZIER` it is refused.
  - It refuses out-of-range values, and `gravity` while **Take Gravity from Scene** is on.
  - It also refuses a setting whose list entry has two or more keyframes. Drop that entry with `remove_dynamic_param`.
- `list_scene_keyframes` reports keyable settings and keys, with `interpolation` and `easing`. Either is `MIXED` when a vector key's components differ.
- `remove_scene_keyframe(setting, frame)` removes one key. With none left, the value holds for the whole solve.

Five tools edit the `dyn()` list instead, and **Transfer** checks it the same way. `param_type` is `GRAVITY`, `WIND`, `AIR_DENSITY`, `AIR_FRICTION` or `VERTEX_AIR_DAMP`. **Step Size** has no entry.

| Tool | Effect |
| --- | --- |
| `add_dynamic_param` | Starts an entry with an initial keyframe at frame 1. Refuses a second entry. One keyframe alone changes nothing. | <!-- [feature] tool:add_dynamic_param -->
| `add_dynamic_param_keyframe` | Adds a keyframe at `frame` (1 or later); refuses a taken frame. Takes `gravity` (`GRAVITY`), `wind_direction` with `wind_strength` in m/s (`WIND`) or `value`. Optional `use_hold` repeats the previous value. | <!-- [feature] tool:add_dynamic_param_keyframe -->
| `remove_dynamic_param_keyframe` | Removes a keyframe, except the initial one. | <!-- [feature] tool:remove_dynamic_param_keyframe -->
| `remove_dynamic_param` | Removes the entry. | <!-- [feature] tool:remove_dynamic_param -->
| `list_dynamic_params` | Lists entries and keyframes. | <!-- [feature] tool:list_dynamic_params -->

No panel draws this list. Python operators:

- **Add Dynamic Parameter**, `bpy.ops.scene.add_dyn_param(param_type="GRAVITY")`: adds and selects an entry; refuses duplicates. <!-- [feature] op:scene.add_dyn_param -->
- **Remove Dynamic Parameter**, `bpy.ops.scene.remove_dyn_param()` <!-- [feature] op:scene.remove_dyn_param -->
- **Add Keyframe**, `bpy.ops.scene.add_dyn_param_keyframe()`: at the current frame.
- **Remove Keyframe**, `bpy.ops.scene.remove_dyn_param_keyframe()`: never removes the initial one.

The last three act on the selection, `state.dyn_params_index`.

:::{admonition} Under the hood
:class: toggle

**Solver keys**

| Python property | `dyn()` key | Solver key |
| --- | --- | --- |
| `gravity_3d` | `gravity` | `gravity` |
| `wind_direction`, `wind_strength` | `wind` | `wind` |
| `air_density` | `air_density` | `air-density` |
| `air_friction` | `air_friction` | `air-friction` |
| `vertex_air_damp` | `vertex_air_damp` | `isotropic-air-friction` |
| `step_size` | (none) | `dt` |

**Keyframe list conversion**

An entry's first keyframe becomes a key at the **Starting Frame**, and a hold becomes a **Constant** segment. An entry with a later keyframe at or before the **Starting Frame** stays in the list. **Transfer** refuses it by name.

**Encoding rules**

Each keyframed setting is sent as `(time_seconds, value, is_hold)` entries under its solver key.

- It is sampled once per frame over the solve's range. Samples on a straight line between neighbors are dropped.
- Time is `(frame - starting frame) / (FPS x Time Scale)`.
- Gravity and wind convert from Blender's Z-up to the solver's Y-up.
- Wind is sent as normalized `direction × strength`. A zero direction is accepted only with zero strength.
- A curve on **Inactive Momentum Frames** is refused. The solver reads it as an on/off flag.
- `is_hold` is `False` for sampled curves. List entries with under two keyframes are dropped, so the global value applies.
:::
