# 🌀 Force Fields

<!-- [feature] hint:_draw_force_fields.no_force_field_objects -->
Blender force field objects can act on simulated objects: **Force**, **Wind**,
**Vortex**, **Turbulence**, **Magnetic**, **Harmonic**, **Drag**, image
**Texture**, and **Fluid Flow**. The solver evaluates each exactly at every
vertex, with no grid or resolution. A Python [script](#script) covers other
motion.

The settings are in the **Force Fields** box of **Scene Configuration**, plus one
slider per object group.

```{figure} ../../images/force_fields/panel.png
:alt: Scene Configuration panel with the Force Fields box expanded. An empty Collection field is at the top, followed by two field rows, Turbulence and Wind, each with a check mark and an Apply to All Groups checkbox. A Script box shows a text named force_field.py, a Built-in Functions button, Apply to All Groups, a grayed-out Compile and Check button and the line Connect to a server to check the script. A Visualize box below has Visualize on and a Preview Resolution of 8, 8, 8
:width: 500px

The **Force Fields** box with two field objects, a script, and **Visualize**
on. **Compile and Check** is grayed out until the add-on is connected to a
running server.
```
<!-- [feature] op:solver.force_field_check -->

## Adding a Field

1. Use **Add > Force Field**, or **Physics > Force Field** on an existing object.
   Move and keyframe it like any object.
2. Set its type and settings in the **Physics** tab.
3. Open the **Force Fields** box in **Scene Configuration**.

Rows read `<object name>: <field type>`, with a check mark, or a warning triangle
and reason. A warning stops **Transfer**: fix or remove the field. With no
fields, the box reads **No force field objects**.

**Collection** limits the list to a collection and its children; empty means all.

## What Each Field Does

| Field          | What it does to the simulated objects |
| -------------- | ------------------------------------- |
| **Force**      | Pushes from the center (Plane shape: from the plane); negative **Strength** pulls. **Strength** is in m/s². |
| **Wind**       | Blows air along its Z axis at **Strength** m/s. Acts through air drag, so faces toward the flow get more. Needs **Air Drag** above 0. |
| **Vortex**     | Swirls around its Z axis. **Inflow** damps velocity. |
| **Turbulence** | Smooth random pushes with swirls **Size** across (**Size** above 0). **Strength** in m/s². |
| **Magnetic**   | Pushes at right angles to motion, so resting surfaces feel nothing. |
| **Harmonic**   | Spring toward the center with **Rest Length** (Plane: toward the plane, ignoring it), critically damped by **Harmonic Damping**. Negative **Strength** pushes away. |
| **Drag**       | Slows with **Linear Drag** and **Quadratic Drag**. **Strength** is not read. |
| **Texture**    | See [Image Texture Fields](#image-texture-fields). |
| **Fluid Flow** | See [Fluid Flow](#fluid-flow). |

**Strength** is per unit mass, so it moves light and heavy fabrics alike.
Blender's is a force; the two agree at mass 1. Lengths are in scene units, time
in seconds.

**Turbulence looks different from Blender's own.** Turbulence and any field's
**Noise Amount** use the solver's own random pattern. **Size**, **Strength**,
**Noise Amount**, and **Seed** mean the same.

The solver reads:

- **Settings**: **Shape** (Point or Plane), **Strength**, **Noise Amount**,
  **Seed**, **Global**, and Turbulence **Size**.
- **Flow**: Vortex (**Inflow**) and Fluid Flow only. A Wind's **Flow** adds
  nothing.
- **Falloff**: **Shape** (Sphere, Tube, Cone), **Z Direction** (one side only),
  **Power**, **Min Distance**, **Max Distance**.
  - Tube and Cone also use **Radial** settings (Cone: angles in degrees).
- **Gravitation**: multiplies by 1/d², unbounded. A vertex at the center or plane
  stops the run, naming the field.
- The type's settings above.

:::{note}
**Transfer** stops, naming the object, on unsupported settings:

| Kind | Refused |
|---|---|
| Field types | **Charge**, **Boid**, **Lennard-Jones**, or **Curve Guide** (no effect on Blender cloth either) |
| Shapes | Other shapes or falloffs |
| Settings | **Flow** above 0, except Wind, Vortex, and Fluid Flow |
| | **Multiple Springs** (Harmonic), **2D**, or **Absorption** |
| | **Affect Location** off |
| | **Apply Density**, except on Fluid Flow |
| Values | Turbulence **Size** 0 |
| | Zero or negative scale |
| | Wind with **Air Drag** 0 |
:::

Fields that keyframes, drivers, parents, or constraints can move are sampled
every solve frame. **Transfer** then steps the timeline once. Other fields are
read once, so their settings must not change during the solve.

### Image Texture Fields

A **Texture** field pushes by an image:

- RGB mode: 0.5 minus pixel color, times **Strength** (m/s²).
- Gradient and Curl: differences **Nabla** apart.
- The image spans x and y from -1 to 1 scene units, in world coordinates, or
  local with **Use Coordinates**.
- Extensions: Extend, Repeat, Clip, Clip Cube.
- Color spaces: sRGB, Non-Color, Linear Rec.709.

**Transfer** refuses, with a reason:

| About | Refused |
|---|---|
| Source | No texture or image; procedural or node-driven textures |
| | Image sequences, movies, tiled (UDIM), or Render Result images |
| | Other color spaces |
| Texture settings | The Checker extension; **Root Texture Coordinates** |
| | Non-default **Flip Axis**, **Crop**, **Filter Size**, **Calculate Alpha** |
| | Non-default **Brightness**, **Contrast**, **Saturation**, color factors, color ramp |
| | Non-default **Repeat** or **Mirror** under the Repeat extension |
| Transform | With **Use Coordinates**, a sheared transform (rotated child of a non-uniformly scaled parent) |

### Fluid Flow

A **Fluid Flow** field pushes each vertex toward the fluid velocity at
**Strength** per second, solved implicitly. With **Flow** 1 the surface relaxes
toward it. **Apply Density** weighs the push by smoke density. Nothing acts
outside the fluid's box, damping included. **World Scaling** and **Time Scale**
apply.

Set **Domain Object** to one of:

- **A Mantaflow gas domain**, baked with Cache Type **All** or **Modular** over
  all solve frames. Its own **Time Scale** applies. **Transfer** refuses:
  - Replay cache; unbaked or partly baked domain;
  - liquid domain; **Adaptive Domain**; a modifier after the Fluid modifier;
  - a domain the view layer does not evaluate (viewport-disabled, excluded
    collection, **Show in Viewport** off);
  - **Apply Density** with **Noise**.
- **A Volume object** whose Velocity settings name a vector or three component
  grids.
  - Velocity is read in **Velocity Unit** × **Velocity Scale**. A `density` grid
    serves **Apply Density**.
  - **Transfer** refuses modifiers on the Volume, shearing, mirroring, or
    flattening transforms, and files in a fluid domain's cache (point at the
    domain).

Set **Noise Amount** and **Wind Factor** to 0 and **Absorption** off; Fluid Flow
refuses them.

The field's row shows source, current frame, grid resolution, and a memory bound
for **Transfer**, or the refusal reason. **Transfer** reads every solve frame, so
later-frame or voxel problems appear there.

Messages and fixes:

| Message | Fix |
|---|---|
| *names no velocity grid*, *holds no grid named '...'* | Set **Velocity Grid** to a listed grid. |
| *the velocity grid ... is ..., not ...* (or *the density grid*) | Pick a grid of that type. |
| *is a Mantaflow cache file* | Point at its fluid domain. |
| *Apply Density is on and ... holds no density grid* | Turn **Apply Density** off, or supply a `density` grid. |
| *... past the ... a transfer carries* | Lower domain resolution, shorten the solve, or use a smaller image. With no fluid or image, send a smaller scene. Prune or clip stray Volume voxels. |
| Image *has no pixels* | Use another image. |
| Image *reads a color float32 cannot hold* | Make colors finite, or turn off **Use Alpha**. |

## Script

1. In the **Script** box, pick a text, or click **+** (**New Script**) for a <!-- [feature] op:scene.force_field_new_script -->
   template `force_field.py`.
2. Edit it in the Text Editor.
3. Click [**Compile and Check**](#compile-and-check).

```python
import math


def eval(x, y, z, t):
    r = math.hypot(x, y) + 1e-6
    swirl = 2.0 * math.sin(2.0 * t)
    return (-y / r * swirl, x / r * swirl, 0.0)
```

`x, y, z` is a world point in scene units; `t` is seconds since start. Return
`(ax, ay, az)` in m/s² along Blender's axes. It is evaluated at every vertex and step, on top of field
objects.

Allowed Python:

| Kind | Allowed |
|---|---|
| Import | `import math`, the only import. Angles are in radians. |
| `math` functions | `math.sqrt`, `math.sin`, `math.cos`, `math.tan`, `math.asin`, `math.acos`, `math.atan`, `math.atan2`, `math.sinh`, `math.cosh`, `math.tanh` |
| | `math.exp`, `math.log`, `math.pow`, `math.hypot`, `math.fabs`, `math.floor`, `math.ceil` |
| `math` constants | `math.pi`, `math.e`, `math.tau` |
| Operators and statements | `+ - * / // % **`, comparisons, `and`, `or`, `not`, `if` / `elif` / `else`, `x if c else y`, local variables |
| Loops | `for i in range(n)` with a literal integer `n`, unrolled (at most 4096 iterations), without `return` inside |
| Built-ins | `abs`, `min`, `max`, `float`, and the [noise](#built-in-noise) below |

<!-- [feature] op:scene.force_field_builtins -->
Every path must end with `return (ax, ay, az)`. **Built-in Functions** lists all
functions. **Compile and Check** refuses others and names the available ones.

```{figure} ../../images/force_fields/builtins.png
:alt: The Built-in Functions popup. It states the form of eval and the allowed statements, then lists the noise functions and their settings, the math functions, the math constants and the Python builtins.
:width: 560px

The **Built-in Functions** popup.
```

### Built-in Noise

- `noise(x, y, z, octaves=1, seed=0, time=0.0, frequency=1.0, decay=0.0)`: a
  smooth random value, about -1 to 1.
- `curl_noise(x, y, z, octaves=1, seed=0, time=0.0, frequency=1.0, decay=0.0)`:
  a divergence-free random vector (points neither gather nor spread). Use
  `return curl_noise(...)` or `cx, cy, cz = curl_noise(...)`.

| Setting     | What it does                                                                                  |
| ----------- | --------------------------------------------------------------------------------------------- |
| `octaves`   | Detail layers, a literal whole number 1 to 8.                                                 |
| `seed`      | Picks a random pattern.                                                                       |
| `time`      | Pass `t` to animate; else the pattern is still.                                               |
| `frequency` | Changes per second, in place rather than sliding.                                             |
| `decay`     | Fade: multiplied by `exp(-decay * time)`. 0 never fades.                                      |

Multiply for strength; scale the position for swirl size:

```python
def eval(x, y, z, t):
    # Swirls about half a meter across, changing about once a second and
    # fading to a third of their strength after two seconds.
    cx, cy, cz = curl_noise(2.0 * x, 2.0 * y, 2.0 * z, octaves=3, seed=7,
                            time=t, frequency=1.0, decay=0.55)
    return (5.0 * cx, 5.0 * cy, 5.0 * cz)
```

**Turbulence** fields use the same noise as `noise` (three independent copies,
one octave, no time). So animate their **Strength** or location. **Visualize**
uses the same algorithm, so arrows match the solve.

### Compile and Check

It compiles the script on the server without transferring. It needs a chosen
script and a connected, running server. Otherwise it is gray, saying why:

- **Choose or create a script first**
- **Connect to a server to check the script**
- **Start the server to check the script**

The status line shows:

- **Checking...**, or **Not checked since the last edit**; <!-- [feature] hint:_draw_force_fields.not_checked_since_the_last_edit -->
- **OK** plus a summary;
- the problem and line, such as `Line 3: 'Import' statements are not supported;
  see the force field script subset`. A bad import reads `only 'import math' is
  allowed`.

The answer stays until the text is edited.

## Choosing Which Groups a Field Pushes

Fields and the script push every simulated group by default. To limit one:

<!-- [feature] op:scene.force_field_choose_groups -->
1. Untick **Apply to All Groups**. On a never-limited field, this is the
   **Choose Groups** button. <!-- [feature] prop:State.force_field_script_all --> <!-- [feature] prop:ForceFieldTarget.apply_all --> <!-- [feature] list:SCENE_UL_ForceFieldGroups --> <!-- [feature] prop:ForceFieldTarget.groups_index --> <!-- [feature] prop:State.force_field_script_groups_index -->
2. Click **+** (**Add Group**) for each group. <!-- [feature] op:scene.force_field_add_group -->
3. To drop one, select it and click **-** (**Remove Group**). <!-- [feature] op:scene.force_field_remove_group -->

The script has its own checkbox and list in the **Script** box, once a script is
chosen. Over [MCP](../../integrations/mcp.md), use
`set_force_field_targets(source, group_uuids)`. `source` is a field name or
`"SCRIPT"`; omit `group_uuids` for all groups.

Renames and deletions update the lists. **Static** groups cannot be added.

| Case | Box shows | **Transfer** |
|---|---|---|
| Unticked, empty list | **Choose at least one group** | Stops, naming the field. | <!-- [feature] hint:_draw_force_field_targets.choose_at_least_one_group -->
| Listed group became Static | `group 'Floor' is Static, and colliders ignore force fields` | Refuses until you remove the row. |
| Reached groups hold no object | *Pushes no object: assign objects to the groups it reaches* | `Force field 'Wind' pushes no object: assign objects to the groups it reaches` |

## Visualize

1. Tick **Visualize** to draw arrows. They need a simulated group with objects.
2. Set **Preview Resolution** (arrows along X, Y, Z): default 8 8 8, range 2 to <!-- [feature] prop:State.force_field_preview_resolution -->
   48. The line below reads like `512 arrows at the current frame, drawing only`.

What the arrows show:

- Arrow colors: orange (acceleration), blue (Wind air velocity), purple
  (script).
- Arrows follow the current frame.
- Each color is scaled to its strongest arrow, so lengths do not compare between
  colors or show absolute strength.
- Resolution affects drawing only.
- **Hide all directional arrows** in
  [Visualization](../../getting_started/tour.md#visualization) hides them with
  gravity, wind, and velocity arrows.

What is not drawn, or drawn differently:

- Undrawable fields are named under *Not drawn:* with the reason.
- Blender runs only scripts inside the script subset, since a `.blend` may come from anyone.
  Another one is named there with its line.
- A costly script is drawn at fewer points.

## Per-Group Weight

<!-- [feature] prop:ObjectGroup.force_field_weight -->
**Force Field Weight** is in each group's **Material Params**, below **Allow
Intersections**. **1** applies fields as authored, **0** none, above 1 amplifies
(slider max 2). It cannot be keyframed. **Static** groups have none.

Pinned vertices:

- Fixed pin: ignores fields.
- **Pull** pin: ignores Force, Vortex, Turbulence, and script pushes, like
  gravity. Wind still acts through air drag.

## Python / MCP API

Python sets the same settings, targets, and script, lists field status, and lists
built-ins (see
[Force Fields section of the Python API page](../../integrations/python_api.md#force-fields)).

[MCP](../../integrations/mcp.md) tools:

- `get_force_field_settings`: settings, field status, and last script check.
  Status is `type`, `refused`, `groups`, `pushes`, `tracked`, and (Fluid Flow)
  `fluid`.
- `set_force_field_settings`: see below.
- `set_force_field_targets`
- `check_force_field_script`

| Argument             | Panel                                                                               |
| -------------------- | ----------------------------------------------------------------------------------- |
| `collection`         | **Collection**                                                                      |
| `script_text`        | Name of the Text chosen in the **Script** box                                       |
| `script_source`      | Source of that Text, or of a new `force_field.py` when none is chosen               |
| `new_script`         | **+** (**New Script**): creates and chooses a template Text                         |
| `visualize`          | **Visualize**                                                                       |
| `preview_resolution` | **Preview Resolution**                                                              |

An empty `collection` or `script_text` clears it. There are no sampling box,
spacing, time sampling, or size limit settings.

`check_force_field_script` returns at once, unlike Python. Poll
`get_force_field_settings` until `check_running` is false. Then read `check`:
`ok`, and `summary` or `error` with `line`. `check` is null if the script changed
since the last check, was never checked, or none is chosen. The settings
result also lists callable functions under `script_builtins`. See
[Scene Setup via MCP](../../integrations/mcp_scene_setup.md).

:::{admonition} Under the hood
:class: toggle

- A field reaches the solver as settings plus per-frame samples of position,
  orientation, and animatable values (once, if nothing can animate it). Nothing
  is sent per vertex.
- Pushes add an acceleration to each unpinned vertex's inertial target, like
  gravity. This happens once per step, at the step's start position.
- **Drag**, **Harmonic**, **Fluid Flow**, and **Vortex** damping are solved
  implicitly instead.
- Wind becomes an air velocity in air drag, which also acts on **Pull** pins.
- Fields do not act during **Inactive Momentum Frames**.
- **Visualize** computes script noise in the add-on, matching the solver to
  float32 rounding.
- Only Fluid Flow sends a volume: sparse blocks of velocity and density per
  frame, keeping nonzero blocks.
- World Scaling does not change push strength; strengths are physical, like
  gravity.
:::
