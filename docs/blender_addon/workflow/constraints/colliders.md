# 👻 Invisible Colliders

Invisible colliders are walls and spheres that act as collision boundaries. Use
them for ground planes, containers, bowls, cages, and test rigs.

They have no mesh or modifier and ignore render and viewport visibility. They are
saved with the `.blend` file.

## Adding a Collider
<!-- [feature] list:SCENE_UL_InvisibleCollidersList --> <!-- [feature] prop:State.invisible_colliders_index -->

1. Open the sidebar (<kbd>N</kbd>) in the 3D viewport and select the add-on tab.
2. In **Scene Configuration**, expand the **Invisible Colliders** box.
3. Click **Add** (plus icon, **Add Invisible Collider**) and choose **Wall** or <!-- [feature] op:scene.add_invisible_collider -->
   **Sphere**.

The new collider:

- Appears above the **Add** / **Remove** row, as `Wall 1`, `Sphere 1`, and so
  on (lowest unused number).
- Gets an **Initial** keyframe: its state at the **Starting Frame**, read from
  the properties box. It cannot be deleted.

Selecting a collider opens a **properties box**:

- **Wall**: **Name**, **Position**, **Normal**, **Contact Gap**, **Friction**,
  **Max Penetration Depth**, **Active Duration**. <!-- [feature] prop:InvisibleColliderKeyframe.position --> <!-- [feature] prop:InvisibleColliderItem.position --> <!-- [feature] prop:InvisibleColliderItem.normal -->
- **Sphere**: **Name**, **Position**, **Radius**, **Invert**, **Hemisphere**,
  **Contact Gap**, **Friction**, **Max Penetration Depth**, **Active Duration**. <!-- [feature] prop:InvisibleColliderItem.hemisphere --> <!-- [feature] prop:InvisibleColliderItem.invert --> <!-- [feature] prop:InvisibleColliderItem.name -->

Turning **Active Duration** on adds **Active Until (frame)**. See
[Types and Options](#types-and-options). Sphere rows show `(Inv)`, `(Hemi)` or
`(Inv, Hemi)` while those options are on.

<!-- [feature] op:scene.remove_invisible_collider -->
To remove one, select it and click **Remove** (**Remove Invisible Collider**). It
is grayed out with no selection.

After adding, removing, or editing colliders, click **Update Params**
(no new **Transfer** needed; see
[Running the Simulation](../sim/simulating.md)). The checks on this page run
then, and at **Transfer**.

```{figure} ../../images/invisible_colliders/sub_panel.png
:alt: Scene Configuration panel with the Invisible Colliders box expanded. The list holds Wall 1 (selected) and Sphere 1, each with an open preview eye, the properties box shows the fields of Wall 1, and the keyframe list below holds one entry, Frame 1 (Initial).
:width: 500px

The **Invisible Colliders** box with two entries (`Wall 1` and `Sphere 1`)
and the properties box open for the selected wall (**Name**, **Position**,
**Normal**, **Contact Gap**, **Friction**, **Max Penetration Depth**, **Active
Duration**). Below, the keyframe list shows the automatic **Frame 1
(Initial)** keyframe. Both preview eyes are open, so both colliders draw in
the viewport.
```

## Preview Overlay

Each row's eye icon toggles a viewport **Preview** of the collider.

- Colliders from the **Add** menu, Python, or MCP start with it on.
  Scene-profile colliders start hidden.
- It follows edits and keyframes as you scrub.
- It disappears once the current frame reaches **Active Until (frame)**.
- [MCP](../../integrations/mcp.md): `set_viewport_preview(collider_index, show)`.

### Interpreting the Arrows

Arrows point toward the free side, where dynamic vertices stay:

```{figure} ../../images/invisible_colliders/collider_variants.svg
:alt: Five side-by-side schematics. Wall: a flat plane patch with dashed outlines going to infinity and one blue arrow along its Normal; dynamic geometry stays on the arrow side. Sphere (default): a circle with outward-pointing arrows; dynamic geometry stays outside. Sphere with Invert: the same circle with inward-pointing arrows converging at the center; dynamic geometry stays inside. Sphere with Hemisphere: a lower half circle plus a cylinder rising to infinity from the equator, with outward arrows on both parts; dynamic geometry stays outside that shape. Sphere with Invert and Hemisphere: the same shape with inward arrows; dynamic geometry stays inside, so it catches objects that fall in from above.
:width: 880px

The five variants as schematics. In every panel the blue (outward) or purple
(inward) arrow points toward the free side. Anything on the other side is
projected back across the surface. Dashed outlines mean the surface continues
to infinity. The viewport draws
arrows only at the cardinal points (see the sphere description below), while
the schematic draws more along the hemisphere's cylinder and labels that
cylinder a capsule.
```

- **Wall.** One arrow along **Normal**. Points on the other side are projected
  back across the plane. The grid is a patch at **Position**; dashed outlines
  mean the plane is infinite.

  ```{figure} ../../images/invisible_colliders/preview_wall.png
  :alt: A wall collider previewed in the viewport, a flat grid at the origin with a single upward normal arrow
  :width: 520px

  A floor wall (**Position** `(0, 0, 0)`, **Normal** `(0, 0, 1)`). The arrow
  shows that dynamic geometry stays on the +Z side.
  ```

- **Sphere.** Six arrows at ±X, ±Y, ±Z; a hemisphere has five (no +Z). Arrows
  point out, or in with **Invert** (mostly hidden by the wireframe).
  **Hemisphere** draws the lower half plus a cylinder rising from the equator.

```{figure} ../../images/invisible_colliders/preview_spheres.png
:alt: Three sphere colliders side by side in the viewport: a green sphere with outward arrows, a pink inverted sphere, and a blue hemisphere drawn as a lower half with a cylinder rising from it
:width: 720px

Left to right: a default sphere, an inverted sphere, and a hemisphere
(lower half plus a cylinder that rises from the equator).
```

Previews get distinct colors (first wall blue, first sphere green). Hiding one
can change another's color.

## Keyframe Animation
<!-- [feature] list:SCENE_UL_ColliderKeyframesList --> <!-- [feature] prop:InvisibleColliderItem.keyframes_index -->

Colliders use their own keyframe list, not Blender's Graph Editor or Action. A
keyframe stores a frame, **Position**, and (spheres) **Radius**. Values change
linearly between keyframes.

1. Select the collider and scrub to a frame.
2. Click **Add Keyframe**. The new keyframe, in frame order, takes the base <!-- [feature] op:scene.add_dyn_param_keyframe --> <!-- [feature] op:scene.add_collider_keyframe -->
   **Position** (and **Radius**) and is selected.
3. In the details box, check **Frame**, **Hold** and, with **Hold** off, the
   values. <!-- [feature] prop:DynParamKeyframe.use_hold --> <!-- [feature] prop:InvisibleColliderKeyframe.use_hold -->
4. To delete one, select it and click **Remove** (**Remove Keyframe**). <!-- [feature] op:scene.remove_dyn_param_keyframe --> <!-- [feature] op:scene.remove_collider_keyframe -->

### Keyframe Rules

**Add Keyframe** follows these:

- A playhead before frame 1 counts as 1.
- A frame that already has a keyframe is refused with a warning. **Initial**
  occupies frame 1, so adding at frame 1 is always refused. <!-- [feature] msg:OBJECT_OT_AddVelocityKeyframe.frame_already_has_a_keyframe -->
- It is grayed during **Render Animation**, bakes, and deformation captures.

<!-- [feature] hint:MAIN_PT_SceneConfiguration.uses_base_properties_above -->
The first keyframe, **Initial**, is the state at the **Starting Frame** and is
labeled with it (**Frame 1 (Initial)** by default). It shows *"Uses base
properties above"* and cannot be removed.

Later keyframes must be after the **Starting Frame** and after the previous one.
**Add Keyframe** accepts a frame at or before the **Starting Frame**.
**Transfer** and **Update Params** then refuse it, naming collider and
frame.

**Hold** keeps the previous values, giving a step. To stay until frame 60 then
move, add **Hold** at 60 and a value keyframe at 61.

### Example: Shrink a Sphere Starting at Frame 60

With **Starting Frame** 1, hold radius 1.0 to frame 60, then shrink to 0.5 by
frame 120:

1. Add a **Sphere**: **Position** `(0, 0, 0)`, **Radius** `1.0`.
2. At frame 60, click **Add Keyframe** and turn **Hold** on.
3. At frame 120, click **Add Keyframe**, leave **Hold** off, set **Radius**
   `0.5`.

```{figure} ../../images/invisible_colliders/sphere_shrink_example.svg
:alt: Line graph of sphere radius versus frame number for the three-keyframe example. The x axis is Frame (ticks at 1, 30, 60, 90, 120) and the y axis is Radius (ticks at 0.5, 0.75, 1.0). Three keyframe markers are plotted: Frame 1 Initial at Radius 1.0, Frame 60 Hold at Radius 1.0, Frame 120 at Radius 0.5. The actual animation curve is a solid blue line that holds flat at 1.0 from frame 1 through frame 60 (the Hold plateau) and then ramps linearly down to 0.5 at frame 120. A dashed gray line overlay shows the comparison without the Hold: a single straight line from 1.0 at frame 1 down to 0.5 at frame 120, so the sphere would start shrinking at frame 1 instead of holding its initial size. Annotations call out the plateau, the linear ramp, and the comparison line.
:width: 760px

The three keyframes, plotted. The solid blue line is the radius: flat until
frame 60 (the **Hold** keyframe keeps the previous value of `1.0`), then a
linear ramp down to `0.5` at frame 120. The dashed gray line is what the
sphere would do without the Hold: a straight line from `1.0` to `0.5` over
all 119 frames, which starts the shrink at frame 1.
```

```{figure} ../../images/invisible_colliders/sphere_shrink_3d.svg
:alt: Five 3D sphere snapshots on a shared ground line, left to right. At Frame 1, Frame 30, and Frame 60 the sphere is the same size (radius 1.0); a yellow-bordered "Hold plateau" band highlights these three together. At Frame 90 the sphere is smaller (radius 0.75). At Frame 120 the sphere is smallest (radius 0.5). A faint dashed outline at the Frame 120 position shows what the original radius 1.0 would have looked like, for scale. Each sphere casts an elliptical shadow and carries a frame number and radius value underneath.
:width: 820px

The sphere at each of those frames. The first three snapshots are the same
size, and the last two show the linear ramp between **Frame 60** and **Frame
120**. The faint dashed ring at the Frame 120 position marks the original
radius of `1.0`, so you can compare the sizes.
```

```{figure} ../../images/invisible_colliders/keyframe_animation.png
:alt: Invisible Colliders box with a sphere named Shrinking Ball that has three keyframes (Frame 1 (Initial), Frame 60, Frame 120). Frame 120 is selected and its details box shows Frame 120, Hold off, Position (0, 0, 0) and Radius 0.500.
:width: 500px

The resulting box for a sphere named `Shrinking Ball`. The keyframes are
**Frame 1 (Initial)**, **Frame 60** (Hold) and **Frame 120** (**Radius**
0.500, selected). The radius stays at 1.0 through frame 60 and then changes
linearly to 0.5 across frames 60 to 120.
```

## Types and Options

| Type       | Shape                                                                 | Extra options              |
| ---------- | --------------------------------------------------------------------- | -------------------------- |
| **Wall**   | An infinite plane through **Position**. Dynamic geometry stays on the **Normal** side. | None |
| **Sphere** | A sphere at **Position** with **Radius**.                             | **Invert**, **Hemisphere** |

| **Invert** | **Hemisphere** | Objects stay | Shape                                                                            |
| ---------- | -------------- | ------------ | -------------------------------------------------------------------------------- |
| off        | off            | Outside      | A sphere (default).                                                              |
| on         | off            | Inside       | A hollow sphere that keeps objects in.                                           |
| off        | on             | Outside      | Lower half sphere, with an endless same-radius cylinder rising from its equator. |
| on         | on             | Inside       | The same shape as a bowl, catching objects falling in from above.                |

This applies with no keyframe after **Initial**. A **Hemisphere** sphere with a
later keyframe (**Hold** included) keeps objects inside, whatever **Invert** is.

| UI label                   | Type   | Default                          | Meaning                                                                 |
| -------------------------- | ------ | -------------------------------- | ----------------------------------------------------------------------- |
| **Name**                   | Both   | `Wall 1`, `Sphere 1`, ...        | The label in the list.                                                  |
| **Position**               | Both   | `(0, 0, 0)`                      | A point on the wall, or the sphere's center, in world space.            |
| **Normal**                 | Wall   | `(0, 0, 1)`                      | Facing direction; dynamic geometry stays on this side.                  |
| **Radius**                 | Sphere | 1.0 (minimum 0.001)              | The sphere radius.                                                      | <!-- [feature] prop:InvisibleColliderKeyframe.radius --> <!-- [feature] prop:InvisibleColliderItem.radius -->
| **Contact Gap**            | Both   | 0.001 (minimum 0)                | Barrier gap between collider and dynamic geometry.                      |
| **Friction**               | Both   | 0.0 (0 to 1)                     | Tangential friction coefficient.                                        |
| **Max Penetration Depth**              | Both   | 1 m (minimum 0.00001)            | Maximum penetration depth. Deeper geometry passes through, with no contact or continuous collision detection. Lower it for a thin shell. |
| **Active Duration**        | Both   | off                              | Stops the collider at **Active Until (frame)**.                         |
| **Active Until (frame)**   | Both   | 60 (minimum 1)                   | First Blender frame where it stops acting (a frame, not a count).       |

**Transfer** and **Update Params** refuse an **Active Until (frame)**
at or before the **Starting Frame**, naming the collider.

**Contact Gap** and **Max Penetration Depth** are in scene units. Like position and radius,
they scale with [World Scaling](../params/scene.md#world-scaling), keeping the
same placement relative to geometry.

## Start Positions

Unpinned vertices must start on the free side: the **Normal** side of a wall,
outside a sphere, or inside an inverted one. Pinned vertices are exempt.

For colliders with no keyframe after **Initial**, a violation refuses the scene
at build:

- *"N vertices violate wall constraints. First: vertex V, X units wrong side of
  wall W."*
- *"N vertices violate sphere constraints. First: vertex V, sphere S."*

V is a zero-based index over all simulated vertices, not a Blender index. W and S
are zero-based list positions among checked colliders, walls and spheres counted
separately. Move the collider or object.

Colliders with later keyframes are not checked. Place objects on their free side
at the **Starting Frame** yourself.

## Saving with a Scene Profile

<!-- [feature] op:scene.save_scene_profile -->
To reuse colliders elsewhere, save the scene profile with **Save Scene Profile**
in **Scene Configuration**. Opening a profile with colliders replaces the
scene's, with preview eyes closed. See
[Scene Parameters](../params/scene.md#scene-profiles).

A profile stores each collider's type, name, position and keyframes. It also
stores **Normal** or **Radius**, **Invert**, **Hemisphere**, **Contact Gap**,
**Friction**, **Max Penetration Depth**, **Active Duration** and **Active Until
(frame)**. Entries from older add-ons lack **Max Penetration Depth** and
**Active Duration**, so get defaults (1 m, off, 60).
Material profiles and groups do not store colliders.

## Blender Python API

The import assumes the **User Default** repository. Otherwise see
[Blender Python API: Import](../../integrations/python_api.md#import).

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

# A floor (wall facing up) with 0.5 friction.
floor = solver.add_wall([0, 0, 0], [0, 0, 1])
floor.param.friction = 0.5

# A bowl: an inverted hemisphere keeps objects inside it.
bowl = solver.add_sphere([0, 0, 0], 0.98).invert().hemisphere()
bowl.param.friction = 0.3

# A wall that stops acting at frame 90.
wall = solver.add_wall([0, 0, 0], [0, 0, 1])
wall.param.enable_active_duration = True
wall.param.active_duration = 90

# Animated sphere: hold radius=1.0 until frame 60, then shrink to 0.5 at frame 61.
solver.add_sphere([0, 0, 0], 1.0).time(60).hold().time(61).radius(0.5)

# Animated wall: slide 1 m along +Y between frames 30 and 90.
(solver.add_wall([0, 0, 0], [0, 1, 0])
       .time(30).hold()
       .time(90).move_to([0, 1, 0]))

# Start over.
solver.clear_invisible_colliders()
```

Both builders chain. `time(frame)` moves the keyframe cursor (starts at 1; Blender
frames, strictly increasing). `hold()` adds a hold keyframe.

| Builder | Methods |
|---|---|
| **Wall** | `move_to(position)` (absolute), `move_by(delta)` (offset from the previous keyframe). |
| **Sphere** | `move_to(position)`, `radius(r)`, `transform_to(position, radius)`. |

- `move_to` keeps a sphere's previous radius; `radius` keeps its previous
  position. Use `transform_to` to set both.
- Walls have no `radius` or `transform_to`; spheres have no `move_by`.

`param` has `contact_gap`, `friction`, `thickness`, `enable_active_duration`, and
`active_duration` (first frame where it stops). These set base values without
keyframing.

<!-- [feature] tool:set_collider_properties --> <!-- [feature] tool:add_collider_keyframe --> <!-- [feature] tool:remove_collider_keyframe --> <!-- [feature] tool:list_collider_keyframes --> <!-- [feature] tool:list_invisible_colliders --> <!-- [feature] tool:remove_invisible_collider --> <!-- [feature] tool:clear_invisible_colliders -->
MCP tools: `add_invisible_wall`, `add_invisible_sphere`,
`list_invisible_colliders`, `remove_invisible_collider`,
`clear_invisible_colliders`, `set_collider_properties`, `add_collider_keyframe`,
`remove_collider_keyframe`, `list_collider_keyframes`. Existing colliders are
addressed by zero-based position in `list_invisible_colliders`. See the
[MCP Tool Reference](../../integrations/mcp_reference.rst).
