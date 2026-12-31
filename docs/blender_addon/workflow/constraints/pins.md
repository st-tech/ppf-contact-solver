# 📌 Pins and Operations

A **pin** names a set of vertices in an object group. The solver holds them in
place or, with a **Torque**, pushes them.

On a pin you stack **operations**, each running between a **Start** and an
**End** frame. A pin can also follow keyframed or captured motion.

## A Wind-Blown Banner

A vertical cloth banner, pinned along its top edge and blown by wind.

1. **Build the banner.** Add a flat **Plane** and rename it `ClothBanner`. Add a
   **Subdivision Surface** modifier set to **Simple**, **Levels Viewport** 5,
   and apply it (33×33 vertices). Rotate 90° around **X** and apply the
   rotation, so it stands in the XZ plane.
2. **Create the pin vertex group.** In **Edit Mode**, select the 33 top-row
   vertices. In Object Data properties, **Vertex Groups**, press **+**, rename
   the group `TopEdge`, and **Assign**. <!-- [feature] prop:ObjectGroup.pin_vertex_group_items -->
3. **Register the object in a Shell group.** Leave Edit Mode. In the **Dynamics
   Groups** panel, click **Create Group** and set the type to **Shell**. With
   the plane selected, click **Add Selected Objects**.
4. **Pin the top edge.** Expand the group's **Pins** section (triangle beside
   its header). Pick `[ClothBanner][TopEdge]` and click **Add**. Leave the eye
   icon on, so pinned vertices draw as white dots.

```{figure} ../../images/pins/pin_example_panel_groups.png
:alt: Dynamics Groups panel with a ClothBanner Shell group, the ClothBanner object assigned, and the TopEdge pin in the Pins list with its eye icon on
:width: 360px

The panel after steps 3 and 4. `ClothBanner` is the only assigned object
in the Shell group, and `[ClothBanner][TopEdge]` is selected in the
**Pins** list with its eye icon on.
```

5. **Set the wind.** In **Scene Configuration**, set **Air Drag** to `0.01`
   (its maximum). In the **Wind** box, set **Direction** to `(0, 1, 0)`
   and **Strength** to `20` m/s. Wind acts through air drag, so **Air Drag**
   sets its push (see [Air Friction](../params/scene.md#air-friction)). <!-- [feature] prop:State.wind_direction --> <!-- [feature] prop:DynParamKeyframe.wind_direction_value --> <!-- [feature] prop:VelocityKeyframe.direction --> <!-- [feature] prop:PinOperation.spin_center_direction --> <!-- [feature] prop:PinOperation.scale_center_direction -->
6. **Transfer and run.** [Connect](../../connections/index.md) to a solver, then
   press **Transfer** and **Run** in the **Solver** panel (see
   [Running the Simulation](../sim/simulating.md)).

```{figure} ../../images/pins/pin_example_rest.png
:alt: Vertical square of cloth with the vertices of its top edge marked by white pin dots
:width: 520px

Rest pose at frame 1. The white dots along the top edge are the pin overlay,
one dot per vertex of `TopEdge`. The solver holds those vertices in place.
```

```{figure} ../../images/pins/pin_example_blown.png
:alt: The same plane after wind has bulged the body outward, with the top edge still straight
:width: 520px

The same scene at frame 15. The pinned vertices along the top edge have not
moved. The rest of the cloth bulges out in the wind direction. The dots are
light blue because the fetched animation is loaded on the object (see the dot
colors under [The Pins Section in a Group Box](#the-pins-section-in-a-group-box)).
```

## What a Pin Holds

| Object type | The pin is |
|---|---|
| **Mesh** | A Blender vertex group. Every member is held, whatever its weight. Paint it with Blender's tools, or select vertices in Edit Mode and press **Create**. | <!-- [feature] op:object.create_pin_vertex_group -->
| **Curve** (in **Rod** groups) | Control points the add-on records: select them in Edit Mode and press **Create**. See [Pins on a Curve Rod](#pins-on-a-curve-rod). |
| **Hair Curves** (in **Rod** groups) | A point attribute. Boolean holds marked points; Float holds points above `0`, weighted. Surface-attached hair also has **Roots**. See [Pins on Hair Curves](#pins-on-hair-curves). |

:::{admonition} Under the hood
:class: toggle

A curve pin is a JSON array of control-point indices, stored in the curve
object's custom property `_pin_<name>`. **Create** writes it, **Rename** renames
it, and **Select** / **Deselect** read it.
:::

## The Pins Section in a Group Box
<!-- [feature] list:OBJECT_UL_PinVertexGroupsList --> <!-- [feature] prop:ObjectGroup.pin_vertex_groups_index -->

Each group box on the **Dynamics Groups** panel has a **Pins** section, below
**Delete Group** and above **Stats** and **Material Params**. New groups have it
collapsed: click the triangle left of the header (the label is not a button).

The same triangle opens **Transform** on a **Static** group (see
[Static Objects](../scene/static_objects.md)). On a **PDRD** group it opens
**Pins & Motion** (see [Pins on a PDRD Group](#pins-on-a-pdrd-group)).

On **Solid**, **Shell**, **Rod**, and **Sand** groups, the section runs top to
bottom as below.

### Selector Row

The dropdown lists `[Object][VertexGroup]` for
every mesh in the group, for example `[Shirt][ShoulderPins]`. **Add** is to
its right.
- Hair Curves list the point attributes that can be a pin, and
  `[Object][Roots]`.
- Curve objects never appear. The dropdown reads **None** when nothing is
  offered.

### Action Buttons

**Add** registers the shown vertex group as a pin. A vertex group whose name
contains `][` cannot be pinned. Rename it first.

The row below holds:
- **Remove**: deletes the selected pin and its operations; the vertex group
  stays on the mesh. The next pin below (else the new last one) is selected.
  Grayed out with no selection.
- **Rename** (**Rename Pin**): a dialog with **New Name**, prefilled. It
  renames the vertex group (curve: the recorded points; hair: the
  attribute), and the pin follows. Grayed out with no selection. MCP:
  `rename_pin_vertex_group`. <!-- [feature] prop:OBJECT_OT_RenamePinVertexGroup.new_name -->
- **Create**: only in Edit Mode with vertices or points selected. See
  [Creating a Pin](#creating-a-pin).

### Pin List

Click a row to show its [Pin Settings](#pin-settings). Each row
shows:
- The label `[Object][VertexGroup]`.
- An eye icon (on by default) that hides the pin's dots. The solve is
  unaffected.

A deleted vertex group shows as `[Object][VertexGroup] (Missing)` with an
error icon. Remove the row, or recreate the group under the same name.
A group renamed to a name containing `][` is not followed. The pin keeps the
old name, shows as missing, and gives the reason.
Deleting the object, or joining it into another one (**Ctrl+J**), removes its
pins. The group box, and the **Output** node in the node editor, then say
*Pins removed with '...': ...* until you press **Dismiss Note**. **Undo** brings
the object and its pins back. <!-- [feature] op:object.dismiss_removed_pins_note --> <!-- [feature] prop:OBJECT_OT_DismissRemovedPins.group_uuid -->

The list follows renames of the object or vertex group. A renamed group is
found only if its members are unchanged and no other group on the object has
the same members.

**Transfer** never skips a broken pin. It stops, naming the pin, object, and
group, when:
- the group was deleted, or renamed and then edited so its members do not
  identify it;
- the group holds no vertices (curve or hair: no points).

Pin the intended group again, assign vertices to it, or remove the pin.

### Size and Order

- **Size** sets the dot size for all pins of the group (4 to 32, default 12).
- **▲** / **▼** (**Move Pin**) reorder the selected pin, and do nothing at the <!-- [feature] op:object.move_pin_vertex_group -->
  list's end. MCP: `move_pin_vertex_group`.
- Where pins overlap, the lower pin wins, whatever its settings. A plain pin
  below a **Pull** pin holds shared vertices exactly; above it, they are
  pulled.

### Viewport Dots

- White by default.
- Light blue with a **Move By**, **Spin**, **Scale**, or **Torque** operation.
  **[Embedded] Move** alone leaves them white, except on a captured Hair
  Curves pin.
- On a mesh, all the object's pins turn light blue once fetched animation loads.
- **Hide all pins** and **Hide all pin operations** (**Visualization** panel)
  hide dots and operation overlays scene-wide. <!-- [feature] prop:State.hide_pin_operations -->
- With **Duration** on, dots vanish at the release frame: **Starting Frame**
  plus **Active For**. <!-- [feature] prop:PinVertexGroupItem.use_pin_duration --> <!-- [feature] prop:PinVertexGroupItem.pin_duration -->
- On a mesh, dots track current positions: fetched animation, deformers such as
  an **Armature** before any fetch, and Edit Mode drags.

### Creating a Pin

```{figure} ../../images/pins/pin_section.png
:alt: Pins section of a Dynamics Groups group box with one pin in the list and an empty Operations list
:width: 500px

The **Pins** section of a group box, expanded: the `[Cloth][ShoulderPins]`
selector with **Add**, the **Remove** / **Rename** / **Create** row, the pin
list with the `ShoulderPins` entry and its eye icon, the **Size** field with
the **▲** / **▼** reorder buttons, **Follow Surface**, the **Capture
Deformation** row with its status line, **Duration**, **Pull**, **Allow Intersections Here**, and the
still-empty **Operations** list.
```
<!-- [feature] prop:PinVertexGroupItem.allow_intersection -->

1. **From an existing vertex group** (meshes only): pick it in the selector and
   click **Add**. A group that is already a pin adds nothing.
2. **From an Edit Mode selection** (mesh or curve in this group):
   - Select the vertices or control points and click **Create**.
   - Name the group in **Vertex Group Name** (default `pin`) and confirm. <!-- [feature] prop:OBJECT_OT_CreatePinVertexGroup.vg_name -->
   - An existing group of that name has its members replaced.

On curve objects, **Create** is the only panel way to pin. From Python, pass
`indices=` to `create_pin`. On Hair Curves, **Create** stores a point attribute.
A partly selected point selection becomes a weighted pin (see
[Pins on Hair Curves](#pins-on-hair-curves)).

### Edit-Mode Pin Buttons

Two rows appear below **Size** only while the pin's own object is in Edit Mode:

- **Select** / **Deselect**: adds the pin's vertices or control points to the
  selection, or removes them. Use them to check or edit membership.
- **Make Keyframe** / **Delete All Keyframes**: hand-author motion (see
  [Make Keyframe](#make-keyframe)). On a curve rod they only report that they do
  not apply. On Hair Curves they are grayed out.

### Pin Settings

The selected pin's settings appear below the list, in this order:

1. The Edit Mode rows above, in Edit Mode only.
2. **Follow Surface** (see [Follow Surface](#follow-surface)).
3. **Capture Deformation** and **Clear Deformation Cache**, with a status line
   (see [Capture Deformation](#capture-deformation)).
4. **Solid** only: **Track Rest-Pose Deformation** with a refresh icon (see
   [Track Rest-Pose Deformation](#track-rest-pose-deformation)). <!-- [feature] prop:PinVertexGroupItem.track_rest_pose_deformation -->
5. **Duration** and **Active For**.
6. **Pull** and **Strength**.
7. **Solid** only: **Fix Weight Threshold**. <!-- [feature] prop:PinVertexGroupItem.fix_weight_threshold -->
8. **Allow Intersections Here**.
9. The **Operations** area (see [Operations](#operations)).

- **Duration**: enables **Active For** (frames, default 60, minimum 1). The pin
  releases that many frames after the **Starting Frame**. With 60, Starting
  Frame 1 releases at frame 61; Starting Frame 100 at frame 160.
- **Pull** (**Strength** default 1.0): pulls vertices softly toward their
  targets instead of holding them exactly.
  - Operations set the target; **Pull** sets how firmly it is held.
  - On **Shell**, **Rod**, or **Sand** groups, **Strength** 0 holds exactly, as
    with **Pull** off.
  - A pulled vertex does not fall or swing on its own, because the pull replaces
    its weight and momentum. It leaves its target only when dragged by the rest
    of the object or a contact.
  - So **Pull** on every vertex holds the object up against gravity at any
    **Strength**. Leave unpinned whatever should fall and swing.
  - On weighted Hair Curves pins, each point gets **Strength** times its weight
    (see [Pins on Hair Curves](#pins-on-hair-curves)).
- **Fix Weight Threshold** (**Solid**; default 0.5, range 0 to 1): surface
  vertices at or above this weight are held exactly. Gray while **Pull** is on.
  See [Pinning Part of a Solid](#pinning-part-of-a-solid).
- **Allow Intersections Here**: elements the pin holds entirely (faces, rod
  segments, **Sand** grains) pass through geometry without contact. See
  [Allow Intersections Here](#allow-intersections-here).

## Operations
<!-- [feature] list:OBJECT_UL_PinOperationsList --> <!-- [feature] prop:PinVertexGroupItem.operations_index -->
<!-- [feature] op:object.add_pin_operation -->

```{figure} ../../images/pins/pin_hierarchy.svg
:alt: Two panels. The left panel shows a group named Cloth holding three pins. ShoulderPins holds a Spin and a Scale operation, CollarPins holds a Move By operation, and WaistPins holds a Torque operation, marked exclusive because Torque cannot share a pin with Move By, Spin or Scale. The right panel shows the four Center settings for Spin and Scale: Centroid, Fixed, Max Towards and Vertex, each with where the pivot lands
:width: 760px

A group holds pins, and a pin holds a stack of operations (left). The
**Center** setting of **Spin** and **Scale** places the pivot (right).
```

The **Operations** area sits at the bottom of the pin settings:

- The label **Operations:** with two clipboard icons, then the **Profile** row
  (see [Saving Operations to a Profile](#saving-operations-to-a-profile)).
- The **Operations** list.
- **Add**, **Remove**, **▲** / **▼**.
- The editor of the selected operation.

<!-- [feature] op:object.copy_pin_ops --> <!-- [feature] op:object.paste_pin_ops -->
The clipboard icons are **Copy Pin Operations** and **Paste Pin Operations**.
Copy stores the pin's list until you open another file or quit Blender. Paste replaces the selected
pin's operations, and is gray until something is copied.

```{figure} ../../images/pins/pin_operations.png
:alt: Pins section of a group box. The Operations list holds Spin and Move. The selected Spin shows Center Centroid, Axis 1, 0, 0, Angular Velocity 360, Flip Direction, Start 1, End 60 and Transition Linear.
:width: 360px

A pin with two operations, **Spin** selected.
```

### Adding an Operation

- **Add** inserts a new operation at the top of the list:
  - **Move By**: translate by a delta.
  - **Spin**: rotate around an axis through a pivot.
  - **Scale**: scale uniformly from a pivot.
  - **Torque**: rotational force (see [Torque](#torque)).
- **Remove** (**Remove Operation**) deletes the selected operation. <!-- [feature] op:object.remove_pin_operation -->
  - On a captured pin's **[Embedded] Move** row it is refused: *This row is the
    pin's captured motion; remove it with Clear Deformation Cache*.
  - Removing a **Make Keyframe** row makes the solver ignore the keys. They stay
    on the mesh (Dope Sheet, Graph Editor); **Delete All Keyframes** deletes
    them.
- **▲** / **▼** (**Move Operation**) reorder. Operations apply in list order. <!-- [feature] op:object.move_pin_operation -->

<!-- [feature] tool:remove_pin_operation --> <!-- [feature] tool:move_pin_operation -->
[MCP](../../integrations/mcp.md): `remove_pin_operation`,
`move_pin_operation`.

**[Embedded] Move** is not in the dropdown; **Make Keyframe** or **Capture
Deformation** adds it. All dropdown entries stay selectable. An incompatible
pick (such as **Spin** on a **Torque** pin) is refused in the status bar.

:::{warning}
**Torque** cannot share a pin with **Move By**, **Spin**, **Scale**, keyframed
motion, or captured motion. These are refused in the status bar, adding nothing:

- adding any operation to a keyframed or captured pin;
- **Make Keyframe** on a pin with operations;
- **Capture Deformation** on a pin with a **Torque**.

**Paste Pin Operations** and pin profiles neither replace a keyframed or
captured pin's operations nor copy them elsewhere. Only **Clear Deformation
Cache** removes the captured row.
:::

### Editing an Operation

Click a row to open its editor below the list (fields:
[Operations Reference](#operations-reference)). Rows read like
`Move (0.0, 0.0, 0.0)`, `Spin ω=360°/s`, `Scale ×1.00`, or `Torque 1.0 N·m`.

Each row's eye icon (off by default) shows a viewport preview without solving:

| Operation | Color | Overlay |
|---|---|---|
| **Move By** | cyan | Arrow from every pinned vertex, labeled *Δ (x, y, z)*. A zero **Delta** draws nothing. |
| **Spin** | orange | Circle around the pivot with a sweep arc, labeled *ω = 360°/s*. |
| **Scale** | magenta | Arrow from each vertex to its scaled position, labeled *×0.50*. |
| **Torque** | green | Circle and arc about the axis, labeled like *τ = 1.0 N·m (PC3)*. PC1 to PC3 are **1st** to **3rd Component**. |

- Overlays are drawn for mesh pins only.
- **Hide all pin operations** hides them, but not a **PDRD** hinge axle. Its
  **Visualize** toggle does that (see
  [Hinge Joints](../params/material.md#hinge-joints)). <!-- [feature] prop:ObjectGroup.pdrd_hinge_visualize --> <!-- [feature] prop:State.force_field_visualize -->
- **[Embedded] Move** has no eye icon or editor.

Behavior between **Start** and **End**:

- **Move By** translates by **Delta (m)**, along world axes. <!-- [feature] prop:StaticOpItem.delta --> <!-- [feature] prop:PinOperation.delta -->
- **Spin** turns about **Axis** through a pivot at constant angular velocity. <!-- [feature] prop:StaticOpItem.spin_axis --> <!-- [feature] prop:PinOperation.spin_axis --> <!-- [feature] prop:PinOperation.torque_axis_component -->
  - Only the direction of **Axis** matters, in world coordinates.
  - A negative **Angular Velocity** reverses, as **Flip Direction** does. <!-- [feature] prop:PinOperation.spin_flip --> <!-- [feature] prop:PinOperation.torque_flip -->
  - **Axis** `(0, 0, 0)` with nonzero velocity: **Transfer** refuses, naming the
    pin.
- **Scale** scales uniformly about a pivot, from 1 to **Factor**. <!-- [feature] prop:StaticOpItem.scale_factor --> <!-- [feature] prop:PinOperation.scale_factor -->
- **Torque** applies a force, not a pose (see [Torque](#torque)).

<!-- [feature] prop:StaticOpItem.transition --> <!-- [feature] prop:PinOperation.transition -->
After **End**, **Move By**, **Spin**, and **Scale** keep the reached pose.
**Transition** (**Linear** or **Smooth**, ease in and out) affects **Move By**
and **Scale** only. **Spin** shows the dropdown, but it has no effect.

**Start** and **End** are Blender frames. Defaults for a new operation:

- Panel or MCP: frames 1 to 60. If the **Starting Frame** is later than 1, 60
  frames beginning there.
- Python API: always 1 and 60 (see
  [Pin Surface](../../integrations/python_api.md#pin-surface)).

**Transfer** refuses an operation whose **End** is not after its **Start**. It
also refuses a **Start** before the **Starting Frame**. The message names the
pin, operation, and both frames. Nothing is clipped: move the operation's frames
or the **Starting Frame**.

### Center-Mode Dropdown and Overlays

**Spin** and **Scale** have a **Center** dropdown for their pivot:

| Mode            | Companion field                                    | Where the pivot is                                                                                                 |
| --------------- | -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| **Centroid**    | *(none)*                                           | Mean of the pinned vertex positions.                                                                               |
| **Fixed**       | **Center** XYZ and **Pick from Selected**          | Fixed world position. In Edit Mode (else gray), **Pick from Selected** fills XYZ with the selection's world centroid. | <!-- [feature] op:object.pick_center_from_selected -->
| **Max Towards** | **Direction** (XYZ)                                | Centroid of the pinned vertices furthest along **Direction**, at the **Start** frame. `(0, 0, 0)`: **Transfer** refuses, naming the pin. |
| **Vertex**      | **Vertex Index** and an eyedropper                 | That vertex's position at **Transfer** or **Update Params**, then held there. | <!-- [feature] prop:PinOperation.spin_center_vertex --> <!-- [feature] prop:PinOperation.scale_center_vertex -->

For **Vertex** mode:

- **Pick Vertex** (the eyedropper) reads the one vertex selected in Edit Mode. <!-- [feature] op:object.pick_vertex_center -->
  It warns *Select exactly one vertex* otherwise. <!-- [feature] msg:OBJECT_OT_PickVertexCenter.select_exactly_one_vertex -->
- It is gray outside Edit Mode on a mesh, and refuses another object's vertex.
- With no vertex picked, **Transfer** refuses the operation, naming the pin.

Preview toggles let you check the pivot before solving:

- **Show Max Towards**: yellow dots on the pivot-setting vertices and a yellow
  arrow along **Direction**, labeled *Max Towards (N verts)*. <!-- [feature] prop:PinOperation.show_max_towards_spin --> <!-- [feature] prop:PinOperation.show_max_towards_scale -->
- **Show Vertex**: a green dot labeled like *Center (v12)*. <!-- [feature] prop:PinOperation.show_vertex_spin --> <!-- [feature] prop:PinOperation.show_vertex_scale -->

### Torque

**Torque** applies a rotational force about the pinned vertices' centroid:

- **Axis** picks a principal axis of the pinned vertices:
  - **1st Component**: largest spread.
  - **2nd Component**: middle spread.
  - **3rd Component** (default): smallest spread, often the surface normal.
- **Magnitude (N·m)** defaults to 1.0; **Flip Direction** reverses it. <!-- [feature] prop:PinOperation.torque_magnitude -->
- The pin needs at least three vertices, or **Transfer** refuses, naming it.

A **Torque**-only pin does not hold its vertices. They move freely, pushed only
between **Start** and **End**.

### Saving Operations to a Profile

The **Profile** row saves a pin's operations to a TOML file, for reuse on other
pins and scenes.

- **No file loaded:**
  - **Open Profile** (folder icon, **Open Pin Operations Profile**) picks a <!-- [feature] op:object.open_pin_profile -->
    file.
  - The floppy-disk icon (**Save Pin Operations Profile**) asks for a file and <!-- [feature] op:object.save_pin_profile -->
    **Entry Name** (default `Default`), and writes one named entry.
- **File loaded:** a **Profile** dropdown of entries, then four icons:
  - open another file;
  - clear (unload the file);
  - reload (**Reload Pin Profile**), applying the selected entry again; <!-- [feature] op:object.reload_pin_profile -->
  - save (**Save Pin Operations Profile**), overwriting the selected entry
    without a dialog.

Choosing an entry replaces the selected pin's operations. An entry that cannot
be applied changes nothing: the dropdown keeps the last one. The reason shows in
red under the row and in the status bar.

A profile holds operations only, not the pin, vertex group, **Duration**, or
**Pull**. The loaded file belongs to the group, so selecting other pins keeps
it. MCP: `load_profile` and
`save_profile` with `kind="PIN"`, and `clear_profile_path` (see
[Profiles](../../integrations/mcp_scene_setup.md#profiles)).

## Pins That Follow Animation

For paths that operations cannot describe, give the pin the motion itself.
**Follow Surface** ties the pin to a moving collider; **Make Keyframe** records
hand-set poses; **Capture Deformation** records a deformer's motion.

### Follow Surface

A waistband, neck strap or belt sits on a figure that moves. Pick the figure in
**Follow Surface**, and the pin moves and turns with its skin. <!-- [feature] prop:PinVertexGroupItem.follow_surface -->

1. Put the figure in a **Static** group.
2. If it changes shape (**Armature**, **Shape Keys**), click **Capture
   Deformation** on its row (see
   [Static Objects](../scene/static_objects.md#armature-driven-static-objects)).
   A figure moved only by keyframes or a parent needs no capture.
3. Select the pin and pick the figure in **Follow Surface**.
4. Press **Transfer** and **Run**.

```{figure} ../../images/pins/pin_follow_surface.png
:alt: Pins section of a Skirt group whose Waistband pin has Figure picked in the Follow Surface field
:width: 360px

The **Waistband** pin of a skirt follows **Figure**.
```

- Each pinned vertex keeps its offset from the nearest skin at the **Starting
  Frame**. The start pose and the rest shape do not change.
- The motion is read from the figure at each **Transfer**. After changing the
  figure's animation or mesh, capture the figure again; the pin needs nothing.
- To stop, clear the field. The pin is then as it was before.
- **Duration**, **Pull** and **Allow Intersections Here** still apply.
- The viewport shows the motion only in the fetched result.

A pin moves in one way only. The field is gray on a pin with operations,
keyframes or a capture, and those are refused on a pin that follows a surface.
Pins on meshes and Hair Curves can follow a surface. Rod curve pins and
**PDRD** pins cannot.

**Transfer** refuses, naming the pin, when the figure:

- was deleted, or is not a mesh in an active **Static** group;
- has no faces;
- changes shape and has no capture, or its mesh changed after the capture;
- moves by **Transform** ops. Keyframe the object instead.

### Make Keyframe

1. Open the pin's object in Edit Mode and select the pin.
2. At the first frame, press **Make Keyframe**. An **[Embedded] Move** row
   appears.
3. Go to another frame, move the pinned vertices, and press it again.
4. Repeat for every pose.

- Each press keys every pin vertex at the current frame, linearly.
- They are ordinary vertex keyframes: Dope Sheet and Graph Editor show them, and
  **Transfer** sends them.
- The rest of the cloth is simulated around the pinned vertices.
- A pin has at most one **[Embedded] Move** row.
- The button is grayed while a capture or bake runs.

**Delete All Keyframes** removes this pin's **[Embedded] Move** row and the
keys on its vertices. It also removes keys on vertices no keyframed pin holds.
Other pins keep their keys, except on shared vertices. A pin left with none
loses its row.

Keyed vertices start the solve at their curve pose at the **Starting Frame**,
then follow each later key. Keys at or before that frame, including frame 0,
shape the starting pose. The motion still ends on the last key.

### Capture Deformation

**Capture Deformation** records pinned vertices at every frame as a modifier
deforms the mesh, for example an **Armature** or **Lattice**.

Availability:

- Mesh pins: only while a qualifying modifier is enabled in the viewport.
- Curve pins: never.
- Hair Curves pins: whenever anything moves the hair object, since its parent
  surface carries it (see
  [Hair on a Moving Body](../scene/hair_curves.md#hair-on-a-moving-body)).

Qualifying modifiers:

- **Armature**, **Cast**, **Cloth**, **Corrective Smooth**, **Curve**,
  **Displace**, **Hook**, **Laplacian Deform**, **Laplacian Smooth**
- **Lattice**, **Mesh Deform**, **Shrinkwrap**, **Simple Deform**, **Smooth**,
  **Soft Body**, **Surface Deform**, **Volume Displace**, **Warp**, **Wave**
- **Geometry Nodes**, if its node group moves vertices (**Set Position**,
  **Transform Geometry**)

Shape keys or drivers alone do not enable it. For those, use `set_animation`
(Python) or `set_pin_animation` (MCP). **Make Keyframe** records only hand-set
poses.

On Windows the capture file is named after the vertex group. These characters
are refused, naming the group: `<`, `>`, `:`, `"`, `|`, `?`, `*`, backslash,
control characters. Renaming a captured pin to such a name is refused too.

```{figure} ../../images/pins/pin_capture_overlay.png
:alt: Bent cloth at frame 30 with pin overlay dots tracing the bone curve
:width: 520px

A cloth driven by a multi-bone armature partway through its pose animation.
The pin overlay dots follow the bone-driven edge.
```

#### Where the controls live

**Capture Deformation** and **Clear Deformation Cache** sit below **Size**, with
a status line:

| Status line                                     | State                                                       |
| ----------------------------------------------- | ----------------------------------------------------------- |
| *No deforming modifier on this pin's object*    | **Capture Deformation** is gray.                            |
| *Deforming modifier detected; capture to encode* | **Capture Deformation** is available.                       |
| *Pin cache: N frame(s)*                         | A capture exists. **Clear Deformation Cache** is available. |

**Capture Deformation** is gray while any capture (pin or Static object) or bake
runs. **Clear Deformation Cache** is gray while a pin capture runs. A captured
pin shows an **[Embedded] Move (Captured)** row in **Operations**.

```{figure} ../../images/pins/pin_capture_panel.png
:alt: Pins section showing the Capture Deformation and Clear Deformation Cache buttons, the Pin cache label, and the captured Embedded Move row
:width: 360px

The **Pins** section of the same pin after a capture. The captured state shows
in three places: the **Capture Deformation** / **Clear Deformation Cache**
row, the **Pin cache: 180 frame(s)** status line, and the **[Embedded] Move
(Captured)** row in **Operations**.
```

#### Using it

1. Bind the cloth to its deformer (for example an **Armature** modifier) and
   keyframe the pose.
2. Create the group, add the cloth, and pin the region the deformer drives.
3. Press **Capture Deformation**. The **Solver** panel shows progress, an
   **Abort** button, and the range.
   - The range ignores the timeline: from the **Starting Frame** to the last
     keyframe of any action influencing the cloth.
   - With no keyframes (procedural motion), it spans **Frame Count** frames
     (**Scene Configuration**).
4. Press **Transfer** and **Run** (see
   [Running the Simulation](../sim/simulating.md)).

The capture does not refresh itself: capture again after changing poses, keys,
or modifiers. **Re-capture All Deformations** (**Solver** panel) redoes every
capture (see
[Static Objects](../scene/static_objects.md#re-capturing-every-deformation-at-once)).

**Clear Deformation Cache** discards the capture. It also removes the
**[Embedded] Move** row, unless the pin has **Make Keyframe** keys.

Capture stops, writing nothing and saying why, when:

- the object is disabled in viewports at a captured frame;
- while it runs, the pin is removed, or its group is switched off or made
  **Static**.

A capture needing over 4 GiB of memory is refused before starting.

Capture works on a **Shell**, **Solid**, mesh **Rod**, or **Sand** mesh, and on
Hair Curves in a **Rod** group. As with **Transfer**, it skips draw-only
modifiers:

- the add-on's **ContactSolverCache**;
- a **Rod**'s **Wireframe**;
- a **Sand** body's **Particle Mesh**.

A deformer before a **Subdivision Surface** is captured; one after it is not
(see [Object Groups](../scene/object_groups.md#assigning-objects)).

A **Fluid** domain, **Generate**-mode **Ocean**, or different-topology **Mesh
Sequence Cache** stops the capture, naming pin, object, and frame. **Transfer**
also refuses a captured object carrying one. Remove or disable it, or clear the
capture.

:::{note}
A pin cannot have both captured motion and keyframes. Press **Delete All
Keyframes** before capturing, or **Clear Deformation Cache** before **Make
Keyframe**.
:::

:::{admonition} Under the hood
:class: toggle

Each pin's capture is one cache file in the scene's data folder. **Save As** and
**Save Copy** copy captures, including **Static** colliders', to the new file's
data folder. If a cache file is missing (a `.blend` copied without its folder),
**Transfer** refuses the pin. Capture again or clear its cache.

The **ContactSolverCache** modifier sits after the deformer, so deformation is
not applied twice on playback.

If the stack changes vertex count, capture cuts it at the first recognized such
modifier (**Subdivision Surface**, **Mirror**, **Bevel**, **Solidify**, ...).
**Transfer** uses the same cut, and the cache modifier sits there. **Fluid**,
**Generate** **Ocean**, and different-topology **Mesh Sequence Cache** are not
recognized this way. One before the cut leaves a different vertex count, so
pinned vertices cannot be read.
:::

### Track Rest-Pose Deformation

On a **Solid** group, this lets a captured deformation also drive the rest
shape. The checkbox sits below **Pin cache**, with a refresh icon, and is off by
default.

It stays gray until the pin has a capture and you click refresh. Refresh checks
that the pin holds **every** mesh vertex. The line below reads:

- *Click Refresh to check pin coverage*, before checking;
- *Pin every vertex to enable rest-pose tracking*, if coverage is partial.

**Transfer** refuses a tracking pin with partial coverage.

<!-- [feature] prop:ObjectGroup.enable_plasticity -->
It cannot be combined with the group's **Plasticity**. The panel shows
*Plasticity and rest-pose tracking cannot both be on; Transfer will refuse*.

## Pins on Solids and Curves

### Pinning Part of a Solid

A **Solid** is simulated as tetrahedra, whose vertices differ from your Blender
vertices. A partial pin becomes a weight, spread over the tetrahedral surface
and interior. Weight is strongest mid-region and fades toward the edge.

On a hard pin, surface vertices at or above **Fix Weight Threshold** are held
exactly. Lower ones and all interior vertices are pulled softly. The body gets a
firm shell and compliant core.

The spread fails on two geometries:

- a tetrahedral surface piece with no Blender vertex on it (a tetrahedralizer
  artifact);
- a pin too small, against a much finer Blender mesh, to reach any tetrahedral
  vertex.

The pin then holds only the nearest tetrahedral surface vertices. The scene
build notes the object in `server.log` in the solver folder (see
[Troubleshooting](../../troubleshooting.md)).

If even that reaches no vertex, the build stops, naming the object. Pin more
vertices or tetrahedralize more finely. Any other failure to carry the pin over
also stops the build, naming the object.

:::{admonition} Under the hood
:class: toggle

A least-squares Poisson solve on the tetrahedral surface, then a harmonic
extension inward, computed with SciPy on the solver host. SciPy is a required
dependency that every distribution ships. Without it the build stops and says
how to install it.
:::

### Pins on a Curve Rod

On **Bezier** or **Poly** splines, each control point is a rod vertex.

A **NURBS** rod follows the spline in arcs of **Order** minus one points. Only
arc-end points are rod vertices: indices that are multiples of **Order** minus
one. That is every second point at order 3, every third at order 4.

**Transfer** refuses:

- a pin on any other NURBS point, or on a single-point spline, naming curve,
  spline, and point;
- a NURBS spline with points past its last whole arc, naming it.

Pin arc-end points, add or remove points, or convert to **Bezier** or **Poly**
with **Set Spline Type**. Blender's **NURBS Circle** (order 3, eight points,
cyclic) is accepted as is.

### Pins on Hair Curves

Every point is a strand vertex, and a pin is a point attribute:

- **Roots** holds each curve's first two points. It needs no attribute, and
  surface-attached hair gets it on joining the group.
- **Boolean** attribute: holds marked points. Edit Mode **Create** writes one.
- **Float** attribute, a *weighted pin*: holds points with weight above `0`.
  - **Pull** on: each point gets **Strength** times its weight, so the hold can
    fade along a strand.
  - **Pull** off: all are held exactly.
  - A line under **Pull** says which applies.

Behavior:

- **An exact pin does not hold direction.** The strand turns freely about the
  last pinned point, at any **Bend Stiffness**. **Roots** only keeps the first
  segment on the scalp.
- **Pulled points do not fall or swing** (see [Pin Settings](#pin-settings)).
  Positive weight along a whole strand holds it still. Let the weight reach `0`
  where hair should move.
- **The lower pin wins shared points.** A weighted pin from the root covers
  **Roots**; move **Roots** below it to keep roots exact. Otherwise the panel
  shows *Pins above lose shared points to this one: move Roots below*.

Hair pins take no keyframes; they follow a moving head through **Capture
Deformation**. See [Hair Curves](../scene/hair_curves.md) for details, including
making weighted pins.

## Allow Intersections Here

Normally all surfaces collide, and overlapping scenes are refused. With this on,
the held geometry gets no contact force, may cross surfaces, and never reports
overlaps.

Use it when a pin drives vertices through something, such as a cuff starting
inside a wrist. An exact pin places vertices regardless of contact. A **Pull**
pin also loses the contact pushing against its pull.

**It applies only to wholly held elements:**

| Element | Counts when pinned |
|---|---|
| Triangle | all three corners |
| Rod segment | both ends |
| **Sand** grain | the grain |

- Every pin holding those vertices must have the option on.
- A band pinned along one edge leaves the surrounding cloth colliding.
- A pair loses contact if **one** element is wholly held by allowing pins. A
  flagged cuff passes through an unpinned wrist.

<!-- [feature] hint:_draw_pdrd_pins.fully_pinned_faces_pass_through_partly --> <!-- [feature] hint:DYNAMICS_PT_Groups.fully_pinned_faces_pass_through_partly -->
The checkbox note reads *Fully pinned faces pass through; partly pinned ones
still collide*.

:::{important}
Covered elements pass through everything: other objects, **Static** colliders,
and their own mesh. [Invisible walls and spheres](colliders.md) are unaffected.
Pairs with neither side covered keep full contact.
:::

- Every pin has this checkbox: in pin settings, or in **Pins & Motion** on
  **PDRD** groups.
- **Static** groups have no pins (see
  [The Transform Sub-Box](../scene/static_objects.md#the-transform-sub-box)).
- For unpinned regions, use the group's
  [Allow Intersections](../params/material.md#allow-intersections) settings.
- A rest-pose **Static** collider ignores its own group's boxes. Set them on the
  moving object's group.

## Pins on a PDRD Group

A **PDRD** group moves as one rigid body (see
[PDRD-Specific](../params/material.md#pdrd-specific)), so pins hold the body.
Open **Pins & Motion** with the triangle. Differences from
[The Pins Section in a Group Box](#the-pins-section-in-a-group-box):

- **Add** and **Create** share the selector row; **Remove** and **Rename** are
  below. List, **Size**, **▲** / **▼**, **Select** / **Deselect** are unchanged.
- Hint: *1 vertex = pivot, edge (2) = axis, 3+ = fully locked*. <!-- [feature] hint:_draw_pdrd_pins.1_vertex_pivot_edge_2_axis -->
- Release is **Release** with **After (frames)**, counted from the **Starting
  Frame**, like **Duration**.
- [**Allow Intersections Here**](#allow-intersections-here) sits below the hint,
  with its usual note.
- **Motion steps (optional):** holds the motion.
  - **Translate** adds a **Move By** step; **Rotate** adds a **Spin** step.
  - **Remove** and **▲** / **▼** work as for operations.
  - Empty, it shows *No steps: the pin holds fixed*. <!-- [feature] hint:_draw_pdrd_pins.no_steps_the_pin_holds_fixed -->
- Selecting a step opens its editor. Fields match
  [Operations Reference](#operations-reference):
  - **Translate**: **Delta (m)**, **Start**, **End**, **Transition**.
  - **Rotate**: **Centroid** / **Vertex** center only (**Vertex** adds **Vertex
    Index**, eyedropper, **Show Vertex**), **Axis**, **Angular Velocity (°/s)**,
    **Flip Direction**, **Start**, **End**, **Transition**. <!-- [feature] prop:StaticOpItem.spin_angular_velocity --> <!-- [feature] prop:PinOperation.spin_angular_velocity -->
- No **Scale**, **Torque**, or **[Embedded] Move** steps. Imported ones show only
  as `<type>: edit in the generic panel`.
- Not drawn: **Pull**, **Fix Weight Threshold**, **Capture Deformation**, **Make
  Keyframe**, **Track Rest-Pose Deformation**, clipboard icons, **Profile** row.

MCP and Python also refuse on **PDRD** pins: pull, **Scale** and **Torque**
steps, **Absolute** or **Max Towards** spin centers, and captured or keyframed
motion. MCP also refuses the operation clipboard and pin profile. **Re-capture
All Deformations** skips these pins.

## Rest Shape and Pinning Every Vertex

The rest shape is normally the modeled shape. It changes when both hold:

- every pin on the object has **Duration** on;
- together the pins hold every vertex.

The rest shape then becomes the pose reached at release by **Move By**, **Spin**,
**Scale**, or **[Embedded] Move**. Use this to pose a garment into a new rest
shape before letting it fall. Otherwise the rest shape stays as modeled.
[Track Rest-Pose Deformation](#track-rest-pose-deformation) also sets it.

## Pin Properties Reference

| UI label                        | Python property                     | Default          | Description |
| ------------------------------- | ----------------------------------- | ---------------- | ----------- |
| Eye icon on the pin row (**Show**) | `show_overlay`                   | on               | Draw pinned vertices as dots. No effect on the solve. | <!-- [feature] prop:PinVertexGroupItem.show_overlay -->
| **Size** (per group)            | `pin_overlay_size`                  | 12 (4 to 32)     | Dot size for the group's pins. |
| **Duration** / **Active For**   | `use_pin_duration` / `pin_duration` | off / 60 (min 1) | Active frames from the **Starting Frame**. `pin.unpin(frame=...)` sets this count, despite the keyword. |
| **Pull** / **Strength**         | `use_pull` / `pull_strength`        | off / 1.0 (min 0) | Soft pull instead of a hard pin. See [Pin Settings](#pin-settings). |
| **Fix Weight Threshold**        | `fix_weight_threshold`              | 0.5 (0 to 1)     | **Solid** hard pins only. See [Pinning Part of a Solid](#pinning-part-of-a-solid). |
| **Allow Intersections Here**    | `allow_intersection`                | off              | Wholly held elements pass through everything, with no contact. |
| **Follow Surface**              | `follow_surface`                    | empty            | Collider the pin moves with. See [Follow Surface](#follow-surface). |
| **Track Rest-Pose Deformation** | `track_rest_pose_deformation`       | off              | **Solid** only. See [Track Rest-Pose Deformation](#track-rest-pose-deformation). |

## Operations Reference

| UI label          | `op_type` value | Parameters (UI labels)                                                                                        | Description |
| ----------------- | --------------- | ------------------------------------------------------------------------------------------------------------- | ----------- |
| **[Embedded] Move** | `EMBEDDED_MOVE` | none                                                                                                        | Plays per-vertex animation. Added by **Make Keyframe**, or by **Capture Deformation** as **`[Embedded] Move (Captured)`**. |
| **Move By**       | `MOVE_BY`       | **Delta (m)**, **Start**, **End**, **Transition**                                                             | Translate by a delta over a frame range. |
| **Spin**          | `SPIN`          | **Center** and its companion field, **Axis**, **Angular Velocity (°/s)**, **Flip Direction**, **Start**, **End** | Rotate about an axis through a pivot at constant angular velocity. |
| **Scale**         | `SCALE`         | **Center** and its companion field, **Factor**, **Start**, **End**, **Transition**                            | Scale uniformly from a pivot. |
| **Torque**        | `TORQUE`        | **Magnitude (N·m)**, **Axis** (**1st** / **2nd** / **3rd Component**), **Flip Direction**, **Start**, **End** | Rotational force about a principal axis. |

Defaults of a new operation (frames: see
[Editing an Operation](#editing-an-operation)):

- **Move By**: **Delta (m)** `(0, 0, 0)`.
- **Spin**: **Axis** `(1, 0, 0)` (**Static** ops: `(0, 0, 1)`), **Angular
  Velocity (°/s)** 360, **Flip Direction** off, **Center** **Centroid**.
- **Scale**: **Factor** 1.0 (minimum 0.01), **Center** **Centroid**.
- **Torque**: **Magnitude (N·m)** 1.0, **Axis** **3rd Component**, **Flip
  Direction** off.
- Centers: **Vertex Index** -1 (none picked); **Max Towards** **Direction**
  `(0, 0, -1)`.
- All: **Transition** **Linear**; **Start** and **End** minimum 1.

Property names, for Python or a profile file:

| Parameter                       | Property                                        |
| ------------------------------- | ----------------------------------------------- |
| **Delta (m)**                   | `delta`                                         |
| **Axis** (**Spin**)             | `spin_axis`                                     |
| **Angular Velocity (°/s)**      | `spin_angular_velocity`                         |
| **Flip Direction** (**Spin**)   | `spin_flip`                                     |
| **Factor**                      | `scale_factor`                                  |
| **Magnitude (N·m)**             | `torque_magnitude`                              |
| **Axis** (**Torque**)           | `torque_axis_component`: `PC1`, `PC2`, `PC3`    |
| **Flip Direction** (**Torque**) | `torque_flip`                                   |
| **Start** / **End**             | `frame_start` / `frame_end`                     |
| **Transition**                  | `transition`: `LINEAR` or `SMOOTH`              |

**Spin** center fields are `spin_center*`; **Scale** ones are `scale_center*`,
with identical suffixes:

- `*_center_mode`: `CENTROID`, `ABSOLUTE` (**Fixed**), `MAX_TOWARDS`, or
  `VERTEX`.
- `*_center`: XYZ for **Fixed**.
- `*_center_direction`: direction for **Max Towards**.
- `*_center_vertex`: vertex index for **Vertex**.

## Blender Python API

Create a pin by vertex-group name and chain operations. This import suits the
**User Default** extension repository. For remote repositories, see
[Blender Python API: Import](../../integrations/python_api.md#import).

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

cloth = solver.create_group("Cloth", "SHELL")
cloth.add("Shirt")

# A plain pin: the vertices stay fixed.
shoulder = cloth.create_pin("Shirt", "ShoulderPins")

# Turn the collar about the world Z axis from frame 1 to frame 60.
collar = cloth.create_pin("Shirt", "CollarPins")
collar.spin(axis=[0, 0, 1], angular_velocity=360, frame_start=1, frame_end=60)

# Shrink the hem to half its size about its lowest vertices, easing in
# and out.
hem = cloth.create_pin("Shirt", "HemPins")
hem.scale(
    factor=0.5,
    center_direction=(0, 0, -1),   # MAX_TOWARDS: pivot = lowest vertices
    frame_start=1, frame_end=60,
    transition="SMOOTH",
)

# Release the shoulder pin 90 frames after the solve starts.
shoulder.unpin(frame=90)

# A waistband that moves and turns with the skin of a Static collider.
band = cloth.create_pin("Shirt", "WaistPins")
band.follow_surface("Figure")
band.stop_following()  # back to a pin that holds still
```

- The [Python API page](../../integrations/python_api.md#pins-and-operations)
  covers `pull`, `move_by`, `torque`, `set_animation`, `delete`, center-mode
  keywords, and deleted-pin proxies.
- `follow_surface` is the panel's [Follow Surface](#follow-surface).
- For curves and Hair Curves, `create_pin` takes point `indices`. Hair also
  takes `weights` for a weighted pin (see
  [Hair Curves](../scene/hair_curves.md#python-and-mcp)).
- `set_animation(positions)` writes a capture without a deformer (see
  [`set_animation` from Per-Frame Positions](../../integrations/python_api.md#set_animation-from-per-frame-positions)).

## MCP Tools

Most tools take a `group_uuid` (from `create_group`, or `uuid` in
`get_active_groups`). A pin is `vertex_group_identifier`
`object_name::vertex_group_name`, such as `Shirt::ShoulderPins`.
`[object_name][vertex_group_name]` also works; use it when the object name
contains `::`.

`list_pins(group_uuid)` returns, in list order, each identifier with
**Duration**, **Pull**, `weighted`, and operation count. Signatures are in the
[MCP Tool Reference](../../integrations/mcp_reference.rst).

The tools fall into the groups below.

### Pin List Tools

<!-- [feature] op:object.refresh_full_pin_state -->
A mesh pin's vertex group must already exist.

| Tool | What it does |
|---|---|
| `list_vertex_groups(object_name)` | Lists a mesh's groups with vertex counts, or hair attributes and `Roots`, each marked `weighted` or not. It refuses an object in Edit Mode. <!-- [feature] tool:list_vertex_groups --> |
| `get_object_vertices(object_name, selected=true)` | Reads the Edit Mode selection, with painted hair weights. |
| `create_vertex_group(object_name, name, indices, weight)` | Builds a group, refusing an existing name. |
| `add_pin_vertex_group`, `remove_pin_vertex_group` | Add and remove pins. <!-- [feature] tool:remove_pin_vertex_group --> |
| `rename_pin_vertex_group(..., new_name)` | Renames group and pin. |
| `move_pin_vertex_group(..., direction)` | Moves one place `UP` or `DOWN`. The lower pin wins shared vertices. |

`add_pin_vertex_group` depends on the object:

- **Curves:** it takes `indices`, numbered across splines in order; unknown ones
  are refused.
- **Hair:** it takes `indices`, plus `weights` (one per index, above 0, at most
  1) for a weighted pin. Other objects refuse `weights`.
- **Without `indices`:** the name must be a hair attribute or `Roots`.

### Selection and Preview Tools

| Tool | What it does |
|---|---|
| `select_pin_vertices(group_uuid, vertex_group_identifier, select)` | **Select** (`select=false`: **Deselect**). The object must be in Edit Mode. |
| `set_viewport_preview` | Sets the pin eye (`show`) and **Size** (`pin_size`). With `operation_index`, sets an operation's eye (`show`) and **Show Vertex** / **Show Max Towards** (`show_center`). |
| `get_viewport_previews` | Reports them. |

### Pin Setting Tools

`set_pin_settings` takes `use_pin_duration`, `pin_duration`, `use_pull`,
`pull_strength`, `fix_weight_threshold`, `allow_intersection`,
`follow_surface`, and `track_rest_pose_deformation`. Omitted ones stay
unchanged.

Grayed fields are refused, naming what is missing. One call may set a switch and
its field.

| Argument | Needs or takes |
|---|---|
| `pin_duration` | Needs `use_pin_duration` on. |
| `pull_strength` | Needs `use_pull` on. |
| `fix_weight_threshold` | Needs `use_pull` off and a **Solid** group. |
| `follow_surface` | Takes the collider's name, or an empty string to stop (see [Follow Surface](#follow-surface)). |
| `track_rest_pose_deformation` | Needs a **Solid** group, full mesh coverage, and a capture. |

### Operation Tools

| Tool | What it does |
|---|---|
| `add_pin_operation` | Takes `op_type` (`MOVE_BY`, `SPIN`, `SCALE`, `TORQUE`) and keys from [Operations Reference](#operations-reference). Inserts at the head; list order is apply order. |
| `set_pin_operation` | Edits in place. <!-- [feature] tool:set_pin_operation --> |
| `list_pin_operations` | Lists them, in the order `index` counts. <!-- [feature] tool:list_pin_operations --> |
| `move_pin_operation`, `remove_pin_operation` | Take a zero-based `index`. |
| `clear_pin_operations` | Empties the list. <!-- [feature] tool:clear_pin_operations --> |
| `copy_pin_operations`, `paste_pin_operations` | Use the **Copy Pin Operations** clipboard. Paste replaces; opening another file or restarting Blender empties it. <!-- [feature] tool:copy_pin_operations --> <!-- [feature] tool:paste_pin_operations --> |

Panel rules apply: **Torque** is exclusive, and a pin takes operations or
keyframes, not both.

### Profile and Keyframe Tools

- **Profiles:** `list_profiles`, `load_profile`, `save_profile`, and
  `clear_profile_path` with kind `PIN` (see
  [MCP Scene Setup](../../integrations/mcp_scene_setup.md#profiles)).
- **Make Keyframe:** `add_pin_keyframe` keys the current frame, so set frame and
  pose first. <!-- [feature] tool:add_pin_keyframe -->
- **Delete All Keyframes:** `delete_pin_keyframes` removes the pin's keys (see
  [Make Keyframe](#make-keyframe)). <!-- [feature] tool:delete_pin_keyframes -->
- Curve pins refuse both; `add_pin_keyframe` is also refused during a capture or
  bake.

### Capture Tools

`capture_pin_deformation`, `clear_pin_deformation` (**Clear Deformation
Cache**), and `get_pin_deformation_status` mirror the buttons. Without an
enabled deforming modifier, capture is refused.

Captures run in the background:

1. Poll `get_modal_job_status` until `pin_deformation_capture` has `running`
   false.
2. Read the result in `last_outcomes`, then `frame_count` from
   `get_pin_deformation_status`.

`abort_pin_deformation_capture` stops a capture.

### Positions and Full-Pin Check

- **Positions from outside Blender's deformers:**
  `set_pin_animation(group_uuid, vertex_group_identifier, positions)` writes
  capture data, for example from shape keys or drivers. Give one entry per frame
  from the **Starting Frame**, listing every mesh vertex in mesh coordinates.
  It is MCP's `set_animation` (see [Blender Python API](#blender-python-api)).
- **Full-pin check:** `refresh_full_pin_state(group_uuid,
  vertex_group_identifier)` is the **Track Rest-Pose Deformation** **Refresh**
  button. Rerun it after editing the vertex group. <!-- [feature] tool:refresh_full_pin_state -->
