# 📖 Node Reference

Every node of the [Node Interface](node_editor.md), grouped as in the **Add** menu.

- An input shown as a field takes a typed value or a wire.
- A settings node shows only the inputs you add with **Add Setting**.
- A **diamond** input takes a value per vertex.
- A node with a choice at the top, such as **Math**, changes its inputs with it.

## Output

```{figure} ../images/nodes/objects.png
:alt: The Solver Output node and the six object nodes. The Objects node lists Shirt and Skirt, one row each
:width: 690px
```

| Node | Does | Inputs |
| --- | --- | --- |
| **Solver Output** | What Apply writes. A graph has exactly one. | **Groups**, **Scene**, **Actions**; each takes many wires. It has **Apply** and **Run Actions** buttons | <!-- [feature] node:output -->

## Objects

Each gives a list of objects.

| Node | Does | Inputs |
| --- | --- | --- |
| **Objects** | the objects you pick | one row per object | <!-- [feature] node:objects -->
| **Collection Objects** | the objects of a collection that a group can take | **Collection**, **Recursive** (on) | <!-- [feature] node:collection_objects -->
| **Find Objects** | objects whose name matches | **Pattern**, such as `Shirt*` (`*`) | <!-- [feature] node:find_objects -->
| **Filter Objects** | keeps the objects for which **Keep** is true | **Objects**, **Keep** | <!-- [feature] node:filter_objects -->
| **Combine Objects** | union, intersection or difference of two lists | **A**, **B** | <!-- [feature] node:combine_objects -->
| **Is In Objects** | true for an object of the list; wire it into **Where** | **Objects** | <!-- [feature] node:in_objects -->

Inputs that name an object, collection, image or script are pickers.
So are the object arguments of an **Action** and the **Source** of **Force Field Target**.
A red **Missing** line names one the file does not have.
Text inputs suggest names. Vertex groups, attributes, UV maps and shape keys are those of the objects wired to the node.

### Object Rows

Each row of an **Objects** node holds one object. To edit the rows:

- Pick it in the row, or with the eyedropper. <!-- [feature] prop:ObjectRow.object -->
- **Add Selected** adds the selected meshes and curves. <!-- [feature] op:ppf_nodes.add_objects -->
  With none selected it reads *Select a mesh or curve object first*. <!-- [feature] msg:NODES_OT_AddObjects.select_a_mesh_or_curve_object -->
  If all are listed, it reads *The node names them already*. <!-- [feature] msg:NODES_OT_AddObjects.the_node_names_them_already -->
- **Add Object Row**, the **+** button, adds an empty row. <!-- [feature] op:ppf_nodes.add_object_row -->
- **X** takes a row off. The object stays in the scene. <!-- [feature] op:ppf_nodes.remove_object -->
- **Select Objects**, the arrow, selects the object, or all of them, in the viewport. <!-- [feature] op:ppf_nodes.select_objects -->
  MCP `select_node_objects` does the same for a node. <!-- [feature] tool:select_node_objects -->
  It can read *None of them is in the view layer* <!-- [feature] msg:NODES_OT_SelectObjects.none_of_them_is_in_the -->
  or *Leave the current mode first*. <!-- [feature] msg:NODES_OT_SelectObjects.leave_the_current_mode_first -->

Some inputs of an **Action** node list objects: *Object Names*, *Objects*,
*Collider*, *Layers* and *Firm*. They have the same rows. They also take a wire
from an object list. An input that names one group, fluid simulator, pin, object or
material follows a rename too. A pin is typed as `object::vertex_group`, and the
field suggests them.

Lists of numbers are typed as `20, 21`.

A number, checkbox or vector the add-on has no starting value for shows **Set**
(**Set Value**) instead of a field. <!-- [feature] op:ppf_nodes.set_value -->
Until you press it, the input gives nothing: an optional one leaves the setting
as it is, and a required one is reported by **Check**.

What the rows keep:

- A red row names an object the scene does not have. The row keeps the name.
- A renamed object stays in its row, and Apply writes nothing for the rename.
- In the graph JSON the rows are `names`, a list. Text separated by commas still reads.

### Select Button

**Collection Objects**, **Find**, **Filter** and **Combine** have a **Select** button.
After **Check** or **Apply** they show how many objects they give.
If a list cannot be read, **Select** reads *The list cannot be read. Press Check*. <!-- [feature] msg:NODES_OT_SelectObjects.the_list_cannot_be_read_press -->

## Group

```{figure} ../images/nodes/group.png
:alt: The Dynamics Group, Material, Material Preset and Lock Material Values nodes
:width: 900px
```

**Dynamics Group** simulates objects as one type: Shell, Solid, Rod, Static, PDRD or Sand. <!-- [feature] node:group -->

- **Inputs:** **Name**, **Objects**, **Material**, **Settings** and **Pins** (many wires each).
- **Added with Add Setting:** **Color**, **Alpha**, **Show Color**, **Pin Size** and **Collision Windows**.
- With no name, the group takes the node's label, or its id.
- Objects whose values differ go into separate groups, numbered `name 2`, `name 3`.
- A group with no objects is not made, and **Check** says so.

| Node | Does | Inputs |
| --- | --- | --- |
| **Material** | material and contact settings of one group type | **Base**, a material to set values on, and the type's parameters, as in [Material Parameters](params/material.md). **Map Samples** (16) is the number of maps written over time when a value varies by vertex and frame | <!-- [feature] node:material -->
| **Material Preset** | a bundled preset | **Preset**, its name | <!-- [feature] node:material_preset -->
| **Weight Map** | a material map of weights the meshes already hold, with later samples over time, as the panel's Material Maps make one. From Scene reads a map that changes with time back as this node | **Material**, **Parameter** (the solver key), **Source**, **Name**, **Target**, **Samples**: rows of frame, name and an optional source type, such as `[[24, "Wet"]]` | <!-- [feature] node:weight_map -->
| **Lock Material Values** | padlocks parameters, so presets and paste leave them alone | **Material**, **Parameters**, a list or text separated by commas. One the type lacks is warned about | <!-- [feature] node:lock_material -->

A material for one group type is refused on a group of another.

## Pins

```{figure} ../images/nodes/pins.png
:alt: The Pin and Pin Operation nodes
:width: 577px
```

| Node | Does | Inputs |
| --- | --- | --- |
| **Pin** | pins vertices | **Where**; **Vertex Group**, or **Selection** (true at each vertex to pin); **Operations**; the [pin settings](constraints/pins.md), added with **Add Setting** | <!-- [feature] node:pin -->
| **Pin Operation** | moves, spins, scales or twists a pin | **Start**, **End**, and the settings of the chosen operation, as in [Pin Operations](constraints/pins.md) | <!-- [feature] node:pin_operation -->

- A pin with a **Torque** operation takes no other kind.
- A new **Pin Operation** shows the main inputs of its kind. Frames start at the starting frame.
- A center mode shows the one center input it reads. It keeps the value when you switch away and back.
- **Max Towards** starts toward -Z. **Vertex** starts with none, and **Check** asks for one.
- **New from Selected Vertices**, beside **Vertex Group**, makes a group of the vertices selected in Edit Mode. <!-- [feature] op:ppf_nodes.pin_from_selection -->
  With none it reads *Select vertices of a mesh in Edit Mode*. <!-- [feature] msg:NODES_OT_PinFromSelection.select_vertices_of_a_mesh_in -->
  If the pin reaches other objects too, the button wires **Where** to the edited ones.
- The eyedropper beside a center sets it from the selected vertices. <!-- [feature] op:ppf_nodes.pick_center -->
  It reads *Select vertices of a mesh in Edit Mode* with none. <!-- [feature] msg:NODES_OT_PickCenter.select_vertices_of_a_mesh_in -->
  A center vertex needs one: *Select exactly one vertex*. <!-- [feature] msg:NODES_OT_PickCenter.select_exactly_one_vertex -->
  It is a vertex of the pin's object: *The vertex must be picked on an object of the pin*. <!-- [feature] msg:NODES_OT_PickCenter.the_vertex_must_be_picked_on -->
- An object without the named vertex group is refused. Leave it out with **Where**.

## Object Settings

```{figure} ../images/nodes/object_settings.png
:alt: The object setting nodes, such as Velocity, Object Locks and Turned Edge
:width: 900px
```

Wire these into the **Settings** input of a group. **Where** limits each to some of the group's objects.

An **Object Locks** or **Tetrahedralizer** node with nothing set leaves the defaults.

### Motion and Collision

| Node | Does | Inputs |
| --- | --- | --- |
| **Velocity** | overwrites the object's velocity at a frame | **Frame**, **Direction**, **Speed**; angular velocity settings | <!-- [feature] node:velocity -->
| **Static Operation** | moves, spins or scales a static collider | **Start**, **End**, **Transition**, and **Delta**, **Spin Axis** and **Angular Velocity**, or **Scale Factor**, by the chosen operation | <!-- [feature] node:static_operation -->
| **Collision Window** | frames during which the object collides | **Start Frame**, **End Frame** (1 and 60 from the starting frame) | <!-- [feature] node:collision_window -->
| **Object Locks** | restricts translation and rotation | the [lock settings](scene/object_groups.md) | <!-- [feature] node:object_locks -->
| **Rigid Hinge** | hinges a PDRD body about one principal axis | **Hinge**, **Axle** | <!-- [feature] node:hinge -->
| **Include in Simulation** | keeps the object in its group, in or out of the solve | **Included** | <!-- [feature] node:include -->
| **Allow Intersection** | limits one of the material's intersection allowances to these objects. That allowance's **All Objects** must not be on | the allowance: self, inter-object, inter-group or existing | <!-- [feature] node:allow_intersection -->

### Cloth Shape and Lines

| Node | Does | Inputs |
| --- | --- | --- |
| **Fold Lines** | folds edges inside a **Shell** piece; several nodes add up | **Runs** (vertex numbers in order, `;` between lines, such as `0-5; 10, 22`), **Angle**, **Side** | <!-- [feature] node:fold_lines -->
| **Stitch Line** | a [line of thread](constraints/stitch_lines.md) on a **Shell** piece; one node a line | **Points**, **Curve Name** or **Edges**, then **Preset** or **Stretch**, **Bend** and **Shorten**; also **Closed**, **Name** and **Color** | <!-- [feature] node:stitch_line -->
| **Turned Edge** | turns cut edges back, as a hem or a collar edge. The finished view draws them; several nodes add up | **Runs** (vertex numbers in order; left out, every cut edge no seam joins), **Width** (`0` makes them plain), **Layers**, **Turned Over**, **Stiffen** | <!-- [feature] node:turn_edge -->

### Rest State and Mesh

| Node | Does | Inputs |
| --- | --- | --- |
| **Rest Shape** | where the rest shape comes from | **Source**: `INITIAL`, `SHAPE_KEY_MIX` or `UV_PATTERN`. **UV Map** (empty for the active one) and **Pattern Scale** are for the pattern | <!-- [feature] node:rest_shape -->
| **Rest Angle Map** | lets a **Shell** piece [rest wrinkled](constraints/rest_angle_maps.md); several nodes add up | **Source Type**, **Name**, **Height**, **Size**, **Seed**, **Elongation**, **Direction**, **Mask**, **Keep Fold Lines**, **Enabled**, **Name of Source**, and **Strength**, which may change with time | <!-- [feature] node:rest_angle_map -->
| **Bend Reference** | rest angles from another object, a shape key or the shape-key mix. The material's **Rest Angle** must be **From Reference Geometry** | **Name**, except for the mix | <!-- [feature] node:bend_reference -->
| **Grainline** | which way the warp threads run on the UV map | **Angle**: degrees counterclockwise from U; `90` is along V, `45` a bias cut | <!-- [feature] node:grainline -->
| **Tetrahedralizer** | how a Solid object is filled with tetrahedra | **Tetrahedralizer**, the backend, and its fTetWild or TetGen options | <!-- [feature] node:tetrahedralizer -->
| **Refine in Passes** | gives the cloth more triangles between the passes of a run, or keeps its mesh | **Refine in Passes** | <!-- [feature] node:refine_in_passes -->

## Scene

```{figure} ../images/nodes/scene.png
:alt: The scene nodes, such as Scene Settings, Invisible Wall, Merge Objects and Finished View
:width: 900px
```

Wire these into the **Scene** input of **Solver Output**.

### Solver Settings and Colliders

| Node | Does | Inputs |
| --- | --- | --- |
| **Scene Settings** | solver settings of the scene | the [scene parameters](params/scene.md) | <!-- [feature] node:scene_settings -->
| **Dynamic Parameter** | gravity, wind, air drag, air friction, vertex air damping or step size over time | the value, which must change with time. Of the wind, either **Wind Direction** or **Wind Strength** alone is enough: the other is the scene's | <!-- [feature] node:dynamic_parameter -->
| **Invisible Wall** | an infinite plane; **Position** may vary by frame | **Name**, **Position**, **Normal** (not zero), **Contact Gap**, **Friction**, **Max Penetration Depth**, active duration | <!-- [feature] node:wall -->
| **Invisible Sphere** | a sphere; **Position** and **Radius** may vary by frame | **Name**, **Position**, **Radius**, **Contact Gap**, **Friction**, **Max Penetration Depth**, **Invert**, **Hemisphere**, active duration | <!-- [feature] node:sphere -->
| **Save Checkpoints** | frames at which a resumable state is saved | **Frames**, such as `30, 60-120:10`. Each must be after the starting frame | <!-- [feature] node:checkpoints -->

### Sewing and Fastening

| Node | Does | Inputs |
| --- | --- | --- |
| **Merge Objects** | stitches each object of **A** to each object of **B**. Each object must be in a group | **A**, **B**, **Snap** (on: move A to B and build the stitch), **Stitch Stiffness**, **Show Stitch**, **Weld** (the seam bends like the cloth) | <!-- [feature] node:merge -->
| **Sew Seam** | sews a run of edges of **A** to a run of edges of **B**, both shells | **A**, **B**, **Vertices A**, **Vertices B** (numbers in order, such as `0-5`), **Name**, **Reverse**, **Notches** (`0:0, 5:6`), **Auto Notches**, **Stride**, **Ease** (`uniform`, `middle`, `start` or `end`), **Ease Power**, **Pleated**, **Allowance**, **Allowance Width**, **Allowance On** (see [Tailor Mode](tailor.md)), **Welded** (joins the edges vertex to vertex), **Weld When Closed** (joins them once sewn shut), **Fold Angle** and **Fold Side** (with **Welded**, **Weld When Closed** or the pair's **Weld**) | <!-- [feature] node:seam -->
| **Tack** | holds **A** and **B** together at one spot, as a button does. Both are shells that already meet there | **A**, **B**, **At A** (or **Vertex A**), **At B** (or **Vertex B**; with neither, straight under the first), **Radius**, **Distance**, **Strength**, **Name** | <!-- [feature] node:tack -->
| **Sewn Trimming** | sews the simulated trimming **A** to the shell **B** at the points it was sewn at. A graph made from a scene holds one for each | **A**, **B**, **Points**, **Also**, **Stiffness**, **Gap**, **Thread**, **Grams**, **Material**, **Fastened** | <!-- [feature] node:trim -->
| **Fasten Trimming** | fastens the trimming **A**, such as a button, to the cloth **B**, or with **Simulate** sews it on as a rigid body | **A**, **B**, **Vertex** or **At**, **Lift**, **Turn**, **Inside**, **Bend**, **Simulate** and its weight and stitch settings | <!-- [feature] node:fasten -->
| **Hold Edge** | holds an edge of a shell on a body, as a waistband. Vertices a pin already holds stay with it | **Objects**, **Vertices** (such as `0-5`), **Body Name** (left out, the nearest) | <!-- [feature] node:hold_edge -->

### Drawn Stitches and Finish

| Node | Does | Inputs |
| --- | --- | --- |
| **Topstitch** | a row of stitches drawn on one piece; never simulated. Removing the node removes the row | **Objects**, one of **Seam**, **Runs**, **Path**, **Stitch Line**; **Offset**, **Length**, **Gap**, **Thread**, **Name**, **Material**, **Inside**, **Lift** | <!-- [feature] node:topstitch -->
| **Bar Tack** | a short dense zigzag on one piece | **Objects**, **A**, **B** (points `[u, v]` of the flat pattern) or **Vertices** (two of them, in place of **A** and **B**), **Width**, **Thread**, **Name**, **Material**, **Inside**, **Lift** | <!-- [feature] node:bar_tack -->
| **Buttonhole** | a worked buttonhole on one piece | **Objects**, **A** (where the button sits) and **B**, or **Vertices**; **Eye**, **Width**, **Thread**, **Name**, **Material**, **Inside**, **Lift** | <!-- [feature] node:buttonhole -->
| **Finished View** | shows the sewn pieces as one finished garment. Removing the node removes the view | **Objects** (empty: every sewn piece), **Smoothness**, **Thickness**, **Firm**, **Seam Lines**, **Lining**, **Facing**, **Edge**, **Plies**, **Handmade**, **Stitch Dents**, **Wear**, **Fuzz**, **View Name** | <!-- [feature] node:finished_view -->

**Pick from Selected**, beside a vertex input, fills it from what is selected in Edit Mode. <!-- [feature] op:ppf_nodes.pick_from_selection -->

- **Runs** and **Edges** take the selected edges. **Vertices A** and **Vertices B** of **Sew Seam** take one run: *Select the edges of one run*.
- With no edge selected, **Runs** and **Edges** read *Select edges of a mesh in Edit Mode*.
- **Vertices** of **Hold Edge** takes the selected vertices. **Vertex** inputs take exactly one.
- A place on the pattern takes where the one selected vertex lies, as **A** of **Bar Tack** does.
- **Path** of **Topstitch** takes the vertices in the order clicked: *Select two or more vertices one after another*.
- With nothing selected it reads *Select vertices of a mesh in Edit Mode*. <!-- [feature] msg:NODES_OT_PickFromSelection.select_vertices_of_a_mesh_in -->
- The selection must be on one object the input is picked on: *Select on one object of the node*. <!-- [feature] msg:NODES_OT_PickFromSelection.select_on_one_object_of_the -->

### Air and Forces

| Node | Does | Inputs |
| --- | --- | --- |
| **Fluid Simulator** | air that pushes the objects of the materials that name it, and is pushed by them | **Name**, **Emitters**, and by **Add Setting** every [panel setting](params/fluid_simulator.md#settings), such as **Cell Size** and **Wind** | <!-- [feature] node:fluid_sim -->
| **Air Emitter** | closed meshes that blow air into a **Fluid Simulator** | **Objects**, and by **Add Setting** **Blow Along**, **Speed**, **Velocity**, **Limit to Frames**, **Start Frame**, **End Frame** | <!-- [feature] node:fluid_emitter -->
| **Force Fields** | which force fields and script act on the solve | **Collection**, **Script Text**, **Script Source**, **Visualize**, **Preview Resolution** | <!-- [feature] node:force_field -->
| **Force Field Target** | limits one force field, or the script, to some groups | **Source** (a force field object; empty means `SCRIPT`), **Groups** | <!-- [feature] node:force_field_target -->

**Air Emitter** also has two buttons, **Add Air Nozzle** and **Select Nozzle**.
They are described with the [fluid simulator](params/fluid_simulator.md).

### Display and Connection

| Node | Does | Inputs |
| --- | --- | --- |
| **Visualization** | what the viewport overlay draws | the hide and preview toggles of the [Visualization panel](../getting_started/tour.md) | <!-- [feature] node:visualization -->
| **Flow View** | how the viewport draws the air of a Fluid Simulator | the settings of the [Flow View panel](sim/flow_view.md) | <!-- [feature] node:flow_view -->
| **Connection** | how to reach the solver host | the fields of the [connection](../connections/index.md). With **Server Type** set, **Add Setting** offers only the fields it reads | <!-- [feature] node:connection -->

### Placing Colliders

On **Invisible Wall** and **Invisible Sphere**:

- **Object** and **Cursor**, the **Place Collider** buttons, set where it is. <!-- [feature] op:ppf_nodes.place_collider --> <!-- [feature] prop:NODES_OT_PlaceCollider.source -->
  An object gives its origin, the normal of its local XY plane and half its largest size.
  With none active it reads *There is no active object*. <!-- [feature] msg:NODES_OT_PlaceCollider.there_is_no_active_object -->
  A wired input is kept, and named after *Left as wired:*. <!-- [feature] msg:NODES_OT_PlaceCollider.left_as_wired -->
- **Show Collider**, the eye, draws the collider in the 3D View before **Apply**. <!-- [feature] op:ppf_nodes.show_collider -->

### Editing Keyframes

On **Keyframes**:

- Each key is a row. The text holds the same keys, and two on one frame are refused.
- Past eight keys the node folds. **Show More** lists the rest.
- The rows are **Frame** <!-- [feature] prop:SolverKeyRow.frame --> and **Value**, a number <!-- [feature] prop:SolverKeyRow.value --> or a vector. <!-- [feature] prop:SolverKeyRow.vector -->
- Switching **Kind** converts the keys. A vector's **X** becomes the number.
- **Add Key at Current Frame** adds a row. <!-- [feature] op:ppf_nodes.add_key -->
  On a keyed frame it reads *This frame has a key*. <!-- [feature] msg:NODES_OT_AddKey.this_frame_has_a_key -->
- **Remove Key**, the cross, removes a row. <!-- [feature] op:ppf_nodes.remove_key -->
  The last one stays: *Keyframes need at least one key*. <!-- [feature] msg:NODES_OT_RemoveKey.keyframes_need_at_least_one_key -->

**Animate with Keyframes**, the key button beside an input of a collider or **Dynamic Parameter**, wires in **Keyframes**. <!-- [feature] op:ppf_nodes.animate_input -->
A dynamic parameter starts from the scene's value. Blender keyframes on a node are not offered.

### Checkpoints and Other Inputs

On **Save Checkpoints**, **Add Current Frame** adds the frame. <!-- [feature] op:ppf_nodes.add_checkpoint_frame -->
It reads *A checkpoint is after the starting frame*, <!-- [feature] msg:NODES_OT_AddCheckpointFrame.a_checkpoint_is_after_the_starting -->
or *Frames is wired* when a link gives the frames. <!-- [feature] msg:NODES_OT_AddCheckpointFrame.frames_is_wired -->

An input with fixed choices, such as **Spin Center Mode**, is a dropdown.

`Merge Objects` with **Snap** off only registers the pair. **Transfer** refuses it until it is snapped.

(force-nodes)=
## Force

```{figure} ../images/nodes/force.png
:alt: The five force nodes, such as Force Script, Field Position and Field Curl Noise
:width: 735px
```

These make a [force](node_editor.md#forces-from-nodes). The solver works them out at every vertex, as the solve goes.

| Node | Does | Inputs |
| --- | --- | --- |
| **Force Script** | pushes the simulated vertices. Several add up | **Acceleration**, in m/s² | <!-- [feature] node:force_script -->
| **Field Position** | gives the vertex's world **Position** at that moment | none | <!-- [feature] node:field_position -->
| **Field Time** | gives the simulated **Seconds** since the start, which **Time Scale** changes. **Time** gives playback seconds | none | <!-- [feature] node:field_time -->
| **Field Noise** | gives a smooth random number, about -1 to 1 | **Scale** (swirls per meter), **Speed** (changes per second), **Octaves**, **Seed**, and **Position** with **Add Setting** | <!-- [feature] node:field_noise -->
| **Field Curl Noise** | gives a smooth random swirl, a vector | as above | <!-- [feature] node:field_curl_noise -->

## Values and Inputs

```{figure} ../images/nodes/values.png
:alt: The constant nodes and the object, time, scene and keyframe input nodes
:width: 900px
```

| Node | Gives |
| --- | --- |
| **Number**, **Integer**, **Boolean**, **Vector**, **Text** | a constant | <!-- [feature] node:float --> <!-- [feature] node:integer --> <!-- [feature] node:boolean --> <!-- [feature] node:vector --> <!-- [feature] node:text -->
| **Object Info** | **Name**, **Index**, **Count**, **Location**, **Dimensions** and **Vertex Count** of the object | <!-- [feature] node:object_info -->
| **Object Property** | a custom property of the object, or **Missing** where it has none | <!-- [feature] node:object_property -->
| **Object Transform** | a named object's **Location** and **X Axis**, **Y Axis**, **Z Axis**, at the current frame. A force may use it | <!-- [feature] node:object_transform -->
| **Time** | **Frame**, **Seconds** since the start, and **Progress** from 0 to 1 | <!-- [feature] node:time -->
| **Scene Info** | **Frame Start**, **Frame Count** and **Fps** | <!-- [feature] node:scene_info -->
| **Keyframes** | a number or vector keyed by frame, linear, smooth or held. **Keys** reads `1: 0, 60: 1`, and `60: 0 0 1` for a vector | <!-- [feature] node:keyframes -->

## Maps

```{figure} ../images/nodes/maps.png
:alt: The six map nodes, such as Vertex Info and Image Texture
:width: 735px
```

Each gives a value at every vertex.

| Node | Gives | Inputs |
| --- | --- | --- |
| **Vertex Info** | world **Position**, **Normal**, **Index**, **Count**, and **Bounds**, the position from 0 to 1 in the bounding box. Read in the starting pose | none | <!-- [feature] node:vertex_info -->
| **Vertex Group / Attribute** | a vertex group's weight or a float attribute | **Name**, **Missing** | <!-- [feature] node:vertex_attribute -->
| **Image Texture** | an image read over a UV map, 0 to 1. Choose the channel, and repeat or extend outside the image | **Image**, **UV Map** (empty for the active one) | <!-- [feature] node:image_texture -->
| **UV** | **U** and **V**. At a seam, those of one side | **UV Map** | <!-- [feature] node:uv -->
| **Distance to Object** | meters to another object's surface or origin, in the starting pose | **Object** | <!-- [feature] node:distance -->
| **Distance to Open Edge** | meters to the nearest open-edge vertex | none | <!-- [feature] node:open_edge_distance -->

## Math

```{figure} ../images/nodes/math.png
:alt: The math nodes, such as Math, Expression, Map Range and Switch
:width: 900px
```

| Node | Gives | Inputs |
| --- | --- | --- |
| **Math** | add, subtract, multiply, divide, power, modulo, minimum, maximum, atan2, sine, cosine, tangent, square root, exp, log, absolute, floor, ceil, round, sign, negate, radians, degrees | **A**, **B** | <!-- [feature] node:math -->
| **Vector Math** | add, subtract, multiply, divide, cross, dot, scale, length, distance, normalize | **A**, **B** or **Scale** | <!-- [feature] node:vector_math -->
| **Expression** | a [formula](#formulas) | one per name in **Variables**, and per other name it reads | <!-- [feature] node:expression -->
| **Combine XYZ** | a vector | **X**, **Y**, **Z** | <!-- [feature] node:combine_xyz -->
| **Separate XYZ** | **X**, **Y**, **Z** | **Vector** | <!-- [feature] node:separate_xyz -->
| **Map Range** | a number moved from one range to another, linear or smooth, optionally clamped | **Value**, **From Min**, **From Max**, **To Min**, **To Max** | <!-- [feature] node:map_range -->
| **Compare** | whether A is less, greater, equal or not equal to B, or less or greater or equal | **A**, **B** | <!-- [feature] node:compare -->
| **Match Text** | whether a text matches a pattern, such as `Shirt*, Pants` | **Text**, **Pattern** | <!-- [feature] node:match_text -->
| **Boolean Math** | and, or, exclusive or, not | **A**, **B** | <!-- [feature] node:boolean_math -->
| **Switch** | **On** while **Switch** is true, else **Off** | **Switch**, **Off**, **On** | <!-- [feature] node:switch -->
| **Random Value** | a repeatable random number per object or per vertex | **Minimum**, **Maximum**, **Seed** | <!-- [feature] node:random -->
| **Format Text** | text with `{a}`, `{b}`, `{name}` and `{index}` filled in | **Text**, **A**, **B** | <!-- [feature] node:format_text -->

## Formulas

**Expression** takes Python-style arithmetic: `+ - * / // % **`, comparisons,
`and`, `or`, `not` and `a if b else c`. A name of your own becomes an input.
List a built-in name in **Variables** to make it an input instead.

| Built in | Meaning |
| --- | --- |
| `frame`, `seconds` | the frame, and the time since the start |
| `index`, `count` | the object's place in the group, and the number of objects |
| `i` | the vertex index |
| `x`, `y`, `z` | the vertex's world position |
| `u`, `v`, `w` | its position from 0 to 1 in the bounding box along X, Y, Z. Not UVs |
| `nx`, `ny`, `nz` | its world normal |
| `pi`, `tau`, `e` | constants |

| Functions | |
| --- | --- |
| `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`, `atan2` | angles in radians |
| `sqrt`, `exp`, `log`, `abs`, `floor`, `ceil`, `round`, `sign`, `radians`, `degrees` | one number |
| `min`, `max` | up to 8 numbers |
| `clamp(v, lo, hi)` | `lo` is 0 and `hi` is 1 by default |
| `lerp(a, b, t)`, `smoothstep(lo, hi, v)` | blends |
| `where(c, a, b)` | `a` where `c` is true, else `b` |
| `noise(x, y, z)` | smooth noise from -1 to 1 |
| `rand(v, seed)` | a repeatable number from 0 to 1 |

A formula holds at most 4000 characters.

## Graph

```{figure} ../images/nodes/graph_actions.png
:alt: The Subgraph, Graph Input and Graph Output nodes and the three action nodes
:width: 642px
```

| Node | Does | Inputs |
| --- | --- | --- |
| **Subgraph** | uses another graph as one node | that graph's inputs | <!-- [feature] node:subgraph -->
| **Graph Input** | an input of this graph, with a **Name** and a kind | **Value**, used when nothing is wired from outside | <!-- [feature] node:graph_input -->
| **Graph Output** | an output of this graph, with a **Name** and a kind | **Value** | <!-- [feature] node:graph_output -->

## Actions

Wire **Then** into the next node's **After**, and the last one into **Solver Output**.

| Node | Does | Inputs |
| --- | --- | --- |
| **Action** | runs one [MCP tool](../integrations/mcp.md#exposed-tools), except the graph tools | **Tool** and its arguments | <!-- [feature] node:action -->
| **Apply Graph** | applies this graph | **After** | <!-- [feature] node:apply_action -->
| **Wait** | waits until idle, until the run finished, or for some seconds | **Timeout** (0, none) or **Seconds** (1) | <!-- [feature] node:wait_action -->

## Map Recipes

Add one with the texture icon on a diamond input, or from **Add > Map Recipes**.
The map runs from the input's current value to ten times it, within its limits.

| Recipe | Nodes it adds | Set afterwards |
| --- | --- | --- |
| **Gradient by Height** | Vertex Info, Separate XYZ, Map Range | the two ends | <!-- [feature] recipe:gradient -->
| **Painted Weights** | Vertex Group / Attribute, Map Range | the group name | <!-- [feature] recipe:painted -->
| **Image** | Image Texture, Map Range | the image | <!-- [feature] recipe:image -->
| **Noise Patches** | Expression, Map Range | `scale`, patches per meter (5) | <!-- [feature] recipe:noise -->
| **Hem** | Distance to Open Edge, Map Range | the hem width, **From Max** (0.05 m) | <!-- [feature] recipe:hem -->
| **Near an Object** | Distance to Object, Map Range | the object, and **From Max** (0.5 m) | <!-- [feature] recipe:near -->
| **A Map per Object** | Object Info, Match Text, Vertex Info, Separate XYZ, two Map Ranges, Switch | the pattern (`Shirt*`) | <!-- [feature] recipe:per_object -->
| **Sweep over Time** | Time, Expression, Map Range | `width` of the band (0.2) | <!-- [feature] recipe:sweep -->

## Force Recipes

Add one from **Add > Force Recipes**. It goes into **Solver Output** by itself.

| Recipe | Push | Set afterwards |
| --- | --- | --- |
| **Tornado** | swirls around a vertical axis, pulls in and lifts | **Center**, **Swirl**, **Pull**, **Lift** and **Turbulence** | <!-- [feature] recipe:tornado -->
| **Gust Front** | a front moving along X, then a flutter | `strength`, `start`, `speed` and `width` | <!-- [feature] recipe:gust -->
| **Fan** | a cone from a point | `Location`, `Direction`, `strength`, `reach`, `radius` and `spread` | <!-- [feature] recipe:fan -->
