# 🎨 Scene Setup via MCP

Use the MCP tools to build a scene before **Transfer** and **Run**. This page
gives the tools, their order and the numbers to check.

The order is below (see
[Instructions and Prompts](mcp.md#instructions-and-prompts)):

1. Connect.
2. Create a group, assign objects, constrain and set parameters.
3. Build, solve and fetch.

Steps 1 and 3 are in
[Connect, Transfer, Solve, Fetch](#connect-transfer-solve-fetch).

Group, pin, collider and parameter tools need no connection. Host tools such as
`start_remote_server`, `get_remote_status` and `transfer_data` refuse without
one. `transfer_data` also needs the remote server running.

:::{tip}
Call everything below with `tools/call`. Schemas are in the
[MCP Tool Reference](mcp_reference.rst).
:::

## Reading the Scene First

<!-- [feature] tool:get_scene_info -->
For a scene you did not build, start with `get_scene_info`. The
`blender://scene/current` resource returns the same JSON:

- `frame_start`, `frame_end`, `frame_current`, `blender_fps`
- `frame_count` and `fps` as the solver will use them
- every object's type, visibility, vertex and face counts (spline and point
  counts for curves) and `in_group`
- every active group's name, `uuid`, `object_type` and object names

Then read the details:

- `get_group_objects(group_uuid)`: each object's included flag, locks, PDRD
  hinge, bending reference, intersection allowances and tetrahedralizer
  settings. It also counts static operations, velocity keyframes and collision
  windows.
- `list_pins(group_uuid)`: a group's pins. <!-- [feature] tool:list_pins -->
- `get_scene_parameters`: the scene settings. <!-- [feature] tool:get_scene_parameters -->

`clear_solver` is `solver.clear()`: use it only to start over. It resets the
active scene's add-on state. It removes the vertex keyframes of keyframed pins
and leaves other mesh-data animation alone. An object a group of another scene
holds is kept ([Reset](python_api.md#reset)).

## A Tool Takes What the Panel Offers

A value the panel hides or greys out is refused. Examples:

- a strain limit while **Strain Limit** is off <!-- [feature] prop:ObjectGroup.strain_limit_percent -->
- a contact gap while the bounding-box ratio is used
- a lock axis while the lock is off
- a setting of the unselected tetrahedralizer backend
- a value on a held keyframe

The refusal names the switch. Send the switch in the same call where the tool
takes both.

## Use MCP Tools, Not Raw Python

Use `run_python_script` only for what no dedicated tool covers:

### Groups and materials

| Task | Tools |
| --- | --- |
| Create, delete, type a group | `create_group`, `delete_group`, `set_group_type` | <!-- [feature] tool:delete_group --> <!-- [feature] tool:set_group_type -->
| Assign objects | `add_objects_to_group` | <!-- [feature] tool:add_objects_to_group -->
| Material parameters | `get_group_material_properties`, `set_group_material_properties` | <!-- [feature] tool:get_group_material_properties --> <!-- [feature] tool:set_group_material_properties -->
| Padlocks, material keyframes | `set_group_material_locks`, `set_group_material_keyframe`, `remove_group_material_keyframe`, `list_group_material_keyframes` | <!-- [feature] tool:set_group_material_locks --> <!-- [feature] tool:list_group_material_keyframes --> <!-- [feature] tool:set_group_material_keyframe --> <!-- [feature] tool:remove_group_material_keyframe -->
| Presets | see [Material Parameters](#material-parameters-dont-invent-defaults) |

### Scene, connection and view

| Task | Tools |
| --- | --- |
| Scene parameters | `set_scene_parameters`, `set_scene_keyframe`, `list_scene_keyframes`, `remove_scene_keyframe` ([Keyframing](#keyframing-scene-settings)) | <!-- [feature] tool:list_scene_keyframes --> <!-- [feature] tool:set_scene_keyframe --> <!-- [feature] tool:remove_scene_keyframe -->
| Current frame, as the timeline sets it; playback stops (refusals below) | `set_current_frame`, `get_scene_info` | <!-- [feature] tool:set_current_frame -->
| Connection settings (including **Compute Device**, **Stop Idle Server After**, **Ping Interval**) | `get_connection_settings`, `set_connection_settings` |
| Viewport drawing (**Visualization** panel, gravity and wind previews) | `get_visualization_settings`, `set_visualization_settings` | <!-- [feature] tool:get_visualization_settings --> <!-- [feature] tool:set_visualization_settings -->
| Drawing of the simulated air ([Flow View](../workflow/sim/flow_view.md)) | `get_flow_view_settings`, `set_flow_view_settings`, `look_at_flow_slice`, `save_flow_pictures` |
| Eye icons and Show checkboxes (velocity, locks, pins, operations, colliders) | `get_viewport_previews`, `set_viewport_preview` | <!-- [feature] tool:get_viewport_previews -->
| Profiles | `list_profiles`, `load_profile`, `save_profile`, `clear_profile_path` ([Profiles](#profiles)) |

Setting the current frame is refused:

- out of range, or on a negative frame with **Allow Negative Frames** off;
- during a bake, capture, encode, render or Resolve;
- while a Run or Resume is unanswered.

### Geometry

| Task | Tools |
| --- | --- |
| Pins | `create_vertex_group`, `add_pin_vertex_group`, `add_pin_operation` | <!-- [feature] tool:create_vertex_group --> <!-- [feature] tool:add_pin_vertex_group --> <!-- [feature] tool:add_pin_operation -->
| Colliders | `add_static_op` (moving static), `add_invisible_wall`, `add_invisible_sphere` | <!-- [feature] tool:add_invisible_sphere -->
| Rods | `create_curve`, `add_curve_spline`, `set_curve_material`, `finalize_curve` ([Rods](#building-a-rod-from-control-points)) | <!-- [feature] tool:create_curve --> <!-- [feature] tool:add_curve_spline --> <!-- [feature] tool:set_curve_material --> <!-- [feature] tool:finalize_curve -->
| Sand grains | `convert_to_particle_mesh` | <!-- [feature] tool:convert_to_particle_mesh -->
| Thread and wrinkles | `add_stitch_line`, `set_stitch_line`, `remove_stitch_line`, `list_stitch_lines` ([Stitch Lines](../workflow/constraints/stitch_lines.md)); `add_rest_angle_map`, `set_rest_angle_map`, `key_rest_angle_map`, `remove_rest_angle_map`, `list_rest_angle_maps` ([Rest Angle Maps](../workflow/constraints/rest_angle_maps.md)) |

### Forces and air

| Task | Tools |
| --- | --- |
| Force fields | `set_force_field_settings`, `get_force_field_settings`, `set_force_field_targets`, `check_force_field_script` | <!-- [feature] tool:get_force_field_settings --> <!-- [feature] tool:set_force_field_settings --> <!-- [feature] tool:check_force_field_script --> <!-- [feature] tool:set_force_field_targets --> <!-- [feature] msg:SOLVER_OT_ForceFieldCheck.force_field_script_ok --> <!-- [feature] msg:SOLVER_OT_ForceFieldCheck.force_field_script -->
| Fluid simulators | `list_fluid_sims`, `get_fluid_grid`, `add_fluid_sim`, `set_fluid_sim`, `remove_fluid_sim`, `set_fluid_emitter`, `add_air_nozzle`, `aim_air_nozzle`, `resize_air_nozzle`, `remove_fluid_emitter`; a group picks one with its `fluid_sim` parameter ([Fluid Simulator](../workflow/params/fluid_simulator.md)) |

### Merges, seams and finishing

| Task | Tools |
| --- | --- |
| Snap and merge pairs | `snap_to_vertices`, `add_merge_pair`, `resnap_merge_pair`, `list_merge_pairs`, `set_merge_pair_properties`, `remove_merge_pair` | <!-- [feature] tool:add_merge_pair --> <!-- [feature] tool:remove_merge_pair --> <!-- [feature] tool:snap_to_vertices --> <!-- [feature] tool:set_merge_pair_properties --> <!-- [feature] tool:resnap_merge_pair -->
| Seams | `get_edge_run`, `sew_seam`, `list_seams`, `update_seam`, `remove_seam`, `rebuild_seams`, `suggest_seams` |
| Placing pieces and finished views | `bring_pieces_together`, `arrange_on`, `add_finished_view`, `remove_finished_view`, `list_finished_views` |
| Fastening and stitching | `fasten`, `sew_trimming`, `unfasten`, `list_fastened`, `topstitch`, `bar_tack`, `buttonhole`, `tack`, `remove_tack`, `list_tacks` | <!-- [feature] tool:sew_trimming -->
| Cloth, body and selections | `make_cloth`, `make_body`, `select_seam`, `select_fold_lines`, `select_stitch_line`, `select_node_objects` |
| Turned and held edges | `turn_edge`, `list_turned_edges`, `hold_edge`, `release_edge`, `list_held_edges` |
| Start pose and pattern | `start_from_frame`, `back_to_first_start`, `flatten_to_pattern` |
| Folds inside a piece | `set_fold_lines`, `list_fold_lines` |

See [Tailoring Seams](../workflow/tailor.md).

### Refining the mesh

| Task | Tools |
| --- | --- |
| More triangles where the cloth needs them | `run_simulation` with `passes`, `refine_shells`, `restore_original_meshes` ([Run in Passes](../workflow/sim/refine.md)) |

### Notes on merges, force fields and checks

- `snap_to_vertices` is **Snap A to B**: it moves A next to B, records stitch
  points and registers the pair. If A is in a **Static** group, B moves.
- `add_merge_pair` registers a pair without stitch points;
  `resnap_merge_pair` records them.
- `get_force_field_settings` lists callable script functions under
  `script_builtins` ([Force Fields](../workflow/params/force_fields.md)). Set a
  group's `force_field_weight` with `set_group_material_properties`.

Tools that add pin vertex groups, merge pairs or invisible colliders check
input first, for example:

- a missing object or vertex group
- a merge of an object with itself
- a sphere radius that is not positive
- a pin vertex group whose name contains `][`

`add_pin_operation` and `add_static_op` check their arguments.

A setting's limits are in the tool's input schema, and an out-of-range number
is refused ([Exposed Tools](mcp.md#exposed-tools)). `run_python_script` applies none of these checks.

Also:

- **Do not create temporary files** to stage Python code. Pass the string to
  `run_python_script`.
- **Do not work around a missing tool** with files or other programs. Report
  the gap.

## Placement and Clearance

The build refuses a start pose where elements cross, or sit closer than their
contact offsets. An
[intersection allowance](../workflow/params/material.md#allow-intersections)
can cover a pair. Before creating groups:

1. Remove all overlaps. Cloth starts **outside** the body it wraps, and
   colliders do not pierce each other.
2. Preferably, leave at least the contact gap between objects (see
   [Contact Gap and Contact Offset](../workflow/params/material.md#contact-gap-and-contact-offset)).
   In ratio mode the gap is a fraction of each object's bounding-box diagonal.

<!-- [feature] tool:get_object_bounding_box_diagonal -->
`get_object_bounding_box_diagonal(object_name)` returns two diagonals in Blender
units:

- `contact_length_diagonal`: the world-space box around the vertices. Ratio
  mode multiplies it by **Contact Gap Ratio** and **Contact Offset Ratio**. <!-- [feature] prop:ObjectGroup.contact_gap_rat --> <!-- [feature] prop:ObjectGroup.contact_offset_rat -->
- `largest_diagonal_distance`: the box around the local bounding box's corners.
  It is at least as large, and grows with rotation.

Prefer separating geometry. To let pieces pass through each other, use these
`set_group_material_properties` keys:

| Key | Checkbox |
| --- | --- |
| `allow_self_intersection` | **Allow Self-Intersections** | <!-- [feature] prop:ObjectGroup.allow_self_intersection -->
| `allow_inter_object_intersection` | **Allow Inter-Object Intersections** | <!-- [feature] prop:ObjectGroup.allow_inter_object_intersection -->
| `allow_inter_group_intersection` | **Allow Inter-Group Intersections** | <!-- [feature] prop:ObjectGroup.allow_inter_group_intersection -->
| `allow_existing_intersection` | **Allow Existing Intersections** | <!-- [feature] prop:ObjectGroup.allow_existing_intersection -->

- A **Sand** group does not take `allow_existing_intersection`.
- An allowed pair has no contact at all. No allowance separates an overlap.
- Invisible walls and spheres always collide.
- Coverage is per Blender object, and either side of a pair is enough. See
  [Which Pairs Each Setting Covers](../workflow/params/material.md#which-pairs-each-setting-covers)
  and
  [Only One Side Has to Allow It](../workflow/params/material.md#only-one-side-has-to-allow-it).

<!-- [feature] tool:set_intersection_allowance_objects -->
By default, an allowance covers all the group's objects (`..._all_objects`).
`set_intersection_allowance_objects` narrows one to named objects. Its
`allowance` is `self`, `inter_object`, `inter_group` or `existing`. See
[Allow Existing Intersections](../workflow/params/material.md#allow-existing-intersections).

<!-- [feature] prop:ObjectGroup.allow_rest_proximity -->
<!-- [feature] prop:ObjectGroup.rest_proximity_distance -->
`allow_rest_proximity` (**Allow Rest Proximity**) lets close pairs pass through
for the whole run. Pairs starting closer than `rest_proximity_distance`
(**Distance**, scaled by **World Scaling**) qualify. Both apply to the whole
group, with no `..._all_objects` switch. A **Sand** group takes neither. See
[Allow Rest Proximity](../workflow/params/material.md#allow-rest-proximity).

## Creating Sphere Primitives

Create an ico sphere (**Add > Mesh > Ico Sphere**), not a UV sphere. UV
triangles shrink at the poles; ico triangles are near-uniform.

```python
import bpy
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.5)
```

Pick `subdivisions` to hit the [1–3 % window](#mesh-resolution-window), not a
fixed default.

## Building a Rod from Control Points

A **Rod** group simulates curve objects:

1. `create_curve(name, bevel_depth, bevel_resolution, resolution_u, dimensions, clear_existing)`
   starts a pending curve; `name` cannot be empty. `clear_existing` (default
   true) deletes an existing curve of that name. A grouped curve or other object
   is refused. <!-- [feature] msg:OBJECT_OT_CreatePinVertexGroup.name_cannot_be_empty -->
2. `add_curve_spline(name, points, closed)` appends a Bezier spline of at least
   two `[x, y, z]` points and returns `spline_index`. Call once per strand.
3. Optional: `set_curve_material(name, spline_index, material_name, create_if_missing)`.
   `create_if_missing` creates a missing material.
4. `finalize_curve(name)` links the object and returns `object_name`.
5. `add_objects_to_group` it to a **Rod** group. Other group types skip curves
   with a warning.
6. Pin control points with
   `add_pin_vertex_group(group_uuid, "<object>::<name>", indices=[0, 7])`.
   `indices` for a mesh is refused. See
   [Pins on a Curve Rod](../workflow/constraints/pins.md#pins-on-a-curve-rod).

<!-- [feature] tool:get_average_edge_length -->
`get_average_edge_length` refuses curves.

A **Rod** group also takes a Hair Curves object (type `CURVES`, as made by
**Quick Fur**). No tool builds one. Its pins are point attributes:

- `add_pin_vertex_group(group_uuid, "<object>::Roots")` pins each curve's first
  two points.
- `indices` writes and pins a set of points.
- `weights` (one per index, above 0 and at most 1) makes a weighted pin. Its
  pull fades along the strand once `set_pin_settings` turns `use_pull` on.
  `list_pins` reports `weighted`. <!-- [feature] tool:set_pin_settings -->
- A lower pin in the list wins shared points. To hold roots exactly, move that
  pin below a weighted pin with `move_pin_vertex_group`. <!-- [feature] tool:move_pin_vertex_group -->

See [Hair Curves](../workflow/scene/hair_curves.md).

(mesh-resolution-window)=
## Mesh Resolution: The 1–3 % Window

Aim for an **average edge length of 1–3 % of the object's bounding-box
diagonal**. Finer meshes cost more to simulate. Neither tool enforces a range:

- `get_average_edge_length(object_name)`: mean world-space edge length, mesh
  objects only.
- `get_object_bounding_box_diagonal(object_name)`: use
  `contact_length_diagonal` ([Placement and Clearance](#placement-and-clearance)).

```text
ratio = average_edge_length / contact_length_diagonal
if 0.01 <= ratio <= 0.03:
    assign to group
elif ratio > 0.03:
    subdivide, or recreate at higher resolution
else:  # ratio < 0.01
    finer than the recommended range: acceptable, but it costs more to simulate
```

This applies to **Shell**, **Solid** and **Rod** groups. A **Sand** mesh has no
edges, so `get_average_edge_length` returns `0.0`.

## Subdividing to Reach the Window

For a coarse mesh, prefer **subdivision** over remeshing. Pins and vertex
groups survive it.

<!-- [feature] tool:get_object_vertices -->
A pin can grow: new vertices near a pinned one join its vertex group with
partial weight. A pin holds every vertex in the group, at any weight. Check with
`get_object_vertices`, and rewrite the group with `create_vertex_group` and
`replace=true`.

A merge pair does not survive: the object's vertex count changes, so the pair
is refused until re-snapped. Call `resnap_merge_pair`. It moves one object (the first, or the
other if the first is a **Static** collider). It leaves a small gap, so
recheck placement. See [Snap and Merge](../workflow/constraints/snap_merge.md).

Use **Simple** subdivision. The default Catmull-Clark rounds corners and changes
the silhouette.

```python
import bpy
obj = bpy.data.objects["Cloth"]
mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
mod.subdivision_type = "SIMPLE"   # NOT the default "CATMULL_CLARK"
mod.levels = 2                    # viewport level
mod.render_levels = 2             # same value as the viewport level
bpy.context.view_layer.objects.active = obj
bpy.ops.object.modifier_apply(modifier=mod.name)
```

Recheck the ratio, and subdivide again if it is still above 3 %.

## When to Delete and Recreate

Each Simple level multiplies a quad mesh's faces by 4. For procedural
primitives (ico sphere, cylinder, torus, grid), usually **delete and recreate**:

1. Record the name, transform, groups and everything naming the object: pin
   vertex groups, pin operations, allowance lists, merge pairs.
   - `remove_object_from_group` and `remove_all_objects_from_group` act as
     **Remove Object**. <!-- [feature] tool:remove_all_objects_from_group -->
   - They remove its pins, allowance entries, merge pairs, fetched animation
     and tint.
   - An object held by another scene's group (Linked Copy) keeps animation and
     tint.
   - `clear_local_animation` clears fetched animation of all active groups,
     with the same exception.
2. Delete the object and confirm it is gone. Otherwise the new one is named
   like `Cloth.001`.
3. Create the primitive with enough `subdivisions` or `resolution` to pass the
   1–3 % check.
4. Reapply the transform and `add_objects_to_group`. Then re-create:
   - vertex groups and pins: `create_vertex_group`, `add_pin_vertex_group`,
     `add_pin_operation`
   - allowance lists: `set_intersection_allowance_objects`
   - merge pairs: `add_merge_pair`, then `resnap_merge_pair`. Without stitch
     points a pair is refused; see `stitch_row_count` in `list_merge_pairs`
     and [Merge Pairs Without Snapping](../workflow/constraints/snap_merge.md#merge-pairs-without-snapping).

## Material Parameters: Don't Invent Defaults

1. Call `get_group_material_properties(group_uuid)`. It reports every parameter
   the group's type takes: value, default, description, and limits or enum
   identifiers. See [Material Parameters](../workflow/params/material.md).
   - `unit` marks stored units: `bend_plasticity_threshold` is in radians
     (the panel shows degrees).
   - `strain_limit_percent` and `contact_gap_limit_percent` are in percent.
2. Set only what the user asked for. Leave defaults for density, Young's
   modulus, Poisson ratio, friction and contact gap.
   `set_group_material_properties` writes nothing and refuses:
   - a number outside its limits, or an unknown enum identifier
   - a padlocked parameter (`locked`)
   - a keyframed parameter (`animated`), whose keyframes drive the solve
3. For requests like "make this cloth stiffer", prefer a preset:
   - `list_material_presets` lists **Shell** fabrics and **Solid** soft solids. <!-- [feature] tool:list_material_presets -->
   - `apply_material_preset(group_uuid, preset_name)` applies one to a group of
     that type ([Fabric Presets](../workflow/params/fabric_presets.md)). <!-- [feature] tool:apply_material_preset -->
   - Saved material profiles load with `list_profiles` and `load_profile`
     ([Profiles](#profiles),
     [Material Profiles](../workflow/params/material.md#material-profiles)).
4. To change a material during the solve, keyframe it with
   `set_group_material_keyframe(group_uuid, property_name, frame, value)`.
   Examples: a shrinking hem, rising friction, PDRD restitution keyed down.
   See [Padlocks and Keyframes](#padlocks-and-keyframes).

### Padlocks and Keyframes

<!-- [feature] tool:paste_material_parameters -->
`set_group_material_locks(group_uuid, locks)` closes or opens padlocks, as
`{"friction": true}`. Only rows with a padlock on the group's type are
accepted. A closed padlock keeps its value through `apply_material_preset`,
`paste_material_parameters`, MATERIAL `load_profile` and `set_group_type` to
ROD. The first three report it under `kept_locked`. See
[Padlocks](../workflow/params/material.md#padlocks).

`set_group_material_keyframe` sets `value` and keyframes it at `frame`.

- Only solver-sampled rows take keys: `keyframable` in
  `list_group_material_keyframes(group_uuid)`, `animatable` in
  `get_group_material_properties`. The former also lists existing keys.
- A closed padlock refuses the value.
- A keyed row refuses static values.
- `remove_group_material_keyframe(group_uuid, property_name, frame)` removes a
  key.
- A keyed **Shrink** is refused beside a strain limit or plasticity
  ([Keyframes](../workflow/params/material.md#keyframes)). <!-- [feature] prop:ObjectGroup.shrink --> <!-- [feature] prop:ObjectGroup.length_factor -->

## Keyframing Scene Settings

Set constant values with `set_scene_parameters` first. Then key what changes.
Only these can be keyed: `gravity`, `wind_direction`, `wind_strength`,
`air_density`, `air_friction`, `vertex_air_damp`, `step_size`.
`list_scene_keyframes` reports them and their keys.

- `set_scene_keyframe(setting, frame, value)` sets and keys the value at the
  Blender frame, replacing a key there.
  - `gravity` and `wind_direction` take `vector=[x, y, z]` instead of `value`.
  - Out-of-range values are refused, and so is `gravity` while
    `use_scene_gravity` is on, and `air_density` and
    `air_friction` while `real_air` is on.
  - `interpolation` (`CONSTANT`, `LINEAR`, `BEZIER`, ...) sets the key's
    **Interpolation Mode**.
  - `easing` (`AUTO`, `EASE_IN`, `EASE_OUT`, `EASE_IN_OUT`) sets the key's
    **Easing**. It needs an easing interpolation such as `SINE`; `CONSTANT`,
    `LINEAR` and `BEZIER` ignore it, so those are refused.
- `remove_scene_keyframe(setting, frame)` removes one key. With no keys, the
  setting is constant.

The solver follows Blender's curve between keys. For a step, key the standing
value with `interpolation="CONSTANT"`, or again on the frame before the change.
For the schedule tools such as `add_dynamic_param`, see
[Dynamic Parameters](../workflow/params/dynamic.md).

## Profiles

A profile is a TOML file of named entries, matching a panel profile row:

| Kind | Holds |
| --- | --- |
| `SCENE` | scene and dynamic parameters, invisible colliders |
| `MATERIAL` | one group's material parameters |
| `PIN` | one pin's operations |
| `CONNECTION` | solver host settings |

See [Scene Profiles](../workflow/params/scene.md#scene-profiles),
[Material Profiles](../workflow/params/material.md#material-profiles),
[Saving Operations to a Profile](../workflow/constraints/pins.md#saving-operations-to-a-profile)
and [Connection Profiles](../connections/profiles.md).

- `list_profiles(kind, group_uuid, path)` lists the bound file's entries, or
  `path`'s. A kind with no bound file is refused. `MATERIAL` and `PIN` need
  `group_uuid`; `SCENE` and `CONNECTION` refuse it.
- `load_profile(kind, name, group_uuid, vertex_group_identifier, path)`
  overwrites only the settings the entry names. Padlocked rows keep their value
  (`kept_locked`). `PIN` needs `vertex_group_identifier`
  (`object_name::vertex_group_name`).
- `save_profile(kind, name, group_uuid, vertex_group_identifier, path)` writes
  or replaces entry `name`, keeping others. `path` writes that file and binds
  the kind to it. The name `NONE` is refused.
- `clear_profile_path(kind, group_uuid)` unbinds the file, like the row's X
  icon (**Clear Scene Profile**, **Clear Material Profile**,
  **Clear Pin Profile** or **Clear Profile**). The file and applied settings
  stay. No tool removes a file entry. <!-- [feature] op:scene.clear_scene_profile --> <!-- [feature] op:object.clear_material_profile --> <!-- [feature] op:object.clear_pin_profile --> <!-- [feature] prop:ObjectGroup.material_profile_path --> <!-- [feature] prop:ObjectGroup.material_profile_selection --> <!-- [feature] prop:ObjectGroup.pin_profile_path --> <!-- [feature] prop:ObjectGroup.pin_profile_selection --> <!-- [feature] prop:State.scene_profile_path --> <!-- [feature] prop:State.scene_profile_selection -->

While connected or connecting, the load, save and clear tools refuse
`CONNECTION`. `path` is absolute, or `//` relative to the saved `.blend`.

## Strain Limit for Stiff Cloth

For stiff, low-stretch cloth, set `enable_strain_limit` to `true`.

- **Shell** and **Rod** groups have it; **Solid** does not.
- On **Shell** it has no effect while `shrink_x` or `shrink_y` is not `1`.
- `strain_limit_percent`: default `5.0` (5 % stretch), range 0 to 100.
- `0` applies no limit, so stiffer means a smaller positive value.

Lower it only if asked. Leave other defaults. See
[Strain Limit](../workflow/params/material.md#strain-limit).

## Contact Gap: Pick One Mode

`use_group_bounding_box_diagonal` switches between absolute and ratio gaps.
Sending `contact_gap` or `contact_offset` sets it `false`. Sending
`contact_gap_rat` or `contact_offset_rat` sets it `true`. Mixing both pairs in
one call is refused.

- **Rod**: absolute pair only, no switch. The ratio keys are refused.
- **Sand**: `contact_gap` only; a grain's contact offset is its radius.
- `contact_gap_limit_percent` (every type but **Sand** and **PDRD**): works with either
  mode, range 1 to 50, default 25. It caps each element's gap at that
  percentage of the room its mesh neighbors leave. The solved gap can be
  smaller than reported. Change it only if asked
  ([Local Gap Limit](../workflow/params/material.md#local-gap-limit)).

## Group-Type Cheat Sheet

For `set_group_type`, or `create_group`'s `type`:

| Object                                                 | Type       |
| ------------------------------------------------------ | ---------- |
| Static rigid collider (floor, mannequin, wall, table)  | `STATIC`   |
| Thin flexible surface (cloth, sheet, banner, shell)    | `SHELL`    |
| Volumetric flexible solid (rubber ball, sponge, foam)  | `SOLID`    |
| 1-D flexible line (rope, cable, hair strand)           | `ROD`      |
| Exactly-rigid moving body (no tetrahedralization)      | `PDRD`     |
| Granular body (loose grain-center vertices, no faces)  | `SAND`     |

Convert a regular mesh before a **Sand** group takes it, with
`convert_to_particle_mesh(object_name, grain_radius)`. It discards the faces
for grain centers. The radius is then locked, so choose it first. It reads as
`sand_grain_radius` with `"fixed": true` and refuses changes. See
[Sand-Specific](../workflow/params/material.md#sand-specific).

Before `transfer_data`, check with `get_active_groups` that each group has an
object, and that all intended objects are there.

## Connect, Transfer, Solve, Fetch

Work tools return once the work has started
([Long-Running Tools](mcp.md#tool-calls-and-long-running-tools)). Unmet
preconditions refuse with an error naming the action.

- Panel-button tools add `(status=..., error=...)`: `transfer_data`,
  `run_simulation`, `resume_simulation`, `resume_simulation_from`,
  `update_params`, `delete_remote_data`, `fetch_animation`,
  `clear_local_animation`.
- `start_remote_server` and `stop_remote_server` do not. Read
  `get_remote_status` or `get_connection_info`.

1. Connect with `connect` (panel settings) or a `connect_*` tool: `connect_ssh`,
   `connect_docker`, `connect_linux_native`, `connect_win_native` or
   `connect_mac_native`. Poll `get_connection_info` until
   `connection_status.connected` is `true`.
2. If `is_remote_server_running` returns `server_running: false`, call
   `start_remote_server`. Poll until `server_running` is `true`. <!-- [feature] tool:is_remote_server_running -->
3. Optional: go to **Starting Frame** (`set_current_frame`) and call
   `check_start_pose`. It lists what **Transfer** would refuse
   ([Check Start Pose](../workflow/sim/simulating.md#check-start-pose)).
4. Call `transfer_data`; poll `get_remote_status` until `current_status` is
   `Ready to Run`. Otherwise read `error`.
5. Call `run_simulation`; poll `get_remote_status` for progress.
6. Call `fetch_animation`; poll `get_fetch_status`.

**Compute device:**

- The native connect tools take `device` (**Compute Device**: `GPU` or `CPU`).
  `connect_linux_native` and `connect_win_native` also take `gpu_backend`
  (**GPU Backend**: `AUTO`, `CUDA`, `ROCM`).
- Empty keeps the panel values, **GPU** and **Automatic** by default.
- A native connection checks the choice at connect. While up, it refuses a
  different value.
- SSH and Docker read the choice at `start_remote_server`, which takes the same
  arguments.
- `list_solver_builds` reports the GPU and CPU builds and why the current choice
  would be refused. See {ref}`Choosing the build <choosing-the-build>`.

**Connection settings:**

- `get_connection_settings` reports each setting's value, default, limits and
  whether it can change now.
- `set_connection_settings` writes without connecting. It refuses connection
  fields while connected.
- It covers the SSH Command `command`, `server_idle_timeout` (seconds, `0`
  never, applied at Start Server) and `ping_interval`.
- `warnings` carries the panel's warning lines.
- Pick the GPU with `set_solver_gpu`; use the profile tools for profiles.
- `get_connection_info`'s `jupyter` gives the port, last exported notebook,
  **Open URL** address and `last_export_server`. `delete_jupyter_notebook` is
  refused over another connection. <!-- [feature] tool:delete_jupyter_notebook -->

## See Also

- [MCP Server](mcp.md): protocol, transport, security.
- [MCP Tool Reference](mcp_reference.rst): handlers and schemas.
- [Object Groups](../workflow/scene/object_groups.md): group types.
- [Material Parameters](../workflow/params/material.md): fields and defaults.
- [Fabric Presets](../workflow/params/fabric_presets.md): bundled presets.
