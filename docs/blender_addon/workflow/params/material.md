# 🧪 Material Parameters

Every object group has its own material parameters. The group's **Type** decides which rows its **Material Params** box draws. [Rows by Group Type](#rows-by-group-type) lists every row. For Static groups, including animation, see [Static Objects](../scene/static_objects.md).

```{figure} ../../images/material_params/group_type_popdown.png
:alt: The group type dropdown, popped open under the title Type, listing Solid (highlighted as the current type), Shell, Rod, Static, PDRD and Sand.
:width: 180px

The group type dropdown, next to the group's **Name** field. Picking a
**Type** changes the rows of the **Material Params** box (see
[Rows by Group Type](#rows-by-group-type)).
```

## The Material Params Box

The collapsible **Material Params** box sits at the bottom of each group card in the **Dynamics Groups** panel. Its header has:

- an arrow at the left that shows and hides the value rows
- the **Copy Material Params** and **Paste Material Params** icons at the right <!-- [feature] op:object.copy_material_params --> <!-- [feature] op:object.paste_material_params -->

Below the header are the **Preset** row (**Solid** and **Shell** only) and the profile row. Both stay visible while the box is collapsed.

Changing a group's **Type** changes the rows at once:

- **Switching to Rod** turns off **Use Object Bounding Box Diagonal**. It sets **Contact Gap** `0.001`, **Contact Offset** `0.005` and **Bend Stiffness** `1.0`. Of these three values, a padlocked row keeps its own.
- **Switching away from Rod** restores none of these. A new **Shell** group starts at **Bend Stiffness** `10.0`, so set the values again.
- **Any other change** resets the overlay color and changes the drawn rows. A row the new type does not draw keeps its value.

### Rows by Group Type

<!-- [feature] prop:ObjectGroup.contact_gap_limit_percent -->
A type draws only the rows it reads. The *contact box* is the unlabeled box with the contact gap and offset rows. **Local Gap Limit** is its last row. The rows are listed below in six groups.

#### Material and Friction Rows

| Row | Drawn on | Details |
| --- | --- | --- |
| **Model** | Solid, Shell | Solid: **Stable NeoHookean** or **ARAP**. Shell: **Baraff-Witkin** or **ARAP**. A Rod always uses ARAP and has no **Model** row. |
| **Density** | Solid, Shell, Rod, PDRD | kg/m³ on Solid and PDRD, kg/m² on Shell, kg/m on Rod. |
| **Restitution** | PDRD | 0 – 1. See [Restitution](#restitution). | <!-- [feature] prop:ObjectGroup.pdrd_restitution -->
| **Young's Modulus** and **Density-Normalized (Pa/ρ)** | Solid, Shell, Rod | The field label reads **(Pa/ρ)** while the checkbox is on and **(Pa)** while it is off. See [Density-Normalized (Pa/ρ)](#density-normalized-paρ). |
| **Poisson's Ratio** | Solid, Shell | The slider stops at 0.4999. The value must be above 0 and below 0.5. At `0` the solver stops with *Poisson's ratio must be positive*. | <!-- [feature] prop:ObjectGroup.shell_poisson_ratio --> <!-- [feature] prop:ObjectGroup.solid_poisson_ratio -->
| **Friction** | Solid, Shell, Rod, PDRD, Static, Sand | See [Shared Parameters](#shared-parameters). |

#### Contact Rows

| Row | Drawn on | Details |
| --- | --- | --- |
| **Contact Gap** and **Contact Offset**, or their ratios | All types | See [Contact Gap and Contact Offset](#contact-gap-and-contact-offset). |
| **Local Gap Limit** | Solid, Shell, Rod, Static | See [Local Gap Limit](#local-gap-limit). |
| **Collision Active Duration Windows** | Solid, Shell, Rod, PDRD | Off by default. See [Active collision windows](../scene/object_groups.md#active-collision-windows). | <!-- [feature] prop:ObjectGroup.use_collision_windows -->

#### Bending, Stretch and Inflation Rows

| Row | Drawn on | Details |
| --- | --- | --- |
| **Bend Stiffness** | Shell, Rod | A Shell draws **Bending Stiffness (Warp)** and **Bending Stiffness (Weft)** below it. A Rod draws it in a **Bend** box below the contact rows; see [Bend Stiffness on a Rod](#bend-stiffness-on-a-rod). | <!-- [feature] prop:ObjectGroup.bend_warp --> <!-- [feature] prop:ObjectGroup.bend_weft -->
| **Stretch Scale (Warp)**, **Stretch Scale (Weft)**, **Woven Shear** and **Shear Ratio** | Shell | **Baraff-Witkin** only. See [Woven Cloth](#woven-cloth). | <!-- [feature] prop:ObjectGroup.warp_scale --> <!-- [feature] prop:ObjectGroup.weft_scale --> <!-- [feature] prop:ObjectGroup.enable_shear_ratio --> <!-- [feature] prop:ObjectGroup.shear_ratio -->
| **Shrink** | Solid, Shell, Rod | Solid: one **Shrink** field. Shell: **Shrink X** and **Shrink Y**. Rod: **Shrink** just under **Friction**. |
| **Enable Strain Limit** and **Strain Limit** | Shell, Rod | See [Strain Limit](#strain-limit). |
| **Inflate** and **Pressure (Pa)** | Shell | See [Inflate](#inflate). | <!-- [feature] prop:ObjectGroup.enable_inflate --> <!-- [feature] prop:ObjectGroup.inflate_pressure -->

#### Maps, Plasticity and Rest Shape Rows

| Row | Drawn on | Details |
| --- | --- | --- |
| **Spatial Material Maps** | Solid, Shell, Rod | See [Spatial Material Maps](#spatial-material-maps). |
| **Plasticity** | Solid, Shell | See [Plasticity](#plasticity). |
| **Skin** | Solid | See [Skin](#skin). | <!-- [feature] prop:ObjectGroup.enable_skin -->
| **Rest Angle** and **Bend Plasticity** | Shell, Rod | See [Rest Angle and Bend Plasticity](#rest-angle-and-bend-plasticity). | <!-- [feature] prop:ObjectGroup.bend_rest_angle_source -->
| **Rest Shape (per object)** | Solid, Shell | See [Rest Shape (per object)](#rest-shape-per-object). | <!-- [feature] prop:AssignedObject.rest_shape_source -->

#### Motion, Damping and Stitch Rows

| Row | Drawn on | Details |
| --- | --- | --- |
| **Velocity Overwrite** | Solid, Shell, Rod, PDRD | Titled **Velocity (free launch)** on PDRD. Rod has no spin controls. See [Velocity Overwrite](#velocity-overwrite). |
| **Lock Translation** box | Solid, Shell, Rod, PDRD, Sand | See [Lock Translation and Lock Rotation](#lock-translation-and-lock-rotation). | <!-- [feature] prop:AssignedObject.lock_translation_enable -->
| **Tetrahedralizer** | Solid | See [Tetrahedralizer (per object)](#tetrahedralizer-per-object). | <!-- [feature] prop:AssignedObject.tet_backend -->
| **Rayleigh Damping** | Solid, Shell, Rod | See [Rayleigh Damping](#rayleigh-damping). |
| **Stitch Stiffness** | Solid, Shell | See [Shell-Specific](#shell-specific) and [Solid-Specific](#solid-specific). |
| **Hinge** | PDRD | See [Hinge Joints](#hinge-joints). | <!-- [feature] prop:ObjectGroup.show_pdrd_hinge --> <!-- [feature] prop:AssignedObject.pdrd_hinge_enable -->

#### Sand, Static and Scene Rows

| Row | Drawn on | Details |
| --- | --- | --- |
| **Grain Radius (m)** and **Particle Mass (g)** | Sand | See [Sand-Specific](#sand-specific). | <!-- [feature] prop:ObjectGroup.sand_grain_radius --> <!-- [feature] prop:ObjectGroup.sand_particle_mass -->
| **Apply Soft Constraints** | Static | See [Apply Soft Constraints](#apply-soft-constraints). | <!-- [feature] prop:ObjectGroup.enable_soft_constraint -->
| **Allow Intersections** box | All types | Sand has no **Allow Existing Intersections** or **Allow Rest Proximity** checkbox. See [Allow Intersections](#allow-intersections). |
| **Force Field Weight** | All types except Static | See [Per-Group Weight](force_fields.md#per-group-weight). |
| **Influenced by Fluid Simulator** | All types except Sand | See [Fluid Simulator](fluid_simulator.md#influenced-by-fluid-simulator). |

A `.blend` or material profile can carry **Stable NeoHookean** on a **Shell** group. The **Model** row then draws blank, with *Stable NeoHookean is not offered for shells; Transfer will refuse* under it. Choose **ARAP** or **Baraff-Witkin**, or **Transfer** refuses the group.

```{figure} ../../images/material_params/box_shell.png
:alt: The Dynamics Groups panel with Material Params expanded on a Shell group, as one tall column. Below the Preset and Open Profile rows come Model, Density, Young's Modulus, Poisson's Ratio and Friction, the contact box with a Local Gap Limit slider at 25 percent, the collision windows checkbox, the bending rows, Shrink X and Shrink Y, Enable Strain Limit with Strain Limit 5.00 percent, Inflate with Pressure, Spatial Material Maps, Plasticity with Theta and Threshold, Rest Shape, Rest Angle with Bend Plasticity, Velocity Overwrite, Lock Translation, Rayleigh Damping, Stitch Stiffness, the Allow Intersections box, Force Field Weight and an empty Influenced by Fluid Simulator field.
:width: 500px

The **Material Params** box expanded on a **Shell** group, with **Enable
Strain Limit**, **Inflate**, **Plasticity** and **Bend Plasticity** switched
on to show their fields. Other types draw fewer rows; see
[Rows by Group Type](#rows-by-group-type).
```
<!-- [feature] prop:ObjectGroup.enable_bend_plasticity -->

### Preset

The **Preset** dropdown applies a bundled material to a **Shell** or **Solid** group. See [Fabric Presets](fabric_presets.md) for the list, the values and the rules.

The dropdown names the preset whose values the group has. It reads **Custom** once a value differs. A preset sets only the rows it names and turns on **Density-Normalized (Pa/ρ)**. It never changes the group's **Type**. A padlocked row keeps its value.

### Padlocks

Most numeric rows carry a padlock at their right end. A closed padlock keeps the row's value against:

- a **Preset** or material profile
- **Paste Material Params**
- switching the group's **Type** to **Rod**

The value field is grayed out, but the padlock and keyframe control stay usable. A padlock does not mute animation: a locked row with keyframes still follows its curve.

<!-- [feature] prop:ObjectGroup.soft_constraint_stiffness -->
No padlock exists on toggles, dropdowns, **Local Gap Limit**, **Force Field Weight** or the soft-constraint **Stiffness**. The fields inside map, lock, velocity and hinge boxes have none either.

Over [MCP](../../integrations/mcp.md):

- `set_group_material_locks(group_uuid, locks)` closes and opens padlocks. `locks` is a dictionary such as `{"friction": true}`.
- `get_group_material_properties` reports each padlock as `locked`.
- `set_group_material_properties` refuses a new value for a locked row.
- `apply_material_preset`, `paste_material_parameters` and `load_profile` keep locked values and name them under `kept_locked`.

### Keyframes

These rows offer Blender's keyframe control (the dot or diamond at the right end), whatever the group's **Type**:

- **Young's Modulus**, **Poisson's Ratio** and **Friction**.
- **Bend Stiffness**, **Bending Stiffness (Warp)** and **Bending Stiffness (Weft)**.
- **Deformation Damping** and **Bending Damping**. <!-- [feature] prop:ObjectGroup.bending_damping -->
- **Contact Gap** and **Contact Offset**, and their ratio rows.
- **Strain Limit** and **Pressure (Pa)**.
- **Shrink X** and **Shrink Y** on a **Shell**, and **Shrink** on a **Solid**.
- **Theta** and **Threshold** in the **Plasticity** box, and **Bend Theta**, **Bend Threshold** and **Bend Recovery** in **Bend Plasticity**. <!-- [feature] prop:ObjectGroup.plasticity --> <!-- [feature] prop:ObjectGroup.plasticity_threshold --> <!-- [feature] prop:ObjectGroup.bend_plasticity --> <!-- [feature] prop:ObjectGroup.bend_plasticity_threshold -->
- **Restitution** (**PDRD** only).

**Transfer** accepts only these keyframes and refuses any other, naming the property:

| **Type** | Accepted keyframes |
| --- | --- |
| **Shell** | Every row in the list above. |
| **Solid** | **Friction**, **Contact Gap** and **Contact Offset** (or ratios), and **Shrink**. Keys on **Young's Modulus**, **Poisson's Ratio**, **Theta**, **Threshold** or **Deformation Damping** are refused. | <!-- [feature] prop:ObjectGroup.deformation_damping -->
| **PDRD** | **Friction**, **Restitution**, **Contact Gap**, **Contact Offset**. |
| **Static** | **Contact Gap** and **Contact Offset**, only on a collider in the solved scene: animated, soft-constrained or cross-stitched (see [Only One Side Has to Allow It](#only-one-side-has-to-allow-it)). On a collider that never moves, the scene build stops and names the key. |
| **Rod**, **Sand** | None. |

Remove a refused keyframe, or split the change into separate solves.

The densities, a **Rod**'s **Shrink**, **Particle Mass**, Sand **Friction** and **Stitch Stiffness** have a padlock but no keyframe control. Every unlisted group setting is read once, at the solve's **Starting Frame**. **Transfer** stops, naming the data path, when:

- a saved file still carries a keyframe on such a setting
- a driver or NLA strip sits on any group setting, keyframeable ones included

See [Dynamic Parameters](dynamic.md#supported-parameters).

Over MCP:

- `set_group_material_keyframe(group_uuid, property_name, frame, value)` sets the value and keys it at `frame`, replacing any key there. A locked row can only be keyed at its current value. Optional `interpolation` takes the Graph Editor's **Interpolation Mode** values (`CONSTANT`, `LINEAR`, `BEZIER`, ...). Optional `easing` (`AUTO`, `EASE_IN`, `EASE_OUT`, `EASE_IN_OUT`) takes the **Easing** values. It needs an easing interpolation such as `SINE`; with `CONSTANT`, `LINEAR` or `BEZIER` it is refused.
- `list_group_material_keyframes(group_uuid)` reports the keyable rows (`keyframable`) and each key with its `interpolation` and `easing`.
- `remove_group_material_keyframe(group_uuid, property_name, frame)` removes one key.

### Profile Buttons: Open / Clear / Reload / Save

A **material profile** is a TOML file of named entries, each holding a group's material values. Use it to reuse a tuned material across groups and scenes. The profile row sits under the **Material Params** header (below **Preset**, if drawn). It works like the [connection profile row](../../connections/profiles.md#the-profile-row).

<!-- [feature] op:object.save_material_profile -->
Without a loaded profile, the row shows **Open Profile** and the **Save Material Profile** icon. With one, it shows the **Profile** dropdown and four icon buttons. Hover over an icon to read its name.

```{figure} ../../images/material_params/profile_copy_paste_row.png
:alt: Dynamics Groups panel of a Shell group with Material Params collapsed. The header has the Copy Material Params and Paste Material Params icons at its right end, followed by the Preset row and a profile row with an Open Profile button and a Save Material Profile icon.
:width: 500px

**No profile loaded.** The profile row holds **Open Profile** and the
**Save Material Profile** icon (the floppy disk). The **Copy Material
Params** and **Paste Material Params** icons sit at the right end of the
header.
```

```{figure} ../../images/material_params/profile_row_loaded.png
:alt: Dynamics Groups panel after loading a material profile. The Profile dropdown is set to Cotton and four icons follow it: folder (Open Material Profile), X (Clear Material Profile), refresh (Reload Material Profile), disk (Save Material Profile).
:width: 500px

**Profile loaded.** The **Profile** dropdown (here set to `Cotton`, an entry
of the loaded file) lists every entry in the file. The four icons to its
right are the buttons in the table below, left to right.
```

| Icon | Button | Effect |
| --- | --- | --- |
| Folder | **Open Material Profile** | Pick a `.toml` file. **Profile** lists its entries by name. The first is applied at once, except to padlocked rows. Choosing another entry applies it. | <!-- [feature] op:object.open_material_profile -->
| X | **Clear Material Profile** | Forgets the file and returns to **Open Profile**. The group keeps its values. |
| Circular arrows | **Reload Material Profile** | Rereads the file and applies the selected entry. Use it after editing the file. | <!-- [feature] op:object.reload_material_profile -->
| Floppy disk | **Save Material Profile** | With a profile loaded, overwrites the selected entry without asking. Otherwise opens a file picker with an **Entry Name** field (default `Default`). It creates or extends the file and loads it. Other entries stay; a same-named entry is replaced. |

An entry that cannot be applied changes nothing. The dropdown stays on the last applied entry. The reason shows in red under the row and in the status bar.

To add an entry to a loaded file:

1. Click **Clear Material Profile**.
2. Click **Save Material Profile**.
3. Choose the file and type a new **Entry Name**.

:::{important}
**Create profile files with the Save Material Profile icon, not by hand.** [Material Profiles](#material-profiles) shows the file format.

Applying a profile also restores the group's **Type** and overlay color. An entry saved from a **Shell** group turns the target into a **Shell**.

A profile stores every group-level material value, whatever the **Type**. It does not store:

- padlocks
- **Apply to All Objects** switches and their object lists <!-- [feature] prop:ObjectGroup.allow_self_intersection_all_objects --> <!-- [feature] prop:ObjectGroup.allow_inter_object_intersection_all_objects --> <!-- [feature] prop:ObjectGroup.allow_inter_group_intersection_all_objects --> <!-- [feature] prop:ObjectGroup.allow_existing_intersection_all_objects -->
- **Spatial Material Maps** rows
- a **Sand** group's **Grain Radius**
- per-object settings (velocity keyframes, locks, hinge, tetrahedralizer overrides, collision window ranges)

Set these on the group after applying a profile.
:::

### Copy / Paste

The **Copy Material Params** and **Paste Material Params** icons move material values between groups without a file.

- **Copy** takes every material value, including the **Allow Intersections** checkboxes. It skips name, **Type**, overlay color, padlocks, profile and preset selection, **Apply to All Objects** switches and all lists.
- **Paste** skips padlocked rows and reports, for example, *Material params pasted; 2 locked value(s) kept*. <!-- [feature] msg:OBJECT_OT_PasteMaterialParams.material_params_pasted_locked_value_s --> <!-- [feature] msg:OBJECT_OT_PasteMaterialParams.material_params_pasted -->
- **Paste** applies type-specific rows (density, moduli, Poisson's Ratio and so on) only from the copied group's own **Type**. Pasting a **Shell** onto a **Solid** leaves the Solid's density and moduli alone.
- **Paste** is disabled until you have copied.
- The clipboard is emptied when you open another file or quit Blender.

<!-- [feature] tool:copy_material_parameters -->
Over MCP, use `copy_material_parameters(group_uuid)` and `paste_material_parameters(group_uuid)`. A paste with an empty clipboard is refused. Its result lists padlocked rows under `kept_locked`.

### Per-Object Pulldowns

These boxes edit one object at a time through a pulldown:

- **Velocity Overwrite**
- **Collision Active Duration Windows**
- **Lock Translation**
- **Hinge**
- **Reference (per object)**
- **Rest Shape (per object)**
- **Tetrahedralizer**

<!-- [feature] prop:AssignedObject.included -->
A pulldown lists only objects whose **Include** checkbox is on, at the left of the object's row in the [group's object list](../scene/object_groups.md). It reads **None** while no object is included.

## Shared Parameters

These rows work the same way on every group type that draws them. The keys are the add-on's property names. A material profile stores every key here. A group's `.param` attribute takes all of them too.

### Friction and Contact Distances

| UI label | Property key | Default | Drawn on | Description |
| --- | --- | --- | --- | --- |
| **Friction** | `friction` | 0.5 | Solid, Shell, Rod, PDRD, Static | Coulomb friction coefficient (0 – 1). **Sand** has its own **Friction** (`sand_friction`, default 0.0). |
| **Contact Gap** | `contact_gap` | 0.001 | All types | Absolute gap in Blender units (0.001 – 0.01). Drawn while **Use Object Bounding Box Diagonal** is off, and always on **Rod** and **Sand**. |
| **Contact Offset** | `contact_offset` | 0.0 | Solid, Shell, Rod, PDRD, Static | Absolute offset in Blender units (0 – 0.03). Drawn while that checkbox is off, and always on **Rod**. Switching to **Rod** sets `0.005`. |
| **Use Object Bounding Box Diagonal** | `use_group_bounding_box_diagonal` | `True` | Solid, Shell, PDRD, Static | Makes contact distances ratios of each object's bounding-box diagonal. |
| **Contact Gap Ratio** | `contact_gap_rat` | 0.001 | Solid, Shell, PDRD, Static | Gap as a fraction of that diagonal (0.00001 – 1). Drawn while the checkbox is on. |
| **Contact Offset Ratio** | `contact_offset_rat` | 0.0 | Solid, Shell, PDRD, Static | Offset as a fraction of that diagonal (0 – 1). Drawn while the checkbox is on. |
| **Local Gap Limit** | `contact_gap_limit_percent` | 25 | Solid, Shell, Rod, Static | Largest share of the room between mesh neighbors the gap may take, in percent (1 – 50). No keyframe, no padlock. |

### Intersection Rows

| UI label | Property key | Default | Drawn on | Description |
| --- | --- | --- | --- | --- |
| **Allow Self-Intersections** | `allow_self_intersection` | `False` | All types | An object passes through itself. Always on and not editable on **Static**. |
| **Allow Inter-Object Intersections** | `allow_inter_object_intersection` | `False` | All types | An object passes through every other object. |
| **Allow Inter-Group Intersections** | `allow_inter_group_intersection` | `False` | All types | An object passes through objects of other groups. |
| **Allow Existing Intersections** | `allow_existing_intersection` | `False` | All types except Sand | Pairs overlapping at the start pass through. |
| **Allow Rest Proximity** | `allow_rest_proximity` | `False` | All types except Sand | Pairs starting closer than **Distance** pass through. |
| **Distance** | `rest_proximity_distance` | 0.001 | All types except Sand | Distance for **Allow Rest Proximity** (0 or more, scaled by **World Scaling**). Drawn while that checkbox is on. No padlock. |

### Force and Fluid Rows

| UI label | Property key | Default | Drawn on | Description |
| --- | --- | --- | --- | --- |
| **Force Field Weight** | `force_field_weight` | 1.0 | All types except Static | Scales the scene's force fields for this group (0 or more; slider stops at 2). `0` leaves it unaffected. |
| **Influenced by Fluid Simulator** | `fluid_sim` | empty | All types except Sand | Name of the [fluid simulator](fluid_simulator.md) whose air pushes this group and is pushed by it. No padlock. |
| **Strand Diameter (m)** | `strand_diameter` | 0.00008 | Rod | How thick one strand is, for the [fluid simulator's drag](fluid_simulator.md#hair-threads-and-ropes). Not scaled by **World Scaling**. Drawn while a fluid simulator is picked. No padlock. | <!-- [feature] prop:ObjectGroup.strand_diameter -->

### Friction at a Contact

<!-- [feature] prop:State.friction_mode -->
When two objects touch, the solver combines their **Friction** values. The scene-wide **Friction Mode** (`friction_mode`), in **Advanced Params** of **Scene Configuration**, sets the rule:

| Mode | Result | Effect |
| --- | --- | --- |
| **Minimum** (`MIN`, default) | `min(friction_A, friction_B)` | Both sides need a high value for a high-friction contact. |
| **Maximum** (`MAX`) | `max(friction_A, friction_B)` | One high-friction object raises friction on everything it touches. |
| **Mean** (`MEAN`) | `0.5 * (friction_A + friction_B)` | The average. |

## Spatial Material Maps
<!-- [feature] list:OBJECT_UL_MaterialMapsList --> <!-- [feature] prop:ObjectGroup.material_maps_index -->

A **Spatial Material Maps** box lists maps. Each map varies one material parameter across a surface or along a strand. Examples are a stiffer collar, a creasing region or hair with a stiff root. The list is empty by default, giving one value over the whole group.

The box sits above **Plasticity** on **Shell** and **Solid** groups, and above **Bend** on **Rod** groups. Each vertex blends between two numbers by its weight:

- weight `0`: the group's own slider, the same as unmapped
- weight `1`: the row's **Target**

Weights come from a painted vertex group or a float attribute. A map belongs to the group. Every object with **Include** on needs a source with the row's name.

### Which Parameters Can Be Mapped

Maps work on **Shell**, **Solid** and **Rod** groups. On **PDRD**, **Static** or **Sand**, **Transfer** refuses an enabled map, naming the parameter and **Type**.

| Parameter (row dropdown) | Key (MCP) | Value at weight 0 | Applies to |
| --- | --- | --- | --- |
| **Young's Modulus** | `young-mod` | **Young's Modulus** | Shell, Solid, Rod |
| **Friction** | `friction` | **Friction** | Shell, Solid, Rod |
| **Deformation Damping** | `deformation-damping` | **Deformation Damping** | Shell, Solid, Rod |
| **Plasticity Rate** | `plasticity` | **Theta**, in the **Plasticity** box | Shell, Solid |
| **Bending Stiffness** | `bend` | **Bend Stiffness** | Shell, Rod |
| **Bending Damping** | `bending-damping` | **Bending Damping** | Shell, Rod |
| **Strain Limit** | `strain-limit` | **Strain Limit** (a percentage) | Shell, Rod |
| **Bend Plasticity Rate** | `bend-plasticity` | **Bend Theta**, in **Bend Plasticity** | Shell, Rod |
| **Bend Recovery** | `bend-recovery` | **Bend Recovery**, with **Bend Plasticity** or **Keeps Folds** on | Shell, Rod |
| **Bending (Warp)** | `bend-warp` | **Bending Stiffness (Warp)** | Shell |
| **Bending (Weft)** | `bend-weft` | **Bending Stiffness (Weft)** | Shell |
| **Stretch Scale (Warp)** | `warp-scale` | **Stretch Scale (Warp)** | Shell |
| **Stretch Scale (Weft)** | `weft-scale` | **Stretch Scale (Weft)** | Shell |
| **Shear Ratio** | `shear-ratio` | **Shear Ratio**, with **Woven Shear** on | Shell |
| **Shear Limit** | `shear-limit` | **Shear Limit**, with **Enable Strain Limit** on | Shell |
| **Bend Friction** | `bend-friction` | **Bend Friction** | Shell |
| **Fold Share** | `bend-plasticity-share` | **Fold Share**, with **Keeps Folds** on | Shell |
| **Inflation Pressure** | `pressure` | n/a | none |

The dropdown lists all eighteen entries on every **Type**. A row the group's **Type** does not read is drawn in alert color.

**Target** uses the slider's unit. A **Strain Limit** target is a percentage, and a **Young's Modulus** target follows **Density-Normalized (Pa/ρ)**. A target below the slider's minimum is refused, not clamped. `0` is valid for every parameter except **Young's Modulus** (minimum `0.01`).

A **Bending (Warp)** or **(Weft)** map with a positive target requests directional bending even with both sliders at `0`. A mesh without a UV map then shows the *has no UV map* warning.

Changing **Type** keeps the map rows. A **Type** that can use none still draws the box, so you can remove them.

:::{note}
**Inflation Pressure cannot be mapped.** **Transfer** and the MCP map tools refuse it, and the tools do not offer it. Use the uniform **Pressure (Pa)** field.
:::

### Adding a Map

1. Paint a vertex group, or write a float attribute, on each object of the group.
2. Expand **Material Params** and find **Spatial Material Maps**.
3. Click **+** (**Add Material Map**) to add and select a row. <!-- [feature] op:object.ppf_add_material_map -->
4. Pick the parameter in the row's dropdown.
5. Type the vertex group or attribute name in **Name**. An unnamed row is drawn in alert color and stops **Transfer**.
6. Set **Target**. A **Young's Modulus** row left at `0` is refused.

<!-- [feature] prop:DynParamItem.param_type --> <!-- [feature] prop:MaterialMapItem.parameter --> <!-- [feature] prop:MaterialMapItem.enabled -->
<!-- [feature] op:object.ppf_remove_material_map -->
A new row has **Parameter** **Young's Modulus**, **Source** **Vertex Group**, empty **Name**, **Target** `0` and **Enable** ticked. On a group of only Hair Curves objects, **Source** starts on **Attribute**. Click **-** (**Remove Material Map**) to remove the selected row.

<!-- [feature] prop:MaterialMapSample.source_name -->
<!-- [feature] prop:MaterialMapItem.source_name -->
A list row shows **Enable**, the parameter, the source name, a `+N` badge for map samples and **Target**. The selected row expands into **Source**, **Name** and **Target**.

**Source** sets where weights come from:

- **Vertex Group**: weight paint. A vertex outside the group reads `0`.
- **Attribute**: a Float or Integer point-domain attribute of the *evaluated* mesh, such as one from a Store Named Attribute node. The evaluated mesh must keep the base mesh's vertex count. **Disable in Viewports** (monitor icon) or excluding the collection stops modifiers, so the attribute cannot be read. **Hide in Viewport** (eye icon) does not.

**Hair Curves** objects have no vertex groups, so **Source** must be **Attribute**. A **Vertex Group** source stops **Transfer** with a message saying to switch. The attribute is a Float, Integer or Boolean on the hair's points. It is the groom's own, or written by a Geometry Nodes modifier above the first curve-generating modifier. See [Stiffness Along a Strand](../scene/hair_curves.md#stiffness-along-a-strand).

Weights outside `0`–`1` are clamped. A non-finite weight is refused, naming the object, source and vertex.

A map row takes no keyframe: one on its fields stops **Transfer**, which points you to map samples. Copy/Paste and material profiles do not carry map rows.

### Map Samples
<!-- [feature] list:OBJECT_UL_MaterialMapSamplesList --> <!-- [feature] prop:MaterialMapItem.samples_index -->

A map can change over the solve. The row's source applies at the start frame. Each *map sample* names another source that applies at its own frame. Weights interpolate linearly between consecutive entries, and the last one holds. To hold one source over an interval, name it in both bounding entries.

<!-- [feature] hint:_draw_material_maps.the_source_above_is_the_map -->
The sample list sits under *The source above is the map at the start frame*. Each row reads **Frame N** beside a source name. The selected sample shows **Frame**, **Source** and **Name**.

- **+** (**Add Map Sample**) adds one at the playhead with the row's **Source** type, sorted by frame. At or before the start frame, it goes to the next frame, with a message. <!-- [feature] op:object.ppf_add_material_map_sample -->
- **-** (**Remove Map Sample**) removes the selected sample. <!-- [feature] op:object.ppf_remove_material_map_sample -->
- A second sample on one frame is refused with a warning.

Only **Shell** groups take samples. **Transfer** refuses a keyed map on **Solid** or **Rod**.

You can keyframe a parameter and map it at once. The map then blends from the keyframed value at each frame.

:::{important}
**A sample names a different source. It does not re-read one source at a different frame.** Every source is read once, at the starting frame. To move weights, author several vertex groups or attributes and name them in consecutive samples.
:::

### What Happens at Transfer

<!-- [feature] hint:_draw_material_maps.interior_values_are_extended_from_the -->
**Transfer** reads every source at the **Starting Frame** and ships one weight per vertex. Each triangle, tetrahedron or strand segment uses its vertices' average. On a **Solid**, you paint the visible mesh, and the interior takes values extended from it. The box notes *Interior values are extended from the painted surface*. Every element lands between the slider and the target.

A row with **Enable** off is skipped. **Transfer** stops with a message in these cases.

Sources and objects:

- a missing source name, or one an included object lacks
- an unreadable source: not a point-domain scalar, or a changed vertex count
- a **Vertex Group** source on Hair Curves
- an included object that is missing or cannot carry weights

Rows, targets and samples:

- a parameter the group's **Type** does not read
- two rows on one parameter
- a target that is non-finite or below the slider's minimum
- a parameter the group has switched off (see below)
- a sample at or before the start frame, two on one frame, one unnamed, or any on a non-**Shell**

A switched-off parameter is, for example, **Strain Limit** with **Enable Strain Limit** unticked. It can also be **Plasticity Rate** with **Plasticity** off. A **Shell** shrink other than `1` also disables **Strain Limit**. The message names the condition.

A curve object in a **Rod** group cannot carry weights. Convert it to a mesh or Hair Curves, or remove it.

:::{admonition} Under the hood
:class: toggle

The value on an element is `base + (target - base) * w`. `w` is the element's average weight, and `base` the group's value (animated, if keyframed). The averaging happens at scene build.

The per-element values replace the uniform value in the solver's triangle, tetrahedron and segment tables. Rod bending at a vertex takes the mean of its two segments.

Inflation Pressure cannot be mapped: a group has one value of it.

On a Solid, surface vertices of the tetrahedral mesh take the weights of the closest Blender triangle. Interior vertices take the Laplace extension. So weights stay inside `0`–`1`.
:::

### Maps From MCP

Maps have no fluent Python method or `group.param` attribute. Six MCP tools edit them, also callable by [Raw Operator Dispatch](../../integrations/python_api.md#fallback-raw-operator-dispatch):

| Tool | Effect |
| --- | --- |
| `add_material_map(group_uuid, parameter, source_type, source_name, target_value, enabled)` | Adds a row. | <!-- [feature] tool:add_material_map -->
| `set_material_map(group_uuid, index, ...)` | Changes fields; omitted ones keep their value. The whole row is checked, so change `parameter` and `target_value` together. | <!-- [feature] tool:set_material_map -->
| `remove_material_map(group_uuid, index)` | Removes a row and its samples. | <!-- [feature] tool:remove_material_map -->
| `list_material_maps(group_uuid)` | Reports rows, mappable parameters, each row's `base_property` and any `gate_closed_reason` (parameter switched off). | <!-- [feature] tool:list_material_maps -->
| `add_material_map_sample(group_uuid, index, frame, source_name, source_type)` | Adds a **Shell** sample; `source_type` defaults to the row's. | <!-- [feature] tool:add_material_map_sample -->
| `remove_material_map_sample(group_uuid, index, frame)` | Removes a sample. | <!-- [feature] tool:remove_material_map_sample -->

`index` counts from zero and renumbers after a removal. `parameter` is the key in [Which Parameters Can Be Mapped](#which-parameters-can-be-mapped). `source_type` is `VERTEX_GROUP` (**Vertex Group**) or `ATTRIBUTE` (**Attribute**). `source_name`, `target_value` and `enabled` are **Name**, **Target** and **Enable**.

The tools check a row when you add or edit it. They refuse:

- **Inflation Pressure**, or a parameter the **Type** does not read
- a **Target** outside its slider's range
- a second enabled row on one parameter
- a sample on a non-**Shell**, at or before the starting frame, or on a taken frame

The vertex group or attribute is only checked at **Transfer**, so you can create it later. See the [MCP Tool Reference](../../integrations/mcp_reference.rst).

## Lock Translation and Lock Rotation

Every dynamic group (**Solid**, **Shell**, **Rod**, **PDRD**, **Sand**) draws a **Lock Translation** box. It sits below **Velocity Overwrite**, or below the contact box on **Sand**. It holds two independent per-object locks:

- **Lock Translation** keeps the center of mass on a fixed world-space line through its start position. Rotation and deformation stay free.
- **Lock Rotation** restricts the best-fit rigid rotation to a fixed world-space axis. Translation and deformation stay free. <!-- [feature] prop:AssignedObject.lock_rotation_enable -->

<!-- [feature] prop:ObjectGroup.preview_lock_translation -->
The header has an object pulldown and an eye icon (**Preview Axis**) showing every enabled lock in the group. Over MCP, `set_viewport_preview(group_uuid, lock_translation=true)` is the eye.

<!-- [feature] prop:AssignedObject.lock_translation_all --> <!-- [feature] prop:AssignedObject.lock_translation_axis --> <!-- [feature] prop:AssignedObject.lock_rotation_all --> <!-- [feature] prop:AssignedObject.lock_rotation_axis --> <!-- [feature] prop:AssignedObject.lock_rotation_prohibit_axis -->
**Lock Translation** reveals **Lock All Translations** and **Translation Axis**. **Lock Rotation** reveals **Lock All Rotations**, **Prohibit Rotation on Axis** and **Rotation Axis**. Both axes default to `(1, 0, 0)`.

| Field | Effect |
| --- | --- |
| **Lock All Translations** | Pins the center of mass to its start point. |
| **Lock All Rotations** | Forbids rotation about every axis. |
| **Translation Axis**, **Rotation Axis** | World-space directions; length is ignored. |
| **Prohibit Rotation on Axis** | Off: the axis is the only rotational freedom. On: rotation about it is forbidden, and the perpendicular plane stays free. |

While a **Lock All** box is on, its axis row (and **Prohibit Rotation on Axis**) is grayed out, with a note. Your value returns when you untick it. A zero axis is refused, with *Axis is zero; scene build will fail until it is non-zero*.

Use locks for a body sliding on a rail or a wheel turning on an axle. A lock reaches the solver only for objects with **Include** on.

<!-- [feature] tool:set_object_locks -->
`group.param` has no lock attributes. Over MCP, `set_object_locks(group_uuid, object_name, ...)` sets them, and `get_group_objects` reports them under `locks`.

| Argument | Panel |
| --- | --- |
| `lock_translation_enable` | **Lock Translation** |
| `lock_translation_all` | **Lock All Translations** |
| `lock_translation_axis` | **Translation Axis**, `[x, y, z]` |
| `lock_rotation_enable` | **Lock Rotation** |
| `lock_rotation_all` | **Lock All Rotations** |
| `lock_rotation_axis` | **Rotation Axis**, `[x, y, z]` |
| `lock_rotation_prohibit_axis` | **Prohibit Rotation on Axis** |

Omitted arguments keep their value. The tool refuses:

- a **Static** group
- an enabled per-axis lock left with a zero axis
- writing an axis or `lock_rotation_prohibit_axis` while the lock covers all axes

## Rayleigh Damping

**Solid**, **Shell** and **Rod** groups draw a **Rayleigh Damping** box (stiffness-proportional damping). Values are in seconds and cannot be negative. Sliders stop at 0.1, but you can type larger values.

| UI label | Property key | Default | Applies to | Description |
| --- | --- | --- | --- | --- |
| **Deformation Damping** | `deformation_damping` | 0.0 | Solid, Shell, Rod | Damps stretch, membrane and solid deformation (seconds). |
| **Bending Damping** | `bending_damping` | 0.0 | Shell, Rod | Damps bending (seconds). |

Bending damping is usually smaller than deformation damping.

:::{note}
**PDRD**, **Sand** and **Static** groups draw no **Rayleigh Damping** box.
:::

:::{admonition} Under the hood
:class: toggle

Damping adds a `(beta/dt) * K` term, where `K` is the element tangent stiffness and `beta` the coefficient. The deformation term reuses the SPD-projected deformation Hessian. The bending term uses a lagged-dihedral form, so it always dissipates energy. Tetrahedra use only the deformation term.
:::

## Density-Normalized (Pa/ρ)

**Shell**, **Solid** and **Rod** groups draw **Density-Normalized (Pa/ρ)** (`young_mod_density_normalized`, default `True`) beside **Young's Modulus**. It decides what the field's number means:

| Checkbox | Field label | Value | Changing **Density** |
| --- | --- | --- | --- |
| On | **Young's Modulus (Pa/ρ)** | Density-normalized, the unit the solver reads. | Leaves the hanging shape unchanged. Air slows a lighter cloth more. | <!-- [feature] prop:ObjectGroup.rod_young_modulus --> <!-- [feature] prop:ObjectGroup.shell_young_modulus --> <!-- [feature] prop:ObjectGroup.solid_young_modulus -->
| Off | **Young's Modulus (Pa)** | A true modulus, such as from a material table. The add-on divides it by density. | Changes the motion. |

Set it in the panel, through `group.param`, a [material profile](#material-profiles) or `set_group_material_properties`. While it is on, `group.param` moduli are in Pa/ρ. [Presets](fabric_presets.md) turn it on.

## Strain, Plasticity and Velocity

These rows are drawn on more than one group type.

### Strain Limit

Drawn on **Shell** and **Rod** groups. **Strain Limit** caps stretch beyond rest length, for cloth or rope that must not visibly stretch.

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Enable Strain Limit** | `enable_strain_limit` | `False` | Turns the limit on. |
| **Strain Limit** | `strain_limit_percent` | 5.0 | Largest stretch as a percentage, 0 – 100. `0` applies no limit. Shown only while enabled. |
| **Shear Limit** | `shear_limit_degrees` | 0.0 | **Shell** only. Largest angle in degrees by which warp and weft may leave the right angle, 0 – 89. `0` is none. Needs a UV map. No keyframe. | <!-- [feature] prop:ObjectGroup.shear_limit_degrees -->
| **Ease In** | `ease_in` | `False` | Lets cloth start past the limit and draw in to its flat pattern. **Shell** groups with a [Flat Pattern](#rest-shape-per-object) object only. | <!-- [feature] prop:ObjectGroup.ease_in -->

On a **Shell** group, a **Shrink X** or **Shrink Y** other than `1` disables the limit. The panel then shows *Shrink/extend disables strain limiting*. A **Rod** group has no such condition.

**Ease In** is for a piece placed around a body larger than its cut size. Its stretched triangles start on an enlarged pattern, which shrinks to the real one over at least 0.2 s, as fast as the cloth follows. The main panel shows *Easing in: N left* during the run. If some never arrive, it warns *Ease In unfinished* with the worst stretch: the cloth is held open, so cut it larger. `get_remote_status` reports the same as `rest_easing`.

**Transfer** refuses **Ease In** when:

- a triangle past the limit starts more than 50% over its pattern
- a **Shell** or **Solid** group in the scene has **Plasticity** on
- an object's **Rest Shape** follows its shape-key mix
- a pin uses **Track Rest-Pose Deformation**
- a **Shrink** in the scene is keyframed

### Plasticity

Drawn on **Solid** and **Shell** groups. **Plasticity** adds permanent deformation, as in crushed foil or a dented sheet. Where stretch differs from rest by more than **Threshold**, the rest shape drifts toward the current shape at rate **Theta**.

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Plasticity** | `enable_plasticity` | `False` | Turns plasticity on. |
| **Theta** | `plasticity` | 0.5 | Creep rate per second, 0 and up (slider stops at 10). Shown while **Plasticity** is on. |
| **Threshold** | `plasticity_threshold` | 0.0 | Dead zone as a fraction of rest size, 0 and up (slider stops at 1). Shown while **Plasticity** is on. |

**Theta** `0` is purely elastic. Each second, `0.5` absorbs about 39% of the difference, `1` 63% and `5` 99%. A **Threshold** of `0.02` ignores stretches within 2%.

On a **Solid**, **Plasticity** conflicts with a pin using [Track Rest-Pose Deformation](../constraints/pins.md#track-rest-pose-deformation). The pin panel shows *Plasticity and rest-pose tracking cannot both be on; Transfer will refuse*. **Transfer** names the group and pin until you turn one off.

### Rest Angle and Bend Plasticity

Drawn on **Shell** and **Rod** groups. **Rest Angle** sets where each shell hinge or rod joint is relaxed. **Bend Plasticity** lets that angle drift.

The rows are listed below as rest angle and folds, bend friction, and bend plasticity.

#### Rest Angle and Fold Rows

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Rest Angle** | `bend_rest_angle_source` | `FLAT` | **Flat / Straight** (`FLAT`): hinges flat, joints straight. **From Initial Geometry** (`FROM_GEOMETRY`): from the input pose. **From Reference Geometry** (`FROM_REFERENCE`): from each object's reference. |
| **Keeps Folds** | `keep_folds` | `False` | **Shell** only. Cloth bent tighter than **Fold Radius** stays bent there. See [the notes below](#keeps-folds-and-fold-radius). | <!-- [feature] prop:ObjectGroup.keep_folds -->
| **Fold Radius** | `fold_radius` | 0.0125 | A bend rounder than this springs back fully; a larger radius keeps more folds. See [the notes below](#keeps-folds-and-fold-radius). | <!-- [feature] prop:ObjectGroup.fold_radius -->
| **Fold Share** | `fold_share` | 1.0 | How much of a bend past **Fold Radius** stays, 0 to 1. Shown while **Keeps Folds** is on. Cannot be keyframed. | <!-- [feature] prop:ObjectGroup.fold_share -->

(keeps-folds-and-fold-radius)=

##### Keeps Folds and Fold Radius

- **Keeps Folds** also softens cloth where it lies over an edge, such as a waistband or a table. It sets the bend plasticity itself, so the **Bend Plasticity** rows are not drawn while it is on.
- A bend tighter than **Fold Radius** keeps the curvature beyond `1 / Fold Radius`, so with `0.02` a bend of 8 mm rests at about 13 mm.
- Keep the radius smaller than the bends the cloth hangs in by itself, or its flutes stay as creases. Use about `0.015` for wool suiting, `0.017` for cotton poplin.
- The radius is a length in the scene, scaled by [World Scaling](scene.md#world-scaling) like **Contact Gap**.
- It means the same on a fine and on a coarse mesh, but a fold cannot be tighter than about two edges.

##### Fold Share

The part of a bend that **Fold Share** does not keep springs back, however long the cloth is held. At `1` all of it stays, and cloth over an edge gives way like a hinge. A lower share keeps lighter creases and holds the cloth up better.

#### Bend Friction Rows

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Bend Friction** | `bend_friction` | 0.0 | **Shell** only. Holds a soft bend. 0 and up (slider stops at 200); `0` is none. See [Bend Friction](#bend-friction-notes). | <!-- [feature] prop:ObjectGroup.bend_friction -->
| **Bend Friction Range** | `bend_friction_range` | 10.0 | Change of curvature over which the friction builds up. A smaller change springs back. Below about `5` the friction acts up to 15 % too strongly. Cannot be keyframed. | <!-- [feature] prop:ObjectGroup.bend_friction_range -->

(bend-friction-notes)=

##### Bend Friction

- It acts as threads rubbing on each other do. Its value is the largest curvature the cloth keeps once let go, in 1/m of the real cloth, so **World Scaling** does not change it.
- Cotton shirting is about `40` and wool suiting about `20`, from memory of published measurements.
- It works with **Keeps Folds** on or off, and it stiffens the drape.

#### Bend Plasticity Rows

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Bend Plasticity** | `enable_bend_plasticity` | `False` | Lets the rest angle drift from where **Rest Angle** puts it. |
| **Bend Theta** | `bend_plasticity` | 0.5 | Creep rate per second, 0 and up (slider stops at 10). Shown while **Bend Plasticity** is on. |
| **Bend Threshold** | `bend_plasticity_threshold` | 0 | Dead-zone angle around the rest angle, 0 and up (slider stops at 180°). Shown while **Bend Plasticity** is on. |
| **Bend Recovery** | `bend_recovery` | 0.0 | How fast a crease opens again, per second, 0 and up (slider stops at 10). `0` keeps creases for good. Shown while **Bend Plasticity** or **Keeps Folds** is on. | <!-- [feature] prop:ObjectGroup.bend_recovery -->
| **Creep Max Speed** | `bend_creep_max_speed` | 0.0 | Bending speed, in radians per second, above which creases stop forming and recovering. `0` is no limit. Shown while **Bend Plasticity** or **Keeps Folds** is on. Cannot be keyframed. | <!-- [feature] prop:ObjectGroup.bend_creep_max_speed -->

- **Bend Recovery** opens a crease toward the angle the cloth was built with. Once let go, a crease fades to about a third in `1 / Bend Recovery` seconds.
- **Creep Max Speed** makes cloth crease only where it rests. Cloth that is carried or turned as a whole counts as at rest.

#### How Creases Form

With **Bend Plasticity** on, the rest angle drifts once the difference exceeds **Bend Threshold**. A pressed fold on cloth that starts flat still opens to its rest angle. It drifts only once it bends back by more than the threshold. A fold that snaps open can swing past its rest angle and set there. More **Vertex Air Damping** avoids it.

**Keeps Folds** and **Bend Plasticity** also work under **From Reference Geometry**. A pressed fold has the angle of its reference, and wearing the cloth adds folds to it. Cloth that starts bent, such as a sleeve around an arm, does not crease from that alone. A shape-key mix that is animated is the exception, since it sets the angles at every step; **Transfer** refuses the two together.

#### Layout by Type

| **Type** | Layout |
| --- | --- |
| **Shell** | One box below **Plasticity**: **Rest Angle**, **Reference (per object)** under **From Reference Geometry**, then **Keeps Folds** and **Bend Plasticity**. |
| **Rod** | **Rest Angle** and **Reference (per object)** in the **Bend** box, under **Bend Stiffness**. **Bend Plasticity** has its own box below **Strain Limit**. |

#### Reference Rest Angle

Under **From Reference Geometry**, every object in the group needs a reference. **Transfer** refuses an object without one, by name.

1. Set **Rest Angle** to **From Reference Geometry**.
2. In **Reference (per object)**, pick an object.
3. Pick its **Source**:
   - **Reference Object** (default): a topological copy with moved vertices (by modifier, geometry nodes or hand). Make it active and click the eyedropper (**Pick Reference Object**). The eyedropper is gray unless a mesh or curve is active. **X** (**Clear Reference Object**) clears it. <!-- [feature] op:object.pick_bend_reference --> <!-- [feature] op:object.clear_bend_reference -->
   - **Shape Key**: the stored shape of one key, picked in the search field. **Value** sliders, other keys and modifiers have no effect. **Basis** qualifies. Only meshes work; a curve or **Hair Curves** row says so. <!-- [feature] prop:ZOZO_CTS_OT_Set.value --> <!-- [feature] prop:AssignedObject.bend_ref_shape_key -->
   - **Shape Key Mix (Animated)**: the object's whole shape-key mix, before modifiers. Animated values (keyframes, drivers, NLA) make the rest angle follow. Absolute shape keys (**Relative** off) are refused.

Reference topology is checked on pick and at **Transfer**. Renaming or removing a shape key makes **Transfer** refuse the object until you pick again. Each object keeps one reference of each kind; **Source** selects which is read.

##### What the Rows Show

The **Reference Object** row shows the name, *No reference set: Transfer refuses this object*, or *Missing:* and the name.

The mix row reads *Mix is animated: the rest angle follows it* or *Mix is not animated: the rest angle is the current mix*. Only shell hinges animate. An animated mix on **Rod** reads *An animated mix needs a Shell group* and is refused at **Transfer**. With **Keeps Folds** or **Bend Plasticity** on, it reads *Mix is animated and Keeps Folds is on: Transfer refuses this*, or the same with *Bend Plasticity*.

##### Older Scenes

Older versions of the add-on hid both settings under **From Reference Geometry** and did not send them. A scene saved with one of them still on now uses it; turn it off to get the old result.

An older scene that used the former **From Reference Geometry** checkbox opens with **Rest Angle** set to **From Reference Geometry**. Every object in the group then reads its reference.

##### Setting a Reference Over MCP

Over MCP, first set `bend_rest_angle_source` to `FROM_REFERENCE` with `set_group_material_properties`. Then use:

- `set_bend_reference(group_uuid, object_name, reference_object_name)`: the reference needs the same vertex count and connectivity (faces for **Shell**, edges for **Rod**). Modifiers and geometry nodes are evaluated first. A curve rod is compared at its control points. A mismatch is refused and named. <!-- [feature] tool:set_bend_reference -->
- `set_bend_reference_shape_key(group_uuid, object_name, shape_key_name)` <!-- [feature] tool:set_bend_reference_shape_key -->
- `set_bend_reference_shape_key_mix(group_uuid, object_name)` <!-- [feature] tool:set_bend_reference_shape_key_mix -->

Each call sets the object's **Source**. An empty `reference_object_name` or `shape_key_name` clears the reference and is always accepted. Other calls need **From Reference Geometry**. `get_group_objects` reports `bend_reference`, with `source` `OBJECT`, `SHAPE_KEY` or `SHAPE_KEY_MIX`.

### Rest Shape (per object)

Drawn on **Shell** and **Solid** groups, below **Plasticity**. The rest shape is what each object's elasticity springs back toward.

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Source** | `rest_shape_source` | `INITIAL` | **Starting Pose** (`INITIAL`): the pose at start. **Shape Key Mix (Animated)** (`SHAPE_KEY_MIX`): the shape-key mix. **Flat Pattern (UV Map)** (`UV_PATTERN`, **Shell** only): the UV map, laid flat. |
| **UV Map** | `pattern_uv_map` | empty | UV map holding the pattern. Empty uses the active one. | <!-- [feature] prop:AssignedObject.pattern_uv_map -->
| **Pattern Scale** | `pattern_scale` | `1.0` | Meters per UV unit. | <!-- [feature] prop:AssignedObject.pattern_scale -->

#### Shape Key Mix (Animated)

**Shape Key Mix (Animated)** uses the whole mix before modifiers. With animated values (keyframes, drivers, NLA), the rest shape follows, so a sleeve can shorten or a body swell. The object stays fully dynamic. The row reads *Mix is animated: the rest shape follows it* or *Mix is not animated: the rest shape is the current mix*.

On a **Solid**, the mix moves the surface and **Transfer** carries it into the tetrahedra. Uniform stretch, squash, shear or rotation reaches the interior exactly; the rest is smoothed inward. Mass stays as built.

**Transfer** refuses the mix, naming the object, in these cases.

The object's own keys, modifiers and frames:

- the object has no shape keys, or they are absolute (**Relative** off)
- a modifier changes the vertex count
- a pin uses **Track Rest-Pose Deformation** on the object
- a mix frame collapses a **Shell** triangle
- a mix frame collapses or inverts tetrahedra holding over 5% of a **Solid**'s volume (squashing or mirroring)

Settings on the group or scene:

- the **Shell** group has **Strain Limit** on
- the group has **Plasticity** on
- any object in the scene has **Plasticity** or a keyframed **Shrink**

A few flat or inverted tetrahedra in a **Solid** are allowed. The solver holds them at a minimum thickness, and the build log gives their count.

#### Flat Pattern (UV Map)

**Flat Pattern (UV Map)** cuts the object the way a tailor cuts cloth. The UV map times **Pattern Scale** is the piece on the table, and the pose at start is only where it begins.

- Each edge pulls toward its length in the pattern.
- Seam lengths, ease and **Strain Limit** are measured against the pattern.
- The grain follows the pattern: warp along U, weft along V, unless [**Grain**](#grain) turns it.

**Transfer** refuses the pattern, naming the object, in these cases.

The map and mesh:

- the group is not a **Shell** group, or the object has no such UV map
- a vertex has more than one UV position (the map is cut inside the piece); split the object there and sew it
- a vertex belongs to no face
- a modifier changes the faces; apply it
- a triangle is flat in the map, or turned over against its neighbors

Lengths, strain and stitches:

- an edge starts below half or above twice its pattern length
- a triangle starts past the group's **Strain Limit** and **Ease In** is off
- the object has a welded stitch (a snapped pair with **Weld**, or **Weld Stitches**); sew the pieces with a seam instead

[Check Start Pose](../sim/simulating.md#check-start-pose) reports the **Strain Limit** case before a **Transfer**.

<!-- [feature] tool:set_rest_shape_source -->
Over MCP, `set_rest_shape_source(group_uuid, object_name, source, pattern_uv_map, pattern_scale)` takes `INITIAL`, `SHAPE_KEY_MIX` or `UV_PATTERN`. `get_group_objects` reports `rest_shape_source`, `pattern_uv_map` and `pattern_scale`.

#### Grain

<!-- [feature] prop:AssignedObject.grain_angle -->
**Grain** (`grain_angle`), on **Shell** groups, is the direction of the warp threads on the object's UV map, in degrees counterclockwise from U. The default `0` lays the warp along U. `90` lays it along V, the length of a pattern piece drawn upright. `45` is a bias cut.

Everything that differs between warp and weft follows it: **Bending Stiffness (Warp)** and **(Weft)**, **Shrink X** and **Shrink Y**, and the settings of [Woven Cloth](#woven-cloth). The rest shape, the seams and the UV map stay as they are. An arrow on the piece in the viewport shows the direction. A face drawn mirrored on the UV map is turned over first, so its threads run the way they are drawn.

An object without a UV map takes no **Grain**: **Transfer** refuses an angle other than `0`.

<!-- [feature] tool:set_grain_angle -->
Over MCP, `set_grain_angle(group_uuid, object_name, angle)` takes degrees, -180 to 180. `get_group_objects` reports `grain_angle`.

### Velocity Overwrite
<!-- [feature] list:OBJECT_UL_VelocityKeyframesList --> <!-- [feature] prop:AssignedObject.velocity_keyframes_index -->

**Velocity Overwrite** sets an object's velocity at chosen frames, to launch or push it. An empty list leaves the object passive.

The box is on **Solid**, **Shell**, **Rod** and **PDRD** groups, above **Lock Translation**. **PDRD** titles it **Velocity (free launch)**. Each object has its own keyframe list.

1. Pick the object in the header pulldown.
2. Move the timeline to the target frame.
3. Click **+** (**Add**). The keyframe lands on the current frame, or frame 1 if earlier. A duplicate frame is refused with *Frame N already has a keyframe*.
4. Select the keyframe and set its fields.
5. To delete it, click **-** (**Remove**).

The header also has:

- **Copy Velocity Keyframes**: stores the object's list; grayed out while empty. <!-- [feature] op:object.copy_velocity_keyframes -->
- **Paste Velocity Keyframes**: replaces the object's list; grayed out until you copy. Opening another file or quitting Blender empties the clipboard. <!-- [feature] op:object.paste_velocity_keyframes -->
- **Preview Direction** (eye): shows velocity directions in the viewport.

A list row reads `Frame N (summary)`: `speed m/s [x, y, z]` for translation, `ω=…°/s axis` for spin, such as `ω=90°/s PC3`. The axis is `PC1`, `PC2`, `PC3`, `X`, `Y`, `Z` or `CUSTOM`. With both overwrites, a semicolon joins the two summaries. With neither, the row shows *No Op*.

| Field | Meaning |
| --- | --- |
| **Frame** | 1 or later. |
| **Enable Translational Velocity Overwrite** | On by default. Reveals **Direction** (X, Y, Z) and **Speed (m/s)**. | <!-- [feature] prop:VelocityKeyframe.enable_translational -->
| **Enable Angular Velocity Overwrite** | Off by default, not on **Rod**. Reveals **Spin Axis**, signed **Angular Speed (°/s)** and, for that axis choice, **Custom Axis**. | <!-- [feature] prop:VelocityKeyframe.enable_angular --> <!-- [feature] prop:VelocityKeyframe.angular_axis --> <!-- [feature] prop:VelocityKeyframe.angular_axis_custom --> <!-- [feature] prop:VelocityKeyframe.angular_speed -->
| **Spin Axis** | **Principal Axis 1**, **Principal Axis 2**, **Principal Axis 3** (default), **World X**, **World Y**, **World Z**, **Custom Axis**. |

Fields under an unticked checkbox are hidden. Only the direction of **Direction** and **Custom Axis** matters. With its box ticked, a `(0, 0, 0)` **Direction** with nonzero **Speed** is refused at **Transfer**. So is a `(0, 0, 0)` **Custom Axis** with nonzero **Angular Speed**. The message names object and frame.

The last translational keyframe at or before the **Starting Frame** sets the starting velocity. Later ones apply at their own frame. A spin keyframe at or before the **Starting Frame** applies from the start.

Speeds are in the animation's time, so **Time Scale** (see [Scene Parameters](scene.md)) applies: `0.5` halves every speed, the starting one included. **Speed** also scales with [World Scaling](scene.md#world-scaling); **Angular Speed** does not.

```{figure} ../../images/material_params/velocity_overwrite.png
:alt: Dynamics Groups panel of a PDRD group with Material Params expanded. The Velocity (free launch) box lists four keyframes: Frame 1 (0.0 m/s), Frame 30 (0.5 m/s, selected), Frame 60 (1.0 m/s) and Frame 90 (0.3 m/s). Its header holds the copy, paste and eye icons and an object pulldown, and plus and minus buttons sit beside the list. Below it are Frame 30, Enable Translational Velocity Overwrite ticked with Direction 1, 0, 0 and Speed 0.50, and Enable Angular Velocity Overwrite unticked.
:width: 500px

The velocity box with four keyframes (frames 1, 30, 60 and 90), here on a
**PDRD** group, where it is titled **Velocity (free launch)**; **Solid**,
**Shell** and **Rod** groups title it **Velocity Overwrite**. The object
pulldown at the top picks the object the list belongs to, **+** and **-** add
and remove a keyframe, and the selected keyframe's fields are below the list.
```

From Python, `Group.set_velocity(object_name, direction, speed, frame=1, ...)` adds a keyframe; see [Group Surface](../../integrations/python_api.md#group-surface). Over MCP:

| Tool | Effect |
| --- | --- |
| `add_velocity_keyframe(group_uuid, object_name, frame, direction, speed, ...)` | Adds a keyframe. | <!-- [feature] tool:add_velocity_keyframe -->
| `set_velocity_keyframe(group_uuid, object_name, index, ...)` | Edits by position in the frame-ordered list. A new `frame` retimes it and returns `new_index`. | <!-- [feature] tool:set_velocity_keyframe -->
| `remove_velocity_keyframe` | Removes the keyframe at a `frame`. | <!-- [feature] tool:remove_velocity_keyframe -->
| `list_velocity_keyframes` | Lists frame, direction and speed. | <!-- [feature] tool:list_velocity_keyframes -->
| `clear_velocity_keyframes` | Empties the list. | <!-- [feature] tool:clear_velocity_keyframes -->
| `copy_velocity_keyframes(group_uuid, object_name)`, `paste_velocity_keyframes(group_uuid, object_name)` | The clipboard icons. | <!-- [feature] tool:copy_velocity_keyframes --> <!-- [feature] tool:paste_velocity_keyframes -->
| `set_viewport_preview(group_uuid, velocity=true)` | The eye. | <!-- [feature] tool:set_viewport_preview -->

| Argument | Panel |
| --- | --- |
| `frame` | **Frame**, 1 or later. Duplicates are refused. |
| `direction`, `speed` | **Direction** and **Speed (m/s)**. `speed` is 0 or more. |
| `enable_translational` | **Enable Translational Velocity Overwrite**. |
| `enable_angular` | **Enable Angular Velocity Overwrite**. On by default when `angular_speed` is not `0`. |
| `angular_axis` | **Spin Axis**: `PC1`, `PC2`, `PC3`, `X`, `Y`, `Z` or `CUSTOM`. `0`, `1`, `2` also name the principal axes. |
| `angular_axis_custom` | **Custom Axis**. |
| `angular_speed` | **Angular Speed (°/s)**, signed. |

## Shell-Specific

A **Shell** group (cloth) draws these rows, plus the [shared rows](#rows-by-group-type).

### Stiffness and Density Rows

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Model** | `shell_model` | `BARAFF_WITKIN` | **Baraff-Witkin** (`BARAFF_WITKIN`) or **ARAP** (`ARAP`). |
| **Density (kg/m²)** | `shell_density` | 1.0 | Areal density. Range 0.01 – 10000. | <!-- [feature] prop:ObjectGroup.shell_density -->
| **Young's Modulus (Pa/ρ)** | `shell_young_modulus` | 1000.0 | Membrane stiffness, 0.01 – 1e9 (slider stops at 1e7). See [Density-Normalized (Pa/ρ)](#density-normalized-paρ). |
| **Poisson's Ratio** | `shell_poisson_ratio` | 0.35 | Slider covers 0 – 0.4999. Must be above 0 and below 0.5; `0` stops the solver with *Poisson's ratio must be positive*. |
| **Bend Stiffness** | `bend` | 10.0 | Hinge stiffness between faces, 0 and up (slider stops at 100). **Rod** uses the same key on [its own scale](#bend-stiffness-on-a-rod). |
| **Bending Stiffness (Warp)** | `bend_warp` | 0.0 | Extra bending stiffness for warp (UV X) fibers, added to **Bend Stiffness**. 0 and up (slider stops at 1e7). Needs a UV map. |
| **Bending Stiffness (Weft)** | `bend_weft` | 0.0 | The same for weft (UV Y) fibers. 0 and up (slider stops at 1e7). Needs a UV map. |

### Weave and Shrink Rows

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Stretch Scale (Warp)** | `warp_scale` | 1.0 | Factor on the stretch stiffness along warp (UV X), 0.0001 and up. See [Woven Cloth](#woven-cloth). |
| **Stretch Scale (Weft)** | `weft_scale` | 1.0 | The same along weft (UV Y). |
| **Woven Shear** | `enable_shear_ratio` | `False` | Sets the shear stiffness by **Shear Ratio** instead of **Poisson's Ratio**. |
| **Shear Ratio** | `shear_ratio` | 0.05 | Shear stiffness as a share of the stretch stiffness, 0 and up. Shown while **Woven Shear** is on. |
| **Shrink X** | `shrink_x` | 1.0 | Rest-shape scale along UV X (warp), 0.1 and up (slider stops at 2). Below `1` shrinks, above extends. |
| **Shrink Y** | `shrink_y` | 1.0 | Rest-shape scale along UV Y (weft), same range. |

### Inflate and Stitch Rows

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Inflate** | `enable_inflate` | `False` | Pressure along face normals. See [Inflate](#inflate). |
| **Pressure (Pa)** | `inflate_pressure` | 0.0 | Pressure per face, 0 and up (slider stops at 100). Shown while **Inflate** is on. |
| **Stitch Stiffness** | `stitch_stiffness` | 1.0 | Stiffness of loose-edge stitches, 0 and up (slider stops at 10000). |
| **Weld Stitches** | `stitch_weld` | `False` | Joins the two ends of every loose edge into one vertex. See [Weld Stitches](#weld-stitches). | <!-- [feature] prop:ObjectGroup.stitch_weld -->

Every key works in the panel, `group.param`, material profiles and `set_group_material_properties`. Without a UV map, a directional value shows a *has no UV map* warning, and the scene build rejects the object.

### Woven Cloth

Woven cloth resists stretch along its threads and gives way easily when warp and weft turn toward each other. That is why it stretches on the bias and drapes over a curve. These settings of the **Baraff-Witkin** model describe it:

- **Woven Shear** (`enable_shear_ratio`) sets the shear stiffness by itself. While it is off, **Poisson's Ratio** sets it, which makes cloth stiffer on the bias than along its threads.
- **Shear Ratio** (`shear_ratio`) is the shear stiffness as a share of the stretch stiffness. Woven cloth is about `0.05`. The panel, MCP and the API all use this number.
- **Stretch Scale (Warp)** and **Stretch Scale (Weft)** multiply the stretch stiffness that **Young's Modulus** sets, along one set of threads each. `1` leaves it as it is.

These settings have conditions:

- **ARAP** has no threads, so **Transfer** refuses these settings there.
- They need a UV map, and [**Grain**](#grain) turns them.
- **Poisson's Ratio** cannot be keyframed while **Woven Shear** is on.

A **Strain Limit** alone limits shear too and stiffens the cloth from the first load, so it hides a low **Shear Ratio**. Set a **Shear Limit** beside it, 30 to 45 degrees for woven cloth. The **Strain Limit** then acts along the threads only, and both stay silent until three quarters of their value.

### Stitch Stiffness

<!-- [feature] hint:_draw_stitch_stiffness.no_loose_edge_stitches_in_this -->
Loose edges (edges on no face) become stitch constraints. **Stitch Stiffness**, on **Shell** and **Solid**, sets their stiffness. It is grayed out with *No loose-edge stitches in this group* when no mesh has one. **Rod** has no such field. A seam between two objects is a merge pair; see [Snap and Merge](../constraints/snap_merge.md).

A stitch seam must join two vertices that belong to faces. **Transfer** refuses an unpinned faceless vertex partway along a loose edge. See [Transfer or build rejects the mesh](../../troubleshooting.md#transfer-or-build-rejects-the-mesh).

### Weld Stitches

**Weld Stitches** solves a **Shell** group's loose-edge seams as if they did not
exist. The cloth stretches and bends across them like a single mesh.
**Stitch Stiffness** then has no effect and is grayed out.

The two ends of each loose edge must start within a quarter of the shortest
edge beside them. Both sides of the seam need matching vertices. The scene build
refuses other seams. For a seam between two objects, see
[Weld Two Shells](../constraints/snap_merge.md#weld-two-shells).

### Shrink X / Shrink Y

These scale the cloth's rest shape along UV X (warp) and UV Y (weft). The solver drives the mesh toward the scaled shape under the usual stiffness. At `1.0` the drawn mesh is the rest shape; `0.95` makes it 5% smaller. Below `1`, pinned cloth is under tension. A value other than `1` disables the [Strain Limit](#strain-limit).

Both take keyframes for gradual shrinking. A large sudden change yanks the cloth, so spread it over a few dozen frames. **Transfer** refuses, naming the groups:

- a keyframed **Shrink X** or **Y** with **Enable Strain Limit** on the same group
- a keyframed shrink with **Plasticity** on any group, or a pin with **Track Rest-Pose Deformation**

Turn the other setting off, or remove the shrink keyframes.

### Inflate

**Inflate** pushes the shell outward along face normals, for pillows, airbags and balloons. **Pressure (Pa)** appears while it is on. The minimum is `0`, so there is no suction.

Pressure does not depend on **Density**, so a heavier shell accelerates less. It cannot be painted with a [spatial material map](#spatial-material-maps).

A closed surface puffs up and stays where it is. A shell with an open edge, a single sheet or one sewn piece, is also pushed along its normals as a whole.

Sewn pieces puff up as one garment when their normals agree across each seam, all pointing out. Where they disagree, **Transfer**, **Run** and the node editor's **Check** and **Apply** warn *Inflation will not puff these sewn pieces*. Flip the normals of one piece of each pair.

## Solid-Specific

A **Solid** group draws these rows and the [Tetrahedralizer](#tetrahedralizer-per-object), [Plasticity](#plasticity) and [Velocity Overwrite](#velocity-overwrite) boxes, plus the [shared rows](#rows-by-group-type).

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Model** | `solid_model` | `ARAP` | **Stable NeoHookean** (`STABLE_NEOHOOKEAN`) or **ARAP** (`ARAP`). |
| **Density (kg/m³)** | `solid_density` | 100.0 | Range 0.01 – 10000. | <!-- [feature] prop:ObjectGroup.solid_density -->
| **Young's Modulus (Pa/ρ)** | `solid_young_modulus` | 500.0 | Stiffness, 0.01 – 1e9 (slider stops at 1e7). See [Density-Normalized (Pa/ρ)](#density-normalized-paρ). |
| **Poisson's Ratio** | `solid_poisson_ratio` | 0.35 | Slider covers 0 – 0.4999. Must be above 0 and below 0.5; `0` stops the solver with *Poisson's ratio must be positive*. |
| **Shrink** | `shrink` | 1.0 | Uniform rest-shape scale, 0.1 and up (slider stops at 2). Below `1` shrinks, above extends. |
| **Stitch Stiffness** | `stitch_stiffness` | 1.0 | Stiffness of loose-edge stitches, 0 and up (slider stops at 10000). |

The **Skin** rows are listed under [Skin](#skin). Every key on this group works in the panel, `group.param`, material profiles and `set_group_material_properties`.

Loose edges become stitches as on a **Shell**. Each end must be a vertex of a face. **Transfer** refuses a faceless vertex partway along a loose edge, pinned or not.

### Shrink

**Shrink** scales the whole solid's rest shape; `1.0` is the modeled size. It takes keyframes, to shrink or swell gradually. A keyframed shrink conflicts with **Plasticity** on any group and with rest-pose tracking pins. See [Shrink X / Shrink Y](#shrink-x--shrink-y).

### Skin

**Skin** adds a membrane around the body, so a soft interior sits inside a taut surface, like a gel pack. The box is below **Plasticity**.

- The surface resists stretching like a **Shell** with that modulus and **Density-Normalized** off.
- It adds stiffness, not mass or bending stiffness.
- The interior keeps its own **Young's Modulus** and **Poisson's Ratio**.

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Skin** | `enable_skin` | `False` | Gives the surface its own stretch stiffness. |
| **Skin Young's Modulus (Pa)** | `skin_young_modulus` | 1000.0 | In pascals, not density-normalized, 0 and up (slider stops at 1e6). Shown while **Skin** is on. | <!-- [feature] prop:ObjectGroup.skin_young_modulus -->
| **Skin Poisson's Ratio** | `skin_poisson_ratio` | 0.35 | Range 0.0001 – 0.4999. Shown while **Skin** is on. | <!-- [feature] prop:ObjectGroup.skin_poisson_ratio -->
| **Skin Strain Limit** | `enable_skin_strain_limit` | `False` | Caps how far the skin can stretch. Shown while **Skin** is on. | <!-- [feature] prop:ObjectGroup.enable_skin_strain_limit -->
| **Skin Strain Limit (%)** | `skin_strain_limit_percent` | 5.0 | Range 0 – 100. `1` allows 1% stretch. Shown while **Skin Strain Limit** is on. | <!-- [feature] prop:ObjectGroup.skin_strain_limit_percent -->

For a soft body in a taut surface, use **Stable NeoHookean** with **Poisson's Ratio** around 0.45. Then raise **Skin Young's Modulus** until the shape holds.

The skin's rest shape follows **Shrink** and a [shape-key rest shape](#rest-shape-per-object). **Transfer** refuses a keyframed **Shrink** with **Skin**.

**Skin Strain Limit** caps the skin's stretch, as **Strain Limit** does for a **Shell**. It works with **Skin Young's Modulus** at `0`, so a very soft solid can have a skin that only limits. **Transfer** refuses it beside any **Shrink** other than `1`, and beside an animated shape-key rest shape.

Over MCP, `set_group_material_properties` takes `enable_skin`, `skin_young_modulus`, `skin_poisson_ratio`, `enable_skin_strain_limit` and `skin_strain_limit_percent`.

### Tetrahedralizer (per object)

The **Tetrahedralizer** box picks how each solid's surface is tetrahedralized. It is on **Solid** groups only, between **Lock Translation** and **Rayleigh Damping**.

The pulldown beside the title picks the mesh. The backend dropdown picks the tetrahedralizer, and the override rows below match it:

| Backend | Input | Surface |
| --- | --- | --- |
| **fTetWild** (default) | Accepts open, cracked or non-manifold meshes. | Resampled; vertices are rebuilt through a surface map. |
| **TetGen** | Needs a clean, closed, manifold mesh; rejects open, coplanar or non-manifold input. | Preserved exactly (one-to-one vertex map). |

If TetGen refuses a mesh, repair it, move it to a **Shell** group or use **fTetWild**.

Windows on ARM ships no fTetWild, so choose **TetGen** there. With **fTetWild** selected, the build stops, saying it is not available on Windows on ARM. It does not switch to **TetGen**, whose meshes differ.

<!-- [feature] tool:set_object_tet_settings -->
Overrides are per-object properties. Material profiles and `group.param` do not reach them. Use the MCP tool `set_object_tet_settings`.

#### fTetWild Overrides

<!-- [feature] prop:AssignedObject.ftetwild_override_edge_length_fac --> <!-- [feature] prop:AssignedObject.ftetwild_override_epsilon --> <!-- [feature] prop:AssignedObject.ftetwild_override_stop_energy --> <!-- [feature] prop:AssignedObject.ftetwild_override_num_opt_iter --> <!-- [feature] prop:AssignedObject.ftetwild_override_optimize --> <!-- [feature] prop:AssignedObject.ftetwild_override_simplify --> <!-- [feature] prop:AssignedObject.ftetwild_override_coarsen --> <!-- [feature] prop:AssignedObject.tetgen_override_min_ratio --> <!-- [feature] prop:AssignedObject.tetgen_override_max_volume -->
Each of the seven rows has an **Override** checkbox. The value is grayed out and unused until it is on; otherwise fTetWild's default applies. Use them for coarse, feature-missing or slow meshes.

| UI label | Property key | Default | Range | Description |
| --- | --- | --- | --- | --- |
| **Edge Length Factor** | `ftetwild_edge_length_fac` | 0.05 | 0.0001 – 1 | Target edge length as a fraction of the bounding-box diagonal (`-l`). | <!-- [feature] prop:AssignedObject.ftetwild_edge_length_fac -->
| **Epsilon** | `ftetwild_epsilon` | 0.001 | 0.000001 – 1 | Envelope size as a fraction of that diagonal (`-e`). | <!-- [feature] prop:AssignedObject.ftetwild_epsilon -->
| **Stop Energy** | `ftetwild_stop_energy` | 10.0 | 3 – 1000 | AMIPS energy threshold. Larger is faster, lower quality. | <!-- [feature] prop:AssignedObject.ftetwild_stop_energy -->
| **Max Opt Iterations** | `ftetwild_num_opt_iter` | 80 | 1 – 1000 | Maximum optimization passes. | <!-- [feature] prop:AssignedObject.ftetwild_num_opt_iter -->
| **Optimize** | `ftetwild_optimize` | `True` | | Better cells, slower. | <!-- [feature] prop:AssignedObject.ftetwild_optimize -->
| **Simplify Input** | `ftetwild_simplify` | `True` | | Simplifies the surface first. | <!-- [feature] prop:AssignedObject.ftetwild_simplify -->
| **Coarsen Output** | `ftetwild_coarsen` | `False` | | Coarsens output while preserving quality. | <!-- [feature] prop:AssignedObject.ftetwild_coarsen -->

Each checkbox property is `ftetwild_override_<field>` (the key without `ftetwild_`), default off. An example is `ftetwild_override_epsilon`.

```{figure} ../../images/material_params/ftetwild_expanded.png
:alt: Dynamics Groups panel of a Solid group with Material Params expanded. Near the bottom, the Tetrahedralizer box names the object Block and the backend fTetWild. Edge Length Factor has its checkbox ticked and reads 0.0500; Epsilon, Stop Energy, Max Opt Iterations, Optimize, Simplify Input and Coarsen Output have unticked checkboxes and grayed values.
:width: 500px

The **Material Params** box of a **Solid** group, with the **Tetrahedralizer**
box near the bottom. The checkbox at the left of a row turns its override on.
With it off the value is grayed out and fTetWild's own default is used. Here
only **Edge Length Factor** is overridden.
```

#### TetGen Overrides

These tune only the interior refinement, using the same checkbox pattern.

| UI label | Property key | Default | Range | Description |
| --- | --- | --- | --- | --- |
| **Min Radius-Edge Ratio** | `tetgen_min_ratio` | 2.0 | 1 and up (slider stops at 5) | Quality bound (`-q`). Smaller gives rounder cells. | <!-- [feature] prop:AssignedObject.tetgen_min_ratio -->
| **Max Tet Volume** | `tetgen_max_volume` | 0.0 | 0 and up | Caps cell volume in object units (`-a`). `0` is uncapped. | <!-- [feature] prop:AssignedObject.tetgen_max_volume -->

The checkbox properties are `tetgen_override_min_ratio` and `tetgen_override_max_volume`.

## Rod-Specific

A **Rod** group (a strand) draws these rows, the **Bend** box and the [shared rows](#rows-by-group-type). For what switching to **Rod** sets, see [The Material Params Box](#the-material-params-box).

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| *(no Model row)* | `rod_model` | `ARAP` | Always ARAP, the only accepted value. |
| **Density (kg/m)** | `rod_density` | 1.0 | Line density, 0.000001 – 10000. A single hair weighs about 0.0000065. | <!-- [feature] prop:ObjectGroup.rod_density -->
| **Young's Modulus (Pa/ρ)** | `rod_young_modulus` | 10000.0 | Stiffness, 0.01 – 1e9 (slider stops at 1e7). See [Density-Normalized (Pa/ρ)](#density-normalized-paρ). |
| **Shrink** | `length_factor` | 1.0 | Rest-length scale of every segment, 0.1 and up (slider stops at 2). |
| **Bend Stiffness** | `bend` | 1.0 | Resistance to curving, 0 and up (slider stops at 100). |

Every key works in the panel, `group.param`, material profiles and `set_group_material_properties`.

**Contact Offset** is the strand's radius. Keep every segment comfortably longer than twice it; see [Thick Strands Need Room](#thick-strands-need-room).

`bend` is shared with **Shell**, so a profile holds one value for both. Each type scales it differently: the same number is a different stiffness. A new **Shell** group starts at `10.0`.

A **Rod** group also draws:

- [Strain Limit](#strain-limit)
- [Rest Angle and Bend Plasticity](#rest-angle-and-bend-plasticity)
- [Spatial Material Maps](#spatial-material-maps)
- [Velocity Overwrite](#velocity-overwrite), without spin

A Hair Curves object joining an empty **Rod** group sets **Rest Angle** to **From Initial Geometry** and **Contact Offset** to `0`. See [Hair Curves](../scene/hair_curves.md#adding-hair-to-a-group).

### Bend Stiffness on a Rod

At `0` the rod is a limp thread resisting only stretch. Raise it for wire, cable or hair that keeps its drawn shape. Lower it for thread or yarn that follows gravity and contact.

**A rod bends the same way however many segments it is drawn with.** Stiffness is measured against a 1 cm segment and rescaled to the actual length. So tune on a draft mesh and keep the value when you refine. The bent shape is also independent of **Density**.

### Shrink on a Rod

**Shrink** (`length_factor`) scales each segment's rest length. Below `1.0` a strand pinned at both ends is pulled taut; above, it sags or buckles. The drawn geometry and mass are unchanged.

**Shrink** also changes joint stiffness by the inverse square: `0.5` makes joints about four times stiffer, `2.0` about four times less stiff. To cancel this per joint, multiply **Bend Stiffness** by the **Shrink** value squared. Flexural rigidity (stiffness per unit length) scales only by 1/**Shrink**. Multiply by **Shrink** instead to hold that fixed.

:::{admonition} Under the hood
:class: toggle

Each interior point carries the bending energy `0.5 * k * (θ - θ₀)²`. `θ` is the angle between its segments and `θ₀` the rest angle (`π` for straight). The coefficient is

```text
k = bend * m * (L_ref / l)²        L_ref = 1 cm
```

`m` is the lumped mass and `l` the Voronoi rest length (half the sum of both rest lengths). `m` uses **drawn** length: with drawn spacing `d`, `m = density × d` and `l = d ×` **Shrink**. So

```text
k = bend × density × L_ref² / (d × Shrink²)
```

With **Shrink** fixed, `k` falls as `1/d`; with fixed geometry it goes as `1 / Shrink²`. Also `k = B / l`, where `B` is the flexural rigidity of `0.5 * B * κ²`. `B = bend × density × L_ref² /` **Shrink** has no `d`, so resolution does not change the shape. `B` is proportional to density, so density does not either.

Rest lengths are measured after **World Scaling**. At `1.0` they are lengths in Blender units.
:::

## Sand-Specific

A **Sand** group is a cloud of grain centers, each a sphere of one shared radius. A mesh must be converted first (see [Creating a Sand Body](#creating-a-sand-body)). The group draws this table, **Lock Translation**, **Allow Intersections** and **Force Field Weight**.

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Grain Radius (m)** | `sand_grain_radius` | 0.02 until converted, then the converted radius | One grain's radius. Read-only. |
| **Particle Mass (g)** | `sand_particle_mass` | 1.0 | Grain mass in grams, 0.000001 – 1000000 (the solver receives kilograms). |
| **Friction** | `sand_friction` | 0.0 | Friction between grains, 0 and up. Separate from the shared **Friction**. |
| **Contact Gap** | `contact_gap` | 0.001 | Barrier distance beyond the grain radius, 0.001 – 0.01 Blender units. |

The keys work in the panel, `group.param` and `set_group_material_properties`. Over MCP, `sand_grain_radius` is reported with `"fixed": true` and refused on writing. Profiles store `contact_gap`, `sand_particle_mass` and `sand_friction`, not the radius.

**Grain Radius (m)** is grayed out, with *Grain radius is locked at convert*. <!-- [feature] hint:DYNAMICS_PT_Groups.grain_radius_is_locked_at_convert --> The **Convert To Solid Particle Mesh** dialog sets it, and grain spacing derives from it. To change radius, convert the source mesh again.

All objects in a **Sand** group must share one radius. Otherwise the box shows *Grains were converted at different radii; Transfer will refuse*. **Transfer** names one object per radius. Convert at one radius, or use separate groups.

The grain radius is the contact offset, so there is no **Contact Offset** row (*Grain radius is the contact offset*). <!-- [feature] hint:DYNAMICS_PT_Groups.grain_radius_is_the_contact_offset -->

### Creating a Sand Body

1. Set a group's **Type** to **Sand**.
2. Select the mesh and make it active. It must have faces and not already be a particle mesh.
3. Click **Convert To Solid Particle Mesh**, just above **Delete Group**.
4. Set the dialog fields and confirm:

   | Field | Default | Meaning |
   | --- | --- | --- |
   | **Grain Radius** | `0.05` | Radius of one grain, locked onto the object. |
   | **Extra Spacing** | `0` | Room beyond touching. `0` packs densest. Grains fill the volume at radius + spacing, and the count is the result. | <!-- [feature] hint:OBJECT_OT_ConvertToParticleMesh.grains_fill_the_volume_at_radius -->
   | **Random Seed** | `0` | Picks a different arrangement. |

5. Add the object to the group with **Add Selected Objects**.

While the active object cannot be converted, the button is grayed and a line says why:

- *Select a solid mesh to convert* (the active object is not a selected mesh) <!-- [feature] hint:DYNAMICS_PT_Groups.select_a_solid_mesh_to_convert -->
- *Active object is already a particle mesh* <!-- [feature] hint:DYNAMICS_PT_Groups.active_object_is_already_a_particle -->
- *Active mesh has no faces to convert* <!-- [feature] hint:DYNAMICS_PT_Groups.active_mesh_has_no_faces_to -->

These requests are refused, leaving the mesh unchanged:

| Message | Remedy |
| --- | --- |
| *Too many grains: about N would fit (at most 1,000,000 are allowed)* | Raise **Grain Radius** or **Extra Spacing**. |
| *The object is N candidate cells long at this grain size* | The object is too long or wide; raise **Grain Radius** or **Extra Spacing**. |
| *The object's scale is zero, so it encloses no volume* | Fix the scale. |
| *The modifiers leave no face to fill* | Fix the modifiers. |
| *Leave Edit Mode before converting* | Leave Edit Mode. |
| *No grains fit; reduce the grain radius or the extra spacing* | As stated. | <!-- [feature] msg:OBJECT_OT_ConvertToParticleMesh.no_grains_fit_reduce_the_grain -->

The grain count follows from radius and spacing; the report line gives it. Grains get a tan material named **Sand**, shared by all sand bodies, with no effect on simulation. Edit it in the **Material** tab.

:::{warning}
**The conversion is destructive.** Faces are discarded and replaced by a loose-vertex particle cloud and a render-only **Particle Mesh** modifier. The dialog warns the same. Keep a copy of the source mesh. <!-- [feature] hint:OBJECT_OT_ConvertToParticleMesh.destructive_original_faces_are_discarded --> <!-- [feature] hint:OBJECT_OT_ConvertToParticleMesh.and_replaced_by_a_loose_vertex -->
:::

<!-- [feature] prop:State.precond -->
:::{note}
Leave **Preconditioner** on **Block Jacobi** for scenes with a **Sand** group. See [Preconditioner](scene.md#preconditioner).
:::

## PDRD-Specific

**PDRD** (Painless Differentiable Rotation Dynamics) is an exactly rigid body. It has no stiffness, shrink, strain limit or inflate, and is not tetrahedralized.

Its box draws, in order:

1. **Density**, **Restitution** and **Friction**.
2. The [Hinge](#hinge-joints) box.
3. The contact box, then **Collision Active Duration Windows** ([Shared Parameters](#shared-parameters)).
4. **Velocity (free launch)** ([Velocity Overwrite](#velocity-overwrite)).
5. [Lock Translation](#lock-translation-and-lock-rotation).
6. **Allow Intersections** and **Force Field Weight**.

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Density (kg/m³)** | `pdrd_density` | 100.0 | Mass is density times enclosed volume; also sets inertia. Range 0.01 – 10000. | <!-- [feature] prop:ObjectGroup.pdrd_density -->
| **Restitution** | `pdrd_restitution` | 0.0 | 0 – 1. See [Restitution](#restitution). |

Both keys work in the panel, `group.param`, material profiles and `set_group_material_properties`.

:::{admonition} Under the hood
:class: toggle

Each PDRD body is solved in 6-DOF coordinates (translation and rotation). Every Newton iteration fits one rigid transform and rebuilds the surface from it.
:::

### Restitution

**Restitution** is the share of approach speed kept on bouncing off an invisible wall or another PDRD body. At `0` (default) the body stops dead. At `1` it rebounds to about its drop height. A ball on an invisible wall returns to about **Restitution²** of its drop. It has a padlock and can be keyframed.

:::{warning}
Restitution is approximate. Long or grinding contacts bounce less, and bounces off bodies may differ from walls.

A bounce never returns more energy than the body brought. When a body touches nothing, the solver caps its energy at its pre-impact value. Bodies in one impact are capped together once all are free. Two cases are not covered:

- A body still in contact (resting, sliding, rocking, stacked) is checked only once free. So is a body that struck one.
- An impact with something that can push may add energy. Examples are moving walls, collision meshes, non-Restitution objects, pins, stitches, torques and force fields.

Start a bouncy body clear of supports by more than the contact gap. Otherwise it hops off at the first frame.
:::

A body with restitution above 0 keeps rocking or hopping. To settle it, keyframe **Restitution** down to **0** after the bounces you want:

1. At one frame, right-click the field and choose **Insert Keyframe** (or hover and press **I**).
2. At a later frame, set 0 and key it again.

The bounce weakens gradually between keys.

:::{admonition} Under the hood
:class: toggle

A body with restitution integrates with weight `θ = ½`: `x₁ = x₀ + h v₀ + ½ h² a`, `v₁ = v₀ + h a`. Others use implicit Euler (`θ = 1`). Its contacts push with the barrier's average over the gaps the step sweeps. Their stiffness uses body mass: its own against a wall, the lighter body's between two.

Such a converged step neither gains nor loses energy. The coefficient is applied once, when the impact ends. Of the contact velocity change (gravity removed), `(1 + e) / 2` is kept. So the body separates at `e` times its approach speed. While touching, the step's last iteration repeats until converged, at a few extra solves.

Approximations:

- A body touching several things at once uses one coefficient for all.
- A body that never leaves contact keeps the elastic step.
- Two bodies with different values each apply their own.

Spinning contacts and solver tolerance can leave energy drift. So a free body's energy (motion plus height) is measured, and only its velocity is scaled down if over budget. Positions are never moved, and the release can only remove energy. This follows You, Zheng and Li, *Energy-Controllable Time Integration for Elastodynamic Contact* (ACM TOG, 2027).
:::

### Hinge Joints

A **PDRD** body can be a **hinge**: its position is pinned and it spins only on one principal axis of its rest shape. It is per object, so gears in one group each turn on their own axle.

**Principal Axis 1** is the largest extent, **Principal Axis 2** the middle and **Principal Axis 3** the thinnest. **Principal Axis 3**, the default, suits a flat gear or disk.

1. Expand the **Hinge** box in **Material Params**.
2. Pick the body in the unlabeled pulldown.
3. Tick **Hinge** (off by default).
4. Pick the axle in **Axle**, grayed out until **Hinge** is ticked. <!-- [feature] prop:AssignedObject.pdrd_hinge_axis -->

**Visualize** (on by default) draws the axle gizmo for hinged bodies. Over MCP, use `set_viewport_preview(group_uuid, pdrd_hinge)`.

:::{admonition} Under the hood
:class: toggle

<!-- [feature] tool:set_pdrd_hinge -->
A script uses `Group.set_hinge(object_name, pca_axis=None, enable=True)`. `pca_axis` `0`, `1`, `2` are **Principal Axis 1**, **2**, **3**. Omitted, the current axle stays (**3** until chosen). `enable=False` frees the body. The MCP tool `set_pdrd_hinge` does the same. Both refuse a different `pca_axis` with `enable=False`.

The import below needs the add-on in the **User Default** repository. For a remote repository, see [Blender Python API: Import](../../integrations/python_api.md#import).

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

gears = solver.create_group("Gears", type="PDRD")
gears.add("GearA")
gears.set_hinge("GearA", pca_axis=2)   # spin on the thinnest axis
```
:::

## Static-Specific

A **Static** group is a collider: you animate its shape, and the solver pushes everything else away. It draws **Friction**, the contact rows, **Allow Intersections** and the option below. See [Static Objects](../scene/static_objects.md).

| UI label | Property key | Default | Description |
| --- | --- | --- | --- |
| **Apply Soft Constraints** | `enable_soft_constraint` | `False` | Holds the collider toward its animation with springs. |
| **Stiffness** | `soft_constraint_stiffness` | 10.0 | Spring strength. Above 0 (minimum 0.000001); slider covers 0.001 – 1000. |

Both keys work in the panel, `group.param`, material profiles and `set_group_material_properties`. **Transfer** refuses a **Stiffness** of zero or less.

### Apply Soft Constraints

By default a collider follows its animation exactly, and cloth cannot move it. If it closes onto cloth, such as an arm against a torso, the solve fails.

1. Select the **Static** group.
2. Expand **Material Params**.
3. Tick **Apply Soft Constraints**.
4. Adjust **Stiffness** from the result.

The collider then yields where cloth pushes harder than the springs, and returns once the pinch passes.

### Stiffness

Shown only with **Apply Soft Constraints** on. Lower values yield more; higher values follow the animation more closely. Very high values slow the solve. Start at `10` and adjust.

:::{note}
A soft collider is part of the solved scene even if it never moves. Enable it only where needed.
:::

:::{admonition} Under the hood
:class: toggle

An exact collider vertex is a boundary condition with no degrees of freedom. A soft one keeps them and gains a spring term, `k * (target - x)`.

For every collider in the solved scene, contact between collider elements is excluded. So self-intersecting rigged meshes work. Collider faces have no stretch or bending energy.
:::

## Contact Gap and Contact Offset

These set how close surfaces may come before the solver pushes them apart.

- **Contact Gap**: the distance where pushing starts. A pair uses the mean of both gaps.
- **Contact Offset**: padding on top. A pair is in contact below the mean gap plus both offsets. Default `0.0`, or `0.005` on **Rod**.

Use **Contact Offset** for a fixed clearance against everything, as for a garment. To tune how tightly surfaces sit, leave it at zero and change **Contact Gap**.

**A gap too small for the step size is refused.** The gap cannot be below **Step Size** / 4096, or one frame / 4096 if a frame is shorter. **Transfer** names the objects and numbers: *The contact gap between 'A' and 'B' is ... below the ... that a step of 0.01 s can solve*.

- Raise **Contact Gap** to at least the number shown, or lower **Step Size**.
- If **Local Gap Limit** holds the gap, raising it will not help. Lower **Step Size**, coarsen the mesh or reduce **Contact Offset**.

The check is skipped when contact is off.

## Contact Gap: Absolute vs Ratio

| Mode | Fields | Distance |
| --- | --- | --- |
| **Absolute** | **Contact Gap**, **Contact Offset** | Blender units, the same for every object. |
| **Ratio** | **Contact Gap Ratio**, **Contact Offset Ratio** | A fraction of each object's bounding-box diagonal at **Transfer**. Suits any size; spacing objects apart changes nothing. |

For a gap finer than `0.001`, use **Contact Gap Ratio**, down to `0.00001`. Ranges are in [Shared Parameters](#shared-parameters).

```{figure} ../../images/material_params/contact_gap_modes.svg
:alt: Absolute vs ratio contact-gap comparison. In absolute mode the halo is the same thickness on small and large objects; in ratio mode it scales with the object.
:width: 500px

The dashed red ring shows the contact-gap layer. In **Absolute** mode the
layer has the same thickness in Blender units around every object, so it is
wide relative to a small object and narrow relative to a large one. In
**Ratio** mode the layer scales with the object's bounding box, so it keeps the
same proportion to objects of any size.
```

On **Solid**, **Shell**, **PDRD** and **Static**, **Use Object Bounding Box Diagonal** (on by default) picks the mode for both pairs. **Rod** draws absolute fields only, and **Sand** draws **Contact Gap** only. Both modes scale with [World Scaling](scene.md#world-scaling).

The gap you set is an upper value: [Local Gap Limit](#local-gap-limit) lowers it where mesh neighbors are close.

(local-gap-limit)=

## Local Gap Limit

A mesh keeps even neighboring points and edges apart. If the gap exceeds their spacing, contact forces fight elasticity at rest. A still sheet swells and resists folding, worse on finer meshes. This is *contact locking* (see [Reference](#local-gap-limit-reference)).

**Local Gap Limit** (default `25` percent) caps each part's gap at that share of the room its neighbors leave.

```{figure} ../../images/material_params/contact_gap_local_limit.svg
:alt: Local Gap Limit comparison. Each mesh point carries a dashed ring of half the contact gap. With the gap as authored, the rings on a fine mesh overlap their neighbors while the rings on a coarse mesh stay clear. With the limit at 25 percent, the rings on the fine mesh shrink until they do not touch and the rings on the coarse mesh are unchanged.
:width: 720px

Each dashed red ring is drawn at half the contact gap around a mesh point, so
two rings that overlap mean the two points are already in contact. **Left:**
one gap on every mesh. It is fine on the coarse mesh and too wide on the fine
one, where every point is in contact with its neighbors. **Right:** with
**Local Gap Limit** at 25, the gap on the fine mesh is lowered to a quarter of
the room between neighbors, and the coarse mesh keeps the gap it was given.
```

- **It only lowers the gap**, absolute or ratio. A keyframed **Contact Gap** is capped at every frame.
- **It works per triangle and strand segment**, so only dense areas are lowered.
- **Room** is the smallest nearby triangle height or segment length, less twice the **Contact Offset** (its largest keyed value).
- **Groups:** Solid, Shell, Rod and Static. On colliders, which have no self-contact, it keeps the gap at mesh scale. A rigid body has no limit and keeps the gap it asks for.
- **Allow Self-Intersections** objects keep your gap, though the row is still drawn.
- **Range 1 to 50.** Lower it if a fine mesh still resists folding. Raise it to keep more of your gap, such as between stacked layers; neighbors then come closer to touching.
- **No keyframe, no padlock.** It is read at the **Starting Frame**. **Paste Material Params** and profiles overwrite it (`contact_gap_limit_percent`).

:::{note}
Every group but **Sand** starts at `25`, so fine meshes are solved with smaller gaps unless you raise it.
:::

:::{admonition} Under the hood
:class: toggle

**How the cap is computed**

The limit applies at scene build, to the mesh the solver receives (for a **Solid**, the tetrahedral surface). For each triangle or segment:

```text
clearance = smallest size among the element and its neighbors
room      = clearance - 2 x contact offset
gap       = min(gap as set, limit x room)
```

A triangle's size is its smallest height and a segment's its length. Neighbors share a point; they count because each point gets its elements' average gap. An element whose clearance is at most twice the offset keeps the gap as set. Its neighbors are refused as overlapping or exempted, as by [Allow Existing Intersections](#allow-existing-intersections).

The add-on sends `contact-gap-limit` as a fraction, 0.01 – 0.5 (`0` means no limit in the solver). Notebooks set it through the [JupyterLab Python API](../../../jupyterlab_api/index.rst).
:::

### Thick Strands Need Room

On a **Rod**, **Contact Offset** is the radius. Room is segment length less twice the offset. Segments barely longer than that get a tiny gap, and the solve slows down.

Keep every segment comfortably longer than twice the offset. At the default `25`, a strand keeps your gap once

```text
segment length >= 2 x Contact Offset + 4 x Contact Gap
```

At **Rod** defaults that is `0.014` Blender units. Uneven curves have their shortest segments at turns, so space points evenly before assigning.

(local-gap-limit-reference)=

### Reference

**Local Gap Limit** follows this paper, which names the effect *contact locking*. The setting applies its idea as a cap per triangle and segment:

> Gonzalo Gomez-Nogales, Zhen Chen, Rosalie Martin, Elena Garces and
> Danny M. Kaufman. "Unlocking Thickness Modeling for Codimensional
> Contact Simulation." arXiv:2510.10256, 2025.
> <https://arxiv.org/abs/2510.10256>

(allow-intersections-settings)=

## Allow Intersections

By default nothing passes through anything, and overlapping start geometry is refused. The **Allow Intersections** box, above **Force Field Weight**, relaxes this. All settings are off by default.

- **Allow Self-Intersections**: an object passes through itself. Its [Local Gap Limit](#local-gap-limit) is not applied.
- **Allow Inter-Object Intersections**: it passes through every other object, including same-group objects and **Static** colliders.
- **Allow Inter-Group Intersections**: it passes through other groups' objects, **Static** colliders included. Same-group objects still collide.
- **Allow Existing Intersections**: only places overlapping at the start pass through. See [Allow Existing Intersections](#allow-existing-intersections).
- **Allow Rest Proximity**: pairs starting closer than **Distance** pass through. See [Allow Rest Proximity](#allow-rest-proximity).

Every type draws them, except **Sand** has no **Allow Existing Intersections** or **Allow Rest Proximity**.

<!-- [feature] hint:_draw_intersection_allowance.always_allowed_self_intersections_and --> <!-- [feature] hint:_draw_intersection_allowance.intersections_with_other_static_objects -->
On **Static**, **Allow Self-Intersections** is ticked and grayed, with *Always allowed: self-intersections and intersections with other static objects*. Static surfaces are never checked against each other. Its other four checkboxes still govern contact with simulated objects.

<!-- [feature] hint:_draw_intersection_allowances.not_supported_on_sand_turn_it -->
A group switched to **Sand** (or pasted or loaded) may keep one of the last two on. The checkbox turns red with *Not supported on sand: turn it off*, and **Transfer** refuses the group. Over MCP, **Sand** accepts only `false` for it.

The box shows these notes:

- First three: *Allowed pairs pass through, with no contact* <!-- [feature] hint:_draw_intersection_allowances.allowed_pairs_pass_through_with_no -->
- **Allow Existing Intersections**: *Only pairs tangled at the start pass through* <!-- [feature] hint:_draw_intersection_allowances.only_pairs_tangled_at_the_start -->
- **Allow Rest Proximity**: *Pairs this close at the start pass through* <!-- [feature] hint:_draw_intersection_allowances.pairs_this_close_at_the_start -->

:::{important}
An allowed pair has no contact force, may cross and is never reported as an error. All other pairs keep full contact and never intersect. [Invisible walls and spheres](../constraints/colliders.md) always collide.
:::

### Apply to All Objects

A ticked checkbox, except **Allow Rest Proximity**, opens an **Apply to All Objects** switch (on by default) and an object list. To name objects yourself, turn the switch off:

1. Select objects in the viewport.
2. Click **+** (**Add Selected Objects**). Only this group's objects are accepted. Messages include *Not in group 'Cloth': Body* and *Already listed*.
3. Remove entries with **-** (**Remove**), or all with the trash button (**Remove All**). <!-- [feature] op:object.clear_intersection_allowance_objects -->

Then only listed objects get the setting. Entries with **Include** off, for example, do not reach the solver:

- If some do, the box counts them: *2 of 3 entries reach the solver*.
- If the list is empty, it shows *No objects listed; this allowance covers none*. <!-- [feature] list:OBJECT_UL_IntersectionAllowanceObjectsList --> <!-- [feature] prop:ObjectGroup.allow_existing_intersection_objects_index --> <!-- [feature] prop:ObjectGroup.allow_inter_group_intersection_objects_index --> <!-- [feature] prop:ObjectGroup.allow_inter_object_intersection_objects_index --> <!-- [feature] prop:ObjectGroup.allow_self_intersection_objects_index -->
- If every listed object has **Include** off, it shows *Listed objects have Include off; this allowance covers none*.
- If none reach the solver for another reason, it shows *No listed entry reaches the solver; this allowance covers none*.

Rows may read *name (Missing)* or *name (Not in Group)*. Neither reaches the solver; remove them with **-**.

Over MCP, `set_group_material_properties` sets the checkboxes and switches. `set_intersection_allowance_objects(group_uuid, allowance, object_names)` writes a list:

- `allowance`: `self`, `inter_object`, `inter_group` or `existing`; its checkbox must be on.
- It turns **Apply to All Objects** off and replaces the list; empty `object_names` empties it.

The four lists are independent. [Copy / Paste](#copy--paste) carries the checkboxes, not switches or lists.

### Only One Side Has to Allow It

For **Inter-Object** and **Inter-Group**, a pair passes through if **either** object has the setting. A garment with **Inter-Object** on passes through its body too. To keep it resting on the body, leave that off. **Allow Self-Intersections** is read from the object itself.

A **Static** collider's checkboxes count only when it is in the solved scene: animated, soft-constrained or cross-stitched. Otherwise, set the allowance on the moving object's group, which always works.

### Which Pairs Each Setting Covers

| Pair | Self-Intersections | Inter-Object Intersections | Inter-Group Intersections |
| --- | --- | --- | --- |
| One object with itself | Yes | No | No |
| Two objects in the same group | No | Yes | No |
| Two objects in different groups, **Static** colliders included | No | Yes | Yes |
| An object and an invisible wall or sphere | No | No | No |

Turn on each one you need. **Allow Existing Intersections** covers any overlapping pair in the first three rows.

"Self" means one mesh object, not one group. Two meshes in one group form an inter-object pair. The panel notes *Two objects in one group are an inter-object pair* when:

- the group holds more than one object;
- **Self** or **Inter-Group** is on without **Inter-Object**.

To let layered garments collide but pass through a body, put them in one group. Keep the body in another and turn on **Inter-Group**.

### When to Use Them

- A mesh tangled in its pose, such as a sleeve through its cuff. For a few tangled spots, prefer **Allow Existing Intersections**.
- Cloth whose folds may cross.
- Layers that should pass through a body or prop.

An allowance does not separate an overlap; only motion can. To separate geometry, use [Mesh Cleaning](../scene/mesh_cleaning.md) first. For a pinned region only, use [Allow Intersections Here](../constraints/pins.md#allow-intersections-here).

:::{admonition} Under the hood
:class: toggle

Scene build and solver both consult the allowance, per pair of triangles, rod segments or grains. An allowed pair is left out of contact force, continuous-collision step limiting and both intersection checks.

A **Static** collider outside the solved scene counts as a different group from every object. The start-pose contact-offset check also skips allowed pairs. Other geometry checks, such as too-short rod segments, still apply.
:::

### Allow Existing Intersections

Rigged garments often start with self-overlaps or sleeves inside the body. This setting gives up contact only there, instead of for whole objects.

The build finds places where the group's objects overlap, or sit closer than the [contact offset](#contact-gap-and-contact-offset). Those places and adjacent faces pass through for the whole run. Everything else keeps full contact.

It covers self, object and **Static** pairs, with one side enabled being enough. It excludes invisible walls and spheres, and **Sand**.

:::{important}
The tangle stays unless motion undoes it. A pair that did not start overlapping never intersects; if it would, the run stops with an intersection error. Fixing the start pose is better.
:::

After a build, the start frame tints these places light blue, labelled like *19 Existing Intersections Allowed*. **Apply to All Objects** narrows it to named objects; an empty list refuses the pose again.

:::{admonition} Under the hood
:class: toggle

The scene-build check finds overlapping pairs once. For each pair with the setting on either side, their vertices are linked. Linked elements act like faces sharing a corner: no contact force, step limit or intersection report. Faces sharing a corner with them are covered too. Links are fixed for the run.

The solver adds no links. Its check uses slightly different precision, so a barely touching pair can fail before the first frame. The error names the pair; move them apart or further together.
:::

### Allow Rest Proximity

Use this for parts that start nearly touching without sharing vertices, such as felt fibers. A tiny contact gap would slow every step.

Ticking it shows **Distance**, default `0.001`, in [Contact Gap](#contact-gap-and-contact-offset) units, scaled by **World Scaling**. The build finds faces or rod segments, sharing no vertex, that start closer than this. Those pairs, including overlapping ones, pass through for the whole run. Farther pairs keep full contact at the group's **Contact Gap**. Unticking keeps the distance.

- One value covers the whole group.
- A pair uses the mean of both distances; an unticked group counts as `0`.
- So a group at `0.002` covers an unticked object up to `0.001` apart.
- It covers self, object and **Static** pairs, not invisible walls, and not **Sand**.
- A **Static** collider that only collides (not animated, soft-constrained or stitched) counts as `0`. Set the distance on the dynamic side.

:::{important}
Covered pairs lose contact for good. Use the smallest distance that covers the too-close pairs. Keep **Contact Gap** below the spacing of uncovered pairs.
:::

After a build, covered pairs are tinted light blue on the start frame, labelled *Existing Intersections Allowed*.

## Loose-Edge Stitches

At **Transfer**, each loose edge (on no face) of a **Shell** or **Solid** mesh becomes a stitch. **Stitch Stiffness** sets its force, and a **Shell** can [weld](#weld-stitches) it instead; no button creates or removes stitches. For allowed end vertices, see [Shell-Specific](#shell-specific) and [Solid-Specific](#solid-specific).

```{figure} ../../images/material_params/loose_edge_stitch.png
:alt: Two subdivided square Shell patches stacked with a gap, connected by vertical red tubes. Each tube is an edge that belongs to no face and becomes a stitch constraint.
:width: 500px

Two subdivided square **Shell** patches joined by vertical **loose edges**
(rendered here as red tubes). The patches are separate face regions. The
connecting edges belong to no face, so **Transfer** turns each one into a
stitch constraint with the stiffness set by `stitch_stiffness`.
```

:::{admonition} Under the hood
:class: toggle

On a **Solid**, each loose-edge end is projected onto the tetrahedral surface as a barycentric point. The result is a point-to-point stitch. An end that finds no triangle stops the build and names the object.
:::

## Material Profiles

A [profile](#profile-buttons-open--clear--reload--save) is a TOML file of named entries, one group's material values each. One file can mix group types, for example:

| Entry | **Type** | Holds |
| --- | --- | --- |
| `Tent` | **Shell** | A stiff cloth with a strain limit. |
| `Gown` | **Shell** | A soft, light cloth. |
| `Block` | **Solid** | A soft solid. |
| `Rope` | **Rod** | A strand. |
| `Static` | **Static** | A collider's friction. |

These names are unrelated to the bundled [presets](fabric_presets.md).

Applying an entry sets every key it holds, including **Type** and overlay color. Padlocked rows keep their value. Profiles carry no object assignments, pin vertex groups or per-object velocity overrides.

### Example TOML Stanza

A saved entry lists every material key, using the property keys on this page. This excerpt is shortened:

```toml
[MyCloth]
object_type = "SHELL"
shell_model = "BARAFF_WITKIN"
shell_density = 1.0
shell_young_modulus = 1000.0
young_mod_density_normalized = true
shell_poisson_ratio = 0.35
friction = 0.5
use_group_bounding_box_diagonal = true
contact_gap_rat = 0.001
contact_offset_rat = 0.0
contact_gap_limit_percent = 25.0
bend = 10.0
shrink_x = 1.0
shrink_y = 1.0
enable_strain_limit = true
strain_limit_percent = 5.0
stitch_stiffness = 1.0
# ... the remaining material keys of the group
```

Only keys present are applied, so trimmed entries are valid:

```toml
[Static]
object_type = "STATIC"
friction = 0.8
```

## Blender Python API

Set most rows through a group's `.param` attribute. It accepts only the names in the [Blender Python API Reference](../../integrations/python_api_reference.rst); others raise `AttributeError`. Panel and Python stay in sync.

The example needs the add-on in the **User Default** repository. For a remote repository, see [Blender Python API: Import](../../integrations/python_api.md#import).

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

# Young's Modulus values are in Pa/ρ while Density-Normalized (Pa/ρ) is on,
# which is the default.
cloth = solver.create_group("Cloth", "SHELL")
cloth.param.shell_density       = 0.5
cloth.param.shell_young_modulus = 50.0
cloth.param.friction            = 0.3
cloth.param.bend                = 0.5

# Solid body with Stable NeoHookean, an absolute contact gap of 0.001
# Blender units, and a Local Gap Limit of 10 percent.
body = solver.create_group("Body", "SOLID")
body.param.solid_model         = "STABLE_NEOHOOKEAN"
body.param.solid_density       = 1100.0
body.param.solid_young_modulus = 5000.0
body.param.use_group_bounding_box_diagonal = False
body.param.contact_gap         = 0.001
body.param.contact_gap_limit_percent = 10.0

# Static collider: friction and contact settings.
floor = solver.create_group("Floor", "STATIC")
floor.param.friction        = 0.8
floor.param.contact_gap_rat = 0.001
```

`.param` and group methods do not reach locks, reference rest angle or material maps. Their MCP tools are under:

- [Lock Translation and Lock Rotation](#lock-translation-and-lock-rotation)
- [Rest Angle and Bend Plasticity](#rest-angle-and-bend-plasticity)
- [Maps From MCP](#maps-from-mcp)

A script calls an MCP tool as `solver.<tool>(...)`; see [Fallback: Raw Operator Dispatch](../../integrations/python_api.md#fallback-raw-operator-dispatch).
