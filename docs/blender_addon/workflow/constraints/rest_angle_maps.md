# Rest Angle Maps

A rest angle map lets a shell rest wrinkled instead of flat. It adds an angle to the rest angle of each edge.
The cloth then shows weak wrinkles from the start and returns to them when it is bent.

## Add Wrinkles

```{figure} ../../images/rest_angle_maps/panel.png
:alt: The Rest Angle Maps panel with a random map picked and its settings below.
:width: 320px

The **Rest Angle Maps** panel.
```

Open the **Rest Angle Maps** panel with the cloth active. <!-- [feature] panel:SSH_PT_RestAngleMaps -->

- **Add Random Wrinkles** makes smooth wrinkles all over the cloth.
- **Add From Vertex Group** raises the cloth where the active vertex group is painted.

Both are **Add Rest Angle Map**. <!-- [feature] op:object.angle_map_add --> <!-- [feature] prop:OBJECT_OT_AngleMapAdd.source_type -->
The maps are listed in the panel, and all enabled maps add up. <!-- [feature] list:OBJECT_UL_RestAngleMaps -->
The minus button (**Remove Rest Angle Map**) removes one with its keys. <!-- [feature] op:object.angle_map_remove -->

| Setting | Meaning |
| ------- | ------- |
| **Name**, **Enabled** | What the map is called, and whether it is used. <!-- [feature] prop:RestAngleMapItem.name --> <!-- [feature] prop:RestAngleMapItem.enabled --> |
| **Source** | **Random Wrinkles**, **Vertex Group** or **Edge Attribute**. <!-- [feature] prop:RestAngleMapItem.source_type --> |
| **Vertex Group**, **Attribute** | The vertex group or edge attribute that is read (**Name of Source**). <!-- [feature] prop:RestAngleMapItem.source_name --> |
| **Height** | Height of the wrinkles from valley to crest, or how far weight 1 is raised. <!-- [feature] prop:RestAngleMapItem.height --> |
| **Size** | Distance from one random wrinkle to the next. <!-- [feature] prop:RestAngleMapItem.size --> |
| **Seed** | Another seed gives other wrinkles. The button beside it (**New Seed**) picks one. <!-- [feature] prop:RestAngleMapItem.seed --> <!-- [feature] op:object.angle_map_new_seed --> |
| **Elongation** | How many times longer the random wrinkles are than wide. Above 1 it needs a UV map. <!-- [feature] prop:RestAngleMapItem.elongation --> |
| **Direction** | Which way long wrinkles run in the UV map, in degrees. 0 is along U, 90 along V. <!-- [feature] prop:RestAngleMapItem.direction --> |
| **Mask** | A vertex group that limits the map. <!-- [feature] prop:RestAngleMapItem.mask --> |
| **Keep Fold Lines** | Leaves edges with a [fold line](snap_merge.md) at their own angle. <!-- [feature] prop:RestAngleMapItem.keep_folds --> |
| **Strength** | How much of the map is used. It can be keyed. <!-- [feature] prop:RestAngleMapItem.strength --> |

### Size and Scale

- **Height** and **Size** are in world units, so a finer mesh gives the same wrinkles.
- A **Size** below four mean edges of the mesh is refused, as the mesh cannot show such wrinkles.
- **Add Random Wrinkles** starts with a size that fits, and so do the tools when no size is given.
- Moving or turning the cloth keeps its wrinkles.

### Worn Clothing

For a worn cotton shirt, start with a **Size** of 0.045, a **Height** of a tenth of that and an **Elongation** of 1.5.
This was chosen by eye on one sleeve in the [**Cotton Poplin** preset](../params/fabric_presets.md). A fifth looks like a soft tube.
Leave stiffened parts such as the collar and the cuffs without a map.

For the creases of an elbow or a knee, add a second map with a **Mask**, and raise its **Elongation**.
Paint the mask with a soft border, since a hard one makes a crease of its own.

### Objects, Names and Edit Mode

- The maps are on the object, not its mesh. Joining objects keeps only the maps of the active object.
- Two maps of one object cannot share a name. The later one gets a number.
- In Edit Mode, adding or removing a map switches to Object Mode first. The settings of a map are locked until you leave it.

### Edge Attributes

An edge attribute holds exact angles in degrees, for scripts.
Positive angles fold the cloth toward the side its face normals point to.

:::{note}
How strongly the wrinkles hold depends on the material's **Bend** stiffness.
Gravity and contact flatten the wrinkles of a soft cloth.
:::

## Animate the Wrinkles

Key **Strength** as any Blender property. Key one map down and another up to change between them.

A map that is strong at the first frame makes the cloth swing before it settles.
Press **Ease In Wrinkles** to key the strength from 0 to its value over the first second. <!-- [feature] op:object.angle_map_ease_in --> <!-- [feature] msg:OBJECT_OT_AngleMapEaseIn.comes_in_from_frame_to -->

Transfer refuses these:

- A keyed strength on a group with **Bend Plasticity** on. A steady strength is allowed.
- An enabled map moved by a driver or an NLA strip.
- Long wrinkles on a mesh that is not unwrapped.
- Random wrinkles finer than four mean edges of the mesh.
- A painted or random map on faces that point to opposite sides. Use Blender's **Mesh → Normals → Recalculate Outside**.
- Maps that add up to more than 180 degrees at an edge.

**Ease In Wrinkles** needs a strength above 0 and no keys yet.
A linked duplicate shares its keys with the original, so a change of them is refused.
Give it its own with Blender's **Object → Relations → Make Single User → Object Animation**.

A map acts only on an object in a Shell group.
Outside one, the MCP replies say so in `notes`.
A node graph that gives the group another type is refused while it has nodes for maps.

## Automate It

In the node editor, add **Object Settings → Rest Angle Map** and wire it to the group's **Settings**.
Wire a **Keyframes** node into **Strength** to animate it.

| MCP tool | Python API | What it does |
| -------- | ---------- | ------------ |
| `add_rest_angle_map` <!-- [feature] tool:add_rest_angle_map --> | `solver.add_rest_angle_map` <!-- [feature] api:_Solver.add_rest_angle_map --> | Adds a map, or replaces the one of that name. |
| `set_rest_angle_map` <!-- [feature] tool:set_rest_angle_map --> | `solver.set_rest_angle_map` <!-- [feature] api:_Solver.set_rest_angle_map --> | Changes settings, the name or all keys. |
| `key_rest_angle_map` <!-- [feature] tool:key_rest_angle_map --> | `solver.key_rest_angle_map` <!-- [feature] api:_Solver.key_rest_angle_map --> | Keys the strength at a frame. |
| `remove_rest_angle_map` <!-- [feature] tool:remove_rest_angle_map --> | `solver.remove_rest_angle_map` <!-- [feature] api:_Solver.remove_rest_angle_map --> | Removes a map and its keys. |
| `list_rest_angle_maps` <!-- [feature] tool:list_rest_angle_maps --> | `solver.get_rest_angle_maps` <!-- [feature] api:_Solver.get_rest_angle_maps --> | Lists maps, settings and keys. |

```python
solver.add_rest_angle_map("Shirt", name="Soft", height=0.004, size=0.1, seed=3,
                          strength_keys=[(1, 0.0), (24, 1.0)])
solver.add_rest_angle_map("Shirt", "VERTEX_GROUP", name="Elbow", source_name="Elbow", height=0.01)
solver.key_rest_angle_map("Shirt", "Soft", 60, 0.0)
solver.set_rest_angle_map("Shirt", "Elbow", height=0.02)
for row in solver.get_rest_angle_maps("Shirt"):
    print(row["name"], row["strength"], row["strength_keys"])
solver.remove_rest_angle_map("Shirt", "Elbow")
```
