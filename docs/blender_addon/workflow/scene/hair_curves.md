# 💇 Hair Curves

A **Hair Curves** object joins a **Rod** group and is simulated as strands.
**Add > Curve > Empty Hair**, **Fur** and **Object > Quick Effects > Quick Fur**
create these objects. Every curve point is one strand vertex, and the solve
plays back on those points.

Hair generated on top of the curves is not simulated. In a **Fur** setup, the
solver moves the *guides*. The **Interpolate Hair Curves** modifier rebuilds the
children from them every frame.

- [Adding hair to a group](#adding-hair-to-a-group)
- [What a strand has to be](#what-a-strand-has-to-be)
- [Pins on hair](#pins-on-hair)
- [Weighted pins](#weighted-pins)
- [Stiffness along a strand](#stiffness-along-a-strand)
- [Hair on a moving body](#hair-on-a-moving-body)
- [Playback](#playback)
- [What hair does not do](#what-hair-does-not-do)
- [Python and MCP](#python-and-mcp)

```{figure} ../../images/hair/hair_weights_shake.jpg
:alt: Two furry spheres side by side in mid shake. The fur of the left one, labeled Roots only, lies flat against the sphere and is swept to one side. The fur of the right one, labeled Weighted hold plus stiffness map, still stands out from the sphere all around, with only its tips trailing.
:width: 640px

Two heads with the same **Quick Fur**, shaken side to side. Left: only the
**Roots** pin, so the fur lies down. Right: a [weighted pin](#weighted-pins)
holds each strand's lower half. A [stiffness map](#stiffness-along-a-strand)
makes strands stiff at the base and limp at the tip.
```

## Adding Hair to a Group

Set a group's **Type** to **Rod**, select the hair and click **Add Selected
Objects** (see [Object Groups](object_groups.md)). Other group types skip hair
in the selection.

Joining can set three things, each reported in the status bar. You can change
them afterward.

| Report                                                                                                  | What was set                                                                                              | When                                                                    |
| ------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| *'Fur' is attached to 'Head', so its roots are pinned*                                                  | A **Roots** pin is added to the group's pin list (see [Pins on hair](#pins-on-hair)).                     | The hair has a **Surface** object, as Quick Fur hair does.              |
| *Rest Angle set to From Initial Geometry so 'Fur' keeps its groom*                                      | **Rest Angle** in the **Bend** box changes from **Flat / Straight** to **From Initial Geometry**.         | The hair is the first object of the group.                              |
| *Contact Offset set to zero: a strand of 'Fur' is held off other surfaces by the Contact Gap alone*     | **Contact Offset** changes from the `0.005` a Rod group starts with to `0`.                               | The hair is the first object of the group.                              |

A non-empty group keeps its settings and only gets the **Roots** pin.

- **Flat / Straight** would make every strand try to straighten.
  **From Initial Geometry** keeps the groomed shape as the rest shape.
- A **Contact Offset** of `0.005` is a rope's radius. Hair combed closer to the
  scalp would make **Transfer** refuse the scene. At `0`, the **Contact Gap**
  alone separates strands.

## What a Strand Has to Be

**Transfer** stops, naming the object and group, on:

- **An object with no curves.** Add curves, or remove it from the group.
- **A curve with a single point.** Delete it or give it a second point.
- **A Bezier or NURBS curve.** Their control points do not lie on the strand.
  In Edit Mode, select all and use **Curves > Set Curve Type** to make them
  **Catmull Rom** (what Blender's hair tools create) or **Poly**.

A curve's point count is its simulated resolution.

## Pins on Hair

Hair has no vertex groups. A hair pin is a named point **attribute**:

- a **Boolean** attribute holds the points it marks;
- a **Float** attribute holds every point above `0`, as a
  [weighted pin](#weighted-pins).

The selector in the [Pins section](../constraints/pins.md#the-pins-section-in-a-group-box)
lists one `[Object][Attribute]` entry per attribute per hair object. It omits
`radius`, `tilt` and `nurbs_weight`.

### The Roots Pin

The selector always offers `[Object][Roots]`. **Roots** is the first two points
of every curve, derived on each read, so new strands are rooted too. Hair with a
**Surface** object gets this pin when it joins the group.

**Roots** cannot be renamed. To hold other points under that name, create an
attribute called `Roots`; it replaces the derived pin.

### A Pin From a Selection

1. Enter Edit Mode on the hair and select the points to hold.
2. Click **Create** in the **Pins** section.
3. Name the pin (default `pin`) and confirm.

The selection is stored as a Boolean point attribute. A name already used by an
attribute that cannot be a pin is refused.

**Rename**, **Select** and **Deselect** work as on a mesh pin. **Make Keyframe**
and **Delete All Keyframes** are grayed out, since hair points take no
keyframes. A hair pin moves only through
[Capture Deformation](#hair-on-a-moving-body).

### What an Exact Pin Holds on a Strand

A pin with **Pull** off holds its points exactly in place, or where a capture
puts them.

**A strand turns freely about the last point an exact pin holds, whatever its
Bend Stiffness.** **Roots** holds the first segment, and the rest swings like a
hinge. **Bend Stiffness** keeps a strand straight, not pointing as combed.

To keep hair standing, hold the points after the roots with a
[weighted pin](#weighted-pins) that pulls.

## Weighted Pins

A weighted pin gives each point a weight from `0` to `1`. With **Pull** on, each
point is pulled with **Strength** times its weight. A weight of `0` does not
hold the point.

### Making One

A weighted pin is a Float point attribute. Make one in any of three ways:

1. **From a soft selection.** In Sculpt Mode, paint partial values with the
   **Select** brush, or use **Select > Select Random** with **Partial** on. Switch to
   Edit Mode and click **Create**. A selection with any partial point stores
   weights; a fully in-or-out selection makes a Boolean pin.
2. **From Geometry Nodes.** Use **Store Named Attribute** on the point domain.
   `1 - Factor`, from a **Spline Parameter** node's **Factor**, fades from the root. **Apply** the
   modifier afterward, or the selector does not offer the attribute.
3. **From a script.** `create_pin` and the MCP tool `add_pin_vertex_group`
   take a `weights` list beside `indices`. See
   [Python and MCP](#python-and-mcp).

Pick the attribute in the selector and click **Add**, unless **Create** already
added it.

### Pull, Strength and the Weights

The line below the **Pull** row says how the weights are used:

| Line under the Pull row                                  | Meaning                                                                                              |
| -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| *Each point is pulled with Strength x its weight*        | **Pull** is on. A point at weight `0.25` is pulled a quarter as hard as a point at weight `1`.       |
| *Weighted pin: turn on Pull for the weights to count*    | **Pull** is off. The pin holds every point with a weight above `0` exactly, and all of them alike.   |

```{figure} ../../images/hair/hair_weighted_pin_panel.png
:alt: The Pins section of a Rod group named Fur. The pin list holds two rows, Fur Hold, which is selected, above Fur Roots. Below the list, Pull is ticked with Strength at 300, and the line under it reads Each point is pulled with Strength x its weight.
:width: 500px

A hair group with a weighted pin, `[Fur][Hold]`, selected above `[Fur][Roots]`,
with **Pull** on.
```

A weight above `1` is read as `1`. A non-finite weight stops **Transfer**,
naming the pin, object and point.

### Let the Weight Reach Zero Where Hair Should Move

A pulled point does not fall or swing on its own. It stays at its place unless
the strand or a contact drags it, by an amount set by **Strength** and weight.

**A pulling pin with weight above zero along the whole strand holds the whole
strand still**, at any **Strength**. For hair that falls and swings, let the
weight reach `0` partway along. In the top figure, weights are `1` on the first
segment and step down evenly to `0` at mid-strand.

This differs from Blender's hair goal weights, where a weighted point keeps its
own motion.

### Put Roots Below the Weighted Pin

Where two pins hold the same point, the lower pin in the list supplies the
settings. If a weighted pin sits below **Roots**, it wins the shared root
points. The roots are then held softly and can slide. Hair with a **Surface**
gets **Roots** first, so later pins land below it.

Select **Roots** and move it down with the **▼** button, below the weighted pin. While the
order is wrong, the panel shows *Pins above lose shared points to this one:
move Roots below*.

## Stiffness Along a Strand

A **Rod** group's **Spatial Material Maps** box varies a material parameter along
strands. Each value blends the group's slider (weight `0`) with the map's
**Target** (weight `1`). See
[Spatial Material Maps](../params/material.md#spatial-material-maps).

A Rod map can drive **Young's Modulus**, **Bending Stiffness**, **Friction**,
**Deformation Damping**, **Bending Damping**, **Strain Limit** and **Bend
Plasticity Rate**.

1. Give the hair a Float, Integer or Boolean point attribute holding the
   weights.
2. Click **+** in the box. On a hair-only group, **Source** starts at
   **Attribute**.
3. Pick the parameter, type the attribute in **Name** and set **Target**.

- A map accepts a live Geometry Nodes modifier, unapplied. Place it above the
  first curve-generating modifier (**Interpolate Hair Curves** in Fur).
- A **Source** of **Vertex Group** on hair stops **Transfer**; switch it to
  **Attribute**.
- Each segment uses the average weight of its ends.
- A Rod map takes a single source, so it cannot change over the solve.

Stiffness does not remove the
[hinge at the last held point](#what-an-exact-pin-holds-on-a-strand).

```{figure} ../../images/hair/hair_weights_rest.jpg
:alt: The same two furry spheres at rest after the shake. The fur on the left hangs limp and flat down one side of the sphere. The fur on the right keeps its round shape, with the tips of the lower strands drooping.
:width: 640px

The same heads at rest. Left (**Roots** only): the fur hangs from its roots.
Right (weighted pin and stiffness map): it keeps its groom near the scalp.
```

## Hair on a Moving Body

Hair points take no keyframes, so pinned points follow a moving head through
[Capture Deformation](../constraints/pins.md#capture-deformation). The status
line under the capture buttons reads:

| Status line                                    | State                                                                         |
| ---------------------------------------------- | ----------------------------------------------------------------------------- |
| *Nothing moves this pin's hair object*         | **Capture Deformation** is gray.                                              |
| *This hair moves; capture so its pin follows*  | Something moves the hair object, and **Capture Deformation** is available.    |
| *Pin cache: N frame(s)*                        | A capture exists.                                                             |

- Any motion of the hair object counts. A head that merely turns carries the
  roots, since hair is parented to its surface.
- Capture every pin that should travel with the head, weighted pins included.
- Capture again when the head's animation changes.
- If a capture file is lost, **Transfer** stops and names the pin. Press
  **Capture Deformation** again, or **Clear Deformation Cache** to hold the
  points still.

With Blender's own hair setups:

- **Quick Fur puts a Geometry Nodes modifier on the head.** A **Static** head
  with such a modifier needs its own capture. **Transfer** reports *STATIC
  object 'Head' ... has a deforming modifier stack (or shape-key animation) but
  no deformation cache.* See
  [Armature-driven Static objects](static_objects.md#armature-driven-static-objects).
- **Blender 5.2 pins Hair Dynamics to the end of the stack** in Empty Hair and
  Fur. If the body changes *shape* (armature, shape keys), **Transfer** refuses,
  naming the hair, body and modifier. Turn off **Pin to Last** and move it above
  the first curve-generating modifier, or disable it. A body that only moves as
  a whole is unaffected.

## Playback

After **Fetch All Animation**, hair carries a **ContactSolverCache** Geometry
Nodes modifier. It moves the points to the solved positions and leaves the groom
unchanged:

- Disable it to see the groomed shape.
- **Clear Local Animation** removes it and the solve.

It sits before the first modifier that changes the point count. In a Fur stack,
that is just above **Interpolate Hair Curves**.

## What Hair Does Not Do

- **Bake.** Hair points take no keyframes. **Bake Animation** and **Bake Single
  Frame** on one hair object refuse. They report *'Fur' is a Hair Curves object and cannot be
  baked: Blender keeps no keyframes for hair points. Its animation stays on the
  solver cache.* A bake of everything lists the hair it left on its cache. See
  [Baking Animation](../sim/baking.md).
- **Export.** Alembic and USD exports omit hair and curve rods, and name the
  objects left out. See
  [Exporting](../sim/exporting.md#what-gets-exported).
- **Snap and Merge.** The pickers list meshes and curve rods, not hair.
- **Hold a curl.** A strand keeps each bend's *size*, not its plane, so curls
  and spirals lose their shape.
- **Start with strands lying on each other.** Touching strands stop the first
  step with *contact starts overlapping*. Turn on **Allow Self-Intersections**
  on the group to drop contact between strands, keeping it with everything else.
  See
  [Allow Intersections](../params/material.md#allow-intersections).

## Python and MCP

Hair uses the same calls as other Rod objects. `Roots` needs no indices, and
`weights` makes a weighted pin:

```python
from bl_ext.user_default.ppf_contact_solver.ops.api import solver

fur = solver.create_group("Fur", "ROD")
fur.add("Fur")            # reports what joining set, as the panel does

# Hair with a Surface already has its Roots pin, and adding it again raises.
# On hair without a Surface, add it:
# fur.create_pin("Fur", "Roots")

# A pull that fades over points 2 to 5 of one strand. Point indices count
# through every curve in order.
hold = fur.create_pin(
    "Fur", "Hold",
    indices=[2, 3, 4, 5],
    weights=[0.8, 0.6, 0.4, 0.2],
)
hold.pull(strength=300.0)
```

- `indices` writes a point attribute of that name and pins it.
- `weights` takes one value per index, above `0` and at most `1`, and makes a
  Float attribute.
- Without `indices`, the name must be an existing attribute, or `Roots`.
- The pin is added at the end of the list, so
  [move Roots below it](#put-roots-below-the-weighted-pin) if they overlap.

From MCP:

- `add_pin_vertex_group(group_uuid, vertex_group_identifier, indices, weights)`
  does the same.
- `list_pins` reports `weighted` and lists pins in precedence order.
- `move_pin_vertex_group` reorders them.
- `add_material_map` with `source_type` `ATTRIBUTE` adds a stiffness map.

See [Pins and Operations](../constraints/pins.md#mcp-tools) and
[Maps From MCP](../params/material.md#maps-from-mcp).
