# Stitch Lines

A stitch line is a row of thread on a shell. Its edges have a stiffness of their own.
A line that pulls shorter than drawn puckers the cloth beside it.

```{figure} ../../images/stitch_lines/panel.png
:alt: The Stitch Lines panel with two lines listed.
:width: 320px

The **Stitch Lines** panel.
```

## Draw a Line

Open the **Stitch Lines** panel with the cloth active. <!-- [feature] panel:SSH_PT_StitchLines -->

1. Press **Draw on the Cloth** (**Draw Stitch Line**). <!-- [feature] op:object.stitch_line_draw -->
2. Click points on the surface. <kbd>Backspace</kbd> takes a point back, <kbd>C</kbd> closes the loop.
3. Press <kbd>Enter</kbd> or right-click to finish. <kbd>Esc</kbd> cancels.

The mesh is cut so that edges follow the line:

- Thin triangles beside it are merged. For that, a vertex inside the cloth may
  slide a short way onto the line.
- Outlines, pinned vertices, fold lines and material borders stay in place.
- UV maps, vertex groups and shape keys are carried to the new vertices.
- A new vertex joins a pin only between two pinned vertices.

Two other ways make a line:

- **Stitch Selected Edges** uses the edges selected in Edit Mode as they are, and leaves Edit Mode. <!-- [feature] op:object.stitch_line_from_selection -->
- **Stitch Along Curve** draws a curve onto the mesh. Select the curve, then the mesh. <!-- [feature] op:object.stitch_line_from_curve -->

:::{important}
Draw lines before sewing. A sewn or snapped object refuses a line that adds vertices.
An object with a simulation cache refuses it too.
:::

## Choose the Thread

Pick a line in the list. <!-- [feature] list:OBJECT_UL_StitchLines --> Its name and color can be changed there. <!-- [feature] prop:StitchLineItem.name --> <!-- [feature] prop:StitchLineItem.color -->

The preset buttons (**Stitch Line Preset**) set all three values at once. <!-- [feature] op:object.stitch_line_preset --> <!-- [feature] prop:OBJECT_OT_StitchLinePreset.preset -->

| Preset | Stretch | Bend | Pull |
| ------ | ------- | ---- | ---- |
| **Topstitch** | 10000 | 10 | 0.015 |
| **Gathering** | 10000 | 1 | 0.2 |
| **Elastic** | 500 | 0 | 0.3 |
| **Stiffener** | 10000 | 1000 | 0 |

| Value | Meaning |
| ----- | ------- |
| **Pull** | The part of its drawn length the thread wants to lose. <!-- [feature] prop:StitchLineItem.shorten --> |
| **Stretch** | How strongly the line resists being stretched or squeezed. <!-- [feature] prop:StitchLineItem.stretch --> |
| **Bend** | How strongly the line resists curving. <!-- [feature] prop:StitchLineItem.bend --> |

**Stretch** is the Young's Modulus of a 1 cm wide strip along the line, in the units the cloth uses.
**Bend** uses a rod's bend units, for a rod as heavy as a 1 cm strip of the cloth.
Bend acts where two edges of one line meet. Lines may cross.

On smooth, close-fitting cloth a **Pull** of 0.03 already makes sharp puckers. Set it to 0 for a seam that lies flat.
Short, stiff lines can make a cloth turn late. A smaller time step removes that.

A line acts only on an object in a Shell group.
Outside one, the MCP replies say so in `notes`.
Transfer refuses lines on a cloth with an animated Rest Shape, a keyframed shrink or a keyframed damping.

## Show the Thread

Press **Show Thread** to see the line as stitches. <!-- [feature] op:object.stitch_line_thread --> Press it again to take them off.
The stitches lie on the simulated line and move with it, on the cloth and in the
[finished view](../tailor_finished.md). They add nothing to the simulation.

Set the stitches in the panel of the last operation:

| Setting | Effect |
| ------- | ------ |
| **Stitch Length** | Length of one stitch, fitted a little so that whole stitches fill the line. <!-- [feature] prop:OBJECT_OT_StitchLineThread.length --> |
| **Stitch Gap** | Space between two stitches. <!-- [feature] prop:OBJECT_OT_StitchLineThread.gap --> |
| **Thread** | Diameter of the thread. <!-- [feature] prop:OBJECT_OT_StitchLineThread.thread --> |

The stitches are an object of their own; give it a material as any other.
They need a UV map that lays the cloth flat. Without one the button is off.
Draw a line again under its name, and **Finished View** moves its stitches there.
Stitches whose line was removed stay where they are.

A [topstitched row](../tailor_trimmings.md#simulated-trimmings) drawn without a line has no pull.
To give it one, make the line first, then show its thread.

The arrow button (**Select Stitch Line**) selects a line's edges. <!-- [feature] op:object.stitch_line_select -->
MCP: `select_stitch_line`. <!-- [feature] tool:select_stitch_line -->
The minus button (**Remove Stitch Line**) makes the line plain cloth again. The mesh keeps its vertices. <!-- [feature] op:object.stitch_line_remove -->

## Automate It

In the node editor, add **Object Settings → Stitch Line** and wire it to the group's **Settings**.
Applying the graph again leaves a line that is there already. An **Action** node can run each tool once.

| MCP tool | Python API | What it does |
| -------- | ---------- | ------------ |
| `add_stitch_line` <!-- [feature] tool:add_stitch_line --> | `solver.add_stitch_line` <!-- [feature] api:_Solver.add_stitch_line --> | Makes a line from points, a curve or edges. |
| `set_stitch_line` <!-- [feature] tool:set_stitch_line --> | `solver.set_stitch_line` <!-- [feature] api:_Solver.set_stitch_line --> | Changes the thread or the name. Spaces around a name are dropped; a blank one is refused. |
| `remove_stitch_line` <!-- [feature] tool:remove_stitch_line --> | `solver.remove_stitch_line` <!-- [feature] api:_Solver.remove_stitch_line --> | Makes a line plain cloth. |
| `list_stitch_lines` <!-- [feature] tool:list_stitch_lines --> | `solver.get_stitch_lines` <!-- [feature] api:_Solver.get_stitch_lines --> | Lists lines, edges and lengths. |

```python
solver.add_stitch_line("Shirt", [(-0.2, 0, 1.4), (0.2, 0, 1.4)], preset="GATHER")
solver.set_stitch_line("Shirt", "Line 1", shorten=0.1)
for line in solver.get_stitch_lines("Shirt"):
    print(line["name"], line["length"])
solver.topstitch("Shirt", stitch_line="Line 1", thread=0.0005)    # show its thread; "*" for every line
solver.remove_stitch_line("Shirt", "Line 1")
```
