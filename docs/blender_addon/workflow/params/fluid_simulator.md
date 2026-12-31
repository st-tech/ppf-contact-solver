# 💨 Fluid Simulator

A fluid simulator fills the scene with air. The air pushes your cloth
and soft bodies, and they push the air. A flag waves in the wind it slows down,
and a falling sheet pushes the air out of its way.

It has its own panel, **Fluid Simulator**, in the sidebar. A scene can hold
several simulators. They do not see each other.
<!-- [feature] panel:FLUIDSIM_PT_FluidSimulator -->

```{figure} ../../images/fluid_simulator/panel.png
:alt: The Fluid Simulator panel. A list holds one simulator named Air, with plus and minus buttons beside it. Under it are the line Influences: Cloth, Cell Size 0.03 m and Max Cells 4000000. An Air box holds Air Density, Wind, Vorticity and Air Pushes Objects. An Emitters box lists one object named Vent, with Velocity and a Limit to Frames checkbox
:width: 500px

One simulator that influences the group **Cloth**, with a cone as its emitter.
```

## Add One

1. Open the **Fluid Simulator** panel and click **+** (**Add Fluid Simulator**).
   <!-- [feature] op:scene.fluid_sim_add -->
2. Open the **Material Params** of a group and pick the simulator under
   [Influenced by Fluid Simulator](#influenced-by-fluid-simulator).
3. To blow air from an object, select a closed mesh and add it under
   [Emitters](#emitters).
4. **Transfer** and run.

The list holds the simulators of the scene. <!-- [feature] list:SCENE_UL_FluidSims --> <!-- [feature] prop:State.fluid_sims_index -->

- **Rename:** double-click a row to change its **Name**. Two simulators cannot share
  a name, so a second one gets a number. <!-- [feature] prop:FluidSimItem.name --> The
  groups that picked a simulator keep it when you rename it.
- **Remove:** **−** (**Remove Fluid Simulator**) removes the selected one with its
  emitters. The emitters' objects stay in the scene. <!-- [feature] op:scene.fluid_sim_remove -->
- If groups still name the removed one, a message says *... dynamics group(s) still
  name the simulator ...*: pick another one there or clear it.
  <!-- [feature] msg:SCENE_OT_FluidSimRemove.dynamics_group_s_still_name_the -->

Under the list, the panel says which groups the simulator influences.

## Examples

The [Examples panel](../../getting_started/tour.md#examples) builds these scenes:

| Name in the panel | Script | What happens |
| --- | --- | --- |
| **A flag in the wind (fluid simulator)** | `fluid-flag.py` | A flag held at its pole flaps in the wind. |
| **A fan and ribbons (fluid simulator)** | `fluid-fan.py` | A fan stops and starts, and its air moves four ribbons. |
| **Paper blown by a fast ball (fluid simulator)** | `fluid-papers.py` | The air a ball drives throws a pile of sheets about. |

## Settings

| UI label | Default | What it does |
| --- | --- | --- |
| **Cell Size From** | **Value** | **Value** uses **Cell Size**. **Smallest Triangle** takes the size from the meshes, see [below](#cells-from-the-triangles). | <!-- [feature] prop:FluidSimItem.cell_from -->
| **Cell Size** | 0.02 | Size of the smallest cells of air. They follow the objects and the moving air, and quiet air takes larger ones. Smaller shows finer swirls and takes longer. | <!-- [feature] prop:FluidSimItem.cell_size -->
| **Max Cells** | 4,000,000 | Most cells it may use. Past it, quiet regions take larger cells. More cells need more GPU memory. | <!-- [feature] prop:FluidSimItem.max_cells -->
| **Air Density (kg/m³)** | 1.2 | Weight of the air. Heavier air pushes the objects harder. | <!-- [feature] prop:FluidSimItem.air_density -->
| **Wind (m/s)** | 0, 0, 0 | Velocity of the air at the start and far away from the objects. | <!-- [feature] prop:FluidSimItem.wind -->
| **Vorticity** | 0 | Strengthens small swirls that the cells are too coarse to keep, from 0 to 1. | <!-- [feature] prop:FluidSimItem.vorticity -->
| **Air Pushes Objects** | On | Off lets the objects move the air without feeling it. Turn it off for air that should not disturb a finished motion. The scene's own **Air Density** does not act on them either way. | <!-- [feature] prop:FluidSimItem.two_way -->

There is no box to draw around the scene. The cells go where the objects and the
moving air go.

## See the Grid before You Run

Tick **Show Grid** to draw the cells the simulator would start with, for the
objects where they are now. It needs no solver and no simulation, and follows
while you drag a setting or move an object.
<!-- [feature] prop:State.fluid_grid_show --> <!-- [feature] overlay:fluid_grid -->

```{figure} ../../images/fluid_simulator/grid.png
:alt: A hanging cloth and a ball cut by a slice of square cells. The cells are smallest around the two and double in size step by step away from them. A legend lists each cell size with its number of cells, the total and the memory
:width: 800px

**Show Grid**, with one color per cell size.
```

- **Slice Across** and **Slice Position** choose the cut.
- The legend lists the cells of each size, the total and the GPU memory. The
  panel shows the memory at **Max Cells** too.
- The moving air makes the grid larger during the run, often two to
  three times.
- The panel warns when **Max Cells** does not hold the small cells around the
  objects. The solver would then give the objects larger ones.

After a run, **Cells** in the [Flow View](../sim/flow_view.md) shows the grid the
solver really used, with the same legend.

## Cells from the Triangles

With **Cell Size From** set to **Smallest Triangle**, the smallest cells are about
as large as the smallest triangles of the objects the simulator influences. Tiny
slivers do not count: the size is the one below which the triangles cover only a
hundredth of the surface.

Two limits always hold. A cell that would break one is made larger, and the panel
says which limit decided, such as *Cell Size 0.0135 m, held by Max Cells*.

```{figure} ../../images/fluid_simulator/grid_panel.png
:alt: The Grid box of the Fluid Simulator panel with Cell Size From set to Smallest Triangle, the two limits, Show Grid ticked, the line Cell Size 0.0135 m, held by Max Cells, and the Advanced part open
:width: 420px

The **Grid** box with **Smallest Triangle**.
```

| UI label | Default | What it does |
| --- | --- | --- |
| **Cells per Edge** | 1 | Cells along the edge of such a triangle. 2 makes the cells half as large and needs four to eight times as many. | <!-- [feature] prop:FluidSimItem.cells_per_edge -->
| **Smallest Cell** | 0.005 | The cells never get smaller than this. | <!-- [feature] prop:FluidSimItem.smallest_cell -->
| **Share for Objects** | 0.33 | Most of **Max Cells** that the starting grid may take. The rest is for the moving air. Raise it when the air stays calm. | <!-- [feature] prop:FluidSimItem.object_share -->

**Transfer** writes the size it chose to the console.

## Advanced Grid Settings

Open **Advanced** in the **Grid** box. The defaults suit most scenes.
<!-- [feature] prop:State.show_fluid_grid_expert -->

| UI label | Default | What it does |
| --- | --- | --- |
| **Detail** | 1 | How readily the moving air gets smaller cells. 4 gives about one size smaller. Raise it when swirls look blurred, at the cost of more cells. | <!-- [feature] prop:FluidSimItem.detail -->
| **Fine Cells around Objects** | 4 | Cells of the smallest size kept on each side of a surface. Raise it for a better resolved flow close to thin or fast objects, at the cost of more cells. | <!-- [feature] prop:FluidSimItem.surface_cells -->
| **Cell Sizes** | 11 | Most cell sizes the grid may use, each twice the one before. Lower it when the air far from the objects matters, at the cost of many more cells. | <!-- [feature] prop:FluidSimItem.levels -->
| **Rebuild Every (steps)** | 4 | Steps between two rebuilds of the grid. Lower it when a fast flow runs out of its small cells, at the cost of time. | <!-- [feature] prop:FluidSimItem.rebuild_every -->

## Pressure Solver

In every step the simulator solves for the pressure that keeps the air from
passing through the objects. Open **Pressure Solver** to control how exactly. The
defaults suit most scenes.
<!-- [feature] prop:State.show_fluid_pressure -->

| UI label | Default | What it does |
| --- | --- | --- |
| **Max Iterations** | 200 | Most iterations of one solve. A solve usually needs under 10. Lower it to bound the time of a step, at the cost of air that leaks through the objects. | <!-- [feature] prop:FluidSimItem.max_iterations -->
| **Relative Residual** | 0.0001 | The solve ends when its error is this part of what it started from. Lower it when air leaks through a sheet, at the cost of a few more iterations. It goes down to 0.000001, about what single precision can reach. | <!-- [feature] prop:FluidSimItem.residual -->
| **Absolute Residual (m/s)** | 0 | The solve also ends when the flow still left into a cell is below this in the mean. Set it to save time in calm air, such as 0.0001. 0 turns it off. | <!-- [feature] prop:FluidSimItem.residual_speed -->
| **Smoothing Sweeps** | 2 | Smoothing sweeps on each level of the solver's cycle. Raise it when a solve needs many iterations. Each of them then takes longer. | <!-- [feature] prop:FluidSimItem.sweeps -->
| **Stop at the Limit** | Off | Ends the simulation when a solve reaches **Max Iterations** before its residual. Off goes on with what the solve has. | <!-- [feature] prop:FluidSimItem.stop_unsolved -->

A solve that stops at **Max Iterations** is never silent. The solver's log names
the first one, and the panel says how many there were.

## What a Run Took

Once frames are fetched, also while the simulation still runs, **Last Run** at the
bottom of the panel shows for each simulator:
<!-- [feature] prop:State.show_fluid_work -->

- the iterations and the relative residual of the last step, and the largest of
  all fetched frames;
- the cells of the last frame, by size, and the GPU memory they take;
- the time of one step.

:::{tip}
Start with a large **Cell Size**, about a tenth of the size of your object, and
make it smaller once the motion looks right.
:::

Lengths are in scene units. The settings cannot be keyframed. A
[scene profile](scene.md) carries the simulators and their settings, without
the emitters.

## Influenced by Fluid Simulator

**Influenced by Fluid Simulator** is in the **Material Params** of each
**Solid**, **Shell**, **Rod**, **Rigid** and **Static** group. Pick a simulator to let
its air act on the group's objects, or clear the field for none.
<!-- [feature] prop:ObjectGroup.fluid_sim -->

The influence goes both ways: the air pushes the objects, and they move the air.
How the air meets a group depends on its type:

| Group type | How the air treats it |
| --- | --- |
| **Solid**, **Rigid** | They are full: only their outside meets the air. |
| **Shell** | A closed one is a balloon, and the air in it pushes back. So is the hollow inside a solid. |
| **Static** | Keeps its own motion and stirs the air. A **Static** object that nothing moves, such as a floor, takes larger cells of its own. They get small where cloth, moving air or an emitter comes near. |
| **Rod** | Pushed by the drag on its strands. See [Hair, Threads and Ropes](#hair-threads-and-ropes). |
| **Sand** | Has no surface for the air to push on, so it has no such field. |

Two more rules apply:

- The scene's own **Wind** and air drag do not act on the group: the simulator's
  air takes their place. Set the simulator's **Wind** instead.
- Objects welded together are one mesh, so their groups pick the same simulator,
  or none. **Transfer** names two that differ.

When the picked simulator is gone, the group shows *The fluid simulator ... is
gone: pick another or clear it*, and **Transfer** refuses the group. A new
simulator of the same name takes its place.

### Hair, Threads and Ropes

The air pulls on the strands of a **Rod** group, and the strands slow the air. A
dense tuft shelters what is behind it.

**Strand Diameter (m)** says how thick one strand is. The default, 0.00008, is a
hair's. The line below it says what the group's **Density** makes of a rod with
strands that thick, for example *Stands for 153 strands of 0.08 mm in the air, 0.99 mm
thick packed together*. A rod heavier than one strand counts as a loose bundle of as
many as weigh the same. All of them catch the wind. The default density, 1 kg/m, is
153,034 hairs or a lock 31 mm thick: lower it for thin hair.

- **Hair**: keep the default. A rod can be one hair, about 0.0000065 kg/m, or a
  guide for many. 100 guides of 0.0065 kg/m weigh what a head of 100,000 hairs does.
- **A rope, a cord or a wire**: give it its own diameter, 0.01 for a rope of 10 mm.
  With a hair's diameter a rope of 0.1 kg/m stands for 15,303 loose hairs and
  catches far too much wind.
- **Yarn**: give it the yarn's diameter.

A strand's weight is that of hair and most fibers, 1300 kg/m³. A metal wire is
heavier, so it counts as several: 6 for steel. **World Scaling** does not change the
diameter. A strand alone does not make the simulator use its smallest cells, and a
tuft does.

## Emitters

An emitter is a mesh object that blows air: the air inside it moves at its
**Velocity**, plus the object's own motion. One at rest with no velocity does
nothing, and the panel says so.

### Air Nozzle

The quickest emitter is a nozzle, which you aim with the mouse.

```{figure} ../../images/fluid_simulator/nozzle.png
:alt: A round nozzle aimed at a hanging cloth, with lines showing the opening and the jet, a blue dot at the tip and an orange dot on the rim
:width: 100%
```

1. Click **Add Air Nozzle** (round) or **Add Slot Nozzle** (flat). It appears at
   the 3D cursor, blowing along +X. <!-- [feature] op:scene.fluid_nozzle_add --> <!-- [feature] prop:SCENE_OT_FluidNozzleAdd.shape -->
2. Move and rotate it with Blender's own tools. The jet follows.
3. Drag the blue dot at the tip of the jet to set the speed.
   Drag the orange dot on the rim to size the opening.
   **Ctrl** snaps and **Esc** cancels. Undo names it **Drag Nozzle**.
   <!-- [feature] op:scene.fluid_nozzle_drag --> <!-- [feature] prop:SCENE_OT_FluidNozzleDrag.what --> <!-- [feature] prop:SCENE_OT_FluidNozzleDrag.value --> <!-- [feature] prop:SCENE_OT_FluidNozzleDrag.axis --> <!-- [feature] msg:SCENE_OT_FluidNozzleDrag.the_sizes_of_a_nozzle_must -->
4. Or click **Aim at Point**, then click a surface.
   <!-- [feature] op:scene.fluid_nozzle_aim --> <!-- [feature] prop:SCENE_OT_FluidNozzleAim.point -->

The lines in the viewport show the opening and the way it blows. They are a
guide, not a solve. The panel warns when the opening is under 8 cells wide.

A nozzle is an ordinary closed mesh whose **Blow Along** is **Object Axis**.
Its body blocks no air. For a visible obstacle, add a **Static** object just
behind it.

### Adding Your Own Mesh

Select one or more meshes and click **+** (**Add Selected as Emitters**).
<!-- [feature] op:scene.fluid_emitter_add --> The list shows the emitters of the
selected simulator. A warning triangle marks one that cannot be sent, with the
reason below. <!-- [feature] list:SCENE_UL_FluidEmitters --> <!-- [feature] prop:FluidSimItem.emitters_index --> **−** (**Remove
Emitter**) takes an object off the list and leaves it in the scene.
<!-- [feature] op:scene.fluid_emitter_remove -->

| UI label | Default | What it does |
| --- | --- | --- |
| **Blow Along** | World Velocity | **World Velocity** blows at **Velocity**. **Object Axis** blows at **Speed** along the object's own Z axis. | <!-- [feature] prop:FluidEmitterItem.aim -->
| **Speed (m/s)** | 5 | Speed along the object's Z axis, with **Object Axis**. | <!-- [feature] prop:FluidEmitterItem.speed -->
| **Velocity (m/s)** | 0, 0, 0 | Speed at which the object blows the air out, along the world axes. The object's own motion is added to it. | <!-- [feature] prop:FluidEmitterItem.velocity -->
| **Limit to Frames** | off | Blow only from **Start Frame** to **End Frame**. Off blows during the whole simulation. | <!-- [feature] prop:FluidEmitterItem.use_frame_range --> <!-- [feature] prop:FluidEmitterItem.frame_start --> <!-- [feature] prop:FluidEmitterItem.frame_end -->

An emitter can move, turn and scale: keyframe it, parent it or give it a
constraint. Nothing collides with it.

**Transfer** stops and names the emitter when:

- its mesh is not closed. Fill the holes, and use **Merge by Distance** where
  parts only touch;
- its faces do not all point the same way. Use **Mesh > Normals > Recalculate
  Outside**;
- its shape changes during the simulation, as under an armature;
- its scale is 0 at some frame, or it turns into its mirror image;
- it is in a dynamics group, not in the scene, or disabled in the viewport.

**Transfer** reads the motion at every frame of the simulation. After you move an
emitter or change a setting, transfer again or click **Update Params**.

## From Python, MCP and Nodes

| MCP tool | Python | What it does |
| --- | --- | --- |
| `list_fluid_sims` <!-- [feature] tool:list_fluid_sims --> | `solver.get_fluid_sims` <!-- [feature] api:_Solver.get_fluid_sims --> | Lists the simulators, the groups they influence, their emitters and what is wrong with them. |
| `add_fluid_sim` <!-- [feature] tool:add_fluid_sim --> | `solver.add_fluid_sim` <!-- [feature] api:_Solver.add_fluid_sim --> | Adds a simulator. |
| `set_fluid_sim` <!-- [feature] tool:set_fluid_sim --> | `solver.set_fluid_sim` <!-- [feature] api:_Solver.set_fluid_sim --> | Changes settings or the name. |
| `get_fluid_grid` <!-- [feature] tool:get_fluid_grid --> | | Reports the starting grid: cell size and what decided it, cells of each size, total and memory. |
| `remove_fluid_sim` <!-- [feature] tool:remove_fluid_sim --> | `solver.remove_fluid_sim` <!-- [feature] api:_Solver.remove_fluid_sim --> | Removes a simulator. |
| `set_fluid_emitter` <!-- [feature] tool:set_fluid_emitter --> | `solver.set_fluid_emitter` <!-- [feature] api:_Solver.set_fluid_emitter --> | Makes an object an emitter, or changes one. |
| `add_air_nozzle` <!-- [feature] tool:add_air_nozzle --> | `solver.add_air_nozzle` <!-- [feature] api:_Solver.add_air_nozzle --> | Makes a nozzle. |
| `aim_air_nozzle` <!-- [feature] tool:aim_air_nozzle --> | `solver.aim_air_nozzle` <!-- [feature] api:_Solver.aim_air_nozzle --> | Turns an emitter toward a point. |
| `resize_air_nozzle` <!-- [feature] tool:resize_air_nozzle --> | `solver.resize_air_nozzle` <!-- [feature] api:_Solver.resize_air_nozzle --> | Sets the size of a nozzle's opening, as the orange dot does. |
| `remove_fluid_emitter` <!-- [feature] tool:remove_fluid_emitter --> | `solver.remove_fluid_emitter` <!-- [feature] api:_Solver.remove_fluid_emitter --> | Takes an emitter off. |

The calls refuse what the panel does not show:

- `set_fluid_emitter` refuses `speed` with **World Velocity**, and `velocity` with **Object Axis**.
- `aim_air_nozzle` and `resize_air_nozzle` work only with **Object Axis**. Aiming also fails where a parent or constraint holds the object.
- `add_air_nozzle` refuses a size its shape lacks: `radius` for a slot, `width` or `height` for a round one.

With **Object Axis**, each listed emitter has `cells_across`, the width of its opening in cells. It is null where the triangles set the cell size.

A group picks its simulator with the `fluid_sim` material parameter, by name:

```python
solver.add_fluid_sim("Air", cell_size=0.03, wind=(0.0, 1.0, 0.0))
solver.set_fluid_emitter("Air", "Vent", velocity=(0.0, 0.0, 2.0))
cloth.param.fluid_sim = "Air"
```

In the [node editor](../node_editor.md), the **Fluid Simulator** node makes a
simulator. **Air Emitter** nodes wire into it. The **Fluid Simulator** input of
a **Material** node picks it by name.

An **Air Emitter** node also has two buttons. **Add Air Nozzle** adds a round
or slot nozzle and wires it in. <!-- [feature] op:ppf_nodes.add_nozzle --> <!-- [feature] prop:NODES_OT_AddNozzle.shape -->
Outside Object Mode it reads *A nozzle is added in Object Mode*. <!-- [feature] msg:NODES_OT_AddNozzle.a_nozzle_is_added_in_object -->

**Select Nozzle**, the arrow beside it, selects the nozzle, which shows its
handles. <!-- [feature] op:ppf_nodes.select_nozzle -->
It can refuse with these messages:

- *The node names no object of this view layer* <!-- [feature] msg:NODES_OT_SelectNozzle.the_node_names_no_object_of -->
- *Apply the graph first: ... is no nozzle yet* <!-- [feature] msg:NODES_OT_SelectNozzle.apply_the_graph_first_is_no -->
- *Leave Edit Mode to select a nozzle* <!-- [feature] msg:NODES_OT_SelectNozzle.leave_edit_mode_to_select_a -->

Dragging the speed handle writes the node's **Speed**, so Apply keeps it. A
wired **Speed**, or a node naming several objects, is left alone.
