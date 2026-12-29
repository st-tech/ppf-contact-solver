# 🌬️ Seeing the Flow

When a scene has a **Fluid Simulator**, each fetched frame brings the air along
with your objects. **Flow View** draws the moving air in the viewport, in colors
with a scale.

```{figure} ../../images/flow_view/streamlines.png
:alt: 3D View with a sphere above a floor and a ring of swirling air over it, drawn as lines that go from blue at the outside to yellow in the middle. The Flow View panel is on the right, and a color bar labeled Air Speed (m/s) from 0 to 2.5 is at the lower left
:width: 800px

**Streamlines** around a rising ring of air.
```

1. **Transfer** and **Run** a scene with a Fluid Simulator.
2. Click **Fetch All Animation**. While the solver runs, new frames arrive by
   themselves.
3. Open **Flow View**, a part of the **Fluid Simulator** panel, and choose what to **Draw**.
   <!-- [feature] panel:FLOWVIEW_PT_FlowView -->
4. Scrub the timeline.

The checkbox in the panel's header (**Show Flow**) turns the drawing off.
<!-- [feature] prop:State.flow_view_show --> <!-- [feature] overlay:flow_view -->

## What to Draw

| **Draw** | Shows | Good for |
| --- | --- | --- |
| **Streamlines** | lines the air follows. Each fades in from behind, so its bright end is where the air goes | the whole flow at a glance |
| **Arrows** | the direction and speed on a flat slice | which way the air pushes |
| **Colors** | one quantity on a flat slice | where the air is fast, dense or spinning |
| **Cells** | the simulator's cells cut by a flat slice, one color per size. The legend counts the cells of each size | whether the small cells are where you need them |
| **Tracers** | points that go with the air, each with the way it came as a line | where the air goes over time |
<!-- [feature] prop:State.flow_view_kind -->

```{figure} ../../images/flow_view/kinds.png
:alt: Four viewport pictures of the same air. Arrows pointing up through a ring, a slice colored by speed, a slice colored by pressure with two blue spots, and a slice showing small orange cells around the ring inside larger green cells
:width: 800px

**Arrows**, **Colors** by speed, **Cells** and **Colors** by pressure, for the same frame.
```

To see the grid before any run, use [**Show Grid**](../params/fluid_simulator.md#see-the-grid-before-you-run).

On a slice, a white line shows where it cuts the objects the simulator
influences, at the current frame. The inside of a solid object is gray, since it
is no part of the wind.

## Following the Air

```{figure} ../../images/flow_view/tracers.png
:alt: 3D View from the front. Blue points around a ball are drawn up in lines that turn green and yellow, and roll up into a spiral on each side. A color bar labeled Air Speed (m/s) is at the lower left
:width: 800px

**Tracers** released on a slice, rolled up by the rising ring.
```

**Tracers** are points released into the fetched air. They only show the air:
nothing acts on them, and they act on nothing. You need no new run.

They never pass through an object the simulator influences. They slide along it,
also while it moves.

The add-on follows them from the first fetched frame on, while you go on
working. The panel says how far it is: *Following tracers: 37 of 240 frames*. A
frame shows its tracers as soon as they are there. After that, playing and
scrubbing are immediate, and a frame always shows the same ones.

| UI label | Default | What it does |
| --- | --- | --- |
| **Release From** | **Around Objects** | Where they start: **Around Objects** (up to four cells from the objects that move, or from the colliders where nothing moves), **Slice** (the part of the slice around the objects) or **Object's Box**. | <!-- [feature] prop:State.flow_tracer_release -->
| **Box Of** | none | For **Object's Box**: the object whose box they start in, such as an empty or a flat plane. It must not be animated. | <!-- [feature] prop:State.flow_tracer_object -->
| **Release Steadily** | on | New tracers start as others end. Off releases all at **Release Frame**. | <!-- [feature] prop:State.flow_tracer_steady --> <!-- [feature] prop:State.flow_tracer_frame -->
| **Count** | 1000 | How many each simulator has at a time. More take longer to follow. | <!-- [feature] prop:State.flow_tracer_count -->
| **Life** | 60 | How many frames a tracer lives. It ends sooner where it leaves the air or is caught between two surfaces. | <!-- [feature] prop:State.flow_tracer_life -->
| **Trail** | 12 | How many frames of its way each leaves as a line. | <!-- [feature] prop:State.flow_tracer_trail -->

:::{note}
Animations fetched before this was added lack the surfaces the tracers need. The
panel then asks you to fetch once more. You need not run again.
:::

## Looking at a Slice

```{figure} ../../images/flow_view/slice.png
:alt: 3D View from the front with a slice of colors, blue in still air and green to yellow around a rising ring. A gray circle with a white outline is the ball the slice cuts.
:width: 800px

**Colors** by speed after **Look at Slice**.
```

**Look at Slice** turns the 3D view straight onto the slice, with the objects in
the middle. It looks from above for **Z**, from the front for **Y** and from the
right for **X**. Seen this way, the slice covers what is in front of it. **Back to the View
Before** returns. <!-- [feature] op:flow.look_at_slice -->

## Saving Pictures or a Movie

**Save Picture** saves the 3D view at the current frame with the flow, its
legend and the time. **Save Animation** does so for the whole frame range.
<!-- [feature] op:flow.save_pictures --> <!-- [feature] prop:FLOW_OT_SavePictures.animation --> <!-- [feature] msg:FLOW_OT_SavePictures.saved_frames_of_the_flow_to -->
The size, folder, frame range and **File Format** (pictures, or a movie with
**FFmpeg Video**) are those of Blender's **Output** properties. Press Esc to stop. The operator is **Save Flow Pictures**.
**Save Picture** needs a picture format and refuses a movie one.
<!-- [feature] msg:FLOW_OT_SavePictures.the_output_properties_are_set_to -->

:::{note}
Blender's own **View > Render Viewport Preview** leaves the flow out.
:::

## Settings

```{figure} ../../images/flow_view/panel.png
:alt: The Flow View panel with Draw set to Colors and Color By to Speed, the buttons X, Y and Z, Slice Position 0.50 with Y = 0 m below it, and the checkbox Automatic Range
:width: 420px

The **Flow View** panel, drawing **Colors**.
```

| UI label | Default | What it does |
| --- | --- | --- |
| **Color By** | **Speed** | For **Colors**: **Speed** (m/s), **Pressure** (Pa above or below the air around) or **Vorticity** (1/s, how fast the air spins). | <!-- [feature] prop:State.flow_view_quantity -->
| **Slice Across** | **Y** | The axis the slice faces along. | <!-- [feature] prop:State.flow_view_axis -->
| **Slice Position** | 0.5 | Where the slice cuts the air, from one side (0) to the other (1). The line below gives the coordinate, such as *Y = 0.2 m*. | <!-- [feature] prop:State.flow_view_position -->
| **Density** | 1 | How many lines or arrows are drawn. | <!-- [feature] prop:State.flow_view_density -->
| **Opacity** | 1 | For **Colors**: how solid the slice is. Lower it to see the scene behind it. | <!-- [feature] prop:State.flow_view_opacity -->
| **Automatic Range** | on | The last color stands for the largest value of all fetched frames, rounded up. A color then means the same all along the timeline. For **Vorticity** it is the largest value of the frame shown. | <!-- [feature] prop:State.flow_view_auto_range -->
| **Largest Value** | 1 | With **Automatic Range** off: what the last color stands for. Lower it to see slow air better. | <!-- [feature] prop:State.flow_view_top -->

These settings change only the drawing. You never need to transfer or run again
after changing one.

:::{note}
A running solver can be faster than the download, so some frames are skipped
until you click **Fetch All Animation**. On a skipped frame the drawing holds
the one before it, and says *Frame 40 is not fetched. Showing frame 38.*
:::

## From Scripts and Agents

[MCP](../../integrations/mcp.md) tools: `set_flow_view_settings` changes the
settings, and `get_flow_view_settings` reports them with the frames fetched and
the largest speed and pressure of each simulator.
<!-- [feature] tool:get_flow_view_settings --> <!-- [feature] tool:set_flow_view_settings -->
`look_at_flow_slice` and `save_flow_pictures` press the buttons.
<!-- [feature] tool:look_at_flow_slice --> <!-- [feature] tool:save_flow_pictures -->
From Python: `bpy.ops.flow.look_at_slice()`, and `bpy.ops.flow.save_pictures()`
with `animation` and `filepath`, which replaces the Output path.
<!-- [feature] prop:FLOW_OT_SavePictures.filepath -->
In the [node editor](../node_editor.md), the **Flow View** node holds the same
settings.

:::{admonition} Under the hood
:class: toggle

- A frame holds blocks of 8 x 8 x 8 cells of different sizes. Values between
  cells are interpolated without a jump where the size changes.
- Streamlines follow the air of the frame shown, as if it stood still. They are
  not the paths the air takes over time.
- **Tracers** do follow the paths over time. Between two fetched frames the air
  goes over evenly from one to the other. So fetch all frames for true paths.
  A step is a third-order Runge-Kutta step of at most one cell.
- A tracer reads the air on its own side of a sheet only. Each part of its way
  is tested against the moving triangles.
- **Colors** are read twice a cell each way, down to the finest cells the slice
  cuts. A slice of over a million triangles is read more coarsely. Where the
  simulator stored no cells, the air moves with the wind.
- A closed collider with another object inside is a room, and its air is colored.
- **Arrows** grow with the square root of the speed, so slow air stays visible.
:::
