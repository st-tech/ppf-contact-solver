# 🧩 Node Interface

A node graph can hold the whole solver setup in place of the sidebar panels.
Everything the panels set, a node sets. A value can also come from a formula
and differ per object, per frame or per vertex.

```{figure} ../images/workflow/node_editor.png
:alt: The Contact Solver Nodes editor showing the graph of the noodle example. Objects and Material nodes feed a Dynamics Group node. That node, Scene Settings and an Invisible Sphere feed the Solver Output node. The Solver sidebar tab shows Graph from Scene, Objects from Selection, Check, Apply, Auto Apply and Run Actions
:width: 900px

The graph of the **Noodles into a bowl** example.
```

## First Graph

Open an editor area as **Contact Solver Nodes** and click **New**. <!-- [feature] prop:SceneNodes.tree -->

**Add Starter Nodes**, in the header of an empty graph, puts the selected objects <!-- [feature] op:ppf_nodes.add_starter -->
in a wired first setup. Then click **Apply**. To build it by hand instead:

1. Add an **Objects** node. **Objects from Selection** in the sidebar makes one from the selection. <!-- [feature] op:ppf_nodes.use_selected -->
   On the node, **Add Selected** adds rows. <!-- [feature] op:ppf_nodes.add_objects -->
   With nothing selected it reads *Select a mesh or curve object first*. <!-- [feature] msg:NODES_OT_UseSelected.select_a_mesh_or_curve_object -->
2. Add a **Material** node and pick its type.
3. Wire both into a **Dynamics Group** node, and that into **Solver Output**.
4. Click **Apply**, in the header or in the **Solver** sidebar tab under **Contact Solver Setup**. <!-- [feature] op:ppf_nodes.apply --> <!-- [feature] panel:NODES_PT_ppf_setup -->

Then **Transfer** and **Run** as usual, or [from the graph](#actions).

### From an Existing Scene

To start from what a scene already holds, click **Graph from Scene**. <!-- [feature] op:ppf_nodes.graph_from_scene -->

- Anything it cannot describe is listed after *Not in the graph:*. <!-- [feature] msg:NODES_OT_FromScene.not_in_the_graph -->
- Some things the scene holds are used by nothing, such as a pin of a `STATIC` group or a weight map that is off. They get no node, are listed, and stay in the scene.
- A pin's vertex keyframes and a captured deformation get no node either and are listed. **Clear All** deletes them, so record them again after it.
- An animated setting becomes a **Keyframes** node. Straight lines join its keys, so a curve becomes many keys. Applying an edit of the node replaces the curve.
- The graph is named after the scene. Each node is headed with what it holds, and alike materials share one node.
- A scene has one managing graph. Pressing the button again hands the scene to the new one and says so. <!-- [feature] msg:NODES_OT_FromScene.now_manages_this_scene_instead_of -->

### Examples and the Add Menu

The [Examples panel](../getting_started/tour.md#examples) can also populate
any example with a graph: set **Setup** to **Node Graph**.

Nodes are in the **Add** menu, by category. The [Node Reference](node_reference.md)
lists every one.

```{figure} ../images/workflow/node_add_menu.png
:alt: The Add menu of the node editor, listing one submenu per node category, then Map Recipes, Force Recipes, Common Actions and All Actions
:width: 260px

The **Add** menu.
```

## Settings on a Node

A node shows only the settings you give it. A setting it does not show keeps
what the scene holds.

### Adding and Removing

- **Add Setting** puts one on the node. <!-- [feature] op:ppf_nodes.add_setting --> <!-- [feature] prop:NODES_OT_AddSetting.setting -->
- **Remove Setting** takes it off. <!-- [feature] op:ppf_nodes.remove_setting -->
- Inputs carry the panel's labels and units. Hover one to read what it does.
- Adding a setting behind a checkbox, such as **Strain Limit**, adds the checkbox, on.
- Taking a **Material** or **Merge Objects** setting off resets what **Apply** wrote to its default.
- A value padlocked in the panel is not overwritten. **Check** says so.

### Material Types

- On a **Material**, an added setting starts from the preset or base wired in.
- An empty **Material** takes the type of the first group you wire it to, and follows that group's type.
- Changing a material's type removes the settings the new type lacks. The node names them.
- Changing a group from **ROD** puts a rod's contact distances and bend back to the new type's defaults.

### Particular Settings

| Setting | What it does |
| --- | --- |
| **Pull Strength** and **Release After**, on a **Pin** | turn their checkbox on |
| **Lock Material Values** | takes setting names as labeled, such as `Friction, Young's Modulus` |
| **Where**, on pins and object settings | limits the node to some of the group's objects |
| **Snap**, on **Merge Objects** | moves A to B and builds the stitch when the pair has none |

## Values That Vary

Wire any value node into a setting. What it depends on decides what Apply
writes:

| It depends on | Nodes | Apply writes |
| --- | --- | --- |
| the object | **Object Info**, **Object Property**, **Random Value** | one group per distinct value |
| the frame | **Time**, **Keyframes** | keyframes |
| the vertex | the **Maps** nodes, such as **Image Texture** and **Distance to Object** | a [weight map](#weight-maps-from-nodes), or a pin's vertices |

**Expression** takes a formula over the same inputs. A name of your own in it,
such as `amp`, becomes an input of the node. For example:

- `0.1 + 0.05 * index`: a value per object.
- `where(frame < 60, 0.0, 0.5)`: a value that switches at frame 60.
- `z > 0.9`: true at the vertices above 0.9 m. Wired into a **Pin** node's
  selection, it pins them.

```{figure} ../images/workflow/node_varies.png
:alt: An Expression node with 0.1 + 0.3 * index wired into the Friction input of a Material node, which feeds a Dynamics Group of two objects
:width: 900px

Each object gets its own friction, so the group splits in two.
```

```{figure} ../images/workflow/node_pin.png
:alt: An Expression node with v > 0.9 wired into the Selection of a Pin node, with a Spin pin operation, feeding a Dynamics Group
:width: 779px

Pin the top of each object and spin it.
```

A setting that cannot vary that way is refused, and the message names the node.

(weight-maps-from-nodes)=
## Weight Maps

A setting drawn with a **diamond** takes a different value at each vertex.

1. Click the texture icon, **Add Map Recipe**, and pick a recipe. Its nodes come <!-- [feature] op:ppf_nodes.add_recipe --> <!-- [feature] prop:NODES_OT_AddRecipe.recipe -->
   wired in and start from the setting's own value.
2. Click the eye, **Show Map**, to color the objects by the setting. A bar shows the <!-- [feature] op:ppf_nodes.show_map -->
   scale.
3. Click **Apply**. It writes the weight map to the meshes and the group.

```{figure} ../images/workflow/node_maps.png
:alt: On the left, the graph of the weight maps example, with map nodes wired into the diamond Bend input of four Material nodes. On the right, the 3D View with four cloths colored by bending stiffness. One is a gradient, one a checker, one has a red border and one is red in the middle, with a color bar from 1 to 20000
:width: 900px

The **Weight maps from nodes** example, from the [Examples panel](../getting_started/tour.md#examples), with **Bend** shown.
```

### What Show Map Draws

The colors follow each edit, before anything is applied. They are drawn where the 3D View shows the object.

| Source | When it is read or redrawn |
| --- | --- |
| A painted vertex group or an edited mesh | redrawn as you paint or edit |
| A UV, image or attribute map | read again when you leave Edit Mode |
| A map over time | follows the scene's frame, at its nearest sample |
| Positions and distances | read as the solver starts, at the starting frame, with armatures and shape keys applied |

If a read object moves over time:

- **Check**, **Show Map** and **Auto Apply** ask you to go to the starting frame first. They never move the timeline.
- **Apply** and **Run Actions** visit it and come back, as Transfer does.

An error elsewhere in the graph is reported as *The map may miss objects:*. <!-- [feature] msg:NODES_OT_ShowMap.the_map_may_miss_objects -->

### Recipes

| Recipe | The map follows |
| --- | --- |
| **Gradient by Height** | the height in the object |
| **Painted Weights** | a vertex group you painted |
| **Image** | an image over the UV map |
| **Noise Patches** | smooth random patches |
| **Hem** | the distance to the open edge |
| **Near an Object** | the distance to another object |
| **A Map per Object** | one map for some objects and another for the rest |
| **Sweep over Time** | a band that moves with the frame |

### Settings That Take a Map

These settings take a map:

| Setting | Shell | Solid | Rod |
| --- | --- | --- | --- |
| Young's modulus, friction, deformation damping | yes | yes | yes |
| Bend stiffness, bending damping, bend plasticity, bend recovery, strain limit | yes | | yes |
| Plasticity | yes | yes | |
| Bend warp and weft, stretch scale warp and weft | yes | | |
| Shear ratio, shear limit, bend friction, fold share | yes | | |

### Using Maps

- A **Pin** node set to **Selection** takes the same recipes. It pins the upper half of the map.
- Combine maps with **Math**, **Map Range** or **Expression**, such as `max(a, b)`.
- One material can serve many objects. Each gets its own weights.
- A setting behind a checkbox, such as plasticity, needs the checkbox on. A recipe turns it on.
- **Check** warns when a vertex group is missing, or a map is the same at every vertex.
- **Painted Weights** starts from the active object's active vertex group.
- **Map Recipes** in the **Add** menu adds a recipe without wiring it.

## Scene Nodes

Colliders, forces over time and checkpoints are nodes wired into **Scene**.

```{figure} ../images/workflow/node_scene.png
:alt: Invisible Wall, Invisible Sphere, Wind Dynamic Parameter driven by Keyframes and Save Checkpoints nodes wired into the Scene input of Solver Output
:width: 545px
```

(forces-from-nodes)=
## Forces from Nodes

A graph can hold a force that depends on place and time.

1. Pick one from **Add > Force Recipes** (**Add Force Recipe**): **Tornado**, **Gust Front** or **Fan**. <!-- [feature] op:ppf_nodes.add_force --> <!-- [feature] prop:NODES_OT_AddForce.recipe -->
   Or wire [force nodes](node_reference.md#force-nodes) and math into a **Force Script**.
2. Click **Apply**. It writes the force as a [script](params/force_fields.md#script), in a text of its own.
3. Turn on **Visualize** in the [Force Fields](params/force_fields.md) box to see it as arrows.

```{figure} ../images/workflow/node_force.png
:alt: Field Position, Field Time and Field Noise nodes feeding an Expression that makes a gust front, wired through Combine XYZ into a Force Script node and Solver Output
:width: 900px

The **Gust Front** recipe.
```

### How a Force Script Behaves

- The solver works the force out at every vertex as the solve goes. Everything else is worked out on **Apply**.
- It pushes at an acceleration, whatever the mass. It is not air, so the way a cloth faces does not matter.
  For wind with drag, use a **Wind** [field object](params/force_fields.md).
- Several **Force Script** nodes add up.

### What a Force Can Read

- A force cannot read an object or a mesh. Use **Field Position**, and **Object Transform** for a named object.
- **Time**, **Keyframes**, `frame` and `seconds` work in a force, so its strength can be keyed.
- A formula reads `x`, `y` and `z` here only as **Variables** wired to **Field Position**.
- A formula has no `noise` or `rand` here. Use **Field Noise**.

### Keeping and Limiting

- A script you wrote yourself is kept. It is chosen again once the force is gone.
- To limit the force to some groups, add a **Force Field Target** with the source `SCRIPT`.

## Check and Apply

### Check

**Check** lists what Apply would change and writes nothing. It ends with, for <!-- [feature] op:ppf_nodes.check -->
example, *3 changes to apply*. <!-- [feature] msg:NODES_OT_Check.changes_to_apply -->

| **Check** finds | Result |
| --- | --- |
| A node that does not reach **Solver Output** | warns, as the node does nothing |
| A **Velocity** with no speed | warns, as it sets the object at rest |
| A collision window that does not end after it starts | refuses |
| A setting its group or object does not take, such as a **Rigid Hinge** on a SHELL group | refuses, and **Apply** then writes nothing |

- A node with an error shows it in red. A warning has an info icon.
- In the sidebar, the magnifier beside a message shows its node, **Show Node**. <!-- [feature] op:ppf_nodes.show_node -->
- An edit clears the messages of the last **Check**.

### Apply

- **Apply** writes only what differs. Applying twice changes nothing.
- When **Apply** stops partway, its message lists what it had written.
- **Apply** lists a change of server type, host, command or solver path, and asks first. <!-- [feature] prop:NODES_OT_Apply.shown --> <!-- [feature] prop:NODES_OT_Apply.asks --> <!-- [feature] prop:NODES_OT_Apply.said -->
  If that change, or what Apply deletes or replaces, differs by the time you confirm,
  it reads *press Apply again*. <!-- [feature] msg:NODES_OT_Apply.what_apply_would_do_is_not -->
- A graph needs exactly one **Solver Output**.
- One graph sets a scene. Applying another asks first, because it replaces that setup.
- A panel edit of a setting the graph gives is put back by the next Apply.
- A velocity keyframe, static operation, pin operation or collision window added
  by hand stays, and Apply says so. A pin whose node is deleted stays while it
  holds an operation added by hand.
- A group made by hand is left alone. A graph that names one of its objects is refused.

### Auto Apply

**Auto Apply** applies after each edit. <!-- [feature] prop:SolverNodeTree.auto_apply -->

- It waits for **Apply** when an edit would delete a fetched animation.
- It also waits when one would change where the solver runs.
- While a read object moves over time, it applies once you go to the starting frame.
- Undo and redo apply nothing. The next edit applies.

### Scene Settings Left Out

A scene setting an Apply wrote goes back to what it held before once the graph leaves it out. This covers an unset input, a removed or muted **Scene Settings** node and a removed **Dynamic Parameter**, so a wind stops with its node. **Check** lists it first as *restore scene settings*.

- A setting the graph never wrote keeps its value.
- A setting you changed since keeps your value, and **Apply** says so.
- A file saved by an earlier version holds no record of what was replaced, so nothing is restored there.

### Undo

- One undo takes back one Apply.
- With **Auto Apply**, one edit takes two undos: the Apply, then the edit.

### Muted Nodes

| Muted node | Effect |
| --- | --- |
| Group, pin or setting node | left out |
| Value node | passes on a linked input of its output's kind. With none, the setting keeps its own value |
| Padlock node | passes its material on |
| Material node | passes its **Base** on |
| **Solver Output** | the graph is not applied or run, and **Check** says so |

### Renaming and Deleting

- Renaming a group node, or making it anew over the same objects, keeps the scene's group.
- Renaming an object keeps what Apply wrote for it. Pickers follow the rename.
- Removing a pin or map node removes, on the next Apply, the vertex group or weights Apply made for it. A vertex group you painted since stays.
- A deleted object that only nodes name leaves the file, so a new object can take its name.
- **Subgraph** nodes follow a graph renamed in the header or the Outliner.
- Deleting an object a graph names marks the graph as edited. **Check** names what is missing.

### Large Scenes

On a large scene, **Check**, **Apply** and **Graph from Scene** take a while. The
status bar then shows the progress, such as *Apply: 40% (Esc to cancel)*.

- Until it ends, you can move the view. Other input is ignored, and an MCP tool that edits the scene is refused.
- A playing timeline stops, and starts again at the end.
- **Esc** or a right-click cancels. A canceled **Apply** keeps what it had written, and one undo takes it back. A canceled **Graph from Scene** leaves no graph.
- An undo, a redo or a file load also ends it.

### Graph Status

The header and the sidebar say where the graph stands:

| Status | Means |
| --- | --- |
| **Not applied to this scene yet** | press **Apply** |
| **Applied** | the scene has what the graph says |
| **Edited since Apply** | press **Apply** to write the edits |
| **This scene is set by** another graph | **Apply** replaces its setup |
| **This scene's graph** | the graph set it; press **Check** to see what differs, such as after opening a file |
| **Errors** | **Apply** is refused until they are fixed |
| **Auto Apply starts after you press Apply** | press **Apply** once |
| **Auto Apply waits** | an edit would delete a fetched animation or change where the solver runs, or go to the starting frame |

(detach-graph)=
## Panels and the Graph

While a graph sets a scene, the **Scene Configuration**, **Dynamics Groups** and
**Snap and Merge** panels say so. **Detach Graph** releases the scene. <!-- [feature] op:ppf_nodes.detach -->
With a **Connection** node, **Backend Communicator** says so too.
Groups and settings stay. A later **Apply** refuses objects in those groups, and colliders of the same name.
**Graph from Scene** makes a graph of the scene again. A deleted graph leaves the same state.

```{figure} ../images/workflow/node_check.png
:alt: The node editor after Check: the Solver sidebar tab lists the group to create, the objects to add and the material to set
:width: 900px

**Check** lists the changes in the sidebar.
```

```{figure} ../images/workflow/node_error.png
:alt: A Dynamics Group node showing in red that the material is for SOLID and the group is SHELL
:width: 816px

A node with an error says what is wrong.
```

## Reusing a Graph

1. In the graph to reuse, add **Graph Input** and **Graph Output** nodes. Set each one's **Name** and **Kind**.
2. In another graph, add a **Subgraph** node and pick the graph in **Graph**.
3. Wire its sockets. They carry those names.

- An input you neither wire nor set uses the **Value** of its **Graph Input**.
- The graph inside has no **Solver Output**. With one, **Check** finds two and refuses.
- So **Check** on that graph alone asks for one. Check the graph that uses it.
- A graph cannot use itself.
- Actions do not pass through a **Graph Output**.

(actions)=
## Actions

Action nodes run the add-on's functions in order, such as transfer, run, fetch
and bake. Wire them through **After** and **Then**, and the last one into
**Solver Output**.

- **Action** runs any [MCP tool](../integrations/mcp.md#exposed-tools) but the graph tools.
- **Apply Graph** applies this graph.
- **Wait** waits for the run to end, or for some seconds.

A list of names takes commas, or a JSON list. A group is named by its name or
UUID. **Check** refuses a value its tool would not take.

**Add > Common Actions** offers actions with the tool already chosen.
**Add > All Actions** offers every one-off operation of the add-on by name, grouped
by kind, from mesh cleaning to tailoring and export. Inputs a tool requires are on
the node; **Add Setting** adds the others.
An input that picks an object takes one that exists when the run starts, so a
step cannot name the object an earlier step makes.
Its **Transfer, Run, Fetch** (**Add Action Chain**) adds that chain, wired into **Solver Output**. <!-- [feature] op:ppf_nodes.add_actions --> <!-- [feature] prop:NODES_OT_AddActions.recipe --> <!-- [feature] recipe:transfer_run_fetch -->

```{figure} ../images/workflow/node_actions.png
:alt: A graph whose Action nodes transfer, run and fetch, wired into Solver Output, beside the Solver sidebar tab with Run Actions
:width: 900px

Transfer, run, then fetch.
```

**Run Actions** starts them. It is in the sidebar and on **Solver Output**. <!-- [feature] op:ppf_nodes.run_actions -->

- Each step waits for the work before it to end, so **Wait** is rarely needed.
- A step that stops work, or a **Wait** for seconds, starts at once.
- A step that edits the scene waits while you are dragging or drawing.
- Unapplied changes are applied before a step that transfers, updates, connects or starts the server.
- A failed step stops the rest, and so does deleting the graph.
- **Connect** while connected, and **Start Server** while the server runs, are already done. So a chain that starts with them runs again.

### What It Asks First

A graph can come with a file from someone else. So **Run Actions** lists some steps and waits for **Run**:

```{figure} ../images/workflow/node_review.png
:alt: The Run Actions dialog listing three steps to confirm, an Apply Graph that changes where the solver runs, a Python script and a Connect, each with its values
:width: 560px

Read every step, then press **Run**.
```

- steps that run code, a command or a program, with their text;
- steps that delete data;
- connection settings a graph changes, with the old and new values;
- **Connect** and **Start Server**, with the server type, host, command or path they use;
- a force script the graph writes or chooses, with its text;
- other steps that change the scene, files or the server;
- clearing a fetched animation, which **Run** would otherwise refuse.

Reading steps are not asked about. Neither are transfer, **Update Params**, run, resume, fetch, **Save and Quit** and disconnect.
If the graph or the scene changes meanwhile, it reads *press Run Actions again*. <!-- [feature] msg:NODES_OT_RunActions.the_graph_or_the_scene_changed -->
Long lines wrap. When a step does not fit, the dialog counts the hidden lines.
All of it is then in the text **Run Actions Review**. Read it before you press **Run**.
Read the nodes of a graph you did not make.

### While It Runs

The sidebar reads *Step 3 of 4: Fetch Animation*, and that node reads *Running*.
While a step waits, the line below says on what, such as *Simulation Running...*.
It ends as *Finished*, *Stopped* or *Failed*, with the number of steps.
After a failure, the sidebar shows the message and a **Show Node** button.

- **Stop Actions** starts no further step. What a step started, such as a run, goes on. <!-- [feature] op:ppf_nodes.stop_actions -->
- What each step's tool answered is listed under the run's state. Examples are the frames of List Checkpoint Frames and the defects of Scan Meshes. **Copy Results** puts the full replies on the clipboard as JSON. <!-- [feature] op:ppf_nodes.copy_results -->
- **Cancel Current** asks, then also ends the transfer, simulation, bake or capture under way. <!-- [feature] op:ppf_nodes.cancel_actions -->
  It cancels a connection or a server start too. It shows while actions run.
- Stopping the MCP server does not stop the steps.

(node-graphs-over-mcp)=
## Node Graphs over MCP

An agent can build and run the same graphs. A graph is JSON: `nodes`, each
with an `id`, `type`, `props` and `values`, and `links` such as
`["cloth.group", "Setup.groups"]`.

| Tool | Does |
| --- | --- |
| `list_node_types`, `get_node_type` | describe the nodes and their inputs | <!-- [feature] tool:list_node_types --> <!-- [feature] tool:get_node_type -->
| `list_node_graphs`, `get_node_graph` | read graphs | <!-- [feature] tool:list_node_graphs --> <!-- [feature] tool:get_node_graph -->
| `create_node_graph`, `delete_node_graph` | make or delete one | <!-- [feature] tool:create_node_graph --> <!-- [feature] tool:delete_node_graph -->
| `rename_node_graph` | rename one, and the **Subgraph** nodes that use it | <!-- [feature] tool:rename_node_graph -->
| `set_node_graph`, `edit_node_graph` | replace or edit one, all or nothing | <!-- [feature] tool:set_node_graph --> <!-- [feature] tool:edit_node_graph -->
| `list_map_recipes` | list the map recipes, which the `recipe` edit of `edit_node_graph` adds | <!-- [feature] tool:list_map_recipes -->
| `get_node_maps`, `show_node_map` | read a map's values, or show it in the 3D View | <!-- [feature] tool:get_node_maps --> <!-- [feature] tool:show_node_map -->
| `set_node_graph_auto_apply` | switch **Auto Apply** | <!-- [feature] tool:set_node_graph_auto_apply -->
| `node_graph_from_scene` | describe the scene's setup | <!-- [feature] tool:node_graph_from_scene -->
| `check_node_graph`, `apply_node_graph` | as **Check** and **Apply** | <!-- [feature] tool:check_node_graph --> <!-- [feature] tool:apply_node_graph -->
| `detach_node_graph` | as **Detach Graph** | <!-- [feature] tool:detach_node_graph -->
| `run_node_actions`, `stop_node_actions`, `get_node_actions_status` | run the actions and follow them | <!-- [feature] tool:run_node_actions --> <!-- [feature] tool:stop_node_actions --> <!-- [feature] tool:get_node_actions_status -->

`run_node_actions` asks nothing. It refuses before the first step where the dialog would clear or delete:

- With a fetched animation, add a `clear_local_animation` action before `run_simulation`. With none, the step is done already, so the same chain runs the first time and again.
- Where applying deletes something, apply the graph and allow that first.

To drive a setting by a map takes one edit. Here `Fabric` is a **Material** node:

```json
{"op": "recipe", "recipe": "hem", "to": "Fabric.bend", "low": 1.0, "high": 200.0}
```

`get_node_type` marks an input that takes a map with `per_vertex`.
It marks one you must give with `required`. Its `inputs` argument reads only some.

`edit_node_graph` replies with the nodes it `added`.
It also names what a change of `props` `dropped`.
Its `arrange` edit lays every node out again.
Its `place` edit does what a collider's **Cursor** and **Object** buttons do.
`set_node_graph` leaves a node without a `location` where it stands.

`get_node_maps` gives a map's values in pages, by `offset` and `limit`.

`populate_example` with `setup` set to `NODES` returns an example's graph to
start from.
