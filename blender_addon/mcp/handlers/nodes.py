# File: nodes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""MCP tools for the node interface: build, check, apply and run a graph.

A graph is plain JSON:

    {"nodes": [{"id": "cloth", "type": "material", "props": {...}, "values": {...}}],
     "links": [["cloth.material", "group.material"]]}
"""

from typing import Any, Optional

import bpy  # pyright: ignore

from ...core.limits import MAX_MAP_VALUES
from ...nodes.graph import GraphError, near
from ..decorators import MCPError, mcp_handler, refuse_unreadable_name
from ..tool_steps import run_steps_over_redraws
from ..undo_steps import mark_written

GRAPH_TOOLS = frozenset({
    "list_node_types", "get_node_type", "list_node_graphs", "get_node_graph", "create_node_graph",
    "delete_node_graph", "set_node_graph", "edit_node_graph", "check_node_graph", "apply_node_graph",
    "node_graph_from_scene", "run_node_actions", "stop_node_actions", "get_node_actions_status",
    "list_map_recipes", "get_node_maps", "show_node_map", "set_node_graph_auto_apply",
    "rename_node_graph", "detach_node_graph", "select_node_objects",
})


def _refuse_name(name: str) -> None:
    from ...nodes.tree import MAX_ID_BYTES

    refuse_unreadable_name("name", name)
    if len(name.encode()) > MAX_ID_BYTES:
        raise MCPError(f"name is longer than {MAX_ID_BYTES} bytes")


def _tree(name: str):
    from ...nodes.tree import find_tree, trees

    tree = find_tree(name)
    if tree is None:
        names = ", ".join(f"'{t.name}'" for t in trees())
        raise MCPError(f"There is no node graph named '{name}'{near(name, [t.name for t in trees()])}"
                       + (f"; the graphs are {names}" if names else ""))
    return tree


def _local_tree(name: str):
    """*name*'s graph, for a call that changes it."""
    tree = _tree(name)
    if tree.library is not None:
        raise MCPError(
            f"Node graph '{name}' is linked from {tree.library.filepath}: a change to it is not saved. "
            "Edit that file, or copy it with get_node_graph and create_node_graph")
    return tree


def _graph_call(work, *args, **kwargs):
    try:
        return work(*args, **kwargs)
    except GraphError as exc:
        raise MCPError(str(exc)) from None


def _socket_report(socket) -> dict:
    row = {"name": socket.name, "kind": socket.kind}
    if socket.default is not None:
        row["default"] = list(socket.default) if isinstance(socket.default, tuple) else socket.default
    for key in ("label", "minimum", "maximum", "unit", "description"):
        value = getattr(socket, key)
        if value not in (None, ""):
            row[key] = value
    if socket.choices:
        row["choices"] = list(socket.choices)
    if socket.labels:
        row["labels"] = list(socket.labels)  # Of the numbers 0, 1, ...
    if socket.names:
        row["list_of_names"] = True
    if socket.picks:
        row["names_datablock"] = socket.picks
    for key in ("optional", "multi", "animatable"):
        if getattr(socket, key):
            row[key] = True
    if socket.mappable:
        row["per_vertex"] = True
    return row


# [node] none: the node editor's own tool
# [feature] tool:list_node_types
@mcp_handler
def list_node_types():
    """List the node types of the node interface, by category.

    Start here to build a graph. Each row names the inputs and outputs at the default
    properties. get_node_type gives an input's kind, limits and choices.
    `actions` names, by menu, the tools the editor offers as an `action` node:
    set its `tool` property, and get_node_type("action", {"tool": ...}) gives its inputs.

    How a graph works:

    - The `output` node is the setup. Link groups to its `groups`, scene nodes to `scene`, actions to `actions`.
    - An input takes a value, or a link from another node.
    - A value may differ by object, by frame or by vertex, as its source nodes do.
      Per object it makes one group per distinct value, per frame keyframes, per vertex a weight map.
    - An optional input the graph does not set leaves that setting alone.
    """
    from ...nodes.catalog import ACTION_MENU, categories
    from ...nodes.facts import catalog

    known = catalog()

    def row(t):
        full = known.props(t.id, {})
        return {"type": t.id, "label": t.label, "description": t.description,
                "inputs": list(known.inputs(t.id, full)), "outputs": list(known.outputs(t.id, full))}

    return {"categories": {name: [row(t) for t in types] for name, types in categories(known).items()},
            "actions": {name: list(tools) for name, tools in ACTION_MENU}}


# [node] none: the node editor's own tool
# [feature] tool:get_node_type
@mcp_handler
def get_node_type(type: str, props: Optional[dict[str, Any]] = None, inputs: Optional[list[str]] = None):
    """Describe one node type: its properties, inputs and outputs.

    Inputs depend on the properties, such as a material's object_type or an action's tool.
    Pass the ones you will use.

    `animatable` marks an input that takes a value changing over frames.
    `per_vertex` marks one that takes a weight map: link it to a node that reads vertices.
    `multi` marks one that takes several links.
    `required` marks one you must give: left alone it holds 0 or "".

    Args:
        type: A type from list_node_types.
        props: Property values, as {name: value}. Omitted ones are at their default.
        inputs: Describe only these inputs, to keep the reply small. Omit for all.
    """
    from ...nodes.catalog import VALUE_KINDS
    from ...nodes.facts import catalog
    from ...nodes.graph import check_props, refuse_property

    if props is not None and not isinstance(props, dict):
        raise MCPError("props is an object, {name: value}")
    known = catalog()
    if type not in known.types:
        raise MCPError(f"There is no node type '{type}'{near(type, known.types)}; list_node_types names them")
    node_type = known.get(type)
    given = _graph_call(check_props, known, "", type, props or {})
    full = known.props(type, given)
    try:
        sockets = known.inputs(type, full)
        outputs = known.outputs(type, full)
    except KeyError as exc:
        raise MCPError(exc.args[0]) from None
    for name in inputs or ():
        if name not in sockets:
            _graph_call(refuse_property, known, "", type, name)
            raise MCPError(f"Node type {type} has no input '{name}'{near(name, sockets)}; it has {', '.join(sockets)}")

    def described(socket):
        row = _socket_report(socket)
        if not socket.optional and socket.default is None and socket.kind in VALUE_KINDS:
            row["required"] = True
        return row

    return {
        "type": type, "label": node_type.label, "description": node_type.description,
        "props": [{"name": p.name, "value": full[p.name], "default": p.default,
                   **({"choices": list(p.choices)} if p.choices else {}),
                   **({"description": p.description} if p.description else {})} for p in node_type.props],
        "inputs": [described(s) for name, s in sockets.items() if inputs is None or name in inputs],
        "outputs": [_socket_report(s) for s in outputs.values()],
    }


# [node] none: the node editor's own tool
# [feature] tool:list_node_graphs
@mcp_handler
def list_node_graphs():
    """List the node graphs of the file, and the one that manages the active scene."""
    from ...nodes.tree import scene_nodes, trees

    active = scene_nodes().tree
    return {
        "graphs": [{"name": t.name, "node_count": len(t.nodes), "auto_apply": t.auto_apply} for t in trees()],
        "scene_graph": active.name if active is not None else None,
    }


# [node] none: the node editor's own tool
# [feature] tool:get_node_graph
@mcp_handler
def get_node_graph(name: str):
    """Read a node graph as JSON, in the form set_node_graph takes.

    Args:
        name: Graph name from list_node_graphs.
    """
    from ...nodes.tree import read_graph

    tree = _tree(name)
    return {"name": tree.name, "graph": _graph_call(read_graph, tree)}


# [node] none: the node editor's own tool
# [feature] tool:create_node_graph
@mcp_handler
def create_node_graph(name: str, graph: Optional[dict[str, Any]] = None):
    """Create a node graph. Nothing in the scene changes until apply_node_graph.

    A link is ["node.output", "node.input"]. A graph that makes one cloth group::

        {"nodes": [{"id": "Shirt", "type": "objects", "values": {"names": "Shirt"}},
                   {"id": "Fabric", "type": "material", "values": {"friction": 0.3}},
                   {"id": "Cloth", "type": "group", "props": {"object_type": "SHELL"}},
                   {"id": "Setup", "type": "output"}],
         "links": [["Shirt.objects", "Cloth.objects"], ["Fabric.material", "Cloth.material"],
                   ["Cloth.group", "Setup.groups"]]}

    Args:
        name: Name of the new graph. Refused if one has it.
        graph: {"nodes": [...], "links": [...]}. Omit for a graph with only its output node.
    """
    from ...nodes.facts import catalog
    from ...nodes.graph import normalized
    from ...nodes.tree import TREE_ID, find_tree, write_graph

    _refuse_name(name)
    if name in bpy.data.node_groups:
        raise MCPError(f"A node graph named '{name}' exists; set_node_graph replaces it" if find_tree(name)
                       else f"A node group of another kind is named '{name}'")
    doc = _graph_call(normalized, catalog(), graph or {"nodes": [{"id": "Setup", "type": "output"}], "links": []})
    tree = bpy.data.node_groups.new(name, TREE_ID)
    tree.use_fake_user = True
    try:
        _graph_call(write_graph, tree, doc)
    except Exception:
        bpy.data.node_groups.remove(tree)
        raise
    return {"message": f"Created node graph '{tree.name}'", "name": tree.name, "node_count": len(doc["nodes"])}


# [node] none: the node editor's own tool
# [feature] tool:delete_node_graph
@mcp_handler
def delete_node_graph(name: str):
    """Delete a node graph. The groups and settings it applied stay in the scene, edited from the panels.

    `subgraph_users` in the reply names graphs whose Subgraph nodes named it. They no longer check.

    Args:
        name: Graph name from list_node_graphs.
    """
    from ...nodes import map_view
    from ...nodes.editor import checked
    from ...nodes.tree import bind_subgraphs, reports, subgraph_users, writing

    tree = _local_tree(name)
    with writing():
        bind_subgraphs()  # A rename by hand since the last follow is taken first.
    users = subgraph_users(tree)
    for scene in bpy.data.scenes:
        store = scene.zozo_contact_solver_nodes
        if store.tree == tree:
            store.record = "{}"
    if map_view.shown.get("tree") == tree.session_uid:
        map_view.hide()
    reports.pop(tree.session_uid, None)
    checked.pop(tree.session_uid, None)
    bpy.data.node_groups.remove(tree)
    return {"message": f"Deleted node graph '{name}'", **({"subgraph_users": users} if users else {})}


# [node] none: the node editor's own tool
# [feature] tool:rename_node_graph
@mcp_handler
def rename_node_graph(name: str, new_name: str):
    """Rename a node graph, as its name field in the node editor does.

    Subgraph nodes that use it follow. `subgraph_users` names the graphs changed so.

    Args:
        name: Graph name from list_node_graphs.
        new_name: The new name. Refused if another node group has it.
    """
    from ...nodes.tree import rename_tree

    tree = _local_tree(name)
    _refuse_name(new_name)
    if new_name != tree.name and new_name in bpy.data.node_groups:
        raise MCPError(f"A node group named '{new_name}' exists")
    users = rename_tree(tree, new_name)
    return {"message": f"Renamed node graph '{name}' to '{tree.name}'", "name": tree.name,
            "subgraph_users": users}


def _write(tree, doc):
    from ...nodes.facts import catalog
    from ...nodes.graph import normalized
    from ...nodes.tree import raw_graph, read_graph, refresh_users, write_graph

    doc = _graph_call(normalized, catalog(), doc)
    before = raw_graph(tree)
    try:
        _graph_call(write_graph, tree, doc)
    except Exception:
        write_graph(tree, before)
        raise
    refresh_users(tree)
    return _graph_call(read_graph, tree)


# [node] none: the node editor's own tool
# [feature] tool:set_node_graph
@mcp_handler
def set_node_graph(name: str, graph: dict[str, Any]):
    """Replace a node graph's nodes and links. All or nothing.

    Nodes keep their identity by id, and one given no location stays where it is.
    The scene changes only at apply_node_graph.

    Args:
        name: Graph name from list_node_graphs.
        graph: {"nodes": [{"id", "type", "props", "values", "location", "label", "mute"}],
            "links": [["node.output", "node.input"]]}. Only id and type are required.
    """
    from ...nodes.tree import raw_graph

    tree = _local_tree(name)
    rows = graph.get("nodes") if isinstance(graph, dict) else None
    if isinstance(rows, list):
        held = {n["id"]: n["location"] for n in raw_graph(tree)["nodes"]}
        graph = {**graph, "nodes": [
            {**row, "location": held[row["id"]]}
            if isinstance(row, dict) and row.get("location") is None
            and isinstance(row.get("id"), str) and row["id"] in held else row for row in rows]}
    doc = _write(tree, graph)
    return {"message": f"Set node graph '{name}'", "node_count": len(doc["nodes"]), "link_count": len(doc["links"])}


# [node] none: the node editor's own tool
# [feature] tool:edit_node_graph
@mcp_handler
def edit_node_graph(name: str, edits: list[dict[str, Any]]):
    """Edit a node graph with a list of changes, in order. All or nothing.

    Each edit has an `op`:

    - add: `node` ({"id", "type", "props", "values", "location"}).
    - remove: `id`. Its links go too.
    - set: `id`, with any of `props`, `values`, `label`, `location`, `mute`. Merged into the node.
      A null value takes that input's own value away. New `props` can take inputs away:
      `dropped` in the reply names the values and links that went with them.
    - rename: `id`, `to`.
    - link: `from` ("node.output"), `to` ("node.input"). An input that takes one link drops the link it had.
    - unlink: `to`, and `from` to drop only that link.
    - recipe: `recipe` (from list_map_recipes), `to` (a `per_vertex` input). Adds the nodes of a weight map
      and wires them in, with the setting's checkbox on. `low` and `high` are the map's ends. Omitted, they start from the input's value.
      With `location` ([x, y]) and no `to`, a map is added unwired.
      A recipe of `forces` takes only `recipe`, and goes into Solver Output.
    - place: `id` (an Invisible Wall or Invisible Sphere node), `from`. Does what the node's
      Cursor and Object buttons do. `from` is "cursor" (the 3D cursor), or "object" with `object`,
      a name in the scene. Sets the position, a wall's normal and, from an object with a size, a sphere's radius.
      A linked input stays as wired and `left_as_wired` names it.
    - arrange: lay every node out again by its links. End edits that added nodes one call
      at a time with it. It moves the nodes an artist placed too.

    `added` in the reply names the new nodes, such as those of a recipe.

    The scene changes only at apply_node_graph.

    Args:
        name: Graph name from list_node_graphs.
        edits: The changes.
    """
    from ...nodes.facts import catalog
    from ...nodes.graph import edited
    from ...nodes.tree import read_graph

    tree = _local_tree(name)
    report: dict = {}
    doc = _graph_call(edited, catalog(), _graph_call(read_graph, tree), edits, report, _placed)
    doc = _write(tree, doc)
    return {"message": f"Made {len(edits)} edits to '{name}'", "node_count": len(doc["nodes"]),
            "link_count": len(doc["links"]), **{k: v for k, v in report.items() if v}}


def _placed(source, name) -> dict:
    """The values of a ``place`` edit, as the node's Cursor or Object button reads them."""
    from ...nodes.widgets import placement

    if source == "cursor" and name is None:
        return placement(bpy.context.scene, None)
    if source != "object" or not isinstance(name, str):
        raise MCPError('place takes from "cursor" alone, or from "object" with object, a name in the scene')
    obj = bpy.context.scene.objects.get(name)
    if obj is None:
        raise MCPError(f"the scene has no object '{name}'")
    return placement(bpy.context.scene, obj)


# [node] none: the node editor's own tool
# [feature] tool:set_node_graph_auto_apply
@mcp_handler
def set_node_graph_auto_apply(name: str, enabled: bool):
    """Turn a node graph's Auto Apply on or off, as the editor's checkbox does.

    While on, each edit of the scene's graph, or of a graph it uses, is applied shortly after it.
    An edit that would delete a fetched animation, or change where the solver runs or what it runs, is held.
    apply_node_graph applies at once and reports what it did.

    Args:
        name: Graph name from list_node_graphs.
        enabled: Whether edits apply by themselves.
    """
    tree = _local_tree(name)
    tree.auto_apply = enabled
    return {"message": f"Auto Apply of '{name}' is {'on' if enabled else 'off'}"}


# [node] none: the node editor's own tool
# [feature] tool:check_node_graph
@mcp_handler
def check_node_graph(name: str):
    """Evaluate a node graph and list what apply_node_graph would change. Writes nothing.

    - `errors`: each names its `node` and `socket`. Apply is refused while there are any.
    - `changes`: each step in order. `loses` names a fetched animation the step deletes.
    - `connection`: each connection setting Apply gives another value, with `from` and `to`.
      These say where the solver is and what it runs. Check them in a graph you did not write.
    - `groups`: the groups the graph makes, with their objects and evaluated materials.
    - `lists`: the objects each find, filter, combine and collection node gives, by node id, as the node shows.

    Args:
        name: Graph name from list_node_graphs.
    """
    from ...nodes.service import check_steps

    tree = _tree(name)
    return (yield from run_steps_over_redraws("Check", lambda job, seconds: check_steps(tree, job=job, seconds=seconds)))


# [node] none: the node editor's own tool
# [feature] tool:apply_node_graph
@mcp_handler
def apply_node_graph(name: str, allow_cache_loss: bool = False):
    """Write a node graph's setup to the active scene.

    Only what differs is written, so a second call changes nothing.
    Groups, colliders and merge pairs the graph made before and no longer has are removed.
    A scene setting it wrote and no longer names goes back to what it was, unless changed since.
    Groups made elsewhere are left alone, and an object in one of them is refused.
    If a step is refused, the steps before it stay. Call again after fixing it.

    Args:
        name: Graph name from list_node_graphs.
        allow_cache_loss: Allow steps that delete a fetched animation. Without it they are refused, and named.
    """
    from ...nodes.service import apply_steps, check_steps

    tree = _tree(name)

    def work(job, seconds):
        low = 0.0
        if not allow_cache_loss:
            low = 0.2
            loses = (yield from check_steps(tree, visit=True, job=job, seconds=seconds, span=(0.0, low)))["loses"]
            if loses:
                raise MCPError(f"Applying '{name}' deletes {'; '.join(loses)}. Pass allow_cache_loss to go on")

        def on_write():
            mark_written()
            if job is not None:
                job.wrote = True
        return (yield from apply_steps(tree, on_write=on_write, job=job, seconds=seconds, span=(low, 1.0)))

    try:
        return (yield from run_steps_over_redraws("Apply", work))
    except GraphError as exc:
        raise MCPError(str(exc)) from None


# [node] none: the node editor's own tool
# [feature] tool:detach_node_graph
@mcp_handler
def detach_node_graph():
    """Stop the node graph setting the active scene, as the panels' Detach Graph button does.

    Groups and settings stay, edited from the panels. The graph is kept. A later apply_node_graph
    refuses objects in those groups; node_graph_from_scene describes them again.
    """
    from ...nodes.editor import detach
    from ...nodes.tree import scene_nodes

    holder = scene_nodes().tree
    if holder is None:
        return {"message": "No node graph sets this scene"}
    name = holder.name
    detach(bpy.context.scene)
    mark_written()
    return {"message": f"Detached node graph '{name}'"}


# [node] none: the node editor's own tool
# [feature] tool:select_node_objects
@mcp_handler
def select_node_objects(name: str, node: str):
    """Select in the viewport the objects a node gives, as the node's Select button does. The first becomes the active object.

    A node of a list, such as find_objects, gives the objects it finds now.

    Args:
        name: Graph name from list_node_graphs.
        node: Id of a node that lists objects, such as an objects node.
    """
    from ...nodes.editor import NODES_OT_SelectObjects

    tree = _tree(name)
    found = tree.nodes.get(node)
    if found is None:
        raise MCPError(f"there is no node '{node}'{near(node, list(tree.nodes.keys()))}")

    refusals: list = []

    class Said:
        def report(self, _level, message):
            refusals.append(str(message))

    result = NODES_OT_SelectObjects.select(Said(), bpy.context, tree, found, -1)
    if "FINISHED" not in result:
        raise MCPError(" ".join(refusals))
    return {"objects": [o.name for o in bpy.context.view_layer.objects if o.select_get()]}


# [node] none: the node editor's own tool
# [feature] tool:list_map_recipes
@mcp_handler
def list_map_recipes():
    """List ready-made weight maps: gradient, painted, image, noise, hem, near an object, per object, over time.

    The `recipe` edit of edit_node_graph adds one, wired into a `per_vertex` input.
    Change its nodes' values to suit, then read the outcome with get_node_maps.

    `forces` lists ready-made forces: tornado, gust and fan. Each ends in a Force Script node.
    apply_node_graph writes the force as a script, which get_force_field_settings returns.

    `actions` lists ready-made chains of Action nodes, which go into Solver Output by themselves.
    """
    from ...nodes.recipes import ACTION_RECIPES, FORCE_RECIPES, RECIPES, expanded

    def rows(recipes):
        return [{"recipe": r.id, "label": r.label, "description": r.description,
                 "nodes": expanded(r, (), 1.0, 10.0)[0]} for r in recipes]

    return {"recipes": rows(RECIPES), "forces": rows(FORCE_RECIPES), "actions": rows(ACTION_RECIPES)}


# [node] none: the node editor's own tool
# [feature] tool:get_node_maps
@mcp_handler
def get_node_maps(name: str, node: str = "", socket: str = "", include_values: bool = False,
                  offset: int = 0, limit: int = 1000):
    """Read the per-vertex values a node graph gives, before or after apply_node_graph. Writes nothing.

    One row per material setting that differs by vertex, and per pin selection (1 where it pins).
    `low` and `high` are over all the row's objects. `frames` above 1 is a map that changes over time,
    given here at its first frame.
    What is wrong elsewhere in the graph is in `errors`, and the maps it leaves whole are still given.

    Args:
        name: Graph name from list_node_graphs.
        node: Only this node's inputs.
        socket: Only this input.
        include_values: Also give the values at the vertices, in vertex order.
        offset: The first vertex of `values`.
        limit: The most values per object and map, 1 to 10000. `next_offset` says where the rest starts.
    """
    from ...nodes.service import vertex_maps

    if offset < 0:
        raise MCPError(f"offset is 0 or more, got {offset}")
    if not 1 <= limit <= MAX_MAP_VALUES:
        raise MCPError(f"limit is 1 to {MAX_MAP_VALUES}, got {limit}")
    tree = _tree(name)
    if node and node not in [n.name for n in tree.nodes if getattr(n, "type_id", "")]:
        raise MCPError(f"Graph '{name}' has no node '{node}'{near(node, [n.name for n in tree.nodes])}")
    if socket and not any(s.identifier == socket for n in tree.nodes for s in n.inputs):
        inputs = [s.identifier for n in tree.nodes for s in n.inputs]
        raise MCPError(f"No node of '{name}' has an input '{socket}'{near(socket, inputs)}; "
                       "a map is on an input get_node_type marks per_vertex")
    seen: list = []
    rows = _graph_call(vertex_maps, tree, node, socket, seen=seen)
    wrong = {k: rows_ for k in ("errors", "warnings") if seen and (rows_ := getattr(seen[0], k))}

    def shown(values) -> dict:
        if not include_values:
            return {}
        end = offset + limit
        return {"values": values[offset:end].tolist(), **({"next_offset": end} if end < len(values) else {})}

    return {**wrong, "maps": [{
        **{k: v for k, v in row.items() if k not in ("values", "title", "samples")},
        "objects": [{"object_name": obj, "vertex_count": len(v), "minimum": float(v.min()), "maximum": float(v.max()),
                     "mean": float(v.mean()), **shown(v)}
                    for obj, v in row["values"].items() if len(v)]} for row in rows]}


# [node] none: the node editor's own tool
# [feature] tool:show_node_map
@mcp_handler
def show_node_map(name: str, socket: str = "", node: str = ""):
    """Color the objects in the 3D View by a setting's value at each vertex, with a legend. Without a socket it hides it.

    Args:
        name: Graph name from list_node_graphs.
        socket: The setting, such as bend, or selection for the pins.
        node: Only the values this node gives. Omitted, every object the graph maps the setting on, on one scale.
    """
    from ...nodes import map_view

    tree = _tree(name)
    if not socket:
        map_view.hide()
        return {"message": "No map is shown"}
    return {"message": f"Showing {socket}", **_graph_call(map_view.show, tree, socket, node)}


# [node] none: the node editor's own tool
# [feature] tool:node_graph_from_scene
@mcp_handler
def node_graph_from_scene(name: str):
    """Create a node graph from the setup the active scene has now.

    The graph then manages the groups, colliders and settings it describes, and applying it changes nothing.
    `not_in_graph` lists what it could not describe. That stays in the scene, edited from the panels.

    Args:
        name: Name of the new graph. Refused if one has it.
    """
    from ...nodes.scene_graph import graph_from_scene_steps

    _refuse_name(name)
    if name in bpy.data.node_groups:
        raise MCPError(f"A node graph named '{name}' exists")

    def work(job, seconds):
        made = yield from graph_from_scene_steps(name, job=job, seconds=seconds)
        if job is not None:
            job.wrote = True
        return made

    try:
        tree, left = yield from run_steps_over_redraws("Graph from Scene", work)
    except GraphError as exc:
        raise MCPError(str(exc)) from None
    return {"message": f"Created node graph '{tree.name}'", "name": tree.name,
            "node_count": len(tree.nodes), "not_in_graph": left}


# [node] none: the node editor's own tool
# [feature] tool:run_node_actions
@mcp_handler
def run_node_actions(name: str):
    """Run a node graph's action nodes in order, such as apply, transfer, run and fetch.

    Returns at once. get_node_actions_status reports each step.
    A step starts when the work before it has ended, and the first failure ends the run.

    When the chain sends the scene before any Apply Graph step, and the graph has unapplied changes, an
    apply step is added first. It is refused when a fetched animation would be deleted, and when one
    would refuse run_simulation without a clear_local_animation step before it.

    Args:
        name: Graph name from list_node_graphs.
    """
    from ...nodes.actions import start

    return _graph_call(start, _tree(name))


# [node] none: the node editor's own tool
# [feature] tool:stop_node_actions
@mcp_handler
def stop_node_actions():
    """Start no further action of the running graph. Work already started goes on."""
    from ...nodes.actions import stop

    return _graph_call(stop)


# [node] none: the node editor's own tool
# [feature] tool:get_node_actions_status
@mcp_handler
def get_node_actions_status():
    """Report the latest run_node_actions.

    `state` is RUNNING, FINISHED, FAILED, STOPPED, or NONE before the first.
    `done` holds each finished step's result.
    """
    from ...nodes.actions import status

    return status()
