# File: nozzle.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The air nozzle's speed handle and the Air Emitter nodes. Apply writes a node's
# speed over the emitter's, so a drag has to move the node with it.

import bpy  # pyright: ignore
from bpy.props import StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core import selection
from ..core.availability import refuse_when_unavailable
from ..i18n.text import iface_
from ..models import fluid_sims as model
from ..models import nozzle
from ..models.enum_props import EnumProperty
from ..models.groups import get_addon_data
from . import tree as nodes
from .evaluate import Context, Evaluator
from .facts import catalog
from .graph import GraphError, shown_node
from .world import World


def _read(tree):
    """*tree* as Apply reads it: through reroutes, subgraphs, switches, muted
    nodes and wired names. Raises GraphError where it is no graph to apply."""
    return Evaluator(catalog(), nodes.read_graph(tree), World(bpy.context.scene), nodes.library)


def _sims(ev):
    return [i for i, row in ev.view.nodes.items() if row["type"] == "fluid_sim" and not row.get("mute")]


def _speed_nodes(held, obj_name: str, sim_name: str):
    """``(node, follows)`` for each Air Emitter node of the graph *held* that
    blows *obj_name* into *sim_name*. It follows the handle where it is a node
    of its own graph that aims along *obj_name*, with its speed its own, and
    *obj_name* is all it names."""
    ev = _read(held)
    for sim in _sims(ev):
        if ev.input(sim, "name", Context()) != sim_name:
            continue
        rows = ev.linked(sim, "emitters", Context())
        for row in rows:
            if row["object"] != obj_name:
                continue
            # A node inside a subgraph is shown by the subgraph node.
            node = held.nodes.get(shown_node(row["node"]))
            if node is None:
                continue
            speed = node.inputs.get("speed")
            yield node, (node.name == row["node"] and row["values"].get("aim") == "OBJECT"
                         and [r["object"] for r in rows if r["node"] == row["node"]] == [obj_name]
                         and not (speed is not None and nodes._fed(speed)))


def _speed_nodes_or_why(held, obj_name: str, sim_name: str) -> tuple:
    """``(rows, unread)``: the nodes of ``_speed_nodes``, or why *held* is no
    graph to read."""
    try:
        return list(_speed_nodes(held, obj_name, sim_name)), None
    except GraphError as exc:
        return [], (held.name, str(exc))


def _objects_of(node) -> list:
    """The objects the node blows."""
    ev = _read(node.id_data)
    if node.name not in ev.view.nodes:
        return []
    return ev.objects(node.name, "objects")


def _sims_of(node) -> list:
    """The names of the simulators the node's wire reaches."""
    ev = _read(node.id_data)
    out = []
    for sim in _sims(ev):
        todo, seen = [source for source, _ in ev.view.sources.get((sim, "emitters"), ())], set()
        while todo:
            source = todo.pop()
            if source == node.name:
                out.append(ev.input(sim, "name", Context()))
                break
            if source not in seen:
                seen.add(source)
                for socket in ev.view.inputs(source):
                    todo += [s for s, _ in ev.view.sources.get((source, socket), ())]
    return out


def follow_speed(obj_name: str, sim_name: str, speed: float) -> tuple:
    """Write *speed* to the nodes that follow. Returns ``(before, holding,
    unread)``: ``before`` gives ``restore_speed`` what each held, ``holding``
    names a node whose speed stays its own, and ``unread`` is ``(graph, why)``
    for a graph Apply would refuse, which is left as it is."""
    before, holding, unread = {}, "", None
    found = []
    for held in nodes.trees():
        rows, why = _speed_nodes_or_why(held, obj_name, sim_name)
        found += rows
        unread = why or unread
    for node, follows in found:
        if not follows:
            holding = node.label or node.name
            continue
        with nodes.writing():
            if node.inputs.get("speed") is None:
                node.rebuild(keep=("speed",))
            socket = node.inputs["speed"]
            before[(node.id_data.session_uid, node.name)] = socket.value
            socket.value = speed
    return before, holding, unread


def restore_speed(before: dict) -> None:
    for (uid, name), value in before.items():
        held = nodes.tree_of(uid)
        node = held.nodes.get(name) if held is not None else None
        if node is not None:
            with nodes.writing():
                node.inputs["speed"].value = value


def _pick(context, sim) -> None:
    """Show *sim* in the panel, whose nozzle has the handles."""
    state = get_addon_data(context.scene).state
    state.fluid_sims_index = next(i for i, held in enumerate(state.fluid_sims) if held.uuid == sim.uuid)


def _sim_for(context, node):
    """The simulator the node blows into: the one its wire names, else the one
    picked in the panel. Made where there is none."""
    state = get_addon_data(context.scene).state
    wired = _sims_of(node)
    if wired:
        sim = model.sim_by_name(state, wired[0])
        return sim if sim is not None else model.add_sim(state, wired[0])
    return model.active_sim(state) or model.add_sim(state)


def _set_inputs(node, speed: float) -> None:
    """Give the node the inputs that make it blow as the nozzle does, since
    Apply writes the node's over the emitter's."""
    node.rebuild(keep=("aim", "speed"))
    nodes.set_socket_value(node.inputs["aim"], "OBJECT")
    node.inputs["speed"].value = speed


def _targets(output) -> list:
    """The inputs *output* reaches, through reroutes. A wire put into a reroute
    would take the place of the one it carries."""
    out, seen = [], set()
    links = list(output.links)
    while links:
        link = links.pop(0)
        if link.to_node.bl_idname != "NodeReroute":
            out.append(link.to_socket)
        elif link.to_node.name not in seen:
            seen.add(link.to_node.name)
            links += link.to_node.outputs[0].links
    return out


def _wire(tree, node, obj):
    """Name *obj* on *node*, or on a second Air Emitter node where *node*
    already names an object, which has its own speed. Returns the node."""
    # A velocity is one a nozzle does not read, and may be wired: it stays
    # on its own node.
    aim = node.inputs.get("aim")
    if node.inputs["objects"].is_linked or node.inputs.get("velocity") is not None \
            or (aim is not None and nodes._fed(aim)):
        other = tree.nodes.new(nodes.NODE_PREFIX + "fluid_emitter")
        other.location = (node.location.x, node.location.y - 320.0)
        for target in _targets(node.outputs["emitter"]):
            tree.links.new(other.outputs["emitter"], target)
        node = other
    objects = tree.nodes.new(nodes.NODE_PREFIX + "objects")
    objects.location = (node.location.x - 260.0, node.location.y)
    nodes.pickers.add_objects(objects, [obj])
    tree.links.new(objects.outputs[0], node.inputs["objects"])
    return node


# [node] none: the node's own button, which adds through the same code
# [feature] op:ppf_nodes.add_nozzle
@refuse_when_unavailable
class NODES_OT_AddNozzle(Operator):
    """Add an air nozzle at the 3D cursor, wire it in here and select it"""

    bl_idname = "ppf_nodes.add_nozzle"
    bl_label = "Add Air Nozzle"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_AddNozzle.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:NODES_OT_AddNozzle.shape
    shape: EnumProperty(
        name="Shape",
        items=[("ROUND", "Round", "A round opening"), ("SLOT", "Slot", "A flat, wide opening")],
        default="ROUND",
    )  # pyright: ignore

    def execute(self, context):
        tree = context.space_data.edit_tree if context.space_data is not None else None
        node = tree.nodes.get(self.node) if tree is not None else None
        if node is None:
            return {"CANCELLED"}
        # Before a simulator is made for a nozzle that would then be refused.
        if selection.mode(context) != "OBJECT":
            # [feature] msg:NODES_OT_AddNozzle.a_nozzle_is_added_in_object
            self.report({"ERROR"}, iface_("A nozzle is added in Object Mode"))
            return {"CANCELLED"}
        try:
            sim = _sim_for(context, node)
        except GraphError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        speed = node.inputs.get("speed")
        speed = speed.value if speed is not None else 5.0
        try:
            obj = nozzle.add_nozzle(context, sim, shape=self.shape, speed=speed)
        except ValueError as why:
            self.report({"ERROR"}, str(why))
            return {"CANCELLED"}
        _pick(context, sim)
        _set_inputs(_wire(tree, node, obj), speed)
        return {"FINISHED"}


# [node] none: a selection, which the node editor's own tools do not make
# [feature] op:ppf_nodes.select_nozzle
@refuse_when_unavailable
class NODES_OT_SelectNozzle(Operator):
    """Select the nozzle this node names, which shows its handles in the 3D viewport"""

    bl_idname = "ppf_nodes.select_nozzle"
    bl_label = "Select Nozzle"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_SelectNozzle.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        tree = context.space_data.edit_tree if context.space_data is not None else None
        node = tree.nodes.get(self.node) if tree is not None else None
        try:
            names = _objects_of(node) if node is not None else []
            wired = _sims_of(node) if names else []
        except GraphError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        obj = context.view_layer.objects.get(names[0]) if names else None
        if obj is None:
            # [feature] msg:NODES_OT_SelectNozzle.the_node_names_no_object_of
            self.report({"ERROR"}, iface_("The node names no object of this view layer"))
            return {"CANCELLED"}
        state = get_addon_data(context.scene).state
        for sim in state.fluid_sims:
            index = model.find_emitter(sim, obj.name)
            if index >= 0 and (not wired or sim.name in wired) and sim.emitters[index].aim == "OBJECT":
                break
        else:
            # [feature] msg:NODES_OT_SelectNozzle.apply_the_graph_first_is_no
            self.report({"ERROR"}, iface_("Apply the graph first: '{name}' is no nozzle yet").format(name=obj.name))
            return {"CANCELLED"}
        _pick(context, sim)
        if selection.mode(context) != "OBJECT":
            # [feature] msg:NODES_OT_SelectNozzle.leave_edit_mode_to_select_a
            self.report({"ERROR"}, iface_("Leave Edit Mode to select a nozzle"))
            return {"CANCELLED"}
        for other in context.view_layer.objects:
            other.select_set(other == obj)
        context.view_layer.objects.active = obj
        return {"FINISHED"}


def draw_buttons(layout, node) -> None:
    # What is drawn is asked on every redraw, so by the wire alone.
    row = layout.row(align=True)
    add = row.operator("ppf_nodes.add_nozzle", icon="ADD")
    add.node = node.name
    if node.inputs["objects"].is_linked:
        row.operator("ppf_nodes.select_nozzle", text="", icon="RESTRICT_SELECT_OFF").node = node.name


CLASSES = (NODES_OT_AddNozzle, NODES_OT_SelectNozzle)
