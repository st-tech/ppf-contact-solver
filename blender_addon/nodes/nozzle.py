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


def _speed_nodes(obj_name: str, sim_name: str):
    """``(node, follows)`` for each Air Emitter node that blows *obj_name* into
    *sim_name*. It follows the handle where its speed is its own and *obj_name*
    is all it names."""
    for held in nodes.trees():
        for node in held.nodes:
            if getattr(node, "type_id", "") != "fluid_emitter" or node.mute:
                continue
            names, sims = _objects_of(node), _sims_of(node)
            if obj_name not in names or sim_name not in sims:
                continue
            speed = node.inputs.get("speed")
            yield node, names == [obj_name] and not (speed is not None and nodes._fed(speed))


def _objects_of(node) -> list:
    socket = node.inputs["objects"]
    names = []
    for link in socket.links:
        source = nodes._source(link)
        if source is not None and not link.is_muted and source.node.type_id == "objects":
            names += nodes.pickers.names_of(source.node)
    return names


def _sims_of(node) -> list:
    out = []
    for link in node.outputs["emitter"].links:
        to = link.to_node
        if not link.is_muted and getattr(to, "type_id", "") == "fluid_sim" and not to.mute:
            name = to.inputs["name"]
            if not nodes._fed(name):
                out.append(name.value)
    return out


def follow_speed(obj_name: str, sim_name: str, speed: float) -> tuple:
    """Write *speed* to the nodes that follow. Returns ``(before, holding)``:
    ``before`` gives ``restore_speed`` what each held, and ``holding`` names a
    node whose speed stays its own."""
    before, holding = {}, ""
    for node, follows in _speed_nodes(obj_name, sim_name):
        if not follows:
            holding = node.label or node.name
            continue
        with nodes.writing():
            if node.inputs.get("speed") is None:
                node.rebuild(keep=("speed",))
            socket = node.inputs["speed"]
            before[(node.id_data.session_uid, node.name)] = socket.value
            socket.value = speed
    return before, holding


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


def _wire(tree, node, obj):
    """Name *obj* on *node*, or on a second Air Emitter node where *node*
    already names an object, which has its own speed. Returns the node."""
    # A velocity is one a nozzle does not read, and may be wired: it stays
    # on its own node.
    if _objects_of(node) or node.inputs["objects"].is_linked or node.inputs.get("velocity") is not None:
        other = tree.nodes.new(nodes.NODE_PREFIX + "fluid_emitter")
        other.location = (node.location.x, node.location.y - 320.0)
        for link in node.outputs["emitter"].links:
            tree.links.new(other.outputs["emitter"], link.to_socket)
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
        sim = _sim_for(context, node)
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
        names = _objects_of(node) if node is not None else []
        obj = context.view_layer.objects.get(names[0]) if names else None
        if obj is None:
            # [feature] msg:NODES_OT_SelectNozzle.the_node_names_no_object_of
            self.report({"ERROR"}, iface_("The node names no object of this view layer"))
            return {"CANCELLED"}
        state = get_addon_data(context.scene).state
        wired = _sims_of(node)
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
    row = layout.row(align=True)
    add = row.operator("ppf_nodes.add_nozzle", icon="ADD")
    add.node = node.name
    if _objects_of(node):
        row.operator("ppf_nodes.select_nozzle", text="", icon="RESTRICT_SELECT_OFF").node = node.name


CLASSES = (NODES_OT_AddNozzle, NODES_OT_SelectNozzle)
