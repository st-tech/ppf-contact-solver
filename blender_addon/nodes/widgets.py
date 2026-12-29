# File: nodes/widgets.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The buttons on nodes that fill an input from the scene: vertices picked in
# Edit Mode, the active object or the 3D cursor, the current frame. What each
# writes is a plain value of the graph, which MCP sets by edit_node_graph.

from __future__ import annotations

import bpy  # pyright: ignore
import numpy as np
from bpy.props import IntProperty, StringProperty  # pyright: ignore

from ..core.availability import refuse_when_unavailable
from ..core.deferred import once
from ..core.linked_data import linked_data_refusal
from ..i18n.text import iface_
from ..models.enum_props import EnumProperty
from . import collider_view, key_rows, pickers, nozzle
from .graph import GraphError
from .tree import NODE_PREFIX, TREE_ID, set_socket_value

_COLLIDERS = ("wall", "sphere")
_CENTERS = ("spin_center", "scale_center", "spin_center_vertex", "scale_center_vertex")
# The scene setting a dynamic parameter starts from, for each of its inputs.
_SCENE_VALUES = {"gravity": "gravity_3d", "wind_direction": "wind_direction", "wind_strength": "wind_strength"}


# What a tailoring input takes of an Edit Mode selection, and the input whose
# objects it is picked on ("" for the objects the node's setting reaches).
_PICKS = {
    ("turn_edge", "runs"): ("RUNS", ""), ("fold_lines", "runs"): ("RUNS", ""), ("stitch_line", "edges"): ("RUNS", ""),
    ("topstitch", "runs"): ("RUNS", "objects"), ("topstitch", "path"): ("PATH", "objects"),
    ("seam", "vertices_a"): ("RUN", "a"), ("seam", "vertices_b"): ("RUN", "b"),
    ("hold_edge", "vertices"): ("VERTICES", "objects"),
    ("tack", "vertex_a"): ("VERTEX", "a"), ("tack", "vertex_b"): ("VERTEX", "b"), ("fasten", "vertex"): ("VERTEX", "b"),
    ("tack", "at_a"): ("PLACE", "a"), ("tack", "at_b"): ("PLACE", "b"), ("fasten", "at"): ("PLACE", "b"),
    ("bar_tack", "a"): ("PLACE", "objects"), ("bar_tack", "b"): ("PLACE", "objects"),
    ("buttonhole", "a"): ("PLACE", "objects"), ("buttonhole", "b"): ("PLACE", "objects"),
}


def socket_buttons(layout, socket, node, spec) -> None:
    """The button beside an unlinked input, if it has one."""
    if socket.is_output:
        return
    name = socket.identifier
    if node.type_id == "pin" and name == "vertex_group":
        operator, icon = "ppf_nodes.pin_from_selection", "GROUP_VERTEX"
    elif (node.type_id, name) in _PICKS:
        operator, icon = "ppf_nodes.pick_from_selection", "RESTRICT_SELECT_OFF"
    elif node.type_id == "pin_operation" and name in _CENTERS:
        operator, icon = "ppf_nodes.pick_center", "EYEDROPPER"
    elif node.type_id in ("dynamic_parameter", *_COLLIDERS) and spec.animatable:
        operator, icon = "ppf_nodes.animate_input", "KEY_HLT"
    else:
        return
    button = layout.operator(operator, text="", icon=icon)
    button.node, button.socket = node.name, name


def node_buttons(layout, node) -> None:
    if node.type_id in _COLLIDERS:
        row = layout.row(align=True)
        for source, text, icon in (("OBJECT", "Object", "OBJECT_DATA"), ("CURSOR", "Cursor", "PIVOT_CURSOR")):
            button = row.operator("ppf_nodes.place_collider", text=text, icon=icon)
            button.node, button.source = node.name, source
        on = collider_view.showing(node.id_data, node)
        row.operator("ppf_nodes.show_collider", text="", icon="HIDE_OFF" if on else "HIDE_ON").node = node.name
    elif node.type_id == "checkpoints":
        layout.operator("ppf_nodes.add_checkpoint_frame", icon="ADD").node = node.name
    elif node.type_id == "keyframes":
        key_rows.draw(layout, node)
    elif node.type_id == "fluid_emitter":
        nozzle.draw_buttons(layout, node)


def _input(node, name):
    return next((s for s in node.inputs if s.identifier == name), None)


def _state():
    from ..models.groups import get_addon_data

    return get_addon_data(bpy.context.scene).state


def _edited_meshes():
    return [o for o in bpy.context.view_layer.objects if o.type == "MESH" and o.mode == "EDIT"]


def _selected_vertices():
    """``[(object, bmesh, selected vertices)]`` of the meshes in Edit Mode."""
    import bmesh  # pyright: ignore

    rows = []
    for obj in _edited_meshes():
        mesh = bmesh.from_edit_mesh(obj.data)
        chosen = [v for v in mesh.verts if v.select]
        if chosen:
            rows.append((obj, mesh, chosen))
    return rows


def _limit_to(node, objects) -> None:
    """Wire Where to *objects* when the pin reaches others too: they have no
    vertex group of the new name, which Check refuses. A Where that is wired or
    off already says which objects it takes."""
    where = _input(node, "where")
    if where.is_linked or not where.value:
        return
    reached = pickers.wired_objects(node)
    if not reached or all(o in objects for o in reached) or not any(o in objects for o in reached):
        return
    tree = node.id_data
    chosen = tree.nodes.new(NODE_PREFIX + "objects")
    inside = tree.nodes.new(NODE_PREFIX + "in_objects")
    x, y = node.location_absolute
    chosen.location_absolute = (x - 520.0, y + 80.0)
    inside.location_absolute = (x - 260.0, y + 80.0)
    pickers.add_objects(chosen, [o for o in objects if o in reached])
    tree.links.new(chosen.outputs[0], inside.inputs["objects"])
    tree.links.new(inside.outputs[0], where)


class _NodeOperator:
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        space = context.space_data
        return space is not None and space.type == "NODE_EDITOR" \
            and getattr(space.edit_tree, "bl_idname", "") == TREE_ID

    def target(self, context):
        tree = context.space_data.edit_tree
        return tree, tree.nodes[self.node]


# [panel] none: the panel's Create button is object.create_pin_vertex_group, which adds the group to a panel pin
# [feature] op:ppf_nodes.pin_from_selection
@refuse_when_unavailable
class NODES_OT_PinFromSelection(_NodeOperator, bpy.types.Operator):
    """Make a vertex group of the vertices selected in Edit Mode, and pin it"""

    bl_idname = "ppf_nodes.pin_from_selection"
    bl_label = "New from Selected Vertices"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_PinFromSelection.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:NODES_OT_PinFromSelection.socket
    socket: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        import bmesh  # pyright: ignore

        _, node = self.target(context)
        rows = _selected_vertices()
        if not rows:
            # [feature] msg:NODES_OT_PinFromSelection.select_vertices_of_a_mesh_in
            self.report({"ERROR"}, iface_("Select vertices of a mesh in Edit Mode"))
            return {"CANCELLED"}
        if refusal := linked_data_refusal([obj for obj, _, _ in rows]):
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        # One name no object of the scene has, so the node pins these vertices
        # and no group another object held before.
        taken = {n for obj in context.scene.objects for n in pickers.vertex_group_names(obj)}
        name, at = "pin", 1
        while name in taken:
            name, at = f"pin.{at:03d}", at + 1
        for obj, mesh, _ in rows:
            index = obj.vertex_groups.new(name=name).index
            # Adding the weight layer moves the vertices, so they are read after.
            layer = mesh.verts.layers.deform.verify()
            for vertex in [v for v in mesh.verts if v.select]:
                vertex[layer][index] = 1.0
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
        set_socket_value(_input(node, "vertex_group"), name)
        _limit_to(node, [obj for obj, _, _ in rows])
        return {"FINISHED"}


# [panel] none: the panel's tailoring buttons act on the selection at once
# [feature] op:ppf_nodes.pick_from_selection
@refuse_when_unavailable
class NODES_OT_PickFromSelection(_NodeOperator, bpy.types.Operator):
    """Fill this input from what is selected in Edit Mode"""

    bl_idname = "ppf_nodes.pick_from_selection"
    bl_label = "Pick from Selected"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_PickFromSelection.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:NODES_OT_PickFromSelection.socket
    socket: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        _, node = self.target(context)
        takes, side = _PICKS[node.type_id, self.socket]
        try:
            reached = pickers.input_objects(node, side) if side else pickers.objects_reaching(node)
        except GraphError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        rows = _selected_vertices()
        if not rows:
            # [feature] msg:NODES_OT_PickFromSelection.select_vertices_of_a_mesh_in
            self.report({"ERROR"}, iface_("Select vertices of a mesh in Edit Mode"))
            return {"CANCELLED"}
        if reached is not None:
            rows = [row for row in rows if row[0] in reached]
        if len(rows) != 1:
            # [feature] msg:NODES_OT_PickFromSelection.select_on_one_object_of_the
            self.report({"ERROR"}, iface_("Select on one object of the node: {names}").format(
                names=", ".join(o.name for o in reached) if reached is not None else "-"))
            return {"CANCELLED"}
        obj = rows[0][0]
        try:
            value, wrong = _picked_value(context.scene, obj, takes, [v.index for v in rows[0][2]])
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if wrong:
            self.report({"ERROR"}, wrong)
            return {"CANCELLED"}
        set_socket_value(_input(node, self.socket), value)
        return {"FINISHED"}


def _picked_value(scene, obj, takes: str, chosen: list):
    """``(value, "")`` of the selection of *obj* for an input, or ``(None,
    why)``."""
    from ..core.fold_lines import runs_text
    from ..mesh_ops import seam_ops, stitch_ops

    if takes in ("RUNS", "RUN"):
        runs = [seam_ops.seam_chain(*run) for run in seam_ops.chains_from_selection(obj)]
        if not runs or (takes == "RUN" and len(runs) != 1):
            return None, (iface_("Select the edges of one run") if takes == "RUN"
                          else iface_("Select edges of a mesh in Edit Mode"))
        return runs_text(runs), ""
    if takes == "VERTICES":
        return ", ".join(map(str, chosen)), ""
    if takes == "PATH":
        order = stitch_ops._picked(obj)
        if len(order) < 2:
            return None, iface_("Select two or more vertices one after another")
        return "; ".join(f"{u:.9g},{v:.9g}" for u, v in stitch_ops.places(scene, obj, order)), ""
    if len(chosen) != 1:
        return None, iface_("Select exactly one vertex")
    if takes == "VERTEX":
        return chosen[0], ""
    return [float(c) for c in stitch_ops.places(scene, obj, chosen)[0]], ""


# [feature] op:ppf_nodes.pick_center
@refuse_when_unavailable
class NODES_OT_PickCenter(_NodeOperator, bpy.types.Operator):
    """Set the center from the vertices selected in Edit Mode: their middle, or the one vertex"""

    bl_idname = "ppf_nodes.pick_center"
    bl_label = "Pick from Selected"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_PickCenter.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:NODES_OT_PickCenter.socket
    socket: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        _, node = self.target(context)
        rows = _selected_vertices()  # Held: a vertex is gone once its bmesh is let go.
        picked = [(obj, v) for obj, _, chosen in rows for v in chosen]
        socket = _input(node, self.socket)
        if self.socket.endswith("_vertex"):
            if len(picked) != 1:
                # [feature] msg:NODES_OT_PickCenter.select_exactly_one_vertex
                self.report({"ERROR"}, iface_("Select exactly one vertex"))
                return {"CANCELLED"}
            # The index counts the vertices of the pin's own object.
            reached = pickers.objects_reaching(node)
            if picked[0][0] not in reached:
                # [feature] msg:NODES_OT_PickCenter.the_vertex_must_be_picked_on
                self.report({"ERROR"}, iface_("The vertex must be picked on an object of the pin: {names}").format(
                    names=", ".join(o.name for o in reached)))
                return {"CANCELLED"}
            set_socket_value(socket, picked[0][1].index)
        else:
            if not picked:
                # [feature] msg:NODES_OT_PickCenter.select_vertices_of_a_mesh_in
                self.report({"ERROR"}, iface_("Select vertices of a mesh in Edit Mode"))
                return {"CANCELLED"}
            points = [list(obj.matrix_world @ v.co) for obj, v in picked]
            set_socket_value(socket, [float(c) for c in np.mean(points, axis=0)])
        return {"FINISHED"}


# [feature] op:ppf_nodes.animate_input
@refuse_when_unavailable
class NODES_OT_AnimateInput(_NodeOperator, bpy.types.Operator):
    """Wire a Keyframes node into this input, starting at the value it holds now"""

    bl_idname = "ppf_nodes.animate_input"
    bl_label = "Animate with Keyframes"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_AnimateInput.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:NODES_OT_AnimateInput.socket
    socket: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        from ..core.encoder import resolve_start_frame

        tree, node = self.target(context)
        socket, state = _input(node, self.socket), _state()
        if node.type_id == "dynamic_parameter":
            # It starts from what the scene holds, not from the input's zeros.
            value = getattr(state, _SCENE_VALUES.get(self.socket, node.p_param_type.lower()))
        else:
            value = socket.value
        vector = socket.kind == "VECTOR"
        value = tuple(value) if vector else value
        start = int(resolve_start_frame(state))
        keys = tree.nodes.new(NODE_PREFIX + "keyframes")
        x, y = node.location_absolute
        keys.location_absolute = (x - 260.0, y)
        keys.p_kind = "VECTOR" if vector else "FLOAT"
        set_socket_value(key_rows.keys_socket(keys), key_rows.text_of(
            [(start, value), (start + max(1, int(state.frame_count) - 1), value)]))
        tree.links.new(keys.outputs[0], socket)
        return {"FINISHED"}


def placement(scene, obj) -> dict:
    """The collider inputs that place it at *obj*, or at the 3D cursor of *scene*
    for None: what Place Collider writes."""
    if obj is None:
        cursor = scene.cursor
        position, normal, size = cursor.location, cursor.matrix.to_3x3().col[2], 0.0
    else:
        matrix = obj.matrix_world.to_3x3()
        # The normal of the object's local XY plane, which a scale keeps true.
        position, normal = obj.matrix_world.translation, matrix.col[0].cross(matrix.col[1])
        size = max(obj.dimensions) / 2.0
        if not size and obj.type == "EMPTY":
            size = obj.empty_display_size * max(obj.matrix_world.to_scale())
    values = {"position": [float(c) for c in position], "normal": [float(c) for c in normal.normalized()]}
    if size > 0.0:
        values["radius"] = float(size)
    return values


# [feature] op:ppf_nodes.place_collider
@refuse_when_unavailable
class NODES_OT_PlaceCollider(_NodeOperator, bpy.types.Operator):
    """Place the collider at the active object or at the 3D cursor"""

    bl_idname = "ppf_nodes.place_collider"
    bl_label = "Place Collider"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_PlaceCollider.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:NODES_OT_PlaceCollider.source
    source: EnumProperty(  # pyright: ignore
        name="From", items=[("OBJECT", "Object", "The active object: its origin, its local Z, its size"),
                            ("CURSOR", "Cursor", "The 3D cursor: its position and its Z")])

    def execute(self, context):
        _, node = self.target(context)
        obj = None
        if self.source == "OBJECT":
            obj = context.view_layer.objects.active
            if obj is None:
                # [feature] msg:NODES_OT_PlaceCollider.there_is_no_active_object
                self.report({"ERROR"}, iface_("There is no active object"))
                return {"CANCELLED"}
        values = placement(context.scene, obj)
        linked = []
        for name, value in values.items():
            socket = _input(node, name)
            if socket is None:
                continue
            if socket.is_linked:
                linked.append(name)
            else:
                set_socket_value(socket, value)
        if linked:
            # [feature] msg:NODES_OT_PlaceCollider.left_as_wired
            self.report({"WARNING"}, iface_("Left as wired: {names}").format(names=", ".join(linked)))
        return {"FINISHED"}


# [feature] op:ppf_nodes.show_collider
@refuse_when_unavailable
class NODES_OT_ShowCollider(_NodeOperator, bpy.types.Operator):
    """Draw this collider in the 3D View before Apply. Click again to hide it"""

    bl_idname = "ppf_nodes.show_collider"
    bl_label = "Show Collider"
    bl_options = {"REGISTER"}

    # [feature] prop:NODES_OT_ShowCollider.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        collider_view.toggle(*self.target(context))
        return {"FINISHED"}


# [feature] op:ppf_nodes.add_checkpoint_frame
@refuse_when_unavailable
class NODES_OT_AddCheckpointFrame(_NodeOperator, bpy.types.Operator):
    """Add the current frame to the frames at which a state is saved"""

    bl_idname = "ppf_nodes.add_checkpoint_frame"
    bl_label = "Add Current Frame"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_AddCheckpointFrame.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        from ..core.encoder import resolve_start_frame
        from .evaluate import parse_frames

        _, node = self.target(context)
        socket = _input(node, "frames")
        if socket.is_linked:
            # [feature] msg:NODES_OT_AddCheckpointFrame.frames_is_wired
            self.report({"ERROR"}, iface_("Frames is wired"))
            return {"CANCELLED"}
        frame = context.scene.frame_current
        try:
            frames = parse_frames(socket.value)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if frame <= int(resolve_start_frame(_state())):
            # [feature] msg:NODES_OT_AddCheckpointFrame.a_checkpoint_is_after_the_starting
            self.report({"ERROR"}, iface_("A checkpoint is after the starting frame"))
            return {"CANCELLED"}
        if frame not in frames:
            text = socket.value.strip().rstrip(",")
            set_socket_value(socket, f"{text}, {frame}" if text else str(frame))
        return {"FINISHED"}


# [feature] op:ppf_nodes.add_key
@refuse_when_unavailable
class NODES_OT_AddKey(_NodeOperator, bpy.types.Operator):
    """Add a key at the current frame, with the value the keys have there"""

    bl_idname = "ppf_nodes.add_key"
    bl_label = "Add Key at Current Frame"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_AddKey.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        _, node = self.target(context)
        from .evaluate import keyed_value

        frame = float(context.scene.frame_current)
        try:
            keys = key_rows.parsed(node)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if any(at == frame for at, _ in keys):
            # [feature] msg:NODES_OT_AddKey.this_frame_has_a_key
            self.report({"ERROR"}, iface_("This frame has a key"))
            return {"CANCELLED"}
        frames = [at for at, _ in keys]
        values = np.array([value for _, value in keys], float)

        def at_frame(numbers):
            return keyed_value(node.p_interpolation, list(zip(frames, map(float, numbers))), frame)

        value = at_frame(values) if values.ndim == 1 else tuple(at_frame(values[:, axis]) for axis in range(3))
        set_socket_value(key_rows.keys_socket(node), key_rows.text_of(sorted([*keys, (frame, value)])))
        node.show_all_rows = True  # The new row is past the fold.
        return {"FINISHED"}


# [feature] op:ppf_nodes.remove_key
@refuse_when_unavailable
class NODES_OT_RemoveKey(_NodeOperator, bpy.types.Operator):
    """Remove this key"""

    bl_idname = "ppf_nodes.remove_key"
    bl_label = "Remove Key"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_RemoveKey.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:NODES_OT_RemoveKey.index
    index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        _, node = self.target(context)
        # The rows, not the text: a frame keyed twice is taken off here.
        keys = key_rows.row_keys(node)
        if len(keys) < 2 or not 0 <= self.index < len(keys):
            # [feature] msg:NODES_OT_RemoveKey.keyframes_need_at_least_one_key
            self.report({"ERROR"}, iface_("Keyframes need at least one key"))
            return {"CANCELLED"}
        del keys[self.index]
        set_socket_value(key_rows.keys_socket(node), key_rows.text_of(keys))
        return {"FINISHED"}


_classes = (
    NODES_OT_PinFromSelection, NODES_OT_PickFromSelection, NODES_OT_PickCenter, NODES_OT_AnimateInput, NODES_OT_PlaceCollider,
    NODES_OT_ShowCollider, NODES_OT_AddCheckpointFrame, NODES_OT_AddKey, NODES_OT_RemoveKey,
    *nozzle.CLASSES,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    # A file that was open before the add-on has its trees and no rows yet.
    once(key_rows.read_all)


def unregister():
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)
