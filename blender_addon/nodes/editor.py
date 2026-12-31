# File: nodes/editor.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The node editor's own controls: the Add menu, the settings a node can take,
# the header, the panel with Check, Apply and Run Actions, Auto Apply, and the
# notice the sidebar panels show of a scene a graph sets.

from __future__ import annotations

import json

import bpy  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore
from bpy.props import IntProperty, StringProperty  # pyright: ignore

from ..core.availability import refuse_when_unavailable
from ..core.deferred import once
from ..core.op_reports import told
from ..core.stepped_op import SteppedOperator
from ..core.utils import ui_scale
from ..i18n.text import iface_, join
from ..models.enum_props import EnumProperty, dynamic_enum_items
from . import pickers
from .catalog import ACTION_MENU, categories
from .facts import catalog
from .graph import GraphError, shown_node
from .guard import redirect_lines
from .guard import wrapped as wrapped_line
from .recipes import ACTION_RECIPES, FORCE_RECIPES, RECIPES, named
from .tree import (NODE_PREFIX, TREE_ID, applied_in, changed, checked, find_tree, forget_reports, reports,
                   scene_nodes, states, trees, wrapped, writing)
from .tree import listed as node_lists

_AUTO_DELAY_S = 0.4
# The Add menu from where a setup starts to where it ends.
_CATEGORY_ORDER = ("Objects", "Value", "Input", "Maps", "Math", "Group", "Pins", "Object Settings", "Scene",
                   "Force", "Output", "Graph", "Actions")
_REASONS = {"code": "runs code or a program", "delete": "deletes data", "change": "changes the scene, files or server",
            "connect": "changes where the solver runs"}
_DIALOG_WIDTH = 560


def forget_checks() -> None:
    checked.clear()
    _waits_for.clear()


def _tree(context):
    space = context.space_data
    if space is not None and space.type == "NODE_EDITOR" and getattr(space.edit_tree, "bl_idname", "") == TREE_ID:
        return space.edit_tree
    return None


class _TreeOperator:
    @classmethod
    def poll(cls, context):
        return _tree(context) is not None


@dynamic_enum_items
def _addable_settings(self, context):
    tree = _tree(context)
    node = tree.nodes.get(self.node) if tree is not None else None
    if node is None:
        return []
    # A heading and a title joined are no catalog entry, so each is translated here.
    return [(s.name, join(": ", [iface_(s.section), iface_(s.title)]) if s.section else s.title, s.description)
            for s in node.addable()]


def add_setting(node, name) -> None:
    """Put the input *name* on *node*. It starts from what the node's base
    material holds. A setting behind a checkbox brings the checkbox, on."""
    from .evaluate import PIN_SWITCHES
    from .facts import catalog
    from .tree import inherited, set_socket_value

    switches = []
    if node.type_id in ("material", "pin"):
        table = catalog().facts.switches() if node.type_id == "material" else PIN_SWITCHES
        behind = {field: switch for switch, fields in table.items() for field in fields}
        offered = {s.name for s in node.addable()}
        at = behind.get(name)
        while at in offered:
            switches.append(at)
            at = behind.get(at)
    node.rebuild((name, *switches))
    for made in (name, *switches):
        value = True if made in switches else inherited(node, made)[1]
        if value is not None:
            set_socket_value(node.inputs[made], value)


# [feature] op:ppf_nodes.add_setting
@refuse_when_unavailable
class NODES_OT_AddSetting(_TreeOperator, bpy.types.Operator):
    """Add a setting to this node. A setting the node does not show is left as it is"""

    bl_idname = "ppf_nodes.add_setting"
    bl_label = "Add Setting"
    bl_options = {"REGISTER", "UNDO"}
    bl_property = "setting"

    # [feature] prop:NODES_OT_AddSetting.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore

    # [feature] prop:NODES_OT_AddSetting.setting
    setting: EnumProperty(items=_addable_settings, name="Setting")  # pyright: ignore

    def invoke(self, context, event):
        context.window_manager.invoke_search_popup(self)
        return {"FINISHED"}

    def execute(self, context):
        tree = _tree(context)
        add_setting(tree.nodes[self.node], self.setting)
        tree.update()
        return {"FINISHED"}


# [feature] op:ppf_nodes.remove_setting
@refuse_when_unavailable
class NODES_OT_RemoveSetting(_TreeOperator, bpy.types.Operator):
    """Take this setting off the node"""

    bl_idname = "ppf_nodes.remove_setting"
    bl_label = "Remove Setting"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_RemoveSetting.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:NODES_OT_RemoveSetting.socket
    socket: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        tree = _tree(context)
        node = tree.nodes[self.node]
        found = next((s for s in node.inputs if s.identifier == self.socket), None)
        if found is not None:
            node.inputs.remove(found)
            tree.update()
        return {"FINISHED"}


# [feature] op:ppf_nodes.use_selected
@refuse_when_unavailable
class NODES_OT_UseSelected(_TreeOperator, bpy.types.Operator):
    """Add an Objects node naming the selected objects"""

    bl_idname = "ppf_nodes.use_selected"
    bl_label = "Objects from Selection"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from ..core.selection import selected_objects
        from .world import GROUPABLE

        names = [o.name for o in selected_objects(context) if o.type in GROUPABLE]
        if not names:
            # [feature] msg:NODES_OT_UseSelected.select_a_mesh_or_curve_object
            self.report({"ERROR"}, iface_("Select a mesh or curve object first"))
            return {"CANCELLED"}
        node = _tree(context).nodes.new(NODE_PREFIX + "objects")
        node.location = context.space_data.cursor_location
        pickers.add_objects(node, [context.scene.objects[n] for n in names])
        return {"FINISHED"}


class _RowOperator(_TreeOperator):
    def _node(self, context):
        return _tree(context).nodes.get(self.node)


# [feature] op:ppf_nodes.add_objects
@refuse_when_unavailable
class NODES_OT_AddObjects(_RowOperator, bpy.types.Operator):
    """Add the selected objects to this node"""

    bl_idname = "ppf_nodes.add_objects"
    bl_label = "Add Selected"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_AddObjects.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # The input that holds the rows, or "" for the node's own.
    # [feature] prop:NODES_OT_AddObjects.socket
    socket: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    def execute(self, context):
        from ..core.selection import selected_objects
        from .world import GROUPABLE

        found = [o for o in selected_objects(context)
                 if o.type in GROUPABLE and context.scene.objects.get(o.name) == o]
        if not found:
            # [feature] msg:NODES_OT_AddObjects.select_a_mesh_or_curve_object
            self.report({"ERROR"}, iface_("Select a mesh or curve object first"))
            return {"CANCELLED"}
        if not pickers.add_objects(pickers.holder_of(self._node(context), self.socket), found):
            # [feature] msg:NODES_OT_AddObjects.the_node_names_them_already
            self.report({"INFO"}, iface_("The node names them already"))
            return {"CANCELLED"}
        changed(_tree(context))
        return {"FINISHED"}


# [feature] op:ppf_nodes.add_object_row
@refuse_when_unavailable
class NODES_OT_AddObjectRow(_RowOperator, bpy.types.Operator):
    """Add an empty row to pick an object in"""

    bl_idname = "ppf_nodes.add_object_row"
    bl_label = "Add Object Row"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_AddObjectRow.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # The input that holds the rows, or "" for the node's own.
    # [feature] prop:NODES_OT_AddObjectRow.socket
    socket: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    def execute(self, context):
        node = self._node(context)
        holder = pickers.holder_of(node, self.socket)
        with writing():
            pickers.adopt(holder)
            holder.object_rows.add()
        node.show_all_rows = True
        return {"FINISHED"}


# [feature] op:ppf_nodes.remove_object
@refuse_when_unavailable
class NODES_OT_RemoveObject(_RowOperator, bpy.types.Operator):
    """Take this object off the node. The object stays in the scene"""

    bl_idname = "ppf_nodes.remove_object"
    bl_label = "Remove Object"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_RemoveObject.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # The input that holds the rows, or "" for the node's own.
    # [feature] prop:NODES_OT_RemoveObject.socket
    socket: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:NODES_OT_RemoveObject.index
    index: IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        holder = pickers.holder_of(self._node(context), self.socket)
        if not 0 <= self.index < len(holder.object_rows):
            return {"CANCELLED"}
        holder.object_rows.remove(self.index)
        changed(_tree(context))
        return {"FINISHED"}


# [feature] op:ppf_nodes.set_value
# [panel] none: an input with no start of its own is given one here
@refuse_when_unavailable
class NODES_OT_SetValue(_RowOperator, bpy.types.Operator):
    """Give this input a value. Left alone it gives nothing"""

    bl_idname = "ppf_nodes.set_value"
    bl_label = "Set Value"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_SetValue.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:NODES_OT_SetValue.socket
    socket: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        pickers.holder_of(self._node(context), self.socket).unset = False
        changed(_tree(context))
        return {"FINISHED"}


# [feature] op:ppf_nodes.select_objects
@refuse_when_unavailable
class NODES_OT_SelectObjects(_RowOperator, bpy.types.Operator):
    """Select these objects in the viewport"""

    bl_idname = "ppf_nodes.select_objects"
    bl_label = "Select Objects"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_SelectObjects.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore
    # The input that holds the rows, or "" for the node's own.
    # [feature] prop:NODES_OT_SelectObjects.socket
    socket: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # The row, or -1 for every object the node gives.
    # [feature] prop:NODES_OT_SelectObjects.index
    index: IntProperty(default=-1, options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        return self.select(context, _tree(context), self._node(context), self.index, self.socket)

    def select(self, context, tree, node, index, socket=""):
        """Select the objects *node* gives, or those of row *index* of an
        Objects node. Reports through ``self.report``, which is all of *self*
        it uses: the MCP tool runs it with no node editor."""
        from .evaluate import listed
        from .tree import library, read_graph
        from .world import World

        if socket:
            names = pickers.names_of(pickers.holder_of(node, socket))
        elif node.type_id == "objects" and not node.inputs["names"].is_linked:
            names = pickers.names_of(node)
            if index >= 0:
                names = [node.object_rows[index].shown]
        else:
            try:
                names = listed(catalog(), read_graph(tree), World(context.scene), library,
                               (node.type_id,)).get(node.name)
            except GraphError as exc:
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}
            if names is None:
                # [feature] msg:NODES_OT_SelectObjects.the_list_cannot_be_read_press
                self.report({"ERROR"}, iface_("The list cannot be read. Press Check"))
                return {"CANCELLED"}
            node_lists.setdefault(tree.session_uid, {})[node.name] = names
        found = [o for name in names if (o := context.view_layer.objects.get(name)) is not None]
        if not found:
            # [feature] msg:NODES_OT_SelectObjects.none_of_them_is_in_the
            self.report({"ERROR"}, iface_("None of them is in the view layer"))
            return {"CANCELLED"}
        if context.view_layer.objects.active is None or context.view_layer.objects.active.mode == "OBJECT":
            for obj in context.view_layer.objects:
                obj.select_set(obj in found, view_layer=context.view_layer)
            context.view_layer.objects.active = found[0]
            return {"FINISHED"}
        # [feature] msg:NODES_OT_SelectObjects.leave_the_current_mode_first
        self.report({"ERROR"}, iface_("Leave the current mode first"))
        return {"CANCELLED"}


# [feature] op:ppf_nodes.show_map
@refuse_when_unavailable
class NODES_OT_ShowMap(_TreeOperator, bpy.types.Operator):
    """Color the objects in the 3D View by this setting's value at each vertex. Click again to hide it"""

    bl_idname = "ppf_nodes.show_map"
    bl_label = "Show Map"

    # [feature] prop:NODES_OT_ShowMap.setting
    setting: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        from . import map_view

        tree = _tree(context)
        if map_view.showing(tree, self.setting):
            map_view.hide()
            return {"FINISHED"}
        try:
            result = map_view.show(tree, self.setting)
        except GraphError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if result.get("errors"):
            # [feature] msg:NODES_OT_ShowMap.the_map_may_miss_objects
            self.report({"WARNING"}, iface_("The map may miss objects: {error}").format(
                error=result["errors"][0]["message"]))
        return {"FINISHED"}


# [feature] op:ppf_nodes.add_starter
@refuse_when_unavailable
class NODES_OT_AddStarter(_TreeOperator, bpy.types.Operator):
    """Add the nodes of a first setup: the selected objects in one dynamics group, wired to the output"""

    bl_idname = "ppf_nodes.add_starter"
    bl_label = "Add Starter Nodes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        tree = _tree(context)
        return tree is not None and not _has_nodes(tree)

    def execute(self, context):
        from ..core.selection import selected_objects
        from .graph import normalized
        from .tree import write_graph
        from .world import GROUPABLE

        picked = [o for o in selected_objects(context) if o.type in GROUPABLE]
        kind = {"object_type": "ROD" if picked and all(o.type != "MESH" for o in picked) else "SHELL"}
        nodes = [
            {"id": "Objects", "type": "objects", "values": {"names": [o.name for o in picked]} if picked else {}},
            {"id": "Material", "type": "material", "props": dict(kind)},
            {"id": "Dynamics Group", "type": "group", "props": dict(kind)},
            {"id": "Solver Output", "type": "output"},
        ]
        links = [["Objects.objects", "Dynamics Group.objects"], ["Material.material", "Dynamics Group.material"],
                 ["Dynamics Group.group", "Solver Output.groups"]]
        tree = _tree(context)
        write_graph(tree, normalized(catalog(), {"nodes": nodes, "links": links}))
        _frame_when_drawn(context.window, context.area)
        return {"FINISHED"}


# [feature] op:ppf_nodes.show_node
@refuse_when_unavailable
class NODES_OT_ShowNode(_TreeOperator, bpy.types.Operator):
    """Select this node and bring it into view"""

    bl_idname = "ppf_nodes.show_node"
    bl_label = "Show Node"

    # [feature] prop:NODES_OT_ShowNode.node
    node: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        tree = _tree(context)
        found = tree.nodes.get(self.node)
        if found is None:
            return {"CANCELLED"}
        for node in tree.nodes:
            node.select = node == found
        tree.nodes.active = found
        region = next((r for r in context.area.regions if r.type == "WINDOW"), None)
        if region is not None:
            with context.temp_override(region=region):
                if bpy.ops.node.view_selected.poll():
                    bpy.ops.node.view_selected()
        return {"FINISHED"}


# [feature] op:ppf_nodes.detach
@refuse_when_unavailable
class NODES_OT_Detach(bpy.types.Operator):
    """Stop the node graph setting this scene. Groups and settings stay, edited from the panels"""

    bl_idname = "ppf_nodes.detach"
    bl_label = "Detach Graph"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(
            self, event, title="Detach Graph",
            message=iface_("Apply will not change what it wrote. Graph from Scene makes a graph of it again"))

    def execute(self, context):
        detach(context.scene)
        return {"FINISHED"}


def detach(scene) -> None:
    """Forget which graph set *scene* and what it wrote."""
    store = scene_nodes(scene)
    store.tree, store.record = None, "{}"
    states.clear()


def draw_graph_notice(layout, context) -> None:
    """What a sidebar panel says of a scene a node graph sets."""
    store = scene_nodes(context.scene)
    if store.tree is None:
        return
    box = layout.box()
    width = context.region.width / ui_scale(context)
    wrapped(box, iface_("Node graph '{name}' sets this scene. Apply overwrites edits of its settings")
            .format(name=store.tree.name), width, "NODETREE")
    # [node] none: releases the scene from its graph
    box.operator("ppf_nodes.detach")


def _sets_connection(tree, seen) -> bool:
    """Whether a wired Connection node is in *tree* or in a graph it uses."""
    seen.add(tree.name)
    for node in tree.nodes:
        kind = getattr(node, "type_id", "")
        if node.mute or kind not in ("connection", "subgraph"):
            continue
        if kind == "connection":
            if any(o.is_linked for o in node.outputs):
                return True
        else:
            used = find_tree(node.p_graph)
            if used is not None and used.name not in seen and _sets_connection(used, seen):
                return True
    return False


def draw_connection_notice(layout, context) -> None:
    """What the panel of the connection says where a node graph sets it."""
    store = scene_nodes(context.scene)
    if store.tree is None or not _sets_connection(store.tree, set()):
        return
    width = context.region.width / ui_scale(context)
    wrapped(layout.box(), iface_("Node graph '{name}' sets the connection. Apply overwrites edits of it")
            .format(name=store.tree.name), width, "NODETREE")


def _has_nodes(tree) -> bool:
    return any(getattr(n, "type_id", "") for n in tree.nodes)


def _checked(scene, tree):
    """The kept Check of *tree*, where it was made on *scene*."""
    result = checked.get(tree.session_uid)
    return result if result is not None and result.get("scene_uid") == scene.session_uid else None


def _state(scene, tree):
    """What *states* says of *tree*, as far as it is of *scene*."""
    state = states.get(tree.session_uid)
    return None if state == "APPLIED" and scene.session_uid not in applied_in.get(tree.session_uid, ()) else state


def status(scene, tree) -> list:
    """Where *tree* stands with *scene*, as rows of ``(icon, text)``."""
    holder = scene_nodes(scene).tree
    errors = sum(len(rows) for rows in reports.get(tree.session_uid, {}).values())
    result = _checked(scene, tree)
    rows = []
    if holder == tree and tree.auto_apply and result is not None and "parked" in result:
        rows.append(("ERROR", iface_("Auto Apply waits: go to the starting frame {frame} to read {object}")
                     .format(**result["parked"])))
    if errors:
        rows.append(("ERROR", iface_("Errors: {count}").format(count=errors)))
    if holder is None:
        rows.append(("INFO", iface_("Not applied to this scene yet")))
    elif holder != tree:
        rows.append(("INFO", iface_("This scene is set by '{name}'").format(name=holder.name)))
    elif tree.auto_apply and result is not None and result["loses"]:
        rows.append(("ERROR", iface_("Auto Apply waits: Apply would delete {items}").format(
            items="; ".join(result["loses"]))))
    elif tree.auto_apply and result is not None and redirect_lines(result.get("connection", [])):
        rows.append(("ERROR", iface_("Auto Apply waits: Apply would change where the solver runs")))
    elif not errors:
        rows.append({"APPLIED": ("CHECKMARK", iface_("Applied")),
                     "EDITED": ("FILE_REFRESH", iface_("Edited since Apply"))}.get(
                         _state(scene, tree), ("INFO", iface_("This scene's graph"))))
    if tree.auto_apply and holder != tree:
        rows.append(("INFO", iface_("Auto Apply starts after you press Apply")))
    return rows


def _draw_header(self, context):
    tree = _tree(context)
    if tree is None:
        return
    row = self.layout.row(align=True)
    if not _has_nodes(tree):
        row.operator("ppf_nodes.add_starter", icon="ADD")
        return
    row.operator("ppf_nodes.apply", icon="CHECKMARK")
    row.prop(tree, "auto_apply", toggle=True)
    icon, text = status(context.scene, tree)[0]
    self.layout.label(text=text, icon=icon, translate=False)


def _add_recipe(operator, context, where):
    from .graph import edited
    from .tree import read_graph, write_graph

    tree = _tree(context)
    before = set(tree.nodes.keys())
    try:
        write_graph(tree, edited(catalog(), read_graph(tree), [{"op": "recipe", "recipe": operator.recipe, **where}]))
    except GraphError as exc:
        operator.report({"ERROR"}, str(exc))
        return {"CANCELLED"}
    for node in tree.nodes:
        node.select = node.name not in before
    if operator.recipe == "painted":
        _paint_with_active_group(context, [n for n in tree.nodes if n.name not in before])
    return {"FINISHED"}


def _paint_with_active_group(context, added):
    """Name in a new Painted Weights recipe the vertex group being painted."""
    from .tree import set_socket_value

    obj = context.view_layer.objects.active
    group = obj.vertex_groups.active if obj is not None and obj.type == "MESH" else None
    if group is None:
        return
    for node in added:
        if node.type_id == "vertex_attribute":
            set_socket_value(next(s for s in node.inputs if s.identifier == "name"), group.name)


# [feature] op:ppf_nodes.add_recipe
@refuse_when_unavailable
class NODES_OT_AddRecipe(_TreeOperator, bpy.types.Operator):
    """Add the nodes of a ready-made weight map, wired into this input"""

    bl_idname = "ppf_nodes.add_recipe"
    bl_label = "Add Map Recipe"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_AddRecipe.recipe
    recipe: EnumProperty(  # pyright: ignore
        name="Recipe", items=[(r.id, r.label, r.description) for r in RECIPES])
    # [feature] prop:NODES_OT_AddRecipe.node
    node: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:NODES_OT_AddRecipe.socket
    socket: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    @classmethod
    def description(cls, context, properties):
        return iface_(named(properties.recipe).description)

    def execute(self, context):
        return _add_recipe(self, context, {"to": f"{self.node}.{self.socket}"} if self.node else {
            "location": list(context.space_data.cursor_location)})


# [feature] op:ppf_nodes.add_force
@refuse_when_unavailable
class NODES_OT_AddForce(_TreeOperator, bpy.types.Operator):
    """Add the nodes of a ready-made force, wired into Solver Output"""

    bl_idname = "ppf_nodes.add_force"
    bl_label = "Add Force Recipe"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_AddForce.recipe
    recipe: EnumProperty(  # pyright: ignore
        name="Recipe", items=[(r.id, r.label, r.description) for r in FORCE_RECIPES])

    @classmethod
    def description(cls, context, properties):
        return iface_(named(properties.recipe).description)

    def execute(self, context):
        return _add_recipe(self, context, {"location": list(context.space_data.cursor_location)})


# [feature] op:ppf_nodes.add_actions
@refuse_when_unavailable
class NODES_OT_AddActions(_TreeOperator, bpy.types.Operator):
    """Add a ready-made chain of actions, wired into Solver Output"""

    bl_idname = "ppf_nodes.add_actions"
    bl_label = "Add Action Chain"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:NODES_OT_AddActions.recipe
    recipe: EnumProperty(  # pyright: ignore
        name="Recipe", items=[(r.id, r.label, r.description) for r in ACTION_RECIPES])

    @classmethod
    def description(cls, context, properties):
        return iface_(named(properties.recipe).description)

    def execute(self, context):
        return _add_recipe(self, context, {"location": list(context.space_data.cursor_location)})


# [feature] op:ppf_nodes.check
@refuse_when_unavailable
class NODES_OT_Check(SteppedOperator, _TreeOperator, bpy.types.Operator):
    """List what Apply would change, and mark the nodes that have an error"""

    bl_idname = "ppf_nodes.check"
    bl_label = "Check"

    def steps(self, context, job):
        from .service import check_steps

        tree = _tree(context)
        result = yield from check_steps(tree, job=job)
        checked[tree.session_uid] = result
        result["scene_uid"] = context.scene.session_uid
        if not result["valid"]:
            told(self).report({"ERROR"}, result["errors"][0]["message"])
            return {"CANCELLED"}
        # [feature] msg:NODES_OT_Check.changes_to_apply
        told(self).report({"INFO"}, iface_("{count} changes to apply").format(count=len(result["changes"])))
        return {"FINISHED"}


def _shown(result: dict) -> str:
    """What an Apply confirmation is about, to compare on its OK."""
    return json.dumps([result["connection"], result["loses"], result["replaces"]], default=str)


def _draw_asks(layout, context, data: str, question: str) -> None:
    """A confirmation's question and what review.rows made of its steps."""
    from .review import fitting

    fits = fitting(context, _DIALOG_WIDTH)
    shown = json.loads(data or "{}")
    column = layout.column()

    def say(into, text, icon="NONE"):
        for at, row in enumerate(wrapped_line(text, fits)):
            into.label(text=row, icon=icon if at == 0 else "BLANK1" if icon != "NONE" else "NONE", translate=False)

    say(column.column(align=True), question, "ERROR")
    for name, reason, lines, more in shown.get("blocks", ()):
        box = column.box().column(align=True)
        say(box, iface_("{step}: {reason}").format(step=name, reason=iface_(_REASONS[reason])))
        for line in lines:
            box.label(text=line, translate=False)
        if more:
            say(box, iface_("{count} more lines are not shown").format(count=more), "ERROR")
    if shown.get("steps"):
        say(column.column(align=True), iface_("{count} more steps are not shown").format(count=shown["steps"]), "ERROR")
    if shown.get("text"):
        say(column.column(align=True),
            iface_("Not all fits here. Cancel and read the text '{name}' first").format(name=shown["text"]), "ERROR")


#: How far the progress bar is when the check before an Apply is done.
_CHECKED = 0.2


# [feature] op:ppf_nodes.apply
@refuse_when_unavailable
class NODES_OT_Apply(SteppedOperator, _TreeOperator, bpy.types.Operator):
    """Write this graph's setup to the scene"""

    bl_idname = "ppf_nodes.apply"
    bl_label = "Apply"
    bl_options = {"REGISTER", "UNDO"}

    # What the confirmation showed (_shown), so nothing else is written on its OK.
    # [feature] prop:NODES_OT_Apply.shown
    shown: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # What that confirmation lists, as JSON.
    # [feature] prop:NODES_OT_Apply.asks
    asks: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # The message of a confirmation that lists nothing.
    # [feature] prop:NODES_OT_Apply.said
    said: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    #: The check the button makes before it asks or writes is under way.
    _asking = False
    #: A confirmation that check found is wanted and not yet open.
    _confirm = False

    @classmethod
    def poll(cls, context):
        from .passes import step_refusal

        if refusal := step_refusal():
            cls.poll_message_set(refusal)
            return False
        return super().poll(context)

    def invoke(self, context, event):
        self._from_ui = True
        # A check that did not end in its first slice opens its confirmation
        # by pressing the button again, with what it is to ask.
        if self.shown:
            return self._ask(context, event)
        self._asking = True
        status = self.execute(context)
        if status != {"RUNNING_MODAL"} and self._confirm:
            return self._ask(context, event)
        return status

    def modal(self, context, event):
        place = context.window, context.area, context.region
        status = super().modal(context, event)
        if self._confirm and status not in ({"RUNNING_MODAL"}, {"PASS_THROUGH"}):
            self._confirm = False
            _ask_later(place, {"shown": self.shown, "asks": self.asks, "said": self.said})
        return status

    def _ask(self, context, event):
        self._confirm = False
        if self.asks:
            return context.window_manager.invoke_props_dialog(
                self, width=_DIALOG_WIDTH, title="Apply", confirm_text="Apply", cancel_default=True)
        return context.window_manager.invoke_confirm(
            self, event, title="Apply", message=self.said, icon="WARNING")

    def draw(self, context):
        if self.asks:
            _draw_asks(self.layout, context, self.asks,
                       iface_("Apply these changes? A graph can come with a file from someone else."))

    def steps(self, context, job):
        from .review import rows
        from .service import apply_steps, check_steps

        tree = _tree(context)
        asking, self._asking = self._asking, False
        if asking:
            result = yield from check_steps(tree, visit=True, job=job, span=(0.0, _CHECKED))
            redirect = redirect_lines(result["connection"])
            said = [iface_("This deletes {items}").format(items="; ".join(result["loses"]))] if result["loses"] else []
            if result["replaces"]:
                said.append(iface_("This replaces the setup another graph wrote to this scene"))
            if redirect:
                asks = [(iface_("Connection"), "connect", redirect)]
                if result["loses"]:
                    asks.append((iface_("Fetched Animation"), "delete",
                                 [f"Deletes {item}" for item in result["loses"]]))
                if result["replaces"]:
                    asks.append((iface_("Scene"), "change",
                                 [iface_("This replaces the setup another graph wrote to this scene")]))
                self.asks = rows(context, asks)
            if redirect or said:
                self.shown, self.said = _shown(result), join(". ", said) if said else ""
                self._confirm = True
                return {"CANCELLED"}
        else:
            self.asks = ""  # the confirmation is over, so the redo panel does not draw it
            if self.shown:
                result = yield from check_steps(tree, visit=True, job=job, span=(0.0, _CHECKED))
                if _shown(result) != self.shown:
                    # [feature] msg:NODES_OT_Apply.what_apply_would_do_is_not
                    told(self).report({"ERROR"}, iface_("What Apply would do is not what was shown; press Apply again"))
                    return {"CANCELLED"}
        checked.pop(tree.session_uid, None)

        def on_write():
            job.wrote = True
        try:
            # After a check, the bar goes on from where that left it.
            span = (_CHECKED if asking or self.shown else 0.0, 1.0)
            result = yield from apply_steps(tree, on_write=on_write, job=job, span=span)
        except GraphError as exc:
            told(self).report({"ERROR"}, str(exc))
            # What came before the refusal stays, so it needs its undo step.
            return {"FINISHED"} if job.wrote else {"CANCELLED"}
        told(self).report({"INFO"}, iface_("{count} changes applied").format(count=result["change_count"]))
        # A warning that is no node's is drawn nowhere else.
        if said := [w["message"] for w in result["warnings"] if not w["node"]]:
            told(self).report({"WARNING"}, join("; ", said))
        return {"FINISHED"}


def _ask_later(place, properties) -> None:
    """Press Apply where it was pressed, to open its confirmation. A modal
    that is ending cannot open one itself."""
    window, area, region = place

    def ask():
        if window in bpy.context.window_manager.windows.values() and area in window.screen.areas.values():
            with bpy.context.temp_override(window=window, area=area, region=region):
                if bpy.ops.ppf_nodes.apply.poll():
                    bpy.ops.ppf_nodes.apply("INVOKE_DEFAULT", **properties)
    once(ask, first_interval=0.0)


def _frame_when_drawn(window, area) -> None:
    """Bring a whole graph just put in *area* into view. A node has no size
    until the editor has drawn it, so this waits for that draw."""
    def frame():
        if window in bpy.context.window_manager.windows.values() and area in window.screen.areas.values():
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if region is not None and area.type == "NODE_EDITOR":
                with bpy.context.temp_override(window=window, area=area, region=region):
                    bpy.ops.node.view_all()
    once(frame, first_interval=0.1)


# [feature] op:ppf_nodes.graph_from_scene
class NODES_OT_FromScene(SteppedOperator, bpy.types.Operator):
    """Make a graph that describes the setup this scene has now, and let it manage that setup"""

    bl_idname = "ppf_nodes.graph_from_scene"
    bl_label = "Graph from Scene"
    bl_options = {"REGISTER", "UNDO"}

    def steps(self, context, job):
        from .scene_graph import graph_from_scene_steps

        scene = context.scene
        held = scene_nodes(scene).tree
        try:
            tree, left = yield from graph_from_scene_steps(scene.name, job=job)
        except GraphError as exc:
            told(self).report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        job.wrote = True
        if context.space_data is not None and context.space_data.type == "NODE_EDITOR":
            context.space_data.node_tree = tree
            _frame_when_drawn(context.window, context.area)
        if held is not None:
            # [feature] msg:NODES_OT_FromScene.now_manages_this_scene_instead_of
            told(self).report({"WARNING"}, iface_("{new} now manages this scene instead of {old}").format(
                new=tree.name, old=held.name))
        if left:
            # [feature] msg:NODES_OT_FromScene.not_in_the_graph
            told(self).report({"WARNING"}, iface_("Not in the graph: {items}").format(items="; ".join(left)))
        return {"FINISHED"}


# [feature] op:ppf_nodes.run_actions
@refuse_when_unavailable
class NODES_OT_RunActions(_TreeOperator, bpy.types.Operator):
    """Run the graph's Action nodes in order. It asks first about a step that runs code, deletes or changes things"""

    bl_idname = "ppf_nodes.run_actions"
    bl_label = "Run Actions"

    @classmethod
    def poll(cls, context):
        from .actions import running

        return _tree(context) is not None and not running()

    # The plan the confirmation showed, so that nothing else runs on its OK.
    # [feature] prop:NODES_OT_RunActions.shown
    shown: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # What the confirmation lists, as JSON.
    # [feature] prop:NODES_OT_RunActions.asks
    asks: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    def invoke(self, context, event):
        from .actions import prepare
        from .review import rows

        try:
            plan = prepare(_tree(context), confirmed=True)
        except GraphError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.shown = plan.key()
        if not plan.asks:
            return self.execute(context)
        self.asks = rows(context, plan.asks)
        return context.window_manager.invoke_props_dialog(
            self, width=_DIALOG_WIDTH, title="Run Actions", confirm_text="Run", cancel_default=True)

    def draw(self, context):
        _draw_asks(self.layout, context, self.asks,
                   iface_("Run these steps? A graph can come with a file from someone else."))

    def execute(self, context):
        from .actions import prepare, start

        tree = _tree(context)
        try:
            # A script calling the operator has no dialog and is given what MCP is.
            plan = prepare(tree, confirmed=bool(self.shown))
            if self.shown and plan.key() != self.shown:
                # [feature] msg:NODES_OT_RunActions.the_graph_or_the_scene_changed
                self.report({"ERROR"}, iface_("The graph or the scene changed; press Run Actions again"))
                return {"CANCELLED"}
            start(tree, plan)
        except GraphError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


# [feature] op:ppf_nodes.copy_results
# [node] none: copies what the run's Action nodes answered
@refuse_when_unavailable
class NODES_OT_CopyResults(bpy.types.Operator):
    """Copy what the steps of the last run answered, in full, as JSON"""

    bl_idname = "ppf_nodes.copy_results"
    bl_label = "Copy Results"

    @classmethod
    def poll(cls, context):
        from .actions import status

        return bool(status().get("done"))

    def execute(self, context):
        from .actions import results_text

        context.window_manager.clipboard = results_text()
        return {"FINISHED"}


# [feature] op:ppf_nodes.cancel_actions
@refuse_when_unavailable
class NODES_OT_CancelActions(bpy.types.Operator):
    """Stop the actions and end the work under way: a transfer, simulation, bake or capture"""

    bl_idname = "ppf_nodes.cancel_actions"
    bl_label = "Cancel Current"

    @classmethod
    def poll(cls, context):
        from .actions import running

        return running()

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(
            self, event, title="Cancel Current", message=iface_("This ends the work under way"), icon="WARNING")

    def execute(self, context):
        from .actions import cancel

        try:
            cancel()
        except GraphError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


# [feature] op:ppf_nodes.stop_actions
@refuse_when_unavailable
class NODES_OT_StopActions(bpy.types.Operator):
    """Start no further action. What is running goes on"""

    bl_idname = "ppf_nodes.stop_actions"
    bl_label = "Stop Actions"

    @classmethod
    def poll(cls, context):
        from .actions import running

        return running()

    def execute(self, context):
        from .actions import stop

        stop()
        return {"FINISHED"}


# [feature] panel:NODES_PT_ppf_setup
class NODES_PT_Setup(bpy.types.Panel):
    bl_idname = "NODES_PT_ppf_setup"
    bl_label = "Contact Solver Setup"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Solver"

    @classmethod
    def poll(cls, context):
        return context.space_data.tree_type == TREE_ID

    def draw(self, context):
        from . import actions

        layout, tree = self.layout, _tree(context)
        layout.operator("ppf_nodes.graph_from_scene", icon="IMPORT")
        if tree is None:
            return
        if not _has_nodes(tree):
            layout.operator("ppf_nodes.add_starter", icon="ADD")
        layout.operator("ppf_nodes.use_selected", icon="RESTRICT_SELECT_OFF")
        row = layout.row(align=True)
        row.operator("ppf_nodes.check", icon="VIEWZOOM")
        row.operator("ppf_nodes.apply", icon="CHECKMARK")
        layout.prop(tree, "auto_apply")
        width = context.region.width / ui_scale(context)
        for icon, text in status(context.scene, tree):
            wrapped(layout, text, width, icon)
        result = _checked(context.scene, tree)
        if result is not None:
            box = layout.box()
            rows = [("ERROR", e["node"], e["message"]) for e in result["errors"]] \
                + [("INFO", w["node"], w["message"]) for w in result["warnings"]] \
                + [("DOT", "", c["change"]) for c in result["changes"]]
            for icon, node_id, text in rows[:20]:
                node = tree.nodes.get(shown_node(node_id))
                if node is None:
                    wrapped(box, text, width - 20, icon)
                    continue
                row = box.row(align=True)
                wrapped(row, f"{node.label or node.name}: {text}", width - 45, icon)
                row.operator("ppf_nodes.show_node", text="", icon="VIEWZOOM", emboss=False).node = node.name
            if len(rows) > 20:
                box.label(text=iface_("and {count} more").format(count=len(rows) - 20), translate=False)
            if not rows:
                box.label(text="Nothing to change")
        row = layout.row(align=True)
        row.operator("ppf_nodes.run_actions", icon="PLAY")
        row.operator("ppf_nodes.stop_actions", icon="SNAP_FACE")
        if actions.running():
            layout.operator("ppf_nodes.cancel_actions", icon="CANCEL")
        for icon, text in actions.status_lines(tree.name):
            wrapped(layout, text, width, icon)
        if actions.has_results(tree.name):
            layout.operator("ppf_nodes.copy_results", icon="COPYDOWN")
        failed = actions.failed_node(tree.name)
        if tree.nodes.get(failed) is not None:
            layout.operator("ppf_nodes.show_node", icon="VIEWZOOM").node = failed


# ---------------------------------------------------------------------------
# Add menu
# ---------------------------------------------------------------------------

_menus: list = []
_menus_of_actions: list = []  # One per category of catalog.ACTION_MENU.


def _menu_class(category, types):
    def draw(self, context):
        for node_type in types:
            add = self.layout.operator("node.add_node", text=node_type.label)
            add.type, add.use_transform = NODE_PREFIX + node_type.id, True

    name = "NODE_MT_ppf_" + "".join(c if c.isalnum() else "_" for c in category.lower())
    return type(name, (bpy.types.Menu,), {"bl_idname": name, "bl_label": category, "draw": draw})


class NODE_MT_ppf_map_recipes(bpy.types.Menu):
    bl_idname = "NODE_MT_ppf_map_recipes"
    bl_label = "Map Recipes"

    def draw(self, context):
        for recipe in RECIPES:
            self.layout.operator("ppf_nodes.add_recipe", text=recipe.label).recipe = recipe.id


class NODE_MT_ppf_force_recipes(bpy.types.Menu):
    bl_idname = "NODE_MT_ppf_force_recipes"
    bl_label = "Force Recipes"

    def draw(self, context):
        for recipe in FORCE_RECIPES:
            self.layout.operator("ppf_nodes.add_force", text=recipe.label).recipe = recipe.id


# The Action nodes this menu offers with their tool already chosen.
_ACTION_PRESETS = (
    "connect", "start_remote_server", "transfer_data", "update_params", "run_simulation", "resume_simulation",
    "fetch_animation", "restore_original_meshes", "bake_all_animation", "export_usd", "terminate_simulation",
)


class NODE_MT_ppf_common_actions(bpy.types.Menu):
    bl_idname = "NODE_MT_ppf_common_actions"
    bl_label = "Common Actions"

    def draw(self, context):
        for tool in _ACTION_PRESETS:
            _add_action(self.layout, tool)
        self.layout.separator()
        for recipe in ACTION_RECIPES:
            self.layout.operator("ppf_nodes.add_actions", text=recipe.label).recipe = recipe.id


def _add_action(layout, tool: str) -> None:
    """A menu entry adding an Action node with *tool* chosen."""
    from .actions import title

    add = layout.operator("node.add_node", text=title(tool))
    add.type, add.use_transform = NODE_PREFIX + "action", True
    setting = add.settings.add()
    setting.name, setting.value = "p_tool", repr(tool)


def _action_menu_name(category: str) -> str:
    return "NODE_MT_ppf_actions_" + "".join(c if c.isalnum() else "_" for c in category.lower())


def _action_menu_class(category, tools):
    def draw(self, context):
        for tool in tools:
            _add_action(self.layout, tool)

    name = _action_menu_name(category)
    return type(name, (bpy.types.Menu,), {"bl_idname": name, "bl_label": category, "draw": draw})


class NODE_MT_ppf_all_actions(bpy.types.Menu):
    bl_idname = "NODE_MT_ppf_all_actions"
    bl_label = "All Actions"

    def draw(self, context):
        for category, _ in ACTION_MENU:
            self.layout.menu(_action_menu_name(category))


def _draw_add_menu(self, context):
    if context.space_data.tree_type == TREE_ID:
        for menu in _menus:
            self.layout.menu(menu.bl_idname)
        self.layout.separator()
        self.layout.menu(NODE_MT_ppf_map_recipes.bl_idname)
        self.layout.menu(NODE_MT_ppf_force_recipes.bl_idname)
        self.layout.menu(NODE_MT_ppf_common_actions.bl_idname)
        self.layout.menu(NODE_MT_ppf_all_actions.bl_idname)


# ---------------------------------------------------------------------------
# Auto Apply
# ---------------------------------------------------------------------------


# The starting frame a held Auto Apply waits for the timeline to reach.
_waits_for: list = []


@persistent
def _resume_auto_apply(scene, depsgraph=None):
    if _waits_for and (scene.frame_current, scene.frame_subframe) == (_waits_for[0], 0.0):
        _waits_for.clear()
        schedule_auto_apply()


def schedule_auto_apply() -> None:
    if bpy.app.timers.is_registered(_auto_apply):
        bpy.app.timers.unregister(_auto_apply)
    bpy.app.timers.register(_auto_apply, first_interval=_AUTO_DELAY_S)


def _auto_apply():
    from ..core.timer_failures import report_timer_failure

    try:
        return _auto_apply_now()
    except Exception as exc:  # noqa: BLE001 - reported, and the next edit schedules it again
        report_timer_failure("applying a node graph", exc, repeating=False)
        return None


def _refresh_map() -> None:
    from . import map_view

    if map_view.shown:
        seen = map_view.shown_tree()
        if seen is None:
            map_view.hide()
        else:
            map_view.refresh(seen)


def _auto_apply_now():
    from ..mcp.undo_steps import user_operator_running
    from . import actions, passes
    from .service import apply, check

    # An Apply between a run's steps or passes is refused; wait the run out.
    if user_operator_running() is not None or actions.running() or passes.running():
        return _AUTO_DELAY_S
    _refresh_map()
    tree = scene_nodes().tree
    if tree is None or not tree.auto_apply:
        # The first Apply is pressed: it says which scene the graph is of.
        return None
    result = checked[tree.session_uid] = check(tree)
    result["scene_uid"] = bpy.context.scene.session_uid
    _waits_for[:] = [result["parked"]["frame"]] if "parked" in result else []
    if result["valid"] and result["changes"] and not result["loses"] and not redirect_lines(result["connection"]):
        try:
            apply(tree, visit=False)
        except GraphError as exc:
            result["errors"].append(exc.report())
        else:
            result["changes"] = []
        checked[tree.session_uid] = result
        window = bpy.context.window or bpy.context.window_manager.windows[0]
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.undo_push(message="Auto Apply")
    return None


_classes = (
    NODES_OT_AddSetting, NODES_OT_RemoveSetting, NODES_OT_ShowMap, NODES_OT_AddRecipe, NODES_OT_AddForce, NODE_MT_ppf_map_recipes,
    NODE_MT_ppf_force_recipes,
    NODES_OT_UseSelected, NODES_OT_AddObjects, NODES_OT_AddObjectRow, NODES_OT_RemoveObject, NODES_OT_SetValue,
    NODES_OT_SelectObjects, NODES_OT_Check, NODES_OT_Apply,
    NODES_OT_FromScene, NODES_OT_AddStarter, NODES_OT_ShowNode, NODES_OT_Detach,
    NODES_OT_RunActions, NODES_OT_StopActions, NODES_OT_CancelActions, NODES_OT_CopyResults, NODES_OT_AddActions,
    NODES_PT_Setup, NODE_MT_ppf_common_actions, NODE_MT_ppf_all_actions,
)


@persistent
def _forget_after_undo(_scene=None, _depsgraph=None):
    """An undo takes the graph and the scene back past what was found out."""
    forget_reports()
    # Blender updates the trees it restores, which schedules an Auto Apply.
    # Running it would push an undo step, so Undo could not get past the last
    # edit, and Redo would be gone. The next edit applies.
    if bpy.app.timers.is_registered(_auto_apply):
        bpy.app.timers.unregister(_auto_apply)
    once(_refresh_map)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    rank = {name: at for at, name in enumerate(_CATEGORY_ORDER)}
    for category, types in sorted(categories(catalog()).items(), key=lambda row: rank.get(row[0], len(rank))):
        _menus.append(_menu_class(category, types))
        bpy.utils.register_class(_menus[-1])
    for category, tools in ACTION_MENU:
        _menus_of_actions.append(_action_menu_class(category, tools))
        bpy.utils.register_class(_menus_of_actions[-1])
    bpy.types.NODE_MT_add.append(_draw_add_menu)
    bpy.types.NODE_HT_header.append(_draw_header)
    bpy.app.handlers.undo_post.append(_forget_after_undo)
    bpy.app.handlers.redo_post.append(_forget_after_undo)
    bpy.app.handlers.frame_change_post.append(_resume_auto_apply)


def unregister():
    if bpy.app.timers.is_registered(_auto_apply):
        bpy.app.timers.unregister(_auto_apply)
    _waits_for.clear()
    for handler in [h for h in bpy.app.handlers.frame_change_post if h.__name__ == _resume_auto_apply.__name__]:
        bpy.app.handlers.frame_change_post.remove(handler)
    bpy.types.NODE_MT_add.remove(_draw_add_menu)
    bpy.types.NODE_HT_header.remove(_draw_header)
    for rows in (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post):
        for handler in [h for h in rows if h.__name__ == _forget_after_undo.__name__]:
            rows.remove(handler)
    for menus in (_menus, _menus_of_actions):
        while menus:
            bpy.utils.unregister_class(menus.pop())
    from ..ui.dynamics.utils import unregister_classes

    # Ends a running modal first: Blender frees one of an unregistered class
    # without calling its cancel().
    unregister_classes(_classes)
    forget_checks()
