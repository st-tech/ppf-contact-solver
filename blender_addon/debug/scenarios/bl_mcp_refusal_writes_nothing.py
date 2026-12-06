# File: scenarios/bl_mcp_refusal_writes_nothing.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An MCP group call answered with an error leaves the group as it was.
#
# Background: two handlers wrote part of a call and then raised.
# set_group_material_properties wrote each parameter in turn, so a value of
# the wrong type (a string for a checkbox) was refused after the parameters
# before it had landed. add_objects_to_group ran the Add Objects operator,
# which skips a Linked Duplicate with an error but assigns the rest of the
# selection, so the call failed with the other objects already in the group.
#
#   A. material_type_error_writes_nothing: {"friction": 0.25,
#      "enable_inflate": "yes"} is refused and friction keeps its value.
#   B. linked_duplicate_refuses_whole_add: adding a plain mesh and a Linked
#      Duplicate in one call is refused, the group stays empty and the
#      selection is left as it was.
#
# Pure UI scenario: no server, no solver, no transfer. The handlers are
# called in process, as the MCP server dispatches them.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    handlers = __import__(pkg + ".mcp.handlers.group", fromlist=["create_group"])

    def mesh(name, data=None):
        if data is None:
            data = bpy.data.meshes.new(name)
            data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    made = handlers.create_group({"name": "Cloth", "type": "SHELL"})
    uuid = made["group_uuid"]
    group = handlers.get_active_group_by_uuid_helper(uuid)

    before = group.friction
    reply = handlers.set_group_material_properties(
        {"group_uuid": uuid,
         "properties": {"friction": 0.25, "enable_inflate": "yes"}})
    result["checks"]["A_material_type_error_writes_nothing"] = {
        "ok": reply.get("status") == "error"
        and "enable_inflate" in reply.get("message", "")
        and group.friction == before
        and group.enable_inflate is False,
        "details": {"reply": reply, "friction_before": before,
                    "friction_after": group.friction},
    }

    plain = mesh("Plain")
    source = mesh("Source")
    linked = mesh("Linked", source.data)
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj is source)
    reply = handlers.add_objects_to_group(
        {"group_uuid": uuid, "object_names": ["Plain", "Linked"]})
    assigned = [a.name for a in group.assigned_objects]
    selected = sorted(o.name for o in bpy.context.selected_objects)
    result["checks"]["B_linked_duplicate_refuses_whole_add"] = {
        "ok": reply.get("status") == "error"
        and "Linked Duplicate" in reply.get("message", "")
        and assigned == []
        and selected == ["Source"],
        "details": {"reply": reply, "assigned": assigned, "selected": selected},
    }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
