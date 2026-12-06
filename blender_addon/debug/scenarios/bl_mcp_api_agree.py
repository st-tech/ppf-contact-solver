# File: scenarios/bl_mcp_api_agree.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An MCP reply states what was written, and the scripting API reads a value
# the way MCP reads it.
#
# Background: add_objects_to_group checked each name against the groups'
# members before any was added, so a name given twice passed both times: the
# operator assigned the object once while the reply said "Added 2" and listed
# it twice. The zozo_contact_solver.set operator, behind solver.param, read a
# checkbox from text as on only for "true", "1" or "yes", so "on" set it off
# where set_scene_parameters sets it on, and a typo set it off silently.
#
#   A. repeated_name_added_once: ["A", "A"] assigns A once and the reply
#      says so.
#   B. set_reads_booleans_as_mcp: set_scene_parameters reads disable_contact
#      "on" as on, and so does zozo_contact_solver.set; " True " sets it on,
#      "off" sets it off, and "maybe" is refused with the checkbox left as
#      it was.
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
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    data = bpy.data.meshes.new("A")
    data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new("A", data)
    bpy.context.scene.collection.objects.link(obj)

    made = handlers.create_group({"name": "Cloth", "type": "SHELL"})
    uuid = made["group_uuid"]
    group = handlers.get_active_group_by_uuid_helper(uuid)
    reply = handlers.add_objects_to_group(
        {"group_uuid": uuid, "object_names": ["A", "A"]})
    assigned = [a.name for a in group.assigned_objects]
    added = [o["name"] for o in reply.get("added_objects", [])]
    result["checks"]["A_repeated_name_added_once"] = {
        "ok": reply.get("status") == "success"
        and assigned == ["A"]
        and added == ["A"]
        and reply.get("message", "").startswith("Added 1 "),
        "details": {"reply": reply, "assigned": assigned},
    }

    state = groups.get_addon_data(bpy.context.scene).state
    seen = []

    def put(text):
        try:
            bpy.ops.zozo_contact_solver.set(key="disable_contact", value=text)
            refused = False
        except RuntimeError:
            refused = True
        seen.append([text, refused, bool(state.disable_contact)])
        return refused

    remote = __import__(pkg + ".mcp.handlers.remote", fromlist=["set_scene_parameters"])
    state.disable_contact = False
    mcp_reply = remote.set_scene_parameters({"disable_contact": "on"})
    seen.append(["mcp on", mcp_reply.get("status"), bool(state.disable_contact)])
    ok = mcp_reply.get("status") == "success" and state.disable_contact is True
    state.disable_contact = False
    ok = ok and not put("on") and state.disable_contact is True
    state.disable_contact = False
    ok = ok and not put(" True ") and state.disable_contact is True
    ok = ok and not put("off") and state.disable_contact is False
    state.disable_contact = True
    ok = ok and put("maybe") and state.disable_contact is True
    result["checks"]["B_set_reads_booleans_as_mcp"] = {
        "ok": ok,
        "details": {"text_refused_value": seen},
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
