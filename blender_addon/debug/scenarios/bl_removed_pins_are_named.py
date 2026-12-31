# File: scenarios/bl_removed_pins_are_named.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Pins that leave a group with their object are named.
#
# Background: joining a pinned member into another object (Ctrl+J), or
# deleting it, ends its membership, and its pins went with it without a word.
#
#   A. join_names_the_pins: the joined-away member and its pin are noted on
#      the group, and get_group_material_properties reports the note.
#   B. unpinned_member_is_silent: deleting a member without pins notes
#      nothing more.
#   C. dismiss_clears_the_note: Dismiss Note removes it.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# The operator is a stepped one, which needs the window's event loop.
NEEDS_EVENT_LOOP = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    group_ops = __import__(pkg + ".ui.dynamics.group_ops", fromlist=["x"])
    removed = __import__(pkg + ".ui.dynamics.removed_pins", fromlist=["x"])
    registry = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()

    def mesh(name, x, pinned):
        data = bpy.data.meshes.new(name)
        data.from_pydata([(x, 0, 0), (x + 1, 0, 0), (x + 1, 1, 0), (x, 1, 0)], [], [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        if pinned:
            obj.vertex_groups.new(name="pin").add([0], 1.0, "REPLACE")
        return obj

    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)
    keep, gone, plain = mesh("Keep", 0, False), mesh("Gone", 2, True), mesh("Plain", 4, False)

    bpy.ops.object.create_group()
    scene = bpy.context.scene
    uid = scene.zozo_contact_solver.state.current_group_uuid
    group = groups_mod.get_active_group_by_uuid(scene, uid)
    group.object_type = "SHELL"
    slot = groups_mod.get_group_slot_index(scene, uid)
    with bpy.context.temp_override(selected_objects=[keep, gone, plain]):
        bpy.ops.object.add_objects_to_group(group_index=slot)
    registry["add_pin_vertex_group"]["func"](
        {"group_uuid": uid, "vertex_group_identifier": "[Gone][pin]"})
    pinned_before = [p.name for p in group.pin_vertex_groups]

    with bpy.context.temp_override(
            active_object=keep, selected_objects=[keep, gone], selected_editable_objects=[keep, gone]):
        bpy.ops.object.join()
    group_ops._apply_cleanup()
    notes = removed.removed_pin_notes(scene, uid)
    told = registry["get_group_material_properties"]["func"]({"group_uuid": uid})["notes"]
    mcp_check(result, "A_join_names_the_pins",
              pinned_before == ["[Gone][pin]"] and len(group.pin_vertex_groups) == 0
              and [n[2] for n in notes] == [{"name": "Gone", "pins": "pin"}]
              and any("Gone" in str(n) and "pin" in str(n) for n in told),
              {"before": pinned_before, "notes": notes, "told": told})

    bpy.data.objects.remove(plain)
    group_ops._apply_cleanup()
    mcp_check(result, "B_unpinned_member_is_silent",
              len(group.assigned_objects) == 1 and len(removed.removed_pin_notes(scene)) == 1,
              removed.removed_pin_notes(scene))

    bpy.ops.object.dismiss_removed_pins_note(group_uuid=uid)
    mcp_check(result, "C_dismiss_clears_the_note", removed.removed_pin_notes(scene) == [],
              removed.removed_pin_notes(scene))

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
