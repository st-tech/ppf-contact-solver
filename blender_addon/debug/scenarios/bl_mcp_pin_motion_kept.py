# File: scenarios/bl_mcp_pin_motion_kept.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A keyframed or captured pin keeps the row its motion is encoded through.
#
# Assertions:
#   A. paste_keeps_a_keyframed_pin -- paste_pin_operations and the panel's
#      Paste button refuse a keyframed pin and leave its row.
#   B. profile_keeps_a_keyframed_pin -- load_profile PIN, the panel's Reload
#      button and the dropdown leave its row.
#   C. motion_is_not_copied -- operations copied or saved from a keyframed pin
#      are refused on another pin.
#   D. captured_row_is_kept -- remove_pin_operation, clear_pin_operations and
#      the panel's Remove button refuse a captured pin's motion row.
#   E. ordinary_pins_still_take_them -- paste, load and remove work on a pin
#      with no motion of its own.
#   F. an_embedded_pin_with_motion_is_kept -- a material entry carrying pin
#      operations keeps such a pin, reports it, and applies the rest.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# Drives the add-on's MCP server only and never asks the solver to step.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    actual_port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % actual_port

    request_ids = [0]

    def call(name, arguments=None):
        request_ids[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {},
                                 request_id=request_ids[0])
        return payload

    def panel(operator, **kwargs):
        try:
            return sorted(operator("EXEC_DEFAULT", **kwargs))
        except RuntimeError as exc:
            return str(exc)

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_grid_add(size=1.0, x_subdivisions=3, y_subdivisions=3)
    sheet = bpy.context.active_object
    sheet.name = "Sheet"
    for index, name in enumerate(("plain", "keyed", "taken")):
        sheet.vertex_groups.new(name=name).add([index], 1.0, "REPLACE")
    group = call("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Sheet"]})
    pins = {}
    for name in ("plain", "keyed", "taken"):
        pins[name] = {"group_uuid": group, "vertex_group_identifier": "Sheet::" + name}
        call("add_pin_vertex_group", pins[name])
    models = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    data = models.get_addon_data(bpy.context.scene).object_group_0

    def rows(index):
        return [op.op_type for op in data.pin_vertex_groups[index].operations]

    call("add_pin_operation", dict(pins["plain"], op_type="MOVE_BY"))
    call("add_pin_keyframe", pins["keyed"])
    folder = tempfile.mkdtemp(prefix="ppf_pin_")
    moving = os.path.join(folder, "move.toml")
    keyed_file = os.path.join(folder, "keyed.toml")
    call("save_profile", dict(pins["plain"], kind="PIN", name="Move", path=moving))
    call("save_profile", dict(pins["keyed"], kind="PIN", name="Keyed", path=keyed_file))

    call("copy_pin_operations", pins["plain"])
    over_mcp = call("paste_pin_operations", pins["keyed"])
    data.pin_vertex_groups_index = 1
    button = panel(bpy.ops.object.paste_pin_ops, group_index=0)
    mcp_check(result, "A_paste_keeps_a_keyframed_pin",
              over_mcp.get("status") == "error" and "keyframed" in str(button)
              and rows(1) == ["EMBEDDED_MOVE"],
              {"mcp": over_mcp.get("message"), "panel": button, "rows": rows(1)})

    loaded = call("load_profile",
                  dict(pins["keyed"], kind="PIN", name="Move", path=moving))
    data.pin_vertex_groups_index = 1
    data.pin_profile_path = moving
    data.pin_profile_selection = "Move"
    after_dropdown = rows(1)
    reload_button = panel(bpy.ops.object.reload_pin_profile, group_index=0)
    mcp_check(result, "B_profile_keeps_a_keyframed_pin",
              loaded.get("status") == "error" and "keyframed" in str(reload_button)
              and after_dropdown == ["EMBEDDED_MOVE"] and rows(1) == ["EMBEDDED_MOVE"],
              {"mcp": loaded.get("message"), "panel": reload_button, "rows": rows(1)})

    call("copy_pin_operations", pins["keyed"])
    pasted = call("paste_pin_operations", pins["taken"])
    from_file = call("load_profile",
                     dict(pins["taken"], kind="PIN", name="Keyed", path=keyed_file))
    mcp_check(result, "C_motion_is_not_copied",
              pasted.get("status") == "error" and from_file.get("status") == "error"
              and rows(2) == [],
              {"paste": pasted.get("message"), "load": from_file.get("message"),
               "rows": rows(2)})

    embedded = os.path.join(folder, "material.toml")
    with open(embedded, "w", encoding="utf-8") as f:
        f.write("[M]\nfriction = 0.25\n")
        for pin in ("keyed", "taken"):
            key = "[Sheet][%s]" % pin
            f.write('[[M.pins."%s".operations]]\nop_type = "SPIN"\n' % key)
    names = [item.name for item in data.pin_vertex_groups]
    with open(embedded, encoding="utf-8") as f:
        text = f.read()
    for pin, name in zip(("plain", "keyed", "taken"), names):
        text = text.replace('"[Sheet][%s]"' % pin, '"%s"' % name)
    with open(embedded, "w", encoding="utf-8") as f:
        f.write(text)
    reply = call("load_profile", {"kind": "MATERIAL", "name": "M",
                                  "group_uuid": group, "path": embedded})
    mcp_check(result, "F_an_embedded_pin_with_motion_is_kept",
              reply.get("status") == "success" and reply.get("kept_pins") == [names[1]]
              and rows(1) == ["EMBEDDED_MOVE"] and rows(2) == ["SPIN"]
              and abs(data.friction - 0.25) < 1e-6,
              {"reply": reply, "keyed": rows(1), "taken": rows(2)})
    data.pin_vertex_groups[2].operations.clear()

    data.pin_vertex_groups[1].has_captured_anim = True
    removed = call("remove_pin_operation", dict(pins["keyed"], index=0))
    cleared = call("clear_pin_operations", pins["keyed"])
    data.pin_vertex_groups_index = 1
    data.pin_vertex_groups[1].operations_index = 0
    remove_button = panel(bpy.ops.object.remove_pin_operation, group_index=0)
    mcp_check(result, "D_captured_row_is_kept",
              removed.get("status") == "error" and cleared.get("status") == "error"
              and "captured motion" in str(remove_button)
              and rows(1) == ["EMBEDDED_MOVE"],
              {"remove": removed.get("message"), "clear": cleared.get("message"),
               "panel": remove_button, "rows": rows(1)})

    call("copy_pin_operations", pins["plain"])
    pasted = call("paste_pin_operations", pins["taken"])
    loaded = call("load_profile",
                  dict(pins["taken"], kind="PIN", name="Move", path=moving))
    taken_rows = rows(2)
    removed = call("remove_pin_operation", dict(pins["taken"], index=0))
    mcp_check(result, "E_ordinary_pins_still_take_them",
              pasted.get("status") == "success" and loaded.get("status") == "success"
              and taken_rows == ["MOVE_BY"] and removed.get("status") == "success"
              and rows(2) == [],
              {"paste": pasted.get("message"), "load": loaded.get("message"),
               "rows": taken_rows})

    call("clear_solver")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
