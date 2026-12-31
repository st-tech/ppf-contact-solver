# File: scenarios/bl_compat_scripts.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A script or profile written for a released add-on still works.
#
#   A. retired_tools -- the operators of connect_local and get_groups exist.
#   B. retired_arguments -- a pin's Include and stiffness, Max Contact and the
#      scene-frame-rate flag are taken, by operator and by tool call.
#   C. repair_operators -- the ppf_ mesh repair operators run.
#   D. profiles -- the retired connection type and key, the renamed scene key
#      and a pin entry with no UUID apply.
#   E. retired_force_field_key -- a force-field sampling key says to delete the
#      line.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import sys
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    profile = __import__(pkg + ".core.profile", fromlist=["x"])
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["x"])
    api = __import__(pkg + ".core.compat.api", fromlist=["x"])
    bpy.ops.wm.read_homefile(use_empty=False)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    have = dir(bpy.ops.zozo_contact_solver)
    got = bpy.ops.zozo_contact_solver.get_groups()
    record("A_retired_tools",
           "connect_local" in have and "get_groups" in have and got == {"FINISHED"}
           and api.current_tool("connect_local").startswith("connect_"),
           {"get_groups": list(got), "connect_local": api.current_tool("connect_local")})

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3)
    obj = bpy.context.view_layer.objects.active
    obj.name = "Sheet"
    obj.vertex_groups.new(name="Pin").add([0], 1.0, "REPLACE")
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    cloth.create_pin("Sheet", "Pin")
    group = next(g for g in groups.iterate_object_groups(bpy.context.scene) if g.active)
    state = groups.get_addon_data(bpy.context.scene).state
    replies = {}
    by_op = bpy.ops.zozo_contact_solver.set_scene_parameters(
        contact_nnz=200000000, use_frame_rate_in_output=True)
    replies["scene_op"] = [list(by_op), state.use_scene_fps]
    registry = decorators.get_handler_registry()
    replies["pin"] = registry["set_pin_settings"]["func"]({
        "group_uuid": group.uuid,
        "vertex_group_identifier": group.pin_vertex_groups[0].name,
        "use_pull": True,
        "included": False, "pin_stiffness": 2.0})
    pin = group.pin_vertex_groups[0]
    record("B_retired_arguments",
           by_op == {"FINISHED"} and state.use_scene_fps
           and replies["pin"].get("status") != "error" and pin.use_pull,
           {k: str(v) for k, v in replies.items()})

    names = [n for n in dir(bpy.ops.object)
             if n.startswith("ppf_") and "material_map" not in n]
    obj.select_set(True)
    ran = bpy.ops.object.ppf_scan_mesh_defects()
    record("C_repair_operators", len(names) == 8 and ran == {"FINISHED"},
           {"names": names, "ran": list(ran)})

    data = groups.get_addon_data(bpy.context.scene)
    ssh = data.ssh_state
    field = {"win32": "win_native_path", "darwin": "mac_native_path"}.get(
        sys.platform, "linux_native_path")
    connected = profile.apply_profile({"type": "Local", "local_path": "/old/path"}, ssh)
    state.use_scene_fps = False
    profile.apply_scene_profile({"use_frame_rate_in_output": True}, state)
    item = group.pin_vertex_groups[0]
    kept = profile.apply_pin_profiles(
        {"pins": {item.name: {"operations": [{"op_type": "SPIN"}]}}}, group)
    record("D_profiles",
           connected and getattr(ssh, field) == "/old/path" and state.use_scene_fps
           and [o.op_type for o in item.operations] == ["SPIN"] and not kept,
           {"type": ssh.server_type, "path": getattr(ssh, field),
            "ops": [o.op_type for o in item.operations]})
    why = ""
    try:
        solver.param.force_field_padding = 1.0
    except AttributeError as exc:
        why = str(exc)
    record("E_retired_force_field_key", "delete the line" in why, {"why": why})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
