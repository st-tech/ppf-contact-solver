# File: scenarios/bl_mcp_route_honours_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP tools and the scripting API refuse what the panel refuses.
#
# Background: bpy.ops raises on an operator's ERROR report, but an operator
# that refuses with a WARNING returns CANCELLED in silence, and three tools
# ignored the result. create_group with every slot taken then renamed and
# retyped the group the previous call had made; bake_group_single_frame on an
# object with no simulated animation and capture_pin_deformation on a pin
# with manual keyframes reported a bake and a started capture. Separately,
# load_profile with kind CONNECTION and solver.param.<setting> (the
# zozo_contact_solver.set operator) wrote connection settings while a
# connection was up, which the panel and set_connection_settings refuse.
#
#   A. mcp_create_group_refuses_when_full: with all slots active the tool
#      answers an error and no group changes name or type; the operator the
#      panel runs still answers CANCELLED.
#   B. mcp_bake_single_frame_refuses_without_animation: the tool answers an
#      error and the object stays in its group; the operator still answers
#      CANCELLED.
#   C. mcp_capture_pin_refuses_manual_keys: the tool answers an error and no
#      capture runs; the operator still answers CANCELLED.
#   D. connection_profile_and_api_refuse_while_connected: connected to the
#      rig's server, load_profile CONNECTION answers an error and
#      solver.param.host raises, leaving every connection setting as it was;
#      the panel's profile row is disabled then.
#   E. connection_profile_loads_when_disconnected: after disconnecting, the
#      same load_profile call applies the entry, as before.
#
# One rig-owned server, no build and no run.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    dh = DriverHelpers(pkg, result)
    group_tools = __import__(pkg + ".mcp.handlers.group",
                             fromlist=["create_group"])
    object_tools = __import__(pkg + ".mcp.handlers.object_ops",
                              fromlist=["capture_pin_deformation"])
    preset_tools = __import__(pkg + ".mcp.handlers.presets",
                              fromlist=["load_profile"])
    pin_capture = __import__(pkg + ".ui.dynamics.pin_capture_ops",
                             fromlist=["pin_has_captured_anim"])
    scene = bpy.context.scene
    addon_root = dh.groups.get_addon_data(scene)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    root = dh.configure_state(project_name="mcp_route_refusals",
                              frame_count=4, frame_rate=24, step_size=1.0 / 24)

    def active_groups():
        return [(g.uuid, g.name, g.object_type)
                for g in dh.groups.iterate_active_object_groups(scene)]

    # ---- A: create_group with every slot taken -----------------------
    made = []
    while dh.groups.find_available_group_slot(scene) is not None:
        made.append(group_tools.create_group(
            {"name": "G%d" % len(made), "type": "SOLID"}))
    before = active_groups()
    full = group_tools.create_group({"name": "Intruder", "type": "ROD"})
    after = active_groups()
    panel_full = bpy.ops.object.create_group()
    dh.record(
        "A_mcp_create_group_refuses_when_full",
        all(m.get("status") == "success" for m in made)
        and len(made) == dh.groups.N_MAX_GROUPS
        and full.get("status") == "error"
        and after == before
        and panel_full == {"CANCELLED"}
        and active_groups() == before,
        {"made": len(made), "reply": full, "panel": sorted(panel_full),
         "changed": [b for b, a in zip(before, after) if b != a]},
    )
    group_tools.delete_all_groups({})

    # ---- B, C: one SHELL group with a pinned plane --------------------
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    plane = bpy.context.active_object
    plane.name = "RefusalPlane"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=2)
    bpy.ops.object.mode_set(mode="OBJECT")
    plane.vertex_groups.new(name="pin").add([0, 1], 1.0, "REPLACE")
    plane.modifiers.new("Wave", "WAVE")
    made = group_tools.create_group({"name": "Cloth", "type": "SHELL"})
    group_uuid = made["group_uuid"]
    group_tools.add_objects_to_group(
        {"group_uuid": group_uuid, "object_names": [plane.name]})
    slot = dh.groups.get_group_slot_index(scene, group_uuid)
    group = getattr(addon_root, "object_group_%d" % slot)

    n_before = len(group.assigned_objects)
    row_before = group.assigned_objects_index
    single = group_tools.bake_group_single_frame(
        {"group_uuid": group_uuid, "object_name": plane.name})
    # The panel's button acts on the list's selected row, which a refused
    # tool call does not move.
    row_after = group.assigned_objects_index
    group.assigned_objects_index = 0
    panel_single = bpy.ops.object.bake_single_frame(
        "EXEC_DEFAULT", group_index=slot)
    dh.record(
        "B_mcp_bake_single_frame_refuses_without_animation",
        n_before == 1
        and single.get("status") == "error"
        and row_after == row_before
        and len(group.assigned_objects) == n_before
        and panel_single == {"CANCELLED"},
        {"reply": single, "panel": sorted(panel_single),
         "objs": len(group.assigned_objects)},
    )

    ident = plane.name + "::pin"
    pin_added = group_tools.add_pin_vertex_group(
        {"group_uuid": group_uuid, "vertex_group_identifier": ident})
    keyed = object_tools.add_pin_keyframe(
        {"group_uuid": group_uuid, "vertex_group_identifier": ident})
    capture = object_tools.capture_pin_deformation(
        {"group_uuid": group_uuid, "vertex_group_identifier": ident})
    pin_item = group.pin_vertex_groups[0]
    panel_capture = bpy.ops.object.capture_pin_deformation(
        "EXEC_DEFAULT", group_index=slot, pin_index=0)
    dh.record(
        "C_mcp_capture_pin_refuses_manual_keys",
        pin_added.get("status") == "success"
        and keyed.get("status") == "success"
        and capture.get("status") == "error"
        and panel_capture == {"CANCELLED"}
        and not pin_capture.pin_has_captured_anim(pin_item),
        {"pin": pin_added.get("message"), "keyed": keyed.get("message"),
         "reply": capture, "panel": sorted(panel_capture)},
    )

    # ---- D, E: connection settings under a live connection ------------
    path = os.path.join(tempfile.mkdtemp(), "connection.toml")
    with open(path, "w") as handle:
        handle.write('[Elsewhere]\ntype = "SSH"\nhost = "elsewhere.invalid"\n'
                     'port = 2222\n')
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    ssh = addon_root.ssh_state

    def settings():
        return (ssh.server_type, ssh.host, ssh.port, ssh.docker_port,
                ssh.profile_path, ssh.profile_selection)

    held = settings()
    connected = dh.com.is_connected()
    loaded = preset_tools.load_profile(
        {"kind": "CONNECTION", "name": "Elsewhere", "path": path})
    api_error = None
    try:
        dh.api.solver.param.host = "api.invalid"
    except RuntimeError as exc:
        api_error = str(exc)
    dh.record(
        "D_connection_profile_and_api_refuse_while_connected",
        connected
        and loaded.get("status") == "error"
        and api_error is not None
        and settings() == held,
        {"reply": loaded, "api_error": api_error, "held": held,
         "now": settings()},
    )

    dh.com.disconnect()
    deadline = time.time() + 30.0
    while dh.com.is_connected() and time.time() < deadline:
        dh.facade.tick()
        time.sleep(0.1)
    reloaded = preset_tools.load_profile(
        {"kind": "CONNECTION", "name": "Elsewhere", "path": path})
    dh.record(
        "E_connection_profile_loads_when_disconnected",
        not dh.com.is_connected()
        and reloaded.get("status") == "success"
        and ssh.server_type == "CUSTOM"
        and ssh.host == "elsewhere.invalid"
        and ssh.port == 2222,
        {"reply": reloaded, "now": settings()},
    )

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
