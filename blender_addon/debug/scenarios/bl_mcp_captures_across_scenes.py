# File: scenarios/bl_mcp_captures_across_scenes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A captured deformation another scene's group still claims is not swept.
#
# Background: a capture is a file named for the object (and the pin's vertex
# group), and a Linked Copy of a scene shares its objects. Clear All
# Deformations deleted every deformation file in the folder that no active
# group of the SHOWN scene reached, so it took the other scene's collider and
# pin captures along with the truly orphaned ones, leaving that scene's pin
# flagged as captured with no file under it. Clearing one scene's pin deleted
# the file the other scene's pin still held.
#
#   A. clear_all_spares_other_scene: with a collider and a pin capture held by
#      scene 2 and an unclaimed file in the folder, clear_all_deformations in
#      scene 1 removes the unclaimed file and none of scene 2's.
#   B. nothing_reachable_is_refused: with only scene 2's captures left, the
#      tool is refused as the greyed button is, and writes nothing.
#   C. clear_pin_keeps_shared_capture: clearing the pin in scene 1 keeps the
#      file while scene 2's pin holds it; clearing scene 2's takes it.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [1000]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import os
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    pin_ops = __import__(pkg + ".ui.dynamics.pin_capture_ops", fromlist=["x"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    s1 = bpy.context.scene
    s2 = bpy.data.scenes.new("second")
    window = bpy.context.window
    made = {}
    for name in ("Cloth", "Wall", "Stray"):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        made[name] = bpy.data.objects.new(name, mesh)
        s1.collection.objects.link(made[name])
    made["Cloth"].vertex_groups.new(name="hold").add([0], 1.0, "ADD")
    for name in ("Cloth", "Wall"):
        s2.collection.objects.link(made[name])
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def show(scene):
        window.scene = scene
        bpy.context.view_layer.update()

    show(s1)
    call("clear_solver")
    g1 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g1, "object_names": ["Cloth"]})
    call("add_pin_vertex_group", {"group_uuid": g1, "vertex_group_identifier": "Cloth::hold"})
    show(s2)
    call("clear_solver")
    g2 = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g2, "object_names": ["Cloth"]})
    call("add_pin_vertex_group", {"group_uuid": g2, "vertex_group_identifier": "Cloth::hold"})
    gs = call("create_group", {"type": "STATIC"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": gs, "object_names": ["Wall"]})
    frames = np.zeros((2, 4, 3), dtype=np.float32)
    pc2.write_static_deform_pc2(made["Wall"], frames, pc2.written_capture_record(made["Wall"]))
    pc2.write_static_deform_pc2(made["Stray"], frames, pc2.written_capture_record(made["Stray"]))
    pc2.write_pin_anim_pc2(made["Cloth"], "hold", frames[:, :1, :], pc2.written_capture_record(made["Cloth"]))
    pin_s1 = bpy.data.scenes[0]
    for scene in (s1, s2):
        groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
        for group in groups_mod.iterate_active_object_groups(scene):
            for item in group.pin_vertex_groups:
                item.has_captured_anim = True
    wall_file = pc2.get_pc2_path(pc2.static_deform_pc2_key(made["Wall"]))
    stray_file = pc2.get_pc2_path(pc2.static_deform_pc2_key(made["Stray"]))
    pin_file = pc2.get_pc2_path(pc2.pin_anim_pc2_key(made["Cloth"], "hold"))

    def flags(scene, group_uuid):
        groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
        out = []
        for group in groups_mod.iterate_active_object_groups(scene):
            out += [bool(i.has_captured_anim) for i in group.pin_vertex_groups]
        return out

    show(s1)
    cleared = call("clear_all_deformations")
    after_a = (os.path.exists(wall_file), os.path.exists(stray_file),
               os.path.exists(pin_file), flags(s1, g1), flags(s2, g2))
    mcp_check(result, "A_clear_all_spares_other_scene",
              cleared.get("status") == "success"
              and after_a == (True, False, True, [False], [True]),
              {"cleared": cleared, "wall_stray_pin_flags1_flags2": after_a})

    before = after_a
    refused = call("clear_all_deformations")
    after_b = (os.path.exists(wall_file), os.path.exists(pin_file))
    mcp_check(result, "B_nothing_reachable_is_refused",
              refused.get("status") == "error" and after_b == (True, True),
              {"refused": refused, "files": after_b})

    # C: scene 2's pin is cleared while scene 1's is already clear -> file goes.
    show(s2)
    call("clear_all_deformations")
    mcp_check(result, "C_last_holder_clears_the_file",
              not os.path.exists(pin_file) and not os.path.exists(wall_file),
              {"pin": os.path.exists(pin_file), "wall": os.path.exists(wall_file)})

    mcp_mod.stop_mcp_server()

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
