# File: scenarios/bl_mcp_pin_rename_move_failure.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A vertex group renamed in Blender (not through the add-on) while the pin's
# capture file cannot be moved. The pin used to take the new name anyway with
# the error swallowed, leaving a pin flagged captured whose cache sat under the
# old name for good (get_pin_deformation_status: flag true, has_cache false,
# nothing naming why). The pin now keeps its old name until the file has
# moved, the failure is written to the console, and once the folder opens
# again the next read carries the file and the name over together.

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

_rid = [3600]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import os
    import stat
    import sys
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    mesh = bpy.data.meshes.new("Cloth")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    cloth = bpy.data.objects.new("Cloth", mesh)
    bpy.context.scene.collection.objects.link(cloth)
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Cloth"]})
    cloth = bpy.data.objects["Cloth"]
    cloth.vertex_groups.new(name="hold").add([0, 1], 1.0, "REPLACE")
    call("add_pin_vertex_group",
         {"group_uuid": group, "vertex_group_identifier": "Cloth::hold"})
    frames = np.zeros((2, 2, 3), dtype=np.float32)
    pc2.write_pin_anim_pc2(cloth, "hold", frames, pc2.written_capture_record(cloth))
    rna = groups_mod.get_active_group_by_uuid(bpy.context.scene, group)
    rna.pin_vertex_groups[0].has_captured_anim = True
    uid = cloth.get("_solver_uuid")

    def where():
        return [vg for vg in ("hold", "top") if os.path.exists(
            pc2.get_pc2_path("%s__%s%s" % (uid, vg, pc2.PIN_DEFORM_SUFFIX)))]

    def pin_name():
        return groups_mod.get_active_group_by_uuid(
            bpy.context.scene, group).pin_vertex_groups[0].name

    directory = os.path.dirname(pc2.get_pc2_path("x"))
    blocker = None
    if sys.platform == "win32":
        blocker = open(pc2.get_pc2_path(
            "%s__hold%s" % (uid, pc2.PIN_DEFORM_SUFFIX)), "rb")
    else:
        os.chmod(directory, stat.S_IRUSR | stat.S_IXUSR)
    try:
        cloth.vertex_groups["hold"].name = "top"
        call("list_pins", {"group_uuid": group})
        stuck = (pin_name(), where())
    finally:
        if blocker is not None:
            blocker.close()
        else:
            os.chmod(directory, stat.S_IRWXU)
    console = call("get_console_lines")
    text = "\n".join(console.get("console_lines", [])) if isinstance(console, dict) else str(console)
    mcp_check(result, "A_failed_move_keeps_the_old_name_and_file",
              stuck == ("[Cloth][hold]", ["hold"]), {"stuck": stuck})
    mcp_check(result, "B_failed_move_is_written_to_the_console",
              "could not follow its vertex group" in text, {"console": text[-400:]})
    call("list_pins", {"group_uuid": group})
    mended = (pin_name(), where(), bool(
        groups_mod.get_active_group_by_uuid(
            bpy.context.scene, group).pin_vertex_groups[0].has_captured_anim))
    mcp_check(result, "C_next_read_carries_file_and_name_together",
              mended == ("[Cloth][top]", ["top"], True), {"mended": mended})
    call("clear_solver")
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
