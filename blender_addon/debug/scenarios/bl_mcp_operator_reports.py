# File: scenarios/bl_mcp_operator_reports.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a button's operator reports at WARNING or INFO reaches the tool's reply.
#
# Background: ``bpy.ops`` raises on an ERROR report and drops the others, so a
# tool that ran an operator stated a guessed reason for a refusal the panel
# had explained, and left out what the panel said of a success. A Resolve
# Intersections press the panel refused had no outcome for a client at all.
#
# No server, no solver.
#
#   A. joining_hair_says_what_it_set -- add_objects_to_group of the first Hair
#      Curves object of a Rod group lists the settings made under notes.
#   B. capture_refusals_give_the_panel_reason -- capture_pin_deformation and
#      recapture_all_deformations of a pin whose vertex group is empty name
#      that, and select_pin_vertices says no pin vertex was found.
#   C. clearing_counts_what_it_cleared -- clear_all_deformations carries the
#      panel's count.
#   D. resolve_refusals_reach_the_client -- a panel press of either Resolve
#      button that is refused is the job's last outcome, and the tool's refusal
#      gives the operator's reason.
#   E. shorter_caches_are_said -- export_usd says when caches differ in length.
#   F. a_run_that_stops_short_says_why -- a resolve_all_intersections that
#      leaves shells tangled carries the panel's warning under warnings, and
#      get_resolve_intersections_report gives the same.
#   G. pin_keyframe_warnings_reach_the_client: add_pin_keyframe and
#      delete_pin_keyframes refused by their button's warning give it.
#   H. bake_refusals_give_the_panel_reason: the single-frame bakes of objects
#      with no simulated animation give the button's reason.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, shutil, tempfile
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

folder = tempfile.mkdtemp(prefix="ppf_operator_reports_")
mcp_mod = None
try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "reports.blend"))

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def call(tool_name, **arguments):
        payload, raw = mcp_tool(pkg, url, tool_name, arguments, timeout=60.0)
        return payload, bool(raw.get("isError"))

    def group(kind):
        made, _failed = call("create_group", name=kind.title(), type=kind)
        return made["group_uuid"]

    # A. The first hair object of a Rod group.
    hair = bpy.data.hair_curves.new("Groom")
    hair.add_curves([3, 3])
    groom = bpy.data.objects.new("Groom", hair)
    bpy.context.scene.collection.objects.link(groom)
    rod = group("ROD")
    added, failed = call("add_objects_to_group", group_uuid=rod,
                         object_names=["Groom"])
    notes = added.get("notes") or []
    mcp_check(result, "A_joining_hair_says_what_it_set",
              not failed and any("Rest Angle" in n for n in notes)
              and any("Contact Offset" in n for n in notes),
              {"reply": added, "failed": failed})

    # D. Nothing to resolve, pressed as the panel does and then by the tools.
    rows = {}
    for tool, wanted in (
            ("resolve_intersections", "Needs two or more closed objects"),
            ("resolve_all_intersections", "Needs a SHELL object")):
        getattr(bpy.ops.object, tool)("EXEC_DEFAULT")
        status, _failed = call("get_modal_job_status")
        outcome = (status.get("last_outcomes") or {}).get("resolve_intersections")
        refused, failed = call(tool)
        rows[tool] = {"outcome": outcome, "refused": refused, "failed": failed,
                      "ok": bool(outcome) and outcome.get("level") == "WARNING"
                      and wanted in outcome.get("message", "")
                      and failed and wanted in str(refused)}
    mcp_check(result, "D_resolve_refusals_reach_the_client",
              all(row["ok"] for row in rows.values()), rows)

    # B. A pin whose vertex group holds nothing, on a mesh a deform modifier bends.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4)
    sheet = bpy.context.object
    sheet.name = "Cloth"
    sheet.modifiers.new("Bend", "SIMPLE_DEFORM")
    shell = group("SHELL")
    call("add_objects_to_group", group_uuid=shell, object_names=["Cloth"])
    call("create_vertex_group", object_name="Cloth", name="hold", indices=[0, 1])
    call("add_pin_vertex_group", group_uuid=shell,
         vertex_group_identifier="Cloth::hold")
    sheet.vertex_groups["hold"].remove(list(range(len(sheet.data.vertices))))
    replies = {}
    replies["capture"] = call("capture_pin_deformation", group_uuid=shell,
                              vertex_group_identifier="Cloth::hold")
    replies["recapture"] = call("recapture_all_deformations")
    bpy.context.view_layer.objects.active = sheet
    bpy.ops.object.mode_set(mode="EDIT")
    replies["select"] = call("select_pin_vertices", group_uuid=shell,
                             vertex_group_identifier="Cloth::hold")
    bpy.ops.object.mode_set(mode="OBJECT")
    wanted = {"capture": "no pinned vertices", "recapture": "no pinned vertices",
              "select": "No pin vertices found"}
    mcp_check(result, "B_capture_refusals_give_the_panel_reason",
              all(replies[k][1] and text in str(replies[k][0])
                  for k, text in wanted.items()),
              {"replies": replies})

    # C. One pin with a cache, cleared.
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.object
    cube.name = "Jelly"
    solid = group("SOLID")
    call("add_objects_to_group", group_uuid=solid, object_names=["Jelly"])
    call("create_vertex_group", object_name="Jelly", name="all",
         indices=list(range(8)))
    call("add_pin_vertex_group", group_uuid=solid,
         vertex_group_identifier="Jelly::all")
    rest = [list(v.co) for v in cube.data.vertices]
    written, write_failed = call(
        "set_pin_animation", group_uuid=solid,
        vertex_group_identifier="Jelly::all", positions=[rest, rest])
    cleared, failed = call("clear_all_deformations")
    mcp_check(result, "C_clearing_counts_what_it_cleared",
              not write_failed and not failed
              and any("1 pin(s)" in n for n in cleared.get("notes") or []),
              {"written": written, "reply": cleared, "failed": failed})

    # G. The buttons warn only of a row no longer selected, which the tools
    # select themselves: the operators are shown a group with none.
    pin_ops = imp(".ui.dynamics.pin_ops")
    real_group = pin_ops.get_group_from_index

    class _NoRow:
        def __init__(self, group):
            self._group = group

        pin_vertex_groups_index = -1

        def __getattr__(self, name):
            return getattr(self._group, name)

    pin_ops.get_group_from_index = lambda *a: _NoRow(real_group(*a))
    replies = {}
    try:
        for tool in ("add_pin_keyframe", "delete_pin_keyframes"):
            replies[tool] = call(tool, group_uuid=solid,
                                 vertex_group_identifier="Jelly::all")
    finally:
        pin_ops.get_group_from_index = real_group
    mcp_check(result, "G_pin_keyframe_warnings_reach_the_client",
              all(failed and "No pin vertex group selected" in str(reply)
                  for reply, failed in replies.values()),
              {"replies": replies})

    # H. Nothing simulated to bake. Where only Hair Curves carry a solve the
    # button is not greyed and warns; the greying check is made to pass, for
    # the tool and the button alike.
    bake_ops = imp(".ui.dynamics.bake_ops")
    real_check = bake_ops._has_animated_objects
    bake_ops._has_animated_objects = lambda context: True
    try:
        every = call("bake_all_single_frame")
    finally:
        bake_ops._has_animated_objects = real_check
    replies = {
        "all": (every, "No bakeable objects"),
        "one": (call("bake_group_single_frame", group_uuid=solid,
                     object_name="Jelly"), "No animation data on 'Jelly'"),
    }
    mcp_check(result, "H_bake_refusals_give_the_panel_reason",
              all(failed and words in str(reply)
                  for (reply, failed), words in replies.values()),
              {"replies": replies})

    # E. Two simulated meshes, one cache shorter than the other.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for index in range(2):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4)
        obj = bpy.context.object
        obj.name = "Sheet%d" % index
        base = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float32)
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [base] * (2 + index))
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)
    exported, failed = call("export_usd",
                            filepath=os.path.join(folder, "e.usdc"))
    mcp_check(result, "E_shorter_caches_are_said",
              not failed
              and exported.get("shorter_caches_hold_final_pose") is True
              and "final pose" in exported.get("message", ""),
              {"reply": exported, "failed": failed})
    # F. Two sheets through one another, their rims pinned where they cross.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    sheets = group("SHELL")
    for name, turn in (("Flat", 0.0), ("Upright", 1.5707963)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8,
                                        rotation=(turn, 0.0, 0.0))
        bpy.context.object.name = name
    call("add_objects_to_group", group_uuid=sheets,
         object_names=["Flat", "Upright"])
    for name in ("Flat", "Upright"):
        rim = [v.index for v in bpy.data.objects[name].data.vertices
               if max(abs(v.co.x), abs(v.co.y)) > 0.999]
        call("create_vertex_group", object_name=name, name="rim", indices=rim)
        call("add_pin_vertex_group", group_uuid=sheets,
             vertex_group_identifier=name + "::rim")
    run, failed = call("resolve_all_intersections", max_iterations=20)
    read, _failed = call("get_resolve_intersections_report")
    shell = run.get("shell") or {}
    mcp_check(result, "F_a_run_that_stops_short_says_why",
              not failed and shell.get("resolved") is False
              and bool(run.get("warnings"))
              and (read.get("resolve_all_intersections") or {}).get("warnings")
              == run.get("warnings"),
              {"run": run, "read": read, "failed": failed})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
finally:
    if mcp_mod is not None:
        mcp_mod.stop_mcp_server()
    shutil.rmtree(folder, ignore_errors=True)
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
