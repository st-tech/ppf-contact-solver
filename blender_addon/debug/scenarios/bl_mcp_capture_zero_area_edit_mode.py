# File: scenarios/bl_mcp_capture_zero_area_edit_mode.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two leftovers of the MCP hunt.
#
#   A. capture_viewport_image refuses a 3D view with no pixels (0 height, 0
#      width) and a screen with no 3D view, with a message and no file, and
#      still writes the image for a normal view.
#   B. create_vertex_group on an object left in Edit Mode while another object
#      is active (or none is) takes the object out of Edit Mode, writes the
#      group, puts it back in Edit Mode and gives the active object back.

from __future__ import annotations

from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

# Check A writes a viewport image, which needs an OpenGL context, so the
# scenario is left out where Blender runs without one (PPF_BLENDER_HEADLESS=1,
# the Windows CI leg).
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_capture_zero_height_refused",
    "A_capture_zero_width_refused",
    "A_capture_no_view_refused",
    "A_capture_normal_view_writes",
    "B_edit_mode_with_other_active",
    "B_edit_mode_with_no_active",
    "B_edit_mode_refused_write_keeps_mode",
)

_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    bh = __import__(pkg + ".mcp.blender_handlers", fromlist=["x"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    work = tempfile.mkdtemp(prefix="ppf_capture_")

    class Area:
        type = "VIEW_3D"
        def __init__(self, width, height):
            self.width = width
            self.height = height

    real_find = bh._find_viewport_area
    try:
        for label, area in (("A_capture_zero_height_refused", Area(300, 0)),
                            ("A_capture_zero_width_refused", Area(0, 300)),
                            ("A_capture_no_view_refused", None)):
            bh._find_viewport_area = lambda area=area: area
            target = os.path.join(work, label + ".png")
            reply = tool("capture_viewport_image", {"filepath": target, "max_size": 64})
            check(label, reply.get("status") == "error" and not os.path.exists(target),
                  {"reply": reply, "wrote": os.path.exists(target)})
    finally:
        bh._find_viewport_area = real_find
    target = os.path.join(work, "normal.png")
    reply = tool("capture_viewport_image", {"filepath": target, "max_size": 64})
    check("A_capture_normal_view_writes",
          reply.get("status") == "success" and os.path.isfile(target), {"reply": reply})

    # B
    def scene():
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for stale in list(bpy.data.objects):
            bpy.data.objects.remove(stale)
        mesh = bpy.data.meshes.new("A")
        mesh.from_pydata(
            [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], [],
            [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6),
             (0, 2, 6, 4), (1, 5, 7, 3)])
        a = bpy.data.objects.new("A", mesh)
        bpy.context.scene.collection.objects.link(a)
        other = bpy.data.objects.new("E", None)
        bpy.context.scene.collection.objects.link(other)
        bpy.context.view_layer.objects.active = a
        bpy.ops.object.mode_set(mode="EDIT")
        return a, other

    a, other = scene()
    bpy.context.view_layer.objects.active = other
    reply = tool("create_vertex_group", {"object_name": "A", "name": "g", "indices": [0, 1]})
    members = sorted(v.index for v in a.data.vertices if any(g.group == 0 for g in v.groups)) \
        if a.vertex_groups.get("g") else None
    check("B_edit_mode_with_other_active",
          reply.get("status") == "success" and members == [0, 1]
          and a.mode == "EDIT" and bpy.context.view_layer.objects.active is other,
          {"reply": reply, "members": members, "mode": a.mode,
           "active": getattr(bpy.context.view_layer.objects.active, "name", None)})

    a, other = scene()
    bpy.context.view_layer.objects.active = None
    reply = tool("create_vertex_group", {"object_name": "A", "name": "g", "indices": [2]})
    members = sorted(v.index for v in a.data.vertices if any(g.group == 0 for g in v.groups)) \
        if a.vertex_groups.get("g") else None
    check("B_edit_mode_with_no_active",
          reply.get("status") == "success" and members == [2]
          and a.mode == "EDIT" and bpy.context.view_layer.objects.active is None,
          {"reply": reply, "members": members, "mode": a.mode})

    a, other = scene()
    bpy.context.view_layer.objects.active = other
    reply = tool("create_vertex_group", {"object_name": "A", "name": "g", "indices": [99]})
    check("B_edit_mode_refused_write_keeps_mode",
          reply.get("status") == "error" and a.mode == "EDIT"
          and not a.vertex_groups and bpy.context.view_layer.objects.active is other,
          {"reply": reply, "mode": a.mode})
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
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
