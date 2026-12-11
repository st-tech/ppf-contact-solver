# File: scenarios/bl_mcp_particle_cap.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Converting to a particle mesh is bounded before any work: a size that would
# hold Blender or exhaust memory is refused by the tool and by the panel
# button with the same message, and nothing is written.
#
# Assertions:
#   A. ``a_minimum_radius_on_a_unit_cube_is_refused`` -- the schema minimum
#      radius on a unit cube is refused by the tool and the button, naming the
#      estimate and the cap, quickly, with the mesh untouched.
#   B. ``the_cap_is_exact_at_the_boundary`` -- with the cap lowered to a small
#      number, an estimate above it is refused and one below it converts.
#   C. ``a_long_thin_object_is_refused_by_cells`` -- a thin rod far longer than
#      the radius is refused on the cell count along its axis.
#   D. ``the_examples_sizes_pass`` -- radius 0.04 on a unit icosphere (the
#      roundtrip scenario's fill) is under the cap by a wide margin.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import time

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [3100]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def ok(reply):
    return reply.get("status") == "success"


def refused(reply):
    return reply.get("status") == "error"


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    sand_ops = __import__(pkg + ".ui.dynamics.sand_ops", fromlist=["MAX_GRAINS"])

    def cube(name, x, scale=(1, 1, 1)):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0, 0))
        obj = bpy.context.object
        obj.name = name
        obj.scale = scale
        bpy.context.view_layer.update()
        return obj

    def state(obj):
        return [obj.data.name, len(obj.data.polygons), len(obj.modifiers),
                obj.get("particle_mesh")]

    def button(obj, **kw):
        for o in bpy.data.objects:
            o.select_set(o is obj)
        bpy.context.view_layer.objects.active = obj
        try:
            bpy.ops.ppf.convert_to_particle_mesh("EXEC_DEFAULT", **kw)
            return "converted"
        except RuntimeError as exc:
            return str(exc)

    # ----- A --------------------------------------------------------
    unit = cube("Unit", 0)
    before = state(unit)
    t0 = time.time()
    tool = call("convert_to_particle_mesh",
                {"object_name": "Unit", "grain_radius": 1e-5})
    said = button(unit, grain_radius=1e-5)
    took = time.time() - t0
    mcp_check(result, "A_a_minimum_radius_on_a_unit_cube_is_refused",
              refused(tool) and "Too many grains" in tool.get("message", "")
              and "1,000,000" in tool.get("message", "")
              and "Too many grains" in said and "1,000,000" in said
              and state(unit) == before and took < 5.0,
              {"tool": tool, "button": said, "took": took,
               "before": before, "after": state(unit)})

    # ----- B --------------------------------------------------------
    # radius 0.2 -> r_min 0.42: the estimate for a unit cube is about 19.
    cap = sand_ops.MAX_GRAINS
    box = cube("Box", 3)
    box_before = state(box)
    sand_ops.MAX_GRAINS = 18
    try:
        over_tool = call("convert_to_particle_mesh",
                         {"object_name": "Box", "grain_radius": 0.2})
        over_button = button(box, grain_radius=0.2)
        left = state(box)
        sand_ops.MAX_GRAINS = 20
        under = call("convert_to_particle_mesh",
                     {"object_name": "Box", "grain_radius": 0.2})
    finally:
        sand_ops.MAX_GRAINS = cap
    mcp_check(result, "B_the_cap_is_exact_at_the_boundary",
              refused(over_tool) and "Too many grains" in over_tool.get("message", "")
              and "Too many grains" in over_button and left == box_before
              and ok(under) and under["grain_count"] >= 1
              and bpy.data.objects["Box"].get("particle_mesh") == 1,
              {"over_tool": over_tool, "over_button": over_button,
               "left": left, "under": under})

    # ----- C --------------------------------------------------------
    rod = cube("Rod", 6, scale=(1e5, 1e-3, 1e-3))
    rod_before = state(rod)
    long_tool = call("convert_to_particle_mesh",
                     {"object_name": "Rod", "grain_radius": 0.05})
    long_button = button(rod, grain_radius=0.05)
    mcp_check(result, "C_a_long_thin_object_is_refused_by_cells",
              refused(long_tool) and "candidate cells" in long_tool.get("message", "")
              and "candidate cells" in long_button and state(rod) == rod_before,
              {"tool": long_tool, "button": long_button})

    # ----- D --------------------------------------------------------
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.0, location=(9, 0, 0))
    ball = bpy.context.object
    ball.name = "Ball"
    bpy.context.view_layer.update()
    fine = call("convert_to_particle_mesh",
                {"object_name": "Ball", "grain_radius": 0.04})
    mcp_check(result, "D_the_examples_sizes_pass",
              ok(fine) and fine["grain_count"] > 1000,
              {"reply": fine})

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
