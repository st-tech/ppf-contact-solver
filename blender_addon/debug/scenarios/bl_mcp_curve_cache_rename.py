# File: scenarios/bl_mcp_curve_cache_rename.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Save As leaves a curve's solve under the old name, and the add-on says so.
#
# Background: a Curve has no cache modifier and a Hair Curves modifier holds
# no path. A scene of curves alone got no missing-cache notice and no Migrate
# after a Save As, and played at rest; hair got the notice with no Migrate.
#
#   A. never_solved_silent: a Save As of curves with no solve reports nothing.
#   B. <kind>_reported: get_cache_status names the missing file and the move.
#   C. <kind>_migrated: migrate_pc2_cache brings the file, nothing stays
#      missing, and the object plays the solve.
#   D. <kind>_cleared_silent: after Clear Local Animation another Save As
#      reports nothing.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, tempfile, traceback
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    work = tempfile.mkdtemp()
    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)

    def link(obj):
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    def quad(name, x=0.0):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                         [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        obj.location.x = x
        return obj

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    counter = [100]

    def call(name, arguments=None):
        counter[0] += 1
        envelope, _resp = mcp_call(pkg, url, "tools/call",
                                   {"name": name, "arguments": arguments or {}},
                                   request_id=counter[0], timeout=60.0)
        res = envelope.get("result") or {}
        failed = bool(res.get("isError") or envelope.get("error"))
        payload = envelope.get("error") or mcp_tool_payload(envelope)
        return failed, payload, json.dumps(payload)

    pc2 = __import__(pkg + ".core.pc2", fromlist=["write_pc2"])
    hair_mod = __import__(pkg + ".core.hair_curves", fromlist=["x"])

    def save_as(folder, name):
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, name))

    def rod():
        data = bpy.data.curves.new("Rod", "CURVE")
        data.dimensions = "3D"
        spline = data.splines.new("POLY")
        spline.points.add(2)
        for i, point in enumerate(spline.points):
            point.co = (i, 0, 0, 1)
        return bpy.data.objects.new("Rod", data)

    def fur():
        data = bpy.data.hair_curves.new("Fur")
        data.add_curves([3])
        return bpy.data.objects.new("Fur", data)

    for kind, build in (("curve", rod), ("hair", fur)):
        for old in list(bpy.data.objects):
            bpy.data.objects.remove(old)
        folder = os.path.join(work, kind)
        os.makedirs(folder)
        save_as(folder, "zero.blend")
        obj = link(build())
        group = solver.create_group(kind, "ROD")
        group.add(obj.name)

        save_as(folder, "one.blend")
        save_as(folder, "unsolved.blend")
        _f, status, text = call("get_cache_status")
        if kind == "curve":
            mcp_check(result, "A_never_solved_silent",
                      status["missing_pc2_paths"] == []
                      and status["migration"] is None, {"reply": text[:600]})

        save_as(folder, "one.blend")
        key = pc2.object_pc2_key(obj)
        os.makedirs(pc2.get_pc2_dir(), exist_ok=True)
        pc2.write_pc2(pc2.get_pc2_path(key),
                      [np.full((3, 3), 7.0, dtype="<f") for _ in range(3)])
        if kind == "hair":
            hair_mod.setup_cache_modifier(obj)
        save_as(folder, "two.blend")
        _f, status, text = call("get_cache_status")
        mcp_check(result, "B_%s_reported" % kind,
                  status["missing_pc2_paths"] == [pc2.get_pc2_path(key)]
                  and status["migration"] == {"from": "data/one/",
                                              "to": "data/two/"},
                  {"reply": text[:600]})

        pc2.unload_curve_cache()
        failed, _p, moved_text = call("migrate_pc2_cache")
        _f, status, text = call("get_cache_status")
        mcp_check(result, "C_%s_migrated" % kind,
                  not failed and os.path.isfile(pc2.get_pc2_path(key))
                  and status["missing_pc2_paths"] == []
                  and status["migration"] is None
                  and pc2.has_curve_cache(key),
                  {"migrate": moved_text[:300], "reply": text[:600]})

        failed, _p, cleared_text = call("clear_local_animation")
        save_as(folder, "three.blend")
        _f, status, text = call("get_cache_status")
        mcp_check(result, "D_%s_cleared_silent" % kind,
                  not failed and status["missing_pc2_paths"] == []
                  and status["migration"] is None,
                  {"clear": cleared_text[:300], "reply": text[:600]})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
