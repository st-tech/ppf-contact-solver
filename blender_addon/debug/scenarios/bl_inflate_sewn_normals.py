# File: scenarios/bl_inflate_sewn_normals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Inflation pushes each face along its normal, so two sewn pieces whose normals
# disagree across the seam are pushed the same way and do not puff up. The node
# graph's Check and Apply, Transfer and Run say so; nothing else changes.
#
#   A. outward_normals_say_nothing -- a pillow whose normals point out runs
#      with no warning and puffs: the two sheets part.
#   B. graph_check_and_apply_warn -- with both sheets facing up, Check warns
#      before anything is written, and Apply warns.
#   C. transfer_and_run_warn -- the replies of Transfer and Run name the pair,
#      and the operators report the same line.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
PLATFORMS = ("linux", "darwin")

_DRIVER_BODY = r"""
import math
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
SAID = "Inflation will not puff these sewn pieces: 'Front', 'Back'"

try:
    dh = DriverHelpers(pkg, result)
    tools = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["x"])

    def call(tool, **args):
        return tools[tool]["func"](args)

    def said(reply):
        return " ".join(w if isinstance(w, str) else w["message"] for w in reply.get("warnings", []))

    def wait(predicate, timeout=120.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def state():
        return dh.groups.get_addon_data(bpy.context.scene).state

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for name, z in (("Front", 1.03), ("Back", 1.0)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=0.5,
                                        location=(0.0, 0.0, z))
        bpy.context.view_layer.objects.active.name = name

    def flip_back():
        bpy.data.objects["Back"].data.flip_normals()
        bpy.data.objects["Back"].data.update()

    def rim(name):
        # The outline of a grid as one closed run of vertex numbers.
        mesh = bpy.data.objects[name].data
        edge = [v.index for v in mesh.vertices if max(abs(v.co.x), abs(v.co.y)) > 0.249]
        edge.sort(key=lambda i: math.atan2(mesh.vertices[i].co.y, mesh.vertices[i].co.x))
        return edge + edge[:1]

    flip_back()
    dh.save_blend(PROBE_DIR, "inflate_sewn.blend")
    dh.configure_state(project_name="inflate_sewn", frame_count=6, gravity=(0.0, 0.0, 0.0))
    runs = {name: ", ".join(map(str, rim(name))) for name in ("Front", "Back")}
    call("create_node_graph", name="G", graph={"nodes": [
        {"id": "s", "type": "objects", "values": {"names": "Front, Back"}},
        {"id": "f", "type": "objects", "values": {"names": "Front"}},
        {"id": "b", "type": "objects", "values": {"names": "Back"}},
        {"id": "m", "type": "material",
         "values": {"enable_inflate": True, "inflate_pressure": 100.0}},
        {"id": "g", "type": "group", "props": {"object_type": "SHELL"}, "values": {"name": "Cloth"}},
        {"id": "sew", "type": "seam",
         "values": {"vertices_a": runs["Front"], "vertices_b": runs["Back"]}},
        {"id": "Setup", "type": "output"}],
        "links": [["s.objects", "g.objects"], ["m.material", "g.material"],
                  ["g.group", "Setup.groups"], ["f.objects", "sew.a"],
                  ["b.objects", "sew.b"], ["sew.scene", "Setup.scene"]]})
    quiet = [call("check_node_graph", name="G"), call("apply_node_graph", name="G")]
    if any(reply.get("status") != "success" for reply in quiet):
        raise RuntimeError("the graph was refused: %s" % quiet)

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=state().project_name)

    def build_and_run():
        sent = call("transfer_data")
        transfer_line = solver_ui.inflation_said()
        wait(lambda: not dh.com.busy() and dh.facade.engine.state.solver.name == "READY")
        started = call("run_simulation")
        said_at_run = solver_ui.inflation_said()
        ran = dh._await_running_then_ready(timeout=120.0)
        dh.force_frame_query(expected_frames=5)
        dh.wait_not_busy(timeout=30.0)
        return sent, transfer_line, started, said_at_run, ran

    def middle(name):
        # The height of the middle of a sheet at the frame shown.
        obj = bpy.data.objects[name]
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        points = [obj.matrix_world @ v.co for v in evaluated.data.vertices
                  if max(abs(v.co.x), abs(v.co.y)) < 0.05]
        return sum(p.z for p in points) / len(points)

    sent, _, started, _, ran = build_and_run()
    dh.fetch_and_drain()
    bpy.context.scene.frame_set(6)
    gap = middle("Front") - middle("Back")
    dh.record("A_outward_normals_say_nothing",
              ran and all(SAID not in said(reply) for reply in (*quiet, sent, started))
              and solver_ui.inflation_said() == "" and gap > 0.04,
              {"gap": gap, "replies": [said(reply) for reply in (*quiet, sent, started)]})

    bpy.context.scene.frame_set(1)
    call("clear_local_animation")
    dh.wait_not_busy(timeout=30.0)
    flip_back()
    checked = call("check_node_graph", name="G")
    applied = call("apply_node_graph", name="G")
    dh.record("B_graph_check_and_apply_warn",
              SAID in said(checked) and SAID in said(applied),
              {"checked": said(checked), "applied": said(applied)})

    sent, transfer_line, started, said_at_run, ran = build_and_run()
    dh.record("C_transfer_and_run_warn",
              sent.get("status") == "success" and started.get("status") == "success"
              and all(SAID in text for text in (said(sent), said(started), transfer_line, said_at_run)),
              {"sent": str(sent)[:300], "started": str(started)[:300], "ran": ran,
               "lines": [transfer_line, said_at_run]})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
