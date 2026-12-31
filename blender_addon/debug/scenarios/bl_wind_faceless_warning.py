# File: scenarios/bl_wind_faceless_warning.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Wind pushes on faces, so a rod and a sand grain do not move in it. The node
# graph's Check and Apply, Transfer and Run say so; nothing else changes.
#
#   A. still_air_says_nothing -- with no wind no reply carries the warning.
#   B. graph_check_and_apply_warn -- a graph setting wind on a scene with a rod
#      group warns at Check, before anything is written, and at Apply.
#   C. transfer_and_run_warn -- the replies of Transfer and Run name the group,
#      and the operators report the same line.
#   D. keyed_and_field_wind -- wind that is keyed up from nothing warns, and a
#      Wind force field warns only where it reaches the rod.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
PLATFORMS = ("linux", "darwin")

_DRIVER_BODY = r"""
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
SAID = "Wind does not move these rod and sand groups: 'Hose'"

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
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=0.5,
                                    location=(0.0, 0.0, 1.0))
    bpy.context.view_layer.objects.active.name = "Sheet"
    mesh = bpy.data.meshes.new("Line")
    mesh.from_pydata([(1.0 + 0.1 * i, 0.0, 1.0) for i in range(6)],
                     [(i, i + 1) for i in range(5)], [])
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Line", mesh))
    dh.save_blend(PROBE_DIR, "wind_faceless.blend")
    dh.configure_state(project_name="wind_faceless", frame_count=6, gravity=(0.0, 0.0, -9.8))
    call("create_node_graph", name="G", graph={"nodes": [
        {"id": "s", "type": "objects", "values": {"names": "Sheet"}},
        {"id": "g", "type": "group", "props": {"object_type": "SHELL"}, "values": {"name": "Cloth"}},
        {"id": "l", "type": "objects", "values": {"names": "Line"}},
        {"id": "r", "type": "group", "props": {"object_type": "ROD"}, "values": {"name": "Hose"}},
        {"id": "Setup", "type": "output"}],
        "links": [["s.objects", "g.objects"], ["g.group", "Setup.groups"],
                  ["l.objects", "r.objects"], ["r.group", "Setup.groups"]]})
    quiet = [call("check_node_graph", name="G"), call("apply_node_graph", name="G")]
    call("edit_node_graph", name="G", edits=[
        {"op": "add", "node": {"id": "w", "type": "scene_settings",
                               "values": {"wind_direction": [1, 0, 0], "wind_strength": 3.0}}},
        {"op": "link", "from": "w.scene", "to": "Setup.scene"}])
    checked = call("check_node_graph", name="G")
    untouched = state().wind_strength
    applied = call("apply_node_graph", name="G")
    dh.record("B_graph_check_and_apply_warn",
              SAID in said(checked) and SAID in said(applied) and untouched == 0.0
              and abs(state().wind_strength - 3.0) < 1e-6,
              {"checked": said(checked), "applied": said(applied), "untouched": untouched})

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=state().project_name)

    def build_and_run():
        sent = call("transfer_data")
        transfer_line = solver_ui.wind_said()
        wait(lambda: not dh.com.busy() and dh.facade.engine.state.solver.name == "READY")
        started = call("run_simulation")
        said_at_run = solver_ui.wind_said()
        ran = dh._await_running_then_ready(timeout=120.0)
        dh.force_frame_query(expected_frames=5)
        dh.wait_not_busy(timeout=30.0)
        return sent, transfer_line, started, said_at_run, ran

    sent, transfer_line, started, said_at_run, ran = build_and_run()
    dh.record("C_transfer_and_run_warn",
              sent.get("status") == "success" and started.get("status") == "success" and ran
              and all(SAID in text for text in (said(sent), said(started), transfer_line, said_at_run)),
              {"sent": str(sent)[:300], "started": str(started)[:300], "ran": ran,
               "lines": [transfer_line, said_at_run]})

    call("edit_node_graph", name="G", edits=[{"op": "set", "id": "w", "values": {"wind_strength": 0.0}}])
    calm = call("apply_node_graph", name="G")
    still = call("update_params")
    wait(lambda: not dh.com.busy())
    dh.record("A_still_air_says_nothing",
              all(SAID not in said(reply) for reply in (*quiet, calm, still)) and solver_ui.wind_said() == "",
              {"replies": [said(reply) for reply in (*quiet, calm, still)], "still": str(still)[:300]})

    call("set_scene_parameters", wind_strength=0.0, wind_direction=[1, 0, 0])
    call("add_dynamic_param", param_type="WIND")
    call("add_dynamic_param_keyframe", param_type="WIND", frame=4, wind_strength=5.0, wind_direction=[1, 0, 0])
    keyed = call("update_params")
    wait(lambda: not dh.com.busy())
    call("remove_dynamic_param", param_type="WIND")
    call("set_scene_parameters", wind_strength=0.0)
    bpy.ops.object.effector_add(type="WIND", location=(0.0, -2.0, 1.0))
    field = bpy.context.object
    field.field.strength = 5.0
    state().air_density = max(state().air_density, 0.001)
    every = call("update_params")
    wait(lambda: not dh.com.busy())
    shell = next(g for g in call("get_active_groups")["groups"] if g["name"] == "Cloth")
    call("set_force_field_targets", source=field.name, group_uuids=[shell["uuid"]])
    some = call("update_params")
    wait(lambda: not dh.com.busy())
    dh.record("D_keyed_and_field_wind",
              SAID in said(keyed) and SAID in said(every) and SAID not in said(some)
              and some.get("status") == "success",
              {"keyed": str(keyed)[:300], "every": str(every)[:300], "some": str(some)[:300]})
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
