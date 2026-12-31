# File: scenarios/bl_compat_node_graph.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A node graph applied by an older add-on, whose record holds nothing of what
# Apply replaced, and a graph that drops a switch while setting what it greys.
#
#   A. old_record_reverts_nothing -- the setting left out keeps its value and
#      nothing is refused.
#   B. old_record_transfers_and_runs -- the scene then builds, runs and fetches.
#   C. dropped_switch_keeps_the_setting -- leaving out use_scene_gravity while
#      setting gravity applies, keeps the switch and says so, twice over.
#   D. old_entries_are_the_graphs -- in a file whose Apply marked no entry, the
#      ones it wrote are still replaced and those added by hand still stay.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
PLATFORMS = ("linux", "darwin")

_DRIVER_BODY = r"""
import json
import os
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    dh = DriverHelpers(pkg, result)
    tools = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()

    def call(tool, **args):
        return tools[tool]["func"](args)

    def state():
        return dh.groups.get_addon_data(bpy.context.scene).state

    def edit(*edits):
        call("edit_node_graph", name="G", edits=list(edits))

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=0.5,
                                    location=(0.0, 0.0, 1.0))
    bpy.context.view_layer.objects.active.name = "Sheet"
    path = os.path.join(PROBE_DIR, "compat_node_graph.blend")
    dh.save_blend(PROBE_DIR, "compat_node_graph.blend")
    root = dh.configure_state(project_name="compat_node_graph", frame_count=10,
                             gravity=(0.0, 0.0, -9.8))
    dh.api.solver.create_group("Cloth", "SHELL").add("Sheet")
    call("create_node_graph", name="G", graph={"nodes": [
        {"id": "Set", "type": "scene_settings", "values": {"vertex_air_damp": 0.25}},
        {"id": "Setup", "type": "output"}], "links": [["Set.scene", "Setup.scene"]]})
    call("apply_node_graph", name="G")

    # As an older add-on wrote it: the record of an Apply held no "value" entry.
    store = __import__(pkg + ".nodes.tree", fromlist=["x"]).scene_nodes()
    old = json.loads(store.record)
    old["scene"] = {k: v for k, v in old["scene"].items() if not k.startswith("value ")}
    store.record = json.dumps(old)
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    edit({"op": "remove", "id": "Set"})
    reply = call("apply_node_graph", name="G")
    dh.record("A_old_record_reverts_nothing",
              reply.get("status") != "error" and reply["change_count"] == 0
              and abs(state().vertex_air_damp - 0.25) < 1e-6,
              {"reply": str(reply)[:400]})

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=state().project_name)
    dh.build_and_wait(data_bytes, param_bytes, "compat_node_graph:build",
                      data_hash=dh.encoder_mesh.compute_data_hash(bpy.context))
    dh.run_and_wait()
    dh.force_frame_query(expected_frames=10)
    dh.fetch_and_drain()
    solved = dh.read_pc2(dh.find_pc2_for(bpy.data.objects["Sheet"]))
    dh.record("B_old_record_transfers_and_runs",
              len(solved) >= 9 and float(solved[-1][0][2]) < float(solved[0][0][2]),
              {"frames": len(solved), "first": [float(x) for x in solved[0][0]],
               "last": [float(x) for x in solved[-1][0]],
               "gravity": list(state().gravity_3d), "scene_g": state().use_scene_gravity})

    bpy.ops.solver.clear_animation()
    state().use_scene_gravity = True
    edit({"op": "add", "node": {"id": "Own", "type": "scene_settings",
                                "values": {"use_scene_gravity": False}}},
         {"op": "link", "from": "Own.scene", "to": "Setup.scene"})
    call("apply_node_graph", name="G")
    edit({"op": "set", "id": "Own",
          "values": {"use_scene_gravity": None, "gravity": [0.0, 0.0, -2.0]}})
    replies = [call("apply_node_graph", name="G") for _ in range(2)]
    said = " ".join(w["message"] for reply in replies for w in reply.get("warnings", []))
    dh.record("C_dropped_switch_keeps_the_setting",
              all(reply.get("status") != "error" for reply in replies)
              and not state().use_scene_gravity
              and abs(state().gravity_3d[2] + 2.0) < 1e-6
              and "use_scene_gravity stays" in said,
              {"replies": [str(reply)[:300] for reply in replies]})

    bpy.ops.mesh.primitive_cube_add(size=0.2, location=(2.0, 0.0, 0.0))
    bpy.context.view_layer.objects.active.name = "Wall"
    call("create_node_graph", name="H", graph={"nodes": [
        {"id": "o", "type": "objects", "values": {"names": "Wall"}},
        {"id": "g", "type": "group", "props": {"object_type": "STATIC"}},
        {"id": "m", "type": "static_operation", "props": {"op_type": "MOVE_BY"},
         "values": {"delta": [0, 0, 0.1]}},
        {"id": "Setup", "type": "output"}],
        "links": [["o.objects", "g.objects"], ["m.setting", "g.settings"], ["g.group", "Setup.groups"]]})
    call("apply_node_graph", name="H")

    def wall():
        group = next(g for g in dh.groups.iterate_active_object_groups(bpy.context.scene)
                     if g.object_type == "STATIC")
        return group, group.assigned_objects[0]

    # As an older add-on left it: the entry it wrote carries no mark, and one
    # was added by hand on top of it.
    group, assigned = wall()
    assigned.static_ops[0].from_graph = False
    call("add_static_op", group_uuid=group.uuid, object_name="Wall", op_type="SPIN")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    marked = [bool(o.from_graph) for o in wall()[1].static_ops]
    call("edit_node_graph", name="H", edits=[{"op": "set", "id": "m", "values": {"delta": [0, 0, 0.3]}}])
    reply = call("apply_node_graph", name="H")
    held = [[o.op_type, round(o.delta[2], 3)] for o in wall()[1].static_ops]
    dh.record("D_old_entries_are_the_graphs",
              marked == [False, True] and reply.get("status") != "error"
              and [h[0] for h in held] == ["SPIN", "MOVE_BY"] and held[1][1] == 0.3,
              {"marked": marked, "held": held, "reply": str(reply)[:300]})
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
