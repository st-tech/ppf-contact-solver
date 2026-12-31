# File: scenarios/bl_compat_refused_values.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Values with no meaning, which earlier releases took and this one refuses by
# the owner's decision of 2026-12-30, and the old file that must still run.
#
#   A. tools_refuse -- the tools refuse a number past its setting's bound,
#      naming the setting, and write nothing.
#   A2. the same for stitch_stiffness and contact_gap_limit_percent.
#   B. shrink_on_a_shell -- a SHELL group refuses 'shrink', naming shrink_x
#      and shrink_y.
#   C. left_over_shrink_runs -- a group that shrank as a SOLID and is a SHELL
#      now sends no 'shrink', builds and runs.
#   D. build_refuses -- a scene that does carry such a value fails at build,
#      before any Run, naming the value.
#   E. unjoined_run -- sew_seam refuses a run that skips vertices, naming them,
#      and writes nothing.
#   F. stored_unjoined_seam -- a saved seam of that shape keeps its stitch,
#      rebuilds, can be sewn again, and survives a node graph's Apply.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["x"])
    params = __import__(pkg + ".core.encoder.params", fromlist=["x"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3)
    sheet = bpy.context.active_object
    sheet.name = "Sheet"
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.join(os.path.dirname(PROBE_DIR), "refused.blend"))

    root = dh.configure_state(project_name="compat_refused_values",
                              frame_count=3)
    cloth = dh.api.solver.create_group("Cloth", "SOLID")
    cloth.add(sheet.name)
    group = root.object_group_0
    group.shrink = 0.8
    group.object_type = "SHELL"
    state = root.state

    tools = decorators.get_handler_registry()

    def call(name, arguments):
        try:
            said = tools[name]["func"](arguments)
        except Exception as exc:  # the refusal is raised to the caller
            return str(exc)
        return str(said.get("message") or said.get("error") or said)

    before = (state.air_density, state.constraint_ghat, group.contact_offset)
    air = call("set_scene_parameters", {"air_density": -1.0})
    ghat = call("set_scene_parameters", {"constraint_ghat": 0.0})
    offset = call("set_group_material_properties", {
        "group_uuid": group.uuid, "properties": {"contact_offset": -0.001}})
    others = {
        name: call("set_group_material_properties", {
            "group_uuid": group.uuid, "properties": {name: -1.0}})
        for name in ("stitch_stiffness", "contact_gap_limit_percent")
    }
    dh.record("A2_tools_refuse_group_values",
              all(name in said and "outside" in said for name, said in others.items()),
              others)
    dh.record(
        "A_tools_refuse",
        "air_density" in air and "constraint_ghat" in ghat
        and "contact_offset" in offset
        and (state.air_density, state.constraint_ghat, group.contact_offset) == before,
        {"air": air, "ghat": ghat, "offset": offset},
    )

    shell = call("set_group_material_properties", {
        "group_uuid": group.uuid, "properties": {"shrink": 0.9}})
    dh.record("B_shrink_on_a_shell",
              "shrinks a SOLID only" in shell and "shrink_x and shrink_y" in shell
              and abs(group.shrink - 0.8) < 1e-6, {"said": shell})

    def build(message):
        data, param = dh.encode_payload()
        dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
                   project_name=state.project_name)
        dh.com.build_pipeline(
            data=data, param=param,
            data_hash=dh.encoder_mesh.compute_data_hash(bpy.context),
            param_hash=params.compute_param_hash(bpy.context),
            message=message, on_landed=dh.record_transfer(),
        )
        deadline = time.time() + 90.0
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            s = dh.facade.engine.state
            if (s.activity.name == "IDLE"
                    and s.solver.name in ("READY", "RESUMABLE", "FAILED")):
                return s.solver.name, (s.server_error or s.error or "")
            time.sleep(0.3)
        return "TIMEOUT", ""

    groups = dh.decode_addon_blob(dh.encode_payload()[1])["group"]
    sent = sorted({key for entry in groups for key in entry[0]
                   if key.startswith("shrink")})
    built, why = build("compat_refused_values:left_over")
    ran = built == "READY" and dh.run_and_wait(timeout=90.0)
    dh.record("C_left_over_shrink_runs",
              sent == ["shrink-x", "shrink-y"] and bool(ran),
              {"sent": sent, "built": built, "error": why[-300:]})

    def refused(owner, name, stand_in, expected, message):
        kept = getattr(owner, name)
        setattr(owner, name, stand_in)
        try:
            solver, error = build(message)
        finally:
            setattr(owner, name, kept)
        return solver == "FAILED" and expected in error, error[:200]

    air_ok, air_said = refused(
        params, "_air",
        lambda _: {"air-density": -1.0, "air-friction": 0.2},
        "'air-density' is -1.0: it must be 0 or more",
        "compat_refused_values:air")
    gap = group.contact_gap
    offset_ok, offset_said = refused(
        params, "object_contact_lengths",
        lambda *a, **k: (gap, -0.001),
        "'contact-offset' is",
        "compat_refused_values:offset")
    dh.record("D_build_refuses", air_ok and offset_ok,
              {"air": air_said, "offset": offset_said})

    seam_ops = __import__(pkg + ".mesh_ops.seam_ops", fromlist=["x"])
    runs = __import__(pkg + ".core.compat.seam_runs", fromlist=["x"])
    call("delete_group", {"group_uuid": group.uuid})
    bpy.data.objects.remove(sheet)
    for name, x in (("Left", 0.0), ("Right", 2.5)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, location=(x, 0, 0))
        bpy.context.view_layer.objects.active.name = name
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Left")
    cloth.add("Right")
    state = dh.groups.get_addon_data(bpy.context.scene).state
    skipping = {"object_a": "Left", "vertices_a": [0, 2, 4], "object_b": "Right",
                "vertices_b": [0, 1, 2]}
    said = call("sew_seam", skipping)
    dh.record("E_unjoined_run",
              "no edge between vertices 0 and 2, 2 and 4" in said
              and len(state.merge_pairs) == 0, {"said": said})

    # A node graph of an earlier release that sewed such a run, applied as that
    # release did (the runs held), saved and opened again.
    call("delete_group", {"group_uuid": dh.groups.get_addon_data(
        bpy.context.scene).object_group_0.uuid})
    graph = {"nodes": [
        {"id": "Cloth", "type": "group", "props": {"object_type": "SHELL"}},
        {"id": "m", "type": "objects", "values": {"names": ["Left", "Right"]}},
        {"id": "a", "type": "objects", "values": {"names": ["Left"]}},
        {"id": "b", "type": "objects", "values": {"names": ["Right"]}},
        {"id": "s", "type": "seam", "values": {"vertices_a": "0,2,4", "vertices_b": "0,1,2"}},
        {"id": "Setup", "type": "output"}],
        "links": [["m.objects", "Cloth.objects"], ["Cloth.group", "Setup.groups"],
                  ["a.objects", "s.a"], ["b.objects", "s.b"], ["s.scene", "Setup.scene"]]}
    with runs.sewing_again([{"a": [0, 2, 4], "b": [0, 1, 2]}]):
        call("create_node_graph", {"name": "G", "graph": graph})
        first = call("apply_node_graph", {"name": "G"})
    path = os.path.join(os.path.dirname(PROBE_DIR), "unjoined_seam.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    state = dh.groups.get_addon_data(bpy.context.scene).state

    def seams():
        return [seam for pair in state.merge_pairs for seam in seam_ops.read_seams(pair)]

    stitched = len(state.merge_pairs) == 1 and bool(state.merge_pairs[0].cross_stitch_json)
    if stitched:
        seam_ops.rebuild_pair(bpy.context.scene, state.merge_pairs[0])
    again = call("sew_seam", skipping)
    edited = call("edit_node_graph", {"name": "G", "edits": [
        {"op": "set", "id": "s", "values": {"name": "Old Seam"}}]})
    applied = call("apply_node_graph", {"name": "G"})
    held = seams()
    dh.record("F_stored_unjoined_seam",
              stitched and "Sewed Left to Right" in again
              and len(held) == 1 and held[0]["name"] == "Old Seam"
              and held[0]["a"] == [0, 2, 4],
              {"first": first[:200], "stitched": stitched, "again": again,
               "edited": edited[:200], "applied": applied[:300], "seams": held})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
