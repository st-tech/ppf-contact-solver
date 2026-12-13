# File: scenarios/bl_mcp_job_refusals_name_no_api.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# No tool answers a refusal with the name of a Blender API function.
#
# A tool that presses a panel operator and does not name the reason of the
# operator's poll itself gets bpy.ops' text instead: "Operator
# bpy.ops.object.x.poll() ...". Every operator-backed tool is called with
# each job held in turn (a bake, a STATIC and a pin capture, Render
# Animation, an encode, a Resolve run), as the panel sees them, and no reply
# may carry "bpy.ops" or "poll()".
#
#   A. no_refusal_names_an_api_function -- over every tool and job.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    dh = DriverHelpers(pkg, result)
    reg = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()
    sdo = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])
    pco = __import__(pkg + ".ui.dynamics.pin_capture_ops", fromlist=["x"])
    bko = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])
    dbg = __import__(pkg + ".ui.debug_ops", fromlist=["x"])
    enc = __import__(pkg + ".core.encode_progress", fromlist=["x"])
    iso = __import__(pkg + ".mesh_ops.intersection_ops", fromlist=["x"])

    def tool(name, args):
        return reg[name]["func"](dict(args))

    uuids = {}

    def setup():
        plane = dh.reset_scene_to_pinned_plane(name="Sheet")
        dh.configure_state(project_name="job_no_api", frame_count=10)
        cloth = dh.api.solver.create_group("Cloth", "SHELL")
        cloth.add(plane.name)
        cloth.create_pin(plane.name, "AllPin")
        bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, -2.0))
        wall = bpy.context.active_object
        wall.name = "Wall"
        wall.shape_key_add(name="Basis")
        lift = wall.shape_key_add(name="Lift")
        lift.value = 0.0
        lift.keyframe_insert("value", frame=1)
        lift.value = 1.0
        lift.keyframe_insert("value", frame=5)
        walls = dh.api.solver.create_group("Walls", "STATIC")
        walls.add(wall.name)
        bpy.ops.mesh.primitive_ico_sphere_add(radius=0.3, location=(3.0, 0.0, 0.0))
        bpy.context.active_object.name = "Ball"
        groups = reg["get_active_groups"]["func"]({})["groups"]
        uuids.update({g["name"]: g["uuid"] for g in groups})

    CLOTH = lambda: uuids["Cloth"]
    PIN = "Sheet::AllPin"
    CALLS = [
        ("bake_group_animation", lambda: {"group_uuid": uuids["Walls"], "object_name": "Wall"}),
        ("bake_group_single_frame", lambda: {"group_uuid": uuids["Walls"], "object_name": "Wall"}),
        ("bake_all_animation", lambda: {}),
        ("bake_all_single_frame", lambda: {}),
        ("capture_static_deformation", lambda: {"group_uuid": uuids["Walls"], "object_name": "Wall"}),
        ("clear_static_deformation", lambda: {"group_uuid": uuids["Walls"], "object_name": "Wall"}),
        ("capture_pin_deformation", lambda: {"group_uuid": CLOTH(), "vertex_group_identifier": PIN}),
        ("clear_pin_deformation", lambda: {"group_uuid": CLOTH(), "vertex_group_identifier": PIN}),
        ("recapture_all_deformations", lambda: {}),
        ("clear_all_deformations", lambda: {}),
        ("refresh_full_pin_state", lambda: {"group_uuid": CLOTH(), "vertex_group_identifier": PIN}),
        ("add_pin_keyframe", lambda: {"group_uuid": CLOTH(), "vertex_group_identifier": PIN}),
        ("delete_pin_keyframes", lambda: {"group_uuid": CLOTH(), "vertex_group_identifier": PIN}),
        ("select_pin_vertices", lambda: {"group_uuid": CLOTH(), "vertex_group_identifier": PIN, "select": True}),
        ("rename_pin_vertex_group", lambda: {"group_uuid": CLOTH(), "vertex_group_identifier": PIN, "new_name": "Other"}),
        ("move_pin_vertex_group", lambda: {"group_uuid": CLOTH(), "vertex_group_identifier": PIN, "direction": "UP"}),
        ("add_objects_to_group", lambda: {"group_uuid": CLOTH(), "object_names": ["Ball"]}),
        ("duplicate_group", lambda: {"group_uuid": CLOTH()}),
        ("create_group", lambda: {"name": "Extra", "type": "SHELL"}),
        ("scan_meshes", lambda: {"object_names": ["Ball"]}),
        ("merge_by_distance", lambda: {"object_names": ["Ball"], "merge_threshold": 0.001}),
        ("remove_loose_vertices", lambda: {"object_names": ["Ball"]}),
        ("dissolve_degenerate_faces", lambda: {"object_names": ["Ball"]}),
        ("delete_duplicate_faces", lambda: {"object_names": ["Ball"]}),
        ("triangulate_for_solver", lambda: {"object_names": ["Ball"]}),
        ("recalculate_normals_outside", lambda: {"object_names": ["Ball"]}),
        ("symmetric_triangulate", lambda: {"object_names": ["Ball"]}),
        ("resolve_intersections", lambda: {"object_names": ["Ball"]}),
        ("resolve_all_intersections", lambda: {}),
        ("triangulate_degenerate_faces", lambda: {}),
        ("transfer_data", lambda: {}),
        ("update_params", lambda: {}),
        ("run_simulation", lambda: {}),
        ("resume_simulation", lambda: {}),
        ("fetch_animation", lambda: {}),
        ("clear_local_animation", lambda: {}),
        ("remove_stale_caches", lambda: {}),
        ("migrate_pc2_cache", lambda: {"keep_copy": True}),
        ("render_animation", lambda: {}),
        ("delete_group", lambda: {"group_uuid": uuids["Walls"]}),
        ("delete_all_groups", lambda: {}),
    ]

    def flag(d, key, value):
        return lambda: d.__setitem__(key, value)

    JOBS = {
        "render": (flag(dbg._render_anim_state, "running", True), flag(dbg._render_anim_state, "running", False)),
        "encode": (lambda: enc.begin(1, "probe"), enc.end),
        "resolve": (lambda: iso.set_busy({"kind": "probe"}), lambda: iso.set_busy(None)),
        "static_capture": (flag(sdo._capture_job, "active", True), flag(sdo._capture_job, "active", False)),
        "pin_capture": (flag(pco._capture_job, "active", True), flag(pco._capture_job, "active", False)),
        "bake": (flag(bko._bake_job, "active", True), flag(bko._bake_job, "active", False)),
    }

    bad, seen = [], {}
    for job, (on, off) in JOBS.items():
        setup()
        on()
        try:
            for name, args in CALLS:
                if name not in reg:
                    bad.append((job, name, "not registered"))
                    continue
                try:
                    reply = tool(name, args())
                except Exception as exc:
                    reply = {"status": "error", "message": "RAISED %s: %s" % (type(exc).__name__, exc)}
                text = str(reply.get("message", ""))
                seen[job + ":" + name] = (reply.get("status"), text[:160])
                if "bpy.ops" in text or "poll()" in text or text.startswith("RAISED"):
                    bad.append((job, name, text[:240]))
        finally:
            off()
    check("A_no_refusal_names_an_api_function", not bad, {"bad": bad, "seen": seen})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
