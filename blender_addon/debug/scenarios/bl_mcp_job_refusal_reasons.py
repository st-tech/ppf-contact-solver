# File: scenarios/bl_mcp_job_refusal_reasons.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A tool refused because a job is running says which job, in the words the
# panel's greyed button shows, and calls it "another" job only when it is a
# job of the same kind.
#
# Each running job is stood in for by its own flag (Render Animation, an
# encode, a Resolve run, a static capture, a pin capture, a bake); nothing is
# solved, rendered or captured.
#
#   A. ``a_refusal_names_the_job_as_the_button_does`` -- under each job,
#      recapture_all_deformations, capture_static_deformation,
#      render_animation, symmetric_triangulate and convert_to_particle_mesh
#      are refused with the poll message of the panel's button for the same
#      action. recapture_all_deformations used to answer "Nothing to
#      re-capture, or a capture or bake is already running" whatever ran.
#   B. ``another_job_means_one_of_the_same_kind`` -- no reply of any listed
#      tool calls the job in its way "another bake job" unless the tool
#      bakes, or "another Capture Deformation job" unless it captures. A
#      mesh repair during a bake, and Render Animation during a static
#      capture, used to say so.
#   D. ``no_reply_names_an_api_function`` -- no refusal under any of those
#      jobs carries "bpy.ops" or "poll()": bake_all_animation,
#      bake_all_single_frame, bake_group_animation and bake_group_single_frame
#      fell through to the operator's poll and answered "Operator
#      bpy.ops.solver.bake_all_animation.poll() Static-collider capture is in
#      progress; wait for it to finish".
#   C. ``idle_takes_them`` -- with no job, the Re-capture button and the
#      mesh-edit guard are open, and symmetric_triangulate runs.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: polls and flags only; no window, GL or popup.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    reg = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()
    sdo = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])
    pco = __import__(pkg + ".ui.dynamics.pin_capture_ops", fromlist=["x"])
    bko = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])
    dbg = __import__(pkg + ".ui.debug_ops", fromlist=["x"])
    enc = __import__(pkg + ".core.encode_progress", fromlist=["x"])
    iso = __import__(pkg + ".mesh_ops.intersection_ops", fromlist=["x"])
    cleaning = __import__(pkg + ".mesh_ops.cleaning_ops", fromlist=["x"])

    def tool(name, args):
        return reg[name]["func"](args)

    plane = dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.configure_state(project_name="job_refusal_reasons", frame_count=10)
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
    ball = bpy.context.active_object
    ball.name = "Ball"

    # (tool, its arguments, the panel operator doing the same thing, kind)
    PAIRS = [
        ("recapture_all_deformations", {}, "solver.recapture_all_deformations", "capture"),
        ("capture_static_deformation", {"group_uuid": walls.uuid, "object_name": "Wall"},
         "object.capture_static_deformation", "capture"),
        ("render_animation", {}, "debug.render_animation", "other"),
        ("symmetric_triangulate", {"object_names": ["Ball"]}, "object.symmetric_triangulate", "other"),
        ("convert_to_particle_mesh", {"object_name": "Ball", "grain_radius": 0.1},
         "ppf.convert_to_particle_mesh", "other"),
        ("bake_all_animation", {}, "solver.bake_all_animation", "bake"),
        ("bake_all_single_frame", {}, "solver.bake_all_single_frame", "bake"),
        ("bake_group_animation", {"group_uuid": cloth.uuid, "object_name": plane.name},
         "object.bake_animation", "bake"),
        ("bake_group_single_frame", {"group_uuid": cloth.uuid, "object_name": plane.name},
         "object.bake_single_frame", "bake"),
        ("add_pin_keyframe", {"group_uuid": cloth.uuid, "vertex_group_identifier": plane.name + "::AllPin"},
         "object.make_pin_keyframe", "other"),
        ("clear_all_deformations", {}, None, "other"),
        ("migrate_pc2_cache", {}, None, "other"),
        ("resolve_intersections", {}, None, "other"),
        ("snap_to_vertices", {"object_a": "Ball", "object_b": "Wall"}, None, "other"),
    ]

    def flag(setter, value):
        return lambda: setter(value)

    JOBS = {
        "render": (flag(lambda v: dbg._render_anim_state.__setitem__("running", v), True),
                   flag(lambda v: dbg._render_anim_state.__setitem__("running", v), False)),
        "encode": (lambda: enc.begin(1, "probe"), enc.end),
        "resolve": (lambda: iso.set_busy({"kind": "probe"}), lambda: iso.set_busy(None)),
        "static_capture": (flag(lambda v: sdo._capture_job.__setitem__("active", v), True),
                           flag(lambda v: sdo._capture_job.__setitem__("active", v), False)),
        "pin_capture": (flag(lambda v: pco._capture_job.__setitem__("active", v), True),
                        flag(lambda v: pco._capture_job.__setitem__("active", v), False)),
        "bake": (flag(lambda v: bko._bake_job.__setitem__("active", v), True),
                 flag(lambda v: bko._bake_job.__setitem__("active", v), False)),
    }

    def poll_message(idname):
        cat, name = idname.split(".", 1)
        op = getattr(getattr(bpy.ops, cat), name)
        if op.poll():
            return None
        try:
            op("EXEC_DEFAULT")
        except RuntimeError as exc:
            text = str(exc)
            return text.split("poll() ", 1)[-1].strip()
        return "<poll false but the call ran>"

    mismatched, another, api_text = [], [], []
    seen = {}
    for job, (on, off) in JOBS.items():
        on()
        try:
            for name, args, idname, kind in PAIRS:
                # The button's own poll decides first (reading it writes
                # nothing), so a job that does not hold this button, such as an
                # encode for Make Keyframe, which only reads the frame, expects
                # the tool to accept as well: the tool and the button agree.
                shown = poll_message(idname) if idname is not None else None
                button_free = (idname is not None and shown is None
                               and not (job == "render" and name == "render_animation"))
                reply = tool(name, args)
                text = str(reply.get("message", ""))
                seen[job + ":" + name] = text[:200]
                refused = reply.get("status") == "error"
                if button_free:
                    if refused:
                        mismatched.append((job, name, "button available", text[:200]))
                elif not refused:
                    mismatched.append((job, name, "accepted", text[:200]))
                elif idname is not None and not (job == "render" and name == "render_animation"):
                    # Render Animation's own running render is told by the
                    # tool more exactly ("already running") than by the
                    # Stop button the panel shows instead.
                    if not shown or shown not in text:
                        mismatched.append((job, name, shown, text[:200]))
                low = text.lower()
                if "bpy.ops" in text or "poll()" in text:
                    api_text.append((job, name, text[:200]))
                if ("another bake job" in low and kind != "bake") or (
                        "another capture deformation job" in low and kind != "capture"):
                    another.append((job, name, text[:200]))
        finally:
            off()

    dh.record("A_a_refusal_names_the_job_as_the_button_does", not mismatched,
              {"mismatched": mismatched, "replies": seen})
    dh.record("B_another_job_means_one_of_the_same_kind", not another,
              {"another": another})
    dh.record("D_no_reply_names_an_api_function", not api_text,
              {"api_text": api_text})

    solver_ui = __import__(pkg + ".ui.solver", fromlist=["x"])
    recapture_open = bool(solver_ui.SOLVER_OT_RecaptureAllDeformations.poll(bpy.context))
    guard = cleaning.mesh_edit_refusal()
    triangulated = tool("symmetric_triangulate", {"object_names": ["Ball"]})
    dh.record("C_idle_takes_them",
              recapture_open and guard == "" and triangulated.get("status") == "success",
              {"recapture_open": recapture_open, "guard": guard,
               "triangulated": triangulated})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
