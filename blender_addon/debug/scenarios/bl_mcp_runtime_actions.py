# File: scenarios/bl_mcp_runtime_actions.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP runtime tools whose effect is read back from Blender.
#
# The tools are called through the handler registry. The driver holds the
# main thread, so a modal operator is driven by hand: a stand-in runs the
# operator class's own execute and modal against a context whose window
# manager registers nothing.
#
#   A. ``viewport_previews_round_trip`` -- set_viewport_preview writes the
#      eye of a pin, of an operation (with Show Vertex), of a static
#      operation and of a collider, and the group's switches;
#      get_viewport_previews reports them.
#   B. ``viewport_preview_refusals_write_nothing`` -- a switch the panel does
#      not draw there, a mixed address, a value past its limit and an index
#      out of range are refused and change nothing.
#   C. ``curve_numbers_past_a_limit_are_refused`` -- create_curve refuses a
#      resolution Blender would clamp, leaving the object it would have
#      replaced; the limits themselves are taken.
#   D. ``curve_builder_leaves_nothing_behind`` -- a refused set_curve_material
#      creates no material, and a builder replaced before it was finalized
#      leaves no curve datablock.
#   E. ``clickable_is_blenders_poll`` -- get_ui_element_status reports an
#      operator without a poll as clickable.
#   F. ``bounding_box_measured_in_edit_mode`` -- a vertex moved in Edit Mode
#      and not yet written back counts in the diagonal.
#   G. ``recapture_all_outcome_is_readable`` -- get_modal_job_status reports
#      what Re-capture All Deformations ended with.
#   H. ``bake_names_the_hair_it_left`` -- the bake outcome lists the Hair
#      Curves objects that stay on the solver cache.
#   I. ``server_command_waits_for_its_answer`` -- the server command operator
#      is not complete while its query is in flight.
#   J. ``refused_start_keeps_the_device`` -- start_remote_server refused by
#      the button's own check puts the compute device back, on a connection
#      that reads it there (the native one is stood in as SSH or Docker).
#   K. ``start_refused_while_starting`` -- a server still launching is not
#      started over.
#   L. ``abort_bake_stops_a_running_bake`` -- abort_bake ends the job on its
#      next tick and get_modal_job_status says it was aborted.
#   M. ``render_reports_what_it_deleted`` -- after the first frame, a Debug
#      Render's status counts only the earlier frame files that went, and
#      names one it could not delete.
#   P. ``render_writes_the_names_render_animation_does`` -- with File
#      Extensions off, a Debug Render writes the names with no extension, as
#      Blender's Render Animation does, and counts those as the existing
#      frame files.
#   N. ``failed_git_pull_start_is_an_error`` -- git_pull_local with no git to
#      run answers an error.
#   O. ``install_is_in_flight_at_once`` -- an install is reported running from
#      the call on, before its thread has run, and a second is refused.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import tempfile
import time
import traceback

import bmesh

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>


class _WindowTimer:
    # Has fired again each time it is asked how long it has run.

    def __init__(self):
        self._asked = 0

    @property
    def time_duration(self):
        self._asked += 1
        return self._asked


class _WindowManager:
    def event_timer_add(self, *a, **kw):
        return _WindowTimer()

    def event_timer_remove(self, timer):
        pass

    def modal_handler_add(self, op):
        pass


class _Context:
    window_manager = _WindowManager()

    def __getattr__(self, name):
        return getattr(bpy.context, name)


class _Timer:
    type = "TIMER"


class _Operator:
    def __init__(self, cls):
        self._cls = cls
        self.reports = []

    def __getattr__(self, name):
        for klass in self._cls.__mro__:
            if name in klass.__dict__:
                attr = klass.__dict__[name]
                return attr.__get__(self, type(self)) if hasattr(attr, "__get__") else attr
        raise AttributeError(name)

    def report(self, kind, message):
        self.reports.append((sorted(kind), message))

    def drive(self):
        context = _Context()
        answer = self.execute(context)
        deadline = time.time() + 60.0
        while answer == {"RUNNING_MODAL"} and time.time() < deadline:
            answer = self.modal(context, _Timer())
        return sorted(answer)


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["SOLVER_OT_RecaptureAllDeformations"])
    bake_ui = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])
    debug_ui = __import__(pkg + ".ui.debug_ops", fromlist=["DEBUG_OT_ExecuteServer"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["create_pc2_file"])
    uuids = __import__(pkg + ".core.uuid_registry", fromlist=["get_or_create_object_uuid"])
    com = dh.com

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def refused(answer, needle=""):
        return answer.get("status") == "error" and needle in answer.get("message", "")

    def done(name, arguments=None):
        answer = tool(name, arguments)
        if answer.get("status") != "success":
            raise RuntimeError("%s: %s" % (name, answer.get("message")))
        return answer

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    dh.reset_scene_to_pinned_plane(name="ActMesh")
    dh.save_blend(PROBE_DIR, "runtime_actions.blend")
    root = dh.configure_state(project_name="runtime_actions", frame_count=4)
    cloth = done("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    done("add_objects_to_group", {"group_uuid": cloth, "object_names": ["ActMesh"]})
    done("add_pin_vertex_group", {"group_uuid": cloth,
                                  "vertex_group_identifier": "ActMesh::AllPin"})
    done("add_pin_operation", {"group_uuid": cloth,
                               "vertex_group_identifier": "ActMesh::AllPin",
                               "op_type": "SPIN", "spin_center_mode": "VERTEX",
                               "spin_center_vertex": 0})
    bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.0, 0.0, -3.0))
    bpy.context.object.name = "Floor"
    floor = done("create_group", {"name": "Fixed", "type": "STATIC"})["group_uuid"]
    done("add_objects_to_group", {"group_uuid": floor, "object_names": ["Floor"]})
    done("add_static_op", {"group_uuid": floor, "object_name": "Floor",
                           "op_type": "MOVE_BY", "delta": [0.0, 0.0, 0.1]})
    done("add_invisible_wall", {"position": [0, 0, -5], "normal": [0, 0, 1]})

    # ----- A --------------------------------------------------------
    pin_address = {"group_uuid": cloth, "vertex_group_identifier": "ActMesh::AllPin"}
    done("set_viewport_preview", {"group_uuid": cloth, "velocity": True,
                                  "lock_translation": True, "pin_size": 20.0})
    done("set_viewport_preview", {**pin_address, "show": False})
    done("set_viewport_preview", {**pin_address, "operation_index": 0,
                                  "show": True, "show_center": True})
    done("set_viewport_preview", {"group_uuid": floor, "object_name": "Floor",
                                  "static_op_index": 0, "show": True})
    done("set_viewport_preview", {"collider_index": 0, "show": True})
    addon = groups.get_addon_data(bpy.context.scene)
    cloth_group = next(g for g in groups.iterate_active_object_groups(bpy.context.scene)
                       if g.uuid == cloth)
    floor_group = next(g for g in groups.iterate_active_object_groups(bpy.context.scene)
                       if g.uuid == floor)
    pin = cloth_group.pin_vertex_groups[0]
    stored = (
        cloth_group.preview_velocity, cloth_group.preview_lock_translation,
        cloth_group.pin_overlay_size, pin.show_overlay,
        pin.operations[0].show_overlay, pin.operations[0].show_vertex_spin,
        floor_group.assigned_objects[0].static_ops[0].show_overlay,
        addon.state.invisible_colliders[0].show_preview,
    )
    report = done("get_viewport_previews")
    by_uuid = {g["group_uuid"]: g for g in report["groups"]}
    shown = by_uuid[cloth]
    dh.record(
        "A_viewport_previews_round_trip",
        stored == (True, True, 20.0, False, True, True, True, True)
        and shown["velocity"] and shown["pin_size"] == 20.0
        and shown["pins"][0]["show"] is False
        and shown["pins"][0]["operations"][0]["show_center"] is True
        and by_uuid[floor]["static_ops"][0]["show"] is True
        and report["colliders"][0]["show"] is True,
        {"stored": stored, "report": report},
    )

    # ----- B --------------------------------------------------------
    before = done("get_viewport_previews")
    answers = {
        "hinge_on_shell": tool("set_viewport_preview",
                               {"group_uuid": cloth, "pdrd_hinge": True}),
        "one_good_one_bad": tool("set_viewport_preview",
                                 {"group_uuid": cloth, "velocity": False,
                                  "pdrd_hinge": True}),
        "mixed_address": tool("set_viewport_preview",
                              {"group_uuid": cloth, "collider_index": 0, "show": False}),
        "size_past_limit": tool("set_viewport_preview",
                                {"group_uuid": cloth, "pin_size": 100.0}),
        "no_such_operation": tool("set_viewport_preview",
                                  {**pin_address, "operation_index": 5, "show": False}),
        "negative_collider": tool("set_viewport_preview",
                                  {"collider_index": -1, "show": False}),
        "nothing": tool("set_viewport_preview", {"group_uuid": cloth}),
    }
    dh.record(
        "B_viewport_preview_refusals_write_nothing",
        all(refused(a) for a in answers.values())
        and done("get_viewport_previews") == before,
        {k: a.get("message") for k, a in answers.items()},
    )

    # ----- C --------------------------------------------------------
    kept = bpy.data.objects.new("Rod", bpy.data.curves.new("Rod", "CURVE"))
    bpy.context.scene.collection.objects.link(kept)
    high = tool("create_curve", {"name": "Rod", "bevel_resolution": 33})
    low = tool("create_curve", {"name": "Rod", "resolution_u": 0})
    survived = bpy.data.objects.get("Rod") is not None
    edge = tool("create_curve", {"name": "Edge", "bevel_resolution": 32,
                                 "resolution_u": 1, "bevel_depth": 0.0})
    dh.record(
        "C_curve_numbers_past_a_limit_are_refused",
        refused(high, "bevel_resolution") and refused(low, "resolution_u")
        and survived and edge.get("status") == "success",
        {"high": high.get("message"), "low": low.get("message"),
         "survived": survived, "edge": edge.get("message")},
    )

    # ----- D --------------------------------------------------------
    done("create_curve", {"name": "Twice"})
    done("create_curve", {"name": "Twice"})
    twice = [c.name for c in bpy.data.curves if c.name.startswith("Twice")]
    done("add_curve_spline", {"name": "Twice", "points": [[0, 0, 0], [1, 0, 0]]})
    bad = tool("set_curve_material", {"name": "Twice", "spline_index": 3,
                                      "material_name": "Never",
                                      "create_if_missing": True})
    never = bpy.data.materials.get("Never")
    good = tool("set_curve_material", {"name": "Twice", "spline_index": 0,
                                       "material_name": "Made",
                                       "create_if_missing": True})
    dh.record(
        "D_curve_builder_leaves_nothing_behind",
        twice == ["Twice"] and refused(bad, "out of range") and never is None
        and good.get("status") == "success" and bpy.data.materials.get("Made") is not None,
        {"curves": twice, "bad": bad.get("message"), "never_made": never is None,
         "good": good.get("message")},
    )

    # ----- E --------------------------------------------------------
    elements = done("get_ui_element_status", {"element_type": "operator"})["elements"]
    clickable = {o["bl_idname"]: o["clickable"] for o in elements["operators"]}
    dh.record(
        "E_clickable_is_blenders_poll",
        clickable.get("solver.show_console") is True
        and clickable.get("solver.terminate") is False
        and clickable.get("solver.run") is False,
        {k: clickable.get(k) for k in
         ("solver.show_console", "solver.terminate", "solver.run")},
    )

    # ----- F --------------------------------------------------------
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(6.0, 0.0, 0.0))
    bpy.context.object.name = "Edited"
    flat = done("get_object_bounding_box_diagonal", {"object_name": "Edited"})
    bpy.ops.object.mode_set(mode="EDIT")
    edit = bmesh.from_edit_mesh(bpy.context.object.data)
    edit.verts.ensure_lookup_table()
    edit.verts[0].co.x -= 8.0
    bmesh.update_edit_mesh(bpy.context.object.data)
    moved = done("get_object_bounding_box_diagonal", {"object_name": "Edited"})
    bpy.ops.object.mode_set(mode="OBJECT")
    written = done("get_object_bounding_box_diagonal", {"object_name": "Edited"})
    lengths = ("largest_diagonal_distance", "contact_length_diagonal")
    dh.record(
        "F_bounding_box_measured_in_edit_mode",
        all(moved[k] > flat[k] + 1.0 and abs(moved[k] - written[k]) < 1e-5
            for k in lengths)
        and moved["bounding_box"] == written["bounding_box"],
        {"before": flat, "in_edit_mode": moved, "after_leaving": written},
    )

    # ----- G --------------------------------------------------------
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 4
    floor_obj = bpy.data.objects["Floor"]
    floor_obj.shape_key_add(name="Basis")
    bend = floor_obj.shape_key_add(name="Bend")
    bend.data[0].co.z += 0.1
    for frame, value in ((1, 0.0), (4, 1.0)):
        bend.value = value
        bend.keyframe_insert("value", frame=frame)
    done("clear_static_ops", {"group_uuid": floor, "object_name": "Floor"})
    ran = _Operator(solver_ui.SOLVER_OT_RecaptureAllDeformations).drive()
    outcome = done("get_modal_job_status").get("last_outcomes", {}).get(
        "recapture_all_deformations")
    dh.record(
        "G_recapture_all_outcome_is_readable",
        ran == ["FINISHED"] and bool(outcome)
        and "1 object" in str(outcome),
        {"operator": ran, "outcome": outcome},
    )
    done("clear_all_deformations")

    done("remove_object_from_group", {"group_uuid": floor, "object_name": "Floor"})
    done("delete_group", {"group_uuid": floor})
    done("clear_pin_operations", pin_address)
    done("clear_invisible_colliders")

    # ----- H --------------------------------------------------------
    # A solve for the plane, and one for the hair, which a bake has nothing
    # to turn into keys.
    plane = bpy.data.objects["ActMesh"]
    cache = pc2.get_pc2_path(uuids.get_or_create_object_uuid(plane))
    count = len(plane.data.vertices)
    pc2.create_pc2_file(cache, count)
    for frame in range(4):
        pc2.append_pc2_frame(
            cache, [[v.co.x, v.co.y, 0.1 * frame] for v in plane.data.vertices], count)
    pc2.setup_mesh_cache_modifier(plane, cache, frame_start=1.0)
    hair = bpy.data.objects.new("Strands", bpy.data.hair_curves.new("Strands"))
    bpy.context.scene.collection.objects.link(hair)
    hair.data.add_curves([4])
    rods = done("create_group", {"name": "Hair", "type": "ROD"})["group_uuid"]
    done("add_objects_to_group", {"group_uuid": rods, "object_names": ["Strands"]})
    pc2.create_pc2_file(
        pc2.get_pc2_path(uuids.get_or_create_object_uuid(hair)), 4)
    # ----- L --------------------------------------------------------
    stopped = _Operator(bake_ui.SOLVER_OT_BakeAllAnimation)
    began = sorted(stopped.execute(_Context()))
    asked = tool("abort_bake")
    ended = sorted(stopped.modal(_Context(), _Timer()))
    status = done("get_modal_job_status")
    outcome = status.get("last_outcomes", {}).get("bake") or {}
    again = tool("abort_bake")
    dh.record(
        "L_abort_bake_stops_a_running_bake",
        began == ["RUNNING_MODAL"] and asked.get("status") == "success"
        and ended == ["CANCELLED"] and "abort" in str(outcome).lower()
        and refused(again),
        {"began": began, "asked": asked.get("message"), "ended": ended,
         "outcome": outcome, "again": again.get("message")},
    )

    baker = _Operator(bake_ui.SOLVER_OT_BakeAllAnimation)
    ran = baker.drive()
    outcome = done("get_modal_job_status").get("last_outcomes", {}).get("bake") or {}
    dh.record(
        "H_bake_names_the_hair_it_left",
        ran == ["FINISHED"] and outcome.get("unbaked_hair_curves") == ["Strands"],
        {"operator": ran, "outcome": outcome, "reports": baker.reports},
    )

    # ----- M --------------------------------------------------------
    folder = tempfile.mkdtemp(prefix="render-")
    scene = bpy.context.scene
    render = scene.render
    render.filepath = folder + "/frame_"
    render.image_settings.file_format = "PNG"
    first = scene.render.frame_path(frame=scene.frame_start)
    second = scene.render.frame_path(frame=scene.frame_start + 1)
    if not first.endswith(".png"):
        first, second = first + ".png", second + ".png"
    open(first, "wb").close()
    os.mkdir(second)  # a path that exists and cannot be removed as a file
    third = second.replace("0002", "0003")
    open(third, "wb").close()
    if scene.camera is None:
        viewer = bpy.data.objects.new("RigCamera", bpy.data.cameras.new("RigCamera"))
        scene.collection.objects.link(viewer)
        scene.camera = viewer
    render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.device = "CPU"
    render.resolution_x = render.resolution_y = 8
    rendered = tool("render_animation", {"overwrite": True})
    debug_ui = __import__(pkg + ".ui.debug_ops", fromlist=["_render_anim_tick"])
    debug_ui._render_anim_tick()
    tool("stop_render_animation")
    debug_ui._render_anim_tick()
    ended = tool("get_render_animation_status").get("last_run") or {}
    plain = tempfile.mkdtemp(prefix="render-plain-")
    kept_range = (scene.frame_start, scene.frame_end, render.use_file_extension)
    scene.frame_end = scene.frame_start + 1
    render.filepath = plain + "/frame_"
    render.use_file_extension = False
    names = sorted(os.path.basename(render.frame_path(frame=f))
                   for f in range(scene.frame_start, scene.frame_end + 1))
    open(os.path.join(plain, names[1]), "wb").close()
    unasked = tool("render_animation", {})
    asked = tool("render_animation", {"overwrite": True})
    for _ in range(3):
        debug_ui._render_anim_tick()
    last = tool("get_render_animation_status").get("last_run") or {}
    written = sorted(os.listdir(plain))
    scene.frame_start, scene.frame_end, render.use_file_extension = kept_range
    dh.record(
        "P_render_writes_the_names_render_animation_does",
        refused(unasked) and asked.get("existing_frame_files") == 1
        and last.get("outcome") == "finished" and written == names
        and not any(name.endswith(".png") for name in names),
        {"unasked": unasked.get("message"), "asked": asked.get("message"),
         "last": last, "written": written, "names": names},
    )
    dh.record(
        "M_render_reports_what_it_deleted",
        rendered.get("existing_frame_files") == 3
        and ended.get("deleted_frame_files") == 1
        and ended.get("undeleted_frame_files") == [second]
        and os.path.getsize(first) > 0
        and not os.path.exists(third),
        {"rendered": rendered, "ended": ended},
    )

    # ----- N --------------------------------------------------------
    path = os.environ.get("PATH", "")
    os.environ["PATH"] = folder
    try:
        pulled = tool("git_pull_local")
    finally:
        os.environ["PATH"] = path
    dh.record("N_failed_git_pull_start_is_an_error", refused(pulled),
              {"pulled": pulled})

    # ----- O --------------------------------------------------------
    module = __import__(pkg + ".core.module", fromlist=["install_module"])
    real_thread = module.threading.Thread

    class _Held:
        # The install's thread, not yet scheduled.
        def __init__(self, *a, **kw):
            pass

        def start(self):
            pass

    module.threading.Thread = _Held
    try:
        module.install_module(["nothing"])
        status = done("get_install_status")
        second_install = tool("install_cbor2")
    finally:
        module.threading.Thread = real_thread
        module._install_state()["installing"] = False
    dh.record("O_install_is_in_flight_at_once",
              status.get("installing") is True and refused(second_install),
              {"status": status, "second": second_install.get("message")})

    # ----- connect for I to K ---------------------------------------
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.settle_idle(timeout=20.0)

    # ----- I --------------------------------------------------------
    dh.settle_idle(timeout=20.0)
    com.query({"request": "list"}, "test")
    in_flight = com.busy()
    early = debug_ui.DEBUG_OT_ExecuteServer.is_complete(None)
    dh.settle_idle(timeout=20.0)
    late = debug_ui.DEBUG_OT_ExecuteServer.is_complete(None)
    dh.record("I_server_command_waits_for_its_answer",
              in_flight and early is False and late is True,
              {"in_flight": in_flight, "early": early, "late": late})

    # ----- J and K --------------------------------------------------
    com.stop_server()
    wait(lambda: not com.is_server_running() and not com.is_server_stopping(), 60.0)
    ssh = addon.ssh_state
    ssh.native_device = "CPU"
    ping, idle = ssh.ping_interval, ssh.server_idle_timeout
    ssh.server_idle_timeout = 30
    ssh.ping_interval = 60
    handlers = __import__(pkg + ".mcp.handlers.connection", fromlist=["start_remote_server"])
    native_connection = handlers._native_connection
    handlers._native_connection = lambda: False
    try:
        answer = tool("start_remote_server", {"device": "GPU"})
    finally:
        handlers._native_connection = native_connection
    dh.record("J_refused_start_keeps_the_device",
              refused(answer, "Ping Interval") and ssh.native_device == "CPU",
              {"answer": answer.get("message"), "device": ssh.native_device,
               "ping": ssh.ping_interval, "idle": ssh.server_idle_timeout})
    ssh.ping_interval, ssh.server_idle_timeout = ping, idle

    first = tool("start_remote_server")
    launching = com.is_server_launching()
    second = tool("start_remote_server")
    dh.record("K_start_refused_while_starting",
              first.get("status") == "success" and launching and refused(second),
              {"first": first.get("message"), "launching": launching,
               "second": second.get("message")})
    wait(lambda: not com.is_server_launching(), 60.0)
    com.stop_server()
    wait(lambda: not com.is_server_running() and not com.is_server_stopping(), 60.0)
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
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
    return r.report_named_checks(result.get("checks", {}))
