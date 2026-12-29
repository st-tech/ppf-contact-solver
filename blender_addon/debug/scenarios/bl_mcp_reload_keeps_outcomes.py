# File: scenarios/bl_mcp_reload_keeps_outcomes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What an MCP client reads about jobs across an add-on reload or disable.
#
# An add-on reload removes the operators and timers that would end a running
# job, with no call to them, and the modules holding its state are replaced.
# get_modal_job_status then showed a capture the reload cut short as not
# running with no outcome, which reads as a job never started; a Debug Render
# went on rendering from the old module's state beside a new module that showed
# none; an install in flight read as not installing and a second was accepted.
#
#   A. a_job_cut_short_by_a_reload_says_so: a capture running at the reload is
#      not running afterwards and its outcome is an ERROR "Cut short".
#   B. an_earlier_outcome_survives_the_reload: a Re-capture All that finished
#      before keeps its INFO outcome.
#   C. a_render_running_at_a_reload_is_ended: no Debug Render runs afterwards,
#      the scene has its own output path again, how it ended is told by
#      get_render_animation_status, and no frame is written after the reload.
#   D. an_install_in_flight_survives_the_reload: get_install_status still says
#      installing and a second install is refused.
#   F. a_resolve_run_cut_short_says_so: a Resolve Intersections run at the
#      reload is an ERROR under last_outcomes' resolve_intersections.
#   G. a_local_git_pull_cut_short_says_so: get_debug_operation_results does not
#      report a local Git Pull that was running as never started.
#   E. a_carry_of_another_file_is_dropped: outcomes carried across a reload are
#      not shown for a file other than the one they ran on.
#   H. a_carried_outcome_is_english_over_mcp: an outcome made on a Japanese
#      panel (outside any tool call, so its text is Japanese) and carried
#      across the reload is answered in English. The carry holds an instance
#      of the earlier generation's message class, which the reloaded
#      ``i18n.text`` did not recognise, so it answered the Japanese.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# It drives the add-on's in-process MCP server and never steps the solver.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): the driver hands the main thread back to the event loop (DEFERRED).
NEEDS_EVENT_LOOP = True

PLATFORMS = ("linux", "win32")

_CHECKS = (
    "A_a_job_cut_short_by_a_reload_says_so",
    "B_an_earlier_outcome_survives_the_reload",
    "C_a_render_running_at_a_reload_is_ended",
    "D_an_install_in_flight_survives_the_reload",
    "E_a_carry_of_another_file_is_dropped",
    "F_a_resolve_run_cut_short_says_so",
    "G_a_local_git_pull_cut_short_says_so",
    "H_a_carried_outcome_is_english_over_mcp",
    "I_a_reload_leaves_the_installed_wheels",
)

_DRIVER_BODY = r"""
import importlib
import importlib.util
import sys
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    ts = __import__(pkg + ".mcp.task_system", fromlist=["_"])
    work = tempfile.mkdtemp()
    blend = os.path.join(work, "animated.blend")

    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 6
    cube = bpy.data.objects["Cube"]
    cube.shape_key_add(name="Basis")
    key = cube.shape_key_add(name="Lift")
    for point in key.data:
        point.co.z += 1.0
    for frame, value in ((1, 0.0), (6, 1.0)):
        key.value = value
        key.keyframe_insert("value", frame=frame)
    if scene.camera is None:
        viewer = bpy.data.objects.new(
            "RigRenderCamera", bpy.data.cameras.new("RigRenderCamera"))
        scene.collection.objects.link(viewer)
        scene.camera = viewer
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.device = "CPU"
    scene.render.resolution_x = scene.render.resolution_y = 8
    frames_dir = os.path.join(work, "frames")
    os.makedirs(frames_dir)
    own_path = os.path.join(frames_dir, "frame_")
    scene.render.filepath = own_path

    def tool(name, arguments, request_id):
        return mcp_tool(pkg, url, name, arguments, request_id=request_id)[0]

    group = tool("create_group", {"type": "STATIC"}, 1)["group_uuid"]
    tool("add_objects_to_group",
         {"group_uuid": group, "object_names": ["Cube"]}, 2)
    bpy.ops.wm.save_as_mainfile(filepath=blend)

    def send(name, arguments, request_id):
        body, headers = mcp_build(
            "tools/call", {"name": name, "arguments": arguments}, request_id)
        box = {}
        thread = threading.Thread(
            target=lambda: box.update(resp=mcp_post(url, body, headers, timeout=60.0)),
            daemon=True)
        thread.start()
        return thread, box

    def modules():
        # The modules as the current generation of the add-on has them.
        return (importlib.import_module(pkg + ".mcp.handlers.simulation"),
                importlib.import_module(pkg + ".mcp.handlers.debug"),
                importlib.import_module(pkg + ".ui.debug_ops"),
                importlib.import_module(pkg + ".ui.dynamics.static_deform_ops"),
                importlib.import_module(pkg + ".core.module"))

    def reload_addon():
        reload_mod = importlib.import_module(pkg + ".core.reload_server")
        reload_mod._save_server_state_before_reload()
        bpy.ops.preferences.addon_disable(module=pkg)
        for name in [n for n in sys.modules if n == pkg or n.startswith(pkg + ".")]:
            del sys.modules[name]
        importlib.invalidate_caches()
        bpy.ops.preferences.addon_enable(module=pkg)

    def session():
        simulation, debug, debug_ops, static_ops, module = modules()

        # B setup: a Re-capture All that finishes.
        thread, box = send("run_python_script", {
            "code": "from %s.ops.api import solver\n"
                    "solver.recapture_all_deformations()\n" % pkg}, 10)
        waited = 0.0
        while (thread.is_alive() or simulation.get_modal_job_status({})["running_jobs"]) \
                and waited < 40.0:
            waited += 0.2
            yield 0.2
        before = simulation.get_modal_job_status({})["last_outcomes"]
        if before.get("recapture_all_deformations", {}).get("level") != "INFO":
            raise RuntimeError("setup: no finished Re-capture All: %r" % (before,))

        # A setup: a long capture, running when the reload comes.
        key.value = 1.0
        key.keyframe_insert("value", frame=4000)
        thread, box = send("capture_static_deformation",
                           {"group_uuid": group, "object_name": "Cube"}, 11)
        waited = 0.0
        while not static_ops.is_capture_running() and waited < 20.0:
            waited += 0.05
            yield 0.05
        capturing = static_ops.is_capture_running()

        intersections = importlib.import_module(pkg + ".mesh_ops.intersection_ops")
        intersections.set_busy({"canceling": False, "stage": "", "iteration": 0,
                                "pairs": 0})
        debug_ops.debug_results["local_git_pull"] = {
            "running": True, "exit_code": None, "error": ""}

        # H setup: a pin capture's outcome as its modal reports it on a
        # Japanese panel.
        view = bpy.context.preferences.view
        saved_language = (view.language, view.use_translate_interface,
                          view.use_translate_reports)
        jobs = importlib.import_module(pkg + ".ui.dynamics.job_outcomes")
        text_mod = importlib.import_module(pkg + ".i18n.text")
        try:
            view.language = "ja_JP"
            view.use_translate_interface = True
            view.use_translate_reports = True

            class _Op:
                def report(self, *_a):
                    pass

            made = text_mod.iface_("Capture aborted")
            jobs.report_outcome(_Op(), jobs.PIN_CAPTURE, "INFO", made)
        finally:
            (view.language, view.use_translate_interface,
             view.use_translate_reports) = saved_language
        made_japanese = made != "Capture aborted"

        # I: every worker of the rig imports from one extensions directory, so
        # a reload here must not take the wheels away or write them anew.
        def wheel():
            path = importlib.util.find_spec("cbor2._cbor2").origin
            stat = os.stat(path)
            return path, stat.st_ino, stat.st_mtime_ns

        installed = wheel()
        bpy.ops.preferences.addon_disable(module=pkg)
        held = os.path.exists(installed[0])
        bpy.ops.preferences.addon_enable(module=pkg)
        mcp_check(result, "I_a_reload_leaves_the_installed_wheels",
                  held and wheel() == installed,
                  {"installed": installed, "held_while_disabled": held})

        reload_addon()

        simulation, debug, debug_ops, static_ops, module = modules()
        status = simulation.get_modal_job_status({})
        outcome = status["last_outcomes"].get("static_deformation_capture", {})
        mcp_check(result, "A_a_job_cut_short_by_a_reload_says_so",
                  capturing and status["running_jobs"] == []
                  and outcome.get("level") == "ERROR"
                  and "Cut short" in outcome.get("message", ""),
                  {"capturing": capturing, "status": status})
        resolve = status["last_outcomes"].get("resolve_intersections", {})
        mcp_check(result, "F_a_resolve_run_cut_short_says_so",
                  resolve.get("level") == "ERROR"
                  and "Cut short" in resolve.get("message", ""),
                  {"status": status})
        pull = debug.get_debug_operation_results({}).get("local_git_pull") or {}
        mcp_check(result, "G_a_local_git_pull_cut_short_says_so",
                  pull.get("running") is False
                  and "Cut short" in pull.get("error", ""),
                  {"pull": pull})
        carried = status["last_outcomes"].get(
            "pin_deformation_capture", {}).get("message")
        mcp_check(result, "H_a_carried_outcome_is_english_over_mcp",
                  made_japanese and carried == "Capture aborted",
                  {"made": str.__str__(made), "carried": carried})
        mcp_check(result, "B_an_earlier_outcome_survives_the_reload",
                  status["last_outcomes"].get(
                      "recapture_all_deformations", {}).get("level") == "INFO",
                  {"status": status})

        # C setup: a render that is at its second frame.
        scene.frame_end = 4000
        bpy.ops.debug.render_animation("EXEC_DEFAULT")
        waited = 0.0
        while debug_ops.get_render_anim_progress()[0] < 1 and waited < 60.0:
            waited += 0.05
            yield 0.05
        rendering = debug_ops.is_render_anim_running()

        # D setup: an install whose thread has not run.
        real_thread = module.threading.Thread

        class _Held:
            def __init__(self, *a, **kw):
                pass

            def start(self):
                pass

        module.threading.Thread = _Held
        try:
            module.install_module(["nothing"])
        finally:
            module.threading.Thread = real_thread

        reload_addon()
        simulation, debug, debug_ops, static_ops, module = modules()

        count = len(os.listdir(frames_dir))
        yield 1.5
        last = debug.get_render_animation_status({})
        mcp_check(result, "C_a_render_running_at_a_reload_is_ended",
                  rendering and not debug_ops.is_render_anim_running()
                  and last["running"] is False
                  and bpy.context.scene.render.filepath == own_path
                  and (last["last_run"] or {}).get("outcome") == "failed"
                  and "reloaded" in (last["last_run"] or {}).get("error", "")
                  and len(os.listdir(frames_dir)) == count,
                  {"rendering": rendering, "last": last,
                   "filepath": bpy.context.scene.render.filepath,
                   "frames": [count, len(os.listdir(frames_dir))]})

        remote = importlib.import_module(pkg + ".mcp.handlers.remote")
        installing = remote.get_install_status({})
        try:
            second = remote.install_cbor2({})
        except Exception as exc:
            second = {"status": "error", "message": str(exc)}
        mcp_check(result, "D_an_install_in_flight_survives_the_reload",
                  installing.get("installing") is True
                  and second.get("status") == "error"
                  and "another installation" in second.get("message", ""),
                  {"status": installing, "second": second})

        # E: carry the outcomes, load another file, enable again. Blender
        # wipes bpy.app.driver_namespace on a file load, which alone drops the
        # carry; the file comparison in _apply_pending is what guards a carry
        # that survives, so the carry is put back after the load to reach it.
        try:
            other = os.path.join(work, "other.blend")
            bpy.ops.wm.read_homefile(use_empty=True)
            bpy.ops.wm.save_as_mainfile(filepath=other)
            bpy.ops.wm.open_mainfile(filepath=blend)
            simulation = modules()[0]
            dynamics = importlib.import_module(pkg + ".ui.dynamics")
            outcomes = dynamics.job_outcomes
            outcomes.last_outcomes["bake"] = {"level": "ERROR", "message": "x"}
            outcomes.carry_across_reload()
            carry = dict(bpy.app.driver_namespace[outcomes._CARRY_KEY])
            bpy.ops.wm.open_mainfile(filepath=other)
            wiped = outcomes._CARRY_KEY not in bpy.app.driver_namespace
            after_load = simulation.get_modal_job_status({})["last_outcomes"]
            # The carry of the file left behind is not shown for this one.
            bpy.app.driver_namespace[outcomes._CARRY_KEY] = dict(carry)
            outcomes.register()
            foreign = simulation.get_modal_job_status({})["last_outcomes"]
            # The carry of the open file is shown.
            bpy.app.driver_namespace[outcomes._CARRY_KEY] = dict(
                carry, file=bpy.data.filepath)
            outcomes.register()
            own = simulation.get_modal_job_status({})["last_outcomes"]
            mcp_check(result, "E_a_carry_of_another_file_is_dropped",
                      after_load == {} and foreign == {}
                      and own.get("bake", {}).get("message") == "x",
                      {"wiped_by_load": wiped, "after_load": after_load,
                       "foreign": foreign, "own": own})
        except AttributeError as exc:
            mcp_check(result, "E_a_carry_of_another_file_is_dropped", False,
                      {"error": str(exc)})

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        try:
            importlib.import_module(pkg + ".mcp.mcp_server").stop_mcp_server()
        except Exception:
            pass
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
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
