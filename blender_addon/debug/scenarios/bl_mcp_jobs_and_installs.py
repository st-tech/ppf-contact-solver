# File: scenarios/bl_mcp_jobs_and_installs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Jobs and Transfer keep off each other, an install of a library already there
# is refused, and Git Pull (Local) finishes however much git writes.
#
#   A. jobs_wait_for_an_encode: while a staged Transfer is encoding, the
#      capture and bake buttons and tools refuse; with no encode they are
#      offered.
#   B. transfer_waits_for_bake_and_capture: connected, Transfer and Transfer
#      without Build are offered with no job running; during a bake or either
#      capture they and Update Params are greyed and the three tools refuse
#      naming the job; afterwards Transfer is accepted and Update Params is
#      offered once the server holds the scene.
#   C. install_of_a_present_library_is_refused: cbor2, paramiko and docker
#      are refused when present, where the panel draws no button, and start
#      when missing.
#   D. git_pull_with_a_long_report_finishes: a git writing far more than a
#      pipe holds, to both streams, ends and its error is read back.
#   E. console_log_path_that_cannot_be_written_is_refused: a folder, a path
#      under a file and a "//" path are refused and the setting is kept; a
#      writable path and "" are accepted.
#   F. second_pull_is_refused_by_name: while a pull runs, git_pull_local says
#      so, not that Blender's context is incorrect.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import subprocess
import sys
import time
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAMES = 10

try:
    dh = DriverHelpers(pkg, result)
    mod = lambda name: __import__(pkg + "." + name, fromlist=["x"])
    registry = mod("mcp.decorators").get_handler_registry()
    pc2 = mod("core.pc2")
    encode_progress = mod("core.encode_progress")
    module = mod("core.module")
    uuids = mod("core.uuid_registry")
    solver_ui = mod("ui.solver")
    debug_ui = mod("ui.debug_ops")
    install_ui = mod("ui.install_ops")
    bake_ui = mod("ui.dynamics.bake_ops")
    static_ui = mod("ui.dynamics.static_deform_ops")
    pin_ui = mod("ui.dynamics.pin_capture_ops")

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def done(name, arguments=None):
        answer = tool(name, arguments)
        if answer.get("status") != "success":
            raise RuntimeError("%s: %s" % (name, answer.get("message")))
        return answer

    def refused(answer, needle):
        return answer.get("status") == "error" and needle in answer.get("message", "")

    def cache_a_solve(obj):
        # A solve of FRAMES frames that put every vertex at z = 50.
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rest = np.array([tuple(v.co) for v in obj.data.vertices])
        pc2.write_pc2(path, [rest + (0.0, 0.0, 50.0)] * FRAMES)
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=1)

    dh.reset_scene_to_pinned_plane(name="Cloth")
    dh.save_blend(PROBE_DIR, "jobs_and_installs.blend")
    root = dh.configure_state(project_name="jobs_and_installs",
                              frame_count=FRAMES)
    cloth = done("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    done("add_objects_to_group", {"group_uuid": cloth, "object_names": ["Cloth"]})
    done("add_pin_vertex_group", {"group_uuid": cloth,
                                  "vertex_group_identifier": "Cloth::AllPin"})
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, -3.0))
    wall = bpy.context.active_object
    wall.name = "Wall"
    coll = done("create_group", {"name": "Coll", "type": "STATIC"})["group_uuid"]
    done("add_objects_to_group", {"group_uuid": coll, "object_names": ["Wall"]})
    sheet = bpy.data.objects["Cloth"]

    # A keyframed collider shape, which is something to capture, and a solve
    # on the cloth, which is something to bake.
    wall.shape_key_add(name="Basis", from_mix=False)
    key = wall.shape_key_add(name="Lift", from_mix=False)
    key.data[0].co.z += 1.0
    for frame, value in ((1, 0.0), (FRAMES, 1.0)):
        key.value = value
        key.keyframe_insert("value", frame=frame)
    sheet.modifiers.new("Still", "DISPLACE").strength = 0.0

    # ----- A --------------------------------------------------------
    cache_a_solve(sheet)

    def offered():
        return {
            "static": static_ui.capture_refusal("STATIC"),
            "pin": static_ui.capture_refusal("PIN"),
            "recapture": bool(solver_ui.SOLVER_OT_RecaptureAllDeformations.poll(bpy.context)),
            "bake": bool(bpy.ops.solver.bake_all_animation.poll()),
        }

    idle = offered()
    encode_progress.begin(3, "Encoding scene geometry...")
    try:
        during = offered()
        answers = [
            tool("capture_static_deformation",
                 {"group_uuid": coll, "object_name": "Wall"}),
            tool("recapture_all_deformations"),
            tool("bake_all_animation"),
        ]
    finally:
        encode_progress.end()
    running = [static_ui.is_capture_running(), pin_ui.is_pin_capture_running(),
               bake_ui.is_bake_running()]
    dh.record("A_jobs_wait_for_an_encode",
              idle == {"static": "", "pin": "", "recapture": True, "bake": True}
              and "encoded" in during["static"] and "encoded" in during["pin"]
              and not during["recapture"] and not during["bake"]
              and all(a.get("status") == "error" for a in answers)
              and not any(running),
              {"idle": idle, "during": during, "running": running,
               "answers": [a.get("message") for a in answers]})
    pc2.cleanup_mesh_cache(sheet)

    # ----- B --------------------------------------------------------
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.settle_idle(timeout=20.0)
    buttons = {
        "transfer": solver_ui.SOLVER_OT_Transfer,
        "debug": debug_ui.DEBUG_OT_TransferWithoutBuild,
    }
    idle = {k: bool(cls.poll(bpy.context)) for k, cls in buttons.items()}
    seen = {}
    jobs = ((bake_ui._bake_job, "bake"), (static_ui._capture_job, "Static-collider"),
            (pin_ui._capture_job, "Pin-deformation"))
    for job, word in jobs:
        job["active"] = True
        try:
            polls = {k: bool(cls.poll(bpy.context)) for k, cls in buttons.items()}
            polls["update"] = bool(solver_ui.SOLVER_OT_UpdateParams.poll(bpy.context))
            answers = {name: tool(name) for name in (
                "transfer_data", "update_params", "debug_transfer_without_build")}
        finally:
            job["active"] = False
        seen[word] = {
            "polls": polls,
            "answers": {k: v.get("message") for k, v in answers.items()},
            "ok": not any(polls.values())
            and all(refused(v, word) for v in answers.values()),
        }
    # With the jobs over, Transfer is accepted, and Update Params is offered
    # once the server holds the scene.
    wall.shape_key_clear()  # an uncaptured deforming collider does not encode
    sent = tool("transfer_data")

    def settled():
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        return bool(solver_ui.SOLVER_OT_UpdateParams.poll(bpy.context))

    deadline = time.time() + 90.0
    while not settled() and time.time() < deadline:
        time.sleep(0.1)
    update_offered = settled()
    seen["after"] = {"transfer": sent.get("message"), "update": update_offered}
    dh.record("B_transfer_waits_for_bake_and_capture",
              all(idle.values()) and all(seen[w]["ok"] for _, w in jobs)
              and sent.get("status") == "success" and update_offered,
              {"idle": idle, "seen": seen})

    # ----- C --------------------------------------------------------
    real = (module.module_exists, module.cbor2_available, install_ui.install_module)
    started = []
    outcomes = {}
    try:
        install_ui.install_module = lambda packages: started.append(list(packages))
        for present in (True, False):
            module.module_exists = lambda packages: present
            module.cbor2_available = lambda: present
            for name in ("install_cbor2", "install_paramiko", "install_docker"):
                before = len(started)
                answer = tool(name)
                outcomes["%s_%s" % (name, "present" if present else "missing")] = (
                    answer.get("status"), answer.get("message"), len(started) - before)
    finally:
        module.module_exists, module.cbor2_available, install_ui.install_module = real
    dh.record(
        "C_install_of_a_present_library_is_refused",
        all((status == "error" and "already installed" in message and ran == 0)
            if key.endswith("_present") else (status == "success" and ran == 1)
            for key, (status, message, ran) in outcomes.items())
        and len(outcomes) == 6,
        {"outcomes": outcomes},
    )

    # ----- D --------------------------------------------------------
    real_popen = subprocess.Popen
    noisy = ("import sys; sys.stdout.write('o' * 1000000); "
             "sys.stderr.write('e' * 1000000); sys.stderr.write(' END'); "
             "sys.exit(3)")

    def stand_in(args, *a, **kw):
        if args == ["git", "pull"]:
            args = [sys.executable, "-c", noisy]
        return real_popen(args, *a, **kw)

    subprocess.Popen = stand_in
    try:
        pulled = tool("git_pull_local")
    finally:
        subprocess.Popen = real_popen
    cls = debug_ui.DEBUG_OT_GitPullLocal
    proc = cls._process
    running = real_popen([sys.executable, "-c", "import time; time.sleep(60)"])
    cls._process = running
    try:
        second = tool("git_pull_local")
    finally:
        running.kill()
        running.wait()
        cls._process = proc
    dh.record(
        "F_a_second_pull_is_refused_by_name",
        second.get("status") == "error"
        and "still running" in second.get("message", ""),
        {"second": second},
    )
    deadline = time.time() + 20.0
    while proc is not None and proc.poll() is None and time.time() < deadline:
        time.sleep(0.05)
    exit_code = None if proc is None else proc.poll()
    outcome = None
    if exit_code is not None:
        # The modal's last tick, which the driver holds the main thread from.
        class Done:
            _process = proc
            _stderr = getattr(cls, "_stderr", None)

            def report(self, kind, message):
                pass

        cls.on_complete(Done(), bpy.context)
        outcome = done("get_debug_operation_results")["local_git_pull"]
    elif proc is not None:
        proc.kill()
    dh.record(
        "D_git_pull_with_a_long_report_finishes",
        pulled.get("status") == "success" and exit_code == 3
        and outcome is not None and outcome["exit_code"] == 3
        and outcome["error"].endswith("e END") and len(outcome["error"]) > 999000,
        {"exit_code": exit_code,
         "error_tail": None if outcome is None else outcome["error"][-20:]},
    )

    # ----- E --------------------------------------------------------
    folder = os.path.dirname(bpy.data.filepath)
    state = dh.groups.get_addon_data(bpy.context.scene).state
    good = os.path.join(folder, "logs", "console.log")
    accepted = tool("set_console_log_path", {"log_file_path": good})
    bad = [tool("set_console_log_path", {"log_file_path": path}) for path in (
        folder, os.path.join(bpy.data.filepath, "console.log"), "//console.log")]
    kept = state.log_file_path
    cleared = tool("set_console_log_path", {"log_file_path": ""})
    dh.record(
        "E_console_log_path_that_cannot_be_written_is_refused",
        accepted.get("status") == "success" and kept == good
        and all(answer.get("status") == "error" for answer in bad)
        and cleared.get("status") == "success" and state.log_file_path == "",
        {"accepted": accepted.get("message"), "kept": kept,
         "bad": [answer.get("message") for answer in bad]},
    )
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
    return r.report_named_checks(result.get("checks", {}))
