# File: scenarios/bl_mcp_run_control.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP tools that start, save, resume and end a run, on a live solve, and
# what the others answer while it goes.
#
# A pinned plane slowed by PPF_STEP_DELAY_MS keeps each run long enough to act
# on. The driver holds the main thread, so an operator's modal is stood in
# for by pumping the engine.
#
#   I. ``abort_ends_a_transfer`` -- abort_operation during a Transfer is
#      taken and leaves nothing in flight.
#   A. ``run_goes`` -- transfer_data then run_simulation starts a run.
#   B. ``wrong_state_calls_refused_while_running`` -- run, transfer, update
#      params, delete, resume and abort are each refused, and the run goes
#      on.
#   C. ``save_and_quit_saves_and_ends`` -- the run ends with a checkpoint
#      list_checkpoint_frames reports.
#   D. ``resume_continues`` -- resume_simulation runs on from the checkpoint,
#      and terminate_simulation ends it short of the last frame.
#   E. ``resume_from_a_saved_frame`` -- resume_simulation_from refuses a
#      frame with no checkpoint without starting anything, and takes one the
#      list names.
#   F. ``disconnect_leaves_the_run_going`` -- disconnect during a run is
#      taken, as the button is, and after connecting again the same run is
#      still reported and can be terminated.
#   G. ``nothing_left_to_terminate`` -- after the run, terminate_simulation
#      and save_and_quit_simulation are refused.
#   H. ``force_terminate_during_a_run`` -- force_terminate_server during a run
#      ends the server, with a report get_remote_status carries.
#   J. ``run_outlives_its_server`` -- on macOS and Linux the solver runs in a
#      process group of its own, so it goes on without that server; once
#      start_remote_server brings one up, the same run is reported again and
#      terminate_simulation ends its process.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
KNOBS = {"PPF_STEP_DELAY_MS": "300"}


_DRIVER_BODY = r"""
import os
import subprocess
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAMES = 60


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    com = dh.com

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def ok(answer):
        return answer.get("status") == "success"

    def refused(answer):
        return answer.get("status") == "error"

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def state():
        return dh.facade.engine.state

    def running_past(frame):
        return wait(lambda: com.response.get("status") == "BUSY"
                    and not com.busy() and state().frame > frame, 60.0)

    def ended():
        # No frame pump turns in this driver: the run's last frames are
        # applied by hand, and Resume is refused until they have been.
        def landed():
            dh.client.apply_animation()
            return not com.frames_arriving()

        done = wait(lambda: com.response.get("status") not in ("BUSY", "SAVE_AND_QUIT")
                    and not com.busy() and state().solver.name != "RUNNING"
                    and landed(), 60.0)
        dh.settle_idle(timeout=20.0)
        return done

    dh.reset_scene_to_pinned_plane(name="RunMesh")
    dh.save_blend(PROBE_DIR, "run_control.blend")
    root = dh.configure_state(project_name="run_control", frame_count=FRAMES)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("RunMesh")
    cloth.create_pin("RunMesh", "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.settle_idle(timeout=20.0)

    # ----- I --------------------------------------------------------
    sent = tool("transfer_data")
    in_flight = com.busy()
    aborted = tool("abort_operation")
    settled = wait(lambda: not com.busy(), 60.0)
    dh.settle_idle(timeout=20.0)
    dh.record("I_abort_ends_a_transfer",
              ok(sent) and in_flight and ok(aborted) and settled,
              {"sent": sent, "in_flight": in_flight, "aborted": aborted,
               "solver": state().solver.name})

    # ----- A --------------------------------------------------------
    sent = tool("transfer_data")
    built = wait(lambda: not com.busy() and state().solver.name == "READY", 120.0)
    dh.settle_idle(timeout=20.0)
    started = tool("run_simulation")
    going = running_past(1)
    dh.record("A_run_goes", ok(sent) and built and ok(started) and going,
              {"sent": sent, "started": started, "going": going})

    # ----- B --------------------------------------------------------
    answers = {name: tool(name) for name in (
        "run_simulation", "transfer_data", "update_params", "delete_remote_data",
        "resume_simulation", "abort_operation")}
    here = state().frame
    still = running_past(here)
    dh.record("B_wrong_state_calls_refused_while_running",
              all(refused(a) for a in answers.values()) and still,
              {"answers": {k: a.get("message") for k, a in answers.items()},
               "still_running": still})

    # ----- C --------------------------------------------------------
    quit_answer = tool("save_and_quit_simulation")
    stopped = ended()
    listed = tool("list_checkpoint_frames")
    frames = listed.get("frames") or listed.get("checkpoint_frames") or []
    dh.record("C_save_and_quit_saves_and_ends",
              ok(quit_answer) and stopped and bool(frames),
              {"answer": quit_answer, "listed": listed,
               "solver": state().solver.name})
    saved_at = state().frame

    # ----- D --------------------------------------------------------
    resumed = tool("resume_simulation")
    going = running_past(saved_at)
    ending = tool("terminate_simulation")
    stopped = ended()
    dh.record("D_resume_continues",
              ok(resumed) and going and ok(ending) and stopped
              and saved_at < state().frame < FRAMES - 1,
              {"resumed": resumed, "terminate": ending, "saved_at": saved_at,
               "frame": state().frame, "solver": state().solver.name})

    # ----- E --------------------------------------------------------
    listed = tool("list_checkpoint_frames")
    frames = listed.get("frames") or listed.get("checkpoint_frames") or []
    missing = max(frames, default=0) + 1000
    bad = tool("resume_simulation_from", {"frame": missing})
    idle = not com.busy() and com.response.get("status") != "BUSY"
    good = tool("resume_simulation_from", {"frame": frames[0]}) if frames else {}
    going = running_past(0)
    tool("terminate_simulation")
    stopped = ended()
    dh.record("E_resume_from_a_saved_frame",
              refused(bad) and idle and ok(good) and going and stopped,
              {"listed": listed, "bad": bad, "good": good, "going": going})

    # ----- F --------------------------------------------------------
    started = tool("run_simulation")
    going = running_past(1)
    left = tool("disconnect")
    offline = not com.is_connected()
    back = tool("connect")
    again = wait(lambda: com.is_connected() and com.is_server_running()
                 and com.response.get("status") == "BUSY" and not com.busy(), 60.0)
    ending = tool("terminate_simulation")
    stopped = ended()
    dh.record("F_disconnect_leaves_the_run_going",
              ok(started) and going and ok(left) and offline and back.get("status") == "connecting"
              and again and ok(ending) and stopped,
              {"started": started, "disconnect": left, "connect": back,
               "again": again, "terminate": ending})

    # ----- G --------------------------------------------------------
    terminate = tool("terminate_simulation")
    save_quit = tool("save_and_quit_simulation")
    dh.record("G_nothing_left_to_terminate",
              refused(terminate) and refused(save_quit),
              {"terminate": terminate.get("message"),
               "save_quit": save_quit.get("message")})

    # ----- H --------------------------------------------------------
    started = tool("run_simulation")
    going = running_past(1)
    killed = tool("force_terminate_server")
    gone = wait(lambda: not com.is_server_running()
                and not com.is_server_stopping(), 60.0)
    report = tool("get_remote_status").get("kill_report")
    dh.record("H_force_terminate_during_a_run",
              ok(started) and going and ok(killed) and gone and bool(report),
              {"started": started, "killed": killed, "report": report})

    # ----- J --------------------------------------------------------
    if os.name != "nt":
        def solvers():
            found = []
            for line in subprocess.run(
                    ["ps", "-axww", "-o", "pid=,command="],
                    capture_output=True, text=True, check=True).stdout.splitlines():
                if "ppf-contact-solver" in line and "/run_control/session" in line \
                        and "command.sh" not in line:
                    found.append((int(line.split()[0]), line))
            return found

        outlived = solvers()
        # The rig's own server is gone, so the add-on starts one itself, on
        # the data root that server held, which the run's path names.
        if outlived:
            path = outlived[0][1].split("--path ", 1)[1]
            os.environ["PPF_CTS_DATA_ROOT"] = path.split("/run_control/session")[0]
        for name in ("PPF_LINUX_NATIVE_NO_SPAWN", "PPF_MAC_NATIVE_NO_SPAWN",
                     "PPF_WIN_NATIVE_NO_SPAWN"):
            os.environ.pop(name, None)
        restarted = tool("start_remote_server")
        again = wait(lambda: com.is_server_running()
                     and com.response.get("status") == "BUSY" and not com.busy(), 60.0)
        ending = tool("terminate_simulation")
        stopped = ended()
        gone = wait(lambda: not solvers(), 30.0)
        # The server this step started is the add-on's, so it is stopped here.
        tool("stop_remote_server")
        wait(lambda: not com.is_server_running()
             and not com.is_server_stopping(), 30.0)
        dh.record("J_run_outlives_its_server",
                  len(outlived) == 1 and ok(restarted) and again and ok(ending)
                  and stopped and gone,
                  {"outlived": [pid for pid, _ in outlived], "restarted": restarted, "again": again,
                   "terminate": ending, "left": solvers()})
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
