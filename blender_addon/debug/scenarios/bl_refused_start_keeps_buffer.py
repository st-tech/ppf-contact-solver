# File: scenarios/bl_refused_start_keeps_buffer.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Run drops the runner's frame buffer, hands it its list of fetched frames
# and takes its interrupt flag down once the server has taken the start up,
# not when the add-on accepts the request.
#
# Background: the request itself cleared them. The frames in the buffer were
# fetched and not yet applied (the scene's record never lists them), so a
# start the server then refused threw them away for a run that never began,
# and left the interrupt flag of an earlier Abort down.
#
#   A. refused_start_keeps_buffer: the stub refuses the start. The buffer's
#      epoch, the runner's fetched list and its interrupt flag are as they
#      were.
#   B. taken_start_drops_buffer: the stub takes it up. The epoch moved on, the
#      fetched list is empty and the interrupt flag is down.
#
# No server, no solver, no scene change: the real facade, reducer and runner
# over a stub backend; a pure-state scenario.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

# The start's answer comes from the runner's worker.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, time, traceback
from dataclasses import replace
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


facade = imp(".core.facade")
stm = imp(".core.state")
effects = imp(".core.effects")
protocol = imp(".core.protocol")
groups = imp(".models.groups")
engine, runner, com = facade.engine, facade.runner, facade.communicator

ROOT = "/tmp/_rig_refused_start"
PROJECT = "rig-refused-start"
REASON = "rig: the server is not set up to start"


class _Stub:
    backend_type = "linux_native"
    server_port = 9090
    refuse = True
    starts = 0

    @property
    def current_directory(self):
        return "/tmp"

    def query(self, request, project, chunk):
        resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": protocol.STATUS_READY, "root": ROOT}
        if (request or {}).get("request") == "start":
            self.starts += 1
            if self.refuse:
                resp["start_refused"] = REASON
                resp["error"] = REASON
            else:
                resp["status"] = protocol.STATUS_BUSY
                resp["initialized"] = True
                resp["frame"] = 1
        elif not self.refuse and self.starts:
            resp["status"] = protocol.STATUS_BUSY
            resp["initialized"] = True
            resp["frame"] = 1
        return resp, True

    def is_alive(self):
        return True

    def disconnect(self):
        pass


stub = _Stub()
saved = {"name": runner.project_name, "backend": runner._backend}
state = groups.get_addon_data(bpy.context.scene).state
saved["field"] = state.project_name
st = {"step": 0, "t": 0.0, "epoch": 0, "invoked": None}


def stage(refuse):
    stub.refuse = refuse
    stub.starts = 0
    engine.reset()
    with engine._lock:
        engine._state = replace(
            stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
            solver=stm.Solver.READY, remote_root=ROOT, server_upload_id="u1",
            known_upload_id="u1")
    with runner._anim_lock:
        runner._fetched = [5, 6]
        runner._anim_total = 5
        runner._anim_applied = 2
    runner._interrupt.set()
    st["epoch"] = runner.animation_epoch
    st["invoked"] = com.run(bpy.context)
    st["t"] = time.monotonic()


def snapshot():
    epoch = runner.animation_epoch
    with runner._anim_lock:
        return {"accepted": st["invoked"], "starts": stub.starts,
                "solver": engine.state.solver.name,
                "epoch_moved": epoch != st["epoch"],
                "fetched": list(runner._fetched),
                "total": runner._anim_total,
                "interrupt": runner._interrupt.is_set()}


def restore():
    runner._interrupt.clear()
    engine.reset()
    runner._backend = saved["backend"]
    runner.project_name = saved["name"]
    runner.execute(effects.DoResetAnimationBuffer())
    state.project_name = saved["field"]
    engine.reset()


def settled():
    return stub.starts and engine.state.solver != stm.Solver.STARTING


def DEFERRED():
    try:
        if st["step"] == 0:
            state.project_name = PROJECT
            runner.project_name = PROJECT
            runner._backend = stub
            stage(True)
            st["step"] = 1
            return 0.1
        if st["step"] == 1:
            if not settled() and time.monotonic() - st["t"] < 20.0:
                return 0.1
            facade.tick()
            snap = snapshot()
            result["checks"]["A_refused_start_keeps_buffer"] = {
                "ok": snap["accepted"] and snap["starts"] == 1
                and snap["solver"] != "STARTING"
                and not snap["epoch_moved"] and snap["fetched"] == [5, 6]
                and snap["total"] == 5 and snap["interrupt"],
                "details": snap,
            }
            stage(False)
            st["step"] = 2
            return 0.1
        if st["step"] == 2:
            if not settled() and time.monotonic() - st["t"] < 20.0:
                return 0.1
            facade.tick()
            snap = snapshot()
            result["checks"]["B_taken_start_drops_buffer"] = {
                "ok": snap["accepted"] and snap["starts"] == 1
                and snap["solver"] != "STARTING"
                and snap["epoch_moved"] and snap["fetched"] == []
                and snap["total"] == 0 and not snap["interrupt"],
                "details": snap,
            }
            restore()
            return None
    except Exception as exc:
        result["errors"].append(type(exc).__name__ + ": " + str(exc))
        result["errors"].append(traceback.format_exc())
        restore()
        return None
    return None
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
