# File: scenarios/bl_offline_unfetched_frames_warn.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A stopped or lost server drops its answer, and the unfetched-frames warnings
# compared with nothing else: Bake Animation and Export took an animation with
# solved frames missing from it and said nothing.
#
#   A. up           -- with the server up, Bake refuses the unfetched frames.
#   B. disconnected -- with no server to ask, they are still counted, Bake goes
#                      on with a warning, and Export writes its file.
#   C. fetched      -- once every frame is fetched, none is warned of.
#   D. stopped      -- a stopped server's unfetched frames are warned of too.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
# A full build, run and fetch needs Blender's event loop.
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
NAME = "offline_unfetched_frames_warn"

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=0.5,
                                    location=(0.0, 0.0, 1.0))
    sheet = bpy.context.active_object
    sheet.name = "Sheet"
    dh.save_blend(PROBE_DIR, NAME + ".blend")
    root = dh.configure_state(project_name=NAME, frame_count=8)
    dh.api.solver.create_group("Cloth", "SHELL").add("Sheet")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=NAME)
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])

    def state():
        return dh.groups.get_addon_data(bpy.context.scene).state

    def settle(seconds=60.0, built=True):
        quiet, deadline = 0, time.time() + seconds
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            dh.client.apply_animation()
            s = dh.facade.engine.state
            done = (s.activity.name == "IDLE"
                    and (not built or s.solver.name in ("READY", "RESUMABLE", "FAILED"))
                    and not dh.com.busy() and not dh.com.frames_arriving())
            quiet = quiet + 1 if done else 0
            if quiet >= 5:
                return
            time.sleep(0.1)
        raise RuntimeError("did not settle: %s %s %s %r" % (
            s.activity.name, s.solver.name, dh.com.info.status.value, dh.com.error))

    def press(op, **kw):
        try:
            answer = sorted(op(**kw))
        except RuntimeError as exc:
            return str(exc)
        settle()
        return answer

    class Op:
        def __init__(self):
            self.reports = []

        def report(self, kind, text):
            self.reports.append((sorted(kind), text))

    def bake_says():
        op = Op()
        refused = bake._refuse_unfetched_frames(op, bpy.context)
        return refused, str(op.reports)

    def stop_server():
        bpy.ops.zozo_contact_solver.stop_remote_server()
        deadline = time.time() + 30.0
        while time.time() < deadline and (
                dh.com.is_server_running() or dh.com.is_server_stopping()):
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            time.sleep(0.1)
        if dh.com.is_server_running() or dh.com.is_server_stopping():
            raise RuntimeError("the server did not stop")

    def disconnect():
        bpy.ops.zozo_contact_solver.disconnect()
        deadline = time.time() + 30.0
        while time.time() < deadline and dh.com.is_connected():
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            time.sleep(0.1)
        if dh.com.is_connected():
            raise RuntimeError("did not disconnect")

    def reconnect():
        dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=NAME)
        settle()

    def offline_says():
        refused, said = bake_says()
        return {"missing": offline(bpy.context.scene), "refused": refused, "said": said}

    settle(built=False)
    press(bpy.ops.solver.transfer, at_once=True)
    press(bpy.ops.solver.run, at_once=True)
    missing = bake.unfetched_frame_count(bpy.context.scene)
    refused, said = bake_says()
    dh.record("A_up", missing > 0 and refused, {"missing": missing, "said": said})

    offline = getattr(bake, "offline_unfetched_frame_count", lambda scene: 0)
    disconnect()
    path = os.path.join(PROBE_DIR, "offline.usd")
    facts = offline_says()
    facts["exported"] = sorted(bpy.ops.solver.export_usd(filepath=path))
    facts["written"] = os.path.isfile(path)
    dh.record("B_disconnected", facts["missing"] == missing and not facts["refused"]
              and "WARNING" in facts["said"] and facts["written"], facts)

    reconnect()
    press(bpy.ops.solver.fetch_remote_data)
    disconnect()
    facts = offline_says()
    facts["fetched"] = state().convert_fetched_frames_to_list()
    dh.record("C_fetched", facts["missing"] == 0 and not facts["refused"]
              and facts["said"] == "[]", facts)

    reconnect()
    bpy.ops.solver.clear_animation()
    press(bpy.ops.solver.run, at_once=True)
    missing = bake.unfetched_frame_count(bpy.context.scene)
    stop_server()
    facts = offline_says()
    dh.record("D_stopped", missing > 0 and facts["missing"] == missing
              and not facts["refused"] and "WARNING" in facts["said"], facts)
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
