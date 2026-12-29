# File: scenarios/bl_mcp_status_of_an_unanswered_start.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# get_remote_status right after run_simulation, before the server has answered
# the start: it must not report the previous run's frame beside the new run's
# status. A client waiting for `server_response.frame` to advance took the
# earlier run's last frame for the new run's, and asked to save and quit a
# run that was still loading (seen on a loaded box).
#
# The handlers are called in one tick of the driver, so no answer to the
# start can have reached the add-on between them.
#
#   A. unanswered_start_names_no_run -- the status is the new run's, and
#      `server_response` carries no frame, status or run id.
#   B. answered_start_reports_its_run -- once answered and ended, they are
#      back and are the new run's.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_unanswered_start_names_no_run",
    "B_answered_start_reports_its_run",
)

_DRIVER_BODY = r"""
import importlib
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_status_unanswered_start"
FRAMES = 8


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    plane = dh.reset_scene_to_pinned_plane(name="StatusSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.save_blend(PROBE_DIR, "mcp_status_unanswered_start.blend")
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                       frame_rate=25, gravity=(0.0, 0.0, -9.8))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    remote = importlib.import_module(pkg + ".mcp.handlers.connection")
    simulation = importlib.import_module(pkg + ".mcp.handlers.simulation")

    def wait_status(predicate, what, timeout=240.0):
        waited, last = 0.0, None
        while waited < timeout:
            last = remote.get_remote_status({})
            if predicate(last):
                return last
            waited += 0.2
            yield 0.2
        raise RuntimeError("%s: %r" % (what, last))

    def ended(s):
        return (s.get("current_status") in ("Ready to Run", "Resumable")
                and (s["server_response"] or {}).get("frame", 0) >= FRAMES - 1
                and not s.get("frames_arriving"))

    def session():
        sent = simulation.transfer_data({})
        yield from wait_status(
            lambda s: s.get("current_status") == "Ready to Run", "build %r" % sent)
        first = simulation.run_simulation({})
        before = yield from wait_status(ended, "first run %r" % first)

        cleared = simulation.clear_local_animation({})
        again = simulation.run_simulation({})
        now = remote.get_remote_status({})
        server = now.get("server_response") or {}
        dh.record("A_unanswered_start_names_no_run",
                  again.get("status") == "success"
                  and now.get("current_status") not in (None, "Ready to Run", "Resumable")
                  and not {"frame", "status", "run_id"} & set(server),
                  {"run": again, "cleared": cleared, "current_status": now.get("current_status"),
                   "server_response": {k: server.get(k) for k in
                                       ("frame", "status", "run_id") if k in server}})

        old_id = before["server_response"].get("run_id")
        after = yield from wait_status(
            lambda s: ended(s) and s["server_response"].get("run_id") != old_id,
            "second run")
        dh.record("B_answered_start_reports_its_run",
                  bool(old_id) and bool(after["server_response"].get("run_id"))
                  and after["server_response"].get("status") is not None,
                  {"before": old_id, "after": after["server_response"].get("run_id"),
                   "frame": after["server_response"].get("frame")})

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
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
