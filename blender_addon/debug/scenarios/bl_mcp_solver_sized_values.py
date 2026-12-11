# File: scenarios/bl_mcp_solver_sized_values.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scene parameters that carry no maximum because the solver reads them
# rather than working through them (bl_mcp_unbounded_sizes, check G): at the
# largest value set_scene_parameters takes, a transfer and a run on the real
# solver end as they do at the default, in comparable time.
#
# One pinned sheet, ten frames, the solver of this host, through the MCP
# handler registry.
#
#   A. ``baseline_runs`` -- the scene at its defaults transfers and runs.
#   B. ``max_contact_is_gone`` -- the retired Max Contact field (the solver
#      sized its contact matrix itself and never read it) is in no part of
#      the scene state, the set_scene_parameters schema or the parameters
#      get_scene_parameters reports.
#   C. ``frame_rate_at_its_largest_runs`` -- frame_rate at 2**31 - 1 does the
#      same: a frame is one step at most, never more steps per frame.
#   D. ``frame_rate_at_its_least_runs`` -- frame_rate 1, the field's minimum,
#      runs too (a frame is a second of simulated time).

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import time
import tomllib
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_solver_sized_values"
FRAMES = 10
INT_MAX = 2 ** 31 - 1


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def ok(answer):
        return answer.get("status") == "success"

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def solver():
        return dh.facade.engine.state.solver.name

    plane = dh.reset_scene_to_pinned_plane(name="SizedSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    root = dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                              gravity=(0.0, 0.0, -9.8))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    def solve(settings):
        facts = {"settings": settings}
        dh.wait_not_busy(timeout=30.0)
        cleared = tool("clear_local_animation")
        facts["cleared"] = cleared.get("status")
        written = tool("set_scene_parameters", settings) if settings else {"status": "success"}
        facts["written"] = written
        start = time.time()
        sent = tool("transfer_data")
        built = wait(lambda: not dh.com.busy() and solver() == "READY", 180.0)
        facts["build_s"] = round(time.time() - start, 2)
        started = tool("run_simulation")
        ran = dh._await_running_then_ready(timeout=300.0)
        dh.force_frame_query(expected_frames=FRAMES - 1)
        dh.wait_not_busy(timeout=30.0)
        facts.update({
            "sent": sent.get("status"), "built": built,
            "started": started.get("status"), "ran": ran, "solver": solver(),
            "seconds": round(time.time() - start, 2),
            "frames": tool("get_fetch_status").get("unfetched_count"),
            "remote": {k: v for k, v in tool("get_remote_status").items()
                       if k in ("solver_state", "error", "frame", "frames")},
        })
        # What the solver parsed, so a run is known to have used the value.
        toml_path = os.path.join(str(dh.facade.engine.state.remote_root),
                                 "session", "param.toml")
        with open(toml_path, "rb") as handle:
            parsed = tomllib.load(handle)
        facts["param"] = {k: parsed["param"].get(k) for k in ("fps", "frames")}
        facts["ok"] = (ok(written) and ok(sent) and built and ok(started) and ran
                       and solver() != "FAILED" and facts["frames"] == FRAMES - 1)
        return facts

    base = solve({})
    dh.record("A_baseline_runs", base["ok"], base)
    budget = 4.0 * base["seconds"] + 30.0

    schema = registry["set_scene_parameters"]["schema"]["inputSchema"]
    reported = tool("get_scene_parameters")
    gone = {
        "state": hasattr(root.state, "contact_nnz"),
        "schema": "contact_nnz" in schema["properties"],
        "reported": "contact_nnz" in str(reported),
    }
    dh.record("B_max_contact_is_gone",
              "frame_rate" in schema["properties"]
              and reported.get("status") == "success"
              and not any(gone.values()),
              {**gone, "status": reported.get("status"),
               "schema_has_frame_rate": "frame_rate" in schema["properties"]})

    fast = solve({"frame_rate": INT_MAX})
    dh.record("C_frame_rate_at_its_largest_runs",
              fast["ok"] and fast["seconds"] < budget
              and fast["param"]["fps"] == float(INT_MAX),
              dict(fast, budget=budget, held=root.state.frame_rate))

    slow = solve({"frame_rate": 1})
    dh.record("D_frame_rate_at_its_least_runs",
              slow["ok"] and slow["param"]["fps"] == 1.0,
              dict(slow, held=root.state.frame_rate))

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
