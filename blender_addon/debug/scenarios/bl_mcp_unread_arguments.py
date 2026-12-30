# File: scenarios/bl_mcp_unread_arguments.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An argument the call would not read is refused, not accepted and dropped.
#
# Assertions:
#   A. ``max_increase_with_one_pass_is_refused`` -- run_simulation takes
#      max_increase only with passes above 1, and says so; without it the
#      call gets as far as the missing connection.
#   B. ``gpu_backend_with_cpu_device_is_refused`` -- the connect tools refuse
#      a GPU Backend pick beside Compute Device CPU and write nothing, also
#      when the scene already holds CPU.
#   C. ``gpu_backend_that_picks_nothing_passes`` -- "AUTO" and the value the
#      scene holds are no pick.
#   D. ``solve_calls_wait_for_running_passes`` -- between the steps of several
#      passes a run, resume, transfer or update is refused, the panel's
#      buttons too; with the passes ended the refusal is gone.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [800]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def props():
        return groups_mod.get_addon_data(bpy.context.scene).ssh_state

    def held():
        p = props()
        return (p.server_type, p.native_device, p.native_gpu_backend, p.linux_native_path)

    with_it = call("run_simulation", {"max_increase": 2.0})
    default_value = call("run_simulation", {"max_increase": 3.0})
    without = call("run_simulation")
    mcp_check(result, "A_max_increase_with_one_pass_is_refused",
              all("is read only with passes" in v.get("message", "") for v in (with_it, default_value))
              and without.get("status") == "error"
              and "max_increase" not in without.get("message", ""),
              {"with": with_it.get("message"), "without": without.get("message")})

    before = held()
    refused = []
    for tool in ("connect_linux_native", "connect_win_native"):
        refused.append(call(tool, {"path": "/nowhere", "device": "CPU", "gpu_backend": "CUDA"}))
    unwritten = held() == before
    props().native_device = "CPU"
    before_cpu = held()
    refused.append(call("connect_linux_native", {"path": "/nowhere", "gpu_backend": "ROCM"}))
    mcp_check(result, "B_gpu_backend_with_cpu_device_is_refused",
              all("Compute Device CPU" in v.get("message", "") for v in refused)
              and unwritten and held() == before_cpu,
              {"messages": [v.get("message") for v in refused], "held": held()})

    passed = [
        call("connect_linux_native", {"path": "/nowhere", "gpu_backend": value})
        for value in ("AUTO", props().native_gpu_backend)
    ]
    mcp_check(result, "C_gpu_backend_that_picks_nothing_passes",
              all("picks a GPU build" not in v.get("message", "") for v in passed),
              {"messages": [v.get("message") for v in passed]})

    import types

    passes = __import__(pkg + ".nodes.passes", fromlist=["running"])
    solver = __import__(pkg + ".ui.solver", fromlist=["SOLVER_OT_Run"])
    solves = [("run_simulation", {}), ("transfer_data", {}), ("update_params", {}),
              ("resume_simulation", {}), ("resume_simulation_from", {"frame": 1})]
    passes._run = types.SimpleNamespace(state="RUNNING", task=None, tool="",
                                        at_work=lambda: False)
    held_back = [call(tool, args).get("message", "") for tool, args in solves]
    buttons = [bpy.ops.solver.run.poll(), bpy.ops.solver.transfer.poll(), bpy.ops.solver.update_params.poll()]
    passes._run = None
    after = [call(tool, args).get("message", "") for tool, args in solves]
    mcp_check(result, "D_solve_calls_wait_for_running_passes",
              all("passes are running" in m for m in held_back)
              and not any(buttons) and not any("passes are running" in m for m in after),
              {"during": held_back, "after": after, "buttons": buttons})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=ctx.timeout)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
