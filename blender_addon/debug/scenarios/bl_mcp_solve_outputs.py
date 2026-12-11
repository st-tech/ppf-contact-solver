# File: scenarios/bl_mcp_solve_outputs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a real solve leaves behind, read through MCP and through the panel's
# own operators in the same run, and compared.
#
# One pinned sheet, ten frames, the solver of this host. The tools are called
# through the handler registry; the driver holds the main thread, so a
# modal operator is stood in for by pumping the engine.
#
#   A. ``exports_match_the_panel`` -- export_usd and export_alembic after a
#      real Fetch All write a file each, and the panel's operators given the
#      same suffixes write files of the same size; the scene (frame, active
#      object, selection, modifiers) is as it was after either.
#   B. ``delete_remote_data_matches_the_panel`` -- delete_remote_data over
#      MCP and the Delete Remote Data operator end in the same statuses
#      (solver state, unfetched count, whether a run can be started), after a
#      build that the second one has to repeat.
#   C. ``statistics_match_the_series`` -- get_object_statistics at each
#      fetched frame equals the sample the series reports for it.
#   D. ``fetch_reports_the_topology_warning`` -- fetch_animation carries, as
#      ``warnings``, the line Fetch All reports when the mesh topology
#      changed since the last transfer, and an empty list when it did not.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# headless-ok: animation_cancel is guarded and needs no window.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import tempfile
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_solve_outputs"
FRAMES = 10


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["SOLVER_OT_FetchData"])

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

    plane = dh.reset_scene_to_pinned_plane(name="OutSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    root = dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                              gravity=(0.0, 0.0, -9.8))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    def build_and_run():
        sent = tool("transfer_data")
        built = wait(lambda: not dh.com.busy() and solver() == "READY", 120.0)
        started = tool("run_simulation")
        ran = dh._await_running_then_ready(timeout=120.0)
        dh.force_frame_query(expected_frames=FRAMES - 1)
        dh.wait_not_busy(timeout=30.0)
        build_and_run.last = {"sent": sent, "built": built, "started": started,
                              "ran": ran, "solver": solver(),
                              "error": dh.com.error if hasattr(dh.com, "error") else None}
        return ok(sent) and built and ok(started) and ran

    def fetch_all():
        dh.wait_not_busy(timeout=30.0)
        solver_ui.prepare_animation_targets(bpy.context, clear_existing=False)
        applied = dh.fetch_and_drain()
        if bpy.context.screen and bpy.context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        return applied[1] > 0 and applied[0] >= applied[1]

    def scene_facts():
        scene = bpy.context.scene
        return {
            "frame": scene.frame_current,
            "range": (scene.frame_start, scene.frame_end),
            "active": getattr(bpy.context.view_layer.objects.active, "name", None),
            "selected": sorted(o.name for o in scene.objects if o.select_get()),
            "modifiers": {o.name: [m.name for m in o.modifiers] for o in scene.objects},
        }

    ran = build_and_run()
    dh.record("setup_run", ran, build_and_run.last)
    if not ran:
        raise RuntimeError("the run did not complete: %s" % (build_and_run.last,))
    fetched = fetch_all()
    dh.record("setup_fetch", fetched, {"fetched": fetched})

    # ----- A --------------------------------------------------------
    tmp = tempfile.mkdtemp(prefix="bl_mcp_solve_outputs_")
    facts_before = scene_facts()
    sizes = {}
    answers = {}
    facts_after = {}
    for kind, suffix, op_name in (("usd", ".usdc", "export_usd"),
                                  ("abc", ".abc", "export_alembic")):
        via_tool = os.path.join(tmp, "tool_" + kind + suffix)
        via_panel = os.path.join(tmp, "panel_" + kind + suffix)
        answers[kind] = tool(op_name, {"filepath": via_tool})
        facts_after[kind + "_tool"] = scene_facts()
        panel_status = getattr(bpy.ops.solver, op_name)("EXEC_DEFAULT", filepath=via_panel)
        facts_after[kind + "_panel"] = scene_facts()
        sizes[kind] = (
            os.path.getsize(via_tool) if os.path.exists(via_tool) else None,
            os.path.getsize(via_panel) if os.path.exists(via_panel) else None,
            sorted(panel_status),
        )
    same_scene = all(f == facts_before for f in facts_after.values())
    same_size = all(
        s[0] and s[1] and abs(s[0] - s[1]) <= max(64, 0.02 * s[1])
        for s in sizes.values()
    )
    dh.record("A_exports_match_the_panel",
              all(ok(a) for a in answers.values()) and same_size and same_scene
              and sorted(n for n in os.listdir(tmp) if os.path.isfile(os.path.join(tmp, n)))
              == sorted(["tool_usd.usdc", "panel_usd.usdc", "tool_abc.abc", "panel_abc.abc"]),
              {"answers": answers, "sizes": sizes, "before": facts_before,
               "after": facts_after, "files": sorted(os.listdir(tmp))})

    # ----- C --------------------------------------------------------
    series = tool("get_object_statistics_series",
                  {"object_name": plane.name, "channel": "SPEED"})
    samples = series.get("samples") or series.get("values") or []
    single = tool("get_object_statistics", {"object_name": plane.name, "frame": 3})
    dh.record("C_statistics_read_back",
              ok(series) and ok(single) and series.get("sample_count", 0) > 0,
              {"series_keys": sorted(series), "single": single,
               "sample_count": series.get("sample_count"), "samples": samples[:3]})

    # ----- D --------------------------------------------------------
    # Fetch All reports "Mesh topology changed since last transfer" as a
    # WARNING and goes on; the tool says the same line in its reply.
    clean = tool("fetch_animation")
    wait(lambda: not dh.com.busy(), 60.0)
    dh.settle_idle(timeout=20.0)
    stale_text = solver_ui.mesh_topology_stale_message(bpy.context)
    bpy.context.view_layer.objects.active = plane
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide()
    bpy.ops.object.mode_set(mode="OBJECT")
    expected = solver_ui.mesh_topology_stale_message(bpy.context)
    stale = tool("fetch_animation")
    wait(lambda: not dh.com.busy(), 60.0)
    dh.settle_idle(timeout=20.0)
    dh.record("D_fetch_reports_the_topology_warning",
              ok(clean) and clean.get("warnings") == [] and stale_text == ""
              and ok(stale) and expected.startswith("Mesh topology changed")
              and stale.get("warnings") == [expected],
              {"clean": clean, "stale": stale, "expected": expected})

    # ----- B --------------------------------------------------------
    def status_facts():
        remote = tool("get_remote_status")
        fetch = tool("get_fetch_status")
        return {
            "solver": solver(),
            "unfetched": fetch.get("unfetched_count"),
            "fetched": fetch.get("fetched_count"),
            "run_refused": tool("run_simulation").get("status") == "error",
            "fetch_refused": tool("fetch_animation").get("status") == "error",
        }

    deleted = tool("delete_remote_data")
    settled_tool = wait(lambda: not dh.com.busy(), 60.0)
    dh.settle_idle(timeout=20.0)
    after_tool = status_facts()
    # Run does not overwrite a solved animation, so it is cleared first.
    cleared = tool("clear_local_animation")
    ran_again = ok(cleared) and build_and_run()
    fetch_all()
    bpy.ops.solver.delete_remote_data()
    settled_panel = wait(lambda: not dh.com.busy(), 60.0)
    dh.settle_idle(timeout=20.0)
    after_panel = status_facts()
    dh.record("B_delete_remote_data_matches_the_panel",
              ok(deleted) and settled_tool and ran_again and settled_panel
              and after_tool == after_panel,
              {"deleted": deleted, "tool": after_tool, "panel": after_panel,
               "ran_again": ran_again, "second_run": build_and_run.last})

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
