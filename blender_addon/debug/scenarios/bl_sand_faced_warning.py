# File: scenarios/bl_sand_faced_warning.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Adding a mesh with faces to a Sand group is refused, but a group given the
# Sand type after the mesh was added holds it, and every vertex becomes a
# grain that drags the faces along. It still runs, and it is said.
#
#   A. faced_member_warns -- the group's note, Transfer and Run name the mesh.
#   B. particle_mesh_says_nothing -- a particle mesh beside it is not named.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
PLATFORMS = ("linux", "darwin")

_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
SAID = "come apart: 'Grains'."

try:
    dh = DriverHelpers(pkg, result)
    tools = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["x"])

    def call(tool, **args):
        return tools[tool]["func"](args)

    def said(reply):
        return " ".join(w if isinstance(w, str) else w["message"] for w in reply.get("warnings", []))

    def wait(predicate, timeout=120.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def state():
        return dh.groups.get_addon_data(bpy.context.scene).state

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for name, x in (("Grains", 0.0), ("Dust", 0.5)):
        bpy.ops.mesh.primitive_cube_add(size=0.14, location=(x, 0.0, 0.5))
        bpy.context.object.name = name
    dh.save_blend(PROBE_DIR, "sand_faced.blend")
    dh.configure_state(project_name="sand_faced", frame_count=4, gravity=(0.0, 0.0, -9.8))
    bpy.ops.ppf.convert_to_particle_mesh(grain_radius=0.02)
    dunes = dh.api.solver.create_group("Dunes", "SAND")
    dunes.add("Dust")

    # The order a user takes in the panel: create, add, then set the type.
    group = dh.api.solver.create_group("Beach", "SOLID")
    group.add("Grains")
    live = next(g for g in dh.groups.iterate_active_object_groups(bpy.context.scene)
                if g.name == "Beach")
    live.object_type = "SAND"
    noted = call("get_group_material_properties", group_uuid=live.uuid)

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=state().project_name)

    def build_and_run():
        sent = call("transfer_data")
        transfer_line = getattr(solver_ui, "sand_said", str)()
        wait(lambda: not dh.com.busy() and dh.facade.engine.state.solver.name == "READY")
        started = call("run_simulation")
        said_at_run = getattr(solver_ui, "sand_said", str)()
        ran = dh._await_running_then_ready(timeout=120.0)
        dh.force_frame_query(expected_frames=3)
        dh.wait_not_busy(timeout=30.0)
        return sent, transfer_line, started, said_at_run, ran

    status_notes = __import__(pkg + ".ui.dynamics.status_notes", fromlist=["x"])
    lines = [n["text"] for n in noted["notes"]]
    sent, transfer_line, started, said_at_run, ran = build_and_run()
    dh.record("A_faced_member_warns",
              ran and any(SAID in line for line in lines)
              and all(SAID in text for text in (said(sent), said(started), transfer_line, said_at_run)),
              {"notes": lines, "sent": str(sent)[:300], "started": str(started)[:300],
               "ran": ran, "lines": [transfer_line, said_at_run]})

    dune_group = next(g for g in dh.groups.iterate_active_object_groups(bpy.context.scene)
                      if g.name == "Dunes")
    dh.record("B_particle_mesh_says_nothing",
              getattr(status_notes, "sand_surface_note", lambda g: None)(dune_group) is None
              and len(bpy.data.objects["Dust"].data.polygons) == 0,
              {"faces": len(bpy.data.objects["Dust"].data.polygons)})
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
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
