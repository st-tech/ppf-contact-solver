# File: scenarios/bl_refusals_name_objects.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A refused Transfer or Run says WHICH objects are at fault.
#
# A rod started within the contact offset of a sheet was refused with "Rod
# vertex within contact offset of triangle" and nothing else: no object, no
# highlight in the viewport. A sheet past a wall, two crossing sheets, and a
# start only the solver finds crossing were no better: the counts, or vertex
# numbers of the whole scene.
#
#   `A_a_rod_too_close_names_both`: the build names the rod and the sheet, and
#       reports a contact-offset violation for the viewport to draw.
#   `B_a_wall_names_the_object`: the build names the object behind a wall.
#   `C_crossing_sheets_are_named`: the build names both sheets.
#   `D_a_refused_run_names_its_pair`: two sheets whose crossing lies along
#       mesh edges pass the build and are refused by the solver, whose headline
#       names both.
#   `E_a_pin_through_a_wall_is_named`: a pin driven through an invisible wall
#       fails the run, and the headline names the pinned object.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# A pinned real backend: the build and the solver's own start check.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "refusals_name_objects"


try:
    dh = DriverHelpers(pkg, result)
    dh.log("setup_start")
    root = dh.configure_state(project_name=PROJECT, frame_count=4,
                              frame_rate=60, step_size=0.01)
    root.state.disable_contact = False

    def scene():
        # A refused run's last frames can still be arriving, and clear() is
        # refused while they are. The modal cannot apply them while the
        # driver holds the main thread, so apply them here.
        deadline = time.time() + 60.0
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            dh.client.apply_animation()
            if not (dh.com.frames_arriving() or dh.com.busy()):
                break
            time.sleep(0.05)
        dh.api.solver.clear()
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)

    def grid(name, cuts, size, location, rotation=(0.0, 0.0, 0.0)):
        bpy.ops.mesh.primitive_grid_add(
            x_subdivisions=cuts, y_subdivisions=cuts, size=size,
            location=location, rotation=rotation)
        bpy.context.active_object.name = name

    def sheets(*names):
        group = dh.api.solver.create_group("Sheets", "SHELL")
        group.add(*names)
        return group

    def standing_error():
        return dh.facade.engine.state.server_error or ""

    def violations():
        return [v.get("type") for v in dh.facade.engine.state.violations]

    connected = False

    def build(label):
        global connected
        if not connected:
            dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
                       project_name=PROJECT)
            connected = True
        verdict, error = dh.build_verdict(label, timeout=300.0)
        return verdict, error

    # ----- A: a rod started on a sheet ---------------------------------
    scene()
    grid("Tablecloth", 8, 1.0, (0.0, 0.0, 0.5))
    points = [(-0.4 + 0.1 * i, 0.03, 0.501) for i in range(9)]
    mesh = bpy.data.meshes.new("Cord")
    mesh.from_pydata(points, [(i, i + 1) for i in range(8)], [])
    bpy.context.collection.objects.link(bpy.data.objects.new("Cord", mesh))
    sheets("Tablecloth")
    dh.api.solver.create_group("Cords", "ROD").add("Cord")
    verdict, error = build("a rod on a sheet")
    dh.record("A_a_rod_too_close_names_both",
              verdict == "FAILED"
              and "The rod is 'Cord', the triangle belongs to 'Tablecloth'" in error
              and "contact_offset" in violations(),
              {"verdict": verdict, "error": error[:400],
               "violations": violations()})

    # ----- B: a sheet behind a wall --------------------------------------
    scene()
    grid("Tablecloth", 4, 1.0, (0.0, 0.0, 0.5))
    sheets("Tablecloth")
    dh.api.solver.add_wall((0.0, 0.0, 0.6), (0.0, 0.0, 1.0))
    verdict, error = build("a sheet behind a wall")
    dh.record("B_a_wall_names_the_object",
              verdict == "FAILED" and "belongs to 'Tablecloth'" in error,
              {"verdict": verdict, "error": error[:400]})

    # ----- C: two sheets crossing ----------------------------------------
    scene()
    grid("Tablecloth", 4, 1.0, (0.0, 0.0, 0.5))
    grid("Panel", 3, 0.3, (0.011, 0.017, 0.503), (1.2, 0.0, 0.0))
    sheets("Tablecloth", "Panel")
    verdict, error = build("crossing sheets")
    dh.record("C_crossing_sheets_are_named",
              verdict == "FAILED" and "First crossing pair: " in error
              and "'Tablecloth'" in error and "'Panel'" in error,
              {"verdict": verdict, "error": error[:400]})

    # ----- D: a start the solver refuses ---------------------------------
    scene()
    grid("Tablecloth", 8, 1.0, (0.0, 0.0, 0.5))
    grid("Panel", 4, 0.3, (0.0, 0.0, 0.5), (1.2, 0.0, 0.0))
    sheets("Tablecloth", "Panel")
    verdict, error = build("a crossing along mesh edges")
    ran = ""
    if verdict == "READY":
        dh.taken_up(dh.com.run(), "Run")
        deadline = time.time() + 120.0
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if dh.facade.engine.state.solver.name == "FAILED":
                break
            time.sleep(0.05)
        ran = standing_error()
    head = ran.split("\n")[0]
    dh.record("D_a_refused_run_names_its_pair",
              verdict == "READY" and "First pair " in head
              and "'Tablecloth'" in head and "'Panel'" in head,
              {"verdict": verdict, "error": error[:300], "run": head[:600]})

    # ----- E: a pin driven through an invisible wall ---------------------
    scene()
    grid("Banner", 4, 0.5, (0.0, 0.0, 0.3))
    group = sheets("Banner")
    banner = bpy.data.objects["Banner"]
    edge = banner.vertex_groups.new(name="edge")
    edge.add([v.index for v in banner.data.vertices if v.co.x < -0.2], 1.0, "REPLACE")
    pin = group.create_pin("Banner", "edge")
    pin.move_by((0.0, 0.0, -0.6), frame_start=1, frame_end=3)
    dh.api.solver.add_wall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    verdict, error = build("a pin driven through a wall")
    ran = ""
    if verdict == "READY":
        dh.taken_up(dh.com.run(), "Run")
        deadline = time.time() + 120.0
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if dh.facade.engine.state.solver.name == "FAILED":
                break
            time.sleep(0.05)
        ran = standing_error()
    head = ran.split("\n")[0]
    dh.record("E_a_pin_through_a_wall_is_named",
              "A pinned vertex of 'Banner' is driven through an invisible wall" in head,
              {"verdict": verdict, "error": error[:300], "run": head[:600]})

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
