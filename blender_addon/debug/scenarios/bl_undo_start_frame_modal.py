# File: scenarios/bl_undo_start_frame_modal.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An undo while Start From This Frame reads the solved frame.
#
# The interface runs while the button reads, so Ctrl+Z can land between two of
# the files it reads. The scene and the two sewn pieces are those of
# bl_tailor_start_frame, the button's ticks driven by hand.
#
#   A. an_undo_stops_the_read: the run ends saying so, and changes nothing.
#   B. the_next_press_works: the button pressed again starts the pieces there.

from __future__ import annotations

from . import _runner as r
from . import bl_tailor_start_frame as base
from . import REPO_ROOT_POSIX
from . import _driver_lib as dl

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_an_undo_stops_the_read", "B_the_next_press_works")

_TAIL = r"""
    # The box is where the solve left it from here on.
    box.animation_data_clear()
    box.location.z = 0.1
    scene.frame_set(FRAMES)
    started = __import__(pkg + ".ui.dynamics.start_frame_ops", fromlist=["x"])
    scene.frame_end = FRAMES
    bpy.ops.ed.undo_push(message="before")
    scene.frame_end = FRAMES + 1
    bpy.ops.ed.undo_push(message="after")
    before = {o: points(bpy.data.objects[o]).copy() for o in ("Front", "Back")}

    def read(undo):
        scene = bpy.context.scene
        scene.frame_set(FRAMES)
        op = dh.staged_stub(started.OBJECT_OT_StartFromFrame)
        op.pieces = ",".join(started.get_object_uuid(bpy.data.objects[o]) for o in ("Front", "Back"))
        op.frame = started._NOWHERE
        answer = op.execute(bpy.context)
        if answer != {"RUNNING_MODAL"}:
            return f"did not start: {op.error()}"
        end, undone = time.time() + 60.0, False
        while not op.is_complete():
            # A file asked for after the first: the reading holds the scene.
            if undo and not undone and op._asked >= 1:
                bpy.ops.ed.undo()
                undone = True
            dh.facade.tick()
            time.sleep(0.02)
            if time.time() > end:
                raise RuntimeError("the frame did not arrive in a minute")
        op.on_complete(bpy.context)
        return op.error() if op._points is None else ""

    real_ask = started.OBJECT_OT_StartFromFrame._ask

    def ask(self, name):
        self._asked = getattr(self, "_asked", -1) + 1
        return real_ask(self, name)

    started.OBJECT_OT_StartFromFrame._ask = ask
    try:
        said = read(True)
        moved = {o: float(np.abs(points(bpy.data.objects[o]) - before[o]).max()) for o in before}
        dh.record("A_an_undo_stops_the_read",
                  "undo" in said and max(moved.values()) == 0.0, {"said": said, "moved": moved})
        said = read(False)
        moved = {o: float(np.abs(points(bpy.data.objects[o]) - before[o]).max()) for o in before}
        dh.record("B_the_next_press_works", said == "" and min(moved.values()) > 0.0,
                  {"said": said, "moved": moved})
    finally:
        started.OBJECT_OT_StartFromFrame._ask = real_ask
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""

_BODY = base._DRIVER_BODY.split("    cut = rest()\n")[0] + "    solve(\"first\")\n" + _TAIL


def build_driver(ctx: r.ScenarioContext) -> str:
    return ((dl.DRIVER_LIB + _BODY)
            .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
            .replace("<<SERVER_PORT>>", str(ctx.server_port)))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
