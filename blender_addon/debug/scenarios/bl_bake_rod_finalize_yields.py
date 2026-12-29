# File: scenarios/bl_bake_rod_finalize_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The event loop turns while the end of a rod bake writes one curve after
# another, from the button. Each curve's write is made to take longer than a
# slice and the number of timer beats at its start is noted: one unbroken step
# shows the same number for every curve. bl_bake_rod_finalize covers the same
# finalize, its cancel and its failure without an event loop.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from .bl_bake_rod_finalize import SCENE


NEEDS_BLENDER = True

# The run is modal (the Windows CI leg runs Blender --background).
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_BODY = SCENE + r"""
import time

beats = [0]
seen = []
done = []


def beat():
    beats[0] += 1
    return 0.005


def invoke_as_ok(self, context, event):
    # The button opens a dialog whose OK a script cannot press.
    self._from_ui = True
    return self.execute(context)


rig = type("OBJECT_OT_rig_bake_rod",
           (bake._ModalBakeBase, bpy.types.Operator),
           {"bl_idname": "object.rig_bake_rod", "bl_label": "Rig bake",
            "_kind": "all", "invoke": invoke_as_ok})
real = utils.set_linear_keys


def slow(fcurve):
    seen.append(beats[0])
    time.sleep(0.1)
    return real(fcurve)


def script():
    yield 0.05
    build()
    utils._LINEAR_KEYS = 1
    utils.set_linear_keys = slow
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        returned = bpy.ops.object.rig_bake_rod("INVOKE_DEFAULT")
    deadline = time.monotonic() + 60.0
    while bake.is_bake_running():
        if time.monotonic() > deadline:
            raise RuntimeError("the bake did not end")
        yield 0.01
    curves = 4 * POINTS + 1
    dh.record("A_the_loop_turns_between_curves",
              returned == {"RUNNING_MODAL"} and len(seen) == curves
              and all(a < b for a, b in zip(seen, seen[1:]))
              and kinds() == [["LINEAR"]] * curves and members() == [],
              {"returned": str(returned), "beats": seen, "members": members()})


bpy.utils.register_class(rig)
bpy.app.timers.register(beat, persistent=True)
steps = script()


def DEFERRED():
    try:
        return next(steps)
    except StopIteration:
        pass
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc())
    utils.set_linear_keys = real
    bpy.utils.unregister_class(rig)
    bpy.app.timers.unregister(beat)
    return None
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
