# File: nodes/passes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Run with more than one pass: solve the scene, bring the frames back, refine
# the shells where the run could not follow them, and again, from the original
# meshes. It takes its steps as a graph's actions do (``actions.Steps``), on its
# own timer, so an action node can start it too.

from __future__ import annotations

import bpy  # pyright: ignore

from ..core.uuid_registry import get_object_by_uuid, get_object_uuid
from ..i18n.text import iface_
from ..models.groups import get_addon_data
from . import actions

# The latest run of the passes.
_run = None

MOST_PASSES = 10


def _steps(passes, max_increase, before=()) -> list:
    """Every step of *passes* runs, after the tools *before*. The triangles grow by an equal factor each
    pass, to *max_increase* times those of the coarse mesh."""
    out = []

    def add(number, tool, kind="action", until="", **args):
        out.append({"node": "", "kind": kind, "tool": tool, "until": until, "args": args, "pass": number})

    for tool in before:
        add(1, tool)
    for number in range(1, passes + 1):
        add(number, "transfer_data")
        add(number, "run_simulation")
        add(number, "", "wait_action", "RUN_FINISHED")
        add(number, "fetch_animation")
        if number < passes:
            add(number, "refine_shells", max_increase=max_increase ** (number / (passes - 1)))
    return out


class Passes(actions.Steps):
    def __init__(self, scene, steps, objects):
        super().__init__(scene, steps)
        self.objects = objects  # uuids
        self.frames = 0  # of the latest run
        self.passes = steps[-1]["pass"]

    def busy(self):
        return actions.under_way(passes_too=False)

    def went_wrong(self):
        wrong = super().went_wrong()
        if wrong or self.tool != "fetch_animation":
            return wrong
        # A run that was stopped on the way shows only a part of the folds.
        state = get_addon_data(bpy.context.scene).state
        cut_short = len(state.convert_fetched_frames_to_list()) < self.frames - 1
        return "the run ended before its last frame" if cut_short else ""

    def call(self, step):
        if step["tool"] == "run_simulation":
            # The length of the run being started: Frame Count can be changed
            # while it solves.
            self.frames = get_addon_data(bpy.context.scene).state.frame_count
        if step["tool"] not in ("refine_shells", "restore_original_meshes"):
            return super().call(step)
        if step["tool"] == "restore_original_meshes":
            from ..mesh_ops import refine_ops

            # Also those that are to keep their own mesh now.
            held = refine_ops.refined([obj for _, _, obj in refine_ops.shells(bpy.context.scene)])
        else:
            held = [get_object_by_uuid(uid) for uid in self.objects]
        if None in held:
            self.fail("a shell was deleted")
            return None
        return step["tool"], {**step["args"], "object_names": [obj.name for obj in held]}

    def fail(self, message):
        super().fail(f"Pass {self.failed_step()['pass']} of {self.passes}: {message}")


def refusal(scene) -> str:
    """Why several passes cannot start now, or ""."""
    from ..core.client import communicator as com
    from ..mesh_ops import refine_ops
    from ..ui.solver import local_animation_blocks_run

    if running():
        return iface_("The passes are running")
    if actions.running() and not actions.in_step("run_simulation"):
        return iface_("The actions of a node graph are running")
    if not refine_ops.shells(scene):
        return iface_("More than one pass needs cloth. Add an object to a Shell group")
    if not refine_ops.wanted(scene):
        return iface_("More than one pass needs cloth to refine. Turn it on in the list of the Multi-Pass Cloth box")
    # The first step puts back every refined mesh, also of a shell that keeps its own now.
    if reason := refine_ops.lost_start_refusal([obj for _, _, obj in refine_ops.shells(scene)]):
        return reason
    if not (com.is_connected() and com.is_server_running()):
        return iface_("Connect to a running solver first")
    # The animation on a refined mesh goes with that mesh.
    if local_animation_blocks_run(bpy.context) and not refine_ops.held(scene):
        return iface_("The scene holds a solved animation. Clear it first")
    return refine_ops.refusal(scene) or actions.under_way(passes_too=False)


def start(scene, passes: int, max_increase: float) -> dict:
    """Run *passes* times from the original meshes, refining the shells
    between whose group says so. Raises ValueError."""
    global _run
    from ..mesh_ops import refine_ops
    from ..ui.solver import local_animation_blocks_run

    if not 2 <= passes <= MOST_PASSES:
        raise ValueError(f"passes must be from 2 to {MOST_PASSES} here, got {passes}")
    if not 1.0 <= max_increase <= refine_ops.MOST_INCREASE:
        raise ValueError(f"max_increase must be from 1 to {refine_ops.MOST_INCREASE:g}, got {max_increase}")
    if reason := refusal(scene):
        raise ValueError(reason)
    objects = refine_ops.wanted(scene)
    # What a pass would be refused for is said before the first one is solved.
    refine_ops.check(scene, objects)
    before = ["clear_local_animation"] if local_animation_blocks_run(bpy.context) else []
    before += ["restore_original_meshes"] if refine_ops.refined([obj for _, _, obj in refine_ops.shells(scene)]) else []
    _run = Passes(scene, _steps(passes, max_increase, before), [get_object_uuid(obj) for obj in objects])
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.0, persistent=True)
    return status()


def abandon() -> bool:
    """End the passes and the call their step waits for. What an Abort or
    Terminate does first, so no pass follows the work it stops. What earlier
    passes made stays. Returns whether passes ran."""
    if not running():
        return False
    _run.end("STOPPED")
    return True


def stop() -> str:
    """Stop the passes and the work under way. Returns the abort tool it
    called, or ""."""
    from ..core import encode_progress

    encoding = encode_progress.is_active()
    return actions.stop_work(encoding) if abandon() else ""


def in_step(tool: str) -> bool:
    """Whether the step under way of the passes called *tool*."""
    return running() and _run.task is not None and _run.tool == tool


def status() -> dict:
    """``pass`` counts from 1; ``doing`` is the tool of the step under way."""
    if _run is None:
        return {"state": "NONE", "message": "", "pass": 0, "passes": 0, "doing": "", "triangles": []}
    step = _run.failed_step()
    return {
        "state": _run.state, "message": _run.message, "pass": step["pass"], "passes": _run.passes,
        "doing": (step["tool"] or "wait") if _run.state == "RUNNING" else "",
        "triangles": [row["result"]["triangles"] for row in _run.done if row["tool"] == "refine_shells"],
    }


def forget_ended() -> None:
    """A run of one pass starts: how the passes before it ended is of no use."""
    global _run
    if not running():
        _run = None


def step_refusal(*tools: str) -> str:
    """Why the passes, or a node graph's actions, forbid it now, or "".
    Between two steps the solver is idle and nothing else says the scene and
    the server are taken. *tools* are the pass steps that do this very thing,
    which is allowed while one is under way."""
    if not running():
        return actions.step_refusal()
    if any(in_step(tool) for tool in tools):
        return ""
    return iface_("The passes are running")


def running() -> bool:
    return _run is not None and _run.state == "RUNNING"


def _tick():
    from ..core.utils import redraw_all_areas

    if not running():
        return None
    try:
        _run.tick()
    except Exception as exc:  # noqa: BLE001 - a timer that raises is dropped with the run left RUNNING
        from ..core.timer_failures import report_timer_failure

        report_timer_failure("running the passes", exc, repeating=False)
        _run.end("FAILED", f"{type(exc).__name__}: {exc}")
    redraw_all_areas(bpy.context)
    return actions._TICK_S if running() else None


def forget_run() -> None:
    global _run
    if running():
        _run.end("STOPPED")
    _run = None


def unregister():
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)
    forget_run()
