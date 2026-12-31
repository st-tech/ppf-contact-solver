# File: mcp/tool_steps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""A tool, or a mode of the view, that does its own work in slices, with no button that does the same.

``result = yield from run_steps_over_redraws(label, work)`` in a handler runs the step
generator ``work(job, seconds)`` and gives what it returns. Where the event loop
turns between the calls it is driven by :class:`PPF_OT_ToolSteps`, as a button's
work is by its own operator (``deferred.Press``); elsewhere it runs in the call.
"""

import bpy  # pyright: ignore

from ..core import stepped
from ..core.stepped_op import Outcome, SteppedOperator, StepOwner, owned_by
from ..i18n.text import iface_
from .deferred import Press, allowed
from .undo_steps import mark_written

# What the next press of the operator runs: (label, work, box of the outcome).
_handed: list = []


# [node] none: no button; it runs a tool's work in slices
# [feature] op:ppf.tool_steps
class PPF_OT_ToolSteps(SteppedOperator, bpy.types.Operator):
    """Run a tool's work in slices (internal)."""

    bl_idname = "ppf.tool_steps"
    bl_label = "Tool Steps (internal)"
    bl_options = {"INTERNAL"}

    def steps(self, context, job):
        if not _handed:
            return {"CANCELLED"}
        label, work, box = _handed.pop()
        job.label = iface_(label)
        try:
            box.append(((yield from work(job, stepped.BUDGET)), None))
        except Exception as exc:  # noqa: BLE001 - raised by run_steps_over_redraws, in the handler
            box.append((None, exc))
        if job.wrote:
            mark_written()
        return {"FINISHED"}


def run_steps_over_redraws(label: str, work):
    """What ``work(job, seconds)`` returns, or raise what it raised. *label*
    names the run in the status bar."""
    # A tool that only reads is answered while a button's own run goes on,
    # under which no other run can start.
    if not allowed() or stepped.running_label():
        return stepped.drain(work(None, None))
    box: list = []
    _handed[:] = [(label, work, box)]
    try:
        yield Press(bpy.ops.ppf.tool_steps)
    finally:
        _handed.clear()
    (result, error), = box
    if error is not None:
        raise error
    return result


def start_steps(label: str, work, done) -> bool:
    """Run ``work(job, seconds)`` in slices for a mode that goes on meanwhile, and call
    ``done(result, error, outcome)`` once at its end, in this call where it ends in its first
    slice. *error* is the exception it raised, or None. Whether it goes on."""
    box: list = []

    def ended(outcome):
        result, error = box[0] if box else (None, outcome.raised)
        done(result, error, outcome)

    owner = StepOwner(ended)
    _handed[:] = [(label, work, box)]
    try:
        with owned_by(owner):
            result = bpy.ops.ppf.tool_steps()
    finally:
        _handed.clear()
    if not owner.taken:
        ended(Outcome(result=result))
    return owner.taken


def register():
    bpy.utils.register_class(PPF_OT_ToolSteps)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    unregister_classes((PPF_OT_ToolSteps,))
