# File: scenarios/bl_mcp_unregistered_modal_operator.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A tool call is not broken by a modal operator whose class was unregistered.
#
# Found by the sequence fuzzer (bl_mcp_sequence_fuzz): Blender lists such an
# operator in ``Window.modal_operators`` as None, and the executor's search
# for an unfinished interaction of the user called ``as_pointer()`` on it, so
# every tool that waits for the user's operators raised "'NoneType' object has
# no attribute 'as_pointer'" for the rest of the session.
#
#   A. call_after_unregistered_modal: create_group is accepted, through the
#      executor, while the window lists a modal operator as None.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# The modal operator needs a window and an area to be invoked in.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)

_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

class PPF_OT_probe_modal(bpy.types.Operator):
    bl_idname = "wm.ppf_probe_modal"
    bl_label = "probe"
    bl_options = {"REGISTER", "UNDO"}

    def modal(self, context, event):
        return {"PASS_THROUGH"}

    def invoke(self, context, event):
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

try:
    steps = __import__(pkg + ".mcp.undo_steps", fromlist=["run_recorded"])
    reg = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"]).get_handler_registry()
    bpy.utils.register_class(PPF_OT_probe_modal)
    win = bpy.context.window_manager.windows[0]
    area = win.screen.areas[0]
    with bpy.context.temp_override(window=win, screen=win.screen, area=area, region=area.regions[-1]):
        started = bpy.ops.wm.ppf_probe_modal("INVOKE_DEFAULT")
    bpy.utils.unregister_class(PPF_OT_probe_modal)
    listed = [o is None for o in win.modal_operators]
    reply = steps.run_recorded("create_group", reg["create_group"]["func"], {"name": "g", "type": "SHELL"})
    result["checks"]["A_call_after_unregistered_modal"] = {
        "ok": True in listed and reply.get("status") == "success",
        "details": {"started": sorted(started), "none_listed": listed, "reply": str(reply)[:200]},
    }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
