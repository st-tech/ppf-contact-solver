# File: scenarios/bl_capture_refuses_unhidable_cache.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Capture Deformation hides the solver's cache modifier while it samples the
# deformers. A write Blender refuses used to be swallowed and the capture went
# on with the cache showing, recording the solver's last output as the pose.
# The refusal now propagates.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])

    class _Mod:
        show_viewport = True

    class _RefusingMod:
        @property
        def show_viewport(self):
            return True

        @show_viewport.setter
        def show_viewport(self, value):
            raise RuntimeError("Writing to ID classes in this context is not allowed")

    class _Mods:
        def __init__(self, mod):
            self._mod = mod

        def get(self, name):
            return self._mod

    class _Obj:
        def __init__(self, mod):
            self.modifiers = _Mods(mod)
            self.props = {}

        def __setitem__(self, key, value):
            self.props[key] = value

    ok_obj = _Obj(_Mod())
    prior = pc2.suspend_mesh_cache_display(ok_obj)
    mcp_check(result, "A_a_writable_cache_is_hidden_and_reports_its_prior_state",
              prior is True and ok_obj.modifiers._mod.show_viewport is False,
              {"prior": prior})
    raised = None
    try:
        pc2.suspend_mesh_cache_display(_Obj(_RefusingMod()))
    except RuntimeError as exc:
        raised = str(exc)
    mcp_check(result, "B_a_refused_write_is_raised",
              raised is not None, {"raised": raised})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
