# File: scenarios/bl_unregister_cancels_deferred_timers.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Disabling or reloading the add-on takes its one-tick timers away.
#
# The interface puts a dialog, a report or a cleanup off to the next tick of
# the event loop. A depsgraph update schedules the cleanup of stale group
# references the same way. A timer that is not persistent outlives a disable
# or reload, and the tick then reached for properties and operators that are
# gone and raised in the console (``AttributeError: 'Scene' object has no
# attribute 'zozo_contact_solver'``).
#
#   A. pending_before: the depsgraph handler's cleanup timer, and one more
#      one-shot, are registered and listed as pending.
#   B. gone_after_a_disable: after the add-on is disabled neither is
#      registered, and the cleanup's guard flag is clear for the next
#      generation.
#
# Pure scene scenario: no server, no solver, no window needed.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

# headless-ok: the add-on is disabled and enabled with no event loop.

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import importlib
import sys
import traceback

import bpy

result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    deferred = importlib.import_module(pkg + ".core.deferred")
    group_ops = importlib.import_module(pkg + ".ui.dynamics.group_ops")
    ran = []
    # Enabling the add-on queues timers of its own, still pending when the
    # event loop has not ticked since. The disable has to take those too.
    before = [h for h in deferred._pending if deferred.is_pending(h)]
    plain = deferred.once(lambda: ran.append(1))
    group_ops._cleanup_scheduled = False
    group_ops._cleanup_deleted_objects(bpy.context.scene, None)
    handles = list(deferred._pending)
    mine = [h for h in handles if h not in before]
    record("A_pending_before",
           len(mine) == 2 and plain in mine
           and all(deferred.is_pending(h) for h in handles)
           and group_ops._cleanup_scheduled,
           {"pending": len(mine), "queued_by_enable": len(before),
            "flag": group_ops._cleanup_scheduled})

    bpy.ops.preferences.addon_disable(module=pkg)
    left = [h for h in handles if bpy.app.timers.is_registered(h)]
    flag = group_ops._cleanup_scheduled
    record("B_gone_after_a_disable", not left and not flag and not ran,
           {"still_registered": len(left), "flag": flag, "ran": len(ran)})
    for name in [n for n in sys.modules if n == pkg or n.startswith(pkg + ".")]:
        del sys.modules[name]
    importlib.invalidate_caches()
    bpy.ops.preferences.addon_enable(module=pkg)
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
    checks = dict(result.get("checks", {}))
    for name in ("A_pending_before", "B_gone_after_a_disable"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
