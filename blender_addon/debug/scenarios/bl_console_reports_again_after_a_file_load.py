# File: scenarios/bl_console_reports_again_after_a_file_load.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A cause the console reported once is reported again in the file opened next.
#
# ``Console.write_once`` keeps what it wrote, so a redraw that meets the same
# cause is one line, not one per redraw. The set outlived the file: the console
# text it wrote to belongs to that file, so a file opened later (or the same one
# reverted) showed none of the causes, and one still present was never said.
#
#   A. a_repeat_in_one_file_is_one_line: the premise, the same message twice is
#      queued once.
#   B. the_next_file_reports_it_again: after opening a copy of the file the same
#      message is queued again, once.
#   C. the_heal_notes_are_forgotten: the cache heal's once-per-error record is
#      empty after the open, so a broken cache file is told again.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: nothing here waits for the event loop; the load handlers run
# inside the open call.

BACKENDS = ("real",)

_DRIVER_TEMPLATE = r"""
import bpy, os, shutil, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


try:
    console = imp(".models.console").console
    text = "cannot list the data directory: rig probe"
    console.messages.clear()
    console.forget_reported()
    console.write_once(text)
    console.write_once(text)
    first = list(console.messages)
    result["checks"]["A_a_repeat_in_one_file_is_one_line"] = {
        "ok": len(first) == 1, "details": {"queued": first}}

    work = tempfile.mkdtemp(prefix="ppf_console_once_")
    a = os.path.join(work, "a.blend")
    bpy.ops.wm.save_as_mainfile(filepath=a)
    b = os.path.join(work, "b.blend")
    shutil.copyfile(a, b)
    console.messages.clear()
    client = imp(".core.client")
    client._heal_logged.add(("/x.pc2", "OSError"))
    bpy.ops.wm.open_mainfile(filepath=b)
    console.messages = [m for m in console.messages if text in m]
    console.write_once(text)
    console.write_once(text)
    after = [m for m in console.messages if text in m]
    result["checks"]["B_the_next_file_reports_it_again"] = {
        "ok": len(after) == 1, "details": {"queued": after}}
    result["checks"]["C_the_heal_notes_are_forgotten"] = {
        "ok": not client._heal_logged,
        "details": {"held": sorted(map(str, client._heal_logged))}}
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
