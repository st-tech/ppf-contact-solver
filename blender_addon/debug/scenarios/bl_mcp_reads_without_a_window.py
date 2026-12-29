# File: scenarios/bl_mcp_reads_without_a_window.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A read-only tool answers the same with no window as with one, after every
# accepted write (get_ui_element_status, the panel's polls, included).
# bl_mcp_accepted_without_a_window holds the writes.
#
# A headless Blender that has opened a file has no screen, so the context
# lacks selected_objects, active_object, object and edit_object, answers
# mode OBJECT whatever the active object is in, and refuses mode_set and
# every operator that polls a window. Pass 45 found the cleaning polls reading
# it (core/selection.py); this runs the accepted cases of
# bl_mcp_accepted_effects with the call under that context (temp_override with
# screen=None, which a Linux run needs: its --background keeps a window), and
# compares every read-only tool, get_ui_element_status included (the panel's
# polls), with and without it.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _accept_cases as ac
from . import _fuzz_lib as fl
from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: the driver runs synchronously when there is no event loop.

BACKENDS = ("real",)
ON_DEMAND = True

PLATFORMS = ("linux", "win32")


def _build_driver(ctx: r.ScenarioContext) -> str:
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": None, "out": None, "trim": True, "nowindow_reads": True,\n'
        '            "volatile": ["get_console_lines", "get_scene_info", "get_scene_parameters",\n'
        '                         "list_dynamic_params", "list_scene_keyframes",\n'
        '                         "get_mesh_scan_reports"],\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_nowin_")}\n'
    )
    return cfg + ac.ACCEPT_CASES_SRC + fl.FUZZ_LIB


# This sweep is registered as 5 scenarios (this one and ``bl_mcp_reads_without_a_window_part2`` to
# ``_part5``). Each runs every 5-th case of the sweep from its own position
# (``_fuzz_lib.shard``), so together they run every case once, each with the
# checks of the whole.
SHARD = (0, 5)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return fl.with_shard(_build_driver(ctx), shard)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
