# File: scenarios/bl_mcp_reads_survive_save_and_reload.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the read tools answer after a write does not change when the file is
# saved under another name, moved to another directory and opened there.
#
# bl_mcp_undo_every_edit judges the saved file by the add-on's stored state;
# this one reads every read-only tool (base arguments) after each accepted
# write (_accept_cases.py), after "save as" to another file and after the file
# is copied to another directory and opened there, and (every eighth case)
# after the add-on is disabled and enabled again. A difference is state
# that lived only in a Python cache, or a path stored with the file that read
# differently from where it was opened.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _accept_cases as ac
from . import _fuzz_lib as fl
from . import _runner as r
from .bl_mcp_undo_every_edit import _EXTRA_CASES

NEEDS_BLENDER = True

BACKENDS = ("real",)
ON_DEMAND = True

PLATFORMS = ("linux", "win32")

# Opening a file hands the context back to the event loop.
NEEDS_EVENT_LOOP = True


# ``get_mesh_scan_reports`` is volatile here by design: it reads the reports
# the panel holds in memory, and ``scan_meshes`` (a read-only tool in this
# sweep, since it changes no mesh) leaves its report there, so the read differs
# by whether the scan ran since; a load drops them.
def _build_driver(ctx: r.ScenarioContext) -> str:
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": None, "out": None, "trim": True, "reads": True, "reload": 8,\n'
        '            "volatile": ["get_console_lines", "get_scene_info", "get_scene_parameters",\n'
        '                         "list_dynamic_params", "list_scene_keyframes",\n'
        '                         "get_mesh_scan_reports"],\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_reads_")}\n'
    )
    return cfg + ac.ACCEPT_CASES_SRC + _EXTRA_CASES + fl.FUZZ_LIB


# This sweep is registered as 3 scenarios (this one and ``bl_mcp_reads_survive_save_and_reload_part2`` to
# ``_part3``). Each runs every 3-th case of the sweep from its own position
# (``_fuzz_lib.shard``), so together they run every case once, each with the
# checks of the whole.
SHARD = (0, 3)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    return fl.with_shard(_build_driver(ctx), shard)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 1200.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
