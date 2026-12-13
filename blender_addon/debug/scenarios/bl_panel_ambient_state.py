# File: scenarios/bl_panel_ambient_state.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# No panel button leaves the artist's ambient state changed beyond what it is
# for.
#
# Every add-on operator that is a panel control (the mirrors of MCP tools are
# swept by bl_mcp_ambient_accepted and bl_mcp_ambient_refusals, and the ones
# that reach the network, the solver, a file dialog or a modal job are left
# out) is pressed once with its default properties, on a fixture whose
# ambient state is rich (see bl_mcp_ambient_accepted: three meshes in one
# Edit Mode session, a cursor off the origin, a subframe, ...). The snapshot's
# ambient paths, the selection, the active object, every object's mode, the
# frame and the clipboards must be as they were, except what the button is
# for (``_PANEL_ALLOWED`` in ``_fuzz_lib.py``). Remove Isolated Vertices and
# Triangulate Faces used to leave the whole Edit Mode session in Object Mode.
#
#   panel_no_panel_ambient, panel_ran
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _fuzz_lib as fl
from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: the driver runs synchronously when there is no event loop.

BACKENDS = ("real",)


def build_driver(ctx: r.ScenarioContext) -> str:
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": None, "out": None, "trim": True, "ambient": "edit", "panel": True,\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_panel_ambient_")}\n'
    )
    return cfg + fl.FUZZ_LIB


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
