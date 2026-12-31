# File: scenarios/bl_tailor_look_work.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How much work a new look of a finished view is, counted, not timed. No solve is needed.
#
#   A. an_unchanged_look_writes_nothing: a socket written with what it holds has Blender
#      evaluate the whole view again.
#   B. no_tree_is_large: every node and link added to a tree costs time that grows with it,
#      so what joins the pieces is in groups of its own.
#   C. a_width_measures_nothing_again: how far each point is from a turned edge stays when
#      only its width or its layers change, and is measured once for both that ask for it.
#      The values are those of a view made afresh.
#   D. pieces_are_hidden_before_the_fibers: a fuzzy view made again is evaluated for its
#      fibers. A piece written after that has it evaluated a second time.

from __future__ import annotations

from . import _finished_lib as fl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
try:
    core, turning = mod("core.finished"), mod("mesh_ops.turn_edge_ops")
    seams.add_seam(scene, a, col_a(4), b, col_b(0), name="ab")
    seams.add_seam(scene, b, col_b(4), c, col_c(0), name="bc")
    ops.add_finished_view(scene)
    view = ops.finished_view(scene)
    look = view.ppf_finished
    red = bpy.data.materials.new("Red")
    look.thickness, look.lining, look.edge, look.wear, look.stitch_dents = 0.004, red, red, 0.5, 0.3
    turning.turn(scene, a, [col_a(0)], width=0.02)

    # ----- A --------------------------------------------------------
    updated = []

    def noted(_scene, depsgraph):
        updated.append(sorted({u.id.name for u in depsgraph.updates if u.is_updated_geometry or isinstance(u.id, bpy.types.NodeTree)}))

    bpy.context.view_layer.update()
    bpy.app.handlers.depsgraph_update_post.append(noted)
    ops.update_look(scene)
    bpy.context.view_layer.update()
    same = [names for names in updated if names]
    updated.clear()
    look.thickness = 0.005
    bpy.context.view_layer.update()
    other = [names for names in updated if names]
    mcp_check(result, "A_an_unchanged_look_writes_nothing", not same and len(other) == 1, {"same": same, "other": other})

    # ----- B --------------------------------------------------------
    sizes = {g.name: len(g.nodes) for g in bpy.data.node_groups if g.name.startswith("Finished View")}
    sew = view.modifiers["Sew"].node_group
    pieces = len(ops._pieces_of(view))
    top = [n for n in sew.nodes if n.bl_idname != "NodeReroute"]
    mcp_check(result, "B_no_tree_is_large", len(top) <= 8 * pieces + 12, {"pieces": pieces, "top": len(top), "sizes": sizes})

    # ----- C --------------------------------------------------------
    measured, real = [], core._to_lines

    def counted(*args, **kwargs):
        measured.append(len(args[2]))
        return real(*args, **kwargs)

    def kept():
        return {x.name: np.array([v.value for v in x.data]) for x in ops.finished_view(scene).data.attributes
                if x.data_type in ("FLOAT", "INT") and x.name.startswith("ppf_")}

    core._to_lines = counted
    try:
        turning.turn(scene, a, [col_a(0)], width=0.03, layers=3.0)
        wider = list(measured)
        measured.clear()
        got = kept()
        turning.turn(scene, a, [col_a(0)[:5]], width=0.03, layers=3.0)
        shorter = list(measured)
        turning.turn(scene, a, [col_a(0)], width=0.03, layers=3.0)
        ops._made.clear()
        ops.update_look(scene)
        fresh = kept()
    finally:
        core._to_lines = real
    differ = [n for n in fresh if n not in got or not np.array_equal(got[n], fresh[n])]
    mcp_check(result, "C_a_width_measures_nothing_again",
              not wider and len(shorter) <= 1 and not differ and len(got) > 3,
              {"wider": wider, "shorter": shorter, "differ": differ, "kept": sorted(got)})

    # ----- D --------------------------------------------------------
    ops.finished_view(scene).ppf_finished.fuzz = 0.001
    bpy.context.view_layer.update()
    bpy.app.handlers.depsgraph_update_post.remove(noted)

    def ways():
        return [o.instance_type for o in ops._pieces_of(ops.finished_view(scene))]

    at_look, real_look = [], ops.update_look

    def looked(*args, **kwargs):
        at_look.append(ways())
        return real_look(*args, **kwargs)

    ops.update_look = looked
    try:
        ops.add_finished_view(scene)
    finally:
        ops.update_look = real_look
    bpy.context.view_layer.update()
    mcp_check(result, "D_pieces_are_hidden_before_the_fibers", at_look == [ways()], {"at": at_look, "after": ways()})
except Exception:
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + fl.FINISHED_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
