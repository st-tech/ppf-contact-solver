# File: scenarios/bl_tailor_finished_drag.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A slider of the finished view asks for its look on every step it is dragged. Where
# the cloth has turned edges or allowances, the layers along them are measured over
# every vertex: they are measured again only when what they are made of changes, and
# come out as when measured anew.

from __future__ import annotations

from . import _finished_lib as fl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
try:
    finished = mod("core.finished")
    turn = mod("mesh_ops.turn_edge_ops")
    measured = []
    real_to_lines = finished._to_lines

    def counted(*args, **kwargs):
        measured.append(1)
        return real_to_lines(*args, **kwargs)

    finished._to_lines = counted

    g, col_g = _sheet("G", 5.0, 5.4, 4, 10)
    h, col_h = _sheet("H", 5.402, 5.8, 4, 10)
    assign(g)
    assign(h)
    seams.add_seam(scene, g, col_g(4), h, col_h(0), name="gh")
    pair = state.merge_pairs[0]
    seams.set_active_allowance(pair, kind="open", width=0.015, on="a")
    turn.turn(scene, g, [col_g(0)])
    solver.add_finished_view(["G"])
    view = ops.finished_view(scene)
    step = [0]

    def drag():
        step[0] += 1
        view.ppf_finished.thickness = 0.002 + 0.0001 * step[0]

    def held():
        names = [n for n, _kind in ops._TABLE + ops._TOLD]
        out = []
        for name in names:
            values = np.zeros(len(view.data.vertices), dtype=np.float32)
            data = view.data.attributes[name]
            if data.data_type == "FLOAT":
                data.data.foreach_get("value", values)
            out.append(values)
        return np.stack(out)

    def anew():
        # What is shown, against what measuring everything again gives.
        shown = held()
        getattr(ops, "_made", {}).clear()
        drag()
        return bool(np.array_equal(shown, held()))

    def after(change):
        before = held()
        change()
        del measured[:]
        drag()
        count, changed = len(measured), not np.array_equal(before, held())
        same = anew()
        del measured[:]
        for _ in range(3):
            drag()
        return {"measured": count, "changed": changed, "as_anew": same, "while_dragged": len(measured)}

    def moved():
        g.data.vertices[col_g(2)[5]].co.x += 0.004
        g.data.update()

    def hole():
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(g.data)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[13]], context="FACES_ONLY")
        bm.to_mesh(g.data)
        bm.free()
        g.data.update()

    del measured[:]
    for _ in range(5):
        drag()
    result.setdefault("checks", {})["a_drag_measures_nothing"] = {
        "ok": not measured, "details": {"measured": len(measured)}}
    changes = [("moved_vertex", moved),
               ("turned_width", lambda: turn.turn(scene, g, [col_g(0)], width=0.01)),
               ("turned_other_piece", lambda: turn.turn(scene, h, [col_h(4)], width=0.02, layers=3)),
               ("allowance_width", lambda: seams.set_active_allowance(pair, width=0.008)),
               ("scaled", lambda: (setattr(h.scale, "y", 1.2), bpy.context.view_layer.update()))]
    for name, change in changes:
        got = after(change)
        # A change made through the tools shows the look at once, so the step after it
        # measures nothing; an outside one is measured on that step.
        outside = name in ("moved_vertex", "scaled")
        result["checks"][name] = {
            "ok": got["as_anew"] and not got["while_dragged"] and (bool(got["measured"]) or not outside),
            "details": got}
    hole()
    got = after(lambda: None)
    result["checks"]["new_hole"] = {"ok": got["as_anew"] and not got["while_dragged"], "details": got}
    finished._to_lines = real_to_lines
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + fl.FINISHED_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
