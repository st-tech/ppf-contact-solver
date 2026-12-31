# File: scenarios/bl_tailor_finished_view_remade.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What making a finished view again costs: the view it replaces is not built once
# more for the pieces it gives back, and the distances to the seams and the edges
# are measured once for the same cloth and seams. No solve is needed.
#
#   A. old_view_is_not_built_again: while the view is replaced, the one there was
#      shows no built garment, and a refused press leaves it as it was.
#   B. measured_once: a second press measures nothing and makes the same view.
#   C. measured_anew: a moved point, a fold line and a new seam are each measured
#      again, and give what a first press gives. A renamed piece keeps the measure.

from __future__ import annotations

from . import _finished_lib as fl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
try:
    finished = mod("core.finished")
    fold_lines = mod("core.fold_lines")
    measured, built = [0], []
    real_lines, real_check = finished._to_lines, ops._has_other_points

    def counted(*args, **kwargs):
        measured[0] += 1
        return real_lines(*args, **kwargs)

    def watched(piece):
        view = ops.finished_view(scene)
        if view is not None:
            got = view.evaluated_get(bpy.context.evaluated_depsgraph_get())
            built.append(len(got.data.vertices) != len(view.data.vertices))
        return real_check(piece)

    finished._to_lines, ops._has_other_points = counted, watched

    def press():
        measured[0] = 0
        ops.add_finished_view(scene)
        view = ops.finished_view(scene)
        held = {}
        for a in view.data.attributes:
            if a.name.startswith("ppf_"):
                key = "vector" if "Vector" in type(a.data[0]).__name__ else "value"
                values = np.empty(len(a.data) * (len(getattr(a.data[0], key)) if key == "vector" else 1))
                a.data.foreach_get(key, values)
                held[a.name] = values.tolist()
        return measured[0], held

    def shown():
        return [m.show_viewport for m in ops.finished_view(scene).modifiers]

    def anew():
        ops._made.clear()
        return press()

    seams.add_seam(scene, a, col_a(4), b, col_b(0), name="ab")
    first_calls, first = press()
    before = shown()

    # ----- A --------------------------------------------------------
    # Only a piece with a modifier that could add points is looked at.
    maybe = a.modifiers.new("Own Weld", "WELD")
    maybe.merge_threshold = 1e-7
    built.clear()
    again_calls, again = press()
    in_use = list(built)
    after = shown()
    a.modifiers.remove(maybe)
    more = b.modifiers.new("Own Array", "ARRAY")
    said = refuses(lambda: ops.add_finished_view(scene))
    refused = shown()
    b.modifiers.remove(more)
    mcp_check(result, "A_old_view_is_not_built_again",
              len(in_use) > 0 and not any(in_use) and after == before and any(before)
              and "'B'" in said and refused == before,
              {"built": in_use, "before": before, "after": after, "refused": refused, "said": said})

    # ----- B --------------------------------------------------------
    mcp_check(result, "B_measured_once",
              first_calls > 0 and again_calls == 0 and again == first,
              {"first": first_calls, "again": again_calls})

    # ----- C --------------------------------------------------------
    seen, last = {}, first

    def changed(label):
        global last
        calls, got = press()
        fresh = anew()
        seen[label] = [calls > 0, got == fresh[1], got != last]
        last = got

    a.data.vertices[12].co.x -= 0.03
    a.data.update()
    changed("moved")
    fold = a.data.attributes.new(fold_lines.ATTRIBUTE, "FLOAT", "EDGE")
    values = np.zeros(len(a.data.edges), dtype=np.float32)
    inner = [e.index for e in a.data.edges if {v % 5 for v in e.vertices} == {2}]
    values[inner] = 168.0
    fold.data.foreach_set("value", values)
    a.data.update()
    changed("folded")
    seams.add_seam(scene, b, col_b(4), c, col_c(0), name="bc")
    changed("sewn")
    a.name = "Renamed"
    calls, got = press()
    mcp_check(result, "C_measured_anew",
              all(all(row) for row in seen.values()) and calls == 0 and got == last,
              {"seen": seen, "renamed": [calls, got == last]})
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
