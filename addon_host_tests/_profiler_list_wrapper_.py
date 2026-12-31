# File: addon_host_tests/_profiler_list_wrapper_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The draw profiler (`blender_addon/ui/perf.py`) wraps every list's draw_item.
# A list declares `index` and `flt_flag`, or neither, and the wrapper hands on
# what it declares: one more raised TypeError on every row of the stitch line
# and rest angle map lists while the profiler was on.

from __future__ import annotations

import ast
import time
from pathlib import Path

PERF = Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "perf.py"


def test_every_draw_item_signature_is_called_as_declared():
    tree = ast.parse(PERF.read_text(encoding="utf-8"))
    wrap = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_wrap_draw_item")
    scope = {"time": time, "_record": lambda *a: None, "_mark": lambda wrapper, name, fn: wrapper}
    exec(compile(ast.Module(body=[wrap], type_ignores=[]), str(PERF), "exec"), scope)

    def bare(self, context, layout, data, item, icon, active_data, active_property):
        return 8

    def indexed(self, context, layout, data, item, icon, active_data, active_property, index=0):
        return index

    def flagged(self, context, layout, data, item, icon, active_data, active_property, index=0, flt_flag=0):
        return (index, flt_flag)

    given = ("self", "context", "layout", "data", "item", "icon", "active", "prop", 3, 4)
    for fn, answer in ((bare, 8), (indexed, 3), (flagged, (3, 4))):
        assert scope["_wrap_draw_item"]("list", fn)(*given) == answer
