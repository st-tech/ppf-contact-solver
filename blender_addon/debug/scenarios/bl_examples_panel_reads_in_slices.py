# File: scenarios/bl_examples_panel_reads_in_slices.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The first draw of the Examples panel parses no script: a timer parses one a
# tick, and the panel lists them after the last. Parsed in the draw they held
# Blender for more than a second.
#
#   A. first_draw_parses_nothing: the draw says the scripts are being read and
#      leaves a timer, one however often it draws, that a file load keeps.
#   B. one_script_a_tick: a tick parses one script at most, and the last one
#      none.
#   C. list_is_the_whole_catalog: the panel then lists what a plain read of the
#      folder gives.
#   D. asked_in_between_answers_whole: whoever asks for the list before the
#      timer is through gets all of it, and the timer then ends.
#
# The timer is called by hand, so this runs headless as well.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback, types
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    ex = __import__(pkg + ".ui.examples", fromlist=["x"])
    catalog = ex.catalog
    timers = bpy.app.timers

    class Layout:
        def __init__(self):
            self.said = []

        def label(self, text="", **kw):
            self.said.append(text)

        def prop(self, owner, name, **kw):
            self.said.append("prop:" + name)

        def operator(self, name, **kw):
            self.said.append("op:" + name)

        def row(self, **kw):
            return self

        column = box = row

    parsed = []
    real_parse = catalog._parse_example

    def parsing(path, data):
        parsed.append(path)
        return real_parse(path, data)

    catalog._parse_example = parsing

    def forget():
        ex._CATALOG.clear()
        ex._ITEMS.clear()
        ex._LOADED = False
        catalog._parsed.clear()
        parsed.clear()
        if timers.is_registered(ex._read_scripts_tick):
            timers.unregister(ex._read_scripts_tick)

    context = types.SimpleNamespace(
        window_manager=bpy.context.window_manager,
        preferences=bpy.context.preferences,
        region=types.SimpleNamespace(width=300))

    def draw():
        layout = Layout()
        ex.EXAMPLES_PT_Examples.draw(types.SimpleNamespace(layout=layout), context)
        return layout.said

    forget()
    first = draw()
    again = draw()
    waiting = timers.is_registered(ex._read_scripts_tick)
    bpy.ops.wm.read_homefile(use_factory_startup=False, use_empty=True)
    kept = timers.is_registered(ex._read_scripts_tick)
    context.window_manager = bpy.context.window_manager
    dh.record("A_first_draw_parses_nothing",
              parsed == [] and first == again == ["Reading the example scripts..."]
              and waiting and kept,
              {"parsed": len(parsed), "said": first, "waiting": waiting, "kept": kept})

    timers.unregister(ex._read_scripts_tick)
    scripts = len(catalog.script_paths())
    per_tick = []
    more = 0.0
    while more is not None and len(per_tick) < 500:
        before = len(parsed)
        more = ex._read_scripts_tick()
        per_tick.append(len(parsed) - before)
    dh.record("B_one_script_a_tick",
              scripts > 5 and per_tick == [1] * scripts + [0] and more is None,
              {"per_tick": per_tick, "scripts": scripts})

    listed = list(ex._CATALOG)
    shown = draw()
    dh.record("C_list_is_the_whole_catalog",
              listed == catalog.read_catalog() and len(listed) > 5
              and "prop:example" in shown,
              {"listed": len(listed), "shown": shown})

    forget()
    draw()
    ex._read_scripts_tick()
    whole = [e.key for e in ex._load_catalog()]
    parsed.clear()
    ended = ex._read_scripts_tick() is None
    dh.record("D_asked_in_between_answers_whole",
              whole == [e.key for e in listed] and ended and parsed == [],
              {"whole": len(whole), "ended": ended, "parsed": len(parsed)})
    if timers.is_registered(ex._read_scripts_tick):
        timers.unregister(ex._read_scripts_tick)
    catalog._parse_example = real_parse
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
