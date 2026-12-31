# File: scenarios/bl_nodes_tooltip_writes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Blender walks a tree on every write of a socket's description. A tool that
# makes a graph puts off one translation for all its sockets, not one each
# (which made From Scene of 1000 pins take half a minute), and a tooltip that
# Blender cut at 63 bytes is not written again. Counted, not timed.

from __future__ import annotations

from . import _nodes_lib as n
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_BODY = r"""
tree_mod = mod("nodes.tree")
tips = mod("nodes.tooltips")
deferred = mod("core.deferred")


def made(job):
    '''The timers the tooltips put off while *job* ran.'''
    held, timers = tips.once, []

    def counted(callback):
        timers.append(held(callback))
        return timers[-1]

    tips.once = counted
    try:
        job()
    finally:
        tips.once = held
    return timers


def walks(job):
    '''How often Blender told a tree of an edit while *job* ran.'''
    held, calls = tree_mod.SolverNodeTree.__dict__["update"], []
    tree_mod.SolverNodeTree.update = lambda self: (calls.append(None), held(self))
    try:
        job()
    finally:
        tree_mod.SolverNodeTree.update = held
    return len(calls)


try:
    view = bpy.context.preferences.view
    saved = view.language
    try:
        for language in ("en_US", "ja_JP"):
            view.language = language
            deferred.cancel_all()
            nodes = [node("p%d" % i, "pin", vertex_group="p%d" % i) for i in range(20)]
            queued = made(lambda: graph("Pins " + language, nodes + [node("s", "group")], []))
            # English has nothing to translate, and puts off one all the same.
            record("A_one_translation_is_put_off_" + language, len(queued) == 1, {"queued": len(queued)})
            for run in queued:
                bpy.app.timers.unregister(run)
                run()
            tree = bpy.data.node_groups["Pins " + language]
            held = [s.description for x in tree.nodes for s in x.inputs if s.description]
            again = walks(tips.translate)
            record("B_a_cut_tooltip_is_not_written_again_" + language, bool(held) and again == 0,
                   {"tooltips": len(held), "walks": again})
    finally:
        view.language = saved
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return n.driver(_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return n.verdict(ctx, [f"{name}_{language}" for language in ("en_US", "ja_JP")
                           for name in ("A_one_translation_is_put_off", "B_a_cut_tooltip_is_not_written_again")])
