# File: scenarios/bl_mcp_graph_tools_yield.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The interface keeps turning while a tool checks, applies or reads a node
# graph, or lists the examples. On 2000 objects these held Blender for up to
# 5 s in one call. The node editor's buttons already ran the same work in slices.
#
# Every stage is slowed here, and a timer beats meanwhile.
#
#   A. every_stage_yields: the timer beats between each two stages of each tool.
#   B. the_reply_is_the_inline_one: the reply, the scene and the graph are those
#      of a call made directly, and an edit leaves one undo step.
#   C. a_refusal_reads_as_inline: an unknown graph, a taken name, a graph with
#      an error.
#   D. a_cancel_keeps_what_was_written: a client's cancel part way through an
#      Apply keeps and records the steps done, with an undo step, and one of a
#      graph being read from the scene leaves no graph.
#   E. a_failure_reads_as_inline: an exception in a stage gives the reply it
#      gives inline, and an Apply that had written leaves an undo step.
#   F. reads_answer_under_a_button_run: check_node_graph and list_examples are
#      answered while a button's own run is going, as every tool that only
#      reads is.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)
# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True

CHECKS = (
    "A_every_stage_yields", "B_the_reply_is_the_inline_one", "C_a_refusal_reads_as_inline",
    "D_a_cancel_keeps_what_was_written", "E_a_failure_reads_as_inline", "F_reads_answer_under_a_button_run",
)

_DRIVER_BODY = r"""
import re
import time

STAGE_SECONDS = 0.1

service = mod("nodes.service")
apply_mod = mod("nodes.apply")
scene_graph = mod("nodes.scene_graph")
tree_mod = mod("nodes.tree")
stepped = mod("core.stepped")
catalog = mod("core.example_catalog")
tasks = mod("mcp.task_system")

beats = [0]
seen = []
patched = []
pushed = []
broken = [None]


def beat():
    beats[0] += 1
    return 0.004


def note(name):
    seen.append((name, beats[0]))
    time.sleep(STAGE_SECONDS)
    if broken[0] is not None and [n for n, _b in seen].count(broken[0][0]) >= broken[0][1]:
        raise OSError("rig: broke part way")


def patch(owner, attribute, name=None):
    real = getattr(owner, attribute)

    def wrapper(*args, **kwargs):
        note(name or attribute)
        return real(*args, **kwargs)
    setattr(owner, attribute, wrapper)
    patched.append((owner, attribute, real))


def inject():
    del seen[:]
    patch(service, "evaluated")
    patch(apply_mod.Planner, "_object")
    patch(scene_graph._Builder, "object_settings")
    patch(scene_graph, "write_graph")
    patch(catalog, "read_example")
    real_init = apply_mod.Step.__init__

    def init(self, text, run, *args, **kwargs):
        def slow():
            note("step")
            return run()
        real_init(self, text, slow, *args, **kwargs)
    apply_mod.Step.__init__ = init
    patched.append((apply_mod.Step, "__init__", real_init))


def restore():
    for owner, attribute, real in reversed(patched):
        setattr(owner, attribute, real)
    del patched[:]


_record_step = _undo._record_undo_step


def record_step(name):
    pushed.append(name)
    return _record_step(name)


_undo._record_undo_step = record_step


def answer(name, args, at=None, when=lambda: False):
    # The reply, and whether the call was let run to its end.
    task = tasks.post_mcp_task(name, args)
    deadline = time.monotonic() + 60.0
    acted = False
    while True:
        yield 0.002
        done, reply = tasks.try_get_mcp_result(task)
        if done:
            return reply
        if at is not None and not acted and when():
            acted = True
            at(task)
        if acted and not stepped.running_label():
            return None
        if time.monotonic() > deadline:
            raise RuntimeError(name + " was not answered")


def build(applied=False):
    for t in list(tree_mod.trees()):
        bpy.data.node_groups.remove(t)
    for found in list(groups().values()):
        must("delete_group", group_uuid=found["uuid"])
    sheets(3)
    held = tree_mod.scene_nodes(bpy.context.scene)
    held.tree, held.record = None, "{}"
    graph("G", [node("o", "objects", names=["Cloth0", "Cloth1", "Cloth2"]), node("m", "material"),
                node("g", "group"), node("o2", "objects", names=["Floor"]),
                node("g2", "group", {"object_type": "STATIC"})],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
           ("o2.objects", "g2.objects"), ("g2.group", "Setup.groups")])
    if applied:
        must("apply_node_graph", name="G")
    del pushed[:]


def plain(value):
    # Each build makes new identifiers.
    return re.sub(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}", "UUID", json.dumps(value, sort_keys=True))


def state():
    return [{g["name"]: members(g) for g in groups().values()},
            {t.name: tree_mod.raw_graph(t) for t in tree_mod.trees()}, list(pushed)]


CALLS = {
    "check_node_graph": ({"name": "G"}, False, {"evaluated", "_object"}),
    "apply_node_graph": ({"name": "G"}, False, {"evaluated", "_object", "step"}),
    "node_graph_from_scene": ({"name": "Read"}, True, {"object_settings", "write_graph", "evaluated", "_object"}),
    "list_examples": ({}, False, {"read_example"}),
}


def script():
    yielded, same, refused = {}, {}, {}
    for name, (args, applied, stages) in CALLS.items():
        build(applied)
        inject()
        direct = tool(name, **args)
        restore()
        want = plain([direct, state()])
        build(applied)
        inject()
        reply = yield from answer(name, args)
        restore()
        counts = [b for _n, b in seen]
        yielded[name] = {"stages": sorted({n for n, _b in seen}), "count": len(seen),
                         "ok": {n for n, _b in seen} >= stages and len(seen) >= 3
                         and all(a < b for a, b in zip(counts, counts[1:]))}
        same[name] = reply["status"] == "success" and plain([reply, state()]) == want
        same[name + "_steps"] = len(pushed) == (name in ("apply_node_graph", "node_graph_from_scene"))
    record("A_every_stage_yields", all(v["ok"] for v in yielded.values()), yielded)
    record("B_the_reply_is_the_inline_one", all(same.values()), same)

    build(True)
    graph("Bad", [node("o", "objects", names=["Nobody"]), node("g", "group")],
          [("o.objects", "g.objects"), ("g.group", "Setup.groups")])
    del pushed[:]
    for name, args in (("check_node_graph", {"name": "None"}), ("apply_node_graph", {"name": "Bad"}),
                       ("node_graph_from_scene", {"name": "G"}), ("check_node_graph", {"name": "Bad"})):
        reply = yield from answer(name, args)
        refused[name + " " + args["name"]] = [reply == tool(name, **args), str(reply)[:160]]
    record("C_a_refusal_reads_as_inline", all(v[0] for v in refused.values()) and not pushed,
           {"replies": refused, "undo_steps": pushed})

    canceled = {}
    build()
    whole = {"g": ["Cloth0", "Cloth1", "Cloth2"], "g2": ["Floor"]}
    inject()
    reply = yield from answer("apply_node_graph", {"name": "G"}, at=tasks.cancel_mcp_task,
                              when=lambda: [n for n, _b in seen].count("step") >= 3)
    restore()
    yield 0.05
    part = state()[0]
    left = changes("G")
    canceled["dropped"] = reply is None and not stepped.running_label()
    canceled["part_written"] = bool(part) and part != whole
    canceled["one_undo_step"] = pushed == ["apply_node_graph"]
    canceled["recorded"] = bool(left) and not any(c.startswith("create group 'g'") for c in left)
    must("apply_node_graph", name="G")
    canceled["next_apply_finishes"] = changes("G") == [] and state()[0] == whole
    build(True)
    trees = len(tree_mod.trees())
    inject()
    reply = yield from answer("node_graph_from_scene", {"name": "Read"}, at=tasks.cancel_mcp_task,
                              when=lambda: "write_graph" in [n for n, _b in seen])
    restore()
    yield 0.05
    canceled["no_graph_left"] = reply is None and len(tree_mod.trees()) == trees and not pushed
    record("D_a_cancel_keeps_what_was_written", all(canceled.values()),
           {"checks": canceled, "part": part, "left": left})

    failures = {}
    for name, stage, count in (("check_node_graph", "_object", 2), ("apply_node_graph", "step", 3),
                               ("node_graph_from_scene", "write_graph", 1), ("list_examples", "read_example", 2)):
        args, applied, _stages = CALLS[name]
        build(applied)
        inject()
        broken[0] = (stage, count)
        direct = tool(name, **args)
        broken[0] = None
        restore()
        want = plain([direct, state()])
        build(applied)
        inject()
        broken[0] = (stage, count)
        reply = yield from answer(name, args)
        broken[0] = None
        restore()
        failures[name] = [direct["status"] == "error" and "rig: broke part way" in reply["message"]
                          and plain([reply, state()]) == want
                          and len(pushed) == (name == "apply_node_graph"), str(reply)[:160], list(pushed)]
    record("E_a_failure_reads_as_inline", all(v[0] for v in failures.values()), failures)

    build()
    want = {name: plain(tool(name, **CALLS[name][0])) for name in ("check_node_graph", "list_examples")}
    under = {}
    job = stepped.Job("Rig")
    stepped.claim(job)
    try:
        for name in want:
            reply = yield from answer(name, CALLS[name][0])
            under[name] = plain(reply) == want[name]
        refusal = yield from answer("apply_node_graph", {"name": "G"})
        under["an_edit_is_refused"] = refusal["status"] == "error" and "Rig is running" in refusal["message"]
    finally:
        stepped.release(job)
    record("F_reads_answer_under_a_button_run", all(under.values()), under)


# Every delayed piece ends a slice.
stepped.MAX_BUDGET = stepped.SLOW_BUDGET = STAGE_SECONDS / 2
stepped.BUDGET = STAGE_SECONDS / 4
bpy.app.timers.register(beat, persistent=True)
steps = script()


def DEFERRED():
    try:
        return next(steps)
    except StopIteration:
        pass
    except Exception as exc:
        failed(exc)
    restore()
    _undo._record_undo_step = _record_step
    if bpy.app.timers.is_registered(beat):
        bpy.app.timers.unregister(beat)
    return None
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, CHECKS)
