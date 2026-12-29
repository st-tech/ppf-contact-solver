# File: scenarios/bl_nodes_sliced.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The node editor's Check, Apply and Graph from Scene work in slices: the event
# loop turns during every stage, and they leave what a script's call leaves.
#
# Each stage is made to take longer than a slice, and the number of timer beats
# at its start is noted.
#
#   A. a_scripted_call_blocks_the_loop: the control, run by EXEC.
#   B. every_stage_yields: the three buttons see beats between stages.
#   C. the_result_is_the_scripted_one: the groups, the record and the graph.
#   D. esc_keeps_and_records_what_it_wrote: an Apply canceled part way keeps
#      its steps and records them, and the next Apply finishes the rest; a
#      canceled Graph from Scene leaves no graph.
#   E. a_confirmation_follows_the_sliced_check: the check that does not end in
#      one slice still asks before it writes.
#
# Headless Blender runs these operators in one call (bl_nodes_editor).

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_scripted_call_blocks_the_loop",
    "B_every_stage_yields",
    "C_the_result_is_the_scripted_one",
    "D_esc_keeps_and_records_what_it_wrote",
    "E_a_confirmation_follows_the_sliced_check",
)

_DRIVER_BODY = r"""
import time

STAGE_SECONDS = 0.1

service = mod("nodes.service")
apply_mod = mod("nodes.apply")
scene_graph = mod("nodes.scene_graph")
editor = mod("nodes.editor")
tree_mod = mod("nodes.tree")
stepped = mod("core.stepped")

beats = [0]
seen = []
patched = []


def beat():
    beats[0] += 1
    return 0.004


shown = []


def note(name):
    seen.append((name, beats[0]))
    shown.extend(op._runner.job.progress for op in modals() if op._runner is not None)
    time.sleep(STAGE_SECONDS)


def patch(owner, attribute):
    real = getattr(owner, attribute)

    def wrapper(*args, **kwargs):
        note(attribute)
        return real(*args, **kwargs)
    setattr(owner, attribute, wrapper)
    patched.append((owner, attribute, real))


def inject():
    del seen[:]
    patch(service, "evaluated")
    patch(apply_mod.Planner, "_object")
    patch(apply_mod.Planner, "_pin")
    patch(scene_graph._Builder, "object_settings")
    patch(scene_graph, "write_graph")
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


def override():
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    region = next(x for x in area.regions if x.type == "WINDOW")
    return bpy.context.temp_override(window=window, area=area, region=region)


def show(name):
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    area.spaces.active.node_tree = tree_mod.find_tree(name)


def modals():
    window = bpy.context.window_manager.windows[0]
    return [op for op in window.modal_operators
            if op is not None and op.bl_idname.startswith("PPF_NODES_OT_")]


# A button runs its operator from the event handling, so a modal does the starting.
clicked = []


class OBJECT_OT_rig_click(bpy.types.Operator):
    bl_idname = "object.rig_click"
    bl_label = "Rig click"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        self._timer = context.window_manager.event_timer_add(0.01, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER" or not clicked:
            return {"PASS_THROUGH"}
        call, returned = clicked.pop()
        try:
            with override():
                returned.append(call("INVOKE_DEFAULT"))
        except Exception as error:  # noqa: BLE001 - the subtests judge it
            returned.append(str(error))
        context.window_manager.event_timer_remove(self._timer)
        return {"FINISHED"}


def start(call):
    returned = []
    clicked.append((call, returned))
    with override():
        bpy.ops.object.rig_click("INVOKE_DEFAULT")
    while not returned:
        yield 0.001
    return returned[0]


def wait(until=lambda: False, limit=60.0):
    deadline = time.monotonic() + limit
    while modals() and not until():
        if time.monotonic() > deadline:
            raise RuntimeError("a run did not end")
        yield 0.001


def press_esc():
    event = type("Event", (), {"type": "ESC", "value": "PRESS"})()
    with override():
        for op in modals():
            op.modal(bpy.context, event)


BUTTONS = {
    "check": lambda how: bpy.ops.ppf_nodes.check(how),
    "apply": lambda how: bpy.ops.ppf_nodes.apply(how),
    "graph_from_scene": lambda how: bpy.ops.ppf_nodes.graph_from_scene(how),
}


def build(name="G"):
    for t in list(tree_mod.trees()):
        bpy.data.node_groups.remove(t)
    for found in list(groups().values()):
        must("delete_group", group_uuid=found["uuid"])
    sheets(3)
    # Nothing a graph of an earlier subtest wrote is left for Apply to ask about.
    held = tree_mod.scene_nodes(bpy.context.scene)
    held.tree, held.record = None, "{}"
    for i in range(3):
        bpy.data.objects["Cloth%d" % i].vertex_groups.new(name="pin").add([0, 1], 1.0, "ADD")
    graph(name, [node("o", "objects", names=["Cloth0", "Cloth1", "Cloth2"]), node("m", "material"),
                 node("g", "group"), node("p", "pin", vertex_group="pin"), node("op", "pin_operation")],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
           ("op.operation", "p.operations"), ("p.pin", "g.pins")])
    show(name)


def scene_state():
    out = {}
    for found in groups().values():
        out[found["name"]] = [members(found), sorted(
            p["vertex_group_identifier"] for p in must("list_pins", group_uuid=found["uuid"])["pins"])]
    return out


def made_graph():
    made = [t for t in tree_mod.trees() if t.name != "G"]
    return [tree_mod.raw_graph(t) for t in made]


def script():
    blocked, yielded, stages, same, scripted, canceled = {}, {}, {}, {}, {}, {}
    figures = {}
    for name, call in BUTTONS.items():
        yield 0.02
        build()
        if name == "graph_from_scene":
            must("apply_node_graph", name="G")
        inject()
        with override():
            call("EXEC_DEFAULT")
        restore()
        counts = [b for _n, b in seen]
        blocked[name] = bool(counts) and len(set(counts)) == 1
        scripted[name] = (scene_state(), made_graph() if name == "graph_from_scene" else None)

        yield 0.02
        build()
        if name == "graph_from_scene":
            must("apply_node_graph", name="G")
        inject()
        del shown[:]
        returned = yield from start(call)
        yield from wait()
        restore()
        counts = [b for _n, b in seen]
        stages[name] = [n for n, _b in seen]
        # The status bar's figure never goes back, and leaves 0 before the end.
        figures[name] = shown == sorted(shown) and bool(shown) and shown[-1] > 0.0
        yielded[name] = (returned == {"RUNNING_MODAL"} and len(seen) >= 2
                         and all(a < b for a, b in zip(counts, counts[1:])) and figures[name])
        yield 0.02
        same[name] = (scene_state(), made_graph() if name == "graph_from_scene" else None) == scripted[name]
        if name != "graph_from_scene":
            same[name + "_changes"] = changes("G") == [] if name == "apply" else True
    record("A_a_scripted_call_blocks_the_loop", all(blocked.values()), blocked)
    record("B_every_stage_yields", all(yielded.values()), {"yielded": yielded, "stages": stages})
    record("C_the_result_is_the_scripted_one", all(same.values()), same)

    # Esc after the second step of an Apply.
    yield 0.02
    build()
    inject()
    returned = yield from start(BUTTONS["apply"])
    yield from wait(lambda: [n for n, _b in seen].count("step") >= 3)
    press_esc()
    restore()
    yield 0.05
    canceled["started"] = returned == {"RUNNING_MODAL"}
    canceled["ended"] = not modals() and not stepped.running_label()
    part = scene_state()
    canceled["part_written"] = part != scripted["apply"][0] and bool(part)
    left = changes("G")
    canceled["left"] = len(left)
    canceled["record_says_what_is_written"] = bool(left) and not any(
        c.startswith("create") for c in left)
    must("apply_node_graph", name="G")
    canceled["next_apply_finishes"] = scene_state() == scripted["apply"][0] and changes("G") == []

    # Esc after the graph of a Graph from Scene is made.
    build()
    must("apply_node_graph", name="G")
    trees_before = len(tree_mod.trees())
    inject()
    yield from start(BUTTONS["graph_from_scene"])
    yield from wait(lambda: "write_graph" in [n for n, _b in seen])
    press_esc()
    restore()
    yield 0.05
    canceled["no_graph_left"] = len(tree_mod.trees()) == trees_before and not modals()
    record("D_esc_keeps_and_records_what_it_wrote",
           all(v for k, v in canceled.items() if k != "left"), canceled)

    # Another graph holds the scene, so Apply asks first.
    build()
    must("apply_node_graph", name="G")
    graph("Other", [node("o", "objects", names=["Cloth0"]), node("g", "group", name="Second")],
          [("o.objects", "g.objects"), ("g.group", "Setup.groups")])
    show("Other")
    asked = []
    real_ask = getattr(editor.NODES_OT_Apply, "_ask", None)

    def ask(self, context, event):
        asked.append(self.shown)
        return {"FINISHED"}
    editor.NODES_OT_Apply._ask = ask
    before = scene_state()
    inject()
    returned = yield from start(BUTTONS["apply"])
    yield from wait()
    deadline = time.monotonic() + 20
    while not asked and time.monotonic() < deadline:
        yield 0.01
    restore()
    if real_ask is None:
        del editor.NODES_OT_Apply._ask
    else:
        editor.NODES_OT_Apply._ask = real_ask
    record("E_a_confirmation_follows_the_sliced_check",
           returned == {"RUNNING_MODAL"} and len(asked) == 1 and bool(asked[0]) and scene_state() == before,
           {"returned": str(returned), "asked": len(asked), "unchanged": scene_state() == before})


# A loaded machine's slow loop turns would lengthen the slices past a stage.
stepped.SLOW_BUDGET = stepped.MAX_BUDGET
bpy.app.timers.register(beat, persistent=True)
bpy.utils.register_class(OBJECT_OT_rig_click)
steps = script()


def DEFERRED():
    try:
        return next(steps)
    except StopIteration:
        pass
    except Exception as exc:
        failed(exc)
    restore()
    bpy.utils.unregister_class(OBJECT_OT_rig_click)
    bpy.app.timers.unregister(beat)
    return None
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
