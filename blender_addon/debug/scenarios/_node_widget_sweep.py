# File: scenarios/_node_widget_sweep.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The driver of bl_undo_node_widgets and bl_load_node_widgets. A second Blender
# with --enable-event-simulate shows a graph of many kinds of node, with a map
# drawn, a collider shown, Auto Apply on and an action running, then moves the
# mouse down every node and presses a key at each stop: undo, redo and undo, or
# a file load. Each event is real, so the widget under the mouse is the active
# button while the step frees what it points at (public issue #182).

from __future__ import annotations

from . import _driver_lib as dl

_DRIVER_BODY = r"""
import json
import os
import subprocess
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

CHILD = r'''
import importlib, json, sys, traceback
import addon_utils, bpy

OUT, PKG, MODE = sys.argv[-3:]
BLEND = OUT + ".blend"
seen = {"stops": 0, "undone": 0, "loads": 0, "late": 0, "action": []}


def save():
    with open(OUT, "w") as f:
        json.dump(seen, f)


def mod(name):
    return importlib.import_module(PKG + "." + name)


def window():
    return bpy.context.window_manager.windows[0]


def editor():
    return next(a for a in window().screen.areas if a.type == "NODE_EDITOR")


def view():
    return next(r for r in editor().regions if r.type == "WINDOW")


def graph():
    return bpy.data.node_groups["G"]


def of_type(type_id):
    return next(n for n in graph().nodes if n.type_id == type_id)


def keys():
    return next(s for s in of_type("keyframes").inputs if s.identifier == "keys")


def move(x, y):
    window().event_simulate("MOUSEMOVE", "NOTHING", x=x, y=y)


def press(key, x, y, **held):
    window().event_simulate(key, "PRESS", x=x, y=y, **held)
    window().event_simulate(key, "RELEASE", x=x, y=y, **held)


@bpy.app.handlers.persistent
def loaded(*_):
    seen["loads"] += 1


def build():
    tree_module = mod("nodes.tree")
    bpy.ops.mesh.primitive_grid_add(location=(4, 0, 0))
    cloth = bpy.context.object
    cloth.name = "cloth"
    group = cloth.vertex_groups.new(name="w")
    for v in cloth.data.vertices:
        group.add([v.index], (v.index % 7 + 1) / 8, "REPLACE")
    area = max(window().screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_module.TREE_ID
    tree = bpy.data.node_groups.new("G", tree_module.TREE_ID)
    area.spaces.active.node_tree = tree

    def add(type_id, x, y, **props):
        node = tree.nodes.new(tree_module.NODE_PREFIX + type_id)
        node.location = (x, y)
        for name, value in props.items():
            setattr(node, "p_" + name, value)
        return node

    objects = add("objects", -600, 300)
    mod("nodes.pickers").add_objects(objects, [cloth])
    material = add("material", -350, 300)
    for spec in material.addable()[:4]:
        mod("nodes.editor").add_setting(material, spec.name)
    weights = add("vertex_attribute", -600, 0)
    tree_module.set_socket_value(weights.inputs["name"], "w")
    add("pin", -350, -50)
    add("pin_operation", -600, -200)
    add("wall", -100, 300)
    add("keyframes", -100, -50)
    add("expression", 150, 300, expression="a + b")
    dynamics = add("group", 150, 0)
    wait = add("wait_action", 400, 300, until="SECONDS")
    tree_module.set_socket_value(wait.inputs["seconds"], 3600.0)
    output = add("output", 400, 0)
    tree.links.new(objects.outputs[0], dynamics.inputs["objects"])
    tree.links.new(material.outputs[0], dynamics.inputs["material"])
    tree.links.new(dynamics.outputs[0], output.inputs["groups"])
    tree.links.new(wait.outputs[0], output.inputs["actions"])
    mapped = next(s for s in material.inputs if s.display_shape == "DIAMOND")
    tree.links.new(weights.outputs[0], mapped)
    return mapped.identifier


def stops():
    # Down the middle of every node, and down the buttons at its right.
    region = view()
    scale = bpy.context.preferences.system.ui_scale
    found = []
    for node in graph().nodes:
        x, y = node.location_absolute.x * scale, node.location_absolute.y * scale
        left, top = region.view2d.view_to_region(x, y, clip=False)
        right, foot = region.view2d.view_to_region(
            x + node.dimensions.x, y - node.dimensions.y, clip=False)
        for share in (0.5, 0.93):
            py = top - 6
            while py > foot:
                px = int(left + (right - left) * share)
                if 0 < px < region.width and 0 < py < region.height:
                    found.append((region.x + px, region.y + py))
                py -= 14
    return found


def wait_for(done, ticks=None):
    # A busy machine handles a key several ticks after it is sent, so wait for
    # what the key does. The wait shrinks once keys keep doing nothing, so a
    # broken run still ends inside its time limit. A wait given its own number
    # of ticks is one that may rightly run out, and is not counted.
    for _ in range(ticks or (40 if seen["late"] < 5 else 2)):
        yield
        if done():
            return
    if ticks is None:
        seen["late"] += 1


def steps():
    addon_utils.enable(PKG)
    yield
    mapped = build()
    for _ in range(3):
        yield
    with bpy.context.temp_override(window=window(), area=editor(), region=view()):
        bpy.ops.node.view_all()
    for _ in range(3):
        yield
    mod("nodes.service").apply(graph())
    graph().auto_apply = True
    bpy.ops.wm.save_as_mainfile(filepath=BLEND)
    bpy.app.handlers.load_post.append(loaded)
    if MODE == "load":
        bpy.context.preferences.view.use_save_prompt = False
        keymap = bpy.context.window_manager.keyconfigs.addon.keymaps.new(name="Window", space_type="EMPTY")
        opened = keymap.keymap_items.new("wm.open_mainfile", "F8", "PRESS").properties
        opened.filepath, opened.display_file_selector = BLEND, False
        bpy.context.window_manager.keyconfigs.update()
    with bpy.context.temp_override(window=window()):
        bpy.ops.ed.undo_push(message="base")
    places = stops()
    seen["places"] = len(places)
    undo = {"oskey": True} if sys.platform == "darwin" else {"ctrl": True}
    actions, map_view, collider_view = mod("nodes.actions"), mod("nodes.map_view"), mod("nodes.collider_view")
    for at, (x, y) in enumerate(places):
        # What a load ends is started again, and what an undo keeps stays.
        if not actions.running():
            actions.start(graph())
        if not map_view.shown:
            map_view.show(graph(), mapped)
        if not collider_view.shown:
            collider_view.toggle(graph(), of_type("wall"))
        # A change the step takes back, to values and to sockets.
        material = of_type("material")
        addable = material.addable()
        if addable:
            mod("nodes.editor").add_setting(material, addable[at % len(addable)].name)
        of_type("expression").p_expression = "a + b + c" if at % 2 else "a + b"
        edited = "1: %d, 10: 1" % at
        keys().value = edited
        with bpy.context.temp_override(window=window()):
            bpy.ops.ed.undo_push(message="edit %d" % at)
        yield
        move(x - 3, y)
        yield
        move(x, y)
        yield
        if MODE == "undo":
            press("Z", x, y, **undo)
            yield from wait_for(lambda: keys().value != edited, 20)
            if keys().value == edited:
                # On a busy machine Auto Apply runs before the key arrives, and
                # its own undo step is what the first Ctrl+Z took back.
                press("Z", x, y, **undo)
                yield from wait_for(lambda: keys().value != edited)
            seen["undone"] += keys().value != edited
            press("Z", x, y, shift=True, **undo)
            yield from wait_for(lambda: keys().value == edited)
            press("Z", x, y, **undo)
            yield from wait_for(lambda: keys().value != edited)
        else:
            before = seen["loads"]
            press("F8", x, y)
            yield from wait_for(lambda: seen["loads"] > before)
        yield
        yield
        seen["stops"] += 1
        seen["action"].append(actions.status()["state"])
        if at % 20 == 0:
            save()
    seen["action"] = sorted(set(seen["action"]))


# The splash screen would take the events meant for the nodes.
bpy.context.preferences.view.show_splash = False
run = steps()


def tick():
    try:
        next(run)
        return 0.05
    except StopIteration:
        pass
    except Exception:
        seen["error"] = traceback.format_exc()
    save()
    bpy.ops.wm.quit_blender()


bpy.app.timers.register(tick, first_interval=1.0, persistent=True)
'''

try:
    dh = DriverHelpers(pkg, result)
    with tempfile.TemporaryDirectory() as folder:
        script, out = os.path.join(folder, "child.py"), os.path.join(folder, "seen.json")
        with open(script, "w") as f:
            f.write(CHILD)
        done = subprocess.run(
            [bpy.app.binary_path, "--factory-startup", *EVENT_WINDOW, "--window-geometry", "0", "0",
             "1600", "1000", "--python", script, "--", out, pkg, MODE], capture_output=True, text=True, timeout=600)
        seen = json.load(open(out)) if os.path.exists(out) else {}
        seen["exit"] = done.returncode
        if done.returncode or "error" in seen:
            seen["output"] = (done.stdout + done.stderr)[-1500:]
    whole = seen.get("exit") == 0 and "error" not in seen and seen.get("stops", 0) == seen.get("places") and \
        seen.get("places", 0) > 100
    dh.record("A_every_stop_leaves_blender_running", whole, seen)
    if MODE == "undo":
        dh.record("B_each_undo_took_the_edit_back", whole and seen["undone"] >= seen["stops"] - 1, seen)
        dh.record("C_the_action_stays_running", whole and seen["action"] == ["RUNNING"], seen)
    else:
        dh.record("B_each_stop_loaded_the_file", whole and seen["loads"] == seen["stops"], seen)
        dh.record("C_a_load_ends_the_action", whole and seen["action"] == ["NONE"], seen)
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def driver(mode: str) -> str:
    return dl.DRIVER_LIB + f"\nMODE = {mode!r}\n" + _DRIVER_BODY
