# File: scenarios/bl_resolve_all_setup_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Resolve All Intersections sets up in slices. Its button ran the rigid pass and
# the read of every shell before its modal started (a 60 sphere, 8 cloth scene
# held the interface for 300 ms; the rigid pass alone took 230 ms), so the
# setup is now stepped from the modal, as every stepped operator is.
#
# Each stage of the setup (the rigid pass's collect and relax, and the read of
# each object) is made to take longer than a slice, and the number of timer
# beats at its start is noted. A blocking setup shows the same number at every
# stage.
#
# Subtests:
#   A. a_scripted_call_blocks_the_loop: the control. The same stages, run by
#      EXEC, see no beat between them.
#   B. every_stage_yields: the button's stages see beats between each and the
#      next, the call returns RUNNING_MODAL, and the child process starts.
#   C. the_result_is_the_scripted_one: the objects the rigid pass moved and its
#      report equal what EXEC leaves on the same input.
#   D. esc_keeps_what_was_written: Esc in the rigid pass leaves the objects
#      where they were and CANCELLED; Esc in the read of the shells, after the
#      rigid pass wrote, leaves FINISHED so the write has its undo step.
#   E. a_failure_ends_the_run: a stage that raises ends the run, nothing stays
#      claimed, and the next run starts.
#   F. nothing_else_starts_beside_the_setup: the setup holds the input and the
#      claim (a mesh edit and an MCP edit are refused, and the button greys),
#      and the run that follows leaves the interface free as it always did.
#   G. an_undo_ends_the_setup: an undo under the setup cancels it.
#
# The scripted routes (execute, the MCP tool) are checked by
# bl_resolve_all_intersections and bl_mcp_resolve_report_readback.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): the setup runs
# from a modal there.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

# Longer than the longest slice (core.stepped.MAX_BUDGET).
STAGE_SECONDS = 0.1

dh = DriverHelpers(pkg, result)
mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
io = mod("mesh_ops.intersection_ops")
sio = mod("mesh_ops.shell_intersection_ops")
stepped = mod("core.stepped")
groups = mod("models.groups")
undo_steps = mod("mcp.undo_steps")

beats = [0]


def beat():
    beats[0] += 1
    return 0.004


def override():
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    return bpy.context.temp_override(
        window=window, screen=window.screen, area=area, region=region)


def modals():
    window = bpy.context.window_manager.windows[0]
    return [op for op in window.modal_operators
            if op is not None and op.bl_idname.startswith("OBJECT_OT_")
            and op.bl_idname != "OBJECT_OT_rig_click"]


clicked = []


class OBJECT_OT_rig_click(bpy.types.Operator):
    bl_idname = "object.rig_click"
    bl_label = "Rig click"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        self._timer = context.window_manager.event_timer_add(
            0.01, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER" or not clicked:
            return {"PASS_THROUGH"}
        returned = clicked.pop()
        try:
            with override():
                returned.append(bpy.ops.object.resolve_all_intersections(
                    "INVOKE_DEFAULT", max_iterations=20))
        except Exception as error:  # noqa: BLE001 - the subtests judge it
            returned.append(str(error))
        context.window_manager.event_timer_remove(self._timer)
        return {"FINISHED"}


def start():
    returned = []
    clicked.append(returned)
    with override():
        bpy.ops.object.rig_click("INVOKE_DEFAULT")
    while not returned:
        yield 0.001
    return returned[0]


# ---- stages ---------------------------------------------------------------

seen = []        # (stage name, beats at its start)
failing = [0]    # the number of the stage that raises, counted from 1
patched = []


over = [False]   # the child process has started: the setup is done


def note(name):
    if over[0]:
        return
    seen.append((name, beats[0]))
    time.sleep(STAGE_SECONDS)
    if failing[0] == len(seen):
        raise RuntimeError(f"injected failure in {name}")


def patch(owner, attribute, name=None):
    name = name or attribute
    real = getattr(owner, attribute)

    def wrapper(*args, **kwargs):
        note(name)
        return real(*args, **kwargs)
    setattr(owner, attribute, wrapper)
    patched.append((owner, attribute, real))


def patch_generator(owner, attribute, name=None):
    name = name or attribute
    real = getattr(owner, attribute)

    def wrapper(*args, **kwargs):
        note(name)
        return (yield from real(*args, **kwargs))
    setattr(owner, attribute, wrapper)
    patched.append((owner, attribute, real))


def inject():
    # The rigid pass's relax, and the read of each object of the shell pass.
    patch_generator(io, "resolve_steps", "rigid_relax")
    patch(sio, "_triangles", "read_object")
    real_run = sio.Run

    class Run(real_run):
        def start(self):
            over[0] = True
            return super().start()

    sio.Run = Run
    patched.append((sio, "Run", real_run))


def restore():
    for owner, attribute, real in reversed(patched):
        setattr(owner, attribute, real)
    del patched[:]
    over[0] = False


# ---- the scene ------------------------------------------------------------

def clear():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    sio.clear_last_report()
    with override():
        if bpy.ops.object.delete_all_groups.poll():
            bpy.ops.object.delete_all_groups("EXEC_DEFAULT")


def grid(name, n, location):
    import bmesh as _bmesh
    mesh = bpy.data.meshes.new(name)
    bm = _bmesh.new()
    _bmesh.ops.create_grid(bm, x_segments=n, y_segments=n, size=1.0)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    return obj


def cube(name, location):
    import bmesh as _bmesh
    mesh = bpy.data.meshes.new(name)
    bm = _bmesh.new()
    _bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_group(kind, objects):
    bpy.context.view_layer.update()
    with override():
        bpy.ops.object.create_group()
    root = groups.get_addon_data(bpy.context.scene)
    current = root.state.current_group_uuid
    index = next(i for i in range(32)
                 if getattr(root, f"object_group_{i}").active
                 and getattr(root, f"object_group_{i}").uuid == current)
    getattr(root, f"object_group_{index}").object_type = kind
    for obj in bpy.context.scene.collection.objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    with override():
        bpy.ops.object.add_objects_to_group("EXEC_DEFAULT", group_index=index)


SOLIDS = ("SolidA", "SolidB", "SolidC")


def build():
    clear()
    solids = [cube(n, (0.8 * i, 0.0, 5.0)) for i, n in enumerate(SOLIDS)]
    cloth = [grid("ClothA", 6, (0.0, 0.0, 0.0)), grid("ClothB", 6, (0.0, 0.0, 0.02))]
    make_group("SOLID", solids)
    make_group("SHELL", cloth)
    bpy.context.view_layer.update()


def where():
    return [[round(c, 6) for c in bpy.data.objects[n].matrix_world.translation]
            for n in SOLIDS]


def state():
    report = sio.get_last_report()
    rigid = None if report is None else report["rigid"]
    return [where(), None if rigid is None else
            [rigid["iterations"], sorted(rigid["moved"]), rigid["initial_pairs"]]]


def running():
    return bool(modals())


def esc():
    event = type("Event", (), {"type": "ESC", "value": "PRESS"})()
    with override():
        for op in modals():
            op.modal(bpy.context, event)


def until_done(limit=90.0):
    deadline = time.monotonic() + limit
    while running():
        if time.monotonic() > deadline:
            raise RuntimeError("a run did not end")
        yield 0.01


def released():
    return (not stepped.running_label() and sio.get_busy() is None
            and not running())


def script():
    # A. the control; C. its result.
    yield 0.02
    build()
    start_at = where()
    del seen[:]
    inject()
    with override():
        bpy.ops.object.resolve_all_intersections("EXEC_DEFAULT", max_iterations=20)
    restore()
    counts = [b for _n, b in seen]
    blocked = bool(counts) and len(set(counts)) == 1
    scripted = state()
    dh.record("A_a_scripted_call_blocks_the_loop", blocked and len(seen) >= 3,
              {"stages": [n for n, _b in seen], "beats": counts})

    # B. the button.
    yield 0.02
    build()
    del seen[:]
    inject()
    returned = yield from start()
    holding = {"busy": sio.get_busy() is not None, "claim": bool(stepped.running_label()),
               "mcp": undo_steps.user_operator_running()}
    yield from until_done()
    restore()
    counts = [b for _n, b in seen]
    stalled = [seen[i][0] for i, (a, b) in enumerate(zip(counts, counts[1:])) if a >= b]
    dh.record("B_every_stage_yields",
              returned == {"RUNNING_MODAL"} and len(seen) >= 3 and not stalled
              and released(),
              {"returned": str(returned), "stages": [n for n, _b in seen],
               "beats": counts, "stalled": stalled, "released": released()})
    yield 0.05
    dh.record("C_the_result_is_the_scripted_one", state() == scripted and scripted[0] != start_at
              and sio.get_last_report() is not None,
              {"button": state(), "scripted": scripted, "start": start_at})

    # D. Esc in the rigid pass, then after the rigid pass wrote.
    outcome = {}
    for label, stage in (("rigid", "rigid_relax"), ("read", "read_object")):
        yield 0.02
        build()
        before = where()
        del seen[:]
        inject()
        returned = yield from start()
        deadline = time.monotonic() + 60
        while running() and time.monotonic() < deadline:
            if any(n == stage for n, _b in seen):
                esc()
            yield 0.001
        yield from until_done()
        restore()
        yield 0.02
        moved = where() != before
        outcome[label] = bool(
            returned == {"RUNNING_MODAL"} and released()
            and moved == (label == "read"))
    dh.record("D_esc_keeps_what_was_written", all(outcome.values()), outcome)

    # E. a stage that raises.
    failed = {}
    for label, at in (("rigid", 1), ("read", 3)):
        yield 0.02
        build()
        before = where()
        del seen[:]
        inject()
        failing[0] = at
        returned = yield from start()
        yield from until_done()
        failing[0] = 0
        restore()
        yield 0.02
        # A stage that raises in the first slice raises out of the button's
        # call, as it always did; one in a later slice ends the modal.
        first = label == "rigid"
        failed[label] = bool(
            (("injected" in str(returned)) if first
             else returned == {"RUNNING_MODAL"})
            and released() and (where() != before) == (label == "read"))
    build()
    with override():
        failed["next_run"] = bpy.ops.object.resolve_all_intersections(
            "EXEC_DEFAULT", max_iterations=20) == {"FINISHED"}
    dh.record("E_a_failure_ends_the_run", all(failed.values()), failed)

    # F. beside the setup, and after it.
    yield 0.02
    build()
    with override():
        bpy.ops.ed.undo_push(message="rig: before")
    del seen[:]
    inject()
    yield from start()
    refused = {"running": running(), "busy": sio.get_busy() is not None,
               "claim": bool(stepped.running_label()),
               "mcp": undo_steps.user_operator_running() == "object.resolve_all_intersections",
               "greyed": not bpy.ops.object.resolve_all_intersections.poll()}
    esc()
    yield from until_done()
    restore()
    refused["free_after"] = released() and undo_steps.user_operator_running() is None
    dh.record("F_nothing_else_starts_beside_the_setup", all(refused.values()), refused)

    # F2. the run that follows the setup holds no input.
    yield 0.02
    build()
    del seen[:]
    returned = yield from start()
    deadline = time.monotonic() + 60
    while stepped.running_label() and time.monotonic() < deadline:
        yield 0.01
    during = {"running": running(), "free": undo_steps.user_operator_running() is None,
              "busy": sio.get_busy() is not None}
    yield from until_done()
    dh.record("F2_the_run_after_the_setup_leaves_the_interface_free",
              all(during.values()), during)

    # G. an undo under the setup.
    yield 0.02
    build()
    with override():
        bpy.ops.ed.undo_push(message="rig: before")
    del seen[:]
    inject()
    yield from start()
    undone = {"running": running()}
    yield 0.01
    with override():
        bpy.ops.ed.undo_push(message="rig: during")
        bpy.ops.ed.undo()
    yield from until_done(30.0)
    restore()
    undone["released"] = released()
    dh.record("G_an_undo_ends_the_setup", all(undone.values()), undone)


# A loaded machine's slow loop turns would lengthen the slices past a stage.
stepped.SLOW_BUDGET = stepped.MAX_BUDGET
bpy.app.timers.register(beat, persistent=True)
bpy.utils.register_class(OBJECT_OT_rig_click)
rig_classes = [OBJECT_OT_rig_click]
steps = script()


def DEFERRED():
    try:
        return next(steps)
    except StopIteration:
        pass
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc())
    restore()
    for cls in rig_classes:
        bpy.utils.unregister_class(cls)
    bpy.app.timers.unregister(beat)
    return None
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
