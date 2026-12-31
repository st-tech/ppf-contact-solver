# File: scenarios/bl_tailor_mode_yields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tailor mode, the MCP stitch and fasten tools, and the first use of Fasten do
# their long work in slices, as the Tailor buttons do. The helpers are those of
# ``bl_tailor_buttons_yield``: each stage is held up for longer than a slice, and
# the timer beats at its start are noted.
#
# Subtests:
#   A. mode_reads_in_slices: entering the mode, with the pieces of one blocking read.
#   B. mode_finds_in_slices: F, with the seams a blocking search finds, and those shown
#      before in the view until then.
#   C. esc_ends_the_search_only: the mode goes on and shows what it showed.
#   D. a_failed_search_leaves_the_mode_open, and it is said.
#   E. mode_sews_in_slices: Enter, with the seams of a blocking call and one undo step.
#   F. an_undo_ends_the_search: the mode goes on, on the scene as it is then.
#   G. esc_while_reading_leaves_the_mode, and an_empty_scene_does.
#   H. tools_yield: topstitch, bar_tack, buttonhole and fasten, with the reply and scene
#      of the same handler called at once.
#   I. fasten_makes_its_nodes_in_slices: before the pointer moves, and Esc leaves none.
#   J. simulate_the_only_fastened_object: its node group goes with it, without an error.

from __future__ import annotations

from . import _runner as r
from . import bl_tailor_buttons_yield as base

NEEDS_BLENDER = True
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)

_MORE = r"""
from types import SimpleNamespace as NS

tm = mod("ui.dynamics.tailor_mode")
task_system = mod("mcp.task_system")
integration = mod("mcp.integration")


def live():
    return tm._live["session"]


def settle(limit=30.0):
    deadline = time.monotonic() + limit
    while stepped.running_label() or live() is not None and live().working:
        if time.monotonic() > deadline:
            raise RuntimeError("a run did not end: " + str(stepped.running_label()))
        yield 0.002


def press_key(name, *stages):
    region = next(x for x in tm._live["area"].regions if x.type == "WINDOW")
    event = NS(type=name, value="PRESS", mouse_x=region.x + region.width // 2, mouse_y=region.y + region.height // 2,
               ctrl=False, shift=False, alt=False, oskey=False, ascii="", mouse_region_x=0, mouse_region_y=0)

    def press(_how):
        if stages:
            held(*stages)               # here, so that the mode's own timer meets none before
        return [op.modal(bpy.context, event) for op in modals() if op.bl_idname == "OBJECT_OT_tailor_mode"]
    return press


def stop_run():
    window = bpy.context.window_manager.windows[0]
    with override():
        for op in window.modal_operators:
            if op is not None and op.bl_idname == "PPF_OT_tool_steps":
                op.modal(bpy.context, NS(type="ESC", value="PRESS"))


def esc_through(kind):
    # Esc as the next event of the window: only what the window itself calls ends a modal operator.
    real = kind.modal
    kind.modal = lambda self, context, _event: real(self, context, NS(type="ESC", value="PRESS", ascii=""))
    try:
        yield from until_done()
    finally:
        kind.modal = real


def leave():
    if modals():
        live().clear()
        live().suggestions = []
        yield from esc_through(tm.OBJECT_OT_TailorMode)


def enter():
    yield from leave()
    with override():
        bpy.ops.ed.undo_push(message="rig: before the mode")
    returned = yield from start(lambda how: ops.tailor_mode(how))
    yield from settle()
    return returned


def held(*stages):
    restore()
    del seen[:]
    for owner, name in stages:
        hold(owner, name)


def spread(count):
    at = [b for _n, b in seen]
    return len(at) == count and all(a < b for a, b in zip(at, at[1:]))


def ghosts(session):
    return [(g["object_a"], list(g["vertices_a"]), g["object_b"], list(g["vertices_b"]), g["keep"],
             np.round(g["segments"], 6).tolist()) for g in session.suggestions]


def nearest(piece, face):
    # The edge from the face's first corner to its second.
    a, b = (piece.pos[v] for v in piece.polys[face][:2])
    return piece.edge_at(face, (a + b) / 2)


def read(session):
    return {n: (p.pos.tolist(), p.edges.tolist(), [list(f) for f in p.polys], p.outline.tolist(),
                [nearest(p, k) for k in range(len(p.polys))])
            for n, p in session.pieces.items()}


def pairs():
    return [(p.object_a, p.object_b, [(s["a"], s["b"]) for s in seams.read_seams(p)])
            for p in groups.get_addon_data(scene()).state.merge_pairs]


def the_mode(told):
    find = ((suggest, "_score"), (seams, "_through_body"), (tm, "dashes"))

    garment(False)
    whole = read(tm.TailorSession(scene()))
    held((seams, "_piece_arrays"), (tm.TailorSession, "_sync_steps"))
    returned = yield from enter()
    told["A_mode_reads_in_slices"] = (
        returned == {"RUNNING_MODAL"} and spread(2) and live() is not None and read(live()) == whole and len(whole) == 3,
        [str(returned), list(seen), sorted(whole)])
    restore()

    blocking = tm.TailorSession(scene())
    blocking.find_suggestions()
    held(*find)
    during = []
    yield from start(press_key("F"))
    while live().working:
        during.append(len(live().suggestions))
        yield 0.002
    first = ghosts(live())
    told["B_mode_finds_in_slices"] = (
        spread(3) and bool(first) and first == ghosts(blocking) and bool(during) and not any(during),
        [list(seen), len(first), during[:3]])

    held(*find)
    yield from start(press_key("F"))
    under_way = live().working
    stop_run()
    yield from settle()
    told["C_esc_ends_the_search_only"] = (
        under_way and live() is not None and len(modals()) == 1 and ghosts(live()) == first
        and "canceled" in live().message, [under_way, live().message])

    held(*find)
    failing[0] = "_through_body"
    yield from start(press_key("F"))
    yield from settle()
    restore()
    told["D_a_failed_search_leaves_the_mode_open"] = (
        live() is not None and not live().working and len(modals()) == 1 and ghosts(live()) == first
        and not stepped.running_label(), [list(seen), live().message])

    # -- sew
    with override():
        bpy.ops.ed.undo_push(message="rig: before the sewing")
    real, stages = seams.add_seam, []

    def slow(*args, **kwargs):
        stages.append(beats[0])
        time.sleep(STAGE_SECONDS)
        return real(*args, **kwargs)
    seams.add_seam = slow
    yield from start(press_key("RET"))
    yield from settle()
    seams.add_seam = real
    sewn, shown = pairs(), len(live().committed)
    yield 0.05
    with override():
        bpy.ops.ed.undo()
    yield 0.7
    undone = pairs()
    yield from leave()
    garment(False)
    blocking = tm.TailorSession(scene())
    blocking.find_suggestions()
    blocking.sew_kept()
    told["E_mode_sews_in_slices"] = (
        len(stages) == len(first) > 1 and len(set(stages)) == len(stages) and bool(sewn) and sewn == pairs() and shown == len(blocking.committed)
        and not undone, [stages, sewn, pairs(), undone, shown])

    garment(False)
    yield from enter()
    held(*find)
    yield from start(press_key("F"))
    under_way = live().working
    with override():
        bpy.ops.ed.undo_push(message="rig: during")
        bpy.ops.ed.undo()
    yield from settle()
    restore()
    yield 0.7
    yield from start(press_key("F"))
    yield from settle()
    told["F_an_undo_ends_the_search"] = (
        under_way and live() is not None and len(modals()) == 1 and ghosts(live()) == first,
        [under_way, [[k for k in range(6) if a[k] != b[k]] for a, b in zip(ghosts(live()), first)]])
    yield from leave()

    garment(False)
    held((seams, "_piece_arrays"), (tm.TailorSession, "_sync_steps"))
    returned = yield from start(lambda how: ops.tailor_mode(how))
    under_way = live() is not None and live().working
    stop_run()
    yield from settle()
    yield 0.7
    restore()
    stopped = live() is None and not modals()
    clear()
    try:
        with override():
            empty = ops.tailor_mode("INVOKE_DEFAULT")
    except RuntimeError as error:
        empty = str(error)
    told["G_esc_while_reading_leaves_the_mode"] = (
        under_way and stopped and live() is None and not modals() and "No Shell pieces" in str(empty),
        [str(returned), under_way, stopped, str(live()), [o.bl_idname for o in modals()], str(empty)])


def answer(task, limit=30.0):
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        with override():
            task_system.process_mcp_tasks(deferrable=True)
        found, reply = task_system.try_get_mcp_result(task)
        if found:
            return reply
        yield 0.002
    raise RuntimeError("a tool was not answered")


def fastenable():
    garment()
    bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.25, 0.5, 0.2))
    bpy.context.object.name = "Button"


def the_tools(told):
    a, b = [3.1, 0.3], [3.1, 0.31]
    tools = [
        ("topstitch", garment, {"piece": "Free", "path": [[3.1, 0.1], [3.1, 0.9]]}, ((fasten, "_triangle_corners_now"), (stitch, "topstitch"))),
        ("bar_tack", garment, {"piece": "Free", "a": a, "b": b}, ((fasten, "_triangle_corners_now"), (stitch, "bar_tack"))),
        ("buttonhole", garment, {"piece": "Free", "a": a, "b": b}, ((fasten, "_triangle_corners_now"), (stitch, "buttonhole"))),
        ("fasten", fastenable, {"object_name": "Button", "piece": "A", "at": [0.25, 0.5]},
         ((fasten, "_triangle_corners_now"), (fasten, "fasten"))),
    ]
    out = {}
    for name, build, args, stages in tools:
        build()
        with override():
            at_once = integration.get_integrated_handlers()[name](dict(args))
        after = state()
        build()
        before = state()
        yield 0.01
        held(*stages)
        reply = yield from answer(task_system.post_mcp_task(name, dict(args)))
        restore()
        now = state()
        out[name] = (reply == at_once and reply["status"] == "success" and spread(len(stages)) and not changed(now, after)
                     and bool(changed(now, before))) or [str(reply), str(at_once), list(seen), changed(now, after)]
        # A refusal reads as before, and leaves nothing.
        build()
        before = state()
        wrong = {**args, **({"path": [[40, 40], [40, 41]]} if name == "topstitch" else {"a": [40, 40], "b": [40, 41]} if "a" in args
                          else {"at": [40.0, 40.0]})}
        with override():
            try:
                at_once = integration.get_integrated_handlers()[name](dict(wrong))
            except Exception as error:  # noqa: BLE001
                at_once = {"message": str(error)}
        reply = yield from answer(task_system.post_mcp_task(name, dict(wrong)))
        out[name + "_refused"] = (reply["status"] == "error" and reply["message"] == at_once.get("message")
                                  and not changed(state(), before)) or [str(reply), str(at_once), changed(state(), before)]
    told["H_tools_yield"] = (all(v is True for v in out.values()), out)


def the_nodes(told):
    fastenable()
    select(bpy.data.objects["Button"])
    marked = lambda: [g for g in bpy.data.node_groups if fasten.MARK in g]
    real, parts = fasten._fill_nodes, []

    def slow(n):
        for step in real(n):
            time.sleep(0.02)
            parts.append(beats[0])
            yield step
    fasten._fill_nodes = slow
    returned = yield from start(lambda how: ops.tailor_fasten(how))
    deadline = time.monotonic() + 20.0
    while modals() and modals()[0]._nodes.running and time.monotonic() < deadline:
        yield 0.002
    made = len(marked())
    fasten._fill_nodes = real
    yield from esc_through(fasten.OBJECT_OT_TailorFasten)
    told["I_fasten_makes_its_nodes_in_slices"] = (
        returned == {"RUNNING_MODAL"} and made == 1 and len(parts) >= 3 and len(set(parts)) >= 3
        and not marked() and not modals(), [str(returned), made, len(parts), len(set(parts)), len(marked())])

    buttoned(False)
    returned = yield from start(lambda how: ops.tailor_fasten_simulate(how))
    yield from until_done()
    told["J_simulate_the_only_fastened_object"] = (
        returned in ({"RUNNING_MODAL"}, {"FINISHED"}) and bool(trim.held(bpy.data.objects["Button"])) and not marked(), [str(returned), len(marked())])


def more():
    told = {}
    for part in (the_mode, the_tools, the_nodes):
        try:
            yield from part(told)
        finally:
            for name, (ok, details) in told.items():
                dh.record(name, bool(ok), details)
        restore()
    yield from leave()
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return base.build_driver(ctx, 4, _MORE)


def run(ctx: r.ScenarioContext) -> dict:
    return base.run(ctx)
