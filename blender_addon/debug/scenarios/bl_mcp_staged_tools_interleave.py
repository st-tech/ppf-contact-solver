# File: scenarios/bl_mcp_staged_tools_interleave.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What an MCP client, Blender's own history and the add-on's own timers can do
# while a staged tool (transfer_data, run_simulation, update_params,
# resume_simulation, resume_simulation_from) encodes the scene a slice per
# tick. The server is the stub of bl_mcp_staged_tools_yield: nothing is solved.
#
#   A. undo_or_redo_ends_it -- an undo, and an undo then a redo, between two
#      slices end the call with the add-on's own reason and nothing sent; the
#      next call works.
#   B. cancel_at_each_phase -- cancel_mcp_task (notifications/cancelled, a
#      2026-07-28 close and the timeout) and orphan_mcp_task (a dropped legacy
#      connection, no cancellation) while the call is queued behind a staged
#      one, while it encodes and while it is in its last stage. A cancelled
#      call sends nothing and runs nothing; an orphaned one has its whole
#      effect. No result is kept, nothing stays active or pending, and a
#      status read afterwards answers.
#   D. cancel_stops_no_other_encode -- cancelling a queued call, or a call
#      already answered, while the panel's staged operator or another call
#      encodes leaves that encode to its full effect.
#   C. own_timers_do_not_end_it -- the add-on's own tick (facade.tick), a
#      depsgraph evaluation and a status read called between every two
#      slices leave the call to end with its full effect.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from .bl_mcp_staged_tools_yield import STUB

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

# Five shares, one staged tool each (bl_mcp_staged_tools_interleave_part2..5).
SHARD = (0, 5)

_BODY = r"""
got = []


def window():
    return bpy.context.window_manager.windows[0]


def settle(n=6):
    for _ in range(n):
        yield


def answer(task, limit=40.0, at=None, every=None):
    # Tick until *task* is answered. ``at(label, done)`` is called on every
    # tick of an encode and returns True once it has acted (then not again);
    # ``every()`` is called on every tick.
    got.clear()
    start = time.monotonic()
    before = {}
    acted = False
    while True:
        found, reply = task_system.try_get_mcp_result(task)
        if found:
            got.append(reply)
            return
        if progress.is_active():
            label = progress.snapshot()[2]
            before.setdefault(label, parts[0])
            done = parts[0] - before[label]
            if at is not None and not acted:
                acted = bool(at(label, done))
            if every is not None:
                every()
        if time.monotonic() - start > limit:
            result["errors"].append("a call was not answered")
            got.append(None)
            return
        yield


def drained(task, limit=20.0):
    # Until the task is neither queued nor running and no encode is active.
    start = time.monotonic()
    while task_system.mcp_task_pending(task) or progress.is_active():
        if time.monotonic() - start > limit:
            return False
        yield
    return True


def effects():
    return len(sent) + len(ran) + len(resumed)


def labels_of(tool, args):
    # The labels an uninterrupted call goes through, in order.
    prepare(tool)
    seen_labels = []

    def note(label, done):
        if label not in seen_labels:
            seen_labels.append(label)
        return False

    yield from answer(post(tool, args), at=note)
    return seen_labels


def mine(items):
    return [x for j, x in enumerate(items) if j % <<N>> == <<I>>]


def watch_handlers():
    # The handlers a staged run's watch of the scene holds.
    return sum(1 for hs in (bpy.app.handlers.depsgraph_update_post,
                            bpy.app.handlers.save_pre)
               for fn in hs
               if type(getattr(fn, "__self__", None)).__name__ == "SceneWatch")


def script():
    setup_scene()
    yield
    labels = {}
    rows = {}
    for tool, args, stages in mine(TOOLS):
        args = call_args(tool, args)
        labels[tool] = yield from labels_of(tool, args)

    # A. Undo and redo between two slices.
    for how in ("undo", "undo_redo"):
        rows = {}
        for tool, args, stages in mine(TOOLS):
            prepare(tool)
            args = call_args(tool, args)
            with bpy.context.temp_override(window=window()):
                bpy.ops.ed.undo_push(message="rig one")
                bpy.ops.ed.undo_push(message="rig two")

            watched = watch_handlers()

            def move_history(label, done, how=how):
                if done == 0:
                    return False
                with bpy.context.temp_override(window=window()):
                    bpy.ops.ed.undo()
                    if how == "undo_redo":
                        bpy.ops.ed.redo()
                return True

            yield from answer(post(tool, args), at=move_history)
            reply = got[0]
            yield from settle()
            # The undo gave the scene back as another struct.
            globals()["scene"] = bpy.context.scene
            online(stm.Solver.RESUMABLE if tool.startswith("resume")
                   else stm.Solver.READY)
            yield from answer(post("get_remote_status", {}))
            rows[tool] = {"reply": reply, "did": effects(),
                          "active": progress.is_active(),
                          "left_watching": watch_handlers() - watched,
                          "next": (got[0] or {}).get("status")}
        dh.record(
            "A_undo_or_redo_ends_it_" + how,
            all((v["reply"] or {}).get("status") == "error"
                and "An undo or redo was made while preparing" in v["reply"]["message"]
                and v["did"] == 0 and not v["active"] and v["next"] == "success"
                and v["left_watching"] == 0
                for v in rows.values()),
            rows)

    # B. notifications/cancelled and a dropped connection at each phase.
    rows = {}
    for tool, args, stages in mine(TOOLS):
        args = call_args(tool, args)
        last_stage = labels[tool][-1]
        for way, drop in (("cancelled", task_system.cancel_mcp_task),
                          ("dropped", task_system.orphan_mcp_task)):
            # queued: behind a staged call, dropped before it runs.
            prepare(tool)
            blocker = post("transfer_data", {})
            queued = post(tool, args)
            dropped_early = []

            def drop_queued(label, done, queued=queued, drop=drop):
                dropped_early.append(drop(queued))
                return True

            yield from answer(blocker, at=drop_queued)
            blocked = got[0]
            yield from drained(queued)
            rows["%s %s queued" % (tool, way)] = {
                "dropped_early": dropped_early,
                "blocker": (blocked or {}).get("status"),
                "did": effects(), "only_blocker_ran": len(sent) == 1
                and not ran and not resumed, "active": progress.is_active(),
                "pending": task_system.mcp_task_pending(queued)}
            # encoding, and in the last stage.
            for phase in ("preparing", "last_stage"):
                prepare(tool)
                task = post(tool, args)
                acted = []
                started = time.monotonic()
                while task_system.mcp_task_pending(task):
                    if not acted and progress.is_active():
                        label = progress.snapshot()[2]
                        ready = (parts[0] > 0 and label != last_stage
                                 if phase == "preparing" else label == last_stage)
                        if ready:
                            drop(task)
                            acted.append(label)
                    if time.monotonic() - started > 40.0:
                        break
                    yield
                gone = yield from drained(task)
                late = task_system.try_get_mcp_result(task)
                yield from settle()
                online(stm.Solver.RESUMABLE if tool.startswith("resume")
                       else stm.Solver.READY)
                yield from answer(post("get_remote_status", {}))
                rows["%s %s %s" % (tool, way, phase)] = {
                    "acted_at": acted, "drained": gone, "late_result": late[0],
                    "did": effects(), "active": progress.is_active(),
                    "frame": scene.frame_current,
                    "next": (got[0] or {}).get("status")}

    def row_ok(key, v):
        if key.endswith("dropped queued"):
            # A dropped connection is no cancellation: the call still runs.
            return (v["did"] == 2 and not v["active"] and not v["pending"]
                    and v["blocker"] == "success")
        if key.endswith(" queued"):
            return (v["only_blocker_ran"] and v["blocker"] == "success"
                    and not v["active"] and not v["pending"]
                    and (v["dropped_early"] == [True] or "dropped" in key))
        did = 0 if " cancelled " in key else 1
        return (bool(v["acted_at"]) and v["drained"] and not v["late_result"]
                and v["did"] == did and not v["active"]
                and v["frame"] == CURRENT_FRAME and v["next"] == "success")

    dh.record(
        "B_cancel_at_each_phase",
        all(row_ok(k, v) for k, v in rows.items()), rows)

    # D. A cancellation ends the cancelled call's encode and no other.
    rows = {}
    for tool, args, stages in mine(TOOLS):
        args = call_args(tool, args)
        # The panel's own press encodes while a queued MCP call is cancelled,
        # and an answered call is cancelled late.
        prepare("transfer_data")
        done = post("get_remote_status", {})
        yield from drained(done)
        with bpy.context.temp_override(window=window()):
            bpy.ops.solver.transfer("INVOKE_DEFAULT")
        panel_active = progress.is_active()
        queued = post(tool, args)
        never_ran = task_system.cancel_mcp_task(queued)
        task_system.cancel_mcp_task(done)
        started = time.monotonic()
        while progress.is_active() and time.monotonic() - started < 40.0:
            yield
        yield from settle()
        rows[tool + " beside the panel"] = {
            "panel_active": panel_active, "never_ran": never_ran,
            "did": effects(), "ok_did": 1}
        # Another call's encode, while an earlier answered call and a queued
        # one are cancelled.
        prepare(tool)
        task = post(tool, args)
        behind = post("transfer_data", {})

        def cancel_others(label, n, behind=behind, done=done):
            task_system.cancel_mcp_task(behind)
            task_system.cancel_mcp_task(done)
            return True

        yield from answer(task, at=cancel_others)
        yield from drained(behind)
        rows[tool + " beside calls"] = {
            "reply": (got[0] or {}).get("status"), "did": effects(),
            "ok_did": 1, "panel_active": True, "never_ran": True}
    dh.record(
        "D_cancel_stops_no_other_encode",
        all(v["did"] == v["ok_did"] and v["panel_active"] and v["never_ran"]
            and v.get("reply", "success") == "success" for v in rows.values()),
        rows)

    # C. The add-on's own timers and reads between every two slices.
    rows = {}
    for tool, args, stages in mine(TOOLS):
        prepare(tool)
        args = call_args(tool, args)

        def own():
            facade.tick()
            bpy.context.view_layer.update()
            bpy.context.evaluated_depsgraph_get()

        yield from answer(post(tool, args), every=own)
        rows[tool] = {"reply": got[0], "did": effects()}
    dh.record(
        "C_own_timers_do_not_end_it",
        all((v["reply"] or {}).get("status") == "success" and v["did"] == 1
            for v in rows.values()),
        rows)


_steps = script()


def DEFERRED():
    try:
        next(_steps)
        return 0.01
    except StopIteration:
        return None
"""


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    body = _BODY.replace("<<N>>", str(shard[1])).replace("<<I>>", str(shard[0]))
    return dl.DRIVER_LIB + STUB + body


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
