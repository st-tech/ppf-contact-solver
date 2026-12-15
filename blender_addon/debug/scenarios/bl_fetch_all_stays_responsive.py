# File: scenarios/bl_fetch_all_stays_responsive.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The event loop keeps turning while a Fetch All and a Bake All Animation are
# at work, in every stage of them that takes time.
#
# Each stage is slowed by a sleep put into it, and a timer counts the loop's
# turns. A download must see turns while its own sleep runs (it is on the I/O
# worker); the frame apply and the bake, which are on the main thread, must see
# turns between one object's write and the next, and a bake between every other
# step at least. A version that does any of them in one go sees none, and fails. No server or solver: a stub connection.
#
# Cases, for the Fetch All button:
#   completion: map, statistics, frame download, apply, cache read-ahead;
#   cancel: Abort while a frame downloads, and while frames are applied;
#   failure: a frame that cannot be read.
# For Bake All Animation: completion, the Abort button, and a step that raises.
#
# The click of a Fetch All, and the last step of a bake (which removes the
# caches), are single steps and are not sliced; they are not timed here.
#
# Also: with a second timer running, the frame pump applies once per firing of
# its own timer, so the interface is redrawn between two applies.

from __future__ import annotations

from . import _driver_lib as dl
from . import _fetch_stub_lib as stub_lib
from . import _runner as r


NEEDS_BLENDER = True

# Slowed by sleeps that end on a count of loop turns; nothing here is a
# wall-clock bound.
BACKENDS = ("real",)

NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import tempfile
import threading
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

FRAMES, OBJECTS = 3, 3


def scenario():
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    client = imp(".core.client")
    cache_files = imp(".core.cache_files")
    pc2 = imp(".core.pc2")
    animation = imp(".core.animation")
    outcomes = imp(".ui.dynamics.job_outcomes")
    bake = imp(".ui.dynamics.bake_ops")
    facade, engine = dh.facade, dh.facade.engine
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")

    def ui():
        return bpy.context.temp_override(window=window, area=area, region=region)

    cloth, objs = pinned_cloth_objects(dh, OBJECTS)
    dh.save_blend(PROBE_DIR, "fetch_all_responsive.blend")
    dh.configure_state(project_name="fetch_all_responsive",
                       frame_count=FRAMES + 1)
    root = tempfile.mkdtemp(prefix="fetch_session_", dir=PROBE_DIR)
    write_fetch_session(dh, root, objs, FRAMES, True)

    turns = [0]

    def heart():
        turns[0] += 1
        return 0.01

    bpy.app.timers.register(heart, persistent=True)

    # stage -> loop turns seen during each sleep put into it
    seen = {}
    # the turn count at each main-thread write, in order
    writes, steps = [], []
    fault = {"download": None, "delay": True}

    # A stage is slowed by a sleep, and what it must show is turns of the
    # event loop meanwhile. How many turns fit in a sleep is the box's to
    # say: a loaded one gave 0 or 1 in a 0.3 s sleep where an idle one gives
    # 10, with the main thread entirely free. So the sleep ends only once the
    # loop has taken TURNS_WANTED turns (or TURN_WAIT_S has passed), and a
    # stage is counted as yielding when it saw them. A main thread held by
    # the stage takes none, and waits out the bound.
    TURNS_WANTED = 2
    TURN_WAIT_S = 3.0

    def slow(stage, seconds):
        before = turns[0]
        time.sleep(seconds)
        end = time.monotonic() + TURN_WAIT_S
        while turns[0] - before < TURNS_WANTED and time.monotonic() < end:
            time.sleep(0.005)
        seen.setdefault(stage, []).append(turns[0] - before)

    def before_read(name):
        if name == "vert_2.bin" and fault["download"]:
            fault["download"]()
        if name == "map.pickle":
            slow("map", 0.3)
        elif name.startswith("vert_"):
            slow("frame_download", 0.3)
        elif name.startswith("statistics_"):
            slow("statistics", 0.15)

    real_write = client._write_mesh_frame_to_pc2

    def slow_write(*args, **kwargs):
        writes.append(turns[0])
        time.sleep(0.08)
        return real_write(*args, **kwargs)

    real_read = cache_files._read_once

    def slow_read(path):
        slow("read_ahead", 0.3)
        return real_read(path)

    client._write_mesh_frame_to_pc2 = slow_write
    cache_files._read_once = slow_read

    # Another timer in the window, whose events reach the pump too.
    applied_at = []
    real_apply = client.apply_animation
    pumps = []

    def counted_apply(budget_s=None):
        for op in window.modal_operators:
            if op is not None and op.bl_idname == "PPF_OT_frame_pump":
                applied_at.append(op._timer.time_duration)
        return real_apply(budget_s)

    client.apply_animation = counted_apply
    other = bpy.context.window_manager.event_timer_add(0.002, window=window)

    def reset():
        fault["download"] = None
        seen.clear()
        del writes[:]
        with ui():
            if window.screen.is_animation_playing:
                bpy.ops.screen.animation_cancel(restore_frame=False)
            animation.clear_animation_data(bpy.context)
        facade.runner.clear_fetched_frames()
        stub = connect_fetch_stub(dh, root, FRAMES)
        stub.before_read = before_read

    def finished():
        return (not dh.com.busy() and not facade.communicator.applying
                and not facade.communicator.has_pending_animation_frames()
                and not facade.runner.commands_pending())

    def press_fetch():
        with ui():
            return bpy.ops.solver.fetch_remote_data()

    def outcome():
        return dict(outcomes.last_outcomes.get(outcomes.FETCH) or {})

    def whole_caches():
        # Every cache file holds exactly the frames its header counts.
        bad = []
        for obj in objs:
            key = pc2.object_pc2_key_readonly(obj)
            path = pc2.get_pc2_path(key)
            if not os.path.exists(path):
                continue
            frames = pc2.read_pc2_frame_count(path)
            want = pc2.PC2_HEADER_SIZE + frames * len(obj.data.vertices) * 12
            if os.path.getsize(path) != want:
                bad.append((obj.name, os.path.getsize(path), want))
        return bad

    def during(stage):
        # A sleep on the main thread sees no turn at all. One on a worker sees
        # as many as the main thread is free to take, which is none only when
        # it falls inside one of the sleeps put on the main thread.
        counts = seen.get(stage, [])
        return 2 * sum(c > 0 for c in counts) > len(counts)

    def between(marks):
        gaps = [b - a for a, b in zip(marks, marks[1:])]
        return bool(gaps) and min(gaps) >= 1

    def yields_often(marks):
        # A bake takes a step per timer event it is sent, its own timer's or
        # the frame pump's, so two may share a turn; no three do.
        return bool(marks) and max(map(marks.count, marks)) <= 2 < len(marks)

    def wait(cond, limit=60.0):
        end = time.monotonic() + limit
        while not cond():
            if time.monotonic() > end:
                raise RuntimeError("timed out waiting")
            yield 0.02

    try:
        # Completion.
        reset()
        # The new scene is drawn before the click: under a software renderer
        # that first redraw takes long enough to cover a stage's injected delay.
        yield 1.0
        del applied_at[:]
        verdict = press_fetch()
        yield from wait(finished)
        yield 0.5
        stages = ("map", "statistics", "frame_download", "read_ahead")
        report = outcome()
        dh.record(
            "A_fetch_yields_in_every_stage",
            report.get("level") == "INFO" and all(during(s) for s in stages)
            and len(writes) == FRAMES * OBJECTS and between(writes),
            {"verdict": sorted(verdict), "outcome": report,
             "turns_during": {s: seen.get(s) for s in stages},
             "turns_at_writes": writes})
        dh.record(
            "B_pump_applies_once_per_firing",
            len(applied_at) > FRAMES
            and all(a != b for a, b in zip(applied_at, applied_at[1:])),
            {"applies": len(applied_at),
             "doubled": sum(a == b for a, b in zip(applied_at, applied_at[1:]))})

        # Cancel while a frame downloads.
        reset()
        asked = []

        def abort_now():
            asked.append(turns[0])
            facade.communicator.abort()

        fault["download"] = abort_now
        press_fetch()
        yield from wait(lambda: asked and finished())
        yield 0.5
        dh.record(
            "C_abort_during_download",
            during("frame_download") and not writes and not whole_caches()
            and engine.state.activity.name == "IDLE",
            {"writes": len(writes), "bad_caches": whole_caches(),
             "outcome": outcome(), "turns": seen.get("frame_download")})

        # Cancel while frames are applied.
        reset()
        press_fetch()
        yield from wait(lambda: len(writes) >= 2)
        with ui():
            bpy.ops.ssh.abort()
        yield from wait(finished)
        yield 0.5
        written = len(writes)
        dh.record(
            "D_abort_during_apply",
            between(writes) and written < FRAMES * OBJECTS and not whole_caches()
            and engine.state.activity.name == "IDLE"
            and not facade.communicator.applying,
            {"writes": written, "bad_caches": whole_caches(),
             "outcome": outcome()})

        # A frame that cannot be read.
        reset()

        def broken():
            raise RuntimeError("rig: frame 2 cannot be read")

        fault["download"] = broken
        press_fetch()
        yield from wait(finished)
        yield 0.5
        report = outcome()
        dh.record(
            "E_fetch_failure_yields_and_reports",
            report.get("level") == "ERROR" and during("frame_download")
            and engine.state.activity.name == "IDLE" and not whole_caches(),
            {"outcome": report, "turns": seen.get("frame_download"),
             "bad_caches": whole_caches()})

        # Bake All Animation over a fetched solve. Without the second timer: a
        # bake takes one step per timer event, whichever timer sent it.
        bpy.context.window_manager.event_timer_remove(other)
        other = None
        real_step = bake._process_one_frame
        step_fault = {"at": None, "do": None}

        def slow_step(entry):
            steps.append(turns[0])
            time.sleep(0.08)
            if step_fault["at"] == len(steps):
                step_fault["do"]()
            return real_step(entry)

        bake._process_one_frame = slow_step

        def bake_all():
            del steps[:]
            with ui():
                return bpy.ops.solver.bake_all_animation("EXEC_DEFAULT")

        def keys():
            return [len(o.data.shape_keys.key_blocks) if o.data.shape_keys else 0
                    for o in objs]

        def members():
            return len(imp(".models.groups").get_addon_data(
                bpy.context.scene).object_group_0.assigned_objects)

        def raise_step():
            raise RuntimeError("rig: this step raises")

        def abort_step():
            with ui():
                bpy.ops.solver.bake_abort()

        reset()
        press_fetch()
        yield from wait(finished)
        cases = {}
        for case, act in (("abort", abort_step), ("failure", raise_step)):
            step_fault.update(at=3, do=act)
            bake_all()
            yield from wait(lambda: not bake.is_bake_running())
            yield 0.3
            cases[case] = {
                "steps": len(steps), "yields": yields_often(steps), "keys": keys(),
                "turns": list(steps), "members": members(),
                "caches": [pc2.has_mesh_cache(o) for o in objs],
            }
        step_fault.update(at=None, do=None)
        bake_all()
        yield from wait(lambda: not bake.is_bake_running())
        yield 0.3
        cases["completion"] = {
            "steps": len(steps), "yields": yields_often(steps), "keys": keys(),
            "members": members(),
            "caches": [pc2.has_mesh_cache(o) for o in objs],
        }
        bake._process_one_frame = real_step
        undone = all(
            c["yields"] and c["members"] == OBJECTS and all(c["caches"])
            and c["keys"] == [0] * OBJECTS
            for c in (cases["abort"], cases["failure"]))
        done = cases["completion"]
        dh.record(
            "F_bake_yields_between_steps",
            undone and done["yields"] and done["members"] == 0
            and not any(done["caches"]) and min(done["keys"]) > FRAMES,
            cases)
    finally:
        client._write_mesh_frame_to_pc2 = real_write
        client.apply_animation = real_apply
        cache_files._read_once = real_read
        if other is not None:
            bpy.context.window_manager.event_timer_remove(other)
        bpy.app.timers.unregister(heart)
        facade.runner._backend = None
        engine.reset()


try:
    steps_of_scenario = scenario()

    def DEFERRED():
        try:
            return next(steps_of_scenario)
        except StopIteration:
            return None
        except Exception as exc:
            result["errors"].append(f"{type(exc).__name__}: {exc}")
            result["errors"].append(traceback.format_exc())
            return None
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = (
    dl.DRIVER_LIB + stub_lib.FETCH_STUB_LIB + _DRIVER_BODY
)


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
