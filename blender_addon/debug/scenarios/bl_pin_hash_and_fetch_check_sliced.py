# File: scenarios/bl_pin_hash_and_fetch_check_sliced.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two reads of every pinned vertex leave the interface free: the settle
# timer's refresh of the pins' content hashes after an edit, and the topology
# check of the Fetch All button. Both held it for half a second on 640,000
# pinned vertices.
#
# A sleep is put into each step of them, and a timer numbers the event loop's
# turns: no turn may hold two steps of the hash refresh, nor all the objects of
# the topology check. No server or solver: a stub connection.
#
#   A  the hash refresh takes a turn per slice, and ends on the right hashes
#   B  a mesh edited while it is read: no hash of neither state is ever
#      written, and the last one is of the mesh as edited
#   C  an undo while a mesh is read: the same
#   D  Fetch All checks object by object over several turns, warns of a changed
#      topology, and fetches
#   E  Cancel during the check: nothing is asked of the server
#   F  a check that raises warns, and the fetch goes on
#   G  a fetch refused after the check says why and leaves no keys
#   H  a frame whose cache files are read within the tick's time is applied in
#      that tick: a Fetch All took two ticks, 0.2 s, for every frame
#   I  the MCP tool fetch_animation: the same turns, each mesh asked about
#      once, and the warning in its reply. It asked twice in one go
#   J  the same tool canceled during the check, and refused after it: the call
#      says so, and nothing is fetched
#   K  a status call right after an edit reads no pinned vertex; a call that
#      acts does
#   L  the timeline moved during the check, as the end of the fetch before does:
#      the call fetches all the same

from __future__ import annotations

from . import _driver_lib as dl
from . import _fetch_stub_lib as stub_lib
from . import _runner as r


NEEDS_BLENDER = True

# Turns of the event loop are counted; nothing here is a wall-clock bound.
BACKENDS = ("real",)

NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import tempfile
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

FRAMES, OBJECTS, SIDE = 2, 6, 130


def scenario():
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    registry = imp(".core.uuid_registry")
    mesh_encoder = imp(".core.encoder.mesh")
    outcomes = imp(".ui.dynamics.job_outcomes")
    progress = imp(".core.encode_progress")
    client = imp(".core.client")
    cache_files = imp(".core.cache_files")
    real_budget, real_read = client.PUMP_BUDGET_S, cache_files._read_once
    facade, engine = dh.facade, dh.facade.engine
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")

    def ui():
        return bpy.context.temp_override(window=window, area=area, region=region)

    turns = [0]

    def heart():
        turns[0] += 1
        return 0.001

    bpy.app.timers.register(heart, persistent=True)

    def wait(cond, limit=60.0):
        end = time.monotonic() + limit
        while not cond():
            if time.monotonic() > end:
                raise RuntimeError("timed out waiting")
            yield 0.01

    cloth, objs = pinned_cloth_objects(dh, OBJECTS, subdivisions=3)
    # One mesh of several slices, whose hash the first cases watch.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=SIDE, y_subdivisions=SIDE,
                                    size=0.5, location=(0.0, 2.0, 0.0))
    large = bpy.context.active_object
    large.name = "Large"
    count = len(large.data.vertices)
    large.vertex_groups.new(name="Held").add(list(range(count)), 1.0, "REPLACE")
    cloth.add(large.name)
    cloth.create_pin(large.name, "Held")
    dh.configure_state(project_name="sliced_reads", frame_count=FRAMES + 1)
    dh.save_blend(PROBE_DIR, "sliced_reads.blend")

    def pin():
        uid = registry.get_object_uuid(bpy.data.objects["Large"])
        for group in dh.groups.iterate_object_groups(bpy.context.scene):
            for item in group.pin_vertex_groups:
                if item.object_uuid == uid:
                    return item

    def right():
        return str(real_hash(bpy.data.objects["Large"], "Held"))

    def quiet():
        return not registry._edited_members

    def edit(upto):
        # The first *upto* vertices stay in the group.
        obj = bpy.data.objects["Large"]
        obj.vertex_groups["Held"].remove(list(range(count)))
        if upto:
            obj.vertex_groups["Held"].add(list(range(upto)), 1.0, "REPLACE")
        bpy.context.view_layer.update()

    real_hash = registry.compute_vg_hash
    real_object = registry.get_object_by_uuid
    # The turn of each step that takes the large mesh up.
    steps, in_tick, during = [], [False], [None]

    def slow_object(uid):
        found = real_object(uid)
        if in_tick[0] and found is not None and found.name == "Large":
            steps.append(turns[0])
            time.sleep(0.03)
        return found

    # A tick of the settle timer, told from other callers of the lookup.
    real_refresh = registry.refresh_edited_pin_hashes

    def ticking(fn):
        def run(*args, **kwargs):
            in_tick[0] = True
            try:
                return fn(*args, **kwargs)
            finally:
                in_tick[0] = False
        return run

    advance = getattr(registry, "_advance_hash_pass", None)
    if advance is not None:
        registry._advance_hash_pass = ticking(advance)
    else:
        registry.refresh_edited_pin_hashes = ticking(real_refresh)
    registry.get_object_by_uuid = slow_object

    real_stitch = mesh_encoder.detect_stitch_edges
    real_request = facade.communicator.fetch
    try:
        yield from wait(quiet)
        # A: the slices and the hash they end on.
        del steps[:]
        edit(count // 2)
        written = [pin().vg_hash]
        while not quiet():
            if pin().vg_hash != written[-1]:
                written.append(pin().vg_hash)
            yield 0.0
        dh.record(
            "A_hash_refresh_takes_a_turn_per_slice",
            len(set(steps)) == len(steps) >= 3 and pin().vg_hash == right(),
            {"steps": list(steps), "vertices": count,
             "hash": pin().vg_hash, "want": right()})

        def disturbed(act):
            # *act* once the read is part way; every hash seen meanwhile.
            del steps[:]
            before, seen, acted = pin().vg_hash, set(), False
            edit(count // 3)
            allowed = {before, right()}
            end = time.monotonic() + 20.0
            while (not acted or not quiet()) and time.monotonic() < end:
                if len(steps) >= 2 and not acted:
                    acted = True
                    act()
                    allowed.add(right())
                    allowed.add(pin().vg_hash)
                seen.add(pin().vg_hash)
                yield 0.0
            return {"ok": acted and quiet() and seen <= allowed and pin().vg_hash == right(),
                    "seen": sorted(seen), "allowed": sorted(allowed),
                    "steps": len(steps), "want": right()}

        report = yield from disturbed(lambda: edit(count // 4))
        dh.record("B_edited_while_read", report["ok"], report)

        with ui():
            bpy.ops.ed.undo_push(message="rig: before")
        edit(count // 5)
        with ui():
            bpy.ops.ed.undo_push(message="rig: edited")
        yield from wait(quiet)

        def undo():
            with ui():
                bpy.ops.ed.undo()

        report = yield from disturbed(undo)
        dh.record("C_undone_while_read", report["ok"], report)

        # The Fetch All button.
        objs = [o for o in bpy.data.objects if o.type == "MESH"]
        root = tempfile.mkdtemp(prefix="fetch_session_", dir=PROBE_DIR)
        write_fetch_session(dh, root, objs, FRAMES, False)
        checked, asked = [], []
        fault = {"raise": False, "refuse": False}

        def slow_stitch(mesh):
            checked.append(turns[0])
            time.sleep(0.06)
            if fault["raise"]:
                raise RuntimeError("rig: this mesh cannot be read")
            return real_stitch(mesh)

        def request(context):
            asked.append(turns[0])
            return 0 if fault["refuse"] else real_request(context)

        mesh_encoder.detect_stitch_edges = slow_stitch
        facade.communicator.fetch = request
        state = dh.groups.get_addon_data(bpy.context.scene).state
        state.set_mesh_hash(mesh_encoder.compute_mesh_hash(bpy.context))

        warned = []
        real_write = imp(".models.console").console.write

        def write(text, *args, **kwargs):
            if "[Mesh hash]" in text:
                warned.append(text)
            return real_write(text, *args, **kwargs)

        imp(".models.console").console.write = write

        def press():
            del checked[:], asked[:], warned[:]
            outcomes.last_outcomes.pop(outcomes.FETCH, None)
            connect_fetch_stub(dh, root, FRAMES)
            with ui():
                if window.screen.is_animation_playing:
                    bpy.ops.screen.animation_cancel(restore_frame=False)
                return bpy.ops.solver.fetch_remote_data("INVOKE_DEFAULT")

        def finished():
            return (not progress.is_active() and not dh.com.busy()
                    and not dh.com.applying and not engine.state.busy
                    and not facade.communicator.has_pending_animation_frames()
                    and not facade.runner.commands_pending())

        def ended():
            return finished() and outcomes.FETCH in outcomes.last_outcomes

        def level():
            return (outcomes.last_outcomes.get(outcomes.FETCH) or {}).get("level")

        def seen():
            return {"objects_checked_at": list(checked), "asked": len(asked),
                    "warned": list(warned), "outcome": level(),
                    "error": dh.com.info.error}

        # A vertex more than the last transfer had.
        objs[0].data.vertices.add(1)
        objs[0].data.update()
        objs[0].data.vertices.add(0)
        yield 0.3
        write_fetch_session(dh, root, objs, FRAMES, False)
        press()
        during_click = len(checked)
        yield from wait(ended)
        most = max(map(checked.count, checked))
        dh.record(
            "D_fetch_checks_over_several_turns",
            during_click == 0 and len(checked) == len(objs) and most == 1
            and len(warned) == 1 and len(asked) == 1 and level() == "INFO",
            dict(seen(), during_click=during_click))

        press()
        yield from wait(lambda: len(checked) >= 2)
        progress.request_cancel()
        yield from wait(finished)
        yield 0.3
        dh.record(
            "E_cancel_during_the_check",
            not asked and len(checked) < len(objs) and level() is None
            and not progress.is_active()
            and bpy.ops.solver.fetch_remote_data.poll(), seen())

        fault["raise"] = True
        press()
        yield from wait(ended)
        fault["raise"] = False
        dh.record(
            "F_a_check_that_raises_warns",
            len(warned) == 1 and "cannot be read" in warned[0]
            and len(asked) == 1 and level() == "INFO", seen())

        with ui():
            bpy.ops.solver.clear_animation()
        yield 0.3
        fault["refuse"] = True
        try:
            press()
        except RuntimeError:
            pass  # refused inside the click: the check below fails on it
        yield from wait(lambda: asked and finished())
        yield 0.3
        fault["refuse"] = False
        keyed = [o.name for o in objs if o.data.shape_keys or o.modifiers]
        dh.record(
            "G_refused_after_the_check",
            level() is None and not keyed and not progress.is_active()
            and max(map(checked.count, checked)) == 1
            and progress.last_refusal() != "",
            dict(seen(), keyed=keyed, refusal=progress.last_refusal()))

        # Reads that take a moment, in a budget nothing here can outlast: only
        # a tick that does not wait for them ends early.
        def slow_read(path):
            time.sleep(0.02)
            return real_read(path)

        cache_files._read_once = slow_read
        client.PUMP_BUDGET_S = 20.0
        before = client._apply_resumes
        press()
        yield from wait(ended)
        resumed = client._apply_resumes - before
        dh.record("H_a_frame_takes_one_tick",
                  level() == "INFO" and resumed == 0,
                  dict(seen(), resumed=resumed, frames=FRAMES))

        # The MCP tool, posted as a client's call is.
        client.PUMP_BUDGET_S = real_budget
        cache_files._read_once = real_read
        tasks = imp(".mcp.task_system")

        def post(name):
            del checked[:], asked[:], warned[:]
            outcomes.last_outcomes.pop(outcomes.FETCH, None)
            connect_fetch_stub(dh, root, FRAMES)
            with ui():
                if window.screen.is_animation_playing:
                    bpy.ops.screen.animation_cancel(restore_frame=False)
            return tasks.post_mcp_task(name, {})

        def reply_of(task, reply):
            found, value = tasks.try_get_mcp_result(task)
            if found:
                reply.append(value)
            return found

        replies = []
        task = post("fetch_animation")
        yield from wait(lambda: reply_of(task, replies))
        yield from wait(ended)
        answer = replies.pop()
        dh.record(
            "I_fetch_animation_checks_once_over_turns",
            len(checked) == len(objs) and max(map(checked.count, checked)) == 1
            and answer["status"] == "success"
            and answer["message"] == "Animation fetch initiated"
            and len(answer["warnings"]) == 1 and len(warned) == 1
            and answer["warnings"][0] in warned[0]
            and len(asked) == 1 and level() == "INFO",
            dict(seen(), reply=answer))

        task = post("fetch_animation")
        yield from wait(lambda: len(checked) >= 2 or reply_of(task, replies))
        progress.request_cancel()
        yield from wait(lambda: replies or reply_of(task, replies))
        yield from wait(finished)
        canceled = dict(seen(), reply=replies.pop())
        fault["refuse"] = True
        task = post("fetch_animation")
        yield from wait(lambda: reply_of(task, replies))
        yield from wait(finished)
        fault["refuse"] = False
        refused = dict(seen(), reply=replies.pop())
        dh.record(
            "J_canceled_and_refused_calls_say_so",
            canceled["reply"]["status"] == "error" and not canceled["asked"]
            and "Canceled before the fetch" in canceled["reply"]["message"]
            and refused["reply"]["status"] == "error" and refused["asked"] == 1
            and refused["reply"]["message"].startswith("fetch_animation failed: Error: "),
            {"canceled": canceled, "refused": refused})

        task = post("fetch_animation")
        yield from wait(lambda: len(checked) >= 2 or reply_of(task, replies))
        inside = not replies
        with ui():
            objs[0].location.x += 1.0
            bpy.context.scene.frame_set(bpy.context.scene.frame_current + 1)
        yield from wait(lambda: replies or reply_of(task, replies))
        yield from wait(ended if replies[0]["status"] == "success" else finished)
        with ui():
            if window.screen.is_animation_playing:
                bpy.ops.screen.animation_cancel(restore_frame=False)
        moved = dict(seen(), reply=replies.pop(), inside=inside)
        dh.record(
            "L_a_timeline_moved_during_the_check_is_no_refusal",
            inside and moved["reply"]["status"] == "success"
            and moved["asked"] == 1 and level() == "INFO", moved)

        hashed = []
        real_steps = registry._hash_members_steps

        def hash_steps(uid, *args):
            hashed.append(uid)
            return real_steps(uid, *args)

        registry._hash_members_steps = hash_steps
        rows = {}
        try:
            for name in ("get_fetch_status", "update_remote_status",
                         "set_current_frame"):
                edit(count // 3 + len(rows))
                del hashed[:]
                args = {"frame": 1} if name == "set_current_frame" else {}
                with ui():
                    status = tasks._execute_blender_task(name, args)["status"]
                rows[name] = [status, len(hashed)]
        finally:
            registry._hash_members_steps = real_steps
        dh.record(
            "K_a_status_call_reads_no_pinned_vertex",
            rows == {"get_fetch_status": ["success", 0],
                     "update_remote_status": ["success", 0],
                     "set_current_frame": ["success", 1]}, rows)
    finally:
        client.PUMP_BUDGET_S = real_budget
        cache_files._read_once = real_read
        registry.get_object_by_uuid = real_object
        registry.refresh_edited_pin_hashes = real_refresh
        if advance is not None:
            registry._advance_hash_pass = advance
        mesh_encoder.detect_stitch_edges = real_stitch
        facade.communicator.fetch = real_request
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


_DRIVER_TEMPLATE = dl.DRIVER_LIB + stub_lib.FETCH_STUB_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
