# File: scenarios/bl_fetch_all_output.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a Fetch All and the steps around it write, and how much work they do to
# write it. No event loop, server or solver: a stub connection, and the frames
# applied by hand, so it runs headless as well
# (``bl_fetch_all_stays_responsive`` watches the same flow under the loop).
#
#   A. fetched_frames_are_the_sessions: every cache holds the session's frames
#      in the object's space.
#   B. click_reads_no_vertex: the click keeps the shape without copying a mesh
#      a vertex at a time (a second of a held interface at 500k vertices).
#   C. captured_shape_is_put_back: the copy Run takes of a mesh is put back bit
#      for bit, also on a mesh that has fewer vertices by then.
#   D. memberships_end_in_one_pass: Bake All Single Frame drops the references
#      to the baked objects once per group, not once per object, and leaves
#      none behind.
#   E. bake_reads_members_once: the running bake's check that its objects are
#      still grouped reads each group's members once.
#   F. timer_events_of_others_are_skipped: a modal works on its own timer's
#      events, and on a timer no event loop serves.

from __future__ import annotations

from . import _driver_lib as dl
from . import _fetch_stub_lib as stub_lib
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import tempfile
import time
import traceback
import types

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    client = imp(".core.client")
    animation = imp(".core.animation")
    pc2 = imp(".core.pc2")
    utils = imp(".core.utils")
    bake = imp(".ui.dynamics.bake_ops")
    group_utils = imp(".ui.dynamics.utils")
    facade, engine, runner = dh.facade, dh.facade.engine, dh.facade.runner

    FRAMES, OBJECTS = 3, 4
    cloth, objs = pinned_cloth_objects(dh, OBJECTS)
    dh.save_blend(PROBE_DIR, "fetch_all_output.blend")
    dh.configure_state(project_name="fetch_all_output", frame_count=FRAMES + 1)
    root = tempfile.mkdtemp(prefix="fetch_session_", dir=PROBE_DIR)
    expected = write_fetch_session(dh, root, objs, FRAMES, True)
    connect_fetch_stub(dh, root, FRAMES)

    # B: the click's own step, with the per-vertex copies counted.
    copied = []
    real_capture = animation._capture_object_geometry
    animation._capture_object_geometry = lambda obj: (
        copied.append(obj.name), real_capture(obj))[1]
    animation.prepare_animation_targets(bpy.context)
    animation._capture_object_geometry = real_capture
    marked = [bool(o.data.get(animation._FRAME_ONE_MARKER)) for o in objs]
    dh.record("B_click_reads_no_vertex", not copied and all(marked),
              {"copied": copied, "marked": marked})

    # A.
    fetch_id = facade.communicator.fetch(bpy.context)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        facade.tick()
        client.apply_animation()
        if (engine.state.completed_fetch == fetch_id
                or (engine.state.error and not dh.com.busy())):
            break
        time.sleep(0.01)
    wrong = []
    for obj in objs:
        uid = obj_uid = imp(".core.uuid_registry").get_object_uuid(obj)
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        for n in range(1, FRAMES + 1):
            frame = pc2.read_pc2_frame(path, n, len(obj.data.vertices))
            if not numpy.allclose(frame, expected[uid][n], atol=1e-6):
                wrong.append((obj.name, n))
    dh.record("A_fetched_frames_are_the_sessions",
              engine.state.completed_fetch == fetch_id and not wrong,
              {"wrong": wrong, "error": engine.state.error})

    # C.
    def coords(obj):
        co = numpy.empty(len(obj.data.vertices) * 3, dtype=numpy.float32)
        obj.data.vertices.foreach_get("co", co)
        return co

    probe = objs[0]
    before = coords(probe)
    snapshot = animation._capture_object_geometry(probe)
    probe.data.vertices.foreach_set("co", before + 1.0)
    animation._restore_object_geometry(probe, snapshot)
    same = numpy.array_equal(coords(probe), before)
    mesh = bpy.data.meshes.new("Fewer")
    mesh.from_pydata([(9, 9, 9), (9, 9, 9)], [], [])
    fewer = bpy.data.objects.new("Fewer", mesh)
    animation._restore_object_geometry(fewer, snapshot)
    prefix = numpy.array_equal(coords(fewer), before[:6])
    dh.record("C_captured_shape_is_put_back", same and prefix,
              {"same": bool(same), "prefix": bool(prefix)})

    # E.
    reads = []

    class Members(list):
        def __iter__(self):
            reads.append(len(self))
            return super().__iter__()

    entries = [{"group_index": 0, "assigned_uuid": str(i), "obj_name": str(i)}
               for i in range(20)]
    fake_group = types.SimpleNamespace(
        active=True,
        assigned_objects=Members(
            types.SimpleNamespace(uuid=str(i)) for i in range(20)))
    groups_mod = imp(".models.groups")
    job_scene = bake.job_scene
    real_data, real_scene = groups_mod.get_addon_data, job_scene.scene_with_uid
    groups_mod.get_addon_data = lambda scene: types.SimpleNamespace(
        object_group_0=fake_group)
    job_scene.scene_with_uid = lambda uid: bpy.context.scene
    bake._bake_job["scene_uid"] = 0
    try:
        stays = bake.left_group_refusal(entries)
        read_once = len(reads)
        leaves = bake.left_group_refusal(
            entries + [{"group_index": 0, "assigned_uuid": "gone",
                        "obj_name": "Gone"}])
    finally:
        groups_mod.get_addon_data = real_data
        job_scene.scene_with_uid = real_scene
    dh.record("E_bake_reads_members_once",
              stays == "" and "Gone" in leaves and read_once == 1,
              {"reads": read_once, "stays": stays, "leaves": leaves})

    # F.
    timer = types.SimpleNamespace(time_duration=1.0, time_step=0.1)
    op = types.SimpleNamespace(_timer=timer)
    taken = [utils.own_timer_event(op), utils.own_timer_event(op)]
    timer.time_duration = 1.1
    taken.append(utils.own_timer_event(op))
    op._timer_seen -= 5.0
    taken.append(utils.own_timer_event(op))
    taken.append(utils.own_timer_event(types.SimpleNamespace()))
    dh.record("F_timer_events_of_others_are_skipped",
              taken == [True, False, True, True, True], {"taken": taken})

    # D: bake every object; the cloth group loses them all, their pins and
    # the merge pair between two of them.
    state = dh.groups.get_addon_data(bpy.context.scene).state
    group_data = groups_mod.get_addon_data(bpy.context.scene).object_group_0
    pair = state.merge_pairs.add()
    pair.object_a_uuid = group_data.assigned_objects[0].uuid
    pair.object_b_uuid = group_data.assigned_objects[1].uuid
    pins_before = len(group_data.pin_vertex_groups)
    calls = []
    real_cleanup = group_utils.cleanup_group_references_for_objects
    bake.cleanup_group_references_for_objects = lambda group, uids: (
        calls.append(len(uids)), real_cleanup(group, uids))[1]
    verdict = bpy.ops.solver.bake_all_single_frame("EXEC_DEFAULT")
    bake.cleanup_group_references_for_objects = real_cleanup
    left = {
        "assigned": len(group_data.assigned_objects),
        "pins": len(group_data.pin_vertex_groups),
        "pairs": len(state.merge_pairs),
    }
    dh.record(
        "D_memberships_end_in_one_pass",
        verdict == {"FINISHED"} and pins_before == OBJECTS
        and calls == [OBJECTS]
        and left == {"assigned": 0, "pins": 0, "pairs": 0},
        {"calls": calls, "left": left, "pins_before": pins_before})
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
