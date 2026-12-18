# File: scenarios/bl_object_lookups_grow_linearly.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Finding the objects of a group by UUID costs one walk of the file for the
# whole loop, not one per object: Blender's lookup by name walks the object
# list, so a tool call or a fetched frame on N objects cost N squared (a read
# of a 2000 object scene took 200 ms, a fetched frame of it 0.5 s).
#
# Counted, not timed: the lookups made outside the one walk (each walks the
# object list) are counted at ``uuid_registry.get_object_by_uuid``.
#
#   A. read_tools_look_up_in_one_walk: the tools that only read (undo_steps.READS)
#      make no lookup outside the walk, at 4 and at 8 objects.
#   B. read_tools_answer_as_before: each reply is what the same call gives with
#      no walk, also after a rename and after an object is deleted, and for a
#      refused call and an empty group.
#   C. fetch_frames_look_up_in_one_walk: a fetch of 8 objects, with Post Snap
#      Exactly on, makes no lookup outside the walk, and the gap poses of a
#      first frame read the groups once, not once per object.
#   D. fetch_keeps_the_frames: every cache holds the session's frames.
#
# No event loop, server or solver: a stub connection, frames applied by hand,
# so it runs headless as well.

from __future__ import annotations

from . import _driver_lib as dl
from . import _fetch_stub_lib as stub_lib
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import json
import os
import tempfile
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    client = imp(".core.client")
    pc2 = imp(".core.pc2")
    uuids = imp(".core.uuid_registry")
    undo_steps = imp(".mcp.undo_steps")
    integration = imp(".mcp.integration")
    facade, engine = dh.facade, dh.facade.engine
    handlers = integration.get_integrated_handlers()

    scans = []

    def counted(fn):
        # The calls to get_object_by_uuid made outside the one walk: each of
        # them walks the object list.
        real = uuids.get_object_by_uuid

        def counting(uid):
            if not uuids._index.depth:
                scans.append(uid)
            return real(uid)

        uuids.get_object_by_uuid = counting
        scans.clear()
        try:
            return fn(), len(scans)
        finally:
            uuids.get_object_by_uuid = real

    # ----- A, B -----
    reads, differs, refused, rows = {}, {}, {}, []
    for size in (4, 8):
        cloth, objs = pinned_cloth_objects(dh, size)
        dh.configure_state(project_name="lookups", frame_count=3)
        bpy.context.view_layer.update()
        group = cloth.uuid
        calls = {
            "get_scene_info": {}, "get_active_groups": {},
            "get_group": {"group_uuid": group},
            "get_group_objects": {"group_uuid": group},
            "list_pins": {"group_uuid": group}, "get_fetch_status": {},
        }
        row = {"objects": size}
        for name, args in calls.items():
            reply, n = counted(lambda: handlers[name](args))
            row[name] = n
            reads.setdefault(name, []).append(
                (reply.get("status"), n))
        rows.append(row)

        def replies(label):
            out = {}
            for name, args in calls.items():
                out[name] = json.dumps(handlers[name](args), sort_keys=True,
                                       default=str)
            return out

        def unindexed(label):
            real = undo_steps.READS
            undo_steps.READS = frozenset()
            try:
                return replies(label)
            finally:
                undo_steps.READS = real

        for label, change in (
            ("as built", lambda: None),
            ("renamed", lambda: setattr(objs[0], "name", "Renamed")),
            ("deleted", lambda: bpy.data.objects.remove(objs[1])),
        ):
            change()
            bpy.context.view_layer.update()
            with_walk, without = replies(label), unindexed(label)
            for name in calls:
                if with_walk[name] != without[name]:
                    differs[f"{size}/{label}/{name}"] = True
    refused_reply = handlers["get_group"]({"group_uuid": "no-such-group"})
    empty = dh.api.solver.create_group("Empty", "SHELL")
    empty_reply = handlers["get_group_objects"]({"group_uuid": empty.uuid})
    real = undo_steps.READS
    undo_steps.READS = frozenset()
    try:
        refused_plain = handlers["get_group"]({"group_uuid": "no-such-group"})
        empty_plain = handlers["get_group_objects"]({"group_uuid": empty.uuid})
    finally:
        undo_steps.READS = real
    dh.record("A_read_tools_look_up_in_one_walk",
              all(n == 0 for rs in reads.values() for _, n in rs)
              and all(s == "success" for rs in reads.values() for s, _ in rs),
              {"rows": rows, "reads": reads})
    dh.record("B_read_tools_answer_as_before",
              not differs and refused_reply == refused_plain
              and empty_reply == empty_plain
              and refused_reply.get("status") == "error",
              {"differs": sorted(differs), "refused": refused_reply.get("status"),
               "empty": empty_reply.get("status")})

    # ----- C, D -----
    FRAMES = 2
    fetched, checks_d = [], []
    for size in (8,):
        cloth, objs = pinned_cloth_objects(dh, size)
        dh.save_blend(PROBE_DIR, f"lookups_{size}.blend")
        dh.configure_state(project_name=f"lookups{size}", frame_count=FRAMES + 1)
        state = dh.groups.get_addon_data(bpy.context.scene).state
        state.clear_fetched_frames()
        state.post_snap_exactly = True
        root = tempfile.mkdtemp(prefix="fetch_session_", dir=PROBE_DIR)
        expected = write_fetch_session(dh, root, objs, FRAMES, False)
        connect_fetch_stub(dh, root, FRAMES)
        type_walks, per_object = [0], [0]
        real_types, real_group_type = client._group_types, client._group_type_of

        def walks():
            type_walks[0] += 1
            return real_types()

        def counted_group_type(obj, types=None):
            if types is None:
                per_object[0] += 1
            return real_group_type(obj, types)

        client._group_types, client._group_type_of = walks, counted_group_type

        def fetch():
            fetch_id = facade.communicator.fetch(bpy.context)
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                facade.tick()
                client.apply_animation()
                if (engine.state.completed_fetch == fetch_id
                        or (engine.state.error and not dh.com.busy())):
                    break
                time.sleep(0.01)
            return engine.state.completed_fetch == fetch_id

        try:
            done, n = counted(fetch)
        finally:
            client._group_types, client._group_type_of = real_types, real_group_type
        wrong = []
        for obj in objs:
            uid = uuids.get_object_uuid(obj)
            path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
            if not os.path.isfile(path):
                wrong.append((obj.name, "no cache"))
                continue
            for frame in range(1, FRAMES + 1):
                got = pc2.read_pc2_frame(path, frame, len(obj.data.vertices))
                if not numpy.allclose(got, expected[uid][frame], atol=1e-6):
                    wrong.append((obj.name, frame))
        fetched.append({"objects": size, "consults": n, "done": done,
                        "type_walks": type_walks[0],
                        "per_object_type_reads": per_object[0],
                        "error": engine.state.error, "wrong": wrong[:3]})
        checks_d.append(not wrong and done)
    dh.record("C_fetch_frames_look_up_in_one_walk",
              all(f["consults"] == 0 and f["per_object_type_reads"] == 0
                  and f["type_walks"] <= FRAMES * 2 for f in fetched),
              {"fetched": fetched})
    dh.record("D_fetch_keeps_the_frames", all(checks_d), {"checks": checks_d})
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
