# File: scenarios/bl_mcp_bake_refuses_misfit_cache.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A bake that cannot read a solve onto its object refuses, and a bake whose
# cleanup fails says so.
#
# Background: every bake ends by deleting the solve cache and taking the
# object out of its group. For a cache that did not fit the object (a mesh or
# curve edited since the fetch) or could not be read, Bake Animation queued the
# object with no frames, deleted the cache, evicted the object and reported
# success; Bake Single Frame baked the unsimulated pose and did the same. A
# cleanup that raised was swallowed, and the bake reported success.
#
# No server, no solver: the cache is written through the add-on's own PC2
# writer.
#
#   A. mesh_vertex_count: all four bake tools refuse a mesh whose cache holds
#      another vertex count, with the cache, modifier and group untouched, and
#      the all-object tools leave the good object beside it untouched too.
#   B. unreadable_file: the same for a file that is not a PC2 file, one cut
#      inside its header and one cut inside its frames.
#   C. curve_point_count: the same for a curve whose cache holds more, and
#      fewer, points than it has.
#   D. nothing_to_lose: a cache file that records no frame is baked and
#      evicted as before, and so is a good solve (accept).
#   E. cleanup_failure_is_reported: when removing one object's cache fails,
#      the bake ends as an ERROR naming it, that object stays in its group,
#      and the other one is baked.
#   F. exports_refuse_a_misfit: export_usd and export_alembic write nothing
#      for such a cache, which Blender plays as the unsimulated mesh.
#   G. curve_clear_of_a_misfit: playing and then clearing (the way out the
#      refusal names) leaves a curve with another point count as it is.
#      Fewer cached points raised IndexError half way through the clear; more
#      wrote the old solve's points over the edited curve.
#   H. pin_markers_ignore_a_misfit: the pin overlay reads no positions out of
#      another vertex count's file (it raised, or drew another vertex's), and
#      reads a fitting one.
#   I. single_frame_cleanup_failure: a cache file that cannot be deleted leaves
#      its object untouched (modifiers, cache, group) in Bake Single Frame and
#      in the removal of a group's objects, the other objects of a bake-all are
#      baked, and the reply names the one left. It raised part way, with the
#      cache modifier of the stuck object already gone.
#   J. single_frame_bake_removes_its_own_pins: in a group of three, Bake Single
#      Frame drops the pins of the object baked and keeps the others', and a
#      bake-all that cannot delete one object's cache keeps that object's pins
#      and drops the rest. It read the uuid off the row after removing it, so
#      another object lost its pins and the baked one's stayed.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, shutil, tempfile, types
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

folder = tempfile.mkdtemp(prefix="ppf_bake_misfit_")
mcp_mod = None
try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    groups = imp(".models.groups")
    bake_ops = imp(".ui.dynamics.bake_ops")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "misfit.blend"))
    scene = bpy.context.scene

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def call(name, **arguments):
        payload, raw = mcp_tool(pkg, url, name, arguments)
        return payload, bool(raw.get("isError"))

    def refusable(name, **arguments):
        envelope, _resp = mcp_call(
            pkg, url, "tools/call", {"name": name, "arguments": arguments})
        return (mcp_tool_payload(envelope),
                bool((envelope.get("result") or {}).get("isError")))

    def assign(name, kind):
        created, _ = call("create_group")
        uuid = created["group_uuid"]
        call("set_group_type", group_uuid=uuid, type=kind)
        call("add_objects_to_group", group_uuid=uuid, object_names=[name])
        return uuid, groups.get_active_group_by_uuid(scene, uuid)

    def cache_path(obj):
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def make_mesh(name, extra=0):
        # A grid with a cache of ``extra`` vertices more than it has.
        scene.frame_set(1)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3)
        obj = bpy.context.object
        obj.name = name
        uuid, group = assign(name, "SHELL")
        n = len(obj.data.vertices) + extra
        path = cache_path(obj)
        pc2.write_pc2(path, [np.full((n, 3), f, dtype=np.float32)
                             for f in range(3)])
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)
        return {"obj": obj, "uuid": uuid, "group": group, "path": path}

    def make_curve(name, extra=0):
        scene.frame_set(1)
        data = bpy.data.curves.new(name, "CURVE")
        data.dimensions = "3D"
        spline = data.splines.new("POLY")
        spline.points.add(3)
        for i, point in enumerate(spline.points):
            point.co = (i, 0, 0, 1)
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        uuid, group = assign(name, "ROD")
        path = cache_path(obj)
        pc2.write_pc2(path, [np.full((4 + extra, 3), f, dtype=np.float32)
                             for f in range(3)])
        return {"obj": obj, "uuid": uuid, "group": group, "path": path}

    def snapshot(row):
        obj = row["obj"]
        exists = os.path.exists(row["path"])
        data = b""
        if exists:
            with open(row["path"], "rb") as f:
                data = f.read()
        return {
            "file": exists, "bytes": hash(data),
            "modifiers": [m.name for m in obj.modifiers],
            "assigned": len(row["group"].assigned_objects),
            "shape_keys": obj.type == "MESH" and obj.data.shape_keys is not None,
        }

    def discard(*rows):
        for row in rows:
            bpy.data.objects.remove(row["obj"])
            if os.path.exists(row["path"]):
                os.remove(row["path"])
        call("delete_all_groups")

    def stop_job():
        # A bake that was wrongly accepted leaves a job running.
        if bake_ops.is_bake_running():
            bake_ops._abort_job()
            bake_ops._reset_job()

    def finish():
        # The modal operator needs an event loop this driver is holding, so
        # its own modal method is stepped here to the end of the job.
        class Stepped(bake_ops._ModalBakeBase):
            def report(self, level, message):
                self.reports.append((sorted(level), message))
        op = Stepped()
        op.reports = []
        while "RUNNING_MODAL" in op.modal(
                bpy.context, types.SimpleNamespace(type="TIMER")):
            pass
        return op.reports

    def refused_everywhere(make, fragment):
        rows = {}
        for tool in ("bake_group_animation", "bake_all_animation",
                     "bake_group_single_frame", "bake_all_single_frame"):
            good = make_mesh("Good")
            bad = make()
            scene.frame_set(2)
            before = [snapshot(good), snapshot(bad)]
            if tool.startswith("bake_group"):
                payload, failed = refusable(
                    tool, group_uuid=bad["uuid"], object_name=bad["obj"].name)
            else:
                payload, failed = refusable(tool)
            stop_job()
            after = [snapshot(good), snapshot(bad)]
            rows[tool] = {
                "failed": failed, "reply": str(payload)[:400],
                "before": before, "after": after,
                "ok": failed and before == after
                and fragment in str(payload) and bad["obj"].name in str(payload),
            }
            discard(good, bad)
        return all(row["ok"] for row in rows.values()), rows

    ok, rows = refused_everywhere(lambda: make_mesh("Bad", extra=2), "points")
    mcp_check(result, "A_mesh_vertex_count", ok, rows)

    def damaged(damage):
        def make():
            row = make_mesh("Bad")
            damage(row["path"])
            return row
        return make

    def garbage(path):
        with open(path, "wb") as f:
            f.write(b"\0" * 200)

    def cut_header(path):
        with open(path, "r+b") as f:
            f.truncate(20)

    def cut_frames(path):
        with open(path, "r+b") as f:
            f.truncate(os.path.getsize(path) - 12)

    ok1, rows1 = refused_everywhere(damaged(garbage), "not a PC2 file")
    ok2, rows2 = refused_everywhere(damaged(cut_header), "not a PC2 file")
    ok3, rows3 = refused_everywhere(damaged(cut_frames), "cut short")
    mcp_check(result, "B_unreadable_file", ok1 and ok2 and ok3,
              {"garbage": rows1, "cut_header": rows2, "cut_frames": rows3})

    ok1, rows1 = refused_everywhere(lambda: make_curve("Bad", extra=2), "points")
    ok2, rows2 = refused_everywhere(lambda: make_curve("Bad", extra=-1), "points")
    mcp_check(result, "C_curve_point_count", ok1 and ok2,
              {"more": rows1, "fewer": rows2})

    empty = make_mesh("Empty")
    pc2.create_pc2_file(empty["path"], 5)
    payload, failed = refusable(
        "bake_group_single_frame", group_uuid=empty["uuid"], object_name="Empty")
    empty_row = {"failed": failed, "reply": str(payload), **snapshot(empty)}
    discard(empty)
    good = make_mesh("Fine")
    curve = make_curve("FineCurve")
    payload, failed = refusable("bake_all_animation")
    reports = finish() if not failed else []
    good_row = {"failed": failed, "reply": str(payload), "reports": reports,
                "mesh": snapshot(good), "curve": snapshot(curve)}
    mcp_check(
        result, "D_nothing_to_lose",
        not empty_row["failed"] and empty_row["assigned"] == 0
        and not empty_row["file"]
        and not good_row["failed"] and reports and reports[0][0] == ["INFO"]
        and all(good_row[k]["assigned"] == 0 and not good_row[k]["file"]
                for k in ("mesh", "curve")),
        {"empty": empty_row, "good": good_row})
    discard(good, curve)

    stuck = make_mesh("Stuck")
    other = make_mesh("Other")
    stuck_key = pc2.object_pc2_key(stuck["obj"])
    real_remove = pc2.remove_pc2_file

    def failing_remove(key):
        if key == stuck_key:
            raise PermissionError("the file is held by another process")
        real_remove(key)

    pc2.remove_pc2_file = failing_remove
    try:
        payload, failed = refusable("bake_all_animation")
        reports = finish() if not failed else []
    finally:
        pc2.remove_pc2_file = real_remove
        stop_job()
    status, _ = call("get_modal_job_status")
    bake_job = [j for j in status.get("jobs", []) if j.get("job") == "bake"]
    outcome = bake_ops.last_outcomes.get("bake") or {}
    row = {"failed": failed, "reply": str(payload), "reports": reports,
           "outcome": outcome, "status": status,
           "stuck": snapshot(stuck), "other": snapshot(other)}
    mcp_check(
        result, "E_cleanup_failure_is_reported",
        not failed and outcome.get("level") == "ERROR"
        and "Stuck" in outcome.get("message", "")
        and "held by another process" in outcome.get("message", "")
        and "held by another process" in str(status)
        and row["stuck"]["assigned"] == 1 and row["stuck"]["file"]
        and row["other"]["assigned"] == 0 and not row["other"]["file"]
        and bool(bake_job) and bake_job[0].get("running") is False,
        row)
    discard(stuck, other)

    def deform(row):
        # A modifier above the cache, which a bake of the mesh removes.
        obj = row["obj"]
        obj.modifiers.new("Above", "DISPLACE")
        obj.modifiers.move(len(obj.modifiers) - 1, 0)

    def with_stuck(names, run):
        # ``run`` with the cache file of every object in ``names`` refusing to
        # be deleted.
        keys = {pc2.object_pc2_key(row["obj"]) for row in names}

        def refusing(key):
            if key in keys:
                raise PermissionError("the file is held by another process")
            real_remove(key)

        pc2.remove_pc2_file = refusing
        try:
            return run()
        finally:
            pc2.remove_pc2_file = real_remove

    rows = {}
    for tool in ("bake_group_single_frame", "bake_all_single_frame",
                 "remove_all_objects_from_group"):
        stuck = make_mesh("Stuck")
        deform(stuck)
        scene.frame_set(2)
        before = snapshot(stuck)
        if tool == "bake_group_single_frame":
            args = {"group_uuid": stuck["uuid"], "object_name": "Stuck"}
        elif tool == "remove_all_objects_from_group":
            args = {"group_uuid": stuck["uuid"]}
        else:
            args = {}
        payload, failed = with_stuck([stuck], lambda: refusable(tool, **args))
        rows[tool] = {
            "failed": failed, "reply": str(payload)[:300], "before": before,
            "after": snapshot(stuck), "frame": scene.frame_current,
            "ok": failed and snapshot(stuck) == before
            and scene.frame_current == 2
            and "held by another process" in str(payload),
        }
        discard(stuck)

    # One of two refuses: it keeps its solve and its group, and the other is
    # baked, whichever order they are listed in.
    for label, order in (("first", ("Stuck", "Other")),
                         ("last", ("Other", "Stuck"))):
        made = {name: make_mesh(name) for name in order}
        stuck, other = made["Stuck"], made["Other"]
        deform(stuck)
        deform(other)
        scene.frame_set(2)
        before = snapshot(stuck)
        payload, failed = with_stuck(
            [stuck], lambda: refusable("bake_all_single_frame"))
        rows[label] = {
            "failed": failed, "reply": str(payload)[:400], "before": before,
            "after": snapshot(stuck), "other": snapshot(other),
            "co": tuple(other["obj"].data.vertices[0].co),
            "ok": failed and snapshot(stuck) == before
            and "Stuck" in str(payload) and "stay in their groups" in str(payload)
            and snapshot(other)["assigned"] == 0 and not snapshot(other)["file"]
            and snapshot(other)["modifiers"] == []
            and tuple(other["obj"].data.vertices[0].co) == (1.0, 1.0, 1.0),
        }
        discard(stuck, other)

    stuck = make_mesh("Stuck")
    deform(stuck)
    payload, failed = refusable("bake_all_single_frame")
    rows["accept"] = {
        "failed": failed, "reply": str(payload), **snapshot(stuck),
    }
    rows["accept"]["ok"] = (
        not failed and rows["accept"]["modifiers"] == []
        and rows["accept"]["assigned"] == 0 and not rows["accept"]["file"])
    discard(stuck)
    mcp_check(result, "I_single_frame_cleanup_failure",
              all(row["ok"] for row in rows.values()), rows)

    def shared_group():
        scene.frame_set(1)
        made = []
        for name in ("A", "B", "C"):
            bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3)
            obj = bpy.context.object
            obj.name = name
            obj.vertex_groups.new(name="P").add([0, 1], 1.0, "REPLACE")
            made.append(obj)
        uuid, group = assign("A", "SHELL")
        call("add_objects_to_group", group_uuid=uuid, object_names=["B", "C"])
        for obj in made:
            call("add_pin_vertex_group", group_uuid=uuid,
                 vertex_group_identifier="[%s][P]" % obj.name)
            path = cache_path(obj)
            pc2.write_pc2(path, [np.full((len(obj.data.vertices), 3), f,
                                         dtype=np.float32) for f in range(3)])
            pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)
        scene.frame_set(2)
        return uuid, group, made

    def listed(group):
        return (sorted(a.name for a in group.assigned_objects),
                sorted(p.name for p in group.pin_vertex_groups))

    def discard_shared(made):
        for obj in made:
            path = cache_path(obj)
            bpy.data.objects.remove(obj)
            if os.path.exists(path):
                os.remove(path)
        call("delete_all_groups")

    uuid, group, made = shared_group()
    before = listed(group)
    call("bake_group_single_frame", group_uuid=uuid, object_name="A")
    one = listed(group)
    discard_shared(made)

    uuid, group, made = shared_group()
    stuck_key = pc2.object_pc2_key(made[1])

    def refusing_one(key):
        if key == stuck_key:
            raise PermissionError("the file is held by another process")
        real_remove(key)

    pc2.remove_pc2_file = refusing_one
    try:
        payload, failed = refusable("bake_all_single_frame")
    finally:
        pc2.remove_pc2_file = real_remove
    rest = listed(group)
    discard_shared(made)
    mcp_check(result, "J_single_frame_bake_removes_its_own_pins",
              before == (["A", "B", "C"], ["[A][P]", "[B][P]", "[C][P]"])
              and one == (["B", "C"], ["[B][P]", "[C][P]"])
              and failed and rest == (["B"], ["[B][P]"]),
              {"before": before, "after_one": one, "after_all": rest,
               "reply": str(payload)[:300]})

    def export_rows(make):
        rows = {}
        for tool, suffix in (("export_usd", ".usdc"), ("export_alembic", ".abc")):
            good = make_mesh("Good")
            bad = make()
            target = os.path.join(folder, tool + suffix)
            payload, failed = refusable(tool, filepath=target)
            rows[tool] = {
                "failed": failed, "reply": str(payload)[:300],
                "written": os.path.exists(target),
                "ok": failed and not os.path.exists(target)
                and "Bad" in str(payload),
            }
            if os.path.exists(target):
                os.remove(target)
            discard(good, bad)
        return all(row["ok"] for row in rows.values()), rows

    ok1, rows1 = export_rows(lambda: make_mesh("Bad", extra=2))
    ok2, rows2 = export_rows(damaged(garbage))
    ok3, rows3 = export_rows(damaged(cut_frames))
    good = make_mesh("Good")
    target = os.path.join(folder, "good.usdc")
    payload, failed = refusable("export_usd", filepath=target)
    accepted = {"failed": failed, "reply": str(payload)[:300],
                "written": os.path.exists(target)}
    discard(good)
    mcp_check(
        result, "F_exports_refuse_a_misfit",
        ok1 and ok2 and ok3 and not accepted["failed"] and accepted["written"],
        {"count": rows1, "garbage": rows2, "cut": rows3, "accept": accepted})

    def points(obj):
        return [tuple(round(v, 3) for v in p.co[:3])
                for p in obj.data.splines[0].points]

    rows = {}
    for label, extra in (("fewer", -1), ("more", 2)):
        curve = make_curve("Edited", extra=extra)
        after_it = make_mesh("After")
        # As a fetch leaves it: loaded and playing.
        pc2.load_curve_cache(pc2.object_pc2_key(curve["obj"]))
        pc2.ensure_curve_handler()
        scene.frame_set(2)
        played = points(curve["obj"])
        payload, failed = refusable("clear_local_animation")
        rows[label] = {
            "failed": failed, "reply": str(payload)[:400], "played": played,
            "cleared": points(curve["obj"]),
            "curve": snapshot(curve), "mesh": snapshot(after_it),
        }
        discard(curve, after_it)
    original = [(float(i), 0.0, 0.0) for i in range(4)]
    mcp_check(
        result, "G_curve_clear_of_a_misfit",
        all(not row["failed"] and row["played"] == original
            and row["cleared"] == original and not row["curve"]["file"]
            and not row["mesh"]["file"] for row in rows.values()),
        rows)

    pins = imp(".ui.dynamics.overlay_geometry.pins")
    rows = {}
    for label, extra in (("fewer", -2), ("more", 2), ("fits", 0)):
        mesh = make_mesh("Pinned", extra=extra)
        scene.frame_set(2)
        try:
            found = pins._pc2_frame_positions(mesh["obj"], scene)
            rows[label] = None if found is None else (len(found), tuple(found[0].tolist()))
        except ValueError as exc:
            rows[label] = "raised: %s" % exc
        discard(mesh)
    mcp_check(
        result, "H_pin_markers_ignore_a_misfit",
        rows["fewer"] is None and rows["more"] is None
        and rows["fits"] == (16, (1.0, 1.0, 1.0)), rows)
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
finally:
    if mcp_mod is not None:
        mcp_mod.stop_mcp_server()
    shutil.rmtree(folder, ignore_errors=True)
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
