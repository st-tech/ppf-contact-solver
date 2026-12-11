# File: scenarios/bl_uuid_original_keeps_its_uuid.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Of an object and its copy, the original keeps the UUID, and every scene's
# records name its own object under its own name, whatever the names are and
# whichever file was open before.
#
# Background: the pass that tells a copy from its original (run on every
# depsgraph update, by the settle timer and before every tool call) chose by
# the name the holder had when last seen, then by the names the groups'
# member lists keep, then by the shortest name. Three things broke it:
#   - The last-seen names outlived the file: after opening another file, an
#     object of the new file that happened to carry an old name won.
#   - Blender gives a copy the lowest free number, so the copy of
#     "Ref.002" is "Ref.001" when that is free; an object only a bend
#     reference or a force field names was decided by the name alone.
#   - The settle timer looked again only when the object count, scene names
#     or file path changed, so reopening (or reverting) a file saved with a
#     shared UUID left it shared until something was edited.
# A copy that wins takes the original's UUID, and the new scene's record
# keeps the original's name as its label (get_group_objects' stored_name).
#
#   A. copy_named_below_the_original: in session, Full Copy of a scene whose
#      bend reference "Ref.002" copies to "Ref.001": the original keeps the
#      UUID; each scene's record names its own reference.
#   B. names_of_the_closed_file_forgotten: an object called "Ref.001" in the
#      file open before, then the file reopened and Full Copy: same result.
#   C. reopened_shared_file_is_settled: a file saved with a copy sharing its
#      original's UUID, reopened with the count, scenes and path the pass
#      last saw: one settle tick splits it, the original keeping the UUID.
#   D. full_copy_of_many_is_one_walk: the pass after a Full Copy of a scene
#      of 300 grouped objects takes well under half a second (it walked the
#      new scene's records once per copy: 2 s for 250 objects, 26 s for
#      1000), and every record of it names its own copy under its UUID.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# Switches the window's scene between the two, which Blender --background
# has no window for.
NEEDS_EVENT_LOOP = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, tempfile, time, traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [2500]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    registry = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    work = tempfile.mkdtemp()
    path = os.path.join(work, "refs.blend")
    shared_path = os.path.join(work, "shared.blend")

    def window():
        return bpy.context.window_manager.windows[0]

    def sheet(name, lift=0.0):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)],
                         [], [(0, 1, 2, 3), (1, 4, 5, 2)])
        for v in mesh.vertices:
            v.co.z = lift * v.co.x * v.co.x
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def uid(name):
        return str(bpy.data.objects[name].get("_solver_uuid", ""))

    def full_copy():
        with bpy.context.temp_override(window=window()):
            bpy.ops.scene.new(type="FULL_COPY")
        return window().scene

    def reference_of(scene):
        # (stored uuid, stored name) of the sheet's bend reference in scene
        for grp in groups_mod.iterate_active_object_groups(scene):
            for a in grp.assigned_objects:
                return (a.bend_ref_uuid, a.bend_ref_name)
        return None

    def reported(scene):
        # A file opened by this script leaves bpy.context on the scene it
        # had until the event loop runs, whatever the window shows.
        window().scene = scene
        with bpy.context.temp_override(window=window(), scene=scene):
            listing = call("get_group_objects", {"group_uuid": shell})
        ref = listing["objects"][0]["bend_reference"]
        return (ref["object_uuid"], ref["object_name"], ref["stored_name"])

    def judge(first, copy, orig_name, copy_name, x):
        return {
            "orig": uid(orig_name), "copy": uid(copy_name), "x": x,
            "first": reference_of(first), "second": reference_of(copy),
            "first_reported": reported(first), "second_reported": reported(copy),
        }

    def holds(s, orig_name, copy_name):
        return (s["orig"] == s["x"] and s["copy"] not in ("", s["x"])
                and s["first"] == (s["x"], orig_name)
                and s["second"] == (s["copy"], copy_name)
                and s["first_reported"] == (s["x"], orig_name, orig_name)
                and s["second_reported"] == (s["copy"], copy_name, copy_name))

    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)
    sheet("Sheet")
    sheet("Ref.001", lift=0.2)
    sheet("Ref.002", lift=0.3)
    # "Ref.001" free: a copy of "Ref.002" takes it.
    bpy.data.objects.remove(bpy.data.objects["Ref.001"])
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    call("clear_solver")
    shell = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Sheet"]})
    groups_mod.get_active_group_by_uuid(bpy.context.scene, shell).bend_rest_angle_source = "FROM_REFERENCE"
    setref = call("set_bend_reference", {"group_uuid": shell, "object_name": "Sheet",
                                         "reference_object_name": "Ref.002"})
    x = setref.get("reference_object_uuid", "")
    first_name = bpy.context.scene.name
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=path)

    # ----- A ----------------------------------------------------------
    copy = full_copy()
    call("get_scene_info")
    s = judge(bpy.data.scenes[first_name], copy, "Ref.002", "Ref.001", x)
    mcp_check(result, "A_copy_named_below_the_original",
              bool(x) and holds(s, "Ref.002", "Ref.001"), s)

    # ----- B ----------------------------------------------------------
    # The file open before the next one calls this UUID's holder "Ref.001".
    bpy.ops.wm.read_homefile(use_empty=True)
    held = sheet("Ref.001")
    held["_solver_uuid"] = x
    bpy.context.view_layer.update()
    held.location.x = 1.0
    bpy.context.view_layer.update()
    bpy.ops.wm.open_mainfile(filepath=path)
    copy = full_copy()
    call("get_scene_info")
    s = judge(bpy.data.scenes[first_name], copy, "Ref.002", "Ref.001", x)
    mcp_check(result, "B_names_of_the_closed_file_forgotten", holds(s, "Ref.002", "Ref.001"), s)

    # ----- C ----------------------------------------------------------
    # A file saved with the copy sharing the original's UUID, as one saved
    # before the copies were told apart: the copy's scene names the UUID.
    copy_scene = copy.name
    bpy.data.objects["Ref.001"]["_solver_uuid"] = x
    for grp in groups_mod.iterate_object_groups(bpy.data.scenes[copy_scene]):
        for a in grp.assigned_objects:
            a.bend_ref_uuid, a.bend_ref_name = x, "Ref.002"
    window().scene = bpy.data.scenes[first_name]
    bpy.ops.wm.save_as_mainfile(filepath=shared_path)
    # The settle timer runs while it stays open.
    registry._settle_tick()
    settled_open = uid("Ref.001") not in ("", x)
    bpy.ops.wm.open_mainfile(filepath=shared_path)
    shared_on_open = uid("Ref.001") == x
    registry._settle_tick()
    s = {"orig": uid("Ref.002"), "copy": uid("Ref.001"), "x": x,
         "second": reference_of(bpy.data.scenes[copy_scene]),
         "settled_while_open": settled_open, "shared_on_open": shared_on_open}
    mcp_check(result, "C_reopened_shared_file_is_settled",
              settled_open and shared_on_open and s["orig"] == x
              and s["copy"] not in ("", x) and s["second"] == (s["copy"], "Ref.001"), s)

    # ----- D ----------------------------------------------------------
    bpy.ops.wm.read_homefile(use_empty=True)
    many = [sheet("Part%03d" % i).name for i in range(300)]
    call("clear_solver")
    big = call("create_group", {"type": "STATIC"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": big, "object_names": many})
    before = {n: uid(n) for n in many}
    first_name = bpy.context.scene.name
    # The pass alone: Blender's own depsgraph update would run it inside
    # the operator.
    hooks = bpy.app.handlers.depsgraph_update_post
    parked = [h for h in hooks if getattr(h, "__name__", "") == "_on_depsgraph_update"]
    for h in parked:
        hooks.remove(h)
    try:
        copy = full_copy()
        t0 = time.perf_counter()
        registry.settle_shared_uuids()
        elapsed = time.perf_counter() - t0
    finally:
        hooks.extend(parked)
    records = {}
    for grp in groups_mod.iterate_object_groups(copy):
        for a in grp.assigned_objects:
            records[a.name] = a.uuid
    copies = [o for o in copy.objects]
    s = {"elapsed_s": round(elapsed, 3),
         "copies": len(copies),
         "originals_kept": sum(uid(n) == before[n] for n in many),
         "copies_named": sum(records.get(o.name) == uid(o.name) != "" and uid(o.name) not in before.values()
                             for o in copies)}
    mcp_check(result, "D_full_copy_of_many_is_one_walk",
              s["copies"] == 300 and s["originals_kept"] == 300 and s["copies_named"] == 300
              and elapsed < 0.5, s)

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
