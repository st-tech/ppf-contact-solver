# File: scenarios/bl_mcp_window_and_pair_guards.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two calls that stored what Transfer or the panel could never use.
#
# Assertions:
#   A. ``pin_op_window_must_end_after_it_starts`` -- add_pin_operation and
#      set_pin_operation refuse a window whose end is not after its start, as
#      the collision window tools do and as Transfer does, and name the window
#      the call would have left. A start named alone is judged against the end
#      the new entry is seeded with, so frame_start=100 alone is refused too.
#      A refused call writes nothing; a window that does end after its start,
#      a call that names neither bound on an entry stored inverted, and a call
#      that moves both bounds past the old end are taken.
#   B. ``static_op_window_must_end_after_it_starts`` -- the same for
#      add_static_op and set_static_op.
#   D. ``a_clipboard_or_profile_cannot_store_an_inverted_window`` --
#      paste_pin_operations and load_profile refuse a window the panel stored
#      inverted, writing nothing, take the same entry with its window right,
#      and the scene audit the fuzzer reads names the stored one.
#   C. ``a_pair_needs_two_snappable_objects`` -- add_merge_pair refuses a
#      camera and an empty (the Snap pulldowns list neither), writes no
#      identity on them and stores no pair; two meshes are taken.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)
NEEDS_BLENDER = True
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [700]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def refused(reply):
    return reply.get("status") == "error"


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2,
                                    location=(0, 0, 0))
    bpy.context.object.name = "Cloth"
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2, size=2,
                                    location=(5, 0, 0))
    bpy.context.object.name = "Wall"
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2, size=2,
                                    location=(9, 0, 0))
    bpy.context.object.name = "Plate"
    camera = bpy.data.objects.new("Eye", bpy.data.cameras.new("Eye"))
    bpy.context.scene.collection.objects.link(camera)
    empty = bpy.data.objects.new("Marker", None)
    bpy.context.scene.collection.objects.link(empty)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    scene = bpy.context.scene
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_active_group_by_uuid"])

    shell = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Cloth"]})
    call("create_vertex_group", {"object_name": "Cloth", "name": "Top",
                                 "indices": [0, 1, 2]})
    call("add_pin_vertex_group", {"group_uuid": shell,
                                  "vertex_group_identifier": "Cloth::Top"})
    static = call("create_group", {"type": "STATIC"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": static, "object_names": ["Wall"]})
    pin = {"group_uuid": shell, "vertex_group_identifier": "Cloth::Top"}
    wall = {"group_uuid": static, "object_name": "Wall"}

    def pin_windows():
        group = groups_mod.get_active_group_by_uuid(scene, shell)
        return [(o.frame_start, o.frame_end) for o in group.pin_vertex_groups[0].operations]

    def static_windows():
        group = groups_mod.get_active_group_by_uuid(scene, static)
        return [(o.frame_start, o.frame_end) for o in group.assigned_objects[0].static_ops]

    # ----- A --------------------------------------------------------
    bad_adds = [
        call("add_pin_operation", dict(pin, op_type="MOVE_BY", delta=[0, 0, 1],
                                       frame_start=10, frame_end=5)),
        call("add_pin_operation", dict(pin, op_type="MOVE_BY", delta=[0, 0, 1],
                                       frame_start=10, frame_end=10)),
        call("add_pin_operation", dict(pin, op_type="MOVE_BY", delta=[0, 0, 1],
                                       frame_start=100)),
        call("add_pin_operation", dict(pin, op_type="SCALE", scale_factor=2.0,
                                       frame_end=1)),
    ]
    after_bad = pin_windows()
    good = call("add_pin_operation", dict(pin, op_type="MOVE_BY", delta=[0, 0, 1],
                                          frame_start=3, frame_end=9))
    default = call("add_pin_operation", dict(pin, op_type="MOVE_BY", delta=[0, 0, 1]))
    stored = pin_windows()
    bad_sets = [
        call("set_pin_operation", dict(pin, index=0, frame_start=500)),
        call("set_pin_operation", dict(pin, index=1, frame_end=3)),
        call("set_pin_operation", dict(pin, index=1, frame_start=40, frame_end=40)),
    ]
    unchanged = pin_windows() == stored
    moved = call("set_pin_operation", dict(pin, index=0, frame_start=500, frame_end=520))
    group = groups_mod.get_active_group_by_uuid(scene, shell)
    group.pin_vertex_groups[0].operations[1].frame_start = 70  # stored inverted
    # The call is judged on the state it leaves, so an edit of another field of
    # an operation the panel stored inverted is refused until the window is
    # mended, as a zero direction is; mending it is one call.
    other = call("set_pin_operation", dict(pin, index=1, transition="SMOOTH"))
    mended = call("set_pin_operation", dict(pin, index=1, frame_start=5, frame_end=9))
    mcp_check(result, "A_pin_op_window_must_end_after_it_starts",
              all(refused(v) for v in bad_adds) and after_bad == []
              and good.get("status") == "success" and default.get("status") == "success"
              and stored == [(1, 60), (3, 9)]
              and all(refused(v) for v in bad_sets) and unchanged
              and moved.get("status") == "success" and pin_windows()[0] == (500, 520)
              and refused(other) and "covers no time" in other.get("message", "")
              and mended.get("status") == "success" and pin_windows()[1] == (5, 9),
              {"bad_adds": bad_adds, "after_bad": after_bad, "stored": stored,
               "bad_sets": bad_sets, "windows": pin_windows(), "other": other})

    # ----- B --------------------------------------------------------
    bad_static = [
        call("add_static_op", dict(wall, op_type="MOVE_BY", delta=[0, 0, 1],
                                   frame_start=10, frame_end=5)),
        call("add_static_op", dict(wall, op_type="SPIN", frame_start=100)),
    ]
    after_bad_static = static_windows()
    good_static = call("add_static_op", dict(wall, op_type="MOVE_BY", delta=[0, 0, 1],
                                             frame_start=3, frame_end=9))
    bad_static_set = [
        call("set_static_op", dict(wall, index=0, frame_end=2)),
        call("set_static_op", dict(wall, index=0, frame_start=200)),
    ]
    held = static_windows()
    moved_static = call("set_static_op", dict(wall, index=0, frame_start=200, frame_end=230))
    mcp_check(result, "B_static_op_window_must_end_after_it_starts",
              all(refused(v) for v in bad_static) and after_bad_static == []
              and good_static.get("status") == "success"
              and all(refused(v) for v in bad_static_set) and held == [(3, 9)]
              and moved_static.get("status") == "success"
              and static_windows() == [(200, 230)],
              {"bad": bad_static, "after_bad": after_bad_static,
               "bad_set": bad_static_set, "held": held, "now": static_windows()})

    # ----- D --------------------------------------------------------
    import os
    import tempfile

    pairs = __import__(pkg + ".core.direction_pairs", fromlist=["scene_refusals"])
    call("clear_pin_operations", pin)
    call("add_pin_operation", dict(pin, op_type="MOVE_BY", delta=[0, 0, 1],
                                   frame_start=3, frame_end=9))
    stored_op = groups_mod.get_active_group_by_uuid(scene, shell).pin_vertex_groups[0].operations[0]
    stored_op.frame_start, stored_op.frame_end = 50, 10  # the panel stores it, as typed
    audit_dirty = pairs.scene_refusals(scene)
    call("copy_pin_operations", pin)
    call("clear_pin_operations", pin)
    pasted_bad = call("paste_pin_operations", pin)
    after_paste = pin_windows()
    stored_op = None
    call("add_pin_operation", dict(pin, op_type="MOVE_BY", delta=[0, 0, 1],
                                   frame_start=3, frame_end=9))
    call("copy_pin_operations", pin)
    call("clear_pin_operations", pin)
    pasted_good = call("paste_pin_operations", pin)
    after_good_paste = pin_windows()
    folder = tempfile.mkdtemp(prefix="ppf_window_")
    path = os.path.join(folder, "pin.toml")
    with open(path, "w", encoding="utf-8") as f:
        f.write('[bad]\n[[bad.operations]]\nop_type = "MOVE_BY"\n'
                'frame_start = 50\nframe_end = 10\n\n'
                '[good]\n[[good.operations]]\nop_type = "MOVE_BY"\n'
                'frame_start = 10\nframe_end = 50\n')
    call("clear_pin_operations", pin)
    loaded_bad = call("load_profile", dict(pin, kind="PIN", name="bad", path=path))
    after_load = pin_windows()
    loaded_good = call("load_profile", dict(pin, kind="PIN", name="good", path=path))
    mcp_check(result, "D_a_clipboard_or_profile_cannot_store_an_inverted_window",
              len(audit_dirty) == 1 and "covers no time" in audit_dirty[0]
              and refused(pasted_bad) and after_paste == []
              and pasted_good.get("status") == "success" and after_good_paste == [(3, 9)]
              and refused(loaded_bad) and after_load == []
              and loaded_good.get("status") == "success" and pin_windows() == [(10, 50)]
              and pairs.scene_refusals(scene) == [],
              {"audit": audit_dirty, "pasted_bad": pasted_bad, "after_paste": after_paste,
               "pasted_good": pasted_good, "loaded_bad": loaded_bad,
               "after_load": after_load, "loaded_good": loaded_good,
               "windows": pin_windows()})

    # ----- C --------------------------------------------------------
    def identity(obj):
        return sorted(k for k in obj.keys())

    before_ids = {o.name: identity(o) for o in (camera, empty)}
    refused_pairs = [
        call("add_merge_pair", {"object_a": "Eye", "object_b": "Cloth"}),
        call("add_merge_pair", {"object_a": "Cloth", "object_b": "Marker"}),
    ]
    after_ids = {o.name: identity(o) for o in (camera, empty)}
    state = __import__(pkg + ".models.groups", fromlist=["get_addon_data"]).get_addon_data(scene).state
    none_stored = len(state.merge_pairs) == 0
    taken = call("add_merge_pair", {"object_a": "Cloth", "object_b": "Plate"})
    mcp_check(result, "C_a_pair_needs_two_snappable_objects",
              all(refused(v) for v in refused_pairs) and before_ids == after_ids
              and none_stored and taken.get("added") is True
              and len(state.merge_pairs) == 1,
              {"refused": refused_pairs, "ids": [before_ids, after_ids],
               "taken": taken, "pairs": len(state.merge_pairs)})

    call("clear_merge_pairs")
    call("clear_solver")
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
