# File: scenarios/bl_mcp_full_copy_no_update.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A scene made by Scene > Full Copy has its own objects in its groups from
# the moment it exists, in every tool and on the panel, before anything in
# it is edited.
#
# Background: Full Copy gives every object of the scene a new object that
# carries the original's UUID, and Blender fires no depsgraph update for it.
# The pass that tells a copy from its original ran only on an update naming
# an object, so until the artist touched one, get_group, list_pins and
# list_merge_pairs of the new scene named the OTHER scene's objects (with
# missing false), and the panel drew the same. Every tool call now runs that
# pass first, and a timer runs it when the file's objects or scenes changed.
#
#   A. tools_read_the_copy_at_once: straight after Full Copy, with no edit
#      and no update, get_group, get_group_objects, list_pins and
#      list_merge_pairs of the new scene name its own objects, under UUIDs
#      the copies hold, and the first scene's records still name its own.
#   B. settle_timer_splits_the_copy: the registered settle timer, run once
#      after a second Full Copy with no tool call, gives that scene's group
#      and pin its own objects.
#   C. linked_copy_keeps_its_uuids: Scene > Linked Copy shares the objects;
#      the pass changes no UUID.
#   D. untouched_file_is_left_alone: the pass on a file with no copy changes
#      no UUID and no record.
#
# Pure UI scenario: no server, no solver, no transfer.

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

_rid = [1300]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    registry = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    window = bpy.context.window_manager.windows[0]

    def sheet(name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                         [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def uuids():
        return {o.name: str(o.get("_solver_uuid", "")) for o in bpy.data.objects}

    def records(scene):
        out = []
        for grp in groups_mod.iterate_active_object_groups(scene):
            out.append((grp.object_type,
                        sorted((a.name, a.uuid) for a in grp.assigned_objects),
                        sorted((p.name, p.object_uuid) for p in grp.pin_vertex_groups)))
        state = groups_mod.get_addon_data(scene).state
        out.append(sorted((p.object_a, p.object_a_uuid, p.object_b, p.object_b_uuid)
                          for p in state.merge_pairs))
        return out

    def full_copy():
        with bpy.context.temp_override(window=window):
            bpy.ops.scene.new(type="FULL_COPY")
        return window.scene

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    cloth = sheet("Cloth")
    sheet("Wall")
    cloth.vertex_groups.new(name="hold").add([0], 1.0, "ADD")
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    call("clear_solver")
    shell = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": shell, "object_names": ["Cloth", "Wall"]})
    call("add_pin_vertex_group",
         {"group_uuid": shell, "vertex_group_identifier": "Cloth::hold"})
    state = groups_mod.get_addon_data(bpy.context.scene).state
    pair = state.merge_pairs.add()
    pair.object_a, pair.object_b = "Cloth", "Wall"
    pair.object_a_uuid = bpy.data.objects["Cloth"]["_solver_uuid"]
    pair.object_b_uuid = bpy.data.objects["Wall"]["_solver_uuid"]
    first = bpy.context.scene.name
    bpy.context.view_layer.update()

    # ----- D (before any copy) ----------------------------------------
    before_ids, before_records = uuids(), records(bpy.data.scenes[first])
    # A tool call runs the pass first.
    call("get_group", {"group_uuid": shell})
    mcp_check(result, "D_untouched_file_is_left_alone",
              uuids() == before_ids and records(bpy.data.scenes[first]) == before_records
              and all(before_ids.values()),
              {"before": before_ids, "after": uuids()})
    original = before_records

    # ----- A ----------------------------------------------------------
    copy = full_copy()
    shown = call("get_group", {"group_uuid": shell})
    objects = call("get_group_objects", {"group_uuid": shell})
    pins = call("list_pins", {"group_uuid": shell})
    pairs = call("list_merge_pairs")
    ids = uuids()
    got = {
        "group": [(a["name"], a["uuid"], a["missing"]) for a in shown["group"]["assigned_objects"]],
        "objects": [o["name"] for o in objects["objects"]],
        "pins": [(p["object_name"], p["object_uuid"]) for p in pins["pins"]],
        "pairs": [(p.get("object_a"), p.get("object_b")) for p in pairs["pairs"]],
    }
    mcp_check(result, "A_tools_read_the_copy_at_once",
              copy.name != first
              and got["group"] == [("Cloth.001", ids["Cloth.001"], False),
                                   ("Wall.001", ids["Wall.001"], False)]
              and ids["Cloth.001"] not in ("", ids["Cloth"])
              and ids["Wall.001"] not in ("", ids["Wall"])
              and got["objects"] == ["Cloth.001", "Wall.001"]
              and got["pins"] == [("Cloth.001", ids["Cloth.001"])]
              and got["pairs"] == [("Cloth.001", "Wall.001")]
              and records(bpy.data.scenes[first]) == original,
              {"got": got, "ids": ids, "first": records(bpy.data.scenes[first]),
               "pairs_reply": pairs})

    # ----- B ----------------------------------------------------------
    window.scene = bpy.data.scenes[first]
    second = full_copy()
    tick = getattr(registry, "_settle_tick", None)
    registered = tick is not None and bpy.app.timers.is_registered(tick)
    if tick is not None:
        tick()
    ids = uuids()
    mine = records(second)
    mcp_check(result, "B_settle_timer_splits_the_copy",
              registered
              and mine[0][1] == sorted([("Cloth.002", ids["Cloth.002"]),
                                        ("Wall.002", ids["Wall.002"])])
              and mine[0][2] == [("[Cloth.002][hold]", ids["Cloth.002"])]
              and ids["Cloth.002"] not in ("", ids["Cloth"], ids["Cloth.001"])
              and records(bpy.data.scenes[first]) == original,
              {"registered": registered, "records": mine, "ids": ids})

    # ----- C ----------------------------------------------------------
    window.scene = bpy.data.scenes[first]
    before_ids = uuids()
    with bpy.context.temp_override(window=window):
        bpy.ops.scene.new(type="LINK_COPY")
    linked = window.scene
    shown = call("get_group", {"group_uuid": shell})
    mcp_check(result, "C_linked_copy_keeps_its_uuids",
              linked.name not in (first, copy.name, second.name)
              and uuids() == before_ids
              and [(a["name"], a["uuid"]) for a in shown["group"]["assigned_objects"]]
              == [("Cloth", before_ids["Cloth"]), ("Wall", before_ids["Wall"])],
              {"before": before_ids, "after": uuids(), "group": shown})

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
