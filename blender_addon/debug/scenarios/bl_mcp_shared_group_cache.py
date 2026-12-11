# File: scenarios/bl_mcp_shared_group_cache.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An object held by the groups of two scenes keeps its cache and tint until
# the last group lets go.
#
# Background: a Linked Copy of a scene shares its objects, and an object's
# solver cache (modifier and PC2 file) and tint belong to the object. Removing
# the object from one scene's group, deleting that group, or Clear Local
# Animation deleted the cache the other scene's group still played.
#
#   A. remove_object_shared: remove_object_from_group in scene 1 leaves the
#      modifier, the PC2 file and the tint; the same call from scene 2, the
#      last holder, takes them.
#   B. delete_group_shared: delete_group keeps the tint of an object another
#      scene's group holds.
#   C. clear_shared: clear_solver in scene 1 leaves the cache of an object
#      scene 2's group holds, and takes an unshared object's.
#   D. remove_all_shared: remove_all_objects_from_group the same as A.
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

_rid = [900]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import os
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    s1 = bpy.context.scene
    s2 = bpy.data.scenes.new("second")
    window = bpy.context.window
    names = ("Shared", "Own", "Shared2")
    for name in names:
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=2, y_subdivisions=2)
        bpy.context.object.name = name
    for name in ("Shared", "Shared2"):
        s2.collection.objects.link(bpy.data.objects[name])

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def show(scene):
        window.scene = scene
        bpy.context.view_layer.update()

    def make_cache(name):
        obj = bpy.data.objects[name]
        key = pc2.object_pc2_key(obj)
        path = pc2.get_pc2_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        n = len(obj.data.vertices)
        pc2.write_pc2(path, [np.zeros((n, 3), dtype=np.float32)] * 2)
        pc2.setup_mesh_cache_modifier(obj, path)
        obj.color = (0.2, 0.3, 0.4, 1.0)
        return path

    def state(name):
        obj = bpy.data.objects[name]
        path = pc2.get_pc2_path(pc2.object_pc2_key_readonly(obj))
        return {"modifier": obj.modifiers.get(pc2.MODIFIER_NAME) is not None,
                "file": os.path.exists(path),
                "tint": tuple(round(c, 2) for c in obj.color)}

    TINT = (0.2, 0.3, 0.4, 1.0)
    NONE = {"modifier": False, "file": False, "tint": (1.0, 1.0, 1.0, 1.0)}
    HELD = {"modifier": True, "file": True, "tint": TINT}

    def build():
        # Groups in both scenes holding Shared and Shared2; scene 1 also Own.
        show(s1)
        call("clear_solver")
        g1 = call("create_group", {"type": "SHELL"})["group_uuid"]
        call("add_objects_to_group", {"group_uuid": g1, "object_names": list(names)})
        show(s2)
        call("clear_solver")
        g2 = call("create_group", {"type": "SHELL"})["group_uuid"]
        add = call("add_objects_to_group",
                   {"group_uuid": g2, "object_names": ["Shared", "Shared2"]})
        if add.get("status") != "success":
            raise RuntimeError("scene 2 add refused: %r" % (add,))
        paths = [make_cache(n) for n in names]
        show(s1)
        return g1, g2, paths

    # ----- A ----------------------------------------------------------
    g1, g2, paths = build()
    call("remove_object_from_group", {"group_uuid": g1, "object_name": "Shared"})
    call("remove_object_from_group", {"group_uuid": g1, "object_name": "Own"})
    after1 = (state("Shared"), state("Own"))
    show(s2)
    call("remove_object_from_group", {"group_uuid": g2, "object_name": "Shared"})
    after2 = state("Shared")
    mcp_check(result, "A_remove_object_shared",
              after1 == (HELD, NONE) and after2 == NONE,
              {"after_scene1": after1, "after_scene2": after2})

    # ----- D ----------------------------------------------------------
    show(s1)
    call("remove_all_objects_from_group", {"group_uuid": g1})
    removed_all = state("Shared2")
    show(s2)
    call("remove_all_objects_from_group", {"group_uuid": g2})
    # The tint is the overlay colour of whichever group is shown: only the
    # cache is compared here.
    mcp_check(result, "D_remove_all_shared",
              removed_all["modifier"] and removed_all["file"]
              and not state("Shared2")["modifier"]
              and not state("Shared2")["file"],
              {"after_scene1": removed_all, "after_scene2": state("Shared2")})

    # ----- B ----------------------------------------------------------
    g1, g2, paths = build()
    call("delete_group", {"group_uuid": g1})
    deleted = (state("Shared"), state("Own"))
    mcp_check(result, "B_delete_group_shared",
              deleted[0]["tint"] == TINT and deleted[1]["tint"] == (1.0,) * 4,
              {"after_delete": deleted})

    # ----- C ----------------------------------------------------------
    g1, g2, paths = build()
    call("clear_solver")
    cleared = (state("Shared"), state("Shared2"), state("Own"))
    mcp_check(result, "C_clear_shared",
              cleared[0] == HELD and cleared[1] == HELD and cleared[2] == NONE,
              {"after_clear": cleared})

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
