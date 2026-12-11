# File: scenarios/bl_mcp_shared_mesh_bake.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A bake does not write into a mesh another object shares.
#
# Background: Assigning a Linked Duplicate is refused, and so is a Transfer
# with one. A mesh that became shared after its object was assigned (an
# Alt-D, or a data-block relinked) still reached the bake tools, which write
# the baked pose into the mesh (Bake Single Frame) or lay shape keys over it
# (Bake Animation): the sibling, in no group, moved or played the simulation.
#
#   A. single_frame_refused: bake_group_single_frame is refused naming the
#      sibling; the sibling's vertices, the group and the cache are as before.
#   B. bake_all_single_frame_refused: the same for the Bake All button.
#   C. bake_animation_refused: bake_group_animation is refused and the
#      sibling gains no shape key.
#   D. single_user_bakes: once the mesh is single-user the same call is
#      accepted: the object leaves its group with the pose baked.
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

_rid = [1400]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import os
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    mesh = bpy.data.meshes.new("Cloth")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    cloth = bpy.data.objects.new("Cloth", mesh)
    bpy.context.scene.collection.objects.link(cloth)
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Cloth"]})
    key = pc2.object_pc2_key(cloth)
    path = pc2.get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rest = np.array([v.co[:] for v in mesh.vertices], dtype=np.float32)
    up = np.array([0, 0, 1], dtype=np.float32)
    pc2.write_pc2(path, [rest + up, rest + 2 * up])
    pc2.setup_mesh_cache_modifier(cloth, path, frame_start=1.0)
    bpy.context.scene.frame_set(2)

    # The mesh becomes shared after the object was assigned.
    sibling = bpy.data.objects.new("Sibling", mesh)
    bpy.context.scene.collection.objects.link(sibling)

    def sibling_state():
        sib = bpy.data.objects["Sibling"]
        return ([tuple(round(c, 4) for c in v.co) for v in sib.data.vertices],
                sib.data.shape_keys is not None)

    def members():
        return sorted(a.name for g in groups_mod.iterate_active_object_groups(
            bpy.context.scene) for a in g.assigned_objects)

    before = (sibling_state(), members(),
              bpy.data.objects["Cloth"].modifiers.get(pc2.MODIFIER_NAME) is not None,
              os.path.exists(path))
    single = call("bake_group_single_frame",
                  {"group_uuid": group, "object_name": "Cloth"})
    after_single = (sibling_state(), members(),
                    bpy.data.objects["Cloth"].modifiers.get(pc2.MODIFIER_NAME) is not None,
                    os.path.exists(path))
    mcp_check(result, "A_single_frame_refused",
              single.get("status") == "error" and "Sibling" in single.get("message", "")
              and after_single == before, {"reply": single, "before": before,
                                           "after": after_single})
    every = call("bake_all_single_frame")
    after_every = (sibling_state(), members(),
                   bpy.data.objects["Cloth"].modifiers.get(pc2.MODIFIER_NAME) is not None,
                   os.path.exists(path))
    mcp_check(result, "B_bake_all_single_frame_refused",
              every.get("status") == "error" and after_every == before,
              {"reply": every, "after": after_every})
    animated = call("bake_group_animation",
                    {"group_uuid": group, "object_name": "Cloth"})
    after_animated = (sibling_state(), members(),
                      bpy.data.objects["Cloth"].modifiers.get(pc2.MODIFIER_NAME) is not None,
                      os.path.exists(path))
    mcp_check(result, "C_bake_animation_refused",
              animated.get("status") == "error" and after_animated == before,
              {"reply": animated, "after": after_animated})

    # D: single-user, the same call is accepted.
    cloth = bpy.data.objects["Cloth"]
    cloth.data = cloth.data.copy()
    done = call("bake_group_single_frame",
                {"group_uuid": group, "object_name": "Cloth"})
    mcp_check(result, "D_single_user_bakes",
              done.get("status") == "success" and members() == []
              and sibling_state() == before[0],
              {"reply": done, "members": members()})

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
