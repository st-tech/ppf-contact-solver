# File: scenarios/bl_mcp_bake_across_first_save.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A bake running while an unsaved file is saved for the first time.
#
# The solve of an unsaved file is kept in the temporary folder, and its first
# save moves every cache file to data/<name>/ beside the .blend. A bake reads
# one PC2 frame per step from the path it queued, so a save between two steps
# moved the file away under it.
#
#   A. bake_follows_the_first_save: bake_group_animation, one step, the first
#      save, then the rest of the bake: the bake ends with INFO and a shape
#      key per cached frame, the object leaves its group, and no cache file
#      is left in either folder.
#
# No server, no solver: the cache is written through the add-on's own PC2
# writer, and each bake frame is given 50 ms so one step keys one frame.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, tempfile, time, types
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

folder = tempfile.mkdtemp(prefix="ppf_bake_first_save_")
mcp_mod = None
try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    groups = imp(".models.groups")
    bake_ops = imp(".ui.dynamics.bake_ops")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    unsaved = bpy.data.filepath == ""
    scene = bpy.context.scene

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def call(name, **arguments):
        envelope, _resp = mcp_call(
            pkg, url, "tools/call", {"name": name, "arguments": arguments})
        return (mcp_tool_payload(envelope),
                bool((envelope.get("result") or {}).get("isError")))

    FRAMES = 6
    scene.frame_set(1)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3)
    obj = bpy.context.object
    obj.name = "Sheet"
    created, _ = call("create_group")
    uuid = created["group_uuid"]
    call("set_group_type", group_uuid=uuid, type="SHELL")
    call("add_objects_to_group", group_uuid=uuid, object_names=["Sheet"])
    group = groups.get_active_group_by_uuid(scene, uuid)
    temp_path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
    os.makedirs(os.path.dirname(temp_path), exist_ok=True)
    n = len(obj.data.vertices)
    pc2.write_pc2(temp_path, [np.full((n, 3), f * 0.1, dtype=np.float32)
                              for f in range(FRAMES)])
    pc2.setup_mesh_cache_modifier(obj, temp_path, frame_start=1.0)

    real_frame = bake_ops._process_one_frame

    def slow_frame(entry):
        time.sleep(0.05)
        return real_frame(entry)

    bake_ops._process_one_frame = slow_frame

    class Stepped(bake_ops._ModalBakeBase):
        def report(self, level, message):
            self.reports.append((sorted(level), message))

    op = Stepped()
    op.reports = []
    tick = types.SimpleNamespace(type="TIMER")
    try:
        payload, failed = call("bake_group_animation", group_uuid=uuid,
                               object_name="Sheet")
        first = op.modal(bpy.context, tick) if not failed else set()
        done_before_save = bake_ops._bake_job["total_frames_processed"]
        blend = os.path.join(folder, "first.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        saved_path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        steps = 0
        while bake_ops.is_bake_running() and steps < 200:
            op.modal(bpy.context, tick)
            steps += 1
    finally:
        bake_ops._process_one_frame = real_frame
        if bake_ops.is_bake_running():
            bake_ops._abort_job()
            bake_ops._reset_job()
    keys = obj.data.shape_keys
    n_keys = len(keys.key_blocks) if keys is not None else 0
    mcp_check(result, "A_bake_follows_the_first_save",
              unsaved and not failed and "RUNNING_MODAL" in first
              and 0 < done_before_save < FRAMES
              and op.reports and op.reports[-1][0] == ["INFO"]
              and n_keys == FRAMES and len(group.assigned_objects) == 0
              and obj.modifiers.get(pc2.MODIFIER_NAME) is None
              and not os.path.exists(temp_path) and not os.path.exists(saved_path),
              {"unsaved": unsaved, "reply": str(payload)[:300],
               "first": sorted(first), "done_before_save": done_before_save,
               "reports": op.reports, "shape_keys": n_keys,
               "assigned": len(group.assigned_objects),
               "temp_path": [temp_path, os.path.exists(temp_path)],
               "saved_path": [saved_path, os.path.exists(saved_path)]})

    call("delete_all_groups")
    mcp_mod.stop_mcp_server()
    mcp_mod = None

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
    if mcp_mod is not None:
        mcp_mod.stop_mcp_server()
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
