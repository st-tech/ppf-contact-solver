# File: scenarios/bl_compat_releases.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A file written by a released add-on, stored the way that add-on stored it
# (the system-property store its own properties used), opens with its settings
# carried forward or told, then transfers and runs.
#
#   A. strain_limit_told -- a fraction the releases since dropped is named in
#      the console, and the value in use stays.
#   B. ftetwild_told -- the same for a group's fTetWild settings.
#   C. pin_keys_restored -- pin keys held only by the add-on's saved copy are
#      on the mesh again.
#   D. ssh_type_kept -- a connection set up for SSH with the Type untouched is
#      still SSH, and a stored container name is left alone.
#   E. container_said -- a Docker connection with no stored container is told
#      about the old default name.
#   F. cache_renamed -- a cache named after its object is found under the UUID.
#   G. version_stamped -- the opened scene carries the data version, a second
#      open carries nothing, and an SSH field typed in a stamped scene moves
#      no Type.
#   H. transfers_and_runs -- the carried scene builds, runs and fetches.
#   I. frame_one_keys_read -- a mesh with no anchor marker and a frame-1 vertex
#      key counts as anchored.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
PLATFORMS = ("linux", "darwin")

_DRIVER_BODY = r"""
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    dh = DriverHelpers(pkg, result)
    compat = __import__(pkg + ".core.compat", fromlist=["x"])
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    console_mod = __import__(pkg + ".models.console", fromlist=["console"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=0.5,
                                    location=(0.0, 0.0, 1.0))
    sheet = bpy.context.view_layer.objects.active
    sheet.name = "Sheet"
    sheet.vertex_groups.new(name="Pin").add([0, 1], 1.0, "REPLACE")
    path = os.path.join(PROBE_DIR, "compat_releases.blend")
    dh.save_blend(PROBE_DIR, "compat_releases.blend")
    root = dh.configure_state(project_name="compat_releases", frame_count=10)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")
    cloth.create_pin("Sheet", "Pin")

    def stored(owner):
        return owner.bl_system_properties_get(do_create=True)

    def shell():
        data = dh.groups.get_addon_data(bpy.context.scene)
        return next(g for g in dh.groups.iterate_object_groups(bpy.context.scene)
                    if g.active and g.object_type == "SHELL")

    group = shell()
    # What Make Keyframe adds: the pin's motion is the mesh's vertex keys.
    group.pin_vertex_groups[0].operations.add().op_type = "EMBEDDED_MOVE"
    stored(group)["enable_strain_limit"] = True
    stored(group)["strain_limit"] = 0.03
    group.property_unset("strain_limit_percent")
    stored(group)["ftetwild_override_epsilon"] = True
    stored(group)["ftetwild_epsilon"] = 0.002
    rest = [tuple(v.co) for v in sheet.data.vertices]
    # Both pinned vertices, so the pin moves without stretching the sheet.
    moved = [{"data_path": f"vertices[{v}].co", "array_index": 2,
              "points": [{"frame": 1, "value": rest[v][2]},
                         {"frame": 8, "value": rest[v][2] + 0.2}]}
             for v in (0, 1)]
    state = dh.groups.get_addon_data(bpy.context.scene).state
    stored(state)["saved_pin_keyframes"] = [{
        "object_name": "Sheet", "object_uuid": group.assigned_objects[0].uuid,
        "vertex_group": "Pin", "fcurves": moved}]
    ssh = dh.groups.get_addon_data(bpy.context.scene).ssh_state
    ssh.property_unset("server_type")
    ssh.host = "solver.example.com"
    scene = bpy.context.scene
    if compat.VERSION_KEY in scene.keys():
        del scene[compat.VERSION_KEY]
    bpy.ops.wm.save_mainfile(filepath=path)

    said = []
    console = console_mod.console
    real_write = console.write
    console.write = lambda text, *a, **k: said.append(str(text))
    try:
        bpy.ops.wm.open_mainfile(filepath=path)
    finally:
        console.write = real_write

    sheet = bpy.data.objects["Sheet"]
    group = shell()
    ssh = dh.groups.get_addon_data(bpy.context.scene).ssh_state
    assigned = group.assigned_objects[0]
    told = " ".join(said)
    dh.record("A_strain_limit_told",
              "Strain Limit 3%" in told
              and abs(group.strain_limit_percent - 5.0) < 1e-4,
              {"percent": group.strain_limit_percent, "said": said})
    dh.record("B_ftetwild_told",
              "epsilon=0.002" in told and not assigned.ftetwild_override_epsilon,
              {"override": assigned.ftetwild_override_epsilon, "said": said})
    keys = sorted(
        (float(p.co[0]), round(float(p.co[1]), 4))
        for c in utils.get_id_fcurves(sheet.data)
        if c.data_path == "vertices[0].co" and c.array_index == 2
        for p in c.keyframe_points)
    dh.record("C_pin_keys_restored",
              keys == [(1.0, round(rest[0][2], 4)), (8.0, round(rest[0][2] + 0.2, 4))],
              {"keys": keys, "said": said})
    dh.record("D_ssh_type_kept",
              ssh.server_type == "CUSTOM" and ssh.host == "solver.example.com",
              {"type": ssh.server_type})

    ssh.server_type = "DOCKER"
    ssh.property_unset("container")
    bpy.context.scene.pop(compat.VERSION_KEY, None)
    noted = []
    console.write = lambda text, *a, **k: noted.append(str(text))
    try:
        compat.migrate_scene(bpy.context.scene, console)
    finally:
        console.write = real_write
    dh.record("E_container_said", any("ppf-dev" in t for t in noted), {"said": noted})

    ssh.property_unset("server_type")
    again = []
    console.write = lambda text, *a, **k: again.append(str(text))
    try:
        compat.migrate_scene(bpy.context.scene, console)
    finally:
        console.write = real_write
    dh.record("G_version_stamped",
              compat.scene_version(bpy.context.scene) == compat.DATA_VERSION
              and not again and "server_type" not in ssh.keys(),
              {"said": again})

    uid = dh.groups.get_addon_data(bpy.context.scene)
    old_cache = pc2.get_pc2_path(sheet.name)
    os.makedirs(os.path.dirname(old_cache), exist_ok=True)
    with open(old_cache, "wb") as f:
        f.write(b"old solve")
    new_cache = pc2.get_pc2_path(pc2.object_pc2_key(sheet))
    renamed = not os.path.exists(old_cache) and os.path.exists(new_cache)
    dh.record("F_cache_renamed", renamed, {"old": old_cache, "new": new_cache})
    if os.path.exists(new_cache):
        os.remove(new_cache)

    animation = __import__(pkg + ".core.animation", fromlist=["x"])
    old_mesh = bpy.data.meshes.new("Anchored")
    old_mesh.from_pydata([(0.0, 0.0, 0.0)], [], [])
    anchored = bpy.data.objects.new("Anchored", old_mesh)
    bpy.context.scene.collection.objects.link(anchored)
    bare = animation._has_frame_one_geometry_keys(anchored)
    old_mesh.vertices[0].keyframe_insert("co", frame=1)
    dh.record("I_frame_one_keys_read",
              not bare and animation._has_frame_one_geometry_keys(anchored),
              {"bare": bare})
    bpy.data.objects.remove(anchored)

    root = dh.groups.get_addon_data(bpy.context.scene)
    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "compat_releases:build",
                      data_hash=dh.encoder_mesh.compute_data_hash(bpy.context))
    dh.run_and_wait()
    dh.force_frame_query(expected_frames=10)
    dh.fetch_and_drain()
    solved = dh.read_pc2(dh.find_pc2_for(bpy.data.objects["Sheet"]))
    last = solved[-1]
    rise = float(last[0][2]) - float(solved[0][0][2])
    dh.record("H_transfers_and_runs", len(solved) >= 9 and rise > 0.05,
              {"frames": len(solved), "pin_rise": rise})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
