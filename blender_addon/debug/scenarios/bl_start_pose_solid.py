# File: scenarios/bl_start_pose_solid.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# check_start_pose on Solid groups, held to the build's own answer: for each
# scene the check is asked, then the scene is built on the server. The Solid is
# a lumpy block whose faces are non-planar quads.
#
#   A. same_surface: a TetGen Solid clear of the sheet is clean, builds, and
#      the triangles the solver got are Blender's loop triangles.
#   B. near: inside the two Contact Offsets it is too close and refused; just
#      outside them it is clean and builds.
#   C. crossing: through the sheet it is reported and refused.
#   D. ftetwild: an fTetWild Solid is named with what to do, never clean.
#   E. unproven: a pinned TetGen Solid and an open one are never clean.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)
NOT_PARALLELIZABLE = True


_DRIVER_BODY = r"""
import glob
import math
import os
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT_NAME = "<<PROJECT_NAME>>"
PROJECT_ROOT = "<<PROJECT_ROOT>>"


def session_dir():
    hits = [os.path.dirname(p) for p in glob.glob(
        os.path.join(PROJECT_ROOT, "**", "session", "info.toml"), recursive=True)]
    hits.sort(key=os.path.getmtime, reverse=True)
    return hits[0]


def try_build(label):
    try:
        data_bytes, param_bytes = dh.encode_payload()
        dh.build_and_wait(data_bytes, param_bytes, message="solid:" + label, timeout=240.0)
    except (RuntimeError, ValueError) as error:
        return False, str(error)
    return True, ""


def pairs(rows):
    return sorted(sorted((row["a"], row["b"])) for row in rows)


def shapes(points, tris):
    return sorted(sorted(tuple(round(float(c), 5) for c in points[v]) for v in t) for t in tris)


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 4

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8, size=1.0)
    sheet = bpy.context.object
    sheet.name = "Sheet"
    bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.0, 0.0, 0.3))
    block = bpy.context.object
    block.name = "Block"
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(block.data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=3, use_grid_fill=True)
    for v in bm.verts:
        n = v.co.normalized()
        v.co += n * 0.012 * math.sin(61.0 * v.co.x + 37.0 * v.co.y + 53.0 * v.co.z)
    bm.to_mesh(block.data)
    bm.free()
    lowest = min(v.co.z for v in block.data.vertices)

    dh.save_blend(PROBE_DIR, "start_solid.blend")
    root = dh.configure_state(project_name=PROJECT_NAME, frame_count=4)
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_group_slot_index"])
    addon_root = dh.groups.get_addon_data(scene)

    def make(name, kind, obj_name, offset):
        group = dh.api.solver.create_group(name, kind)
        group.add(obj_name)
        rna = getattr(addon_root, "object_group_%d" % groups_mod.get_group_slot_index(scene, group.uuid))
        rna.use_group_bounding_box_diagonal = False
        rna.contact_gap = 0.001
        rna.contact_offset = offset
        return group, rna

    _, cloth = make("Cloth", "SHELL", "Sheet", 0.003)
    cloth.enable_strain_limit = False
    solid, block_group = make("Jelly", "SOLID", "Block", 0.003)
    assigned = block_group.assigned_objects[0]
    assigned.tet_backend = "TETGEN"

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    check = dh.api.solver.check_start_pose
    start_check = __import__(pkg + ".core.start_check", fromlist=["summary"])

    def lift(gap):
        # The lowest point of the block *gap* above the sheet.
        block.location = (0.0, 0.0, gap - lowest)
        bpy.context.view_layer.update()

    def ask(label):
        report = check()
        built, text = try_build(label)
        return {"report": report, "said": start_check.summary(report), "built": built, "error": text[-400:]}

    lift(0.1)
    got = ask("clear")
    sent = {}
    if got["built"]:
        folder = os.path.join(session_dir(), "bin")
        tri = np.fromfile(folder + "/tri.bin", "u8").astype(int).reshape(-1, 3)
        vert = np.fromfile(folder + "/vert.bin", "f8").reshape(-1, 3)
        move = np.fromfile(folder + "/displacement.bin", "f8").reshape(-1, 3)
        dmap = np.fromfile(folder + "/vert_dmap.bin", "u4").astype(int)
        vert = vert + move[dmap]
        block.data.calc_loop_triangles()
        matrix = block.matrix_world
        # The solver is Y up.
        mine = [(p.x, p.z, -p.y) for p in (matrix @ v.co for v in block.data.vertices)]
        want = shapes(mine, [t.vertices for t in block.data.loop_triangles])
        # The solver's triangles object by object; one is the block's.
        parts = [shapes(vert, tri[dmap[tri[:, 0]] == k]) for k in np.unique(dmap[tri[:, 0]])]
        sent = {"want": len(want), "have": [len(p) for p in parts], "same": want in parts}
        dh.run_and_wait()
    dh.record("A_same_surface",
              got["report"]["clean"] and got["built"] and sent.get("same", False),
              {**got, "sent": sent})

    lift(0.0045)
    near = ask("near")
    lift(0.0065)
    apart = ask("apart")
    if apart["built"]:
        dh.run_and_wait()
    dh.record("B_near",
              pairs(near["report"]["too_close"]) == [["Block", "Sheet"]]
              and not near["built"] and "too close" in near["error"]
              and apart["report"]["clean"] and apart["built"],
              {"near": near, "apart": apart})

    lift(-0.05)
    got = ask("crossing")
    dh.record("C_crossing",
              pairs(got["report"]["crossing"]) == [["Block", "Sheet"]]
              and not got["built"] and "self-intersection" in got["error"], got)

    lift(0.1)
    assigned.tet_backend = "FTETWILD"
    report = check()
    said = start_check.summary(report)
    dh.record("D_ftetwild",
              not report["clean"] and report.get("remeshed_solids") == ["Block"]
              and "TetGen" in report["not_checked"][0] and "to TetGen" in said,
              {"report": report, "said": said})

    assigned.tet_backend = "TETGEN"
    block.vertex_groups.new(name="Top").add([0, 1], 1.0, "REPLACE")
    solid.create_pin("Block", "Top")
    pinned = check()
    block_group.pin_vertex_groups.remove(0)
    bm = bmesh.new()
    bm.from_mesh(block.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[0]], context="FACES_ONLY")
    bm.to_mesh(block.data)
    bm.free()
    bpy.context.view_layer.update()
    opened = ask("open")
    dh.record("E_unproven",
              not pinned["clean"] and pinned["not_checked_names"] == ["Block"]
              and not opened["report"]["clean"] and opened["report"]["not_checked_names"] == ["Block"]
              and not opened["built"],
              {"pinned": pinned, "open": opened})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
        .replace("<<PROJECT_NAME>>", ctx.project_name)
        .replace("<<PROJECT_ROOT>>", ctx.project_root.replace("\\", "/"))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
