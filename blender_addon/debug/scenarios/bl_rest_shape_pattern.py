# File: scenarios/bl_rest_shape_pattern.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Rest Shape, Flat Pattern (UV Map): a shell cut from its UV map
# (core/pattern.py), where the placed pose is only the start.
#
# Two 6 x 4 grids in one SHELL group, placed the same size in zero gravity.
# "Cut" rests in a UV map that is 10% longer along Y, drawn at a quarter of its
# size, so Pattern Scale is 4; its scale and rotation in the scene are not 1.
# "Plain" rests in its Starting Pose.
#
#   A. tool_sets_and_reports: set_rest_shape_source stores the UV map and the
#      scale, and the group listing reports them.
#   B. pattern_is_sent: the scene data holds the pattern in meters with no
#      transform, its UV per triangle, and none for the other piece.
#   C. seam_measures_the_pattern: a seam between the two reads 10% ease, though
#      the placed runs are the same length.
#   D. bad_maps_refused: no such map, a vertex in two places, a flat triangle,
#      a folded map and a SOLID group are refused by name, and store nothing.
#   E. bad_start_refused: Transfer refuses a wrong Pattern Scale, and a start
#      past the Strain Limit; a wider limit passes.
#   F. cloth_takes_its_cut_length: after a short real solve Cut has grown to its
#      pattern's length and Plain kept its own.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The solve is real: the emulator has no elasticity.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

FRAME_COUNT = 24
NX, NY, STEP = 4, 6, 0.1
LONGER, SCALE = 1.1, 4.0


def grid(name, at, scale):
    # Vertex k * NX + i sits at (i, k) * STEP in the world, whatever the scale.
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        [(i * STEP / scale, k * STEP / scale, 0.0) for k in range(NY) for i in range(NX)], [],
        [(k * NX + i, k * NX + i + 1, (k + 1) * NX + i + 1, (k + 1) * NX + i)
         for k in range(NY - 1) for i in range(NX - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location, obj.scale = at, (scale,) * 3
    return obj


def draw_pattern(obj, name, place):
    layer = obj.data.uv_layers.new(name=name)
    for loop in obj.data.loops:
        k, i = divmod(loop.vertex_index, NX)
        layer.uv[loop.index].vector = place(i, k, loop.index)
    return layer


def cut(i, k, _corner=0):
    return (i * STEP / SCALE, k * STEP * LONGER / SCALE)


def length(points):
    return float(np.linalg.norm(points[(NY - 1) * NX:].mean(axis=0) - points[:NX].mean(axis=0)))


def refusal(call):
    try:
        call()
    except Exception as exc:
        return str(exc)
    return ""


try:
    dh = DriverHelpers(pkg, result)
    uuidreg = __import__(pkg + ".core.uuid_registry", fromlist=["get_or_create_object_uuid"])
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    seam_ops = __import__(pkg + ".mesh_ops.seam_ops", fromlist=["add_seam"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene

    piece = grid("Cut", (0.0, 0.0, 0.0), 2.0)
    piece.rotation_euler = (0.0, 0.0, 0.0)
    plain = grid("Plain", (0.6, 0.0, 0.0), 1.0)
    block = grid("Block", (3.0, 0.0, 0.0), 1.0)
    draw_pattern(piece, "Pattern", cut)
    draw_pattern(piece, "Split", lambda i, k, n: (cut(i, k)[0] + 0.5 * (n == 1), cut(i, k)[1]))
    draw_pattern(piece, "Thin", lambda i, k, n: (cut(i, k)[0], 0.0))
    draw_pattern(piece, "Fold", lambda i, k, n: (cut(min(i, 4 - i), k)[0], cut(i, k)[1]))
    draw_pattern(block, "Pattern", cut)
    piece.data.uv_layers.active_index = 1
    uid = uuidreg.get_or_create_object_uuid(piece)
    plain_uid = uuidreg.get_or_create_object_uuid(plain)

    dh.save_blend(PROBE_DIR, "rest_shape_pattern.blend")
    root = dh.configure_state(project_name="rest_shape_pattern", frame_count=FRAME_COUNT)
    root.state.gravity_3d = (0.0, 0.0, 0.0)
    solver = dh.api.solver
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add(piece.name)
    cloth.add(plain.name)
    solid = solver.create_group("Blocks", "SOLID")
    solid.add(block.name)
    raw = next(g for g in dh.groups.iterate_active_object_groups(scene) if g.name == "Cloth")
    row = next(a for a in raw.assigned_objects if a.uuid == uid)

    def pattern(group=cloth, name=piece.name, **values):
        return solver.set_rest_shape_source(
            group_uuid=group.uuid, object_name=name, source="UV_PATTERN", **values)

    # ----- D first: what is refused stores nothing ----------------
    said = {
        "missing": refusal(lambda: pattern(pattern_uv_map="Nope")),
        "split": refusal(lambda: pattern(pattern_uv_map="Split")),
        "thin": refusal(lambda: pattern(pattern_uv_map="Thin")),
        "fold": refusal(lambda: pattern(pattern_uv_map="Fold")),
        "solid": refusal(lambda: pattern(solid, block.name, pattern_uv_map="Pattern")),
    }
    words = {"missing": "no UV map named 'Nope'", "split": "vertex 1 ", "thin": "squashes",
             "fold": "turned over", "solid": "SHELL"}
    dh.record("D_bad_maps_refused",
              all(words[k] in said[k] for k in words) and row.rest_shape_source == "INITIAL",
              {"said": said, "stored": row.rest_shape_source})
    # The flat block is no solid to build: it was there for its refusal.
    solid.delete()
    raw = next(g for g in dh.groups.iterate_active_object_groups(scene) if g.name == "Cloth")
    row = next(a for a in raw.assigned_objects if a.uuid == uid)

    # ----- A: the tool, and what the listing says -----------------
    pattern(pattern_uv_map="Pattern", pattern_scale=SCALE)
    listing = __import__(pkg + ".mcp.handlers.group", fromlist=["get_group_objects"])
    handler = getattr(listing.get_group_objects, "__wrapped__", listing.get_group_objects)
    seen = next(o for o in handler(group_uuid=cloth.uuid)["objects"] if o["name"] == piece.name)
    dh.record("A_tool_sets_and_reports",
              row.rest_shape_source == seen["rest_shape_source"] == "UV_PATTERN"
              and row.pattern_uv_map == seen["pattern_uv_map"] == "Pattern"
              and row.pattern_scale == seen["pattern_scale"] == SCALE,
              {k: seen[k] for k in ("rest_shape_source", "pattern_uv_map", "pattern_scale")})

    # ----- B: what is sent ----------------------------------------
    def entries():
        groups = DriverHelpers.decode_addon_blob(encoder.prepare_upload(bpy.context)[0])
        return {o["uuid"]: o for g in groups if isinstance(g, dict) for o in g.get("object", [])}

    sent = entries()
    flat = np.array([(*cut(i, k), 0.0) for k in range(NY) for i in range(NX)]) * SCALE
    rest = sent[uid].get("rest_vert")
    tri = np.asarray(sent[uid]["face"]).reshape(-1, 3)
    dh.record("B_pattern_is_sent",
              rest is not None and np.allclose(np.asarray(rest).reshape(-1, 3), flat, atol=1e-6)
              and np.allclose(np.asarray(sent[uid]["uv"]).reshape(-1, 3, 2), flat[tri][:, :, :2], atol=1e-6)
              and sent[plain_uid].get("rest_vert") is None,
              {"rest": None if rest is None else np.asarray(rest).reshape(-1, 3)[-1].tolist()})

    # ----- C: a seam is measured on the pattern -------------------
    right = [k * NX + NX - 1 for k in range(NY)]
    left = [k * NX for k in range(NY)]
    pair, index = seam_ops.add_seam(scene, piece, right, plain, left)
    stats = seam_ops.seam_stats(scene, pair, index)
    sign = 1.0 if pair.object_a == piece.name else -1.0
    dh.record("C_seam_measures_the_pattern",
              abs(max(stats["length_a"], stats["length_b"]) - LONGER * (NY - 1) * STEP) < 1e-5
              and abs(sign * stats["ease_percent"] - (10.0 if sign > 0 else 100.0 / 11.0)) < 0.05,
              {k: stats[k] for k in ("length_a", "length_b", "ease_percent")})
    dh.groups.get_addon_data(scene).state.merge_pairs.clear()

    # ----- E: the start against the pattern -----------------------
    row.pattern_scale = 3.0 * SCALE
    wrong_scale = refusal(entries)
    row.pattern_scale = 0.95 * SCALE
    raw.enable_strain_limit, raw.strain_limit_percent = True, 4.0
    past_limit = refusal(entries)
    raw.strain_limit_percent = 8.0
    within = refusal(entries)
    raw.enable_strain_limit = False
    row.pattern_scale = SCALE
    dh.record("E_bad_start_refused",
              "Pattern Scale" in wrong_scale and "Strain Limit" in past_limit
              and piece.name in wrong_scale and piece.name in past_limit and not within,
              {"scale": wrong_scale, "limit": past_limit, "within": within})

    # ----- F: a short real solve ----------------------------------
    data_bytes, param_bytes, _d, _h = encoder.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "rest_shape_pattern:build", timeout=120.0)
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    size = (NY - 1) * STEP
    ends = {}
    for obj in (piece, plain):
        world = dh.read_pc2(dh.find_pc2_for(obj)) * obj.scale[0]
        ends[obj.name] = (length(world[0]), length(world[-1]))
    dh.record("F_cloth_takes_its_cut_length",
              abs(ends["Cut"][0] - size) < 1e-4 and abs(ends["Cut"][1] - LONGER * size) < 0.01 * size
              and abs(ends["Plain"][1] - size) < 0.01 * size,
              {"ends": ends, "cut": LONGER * size, "solver": dh.facade.engine.state.solver.name})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
