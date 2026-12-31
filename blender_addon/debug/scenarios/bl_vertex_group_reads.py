# File: scenarios/bl_vertex_group_reads.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One encode reads each mesh's vertex groups ONCE, however many pins it has.
#
# Blender hands vertex-group membership out one vertex at a time, and an
# encode asks for every pin several times (topology summary, stitch checks,
# pin payloads). A read per question grows with pins times vertices, which on
# a garment with a dozen pins was most of a Transfer. This counts the passes
# over a mesh's vertices rather than timing them.
#
# Subtests:
#   A. one_pass_per_pinned_mesh: a topology summary and a whole upload each
#      pass over each pinned mesh once, a parameter encode at most once.
#   B. same_members_as_outside: inside the shared read every group, pinned or
#      not and overlapping or not, holds the vertices a read outside it gives.
#   C. next_call_sees_edits: a vertex added to a pin's group, and a group
#      added and pinned, show in the next encode.
#   D. refusal_ends_the_shared_read: after an encode that raises, nothing
#      stays held.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Encodes only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    utils = __import__(pkg + ".core.utils", fromlist=["get_vertices_in_group"])
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    mesh_mod = __import__(pkg + ".core.encoder.mesh",
                          fromlist=["compute_mesh_hash"])
    params_mod = __import__(pkg + ".core.encoder.params",
                            fromlist=["encode_param"])

    plane = dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "vertex_group_reads.blend")
    dh.configure_state(project_name="vertex_group_reads", frame_count=6)
    scene = bpy.context.scene

    def grid(name, x):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8,
                                        location=(x, 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = name
        return obj

    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    objects = [grid("GridA", 3.0), grid("GridB", 6.0)]
    for obj in objects:
        cloth.add(obj.name)
        n = len(obj.data.vertices)
        # A group no pin names, overlapping the pinned ones.
        obj.vertex_groups.new(name="bone").add(list(range(0, n, 2)), 0.5, "REPLACE")
        for k in range(4):
            obj.vertex_groups.new(name=f"P{k}").add(
                list(range(k, n, 7 + k)), 1.0, "REPLACE")
            cloth.create_pin(obj.name, f"P{k}")

    passes = []
    # The walk that both the whole read and the one in steps run.
    real_read = utils._read_vertex_groups_steps

    def counting_read(obj, wanted):
        passes.append(obj.name)
        return (yield from real_read(obj, wanted))

    utils._read_vertex_groups_steps = counting_read
    counts = {}
    for label, run_it in (
        ("mesh_hash", lambda: mesh_mod.compute_mesh_hash(bpy.context)),
        ("param", lambda: params_mod.encode_param(bpy.context)),
        ("upload", lambda: encoder.prepare_upload(bpy.context)),
    ):
        passes.clear()
        run_it()
        counts[label] = sorted(passes)
    utils._read_vertex_groups_steps = real_read
    dh.record(
        "A_one_pass_per_pinned_mesh",
        all(sorted(set(v)) == v for v in counts.values())
        and all({"GridA", "GridB"} <= set(counts[k])
                for k in ("mesh_hash", "upload")),
        {"passes": counts},
    )

    differs = []
    for obj in objects:
        outside = {vg.name: utils.get_vertices_in_group(obj, vg)
                   for vg in obj.vertex_groups}
        with utils.vertex_group_reads():
            inside = {vg.name: utils.get_vertices_in_group(obj, vg)
                      for vg in reversed(list(obj.vertex_groups))}
        if inside != outside:
            differs.append(obj.name)
    dh.record("B_same_members_as_outside",
              not differs and utils._group_reads is None,
              {"differs": differs})

    target = objects[0]
    before = encoder.prepare_upload(bpy.context)
    missing = next(v.index for v in target.data.vertices
                   if v.index not in utils.get_vertices_in_group(
                       target, target.vertex_groups["P1"]))
    target.vertex_groups["P1"].add([missing], 1.0, "REPLACE")
    edited = encoder.prepare_upload(bpy.context)
    target.vertex_groups.new(name="Late").add([0, 1, 2], 1.0, "REPLACE")
    cloth.create_pin(target.name, "Late")
    pinned = encoder.prepare_upload(bpy.context)
    dh.record(
        "C_next_call_sees_edits",
        before[2] != edited[2] and edited[2] != pinned[2],
        {"hashes": [before[2][:12], edited[2][:12], pinned[2][:12]]},
    )

    target.vertex_groups["Late"].remove([0, 1, 2])
    try:
        encoder.prepare_upload(bpy.context)
        refusal = ""
    except Exception as exc:
        refusal = f"{type(exc).__name__}: {exc}"
    held_after = utils._group_reads
    target.vertex_groups["Late"].add([3], 1.0, "REPLACE")
    with utils.vertex_group_reads():
        late = utils.get_vertices_in_group(target, target.vertex_groups["Late"])
    dh.record("D_refusal_ends_the_shared_read",
              "Late" in refusal and held_after is None and late == [3],
              {"refusal": refusal[:300], "late": late})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
