# File: scenarios/bl_merge_pairs_read_groups_once.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The merge pairs of a scene read the members of its groups once.
#
# Whether a pair can ship and whether it is welded depends on the group type of
# its two objects. Asked pair by pair, each question walked every object of
# every group, three times a pair in a Transfer and once a pair in a fetched
# frame. This counts those walks. No solver runs.
#
# Subtests:
#   A. encode_reads_once: the parameters' stitches.
#   B. fetched_frame_reads_once: the stitches a frame closes.
#   C. checks_read_once: the welds of the start check and the stitches of the
#      blocked-start report.
#   D. welds_as_asked_alone: each encoded pair is welded or not as
#      ``pair_welds`` says when asked about it alone, over a welded pair, a
#      plain one and one a collider is part of.
#   E. refusal_as_asked_alone: a pair whose object left its group stops the
#      encode with its own reason.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Reads the scene only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
merge = mod("mesh_ops.merge_ops")
params = mod("core.encoder.params")

try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "merge_pairs.blend")
    sheets = []
    for i in range(8):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(3.0 * (i // 2), 0.0, 2.0 * (i % 2)))
        bpy.context.object.name = f"Piece{i}"
        sheets.append(bpy.context.object.name)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    still = dh.api.solver.create_group("Still", "STATIC")
    for name in sheets[:7]:
        cloth.add(name)
    still.add(sheets[7])
    for i in range(0, 8, 2):
        dh.api.solver.snap(sheets[i], sheets[i + 1])
    scene = bpy.context.scene
    state = dh.groups.get_addon_data(scene).state
    pairs = state.merge_pairs
    for pair, weld in zip(pairs, (True, False, True, True)):
        pair.weld = weld

    walks = []
    plain = merge._member_types

    def counted(scene):
        walks.append(1)
        return plain(scene)

    def walks_of(fn):
        walks.clear()
        fn()
        return len(walks)

    alone = [merge.pair_welds(scene, pair) for pair in pairs]
    merge._member_types = counted
    try:
        entries = []
        encode = walks_of(lambda: entries.extend(params._encode_cross_stitch(bpy.context)))
        fetched = walks_of(lambda: mod("core.client")._stitches_to_close(bpy.context, {}))
        welds = walks_of(lambda: list(mod("core.start_check")._weld_sets(bpy.context, state, [], [])))
        rows = walks_of(lambda: mod("core.start_blocked").stitch_rows(bpy.context, [], []))
    finally:
        merge._member_types = plain
    dh.record("A_encode_reads_once", len(pairs) == 4 and encode == 1, {"pairs": len(pairs), "walks": encode})
    dh.record("B_fetched_frame_reads_once", fetched == 1, {"walks": fetched})
    dh.record("C_checks_read_once", welds == 1 and rows == 1, {"start_check": welds, "start_blocked": rows})
    dh.record("D_welds_as_asked_alone",
              [e["weld"] for e in entries] == alone and set(alone) == {True, False},
              {"encoded": [e["weld"] for e in entries], "alone": alone})

    group = next(g for g in dh.groups.iterate_active_object_groups(scene) if g.object_type == "SHELL")
    next(a for a in group.assigned_objects if a.name == sheets[2]).included = False
    want = merge.merge_pair_problem(scene, pairs[1])
    said = ""
    try:
        params._encode_cross_stitch(bpy.context)
    except ValueError as exc:
        said = str(exc)
    dh.record("E_refusal_as_asked_alone", bool(want) and want in said, {"said": said})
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
