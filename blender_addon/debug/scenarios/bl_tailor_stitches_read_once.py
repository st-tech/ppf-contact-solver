# File: scenarios/bl_tailor_stitches_read_once.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One call that lays stitches reads each piece once, and seam selection looks up its
# edges instead of going through all of them. No solve is needed.
#
#   A. read_once: a topstitch, a bar tack and a buttonhole each read a piece at most
#      once, and make the points they make when every part of them reads it anew.
#   B. read_anew: the next call sees a UV map that was changed in between, also after
#      a refused call.
#   C. seam_selected: Select Seam selects the run and its edges and nothing else, in
#      Object Mode and in Edit Mode, whatever was selected before.
#   D. suggested: Find Seams places each piece once, however many seams it finds.

from __future__ import annotations

from . import _finished_lib as fl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
try:
    fasten_ops, stitch_ops = mod("mesh_ops.fasten_ops"), mod("mesh_ops.stitch_ops")
    seams.add_seam(scene, a, col_a(4), b, col_b(0), name="ab")
    layer = a.data.uv_layers.new(name="Pattern")

    def lay_out(scale):
        for loop in a.data.loops:
            x, y, _z = a.data.vertices[loop.vertex_index].co
            layer.uv[loop.index].vector = (x * scale, y * scale)

    lay_out(1.0)
    ops.add_finished_view(scene)
    reads, real = [], fasten_ops._triangles_now

    def noted(scene, piece):
        reads.append(piece.name)
        return real(scene, piece)

    fasten_ops._triangles_now = noted

    def points(name):
        return [[round(x, 7) for x in v.co] for v in scene.objects[name].data.vertices]

    calls = {
        "topstitch": lambda: stitch_ops.topstitch(scene, a, runs=[col_a(0)], name=""),
        "bar_tack": lambda: stitch_ops.bar_tack(scene, a, (0.1, 0.3), (0.12, 0.3)),
        "buttonhole": lambda: stitch_ops.buttonhole(scene, a, (0.2, 0.5), (0.23, 0.5)),
    }
    seen, laid = {}, {}
    for name, call in calls.items():
        reads.clear()
        laid[name] = call()["object"]
        most = max(reads.count(piece) for piece in set(reads))
        got = points(laid[name])
        held, fasten_ops._read = fasten_ops._read, [None]
        plain = getattr(stitch_ops, name).__wrapped__
        again = {"topstitch": lambda: plain(scene, a, runs=[col_a(0)], name=laid[name]),
                 "bar_tack": lambda: plain(scene, a, (0.1, 0.3), (0.12, 0.3), name=laid[name]),
                 "buttonhole": lambda: plain(scene, a, (0.2, 0.5), (0.23, 0.5), name=laid[name])}[name]
        reads.clear()
        again()
        fasten_ops._read = held
        seen[name] = [most, max(reads.count(piece) for piece in set(reads)), len(got), got == points(laid[name])]
    mcp_check(result, "A_read_once",
              all(once == 1 and anew > 1 and count and same for once, anew, count, same in seen.values()), seen)

    # ----- B --------------------------------------------------------
    said = refuses(lambda: stitch_ops.topstitch(scene, a, runs=[[0]]))
    before = points(laid["topstitch"])
    lay_out(2.0)
    stitch_ops.topstitch(scene, a, runs=[col_a(0)], name=laid["topstitch"])
    after = points(laid["topstitch"])
    ratio = max(p[1] for p in after) / max(p[1] for p in before)
    mcp_check(result, "B_read_anew", bool(said) and fasten_ops._read == [None] and abs(ratio - 2.0) < 0.05,
              {"said": said, "ratio": ratio})

    # ----- C --------------------------------------------------------
    def selected(obj):
        mesh = obj.data
        return ([v.index for v in mesh.vertices if v.select],
                sorted(tuple(sorted(e.vertices)) for e in mesh.edges if e.select),
                [p.index for p in mesh.polygons if p.select])

    run = col_a(4)
    wanted = (sorted(run), sorted(tuple(sorted(e)) for e in zip(run, run[1:])), [])
    ops.remove_finished_view(scene)
    got = {}
    for state_, value in (("none", False), ("all", True)):
        for part in (a.data.vertices, a.data.edges, a.data.polygons):
            part.foreach_set("select", [value] * len(part))
        seams._select_chain(a, run)
        got["object " + state_] = selected(a)
        bpy.context.view_layer.objects.active = a
        a.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT" if value else "DESELECT")
        seams._select_chain(a, run)
        bpy.ops.object.mode_set(mode="OBJECT")
        got["edit " + state_] = selected(a)
    mcp_check(result, "C_seam_selected", all(value == wanted for value in got.values()), got)

    # ----- D --------------------------------------------------------
    seams.remove_seam(scene, next(p for p in state.merge_pairs if seams.read_seams(p)), 0)
    placed, real_world = [], seams._world_array

    def counted(scene, obj):
        placed.append(obj.name)
        return real_world(scene, obj)

    seams._world_array = counted
    found = seams.suggest_seams(scene)
    seams._world_array = real_world
    pieces = len(group.assigned_objects)
    mcp_check(result, "D_suggested", len(found) > 1 and len(placed) == len(set(placed)) == pieces,
              {"found": [[f["object_a"], f["object_b"], f["through_body"]] for f in found], "placed": placed})
except Exception:
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + fl.FINISHED_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
