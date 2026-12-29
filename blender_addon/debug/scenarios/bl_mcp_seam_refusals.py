# File: scenarios/bl_mcp_seam_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The tailoring tools over MCP: a refused call writes nothing, and they refuse
# what the panel's buttons refuse. Judged by the merge pair read back from
# Blender.
#
#   A. rebuild_without_seams: rebuild_seams on a pair with a stitch and no
#      seam is refused and the stitch is kept.
#   B. auto_notch_writes_nothing: update_seam with a change and auto_notch on
#      runs whose corners differ is refused and the change is not stored.
#   C. corner_degrees: auto_notch takes the corner angle: the bent runs are
#      notched at 35 degrees and refused at 170. Without the angle, two
#      straight runs get one notch at the middle.
#   D. huge_range: a range too long to hold is refused before it is built.
#   E. jobs: every writing tool is refused while a job reads the meshes.
#   F. accept_partial: with one pair holding a broken seam, accept sews the rest and lists
#      the one that failed.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])


def _ribbon(name, points, x0):
    # A one-face-wide strip; its left column is *points*, in order.
    mesh = bpy.data.meshes.new(name + "_mesh")
    n = len(points)
    verts = [(x0 + x, y, 0.0) for x, y in points] + [(x0 + x + 0.2, y, 0.0) for x, y in points]
    mesh.from_pydata(verts, [], [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


import json

try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    groups = __import__(pkg + ".models.groups", fromlist=["x"])
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])
    scene = bpy.context.scene

    straight = [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0)]
    bent = [(0.0, 0.0), (0.0, 0.5), (0.5, 0.5)]
    a = _ribbon("A", straight, 0.0)
    b = _ribbon("B", straight, 1.0)
    c = _ribbon("C", bent, 3.0)
    d = _ribbon("D", bent, 5.0)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    rid = [200]

    def call(name, args=None):
        rid[0] += 1
        return mcp_tool(pkg, url, name, args or {}, request_id=rid[0])[0]

    def refused(got, *words):
        return got.get("status") == "error" and all(w in got.get("message", "") for w in words)

    group = call("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["A", "B", "C", "D"]})
    state = groups.get_addon_data(scene).state

    def pair(x, y):
        return next((p for p in state.merge_pairs if {p.object_a, p.object_b} == {x, y}), None)

    def stored(x, y):
        p = pair(x, y)
        return (p.seams_json, p.cross_stitch_json) if p else ("", "")

    # ----- A --------------------------------------------------------
    snapped = call("snap_to_vertices", {"object_a": "A", "object_b": "B"})
    before = stored("A", "B")
    got = call("rebuild_seams", {"object_a": "A", "object_b": "B"})
    mcp_check(result, "A_rebuild_without_seams_keeps_the_stitch",
              before[1] != "" and refused(got, "no seams") and stored("A", "B") == before,
              {"snapped": snapped, "got": got, "stitch": len(before[1])})

    # ----- B, C ----------------------------------------------------
    sew = {"object_a": "C", "vertices_a": [0, 1, 2], "object_b": "D", "vertices_b": "0-2"}
    sewn = call("sew_seam", sew)
    cd = {"object_a": "C", "object_b": "D", "index": 0}
    wide = call("update_seam", dict(cd, name="Renamed", auto_notch=True, corner_degrees=170))
    held = stored("C", "D")
    mcp_check(result, "B_refused_auto_notch_writes_nothing",
              sewn.get("status") == "success" and refused(wide, "corners")
              and "Renamed" not in held[0],
              {"sewn": sewn, "wide": wide, "seams": held[0]})
    notched = call("update_seam", dict(cd, auto_notch=True, corner_degrees=35))
    mcp_check(result, "C_auto_notch_takes_the_corner_angle",
              notched.get("status") == "success" and '"notches":[[1,1]]' in stored("C", "D")[0],
              {"notched": notched, "seams": stored("C", "D")[0]})

    # ----- D --------------------------------------------------------
    held = stored("C", "D")
    huge = call("sew_seam", dict(sew, vertices_a="0-2000000000"))
    mcp_check(result, "D_a_huge_range_is_refused",
              refused(huge, "more than") and stored("C", "D") == held, huge)

    # ----- E --------------------------------------------------------
    bake._bake_job["active"] = True
    try:
        held = stored("C", "D")
        location = tuple(c.location)
        replies = {
            "sew_seam": call("sew_seam", dict(sew, name="During")),
            "update_seam": call("update_seam", dict(cd, name="During")),
            "remove_seam": call("remove_seam", cd),
            "rebuild_seams": call("rebuild_seams", {"object_a": "C", "object_b": "D"}),
            "bring_pieces_together": call("bring_pieces_together", cd),
            "suggest_seams": call("suggest_seams", {"accept": "all"}),
            "arrange_on": call("arrange_on", {}),
        }
    finally:
        bake._bake_job["active"] = False
    mcp_check(result, "E_writing_tools_refuse_during_a_job",
              all(refused(v, "ake") for v in replies.values())
              and stored("C", "D") == held and tuple(c.location) == location,
              replies)

    # ----- F --------------------------------------------------------
    call("remove_seam", cd)
    # A seam naming a vertex its object lacks stops every rebuild of this pair.
    pair("A", "B").seams_json = json.dumps([{
        "name": "Broken", "a": [0, 99], "b": [0, 1], "reverse": False,
        "notches": [], "stride": 1, "ease": "uniform", "ease_power": 2.0}])
    accepted = call("suggest_seams", {"accept": "all", "min_score": 0.0, "max_ease_percent": 1000})
    found = accepted.get("suggestions") or []
    broken = [s["index"] for s in found if {s["object_a"], s["object_b"]} == {"A", "B"}]
    mcp_check(result, "F_accept_reports_the_pair_it_could_not_sew",
              accepted.get("status") == "success" and broken != []
              and [row["suggestion"] for row in accepted.get("failed", [])] == broken
              and len(accepted.get("sewn", [])) == len(found) - len(broken),
              {"accepted": accepted, "broken": broken})

    # ----- C, straight runs -----------------------------------------
    ab = {"object_a": "A", "object_b": "B", "index": 0}
    pair("A", "B").seams_json = ""
    plain = call("sew_seam", {"object_a": "A", "vertices_a": [0, 1, 2], "object_b": "B", "vertices_b": "0-2"})
    held = stored("A", "B")
    asked = call("update_seam", dict(ab, auto_notch=True, corner_degrees=35))
    kept = stored("A", "B") == held
    middle = call("update_seam", dict(ab, auto_notch=True))
    mcp_check(result, "C_straight_runs_take_a_middle_notch_unless_corners_are_asked_for",
              plain.get("status") == "success" and refused(asked, "corners") and kept
              and middle.get("status") == "success" and '"notches":[[1,1]]' in stored("A", "B")[0],
              {"sewn": plain, "asked": asked, "middle": middle, "seams": stored("A", "B")[0]})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
