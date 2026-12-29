# File: scenarios/bl_mcp_seam_edits.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The tailoring tools and the Sew Seam node after the meshes or names change.
# Judged by the merge pair read back from Blender.
#
#   A. resew_the_other_way: the same runs with B given backwards turn the seam.
#   C. names_and_numbers: a blank seam name and an index below -1 are refused.
#   D. suggest_keeps_to_the_named: a named object that is no cloth is refused.
#   E. a_hidden_piece_stays: bring_pieces_together refuses a disabled object.
#   F. grow_picks_the_run: get_edge_run grows one edge as Tailor Mode does.
#   G. broken_seams_can_go: with two seams that lost their vertices, one can be
#      removed and no stitch is left behind.
#   H. node_runs_stay_with_their_side: two Sew Seam nodes with A and B swapped.
#   I. node_writes_panel_changes_back.
#   J. node_rename_writes_nothing, and the names read back are the current ones.
#   K. node_removed_leaves_no_empty_pair.
#   L. merge_removed_keeps_the_seams: one Apply that removes a Merge node of a
#      sewn pair leaves the Sew Seam node's seam on it.
#   M. seam_removed_resnaps_the_merge: one Apply that removes the Sew Seam node
#      of a snapping Merge node's pair leaves the snap stitch.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_resew_the_other_way",
    "C_names_and_numbers",
    "D_suggest_keeps_to_the_named",
    "E_a_hidden_piece_stays",
    "F_grow_picks_the_run",
    "G_broken_seams_can_go",
    "H_node_runs_stay_with_their_side",
    "I_node_writes_panel_changes_back",
    "J_node_rename_writes_nothing",
    "K_node_removed_leaves_no_empty_pair",
    "L_merge_removed_keeps_the_seams",
    "M_seam_removed_resnaps_the_merge",
)

_DRIVER_BODY = r"""
def grid(name, x0):
    mesh = bpy.data.meshes.new(name)
    verts = [(x0 + 0.5 * i, 0.5 * j, 0.0) for j in range(3) for i in range(3)]
    mesh.from_pydata(verts, [], [(j * 3 + i, j * 3 + i + 1, j * 3 + i + 4, j * 3 + i + 3)
                                 for j in range(2) for i in range(2)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def refused(reply, *words):
    return reply.get("status") == "error" and all(w in reply.get("message", "") for w in words)


try:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    a, b, c, x = grid("A", 0.0), grid("B", 1.2), grid("C", 3.0), grid("X", 6.0)
    state = mod("models.groups").get_addon_data(scene).state

    def pairs():
        return [(p.seams_json, p.cross_stitch_json) for p in state.merge_pairs]

    def rows():
        return json.loads(state.merge_pairs[0].cross_stitch_json)["ind"]

    group = must("create_group", name="Cloth", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=group, object_names=["A", "B", "C"])
    sew = dict(object_a="A", vertices_a=[2, 5, 8], object_b="B", vertices_b=[0, 3, 6], reverse=False)
    must("sew_seam", **sew)
    must("sew_seam", **dict(sew, vertices_b=[6, 3, 0]))
    ends = [(row[0], row[3]) for row in rows()]
    record("A_resew_the_other_way",
           ends == [(2, 6), (5, 3), (8, 0)] and len(json.loads(state.merge_pairs[0].seams_json)) == 1,
           {"ties": ends})

    held = pairs()
    blank = tool("update_seam", object_a="A", object_b="B", index=0, name="  ")
    low = tool("bring_pieces_together", object_a="A", object_b="B", index=-7)
    record("C_names_and_numbers",
           refused(blank, "blank") and refused(low, "index") and pairs() == held
           and tuple(a.location) == (0.0, 0.0, 0.0), {"blank": blank, "low": low})

    got = tool("suggest_seams", objects=["X", "A"], accept="all", min_score=0.0, max_ease_percent=100.0)
    record("D_suggest_keeps_to_the_named", refused(got, "'X'") and pairs() == held, got)

    a.hide_viewport = True
    b.location.x = 2.0
    bpy.context.view_layer.update()
    got = tool("bring_pieces_together", object_a="A", object_b="B", index=0)
    record("E_a_hidden_piece_stays",
           refused(got, "disabled") and tuple(a.location) == (0.0, 0.0, 0.0), got)
    a.hide_viewport = False
    b.location.x = 0.0
    bpy.context.view_layer.update()

    edge = next(e.index for e in a.data.edges if set(e.vertices) == {0, 1})
    grown = tool("get_edge_run", object_name="A", edges=[edge], grow=True)
    runs = grown.get("runs") or [{}]
    record("F_grow_picks_the_run",
           sorted(runs[0].get("vertices", [])) == [0, 1, 2] and len(runs) == 1, grown)

    state.merge_pairs.clear()
    must("sew_seam", object_a="B", vertices_a=[2, 5, 8], object_b="C", vertices_b=[0, 3, 6])
    must("sew_seam", object_a="B", vertices_a=[6, 7, 8], object_b="C", vertices_b=[6, 7, 8])
    bm = bmesh.new()
    bm.from_mesh(b.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[0], bm.verts[1]], context="VERTS")
    bm.to_mesh(b.data)
    bm.free()
    got = tool("remove_seam", object_a="B", object_b="C", index=0)
    record("G_broken_seams_can_go",
           got.get("seams_left") == 1 and state.merge_pairs[0].cross_stitch_json == "", got)

    # ----- nodes ----------------------------------------------------
    state.merge_pairs.clear()
    must("delete_group", group_uuid=group)
    bpy.data.objects.remove(b)
    b = grid("B", 1.2)
    graph("G", [
        node("Cloth", "group", {"object_type": "SHELL"}),
        node("m", "objects", names=["A", "B"]),
        node("a", "objects", names=["A"]),
        node("b", "objects", names=["B"]),
        node("s1", "seam", vertices_a="2,5,8", vertices_b="0,3,6"),
        node("s2", "seam", vertices_a="0,1,2", vertices_b="6,7,8"),
    ], [("m.objects", "Cloth.objects"), ("Cloth.group", "Setup.groups"),
        ("a.objects", "s1.a"), ("b.objects", "s1.b"), ("b.objects", "s2.a"), ("a.objects", "s2.b"),
        ("s1.scene", "Setup.scene"), ("s2.scene", "Setup.scene")])
    must("apply_node_graph", name="G")

    def seams():
        return [(s["a"], s["b"], s["ease"], s["name"])
                for p in must("list_seams")["pairs"] for s in p["seams"]]

    wired = seams()
    # The second node's A is object B, side b of the pair.
    record("H_node_runs_stay_with_their_side",
           [(s[0], s[1]) for s in wired] == [([2, 5, 8], [0, 3, 6]), ([6, 7, 8], [0, 1, 2])], wired)

    must("update_seam", object_a="A", object_b="B", index=0, ease="middle", name="hand")
    planned = changes("G")
    must("apply_node_graph", name="G")
    record("I_node_writes_panel_changes_back", bool(planned) and seams() == wired,
           {"planned": planned, "seams": seams()})

    a.name = "Renamed"
    planned = changes("G")
    listed = must("list_seams")["pairs"][0]
    record("J_node_rename_writes_nothing",
           planned == [] and listed["object_a"] == "Renamed", {"planned": planned, "listed": listed["object_a"]})

    edit("G", {"op": "remove", "id": "s1"}, {"op": "remove", "id": "s2"})
    must("apply_node_graph", name="G")
    record("K_node_removed_leaves_no_empty_pair", len(state.merge_pairs) == 0,
           {"pairs": pairs()})

    def merge_node():
        edit("G", {"op": "add", "node": node("mg", "merge", snap=True)}, link("a.objects", "mg.a"),
             link("b.objects", "mg.b"), link("mg.scene", "Setup.scene"))
        must("apply_node_graph", name="G")

    edit("G", {"op": "add", "node": node("s1", "seam", vertices_a="2,5,8", vertices_b="0,3,6")},
         link("a.objects", "s1.a"), link("b.objects", "s1.b"), link("s1.scene", "Setup.scene"))
    merge_node()
    edit("G", {"op": "remove", "id": "mg"})
    must("apply_node_graph", name="G")
    held = seams()
    record("L_merge_removed_keeps_the_seams", len(held) == 1 and changes("G") == [],
           {"seams": held, "planned": changes("G")})

    merge_node()
    edit("G", {"op": "remove", "id": "s1"})
    must("apply_node_graph", name="G")
    got = must("list_merge_pairs")["pairs"]
    record("M_seam_removed_resnaps_the_merge",
           not seams() and [bool(p["stitch_row_count"]) for p in got] == [True] and changes("G") == [],
           {"pairs": got, "planned": changes("G")})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver("import bmesh\n" + _DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
