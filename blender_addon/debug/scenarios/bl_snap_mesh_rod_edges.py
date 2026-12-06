# File: scenarios/bl_snap_mesh_rod_edges.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The snap measures and stitches the geometry the solver receives: a mesh
# without the add-on's display modifiers or what a topology-changing modifier
# adds, and for a mesh rod its edges.
#
# Background: the snap read each mesh with its whole modifier stack
# applied. The Wireframe modifier the add-on puts on every mesh of a Rod
# group turns an edge-only mesh into no vertices, so snapping one was refused
# for having none, and a modifier that adds vertices (a Subdivision Surface)
# gave stitch indices into the subdivided surface, past the vertices the
# encoder ships. The encoder reads the pose with those modifiers left out.
# And for a mesh in a Rod group the snap took the target's segments
# to be its consecutive vertices, joined in index order, rather than its
# edges. A mesh holding two strands then had a segment from the end of one
# strand to the start of the next that exists nowhere, and the snap placed
# the moving rod against it: a rod lying across the gap between the strands
# was measured as touching and left where it was, a whole strand spacing
# away from either.
#
#   A. mesh_rod_snaps_to_edges: a rod halfway between the two strands of a
#      mesh rod is moved to a small positive gap from the nearest real edge.
#   B. subdivided_shell_stitch_indices: a quad with a Subdivision Surface
#      modifier snapped onto a sheet below it is stitched by its own four
#      vertices, the ones the solver receives, not by the nine the
#      subdivided surface has.
#
# Pure UI scenario: no server, no solver, no transfer. The handlers are
# called in process, as the MCP server dispatches them.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, json, traceback
from mathutils import Vector
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    group_mod = __import__(pkg + ".mcp.handlers.group", fromlist=["create_group"])
    scene_mod = __import__(pkg + ".mcp.handlers.scene", fromlist=["snap_to_vertices"])

    def mesh(name, verts, edges):
        data = bpy.data.meshes.new(name)
        data.from_pydata(verts, edges, [])
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    # Two strands of one mesh rod, at y = 0 and y = 2. Vertex 1 (the end of
    # the first) and vertex 2 (the start of the second) share no edge.
    target = mesh("Strands",
                  [(0, 0, 0), (1, 0, 0), (0, 2, 0), (1, 2, 0)],
                  [(0, 1), (2, 3)])
    source = mesh("Rod", [(0.5, 1, 0), (0.5, 1, -1)], [(0, 1)])
    made = group_mod.create_group({"name": "Rods", "type": "ROD"})
    added = group_mod.add_objects_to_group(
        {"group_uuid": made["group_uuid"], "object_names": ["Strands", "Rod"]})
    reply = scene_mod.snap_to_vertices({"object_a": "Rod", "object_b": "Strands"})
    bpy.context.view_layer.update()

    def distance_to_segment(p, a, b):
        ab = b - a
        t = max(0.0, min(1.0, (p - a).dot(ab) / ab.dot(ab)))
        return (p - (a + ab * t)).length

    tw = [target.matrix_world @ v.co for v in target.data.vertices]
    sw = [source.matrix_world @ v.co for v in source.data.vertices]
    gap = min(distance_to_segment(p, tw[e.vertices[0]], tw[e.vertices[1]])
              for p in sw for e in target.data.edges)
    result["checks"]["A_mesh_rod_snaps_to_edges"] = {
        "ok": added.get("status") == "success"
        and reply.get("status") == "success"
        and 0.0 < gap < 0.05,
        "details": {"reply": reply, "gap_to_real_edges": gap,
                    "rod_location": list(source.location)},
    }

    def faced(name, verts):
        data = bpy.data.meshes.new(name)
        data.from_pydata(verts, [], [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    sheet = faced("Sheet", [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    patch = faced("Patch", [(-0.5, -0.5, 0.1), (0.5, -0.5, 0.1),
                            (0.5, 0.5, 0.1), (-0.5, 0.5, 0.1)])
    subsurf = patch.modifiers.new(name="Subdivision", type="SUBSURF")
    subsurf.levels = 1
    made = group_mod.create_group({"name": "Cloth", "type": "SHELL"})
    added_b = group_mod.add_objects_to_group(
        {"group_uuid": made["group_uuid"], "object_names": ["Sheet", "Patch"]})
    reply_b = scene_mod.snap_to_vertices({"object_a": "Patch", "object_b": "Sheet"})
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    pairs = groups.get_addon_data(bpy.context.scene).state.merge_pairs
    stitch = {}
    for pair in pairs:
        if pair.object_a == "Patch" and pair.cross_stitch_json:
            stitch = json.loads(pair.cross_stitch_json)
    sources = sorted({row[0] for row in stitch.get("ind", [])})
    targets = sorted({i for row in stitch.get("ind", []) for i in row[3:]})
    result["checks"]["B_subdivided_shell_stitch_indices"] = {
        "ok": added_b.get("status") == "success"
        and reply_b.get("status") == "success"
        and sources == [0, 1, 2, 3]
        and all(t < 4 for t in targets),
        "details": {"reply": reply_b, "source_indices": sources,
                    "target_indices": targets},
    }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
