# File: inflate_fronts.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Sewn pieces that inflation pushes the same way instead of apart.

Pressure pushes each face along its normal. Two inflated pieces puff up as one
garment only when their normals agree across the seam between them: both point
out of it. Where they do not, one side is pushed out and the other in, and a
pillow flies away instead of filling.
"""

from __future__ import annotations

from .wind_reach import quoted

WARNING = ("Inflation will not puff these sewn pieces: {pairs}. Their normals disagree across the "
           "seam, so pressure pushes one out and the other in. Flip the normals of one of each pair")


def _inflated(values: dict) -> bool:
    return bool(values.get("enable_inflate")) and float(values.get("inflate_pressure") or 0.0) > 0.0


def inflated_in_scene(scene) -> dict:
    """``{object name: whether its group inflates it}`` for the grouped meshes."""
    from ..models.groups import iterate_active_object_groups
    from .uuid_registry import get_object_by_uuid

    found = {}
    for group in iterate_active_object_groups(scene):
        values = {"enable_inflate": group.enable_inflate, "inflate_pressure": group.inflate_pressure}
        for row in group.assigned_objects:
            obj = get_object_by_uuid(row.uuid) if row.uuid else None
            if obj is not None and row.included:
                found[obj.name] = group.object_type == "SHELL" and _inflated(values)
    return found


def _opposed(obj_a, chain_a, obj_b, chain_b, reverse) -> bool:
    """Whether the normals of the two pieces disagree along the seam of the two
    runs. False where a run is not wholly on a cut edge, which says nothing."""
    from ..mesh_ops.seam_ops import _corners
    from . import seam as seam_math, seam_fold

    ways = []
    if reverse is None:
        points = [[obj.matrix_world @ obj.data.vertices[i].co for i in chain]
                  for obj, chain in ((obj_a, chain_a), (obj_b, chain_b))]
        reverse = seam_math.should_reverse(*points)
    for obj, chain in ((obj_a, chain_a), (obj_b, chain_b[::-1] if reverse else chain_b)):
        _, steps = seam_fold.beside(chain, *_corners(obj), len(obj.data.vertices))
        # A mirrored object's faces turn over in the world.
        ways.append(seam_fold.one_way(steps) * (-1 if obj.matrix_world.determinant() < 0 else 1))
    return ways[0] * ways[1] == 1


def _runs(obj_a, chain_a, obj_b, chain_b) -> bool:
    return all(obj.type == "MESH" and len(chain) > 1
               and all(0 <= i < len(obj.data.vertices) for i in chain)
               for obj, chain in ((obj_a, chain_a), (obj_b, chain_b)))


def scene_pairs(scene, inflated: dict) -> list:
    """The pairs of object names of the scene's seams that inflation cannot puff."""
    from ..mesh_ops.seam_ops import pair_roles, read_seams
    from ..models.groups import get_addon_data

    found = []
    for pair in get_addon_data(scene).state.merge_pairs:
        if not pair.seams_json:
            continue
        source, target = pair_roles(scene, pair)
        if source is None or not (inflated.get(source.name) and inflated.get(target.name)):
            continue
        for seam in read_seams(pair):
            if "at" in seam or not _runs(source, seam["a"], target, seam["b"]):
                continue
            if _opposed(source, seam["a"], target, seam["b"], seam["reverse"]):
                found.append((source.name, target.name))
                break
    return found


def _graph_runs(values: dict) -> tuple:
    """``(run A, run B, refusal)`` of a seam node's vertex text. The refusal
    is ``sew_seam``'s own, which Apply reports for that node."""
    from ..mcp.decorators import MCPError
    from ..mcp.handlers.seam import _numbers

    try:
        return (_numbers(values.get("vertices_a", ""), "vertices_a"),
                _numbers(values.get("vertices_b", ""), "vertices_b"), "")
    except MCPError as exc:
        return [], [], str(exc)


def graph_pairs(scene, seams: list, inflated: dict) -> list:
    """The same of the seams a node graph sews (``setup.scene["seams"]``)."""
    found = []
    for item in seams:
        a, b = scene.objects.get(item["a"]), scene.objects.get(item["b"])
        if a is None or b is None or not (inflated.get(a.name) and inflated.get(b.name)):
            continue
        values = item["values"]
        chain_a, chain_b, refusal = _graph_runs(values)
        if refusal:
            continue
        if values.get("pleated") or not _runs(a, chain_a, b, chain_b):
            continue
        if _opposed(a, chain_a, b, chain_b, values.get("reverse")) and (a.name, b.name) not in found:
            found.append((a.name, b.name))
    return found


def said(pairs: list) -> str:
    return ", ".join(quoted(pair) for pair in pairs)


def unpuffed_in_scene(scene) -> str:
    """The pairs of the scene's seams that inflation cannot puff, or ""."""
    return said(scene_pairs(scene, inflated_in_scene(scene)))
