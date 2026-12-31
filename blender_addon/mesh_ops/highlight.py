# File: mesh_ops/highlight.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Outlines in the 3D view while a tool that waits for a click runs: the cut
# edge of the pieces under the pointer, and the shape that is being placed.

import bpy  # pyright: ignore
import gpu  # pyright: ignore
import numpy as np
from gpu_extras.batch import batch_for_shader  # pyright: ignore

from ..core import finished
from ..core.numpy_mesh_utils import unique_pairs
from .finished_ops import _mesh_arrays

PIECE, SHAPE = (0.25, 0.80, 1.0, 0.9), (1.0, 0.85, 0.2, 1.0)
_live = {"handle": None, "area": None, "lines": []}


def show(area) -> None:
    """Start drawing in *area*, nothing yet."""
    hide()
    _live["area"] = area
    _live["handle"] = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")
    area.tag_redraw()


def hide() -> None:
    """Stop drawing. Also run when the add-on is turned off, since Blender then
    drops a running tool without telling it."""
    if _live["handle"] is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_live["handle"], "WINDOW")
    for area in (a for w in bpy.context.window_manager.windows for a in w.screen.areas if a == _live["area"]):
        area.tag_redraw()
    _live.update(handle=None, area=None, lines=[])


def outline(graph, pieces=(), shape=None, sight=None) -> None:
    """Draw the cut edges of *pieces*, and *shape* as seen by *sight*, a
    ``RegionView3D``, in place of what was drawn."""
    lines = [(_cut_edges(graph, piece), PIECE) for piece in pieces]
    if shape is not None:
        lines.append((_silhouette(graph, shape, sight), SHAPE))
    _live["lines"] = lines
    _live["area"].tag_redraw()


def _places(obj, mesh) -> np.ndarray:
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    world = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]


def _cut_edges(graph, piece) -> np.ndarray:
    shown = piece.evaluated_get(graph)
    edges = np.array(sorted(finished.boundary(*_mesh_arrays(shown))[0]), dtype=np.int64).reshape(-1, 2)
    return _places(shown, shown.data)[edges].reshape(-1, 3)


def _silhouette(graph, obj, sight) -> np.ndarray:
    """The edges between what faces *sight* and what does not, and the open ones."""
    shown = obj.evaluated_get(graph)
    mesh = shown.to_mesh()
    points = _places(shown, mesh)
    mesh.calc_loop_triangles()
    tri = np.empty(3 * len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri)
    shown.to_mesh_clear()
    tri = tri.reshape(-1, 3)
    a, b, c = (points[tri[:, k]] for k in range(3))
    eye = np.array(sight.view_matrix.inverted())
    way = (a + b + c) / 3.0 - eye[:3, 3] if sight.is_perspective else -eye[:3, 2]
    front = (np.cross(b - a, c - a) * way).sum(axis=1) < 0.0
    sides = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    edges, at, count = unique_pairs(sides, return_inverse=True, return_counts=True)
    facing = np.bincount(at.ravel(), weights=np.tile(front, 3), minlength=len(edges))
    return points[edges[(count == 1) | (facing == 1)]].reshape(-1, 3)


def _draw() -> None:
    if bpy.context.area != _live["area"]:
        return
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")
    try:
        for points, color in _live["lines"]:
            if len(points):
                shader.bind()
                shader.uniform_float("color", color)
                shader.uniform_float("lineWidth", 2.5 * bpy.context.preferences.system.ui_scale)
                shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
                batch_for_shader(shader, "LINES", {"pos": points}).draw(shader)
    finally:
        gpu.state.blend_set("NONE")
