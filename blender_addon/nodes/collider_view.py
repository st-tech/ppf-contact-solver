# File: nodes/collider_view.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The colliders of wall and sphere nodes drawn in the 3D View before Apply, as
# the add-on draws the ones a scene holds, at the current frame.

from __future__ import annotations

from types import SimpleNamespace

import bpy  # pyright: ignore

from .graph import GraphError

# (graph session_uid, node name) of each node whose collider is drawn.
shown: set = set()
_handlers: list = []
_batches: dict = {}


def forget_batches() -> None:
    """A graph changed, so what is drawn is read again."""
    _batches.clear()


def showing(tree, node) -> bool:
    return (tree.session_uid, node.name) in shown


def toggle(tree, node) -> bool:
    key = (tree.session_uid, node.name)
    shown.symmetric_difference_update({key})
    forget_batches()
    if shown and not _handlers:
        _handlers.append(bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW"))
    elif not shown:
        hide()
    _redraw()
    return key in shown


def hide() -> None:
    shown.clear()
    forget_batches()
    while _handlers:
        bpy.types.SpaceView3D.draw_handler_remove(_handlers.pop(), "WINDOW")
    _redraw()


def _redraw() -> None:
    from .map_view import redraw

    redraw()


def items(scene) -> list:
    """The colliders the shown nodes describe at the current frame, as the
    add-on's collider drawing reads one. A node with an error gives none."""
    from .evaluate import Context, Evaluator
    from .facts import catalog
    from .tree import library, read_graph, tree_of
    from .world import World

    out = []
    for uid, node_id in sorted(shown):
        tree = tree_of(uid)
        if tree is None:
            continue
        try:
            ev = Evaluator(catalog(), read_graph(tree), World(scene), library)
            if node_id not in ev.view.nodes or ev.view.nodes[node_id].get("mute"):
                continue
            context = Context(frame=float(scene.frame_current))
            values = {name: ev.setting(node_id, name, context)
                      for name, socket in ev.view.inputs(node_id).items()
                      if not socket.optional or ev.view.is_set(node_id, name)}
        except GraphError:
            continue
        out.append(SimpleNamespace(**{
            "invert": False, "hemisphere": False, "enable_active_duration": False, "active_duration": 0,
            "normal": (0.0, 0.0, 1.0), "radius": 0.0, **values,
            "collider_type": ev.view.nodes[node_id]["type"].upper(), "show_preview": True, "keyframes": ()}))
    return out


def _draw() -> None:
    from ..ui.dynamics.overlay import _draw_batches_without_depth_write
    from ..ui.dynamics.overlay_geometry.colliders import _build_collider_batches

    region = bpy.context.region_data
    if region is None:
        return
    scene = bpy.context.scene
    key = (scene.name, scene.frame_current, round(region.view_distance, 3))
    if key not in _batches:
        _batches.clear()
        _batches[key] = _build_collider_batches(region.view_distance, items(scene))
    if _batches[key]:
        _draw_batches_without_depth_write(_batches[key], "LESS_EQUAL")
