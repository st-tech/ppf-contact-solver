# File: nodes/map_view.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Show Map: the values a per-vertex input takes, drawn over the objects in the
# 3D View. It is evaluated from the graph, so a map is seen before Apply. It
# writes nothing.

from __future__ import annotations

import bpy  # pyright: ignore
import numpy as np
from bpy.app.handlers import persistent  # pyright: ignore

from ..core.deferred import once
from ..i18n.text import iface_
from . import world
from .graph import GraphError

# The map on screen, or empty: tree (its graph's session_uid), node, socket, title, low, high, the frames
# sampled with the weights of each, the frame and {object: weights} drawn, and {object: points} the values
# were read at.
shown: dict = {}
_batches: dict = {}
_handlers: list = []

# Weight 0 to 1, as in Blender's weight paint.
_RAMP = np.array([(0.0, 0.0, 1.0), (0.0, 1.0, 1.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 0.0)])
_ALPHA = 0.9
_NEARER = 2e-3
# How long a mesh has to rest after an edit before the map is read again.
_REREAD_S = 0.3


def colors(weights) -> np.ndarray:
    stops = np.linspace(0.0, 1.0, len(_RAMP))
    rgb = np.stack([np.interp(weights, stops, _RAMP[:, c]) for c in range(3)], axis=-1)
    return np.concatenate([rgb, np.full((len(rgb), 1), _ALPHA)], axis=1).astype(np.float32)


class _Parked(GraphError):
    """The map cannot be read again where the timeline stands."""


def show(tree, socket: str, node_id: str = "", again: bool = False) -> dict:
    """Show the values of one setting on every object the graph maps it on, on
    one scale, or only those *node_id* gives. A map over time shows its sample
    nearest the scene's frame. *again* reads the map on screen anew, which
    then stays whole or not at all."""
    from .service import vertex_maps

    seen: list = []
    try:
        rows = vertex_maps(tree, node_id, socket, seen=seen)
    except GraphError as exc:
        if seen and seen[0].parked:
            raise _Parked(exc.message, exc.node) from None
        raise
    if again and seen[0].parked:
        raise _Parked("part of the map is read on the starting frame", node_id)
    if not rows:
        flat = [w["message"] for w in seen[0].warnings if w["socket"] == socket]
        raise GraphError(f"no object has a {socket} that differs by vertex, so there is no map to show"
                         + "".join(f"; {m}" for m in flat[:3]), node_id)
    low, high = min(r["low"] for r in rows), max(r["high"] for r in rows)
    frames = sorted({frame for r in rows for frame, _ in r["samples"] if frame is not None}) or [None]
    sets = []
    for frame in frames:
        weights = {}
        for row in rows:
            _, held = min(row["samples"], key=lambda s: 0 if s[0] is None else abs(s[0] - frame))
            for name, values in held.items():
                part = (values - low) / (high - low) if high > low else np.zeros(len(values))
                # Two pin nodes may select on one object, which pins what either one does.
                weights[name] = np.maximum(weights[name], part) if name in weights else part
        sets.append(weights)
    reader = world.World()
    posed = {name: reader.shown_points(name).astype(np.float32) for name in sets[0]}
    _batches.clear()
    shown.clear()
    shown.update(tree=tree.session_uid, node=node_id, socket=socket, low=low, high=high, frames=frames, sets=sets,
                 title=rows[0]["title"], posed=posed)
    _pick(bpy.context.scene.frame_current)
    _start()
    redraw()
    result = {"low": low, "high": high, "objects": sorted(shown["weights"])}
    if shown["frame"] is not None:
        result["frame"] = shown["frame"]
    if seen[0].errors:
        result["errors"] = seen[0].errors
    return result


def _pick(current) -> bool:
    """Draw the sample nearest frame *current*. True when that changes it."""
    frames = shown["frames"]
    at = 0 if frames[0] is None else min(range(len(frames)), key=lambda i: abs(frames[i] - current))
    if "weights" in shown and shown["frame"] == frames[at]:
        return False
    weights, held = shown["sets"][at], shown.get("weights", {})
    shown.update(frame=frames[at], weights=weights)
    for name in list(_batches):
        if not np.array_equal(weights.get(name), held.get(name)):
            del _batches[name]
    return True


@persistent
def _on_frame(scene, depsgraph=None):
    if not shown:
        return
    changed = _pick(scene.frame_current)
    # What moves with the frame is drawn anew, a fetched animation included.
    for name in list(_batches):
        obj = scene.objects.get(name)
        if obj is None or world.changes_over_time(obj):
            del _batches[name]
            changed = True
    if changed:
        redraw()


@persistent
def _on_edit(scene, depsgraph):
    """A mesh that was painted, reshaped or moved changes what a map reads."""
    if shown and shown_tree() is None:
        once(hide)  # its graph was deleted, and no button of a node is left to hide it
        return
    screen = bpy.context.screen
    if world.reading or (screen is not None and screen.is_animation_playing) or bpy.app.is_job_running("RENDER"):
        return
    if not any(isinstance(u.id, bpy.types.Object) and (u.is_updated_geometry or u.is_updated_transform)
               for u in depsgraph.updates):
        return
    # Each further edit starts the wait anew, so a stroke is read once it ends.
    if bpy.app.timers.is_registered(_reread):
        bpy.app.timers.unregister(_reread)
    bpy.app.timers.register(_reread, first_interval=_REREAD_S)


def shown_tree():
    """The graph of the map on screen, or None."""
    from .tree import tree_of

    return tree_of(shown["tree"]) if shown else None


def _reread():
    tree = shown_tree()
    if tree is None:
        return
    refresh(tree)
    # What was moved is drawn where it is now, read anew or not.
    _batches.clear()
    redraw()


def hide() -> None:
    shown.clear()
    _batches.clear()
    while _handlers:
        bpy.types.SpaceView3D.draw_handler_remove(_handlers.pop(), "WINDOW")
    if _on_frame in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_on_frame)
    if _on_edit in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_edit)
    if bpy.app.timers.is_registered(_reread):
        bpy.app.timers.unregister(_reread)
    redraw()


def showing(tree, socket: str) -> bool:
    return bool(shown) and (shown["tree"], shown["socket"]) == (tree.session_uid, socket)


def refresh(tree) -> None:
    """Evaluate the map on screen again, after an edit of its graph. A map the
    graph no longer has is taken off. One that cannot be read while its mesh
    is in Edit Mode stays, and leaving the mode reads it again. So does one
    that is read on the starting frame while the timeline is elsewhere."""
    if not shown or shown["tree"] != tree.session_uid:
        return
    try:
        show(tree, shown["socket"], shown["node"], again=True)
    except GraphError as exc:
        # A map that cannot be read again for now stays; any other failure ends it.
        if not (isinstance(exc, _Parked) or _editing()):
            hide()


def _editing() -> bool:
    objects = (bpy.context.scene.objects.get(name) for name in shown["weights"])
    return any(o is not None and o.type == "MESH" and o.data.is_editmode for o in objects)


def redraw() -> None:
    manager = bpy.context.window_manager
    for window in manager.windows if manager is not None else ():
        for area in window.screen.areas:
            if area.type in ("VIEW_3D", "NODE_EDITOR"):
                area.tag_redraw()


def _start() -> None:
    if not _handlers:
        add = bpy.types.SpaceView3D.draw_handler_add
        _handlers.append(add(_draw_maps, (), "WINDOW", "POST_VIEW"))
        _handlers.append(add(_draw_legend, (), "WINDOW", "POST_PIXEL"))
    if _on_frame not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_on_frame)
    if _on_edit not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_edit)


def _shape(obj, posed):
    """What *obj* is drawn as: its points, and the triangles or lines between
    them. The points are where the 3D View shows them, or *posed* where the
    view shows another number of them, as behind a Subdivision modifier."""
    seen = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    if obj.type == "CURVES":
        rows, own, name = seen.points, obj.data.points, "position"
    else:
        rows, own, name = seen.vertices, obj.data.vertices, "co"
    if len(rows) == len(own) and not (obj.type == "MESH" and obj.data.is_editmode):
        points = np.empty(len(rows) * 3, np.float32)
        rows.foreach_get(name, points)
    else:
        points = posed
    if obj.type == "CURVES":
        kind, indices = "POINTS", None
    else:
        obj.data.calc_loop_triangles()
        indices = np.empty(len(obj.data.loop_triangles) * 3, np.int32)
        obj.data.loop_triangles.foreach_get("vertices", indices)
        kind, indices = "TRIS", indices.reshape(-1, 3)
        if not len(indices):  # A rod is edges alone.
            indices = np.empty(len(obj.data.edges) * 2, np.int32)
            obj.data.edges.foreach_get("vertices", indices)
            kind, indices = "LINES", indices.reshape(-1, 2)
    return points.reshape(-1, 3), kind, indices


def _batch(obj, weights):
    import gpu  # pyright: ignore
    from gpu_extras.batch import batch_for_shader  # pyright: ignore

    points, kind, indices = _shape(obj, shown["posed"][obj.name])
    if len(points) != len(weights):
        return None  # The object was edited since; Show Map again reads it anew.
    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
    data = {"pos": points, "color": colors(weights)}
    return shader, batch_for_shader(shader, kind, data, **({} if indices is None else {"indices": indices}))


def _draw_maps():
    import gpu  # pyright: ignore
    from mathutils import Matrix  # pyright: ignore

    scene = bpy.context.scene
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.point_size_set(5.0)
    gpu.state.line_width_set(3.0)
    # Drawn a hair nearer than the surface it colors, from either side of it, and
    # on the same pixels: toward the eye in perspective, else along the view.
    region = bpy.context.region_data
    nearer = Matrix.Scale(1.0 - _NEARER, 4) if region.is_perspective \
        else Matrix.Translation((0.0, 0.0, _NEARER * region.view_distance))
    gpu.matrix.push()
    gpu.matrix.load_matrix(nearer @ gpu.matrix.get_model_view_matrix())
    try:
        for name, weights in shown.get("weights", {}).items():
            obj = scene.objects.get(name)
            if obj is None or not obj.visible_get():
                continue
            if name not in _batches:
                _batches[name] = _batch(obj, weights)
            if _batches[name] is None:
                continue
            shader, batch = _batches[name]
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(obj.matrix_world)
                batch.draw(shader)
    finally:
        gpu.matrix.pop()
        gpu.state.line_width_set(1.0)
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")


def _draw_legend():
    import blf  # pyright: ignore
    import gpu  # pyright: ignore
    from gpu_extras.batch import batch_for_shader  # pyright: ignore

    if not shown:
        return
    scale = bpy.context.preferences.system.ui_scale
    left, bottom, width, height = 70 * scale, 40 * scale, 220 * scale, 12 * scale
    steps = np.linspace(0.0, 1.0, 33)
    strip = np.empty((66, 2), np.float32)
    strip[0::2] = np.stack([left + width * steps, np.full(33, bottom)], axis=-1)
    strip[1::2] = np.stack([left + width * steps, np.full(33, bottom + height)], axis=-1)
    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
    batch_for_shader(shader, "TRI_STRIP", {
        "pos": np.concatenate([strip, np.zeros((66, 1), np.float32)], axis=1),
        "color": colors(np.repeat(steps, 2))}).draw(shader)
    blf.size(0, 12 * scale)
    blf.color(0, 1.0, 1.0, 1.0, 1.0)
    high = f"{shown['high']:.6g}"
    title = iface_(shown["title"])
    if shown["frame"] is not None:
        title = iface_("{title} at frame {frame}").format(title=title, frame=shown["frame"])
    for text, x, y in ((title, left, bottom + height + 6 * scale),
                       (f"{shown['low']:.6g}", left, bottom - 15 * scale),
                       (high, left + width - blf.dimensions(0, high)[0], bottom - 15 * scale)):
        blf.position(0, x, y, 0)
        blf.draw(0, text)
