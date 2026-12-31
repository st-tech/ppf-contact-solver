# File: start_marks.py
# License: Apache v2.0
"""The last start-pose check: its counts, and the triangles it faulted for the
viewport overlay.

They are of the start pose, so they are drawn on the frame the simulation
starts from, and dropped by the next check, by an edit or a move of a checked
object, by fetched frames and by opening a file."""

import hashlib

import bpy  # pyright: ignore
import numpy as np

from mathutils import Vector  # pyright: ignore

# Triangles marked per kind of fault.
MAX_MARKS = 1000

_marks = None


def signature(obj) -> bytes:
    """What the marks on *obj* depend on: where it is and what shape it has."""
    mesh = obj.data
    digest = hashlib.sha1(np.array(obj.matrix_world, dtype=np.float32).tobytes())
    if obj.type == "CURVE":
        from mathutils import Matrix  # pyright: ignore

        from .curve_rod import sample_curve

        points, edges, _ = sample_curve(obj, Matrix.Identity(4))
        digest.update(np.asarray(points).tobytes())
        digest.update(np.asarray(edges).tobytes())
        return digest.digest()
    if obj.type == "CURVES":
        from .hair_curves import local_positions, rod_edges

        digest.update(local_positions(obj).tobytes())
        digest.update(rod_edges(obj).tobytes())
        return digest.digest()
    if obj.mode == "EDIT":
        import bmesh  # pyright: ignore

        points = np.array([v.co for v in bmesh.from_edit_mesh(mesh).verts], dtype=np.float32)
    else:
        points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", points)
    digest.update(points.tobytes())
    if mesh.shape_keys is not None:
        for key in mesh.shape_keys.key_blocks:
            co = np.empty(3 * len(key.data), dtype=np.float32)
            key.data.foreach_get("co", co)
            digest.update(co.tobytes())
            digest.update(np.float32(0.0 if key.mute else key.value).tobytes())
    return digest.digest()


def redraw() -> None:
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def put(scene, frame: int, signatures: dict, counts: dict, records: list, ease=(), squeezed=(), picks=()) -> None:
    """Keep a check's answer. *signatures* are of the checked objects at
    *frame*; a clean check has zero *counts* and no *records*. *ease* holds the
    uuids of the groups that Ease In would let start. *squeezed* holds
    ``(object, percent, vertices)`` per squeezed patch, and *picks*
    ``(kind, name, [(object, vertices or None for the whole)])`` for what else
    can be selected."""
    global _marks
    _marks = {"scene": scene.session_uid, "frame": frame, "signatures": signatures,
              "counts": counts, "records": records, "ease": tuple(ease),
              "squeezed": tuple(squeezed), "picks": tuple(picks), "epoch": None,
              # Per object, what Blender had reported of it when last compared.
              "compared": {}}
    redraw()


def clear() -> None:
    global _marks
    if _marks is not None:
        _marks = None
        redraw()


def frame() -> int | None:
    """The frame the marks are drawn on, or None without marks."""
    return None if _marks is None else _marks["frame"]


def records() -> list:
    return [] if _marks is None else _marks["records"]


def squeezed() -> tuple:
    """``(object, percent, vertices)`` of each squeezed patch, the worst first."""
    return () if _marks is None else _marks["squeezed"]


def picks() -> tuple:
    """``(kind, name, [(object, vertices)])`` of the unweldable seams
    ("stitches") and the pieces sewn to nothing ("loose")."""
    return () if _marks is None else _marks["picks"]


def easing() -> tuple:
    """The uuids of the groups that Ease In would let start."""
    return () if _marks is None else _marks["ease"]


def _still_holds(epoch: int) -> bool:
    """Compare the checked objects again if an object was updated since the
    last time, and drop the check when one of them differs. Only on the checked
    frame: elsewhere an animated object differs without having changed."""
    global _marks
    if _marks["epoch"] != epoch:
        from ..ui.dynamics.overlay_geometry.pins import reported_updates

        # Every update of any object asks this at the next redraw, so a drag at
        # each step: only the objects Blender reported since are read again.
        # One lookup by name walks the file's objects.
        named: dict = {}
        for obj in bpy.data.objects:
            named.setdefault(obj.name, obj)
        compared = _marks["compared"]
        for name, was in _marks["signatures"].items():
            obj = named.get(name)
            if obj is not None:
                updates = reported_updates(obj)
                if updates is not None and compared.get(name) == updates:
                    continue
            if obj is None or obj.type not in ("MESH", "CURVE", "CURVES") or signature(obj) != was:
                _marks = None
                return False
            compared[name] = updates
        _marks["epoch"] = epoch
    return True


def compare_all() -> None:
    """An undo or a redo replaced the data: the next comparison reads every
    object, whatever was reported of it."""
    if _marks is not None:
        _marks["compared"].clear()


def marked(scene, epoch: int) -> list:
    """The records to draw now. *epoch* counts the object updates seen so far."""
    if _marks is None or _marks["scene"] != scene.session_uid \
            or scene.frame_current != _marks["frame"] or not _still_holds(epoch):
        return []
    return _marks["records"]


def result(scene, epoch: int) -> dict | None:
    """The counts of the last check of *scene*, or None when there is none that
    still holds. Cheap while *epoch* stays. Off the checked frame it answers
    only if nothing was updated since it last compared the objects."""
    if _marks is None or _marks["scene"] != scene.session_uid:
        return None
    if scene.frame_current != _marks["frame"]:
        return dict(_marks["counts"]) if _marks["epoch"] == epoch else None
    return dict(_marks["counts"]) if _still_holds(epoch) else None


def bring_into_view(context) -> None:
    """Center the view on the marks when none of them is on screen."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d  # pyright: ignore

    area = context.area
    if area is None or area.type != "VIEW_3D":
        return
    view = area.spaces.active.region_3d
    region = next((r for r in area.regions if r.type == "WINDOW"), None)
    if region is None or view.view_perspective == "CAMERA":
        return
    points = [Vector(corner) for record in records() for tri in record["tris"] for corner in tri]
    if not points:
        return
    for point in points:
        at = location_3d_to_region_2d(region, view, point)
        if at is not None and 0 <= at.x <= region.width and 0 <= at.y <= region.height:
            return
    center = sum(points, Vector()) / len(points)
    view.view_location = center
    view.view_distance = max(3.0 * max((p - center).length for p in points), 0.5)
