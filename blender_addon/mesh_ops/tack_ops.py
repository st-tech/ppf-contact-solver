# File: tack_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tacks: two pieces of cloth held together at one spot, as a button holds the
# two fronts of a jacket. A tack is a disc of stitches between a place on each
# piece's flat pattern, each with the length it rests at. A place on the
# pattern outlives a new mesh, so the stitches are worked out when the scene is
# sent. A tack closes no seam: no weld, no bend, nothing joined after a fetch.

import math

import numpy as np

import bpy  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from bpy_extras import view3d_utils  # pyright: ignore

from ..core import selection
from ..core.availability import refuse_when_unavailable
from ..core.float_text import decimal_floats
from ..core.utils import attach_modal
from ..core.uuid_registry import get_object_by_uuid, get_or_create_object_uuid
from ..i18n.text import iface_
from ..models.groups import get_addon_data
from . import fasten_ops, highlight, seam_ops

# Stitches on each ring, from the middle out.
_RINGS = ((0.0, 1), (0.5, 6), (1.0, 12))
# How far outside its triangle a place still counts as on the pattern.
_SLACK = 1e-6
# How far out of a triangle, in its own weights, ``_Piece.find`` still looks.
_AROUND = 0.005


def tacks(scene):
    return get_addon_data(scene).state.tacks


def pieces(tack) -> tuple:
    return get_object_by_uuid(tack.object_a_uuid), get_object_by_uuid(tack.object_b_uuid)


class _Piece:
    """The flat pattern of a piece, its vertices per corner and where they are
    in the pose that is sent."""

    def __init__(self, scene, obj):
        self.obj = obj
        with fasten_ops.reads_once():
            self.uv, _name = fasten_ops._laid_triangles(scene, obj)
            self.tri = fasten_ops._triangle_corners(obj)[1]
            self.world = fasten_ops.read_once(obj, "posed", lambda: seam_ops._world_array(scene, obj))
        self.co = self.world[self.tri]
        self.settings = seam_ops.pattern_settings(scene, obj)
        self.edges = (self.uv[:, 1:] - self.uv[:, :1]).astype(np.float64)
        self.area = self.edges[:, 0, 0] * self.edges[:, 1, 1] - self.edges[:, 0, 1] * self.edges[:, 1, 0]
        self._box = None

    def find(self, spots) -> tuple:
        """``(triangle, weights, inside)`` of each pattern place of *spots*.

        The places of one hold lie close together, so they are measured against
        the triangles around them. A place that is on none of those is measured
        against all of them."""
        spots = np.asarray(spots, dtype=np.float64)
        if self._box is None:
            # A corner each too: ``min`` over an axis of three takes ten times as long.
            a, b, c = (self.uv[:, k] for k in range(3))
            low, high = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
            # Out here a triangle's smallest weight is below -_AROUND.
            pad = 3.0 * _AROUND * (high - low).max(axis=1, keepdims=True)
            # A column each: numpy compares those several times faster.
            self._box = (*(low - pad).T.copy(), *(high + pad).T.copy())
        low_u, low_v, high_u, high_v = self._box
        (least_u, least_v), (most_u, most_v) = spots.min(axis=0), spots.max(axis=0)
        near = np.flatnonzero((low_u <= most_u) & (high_u >= least_u) & (low_v <= most_v) & (high_v >= least_v))
        if not len(near):
            return self._among(spots, slice(None))
        face, weights, inside = self._among(spots, near)
        face = near[face]
        out = ~(inside >= -_SLACK)
        if out.any():
            face[out], weights[out], inside[out] = self._among(spots[out], slice(None))
        return face, weights, inside

    def _among(self, spots, some) -> tuple:
        """``find`` among the triangles *some*, numbered as they come there."""
        edges, area = self.edges[some], self.area[some]
        off = spots[:, None] - self.uv[some][None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            b = (off[..., 0] * edges[:, 1, 1] - off[..., 1] * edges[:, 1, 0]) / area
            c = (edges[:, 0, 0] * off[..., 1] - edges[:, 0, 1] * off[..., 0]) / area
        weights = np.stack((1.0 - b - c, b, c), axis=-1)
        within = np.nan_to_num(weights.min(axis=-1), nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
        face = within.argmax(axis=1)
        at = np.arange(len(face))
        return face, weights[at, face], within[at, face]

    def frame(self, spot) -> tuple:
        """``(place, along)`` of a pattern place: where it is in the world, and
        the world step for a step of one along u and along v."""
        face, weights, _ = self.find([spot])
        world = self.co[face[0]]
        steps = np.linalg.solve(self.edges[face[0]], world[1:] - world[0])
        return weights[0] @ world, steps

    def per_meter(self, spot) -> float:
        """Pattern units in a meter of cloth at *spot*."""
        if self.settings:
            return 1.0 / self.settings[1]
        return 1.0 / math.sqrt(np.linalg.norm(np.cross(*self.frame(spot)[1])))


def piece_of(scene, obj, read) -> _Piece:
    """The :class:`_Piece` of *obj*, read once into *read*, a dict that lives no
    longer than the one look at the scene it serves, a refusal too. None reads
    it anew."""
    if read is None:
        return _Piece(scene, obj)
    piece = read.get(obj)
    if piece is None:
        try:
            piece = _Piece(scene, obj)
        except ValueError as exc:
            piece = exc
        read[obj] = piece
    if isinstance(piece, ValueError):
        raise piece
    return piece


def _turn_between(a, b, spot_a, spot_b) -> np.ndarray:
    """The turn, or mirror, of the pattern of *b* against that of *a* that lays
    the two discs on each other as the pieces are posed."""
    along_a, along_b = a.frame(spot_a)[1], b.frame(spot_b)[1]
    left, _, right = np.linalg.svd(along_a @ along_b.T)
    return left @ right


def rows(scene, tack, read=None) -> tuple:
    """``(ind, w)`` of the stitches of *tack*. The part of the disc beyond the
    edge of either piece is left out."""
    obj_a, obj_b = pieces(tack)
    a = piece_of(scene, obj_a, read)
    b = a if obj_b == obj_a else piece_of(scene, obj_b, read)
    spot_a, spot_b = np.array(tack.point_a, dtype=np.float64), np.array(tack.point_b, dtype=np.float64)
    disc = np.array([(tack.radius * r * math.cos(2 * math.pi * k / n), tack.radius * r * math.sin(2 * math.pi * k / n))
                     for r, n in _RINGS for k in range(n)])
    face_a, weight_a, in_a = a.find(spot_a + disc * a.per_meter(spot_a))
    face_b, weight_b, in_b = b.find(spot_b + disc @ _turn_between(a, b, spot_a, spot_b) * b.per_meter(spot_b))
    kept = np.flatnonzero((in_a > -_SLACK) & (in_b > -_SLACK))
    ind = [[*map(int, a.tri[face_a[k]]), *map(int, b.tri[face_b[k]])] for k in kept]
    w = []
    for k in kept:
        sides = [np.clip(side[k], 0.0, 1.0) for side in (weight_a, weight_b)]
        w.append([float(x) for side in sides for x in side / side.sum()])
    return ind, w


def problem(scene, tack, read=None):
    """Why *tack* cannot be sent, or None."""
    obj_a, obj_b = pieces(tack)
    for obj, name in ((obj_a, tack.object_a), (obj_b, tack.object_b)):
        if obj is None or not obj.users_scene:
            return iface_("'{name}' is gone").format(name=name)
        if not seam_ops._is_shell(scene, obj):
            return iface_("'{name}' is not in a Shell group").format(name=obj.name)
    read = {} if read is None else read
    try:
        for obj, spot in ((obj_a, tack.point_a), (obj_b, tack.point_b)):
            if piece_of(scene, obj, read).find([tuple(spot)])[2][0] < -1e-3:
                return iface_("the place on '{name}' is no longer on its pattern").format(name=obj.name)
    except ValueError as exc:
        return str(exc)
    return None


def uv_at(point, corners, uv) -> np.ndarray:
    """The pattern place at *point* of the triangle *corners* ``(3, 3)``, whose
    corners are at *uv* ``(3, 2)``.

    In double precision, with weights that add to 1: a pattern may lie meters
    from its origin, and a sum that is off moves the place by that much of its
    distance."""
    a, b, c = np.asarray(corners, dtype=np.float64)
    sides = np.stack((b - a, c - a))
    s, t = np.linalg.lstsq(sides.T, np.asarray(point, dtype=np.float64) - a, rcond=None)[0]
    weights = np.clip((1.0 - s - t, s, t), 0.0, None)
    return weights @ np.asarray(uv, dtype=np.float64) / weights.sum()


def straight_under(scene, obj_a, spot, obj_b, read=None) -> tuple:
    """The pattern place of *obj_b* nearest to *spot* of *obj_a*, as the pieces
    are posed."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    a, b = piece_of(scene, obj_a, read), piece_of(scene, obj_b, read)
    tree = BVHTree.FromPolygons(b.world.tolist(), b.tri.tolist(), all_triangles=True)
    met, _way, face, _far = tree.find_nearest(Vector(a.frame(spot)[0]))
    if met is None:
        raise ValueError(iface_("The faces of '{name}' have no area").format(name=obj_b.name))
    u, v = uv_at(met, b.co[face], b.uv[face])
    return float(u), float(v)


def apart(scene, tack, read=None) -> float:
    """How far the two places of *tack* are from each other, as posed."""
    obj_a, obj_b = pieces(tack)
    return float(np.linalg.norm(piece_of(scene, obj_a, read).frame(tack.point_a)[0]
                                - piece_of(scene, obj_b, read).frame(tack.point_b)[0]))


def pulls(tack, gap) -> str:
    """What to say of a tack that starts *gap* apart, or ""."""
    if gap <= max(3.0 * tack.distance, 0.02):
        return ""
    return iface_("The pieces are {gap} mm apart there. A tack holds pieces that already meet; "
                  "if it has to pull them, change the cut").format(gap=round(gap * 1e3))


def _place(scene, obj, at, read=None) -> tuple:
    """A vertex or a pattern place of *obj* as a pattern place."""
    piece = piece_of(scene, obj, read)
    if isinstance(at, (int, np.integer)):
        return fasten_ops._spot(scene, int(at), obj)
    if piece.find([at])[2][0] < -1e-3:
        raise ValueError(iface_("({u}, {v}) is not on the pattern of '{name}'").format(
            u=f"{at[0]:g}", v=f"{at[1]:g}", name=obj.name))
    return float(at[0]), float(at[1])


def add(scene, obj_a, point_a, obj_b, point_b, radius=None, distance=None, strength=None, name="",
        read=None):
    """Tack *obj_a* at *point_a* to *obj_b* at *point_b*, each a vertex or a
    pattern place ``(u, v)``; *point_b* None is the place straight under the first. The name of a tack that is there changes that one.
    A *radius*, *distance* or *strength* of None stays as that tack has it, and
    is 0.010, 0.004 and 4 on a new one.
    Raises ValueError and changes nothing when refused. Returns its index.
    *read* is ``piece_of``'s."""
    read = {} if read is None else read
    seam_ops._require_writable(scene)
    for obj in (obj_a, obj_b):
        if obj.type != "MESH" or not seam_ops._is_shell(scene, obj):
            raise ValueError(iface_("Only cloth can be tacked: '{name}' is not in a Shell group").format(name=obj.name))
    if point_b is None and obj_a == obj_b:
        raise ValueError(iface_("Say where on '{name}' the second place is").format(name=obj_b.name))
    held = tacks(scene)
    taken = [tack.name for tack in held]
    index = taken.index(name.strip()) if name.strip() in taken else len(held)
    there = held[index] if index < len(held) else None
    radius, distance, strength = (
        value if value is not None else getattr(there, key) if there is not None else new
        for key, value, new in (("radius", radius, 0.010), ("distance", distance, 0.004), ("strength", strength, 4.0)))
    first = _place(scene, obj_a, point_a, read)
    spots = first, (straight_under(scene, obj_a, first, obj_b, read) if point_b is None
                    else _place(scene, obj_b, point_b, read))
    if obj_a == obj_b:
        apart = math.dist(*spots) / piece_of(scene, obj_a, read).per_meter(spots[0])
        if apart < 2.0 * radius:
            raise ValueError(iface_("The two places of '{name}' are closer than the tack is wide").format(name=obj_a.name))
    uuids = get_or_create_object_uuid(obj_a), get_or_create_object_uuid(obj_b)
    if not all(uuids):
        raise ValueError(iface_("A piece is library-linked and cannot be written"))
    tack = held[index] if index < len(held) else held.add()
    tack.name = name.strip() or next(n for n in (f"Tack {k}" for k in range(1, len(held) + 1)) if n not in taken)
    tack.object_a, tack.object_b = obj_a.name, obj_b.name
    tack.object_a_uuid, tack.object_b_uuid = uuids
    tack.point_a, tack.point_b = spots
    tack.radius, tack.distance, tack.strength = radius, distance, strength
    get_addon_data(scene).state.tacks_index = index
    return index


def remove(scene, index) -> None:
    from ..models.collection_utils import safe_update_index

    seam_ops._require_writable(scene)
    held = tacks(scene)
    held.remove(index)
    get_addon_data(scene).state.tacks_index = safe_update_index(index, len(held))


def described(tack) -> dict:
    """The settings of *tack*, each number the short decimal that is stored
    again as the same float: the node graph of a scene is made from these."""
    a, b = (obj.name if obj is not None else held
            for obj, held in zip(pieces(tack), (tack.object_a, tack.object_b)))
    return {"name": tack.name, "object_a": a, "object_b": b,
            **decimal_floats({"at_a": list(tack.point_a), "at_b": list(tack.point_b), "radius": tack.radius,
                              "distance": tack.distance, "strength": tack.strength})}


def remove_for(scene, uuids) -> None:
    """Remove every tack of the objects *uuids*, whose membership of their
    group ends."""
    from ..models.collection_utils import index_after_removal

    state = get_addon_data(scene).state
    gone = [k for k, tack in enumerate(state.tacks) if {tack.object_a_uuid, tack.object_b_uuid} & set(uuids)]
    for index in reversed(gone):
        state.tacks.remove(index)
    if gone:
        state.tacks_index = index_after_removal(state.tacks_index, gone, len(state.tacks))


def first_problem(scene, read=None) -> str:
    """Why a tack of *scene* cannot be sent, naming it, or ""."""
    read = {} if read is None else read
    for tack in tacks(scene):
        why = problem(scene, tack, read)
        if why is not None:
            return iface_("Tack '{tack}': {why}").format(tack=tack.name, why=why)
    return ""


def encoded(scene) -> list:
    """The stitch entries of every tack, or a refusal naming the one that
    cannot be sent."""
    out, read = [], {}
    why = first_problem(scene, read)
    if why:
        raise ValueError(why)
    for tack in tacks(scene):
        ind, w = rows(scene, tack, read)
        out.append({
            "source_uuid": tack.object_a_uuid, "target_uuid": tack.object_b_uuid,
            "ind": ind, "w": w,
            # The pull is shared, so a disc cut by an edge holds as firmly.
            "stitch_stiffness": float(tack.strength) / len(ind),
            "rest_length": [float(tack.distance)] * len(ind),
        })
    return out


def marks(scene, points_of) -> list:
    """``(place on A, place on B)`` in the world of every tack that can be
    drawn; *points_of* gives the vertices of an object as shown, or None."""
    out, read, shown = [], {}, {}
    for tack in tacks(scene):
        if problem(scene, tack, read) is not None:
            continue
        ends = []
        for obj, spot in zip(pieces(tack), (tack.point_a, tack.point_b)):
            if obj not in shown:
                shown[obj] = points_of(obj)
            points, piece = shown[obj], piece_of(scene, obj, read)
            face, weights, _ = piece.find([tuple(spot)])
            corners = piece.tri[face[0]]
            if points is None or corners.max() >= len(points):
                break
            ends.append(weights[0] @ np.asarray(points, dtype=np.float64)[corners])
        if len(ends) == 2:
            out.append(ends)
    return out


# How far under the first layer the second is looked for, in meters.
_REACH = 0.10
_HOW = "Tack: click where two layers lie on each other, Esc leaves"


# [node] tack
# [feature] op:object.tailor_tack
@refuse_when_unavailable
class OBJECT_OT_TailorTack(Operator):
    """Click the cloth: the piece there and the one under it are held together at that spot, as by a button"""

    bl_idname = "object.tailor_tack"
    bl_label = "Tack"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return (context.area is not None and context.area.type == "VIEW_3D" and selection.mode(context) == "OBJECT"
                and seam_ops._poll(cls))

    def invoke(self, context, event):
        self._area, self._window, self._workspace = context.area, context.window, context.workspace
        self._timer = attach_modal(self, context, 0.5)
        self._window.cursor_modal_set("CROSSHAIR")
        self._workspace.status_text_set(iface_(_HOW))
        highlight.show(self._area)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        """A script has no pointer; it calls ``solver.tack``."""
        # [feature] msg:OBJECT_OT_TailorTack.click_where_two_layers_lie_on
        # [feature] msg:OBJECT_OT_TailorTack.click_where_two_layers_lie_on
        self.report({"ERROR"}, iface_("Click where two layers lie on each other"))
        return {"CANCELLED"}

    def _leave(self):
        bpy.context.window_manager.event_timer_remove(self._timer)
        self._window.cursor_modal_restore()
        self._workspace.status_text_set(None)
        highlight.hide()

    def _through(self, context, event):
        """The two layers under the pointer, or None."""
        region = next(r for r in self._area.regions if r.type == "WINDOW")
        spot = event.mouse_x - region.x, event.mouse_y - region.y
        if not (0 <= spot[0] < region.width and 0 <= spot[1] < region.height):
            return None
        sight = self._area.spaces.active.region_3d
        way = view3d_utils.region_2d_to_vector_3d(region, sight, spot)
        cloth = set(seam_ops.shells_among(context.scene, context.visible_objects))
        top = fasten_ops.cloth_met(context, cloth.__contains__, view3d_utils.region_2d_to_origin_3d(region, sight, spot), way)
        if top is None:
            return None
        # The needle goes straight through the cloth, not along the view.
        needle = top[4] if top[4].dot(way) > 0.0 else -top[4]
        under = fasten_ops.cloth_met(context, (cloth - {top[0]}).__contains__, top[3], needle)
        if under is None or (under[3] - top[3]).length > _REACH:
            return None
        return top, under

    def _beside(self, event):
        """Whether the pointer is off the 3D view: over its sidebar, toolbar
        or header, or in another editor."""
        def under(r):
            return r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height

        return not under(self._area) or any(
            under(r) for r in self._area.regions if r.type != "WINDOW" and r.width > 1 and r.height > 1)

    def modal(self, context, event):
        try:
            if event.type in {"MOUSEMOVE", "LEFTMOUSE"} and self._beside(event):
                # A press on a button asks for that button, which lights up
                # under the pointer first.
                if event.type == "MOUSEMOVE" or event.value != "PRESS":
                    return {"PASS_THROUGH"}
                self._leave()
                return {"CANCELLED", "PASS_THROUGH"}
            if event.type == "MOUSEMOVE":
                met = self._through(context, event) or ()
                highlight.outline(context.evaluated_depsgraph_get(), [layer[0] for layer in met])
                return {"RUNNING_MODAL"}
            if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
                self._leave()
                return {"CANCELLED"}
            if event.type == "LEFTMOUSE" and event.value == "PRESS":
                met = self._through(context, event)
                if met is None:
                    # [feature] msg:OBJECT_OT_TailorTack.click_where_two_layers_lie_on
                    self.report({"WARNING"}, iface_("Click where two layers lie on each other"))
                    return {"RUNNING_MODAL"}
                top, under = met
                read = {}
                tack = tacks(context.scene)[add(context.scene, top[0], top[1], under[0], under[1], read=read)]
                self._leave()
                why = pulls(tack, apart(context.scene, tack, read))
                if why:
                    self.report({"WARNING"}, why)
                return {"FINISHED"}
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"RUNNING_MODAL"}
        except (ReferenceError, StopIteration):     # the 3D view is gone
            self._leave()
            return {"CANCELLED"}
        return {"RUNNING_MODAL"} if event.type in {"LEFTMOUSE", "RIGHTMOUSE", "ESC"} or event.ascii else {"PASS_THROUGH"}

    def cancel(self, context):
        self._leave()


# [node] action.remove_tack
# [feature] op:object.tailor_remove_tack
@refuse_when_unavailable
class OBJECT_OT_TailorRemoveTack(Operator):
    """Remove the selected tack: the two pieces are free there again"""

    bl_idname = "object.tailor_remove_tack"
    bl_label = "Remove Tack"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        state = get_addon_data(context.scene).state
        return 0 <= state.tacks_index < len(state.tacks) and seam_ops._poll(cls)

    def execute(self, context):
        remove(context.scene, get_addon_data(context.scene).state.tacks_index)
        return {"FINISHED"}


classes = (OBJECT_OT_TailorTack, OBJECT_OT_TailorRemoveTack)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    # Ends a running modal first: Blender frees one of an unregistered class
    # without calling its cancel().
    unregister_classes(classes)
