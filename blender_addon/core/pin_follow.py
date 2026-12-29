# File: pin_follow.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin that follows the surface of a collider ("Follow Surface").
#
# The pin stores the collider and nothing else. Each encode derives the motion
# of the pinned vertices from the motion the collider itself is sent with, so
# the two cannot disagree: capture the collider again, or move its keys, and
# the next Transfer carries both.
#
# Each vertex keeps its offset from the nearest point of the collider's skin in
# the starting pose. The offset turns with the skin around that point.

from __future__ import annotations

import threading

from typing import NamedTuple

import numpy as np

from ..i18n.text import iface_
from .stepped import in_thread

# Points searched against the collider per step, so the staged Transfer keeps
# drawing.
_POINTS_PER_STEP = 2000


# ---------------------------------------------------------------------------
# Geometry (numpy only)
# ---------------------------------------------------------------------------

def _tensors(pose, start_sides, rest_normals, faces):
    """What each face adds to the fit of the skin's turn, ``(faces, 3, 3)``:
    its edges and its normal now, against the same in the starting pose."""
    corners = pose[faces]
    edges = corners[:, (1, 2, 0)] - corners
    normals = np.cross(edges[:, 0], edges[:, 1])
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals), where=length > 0.0)
    return (np.einsum("fki,fkj->fij", edges, start_sides)
            + np.einsum("fi,fj->fij", normals, rest_normals))


def _rotations(tensors):
    """The rotation nearest to each ``(n, 3, 3)`` tensor."""
    u, _, vt = np.linalg.svd(tensors)
    flip = np.linalg.det(u) * np.linalg.det(vt) < 0.0
    u[flip, :, 2] *= -1.0
    return u @ vt


class Binding:
    """Points held to a triangle mesh by their nearest skin.

    *points* ``(p, 3)`` and *rest* ``(v, 3)`` share one space. ``face[i]`` and
    ``nearest[i]`` are the triangle of *triangles* nearest to point ``i`` and
    the point on it. The turn at a point is fitted to the faces around the
    three corners of its triangle, weighted as the point sits among them, so
    it changes smoothly from one triangle to the next.
    """

    def __init__(self, points, rest, triangles, face, nearest):
        points = np.asarray(points, dtype=np.float64)
        nearest = np.asarray(nearest, dtype=np.float64)
        triangles = np.asarray(triangles, dtype=np.int64)
        corners = triangles[np.asarray(face, dtype=np.int64)]
        skin = np.unique(corners)
        touching = triangles[np.isin(triangles, skin).any(axis=1)]
        # Only the vertices of those faces are read from each frame.
        self.vertices, local = np.unique(touching, return_inverse=True)
        self._faces = local.reshape(-1, 3)
        self._corners = np.searchsorted(self.vertices, corners)
        base = np.asarray(rest, dtype=np.float64)[self.vertices]

        # Where each nearest point sits among its triangle's corners.
        a, b, c = (base[self._corners[:, k]] for k in range(3))
        sides = np.stack([b - a, c - a], axis=2)
        along = np.einsum("pij,pj->pi", np.linalg.pinv(sides), nearest - a)
        weights = np.clip(np.column_stack([1.0 - along.sum(axis=1), along]), 0.0, None)
        self._weights = weights / weights.sum(axis=1, keepdims=True)

        # The faces around each corner vertex, as one sorted list of pairs.
        at, order = self._faces.ravel(), np.repeat(np.arange(len(self._faces)), 3)
        by_vertex = np.argsort(at, kind="stable")
        self._ring = order[by_vertex]
        self._ring_start = np.searchsorted(at[by_vertex], np.arange(len(self.vertices)))

        spans = base[self._faces]
        self._rest_edges = spans[:, (1, 2, 0)] - spans
        self._rest_normals = np.cross(self._rest_edges[:, 0], self._rest_edges[:, 1])
        self._offsets = points - self._skin_points(base)

    def _skin_points(self, pose):
        return np.einsum("pk,pki->pi", self._weights, pose[self._corners])

    def at(self, pose):
        """Where the points are when the mesh's ``vertices`` are at *pose*."""
        pose = np.asarray(pose, dtype=np.float64)
        tensors = _tensors(pose, self._rest_edges, self._rest_normals, self._faces)
        rings = np.add.reduceat(tensors[self._ring], self._ring_start, axis=0)
        turns = _rotations(np.einsum("pk,pkij->pij", self._weights, rings[self._corners]))
        return self._skin_points(pose) + np.einsum("pij,pj->pi", turns, self._offsets)


# ---------------------------------------------------------------------------
# What a pin may follow
# ---------------------------------------------------------------------------

class Collider(NamedTuple):
    obj: object
    assigned: object


def colliders(scene) -> dict:
    """``{uuid: Collider}`` of every mesh the active Static groups send."""
    from ..models.groups import iterate_active_object_groups
    from .uuid_registry import get_object_by_uuid

    found = {}
    for group in iterate_active_object_groups(scene):
        if group.object_type != "STATIC":
            continue
        for assigned in group.assigned_objects:
            obj = get_object_by_uuid(assigned.uuid) if assigned.included and assigned.uuid else None
            if obj is not None and obj.type == "MESH":
                found[assigned.uuid] = Collider(obj, assigned)
    return found


def follows(pin_item) -> bool:
    """Whether *pin_item* follows a surface, one that is gone included."""
    return bool(getattr(pin_item, "follow_name", ""))


def followed_name(pin_item) -> str:
    """The followed object's name now, or the name it had when it is gone."""
    from .uuid_registry import get_object_by_uuid

    uid = pin_item.follow_uuid
    obj = get_object_by_uuid(uid) if uid else None
    return obj.name if obj is not None else pin_item.follow_name


def set_followed(pin_item, name: str) -> None:
    """Follow the object *name*; an empty name stops. A collider of that name
    is taken before any other object."""
    import bpy  # pyright: ignore

    from .uuid_registry import get_or_create_object_uuid

    if name == followed_name(pin_item):
        return
    obj = next((c.obj for c in colliders(pin_item.id_data).values() if c.obj.name == name),
               bpy.data.objects.get(name) if name else None)
    pin_item.follow_uuid = get_or_create_object_uuid(obj) if obj is not None else ""
    pin_item.follow_name = name


def not_a_collider(name: str) -> str:
    return iface_(
        "'{name}' is not a mesh in an active Static group, so a pin cannot follow it"
    ).format(name=name)


def pin_refusal(group, pin_type: str, has_motion: bool) -> str:
    """Why a pin of *group* on an object of *pin_type* cannot follow any
    surface, or "". *has_motion* says it has operations, keyframes or a
    capture."""
    from ..models.groups import rigid_pin_refusal

    rigid = rigid_pin_refusal(group, iface_("Follow Surface"))
    if rigid:
        return rigid
    if pin_type not in ("MESH", "CURVES"):
        return iface_("Follow Surface needs a pin on a mesh or a Hair Curves object")
    if has_motion:
        return iface_(
            "The pin already moves by its operations, keyframes or capture; "
            "remove them before it follows a surface"
        )
    return ""


# Why nothing else may move a pin that follows a surface.
PIN_FOLLOWS = "The pin follows a surface; clear Follow Surface first"


def other_motion_refusal(pin_item) -> str:
    """Why *pin_item* takes no motion of its own, or ""."""
    return iface_(PIN_FOLLOWS) if follows(pin_item) else ""


def collider_refusal(collider, context, allow_eval: bool = True) -> str:
    """Why the motion of *collider* cannot be followed yet, or "".
    *allow_eval* False reads declarations only, for a panel's draw."""
    from .pc2 import has_static_deform_animation
    from .utils import _may_move, static_mesh_deforms

    obj = collider.obj
    if not len(obj.data.polygons):
        return iface_("'{name}' has no faces to follow").format(name=obj.name)
    if has_static_deform_animation(obj):
        return ""
    if static_mesh_deforms(obj, context, allow_eval=allow_eval):
        return iface_(
            "'{name}' deforms; press Capture Deformation on its row so the pin can follow it"
        ).format(name=obj.name)
    if len(collider.assigned.static_ops) and not _may_move(obj):
        return iface_(
            "'{name}' moves by Transform operations, which a pin cannot follow; "
            "keyframe the object instead"
        ).format(name=obj.name)
    return ""


def refusal(scene, context, group, pin_item, pin_obj, allow_eval: bool = True) -> str:
    """Why *pin_item* cannot follow the surface it names, or ""."""
    why = pin_refusal(group, pin_obj.type, len(pin_item.operations) > 0)
    if why:
        return why
    collider = colliders(scene).get(pin_item.follow_uuid)
    if collider is None:
        return not_a_collider(followed_name(pin_item))
    if collider.obj == pin_obj:
        return iface_("A pin cannot follow its own object")
    return collider_refusal(collider, context, allow_eval)


def collider_names(scene) -> list:
    """What the panel's picker offers."""
    return sorted(c.obj.name for c in colliders(scene).values())


# ---------------------------------------------------------------------------
# The motion, at encode time
# ---------------------------------------------------------------------------

def track_key(group, pin_item) -> tuple:
    return (group.uuid, pin_item.object_uuid, pin_item.name)


def _matrix(m):
    return np.array([list(row) for row in m], dtype=np.float64)


def _bind_steps(collider, context, state, pin_obj, pin_type, indices, rest):
    """The pinned *indices* of *pin_obj* bound to the skin at *rest*. Every
    position is in solver world space, in the pose the solve starts from."""
    from mathutils.bvhtree import BVHTree  # pyright: ignore

    from .encoder.mesh import _start_frame_eval_local_verts
    from .hair_curves import local_positions
    from .numpy_mesh_utils import loop_triangle_indices
    from .transform import world_matrix

    local = _start_frame_eval_local_verts(pin_obj, context, state, pin_type)
    if local is None:
        # The solve starts from the mesh itself then (_shipped_local_verts).
        if pin_obj.type == "CURVES":
            local = local_positions(pin_obj)
        else:
            local = np.empty(len(pin_obj.data.vertices) * 3, dtype=np.float32)
            pin_obj.data.vertices.foreach_get("co", local)
            local = local.reshape(-1, 3)
    world = _matrix(world_matrix(pin_obj))
    points = local[indices].astype(np.float64) @ world[:3, :3].T + world[:3, 3]

    triangles = loop_triangle_indices(collider.obj.data)
    tree = BVHTree.FromPolygons(rest.tolist(), triangles.tolist(), all_triangles=True)
    hits = []
    for start in range(0, len(points), _POINTS_PER_STEP):
        yield
        hits.extend(tree.find_nearest(p)
                    for p in points[start:start + _POINTS_PER_STEP].tolist())
    face = [hit[2] for hit in hits]
    nearest = np.array([hit[0] for hit in hits], dtype=np.float64)
    return (yield from in_thread(
        lambda: Binding(points, rest, triangles, face, nearest),
        len(points) + len(rest)))


def _motion(binding, pose, frames: int, stopped):
    """Where *binding*'s points are at each of *frames* poses of the skin.
    numpy only, so it may run on a thread; *stopped* (an Event) ends it early."""
    positions = np.empty((frames, len(binding._weights), 3), dtype=np.float32)
    for k in range(frames):
        if stopped.is_set():
            break
        positions[k] = binding.at(pose(k, binding.vertices))
    return positions


def track_steps(context, groups, state, start_frame: int):
    """``{track_key: (indices, positions)}`` of every pin in *groups* that
    follows a surface that moves, ``positions[k]`` ``k`` frames after
    *start_frame* in solver world space. Steps for ``steps.drain``. Raises
    ValueError, naming the pin, where one cannot follow.

    Runs with the scene at the starting frame.
    """
    from ..models.groups import decode_vertex_group_identifier
    from .encoder.mesh import _start_frame_eval_local_verts
    from .encoder.pin import _get_pin_indices
    from .pc2 import get_static_deform_cache
    from .transform import world_matrix, zup_to_yup
    from .utils import _may_move, transform_animation_steps
    from .uuid_registry import resolve_pin

    scene = context.scene
    wanted = []
    for group in groups:
        if group.object_type == "STATIC":
            continue
        shipped = {a.uuid for a in group.assigned_objects if a.included}
        for pin_item in group.pin_vertex_groups:
            if not follows(pin_item) or pin_item.object_uuid not in shipped:
                continue
            obj = resolve_pin(pin_item)
            if obj is None:
                continue
            _, vg_name = decode_vertex_group_identifier(pin_item.name)
            why = refusal(scene, context, group, pin_item, obj)
            if why:
                raise ValueError(iface_("Pin '{vg_name}' on '{object}': {why}").format(
                    vg_name=vg_name, object=obj.name, why=why))
            indices = np.asarray(_get_pin_indices(obj, vg_name), dtype=np.int64)
            if len(indices):
                wanted.append((group, pin_item, obj, vg_name, indices))
    if not wanted:
        return {}

    found = colliders(scene)
    followed = {p.follow_uuid: found[p.follow_uuid] for _, p, _, _, _ in wanted}
    caches = {uid: get_static_deform_cache(c.obj) for uid, c in followed.items()}
    rigid = [c.obj for uid, c in followed.items() if caches[uid] is None and _may_move(c.obj)]
    motion = yield from transform_animation_steps(rigid, context, start_frame, state.frame_count)

    tracks = {}
    for group, pin_item, obj, vg_name, indices in wanted:
        collider = followed[pin_item.follow_uuid]
        name, count = collider.obj.name, len(collider.obj.data.vertices)
        cache, moves = caches[pin_item.follow_uuid], motion.get(name)
        if cache is not None:
            if cache.shape[1] != count:
                raise ValueError(iface_(
                    "Pin '{vg_name}' on '{object}': the mesh of '{name}' changed since its "
                    "deformation was captured; press Capture Deformation on its row again"
                ).format(vg_name=vg_name, object=obj.name, name=name))
            rest, frames = cache[0].astype(np.float64), len(cache)

            def pose(k, vertices, cache=cache):
                return cache[k][vertices]
        elif moves is not None:
            local = _start_frame_eval_local_verts(collider.obj, context, state, "STATIC")
            if local is None:
                local = np.empty(count * 3, dtype=np.float32)
                collider.obj.data.vertices.foreach_get("co", local)
                local = local.reshape(-1, 3)
            local = local.astype(np.float64)
            matrices = _rigid_matrices(moves)
            start = _matrix(world_matrix(collider.obj))
            rest, frames = local @ start[:3, :3].T + start[:3, 3], len(matrices)

            def pose(k, vertices, local=local, matrices=matrices):
                return local[vertices] @ matrices[k][:3, :3].T + matrices[k][:3, 3]
        else:
            continue  # The collider stands still, and so does the pin.
        if frames < 2:
            continue
        binding = yield from _bind_steps(
            collider, context, state, obj, group.object_type, indices, rest)
        yield
        # A frame of a large pin takes a few hundred ms: on a thread, the
        # window draws meanwhile.
        stopped = threading.Event()
        try:
            positions = yield from in_thread(
                lambda: _motion(binding, pose, frames, stopped),
                # A frame also costs what some 200 points do.
                frames * (len(indices) + len(binding.vertices) + 200))
        finally:
            stopped.set()
        if not np.isfinite(positions).all():
            raise ValueError(iface_(
                "Pin '{vg_name}' on '{object}': the motion of '{name}' is not finite"
            ).format(vg_name=vg_name, object=obj.name, name=name))
        tracks[track_key(group, pin_item)] = (indices, positions)
    return tracks


def _rigid_matrices(moves) -> list:
    """The solver world matrix of each sampled frame of a moving collider."""
    from mathutils import Matrix, Quaternion, Vector  # pyright: ignore

    return [
        _matrix(Matrix.LocRotScale(Vector(t), Quaternion(q), Vector(s)))
        for t, q, s in zip(moves["translation"], moves["quaternion"], moves["scale"])
    ]
