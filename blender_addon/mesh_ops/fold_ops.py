# File: fold_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Fold lines inside a SHELL piece, as a pleat, a pressed crease or a turned
# lapel: edges that rest at an angle of their own instead of the group's.
#
# They are held on the mesh, in the edge attribute ``fold_lines.ATTRIBUTE``: the
# angle in degrees, 0 for no fold line. Blender keeps such a value with its edge
# through undo, a saved file, a renumbering and a subdivision, so no list of
# vertex numbers can go stale. What can go wrong with an edit is that an edge
# loses one of its two faces; ``fold_issue`` says so and Transfer refuses it.
# The maths is ``core/fold_lines.py``.

import math

import numpy as np

import bpy  # pyright: ignore

from bpy.types import Operator  # pyright: ignore
from bpy.props import FloatProperty  # pyright: ignore

from ..core import edit_sync, fold_lines, selection, stitch_lines
from ..core.availability import refuse_when_unavailable
from ..core.linked_data import linked_data_refusal
from ..core.numpy_mesh_utils import edge_vertex_indices
from ..core.seam import chains_from_edges
from ..i18n.text import iface_
from ..models.groups import get_addon_data, invalidate_overlays
from . import seam_ops

# Two stored angles nearer than this are one line's.
_SAME = 0.005


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------


def _held(mesh):
    """The attribute with the angles of *mesh*, or None. Raises ValueError when
    something else goes by its name."""
    held = mesh.attributes.get(fold_lines.ATTRIBUTE)
    if held is not None and (held.domain != "EDGE" or held.data_type != "FLOAT"):
        raise ValueError(iface_(
            "The attribute '{attribute}' of '{mesh}' is not a value of its edges; "
            "rename or remove it"
        ).format(attribute=fold_lines.ATTRIBUTE, mesh=mesh.name))
    return held


def read_folds(obj) -> tuple:
    """``(edges, angles)`` of the fold lines of mesh *obj*: the two vertices of
    each edge ``(N, 2)`` and its angle in degrees. Reads what Edit Mode shows."""
    none = np.empty((0, 2), dtype=np.int64), np.empty(0)
    if obj.type != "MESH":
        return none
    mesh = obj.data
    if obj.mode == "EDIT":
        import bmesh  # pyright: ignore

        bm = bmesh.from_edit_mesh(mesh)
        layer = bm.edges.layers.float.get(fold_lines.ATTRIBUTE)
        if layer is None:
            return none
        bm.verts.index_update()
        rows = [(e.verts[0].index, e.verts[1].index, e[layer]) for e in bm.edges if e[layer]]
        if not rows:
            return none
        rows = np.array(rows)
        return rows[:, :2].astype(np.int64), rows[:, 2]
    held = _held(mesh)
    if held is None:
        return none
    angles = np.empty(len(mesh.edges), dtype=np.float32)
    held.data.foreach_get("value", angles)
    folded = np.flatnonzero(angles)
    if not len(folded):
        return none
    return edge_vertex_indices(mesh)[folded].astype(np.int64), angles[folded].astype(np.float64)


def _write_folds(obj, wanted, replace) -> None:
    """Store *wanted*, the angle of each edge by ``fold_lines.edge_keys``, on
    mesh *obj*. *replace* takes every other fold line off."""
    mesh = obj.data
    count = len(mesh.vertices)
    held = _held(mesh)
    if obj.mode == "EDIT":
        import bmesh  # pyright: ignore

        bm = bmesh.from_edit_mesh(mesh)
        layers = bm.edges.layers.float
        layer = layers.get(fold_lines.ATTRIBUTE) or layers.new(fold_lines.ATTRIBUTE)
        bm.verts.ensure_lookup_table()
        if replace:
            for e in bm.edges:
                if e[layer]:
                    e[layer] = 0.0
        # Only the edges named are looked up: a mesh has far more of them.
        for key, angle in wanted.items():
            low, high = divmod(key, count)
            e = bm.edges.get((bm.verts[low], bm.verts[high]))
            if e is not None:
                e[layer] = angle
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
    else:
        held = held or mesh.attributes.new(fold_lines.ATTRIBUTE, "FLOAT", "EDGE")
        angles = np.zeros(len(mesh.edges), dtype=np.float32)
        if not replace:
            held.data.foreach_get("value", angles)
        keys = fold_lines.edge_keys(edge_vertex_indices(mesh), count)
        for k in np.flatnonzero(np.isin(keys, list(wanted))).tolist():
            angles[k] = wanted[int(keys[k])]
        if angles.any():
            held.data.foreach_set("value", angles)
        else:
            mesh.attributes.remove(held)
        mesh.update()
    invalidate_overlays()


# --------------------------------------------------------------------------
# What a line may be
# --------------------------------------------------------------------------


def _beside(obj, edges) -> tuple:
    return fold_lines.beside(edges, *seam_ops._corners(obj), len(obj.data.vertices))


def _issue_text(obj, edge, issue) -> str:
    at = {"object": obj.name, "a": int(edge[0]), "b": int(edge[1])}
    if issue == fold_lines.OPEN:
        return iface_(
            "The edge {a}-{b} of '{object}' cannot be a fold line: it has cloth on one side "
            "only. A seam there takes a fold of its own"
        ).format(**at)
    if issue == fold_lines.CROWDED:
        return iface_(
            "The edge {a}-{b} of '{object}' cannot be a fold line: more than two faces meet there"
        ).format(**at)
    return iface_(
        "The edge {a}-{b} of '{object}' cannot be a fold line: the faces beside it point to "
        "opposite sides. Recalculate its normals"
    ).format(**at)


def _first_issue(obj, edges):
    if not len(edges):
        return None
    issue = _beside(obj, edges)[2]
    bad = np.flatnonzero(issue)
    return _issue_text(obj, edges[bad[0]], issue[bad[0]]) if len(bad) else None


def fold_issue(obj):
    """Why a fold line of mesh *obj* cannot fold, or None. An edit of the mesh
    can take the cloth off one side of it."""
    if obj.type != "MESH":
        return None
    try:
        edges, _ = read_folds(obj)
    except ValueError as exc:
        return str(exc)
    if len(edges):
        seam_ops._sync_edit(obj)
    return _first_issue(obj, edges)


def folded(group, obj) -> bool:
    """Whether *obj* of *group* ships fold lines."""
    return group.object_type == "SHELL" and obj.type == "MESH" and len(read_folds(obj)[0]) > 0


def payload(obj):
    """``(edges, angles)`` of the fold lines of *obj* as the scene carries
    them, or None without one. Raises ValueError for a line that cannot fold."""
    seam_ops._sync_edit(obj)
    edges, angles = read_folds(obj)
    if not len(edges):
        return None
    if not (np.abs(angles) <= fold_lines.LIMIT).all():
        raise ValueError(iface_("A fold is from -180 to 180 degrees"))
    problem = _first_issue(obj, edges)
    if problem:
        raise ValueError(problem)
    return edges.astype(np.uint32), angles.astype(np.float32)


def checked_folds(obj, runs, angle, side="front") -> tuple:
    """``(edges, angle)`` that ``set_fold_lines`` would store. Raises ValueError."""
    angle = float(angle)
    if not abs(angle) <= fold_lines.LIMIT:
        raise ValueError(iface_("A fold is from -180 to 180 degrees"))
    if side not in ("front", "back"):
        raise ValueError(iface_("A fold goes toward the front or the back"))
    if obj is None or obj.type != "MESH":
        raise ValueError(iface_("Fold lines need a mesh"))
    seam_ops._sync_edit(obj)
    edges = np.array(fold_lines.run_edges(runs), dtype=np.int64).reshape(-1, 2)
    if any(len(run) < 2 for run in runs):
        raise ValueError(iface_("A fold line needs at least two vertices"))
    count = len(obj.data.vertices)
    if len(edges):
        if edges.min() < 0 or edges.max() >= count:
            bad = int(edges.min() if edges.min() < 0 else edges.max())
            raise ValueError(iface_("'{object}' has {count} vertices; no vertex {vertex}").format(
                object=obj.name, count=count, vertex=bad))
        with edit_sync.edited_mesh(obj) as mesh:
            ends = edge_vertex_indices(mesh)
        edges = stitch_lines.across_cuts(obj.data, edges)
        known = np.isin(fold_lines.edge_keys(edges, count), fold_lines.edge_keys(ends, count))
        if not known.all():
            a, b = edges[np.flatnonzero(~known)[0]].tolist()
            raise ValueError(iface_("'{object}' has no edge from vertex {a} to {b}").format(
                object=obj.name, a=a, b=b))
        problem = _first_issue(obj, edges) if angle else None
        if problem:
            raise ValueError(problem)
    return edges, angle if side == "front" or not angle else -angle


def set_fold_lines(scene, obj, runs, angle, side="front", replace=False) -> int:
    """Let the edges along *runs*, lists of vertices in order, rest at *angle*
    degrees toward *side*; 0 makes them plain cloth again. *replace* takes every
    other fold line of the piece off. Returns how many edges *runs* name. Raises
    ValueError, with nothing written, when one of them cannot fold."""
    seam_ops._require_writable(scene)
    edges, angle = checked_folds(obj, runs, angle, side)
    linked = linked_data_refusal([obj])
    if linked:
        raise ValueError(linked)
    if _held_none(obj) and not (len(edges) and angle):
        return len(edges)
    keys = fold_lines.edge_keys(edges, len(obj.data.vertices)).tolist()
    _write_folds(obj, dict.fromkeys(keys, angle), replace)
    return len(set(keys))


def _held_none(obj) -> bool:
    return not len(read_folds(obj)[0])


def groups_of(obj) -> list:
    """``[(angle, edges), ...]``: the fold lines of *obj* by their angle."""
    edges, angles = read_folds(obj)
    angles = np.round(angles, 2)
    return [(angle, edges[angles == angle]) for angle in np.unique(angles).tolist()]


def _at(obj, angle):
    edges, angles = read_folds(obj)
    return edges[np.abs(angles - angle) <= _SAME]


def fold_marks(obj, points) -> list:
    """``(lines, arcs)`` in the world, *points* being the vertices of *obj*
    there: the fold lines as segments ``(N, 2, 3)``, and of each line the arc
    that shows its side. Empty for a line that cannot fold."""
    edges, angles = read_folds(obj)
    if not len(edges) or edges.max() >= len(points):
        return np.empty((0, 2, 3)), []
    faces, ways, issue = _beside(obj, edges)
    good = issue == 0
    edges, angles, faces, ways = edges[good], angles[good], faces[good], ways[good]
    count = len(obj.data.vertices)
    row = {key: k for k, key in enumerate(fold_lines.edge_keys(edges, count).tolist())}
    arcs = []
    for run, angle in fold_lines.lines(edges, angles):
        middle = (len(run) - 1) // 2
        a, b = run[middle], run[middle + 1]
        k = row[min(a, b) * count + max(a, b)]
        way = ways[k] if edges[k, 0] == a else -ways[k]
        arcs.append(fold_lines.mark(points, run, seam_ops._centers(points, obj, faces[k]), way, angle))
    return points[edges], arcs


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------


def fold_piece(context):
    """The active object when it is a mesh of an active Shell group, or None."""
    obj = selection.active_object(context)
    if obj is None or obj.type != "MESH" or not seam_ops._is_shell(context.scene, obj):
        return None
    return obj


def _edge_runs(edges) -> list:
    return [run + run[:1] if closed else run
            for run, closed in chains_from_edges([tuple(e) for e in np.asarray(edges).tolist()])]


class _FoldOperator(Operator):
    """Base of the operators that change the fold lines of the active piece."""

    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return seam_ops._poll(cls) and fold_piece(context) is not None

    def store(self, context, obj, runs, angle) -> set:
        try:
            set_fold_lines(context.scene, obj, runs, angle)
        except ValueError as exc:
            return seam_ops._fail(self, exc)
        return {"FINISHED"}


# [node] fold_lines
# [feature] op:object.tailor_set_fold_lines
@refuse_when_unavailable
class OBJECT_OT_TailorSetFoldLines(_FoldOperator):
    """Let the selected edges rest folded by the angle beside. 0 makes them plain cloth again"""

    bl_idname = "object.tailor_set_fold_lines"
    bl_label = "Fold Selected Edges"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and selection.mode(context) == "EDIT_MESH"

    def execute(self, context):
        obj = fold_piece(context)
        runs = [seam_ops.seam_chain(*run) for run in seam_ops.chains_from_selection(obj)]
        if not runs:
            # [feature] msg:OBJECT_OT_TailorSetFoldLines.select_the_edges_to_fold
            self.report({"ERROR"}, iface_("Select the edges to fold"))
            return {"CANCELLED"}
        angle = math.degrees(get_addon_data(context.scene).state.fold_line_angle)
        return self.store(context, obj, runs, round(angle, 3))


class _FoldRowOperator(_FoldOperator):
    """Base of the operators on the lines of the active piece that rest at one angle."""

    # [feature] prop:_FoldRowOperator.angle
    angle: FloatProperty(name="Angle", options={"HIDDEN"})  # pyright: ignore

    def runs(self, context) -> tuple:
        obj = fold_piece(context)
        return obj, _edge_runs(_at(obj, self.angle))


# [node] fold_lines.side
# [feature] op:object.tailor_flip_fold_lines
@refuse_when_unavailable
class OBJECT_OT_TailorFlipFoldLines(_FoldRowOperator):
    """Fold these lines to the other side"""

    bl_idname = "object.tailor_flip_fold_lines"
    bl_label = "Flip Fold Lines"

    def execute(self, context):
        obj, runs = self.runs(context)
        return self.store(context, obj, runs, -self.angle) if runs else {"CANCELLED"}


# [node] fold_lines
# [feature] op:object.tailor_remove_fold_lines
@refuse_when_unavailable
class OBJECT_OT_TailorRemoveFoldLines(_FoldRowOperator):
    """Make these fold lines plain cloth again"""

    bl_idname = "object.tailor_remove_fold_lines"
    bl_label = "Remove Fold Lines"

    def execute(self, context):
        obj, runs = self.runs(context)
        return self.store(context, obj, runs, 0.0) if runs else {"CANCELLED"}


# [node] action.select_fold_lines
# [feature] op:object.tailor_select_fold_lines
@refuse_when_unavailable
class OBJECT_OT_TailorSelectFoldLines(_FoldRowOperator):
    """Select the edges of these fold lines in Edit Mode, and take their angle"""

    bl_idname = "object.tailor_select_fold_lines"
    bl_label = "Select Fold Lines"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from .cleaning_ops import poll_mesh_edit

        return super().poll(context) and poll_mesh_edit(cls)

    def execute(self, context):
        obj = fold_piece(context)
        edges = _at(obj, self.angle)
        if not len(edges):
            return {"CANCELLED"}
        linked = linked_data_refusal([obj])
        if linked:
            return seam_ops._fail(self, linked)
        if obj.mode != "EDIT":
            selection.set_mode("EDIT")
        seam_ops.select_edges(obj, edges.tolist())
        get_addon_data(context.scene).state.fold_line_angle = math.radians(self.angle)
        return {"FINISHED"}


_CLASSES = (
    OBJECT_OT_TailorSetFoldLines,
    OBJECT_OT_TailorFlipFoldLines,
    OBJECT_OT_TailorRemoveFoldLines,
    OBJECT_OT_TailorSelectFoldLines,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
