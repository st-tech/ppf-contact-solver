# File: mesh_ops/refine_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Refine: finer triangles where the last run of a shell folded, across its
# folds, for the next run. ``core/refine.py`` finds the mesh; this module reads
# the run, gives the object a new mesh with all that the first, coarse one held,
# and puts that one back. Every refined mesh is made from the coarse one, so
# triangles a later run has no need of are not kept. The buttons, the MCP tools and the Python API all
# end in ``refine_steps`` and ``restore_steps``.
#
# Everything is worked out and refused before anything is written.

import json
import zlib
from types import SimpleNamespace

import numpy as np

import bmesh  # pyright: ignore
import bpy  # pyright: ignore

from bpy.props import BoolProperty, FloatProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core import refine as refining
from ..core import refine_carry as carry
from ..core import stitch_cache, stitch_lines
from ..core.availability import linked_scene_reason, refuse_when_unavailable
from ..core.linked_data import shared_data_refusal
from ..core.numpy_mesh_utils import FOLDS_NAME, edge_vertex_indices, loop_triangle_indices, loop_triangle_loops
from ..core.op_reports import told
from ..core.pin_keys import keyed_vertex_indices
from ..core.selection import selected_objects
from ..core.stepped import drain, in_thread
from ..core.stepped_op import SteppedOperator
from ..core.uuid_registry import get_object_by_uuid, get_object_uuid, index_memo, object_index
from ..i18n.text import iface_
from ..models import refined_mesh
from ..models.groups import (
    decode_vertex_group_identifier,
    get_addon_data,
    invalidate_overlays,
    iterate_active_object_groups,
)
from . import finished_ops, seam_ops, snap_ops
from .cleaning_ops import edit_mode_refusal, mesh_jobs_refusal, poll_mesh_edit, refresh_pin_vg_hashes

# The most triangles, in times those of the coarse mesh.
MAX_INCREASE = 3.0
MOST_INCREASE = 1000.0

# Times its contact gap and offset, an edge keeps the mesh neighbors of a vertex
# out of its contact: the gap may take half of the height of a triangle less
# twice the offset, a triangle is 0.87 as high as its edge is long, and an edge
# may be cut to 0.71 of the length aimed for.
_EDGE_PER_GAP = 3.3

# Attribute types: the field of an element's value, its numbers, how they are
# read, and whether a value between two elements is a mix of theirs.
_TYPES = {
    "FLOAT": ("value", 1, np.float32, True),
    "FLOAT2": ("vector", 2, np.float32, True),
    "FLOAT_VECTOR": ("vector", 3, np.float32, True),
    "FLOAT_COLOR": ("color", 4, np.float32, True),
    "BYTE_COLOR": ("color", 4, np.float32, True),
    "QUATERNION": ("value", 4, np.float32, False),
    "FLOAT4X4": ("value", 16, np.float32, False),
    "INT": ("value", 1, np.int32, False),
    "INT8": ("value", 1, np.int32, False),
    "INT16_2D": ("value", 2, np.int32, False),
    "INT32_2D": ("value", 2, np.int32, False),
    "BOOLEAN": ("value", 1, bool, False),
}
# What the faces themselves are made of, and the normals, which are set anew.
_SHAPE = frozenset({"position", ".edge_verts", ".corner_vert", ".corner_edge", "custom_normal"})
# Modifiers that hold something for each vertex of the mesh, or of one they are
# bound to, with the switch that says they do.
_BOUND = {"SURFACE_DEFORM": "is_bound", "MESH_DEFORM": "is_bound", "LAPLACIANDEFORM": "is_bind",
          "CORRECTIVE_SMOOTH": "is_bind"}
_PER_VERTEX = frozenset({"MULTIRES", "MESH_SEQUENCE_CACHE", "SKIN"})


# --------------------------------------------------------------------------
# Which objects, and why not
# --------------------------------------------------------------------------


def shells(scene) -> list:
    """``(group, assigned, object)`` of every mesh the active Shell groups send."""
    out = []
    # One walk of the file for all of them: the Solver panel asks on every
    # redraw, and a lookup by name each took 80 ms for 2000 shells.
    with object_index():
        for group in iterate_active_object_groups(scene):
            if group.object_type != "SHELL":
                continue
            for assigned in group.assigned_objects:
                obj = get_object_by_uuid(assigned.uuid) if assigned.included else None
                if obj is not None and obj.type == "MESH":
                    out.append((group, assigned, obj))
    return out


def drawn_shells(scene) -> list:
    """:func:`shells`, read once in a panel draw."""
    return index_memo(("drawn shells", scene.session_uid), lambda: shells(scene))


def drawn_shell_row(scene, obj):
    """``(group, assigned)`` of *obj*'s first place in :func:`shells`, or None.
    The list of the passes asks for every row it draws."""
    def build():
        found = {}
        for group, assigned, shell in drawn_shells(scene):
            found.setdefault(shell, (group, assigned))
        return found

    return index_memo(("drawn shell rows", scene.session_uid), build).get(obj)


def wanted(scene) -> list:
    """The shells the passes refine: those with Refine in Passes on."""
    return _refine_in_passes(shells(scene))


def drawn_wanted(scene) -> list:
    """:func:`wanted`, from what a panel draw has read already."""
    return _refine_in_passes(drawn_shells(scene))


def _refine_in_passes(found) -> list:
    return [obj for _, assigned, obj in found if assigned.refine_in_passes]


def chosen(context) -> list:
    """The shells a button acts on: the selected ones, or when none is, those
    the passes refine."""
    picked = set(selected_objects(context))
    return [obj for _, _, obj in shells(context.scene) if obj in picked] or wanted(context.scene)


def refined(objects) -> list:
    return [obj for obj in objects if obj.type == "MESH" and obj.ppf_refined.coarse is not None]


def held(scene) -> list:
    """The objects of *scene* whose mesh is a refined one, not baked yet. A
    refined shell stays one when it leaves its group."""
    return refined(scene.objects)


def shape_of(mesh) -> str:
    """A mark of where the vertices are and which faces they make."""
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    corner = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner)
    return f"{zlib.crc32(corner.tobytes(), zlib.crc32(co.tobytes())):08x}"


def _confirm_edits(op, context, event, objects):
    """Run *op*, asking first where a refined mesh was edited by hand."""
    edited = [obj.name for obj in objects if obj.data.get(refined_mesh.SHAPE) != shape_of(obj.data)]
    if not edited:
        return op.execute(context)
    return context.window_manager.invoke_confirm(
        op, event, title=iface_("Go Back to the Original Mesh?"), icon="WARNING",
        message=iface_("Your edits to the refined mesh of {objects} will be lost").format(objects=", ".join(edited)))


def coarse_mesh(obj):
    """The mesh *obj* had before its first refinement, which is its own where
    there was none."""
    return obj.ppf_refined.coarse or obj.data


def _count(mesh) -> int:
    return len(mesh.loops) - 2 * len(mesh.polygons)


def triangles(objects) -> int:
    return sum(_count(obj.data) for obj in objects)


def coarse_triangles(objects) -> int:
    return sum(_count(coarse_mesh(obj)) for obj in objects)


def unresolved(objects):
    """The part of the elastic energy, 0 to 1, that the last run *objects* were
    refined by did not resolve, or None where they are not refined."""
    found = [obj.data.get(refined_mesh.UNRESOLVED) for obj in objects if obj.ppf_refined.coarse is not None]
    return max((share for share in found if share is not None), default=None)


def allowed(objects, max_increase) -> int:
    """The most triangles *objects* may have together."""
    return int(round(max_increase * coarse_triangles(objects)))


def refusal(scene) -> str:
    """Why no mesh can be refined or put back now, or ""."""
    from ..ui.solver import solver_cache_delete_refusal

    return linked_scene_reason(scene) or mesh_jobs_refusal() or solver_cache_delete_refusal()


def _own_refusal(objects) -> str:
    return edit_mode_refusal(objects) or shared_data_refusal(objects)


def _modifier_refusal(obj) -> str:
    """Why the modifiers of *obj*, or of what is bound to it, cannot take
    another mesh, or ""."""
    from ..core.pc2 import MODIFIER_NAME

    for m in obj.modifiers:
        hair = m.type == "PARTICLE_SYSTEM" and m.particle_system.settings.type == "HAIR"
        hook = m.type == "HOOK" and not m.vertex_group and len(m.vertex_indices)
        cache = m.type == "MESH_CACHE" and m.name != MODIFIER_NAME
        if hair or hook or cache or m.type in _PER_VERTEX or getattr(m, _BOUND.get(m.type, ""), False):
            return iface_(
                "The modifier '{modifier}' of '{object}' holds something for each vertex, which added "
                "vertices would not have. Unbind or remove it first"
            ).format(modifier=m.name, object=obj.name)
    for other in bpy.data.objects:
        for m in other.modifiers:
            target = getattr(m, "target" if m.type == "SURFACE_DEFORM" else "object", None)
            if m.type in ("SURFACE_DEFORM", "MESH_DEFORM") and target == obj and m.is_bound:
                return iface_(
                    "'{other}' is bound to the mesh of '{object}' by its modifier '{modifier}'. Unbind it first"
                ).format(other=other.name, object=obj.name, modifier=m.name)
    return ""


def _pins_of(scene, obj) -> list:
    """The pins of *obj* and the vertex group each is on, in every scene."""
    from ..models.groups import has_addon_data

    uid = get_object_uuid(obj)
    return [
        (pin, decode_vertex_group_identifier(pin.name)[1])
        for each in bpy.data.scenes if has_addon_data(each)
        for group in iterate_active_object_groups(each)
        for pin in group.pin_vertex_groups if uid and pin.object_uuid == uid
    ]


def _group_index(mesh) -> dict:
    """The number of each vertex group *mesh* holds, which only an object shows."""
    probe = bpy.data.objects.new("ppf probe", mesh)
    try:
        return {group.name: group.index for group in probe.vertex_groups}
    finally:
        bpy.data.objects.remove(probe)


def _late_pin_refusal(scene, obj) -> str:
    """The pin of *obj* that is on no vertex group of its coarse mesh, or ""."""
    if obj.ppf_refined.coarse is None:
        return ""
    names = _group_index(obj.ppf_refined.coarse)
    for _pin, name in _pins_of(scene, obj):
        if name not in names:
            return iface_(
                "The pin '{pin}' of '{object}' was made after refining, and the original mesh has no such "
                "vertex group. Remove the pin first"
            ).format(pin=name, object=obj.name)
    return ""


def _content_refusal(scene, group, assigned, obj) -> str:
    """What *obj* holds that cannot be carried to another mesh, or ""."""
    from ..core.utils import bend_reference_configured

    name, meshes = obj.name, {obj.data, coarse_mesh(obj)}
    if any(keyed_vertex_indices(mesh) for mesh in meshes):
        return iface_(
            "The vertices of '{object}' have keyframes, which added vertices would not follow. "
            "Delete All Keyframes on its keyed pins first"
        ).format(object=name)
    reason = _late_pin_refusal(scene, obj)
    if reason:
        return reason
    for pin, vertex_group in _pins_of(scene, obj):
        if pin.has_captured_anim:
            return iface_(
                "The pin '{pin}' of '{object}' has a captured deformation, which cannot follow a new mesh. "
                "Clear the capture, or set Passes to 1"
            ).format(pin=vertex_group, object=name)
    if bend_reference_configured(group, assigned) and assigned.bend_ref_source not in ("SHAPE_KEY", "SHAPE_KEY_MIX"):
        return iface_(
            "'{object}' takes its rest angle from another object, whose mesh would no longer match. "
            "Use a shape key as the reference"
        ).format(object=name)
    for attribute in coarse_mesh(obj).attributes:
        if attribute.name not in _SHAPE and attribute.data_type not in _TYPES:
            return iface_("The attribute '{attribute}' of '{object}' holds {kind} values, which cannot be carried "
                          "to other vertices. Remove it first"
                          ).format(attribute=attribute.name, object=name, kind=attribute.data_type)
    return _modifier_refusal(obj)


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def _read(attribute):
    """``(values, whether to mix)`` of *attribute*, one row an element."""
    field, width, kind, blend = _TYPES[attribute.data_type]
    flat = np.empty(len(attribute.data) * width, dtype=kind)
    attribute.data.foreach_get(field, flat)
    return (flat if width == 1 else flat.reshape(-1, width)), blend


def _corners(mesh):
    """The three corners of each triangle the solver gets, and its face."""
    loops = loop_triangle_loops(mesh).astype(np.int32)
    face = np.empty(len(loops), dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", face)
    return loops, face


def lost_start_refusal(objects) -> str:
    """Why *objects* cannot go back to their original meshes unasked, or "".

    Start From This Frame and Back to the First Start write on the mesh an
    object has. On a refined one the original mesh knows nothing of it, so
    refining anew, and the passes, which both start from the original mesh,
    would take the start back without a word."""
    from ..ui.dynamics.start_frame_ops import FIRST, FRAME

    for obj in refined(objects):
        now, coarse = obj.data, obj.ppf_refined.coarse
        held = [(FIRST in m.attributes, m.get(FRAME), m.get(FOLDS_NAME)) for m in (now, coarse)]
        same = held[0] == held[1]
        if same and held[0][0]:
            points = [np.empty(3 * len(m.vertices), dtype=np.float32) for m in (now, coarse)]
            for mesh, out in zip((now, coarse), points):
                mesh.vertices.foreach_get("co", out)
            same = np.array_equal(points[0][:len(points[1])], points[1])
        if not same:
            return iface_(
                "'{name}' was given another start after it was refined, which its original mesh does not have. "
                "Run with one pass to keep it, or press Restore Original Mesh to give it up").format(name=obj.name)
    return ""


def check(scene, objects) -> dict:
    """Refuse, with ValueError, what :func:`refine_steps` would refuse of
    *objects* whatever their animation. Returns ``{object: (group, assigned)}``
    of every shell."""
    reason = refusal(scene) or _own_refusal(objects) or lost_start_refusal(objects)
    if reason:
        raise ValueError(reason)
    held = {obj: (group, assigned) for group, assigned, obj in shells(scene)}
    if not objects:
        raise ValueError(iface_("No object is in an active Shell group"))
    reason = _parted_weld_refusal(scene, objects)
    if reason:
        raise ValueError(reason)
    for obj in objects:
        if obj not in held:
            raise ValueError(iface_("'{name}' is not in a Shell group").format(name=obj.name))
        reason = _content_refusal(scene, *held[obj], obj)
        if reason:
            raise ValueError(reason)
    of = {get_object_uuid(obj): obj for obj in objects}
    for pair in get_addon_data(scene).state.merge_pairs:
        if pair.object_a_uuid in of or pair.object_b_uuid in of:
            _pair_records(scene, pair, of)
    return held


class _Piece:
    """One object as it goes into the joined mesh: its coarse mesh, and the run
    on the mesh it has now."""

    def __init__(self, scene, group, assigned, obj):
        from ..core.encoder.params import object_contact_lengths, shell_energy_values
        from ..core.pc2 import (
            get_pc2_path, has_mesh_cache, object_pc2_key_readonly, read_pc2_frame_count, read_pc2_n_verts,
        )

        self.obj, self.now = obj, obj.data
        self.mesh = mesh = coarse_mesh(obj)
        self.count, self.ran = len(mesh.vertices), len(obj.data.vertices)
        self.tri = loop_triangle_indices(mesh).astype(np.int64)
        self.ran_tri = loop_triangle_indices(obj.data).astype(np.int64)
        self.loops, self.face = _corners(mesh)
        self.edges = edge_vertex_indices(mesh).reshape(-1, 2).astype(np.int64)
        self.group = _group_index(mesh)
        key = object_pc2_key_readonly(obj)
        self.path = get_pc2_path(key) if key and has_mesh_cache(obj) else ""
        self.frames = read_pc2_frame_count(self.path) if self.path else 0
        if self.frames < 2:
            raise ValueError(iface_(
                "'{object}' has no simulated animation to refine by. Run the simulation and fetch it first"
            ).format(object=obj.name))
        if read_pc2_n_verts(self.path) != self.ran:
            raise ValueError(iface_(
                "The simulated animation of '{object}' has other vertices than its mesh. Run the simulation again"
            ).format(object=obj.name))
        self.turn = np.array(obj.matrix_world, dtype=np.float64)[:3, :3]
        # The coarse vertices are the first of a refined mesh, at their places.
        start = seam_ops._world_array(scene, obj)
        self.start = np.asarray(start, dtype=np.float64)[:self.count]
        self.ran_rest = np.asarray(seam_ops._cut_array(scene, obj, start), dtype=np.float64)
        self.rest = self.ran_rest[:self.count]
        self.stiffness = shell_energy_values(group)
        self.ran_face, self.ran_weight, self.runs = self._history()
        gap, self.offset = object_contact_lengths(group, assigned)
        self.min_edge = _EDGE_PER_GAP * (gap + self.offset)
        self.at = self.first = 0

    def edges_of_faces(self):
        """The edges of the mesh that are a side of a face or of a triangle in one."""
        return carry.triangle_edges(self.tri)

    def _history(self):
        """The coarse triangle each triangle of the run lies in and where, and
        what the runs before asked for."""
        if self.now is self.mesh:
            count = len(self.tri)
            return np.arange(count), np.full((count, 3), 1.0 / 3.0), []
        held = self.now.get(refined_mesh.HISTORY)
        if held is not None:
            face, weight, runs = carry.unpacked(held)
            if len(face) == len(self.ran_tri) and face.max() < len(self.tri):
                return face, weight, runs
        raise ValueError(iface_(
            "The refined mesh of '{object}' was changed. Restore the original mesh first"
        ).format(object=self.obj.name))

    def frame(self, k):
        from ..core.pc2 import read_pc2_frame

        return np.asarray(read_pc2_frame(self.path, k, self.ran), dtype=np.float64).reshape(-1, 3) @ self.turn.T


def _gather(scene, objects):
    """The :class:`_Piece` of each of *objects*, after every refusal."""
    held = check(scene, objects)
    pieces = [_Piece(scene, *held[obj], obj) for obj in objects]
    frames = {piece.frames for piece in pieces}
    if len(frames) > 1:
        raise ValueError(iface_(
            "The objects hold simulated animations of different lengths. Fetch all frames, or run again"))
    n = m = 0
    for piece in pieces:
        piece.at, piece.first = n, m
        n, m = n + piece.count, m + len(piece.tri)
    return pieces


# --------------------------------------------------------------------------
# Seams and snaps
# --------------------------------------------------------------------------


def _parted_weld_refusal(scene, objects) -> str:
    """A weld needs both edges divided alike, so where the other side of one is
    refined, both have to change together: why *objects* cannot, or ""."""
    chosen_ones = {get_object_uuid(obj): obj for obj in objects}
    for pair in get_addon_data(scene).state.merge_pairs:
        ends = pair.object_a_uuid, pair.object_b_uuid
        inside = [uid in chosen_ones for uid in ends]
        if inside[0] == inside[1] or not _welds(pair):
            continue
        near, far = (get_object_by_uuid(uid) for uid in (ends if inside[0] else ends[::-1]))
        if far is not None and far.type == "MESH" and far.ppf_refined.coarse is not None:
            return iface_("'{object}' is welded to '{other}', which is refined too. Select both").format(
                object=near.name, other=far.name)
    return ""


def _welds(pair) -> bool:
    return pair.weld or any(seam_ops.one_cloth(seam) for seam in seam_ops.read_seams(pair))


def _coarse_records(scene, pair, objects):
    """``(seams, stitch)`` that *pair* stores, on the coarse meshes of
    *objects* ``{uuid: object}``. Raises ValueError where they need what a
    coarse mesh does not have."""
    data = json.loads(pair.cross_stitch_json)
    sewn = seam_ops.read_seams(pair)
    sides = [objects.get(data[key]) for key in ("source_uuid", "target_uuid")]
    late = [obj is not None and obj.ppf_refined.coarse is not None for obj in sides]
    if not any(late):
        return sewn, data
    counts = [len(coarse_mesh(obj).vertices) if held else None for obj, held in zip(sides, late)]
    try:
        if sewn:
            sewn = [carry.coarse_seam(seam, *counts) for seam in sewn]
            _checked_runs(pair, sewn, [coarse_mesh(obj) if held else None for obj, held in zip(sides, late)])
        data = carry.coarse_stitch(data, *counts)
    except ValueError as exc:
        raise ValueError(iface_("The seams of '{a}' and '{b}' do not fit the original meshes: {why}").format(
            a=pair.object_a, b=pair.object_b, why=exc)) from exc
    for uid, key in ((pair.object_a_uuid, "a_vert_count"), (pair.object_b_uuid, "b_vert_count")):
        if key in data and uid in objects:
            data[key] = len(coarse_mesh(objects[uid]).vertices)
    return sewn, data


def _pair_records(scene, pair, objects):
    """:func:`_coarse_records` of a *pair* that can be refined on *objects*
    ``{uuid: object}``. Raises ValueError where it cannot."""
    from .merge_ops import merge_pair_problem, pair_label

    problem = merge_pair_problem(scene, pair)
    if problem is not None:
        raise ValueError(iface_("Merge pair {pair}: {problem}.").format(pair=pair_label(pair), problem=problem))
    sewn, data = _coarse_records(scene, pair, objects)
    if sewn:
        sides = (objects.get(data[key]) for key in ("source_uuid", "target_uuid"))
        _checked_runs(pair, sewn, [coarse_mesh(obj) if obj is not None else None for obj in sides])
    return sewn, data


def _checked_runs(pair, seams, meshes):
    """Refuse *seams* whose runs are no edges of *meshes* ``(A, B)``."""
    for seam in seams:
        for side, mesh in zip("ab", meshes):
            if mesh is None:
                continue
            run = np.asarray(seam[side], dtype=np.int64)
            chain = np.stack((run[:-1], run[1:]), axis=1)
            if len(carry.without(chain, edge_vertex_indices(mesh).reshape(-1, 2))):
                raise ValueError(iface_(
                    "Seam '{seam}' does not run along edges of the original mesh. Remove it first"
                ).format(seam=seam["name"]))


class _Joins:
    """The merge pairs that hold a piece, as the refinement has to respect them
    and as they are on the refined pieces."""

    def __init__(self, scene, pieces, edges):
        self.scene = scene
        self.of = {get_object_uuid(piece.obj): piece for piece in pieces}
        self.seams, self.fixed = [], []
        self.pairs, self.loose = [], []
        self.alike = []
        count = pieces[-1].at + pieces[-1].count
        for piece in pieces:
            from ..core.encoder.mesh import detect_stitch_edges

            own = detect_stitch_edges(piece.mesh)
            if own is not None:
                seam = refining.Seam(np.asarray(own[0], dtype=np.int64) + piece.at, own[1], edges)
                self.seams.append(seam)
                self.fixed.append(seam.fixed)
                self.loose.append((piece, seam))
        for pair in get_addon_data(scene).state.merge_pairs:
            if pair.object_a_uuid in self.of or pair.object_b_uuid in self.of:
                self._pair(pair, edges, count)

    def _pair(self, pair, edges, count):
        sewn, data = _pair_records(self.scene, pair, {uid: piece.obj for uid, piece in self.of.items()})
        source, target = self.of.get(data["source_uuid"]), self.of.get(data["target_uuid"])
        ind, w = carry.seam_rows(data["ind"], data["w"])
        side = ind.shape[1] - 3
        seam = None
        if source is not None and target is not None:
            shift = [source.at] * side + [target.at] * 3
            seam = refining.Seam(ind + np.array(shift), w, edges)
            self.seams.append(seam)
        linked = seam.link.reshape(-1, 2) if seam is not None else np.empty((0, 2), dtype=np.int64)
        if sewn:
            # A seam is matched again along its edges, so they may be cut
            # wherever they fold. Only a weld needs both sides cut alike, and so
            # does a seam that becomes one. Its sides are paired as it names
            # them: the tip of a dart is on both, and has no stitch.
            for one in sewn:
                alike = seam_ops.one_cloth(one)
                sides = []
                for piece, run in ((source, one["a"]), (target, one["b"][::-1] if one["reverse"] else one["b"])):
                    if piece is not None:
                        run = np.asarray(run, dtype=np.int64) + piece.at
                        sides.append(np.stack((run[:-1], run[1:]), axis=1))
                if alike and len(sides) == 2 and len(sides[0]) == len(sides[1]):
                    self.alike.append(np.stack(sides, axis=1))
                elif alike:
                    self.fixed += sides
                elif pair.weld:
                    self.fixed += [carry.without(side, linked) for side in sides]
        elif seam is not None:
            self.fixed.append(seam.fixed)
        else:
            # Snapped to what is not refined: the edges between stay whole.
            for piece, half in ((source, slice(0, side)), (target, slice(side, None))):
                if piece is not None:
                    self.fixed.append(carry.held_edges(edges, ind[:, half][w[:, half] != 0.0] + piece.at, count))
        self.pairs.append((pair, data, sewn, seam, source, target))

    def link(self):
        found = [link for link in [seam.link for seam in self.seams] + self.alike if len(link)]
        return np.concatenate(found) if found else None

    def fixed_edges(self):
        found = [edges for edges in self.fixed if len(edges)]
        return np.concatenate(found) if found else None

    def carried(self, mesh, parts, numbers):
        """``[(pair, seams, stitch)]``: what each pair stores on the refined
        pieces. The stitch of a sewn pair is None: it is rebuilt."""
        out = []
        for pair, data, sewn, seam, source, target in self.pairs:
            if sewn:
                on = [parts.get(piece) for piece in (source, target)]
                try:
                    out.append((pair, [carry.refined_seam(one, *on) for one in sewn], None))
                except ValueError as exc:
                    raise ValueError(iface_("The seams of '{a}' and '{b}' cannot be carried: {why}").format(
                        a=pair.object_a, b=pair.object_b, why=exc)) from exc
                continue
            if seam is not None:
                new, rows, weight = seam.added(mesh)
                new = np.stack((numbers[source][new[:, 0]], numbers[target][new[:, 1]]), axis=1)
                data = carry.grown_stitch(data, new, rows, weight)
            data = dict(data)
            for uid, key in ((pair.object_a_uuid, "a_vert_count"), (pair.object_b_uuid, "b_vert_count")):
                if key in data and self.of.get(uid) in parts:
                    data[key] = len(parts[self.of[uid]].parent)
            out.append((pair, None, data))
        return out

    def loose_edges(self, mesh, numbers) -> dict:
        """The sewing edges to add within each piece."""
        return {piece: numbers[piece][seam.added(mesh)[0]] for piece, seam in self.loose}


def _store_pairs(scene, stored):
    """Write what :meth:`_Joins.carried`, or the way back, gave each pair."""
    for pair, seams, data in stored:
        if seams is not None:
            seam_ops.write_seams(pair, seams)
            seam_ops.rebuild_pair(scene, pair)
            continue
        text = drain(snap_ops._stitch_json_steps(data))
        pair.cross_stitch_json = text
        stitch_cache.keep(stitch_cache.slot_of(scene, pair), text, drain(stitch_cache.facts_steps(data)))


# --------------------------------------------------------------------------
# Writing a mesh
# --------------------------------------------------------------------------


def _plain_mesh(points, tri, loose):
    """A bare mesh of *tri* and the *loose* edges."""
    made = bpy.data.meshes.new("ppf refine")
    made.vertices.add(len(points))
    made.vertices.foreach_set("co", points.astype(np.float32).ravel())
    made.edges.add(len(loose))
    made.edges.foreach_set("vertices", np.asarray(loose, dtype=np.int32).ravel())
    made.loops.add(3 * len(tri))
    made.loops.foreach_set("vertex_index", tri.astype(np.int32).ravel())
    made.polygons.add(len(tri))
    made.polygons.foreach_set("loop_start", 3 * np.arange(len(tri), dtype=np.int32))
    made.update(calc_edges=True)
    return made


def _weights_steps(piece, mesh, pinned):
    """``[{group: weight}]`` of every vertex, as steps. A pin holds every member
    of its group, so an added vertex joins one only between members."""
    own = []
    for first in range(0, len(piece.mesh.vertices), _VERTICES):
        yield
        # Taken anew each step: a script may replace the array in between.
        own += [{g.group: g.weight for g in v.groups}
                for v in piece.mesh.vertices[first:first + _VERTICES]]
    out = list(own)
    start = mesh.source_count
    for parents, weights in zip(mesh.parent[start:].tolist(), mesh.weight[start:].tolist()):
        if not len(out) % _VERTICES:
            yield
        among = [(own[p], w) for p, w in zip(parents, weights) if w != 0.0]
        row: dict = {}
        for groups, w in among:
            for g, value in groups.items():
                row[g] = row.get(g, 0.0) + w * value
        out.append({g: value for g, value in row.items()
                    if g not in pinned or all(g in groups for groups, _w in among)})
    return out


def _write_attribute(mesh, name, kind, domain, values):
    held = mesh.attributes.get(name)
    if held is not None and (held.data_type != kind or held.domain != domain):
        mesh.attributes.remove(held)
        held = None
    if held is None:
        held = mesh.attributes.new(name, kind, domain)
    field, _width, dtype, _blend = _TYPES[kind]
    held.data.foreach_set(field, np.ascontiguousarray(values, dtype=dtype).ravel())


#: Vertices whose weights are read or written in one step.
_VERTICES = 2048


def _undone(job) -> bool:
    """Whether an undo or a file load ended the run: the meshes it was making
    went with it, and to touch them raises."""
    return job is not None and job.stale


def _refined_datablock_steps(scene, piece, mesh, sewing, job=None):
    """A new mesh datablock for *piece*, refined as *mesh* says, with all the
    old one holds, as steps. *sewing*: the sewing edges to add."""
    old = piece.mesh
    points = np.empty(3 * piece.count, dtype=np.float32)
    old.vertices.foreach_get("co", points)
    loose = carry.without(piece.edges, piece.edges_of_faces())
    pinned = {piece.group[name] for _pin, name in _pins_of(scene, piece.obj) if name in piece.group}
    plain = _plain_mesh(mesh.on_vertices(points.reshape(-1, 3)), mesh.tri, np.concatenate((loose, sewing)))
    # A copy keeps the materials, the names of the vertex groups, the shape
    # keys with their curves and drivers, and the custom properties.
    new = old.copy()
    try:
        bm = bmesh.new()
        try:
            yield
            bm.from_mesh(plain)
            if piece.group:
                layer = bm.verts.layers.deform.verify()
                rows = yield from _weights_steps(piece, mesh, pinned)
                for k, (vertex, row) in enumerate(zip(bm.verts, rows)):
                    if not k % _VERTICES:
                        yield
                    if row:
                        held = vertex[layer]
                        for group, value in row.items():
                            held[group] = value
            yield
            bm.to_mesh(new)
        finally:
            bm.free()
            if not _undone(job):
                bpy.data.meshes.remove(plain)
        yield
        _carry_attributes(piece, mesh, new)
        yield
        _carry_shape_keys(piece, mesh, new)
        _carry_normals(piece, mesh, new)
        new.update()
        return new
    except BaseException:
        if not _undone(job):
            bpy.data.meshes.remove(new)
        raise


def _carry_attributes(piece, mesh, new):
    old = piece.mesh
    edges = edge_vertex_indices(new).reshape(-1, 2).astype(np.int64)
    of_edge = carry.edge_sources(mesh, piece.edges, edges)
    of_face = piece.face[mesh.face_source]
    for attribute in old.attributes:
        if attribute.name in _SHAPE:
            continue
        values, blend = _read(attribute)
        if attribute.domain == "POINT":
            values = carry.on_points(mesh, values, blend)
        elif attribute.domain == "CORNER":
            values = carry.on_corners(mesh, piece.loops, values, blend)
        elif attribute.domain == "FACE":
            values = values[of_face]
        else:
            held = np.zeros((len(edges),) + values.shape[1:], dtype=values.dtype)
            held[of_edge >= 0] = values[of_edge[of_edge >= 0]]
            values = held
        _write_attribute(new, attribute.name, attribute.data_type, attribute.domain, values)
    # Runs of vertex numbers, as a node graph holds them, are followed over
    # the added vertices as they are over those of a drawn line.
    cut = np.zeros(len(mesh.parent), dtype=np.int32)
    held = old.attributes.get(stitch_lines.CUT)
    if held is not None:
        cut[:piece.count] = _read(held)[0]
    cut[piece.count:] = 1
    _write_attribute(new, stitch_lines.CUT, "INT", "POINT", cut)
    if old.uv_layers.active is not None:
        new.uv_layers.active = new.uv_layers[old.uv_layers.active.name]
    # Not color_attributes.active: that is the active attribute, a color or not.
    if old.color_attributes.active_color is not None:
        new.color_attributes.active_color = new.color_attributes[old.color_attributes.active_color.name]
    for layer in old.uv_layers:
        new.uv_layers[layer.name].active_render = layer.active_render
    if old.color_attributes.render_color_index >= 0:
        shown = old.color_attributes[old.color_attributes.render_color_index].name
        new.color_attributes.render_color_index = new.color_attributes.find(shown)


def _carry_shape_keys(piece, mesh, new):
    if piece.mesh.shape_keys is None:
        return
    for block, made in zip(piece.mesh.shape_keys.key_blocks, new.shape_keys.key_blocks):
        co = np.empty(3 * piece.count, dtype=np.float32)
        block.data.foreach_get("co", co)
        made.data.foreach_set("co", mesh.on_vertices(co.reshape(-1, 3)).ravel())


def _carry_normals(piece, mesh, new):
    old = piece.mesh
    if not old.has_custom_normals:
        return
    normals = np.empty(3 * len(old.loops), dtype=np.float32)
    old.corner_normals.foreach_get("vector", normals)
    normals = carry.on_corners(mesh, piece.loops, normals.reshape(-1, 3), True)
    size = np.linalg.norm(normals, axis=1, keepdims=True)
    new.normals_split_custom_set((normals / np.maximum(size, 1e-12)).tolist())


# --------------------------------------------------------------------------
# Refine
# --------------------------------------------------------------------------


def _area(points, tri) -> float:
    corner = points[tri]
    return 0.5 * np.linalg.norm(
        np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1).sum()


def _refined(scene, pieces, joins, max_triangles, frames):
    """``(mesh, runs, unresolved)``: the refined mesh of the joined *pieces*,
    what all the runs asked for, the last one now, and the part of the elastic
    energy that one did not resolve. *frames* yields the shapes of the
    joined refined meshes. The one place that calls ``core/refine.py``."""
    from ..core.encoder import resolve_world_scaling

    # In the lengths of the solver, which stretching and bending weigh by.
    scale = resolve_world_scaling(get_addon_data(scene).state)
    ran = scale * np.concatenate([piece.ran_rest for piece in pieces])
    at = np.cumsum([0] + [piece.ran for piece in pieces])
    ran_tri = np.concatenate([piece.ran_tri + first for piece, first in zip(pieces, at)])

    def each(values):
        return np.repeat(values, [len(piece.ran_tri) for piece in pieces])

    young, bend, density = (each([piece.stiffness[k] for piece in pieces]) for k in range(3))
    side = each([scale * np.sqrt(_area(piece.rest, piece.tri)) for piece in pieces])
    energy = refining.measure(ran, ran_tri, (scale * x for x in frames), young, bend, density, side)
    came = SimpleNamespace(
        face_source=np.concatenate([piece.ran_face + piece.first for piece in pieces]),
        corner_weight=np.concatenate([piece.ran_weight for piece in pieces])[:, None])
    runs = carry.joined_runs([piece.runs for piece in pieces], [piece.first for piece in pieces])
    runs.append(refining.evidence(ran, ran_tri, energy, came))
    return refining.refine(
        scale * np.concatenate([piece.rest for piece in pieces]),
        np.concatenate([piece.tri + piece.at for piece in pieces]),
        runs, max_triangles, link=joins.link(), fixed=joins.fixed_edges(),
        min_edge=np.concatenate([np.full(piece.count, scale * piece.min_edge) for piece in pieces]),
        start=scale * np.concatenate([piece.start for piece in pieces]),
        offset=np.concatenate([np.full(piece.count, scale * piece.offset) for piece in pieces])), runs, energy.share


def refine_steps(context, objects, max_increase=MAX_INCREASE, job=None):
    """Refine *objects* by their fetched animation, as steps, to at most
    *max_increase* times the triangles of their coarse meshes, all counted
    together. Returns ``[(object, triangles before, triangles now)]`` and what is
    wrong with the finished views of them. Raises ValueError, writing nothing."""
    scene = context.scene
    pieces = _gather(scene, objects)
    yield
    joins = _Joins(scene, pieces, carry.triangle_edges(np.concatenate([p.tri + p.at for p in pieces])))
    yield
    frames, most = pieces[0].frames, allowed(objects, max_increase)

    def shapes():
        # The first frame is the pose the pieces were placed in, which says
        # nothing of how the cloth folds.
        for k in range(1, frames):
            if job is not None:
                job.progress = 0.6 * k / frames
            yield np.concatenate([piece.frame(k) for piece in pieces])

    mesh, runs, unresolved = yield from in_thread(
        lambda: _refined(scene, pieces, joins, most, shapes()),
        sum(len(piece.ran_tri) for piece in pieces) * frames)
    parts, numbers = {}, {}
    for piece in pieces:
        parts[piece], numbers[piece] = mesh.part(
            (piece.at, piece.at + piece.count), (piece.first, piece.first + len(piece.tri)))
    stored = joins.carried(mesh, parts, numbers)
    sewing = joins.loose_edges(mesh, numbers)
    made = []
    try:
        for k, piece in enumerate(pieces):
            if job is not None:
                job.progress = 0.7 + 0.25 * k / len(pieces)
            yield
            part = parts[piece]
            made.append((yield from _refined_datablock_steps(
                scene, piece, part, sewing.get(piece, np.empty((0, 2), dtype=np.int64)), job)))
            yield
            made[-1][refined_mesh.HISTORY] = carry.packed(
                part.face_source, part.corner_weight.mean(axis=1),
                carry.runs_on_piece(runs, (piece.first, piece.first + len(piece.tri))))
            yield
            made[-1][refined_mesh.UNRESOLVED] = unresolved
            made[-1][refined_mesh.SHAPE] = shape_of(made[-1])
        yield
        done = [(piece.obj, len(piece.ran_tri), len(parts[piece].tri)) for piece in pieces]
        swap = [(piece.obj, new, piece.mesh) for piece, new in zip(pieces, made)]
        if any(len(piece.now.vertices) != piece.ran or piece.obj.data != piece.now for piece in pieces):
            raise ValueError(iface_("A mesh changed while it was being refined"))
        # In one step: Esc before it leaves the animation whole.
        drain(_give_meshes(context, swap, stored, job))
    except BaseException:
        if _undone(job):
            raise
        used = {obj.data for obj in objects}
        for new in made:
            if new not in used:
                bpy.data.meshes.remove(new)
        raise
    return done, (yield from finished_ops.follow_meshes_steps(scene, objects, job))


def _give_meshes(context, swap, stored, job=None):
    """Give each object of *swap* ``(object, mesh, coarse mesh or None)`` its
    mesh and each pair of *stored* its record, and clear the animation, which
    fits the old meshes, an object a step. What fails on the way is put back.
    The meshes change in the last step, together."""
    from ..core.animation import clear_animation_steps

    # First, as this is what the file system can refuse.
    yield from clear_animation_steps(context, job=job)
    yield
    scene = context.scene
    if job is not None:
        job.wrote = True
    before = [(obj, obj.data, obj.ppf_refined.coarse) for obj, _new, _coarse in swap]
    records = [(pair, pair.seams_json, pair.cross_stitch_json) for pair, _seams, _data in stored]
    try:
        for obj, new, coarse in swap:
            if new is not obj.data:
                if coarse is not None:
                    new.name = f"{coarse.name} refined"
            obj.data = new
            obj.ppf_refined.coarse = coarse
        context.view_layer.update()
        _store_pairs(scene, stored)
    except BaseException:
        for obj, old, coarse in before:
            obj.data = old
            obj.ppf_refined.coarse = coarse
        for pair, seams, stitch in records:
            pair.seams_json, pair.cross_stitch_json = seams, stitch
        raise
    for obj, old, _coarse in before:
        refresh_pin_vg_hashes(obj)
        if old.users == 0:
            bpy.data.meshes.remove(old)
    invalidate_overlays()


# --------------------------------------------------------------------------
# Restore
# --------------------------------------------------------------------------


def restore_steps(context, objects, job=None):
    """Put the coarse meshes of *objects* back, as steps. What was changed on
    the refined ones is lost with them. Returns the objects, and what is wrong
    with their finished views. Raises ValueError, writing nothing."""
    scene = context.scene
    objects = refined(objects)
    if not objects:
        raise ValueError(iface_("No object here has a refined mesh"))
    reason = refusal(scene) or _own_refusal(objects) or _parted_weld_refusal(scene, objects)
    if reason:
        raise ValueError(reason)
    of = {get_object_uuid(obj): obj for obj in objects}
    for obj in objects:
        reason = _modifier_refusal(obj) or _late_pin_refusal(scene, obj)
        if reason:
            raise ValueError(reason)
        for pin, name in _pins_of(scene, obj):
            if pin.has_captured_anim:
                raise ValueError(iface_(
                    "The pin '{pin}' of '{object}' has a captured deformation of the refined mesh. Clear it first"
                ).format(pin=name, object=obj.name))
    stored = []
    for pair in get_addon_data(scene).state.merge_pairs:
        if (pair.object_a_uuid in of or pair.object_b_uuid in of) and pair.cross_stitch_json:
            sewn, data = _coarse_records(scene, pair, of)
            stored.append((pair, sewn, None) if sewn else (pair, None, data))
    # A duplicate of the object holds the same coarse mesh, and two objects
    # must not end with one mesh.
    swap = [(obj, coarse.copy() if coarse.users - coarse.use_fake_user > 1 else coarse, None)
            for obj, coarse in ((obj, obj.ppf_refined.coarse) for obj in objects)]
    copies = [mesh for obj, mesh, _none in swap if mesh != obj.ppf_refined.coarse]
    try:
        yield from _give_meshes(context, swap, stored, job)
    except BaseException:
        if not _undone(job):
            for mesh in copies:
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
        raise
    return objects, (yield from finished_ops.follow_meshes_steps(scene, objects, job))


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------


def _poll(cls, context, objects) -> bool:
    if not objects:
        cls.poll_message_set(iface_("No object is in an active Shell group"))
        return False
    reason = refusal(context.scene)
    if reason:
        cls.poll_message_set(reason)
        return False
    return True


# [node] action.refine_shells
# [feature] op:object.refine_shells
@refuse_when_unavailable
class OBJECT_OT_RefineShells(SteppedOperator, Operator):
    """Add triangles where the fetched animation shows the cloth needs them. The animation is cleared"""

    bl_idname = "object.refine_shells"
    bl_label = "Refine Shells"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RefineShells.max_increase
    max_increase: FloatProperty(
        name="Max Increase", default=MAX_INCREASE, min=1.0, max=MOST_INCREASE, soft_max=10.0, precision=1, step=50,
        description="How many times the original triangles the cloth may have. 2 is twice",
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return poll_mesh_edit(cls, "refine_shells") and _poll(cls, context, chosen(context))

    def steps(self, context, job):
        from ..models.console import console

        objects = chosen(context)
        try:
            done, problems = yield from refine_steps(context, objects, self.max_increase, job)
        except ValueError as exc:
            told(self).report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        # The timeline was playing the animation that is gone.
        self._played = False
        console.write(f"The mesh before could not resolve {100.0 * unresolved(objects):.0f}% of the elastic energy")
        # [feature] msg:OBJECT_OT_RefineShells.refined_objects_triangles_are_now
        self.report({"INFO"}, iface_("Refined {count} objects: {before} triangles are now {after}").format(
            count=len(done), before=sum(row[1] for row in done), after=sum(row[2] for row in done)))
        for problem in problems:
            told(self).report({"WARNING"}, problem)
        return {"FINISHED"}


# [node] action.restore_original_meshes
# [feature] op:object.restore_original_meshes
@refuse_when_unavailable
class OBJECT_OT_RestoreOriginalMeshes(SteppedOperator, Operator):
    """Put back the mesh from before the passes, for every refined object. Edits made to the refined mesh are lost"""

    bl_idname = "object.restore_original_meshes"
    bl_label = "Restore Original Mesh"
    bl_options = {"REGISTER", "UNDO"}

    # Set by the MCP tool, which selects the objects it names.
    # [feature] prop:OBJECT_OT_RestoreOriginalMeshes.selected_only
    selected_only: BoolProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    def _objects(self, context):
        return refined(selected_objects(context)) if self.selected_only else held(context.scene)

    @classmethod
    def poll(cls, context):
        if not poll_mesh_edit(cls, "restore_original_meshes"):
            return False
        reason = "" if held(context.scene) else iface_("No object here has a refined mesh")
        reason = reason or refusal(context.scene)
        if reason:
            cls.poll_message_set(reason)
        return not reason

    def invoke(self, context, event):
        self._from_ui = True
        return _confirm_edits(self, context, event, self._objects(context))

    def steps(self, context, job):
        try:
            done, problems = yield from restore_steps(context, self._objects(context), job)
        except ValueError as exc:
            told(self).report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        # The timeline was playing the animation that is gone.
        self._played = False
        # [feature] msg:OBJECT_OT_RestoreOriginalMeshes.restored_the_original_mesh_of
        self.report({"INFO"}, iface_("Restored the original mesh of {objects}").format(
            objects=", ".join(obj.name for obj in done)))
        for problem in problems:
            told(self).report({"WARNING"}, problem)
        return {"FINISHED"}


# The Run button of the Solver panel while Passes is above 1.
# [node] action.run_simulation
# [feature] op:object.run_shell_passes
@refuse_when_unavailable
class OBJECT_OT_RunShellPasses(Operator):
    """Simulate several times, adding triangles between where the cloth needs them. The original mesh is kept until you bake"""

    bl_idname = "object.run_shell_passes"
    bl_label = "Run Passes"

    @classmethod
    def poll(cls, context):
        from ..nodes import passes

        reason = passes.refusal(context.scene)
        if reason:
            cls.poll_message_set(reason)
        return not reason

    def invoke(self, context, event):
        return _confirm_edits(self, context, event, held(context.scene))

    def execute(self, context):
        from ..nodes import passes

        state = get_addon_data(context.scene).state
        try:
            passes.start(context.scene, state.run_passes, state.run_max_increase)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


_CLASSES = (OBJECT_OT_RefineShells, OBJECT_OT_RestoreOriginalMeshes, OBJECT_OT_RunShellPasses)


def register():
    refined_mesh.register()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    unregister_classes(_CLASSES)
    refined_mesh.unregister()
