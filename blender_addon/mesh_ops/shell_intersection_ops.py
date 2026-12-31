# File: shell_intersection_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Resolve All Intersections, the second entry of Intersection Correction in the
# "Mesh Repair" panel.
#
# Resolve Intersections (`intersection_ops.py`) pushes SOLID and PDRD objects
# apart as rigid bodies and writes object transforms only. A SHELL has no inside
# to push out of and a rigid motion cannot open a fold of one sheet through
# itself, so this entry deforms the cloth instead
# (`core/shell_untangle.py`). It does both, in order:
#
#   1. The rigid pass of Resolve Intersections, for the SOLID and PDRD objects.
#   2. The SHELL objects, deformed until no triangle of one is inside the
#      contact offsets of a triangle of another, or of itself. The SOLID, PDRD
#      and STATIC objects are held where they are, in the pose step 1 left,
#      and push the cloth.
#
# WHAT IS WRITTEN. The vertex coordinates of the SHELL objects that moved, in
# the object's own space, and the transforms step 1 wrote. No other mesh data
# is touched, so vertex indices, groups, pins and UVs stay valid. The operator
# is registered with UNDO, so one Ctrl+Z takes back both steps.
#
# WHAT IS HELD IN PLACE, decided from the scene. A held surface still pushes the
# cloth around it. A pin holds exactly the vertices of its vertex group, and
# every vertex of an object that is held as a whole:
#   - a vertex a pin of its group holds;
#   - an object whose mesh cannot be written: linked from another file, shared
#     with another object, carrying shape keys, or deformed at the starting
#     frame by a modifier stack (the pose Transfer ships is not the mesh, so
#     there is no coordinate to write it to);
#   - with "Selected Only", every object that is not selected.
#
# THE RUN. Setup and the rigid pass take seconds. The shell pass grows with the
# mesh, from a few seconds to a few minutes at ten thousand vertices, so a
# button press runs it in a child process (`shell_untangle.Run`) under a modal
# operator that shows progress and ends on its Abort button. It is a process
# and not a thread because a second Python thread beside Blender's interface
# corrupts the interpreter with this add-on loaded (`Run`). A call from a script
# or the MCP tool runs it in line. Abort in the first stage leaves every shell as
# it was; in the second it keeps the embedded state reached so far.
#
# The interface stays usable while the run goes: the operator lets every event
# but its own timer through. So the scene can be edited under the run, and the
# result is written only over a mesh that still holds the coordinates and matrix
# it was read with (`_changed_target`); an edited one is left as the artist has
# it, and the run says so.
#
# The modal operator exists only while the run does, so no modal handler stays
# attached for the session (Blender will not auto-save while one is).

import math
import time

from dataclasses import dataclass, field, replace

from ..core.op_reports import hearing, told
from ..core.limits import MAX_INTERSECTION_CLEARANCE
import bpy  # pyright: ignore
from ..core.selection import mode as context_mode
import numpy as np

from ..i18n.text import iface_, join
from bpy.props import BoolProperty, FloatProperty, IntProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core.client import communicator as com
from ..core.encoder.pin import pin_vertex_indices
from ..core.intersection_correction import resolvable_clearance
from ..core.linked_data import linked_data_refusal
from ..core import shell_untangle as su
from ..core.shell_untangle import Report, Run, Settings, Surface, untangle
from ..core.uuid_registry import object_index, resolve_assigned, resolve_pin
from ..models.groups import (
    decode_vertex_group_identifier,
    get_addon_data,
    iterate_active_object_groups,
)
from .intersection_ops import (
    HELD_LINKED,
    HELD_UNSELECTED,
    abort_requested,
    clear_abort,
    clear_last_report as clear_rigid_report,
    clearance_note,
    _no_scene_job,
    get_busy,
    push_undo_before,
    request_abort,
    run_rigid_steps,
    stamp_outcome,
    set_busy,
    volumetric_count,
)
from ..core.availability import refuse_when_unavailable
from ..core import stepped
from ..core.stepped import drain
from ..core.stepped_op import NAVIGATION, history_moves
from ..core.timer_failures import report_timer_failure

SHELL_TYPE = "SHELL"
# Held surfaces: they take no part in the deformation and push the cloth.
COLLIDER_TYPES = ("STATIC", "SOLID", "PDRD")

HELD_SHARED = "shared mesh"
HELD_SHAPE_KEYS = "shape keys"
HELD_DEFORMED = "deformed"
HELD_TRANSFORM = "transform"
HELD_PINNED = "pinned"

# Half a unit of single-precision resolution at a coordinate of magnitude 1. A
# vertex that moved by less than this times the largest coordinate cannot be
# written as a different value, and is left alone, bit for bit.
_HALF_ULP = 0.5 * float(np.finfo(np.float32).eps)

# How often the modal operator looks at the run, in seconds.
_POLL_SECONDS = 0.25
# The setup's own timer: slices follow each other as in every stepped run.
_SETUP_TICK = 0.01

# How many solves one press may take. Blender triangulates a quad from its shape,
# so a solve that bent quads can leave a mesh triangulated differently from the
# input it was given, and what Transfer ships is the new triangles
# (`_retriangulated`). The next solve starts from an almost clear scene.
_MAX_PASSES = 4

# The last run's outcome, for the panel. Cleared when the add-on unregisters.
_last_report = None


# Whether the last run moved an object or wrote a mesh, however it ended.
_wrote_geometry = False


def wrote_geometry() -> bool:
    return _wrote_geometry


def get_last_report():
    """The outcome of the last Resolve All Intersections run, or None."""
    return _last_report


def clear_last_report():
    global _last_report
    _last_report = None


@dataclass
class Target:
    """A SHELL mesh the result is written to."""

    obj: object
    # The 4x4 that takes the world position the run works in to the object's
    # own space, at the starting frame the pose was read at.
    inverse: np.ndarray
    # The stored coordinates and the world matrix, as the scene holds them when
    # the run is given its input. The result is written over a mesh that still
    # holds them.
    co: np.ndarray
    matrix: np.ndarray | None


@dataclass
class Scene:
    """What the shell pass is given, and what is needed to write it back.

    Attributes:
        surfaces: Every SHELL, SOLID, PDRD and STATIC mesh of the active groups,
            in world space at the starting frame.
        targets: ``{surface name: Target}`` for the SHELL meshes that can be
            written.
        held: ``{name: reason}`` for the SHELL objects held as a whole.
        pinned: ``{name: count}`` of the vertices a pin holds, for the SHELL
            objects that are otherwise free.
        colliders: Number of SOLID, PDRD and STATIC meshes in ``surfaces``.
        skipped: SHELL objects with no triangles.
        clearance: The distance asked on top of the contact offsets, in Blender
            units.
        movable: True when some vertex may move.
        scene_uid: `session_uid` of the Blender scene that was read.
        basis: `_collision_basis` of that scene as it was read, with the
            contact lengths the run solved for.
        frame: the frame it was read on.
        colliders_at: `_collider_matrices` of that scene on that frame.
        held_at: ``{name: (object, world matrix, stored coordinates)}`` of the
            SHELL objects held as a whole, which the run works around.
    """

    surfaces: list
    targets: dict
    held: dict
    pinned: dict
    colliders: int
    skipped: list
    clearance: float
    movable: bool
    scene_uid: int
    basis: tuple
    frame: int
    colliders_at: dict
    held_at: dict


@dataclass
class Plan:
    """The rigid pass's outcome and the shell scene read after it.

    One press can take several solves (`_MAX_PASSES`). The scene and settings
    are those of the solve going now; the rest adds the solves up, so that the
    report measures from where the cloth was when the press began.
    """

    rigid: dict | None
    scene: Scene
    settings: Settings
    passes: int = 1
    # World positions at the very start, one array per surface.
    origin: list = field(init=False)
    # Positions and report of the last solve, the pairs inside their margin at
    # the start, the seconds spent and the names of the meshes written so far.
    final: list | None = field(init=False, default=None)
    rep: object = field(init=False, default=None)
    initial: int | None = field(init=False, default=None)
    spent: float = field(init=False, default=0.0)
    touched: set = field(init=False, default_factory=set)
    # Set when a solve was not written because a mesh had been edited meanwhile.
    refused: str = field(init=False, default="")

    def __post_init__(self):
        self.origin = [surface.vert.copy() for surface in self.scene.surfaces]

    def accept(self, positions, rep, moved: dict):
        """Take in a solve that was written."""
        self.final = [np.asarray(p) for p in positions]
        self.rep = rep
        if self.initial is None:
            self.initial = rep.initial
        self.spent += rep.seconds
        self.touched.update(moved)

    def totals(self):
        """``(report, {name: largest displacement})`` over all the solves.

        The report is the last solve's, with the pairs at the very start and the
        distances measured from where the cloth began.
        """
        if self.rep is None:
            # Nothing was written: the first solve was refused.
            return Report(message=self.refused), {}
        shifts, moved = [], {}
        for surface, start, end in zip(
            self.scene.surfaces, self.origin, self.final, strict=True
        ):
            shift = np.linalg.norm(end - start, axis=1)
            if surface.name in self.touched:
                moved[surface.name] = float(shift.max())
            free = np.broadcast_to(np.asarray(surface.movable, bool), shift.shape)
            shifts.append(shift[free])
        rep = replace(self.rep, initial=self.initial, seconds=self.spent)
        if self.refused:
            rep.converged, rep.message = False, self.refused
        if self.passes > 1:
            every = np.concatenate(shifts)
            rep.max_move = float(every.max()) if len(every) else 0.0
            rep.mean_move = float(every.mean()) if len(every) else 0.0
        return rep, moved


def _triangles(mesh):
    mesh.calc_loop_triangles()
    count = len(mesh.loop_triangles)
    if not count:
        return None
    tri = np.empty(count * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri)
    return tri.reshape(-1, 3)


def _retriangulated(scene: Scene) -> bool:
    """Whether Blender now triangulates a written mesh differently from the input.

    A quad is split along the diagonal its current shape asks for, so moving its
    vertices can swap the diagonal. The triangles the solve kept clear are then
    not the ones Transfer ships, and two surfaces it separated can cross along
    the new one.
    """
    for surface in scene.surfaces:
        target = scene.targets.get(surface.name)
        if target is None:
            continue
        tri = _triangles(target.obj.data)
        if tri is None or not np.array_equal(tri, surface.tri):
            return True
    return False


def _pinned_vertices(scene) -> dict:
    """``{object name: set of vertex indices}`` the pins of the SHELL groups hold.

    A pin whose object or vertex group is gone holds nothing here: Transfer
    refuses it by name, and this is not where that is reported.
    """
    pinned: dict = {}
    for group in iterate_active_object_groups(scene):
        if group.object_type != SHELL_TYPE:
            continue
        for pin_item in group.pin_vertex_groups:
            try:
                obj = resolve_pin(pin_item)
                if obj is None or obj.type != "MESH":
                    continue
                _, vg_name = decode_vertex_group_identifier(pin_item.name)
                indices = pin_vertex_indices(obj, vg_name, pin_item.name, group.name)
            except ValueError:
                continue
            pinned.setdefault(obj.name_full, set()).update(indices)
    return pinned


@object_index()
def _collision_basis(scene) -> tuple:
    """Which meshes the shell pass reads, as what (a collider with its stored
    coordinates) and with which contact lengths, and what the pins hold."""
    from ..core.encoder.params import contact_lengths_follow_object_size

    members = []
    for group in iterate_active_object_groups(scene):
        if not (group.object_type == SHELL_TYPE or group.object_type in COLLIDER_TYPES):
            continue
        # The authored values `object_contact_lengths` reads, which do not
        # move with the timeline. The solve takes every surface's offset and
        # the SHELL objects' gap (the clearance), and no collider's gap.
        relative = contact_lengths_follow_object_size(group)
        offset = group.contact_offset_rat if relative else group.contact_offset
        gap = group.contact_gap_rat if relative else group.contact_gap
        lengths = (relative, offset, gap if group.object_type == SHELL_TYPE else 0.0)
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is not None and obj.type == "MESH" and obj.data is not None:
                shape = b""
                if group.object_type in COLLIDER_TYPES:
                    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
                    obj.data.vertices.foreach_get("co", co)
                    shape = co.tobytes()
                members.append((obj.name_full, group.object_type, lengths, shape))
    return sorted(members), _pinned_vertices(scene)


@object_index()
def _collider_matrices(scene) -> dict:
    """The world matrix of each collider as the scene is now."""
    return {
        obj.name_full: tuple(v for row in obj.matrix_world for v in row)
        for group in iterate_active_object_groups(scene)
        if group.object_type in COLLIDER_TYPES
        for obj in (resolve_assigned(a) for a in group.assigned_objects if a.included)
        if obj is not None
    }


def _same_pose(rest: np.ndarray, shipped: np.ndarray) -> bool:
    """Whether the pose Transfer ships is the stored mesh, to single precision.

    A rest-pose armature or an identity Lattice evaluates a few units of
    resolution off the stored coordinates, which is not a deformation.
    """
    if rest.shape != shipped.shape:
        return False
    if not len(rest):
        return True
    extent = float(np.abs(rest).max())
    return float(np.abs(shipped - rest).max()) <= 64 * 2 * _HALF_ULP * extent


def _hold_reason(obj, mesh, rest, shipped, world, selected_only):
    """Why a SHELL object is held as a whole, or None when it may deform."""
    if selected_only and not obj.select_get():
        return HELD_UNSELECTED
    # Vertices written to a linked mesh, or to an override of one, are
    # dropped when the file is saved.
    if obj.library is not None or linked_data_refusal([obj]):
        return HELD_LINKED
    if mesh.users - (1 if mesh.use_fake_user else 0) > 1:
        return HELD_SHARED
    if mesh.shape_keys is not None:
        return HELD_SHAPE_KEYS
    if not _same_pose(rest, shipped):
        return HELD_DEFORMED
    linear = world[:3, :3]
    if not np.all(np.isfinite(world)) or abs(np.linalg.det(linear)) <= (
        1e-12 * float(np.abs(linear).max()) ** 3
    ):
        return HELD_TRANSFORM
    return None


def _start_pose(obj, context, state, group):
    """``(rest, shipped, world, vert)`` of *obj* for the frame the timeline is
    on: its stored coordinates, the local pose Transfer ships, its world matrix
    and that pose in world space."""
    from ..core.encoder.mesh import _shipped_local_verts

    mesh = obj.data
    rest = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", rest)
    rest = rest.reshape(-1, 3)
    shipped = np.asarray(
        _shipped_local_verts(obj, context, state, group, rest),
        dtype=np.float64,
    )
    world = np.array(obj.matrix_world, dtype=np.float64)
    return rest, shipped, world, shipped @ world[:3, :3].T + world[:3, 3]


def _changed_pose(context, scene: Scene) -> str | None:
    """The name of a mesh whose pose at the starting frame is no longer the one
    the run was given, or None. A modifier, a shape or the Starting Frame can
    change it with every stored coordinate and matrix left as they were. Raises
    ValueError when a pose cannot be shipped any more (`_shipped_local_verts`)."""
    from ..core.encoder.mesh import evaluate_at_start_frame

    state = get_addon_data(context.scene).state
    read = {surface.name: surface.vert for surface in scene.surfaces}
    with evaluate_at_start_frame(context, state):
        for group in iterate_active_object_groups(context.scene):
            for assigned in group.assigned_objects:
                obj = resolve_assigned(assigned) if assigned.included else None
                if obj is None or obj.name_full not in read:
                    continue
                vert = _start_pose(obj, context, state, group)[3]
                if not np.array_equal(vert, read[obj.name_full]):
                    return obj.name_full
    return None


def collect_scene(context, *, selected_only: bool, clearance: float) -> Scene:
    """:func:`collect_scene_steps`, run to its end."""
    return drain(collect_scene_steps(
        context, selected_only=selected_only, clearance=clearance,
    ))


def collect_scene_steps(context, *, selected_only: bool, clearance: float):
    """Read the shell pass's input in the pose Transfer would ship, a
    generator that yields once per object, and returns the `Scene`.

    ``clearance`` is the Clearance setting, in multiples of the contact gap of
    the smallest SHELL object that may deform. Two surfaces count as
    overlapping when they are closer than their contact offsets plus half of
    it, as in the rigid pass, and the run opens them to that distance. Raises
    ValueError when a pose cannot be shipped (`_shipped_local_verts`).
    """
    from ..core.encoder.mesh import evaluate_at_start_frame
    from ..core.encoder.params import object_contact_lengths

    blender_scene = context.scene
    state = get_addon_data(blender_scene).state
    basis = _collision_basis(blender_scene)
    frame = blender_scene.frame_current
    colliders_at = _collider_matrices(blender_scene)
    pinned = basis[1]
    surfaces, targets, held, partial, skipped, gaps = [], {}, {}, {}, [], []
    obstacles = {}
    colliders = 0
    seen = set()
    with evaluate_at_start_frame(context, state):
        with object_index():
            found = {a.uuid: resolve_assigned(a)
                     for group in iterate_active_object_groups(blender_scene)
                     if group.object_type == SHELL_TYPE or group.object_type in COLLIDER_TYPES
                     for a in group.assigned_objects if a.included}
        for group in iterate_active_object_groups(blender_scene):
            is_shell = group.object_type == SHELL_TYPE
            if not (is_shell or group.object_type in COLLIDER_TYPES):
                continue
            for assigned in group.assigned_objects:
                if not assigned.included:
                    continue
                obj = found[assigned.uuid]
                if obj is None or obj.type != "MESH" or obj.data is None:
                    continue
                if obj.name_full in seen:
                    continue
                seen.add(obj.name_full)
                yield
                mesh = obj.data
                tri = _triangles(mesh)
                if tri is None:
                    if is_shell:
                        skipped.append(obj.name_full)
                    continue
                rest, shipped, world, vert = _start_pose(obj, context, state, group)
                gap, offset = object_contact_lengths(group, assigned, 1.0)
                name = obj.name_full
                if not is_shell:
                    surfaces.append(Surface(name, vert, tri, False, offset))
                    colliders += 1
                    continue
                reason = _hold_reason(obj, mesh, rest, shipped, world, selected_only)
                free = np.ones(len(vert), dtype=bool)
                if reason is None and name in pinned:
                    free[sorted(i for i in pinned[name] if i < len(vert))] = False
                    if not free.any():
                        reason = HELD_PINNED
                    elif not free.all():
                        partial[name] = int((~free).sum())
                if reason is not None:
                    held[name] = reason
                    obstacles[name] = (obj, rest.tobytes())
                    surfaces.append(Surface(name, vert, tri, False, offset))
                    continue
                surfaces.append(
                    Surface(name, vert, tri, free if not free.all() else True, offset)
                )
                targets[name] = Target(obj, np.linalg.inv(world), rest.copy(), world.copy())
                gaps.append(gap)

    # What `_changed_target` compares is the pose as the scene is now, which is
    # not the pose of the starting frame the run works in.
    view_layer = context.view_layer
    view_layer.update()
    for target in targets.values():
        target.matrix = np.array(target.obj.matrix_world, dtype=np.float64)
    held_at = {
        name: (obj, np.array(obj.matrix_world, dtype=np.float64), co)
        for name, (obj, co) in obstacles.items()
    }

    movable = bool(targets)
    base = 0.5 * clearance * min(gaps) if gaps else 0.0
    if movable:
        extent = max(
            float(np.abs(s.vert).max()) for s in surfaces if s.name in targets
        )
        base = resolvable_clearance(base, extent)
    return Scene(
        surfaces, targets, held, partial, colliders, skipped, base, movable,
        blender_scene.session_uid, basis, frame, colliders_at, held_at,
    )


def write_back(scene: Scene, positions: list) -> dict:
    """Write the deformed SHELL vertices to their meshes.

    Returns ``{name: largest displacement}`` of each object that changed. Only a
    vertex that moved by more than single precision resolves is written, so a
    held or unmoved vertex keeps the very value it had.
    """
    moved = {}
    for surface, new in zip(scene.surfaces, positions, strict=True):
        target = scene.targets.get(surface.name)
        if target is None:
            continue
        shift = np.linalg.norm(new - surface.vert, axis=1)
        tolerance = _HALF_ULP * float(np.abs(surface.vert).max())
        changed = np.flatnonzero(shift > tolerance)
        if not len(changed):
            continue
        mesh = target.obj.data
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        homogeneous = np.concatenate([new[changed], np.ones((len(changed), 1))], axis=1)
        co[changed] = (homogeneous @ target.inverse.T)[:, :3]
        mesh.vertices.foreach_set("co", co.reshape(-1))
        mesh.update()
        moved[surface.name] = float(shift.max())
    return moved


def _changed_target(scene: Scene) -> str | None:
    """The name of a written mesh that was edited since it was read, or None.

    The interface is free while a run goes, so the artist can move or edit an
    object under it, or undo past it, and the result would be written over that.
    A mesh counts as edited when it is in Edit Mode, or its stored coordinates
    or its world matrix are no longer the ones the run was given; an object that an undo freed counts
    too.
    """
    for name, target in scene.targets.items():
        try:
            mesh = target.obj.data
            # In Edit Mode the vertices read here are the ones from before the
            # session, and a write into them is overwritten when it ends.
            if mesh.is_editmode:
                return name
            # A shape key added under the run shows instead of what is written,
            # and a second user of the mesh would be moved with it.
            if mesh.shape_keys is not None or mesh.users - (1 if mesh.use_fake_user else 0) > 1:
                return name
            co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", co)
            matrix = np.array(target.obj.matrix_world, dtype=np.float64)
        except (ReferenceError, RuntimeError):
            return name
        if co.shape != target.co.reshape(-1).shape or not np.array_equal(
            co, target.co.reshape(-1)
        ):
            return name
        if not np.array_equal(matrix, target.matrix):
            return name
    return None


def _moved_obstacle(context, scene: Scene) -> str | None:
    """The name of a held SHELL mesh that was moved or edited since it was
    read, or None. The run kept the cloth clear of it where it was. Its matrix
    is compared on the frame it was read on, as an animated one moves with the
    timeline."""
    on_frame = context.scene.frame_current == scene.frame
    for name, (obj, matrix, stored) in scene.held_at.items():
        try:
            mesh = obj.data
            co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", co)
            now = np.array(obj.matrix_world, dtype=np.float64)
        except (ReferenceError, RuntimeError):
            return name
        if co.tobytes() != stored or (on_frame and not np.array_equal(now, matrix)):
            return name
    return None


def _changed_setup(context, scene: Scene) -> str:
    """Why the result no longer belongs to the scene shown, or "".

    The interface is free while a run goes, so another scene can be shown, or
    a pin or a group changed, and the result was solved for neither.
    """
    if context.scene.session_uid != scene.scene_uid:
        return iface_(
            "Another scene is shown than the one the run read, so the result "
            "was not written. Run again"
        )
    # An animated collider moves with the timeline, which is no edit, so its
    # place is compared on the frame it was read on.
    if _collision_basis(context.scene) != scene.basis or (
        context.scene.frame_current == scene.frame
        and _collider_matrices(context.scene) != scene.colliders_at
    ):
        return iface_(
            "The pins, the groups, a contact distance or a collider were changed "
            "while the run was going, so the result was not written. Run again"
        )
    obstacle = _moved_obstacle(context, scene)
    if obstacle is not None:
        return iface_(
            "{name} was edited while the run was going, so the result was "
            "not written. Run again"
        ).format(name=obstacle)
    return ""


def shell_entries(scene):
    """``(group, assigned, object)`` for every included mesh of a SHELL group."""
    for group in iterate_active_object_groups(scene):
        if group.object_type != SHELL_TYPE:
            continue
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is not None and obj.type == "MESH" and obj.data is not None:
                yield group, assigned, obj


def _shell_report(scene: Scene, rep, moved: dict, canceled: bool, passes: int = 1) -> dict:
    return {
        "objects": len(scene.targets),
        "colliders": scene.colliders,
        "passes": passes,
        "initial": rep.initial,
        "remaining": rep.remaining,
        "converged": rep.converged,
        "canceled": canceled,
        "moved": moved,
        "max_move": rep.max_move,
        "mean_move": rep.mean_move,
        "held": dict(scene.held),
        "pinned": dict(scene.pinned),
        "skipped": list(scene.skipped),
        "held_pairs": rep.held_pairs,
        "seconds": rep.seconds,
        "message": rep.message,
    }


# Each SAY_ template of the untangle, as the catalog text it is shown with.
# The untangle runs where nothing translates, so it reports in English and
# names its templates; the panel translates them here.
# _untangle_outcomes_are_catalog_text_ holds this table to the module's
# SAY_ names.
_UNTANGLE_TEXT = {
    su.SAY_RECOVERY_SKIPPED: lambda: iface_("recovery skipped: the start is not embedded"),
    su.SAY_RECOVERY_CANCELED: lambda: iface_(
        "recovery canceled; the embedded state reached so far is returned"),
    su.SAY_NO_PAIR: lambda: iface_("no pair is within its margin"),
    su.SAY_DIVERGED: lambda: iface_("diverged"),
    su.SAY_GAVE_UP: lambda: iface_("not embedded after the strongest Gaussian"),
    su.SAY_BUDGET: lambda: iface_("iteration budget spent"),
    su.SAY_REMAINING_OF: lambda: iface_(
        "{remaining} of {initial} pair(s) are still inside their margin"),
    su.SAY_CANCELED_INPUT: lambda: iface_("canceled; the input is returned unchanged"),
    su.SAY_CANCELED_PLACES: lambda: iface_("canceled; the places solved so far are kept"),
    su.SAY_REMAINING_ROUNDS: lambda: iface_(
        "{remaining} pair(s) are still inside their margin after {rounds} round(s) "
        "of local solves"),
    su.SAY_CANCELED_ISLANDS: lambda: iface_("canceled; the islands solved so far are kept"),
    su.SAY_REMAINING: lambda: iface_("{remaining} pair(s) are still inside their margin"),
    su.SAY_REMAINING_FAILED: lambda: iface_(
        "{remaining} pair(s) are still inside their margin; not embedded: {failed}"),
    su.SAY_HELD: lambda: iface_(
        "{held} pair(s) of triangles with every vertex held are inside their margin "
        "and cannot be moved"),
}


def untangle_outcome(rep: Report):
    """*rep*'s message in the user's language, where it is made of the
    untangle's templates alone; its English otherwise."""
    said = rep.said or []
    if not said or rep.message != "; ".join(t.format(**v) for t, v in said):
        return rep.message
    return join("; ", [_UNTANGLE_TEXT[t]().format(**v) for t, v in said])


# [node] action.resolve_all_intersections
# [feature] op:object.resolve_all_intersections
@refuse_when_unavailable
class OBJECT_OT_ResolveAllIntersections(Operator):
    """Open every overlap in the scene so Transfer accepts it. SOLID and PDRD
    objects are pushed apart first, as rigid bodies, and then SHELL meshes are
    deformed until no surface is inside another's contact offsets or its own.
    The vertex coordinates of the cloth are edited; Ctrl+Z takes all of it
    back. Pinned vertices, and objects whose mesh cannot be edited, stay where
    they are and the rest moves around them"""

    #: ``told`` keeps each report as this job's outcome.
    outcome_job = "resolve_intersections"
    bl_idname = "object.resolve_all_intersections"
    bl_label = "Resolve All Intersections"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_ResolveAllIntersections.max_iterations
    max_iterations: IntProperty(
        name="Max Iterations",
        description=(
            "How many passes to spend. Each pass finds the overlaps that are "
            "left and moves the objects once"
        ),
        default=50,
        min=1,
        soft_max=200,
        max=1000,
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_ResolveAllIntersections.clearance
    clearance: FloatProperty(
        name="Clearance",
        description=(
            "How far apart to leave surfaces that overlap, beyond their "
            "contact offsets, in multiples of each object's contact gap. "
            "Surfaces closer than half of this count as overlapping. At most "
            "10"
        ),
        default=1.0,
        min=0.1,
        max=MAX_INTERSECTION_CLEARANCE,
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_ResolveAllIntersections.selected_only
    selected_only: BoolProperty(
        name="Selected Only",
        description=(
            "Move only the selected objects. The others stay where they are "
            "and the selected ones move around them"
        ),
        default=False,
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return (context_mode(context) == "OBJECT" and get_busy() is None
                and _no_scene_job())

    #: While the setup runs in slices the input is held, so nothing edits the
    #: scene under it (``mcp.undo_steps.user_operator_running``); the run that
    #: follows leaves the interface free.
    holds_input = False
    _setup = None
    _run = None
    _timer = None
    _played = False
    _history = 0
    _fired = 0.0
    _ended = 0.0
    _away = 0.0

    # -- Setup ---------------------------------------------------------------

    def _begin(self, context):
        """:func:`_begin_steps`, run to its end (a script, the MCP tool)."""
        return drain(self._begin_steps(context))

    def _begin_steps(self, context, job=None):
        """The rigid pass, then the shell scene it leaves, a generator that
        yields between units of work. *job*, when given, is the stepped
        setup's: it carries the progress and is told when transforms are
        written.

        Returns ``(plan, status)``: ``plan`` is None when there is nothing more
        to run and ``status`` is then what the operator returns.
        """
        global _last_report, _wrote_geometry
        _wrote_geometry = False
        # Both reports of the Mesh Repair panel describe the last press: a
        # press that is refused or fails leaves no earlier run's outcome.
        _last_report = None
        clear_rigid_report()
        from ..ui.dynamics.job_outcomes import RESOLVE, clear_outcome

        clear_outcome(RESOLVE)
        rigid, stopped = None, None
        try:
            rigid, stopped = yield from run_rigid_steps(
                context, selected_only=self.selected_only,
                clearance=self.clearance, max_iterations=self.max_iterations,
                job=job,
            )
            _wrote_geometry = bool(rigid and rigid["moved"])
            scene = yield from collect_scene_steps(
                context, selected_only=self.selected_only,
                clearance=self.clearance,
            )
        except ValueError as error:
            told(self).report({"ERROR"}, str(error))
            # A rigid pass that already ran has written transforms, which only
            # an undo step can take back.
            return None, {"FINISHED"} if rigid else {"CANCELLED"}
        if not scene.movable:
            if stopped is not None:
                # [feature] msg:OBJECT_OT_ResolveAllIntersections.needs_a_shell_object_that_may
                told(self).report(
                    {"WARNING"},
                    iface_(
                        "Needs a SHELL object that may deform, or two or more "
                        "closed objects in SOLID or PDRD groups"
                    ),
                )
                return None, {"CANCELLED"}
            _last_report = {"rigid": rigid, "shell": None}
            stamp_outcome(rigid["moved"])
            told(self).report({"INFO"}, self._rigid_line(rigid))
            return None, {"FINISHED"}
        settings = Settings(clearance=scene.clearance)
        return Plan(rigid, scene, settings), None

    def _rigid_line(self, rigid):
        moved, left = len(rigid["moved"]), len(rigid["remaining_pairs"])
        if not rigid["initial_pairs"]:
            return iface_("No overlapping objects found")
        note = clearance_note(rigid)
        if left:
            line = iface_(
                "Moved {moved} object(s); {left} pair(s) still overlap "
                "after {passes} pass(es)"
            ).format(moved=moved, left=left, passes=rigid["iterations"])
        else:
            line = iface_(
                "Moved {moved} object(s) in {passes} pass(es); no overlap is "
                "left. Run Transfer again"
            ).format(moved=moved, passes=rigid["iterations"])
        return join(". ", [line, note]) if note else line

    # -- Finish --------------------------------------------------------------

    def _write(self, context, plan: Plan, result, canceled: bool) -> bool:
        """Write one solve to the meshes. True when another solve follows.

        The next solve is asked for when this one cleared its scene but Blender
        now triangulates a written mesh differently (`_retriangulated`): the
        plan then holds the scene read again and its settings. A solve that did
        not clear its scene is not repeated, since the same time would be spent
        on the same pairs.
        """
        positions, rep = result
        changed = _changed_setup(context, plan.scene)
        if changed:
            plan.refused = changed
            return False
        edited = _changed_target(plan.scene)
        if edited is not None:
            plan.refused = iface_(
                "{name} was edited while the run was going, so the result was "
                "not written. Run again"
            ).format(name=edited)
            return False
        # Last, since it reads every pose again: what the checks above do not
        # see.
        posed = _changed_pose(context, plan.scene)
        if posed is not None:
            plan.refused = iface_(
                "{name} was edited while the run was going, so the result was "
                "not written. Run again"
            ).format(name=posed)
            return False
        global _wrote_geometry
        moved = write_back(plan.scene, positions)
        _wrote_geometry = _wrote_geometry or bool(moved)
        context.view_layer.update()
        plan.accept(positions, rep, moved)
        if (
            canceled
            or not rep.converged
            or rep.remaining
            or plan.passes >= _MAX_PASSES
            or not _retriangulated(plan.scene)
        ):
            return False
        scene = collect_scene(
            context, selected_only=self.selected_only, clearance=self.clearance
        )
        if [s.name for s in scene.surfaces] != [s.name for s in plan.scene.surfaces]:
            return False
        plan.scene, plan.settings = scene, Settings(clearance=scene.clearance)
        plan.passes += 1
        return True

    def _finish(self, context, plan: Plan, canceled: bool):
        global _last_report
        rep, moved = plan.totals()
        # A Transfer that was refused left its violations drawn over the scene
        # as it was uploaded; they mark where the surfaces were.
        if moved or (plan.rigid and plan.rigid["moved"]):
            com.dismiss_violations()
        shell = _shell_report(plan.scene, rep, moved, canceled, plan.passes)
        _last_report = {"rigid": plan.rigid, "shell": shell}
        stamp_outcome(plan.rigid["moved"] if plan.rigid else None, shell["moved"])

        with hearing() as said:
            if plan.refused:
                told(self).report({"WARNING"}, plan.refused)
            elif canceled:
                # [feature] msg:OBJECT_OT_ResolveAllIntersections.aborted_shell_object_s_changed
                told(self).report(
                    {"INFO"},
                    iface_("Aborted: {count} shell object(s) changed").format(
                        count=len(moved)
                    ),
                )
            elif not rep.converged or rep.remaining:
                # [feature] msg:OBJECT_OT_ResolveAllIntersections.shells_not_resolved
                told(self).report(
                    {"WARNING"},
                    iface_("Shells not resolved: {message}").format(
                        message=untangle_outcome(rep) or iface_("pairs are still inside their margin")
                    ),
                )
            elif not rep.initial:
                if plan.rigid and plan.rigid["initial_pairs"]:
                    told(self).report({"INFO"}, self._rigid_line(plan.rigid))
                else:
                    # [feature] msg:OBJECT_OT_ResolveAllIntersections.no_overlapping_surfaces_found
                    told(self).report({"INFO"}, iface_("No overlapping surfaces found"))
            else:
                # [feature] msg:OBJECT_OT_ResolveAllIntersections.opened_overlapping_pair_s_shell_object
                told(self).report(
                    {"INFO"},
                    iface_(
                        "Opened {pairs} overlapping pair(s); {count} shell "
                        "object(s) moved by at most {distance}. Run Transfer again"
                    ).format(
                        pairs=rep.initial,
                        count=len(moved),
                        distance=f"{max(moved.values(), default=0.0):.4g}",
                    ),
                )
        # The Last run box and the tools read why with the rest of the run.
        _last_report["warnings"] = said.of("WARNING")
        return {"FINISHED"}

    # -- In line (scripts, the MCP tool) -------------------------------------

    def _run_in_line(self, context, plan: Plan):
        again = True
        while again:
            try:
                result = untangle(plan.scene.surfaces, plan.settings)
                again = self._write(context, plan, result, canceled=False)
            except ValueError as error:
                told(self).report({"ERROR"}, str(error))
                written = plan.rigid or plan.passes > 1 or plan.final is not None
                return {"FINISHED"} if written else {"CANCELLED"}
        return self._finish(context, plan, canceled=False)

    def execute(self, context):
        plan, status = self._begin(context)
        if plan is None:
            return status
        return self._run_in_line(context, plan)

    # -- In a child process (the button) ------------------------------------

    def invoke(self, context, event):
        window = context.window
        if window is None:
            return self.execute(context)
        push_undo_before("Resolve All Intersections (before)")
        # The setup (the rigid pass and the read of the shells) runs in slices
        # from this modal, as every stepped operator does, so the interface
        # keeps turning while a large scene is read. A scene small enough to
        # be set up in the first slice never shows it.
        job = stepped.Job(iface_(type(self).bl_label))
        runner = stepped.Runner(self._begin_steps(context, job), job)
        done, result = runner.advance()
        if done:
            plan, status = result
            if plan is None:
                return status
            return self._start_run(context, plan)
        return self._start_setup(context, runner)

    def _start_setup(self, context, runner):
        self._setup = runner
        self._history = history_moves()
        self._ended = time.monotonic()
        self._away = 0.0
        self._fired = 0.0
        self._started = time.monotonic()
        # The steps read and key at the starting frame, which playback would
        # move between two slices.
        self._played = False
        if context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
            self._played = True
        stepped.claim(runner.job)
        self.holds_input = True
        clear_abort()
        wm = context.window_manager
        try:
            self._timer = wm.event_timer_add(_SETUP_TICK, window=context.window)
            wm.modal_handler_add(self)
        except BaseException:
            self._leave_setup(context)
            runner.cancel()
            raise
        wm.progress_begin(0, 100)
        self._publish_setup(context)
        return {"RUNNING_MODAL"}

    def _start_run(self, context, plan, attached=False):
        """Start the child process that untangles *plan*'s scene, and the modal
        that watches it."""
        window = context.window
        try:
            self._run = Run(plan.scene.surfaces, plan.settings)
            self._run.start()
        except (OSError, RuntimeError) as error:
            # [feature] msg:OBJECT_OT_ResolveAllIntersections.could_not_start_a_background_process
            told(self).report(
                {"WARNING"},
                iface_(
                    "Could not start a background process ({error}); "
                    "running in the foreground"
                ).format(error=error),
            )
            set_busy(None)
            clear_abort()
            return self._run_in_line(context, plan)
        self._plan = plan
        self._started = time.monotonic()
        self._initial = 0
        self._place = None
        clear_abort()
        wm = context.window_manager
        self._timer = wm.event_timer_add(_POLL_SECONDS, window=window)
        if not attached:
            wm.modal_handler_add(self)
        self._publish(context)
        return {"RUNNING_MODAL"}

    def _publish_setup(self, context):
        """Show where the setup is: the status bar, and the panel through `set_busy`."""
        job = self._setup.job
        percent = int(100 * max(0.0, min(1.0, job.progress)))
        context.window_manager.progress_update(percent)
        set_busy({
            "stage": "",
            "iteration": 0,
            "pairs": 0,
            "initial": 0,
            "started": self._started,
            "canceling": abort_requested(),
            "place": {},
            "passes": 1,
        })
        context.workspace.status_text_set(
            iface_("{operation}: setting up, {percent}% (Esc to cancel)").format(
                operation=job.label, percent=percent
            )
        )
        _redraw(context)

    def _leave_setup(self, context):
        """Put back what the setup stage took: the claim, the timer, the input
        it held, the progress bar and the status text."""
        stepped.release(self._setup.job)
        self.holds_input = False
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.progress_end()
        if context.workspace is not None:
            context.workspace.status_text_set(None)

    def _resume_playback(self, context):
        if self._played:
            self._played = False
            if not context.screen.is_animation_playing:
                bpy.ops.screen.animation_play()

    def _end_setup(self, context, result):
        """Leave the setup stage for good, with *result*."""
        self._leave_setup(context)
        self._resume_playback(context)
        self._setup = None
        set_busy(None)
        clear_abort()
        _redraw(context)
        return result

    def _setup_modal(self, context, event):
        runner = self._setup
        job = runner.job
        if history_moves() != self._history:
            # The data the steps hold is gone, with what they had written.
            job.stale = True
            return self._stop_setup(context)
        if event.type == "TIMER" and self._timer.time_duration != self._fired:
            self._fired = self._timer.time_duration
            if abort_requested():
                return self._stop_setup(context)
            away = time.monotonic() - self._ended
            budget = stepped.slice_budget(away, self._away)
            self._away = away
            try:
                done, result = runner.advance(budget)
            except Exception as error:  # noqa: BLE001 - reported below
                self._end_setup(context, None)
                report_timer_failure(
                    f"{type(self).__name__} modal", error, repeating=False)
                told(self).report({"ERROR"}, iface_("{operation} failed: {error}").format(
                    operation=job.label, error=error))
                # What was written before the failure needs its undo step.
                return {"FINISHED"} if job.wrote else {"CANCELLED"}
            if done:
                plan, status = result
                self._leave_setup(context)
                self._resume_playback(context)
                self._setup = None
                if plan is None:
                    set_busy(None)
                    clear_abort()
                    _redraw(context)
                    return status
                # The modal handler stays: the run's timer takes the setup's
                # place in the same one.
                return self._start_run(context, plan, attached=True)
            self._publish_setup(context)
            self._ended = time.monotonic()
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RIGHTMOUSE"} and event.value == "PRESS":
            return self._stop_setup(context)
        if event.type in NAVIGATION or event.type.startswith("TIMER"):
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}

    def _stop_setup(self, context):
        """Cancel the setup: what it had written stays, and gets its undo step."""
        runner = self._setup
        try:
            result = runner.cancel()
        finally:
            self._end_setup(context, None)
        if runner.job.stale:
            result = {"CANCELLED"}
        message = iface_("{operation} canceled.").format(operation=runner.job.label)
        if "FINISHED" in result:
            message = iface_(
                "{operation} canceled. What it had already done stays; "
                "undo takes it back."
            ).format(operation=runner.job.label)
        told(self).report({"WARNING"}, message)
        return result

    def _publish(self, context):
        """Show where the run is: the status bar, and the panel through `set_busy`."""
        run = self._run
        stage, pairs, place = run.stage, run.pairs, run.status
        key = (place.get("round"), place.get("group"))
        if key != self._place:
            # A scene solved a place at a time: each place starts its own count.
            self._place, self._initial = key, 0
        if stage == "untangle":
            # What the share of cleared pairs is measured against.
            self._initial = max(self._initial, pairs)
        set_busy({
            "stage": stage,
            "iteration": run.iteration,
            "pairs": pairs,
            "initial": self._initial,
            "started": self._started,
            "canceling": run.canceled,
            "place": place,
            "passes": self._plan.passes,
        })
        if run.canceled:
            text = iface_("Aborting shell intersection correction...")
        else:
            words = {
                "": iface_("setting up"),
                "untangle": iface_("untangling"),
                "recover": iface_("restoring the shape"),
            }[stage]
            text = iface_(
                "Resolving shell intersections: {stage}, iteration {iteration}, "
                "{pairs} pair(s) inside their margin"
            ).format(stage=words, iteration=run.iteration, pairs=pairs)
        context.workspace.status_text_set(text)
        _redraw(context)

    def _release(self, context):
        context.workspace.status_text_set(None)
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        # Both buttons are enabled again, whichever way the run ended.
        set_busy(None)
        clear_abort()
        _redraw(context)

    def _keep_failure(self, error):
        """A modal about to raise reports nothing: keep what ended the run."""
        from ..ui.dynamics.job_outcomes import RESOLVE, keep_report

        keep_report(RESOLVE, "ERROR", iface_("{operation} failed: {error}").format(
            operation=iface_(type(self).bl_label), error=error))

    def modal(self, context, event):
        if self._setup is None and self._run is None:
            # The setup ended itself (Esc, an undo, a failure) before Blender
            # was told: the modal ends with the next event.
            return {"CANCELLED"}
        if self._setup is not None:
            try:
                return self._setup_modal(context, event)
            except BaseException as error:
                self._keep_failure(error)
                self._setup.cancel()
                self._end_setup(context, None)
                raise
        try:
            return self._modal(context, event)
        except BaseException as error:
            self._keep_failure(error)
            # The buttons are gated on the run, so no way out of it may leave
            # the run marked as going.
            self._run.kill()
            self._release(context)
            raise

    def _modal(self, context, event):
        if event.type == "TIMER":
            if abort_requested() and not self._run.canceled:
                self._run.cancel()
            if not self._run.finished:
                self._publish(context)
                return {"RUNNING_MODAL"}
            plan, canceled = self._plan, self._run.canceled
            try:
                again = self._write(context, plan, self._run.result(), canceled)
            except (ValueError, RuntimeError) as error:
                self._release(context)
                told(self).report({"ERROR"}, str(error))
                written = plan.rigid or plan.passes > 1 or plan.final is not None
                return {"FINISHED"} if written else {"CANCELLED"}
            if again:
                # Blender triangulated a written mesh differently: the same
                # button solves again on the new triangles.
                try:
                    self._run = Run(plan.scene.surfaces, plan.settings)
                    self._run.start()
                except (OSError, RuntimeError):
                    self._release(context)
                    return self._run_in_line(context, plan)
                self._place, self._initial = None, 0
                self._publish(context)
                return {"RUNNING_MODAL"}
            self._release(context)
            return self._finish(context, plan, canceled)
        # The interface stays usable: the result is written only over meshes
        # that were not edited meanwhile (`_changed_target`).
        return {"PASS_THROUGH"}

    def cancel(self, context):
        # Blender ended the modal from outside (the file was closed or loaded
        # over): nothing will read the result.
        from ..ui.dynamics.job_outcomes import RESOLVE, record_canceled

        record_canceled(RESOLVE)
        if self._setup is not None:
            if history_moves() != self._history:
                # An undo no modal event has followed yet.
                self._setup.job.stale = True
            try:
                self._setup.cancel()
            finally:
                self._end_setup(context, None)
            return
        self._run.kill()
        self._release(context)


def _redraw(context):
    """Ask the sidebar of every 3D viewport to redraw, and nothing else.

    The run reports four times a second, and redrawing the viewport that often
    would redraw the cloth with it, which a large garment makes slow.
    """
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            for region in area.regions:
                if region.type == "UI":
                    region.tag_redraw()


def _draw_progress(box, busy):
    """The live state of the run, below the button."""
    from ..ui.dynamics.force_field_status import draw_wrapped
    stage = busy["stage"]
    if busy["canceling"]:
        title = iface_("Aborting...")
    elif stage == "recover":
        title = iface_("Step 2 of 2: restoring the shape")
    elif stage == "untangle":
        title = iface_("Step 1 of 2: untangling")
    else:
        title = iface_("Setting up")
    draw_wrapped(box, bpy.context, title, icon="TIME")
    if busy.get("passes", 1) > 1:
        draw_wrapped(
            box, bpy.context, iface_(
                "Solve {number}: Blender triangulated the cloth differently after the move"
            ).format(number=busy["passes"]))
    place = busy.get("place") or {}
    if place.get("groups"):
        draw_wrapped(
            box, bpy.context, iface_("Round {round}, place {group} of {groups}").format(
                round=place["round"], group=place["group"], groups=place["groups"]
            ))
    # The share of the pairs that were inside their margin and are not now. It is
    # whole once the second step begins: that step has no length known in advance.
    if stage == "recover":
        share = 1.0
    elif busy["initial"]:
        share = max(0.0, min(1.0, 1.0 - busy["pairs"] / busy["initial"]))
    else:
        share = 0.0
    box.progress(
        factor=share,
        # Rounded down, so that 100% means no pair is left.
        text=iface_("Pairs cleared: {percent}%").format(percent=math.floor(100.0 * share + 1e-9)),
        translate=False,
        type="BAR",
    )
    if stage == "recover":
        draw_wrapped(
            box, bpy.context, iface_("Iteration {iteration}").format(iteration=busy["iteration"]))
    elif stage == "untangle":
        draw_wrapped(
            box, bpy.context, iface_("Iteration {iteration}, {pairs} pair(s) inside their margin").format(
                iteration=busy["iteration"], pairs=busy["pairs"]
            ))
    draw_wrapped(
        box, bpy.context, iface_("{seconds} s elapsed").format(
            seconds=int(time.monotonic() - busy["started"])
        ))
    row = box.row()
    row.enabled = not busy["canceling"]
    row.operator("object.resolve_all_intersections_abort", text="Abort", icon="CANCEL")


def draw_shell_intersection_correction(layout, context):
    """Draw the Resolve All Intersections entry of the Mesh Repair panel.

    The button is drawn unconditionally and grayed out when its precondition
    fails, with a status label saying why. Nothing here reads geometry: the
    counts are of group entries, and the outcome shown is the last run's.
    """
    from ..ui.dynamics.force_field_status import draw_hint, draw_wrapped
    scene = context.scene
    state = get_addon_data(scene).state
    box = layout.box()
    draw_hint(box, bpy.context, iface_("Resolve All Intersections"))
    # [feature] hint:draw_shell_intersection_correction.push_apart_solid_and_pdrd_objects
    draw_hint(
        box, bpy.context, iface_("Push apart SOLID and PDRD objects, then deform SHELL meshes."))
    # [feature] hint:draw_shell_intersection_correction.the_cloth_s_vertex_coordinates_change
    draw_hint(
        box, bpy.context, iface_("The cloth's vertex coordinates change. Ctrl+Z undoes it."))

    col = box.column(align=True)
    col.prop(state, "intersection_fix_iterations")
    col.prop(state, "intersection_fix_clearance")
    box.prop(state, "intersection_fix_selected_only")

    shells = sum(1 for _entry in shell_entries(scene))
    volumetric = volumetric_count(scene)
    busy = get_busy()
    col = box.column()
    col.enabled = (context_mode(context) == "OBJECT" and (shells >= 1 or volumetric >= 2)
                   and busy is None and _no_scene_job())
    op = col.operator(
        "object.resolve_all_intersections",
        text="Resolve All Intersections",
        icon="MOD_CLOTH",
    )
    op.max_iterations = state.intersection_fix_iterations
    op.clearance = state.intersection_fix_clearance
    op.selected_only = state.intersection_fix_selected_only

    if busy is not None:
        _draw_progress(box, busy)
    elif context_mode(context) != "OBJECT":
        box.label(text="Switch to Object Mode", icon="INFO")
    elif shells == 0 and volumetric < 2:
        # [feature] hint:draw_shell_intersection_correction.needs_a_shell_object_or_two
        draw_hint(
            box, bpy.context, iface_("Needs a SHELL object, or two or more SOLID or PDRD objects"), icon="INFO")
    else:
        draw_wrapped(
            box, bpy.context, iface_("{shells} SHELL and {solids} SOLID or PDRD object(s)").format(
                shells=shells, solids=volumetric
            ), icon="CHECKMARK")

    report = get_last_report()
    if report is None:
        return
    result = box.box()
    rigid, shell = report["rigid"], report["shell"]
    if rigid is not None and rigid["initial_pairs"]:
        draw_wrapped(
            result, bpy.context, iface_("Rigid: {count} object(s) moved, {left} pair(s) still overlap").format(
                count=len(rigid["moved"]), left=len(rigid["remaining_pairs"])
            ), icon="ERROR" if rigid["remaining_pairs"] else "CHECKMARK", depth=2)
        note = clearance_note(rigid)
        if note:
            draw_wrapped(result, bpy.context, note, icon="INFO", depth=2)
    if shell is None:
        return
    if shell["canceled"]:
        result.label(text="Last run: aborted", icon="INFO")
    elif not shell["initial"]:
        # [feature] hint:draw_shell_intersection_correction.last_run_no_overlapping_surfaces_found
        draw_hint(
            result, bpy.context, iface_("Last run: no overlapping surfaces found"), icon="CHECKMARK", depth=2)
    elif shell["remaining"] or not shell["converged"]:
        draw_wrapped(
            result, bpy.context, iface_("Last run: {left} of {total} pair(s) still inside their margin").format(
                left=shell["remaining"], total=shell["initial"]
            ), icon="ERROR", depth=2)
    else:
        draw_wrapped(
            result, bpy.context, iface_("Last run: {total} overlapping pair(s) opened in {seconds:.1f} s").format(
                total=shell["initial"], seconds=shell["seconds"]
            ), icon="CHECKMARK", depth=2)
    if shell["moved"]:
        draw_wrapped(
            result, bpy.context, iface_("{count} shell object(s) moved, by at most {distance}").format(
                count=len(shell["moved"]),
                distance=f"{max(shell['moved'].values()):.4g}",
            ), depth=2)
    if shell["held"]:
        draw_wrapped(
            result, bpy.context, iface_("{count} shell object(s) held in place").format(
                count=len(shell["held"])
            ), depth=2)
    if shell["held_pairs"]:
        draw_wrapped(
            result, bpy.context, iface_("{count} pair(s) of held triangles overlap and cannot be moved").format(
                count=shell["held_pairs"]
            ), icon="ERROR", depth=2)


# [node] action.abort_resolve_intersections
# [feature] op:object.resolve_all_intersections_abort
@refuse_when_unavailable
class OBJECT_OT_ResolveAllIntersectionsAbort(Operator):
    """Stop Resolve All Intersections. In the first step the shells stay as they
    were; in the second step the surfaces keep the state reached so far"""

    bl_idname = "object.resolve_all_intersections_abort"
    bl_label = "Abort"
    # The run in progress is not an undo step of its own, and neither is this.
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        busy = get_busy()
        return busy is not None and not busy["canceling"]

    def execute(self, context):
        request_abort()
        busy = get_busy()
        if busy is not None:
            # The button grays out at once; the run is told at its next tick.
            set_busy({**busy, "canceling": True})
            _redraw(context)
        return {"FINISHED"}


classes = (OBJECT_OT_ResolveAllIntersections, OBJECT_OT_ResolveAllIntersectionsAbort)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    unregister_classes(classes)
    clear_last_report()
