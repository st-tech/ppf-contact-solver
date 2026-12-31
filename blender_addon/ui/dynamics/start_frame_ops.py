# Start From This Frame: a piece of cloth starts the next solve in the shape a
# solved frame gave it, so a garment is dressed in the order of life: solve the
# shirt, start it from there, and put the waistcoat over it.
#
# Only the start moves. The piece stays cut from its Flat Pattern, which is
# read from the UV map, and keeps its group, seams, pins and settings. Its speed
# starts at zero, as every start does.
#
# The shape is the solver's own, read again from the solver. A fetched frame is
# not it: Post Snap closes the seams for the eye, which moves cloth through the
# cloth beside it. The first start is kept on the mesh (FIRST), so a cut or an
# undo takes it along, and it is written once: a later frame replaces the start
# and never the first one. The way each quad splits is kept with it
# (``numpy_mesh_utils.SPLIT``).
#
# Cloth that keeps folds rests as its cut lies, plus the angle each edge has been
# pressed to. The solver hands those angles out with the frame. They are kept on
# the mesh (``SOLVED_FOLDS``) and go to the next solve as a rest angle map does.

import uuid

import numpy as np

import bpy  # pyright: ignore
from bpy.props import IntProperty, StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ...core.angle_maps import interior_edges
from ...core.async_op import AsyncOperator
from ...core.stepped_op import history_moves
from ...core.availability import not_taken_up, refuse_when_unavailable
from ...core.client import communicator as com
from ...core.encoder import resolve_start_frame
from ...core.frame_mark import frame_mark, restore_mark
from ...core.numpy_mesh_utils import (
    FOLDS_NAME, SPLIT, clear_solved_folds, folds_names, loop_triangle_indices, quads_split_second, solved_folds,
    write_solved_folds,
)
from ...core.uuid_registry import get_object_by_uuid, get_object_uuid
from ...i18n.text import iface_
from ...mesh_ops import seam_ops, trim_ops
from ...mesh_ops.cleaning_ops import mesh_jobs_refusal
from ...models.groups import get_addon_data, iterate_active_object_groups
from .job_outcomes import START_FRAME, clear_outcome, record_canceled, report_outcome

# The mesh attribute that holds the first start. A leading dot keeps it out of
# the attribute lists.
FIRST = ".ppf_first_start"
# The mesh's custom property that names the frame it starts from.
FRAME = "ppf_start_frame"
_NOWHERE = -(2 ** 31)
# How far a body may be from where it stood, as a part of its contact gap.
_STILL = 0.25


# --------------------------------------------------------------------------
# The pieces
# --------------------------------------------------------------------------


def start_frame_of(obj):
    """The Blender frame *obj* starts from, or None at its first start."""
    if obj is None or obj.type != "MESH":
        return None
    if trim_ops.KEY in obj:
        return trim_ops.start_frame(obj)
    if FIRST not in obj.data.attributes:
        return None
    return int(obj.data.get(FRAME, 0))


def _placed(scene) -> dict:
    """``{uuid: (group, assigned)}`` of every object a solve takes."""
    return {a.uuid: (g, a) for g in iterate_active_object_groups(scene) for a in g.assigned_objects if a.uuid and a.included}


def chosen(context) -> list:
    """The selected pieces of cloth, the active one first."""
    from ...core.selection import active_object, selected_objects

    active = active_object(context)
    objects = [o for o in selected_objects(context) if o != active]
    if active is not None:
        objects.insert(0, active)
    return seam_ops.shells_among(context.scene, objects)


def sewn_together(scene, pieces) -> list:
    """*pieces* and all that is joined to them: cloth, and the trimmings that
    take part in the solve. A garment starts as one: a piece left at its first
    start would pull at the seam."""
    placed, near = _placed(scene), {}
    state = get_addon_data(scene).state
    for row in (*state.merge_pairs, *state.tacks):
        a, b = row.object_a_uuid, row.object_b_uuid
        near.setdefault(a, []).append(b)
        near.setdefault(b, []).append(a)
    trims = {get_object_uuid(obj): obj for obj in trim_ops.simulated(scene)}
    for uid, obj in trims.items():
        for cloth, _points in trim_ops.held(obj)["holds"]:
            near.setdefault(cloth, []).append(uid)
            near.setdefault(uid, []).append(cloth)
    found = [get_object_uuid(o) for o in pieces]
    for uid in found:
        for other in near.get(uid, ()):
            if other in found:
                continue
            if other in trims:
                if other not in placed:
                    raise ValueError(iface_(
                        "'{other}' is sewn to '{piece}' and takes no part in the solve. Put it back in its group first").format(
                            other=trims[other].name, piece=placed[uid][1].name if uid in placed else ""))
                found.append(other)
                continue
            if other not in placed or placed[other][0].object_type == "STATIC":
                continue
            if placed[other][0].object_type != "SHELL":
                raise ValueError(iface_(
                    "'{other}' is sewn to '{piece}' and is no cloth. Only cloth can start from a solved frame").format(
                        other=placed[other][1].name, piece=placed[uid][1].name if uid in placed else ""))
            found.append(other)
    return [obj for obj in map(get_object_by_uuid, found) if obj is not None]


def _refuse_edited(pieces) -> None:
    from ...core.linked_data import linked_data_refusal, shared_data_refusal

    edited = [o.name for o in pieces if o.mode == "EDIT"]
    if edited:
        raise ValueError(iface_("Leave Edit Mode of {names} first").format(names=", ".join(edited)))
    # Of a trimming the object moves, and its mesh may be shared.
    cloth = [o for o in pieces if trim_ops.KEY not in o]
    held = linked_data_refusal(cloth) or shared_data_refusal(cloth)
    if held:
        raise ValueError(held)


def _keeps_folds(group) -> tuple:
    """Whether the cloth of *group* may fold for good in a solve, as a keyed or
    painted Bend Plasticity does, and whether it does so for certain."""
    from ...models.material_maps import gate_open, keeps_folds

    may = keeps_folds(group) or gate_open(group, "bend-plasticity")
    return may, may and (keeps_folds(group) or group.bend_plasticity > 0.0)


def _bend_key(obj, group, assigned):
    """The shape key of *obj* its rest angle is read from, or None. The Basis is
    none: a new start is written into it."""
    if group.bend_rest_angle_source != "FROM_REFERENCE" or assigned.bend_ref_source != "SHAPE_KEY":
        return None
    keys = obj.data.shape_keys
    key = keys.key_blocks.get(assigned.bend_ref_shape_key) if keys is not None else None
    return None if key is None or key == keys.reference_key else key


def _refuse_piece(scene, obj, group, assigned) -> None:
    """ValueError when *obj* cannot start from a solved frame."""
    from ...core.encoder.mesh import pattern_configured
    from ...core.pc2 import modifiers_above_cache
    from ...core.utils import get_id_fcurves, shape_key_mix_animated

    if not pattern_configured(assigned):
        raise ValueError(iface_(
            "'{name}' has no Flat Pattern, so it would forget its cut. Press Flatten to Pattern first").format(name=obj.name))
    bend_key = _bend_key(obj, group, assigned)
    if group.bend_rest_angle_source == "FROM_GEOMETRY" or (
            group.bend_rest_angle_source == "FROM_REFERENCE" and assigned.bend_ref_source != "OBJECT" and bend_key is None):
        raise ValueError(iface_(
            "'{name}' bends back to the shape it starts in, and that would change. "
            "Set Rest Angle in the Material of '{group}' to Flat, or to From Reference Geometry "
            "with a shape key that holds the bend").format(name=obj.name, group=group.name))
    # The solver hands out the folds it has pressed, and not the stretch.
    if group.enable_plasticity:
        raise ValueError(iface_(
            "'{name}' keeps its stretch, and that would be lost. "
            "Turn off Plasticity in the Material of '{group}' to start without it").format(
                name=obj.name, group=group.name))
    if obj.data.users > 1:
        raise ValueError(iface_(
            "'{name}' shares its mesh with another object. Make it Single User first").format(name=obj.name))
    corners = np.empty(len(obj.data.polygons), dtype=np.int32)
    obj.data.polygons.foreach_get("loop_total", corners)
    if (corners > 4).any():
        raise ValueError(iface_(
            "'{name}' has faces of more than four corners, which split anew as they bend. "
            "Triangulate them, then transfer and run again").format(name=obj.name))
    keys = obj.data.shape_keys
    if keys is not None and (any(k not in (keys.reference_key, bend_key) for k in keys.key_blocks) or (
            bend_key is None and shape_key_mix_animated(obj))):
        raise ValueError(iface_("Remove the shape keys of '{name}' except Basis first").format(name=obj.name))
    if bend_key is not None and (bend_key.value != 0.0 or shape_key_mix_animated(obj) or not keys.use_relative or (
            obj.show_only_shape_key and obj.active_shape_key == bend_key)):
        raise ValueError(iface_(
            "The shape key '{key}' would bend the new start of '{name}' again. Set its Value to 0, without keyframes "
            "or drivers, with Relative on and Shape Key Lock off").format(key=bend_key.name, name=obj.name))
    above = modifiers_above_cache(obj)
    if above:
        raise ValueError(iface_("Apply or remove {modifiers} of '{name}' first: it would bend the new start again").format(
            modifiers=", ".join(above), name=obj.name))
    uid = get_object_uuid(obj)
    moved = any(p.object_uuid == uid and (len(p.operations) or p.has_captured_anim) for p in group.pin_vertex_groups)
    if moved or get_id_fcurves(obj.data):
        raise ValueError(iface_("A pin moves '{name}', and would move it a second time. Remove its motion first").format(
            name=obj.name))


# --------------------------------------------------------------------------
# What the solver has
# --------------------------------------------------------------------------


def start_frame_refusal() -> str:
    """Why no solved frame can be read now, or ""."""
    from ...mesh_ops.snap_ops import snap_refusal
    from ..solver import _panel_names_connected_project, frames_arriving_refusal, solver_cache_delete_refusal

    refusal = snap_refusal() or frames_arriving_refusal() or solver_cache_delete_refusal()
    if refusal:
        return refusal
    if not (com.is_connected() and com.is_server_running() and _panel_names_connected_project(bpy.context)):
        return iface_("Connect to the solver that has this solve first")
    return iface_(com.info.status.value) if com.busy() else ""


def solved_frame(scene, frame=None):
    """The solver's number of the Blender *frame*, the shown one if None; None
    where nothing is solved."""
    state = get_addon_data(scene).state
    n = (scene.frame_current if frame is None else int(frame)) - resolve_start_frame(state)
    return n if n > 0 and state.has_fetched_frame(n) else None


def _points(blob) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).reshape(-1, 3).astype(np.float64)


def _frame_file(n) -> str:
    return f"output/vert_{n}.bin"


def _placed_by(matrix, points) -> np.ndarray:
    m = np.array(matrix, dtype=np.float64).reshape(4, 4)
    return points @ m[:3, :3].T + m[:3, 3]


def _bodies(context, rows) -> dict:
    """``{uuid: (object, points, how far it may be off)}`` of the bodies of the
    solve *rows*, where the next solve starts them, in the solver's space."""
    from ...core.encoder.mesh import _shipped_local_verts
    from ...core.encoder.params import object_contact_lengths
    from ...core.pc2 import get_static_deform_cache
    from ...core.transform import world_matrix

    scene = context.scene
    state = get_addon_data(scene).state
    mark, out = frame_mark(scene), {}
    scene.frame_set(resolve_start_frame(state))
    try:
        for uid, (group, assigned) in _placed(scene).items():
            obj = get_object_by_uuid(uid)
            if group.object_type != "STATIC" or uid not in rows or obj is None or obj.type != "MESH":
                continue
            capture = get_static_deform_cache(obj)
            if capture is not None and len(capture):
                # The solve plays the capture, whatever the mesh is now. It is
                # kept in the solver's space.
                now = np.asarray(capture[0])
            else:
                local = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
                obj.data.vertices.foreach_get("co", local)
                local = _shipped_local_verts(obj, context, state, group, local.reshape(-1, 3))
                now = _placed_by(world_matrix(obj), np.asarray(local))
            out[uid] = obj, now, _STILL * object_contact_lengths(group, assigned)[0]
    finally:
        restore_mark(scene, mark)
    return out


def _moved(bodies, rows, points):
    """The first of *bodies* that is not where the solve had it, or None."""
    for uid, (obj, now, slack) in bodies.items():
        if len(rows[uid]) != len(now) or np.linalg.norm(points[rows[uid]] - now, axis=1).max() > slack:
            return obj
    return None


def _fitting(n, last, fits):
    """The frame nearest to *n* on one side of it where the bodies stand as they
    do now, or None. It is looked for toward the end of the solve and then
    toward its beginning. *fits* is a generator that asks the solver for one
    frame, so what is named has been looked at."""
    for end in (last, 1):
        if end == n or not (yield from fits(end)):
            continue
        off, on = n, end
        while abs(on - off) > 1:
            middle = (off + on) // 2
            if (yield from fits(middle)):
                on = middle
            else:
                off = middle
        return on
    return None


def _read_folds(context, pieces, rows, n):
    """How far the solves so far have folded each edge of *pieces* for good, as
    ``{uuid: (K, 2)}`` degrees: for the next solve, and as this one was given.
    A row is an edge of ``interior_edges``. A generator, as :func:`read_start`."""
    scene = context.scene
    placed, given = _placed(scene), get_addon_data(scene).state.get_transfer_edits()
    edges, out, asked = {}, {}, []
    for obj in pieces:
        uid = get_object_uuid(obj)
        edges[uid] = interior_edges(loop_triangle_indices(obj.data))[0]
        # What this solve was given is on the mesh, unless an undo took it off.
        sent, held = given[uid][2] if uid in given else "", folds_names(obj.data)
        if sent not in held:
            raise ValueError(iface_("'{name}' does not start as in this solve. Transfer and run again").format(name=obj.name))
        before = solved_folds(obj.data, edges[uid])[:, held.index(sent)] if sent else np.zeros(len(edges[uid]), np.float32)
        out[uid] = np.stack([before, before], axis=1)
        if _keeps_folds(placed[uid][0])[0]:
            asked.append(obj)
    if not asked:
        return out
    try:
        listed = np.frombuffer((yield "output/fold_edge.bin"), dtype=np.uint32).reshape(-1, 2).astype(np.int64)
    except FileNotFoundError:       # no cloth of this solve keeps folds
        listed = np.empty((0, 2), dtype=np.int64)
    angle = np.frombuffer((yield f"output/fold_{n}.bin"), dtype=np.float32) if len(listed) else np.empty(0, np.float32)
    if len(angle) != len(listed):
        raise ValueError(iface_("The solved frame did not arrive: {reason}").format(reason=f"fold_{n}.bin"))
    total = 1 + max(int(np.max(row)) for row in rows.values())
    key = listed.min(axis=1) * total + listed.max(axis=1)
    order = np.argsort(key)
    key, angle = key[order], angle[order]
    for obj in asked:
        uid = get_object_uuid(obj)
        own = np.sort(np.asarray(rows[uid], dtype=np.int64)[edges[uid]], axis=1)
        own = own[:, 0] * total + own[:, 1]
        at = np.searchsorted(key, own)
        found = at < len(key)
        found[found] = key[at[found]] == own[found]
        if len(own) and not found.any() and _keeps_folds(placed[uid][0])[1]:
            raise ValueError(iface_("'{name}' kept no folds in this solve. Transfer and run again").format(name=obj.name))
        # Past half a turn an angle goes on from the other side, as in the solver.
        out[uid][found, 0] = (out[uid][found, 1] + angle[at[found]] + 180.0) % 360.0 - 180.0
    return out


def _sent_place(state, obj) -> np.ndarray:
    """The matrix that placed *obj* in the solve, in the solver's space."""
    from ...core.transform import world_matrix

    sent = state.get_transfer_world().get(get_object_uuid(obj))
    return np.array(world_matrix(obj) if sent is None else sent, dtype=np.float64).reshape(4, 4)


def read_start(context, pieces, n):
    """``(points, folds)`` of *pieces* at the solver's frame *n*: ``{uuid:
    (N, 3)}`` local to each object, and :func:`_read_folds`. A generator: it
    yields the name of a file of the solver's session and is sent its bytes, or
    FileNotFoundError where the session has no such file."""
    from ...core.effect_runner import _decode_vertex_map_cbor

    state = get_addon_data(context.scene).state
    start = resolve_start_frame(state)
    rows = _decode_vertex_map_cbor((yield "map.pickle"))
    for obj in pieces:
        row = rows.get(get_object_uuid(obj))
        if row is None:
            raise ValueError(iface_("'{name}' was not in this solve. Leave it out of the selection").format(name=obj.name))
        if len(row) != len(obj.data.vertices):
            raise ValueError(iface_("'{name}' had {then} points in the solve and has {now} now. Transfer and run again").format(
                name=obj.name, then=len(row), now=len(obj.data.vertices)))
    bodies = _bodies(context, rows)
    points = _points((yield _frame_file(n)))
    moved = _moved(bodies, rows, points)
    if moved is not None:
        def fits(k):
            return _moved(bodies, rows, _points((yield _frame_file(k)))) is None

        there = yield from _fitting(n, max(state.convert_fetched_frames_to_list()), fits)
        if there is None:
            raise ValueError(iface_("'{body}' has moved since frame {frame}. Put it back, or transfer and run again").format(
                body=moved.name, frame=n + start))
        raise ValueError(iface_("'{body}' does not stand as at frame {frame}. Frame {there} fits").format(
            body=moved.name, frame=n + start, there=there + start))
    out = {}
    for obj in pieces:
        uid = get_object_uuid(obj)
        out[uid] = _placed_by(np.linalg.inv(_sent_place(state, obj)), points[rows[uid]])
    return out, (yield from _read_folds(context, [o for o in pieces if trim_ops.KEY not in o], rows, n))


# --------------------------------------------------------------------------
# The start
# --------------------------------------------------------------------------


def prepare(context, pieces, frame=None, finishing=False):
    """``(pieces, solver frame)`` for :func:`read_start`: *pieces* and all that
    is sewn to them. ValueError, naming what is in the way. *finishing*: the
    frame was read and is about to be written, by work already under way."""
    scene = context.scene
    if finishing:
        # The passes or a graph's actions that started this work wait for it,
        # so what refuses a new press between their steps does not refuse it.
        reason = seam_ops.linked_scene_reason(scene) or mesh_jobs_refusal()
        if reason:
            raise ValueError(reason)
    else:
        seam_ops._require_writable(scene)
    if not pieces:
        raise ValueError(iface_("Select the pieces of cloth first"))
    n = solved_frame(scene, frame)
    if n is None:
        raise ValueError(iface_("Nothing is solved at this frame. Go to a solved frame first"))
    pieces, placed = sewn_together(scene, pieces), _placed(scene)
    _refuse_edited(pieces)
    for obj in pieces:
        if get_object_uuid(obj) not in placed:
            raise ValueError(iface_("'{name}' was not in this solve. Leave it out of the selection").format(name=obj.name))
        if trim_ops.KEY not in obj:
            _refuse_piece(scene, obj, *placed[get_object_uuid(obj)])
        elif trim_ops.move_refusal(obj):
            raise ValueError(trim_ops.move_refusal(obj))
    return pieces, n


def _show_start(context) -> None:
    """Take the old frames off, as Transfer does, so the start is seen."""
    from ...core import start_marks
    from ...core.animation import clear_animation_data
    from .overlay import apply_object_overlays

    if context.screen and context.screen.is_animation_playing:
        bpy.ops.screen.animation_cancel(restore_frame=False)
    clear_animation_data(context)
    start_marks.clear()
    apply_object_overlays()


def start_from(context, points, frame, folds=None) -> None:
    """Start the pieces *points* ``{uuid: (N, 3)}`` there, with *folds*
    (:func:`_read_folds`), *frame* being the Blender frame it was. The first
    start is kept, once."""
    from ...core.transform import zup_to_yup
    from .bake_ops import _write_pose

    state = get_addon_data(context.scene).state
    sent = state.get_transfer_edits()
    objects = {uid: get_object_by_uuid(uid) for uid in points}
    to_world = np.linalg.inv(np.array(zup_to_yup(), dtype=np.float64))
    trims = [(obj, to_world @ _sent_place(state, obj), all(
        start_frame_of(get_object_by_uuid(cloth)) is None for cloth, _points in trim_ops.held(obj)["holds"]))
        for obj in objects.values() if trim_ops.KEY in obj]
    _show_start(context)
    for obj, place, known in trims:
        trim_ops.start_at(obj, points[get_object_uuid(obj)], place, frame, known)
    for uid, at in points.items():
        if trim_ops.KEY in objects[uid]:
            continue
        mesh = objects[uid].data
        if FIRST not in mesh.attributes:
            first = np.empty(3 * len(mesh.vertices), dtype=np.float32)
            mesh.vertices.foreach_get("co", first)
            split = quads_split_second(mesh)
            mesh.attributes.new(FIRST, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", first)
            # The triangles of the first solve are those of every later one.
            mesh.attributes.new(SPLIT, "BOOLEAN", "FACE").data.foreach_set("value", split)
        mesh[FRAME] = int(frame)
        if folds is None or not folds[uid].any():
            clear_solved_folds(mesh)
        else:
            write_solved_folds(mesh, interior_edges(loop_triangle_indices(mesh))[0], folds[uid])
            mesh[FOLDS_NAME] = f"{uuid.uuid4().hex[:12]} {sent[uid][2] if uid in sent else ''}"
        _write_pose(objects[uid], at.astype(np.float32))
    state.start_not_sent = True


def back_to_first(context, pieces) -> list:
    """Put *pieces*, and all that is sewn to them, back to their first start.
    Returns the pieces moved."""
    from .bake_ops import _write_pose

    scene = context.scene
    seam_ops._require_writable(scene)
    joined = sewn_together(scene, pieces)
    pieces = [o for o in joined if start_frame_of(o) is not None]
    if not pieces:
        raise ValueError(iface_("This cloth is at its first start"))
    for obj in joined:
        if trim_ops.KEY in obj and obj not in pieces and any(
                start_frame_of(get_object_by_uuid(uid)) is not None for uid, _points in trim_ops.held(obj)["holds"]):
            raise ValueError(iface_(
                "'{name}' was sewn on at a later start and has no first place. Turn its Simulate off first").format(name=obj.name))
        if trim_ops.KEY in obj and trim_ops.move_refusal(obj):
            raise ValueError(trim_ops.move_refusal(obj))
    _refuse_edited(pieces)
    _show_start(context)
    for obj in pieces:
        if trim_ops.KEY in obj:
            trim_ops.back_to_first(obj)
            continue
        kept = obj.data.attributes[FIRST]
        first = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
        kept.data.foreach_get("vector", first)
        obj.data.attributes.remove(kept)
        if SPLIT in obj.data.attributes:
            obj.data.attributes.remove(obj.data.attributes[SPLIT])
        if FRAME in obj.data:
            del obj.data[FRAME]
        clear_solved_folds(obj.data)
        _write_pose(obj, first.reshape(-1, 3))
    get_addon_data(scene).state.start_not_sent = True
    return pieces


# --------------------------------------------------------------------------
# The buttons
# --------------------------------------------------------------------------


# [node] action.start_from_frame
# [feature] op:object.start_from_frame
@refuse_when_unavailable
class OBJECT_OT_StartFromFrame(AsyncOperator):
    """Start the next solve from this frame, for the chosen cloth and all that is sewn to it. The cut stays, and the first start is kept"""

    bl_idname = "object.start_from_frame"
    bl_label = "Start From This Frame"
    bl_options = {"UNDO"}

    # The UUIDs of the pieces, for a caller that has no selection.
    # [feature] prop:OBJECT_OT_StartFromFrame.pieces
    pieces: StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_StartFromFrame.frame
    frame: IntProperty(options={"HIDDEN", "SKIP_SAVE"}, default=_NOWHERE)  # pyright: ignore

    timeout: float = 300.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, context):
        refusal = start_frame_refusal()
        if refusal:
            cls.poll_message_set(refusal)
        return not refusal

    def _plan(self, context, finishing=False):
        named = [get_object_by_uuid(uid) for uid in self.pieces.split(",") if uid]
        if None in named:
            raise ValueError(iface_("A piece was deleted meanwhile"))
        frame = None if self.frame == _NOWHERE else self.frame
        return prepare(context, named or chosen(context), frame, finishing)

    def execute(self, context):
        self._points = self._folds = None
        try:
            pieces, self._n = self._plan(context)
        except ValueError as exc:
            return seam_ops._fail(self, exc)
        self._scene = context.scene.session_uid
        self._session = com.session_id
        self._uids = [get_object_uuid(o) for o in pieces]
        # The selection may change while the frame is on its way.
        self.pieces = ",".join(self._uids)
        self.frame = self._n + resolve_start_frame(get_addon_data(context.scene).state)
        self._reading = read_start(context, pieces, self._n)
        self._history = history_moves()
        clear_outcome(START_FRAME)
        if not self._ask(next(self._reading)):
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def _ask(self, name) -> bool:
        # Held to tell this file from the one before it.
        self._before = com.data
        self._optional = name == "output/fold_edge.bin"
        return com.data_receive(f"{com.normalized_remote_root()}/session/{name}", iface_("Reading the solved frame..."))

    def is_complete(self) -> bool:
        if com.busy():
            return False
        # The interface runs between two files, and the reading holds the
        # scene's settings, groups and pieces: an undo or a redo frees them.
        if history_moves() != self._history:
            report_outcome(self, START_FRAME, "ERROR", iface_("An undo or redo was made while preparing; run it again"))
            return True
        missing = (com.error or "").startswith(("Server error: File not found", "File not found: "))
        if com.session_id != self._session or com.data is self._before and not (missing and self._optional):
            report_outcome(self, START_FRAME, "ERROR", iface_("The solved frame did not arrive: {reason}").format(
                reason=com.error or iface_("aborted or disconnected")))
            return True
        try:
            if self._ask(self._reading.throw(FileNotFoundError()) if com.data is self._before else self._reading.send(com.data)):
                return False
            report_outcome(self, START_FRAME, "ERROR", iface_(com.info.status.value))
        except StopIteration as end:
            self._points, self._folds = end.value
        except ValueError as exc:
            report_outcome(self, START_FRAME, "ERROR", str(exc))
        return True

    def on_complete(self, context):
        if self._points is None:
            return      # the refusal is told already
        try:
            # The interface ran while the frame was read.
            if context.scene.session_uid != self._scene:
                raise ValueError(iface_("The scene was switched meanwhile; press again"))
            pieces, n = self._plan(context, finishing=True)
            if n != self._n or [get_object_uuid(o) for o in pieces] != self._uids or any(
                    len(self._points[get_object_uuid(o)]) != len(o.data.vertices)
                    or trim_ops.KEY not in o and len(self._folds[get_object_uuid(o)]) != len(interior_edges(loop_triangle_indices(o.data))[0])
                    for o in pieces):
                raise ValueError(iface_("The cloth was changed meanwhile; press again"))
            start_from(context, self._points, self.frame, self._folds)
        except (ValueError, OSError) as exc:
            self._points = None
            report_outcome(self, START_FRAME, "ERROR", str(exc))
            return
        report_outcome(self, START_FRAME, "INFO", iface_("{count} pieces start from frame {frame}").format(
            count=len(self._points), frame=self.frame))

    def modal(self, context, event):
        ended = super().modal(context, event)
        # A refusal changed nothing, so it leaves no undo step.
        return {"CANCELLED"} if ended == {"FINISHED"} and self._points is None else ended

    def on_timeout(self, context):
        report_outcome(self, START_FRAME, "ERROR", iface_("Operation timed out"))

    def on_failure(self, context, message):
        report_outcome(self, START_FRAME, "ERROR", message)

    def cancel(self, context):
        record_canceled(START_FRAME)
        super().cancel(context)


# [node] action.back_to_first_start
# [feature] op:object.back_to_first_start
@refuse_when_unavailable
class OBJECT_OT_BackToFirstStart(Operator):
    """Put the chosen cloth, and all that is sewn to it, back to where it first started"""

    bl_idname = "object.back_to_first_start"
    bl_label = "Back to the First Start"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from ..solver import solver_cache_delete_refusal

        refusal = solver_cache_delete_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return seam_ops._poll(cls)

    def execute(self, context):
        try:
            back_to_first(context, chosen(context))
        except (ValueError, OSError) as exc:
            return seam_ops._fail(self, exc)
        # [feature] msg:OBJECT_OT_BackToFirstStart.back_to_the_first_start
        self.report({"INFO"}, iface_("Back to the First Start"))
        return {"FINISHED"}


classes = (OBJECT_OT_StartFromFrame, OBJECT_OT_BackToFirstStart)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    from .utils import unregister_classes

    # Ends a running modal first: Blender frees one of an unregistered class
    # without calling its cancel().
    unregister_classes(classes)
