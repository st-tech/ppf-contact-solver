# File: geometry_cleanup_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Operators that clean up mesh geometry the solver rejects at Transfer:
# removing stray (isolated, faceless) vertices from STATIC colliders, and
# triangulating the faces whose tessellation has no usable rest shape. Both are
# surfaced as a button under the Transfer error label; the second also opens a
# dialog on the failed Transfer, because that error costs the artist an upload
# and reads as a wall of text in the status bar.

import textwrap

import bmesh
import bpy  # pyright: ignore
from ..core.op_reports import told
from ..core.pin_keys import renumbering_refusal
from ..core.selection import mode as context_mode, set_mode
from ..i18n.text import english, iface_, join
from bpy.props import BoolProperty, StringProperty  # pyright: ignore

from ..core.availability import refuse_when_unavailable
from ..core.deferred import once
from ..core.client import communicator as com
from ..core.edit_modes import objects_sharing_mode, reenter_mode
from ..core import stepped
from ..core.stepped_op import SteppedOperator
from ..core.utils import (
    DegenerateTessellationError,
    degenerate_tessellation_steps,
    redraw_all_areas,
    triangulate_degenerate_faces,
    free_staged_meshes,
    write_staged_meshes,
    stage_or_write,
)
from ..mesh_ops.cleaning_ops import edit_mode_refusal, poll_mesh_edit


def _static_isolated_offenders_steps(context, job):
    """Map ``{object: [isolated vertex indices]}`` for active STATIC colliders,
    one object per mesh datablock, yielding between objects.

    Mirrors the encoder's STATIC isolated-vertex check
    (``encoder.mesh.detect_isolated_vertices``) so the button removes exactly
    the vertices that fail Transfer.
    """
    from ..core.encoder.mesh import detect_isolated_vertices
    from ..core.uuid_registry import object_index, resolve_assigned
    from ..models.groups import iterate_object_groups

    offenders = {}
    members = []
    # One walk of the file for every member: a lookup by UUID scans it, so
    # thousands of colliders made the scan grow with their square.
    with object_index():
        for group in iterate_object_groups(context.scene):
            if not group.active or group.object_type != "STATIC":
                continue
            for assigned in group.assigned_objects:
                if not assigned.included:
                    continue
                obj = resolve_assigned(assigned)
                if obj is None or obj.type != "MESH":
                    continue
                members.append(obj)
    for index, obj in enumerate(members):
        job.progress = 0.5 * index / len(members)
        isolated = detect_isolated_vertices(obj.data)
        if isolated:
            # By DATABLOCK: two colliders sharing one mesh would otherwise
            # be cleaned twice, the second time through indices read
            # before the first deletion renumbered the vertices, which
            # deletes face vertices, and counted twice in the report.
            offenders.setdefault(obj.data, (obj, isolated))
        yield
    return dict(offenders.values())


def _static_isolated_offenders(context):
    """:func:`_static_isolated_offenders_steps` in one call, for a script, an
    MCP tool and the scene's own checks."""
    return stepped.drain(_static_isolated_offenders_steps(context, stepped.Job("")))


def _delete_vertices(obj, indices, staged=None):
    """Delete the given vertex indices (and their incident loose edges).

    Operates on the object's mesh datablock via bmesh; faces are untouched
    (the indices are faceless by construction).
    """
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    n = len(bm.verts)
    to_del = [bm.verts[i] for i in indices if 0 <= i < n]
    if to_del:
        bmesh.ops.delete(bm, geom=to_del, context="VERTS")
    stage_or_write(me, bm, staged)
    return len(to_del)


class _LeavesObjectMode:
    """What a repair that rewrites a mesh datablock does with the artist's Edit
    Mode session: leave it, and put every object that shared it back on every
    way out of the run (done, refused, failed or canceled).

    The run is in slices, so this is a pair of calls around the steps rather
    than a ``with``. A run an undo or a file load has made stale touches no
    scene data on the way out.
    """

    def __init__(self):
        import bpy  # pyright: ignore

        active = bpy.context.view_layer.objects.active
        self.mode = active.mode if active is not None else "OBJECT"
        self.sharing = objects_sharing_mode(active) if self.mode != "OBJECT" else []

    def restore(self, job):
        if self.mode == "OBJECT" or job.stale:
            return
        import contextlib

        with contextlib.suppress(RuntimeError, ReferenceError):
            reenter_mode(self.sharing, self.mode)


def _clear_refusal(marker: str) -> None:
    """Take down the standing Transfer refusal a repair answers, once the
    repair finds nothing left to do: a run canceled after its last write
    leaves the refusal and its button up over a repaired scene. *marker* is
    what the panel draws that button from, so no other error is touched."""
    if marker in english(com.error).lower():
        com.set_error("")


# Credit: Added for heyitsmeniraj's report (GitHub issue #69).
# [node] action.remove_isolated_static_vertices
# [feature] op:ssh.remove_isolated_vertices
@refuse_when_unavailable
class MESH_OT_RemoveIsolatedVertices(SteppedOperator, bpy.types.Operator):
    """Remove stray vertices that belong to no face from the assigned STATIC
    collider meshes, so the scene can be transferred. Only vertices in no
    triangle are deleted (with their loose edges); faces are untouched."""

    bl_idname = "ssh.remove_isolated_vertices"
    bl_label = "Remove Isolated Vertices"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        # The button stays beside the Transfer error while a bake or a
        # capture reads the meshes across timer ticks.
        return poll_mesh_edit(cls)

    def steps(self, context, job):
        # The repair leaves Edit Mode to rewrite the mesh datablock; the
        # artist's Edit Mode session (every object of it) is put back, as
        # the tool of the same name does.
        mode = _LeavesObjectMode()
        try:
            return (yield from self._repair(context, job))
        finally:
            mode.restore(job)

    def _repair(self, context, job):
        # bmesh from_mesh/to_mesh read/write the mesh datablock, which is
        # stale while an object is in Edit Mode; leave it first.
        if context_mode(context) != "OBJECT":
            try:
                set_mode(mode="OBJECT")
            except RuntimeError:
                pass
        yield

        offenders = yield from _static_isolated_offenders_steps(context, job)
        if not offenders:
            _clear_refusal("isolated vert")
            # [feature] msg:MESH_OT_RemoveIsolatedVertices.no_isolated_vertices_found_on_static
            self.report(
                {"INFO"}, iface_("No isolated vertices found on STATIC colliders.")
            )
            return {"CANCELLED"}
        refusal = edit_mode_refusal(offenders) or renumbering_refusal(offenders)
        if refusal:
            told(self).report({"ERROR"}, refusal)
            return {"CANCELLED"}

        total = 0
        parts = []
        # Every mesh is prepared before any is written: one that fails, or a
        # canceled run, leaves them all as they were.
        staged: list = []
        try:
            for index, (obj, indices) in enumerate(offenders.items()):
                job.progress = 0.5 + 0.5 * index / len(offenders)
                removed = _delete_vertices(obj, indices, staged=staged)
                total += removed
                parts.append(f"{obj.name} ({removed})")
                yield
            job.wrote = True
            write_staged_meshes(staged)
        finally:
            free_staged_meshes(staged)

        com.set_error("")
        redraw_all_areas(context)
        # [feature] msg:MESH_OT_RemoveIsolatedVertices.removed_isolated_vertex_es_from_transfer
        self.report(
            {"INFO"},
            iface_(
                "Removed {count} isolated vertex(es) from {objects}. Transfer again."
            ).format(count=total, objects=", ".join(parts)),
        )
        return {"FINISHED"}


def _degenerate_tessellation_offenders_steps(context, job, share=(0.0, 1.0)):
    """``[(object, found)]`` for every assigned object whose tessellation has
    triangles with no usable rest shape, yielding between objects and inside
    each scan.

    Mirrors the encoder's gate in ``_build_obj_data`` exactly, SAND exemption
    included, so the button repairs precisely what fails Transfer. Scanning the
    whole scene rather than only the object the error named means one click
    clears the scene instead of one object per Transfer attempt.

    ``share`` is the part of the job's progress the scan covers.
    """
    from ..core.uuid_registry import object_index, resolve_assigned
    from ..models.groups import iterate_object_groups

    members = []
    # One walk of the file for every member, not one per object.
    with object_index():
        for group in iterate_object_groups(context.scene):
            if not group.active or group.object_type == "SAND":
                continue
            for assigned in group.assigned_objects:
                if not assigned.included:
                    continue
                obj = resolve_assigned(assigned)
                if obj is None or obj.type != "MESH":
                    continue
                members.append(obj)
    offenders = {}
    low, high = share
    for index, obj in enumerate(members):
        job.progress = low + (high - low) * index / len(members)
        found = yield from degenerate_tessellation_steps(obj)
        if found["count"]:
            # By DATABLOCK: an object in two active groups, and two objects
            # sharing one mesh, would otherwise be repaired twice, the
            # second time through stale pre-repair polygon indices, and
            # counted twice in the report.
            offenders[obj.data] = (obj, found)
        yield
    return list(offenders.values())


def _degenerate_tessellation_offenders(context):
    """:func:`_degenerate_tessellation_offenders_steps` in one call."""
    return stepped.drain(
        _degenerate_tessellation_offenders_steps(context, stepped.Job("")))


# [node] action.triangulate_degenerate_faces
# [feature] op:ssh.triangulate_degenerate_faces
@refuse_when_unavailable
class MESH_OT_TriangulateDegenerateFaces(SteppedOperator, bpy.types.Operator):
    """Triangulate only the faces whose tessellation leaves the solver no
    usable rest shape, so the scene can be transferred. Every other face keeps
    its shape: Blender splits a quad along the diagonal that puts three nearly
    collinear vertices in one triangle, and the other diagonal is sound."""

    bl_idname = "ssh.triangulate_degenerate_faces"
    bl_label = "Triangulate Faces"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return poll_mesh_edit(cls)

    def steps(self, context, job):
        # The repair leaves Edit Mode to rewrite the mesh datablock; the
        # artist's Edit Mode session (every object of it) is put back, as
        # the tool of the same name does.
        mode = _LeavesObjectMode()
        try:
            return (yield from self._repair(context, job))
        finally:
            mode.restore(job)

    def _repair(self, context, job):
        # bmesh from_mesh/to_mesh read and write the mesh datablock, which is
        # stale while an object is in Edit Mode; leave it first.
        if context_mode(context) != "OBJECT":
            try:
                set_mode(mode="OBJECT")
            except RuntimeError as exc:
                # bmesh writes the mesh datablock, which Blender discards on
                # leaving Edit Mode, so a repair applied from there is lost
                # and reported as done. Refuse instead.
                # [feature] msg:MESH_OT_TriangulateDegenerateFaces.switch_to_object_mode_before_repairing
                told(self).report(
                    {"ERROR"},
                    iface_(
                        "Switch to Object Mode before repairing: {error}"
                    ).format(error=str(exc)),
                )
                return {"CANCELLED"}
        yield

        offenders = yield from _degenerate_tessellation_offenders_steps(
            context, job, (0.0, 0.4))
        if not offenders:
            _clear_refusal("no usable rest shape")
            # [feature] msg:MESH_OT_TriangulateDegenerateFaces.no_degenerate_tessellation_found_on_the
            self.report(
                {"INFO"},
                iface_("No degenerate tessellation found on the assigned meshes."),
            )
            return {"CANCELLED"}
        refusal = edit_mode_refusal([obj for obj, _ in offenders])
        if refusal:
            told(self).report({"ERROR"}, refusal)
            return {"CANCELLED"}

        total = 0
        stuck = []
        parts = []
        # Every mesh is split before any is written: one that fails, or a
        # canceled run, leaves them all as they were.
        staged: list = []
        try:
            for index, (obj, found) in enumerate(offenders):
                job.progress = 0.4 + 0.3 * index / len(offenders)
                split, unrepairable = triangulate_degenerate_faces(
                    obj, found=found, staged=staged)
                total += split
                if split:
                    parts.append(f"{obj.name} ({split})")
                if unrepairable:
                    stuck.append(f"{obj.name} ({unrepairable})")
                yield
            if total:
                job.wrote = True
                write_staged_meshes(staged)
        finally:
            free_staged_meshes(staged)

        # Clear the standing refusal on the RESULT, not on the intent. A
        # partially repaired scene still refuses the Transfer, and the panel's
        # whole error block, repair row included, draws off `com.error`.
        remaining = yield from _degenerate_tessellation_offenders_steps(
            context, job, (0.7, 1.0))
        if total:
            redraw_all_areas(context)
        if remaining:
            obj, found = remaining[0]
            refusal = iface_(
                "Object '{name}' still tessellates into {count} "
                "triangle(s) with no usable rest shape, from face index "
                "{faces}."
            ).format(
                name=obj.name,
                count=found["count"],
                faces=", ".join(str(p) for p in found["polygons"][:8]),
            )
            if found["all_repairable_by_triangulation"]:
                refusal = join("", [refusal, iface_(
                    " Select the mesh in Edit Mode and run Face > Triangulate "
                    "Faces (Ctrl+T) before transferring."
                )])
            com.set_error(refusal)
        elif total:
            com.set_error("")

        if stuck:
            # Faces no split can rescue: one that is ALREADY a triangle, so it
            # is its own only triangulation, or a polygon of no area, or one
            # with a zero-length boundary edge, since every boundary edge
            # belongs to a triangle of every triangulation.
            self.report(
                {"WARNING"},
                iface_(
                    "Triangulated {count} face(s) on {objects}. {stuck} still "
                    "cannot be repaired this way: run Mesh > Merge > By "
                    "Distance to weld coincident vertices, or dissolve those "
                    "faces."
                ).format(
                    count=total,
                    objects=", ".join(parts),
                    stuck=", ".join(stuck),
                ) if total else iface_(
                    "{stuck} cannot be repaired by triangulating: a face that "
                    "is already a triangle has no other split, and one with no "
                    "area or a zero-length boundary edge has no sound split at "
                    "all. Move the offending vertex, weld coincident vertices "
                    "with Mesh > Merge > By Distance, or dissolve those faces."
                ).format(stuck=", ".join(stuck)),
            )
            return {"FINISHED"} if total else {"CANCELLED"}

        # [feature] msg:MESH_OT_TriangulateDegenerateFaces.triangulated_face_s_on_transfer_again
        self.report(
            {"INFO"},
            iface_(
                "Triangulated {count} face(s) on {objects}. Transfer again."
            ).format(count=total, objects=", ".join(parts)),
        )
        return {"FINISHED"}


# [node] none: the dialog of a refused Transfer; its repair is an action
# [feature] op:ssh.degenerate_tessellation_dialog
class SOLVER_OT_DegenerateTessellationDialog(bpy.types.Operator):
    """Report, in a dialog, that an object tessellates into triangles the
    solver has no usable rest shape for, and offer the repair."""

    bl_idname = "ssh.degenerate_tessellation_dialog"
    bl_label = "Cannot Transfer This Mesh"
    # INTERNAL keeps it out of the operator search: it is only ever opened by
    # the failing Transfer, and it carries the message as a property, so an
    # F3 invocation would draw an empty box.
    bl_options = {"INTERNAL"}

    # [feature] prop:SOLVER_OT_DegenerateTessellationDialog.message
    message: StringProperty(name="Message", default="")  # pyright: ignore
    # [feature] prop:SOLVER_OT_DegenerateTessellationDialog.repairable
    repairable: BoolProperty(default=True)  # pyright: ignore

    def invoke(self, context, event):
        # A props dialog attaches a modal handler for as long as it is open,
        # and Blender writes no auto-save while one is attached (issue #145).
        # This one is transient by construction: it ends when the user answers
        # it. Do NOT convert it into anything that stays up.
        return context.window_manager.invoke_props_dialog(self, width=560)

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        # `layout.label` draws a multi-line string on one line with the breaks
        # as glyphs, so wrap it here. The icon goes on the first line only, so
        # the rest reads as one paragraph rather than a list of alerts.
        lines = textwrap.wrap(self.message, width=88) or [self.message]
        for i, line in enumerate(lines):
            col.label(text=line, icon="ERROR" if i == 0 else "BLANK1")
        if self.repairable:
            layout.separator()
            row = layout.row()
            row.operator(
                MESH_OT_TriangulateDegenerateFaces.bl_idname,
                icon="MOD_TRIANGULATE",
            )

    def execute(self, context):
        return {"FINISHED"}


def wants_transfer_dialog(exc) -> bool:
    """Whether *exc* is an encode refusal the dialog can explain and repair.

    Split from :func:`popup_transfer_error` so the decision can be asserted
    without opening a modal dialog, which a test driver cannot answer.
    """
    return isinstance(exc, DegenerateTessellationError)


def popup_transfer_error(exc) -> bool:
    """Open the dialog when *exc* is the degenerate-tessellation refusal.

    Returns whether a dialog was scheduled, so a caller can tell an error it
    has explained from one it has only reported.

    The open is deferred through a timer rather than invoked inline: every
    caller is inside a staged modal tick, and opening a dialog from there runs
    a nested modal handler underneath the operator that is about to end.
    """
    if not wants_transfer_dialog(exc):
        return False

    message = str(exc)
    repairable = exc.repairable

    def _open():
        try:
            bpy.ops.ssh.degenerate_tessellation_dialog(
                "INVOKE_DEFAULT", message=message, repairable=repairable,
            )
        except RuntimeError:
            # No window to parent a dialog to (background Blender). The
            # message is already reported through the operator and the panel.
            pass
        return None

    once(_open)
    return True


classes = (
    MESH_OT_RemoveIsolatedVertices,
    MESH_OT_TriangulateDegenerateFaces,
    SOLVER_OT_DegenerateTessellationDialog,
)
