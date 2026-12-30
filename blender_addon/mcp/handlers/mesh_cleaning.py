# License: GPL-3.0-or-later
"""Mesh cleaning and mesh utility handlers (scan, repair, triangulate).

These wrap the Mesh Cleaning operators of the Mesh Repair panel.

Selection-based tools take explicit ``object_names``, since an MCP caller cannot see the selection.
Every named object must be selectable in the active view layer, or the whole call fails.
``triangulate_degenerate_faces`` takes no list, because its operator has no scope property.

The three repairs that change the vertex count require ``acknowledge=True``, like the panel's dialog.
``scan_meshes`` reports what each object would invalidate under ``dependents``.
"""

import array
import contextlib
import functools
from typing import Optional

import bpy  # pyright: ignore
from ...core.op_reports import hearing
from ...core.selection import mode as context_mode, set_mode
from ...core.stepped import Job, drain

from ...mesh_ops.cleaning_ops import (
    MemberLookup,
    get_scan_report,
    mesh_users,
    surface_defect_steps,
    vertex_count_dependents,
)
from ..decorators import (
    MCPError,
    ValidationError,
    mcp_handler,
)
from ..deferred import Press
from ..undo_steps import mark_written
from ...core.edit_modes import objects_sharing_mode, reenter_mode
from ...core.utils import objects_by_name
from ...core.uuid_registry import object_index


def _resolve_meshes(object_names: list[str]) -> list:
    """Return the named mesh objects, raising on anything unusable.

    Resolved up front and as a whole, so a typo in the third name cannot leave
    the first two already repaired.

    A name given more than once is one object, taken once, in the order of
    its first mention. The operators underneath act on the selection, where
    an object is selected or not, so a repeat changes nothing they do, and
    keeping it would report that object twice: a scan would list its report
    twice and add its errors and notes to the totals twice, and a repair
    would count it twice among the objects it ran on.
    """
    if not object_names:
        raise ValidationError("object_names must name at least one mesh object")

    objects, missing, wrong_type = [], [], []
    by_name = objects_by_name()
    for name in dict.fromkeys(object_names):
        obj = by_name.get(name)
        if obj is None:
            missing.append(name)
        elif obj.type != "MESH" or obj.data is None:
            wrong_type.append(f"{name} ({obj.type})")
        else:
            objects.append(obj)

    if missing:
        raise ValidationError(f"No such object(s): {', '.join(repr(n) for n in missing)}")
    if wrong_type:
        raise ValidationError(
            f"Not mesh object(s): {', '.join(wrong_type)}. Mesh cleaning "
            "applies to MESH objects only."
        )
    return objects


def _refuse_scene_job(*tools: str) -> None:
    """Refuse while a bake, a capture, an encode, Render Animation or a Resolve
    run reads or moves the scene's meshes across timer ticks. The cleaning and
    Resolve operators' polls fail then, which bpy.ops would report only as an
    incorrect context."""
    from ...mesh_ops.cleaning_ops import mesh_edit_refusal

    reason = mesh_edit_refusal(*tools)
    if reason:
        raise MCPError(reason)


@contextlib.contextmanager
def _selected_exactly(objects, *tools: str):
    """Select exactly *objects* for the duration, then restore.

    The cleaning operators read ``context.selected_objects``, and their poll
    additionally requires Object Mode, so both are established here.

    The selection is verified rather than assumed. ``Object.select_set(True)``
    is a no-op on an object the view layer marks unselectable, which covers
    one hidden in the viewport, one hidden by its collection, and one carrying
    Disable Selection. The operators would then run over a shorter list than
    the caller named, and the result would describe a mesh nothing touched, so
    the flag is read back and the whole call is refused before any mesh is
    edited. Reading the flag back rather than testing the settings that
    produce it keeps this in step with whichever combination of those settings
    the view layer counts as unselectable.

    Everything the block changes is put back: the selection, the active
    object, and the mode. The restore is tolerant of an object that no longer
    resolves (a repair can leave the datablock intact but the pointer stale),
    and it runs while an error is propagating, so raising there would replace
    the reason the call failed.
    """
    _refuse_scene_job(*tools)
    view_layer = bpy.context.view_layer

    # Settle the view layer before reading anything off it. Both the membership
    # list below and the selection flag further down live on a base, and a base
    # is built for an object when the view layer resyncs, so an object linked
    # into a collection earlier in this same tick is absent from
    # ``view_layer.objects`` and reads as unselected however reachable and
    # selectable it is. Without this both checks refuse an object that is
    # perfectly usable, which is the opposite of the failure they exist to
    # catch, and a caller that creates a mesh and cleans it in one script meets
    # it every time.
    view_layer.update()

    # Resolved before anything is touched, so this refusal leaves the scene
    # exactly as it was found.
    unreachable = [o.name for o in objects if o.name not in view_layer.objects]
    if unreachable:
        raise ValidationError(
            f"Object(s) not in the active view layer: {', '.join(unreachable)}. "
            "Mesh cleaning can only reach objects the current scene shows."
        )

    saved_active = view_layer.objects.active
    saved_mode = saved_active.mode if saved_active is not None else "OBJECT"
    # Leaving the mode takes every object that shares it out of it, so every
    # one goes back, not only the active object.
    sharing = (objects_sharing_mode(saved_active)
               if saved_mode != "OBJECT" else [])
    if context_mode(bpy.context) != "OBJECT":
        try:
            set_mode(mode="OBJECT")
        except RuntimeError as exc:
            raise MCPError(f"Could not leave the current mode: {exc}") from exc

    saved = []
    for obj in view_layer.objects:
        try:
            saved.append((obj, obj.select_get()))
        except RuntimeError:
            pass

    try:
        for obj, _ in saved:
            with contextlib.suppress(RuntimeError):
                obj.select_set(False)
        for obj in objects:
            with contextlib.suppress(RuntimeError):
                obj.select_set(True)

        refused = []
        for obj in objects:
            selected = False
            with contextlib.suppress(RuntimeError, ReferenceError):
                selected = obj.select_get()
            if not selected:
                refused.append(obj.name)
        if refused:
            raise ValidationError(
                "Object(s) not selectable in the active view layer: "
                f"{', '.join(refused)}. An object hidden in the viewport, "
                "hidden by its collection, or carrying Disable Selection "
                "cannot be selected, and these tools drive operators that "
                "read the selection, so such an object would be skipped and "
                "the result would not describe it. Make it visible and "
                "selectable, then call again."
            )

        with contextlib.suppress(RuntimeError, ReferenceError):
            view_layer.objects.active = objects[0]
        yield
    finally:
        for obj, was_selected in saved:
            with contextlib.suppress(RuntimeError, ReferenceError):
                obj.select_set(was_selected)
        with contextlib.suppress(RuntimeError, ReferenceError):
            view_layer.objects.active = saved_active
        if saved_mode != "OBJECT":
            with contextlib.suppress(RuntimeError, ReferenceError):
                reenter_mode(sharing, saved_mode)


def _counts_steps(objects):
    """Element counts: the quantities a repair that adds or removes geometry moves."""
    yield
    return {
        obj.name: {
            "vertices": len(obj.data.vertices),
            "polygons": len(obj.data.polygons),
        }
        for obj in objects
    }


def _winding_steps(objects):
    """Inconsistently wound edges and the faces' corner order.

    ``recalc_face_normals`` reorders each face's loops and leaves both element
    counts alone, so the count of manifold edges whose two faces traverse them
    in the same direction is reported. A surface wound consistently inward has
    none and is still turned outward, so the corner order is compared too
    (a ``_`` field: it marks a mesh changed and is not reported).
    """
    measured = {}
    for obj in objects:
        found = yield from surface_defect_steps(obj.data)
        corners = array.array("i", bytes(4 * len(obj.data.loops)))
        obj.data.loops.foreach_get("vertex_index", corners)
        measured[obj.name] = {"bad_winding": found["bad_winding"],
                              "_corners": corners.tobytes()}
    return measured


def _dependents(objects) -> dict[str, list[str]]:
    """Per object, what a vertex-count change on *objects* would invalidate.

    An object sharing a mesh with a named one changes with it, so it is
    listed too.
    """
    members = MemberLookup()
    return {
        user.name: vertex_count_dependents(user, members)
        for obj in objects
        for user in mesh_users(obj)
    }


def _apply(op, objects, *, verb: str, measure=_counts_steps, **kwargs) -> dict:
    """Run one repair operator over *objects* and report what moved.

    *measure* names, as steps run with the operator's, the quantities this
    repair is able to move and reads them per object; an object where any of them differs across the call lands in
    ``changed``, carrying every measured quantity as a ``<name>_before`` /
    ``<name>_after`` pair. It is measured here rather than read out of the
    operator's status report, which bpy.ops does not hand back to a caller. A
    repair that rewrites a mesh in place moves no element count, so it passes
    the quantity it does move and the report follows.

    Both readings are taken inside the selection block, which is where the
    switch to Object Mode happens. While an object is in Edit Mode its mesh
    datablock does not carry the pending edits, since the BMesh is written
    back when the mode is left, so a reading taken outside the block would be
    the pre-edit mesh on one side and the written-back mesh on the other and
    the difference between the two would land in the report as a change this
    repair made.
    """
    before: dict = {}
    after: dict = {}

    def read(into):
        into.update((yield from measure(objects)))

    with _selected_exactly(objects):
        try:
            status = yield Press(
                op, before=functools.partial(read, before),
                after=functools.partial(read, after), **kwargs)
        except RuntimeError:
            # An ERROR report raises even when the operator repaired: the
            # repair is there to take back, so the call leaves its step.
            now = drain(measure(objects))
            if any(now[name][key] != value
                   for name, fields in before.items() for key, value in fields.items()):
                from ..undo_steps import mark_written

                mark_written()
            raise
        if "FINISHED" not in status:
            # Nothing was done, so nothing moved.
            after = before

    changed = []
    for name, fields in before.items():
        if all(after[name][key] == value for key, value in fields.items()):
            continue
        entry = {"object_name": name}
        for key, value in fields.items():
            if key.startswith("_"):
                continue
            entry[f"{key}_before"] = value
            entry[f"{key}_after"] = after[name][key]
        changed.append(entry)

    # Reported as ``operator_status``, never ``status``: mcp_handler treats a
    # returned dict that already carries a ``status`` key as a fully formed
    # response and passes it through untouched, so naming this one ``status``
    # would replace the envelope's "success" with the operator's return set and
    # leave every caller unable to tell a success from a failure.
    if not changed:
        return {
            "message": f"Nothing to repair on {len(objects)} mesh object(s).",
            "changed": [],
            "changed_count": 0,
            "operator_status": sorted(status),
        }
    return {
        "message": (
            f"{verb} on {len(changed)} of {len(objects)} mesh object(s). "
            "Run Transfer again before the next simulation."
        ),
        "changed": changed,
        "changed_count": len(changed),
        "operator_status": sorted(status),
    }


def _apply_count_changing(op, objects, *, verb: str, **kwargs) -> dict:
    """Run a count-changing repair and report which caches it deleted.

    ``clear_stale_caches`` decides whether the invalidated caches go with the
    repair, and a caller has no other view of what it took. So the dependents
    are read on both sides of the call and the ones that are gone afterward
    come back as ``cleared_caches``, in the same wording the refusal message
    and ``scan_meshes`` use. A pin group is never among them: a count change
    can shift its membership, and nothing here deletes one.

    ``vertex_count_dependents`` reads the modifier stack, the capture cache on
    disk, and the group's pin list, never the mesh datablock, so unlike the
    element counts in ``_apply`` these two readings do not have to be taken
    inside the selection block to agree with each other.
    """
    before = _dependents(objects)
    result = yield from _apply(op, objects, verb=verb, **kwargs)
    after = _dependents(objects)
    result["cleared_caches"] = [
        f"{name}: {dep}"
        for name, deps in before.items()
        for dep in deps
        if dep not in after[name]
    ]
    return result


def _require_acknowledgement(objects, acknowledge: bool) -> None:
    """Refuse a vertex-count change until the caller has accepted the cost."""
    if acknowledge:
        return
    dependents = []
    for name, deps in _dependents(objects).items():
        dependents += [f"{name}: {dep}" for dep in deps]
    detail = (
        f" It would invalidate: {'; '.join(dependents)}."
        if dependents
        else " No capture cache, display cache, or pin is affected."
    )
    raise ValidationError(
        "This repair changes the vertex count, so it needs "
        f"acknowledge=true.{detail}"
    )


def _compact(report: dict) -> dict:
    """Strip the per-vertex index lists from a scan report.

    ``scan_object`` carries the full offending index list for the panel's
    select-vertices buttons, which on a dense mesh is far larger than the rest
    of the payload combined. The counts and the eight-index previews are what
    a caller acts on.
    """
    defects = {}
    for key, defect in report["defects"].items():
        defects[key] = {k: v for k, v in defect.items() if k != "verts"}
    return {**report, "defects": defects}


# [feature] tool:scan_meshes
@mcp_handler
def scan_meshes(
    object_names: list[str],
    merge_threshold: float = 1e-4,
    area_eps: float = 0.0,
):
    """Scan meshes for geometry the solver rejects, without modifying the scene.

    Only the panel's in-memory scan report for each named object is replaced.

    Each report splits findings into errors and notes.
    Errors are near-coincident, isolated and hanging vertices, duplicate and degenerate faces, linked duplicates, and inconsistent winding.
    Notes are boundary edges, non-manifold edges and re-splittable quads; they are normal for cloth.
    ``dependents`` lists what a vertex-count change would invalidate.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while a Run awaits the server, since its start puts every shape back.
    Takes about ten seconds for a million-vertex mesh; the interface keeps running meanwhile.
    Pressing Esc there, or cancelling this call, stops it with no report kept.

    Args:
        object_names: Mesh objects to scan; a repeated name is scanned once
        merge_threshold: Vertices closer than this (local units) count as
            near-coincident. Matches Blender's Merge by Distance default.
            Refused when wider than a mesh's vertex spacing. That means over
            64 neighbors per vertex on average. Under 129 vertices, it means
            over half of the other vertices.
        area_eps: Faces at or below this area (local units squared) count as
            degenerate. Zero reports only exactly zero-area faces
    """
    objects = _resolve_meshes(object_names)

    # The scan adds, removes and renames no object, so its lookups of group
    # members share one walk of the file.
    with _selected_exactly(objects):
        try:
            status = yield Press(
                bpy.ops.object.scan_mesh_defects,
                inline=object_index,
                merge_threshold=merge_threshold,
                area_eps=area_eps,
            )
        except RuntimeError as exc:
            # The scan refuses a merge_threshold wider than a mesh's vertex
            # spacing with an ERROR report, which bpy.ops raises.
            raise MCPError(f"Scan refused: {exc}") from exc
    if "FINISHED" not in status:
        raise MCPError(f"The scan did not run ({', '.join(sorted(status))})")

    reports, n_errors, n_notes = [], 0, 0
    unscanned = []
    for obj in objects:
        report = get_scan_report(obj.name, obj)
        if report is None:
            unscanned.append(obj.name)
            continue
        reports.append(_compact(report))
        n_errors += report["n_errors"]
        n_notes += report["n_notes"]

    # The operator writes one report per selected mesh and _selected_exactly
    # has already established that every named object is selected, so a
    # missing report means the scan did not reach that object. Reporting the
    # rest as a success would present a mesh nobody looked at as clean.
    if unscanned:
        raise MCPError(
            f"No scan report for: {', '.join(unscanned)}. The scan writes one "
            f"report per selected mesh and {len(reports)} of {len(objects)} "
            "named object(s) produced one, so this call cannot say whether "
            "the rest are clean."
        )

    dirty = [r["object"] for r in reports if r["n_errors"]]
    return {
        "message": (
            f"Scanned {len(reports)} mesh object(s): "
            + (
                f"{len(dirty)} need attention ({n_errors} error(s), "
                f"{n_notes} note(s))"
                if dirty
                else f"no defects found ({n_notes} note(s))"
            )
        ),
        "reports": reports,
        "objects_needing_attention": dirty,
        "total_errors": n_errors,
        "total_notes": n_notes,
    }


# [feature] tool:merge_by_distance
@mcp_handler
def merge_by_distance(
    object_names: list[str],
    merge_threshold: float = 1e-4,
    acknowledge: bool = False,
    clear_stale_caches: bool = True,
):
    """Weld near-coincident vertices. Changes the vertex count.

    A tiny gap between vertices ruins the conditioning of the solver's fp32 Newton matrix.

    Refused if it would renumber a mesh holding vertex keyframes (pin keyframes).
    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while a Run awaits the server, since its start puts every shape back.
    Holds Blender until done: about ten seconds for a million-vertex mesh.

    Args:
        object_names: Mesh objects to repair
        merge_threshold: Weld vertices closer together than this, local units
        acknowledge: Must be true. Confirms the vertex-count change and the
            invalidated caches, listed by scan_meshes as dependents
        clear_stale_caches: Delete the invalidated capture and display caches,
            reported as cleared_caches. True by default, like the panel's
            dialog. If false, the viewport overlay reads old-sized data until
            Transfer
    """
    objects = _resolve_meshes(object_names)
    _require_acknowledgement(objects, acknowledge)
    return (yield from _apply_count_changing(
        bpy.ops.object.merge_by_distance,
        objects,
        verb="Merged vertices",
        merge_threshold=merge_threshold,
        acknowledge=True,
        clear_stale_caches=clear_stale_caches,
    ))


# [feature] tool:remove_loose_vertices
@mcp_handler
def remove_loose_vertices(
    object_names: list[str],
    acknowledge: bool = False,
    clear_stale_caches: bool = True,
):
    """Delete vertices that belong to no face. Changes the vertex count.

    Pinned vertices of a Shell are never removed.
    A Solid is rebuilt from its faces, so a pin does not keep a faceless vertex.
    A Rod edge mesh has no faces, so only its vertices on no edge are deleted.

    Refused if it would renumber a mesh holding vertex keyframes (pin keyframes).
    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while a Run awaits the server, since its start puts every shape back.
    Holds Blender until done: about ten seconds for a million-vertex mesh.

    Args:
        object_names: Mesh objects to repair
        acknowledge: Must be true. Confirms the vertex-count change and the
            invalidated caches, listed by scan_meshes as dependents
        clear_stale_caches: Delete the invalidated capture and display caches,
            reported as cleared_caches. True by default, like the panel's
            dialog. If false, the viewport overlay reads old-sized data until
            Transfer
    """
    objects = _resolve_meshes(object_names)
    _require_acknowledgement(objects, acknowledge)
    return (yield from _apply_count_changing(
        bpy.ops.object.remove_loose_vertices,
        objects,
        verb="Removed loose vertices",
        acknowledge=True,
        clear_stale_caches=clear_stale_caches,
    ))


# [feature] tool:dissolve_degenerate_faces
@mcp_handler
def dissolve_degenerate_faces(
    object_names: list[str],
    merge_threshold: float = 1e-4,
    acknowledge: bool = False,
    clear_stale_caches: bool = True,
):
    """Collapse zero-area and slivered faces. Changes the vertex count.

    A face with no area has no normal, which contact and bending need.

    Refused if it would renumber a mesh holding vertex keyframes (pin keyframes).
    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while a Run awaits the server, since its start puts every shape back.
    Holds Blender until done: about ten seconds for a million-vertex mesh.

    Args:
        object_names: Mesh objects to repair
        merge_threshold: Edges shorter than this (local units) are collapsed
        acknowledge: Must be true. Confirms the vertex-count change and the
            invalidated caches, listed by scan_meshes as dependents
        clear_stale_caches: Delete the invalidated capture and display caches,
            reported as cleared_caches. True by default, like the panel's
            dialog. If false, the viewport overlay reads old-sized data until
            Transfer
    """
    objects = _resolve_meshes(object_names)
    _require_acknowledgement(objects, acknowledge)
    return (yield from _apply_count_changing(
        bpy.ops.object.dissolve_degenerate,
        objects,
        verb="Dissolved degenerate faces",
        merge_threshold=merge_threshold,
        acknowledge=True,
        clear_stale_caches=clear_stale_caches,
    ))


# [feature] tool:delete_duplicate_faces
@mcp_handler
def delete_duplicate_faces(object_names: list[str]):
    """Delete faces that repeat an existing face's vertex set.

    Duplicates count contact and elasticity twice.
    The vertex count is unchanged, so no cache is invalidated.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while a Run awaits the server, since its start puts every shape back.
    Holds Blender until done: about ten seconds for a million-vertex mesh.

    Args:
        object_names: Mesh objects to repair
    """
    objects = _resolve_meshes(object_names)
    return (yield from _apply(
        bpy.ops.object.delete_duplicate_faces,
        objects,
        verb="Deleted duplicate faces",
    ))


# [feature] tool:triangulate_for_solver
@mcp_handler
def triangulate_for_solver(object_names: list[str]):
    """Triangulate n-gons and quads with a single diagonal per face.

    The vertex count is unchanged, so no cache is invalidated.
    Transfer triangulates on its own; use this to fix the diagonals visibly.
    Where symmetry matters under bending, prefer symmetric_triangulate.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while a Run awaits the server, since its start puts every shape back.
    Holds Blender until done: about ten seconds for a million-vertex mesh.

    Args:
        object_names: Mesh objects to triangulate
    """
    objects = _resolve_meshes(object_names)
    return (yield from _apply(
        bpy.ops.object.triangulate_for_solver,
        objects,
        verb="Triangulated",
    ))


# [feature] tool:recalculate_normals_outside
@mcp_handler
def recalculate_normals_outside(object_names: list[str]):
    """Make face winding consistent and outward.

    The contact and inflate terms read face normals.
    The vertex count is unchanged, so no cache is invalidated.
    The result reports ``bad_winding_before`` and ``bad_winding_after`` edge counts.
    Both are 0 for a surface that was consistently inward and was turned outward.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while a Run awaits the server, since its start puts every shape back.
    Holds Blender until done: about ten seconds for a million-vertex mesh.

    Args:
        object_names: Mesh objects to repair
    """
    objects = _resolve_meshes(object_names)
    return (yield from _apply(
        bpy.ops.object.recalc_normals_outside,
        objects,
        verb="Recalculated normals",
        measure=_winding_steps,
    ))


# [feature] tool:symmetric_triangulate
@mcp_handler
def symmetric_triangulate(object_names: list[str]):
    """Triangulate by poking each face, keeping the mesh mirror-symmetric.

    It ADDS one center vertex per face, avoiding the lopsided drape of single diagonals.
    That invalidates a captured deformation and the display cache.
    It takes no acknowledgement and deletes nothing.
    The result reports vertex deltas; Transfer and Capture Deformation re-take stale caches.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while a Run awaits the server, since its start puts every shape back.
    Holds Blender until done: about ten seconds for a million-vertex mesh.

    Args:
        object_names: Mesh objects to triangulate
    """
    objects = _resolve_meshes(object_names)
    return (yield from _apply(
        bpy.ops.object.symmetric_triangulate,
        objects,
        verb="Symmetric-triangulated",
    ))


@contextlib.contextmanager
def _object_mode():
    """Leave Edit Mode for the duration, then restore the mode that was active.

    The degenerate-tessellation repair reads and writes the mesh datablock
    through bmesh, and that datablock does not carry an object's pending edits
    while it is in Edit Mode, so both the repair and the scans that measure it
    have to run from Object Mode. The restore runs while an error is
    propagating, so raising there would replace the reason the call failed.
    """
    _refuse_scene_job()
    view_layer = bpy.context.view_layer
    saved_active = view_layer.objects.active
    saved_mode = saved_active.mode if saved_active is not None else "OBJECT"
    sharing = (objects_sharing_mode(saved_active)
               if saved_mode != "OBJECT" else [])
    if context_mode(bpy.context) != "OBJECT":
        try:
            set_mode(mode="OBJECT")
        except RuntimeError as exc:
            raise MCPError(
                f"Could not leave the current mode: {exc}. This repair writes "
                "the mesh datablock, which Blender discards on leaving Edit "
                "Mode, so it only runs from Object Mode."
            ) from exc
    try:
        yield
    finally:
        if saved_mode != "OBJECT":
            with contextlib.suppress(RuntimeError, ReferenceError):
                reenter_mode(sharing, saved_mode)


def _rigid_report_result(report: dict) -> dict:
    """The Resolve Intersections report as the tool and the panel's Last run
    box give it: what the run did, not how the operator ended."""
    moved = [
        {"object_name": name, "distance": distance}
        for name, distance in sorted(report["moved"].items())
    ]
    left = report["remaining_pairs"]
    if not report["initial_pairs"]:
        message = "No overlapping objects found."
    elif left:
        message = (
            f"Moved {len(moved)} object(s); {len(left)} pair(s) still overlap "
            f"after {report['iterations']} pass(es)."
        )
    else:
        message = (
            f"Moved {len(moved)} object(s) in {report['iterations']} pass(es); "
            "no overlap is left. Run Transfer again before the next simulation."
        )
    return {
        "message": message,
        "object_count": report["objects"],
        "initial_pair_count": len(report["initial_pairs"]),
        "remaining_pairs": [list(pair) for pair in left],
        "iterations": report["iterations"],
        "clearance_scale": report["clearance_scale"],
        "moved": moved,
        "held": dict(sorted(report["held"].items())),
        "skipped": sorted(report["skipped"]),
    }


# [feature] tool:resolve_intersections
@mcp_handler
def resolve_intersections(
    object_names: Optional[list[str]] = None,
    max_iterations: int = 50,
    clearance: float = 1.0,
):
    """Push apart SOLID and PDRD objects that start out overlapping.

    Transfer refuses surfaces that start through each other.
    Objects move as rigid bodies, by the smallest motions that separate every overlapping pair.
    Only transforms are written, so meshes, pins and caches stay valid.
    Run Transfer again afterwards.

    Only included mesh objects of active SOLID and PDRD groups take part.
    Some are held in place and listed under ``held`` with the reason; they still push others.
    The reasons are:

    - ``pinned``: a pin of its group holds it.
    - ``driven``: its transform is animated, driven, constrained, or parented to such an object.
    - ``linked``: it is linked from another file.
    - ``unselected``: ``object_names`` was given without it.

    Open, non-manifold or inconsistently wound surfaces are listed under ``skipped``.
    ``scan_meshes`` reports those defects, and ``recalculate_normals_outside`` repairs winding.

    An object wholly inside another is not found.
    An object passing clean through another is only pushed correctly if the overlap is shallow.
    ``remaining_pairs`` names every pair still overlapping, including two held objects.

    Threaded links may lack room for the clearance.
    The run then restarts at half the clearance, down to single-precision limits.
    ``clearance_scale`` is the fraction of the setting used (1.0 when it fit).

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while frames are fetched or applied, or a simulation runs or starts.

    Args:
        object_names: The objects allowed to move; omit to let every free one move.
        max_iterations: Passes each run may spend (1 to 1000); each pass moves the objects once.
        clearance: Gap to leave between overlapping surfaces, beyond their contact offsets (0.1 to 10). It is in multiples of each object's contact gap. Surfaces closer than half of it count as overlapping.
    """
    from ...mesh_ops.intersection_ops import get_last_report

    if not 1 <= max_iterations <= 1000:
        raise ValidationError(
            f"max_iterations must be from 1 to 1000, got {max_iterations}")
    if clearance < 0.1:
        raise ValidationError(
            f"clearance must be at least 0.1 contact gaps, got {clearance}")
    _refuse_while_running()

    arguments = {"max_iterations": max_iterations, "clearance": clearance}
    with hearing() as said:
        if object_names is None:
            with _object_mode():
                status = yield Press(
                    bpy.ops.object.resolve_intersections,
                    selected_only=False, **arguments
                )
        else:
            with _selected_exactly(_resolve_meshes(object_names)):
                status = yield Press(
                    bpy.ops.object.resolve_intersections,
                    selected_only=True, **arguments
                )
    report = get_last_report()
    if report is None:
        raise MCPError(said.refusal(
            "Nothing to resolve",
            "Nothing to resolve: this needs two or more closed objects in "
            "active SOLID or PDRD groups, at least one of them free to move.",
        ))

    return {**_rigid_report_result(report), "operator_status": sorted(status)}


def _refuse_while_running():
    """Refuse while Resolve All Intersections runs in the background.

    The Mesh Repair panel's button runs it in a child process under a modal
    operator, and both entries are gated on that run: their operators' polls
    fail while it goes, which bpy.ops would report only as an incorrect
    context. The run is the panel's; its Abort button stops it.
    """
    from ...mesh_ops.intersection_ops import get_busy, resolve_start_refusal

    if get_busy() is not None:
        raise MCPError(
            "Resolve All Intersections is already running from the Mesh "
            "Repair panel, in the background; it ends on its own or on that "
            "panel's Abort button. Call again once it has ended."
        )
    reason = resolve_start_refusal()
    if reason:
        raise MCPError(reason)


def _all_report_result(report: dict) -> dict:
    """The Resolve All Intersections report as the tool and the panel's Last
    run box give it: what the run did, not how the operator ended."""
    rigid, shell = report["rigid"], report["shell"]
    result = {"warnings": list(report.get("warnings", ()))}
    parts = []
    if rigid is not None:
        left = rigid["remaining_pairs"]
        result["rigid"] = {
            "object_count": rigid["objects"],
            "initial_pair_count": len(rigid["initial_pairs"]),
            "remaining_pairs": [list(pair) for pair in left],
            "iterations": rigid["iterations"],
            "clearance_scale": rigid["clearance_scale"],
            "moved": [
                {"object_name": name, "distance": distance}
                for name, distance in sorted(rigid["moved"].items())
            ],
            "held": dict(sorted(rigid["held"].items())),
            "skipped": sorted(rigid["skipped"]),
        }
        if rigid["initial_pairs"]:
            parts.append(
                f"Rigid: moved {len(rigid['moved'])} object(s); "
                f"{len(left)} pair(s) still overlap."
            )
    if shell is not None:
        result["shell"] = {
            "object_count": shell["objects"],
            "collider_count": shell["colliders"],
            "initial_pair_count": shell["initial"],
            "remaining_pair_count": shell["remaining"],
            "resolved": bool(shell["converged"] and not shell["remaining"]),
            "moved": [
                {"object_name": name, "distance": distance}
                for name, distance in sorted(shell["moved"].items())
            ],
            "mean_move": shell["mean_move"],
            "held": dict(sorted(shell["held"].items())),
            "pinned_vertices": dict(sorted(shell["pinned"].items())),
            "skipped": sorted(shell["skipped"]),
            "held_pair_count": shell["held_pairs"],
            "seconds": shell["seconds"],
            "detail": shell["message"],
        }
        if not shell["initial"]:
            parts.append("No overlapping surfaces found among the shells.")
        elif result["shell"]["resolved"]:
            parts.append(
                f"Shells: opened {shell['initial']} overlapping pair(s), "
                f"moved {len(shell['moved'])} object(s). "
                "Run Transfer again before the next simulation."
            )
        else:
            parts.append(f"Shells not resolved: {shell['message']}")
    result["message"] = " ".join(parts) or "No overlapping objects found."
    return result


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_resolve_intersections_report
@mcp_handler
def get_resolve_intersections_report():
    """Read what the last Resolve Intersections and Resolve All Intersections
    runs did, as the Mesh Repair panel's Last run boxes show.

    Use it for a panel run, once get_modal_job_status shows it ended.
    Each entry has its tool's fields (``resolve_intersections`` or ``resolve_all_intersections``), without ``operator_status``.
    It is null when no run was made on this file, or the last press was refused.
    A Resolve All Intersections run drops the Resolve Intersections report, and opening a file drops both.
    An undo or redo step that puts back an object a run moved drops both.
    ``running`` is true during the panel's background run; reports are then from the run before.
    """
    from ...mesh_ops.intersection_ops import get_busy, get_last_report
    from ...mesh_ops.shell_intersection_ops import (
        get_last_report as get_last_all_report,
    )

    rigid_only = get_last_report()
    everything = get_last_all_report()
    return {
        "running": get_busy() is not None,
        "resolve_intersections": (
            None if rigid_only is None else _rigid_report_result(rigid_only)
        ),
        "resolve_all_intersections": (
            None if everything is None else _all_report_result(everything)
        ),
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_mesh_scan_reports
@mcp_handler
def get_mesh_scan_reports(object_names: list[str]):
    """Read the Mesh Repair panel's stored scan reports without scanning.

    Nothing changes.
    Reports live in memory only.
    One is dropped when the object is deleted or replaced, or its vertex or face count changes.
    Moving vertices keeps it, so run scan_meshes again after such an edit.

    `reports` holds each held report, as scan_meshes returns it.
    `unscanned` names objects with none.

    Args:
        object_names: Mesh objects to read; a repeated name is read once
    """
    objects = _resolve_meshes(object_names)
    reports, unscanned = [], []
    for obj in objects:
        report = get_scan_report(obj.name, obj)
        if report is None:
            unscanned.append(obj.name)
        else:
            reports.append(_compact(report))
    return {
        "reports": reports,
        "unscanned": unscanned,
        "objects_needing_attention": [r["object"] for r in reports if r["n_errors"]],
        "total_errors": sum(r["n_errors"] for r in reports),
        "total_notes": sum(r["n_notes"] for r in reports),
    }


# The name implies no hint, and this one rewrites the artist's cloth geometry
# (one undo takes it back, which a client cannot know), so it says so.
# [feature] tool:resolve_all_intersections
@mcp_handler(annotations={"destructiveHint": True})
def resolve_all_intersections(
    object_names: Optional[list[str]] = None,
    max_iterations: int = 50,
    clearance: float = 1.0,
):
    """Open every overlap in the scene, SHELL cloth included.

    Transfer refuses surfaces that cross or are closer than their contact offsets.
    This first runs ``resolve_intersections`` on SOLID and PDRD objects.
    It then deforms SHELL meshes until no triangle is within another's contact offsets, same mesh included.
    SOLID, PDRD and STATIC objects are held meanwhile.
    Run Transfer again afterwards.

    It EDITS THE VERTEX COORDINATES of moved SHELL meshes, and the rigid objects' transforms.
    One undo reverts all of it.
    Vertex indices, vertex groups, pins and UVs stay valid.

    It holds Blender until done: seconds for a few thousand vertices, minutes for ten thousand.
    The Resolve All Intersections button runs in the background and can be canceled.
    While that run goes, this and resolve_intersections refuse.

    Held items are listed with the reason, and still push the cloth:

    - Vertices a pin of their group holds, counted per object in ``pinned_vertices``.
    - A SHELL object that is ``linked``, has ``shape keys`` or is ``shared mesh``
      (its mesh datablock has another user).
    - A SHELL object that is ``deformed`` at the starting frame by a modifier stack.
    - A SHELL object with a singular ``transform``.
    - With ``object_names`` given, every other object (``unselected``).

    A SHELL object with no triangles is listed under ``skipped``.

    A single tangle that cannot be cleared is left as it was, explained in ``shell.detail``.
    Separate or very large tangles keep what was cleared.
    Then ``shell.resolved`` is false and ``shell.remaining_pair_count`` counts the pairs left.
    Overlapping pairs of held triangles are counted in ``shell.held_pair_count``.
    Existing intersection allowances are ignored.

    ``rigid.clearance_scale`` is the fraction of the clearance the rigid step used.
    ``warnings`` holds the status bar warnings, else it is empty.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while frames are fetched or applied, or a simulation runs or starts.

    Args:
        object_names: The objects allowed to move; omit to let every free one move.
        max_iterations: Passes each run of the rigid step may spend (1 to 1000); each pass moves the objects once.
        clearance: Gap to leave between overlapping surfaces, beyond their contact offsets (0.1 to 10). It is in multiples of each object's contact gap. Surfaces closer than half of it count as overlapping.
    """
    from ...mesh_ops.shell_intersection_ops import (
        get_last_report,
        wrote_geometry,
    )

    if not 1 <= max_iterations <= 1000:
        raise ValidationError(
            f"max_iterations must be from 1 to 1000, got {max_iterations}")
    if clearance < 0.1:
        raise ValidationError(
            f"clearance must be at least 0.1 contact gaps, got {clearance}")
    _refuse_while_running()

    arguments = {"max_iterations": max_iterations, "clearance": clearance}
    try:
        with hearing() as said:
            if object_names is None:
                with _object_mode():
                    status = bpy.ops.object.resolve_all_intersections(
                        "EXEC_DEFAULT", selected_only=False, **arguments
                    )
            else:
                with _selected_exactly(_resolve_meshes(object_names)):
                    status = bpy.ops.object.resolve_all_intersections(
                        "EXEC_DEFAULT", selected_only=True, **arguments
                    )
    finally:
        # A run that moved the rigid objects and then could not read or
        # solve the shells keeps those moves.
        if wrote_geometry():
            mark_written()
    report = get_last_report()
    if report is None:
        raise MCPError(said.refusal(
            "Nothing to resolve",
            "Nothing to resolve: this needs a SHELL object that may deform, "
            "or two or more closed objects in active SOLID or PDRD groups, "
            "at least one of them free to move.",
        ))

    return {"operator_status": sorted(status), **_all_report_result(report)}


def _degenerate_offenders() -> list:
    """``[(object, scan)]`` for every mesh the degenerate-tessellation repair covers.

    Read through the operator's own scan, so this reports exactly the set the
    operator acts on: the included objects of every active object group except
    SAND, one entry per mesh datablock, each judged on its base cage.
    """
    from ...ui.geometry_cleanup_ops import _degenerate_tessellation_offenders

    return _degenerate_tessellation_offenders(bpy.context)


def _assigned_group_types() -> dict:
    """``{mesh datablock: [group object type]}`` over the repair's own scope.

    The repair covers every group type except SAND, while the encoder applies
    the conditioning test to a SHELL and a TetGen SOLID only, so the type is
    what tells a caller whether the mesh it just rewrote is one Transfer would
    have refused. The value is a list because a datablock can reach the scan
    through more than one active group: an object assigned twice, or two
    objects sharing a mesh.

    The record walk mirrors ``_degenerate_tessellation_offenders``, and this
    only labels the datablocks that scan returned, so a record the two walks
    read differently produces a missing label and never a wrong repair.
    """
    from ...core.uuid_registry import resolve_assigned
    from ...models.groups import iterate_object_groups

    types: dict = {}
    for group in iterate_object_groups(bpy.context.scene):
        if not group.active or group.object_type == "SAND":
            continue
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is None or obj.type != "MESH":
                continue
            types.setdefault(obj.data, set()).add(group.object_type)
    return {data: sorted(found) for data, found in types.items()}


# [feature] tool:triangulate_degenerate_faces
@mcp_handler
def triangulate_degenerate_faces():
    """Re-split only the faces whose tessellation leaves the solver no rest shape.

    This is the repair the Transfer refusal names.
    A quad or n-gon can split into a near-collinear triangle, which breaks the elastic Hessian.
    The test is rest-matrix conditioning against sqrt(float32 eps), not area.

    Only flagged faces with a measured sound replacement are split.
    The vertex count is unchanged, so no cache is invalidated.
    The face count grows by one per split quad, more for n-gons.

    There is no object argument.
    It covers included meshes of all active groups except SAND, STATIC included.
    Each mesh is judged on its BASE cage, once, under one object name.

    This differs from Transfer's set in both directions.
    Wider: Transfer applies this test only to SHELL and TetGen SOLID meshes.
    So STATIC, ROD, PDRD or fTetWild meshes that Transfer accepts may be rewritten; see ``group_object_types``.
    A solved STATIC group (soft constraints, deformation, static ops, unpin time, stitch) does need it.
    Narrower: Transfer judges the deformed starting pose.
    Corners collapsed by shape keys, armatures or other deformers are invisible here.

    The result gives, per object, faces cleared and faces gained.
    Unfixable faces stay as they are, under ``still_degenerate``.
    These are triangles, or faces with no area or a zero-length edge.
    Move the vertex, or use merge_by_distance or dissolve_degenerate_faces.
    The call is refused if nothing is flagged or repairable.
    Run Transfer again afterward.

    Refused during a bake, capture, encode, Render Animation or Resolve Intersections run.
    Also refused while a Run awaits the server, since its start puts every shape back.
    """
    if bpy.context.scene is None:
        raise MCPError("No active Blender scene")

    with _object_mode():
        before = _degenerate_offenders()
        if not before:
            raise MCPError(
                "Nothing to repair: no mesh assigned to an active object "
                "group tessellates into a triangle with no usable rest shape. "
                "This repair covers the included objects of every active "
                "group except SAND, so a mesh outside that set is never "
                "examined, and it judges the base cage, so a corner that a "
                "shape key, an armature or another deforming modifier moves "
                "onto the line between its neighbors is not visible to it. "
                "Transfer judges the starting frame's deform-evaluated pose, "
                "so a Transfer refusal standing against this result points at "
                "the deforming input, not at the base mesh: scan the shipped "
                "pose in Blender, or disable the deformer to see the corner "
                "the base cage carries."
            )

        repairable = sum(len(found["repairable_polygons"]) for _, found in before)
        if not repairable:
            detail = "; ".join(
                f"{obj.name}: {len(found['polygons'])} face(s), "
                f"{len(found['triangle_polygons'])} of them already triangles"
                for obj, found in before
            )
            raise MCPError(
                "No flagged face here can be repaired by triangulating, so "
                f"nothing was changed ({detail}). A face that is already a "
                "triangle is its own only triangulation, and one with no area "
                "or a zero-length boundary edge forces a degenerate triangle "
                "into every triangulation. Move the offending vertex, weld "
                "coincident vertices with merge_by_distance, or collapse the "
                "face with dissolve_degenerate_faces."
            )

        group_types = _assigned_group_types()
        polygons_before = {obj.data: len(obj.data.polygons) for obj, _ in before}
        rescan: list = []

        def read():
            from ...ui.geometry_cleanup_ops import (
                _degenerate_tessellation_offenders_steps,
            )

            rescan[:] = yield from _degenerate_tessellation_offenders_steps(
                bpy.context, Job(""))

        status = yield Press(
            bpy.ops.ssh.triangulate_degenerate_faces, after=read)
        polygons_after = {obj.data: len(obj.data.polygons) for obj, _ in before}
        # Keyed by DATABLOCK, as the scan itself is: two objects sharing a mesh
        # produce one entry, and which of their names it carries is not fixed,
        # so a lookup by name would read the repaired mesh as untouched.
        after = {obj.data: found for obj, found in (
            rescan if "FINISHED" in status else before)}

    objects, repaired_total, added_total, still = [], 0, 0, []
    for obj, found in before:
        found_after = after.get(obj.data)
        remaining = len(found_after["polygons"]) if found_after else 0
        flagged = len(found["polygons"])
        gained = polygons_after[obj.data] - polygons_before[obj.data]
        objects.append(
            {
                "object_name": obj.name,
                "group_object_types": group_types.get(obj.data, []),
                "faces_repaired": flagged - remaining,
                "degenerate_faces_before": flagged,
                "degenerate_faces_after": remaining,
                "degenerate_triangles_before": found["count"],
                "degenerate_triangles_after": (
                    found_after["count"] if found_after else 0
                ),
                "polygons_before": polygons_before[obj.data],
                "polygons_after": polygons_after[obj.data],
            }
        )
        repaired_total += flagged - remaining
        added_total += gained
        if remaining:
            still.append(
                {
                    "object_name": obj.name,
                    "degenerate_faces": remaining,
                    "already_triangles": len(found_after["triangle_polygons"]),
                }
            )

    # The scan taken before the call found a sound split for `repairable`
    # face(s), so every one of them is unflagged afterward. Reporting a run
    # that cleared none of them as a success would tell the caller the scene
    # transfers when it still does not.
    if repaired_total <= 0:
        if "FINISHED" in status:
            mark_written()
        names = [entry["object_name"] for entry in objects]
        listed = ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")
        raise MCPError(
            f"The repair returned {sorted(status)} and left all {repairable} "
            "face(s) that a sound triangulation exists for still flagged, so "
            f"the meshes are not repaired ({added_total} face(s) were added) "
            "and stand as the operator wrote them. Call scan_meshes on "
            f"{listed} to read what each object still carries under "
            "degenerate_tessellation. A sound split was measured for every "
            "one of those faces before the call, so the failure is in the "
            "repair run itself and finding it needs a person inspecting "
            "these meshes in Blender."
        )

    repaired_objects = [
        entry["object_name"] for entry in objects if entry["faces_repaired"]
    ]
    message = (
        f"Triangulated {repaired_total} face(s) on {len(repaired_objects)} of "
        f"{len(objects)} mesh(es), adding {added_total} face(s)."
    )
    if still:
        stuck = ", ".join(
            f"{entry['object_name']} ({entry['degenerate_faces']})" for entry in still
        )
        message += (
            f" Still degenerate: {stuck}. Transfer refuses until those are "
            "fixed too: move the offending vertex, weld coincident vertices "
            "with merge_by_distance, or collapse the face with "
            "dissolve_degenerate_faces."
        )
    else:
        message += " Run Transfer again."

    return {
        "message": message,
        "objects": objects,
        "faces_repaired": repaired_total,
        "faces_added": added_total,
        "objects_repaired": repaired_objects,
        "still_degenerate": still,
        # Reported as ``operator_status``, never ``status``: mcp_handler treats
        # a returned dict that already carries a ``status`` key as a fully
        # formed response and passes it through untouched.
        "operator_status": sorted(status),
    }
