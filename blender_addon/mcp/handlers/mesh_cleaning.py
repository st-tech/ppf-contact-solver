# License: GPL-3.0-or-later
"""Mesh cleaning and mesh utility handlers (scan, repair, triangulate).

These wrap the Mesh Cleaning operators of the Mesh Repair panel. Two shapes are
deliberate here.

Every tool driving a selection-based operator takes explicit ``object_names``
rather than reading the current selection. The operators underneath work on
the selection, which is the right affordance for an artist with the meshes
highlighted in the viewport, but an MCP caller has no view of what happens to
be selected and these edits are destructive. Naming the targets makes the call
self-describing and repeatable. Every named object has to be reachable and
selectable in the active view layer, and a call naming one that is not fails
whole rather than repairing the rest, so a result always describes every
object the caller asked about. ``triangulate_degenerate_faces`` is the one
tool with no object list at all: the operator it wraps reads the included
meshes of every active object group except SAND, and offers no property to
narrow that scope. That set is not the one Transfer refuses over, and it
differs in both directions, so the tool's own description states where.

The three repairs that change the vertex count require ``acknowledge=True``,
mirroring the confirmation dialog the panel raises. A vertex-count change
invalidates a captured deformation and the display cache, both of which have
to be re-taken, and can shift which vertices a pin group holds;
``scan_meshes`` reports exactly what each object would invalidate under
``dependents``, so the caller can look before it commits.
"""

import contextlib
from typing import Optional

import bpy  # pyright: ignore
from ...core.selection import mode as context_mode, set_mode

from ...mesh_ops.cleaning_ops import (
    MemberLookup,
    find_surface_defects,
    get_scan_report,
    mesh_users,
    vertex_count_dependents,
)
from ..decorators import (
    MCPError,
    ValidationError,
    mcp_handler,
)
from ..undo_steps import mark_written
from ...core.edit_modes import objects_sharing_mode, reenter_mode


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
    for name in dict.fromkeys(object_names):
        obj = bpy.data.objects.get(name)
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


def _refuse_scene_job() -> None:
    """Refuse while a bake, a capture, an encode, Render Animation or a Resolve
    run reads or moves the scene's meshes across timer ticks. The cleaning and
    Resolve operators' polls fail then, which bpy.ops would report only as an
    incorrect context."""
    from ...mesh_ops.cleaning_ops import mesh_edit_refusal

    reason = mesh_edit_refusal()
    if reason:
        raise MCPError(reason)


@contextlib.contextmanager
def _selected_exactly(objects):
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
    _refuse_scene_job()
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


def _counts(objects) -> dict[str, dict[str, int]]:
    """Element counts: the quantities a repair that adds or removes geometry moves."""
    return {
        obj.name: {
            "vertices": len(obj.data.vertices),
            "polygons": len(obj.data.polygons),
        }
        for obj in objects
    }


def _winding(objects) -> dict[str, dict[str, int]]:
    """Inconsistently wound edges: the quantity a rewind moves.

    ``recalc_face_normals`` reorders each face's loops and leaves both element
    counts alone, so the count of manifold edges whose two faces traverse them
    in the same direction is what records the repair. It is the same quantity
    ``MESH_OT_PPFRecalcNormals.repair`` returns, so the tool's report and the
    operator's own verdict are computed from one measurement.
    """
    return {
        obj.name: {"bad_winding": find_surface_defects(obj.data)["bad_winding"]}
        for obj in objects
    }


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


def _apply(op, objects, *, verb: str, measure=_counts, **kwargs) -> dict:
    """Run one repair operator over *objects* and report what moved.

    *measure* names the quantities this repair is able to move and reads them
    per object; an object where any of them differs across the call lands in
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
    with _selected_exactly(objects):
        before = measure(objects)
        status = op("EXEC_DEFAULT", **kwargs)
        after = measure(objects)

    changed = []
    for name, fields in before.items():
        if all(after[name][key] == value for key, value in fields.items()):
            continue
        entry = {"object_name": name}
        for key, value in fields.items():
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
    result = _apply(op, objects, verb=verb, **kwargs)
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


@mcp_handler
def scan_meshes(
    object_names: list[str],
    merge_threshold: float = 1e-4,
    area_eps: float = 0.0,
):
    """Scan meshes for geometry the solver rejects, without modifying the scene.

    No object, mesh, group or custom property changes (an object is not given
    an identifier either). The one thing replaced is the panel's Mesh Repair
    scan report for each named object, the report the Scan button shows, which
    lives in memory and is not saved in the .blend.

    Reports per object, split into errors (near-coincident vertices, isolated
    and hanging vertices, duplicate and degenerate faces, linked duplicates,
    inconsistent winding) and notes (boundary edges, non-manifold edges,
    re-splittable quads). Notes are normal for cloth: an open quad panel is not
    a defect. Each report also carries ``dependents``, what a vertex-count
    change on that object would invalidate.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while a Run waits for the server
    to take it up (it then puts every shape back), as the panel's buttons
    are greyed then. The call runs in line and holds Blender until it
    finishes: about ten seconds for a mesh of a million vertices.

    Args:
        object_names: Mesh objects to scan; a name given twice is scanned
            and reported once
        merge_threshold: Vertices closer than this (local units) count as
            near-coincident. Matches Blender's Merge by Distance default.
            Refused when it is wider than a mesh's vertex spacing (more than
            64 neighbors per vertex within it on average, or on a mesh of
            fewer than 129 vertices more than half of the other vertices),
            which finds the mesh's grid rather than near-duplicates
        area_eps: Faces at or below this area (local units squared) count as
            degenerate. Zero reports only exactly zero-area faces
    """
    objects = _resolve_meshes(object_names)

    with _selected_exactly(objects):
        try:
            status = bpy.ops.object.scan_mesh_defects(
                "EXEC_DEFAULT",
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
        report = get_scan_report(obj.name)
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


@mcp_handler
def merge_by_distance(
    object_names: list[str],
    merge_threshold: float = 1e-4,
    acknowledge: bool = False,
    clear_stale_caches: bool = True,
):
    """Weld near-coincident vertices. Changes the vertex count.

    A pair of vertices separated by a tiny gap drives the contact barrier's
    mass/gap^2 stiffness through the conditioning of the solver's fp32 Newton
    matrix, so welding them is what makes such a mesh simulable.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while a Run waits for the server
    to take it up (it then puts every shape back), as the panel's buttons
    are greyed then. The call runs in line and holds Blender until it
    finishes: about ten seconds for a mesh of a million vertices.

    Args:
        object_names: Mesh objects to repair
        merge_threshold: Weld vertices closer together than this, local units
        acknowledge: Must be true. Confirms the vertex-count change and the
            caches it invalidates, which scan_meshes reports as dependents
        clear_stale_caches: Delete the capture and display caches the change
            invalidates, which the result reports as cleared_caches. True by
            default, the same value the panel's dialog opens with. Pass false
            to keep them, and expect the viewport overlay to read data sized
            for the old vertex count until Transfer rewrites it
    """
    objects = _resolve_meshes(object_names)
    _require_acknowledgement(objects, acknowledge)
    return _apply_count_changing(
        bpy.ops.object.merge_by_distance,
        objects,
        verb="Merged vertices",
        merge_threshold=merge_threshold,
        acknowledge=True,
        clear_stale_caches=clear_stale_caches,
    )


@mcp_handler
def remove_loose_vertices(
    object_names: list[str],
    acknowledge: bool = False,
    clear_stale_caches: bool = True,
):
    """Delete vertices that belong to no face. Changes the vertex count.

    A faceless vertex carries no elastic energy, so the solver has nothing to
    hold it with. Pinned vertices of a Shell are exempt and are never removed;
    a Solid is rebuilt from its faces, so a pin does not keep a faceless vertex.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while a Run waits for the server
    to take it up (it then puts every shape back), as the panel's buttons
    are greyed then. The call runs in line and holds Blender until it
    finishes: about ten seconds for a mesh of a million vertices.

    Args:
        object_names: Mesh objects to repair
        acknowledge: Must be true. Confirms the vertex-count change and the
            caches it invalidates, which scan_meshes reports as dependents
        clear_stale_caches: Delete the capture and display caches the change
            invalidates, which the result reports as cleared_caches. True by
            default, the same value the panel's dialog opens with. Pass false
            to keep them, and expect the viewport overlay to read data sized
            for the old vertex count until Transfer rewrites it
    """
    objects = _resolve_meshes(object_names)
    _require_acknowledgement(objects, acknowledge)
    return _apply_count_changing(
        bpy.ops.object.remove_loose_vertices,
        objects,
        verb="Removed loose vertices",
        acknowledge=True,
        clear_stale_caches=clear_stale_caches,
    )


@mcp_handler
def dissolve_degenerate_faces(
    object_names: list[str],
    merge_threshold: float = 1e-4,
    acknowledge: bool = False,
    clear_stale_caches: bool = True,
):
    """Collapse zero-area and slivered faces. Changes the vertex count.

    A face with no area has no well-defined normal, which is what the contact
    and bending terms are built on.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while a Run waits for the server
    to take it up (it then puts every shape back), as the panel's buttons
    are greyed then. The call runs in line and holds Blender until it
    finishes: about ten seconds for a mesh of a million vertices.

    Args:
        object_names: Mesh objects to repair
        merge_threshold: Edges shorter than this (local units) are collapsed
        acknowledge: Must be true. Confirms the vertex-count change and the
            caches it invalidates, which scan_meshes reports as dependents
        clear_stale_caches: Delete the capture and display caches the change
            invalidates, which the result reports as cleared_caches. True by
            default, the same value the panel's dialog opens with. Pass false
            to keep them, and expect the viewport overlay to read data sized
            for the old vertex count until Transfer rewrites it
    """
    objects = _resolve_meshes(object_names)
    _require_acknowledgement(objects, acknowledge)
    return _apply_count_changing(
        bpy.ops.object.dissolve_degenerate,
        objects,
        verb="Dissolved degenerate faces",
        merge_threshold=merge_threshold,
        acknowledge=True,
        clear_stale_caches=clear_stale_caches,
    )


@mcp_handler
def delete_duplicate_faces(object_names: list[str]):
    """Delete faces that repeat an existing face's vertex set.

    Two faces on the same vertices contribute their contact and elastic terms
    twice. The vertex count is unchanged, so no cache is invalidated.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while a Run waits for the server
    to take it up (it then puts every shape back), as the panel's buttons
    are greyed then. The call runs in line and holds Blender until it
    finishes: about ten seconds for a mesh of a million vertices.

    Args:
        object_names: Mesh objects to repair
    """
    objects = _resolve_meshes(object_names)
    return _apply(
        bpy.ops.object.delete_duplicate_faces,
        objects,
        verb="Deleted duplicate faces",
    )


@mcp_handler
def triangulate_for_solver(object_names: list[str]):
    """Triangulate n-gons and quads with a single diagonal per face.

    The vertex count is unchanged, so no cache is invalidated. Transfer
    triangulates on its own at encode time; use this when the triangulation
    has to be visible and stable in the viewport. For a mesh whose symmetry
    matters under bending, prefer symmetric_triangulate.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while a Run waits for the server
    to take it up (it then puts every shape back), as the panel's buttons
    are greyed then. The call runs in line and holds Blender until it
    finishes: about ten seconds for a mesh of a million vertices.

    Args:
        object_names: Mesh objects to triangulate
    """
    objects = _resolve_meshes(object_names)
    return _apply(
        bpy.ops.object.triangulate_for_solver,
        objects,
        verb="Triangulated",
    )


@mcp_handler
def recalculate_normals_outside(object_names: list[str]):
    """Make face winding consistent and outward.

    Inconsistent winding flips the normal a face contributes, which the
    contact and inflate terms read. The vertex count is unchanged, so no cache
    is invalidated, and the repair is reported as the ``bad_winding_before`` /
    ``bad_winding_after`` edge counts rather than as an element delta.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while a Run waits for the server
    to take it up (it then puts every shape back), as the panel's buttons
    are greyed then. The call runs in line and holds Blender until it
    finishes: about ten seconds for a mesh of a million vertices.

    Args:
        object_names: Mesh objects to repair
    """
    objects = _resolve_meshes(object_names)
    return _apply(
        bpy.ops.object.recalc_normals_outside,
        objects,
        verb="Recalculated normals",
        measure=_winding,
    )


@mcp_handler
def symmetric_triangulate(object_names: list[str]):
    """Triangulate by poking each face, keeping the mesh mirror-symmetric.

    A single-diagonal triangulation breaks a symmetric mesh's symmetry, which
    shows up as a lopsided drape under bending. Poking inserts a center vertex
    and fans the face into triangles instead, so it ADDS one vertex per face
    and therefore invalidates a captured deformation and the display cache,
    exactly as the count-changing repairs do. It sits in the Mesh Repair panel
    but is not a repair, so it takes no acknowledgement and deletes nothing
    it invalidates: the vertex deltas come back in the result, and Transfer
    and Capture Deformation are what re-take the stale caches.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while a Run waits for the server
    to take it up (it then puts every shape back), as the panel's buttons
    are greyed then. The call runs in line and holds Blender until it
    finishes: about ten seconds for a mesh of a million vertices.

    Args:
        object_names: Mesh objects to triangulate
    """
    objects = _resolve_meshes(object_names)
    return _apply(
        bpy.ops.object.symmetric_triangulate,
        objects,
        verb="Symmetric-triangulated",
    )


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


@mcp_handler
def resolve_intersections(
    object_names: Optional[list[str]] = None,
    max_iterations: int = 50,
    clearance: float = 1.0,
):
    """Push apart SOLID and PDRD objects that start out overlapping.

    Transfer refuses a scene whose surfaces start through each other. This
    opens the overlaps without the solver: each object moves as a rigid body,
    by the smallest motions of all of them that separate every overlapping
    pair. Only object transforms are written, so meshes, pins and caches stay
    valid. Run Transfer again afterwards.

    Only the included mesh objects of active SOLID and PDRD groups take part,
    since those are the types whose surface encloses a volume. Three kinds of
    object are held in place and listed under ``held`` with the reason; they
    still push the others, which then move around them: ``pinned`` (one of
    its group's pins holds it), ``driven`` (its transform is animated, driven,
    constrained, or parented to something that is) and ``linked`` (an object
    linked from another file). With ``object_names`` given, every other object is
    held as ``unselected``. An object whose surface is open, non-manifold or
    inconsistently wound has no inside to push out of and is listed under
    ``skipped``: ``scan_meshes`` reports those defects and
    ``recalculate_normals_outside`` repairs the winding.

    Two overlaps are beyond it. An object lying wholly inside another crosses
    no surface and is not found. An object that passes clean through another
    has no single way out, and is only pushed correctly when the overlap is
    shallow. ``remaining_pairs`` names every pair still overlapping at the
    end, which includes two held objects that overlap each other.

    The clearance is fitted to the objects. Links threaded through each
    other may have less room than the clearance asks on every side; then the
    run is repeated from the start at half the clearance, down to what
    single precision resolves where the objects are, and
    ``clearance_scale`` is the fraction of the setting the result used (1.0
    when it fit as given).

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while frames are fetched or
    applied or a simulation runs or starts (they move the frame the poses
    were read at, and a Run's start puts every shape back), as the panel's
    buttons are greyed then.

    Args:
        object_names: The objects allowed to move; omit to let every free one move
        max_iterations: Passes each run may spend (1 to 1000), each of which finds the overlaps left and moves the objects once
        clearance: How far apart to leave surfaces that overlap, beyond their contact offsets, in multiples of each object's contact gap (0.1 to 10); surfaces closer than half of it count as overlapping. The bound keeps a call's work bounded: each halving of the fitted clearance repeats the run, and a wider margin swells every surface toward every other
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
    if object_names is None:
        with _object_mode():
            status = bpy.ops.object.resolve_intersections(
                "EXEC_DEFAULT", selected_only=False, **arguments
            )
    else:
        with _selected_exactly(_resolve_meshes(object_names)):
            status = bpy.ops.object.resolve_intersections(
                "EXEC_DEFAULT", selected_only=True, **arguments
            )
    report = get_last_report()
    if report is None:
        raise MCPError(
            "Nothing to resolve: this needs two or more closed objects in "
            "active SOLID or PDRD groups, at least one of them free to move."
        )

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
    result = {}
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


@mcp_handler
def get_resolve_intersections_report():
    """Read what the last Resolve Intersections and Resolve All Intersections
    runs did, which the Mesh Repair panel's Last run boxes show.

    A run the panel's button started goes on in the background and ends with
    nothing but a status bar line, so this is how a client reads its result
    after get_modal_job_status shows it is no longer running. Each entry has
    the fields its tool returns (``resolve_intersections`` or
    ``resolve_all_intersections``), without ``operator_status``, and is null
    when no run has been made on this file or the last press was refused.
    A Resolve All Intersections run drops the Resolve Intersections report,
    as the panel does, and opening a file drops both. ``running`` is true
    while the panel's background run goes (its reports are then those of the
    run before).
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


@mcp_handler
def get_mesh_scan_reports(object_names: list[str]):
    """Read the Mesh Repair panel's stored scan reports without scanning.

    The panel draws, for each selected mesh, the report its last Scan left, or
    "not scanned yet". scan_meshes always scans again and replaces the report;
    this reads what is held, as the panel draws it, and changes nothing. A
    report is held in memory (never saved in the .blend) and is dropped when
    the object is deleted or replaced under its name, or when its vertex or
    face count no longer matches the scanned one, which every repair changes.
    A move of vertices that keeps both counts does not drop it, so a report
    can describe a mesh edited since: scan_meshes again after such an edit.

    Each entry of `reports` is the object's report as scan_meshes returns it,
    for an object whose report is held. `unscanned` names the objects with no
    held report, which the panel counts as "not scanned yet".

    Args:
        object_names: Mesh objects to read; a name given twice is read once
    """
    objects = _resolve_meshes(object_names)
    reports, unscanned = [], []
    for obj in objects:
        report = get_scan_report(obj.name)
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
@mcp_handler(annotations={"destructiveHint": True})
def resolve_all_intersections(
    object_names: Optional[list[str]] = None,
    max_iterations: int = 50,
    clearance: float = 1.0,
):
    """Open every overlap in the scene, SHELL cloth included.

    Transfer refuses a scene whose surfaces start through each other or closer
    than their contact offsets. ``resolve_intersections`` handles the SOLID and
    PDRD objects alone, by moving them as rigid bodies. This does that first,
    then deforms the SHELL meshes until no triangle of one is within the
    contact offsets of a triangle of another or of itself, with the SOLID,
    PDRD and STATIC objects held where they are. Run Transfer again afterwards.

    It EDITS THE VERTEX COORDINATES of the SHELL meshes that moved (and the
    transforms of the rigid objects, as ``resolve_intersections`` does); one
    undo takes all of it back. Nothing else of a mesh changes, so vertex
    indices, vertex groups, pins and UVs stay valid. The call runs in line and
    holds Blender until it finishes: seconds for a few thousand vertices,
    minutes for ten thousand. The Resolve All Intersections button runs the
    same work in the background and can be canceled; while that run goes,
    this and resolve_intersections refuse.

    Held in place, and listed with the reason; each still pushes the cloth:
    every vertex a pin of its group holds (``pinned_vertices`` counts them per
    object); a whole SHELL object that is ``linked`` from another file,
    ``shared mesh`` (its mesh datablock has another user), has ``shape keys``,
    is ``deformed`` at the starting frame by a modifier stack (the pose Transfer
    ships is then not the stored mesh), or has a singular ``transform``; and,
    with ``object_names`` given, every other object (``unselected``). A SHELL
    object with no triangles is listed under ``skipped``.

    A single tangle that no attempt can clear is left as it was, and the
    reason is in ``shell.detail``. A scene of separate tangles, or a very large
    one, keeps what it did clear: ``shell.resolved`` is then false and
    ``shell.remaining_pair_count`` says how many pairs are left. Two pairs of
    held triangles that overlap (a collider through a collider) cannot be moved
    and are counted in ``shell.held_pair_count``. Existing intersection
    allowances are ignored: every overlap is opened.

    The rigid step fits its clearance to the objects as
    ``resolve_intersections`` does, and ``rigid.clearance_scale`` is the
    fraction of the setting it used.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while frames are fetched or
    applied or a simulation runs or starts (they move the frame the poses
    were read at, and a Run's start puts every shape back), as the panel's
    buttons are greyed then.

    Args:
        object_names: The objects allowed to move; omit to let every free one move
        max_iterations: Passes each run of the rigid step may spend (1 to 1000), each of which finds the overlaps left and moves the objects once
        clearance: How far apart to leave surfaces that overlap, beyond their contact offsets, in multiples of each object's contact gap (0.1 to 10); surfaces closer than half of it count as overlapping. The bound keeps a call's work bounded: each halving of the fitted clearance repeats the run, and a wider margin swells every surface toward every other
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
        raise MCPError(
            "Nothing to resolve: this needs a SHELL object that may deform, "
            "or two or more closed objects in active SOLID or PDRD groups, "
            "at least one of them free to move."
        )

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


@mcp_handler
def triangulate_degenerate_faces():
    """Re-split only the faces whose tessellation leaves the solver no rest shape.

    This is the targeted repair the Transfer refusal names. Blender splits a
    quad along one of its two diagonals, and on a quad whose corner sits on,
    or very near, the straight edge between its neighbors that diagonal
    produces a triangle of three nearly collinear vertices. The solver inverts
    each rest triangle once at scene build and the elastic Hessian is
    quadratic in that inverse. An exactly zero-area triangle aborts the build
    on a degenerate-face assertion; a merely near-collinear one clears that
    assertion, inverts to a finite but enormous rest matrix, and reaches the
    linear solve as a non-finite Hessian that names no geometry. The test is
    the conditioning of the rest matrix against sqrt(float32 eps), not an area
    threshold, so a thin triangle above that ratio is legitimate geometry and
    is left alone.

    Only flagged faces are split, and only those whose replacement fill is
    measured sound before the split. Every other face keeps its shape, which is
    what separates this from triangulate_for_solver and symmetric_triangulate:
    each of those rewrites every quad and n-gon of the mesh. The vertex count
    does not change, so no cache is invalidated; the face count grows by one
    face per split quad and by more for a wider n-gon.

    There is no object argument, because the operator underneath offers no
    property to narrow its scope: it repairs every included mesh assigned to
    an active object group other than SAND, STATIC collider groups included,
    and judges each one on its BASE cage. Each mesh datablock is repaired
    once, so two objects sharing a mesh are reported under a single name, and
    each entry of the result names the group object types that datablock is
    assigned under.

    That set is not the one Transfer refuses over, and it differs in both
    directions. It is WIDER: the encoder applies this conditioning test only
    to a SHELL and to a SOLID meshed by TetGen, and gives every other
    tessellation a positive-area test instead, so a STATIC, ROD, PDRD or
    fTetWild-SOLID mesh can be rewritten here although Transfer accepts it as
    authored. Read ``group_object_types`` in the result to see which meshes
    that covers. A STATIC group promoted into the solved namespace, by soft
    constraints, a captured deformation, static ops, an unpin time or a stitch
    endpoint, does invert its rest shape in the solver, so a repair on a
    collider mesh is not always unnecessary and nothing here separates the two
    cases before the run. It is also NARROWER: the encoder judges the starting
    frame's deform-evaluated pose, and this repair judges the base cage,
    because a re-split of the base mesh is all it can change. A corner that a
    shape key, an armature or another deforming modifier moves onto the line
    between its neighbors is therefore invisible here, and a refusal from this
    tool does not mean the Transfer complaint was spurious.

    The result carries, per object, how many flagged faces the repair cleared
    and how many faces the mesh gained. A face no split can rescue is left
    exactly as it is and comes back under ``still_degenerate``: a face that is
    already a triangle is its own only triangulation, and one with no area or
    a zero-length boundary edge forces a degenerate triangle into every
    triangulation. Those need the offending vertex moved, merge_by_distance to
    weld coincident vertices, or dissolve_degenerate_faces. A call that finds
    nothing flagged, or nothing triangulating can repair, is refused rather
    than reported as a success. Run Transfer again afterward.

    Refused while a bake, a capture, an encode, Render Animation or a
    Resolve Intersections run is going, and while a Run waits for the server
    to take it up (it then puts every shape back), as the panel's buttons
    are greyed then.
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
        status = bpy.ops.ssh.triangulate_degenerate_faces("EXEC_DEFAULT")
        polygons_after = {obj.data: len(obj.data.polygons) for obj, _ in before}
        # Keyed by DATABLOCK, as the scan itself is: two objects sharing a mesh
        # produce one entry, and which of their names it carries is not fixed,
        # so a lookup by name would read the repaired mesh as untouched.
        after = {obj.data: found for obj, found in _degenerate_offenders()}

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
