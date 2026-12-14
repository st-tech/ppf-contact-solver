# File: handlers/scene.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP handlers for scene-level setup: invisible colliders, merge pairs,
# and snap-to-vertices.  Thin adapters over ``core.mutation``: validate
# input via schema, translate ``MutationError`` into ``MCPError``,
# return a result dict.  All business logic and locking is in the
# mutation module; this file is a one-line-per-call translation.

from typing import Optional

import bpy  # pyright: ignore

from ..decorators import MCPError, mcp_handler
from ..undo_steps import mark_written
from ._helpers import refuse_cancelled as _refuse_cancelled
from ._helpers import refuse_unshown as _refuse_unshown
from ...core import mutation


def _call(fn, *args, **kwargs):
    """Run a core.mutation call, surfacing MutationError as MCPError."""
    try:
        return fn(*args, **kwargs)
    except mutation.MutationError as e:
        raise MCPError(str(e))


@mcp_handler
def clear_solver():
    """Reset the entire solver state to defaults, the keyframes of scene
    settings and material parameters included.

    The groups and settings reset are the active scene's. Playback is cleared
    across the whole .blend: every mesh object loses its solver cache
    (modifier and PC2 file) and every mesh data-block its animation, except
    an object a group of another scene still holds (a Linked Copy shares its
    objects), whose cache that group keeps playing.

    Refused, with nothing changed, while a bake, a capture, a scene encode,
    Render Animation, Resolve Intersections, a fetch or a simulation runs:
    each reads or writes the caches this deletes.
    """
    from ...ops.api import solver as solver_api
    from ...ui.solver import solver_cache_delete_refusal

    refusal = solver_cache_delete_refusal()
    if refusal:
        raise MCPError(f"Cannot clear the solver: {refusal}")
    solver_api.clear()
    return "Solver state cleared"


# ---------------------------------------------------------------------------
# Invisible colliders
# ---------------------------------------------------------------------------


@mcp_handler
def add_invisible_wall(position: list[float], normal: list[float]):
    """Add an invisible wall collider at a given position and normal.

    The new wall is the last entry of list_invisible_colliders.

    Args:
        position: Wall origin in Blender world space [x, y, z].
        normal: Outward-facing normal vector [x, y, z]; the solver
            normalizes it, so its length does not matter. Refused when every
            component is zero or too small for the setting's single
            precision, which reads back as zero.
    """
    _call(mutation.add_invisible_wall, position, normal)
    return "Invisible wall added"


@mcp_handler
def add_invisible_sphere(
    position: list[float],
    radius: float,
    invert: bool = False,
    hemisphere: bool = False,
):
    """Add an invisible sphere collider.

    Args:
        position: Center in Blender world space [x, y, z].
        radius: Sphere radius.
        invert: If true, acts as an inverted sphere (contact from inside).
        hemisphere: If true, only the upper half acts as a collider.
    """
    _call(
        mutation.add_invisible_sphere,
        position,
        radius,
        invert=invert,
        hemisphere=hemisphere,
    )
    return "Invisible sphere added"


@mcp_handler
def list_invisible_colliders():
    """Return a list of all invisible colliders currently in the scene.

    Each carries its type, name, position, contact gap, friction, thickness
    and active duration (enable_active_duration, active_duration), and a
    wall its normal or a sphere its radius, invert and hemisphere: the
    settings set_collider_properties writes, under its names.
    """
    out = []
    for item in bpy.context.scene.zozo_contact_solver.state.invisible_colliders:
        entry = {
            "index": len(out),
            "type": item.collider_type,
            "name": item.name,
            "position": list(item.position),
            "contact_gap": float(item.contact_gap),
            "friction": float(item.friction),
            "thickness": float(item.thickness),
            "enable_active_duration": bool(item.enable_active_duration),
            "active_duration": int(item.active_duration),
        }
        if item.collider_type == "WALL":
            entry["normal"] = list(item.normal)
        else:
            entry["radius"] = float(item.radius)
            entry["invert"] = bool(item.invert)
            entry["hemisphere"] = bool(item.hemisphere)
        out.append(entry)
    return {"colliders": out}


@mcp_handler
def remove_invisible_collider(index: int):
    """Remove an invisible collider by its index in the scene list.

    Args:
        index: Zero-based index as reported by list_invisible_colliders.
    """
    _call(mutation.remove_invisible_collider, index)
    return f"Removed collider at index {index}"


@mcp_handler
def clear_invisible_colliders():
    """Remove every invisible collider from the scene."""
    _call(mutation.clear_invisible_colliders)
    return "All invisible colliders cleared"


# ---------------------------------------------------------------------------
# Merge pairs (cross-object stitching)
# ---------------------------------------------------------------------------


def _resolve_name_to_uuid(object_name: str) -> tuple[str, str]:
    """Resolve caller-supplied object name to (name, uuid) once.

    The LLM passes names; internally we carry UUID+name side-by-side so
    later identity checks never rely on the display name.
    """
    from ...core.uuid_registry import get_or_create_object_uuid

    obj = bpy.data.objects.get(object_name)
    if not obj:
        raise MCPError(f"Object '{object_name}' not found in scene")
    uid = get_or_create_object_uuid(obj)
    if not uid:
        raise MCPError(f"Object '{object_name}' is library-linked and not writable")
    return obj.name, uid


@mcp_handler
def add_merge_pair(object_a: str, object_b: str):
    """Register a merge pair between two objects, without moving anything or
    computing a stitch.

    A new pair carries no stitch points, and Transfer refuses it until
    resnap_merge_pair builds them (which moves one object). snap_to_vertices
    does both in one step, as the panel's Snap button does, and is the tool
    for stitching two objects. list_merge_pairs reports each pair's
    ``problem``.

    Two objects whose group types cannot be stitched (a SAND or PDRD object,
    two STATIC ones) are refused, as the Snap button refuses them, and so is
    an object the Snap pulldowns never list: anything but a mesh, or the
    curve of a ROD group. An object in no group yet is taken.

    Args:
        object_a: Name of the source object.
        object_b: Name of the target object.
    """
    # A camera, an empty or a light can never carry a stitch, and the Snap
    # pulldowns that make a pair list none of them. Refused before either is
    # given an identity, as snap_to_vertices does.
    if object_a != object_b:
        _call(mutation.refuse_unsnappable, object_a, "stitched")
        _call(mutation.refuse_unsnappable, object_b, "stitched")
    name_a, uuid_a = _resolve_name_to_uuid(object_a)
    name_b, uuid_b = _resolve_name_to_uuid(object_b)
    added = _call(mutation.add_merge_pair, name_a, name_b)["added"]
    return {
        "message": (
            f"Merge pair added: {name_a} <-> {name_b}; resnap_merge_pair "
            "builds its stitch" if added else
            f"{name_a} and {name_b} are already a merge pair; nothing was added"
        ),
        "added": added,
        "object_a": name_a,
        "object_b": name_b,
        "object_a_uuid": uuid_a,
        "object_b_uuid": uuid_b,
    }


@mcp_handler
def remove_merge_pair(object_a: str, object_b: str):
    """Remove a merge pair by the two object names.

    A pair naming a deleted object is removed by the names list_merge_pairs
    reports for it.

    Args:
        object_a: Name of the source object.
        object_b: Name of the target object.
    """
    removed = _call(mutation.remove_merge_pair, object_a, object_b)
    return {
        "message": f"Merge pair removed: {object_a} <-> {object_b}",
        **removed,
    }


@mcp_handler
def list_merge_pairs():
    """Return every stored merge pair with its names, UUIDs and stitch state.

    ``stitch_row_count`` is how many stitch anchors the pair currently
    carries. A pair reporting 0 contributes no stitch to the solve whatever
    its ``stitch_stiffness``, and resnap_merge_pair rebuilds the anchors.
    Anchors invalidated by a later mesh edit are dropped when the scene is
    encoded, so a nonzero count reports what is stored rather than a fresh
    check against the current topology. ``problem`` is the line the panel
    draws under a pair whose stitch cannot reach the solver, which is also
    what the transfer refuses it with, or null. ``object_a`` and
    ``object_b`` are the names the panel's list draws: each object's current
    name, else the name stored on the pair, else "(missing)". ``missing`` is
    true when either object no longer exists, which is when the panel draws
    the row with its error icon; ``problem`` then says so.
    """
    from ...mesh_ops.merge_ops import (
        merge_pair_problem,
        pair_object_names,
        pair_stitch_row_count,
    )
    from ...models.groups import get_addon_data

    state = get_addon_data(bpy.context.scene).state
    pairs = [
        {
            "object_a": names[0],
            "object_b": names[1],
            "missing": names[2],
            "object_a_uuid": p.object_a_uuid,
            "object_b_uuid": p.object_b_uuid,
            "stitch_stiffness": float(p.stitch_stiffness),
            "show_stitch": bool(p.show_stitch),
            "stitch_row_count": pair_stitch_row_count(p),
            "problem": merge_pair_problem(bpy.context.scene, p),
        }
        for p, names in ((p, pair_object_names(p)) for p in state.merge_pairs)
    ]
    return {"pairs": pairs}


@mcp_handler
def clear_merge_pairs():
    """Remove every merge pair from the scene."""
    _call(mutation.clear_merge_pairs)
    return "All merge pairs cleared"


# ---------------------------------------------------------------------------
# Snap
# ---------------------------------------------------------------------------


@mcp_handler
def snap_to_vertices(object_a: str, object_b: str):
    """Snap object A to object B and stitch them, as the panel's Snap button
    does.

    Object A moves (object B instead when A is in a STATIC group) until the
    closest point pair is a small gap apart, sized from their contact
    offsets, and the two become a merge pair whose stitch is built from the
    points near the seam. Group types that cannot be stitched are refused,
    and so is an object disabled in viewports or excluded from the view
    layer, which Blender does not place. Refused while a deformation capture,
    a bake or Render Animation is running, since those step the current frame,
    while a Transfer is encoding the scene, while a Resolve Intersections
    run moves the objects, and while a Run waits for the server to take it
    up (it then puts every shape back).

    Args:
        object_a: Name of the object that moves (see above).
        object_b: Name of the object it is snapped to.
    """
    if object_a != object_b:
        _call(mutation.refuse_unsnappable, object_a)
        _call(mutation.refuse_unsnappable, object_b)
    name_a, uuid_a = _resolve_name_to_uuid(object_a)
    name_b, uuid_b = _resolve_name_to_uuid(object_b)
    _call(mutation.snap_to_vertices, name_a, name_b)
    return {
        "message": f"Snapped {name_a} to {name_b}",
        "object_a": name_a,
        "object_b": name_b,
        "object_a_uuid": uuid_a,
        "object_b_uuid": uuid_b,
    }


# ---------------------------------------------------------------------------
# Baking (animation export to Blender keyframes)
# ---------------------------------------------------------------------------


def _refuse_nothing_to_bake() -> None:
    """Say why nothing can be baked, where the button is only greyed: a job
    in the way, or no object with simulated animation."""
    from ...ui.dynamics.bake_ops import _bake_refusal, _has_animated_objects

    # The button is greyed by a running job, a fetch or a run
    # (``_bake_refusal``), which "nothing to bake" used to stand in for. The
    # reason is said here: left to the poll, bpy.ops answered with its own
    # text, "Operator bpy.ops.solver.bake_all_animation.poll() ...".
    refusal = _bake_refusal()
    if refusal:
        raise MCPError(refusal)
    if not _has_animated_objects(bpy.context):
        raise MCPError(
            "Nothing was baked: no object in an active group carries simulated "
            "animation that can be baked (a Hair Curves object keeps its "
            "solver cache). Run and fetch the simulation first."
        )


@mcp_handler
def bake_all_animation():
    """Bake simulated animation for every dynamic group to Blender keyframes.

    As the Bake All button: every assigned mesh and curve then leaves its
    group, colliders and objects with no simulated animation included. It is
    refused when no object has any, and, with nothing changed, when one
    object's cache does not fit its mesh or curve or cannot be read, or when
    one baked object's mesh is shared with another object. Poll
    get_modal_job_status for how the bake ended. Refused, with the reason, while another bake, a deformation capture, a
    scene encode, Render Animation or a Resolve Intersections run is going,
    as the button is greyed then, and while a fetch or a running
    simulation's frames are being applied.
    """
    _refuse_nothing_to_bake()
    # Call via bpy.ops so the operator's modal/confirm flow runs in the
    # correct context; the operator itself skips the confirm dialog when
    # invoked programmatically ('EXEC_DEFAULT').
    _refuse_cancelled(
        bpy.ops.solver.bake_all_animation("EXEC_DEFAULT"),
        "Bake did not start: no object in an active group can be baked "
        "(a Hair Curves object keeps its solver cache).",
    )
    return "Bake-all initiated"


@mcp_handler
def bake_all_single_frame():
    """Bake the current frame as frame 1 for every dynamic group.

    Each object with simulated animation takes that pose as its own and leaves
    its group; the others stay. A mesh takes the solve's pose at the current
    frame, without the modifiers below its simulation cache, which stay on
    it; before the Starting Frame it takes the pose its own animation shows.
    Refused, with nothing changed, if any such mesh has shape keys besides
    Basis, or is disabled in viewports before the Starting Frame, or if any
    object's cache does not fit it or cannot be read, or if its mesh is
    shared with another object. Refused, with the reason, while another bake, a deformation capture, a
    scene encode, Render Animation or a Resolve Intersections run is going,
    as the button is greyed then, and while a fetch or a running
    simulation's frames are being applied.
    """
    from ...models.groups import iterate_active_object_groups

    def listed():
        return sum(
            len(group.assigned_objects)
            for group in iterate_active_object_groups(bpy.context.scene)
        )

    _refuse_nothing_to_bake()
    before = listed()
    try:
        status = bpy.ops.solver.bake_all_single_frame("EXEC_DEFAULT")
    finally:
        # An entry that names no object any more is reported as an error
        # after the others have baked and left their groups.
        if listed() != before:
            mark_written()
    _refuse_cancelled(
        status,
        "Nothing was baked: no object in an active group carries simulated "
        "animation that can be baked (a Hair Curves object keeps its solver "
        "cache).",
    )
    return "Bake-all-single-frame initiated"


# ---------------------------------------------------------------------------
# Scene enumeration
# ---------------------------------------------------------------------------


def _geometry_counts(obj) -> dict:
    """Vertex and face counts for the object types the solver accepts."""
    data = getattr(obj, "data", None)
    if obj.type == "MESH" and data is not None:
        return {
            "vertex_count": len(data.vertices),
            "face_count": len(data.polygons),
        }
    if obj.type == "CURVE" and data is not None:
        return {
            "spline_count": len(data.splines),
            "point_count": sum(
                len(spline.points) or len(spline.bezier_points)
                for spline in data.splines
            ),
        }
    if obj.type == "CURVES" and data is not None:
        # Hair Curves: each point is a rod vertex once it is in a ROD group.
        return {
            "curve_count": len(data.curves),
            "point_count": len(data.points),
        }
    return {}


@mcp_handler
def get_scene_info():
    """Enumerate the current Blender scene: objects, frame range, and groups.

    This is the starting point for an agent that did not create the scene: it
    reports what is in the file and which objects are already assigned to a
    dynamics group, so the caller can tell setup work that remains from work
    already done.

    A group's "missing_object_names" are the members whose object has been
    deleted, which remove_object_from_group takes out.

    Returns the scene's frame range as Blender holds it, alongside the
    simulation frame count and fps the solver will actually use, which are
    separate values and are resolved differently. `blend_file` is the path of
    the open .blend, empty while it has never been saved: its name without the
    extension is what the panel's project-name-from-file button writes, and
    '//' profile paths are relative to it.
    """
    from ...core.encoder import resolve_fps
    from ...core.uuid_registry import get_object_uuid
    from ...models.groups import get_addon_data, iterate_active_object_groups
    from .group import assigned_object_name, assigned_object_of

    scene = bpy.context.scene
    if scene is None:
        raise MCPError("No active Blender scene")

    state = get_addon_data(scene).state

    assigned_uuids: set[str] = set()
    groups = []
    for group in iterate_active_object_groups(scene):
        assigned_uuids.update(a.uuid for a in group.assigned_objects if a.uuid)
        groups.append(
            {
                "name": group.name,
                "uuid": group.uuid or "",
                "object_type": group.object_type,
                "object_names": [
                    assigned_object_name(a) for a in group.assigned_objects
                ],
                "missing_object_names": [
                    a.name for a in group.assigned_objects
                    if assigned_object_of(a) is None
                ],
            }
        )

    objects = []
    for obj in scene.objects:
        entry = {
            "name": obj.name,
            "type": obj.type,
            "visible": bool(obj.visible_get()),
            "in_group": get_object_uuid(obj) in assigned_uuids,
        }
        entry.update(_geometry_counts(obj))
        objects.append(entry)
    objects.sort(key=lambda item: item["name"])

    return {
        "blend_file": bpy.data.filepath,
        "scene": {
            "name": scene.name,
            "frame_start": scene.frame_start,
            "frame_end": scene.frame_end,
            "frame_current": scene.frame_current,
            "blender_fps": scene.render.fps,
        },
        "simulation": {
            "frame_count": state.frame_count,
            "fps": resolve_fps(state),
        },
        "groups": groups,
        "group_count": len(groups),
        "objects": objects,
        "object_count": len(objects),
    }


# ---------------------------------------------------------------------------
# Merge pair stitch settings
# ---------------------------------------------------------------------------


def _resolve_merge_pair(object_a: str, object_b: str):
    """Return the stored merge pair that joins two named objects.

    The stored pair is matched by UUID in either direction, so the caller may
    name the two objects in the order opposite to the one the pair carries.
    """
    from ...models.groups import get_addon_data

    name_a, uuid_a = _resolve_name_to_uuid(object_a)
    name_b, uuid_b = _resolve_name_to_uuid(object_b)
    from ...models.collection_utils import find_merge_pair_index

    state = get_addon_data(bpy.context.scene).state
    index = find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b)
    if index >= 0:
        return state.merge_pairs[index]
    raise MCPError(f"No merge pair exists between '{name_a}' and '{name_b}'")


def _checked_stitch_stiffness(value) -> float:
    """Validate a caller-supplied stitch stiffness before it is written.

    ``MergePairItem.stitch_stiffness`` declares ``min=0.0``, and Blender
    clamps a write below a property's minimum without reporting it, so a
    negative value would land as 0.0 and read back as a number the caller
    never asked for. The value's type is settled before the handler runs:
    the argument hint holds it to a float, and show_stitch to a bool.
    """
    number = float(value)
    if number < 0.0:
        raise MCPError(f"stitch_stiffness must be 0 or greater, got {number}")
    return number


def _require_stitchable_types(pair) -> None:
    """Stitch Stiffness is drawn only for a pair whose two groups' types can
    be stitched, which a change of type can end after the pair was added."""
    from ...models.groups import iterate_active_object_groups, pair_supports_cross_stitch

    types = {}
    for group in iterate_active_object_groups(bpy.context.scene):
        for assigned in group.assigned_objects:
            types[assigned.uuid] = group.object_type
    type_a = types.get(pair.object_a_uuid, "")
    type_b = types.get(pair.object_b_uuid, "")
    if not pair_supports_cross_stitch(type_a, type_b):
        _refuse_unshown(
            ["stitch_stiffness"],
            "for a pair whose two groups can be stitched",
            f"this pair is {type_a or 'unassigned'} and {type_b or 'unassigned'}",
        )


@mcp_handler
def set_merge_pair_properties(
    object_a: str,
    object_b: str,
    stitch_stiffness: float | None = None,
    show_stitch: bool | None = None,
):
    """Set one merge pair's own stitch stiffness and stitch visualization.

    This ``stitch_stiffness`` belongs to the PAIR and is a separate solver
    input from the group parameter of the same name that
    set_group_material_properties writes: the solver scales this pair's
    stitch gradient and Hessian by it directly, with no mass or dt
    normalization, so raise it to hold this one seam harder.

    The value reaches the solver only through the stitch anchors captured at
    snap time, so it stays inert on a pair whose ``stitch_row_count`` (see
    list_merge_pairs) is 0; call resnap_merge_pair to build the anchors. An
    argument left out is not written.

    stitch_stiffness is refused on a pair whose two group types cannot be
    stitched.

    Args:
        object_a: Name of one object in the pair.
        object_b: Name of the other object in the pair, in either order.
        stitch_stiffness: Stiffness of this pair's stitch, 0 or greater.
        show_stitch: Draw this pair's stitch in the viewport.
    """
    if stitch_stiffness is None and show_stitch is None:
        raise MCPError("Nothing to set: pass stitch_stiffness, show_stitch, or both")
    # Validate every argument before writing any of them, so a rejected value
    # cannot leave the pair half updated.
    stiffness = (
        None
        if stitch_stiffness is None
        else _checked_stitch_stiffness(stitch_stiffness)
    )

    pair = _resolve_merge_pair(object_a, object_b)
    if stiffness is not None:
        _require_stitchable_types(pair)
    updates = {}
    if stiffness is not None:
        pair.stitch_stiffness = stiffness
        # Report what Blender stored: the property is single precision.
        updates["stitch_stiffness"] = float(pair.stitch_stiffness)
    if show_stitch is not None:
        pair.show_stitch = show_stitch
        updates["show_stitch"] = bool(pair.show_stitch)

    from ...mesh_ops.merge_ops import pair_stitch_row_count

    return {
        "message": f"Merge pair updated: {pair.object_a} <-> {pair.object_b}",
        "object_a": pair.object_a,
        "object_b": pair.object_b,
        "object_a_uuid": pair.object_a_uuid,
        "object_b_uuid": pair.object_b_uuid,
        "updates": updates,
        "stitch_row_count": pair_stitch_row_count(pair),
    }


class _SnapReports:
    """Collects what ``_snap_pair`` reports, standing in for an operator.

    ``mesh_ops.snap_ops._snap_pair`` returns only an operator status set; the
    reason for a status goes to ``report(level, message)``, which the UI shows
    in the status bar. A tool call has no operator to receive those, so they
    are kept here and the ERROR text is what a failed re-snap carries back.
    """

    def __init__(self):
        self.entries: list[tuple[set[str], str]] = []

    def report(self, level, message):
        self.entries.append((set(level), str(message)))

    def messages(self, level: str) -> list[str]:
        return [text for levels, text in self.entries if level in levels]


@mcp_handler
def resnap_merge_pair(object_a: str, object_b: str):
    """Re-run the snap on an existing merge pair to rebuild its stitch.

    The two objects must already form a merge pair (add_merge_pair or
    snap_to_vertices). The snap MOVES one of them: object A of the STORED
    pair, unless that side is in a STATIC group, in which case the other side
    moves instead. Which object moves therefore follows the stored pair, not
    the argument order used here. The two are left a small gap apart, sized
    from their contact offsets, rather than coincident.

    This is what makes a pair's stitch anchors current after either mesh was
    edited, and what gives a pair anchors at all when it was created without
    a snap. A pair whose ``stitch_row_count`` stays 0 forms no stitch at
    solve time. Refused while a deformation capture, a bake or Render
    Animation is running, since those step the current frame, while a
    Transfer is encoding the scene, and while a Resolve Intersections run
    moves the objects.

    Args:
        object_a: Name of one object in the pair.
        object_b: Name of the other object in the pair, in either order.
    """
    from ...core.uuid_registry import get_object_by_uuid
    from ...mesh_ops.merge_ops import pair_stitch_row_count
    from ...mesh_ops.snap_ops import _snap_pair

    pair = _resolve_merge_pair(object_a, object_b)
    # Resolve the objects from the pair's own UUIDs, in the pair's own order.
    # For a pair of one type (shell-shell, solid-solid, rod-rod) that order is
    # what picks the stitch source and target, so it must be the stored order
    # and not the order this call named them in.
    obj_a = get_object_by_uuid(pair.object_a_uuid)
    obj_b = get_object_by_uuid(pair.object_b_uuid)

    reports = _SnapReports()
    status = _snap_pair(reports, bpy.context, obj_a, obj_b)
    if "FINISHED" not in status:
        errors = reports.messages("ERROR")
        raise MCPError(
            "; ".join(errors)
            or f"Re-snap returned {sorted(status)} without reporting a reason"
        )

    return {
        "message": f"Merge pair re-snapped: {obj_a.name} <-> {obj_b.name}",
        "object_a": obj_a.name,
        "object_b": obj_b.name,
        "object_a_uuid": pair.object_a_uuid,
        "object_b_uuid": pair.object_b_uuid,
        "stitch_row_count": pair_stitch_row_count(pair),
        "report": reports.messages("INFO"),
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

# The viewport's drawing switches for the whole scene: the Visualization
# panel's master toggles, and the gravity and wind direction previews of the
# Scene Configuration panel. None of them reaches the solver.
_VISUALIZATION_SETTINGS = (
    "hide_pins",
    "hide_arrows",
    "hide_overlay_colors",
    "hide_snaps",
    "hide_pin_operations",
    "preview_gravity_direction",
    "preview_wind_direction",
)


def _visualization_report(state) -> dict:
    return {name: bool(getattr(state, name)) for name in _VISUALIZATION_SETTINGS}


@mcp_handler
def get_visualization_settings():
    """Report the scene's viewport drawing switches.

    The Visualization panel's master toggles (hide_pins, hide_arrows,
    hide_overlay_colors, hide_snaps, hide_pin_operations) and the gravity and
    wind direction previews (preview_gravity_direction,
    preview_wind_direction). They change what the viewport draws, and so what
    capture_viewport_image shows; none of them reaches the solver.
    """
    from ...models.groups import get_addon_data

    return {"settings": _visualization_report(get_addon_data(bpy.context.scene).state)}


@mcp_handler
def set_visualization_settings(
    hide_pins: Optional[bool] = None,
    hide_arrows: Optional[bool] = None,
    hide_overlay_colors: Optional[bool] = None,
    hide_snaps: Optional[bool] = None,
    hide_pin_operations: Optional[bool] = None,
    preview_gravity_direction: Optional[bool] = None,
    preview_wind_direction: Optional[bool] = None,
):
    """Set the scene's viewport drawing switches.

    Only the switches passed are written; the rest keep their value. Each
    takes effect in the viewport at once, as its panel checkbox does, and
    none of them reaches the solver.

    Args:
        hide_pins: Hide pin vertex overlays across all groups
        hide_arrows: Hide gravity, wind, and per-object velocity direction
            arrows
        hide_overlay_colors: Suppress per-group object color tinting in the
            viewport
        hide_snaps: Hide snap correspondence lines and merge-pair markers
        hide_pin_operations: Hide pin operation overlays (spin circles,
            move/scale trajectories, torque arcs)
        preview_gravity_direction: Draw the gravity direction in the viewport
        preview_wind_direction: Draw the wind direction in the viewport
    """
    from ...models.groups import get_addon_data

    given = {
        "hide_pins": hide_pins,
        "hide_arrows": hide_arrows,
        "hide_overlay_colors": hide_overlay_colors,
        "hide_snaps": hide_snaps,
        "hide_pin_operations": hide_pin_operations,
        "preview_gravity_direction": preview_gravity_direction,
        "preview_wind_direction": preview_wind_direction,
    }
    given = {name: value for name, value in given.items() if value is not None}
    if not given:
        raise MCPError(
            "Nothing to set: pass one or more of " + ", ".join(_VISUALIZATION_SETTINGS)
        )
    state = get_addon_data(bpy.context.scene).state
    for name, value in given.items():
        # The property's own update redraws the overlays, as a click does.
        setattr(state, name, value)
    return {
        "message": f"Updated {len(given)} visualization settings",
        "settings": _visualization_report(state),
    }
