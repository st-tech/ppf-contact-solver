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

from ...core.op_reports import hearing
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


# [node] action.set_current_frame
# [feature] tool:set_current_frame
@mcp_handler
def set_current_frame(frame: int):
    """Move Blender to a frame, as scrubbing the timeline does.

    add_pin_keyframe, bake_all_single_frame, bake_group_single_frame and
    get_force_field_settings read the current frame. get_scene_info reports it.
    The frame may lie outside the playback range. Playback, which a finished
    fetch starts, is stopped.

    Refused during a bake, capture, scene encode, Render Animation or Resolve
    Intersections run, or a pending Run or Resume. A negative frame is refused unless the Blender
    preference Allow Negative Frames is on.

    Args:
        frame: Blender frame, -1048574 to 1048574.
    """
    from ...core import encode_progress
    from ...core.limits import MAX_TIMELINE_FRAME, frame_past_timeline_refusal
    from ...i18n.text import iface_
    from ...ui.dynamics.static_deform_ops import frame_walk_refusal

    past = frame_past_timeline_refusal("frame", frame)
    if past:
        raise MCPError(past)
    if frame < -MAX_TIMELINE_FRAME:
        raise MCPError(
            f"frame {frame} is before frame {-MAX_TIMELINE_FRAME}, the first "
            "frame Blender's timeline holds. Nothing was changed."
        )
    reason = frame_walk_refusal()
    # Moving the frame under a staged encode ends it, sending nothing.
    if not reason and encode_progress.is_active():
        reason = iface_("The scene is being encoded; wait for it to finish")
    if reason:
        raise MCPError(f"Cannot set the current frame: {reason}")
    if frame < 0 and not bpy.context.preferences.edit.use_negative_frames:
        raise MCPError(
            f"Cannot set the current frame to {frame}: the timeline takes no "
            "negative frame while the Blender preference Allow Negative Frames "
            "is off. Nothing was changed."
        )
    # Playing on, the timeline would have left the frame before the next call
    # reads it. A call comes from a timer, whose context names no window.
    for window in bpy.context.window_manager.windows:
        if window.screen.is_animation_playing:
            with bpy.context.temp_override(window=window):
                bpy.ops.screen.animation_cancel(restore_frame=False)
    bpy.context.scene.frame_set(frame)
    return {"frame_current": bpy.context.scene.frame_current}


# [node] action.clear_solver
# [feature] tool:clear_solver
@mcp_handler
def clear_solver():
    """Reset the whole solver state to defaults, including scene and material keyframes.

    Groups and settings are reset for the active scene only. Playback is cleared across the .blend:
    objects lose solver caches (modifier and PC2 file), and keyframed pins lose their vertex keyframes.
    Other animation, such as an ungrouped mesh's vertex keyframes, stays.
    Objects held by another scene's group keep theirs.

    Refused, changing nothing, during a bake, capture, scene encode, Render Animation, Resolve Intersections, fetch, or simulation (running or starting).
    So is one that would remove a key from an action linked from another .blend.
    """
    from ...ops.api import solver as solver_api
    from ...ui.solver import solver_cache_delete_refusal

    refusal = solver_cache_delete_refusal()
    if refusal:
        raise MCPError(f"Cannot clear the solver: {refusal}")
    try:
        solver_api.clear()
    except Exception:
        # Groups, pins and settings are reset before the caches are deleted:
        # a cache that cannot be deleted leaves the rest done, so the call
        # leaves the step that takes it back.
        from ..undo_steps import mark_written
        mark_written()
        raise
    return "Solver state cleared"


# ---------------------------------------------------------------------------
# Invisible colliders
# ---------------------------------------------------------------------------


# [node] wall
# [feature] tool:add_invisible_wall
@mcp_handler
def add_invisible_wall(position: list[float], normal: list[float]):
    """Add an invisible wall collider.

    It becomes the last entry of list_invisible_colliders.

    Args:
        position: Wall origin in Blender world space [x, y, z].
        normal: Outward normal [x, y, z], normalized by the solver.
            Refused if zero, or too small for single precision.
    """
    _call(mutation.add_invisible_wall, position, normal)
    return "Invisible wall added"


# [node] sphere
# [feature] tool:add_invisible_sphere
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
        invert: Invert the sphere (contact from inside).
        hemisphere: Keep the lower half, with a cylinder rising from the equator.
    """
    _call(
        mutation.add_invisible_sphere,
        position,
        radius,
        invert=invert,
        hemisphere=hemisphere,
    )
    return "Invisible sphere added"


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_invisible_colliders
@mcp_handler
def list_invisible_colliders():
    """List all invisible colliders in the scene.

    Each has type, name, position, contact gap, friction, thickness, enable_active_duration, and active_duration.
    Walls add normal; spheres add radius, invert, and hemisphere. Names match set_collider_properties.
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


# [node] wall, sphere
# [feature] tool:remove_invisible_collider
@mcp_handler
def remove_invisible_collider(index: int):
    """Remove an invisible collider by index.

    Args:
        index: Zero-based index from list_invisible_colliders.
    """
    _call(mutation.remove_invisible_collider, index)
    return f"Removed collider at index {index}"


# [node] wall, sphere
# [feature] tool:clear_invisible_colliders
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


# [node] merge
# [feature] tool:add_merge_pair
@mcp_handler
def add_merge_pair(object_a: str, object_b: str):
    """Register a merge pair between two objects, without moving or stitching them.

    Transfer refuses the pair until resnap_merge_pair builds its stitch, which moves one object.
    To stitch two objects, use snap_to_vertices instead. list_merge_pairs reports each pair's ``problem``.

    Unstitchable group types (SAND, PDRD, two STATIC) are refused.
    So are objects other than meshes and ROD group curves. Ungrouped objects are accepted.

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
    result = _call(mutation.add_merge_pair, object_a, object_b)
    name_a, name_b, added = result["object_a"], result["object_b"], result["added"]
    return {
        "message": (
            f"Merge pair added: {name_a} <-> {name_b}; resnap_merge_pair "
            "builds its stitch" if added else
            f"{name_a} and {name_b} are already a merge pair; nothing was added"
        ),
        "added": added,
        "object_a": name_a,
        "object_b": name_b,
        "object_a_uuid": result["object_a_uuid"],
        "object_b_uuid": result["object_b_uuid"],
    }


# [node] merge
# [feature] tool:remove_merge_pair
@mcp_handler
def remove_merge_pair(object_a: str, object_b: str):
    """Remove a merge pair by the two object names.

    For deleted objects, use the names list_merge_pairs reports.

    Args:
        object_a: Name of the source object.
        object_b: Name of the target object.
    """
    removed = _call(mutation.remove_merge_pair, object_a, object_b)
    return {
        "message": f"Merge pair removed: {object_a} <-> {object_b}",
        **removed,
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_merge_pairs
@mcp_handler
def list_merge_pairs():
    """List every merge pair with names, UUIDs, and stitch state.

    ``stitch_row_count`` counts stored stitch anchors. At 0 there is no stitch; use resnap_merge_pair.
    Mesh edits drop no anchors; after a vertex count change, ``problem`` asks for a re-snap.
    ``problem`` says why the stitch cannot reach the solver, and Transfer refuses it; else null.
    ``object_a`` and ``object_b`` are current names, else stored names, else "(missing)".
    ``missing`` is true when either object no longer exists.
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
            "weld": bool(p.weld),
            "show_stitch": bool(p.show_stitch),
            "stitch_row_count": pair_stitch_row_count(p),
            "problem": merge_pair_problem(bpy.context.scene, p),
        }
        for p, names in ((p, pair_object_names(p)) for p in state.merge_pairs)
    ]
    return {"pairs": pairs}


# [node] merge
# [feature] tool:clear_merge_pairs
@mcp_handler
def clear_merge_pairs():
    """Remove every merge pair from the scene."""
    _call(mutation.clear_merge_pairs)
    return "All merge pairs cleared"


# ---------------------------------------------------------------------------
# Snap
# ---------------------------------------------------------------------------


# [node] merge.snap
# [feature] tool:snap_to_vertices
@mcp_handler
def snap_to_vertices(object_a: str, object_b: str):
    """Snap object A to object B and stitch them, like the Snap button.

    A moves (B if A is STATIC) until the closest points are a small gap apart, set by contact offsets.
    They become a merge pair stitched near the seam.

    Refused for unstitchable group types, and objects disabled in viewports or excluded from the view layer.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_a: Name of the object that moves (see above).
        object_b: Name of the object it is snapped to.
    """
    if object_a != object_b:
        _call(mutation.refuse_unsnappable, object_a)
        _call(mutation.refuse_unsnappable, object_b)
    name_a, uuid_a = _resolve_name_to_uuid(object_a)
    name_b, uuid_b = _resolve_name_to_uuid(object_b)
    try:
        yield from mutation.snap_to_vertices_steps(name_a, name_b)
    except mutation.MutationError as e:
        raise MCPError(str(e))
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


# [feature] tool:bake_all_animation
@mcp_handler
def bake_all_animation():
    """Bake simulated animation for every dynamic group to Blender keyframes.

    Like Bake All, every assigned mesh and curve then leaves its group, including colliders and unanimated objects.
    Refused if nothing has animation.
    Also refused, changing nothing, if a cache does not fit or cannot be read, or a baked mesh is shared.
    So are keys that would go into an action linked from another .blend.
    Curves needing over 250,000 animation curves (9 per bezier point, 4 per other point) or 50,000,000 keyframes (curves times frames), summed, are refused too.
    Poll get_modal_job_status for the outcome.

    Refused during a bake, deformation capture, scene encode, Render Animation, Resolve Intersections run, or while a fetch or simulation applies frames.
    """
    _refuse_nothing_to_bake()
    # Call via bpy.ops so the operator's modal/confirm flow runs in the
    # correct context; the operator itself skips the confirm dialog when
    # invoked programmatically ('EXEC_DEFAULT').
    with hearing() as said:
        _refuse_cancelled(
            bpy.ops.solver.bake_all_animation("EXEC_DEFAULT"),
            said.refusal(
                "Bake did not start",
                "Bake did not start: no object in an active group can be "
                "baked (a Hair Curves object keeps its solver cache).",
            ),
        )
    return " ".join(["Bake-all initiated", *said.of("WARNING")])


# [feature] tool:bake_all_single_frame
@mcp_handler
def bake_all_single_frame():
    """Bake the current frame as frame 1 for every dynamic group.

    Objects with simulated animation take that pose and leave their group; others stay.
    A mesh takes the solved pose, without modifiers below its simulation cache, which remain.
    Before the Starting Frame it takes its own animation's pose.

    Refused, changing nothing, if any such mesh has shape keys besides Basis, or is viewport-disabled before the Starting Frame.
    Also refused if any cache does not fit or cannot be read, or a mesh is shared.
    Refused during a bake, deformation capture, scene encode, Render Animation, Resolve Intersections run, or while a fetch or simulation applies frames.

    ``unbaked_hair_curves`` names Hair Curves objects left on their solver cache.
    """
    from ...models.groups import iterate_active_object_groups
    from ...ui.dynamics.bake_ops import _hair_curves_left_on_cache

    def listed():
        return sum(
            len(group.assigned_objects)
            for group in iterate_active_object_groups(bpy.context.scene)
        )

    _refuse_nothing_to_bake()
    before = listed()
    try:
        with hearing() as said:
            status = yield Press(bpy.ops.solver.bake_all_single_frame)
    finally:
        # An entry that names no object any more is reported as an error
        # after the others have baked and left their groups.
        if listed() != before:
            mark_written()
    _refuse_cancelled(
        status,
        said.refusal(
            "Nothing was baked",
            "Nothing was baked: no object in an active group carries simulated "
            "animation that can be baked (a Hair Curves object keeps its "
            "solver cache).",
        ),
    )
    baked = before - listed()
    hair = _hair_curves_left_on_cache(bpy.context)
    message = f"Baked a single frame for {baked} object(s)"
    if hair:
        message += f"; not baked, keeping their solver cache: {', '.join(hair)}"
    return {
        "message": message,
        "baked_object_count": baked,
        "unbaked_hair_curves": hair,
    }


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


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_scene_info
@mcp_handler
def get_scene_info():
    """List the current scene's objects, frame range, and groups.

    Start here for a scene you did not create: it shows which objects are already assigned.

    A group's "missing_object_names" are deleted members. The add-on soon drops
    them itself.
    Reports Blender's frame range and, separately, the solver's frame count and fps.
    `blend_file` is the .blend path, empty if never saved. Its stem is what the project-name-from-file button writes.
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


def _identity_of(object_name: str) -> tuple[str, str]:
    """(name, uuid) of a named object, for a look-up: the uuid is "" for an
    object that has none, which no stored record can name. Writes nothing,
    where :func:`_resolve_name_to_uuid` gives such an object one."""
    from ...core.uuid_registry import get_object_uuid

    obj = bpy.data.objects.get(object_name)
    if not obj:
        raise MCPError(f"Object '{object_name}' not found in scene")
    return obj.name, get_object_uuid(obj)


def _resolve_merge_pair(object_a: str, object_b: str):
    """Return the stored merge pair that joins two named objects.

    The stored pair is matched by UUID in either direction, so the caller may
    name the two objects in the order opposite to the one the pair carries.
    """
    from ...models.groups import get_addon_data

    name_a, uuid_a = _identity_of(object_a)
    name_b, uuid_b = _identity_of(object_b)
    from ...models.collection_utils import find_merge_pair_index

    state = get_addon_data(bpy.context.scene).state
    index = find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b) if uuid_a and uuid_b else -1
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


def _require_pair_types(pair, stiffness: bool, weld: bool) -> None:
    """Stitch Stiffness is drawn only for a pair whose two groups' types can
    be stitched, and Weld for one that can be welded, which a change of type
    can end after the pair was added."""
    from ...models.groups import (
        iterate_active_object_groups,
        pair_supports_cross_stitch,
        pair_supports_weld,
    )

    types = {}
    for group in iterate_active_object_groups(bpy.context.scene):
        for assigned in group.assigned_objects:
            types[assigned.uuid] = group.object_type
    type_a = types.get(pair.object_a_uuid, "")
    type_b = types.get(pair.object_b_uuid, "")
    are = f"this pair is {type_a or 'unassigned'} and {type_b or 'unassigned'}"
    if stiffness and not pair_supports_cross_stitch(type_a, type_b):
        _refuse_unshown(
            ["stitch_stiffness"], "for a pair whose two groups can be stitched", are,
        )
    if weld and not pair_supports_weld(type_a, type_b):
        _refuse_unshown(["weld"], "for a pair of two SHELL objects", are)


# [feature] tool:set_merge_pair_properties
@mcp_handler
def set_merge_pair_properties(
    object_a: str,
    object_b: str,
    stitch_stiffness: float | None = None,
    show_stitch: bool | None = None,
    weld: bool | None = None,
):
    """Set one merge pair's stitch stiffness, weld and stitch visualization.

    This ``stitch_stiffness`` is per PAIR, separate from the group parameter in set_group_material_properties.
    It scales the stitch gradient and Hessian directly, without mass or dt normalization. Raise it to hold the seam harder.

    It has no effect while ``stitch_row_count`` is 0 (see list_merge_pairs); use resnap_merge_pair.
    ``weld`` makes a SHELL seam act like the cloth around it. A snapped pair becomes one mesh: both sides need matching vertices, so call resnap_merge_pair.
    A sewn pair keeps its soft stitch and also resists folding once the seam closes. Its pieces may start apart, and every seam needs stride 1.
    Omitted arguments stay unchanged. stitch_stiffness is refused for unstitchable group types and on a welded snapped pair, which has no spring.

    Args:
        object_a: Name of one object in the pair.
        object_b: Name of the other, in either order.
        stitch_stiffness: Stiffness of this pair's stitch, 0 or greater.
        show_stitch: Draw this pair's stitch in the viewport.
        weld: Make the seam bend like the cloth around it.
    """
    if stitch_stiffness is None and show_stitch is None and weld is None:
        raise MCPError("Nothing to set: pass stitch_stiffness, weld or show_stitch")
    # Validate every argument before writing any of them, so a rejected value
    # cannot leave the pair half updated.
    stiffness = (
        None
        if stitch_stiffness is None
        else _checked_stitch_stiffness(stitch_stiffness)
    )

    pair = _resolve_merge_pair(object_a, object_b)
    _require_pair_types(pair, stiffness is not None, weld is not None)
    from ...mesh_ops.merge_ops import pair_is_sewn

    if stiffness is not None and (pair.weld if weld is None else weld) and not pair_is_sewn(pair):
        _refuse_unshown(
            ["stitch_stiffness"], "while weld is off",
            "pass weld false, which the same call may",
        )
    updates = {}
    if weld is not None:
        pair.weld = weld
        updates["weld"] = bool(pair.weld)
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


# [feature] tool:resnap_merge_pair
@mcp_handler
def resnap_merge_pair(object_a: str, object_b: str):
    """Re-snap an existing merge pair to rebuild its stitch.

    Use after mesh edits, or on pairs from add_merge_pair. At ``stitch_row_count`` 0 there is no stitch.
    It MOVES the STORED pair's object A, or B if A is STATIC, regardless of argument order.
    The objects end a small gap apart, set by contact offsets.

    Refused during a deformation capture, bake, Render Animation, Transfer encode, or Resolve Intersections run.

    Args:
        object_a: Name of one object in the pair.
        object_b: Name of the other, in either order.
    """
    from ...core.selected_row import selected_row
    from ...core.uuid_registry import get_object_by_uuid
    from ...mesh_ops.merge_ops import pair_stitch_row_count
    from ...mesh_ops.snap_ops import snap_refusal
    from ...models.collection_utils import find_merge_pair_index
    from ...models.groups import get_addon_data

    pair = _resolve_merge_pair(object_a, object_b)
    # Resolve the objects from the pair's own UUIDs, in the pair's own order.
    # For a pair of one type (shell-shell, solid-solid, rod-rod) that order is
    # what picks the stitch source and target, so it must be the stored order
    # and not the order this call named them in.
    uuid_a, uuid_b = pair.object_a_uuid, pair.object_b_uuid
    obj_a = get_object_by_uuid(uuid_a)
    obj_b = get_object_by_uuid(uuid_b)

    # The button's poll names a job in the way in bpy.ops' own words, so it is
    # said here first, as the run itself says it.
    refusal = snap_refusal()
    if obj_a and obj_b and refusal:
        raise MCPError(refusal)

    state = get_addon_data(bpy.context.scene).state
    index = find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b)
    with hearing() as said, selected_row(
            state, "merge_pairs_index", index, keep=False):
        try:
            status = yield Press(bpy.ops.object.resnap_merge_pair)
        except RuntimeError as e:
            # An ERROR report of the run; a step that raised is not one.
            if str(e).startswith("Error: Python:") or not said.of("ERROR"):
                raise
            status = {"CANCELLED"}
    if "FINISHED" not in status:
        errors = said.of("ERROR")
        raise MCPError(
            "; ".join(errors)
            or f"Re-snap returned {sorted(status)} without reporting a reason"
        )

    pair = state.merge_pairs[find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b)]
    return {
        "message": f"Merge pair re-snapped: {obj_a.name} <-> {obj_b.name}",
        "object_a": obj_a.name,
        "object_b": obj_b.name,
        "object_a_uuid": pair.object_a_uuid,
        "object_b_uuid": pair.object_b_uuid,
        "stitch_row_count": pair_stitch_row_count(pair),
        "report": said.of("INFO"),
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
from ..deferred import Press


def _visualization_report(state) -> dict:
    return {name: bool(getattr(state, name)) for name in _VISUALIZATION_SETTINGS}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_visualization_settings
@mcp_handler
def get_visualization_settings():
    """Report the scene's viewport drawing switches.

    These are hide_pins, hide_arrows, hide_overlay_colors, hide_snaps, hide_pin_operations, preview_gravity_direction, and preview_wind_direction.
    They affect the viewport and capture_viewport_image, not the solver.
    """
    from ...models.groups import get_addon_data

    return {"settings": _visualization_report(get_addon_data(bpy.context.scene).state)}


# [feature] tool:set_visualization_settings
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

    Only passed switches change, immediately; none affects the solver.

    Args:
        hide_pins: Hide pin vertex overlays in all groups.
        hide_arrows: Hide gravity, wind, and velocity arrows.
        hide_overlay_colors: Hide per-group object color tinting.
        hide_snaps: Hide snap lines and merge-pair markers.
        hide_pin_operations: Hide pin operation overlays (spin, move, scale, torque).
        preview_gravity_direction: Draw the gravity direction.
        preview_wind_direction: Draw the wind direction.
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
