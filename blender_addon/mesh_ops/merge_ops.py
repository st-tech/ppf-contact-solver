# File: merge_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import bpy  # pyright: ignore

from bpy.types import Operator  # pyright: ignore

from ..core import stitch_cache
from ..models.collection_utils import safe_update_index
from ..models.groups import get_addon_data
from ..models.groups import (
    iterate_active_object_groups, pair_supports_weld, unstitchable_pair_refusal,
)
from ..i18n.text import iface_


def _member_types(scene) -> dict:
    """Every object UUID included in an active group, mapped to its group type.

    An excluded entry is left out: the encoder ships no excluded object, so a
    stitch naming one would reach the solver naming an object it does not have.
    """
    types = {}
    for group in iterate_active_object_groups(scene):
        for obj_ref in group.assigned_objects:
            if obj_ref.uuid and obj_ref.included:
                types[obj_ref.uuid] = group.object_type
    return types


def _excluded_from_active_group(scene, uuid) -> bool:
    """True when *uuid* is assigned to an active group but excluded there."""
    return any(
        obj_ref.uuid == uuid and not obj_ref.included
        for group in iterate_active_object_groups(scene)
        for obj_ref in group.assigned_objects
    )


def pair_object_names(pair) -> tuple[str, str, bool]:
    """``(name_a, name_b, missing)`` of a merge pair, as the panel's list
    draws it: each object's current name, else the name stored on the pair,
    else ``(missing)``. ``missing`` is true, and the row carries the error
    icon, when either object no longer resolves by its UUID."""
    from ..core.uuid_registry import get_object_by_uuid

    def _name(uuid, stored):
        obj = get_object_by_uuid(uuid) if uuid else None
        return obj, (obj.name if obj is not None else (stored or "(missing)"))

    obj_a, name_a = _name(pair.object_a_uuid, pair.object_a)
    obj_b, name_b = _name(pair.object_b_uuid, pair.object_b)
    return name_a, name_b, obj_a is None or obj_b is None


def pair_label(pair) -> str:
    """``A <-> B`` for a merge pair, by its objects' current names."""
    name_a, name_b, _missing = pair_object_names(pair)
    return f"{name_a} <-> {name_b}"


def merge_pair_problem(scene, pair, member_types=None):
    """Why *pair*'s stitch cannot reach the solver, or ``None`` when it can.

    THE ONE ANSWER for the Transfer check, the encoder and the panel, so none
    of them can pass a pair another drops. Nothing here writes to the pair: a
    stale or unassigned pair is REFUSED with a reason the artist can act on
    (Re-snap, or remove the pair) rather than cleared or deleted during an
    encode, which is what left a seam missing from the solve with nothing
    saying why. A pair is removed when an object's membership ends
    (``cleanup_group_references_for_object``), not by scanning for it later.
    """
    from ..core.uuid_registry import get_object_by_uuid

    if member_types is None:
        member_types = _member_types(scene)
    if pair.weld and pair_is_sewn(pair):
        from .seam_ops import fold_problem, read_seams

        problem = fold_problem(scene, pair)
        if problem is not None:
            return problem
        for seam in read_seams(pair):
            if seam["stride"] > 1:
                return iface_(
                    "seam '{name}' ties only some of its vertices, and Bends as "
                    "One needs every one; set its stride to 1 or turn it off"
                ).format(name=seam["name"])
    if not pair.object_a_uuid or not pair.object_b_uuid:
        return iface_(
            "one of its objects has no UUID; remove the pair and snap again"
        )
    for uuid, stored in ((pair.object_a_uuid, pair.object_a),
                         (pair.object_b_uuid, pair.object_b)):
        if get_object_by_uuid(uuid) is None:
            return iface_(
                "'{name}' no longer exists; remove the pair"
            ).format(name=stored or iface_("(missing)"))
        if uuid not in member_types:
            obj = get_object_by_uuid(uuid)
            name = obj.name if obj is not None else stored
            if _excluded_from_active_group(scene, uuid):
                return (
                    iface_(
                        "'{name}' is excluded from its group; include it or remove "
                        "the pair"
                    ).format(name=name)
                )
            return (
                iface_(
                    "'{name}' is in no active dynamics group; add it back or "
                    "remove the pair"
                ).format(name=name)
            )
    # A group's Type can change after its object was snapped, and the stored
    # rows then name a pair no snap would build.
    refusal = unstitchable_pair_refusal(
        member_types[pair.object_a_uuid], member_types[pair.object_b_uuid]
    )
    if refusal is not None:
        return iface_("{refusal}; remove the pair").format(refusal=refusal)
    from .seam_ops import seam_problem

    problem = seam_problem(scene, pair)
    if problem is not None:
        return problem
    text = pair.cross_stitch_json
    if not text:
        return iface_("it has no stitch points; click Re-snap or remove the pair")
    facts = stitch_cache.stitch_of(stitch_cache.slot_of(scene, pair), text)
    if facts.error is not None:
        return iface_("its stored stitch cannot be read; click Re-snap")
    if not facts.is_object or facts.is_empty:
        return iface_("it has no stitch points; click Re-snap or remove the pair")
    for uuid, key in ((pair.object_a_uuid, "a_vert_count"),
                      (pair.object_b_uuid, "b_vert_count")):
        expected = getattr(facts, key)
        obj = get_object_by_uuid(uuid)
        if (expected is not None and obj is not None
                and obj.type == "MESH" and len(obj.data.vertices) != expected):
            return (
                iface_(
                    "the mesh of '{object}' changed since the pair was snapped "
                    "({expected} vertices then, {now} now); click Re-snap"
                ).format(
                    object=obj.name,
                    expected=expected,
                    now=len(obj.data.vertices),
                )
            )
    source, target = facts.source_uuid, facts.target_uuid
    if not source or not target:
        return iface_("its stored stitch names no source or target; click Re-snap")
    if source not in member_types or target not in member_types:
        return iface_(
            "its stored stitch names an object outside the pair; click Re-snap"
        )
    if facts.shape == "empty":
        return iface_("it has no stitch points; click Re-snap or remove the pair")
    if facts.shape == "unequal":
        return iface_(
            "its stored stitch has unequal index and weight rows; click Re-snap"
        )
    if facts.shape == "malformed":
        return iface_("its stored stitch rows are malformed; click Re-snap")
    for uuid, points in ((source, facts.source_points),
                         (target, facts.target_points)):
        if member_types.get(uuid) != "SOLID":
            continue
        # A SOLID side is placed on its tetrahedral surface from the points
        # recorded at snap time, which the Blender indices cannot replace.
        if facts.shape == 4 or points != facts.row_count:
            return (
                iface_(
                    "it was snapped before a SOLID side recorded its stitch "
                    "points, so that side cannot be placed on the tetrahedral "
                    "surface; click Re-snap"
                )
            )
    return None


def pair_welds(scene, pair, member_types=None) -> bool:
    """Whether *pair* is solved as one welded mesh: **Weld** is on, it was not
    sewn, and both of its objects are shells."""
    return _weld_on(scene, pair, member_types) and not pair_is_sewn(pair)


def pair_bends(scene, pair, member_types=None) -> bool:
    """Whether the solver bends across the seams of *pair*: **Weld** is on and
    the pair was sewn. Its stitch stays soft, so the pieces may start apart."""
    return _weld_on(scene, pair, member_types) and pair_is_sewn(pair)


def pair_is_sewn(pair) -> bool:
    """Whether *pair* holds tailored seams."""
    from .seam_ops import read_seams

    return bool(read_seams(pair))


def _weld_on(scene, pair, member_types) -> bool:
    if not pair.weld:
        return False
    if member_types is None:
        member_types = _member_types(scene)
    return pair_supports_weld(
        member_types.get(pair.object_a_uuid), member_types.get(pair.object_b_uuid)
    )


def pair_stitch_row_count(pair) -> int:
    """The number of stitch rows a merge pair's stored stitch carries.

    For the panel's count. Whether those rows can ship is
    :func:`merge_pair_problem`'s question. A stored stitch that is not a JSON
    object raises ``ValueError`` naming the pair; an empty one has no rows.
    """
    text = pair.cross_stitch_json
    if not text:
        return 0
    facts = stitch_cache.stitch_of(
        stitch_cache.slot_of(pair.id_data, pair), text,
    )
    if facts.error is not None:
        raise ValueError(
            f"merge pair {pair_label(pair)}: its stored stitch cannot be "
            f"read ({facts.error}); click Re-snap"
        )
    if not facts.is_object:
        raise ValueError(
            f"merge pair {pair_label(pair)}: its stored stitch is not an "
            "object; click Re-snap"
        )
    return facts.row_count


def pair_has_stitch(pair) -> bool:
    """True when a merge pair carries at least one usable cross-stitch row."""
    return pair_stitch_row_count(pair) > 0


# [node] merge
# [feature] op:object.remove_merge_pair
class OBJECT_OT_RemoveMergePair(Operator):
    """Remove the selected merge pair"""

    bl_idname = "object.remove_merge_pair"
    bl_label = "Remove"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        state = get_addon_data(context.scene).state
        index = state.merge_pairs_index
        if 0 <= index < len(state.merge_pairs):
            state.merge_pairs.remove(index)
            state.merge_pairs_index = safe_update_index(index, len(state.merge_pairs))
            from ..ui.dynamics.overlay import apply_object_overlays

            apply_object_overlays()
        return {"FINISHED"}


classes = (OBJECT_OT_RemoveMergePair,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
