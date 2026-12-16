# File: utils.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import bpy  # pyright: ignore

from ...models.groups import get_addon_data
from ..state import ObjectGroup


def unregister_classes(classes) -> None:
    """Unregister *classes* in reverse order, ending their running modals first.

    Blender frees a running modal operator when its class is unregistered
    without calling its cancel(), leaving the cleanup to whoever
    unregisters. Disabling or reloading the add-on mid-operation then left
    the operator's event timer sending TIMER events into the window for the
    rest of the session, and the job it drove marked as running, with
    whatever it had suspended or moved left that way. So every attached
    operator of these classes that has a cancel() runs it here, with its own
    window in the context, as a file load or a closing window would.
    """
    running_types = tuple(classes)
    context = bpy.context
    # Each step is taken whatever the one before raised: a modal whose cancel
    # raises, or a class already gone, left the others running and registered,
    # and the next enable failed with "already registered". The first error
    # is raised at the end.
    first_error = None
    for window in context.window_manager.windows:
        for op in list(window.modal_operators):
            if isinstance(op, running_types) and hasattr(type(op), "cancel"):
                try:
                    with context.temp_override(window=window):
                        op.cancel(bpy.context)
                except Exception as exc:  # noqa: BLE001 - raised after the rest ran
                    first_error = first_error or exc
    for cls in reversed(classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception as exc:  # noqa: BLE001 - raised after the rest ran
            first_error = first_error or exc
    if first_error is not None:
        raise first_error


def get_group_from_index(scene, group_index: int) -> ObjectGroup | None:
    """Return the group at *group_index* if it exists and is active, else None."""
    prop_name = f"object_group_{group_index}"
    group: ObjectGroup | None = getattr(get_addon_data(scene), prop_name, None)
    if group is None or not group.active:
        return None
    return group


def assigned_resolver():
    """``resolve_assigned`` for a loop over many assigned objects.

    A lookup by UUID scans the file, so a loop of them grows with the square
    of the file. This reads the file's objects once, on the first call, and
    answers from that for an object whose UUID no other object carries and
    whose stored name is current; anything else goes to ``resolve_assigned``.
    Make one per loop: it does not follow objects added, removed or renamed
    afterwards.
    """
    from ...core.uuid_registry import get_object_uuid, resolve_assigned

    by_uuid = None

    def resolve(assigned):
        nonlocal by_uuid
        if by_uuid is None:
            by_uuid = {}
            for obj in bpy.data.objects:
                uid = get_object_uuid(obj)
                if uid:
                    by_uuid[uid] = None if uid in by_uuid else obj
        obj = by_uuid.get(assigned.uuid)
        if obj is not None and obj.name == assigned.name:
            return obj
        return resolve_assigned(assigned)

    return resolve


def get_assigned_by_selection_uuid(group: ObjectGroup, selection_attr: str):
    """Return the AssignedObject whose uuid matches ``group.<selection_attr>``.

    Used by the Velocity/Collision-Window sub-panels which store the active
    object as a UUID string on the group rather than as a positional index.
    Returns None if nothing is selected or the uuid is stale.
    """
    sel_uuid = getattr(group, selection_attr, "") or ""
    if not sel_uuid or sel_uuid == "NONE":
        return None
    for assigned in group.assigned_objects:
        if assigned.uuid == sel_uuid:
            return assigned
    return None


def reset_object_display(obj):
    """Reset an object's viewport display color to the default white.

    The Wireframe and All Edges overlays are the user's and are not touched.
    """
    obj.color = (1.0, 1.0, 1.0, 1.0)


def cleanup_group_references_for_object(group: ObjectGroup, object_uuid: str):
    """Drop everything on *group* that names *object_uuid*.

    Called at the moment an object's membership ends, by every path that
    disowns one, so no list on the group outlives the assignment it was
    written against. A reference left behind would be shown in a panel and
    would silently start meaning a different object once the group's slot
    was reused.
    """
    cleanup_group_references_for_objects(group, {object_uuid})


def cleanup_group_references_for_objects(group: ObjectGroup, object_uuids: set):
    """:func:`cleanup_group_references_for_object` for several objects at once.

    A path that ends many memberships calls this once: called per object, each
    call walked every pin of the group, and baking 1000 pinned objects spent
    5 s of one click there.
    """
    if not object_uuids:
        return
    cleanup_pin_vertex_groups_for_objects(group, object_uuids)
    cleanup_intersection_allowances_for_objects(group, object_uuids)
    cleanup_merge_pairs_for_objects(group.id_data, object_uuids)


def cleanup_unmigrated_references(group: ObjectGroup, object_name: str):
    """Drop what names *object_name* and, like its record, has no UUID.

    An empty UUID matches every reference that was never migrated, so these
    are found by the name they are still kept under.
    """
    from ...models.collection_utils import safe_update_index
    from ...models.groups import decode_vertex_group_identifier, get_addon_data

    if not object_name:
        return
    pins = group.pin_vertex_groups
    for index in reversed(range(len(pins))):
        if pins[index].object_uuid or not pins[index].name:
            continue
        if decode_vertex_group_identifier(pins[index].name)[0] == object_name:
            pins.remove(index)
    group.pin_vertex_groups_index = safe_update_index(
        group.pin_vertex_groups_index, len(pins)
    )
    state = get_addon_data(group.id_data).state
    for index in reversed(range(len(state.merge_pairs))):
        pair = state.merge_pairs[index]
        if (pair.object_a == object_name and not pair.object_a_uuid) or (
            pair.object_b == object_name and not pair.object_b_uuid
        ):
            state.merge_pairs.remove(index)
    state.merge_pairs_index = safe_update_index(
        state.merge_pairs_index, len(state.merge_pairs)
    )


def cleanup_merge_pairs_for_objects(scene, object_uuids: set):
    """Remove every merge pair naming one of *object_uuids* from *scene*.

    A pair stitches two group members, so it ends with either membership.
    Removed here, when the membership ends, rather than found stale at the
    next Transfer, which refuses a pair naming an object outside every group.
    """
    from ...models.collection_utils import safe_update_index
    from ...models.groups import get_addon_data

    state = get_addon_data(scene).state
    gone = [
        index for index, pair in enumerate(state.merge_pairs)
        if pair.object_a_uuid in object_uuids or pair.object_b_uuid in object_uuids
    ]
    for index in reversed(gone):
        state.merge_pairs.remove(index)
    state.merge_pairs_index = safe_update_index(
        state.merge_pairs_index, len(state.merge_pairs)
    )


def cleanup_intersection_allowances_for_objects(group: ObjectGroup, object_uuids: set):
    """Remove *object_uuids* from every intersection-allowance subset."""
    from ...models.intersection_allowances import (
        INTERSECTION_ALLOWANCES,
        allowance_objects,
    )
    from ...models.collection_utils import safe_update_index

    for spec in INTERSECTION_ALLOWANCES:
        collection = allowance_objects(group, spec)
        gone = [
            index for index, item in enumerate(collection)
            if item.uuid in object_uuids
        ]
        for index in reversed(gone):
            collection.remove(index)
        if gone:
            setattr(
                group,
                spec.index_prop,
                safe_update_index(getattr(group, spec.index_prop), len(collection)),
            )


def cleanup_pin_vertex_groups_for_objects(group: ObjectGroup, object_uuids: set):
    """Remove pin vertex groups that reference the specified objects (by UUID)."""
    gone = [
        index for index, pin in enumerate(group.pin_vertex_groups)
        if pin.object_uuid in object_uuids
    ]
    # From the end, so a removal moves no row still to be removed.
    for index in reversed(gone):
        group.pin_vertex_groups.remove(index)

    if group.pin_vertex_groups_index >= len(group.pin_vertex_groups):
        group.pin_vertex_groups_index = max(0, len(group.pin_vertex_groups) - 1)
