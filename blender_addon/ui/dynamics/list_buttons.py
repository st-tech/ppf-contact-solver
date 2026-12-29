# File: list_buttons.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# When a list's Remove and move buttons can act.
#
# The operators behind them refuse (or do nothing) when the list's selected
# row is not a row, or when a move would leave the list. The panels grey the
# button under the same test, so a lit button always acts.


def can_remove(collection, index: int) -> bool:
    """True when *index* names a row of *collection*."""
    return 0 <= index < len(collection)


def can_move(collection, index: int, direction: int) -> bool:
    """True when the row at *index* has a row to swap with at *direction*."""
    return can_remove(collection, index) and can_remove(collection, index + direction)


def some_row_acts(scene, rows_of, move: bool = False) -> bool:
    """True when some active group has a list row the button could act on.

    An operator's poll sees the context, not the ``group_index`` of the button
    that was drawn, so it answers for the scene: lit when any group's list
    offers the action, which is exactly the panel's greying when the scene
    holds one group. *rows_of* maps a group to its ``(collection, index)``
    lists. *move* asks for a row with a neighbour in either direction.
    """
    from ...models.groups import iterate_active_object_groups

    for group in iterate_active_object_groups(scene):
        for collection, index in rows_of(group):
            if move:
                if can_move(collection, index, -1) or can_move(collection, index, 1):
                    return True
            elif can_remove(collection, index):
                return True
    return False


# The lists each button of a group's panel acts on, as the panel draws them.

def velocity_rows(group):
    from .utils import get_assigned_by_selection_uuid

    assigned = get_assigned_by_selection_uuid(group, "velocity_object_selection")
    if assigned is not None:
        yield assigned.velocity_keyframes, assigned.velocity_keyframes_index


def collision_window_rows(group):
    from .utils import get_assigned_by_selection_uuid

    assigned = get_assigned_by_selection_uuid(group, "collision_window_object_selection")
    if assigned is not None:
        yield assigned.collision_windows, assigned.collision_windows_index


def static_op_rows(group):
    index = group.assigned_objects_index
    if can_remove(group.assigned_objects, index):
        assigned = group.assigned_objects[index]
        yield assigned.static_ops, assigned.static_ops_index


def pin_group_rows(group):
    yield group.pin_vertex_groups, group.pin_vertex_groups_index


def pin_operation_rows(group):
    if can_remove(group.pin_vertex_groups, group.pin_vertex_groups_index):
        pin = group.pin_vertex_groups[group.pin_vertex_groups_index]
        yield pin.operations, pin.operations_index


def material_map_rows(group):
    yield group.material_maps, group.material_maps_index


def material_map_sample_rows(group):
    if can_remove(group.material_maps, group.material_maps_index):
        entry = group.material_maps[group.material_maps_index]
        yield entry.samples, entry.samples_index
