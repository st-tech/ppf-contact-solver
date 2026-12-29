# File: collection_utils.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
def sort_keyframes_by_frame(keyframes):
    """Sort a Blender keyframe collection in-place by frame number (insertion sort)."""
    n = len(keyframes)
    idx = n - 1
    while idx > 0 and keyframes[idx].frame < keyframes[idx - 1].frame:
        keyframes.move(idx, idx - 1)
        idx -= 1
    return idx


def validate_no_duplicate_frame(keyframes, frame, what="Keyframe"):
    """Raise ValueError if a keyframe at the given frame already exists.

    *what* names the entry in the message, for a list whose rows are not
    keyframes (a material map's weight samples).
    """
    for kf in keyframes:
        if kf.frame == frame:
            raise ValueError(f"{what} at frame {frame} already exists")


def index_range(count):
    """The valid indices of a list of *count* rows, for a refusal's text:
    ``0..2`` for three rows, and a plain statement for none, which has no
    index to name (``0..-1`` is no range)."""
    return f"0..{count - 1}" if count > 0 else "the list is empty"


def safe_update_index(current_index, new_length):
    """Return a valid index after collection size changes."""
    return min(current_index, max(0, new_length - 1))


def index_after_removal(current_index, removed, new_length):
    """The index of the row that was selected, after the rows at *removed*
    (indices in the old list) were taken out.

    A removal below the selected row moves it up by one place per row, so the
    same index named the next row. When the selected row itself went, the
    row that took its place is selected, kept within the list."""
    shifted = current_index - sum(1 for index in removed if index < current_index)
    return min(max(0, shifted), max(0, new_length - 1))


def find_merge_pair_index(merge_pairs, uuid_a, uuid_b):
    """Index of the first merge pair joining the objects *uuid_a* and *uuid_b*,
    in either order, or -1 when none does. Matching by UUID keeps it
    rename-safe."""
    for i, pair in enumerate(merge_pairs):
        if (pair.object_a_uuid == uuid_a and pair.object_b_uuid == uuid_b) or (
            pair.object_a_uuid == uuid_b and pair.object_b_uuid == uuid_a
        ):
            return i
    return -1


def generate_unique_name(prefix, existing_names):
    """Generate 'Prefix N' name that doesn't collide with existing_names."""
    i = 1
    while f"{prefix} {i}" in existing_names:
        i += 1
    return f"{prefix} {i}"


def collider_keyframe_states(item) -> list:
    """``(position, radius)`` an invisible collider holds at each keyframe, as
    the encoder reads them: the first one is the collider's own state and a
    held one repeats the one before it, so neither's stored fields count."""
    states = []
    position, radius = tuple(item.position), item.radius
    for i, kf in enumerate(item.keyframes):
        if i and not kf.use_hold:
            position, radius = tuple(kf.position), kf.radius
        states.append((position, radius))
    return states
