# File: core/frame_mark.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The timeline position a step puts back after it moved the frame.


def frame_mark(scene) -> tuple[int, float]:
    """The whole position of *scene*'s timeline: the frame and the subframe.

    A timeline can rest between two frames (the timeline's Show Subframe), and
    ``frame_set`` with a whole frame puts the subframe at zero, so a step that
    saved only ``frame_current`` and put it back moved the artist's playhead.
    """
    return scene.frame_current, scene.frame_subframe


def at_mark(scene, mark: tuple[int, float]) -> bool:
    """Whether *scene*'s timeline is already at *mark*."""
    return frame_mark(scene) == mark


def restore_mark(scene, mark: tuple[int, float]) -> None:
    """Put *scene*'s timeline back at *mark*."""
    scene.frame_set(mark[0], subframe=mark[1])


def unkeyed_change(scene) -> str:
    """The name of what a step of *scene*'s timeline would change for good, or ``""``:
    an animated value that was set by hand and is not keyed. A value that one of the
    curve's keys holds is not lost. NLA strips are not looked into."""
    import bpy  # pyright: ignore

    from .utils import get_id_fcurves

    now = scene.frame_current_final
    for prop in bpy.data.bl_rna.properties:
        if prop.type != "COLLECTION":
            continue
        for owner in getattr(bpy.data, prop.identifier):
            for held in (owner, getattr(owner, "node_tree", None)):
                data = getattr(held, "animation_data", None)
                if data is None or data.action is None or len(data.nla_tracks):
                    continue
                if any(_is_set_by_hand(held, curve, now) for curve in get_id_fcurves(held)):
                    return owner.name
    return ""


def _is_set_by_hand(held, curve, now) -> bool:
    if curve.mute or not curve.is_valid or (curve.group is not None and curve.group.mute):
        return False
    value = held.path_resolve(curve.data_path)
    if hasattr(value, "__len__") and not isinstance(value, (str, set)):
        value = value[curve.array_index]
    if not isinstance(value, (bool, int, float)):
        # The name of a choice, which has no number to compare.
        return False
    value = float(value)

    def same(other):
        return abs(value - other) <= 1e-5 * max(1.0, abs(value))

    # A whole number is cut from what the curve gives.
    return not (same(curve.evaluate(now)) or same(int(curve.evaluate(now)))
                or any(same(key.co[1]) for key in curve.keyframe_points))
