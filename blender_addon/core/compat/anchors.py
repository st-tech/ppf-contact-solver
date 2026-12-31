# File: core/compat/anchors.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The frame-1 anchor an older add-on kept as keyframes."""

import numpy

from ..utils import get_id_fcurves, keyframe_frames


def anchored_by_frame_one_key(obj) -> bool:
    """True when *obj*'s data keys its points' ``co`` at frame 1.

    A curve anchors on ``splines[N].co``, and a mesh file saved before the
    anchor marker carries it as a frame-1 key on each pinned vertex.

    The literal 1 is deliberate and does NOT follow the Starting Frame
    setting: when these files were saved every solve started at frame 1, so 1
    is where their anchor key sits. Only the data-block's own slot counts: an
    action shared with another mesh or curve holds that one's anchor keys
    under its own slot.
    """
    prefix = {"MESH": "vertices[", "CURVE": "splines["}.get(obj.type)
    if prefix is None:
        return False
    return any(
        fc.data_path.startswith(prefix)
        and (numpy.rint(keyframe_frames(fc)) == 1).any()
        for fc in get_id_fcurves(obj.data)
    )
