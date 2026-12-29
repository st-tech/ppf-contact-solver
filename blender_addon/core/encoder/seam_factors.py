# File: seam_factors.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the layers along seams and turned edges multiply the stiffness of a shell
# by, one factor for each vertex. The frontend multiplies last, after the
# keyframes and the spatial maps of the same parameter (``core/seam_layers.py``).

import numpy as np

from .. import seam_layers
from ..numpy_mesh_utils import edge_vertex_indices

_BENDING = ("bend", "bend-warp", "bend-weft")
_STRETCH = ("young-mod",)


def encode_material_factor_steps(scene, groups):
    """``{group_uuid: {solver_key: {object_uuid: [factor per vertex]}}}``, for the
    pieces with a seam allowance or a turned edge that counts in the solve.
    A generator (``steps.drain``) with a step after each such piece."""
    from ...mesh_ops import finished_ops, seam_ops, turn_edge_ops
    from ..uuid_registry import get_object_by_uuid

    seams = seam_ops.seam_strips(scene)
    out = {}
    for group in groups:
        if group.object_type != "SHELL":
            continue
        for assigned in group.assigned_objects:
            obj = get_object_by_uuid(assigned.uuid) if assigned.included else None
            if obj is None or obj.type != "MESH":
                continue
            strips = seams.get(obj.name, []) + turn_edge_ops.solve_strips(obj)
            if not strips:
                continue
            flat = seam_ops._piece_arrays(scene, obj)[1]
            bend, stretch = seam_layers.factors(flat, edge_vertex_indices(obj.data), finished_ops._parts(obj), strips)
            here = out.setdefault(group.uuid, {})
            for keys, values in ((_BENDING, bend), (_STRETCH, stretch)):
                for key in keys:
                    here.setdefault(key, {})[assigned.uuid] = values.tolist()
            yield
    return out
