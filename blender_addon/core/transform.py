# File: transform.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import numpy as np

from mathutils import Matrix  # pyright: ignore
from ..i18n.text import iface_


def _swap_axes(v) -> list[float]:
    """Convert a direction from Blender (Z-up) to solver (Y-up) coordinates.

    Use for directions only (gravity, wind, spin axis, normals).
    For positions, use ``_to_solver()`` instead.
    """
    return [float(v[0]), float(v[2]), float(-v[1])]


def _to_solver(v) -> list[float]:
    """Convert a position from Blender world space to solver space.

    Axis swap only (Z-up → Y-up).  Use for any absolute coordinate
    (centers, wall/sphere positions, deltas, etc.).
    """
    return [float(v[0]), float(v[2]), float(-v[1])]


def _to_blender(v) -> list[float]:
    """Inverse of ``_to_solver`` / ``_swap_axes`` (solver Y-up → Blender Z-up).

    Use for any solver-space coordinate or direction that must be mapped
    back into Blender world space (overlay positions, spin/torque axes).
    """
    return [float(v[0]), float(-v[2]), float(v[1])]


def _normalize_and_scale(direction, strength, what: str) -> list[float]:
    """Normalize a direction vector and multiply by strength.

    A zero-length direction has no normal, so it can carry only a zero
    strength. With a nonzero one it is refused, naming ``what``: dropping the
    magnitude would ship a wind, a velocity or a spin the artist set to
    nothing, with no sign anything was lost.
    """
    d = np.array([float(direction[i]) for i in range(3)], dtype=np.float64)
    norm = np.linalg.norm(d)
    if norm > 0:
        d = d / norm
    elif float(strength) != 0.0:
        raise ValueError(
            iface_(
                "{what} has a zero-length direction but a magnitude of {strength}; "
                "give it a direction"
            ).format(what=what, strength=float(strength))
        )
    return (d * float(strength)).tolist()


def zup_to_yup():
    return Matrix(((1, 0, 0, 0), (0, 0, 1, 0), (0, -1, 0, 0), (0, 0, 0, 1)))


def world_matrix(obj):
    return zup_to_yup() @ obj.matrix_world if obj else Matrix.Identity(4)


def inv_world_matrix(obj):
    return world_matrix(obj).inverted() if obj else Matrix.Identity(4)
