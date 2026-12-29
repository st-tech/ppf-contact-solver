# File: addon_host_tests/_buttonhole_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later

"""A worked buttonhole (``core.buttonhole``). No Blender needed."""

import importlib.util
import os

import numpy as np
import pytest

CORE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "blender_addon", "core")
spec = importlib.util.spec_from_file_location("buttonhole", os.path.join(CORE, "buttonhole.py"))
buttonhole = importlib.util.module_from_spec(spec)
spec.loader.exec_module(buttonhole)

LIP = 0.0016
HALF = 0.5 * buttonhole.SLIT * LIP


@pytest.mark.parametrize("eye", [True, False])
def test_threads_lie_close_round_an_open_dark_slit(eye):
    points, faces, dark, move = buttonhole.worked(0.028, eye)
    assert points.shape == move.shape and faces.max() == len(points) - 1 and len(dark) == len(faces)
    a, b, c, d = (points[faces[:, k]] for k in range(4))
    assert (np.cross(c - a, d - b)[:, 2] > -1e-15).all()                     # all look away from the cloth
    thread = np.zeros(len(points), dtype=bool)
    thread[np.unique(faces[~dark])] = True
    # Halfway along nothing but the dark lies in the slit, and threads lie on both sides of it.
    near = np.abs(points[:, 0] - 0.015) < 0.002
    sides = points[near & thread][:, 1]
    assert dark.any() and np.abs(sides).min() > HALF - 1e-9
    assert np.isclose(sides.max(), HALF + LIP) and np.isclose(sides.min(), -HALF - LIP)
    # Two threads are closer than one is wide, and the whole is flat.
    assert buttonhole.PITCH < 1.0 and 0.0001 < points[:, 2].max() < 0.0005
    # A bar at the end, wider than the lips; without an eye one at the beginning too.
    wide = np.abs(points[:, 1]) > HALF + 1.2 * LIP
    assert (wide & (np.abs(points[:, 0] - 0.028) < 0.0015)).any()
    assert eye or (wide & (np.abs(points[:, 0]) < 0.0015)).any()
    assert (points[:, 0].min() < -1.9 * LIP) == eye


def test_by_hand_the_threads_are_uneven_but_the_slit_keeps_its_edge():
    points, _faces, _dark, move = buttonhole.worked(0.02, eye=False, seed=5)
    assert 0.0001 < np.linalg.norm(move, axis=1).max() < 0.0007 and (move[:, 2] == 0.0).all()
    edge = np.isclose(np.abs(points[:, 1]), HALF)
    assert edge.any() and (move[edge] == 0.0).all()
    assert np.array_equal(move, buttonhole.worked(0.02, eye=False, seed=5)[3])
    assert not np.array_equal(move, buttonhole.worked(0.02, eye=False, seed=6)[3])
