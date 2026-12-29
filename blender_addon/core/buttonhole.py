# File: core/buttonhole.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A worked buttonhole, drawn flat in meters: it begins at the origin, where the
# button sits, and runs along x. Threads lie side by side round a slit that is a
# little open and dark inside. A bar closes its end. For a thick cloth it begins
# with a round eye, else with a second bar.

import numpy as np

# Two threads lie this many diameters apart. How wide the slit and how large the radius
# of the eye is, as a share of the lip.
PITCH, SLIT, EYE = 0.95, 0.45, 1.0
# Across a thread, in diameters: where, and how high.
_ACROSS = np.array([[-0.5, -0.25], [-0.3, 0.15], [0.0, 0.25], [0.3, 0.15], [0.5, -0.25]])
# Along a thread, from the slit outward: where, as a share of the lip, and how high, in
# diameters. It comes out of the slit and ends in the cloth.
_ALONG = np.array([[0.0, -0.15], [0.15, 0.225], [0.5, 0.3], [0.85, 0.175], [1.0, -0.6]])
# The same of a bar, from one side to the other.
_BAR = np.array([[-1.0, -0.9], [-0.9, 0.05], [-0.6, 0.3], [0.0, 0.35], [0.6, 0.3], [0.9, 0.05], [1.0, -0.9]])
_HIGHER, _BARS, _OVER = 0.45, 6, 0.25     # a bar lies higher, in diameters, has so many threads, and reaches so far beyond the lips
_FLOOR = 0.00005                  # the dark in the slit lies this far over the cloth, in meters
# Sewn by hand, at the full strength: how much longer a thread gets, as a share of the
# lip, and how far its end goes aside, as a share of the distance to the next.
_LONGER, _ASIDE = 0.18, 0.35


def least(width, eye) -> float:
    """The shortest buttonhole with lips *width* wide."""
    return (3.0 + 2.0 * EYE) * width if eye else 3.0 * width


def worked(long, eye=True, width=0.0016, thread=0.0004, seed=0) -> tuple:
    """``(points, faces, dark, by hand)`` of a buttonhole *long* meters from the middle of
    its eye, or from its first bar, to the last bar. *width* is that of a lip. *dark* tells
    the faces in the slit, and *by hand* how far each point moves when sewn by hand."""
    half, round_, pitch = 0.5 * SLIT * width, EYE * width, PITCH * thread
    random = np.random.default_rng(seed)
    begin = np.sqrt(round_**2 - half**2) if eye else 0.0
    count = max(int(round((long - begin) / pitch)), 2)
    x = begin + (np.arange(count) + 0.5) / count * (long - begin)
    starts = [np.stack([x, np.full(count, side * half)], axis=1) for side in (1.0, -1.0)]
    ways = [np.tile([0.0, side], (count, 1)) for side in (1.0, -1.0)]
    if eye:
        # They fan out round the eye, and lie as close as on the lips near its edge.
        first = np.arcsin(half / round_)
        turn = 2.0 * (np.pi - first)
        count = int(round(turn * (round_ + 0.35 * width) / pitch))
        angle = first + (np.arange(count) + 0.5) / count * turn
        ways.append(np.stack([np.cos(angle), np.sin(angle)], axis=1))
        starts.append(round_ * ways[-1])
    starts, ways = np.concatenate(starts), np.concatenate(ways)
    lips = _threads(starts, ways, width, thread)
    ends = [long] if eye else [0.0, long]
    at = np.concatenate([end + (np.arange(_BARS) - 0.5 * (_BARS - 1)) * pitch for end in ends])
    bars = np.empty((len(at), len(_BAR), len(_ACROSS), 3))
    bars[..., 0] = at[:, None, None] - thread * _ACROSS[:, 0]
    bars[..., 1] = (half + (1.0 + _OVER) * width) * _BAR[:, :1]
    bars[..., 2] = thread * (_BAR[:, 1:] + _ACROSS[:, 1] + _HIGHER)
    floor, bottom = _slit(long, half, round_ if eye else 0.0)
    parts = [lips.reshape(-1, 3), bars.reshape(-1, 3), floor]
    faces = [_faces(*lips.shape[:2]), _faces(*bars.shape[:2]) + len(parts[0]), bottom + len(parts[0]) + len(parts[1])]
    move = np.zeros((sum(map(len, parts)), 3))
    move[:len(parts[0])] = _by_hand(lips, ways, width, pitch, random).reshape(-1, 3)
    faces = np.concatenate(faces)
    return np.concatenate(parts), faces, np.arange(len(faces)) >= len(faces) - len(bottom), move


def _threads(starts, ways, width, thread) -> np.ndarray:
    """``(M, along, across, 3)``: a thread from each of *starts* along *ways*."""
    aside = np.stack([-ways[:, 1], ways[:, 0]], axis=1)
    out = np.empty((len(starts), len(_ALONG), len(_ACROSS), 3))
    out[..., :2] = (starts[:, None, None] + width * _ALONG[None, :, None, :1] * ways[:, None, None]
                    + thread * _ACROSS[None, None, :, :1] * aside[:, None, None])
    out[..., 2] = thread * (_ALONG[:, 1:] + _ACROSS[:, 1])
    return out


def _faces(count, along) -> np.ndarray:
    """The faces of *count* threads of *along* rings, that look away from the cloth."""
    n = len(_ACROSS)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(along - 1), np.arange(n - 1), indexing="ij"))
    one = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], axis=1)
    return (np.arange(count)[:, None, None] * along * n + one).reshape(-1, 4)


def _slit(long, half, round_) -> tuple:
    """``(points, faces)`` of the dark in the slit, and in the eye of the radius *round_*:
    slices across it, close enough together to bend with the cloth."""
    x = np.arange(-round_, long, 0.0005)
    x = np.append(x[x < long - 1e-5], long)
    wide = np.sqrt(np.maximum(round_**2 - x**2, 0.0))
    wide = 1.15 * np.maximum(np.where(x < 0.0, wide, np.maximum(wide, half)), 1e-5)        # its edge lies under the threads
    points = np.stack([np.repeat(x, 2), np.stack([-wide, wide], axis=1).ravel(), np.full(2 * len(x), _FLOOR)], axis=1)
    k = 2 * np.arange(len(x) - 1)
    return points, np.stack([k, k + 2, k + 3, k + 1], axis=1)


def _by_hand(points, ways, width, pitch, random) -> np.ndarray:
    """How far the threads round the slit move: some reach farther out, some lie askew."""
    longer, aside = np.clip(random.normal(size=(2, len(points))), -1.5, 1.5)[..., None, None, None]
    left = np.stack([-ways[:, 1], ways[:, 0]], axis=1)[:, None, None]
    out = np.zeros_like(points)
    out[..., :2] = _ALONG[None, :, None, :1] * (_LONGER * width * longer * ways[:, None, None] + _ASIDE * pitch * aside * left)
    return out
