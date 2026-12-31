# File: core/compat/seam_runs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Seams stored before a run had to follow edges stay usable.

Earlier releases sewed any vertices, such as 0, 2, 4. ``add_seam`` refuses a
new run like that, and lets through one the pair already holds, which sewing
it again or rebuilding a pair's seams hands back.
"""

from contextlib import contextmanager
from contextvars import ContextVar

# The runs being sewn again, empty outside a ``sewing_again`` block.
_held: ContextVar = ContextVar("ppf_held_seam_runs", default=())


def _same(x, y) -> bool:
    x, y = list(x), list(y)
    return x == y or x == y[::-1]


@contextmanager
def sewing_again(seams):
    """Let the runs of *seams* (``a`` and ``b`` of each) be sewn again, for a
    caller that takes a pair's seams off before it sews them back."""
    runs = tuple(list(seam[side]) for seam in seams for side in "ab")
    token = _held.set(_held.get() + runs)
    try:
        yield
    finally:
        _held.reset(token)


def is_held(run, seams) -> bool:
    """Whether *run* is one a caller is sewing again, or one of *seams*."""
    stored = [seam[side] for seam in seams for side in "ab"]
    return any(_same(run, old) for old in [*_held.get(), *stored])
