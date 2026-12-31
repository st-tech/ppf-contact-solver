# File: core/compat/caches.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Solve caches an older add-on wrote under the object's name."""

import os

from ..pc2 import move_cache_file


def carry_name_keyed_cache(obj, legacy: str, target: str) -> None:
    """Rename the cache at *legacy* to *target*, the UUID's name.

    A file that cannot be renamed raises ``OSError`` naming both paths, with
    the file left where it was. Going on with the UUID name would read no
    cache at all, and the next frame written would start an empty one beside
    the solve the old file holds.
    """
    if os.path.exists(target) or legacy == target or not os.path.exists(legacy):
        return
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        move_cache_file(legacy, target)
    except OSError as exc:
        raise OSError(
            f"the solver cache of '{obj.name}' at {legacy} could not be "
            f"renamed to {target}, the name it is kept under now: {exc}"
        ) from exc
