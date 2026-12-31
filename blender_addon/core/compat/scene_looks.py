# File: core/compat/scene_looks.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The finished view's look, which an older file kept on the scene."""

import json

from ...models.groups import get_addon_data


def take_scene_look(scene) -> int:
    """Give the views of an older file, where the scene held the look, that
    look. Returns how many there were."""
    from ...mesh_ops.finished_ops import LOOK, MARK, _write_look, finished_views

    old = [view for view in finished_views(scene) if "look" not in json.loads(view[MARK])]
    state = get_addon_data(scene).state
    for view in old:
        view[MARK] = json.dumps({**json.loads(view[MARK]), "look": True})
        _write_look(view.ppf_finished, {name: getattr(state, "finished_" + name) for name in LOOK})
    return len(old)


def note_scene_look(scene) -> str:
    """The load step."""
    moved = take_scene_look(scene)
    return f"the look of {moved} finished view(s)" if moved else ""
