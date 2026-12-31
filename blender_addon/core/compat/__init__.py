# File: core/compat/__init__.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Everything that lets an older file, profile or script keep working.

A ``.blend``, node graph, profile or Python script that worked with a released
add-on must open, transfer and run with this one. All the code that reads data
or a call in an older form lives in this package, and every such change has an
entry in :mod:`.registry` naming the test that covers it.
``addon_host_tests/_compat_is_central_.py`` holds both rules.

One entry point carries a scene forward, :func:`migrate_new_scenes`, run when a
file opens, when a scene is appended or linked, and again after undo or redo.
Profiles go through :mod:`.profiles`, tool and operator calls through
:mod:`.api`.

``DATA_VERSION`` is stamped on each scene carried forward. A change that the
stored data itself shows (a key no property reads any more) needs no version:
its step looks for that data every time. A change that the data cannot show,
such as a new default for a value the file never stored, runs only on a scene
stamped older than the change, so raise the number with such a change.
"""

from __future__ import annotations

from .registry import ENTRIES, STAGES

DATA_VERSION = 3

# A raw custom property of the scene, so it needs no property of the add-on and
# survives being opened by a build that does not know it.
VERSION_KEY = "ppf_contact_solver_data_version"


def scene_version(scene) -> int:
    """The data version *scene* was last carried to; 0 for a file that no
    stamping add-on has opened."""
    return int(scene.get(VERSION_KEY, 0))


def stamp_scene(scene) -> None:
    if scene.library is None and scene.override_library is None \
            and scene_version(scene) < DATA_VERSION:
        scene[VERSION_KEY] = DATA_VERSION


def migrate_scene(scene, console) -> list:
    """Carry one scene's older saved state forward.

    Returns what failed, one sentence each, after telling the console. A scene
    with a failure keeps its stamp, so the next open tries again.
    """
    label = f"[auto-migrate] scene '{scene.name}'"
    failures = []
    version = scene_version(scene)
    if version > DATA_VERSION:
        console.write(
            f"{label}: saved by a newer add-on (data version {version}, this "
            f"one writes {DATA_VERSION}); settings it added are not read"
        )
    for stage in STAGES:
        steps = [e for e in ENTRIES if e.stage == stage
                 and (e.before == 0 or version < e.before)]
        moved = []
        try:
            for entry in steps:
                said = entry.run(scene)
                if said:
                    moved.append(said)
        except Exception as exc:  # noqa: BLE001 - collected and raised by the caller
            text = f"{label}: {stage} failed: {type(exc).__name__}: {exc}"
            console.write(text)
            failures.append(text)
        if moved:
            console.write(f"{label}: {'; '.join(moved)}")
    if not failures:
        stamp_scene(scene)
    return failures


# The scenes this session has carried forward (``Scene.session_uid``): a scene
# appended or linked from an older file arrives with its legacy keys and fires
# no load_post, so a timer migrates every scene it has not seen.
_migrated_scene_uids: set = set()


def migrate_new_scenes(console) -> list:
    """Migrate each scene not migrated yet; returns what failed."""
    import bpy  # pyright: ignore

    failures = []
    for scene in list(bpy.data.scenes):
        if scene.session_uid in _migrated_scene_uids:
            continue
        _migrated_scene_uids.add(scene.session_uid)
        failures += migrate_scene(scene, console)
    return failures


def forget_migrated_scenes() -> None:
    """Look at every scene again: after a file load, and after undo or redo,
    which restore a scene as an earlier step held it, legacy keys included,
    under the session_uid it had. A scene already carried forward has nothing
    left to migrate."""
    _migrated_scene_uids.clear()
