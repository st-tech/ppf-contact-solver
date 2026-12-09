# File: job_scene.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scene a modal job runs on. A bake, a deformation capture and a
# re-capture read and write the active scene (its frame, its groups), and
# they last many timer ticks, so a window that is given another scene meanwhile
# would take over the job: the capture would step the other scene's timeline,
# and then put the first scene's frame on it, leaving the first at the frame
# it stopped on. The job remembers the scene it started on; a capture stops
# when another is active, and a bake finishes on its own.

import bpy  # pyright: ignore


def scene_with_uid(uid: int):
    """The scene whose ``session_uid`` is *uid*, or None once it is gone."""
    for scene in bpy.data.scenes:
        if scene.session_uid == uid:
            return scene
    return None


def changed(uid: int, stopped: str) -> str:
    """*stopped* (the translated message that says the job was stopped) once
    the job that started on scene *uid* is no longer on the active scene, or
    "" while it is."""
    if bpy.context.scene.session_uid == uid:
        return ""
    return stopped
