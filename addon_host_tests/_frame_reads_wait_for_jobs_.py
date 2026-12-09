# File: addon_host_tests/_frame_reads_wait_for_jobs_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A button that keys, places or records "the current frame" waits for the jobs
# that step the frame.
#
# A bake, a capture and Render Animation move the scene's current frame across
# timer ticks, so Add Keyframe, Add checkpoint or Add Map Sample pressed
# meanwhile lands on a frame nobody chose. Every operator whose execute reads
# ``frame_current`` polls on ``poll_timeline_idle`` (or the job refusal it
# wraps), unless it is itself one of the jobs, listed in OWN_JOB with a reason.
# A new operator that reads the frame without a poll fails here.

import ast
import pathlib

ADDON = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"

# Operators that read the frame as part of a job of their own, with the reason.
OWN_JOB = {
    "DEBUG_OT_RenderAnimation": "is the frame-stepping job; render_anim_refusal gates its start",
}
# The job refusals a poll may state: the shared one, and the bake and export
# polls that include it.
GUARDS = (
    "poll_timeline_idle", "scene_job_refusal", "frame_walk_refusal",
    "_bake_poll_refused", "_busy",
)
SKIP = {"debug", "tests", "proofs", "__pycache__"}


def unguarded(source):
    """Operator classes reading frame_current in execute with no guard in poll."""
    out = []
    for cls in ast.walk(ast.parse(source)):
        if not isinstance(cls, ast.ClassDef):
            continue
        methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
        execute = methods.get("execute")
        if execute is None or not any(
            isinstance(n, ast.Attribute) and n.attr == "frame_current"
            for n in ast.walk(execute)
        ):
            continue
        poll = methods.get("poll")
        if poll is None or not any(g in ast.unparse(poll) for g in GUARDS):
            out.append(cls.name)
    return out


def test_the_check_sees_an_unguarded_frame_read():
    source = (
        "class Op:\n"
        "    def execute(self, c):\n"
        "        return c.scene.frame_current\n"
    )
    assert unguarded(source) == ["Op"]


def test_the_check_accepts_a_guarded_frame_read():
    source = (
        "class Op:\n"
        "    @classmethod\n"
        "    def poll(cls, c):\n"
        "        return poll_timeline_idle(cls)\n"
        "    def execute(self, c):\n"
        "        return c.scene.frame_current\n"
    )
    assert unguarded(source) == []


def test_every_frame_reading_operator_waits_for_the_jobs():
    bad = {}
    for path in sorted((ADDON / "ui").rglob("*.py")):
        if SKIP & set(path.relative_to(ADDON).parts):
            continue
        names = [n for n in unguarded(path.read_text(encoding="utf-8")) if n not in OWN_JOB]
        if names:
            bad[str(path.relative_to(ADDON))] = names
    assert bad == {}
