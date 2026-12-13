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
# polls that include it. scene_job_refusal alone is not one: it leaves out
# Render Animation, which steps the frame too, and Make Keyframe on a pin
# polled on it and keyed whatever frame a Debug Render was on.
GUARDS = (
    "poll_timeline_idle", "frame_walk_refusal",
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
        # A stepped operator's work is its steps.
        execute = methods.get("execute") or methods.get("steps")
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


# scene_job_refusal leaves out Render Animation and the encode, because the
# callers it is for ARE the encode: Transfer, Transfer without Build and
# Update Params (button and MCP tool), whose encode evaluates at the starting
# frame and puts the frame back. The snap buttons and resnap_merge_pair
# polled on it too, and snapped an object to where Render Animation had
# stepped it, and moved it under a staged encode. Anything else that reads
# the pose or writes the scene waits on frame_walk_refusal or
# mesh_edit_refusal, which include both.
ENCODE_CALLERS = {
    ("ui/solver.py", "SOLVER_OT_Transfer"),
    ("ui/solver.py", "SOLVER_OT_UpdateParams"),
    ("ui/debug_ops.py", "DEBUG_OT_TransferWithoutBuild"),
    ("mcp/handlers/simulation.py", "_refuse_scene_job"),
    ("mcp/handlers/debug.py", "debug_transfer_without_build"),
}


def scene_job_callers(source) -> set:
    """Top-level functions and classes of *source* that call scene_job_refusal."""
    out = set()
    for node in ast.parse(source).body:
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        for n in ast.walk(node):
            if isinstance(n, ast.Call) and (
                getattr(n.func, "id", None) == "scene_job_refusal"
                or getattr(n.func, "attr", None) == "scene_job_refusal"
            ):
                out.add(node.name)
    return out


def test_the_caller_check_sees_a_call():
    source = (
        "def snap(op):\n"
        "    return scene_job_refusal()\n"
        "class Op:\n"
        "    def poll(cls, c):\n"
        "        return sd.scene_job_refusal() == ''\n"
        "def other():\n"
        "    return frame_walk_refusal()\n"
    )
    assert scene_job_callers(source) == {"snap", "Op"}


def test_only_the_encoders_wait_on_scene_job_refusal_alone():
    found = set()
    for path in sorted(ADDON.rglob("*.py")):
        rel = path.relative_to(ADDON)
        if SKIP & set(rel.parts):
            continue
        found |= {(rel.as_posix(), name)
                  for name in scene_job_callers(path.read_text(encoding="utf-8"))}
    assert found - ENCODE_CALLERS == set()
    # Each listed caller still calls it; a stale entry would let a new one in.
    assert ENCODE_CALLERS - found == set()
