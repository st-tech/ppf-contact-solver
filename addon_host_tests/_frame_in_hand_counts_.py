# File: addon_host_tests/_frame_in_hand_counts_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A frame the frame pump has taken from the queue and not finished writing
# counts as frames still arriving.
#
# The pump writes a frame over several ticks, and the queue is empty while
# it does: the frame is in its hand (``com.applying``). solver_writes_refusal
# read the queue and the connection only, so Clear Local Animation,
# clear_solver, the bakes and Migrate PC2 Cache went ahead between two
# cache files of one frame, after a fetch's download or at the end of a run.
# Every function of the add-on that reads the frame queue
# (``com.animation.frame``) to decide whether frames are arriving also reads
# ``com.applying``, or is listed below with the reason.

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parent.parent / "blender_addon"

EXEMPT = {
    # Run's gate on a solved scene, not a refusal of frames arriving: it
    # says whether Clear Local Animation could take something away, and
    # the Clear button and tool refuse a frame in hand through
    # solver_cache_delete_refusal.
    "local_animation_blocks_run",
}


def _reads(node, attr):
    return any(isinstance(n, ast.Attribute) and n.attr == attr
               and isinstance(n.value, ast.Name) and n.value.id == "com"
               for n in ast.walk(node))


def _queue_readers(tree):
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        reads_queue = any(
            isinstance(n, ast.Attribute) and n.attr == "frame"
            and isinstance(n.value, ast.Attribute) and n.value.attr == "animation"
            and isinstance(n.value.value, ast.Name) and n.value.value.id == "com"
            for n in ast.walk(node))
        if reads_queue:
            yield node


def missing_frame_in_hand(source: str) -> list[str]:
    tree = ast.parse(source)
    return sorted(f.name for f in _queue_readers(tree)
                  if f.name not in EXEMPT and not _reads(f, "applying"))


def test_every_queue_reader_counts_the_frame_in_hand():
    found = {}
    for path in ADDON.rglob("*.py"):
        rel = path.relative_to(ADDON).as_posix()
        if rel.startswith("debug/"):
            continue
        names = missing_frame_in_hand(path.read_text(encoding="utf-8"))
        if names:
            found[rel] = names
    assert not found, (
        "these read the frame queue and not com.applying, so a frame the "
        "pump holds part written passes for none arriving: %r" % found)


def test_the_check_catches_the_old_refusal():
    old = (
        "def solver_writes_refusal():\n"
        "    if com.busy() or com.animation.frame:\n"
        "        return 'fetching'\n"
        "    return ''\n")
    assert missing_frame_in_hand(old) == ["solver_writes_refusal"]
    new = old.replace("com.animation.frame", "com.animation.frame or com.applying")
    assert missing_frame_in_hand(new) == []
