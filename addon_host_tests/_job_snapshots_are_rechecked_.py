# File: addon_host_tests/_job_snapshots_are_rechecked_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a capture or a bake reads from the scene when it starts is read again
# before it writes, or is fixed by design.
#
# The panel, the MCP tools and Blender's own editors stay live while a capture
# or a bake runs across timer ticks, so anything such a job read once at its
# start can be changed under it. The pin capture read the vertices a pin holds
# once, and a pin whose vertex group was given other vertices meanwhile
# (Create Pin Vertex Group over the same name, create_vertex_group with
# replace) had the old vertices' motion written as its cache.
#
# Every key of a job's per-object entry is classified here: RECHECK names the
# function of the same module that compares it with the scene again (it must
# read that key), FIXED says why the value the job started with is the right
# one to keep. A new key with neither fails, and so does a recheck that does
# not read its key.

import ast
import pathlib

ADDON = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"

RECHECK = "recheck"
FIXED = "fixed"

# (module, entry builder): {key: (RECHECK, function) | (FIXED, reason)}
ENTRIES = {
    ("ui/dynamics/pin_capture_ops.py", "_build_entry"): {
        "obj_uuid": (RECHECK, "removed_pin_refusal"),
        "group_uuid": (RECHECK, "removed_pin_refusal"),
        "vg_name": (RECHECK, "removed_pin_refusal"),
        "pin_indices": (RECHECK, "changed_pin_refusal"),
        "obj_name": (FIXED, "a label for the messages"),
        "object_type": (FIXED, "picks the display-only modifiers hidden; a type whose set differs "
                               "(ROD, SAND) changes the vertex count, which _process_one_frame refuses"),
        "frame_start": (FIXED, "the starting frame the capture records from"),
        "frame_end": (FIXED, "how many frames the cache holds"),
        "range_source": (FIXED, "a label for the status line"),
        "frames": (FIXED, "the job's own buffer"),
        "frames_done": (FIXED, "the job's own progress"),
    },
    ("ui/dynamics/static_deform_ops.py", "_build_entries"): {
        "obj_uuid": (RECHECK, "left_group_refusal"),
        "n_verts": (RECHECK, "_process_one_frame"),
        "obj_name": (FIXED, "a label for the messages"),
        "frame_start": (FIXED, "the starting frame the capture records from"),
        "frame_end": (FIXED, "how many frames the cache holds"),
        "range_source": (FIXED, "a label for the status line"),
        "frames": (FIXED, "the job's own buffer"),
        "frames_done": (FIXED, "the job's own progress"),
    },
    ("ui/dynamics/bake_ops.py", "_make_entry"): {
        "obj_uuid": (RECHECK, "_process_one_frame"),
        "group_index": (RECHECK, "left_group_refusal"),
        "assigned_uuid": (RECHECK, "left_group_refusal"),
        "obj_type": (FIXED, "an object's type cannot change"),
        "obj_name": (FIXED, "a label for the messages"),
        "key": (FIXED, "the cache the bake reads; Fetch and Clear Animation wait for a bake"),
        "path": (FIXED, "the cache the bake reads; Fetch and Clear Animation wait for a bake"),
        "n_frames": (FIXED, "the frames of that cache"),
        "n_verts": (FIXED, "the vertices of that cache; a mesh of another count makes "
                           "foreach_set raise and the bake ends, undoing its keys"),
        "start_frame": (FIXED, "where the cache was shown when the bake started, kept so every "
                               "frame of one bake lands on one placement"),
        "frames_done": (FIXED, "the job's own progress"),
        "misfit": (FIXED, "refused before the bake starts"),
        "pre_sk_block_existed": (FIXED, "what the abort restores"),
        "pre_sk_names": (FIXED, "what the abort restores"),
        "added_sk_names": (FIXED, "what the abort removes"),
        "sk_prefix": (FIXED, "the job's own naming"),
        "pre_fcurves": (FIXED, "what the abort restores"),
        "pre_animation": (FIXED, "what the abort restores"),
        "handle_snapshot": (FIXED, "what the abort restores"),
        "layout": (RECHECK, "_process_curve_slice"),
        "cache": (FIXED, "the curve cache the bake reads, loaded with it"),
    },
}


def entry_keys(func) -> set:
    """Keys of the entry dicts *func* builds: dict literals with string keys,
    and ``entry["key"] = ...`` assignments."""
    keys = set()
    for node in ast.walk(func):
        if isinstance(node, ast.Dict) and node.keys and all(
            isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.keys
        ):
            keys |= {k.value for k in node.keys}
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "entry"
                        and isinstance(target.slice, ast.Constant)):
                    keys.add(target.slice.value)
    return keys


def reads_key(func, key: str) -> bool:
    return any(
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and node.slice.value == key
        for node in ast.walk(func)
    )


def _functions(path):
    tree = ast.parse((ADDON / path).read_text(encoding="utf-8"))
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def problems(functions, builder, table) -> list:
    out = []
    keys = entry_keys(functions[builder])
    for key in sorted(keys - set(table)):
        out.append(f"{builder}: '{key}' is neither rechecked nor fixed")
    for key in sorted(set(table) - keys):
        out.append(f"{builder}: '{key}' is listed but not built")
    for key, (kind, what) in sorted(table.items()):
        if kind == RECHECK and (what not in functions or not reads_key(functions[what], key)):
            out.append(f"{builder}: '{key}' names {what}, which does not read it")
    return out


def test_every_entry_key_is_rechecked_or_fixed():
    found = []
    for (path, builder), table in ENTRIES.items():
        found += problems(_functions(path), builder, table)
    assert found == []


def test_the_check_sees_an_unclassified_key_and_a_recheck_that_reads_nothing():
    source = (
        "def build(obj):\n"
        "    return {'obj_uuid': 1, 'pin_indices': [0]}\n"
        "def gone(entries):\n"
        "    return [e['obj_uuid'] for e in entries]\n"
        "def changed(entries):\n"
        "    return ''\n"
    )
    functions = {n.name: n for n in ast.parse(source).body}
    assert problems(functions, "build", {"obj_uuid": (RECHECK, "gone")}) == [
        "build: 'pin_indices' is neither rechecked nor fixed",
    ]
    assert problems(functions, "build", {
        "obj_uuid": (RECHECK, "gone"), "pin_indices": (RECHECK, "changed"),
    }) == ["build: 'pin_indices' names changed, which does not read it"]


def test_the_check_accepts_a_classified_entry():
    source = (
        "def build(obj):\n"
        "    entry = {'obj_uuid': 1}\n"
        "    entry['pin_indices'] = [0]\n"
        "    return entry\n"
        "def changed(entries):\n"
        "    return [e['pin_indices'] for e in entries]\n"
    )
    functions = {n.name: n for n in ast.parse(source).body}
    assert problems(functions, "build", {
        "obj_uuid": (FIXED, "label"), "pin_indices": (RECHECK, "changed"),
    }) == []
