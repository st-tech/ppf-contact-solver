# File: addon_host_tests/_sequence_fuzz_oracles_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The read-back comparisons of the sequence fuzzer, run on their own: an oracle
# that cannot fail is no oracle, so each one is shown to say "differs" for a
# value that differs. The functions are cut out of the driver source (which
# needs Blender to run as a whole) and run here.
#
#   A. a number given as text is judged against what the text says, where it
#      was skipped altogether (a stored 7 after "5" passed);
#   B. text that is no finite number ("1e999", "nan") is no number and does
#      not raise inside the oracle.

from __future__ import annotations

import ast
from pathlib import Path

_SOURCE = Path(__file__).resolve().parents[1] / "blender_addon/debug/scenarios/_seq_fuzz_lib.py"


def _functions(*names):
    text = _SOURCE.read_text(encoding="utf-8")
    start = text.index("SEQ_LIB = r'''") + len("SEQ_LIB = r'''")
    tree = ast.parse(text[start:text.rindex("'''")])
    scope = {}
    wanted = [node for node in tree.body
              if isinstance(node, ast.FunctionDef) and node.name in names]
    assert [node.name for node in wanted] == list(names) or {n.name for n in wanted} == set(names)
    exec(compile(ast.Module(body=wanted, type_ignores=[]), str(_SOURCE), "exec"), scope)
    return scope


def test_a_number_given_as_text_is_compared_with_what_the_read_reports():
    scope = _functions("_num", "_eq", "_mism")
    mism = scope["_mism"]
    assert mism({"speed": 5}, {"speed": "5"}) is None
    assert mism({"speed": 5.5}, {"speed": " 5.5 "}) is None
    assert mism({"speed": 7}, {"speed": "5"}) is not None
    assert mism({"speed": 0.25}, {"speed": "1e3"}) is not None
    # Text that names no number is left to the handler's refusal.
    assert mism({"speed": 7}, {"speed": "fast"}) is None


def test_text_that_is_no_finite_number_is_no_number():
    num = _functions("_num")["_num"]
    for text in ("1e999", "-1e999", "inf", "nan", "x"):
        assert num(text) == text
    assert num("3") == 3 and num("2.5") == 2.5


def test_a_save_stamped_identifier_is_not_a_difference_but_another_one_is():
    settled = _functions("_stamped_settled")["_stamped_settled"]
    # A read before the save said "": the save gave the object its identifier.
    first = {"a": [{"object_uuid": "", "message": "Object 'F' has no UUID"}]}
    settled(first, {"a": [{"object_uuid": "u1", "message": "Object 'F' not in group g"}]})
    assert first == {"a": [{"object_uuid": "u1", "message": "Object 'F' not in group g"}]}
    # An identifier that was there and changed is still a difference.
    first = {"object_uuid": "u1"}
    settled(first, {"object_uuid": "u2"})
    assert first == {"object_uuid": "u1"}
    # So is an empty one that stays empty, and a lost one.
    first = {"object_uuid": ""}
    settled(first, {"object_uuid": ""})
    assert first == {"object_uuid": ""}
    first = {"object_uuid": "u1"}
    settled(first, {"object_uuid": ""})
    assert first == {"object_uuid": "u1"}


def test_the_reads_a_revert_leaves_to_the_disk_are_dropped_and_no_others():
    scope = _functions("_disk_reads_dropped")
    scope["copy"] = __import__("copy")
    drop = scope["_disk_reads_dropped"]
    reads = {"list_profiles": {"x": 1}, "get_scene_info": {"y": 2},
             "get_ui_element_status": {"elements": {"operators": {
                 "solver.clear_all_deformations": [False, None], "solver.run": [True, None]}}}}
    out = drop(reads)
    assert "list_profiles" not in out and out["get_scene_info"] == {"y": 2}
    assert out["get_ui_element_status"]["elements"]["operators"] == {"solver.run": [True, None]}
    # The input is left as it was.
    assert "solver.clear_all_deformations" in reads["get_ui_element_status"]["elements"]["operators"]
