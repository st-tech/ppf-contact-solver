# File: addon_host_tests/_list_index_tooltips_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Hovering a row of a list shows the tooltip of the property that holds the
# picked row. One declared without a name and a description reads as
# "assigned_objects_index / Select List Item", so each index handed to
# template_list carries both. Needs no Blender.
#
#   python -m pytest addon_host_tests/_list_index_tooltips_.py

import ast
import pathlib

ADDON = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"

# The lists whose index name is not written at the call: the intersection
# allowance specs and the force field targets.
BY_VARIABLE = {
    "allow_self_intersection_objects_index",
    "allow_inter_object_intersection_objects_index",
    "allow_inter_group_intersection_objects_index",
    "allow_existing_intersection_objects_index",
    "groups_index",
    "force_field_script_groups_index",
}


def test_every_list_index_is_named():
    trees = {
        path: ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(ADDON.rglob("*.py"))
        if "debug" not in path.relative_to(ADDON).parts
    }
    used = set(BY_VARIABLE)
    for tree in trees.values():
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "attr", "") == "template_list"
                    and len(node.args) > 5
                    and isinstance(node.args[5], ast.Constant)):
                used.add(node.args[5].value)
    declared, bad = set(), []
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign):
                name, value = getattr(node.target, "id", ""), node.annotation
            elif isinstance(node, ast.Assign):
                name = getattr(node.targets[0], "attr", "")
                value = node.value
            else:
                continue
            if not (name in used and isinstance(value, ast.Call)
                    and getattr(value.func, "id", "") == "IntProperty"):
                continue
            declared.add(name)
            missing = {"name", "description"} - {k.arg for k in value.keywords}
            if missing:
                bad.append(f"{path.relative_to(ADDON)}:{node.lineno}: {name} "
                           f"has no {' or '.join(sorted(missing))}")
    bad += [f"{name}: a list index with no IntProperty declaration found"
            for name in sorted(used - declared)]
    assert not bad, "\n".join(bad)
