# File: addon_host_tests/_fcurves_read_only_own_slot_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Blender 5 action is layered: one action can hold a channel bag per slot,
# each animating a different ID. Code that took the first non-empty bag, or
# walked every bag, read or removed another ID's curves off a shared action:
# a bake abort deleted another curve's keys, a bake set another mesh's keys
# CONSTANT and left its own BEZIER, a capture's frame range followed another
# object's last key. Every read and removal now goes through the slot-scoped
# helpers in core/utils.py (slot_fcurve_bags, id_fcurve_bags, get_id_fcurves,
# remove_id_fcurves). The removal in slices, remove_id_fcurve_steps, and the
# slot_channelbags it takes the groups from are two of them. This check refuses a channel-bag, fcurves or action
# layer access anywhere else in the add-on, so a new site has to use them.
#
#   python -m pytest addon_host_tests/_fcurves_read_only_own_slot_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "blender_addon"

# (file relative to ROOT, function) allowed to touch the layered action.
VETTED = {("core/utils.py", name) for name in (
    "slot_fcurve_bags", "slot_channelbags", "remove_id_fcurve_steps")}

# Scenarios and Blender-side tests read back what they set up themselves;
# the add-on's own code is what must stay slot-scoped.
SKIPPED_DIRS = ("debug", "tests")


def _is_action_like(node) -> bool:
    text = ast.unparse(node).lower()
    tail = text.rsplit(".", 1)[-1]
    return "action" in tail or tail in ("act", "anim")


def _violations(tree):
    """``(lineno, function, what)`` for each layered-action access in *tree*."""
    found = []

    def visit(node, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        what = None
        if isinstance(node, ast.Attribute):
            if node.attr == "fcurves" or "channelbag" in node.attr:
                what = "." + node.attr
            elif node.attr == "layers" and _is_action_like(node.value):
                what = ast.unparse(node)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in ("getattr", "hasattr", "setattr")
              and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
              and isinstance(node.args[1].value, str)
              and (node.args[1].value == "fcurves"
                   or "channelbag" in node.args[1].value)):
            what = ast.unparse(node)
        if what is not None:
            found.append((node.lineno, function, what))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, None)
    return found


def _addon_sources():
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in SKIPPED_DIRS:
            continue
        yield rel.as_posix(), path.read_text(encoding="utf-8")


def test_only_the_slot_helpers_walk_an_action():
    bad = []
    for rel, text in _addon_sources():
        for lineno, function, what in _violations(ast.parse(text)):
            if (rel, function) not in VETTED:
                bad.append(f"{rel}:{lineno} in {function}(): {what}")
    assert not bad, (
        "read or remove F-curves through core.utils get_id_fcurves / "
        "id_fcurve_bags / slot_fcurve_bags / remove_id_fcurves, never by "
        "walking an action's layers or channel bags:\n" + "\n".join(bad))


def test_the_vetted_helper_exists():
    # A rename would leave the allow-list naming nothing and the check
    # vacuous for that file.
    for rel, function in VETTED:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert function in names, f"{rel} has no {function}()"


def test_the_check_catches_each_old_walk():
    # The shapes this pass removed. Each must be caught.
    old = {
        "first_bag": (
            "def _get_fcurves(action):\n"
            "    for layer in action.layers:\n"
            "        for strip in layer.strips:\n"
            "            for bag in strip.channelbags:\n"
            "                if bag.fcurves:\n"
            "                    return bag.fcurves\n"),
        "all_bags_remove": (
            "def _abort(obj, pre):\n"
            "    action = obj.data.animation_data.action\n"
            "    for layer in action.layers:\n"
            "        for strip in layer.strips:\n"
            "            for bag in strip.channelbags:\n"
            "                for fc in list(bag.fcurves):\n"
            "                    bag.fcurves.remove(fc)\n"),
        "own_slot_by_hand": (
            "def f(ad):\n"
            "    for layer in ad.action.layers:\n"
            "        for strip in layer.strips:\n"
            "            bag = strip.channelbag(ad.action_slot)\n"),
        "legacy_list": (
            "def g(action):\n"
            "    return getattr(action, 'fcurves', None)\n"),
        "anim_utils": (
            "def h(ad):\n"
            "    return anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)\n"),
    }
    missed = [name for name, text in old.items() if not _violations(ast.parse(text))]
    assert not missed, missed


def test_the_check_leaves_unrelated_layers_alone():
    # bmesh deform layers and NLA strips are not action walks.
    text = ("def k(bm, track):\n"
            "    dl = bm.verts.layers.deform.active\n"
            "    return [s for s in track.strips], dl\n")
    assert _violations(ast.parse(text)) == []
