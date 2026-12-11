# File: addon_host_tests/_ids_made_outside_undo_steps_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every place the add-on creates a datablock or points a modifier at one says
# what keeps an undo from leaving a dangling reference to it.
#
# Blender's undo frees every datablock the step it loads does not hold, and it
# keeps an object it takes for unchanged since that step. A datablock made from
# a timer is in no step, so an object kept that way goes on naming freed
# memory. A fetch bound a Hair Curves object's cache that way, and the first
# read of its modifier after Ctrl+Z crashed Blender. A new site has to be
# listed here with what makes it safe: an operator or tool that pushes the step
# holding what it made, or a handler that takes it off before every undo.

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"

# (module, function) -> what keeps an undo from leaving a reference to it.
SAFE = {
    ("core/hair_curves.py", "_cache_node_group"):
        "released before every undo and redo by "
        "core.pc2.release_hair_playback_before_step, bound again after",
    ("core/hair_curves.py", "setup_cache_modifier"):
        "released before every undo and redo by "
        "core.pc2.release_hair_playback_before_step, bound again after",
    ("ui/dynamics/sand_ops.py", "_build_sand_material"):
        "Convert to Particle Mesh, whose operator and tool push a step",
    ("ui/dynamics/sand_ops.py", "_build_particle_mesh_node_group"):
        "Convert to Particle Mesh, whose operator and tool push a step",
    ("ui/dynamics/sand_ops.py", "build_and_commit_particle_mesh"):
        "Convert to Particle Mesh, whose operator and tool push a step",
    ("mcp/blender_handlers.py", "set_curve_material"):
        "a material for the pending curve only, which an undo drops with it",
    ("ops/api/curve.py", "_CurveBuilder.__init__"):
        "the pending curve, which an undo drops (bl_mcp_undo G)",
    ("ops/api/curve.py", "_CurveBuilder.finalize"):
        "finalize_curve pushes a step",
    ("mcp/handlers/force_field.py", "set_force_field_settings"):
        "an edit tool, which pushes a step",
    ("ui/dynamics/force_field_ops.py", "SCENE_OT_ForceFieldNewScript.execute"):
        "an operator that pushes a step",
    ("ui/examples.py", "populate_example"):
        "Populate, whose operator and tool push a step",
    ("models/console.py", "Console.get_or_create"):
        "a Text only the interface shows, whose pointers an undo clears",
}


def _sites():
    """``(module, function, what)`` of every ``bpy.data.<kind>.new`` call
    and every assignment to a modifier's ``node_group``."""
    found = []
    for path in sorted(ADDON.rglob("*.py")):
        name = path.relative_to(ADDON).as_posix()
        if name.startswith(("debug/", "tests/", "wheels/")):
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        def walk(node, scope):
            for child in ast.iter_child_nodes(node):
                inner = scope
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef)):
                    inner = scope + [child.name]
                if (isinstance(child, ast.Call)
                        and isinstance(child.func, ast.Attribute)
                        and child.func.attr == "new"):
                    kind = child.func.value
                    if (isinstance(kind, ast.Attribute)
                            and isinstance(kind.value, ast.Attribute)
                            and kind.value.attr == "data"
                            and isinstance(kind.value.value, ast.Name)
                            and kind.value.value.id == "bpy"):
                        found.append((name, ".".join(scope),
                                      f"bpy.data.{kind.attr}.new"))
                if isinstance(child, ast.Assign):
                    for target in child.targets:
                        if (isinstance(target, ast.Attribute)
                                and target.attr == "node_group"):
                            found.append((name, ".".join(scope),
                                          "node_group ="))
                walk(child, inner)

        walk(tree, [])
    return found


def test_every_datablock_site_is_safe_across_undo():
    unlisted = sorted({(m, f, w) for m, f, w in _sites() if (m, f) not in SAFE})
    assert not unlisted, (
        f"{unlisted} make a datablock or point a modifier at one; list each "
        "in SAFE with what keeps an undo from leaving a reference to it"
    )


def test_listed_sites_still_exist():
    sites = {(m, f) for m, f, _ in _sites()}
    assert set(SAFE) <= sites, sorted(set(SAFE) - sites)


def test_hair_playback_is_released_around_every_step():
    # The release is what the two hair_curves entries rely on: it has to run
    # before an undo and a redo alike, and the heal after both.
    tree = ast.parse((ADDON / "core" / "pc2.py").read_text(encoding="utf-8"))
    registered = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        lists = {
            elt.attr for elt in getattr(node.iter, "elts", ())
            if isinstance(elt, ast.Attribute)
        }
        for call in ast.walk(node):
            if (isinstance(call, ast.Call)
                    and getattr(call.func, "id", "") == "_ensure_named_handler"
                    and len(call.args) == 2
                    and isinstance(call.args[1], ast.Name)):
                registered |= {(h, call.args[1].id) for h in lists}
    assert {
        ("undo_pre", "release_hair_playback_before_step"),
        ("redo_pre", "release_hair_playback_before_step"),
        ("undo_post", "request_heal_after_step"),
        ("redo_post", "request_heal_after_step"),
    } <= registered, sorted(registered)
