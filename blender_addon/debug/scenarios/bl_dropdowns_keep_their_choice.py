# File: scenarios/bl_dropdowns_keep_their_choice.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A dropdown over things that come and go (objects, vertex groups, profiles)
# keeps the one chosen, by name.
#
# Background: Blender stores such a choice as a position in the list, so adding
# an object or a profile above it selected another, and the button beside it
# acted on that one: Snap moved the wrong object, Save Profile overwrote the
# wrong entry.
#
#   A. snap_choice_stays: adding an object to a group moves no snap choice.
#   B. removed_object_reads_none: a removed choice reads NONE, not a neighbor.
#   C. profile_choice_stays: an entry added above the chosen profile leaves it.
#   D. removed_profile_reads_none: and a removed one reads NONE.
#   E. temporary_selection_restores: a selection made for one call puts a
#      choice back that is not listed any more.
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    registry = imp(".core.uuid_registry")
    groups = imp(".models.groups")
    selected_row = imp(".core.selected_row").selected_row

    state = groups.get_addon_data(bpy.context.scene).state

    def mesh(name):
        data = bpy.data.meshes.new(name)
        data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        return registry.get_or_create_object_uuid(obj)

    body, shirt = mesh("rig-c-body"), mesh("rig-c-shirt")
    state.snap_object_a, state.snap_object_b = shirt, body
    hat = mesh("rig-b-hat")
    picked = (state.snap_object_a, state.snap_object_b)
    check("A_snap_choice_stays", picked == (shirt, body),
          {"picked": picked, "wanted": (shirt, body)})

    bpy.data.objects.remove(bpy.data.objects["rig-c-shirt"])
    check("B_removed_object_reads_none", state.snap_object_a == "NONE",
          {"picked": state.snap_object_a, "hat": hat})

    path = os.path.join(tempfile.mkdtemp(), "scene.toml")

    def write(*names):
        with open(path, "w") as f:
            for i, n in enumerate(names):
                f.write(f"[{n}]\nframe_count = {10 + i}\n")
        # A rewrite within the same clock tick would be read from the memo.
        imp(".ui.dynamics.profile_ops")._profile_names_memo.clear()

    write("B", "C")
    state.scene_profile_path = path
    state.scene_profile_selection = "C"
    write("A", "B", "C")
    check("C_profile_choice_stays", state.scene_profile_selection == "C",
          {"picked": state.scene_profile_selection})
    write("A", "B")
    check("D_removed_profile_reads_none", state.scene_profile_selection == "NONE",
          {"picked": state.scene_profile_selection})

    with selected_row(state, "scene_profile_selection", "A", keep=False):
        inside = state.scene_profile_selection
    after = state.scene_profile_selection
    write("A", "B", "C")
    back = state.scene_profile_selection
    check("E_temporary_selection_restores",
          (inside, after, back) == ("A", "NONE", "C"),
          {"inside": inside, "after": after, "listed_again": back})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
