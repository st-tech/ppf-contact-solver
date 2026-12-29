# File: scenarios/bl_mcp_linked_scene_refused.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A tool that edits the file refuses while the scene shown is linked from
# another .blend, and works again on a scene of the file.
#
# Background: a window can show a scene linked from a library. Blender takes
# a write into its add-on state and drops it on save, so create_group,
# set_scene_parameters and the rest answered success and changed nothing that
# survives the next open.
#
#   A. edits_refused: create_group, set_scene_parameters,
#      add_invisible_wall, transfer_data, debug_transfer_without_build
#      (which records its upload on the scene as transfer_data does),
#      fetch_animation,
#      bake_all_animation, save_profile (which binds the file and entry on
#      the scene) and the two notebook tools (which keep the record of the
#      notebook there) answer an error naming the linked scene, and the
#      scene holds no group, collider or changed frame count afterwards.
#   B. reads_and_scripts_allowed: get_active_groups answers, and
#      run_python_script runs, so a client can still move to another scene.
#   D. populate_into_a_new_scene_from_a_linked_one: populate_example with the
#      default target NEW builds a local scene beside the linked one, as the
#      panel's Populate does; with CURRENT (in A) it is refused.
#   C. editable_scene_accepted: with a scene of the file shown the same three
#      edits succeed, and what they wrote reads back from Blender.
#
#   E. buttons_refused: the panel's operators, the tool operators and the
#      "set" operator fail their poll on the linked scene, and Populate does
#      for the current scene and not for a new one; nothing is written.
#   F. python_api_refused: solver.create_group, add_wall, a scene parameter
#      and clear raise, and nothing is written.
#   G. editable_buttons_accepted: with a scene of the file shown the same
#      buttons pass and write.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [700]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    from importlib import import_module
    groups_mod = import_module(pkg + ".models.groups")
    work = tempfile.mkdtemp()
    lib = os.path.join(work, "lib.blend")
    window = bpy.context.window
    home = bpy.context.scene
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    made = bpy.data.scenes.new("LS")
    bpy.ops.wm.save_as_mainfile(filepath=lib, copy=True)
    bpy.data.scenes.remove(made)
    with bpy.data.libraries.load(lib, link=True) as (src, dst):
        dst.scenes = ["LS"]
    linked = bpy.data.scenes["LS"]
    window.scene = linked
    bpy.context.view_layer.update()

    def held(scene):
        data = groups_mod.get_addon_data(scene)
        return (len(list(groups_mod.iterate_active_object_groups(scene))),
                len(data.state.invisible_colliders), data.state.frame_count)

    before = held(linked)
    replies = {
        "create_group": call("create_group", {"name": "X"}),
        "set_scene_parameters": call("set_scene_parameters",
                                     {"frame_count": before[2] + 7}),
        "add_invisible_wall": call("add_invisible_wall", {
            "position": [0, 0, 0], "normal": [0, 0, 1]}),
        "transfer_data": call("transfer_data"),
        "debug_transfer_without_build": call("debug_transfer_without_build"),
        "fetch_animation": call("fetch_animation"),
        "bake_all_animation": call("bake_all_animation"),
        "save_profile": call("save_profile", {
            "kind": "SCENE", "name": "linked",
            "path": os.path.join(work, "linked.toml")}),
        "export_jupyter_notebook": call("export_jupyter_notebook"),
        "delete_jupyter_notebook": call("delete_jupyter_notebook"),
        "populate_example": call("populate_example", {
            "example": "pdrd_chain", "target": " current ",
            "parameters": {"n_links": 2}}),
    }
    refused = all(
        v.get("status") == "error" and "linked from" in v.get("message", "")
        and "LS" in v.get("message", "") for v in replies.values())
    mcp_check(result, "A_edits_refused",
              linked.library is not None and refused and held(linked) == before
              and not os.path.exists(os.path.join(work, "linked.toml")),
              {"replies": replies, "before": before, "after": held(linked)})

    read = call("get_active_groups")
    ran = call("run_python_script", {"code": "ppf_marker = 1"})
    mcp_check(result, "B_reads_and_scripts_allowed",
              read.get("status") == "success" and ran.get("status") == "success",
              {"read": read, "script": ran})

    # A new scene is built beside the linked one, as the panel's Populate
    # does, so the call writes nothing to the scene shown.
    scenes_before = set(bpy.data.scenes.keys())
    built = call("populate_example", {
        "example": "pdrd_chain", "parameters": {"n_links": 2}})
    fresh = [bpy.data.scenes[n] for n in set(bpy.data.scenes.keys()) - scenes_before]
    mcp_check(result, "D_populate_into_a_new_scene_from_a_linked_one",
              built.get("status") == "success" and len(fresh) == 1
              and fresh[0].library is None and fresh[0].is_editable
              and window.scene == fresh[0] and len(fresh[0].objects) > 0
              and held(linked) == before,
              {"built": built, "fresh": [s.name for s in fresh]})

    def ran_op(op, **kwargs):
        # (could it run, what stopped it)
        if not op.poll():
            return False, "poll"
        try:
            return "FINISHED" in op(**kwargs), "report"
        except RuntimeError as exc:
            return False, str(exc)

    window.scene = linked
    bpy.context.view_layer.update()
    groups_before = held(linked)
    examples_state = import_module(pkg + ".ui.examples").get_state(bpy.context)

    def buttons():
        return {
            "create_group": ran_op(bpy.ops.object.create_group),
            "add_collider": ran_op(bpy.ops.scene.add_invisible_collider),
            "add_dyn_param": ran_op(bpy.ops.scene.add_dyn_param,
                                    param_type="WIND"),
            "tool_operator": ran_op(bpy.ops.zozo_contact_solver.create_group,
                                    name="Y"),
            "set_operator": ran_op(bpy.ops.zozo_contact_solver.set,
                                   key="frame_count", value="33"),
        }

    examples_state.target = "CURRENT"
    current_poll = bpy.ops.examples.populate.poll()
    examples_state.target = "NEW"
    new_poll = bpy.ops.examples.populate.poll()
    pressed = buttons()
    availability = import_module(pkg + ".core.availability")
    unguarded = []
    pending = list(bpy.types.Operator.__subclasses__())
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        if not (cls.__module__.startswith(pkg + ".") and cls.is_registered
                and "bl_idname" in cls.__dict__):
            continue
        name = cls.__dict__["bl_idname"]
        # The tool operators pass the tool's own gate, seen below.
        if name.startswith("zozo_contact_solver.") and name != "zozo_contact_solver.set":
            continue
        if ("UNDO" in (availability._declared(cls, "bl_options") or ())
                and "_ppf_scene_guarded" not in cls.__dict__):
            unguarded.append(name)
    mcp_check(result, "E_every_undoable_operator_guarded", not unguarded,
              {"unguarded": unguarded})
    mcp_check(result, "E_buttons_refused",
              not any(v[0] for v in pressed.values())
              and not current_poll and new_poll
              and held(linked) == groups_before,
              {"pressed": pressed, "current": current_poll, "new": new_poll,
               "after": held(linked)})

    solver = import_module(pkg + ".ops.api").solver

    def raised(run):
        try:
            run()
        except (ValueError, RuntimeError) as exc:
            return str(exc)
        return ""

    def set_frames():
        solver.param.frame_count = 41

    said = {
        "create_group": raised(lambda: solver.create_group("Z")),
        "add_wall": raised(lambda: solver.add_wall((0, 0, 0), (0, 0, 1))),
        "set_param": raised(set_frames),
        "clear": raised(solver.clear),
    }
    mcp_check(result, "F_python_api_refused",
              all("linked" in v for v in said.values())
              and held(linked) == groups_before,
              {"said": said, "after": held(linked)})

    window.scene = home
    bpy.context.view_layer.update()
    start = held(home)
    pressed = buttons()
    mcp_check(result, "G_editable_buttons_accepted",
              all(v[0] for v in pressed.values()) and held(home) != start,
              {"pressed": pressed, "start": start, "after": held(home)})

    base = held(home)
    made_group = call("create_group", {"name": "X"})
    changed = call("set_scene_parameters", {"frame_count": base[2] + 7})
    wall = call("add_invisible_wall",
                {"position": [0, 0, 0], "normal": [0, 0, 1]})
    after = held(home)
    mcp_check(result, "C_editable_scene_accepted",
              all(v.get("status") == "success"
                  for v in (made_group, changed, wall))
              and after == (base[0] + 1, base[1] + 1, base[2] + 7),
              {"base": base, "after": after})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
