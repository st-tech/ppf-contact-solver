# File: scenarios/bl_panel_profile_refused_whole.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A profile entry the panel cannot apply whole is refused whole, as MCP
# load_profile refuses it: nothing is written, the dropdown keeps showing the
# entry that is applied, and the refusal reads the same on both sides. The
# dropdown applied an entry through its update callback, which cannot
# refuse, so an entry an older add-on wrote (an enum name this build lacks, a
# vector of another length, a string for a number, a number past its limit
# in a collider or a pin operation) applied every value before the bad one,
# cleared a schedule or the colliders, and left the dropdown naming it.
#
# Assertions:
#   A. dropdown_refuses_whole -- for SCENE, MATERIAL, PIN and CONNECTION,
#      choosing each bad entry in the dropdown (the RNA assignment the panel
#      makes) changes nothing read back from Blender, leaves the dropdown on
#      the good entry chosen before, and the refusal drawn under the row is
#      word for word MCP load_profile's for the same file and entry, which
#      also changes nothing. A dynamic parameter row with no param_type
#      (written as "", no parameter type) is refused too.
#   B. reload_refuses_whole -- Reload of a selected entry that turned bad on
#      disk is CANCELLED with the same refusal and writes nothing. It applied
#      the values before the bad one.
#   C. open_refused_first_entry -- Open of a file whose first entry is bad
#      binds the file, applies nothing and leaves the dropdown on NONE.
#   D. api_set_refused -- the Python API's property setter choosing a bad
#      entry raises with the refusal and writes nothing.
#   E. save_keeps_the_scene -- the panel's Save and MCP save_profile of a
#      SCENE entry leave the colliders as they were. Saving chose the new
#      entry, which applied it back and rebuilt every collider from the file,
#      resetting its thickness and active duration.
#   G. reload_retries_the_refused_entry -- with the dropdown on NONE after a
#      refused choice, Reload tries that entry again: refused with the same
#      text while the file is unchanged, applied and selected once the entry
#      is fixed on disk. Reload did nothing (no entry selected).
#   H. refused_first_choice_reads_none -- a file bound with no choice made
#      reads as its first entry; refusing that entry leaves the dropdown on
#      NONE. It kept naming the entry that was not applied.
#   F. info_log_carries_refusal -- with a window, a dropdown refusal reaches
#      the Info log. Headless Blender has no event loop; F says so there.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# Drives the add-on's MCP server and its panel properties and operators;
# never asks the solver to step.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os
import tempfile
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    actual_port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % actual_port
    request_ids = [0]

    def call(name, arguments=None):
        request_ids[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {},
                                 request_id=request_ids[0])
        return payload

    def run_op(op, **kw):
        try:
            return sorted(op("EXEC_DEFAULT", **kw)), ""
        except RuntimeError as exc:
            return ["RAISED"], str(exc)

    try:
        selection = __import__(pkg + ".ui.profile_selection", fromlist=["row_refusal"])
    except ImportError:
        selection = None

    def row_text(owner, prop):
        return None if selection is None else selection.row_refusal(owner, prop)

    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    root = groups.get_addon_data(bpy.context.scene)
    state = root.state
    ssh = root.ssh_state

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    plane = bpy.context.active_object
    plane.name = "Sheet"
    plane.vertex_groups.new(name="Edge").add([0], 1.0, "REPLACE")
    cloth = call("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": cloth, "object_names": ["Sheet"]})
    pin_args = {"group_uuid": cloth, "vertex_group_identifier": "Sheet::Edge"}
    call("add_pin_vertex_group", pin_args)
    group = root.object_group_0
    group.pin_vertex_groups_index = 0
    pin = group.pin_vertex_groups[0]

    work = tempfile.mkdtemp(prefix="ppf_panel_refused_")

    def write(name, text):
        path = os.path.join(work, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def r4(v):
        return tuple(round(x, 4) for x in v) if hasattr(v, "__len__") else round(v, 4)

    def scene_now():
        return {"frame_count": state.frame_count, "precond": state.precond,
                "gravity": r4(state.gravity_3d), "air_friction": r4(state.air_friction),
                "dyn": [(d.param_type, [k.frame for k in d.keyframes]) for d in state.dyn_params],
                "colliders": [(c.collider_type, r4(c.friction)) for c in state.invisible_colliders]}

    def ops_now():
        return [(op.op_type, op.frame_start, r4(op.delta)) for op in pin.operations]

    def material_now():
        return {"friction": r4(group.friction), "shell_model": group.shell_model,
                "color": r4(group.color), "ops": ops_now()}

    def connection_now():
        return {"type": ssh.server_type, "host": ssh.host, "port": ssh.port}

    state.dyn_params.clear()
    dyn = state.dyn_params.add()
    dyn.param_type = "GRAVITY"
    dyn.keyframes.add().frame = 1
    state.invisible_colliders.clear()
    wall = state.invisible_colliders.add()
    wall.collider_type = "WALL"
    wall.friction = 0.25
    call("add_pin_operation", dict(pin_args, op_type="MOVE_BY"))

    kinds = {
        "SCENE": {
            "owner": state, "prop": "scene_profile_selection", "path_prop": "scene_profile_path",
            "now": scene_now, "args": {},
            "file": write("scene.toml",
                '[good]\nframe_count = 77\n\n'
                '[enum]\nframe_count = 93\nprecond = "NOPE"\n\n'
                '[vector]\nframe_count = 94\ngravity = [0.0, 1.0]\n\n'
                '[string]\nframe_count = 95\nair_friction = "thick"\n\n'
                '[nested]\nframe_count = 96\n[[nested.colliders]]\n'
                'collider_type = "WALL"\nfriction = 5.0\n\n'
                '[untyped]\nframe_count = 97\n[[untyped.dyn_params]]\n'
                '[[untyped.dyn_params.keyframes]]\nframe = 1\n'),
            "bad": {"enum": "precond", "vector": "gravity", "string": "air_friction",
                    "nested": "colliders[0].friction",
                    "untyped": "dyn_params[0].param_type"},
        },
        "MATERIAL": {
            "owner": group, "prop": "material_profile_selection",
            "path_prop": "material_profile_path", "now": material_now,
            "args": {"group_uuid": cloth},
            "file": write("material.toml",
                '[good]\nfriction = 0.3\n\n'
                '[enum]\nfriction = 0.31\nshell_model = "NOPE"\n\n'
                '[vector]\nfriction = 0.32\ncolor = [1.0, 0.0]\n\n'
                '[nested]\nfriction = 0.33\n[[nested.pins."Sheet::Edge".operations]]\n'
                'op_type = "MOVE_BY"\nframe_start = 0\n'),
            "bad": {"enum": "shell_model", "vector": "color",
                    "nested": "operations[0].frame_start"},
        },
        "PIN": {
            "owner": group, "prop": "pin_profile_selection", "path_prop": "pin_profile_path",
            "now": ops_now, "args": dict(pin_args),
            "file": write("pin.toml",
                '[[good.operations]]\nop_type = "MOVE_BY"\nframe_start = 2\n\n'
                '[[enum.operations]]\nop_type = "NOPE"\n\n'
                '[[vector.operations]]\nop_type = "MOVE_BY"\ndelta = [1.0]\n\n'
                '[[nested.operations]]\nop_type = "MOVE_BY"\nframe_start = 0\n'),
            "bad": {"enum": "op_type", "vector": "delta", "nested": "frame_start"},
        },
        "CONNECTION": {
            "owner": ssh, "prop": "profile_selection", "path_prop": "profile_path",
            "now": connection_now, "args": {},
            "file": write("connection.toml",
                '[good]\ntype = "SSH"\nhost = "good-host"\nport = 22\n\n'
                '[range]\ntype = "SSH"\nhost = "h2"\nport = 70000\n\n'
                '[string]\ntype = "SSH"\nhost = "h3"\nport = "x"\n\n'
                '[unknown]\ntype = "Telnet"\nhost = "h4"\n'),
            "bad": {"range": "port", "string": "port", "unknown": "server type"},
        },
    }

    # A
    a_rows = {}
    for kind, spec in kinds.items():
        owner, prop = spec["owner"], spec["prop"]
        setattr(owner, spec["path_prop"], spec["file"])
        setattr(owner, prop, "good")
        good_state = spec["now"]()
        for bad, key in spec["bad"].items():
            setattr(owner, prop, bad)
            panel_state = spec["now"]()
            shown = getattr(owner, prop)
            refusal = row_text(owner, prop)
            reply = call("load_profile", dict(spec["args"], kind=kind, name=bad,
                                              path=spec["file"]))
            a_rows["%s %s" % (kind, bad)] = {
                "unchanged": panel_state == good_state,
                "mcp_unchanged": spec["now"]() == good_state,
                "dropdown": shown,
                "names_key": refusal is not None and key in refusal,
                "same_as_mcp": reply.get("status") == "error"
                and reply.get("message") == refusal,
                "panel": refusal, "mcp": reply.get("message"),
                "state": panel_state if panel_state != good_state else "as before"}
    mcp_check(result, "A_dropdown_refuses_whole",
              all(row["unchanged"] and row["mcp_unchanged"] and row["dropdown"] == "good"
                  and row["names_key"] and row["same_as_mcp"]
                  for row in a_rows.values()),
              a_rows)

    # B
    scene_file = kinds["SCENE"]["file"]
    state.scene_profile_path = scene_file
    state.scene_profile_selection = "good"
    held = scene_now()
    with open(scene_file, encoding="utf-8") as f:
        original = f.read()
    write("scene.toml", original.replace('[good]\nframe_count = 77\n',
                                         '[good]\nframe_count = 78\nprecond = "NOPE"\n'))
    status, text = run_op(bpy.ops.scene.reload_scene_profile)
    b_state = scene_now()
    write("scene.toml", original)
    mcp_check(result, "B_reload_refuses_whole",
              status == ["RAISED"] and "precond" in text and b_state == held,
              {"status": status, "text": text, "held": held, "now": b_state})

    # C
    first_bad = write("first_bad.toml", '[a_bad]\nframe_count = 99\nprecond = "NOPE"\n\n'
                                        '[b_good]\nframe_count = 88\n')
    held = scene_now()
    status, text = run_op(bpy.ops.scene.open_scene_profile, filepath=first_bad)
    mcp_check(result, "C_open_refused_first_entry",
              status == ["FINISHED"] and state.scene_profile_path == first_bad
              and state.scene_profile_selection == "NONE" and scene_now() == held,
              {"status": status, "text": text, "bound": state.scene_profile_path,
               "dropdown": state.scene_profile_selection, "held": held, "now": scene_now()})

    # G: Reload with nothing applied tries the refused entry again: refused
    # while the file is unchanged, applied once it is fixed on disk.
    g_again = run_op(bpy.ops.scene.reload_scene_profile)
    g_unchanged = scene_now() == held and state.scene_profile_selection == "NONE"
    write("first_bad.toml", '[a_bad]\nframe_count = 99\n\n[b_good]\nframe_count = 88\n')
    g_fixed = run_op(bpy.ops.scene.reload_scene_profile)
    mcp_check(result, "G_reload_retries_the_refused_entry",
              g_again[0] == ["RAISED"] and "precond" in g_again[1] and g_unchanged
              and g_fixed[0] == ["FINISHED"] and state.frame_count == 99
              and state.scene_profile_selection == "a_bad"
              and row_text(state, "scene_profile_selection") is None,
              {"again": g_again, "fixed": g_fixed, "frame_count": state.frame_count,
               "dropdown": state.scene_profile_selection})

    # H: a binding with no choice made yet reads as its first entry; a
    # refused first choice leaves it on NONE instead of naming that entry.
    h_file = write("h_first_bad.toml", '[a_bad]\nframe_count = 98\nprecond = "NOPE"\n\n'
                                       '[b_good]\nframe_count = 87\n')
    state.scene_profile_path = h_file
    if "scene_profile_selection_name" in state:
        del state["scene_profile_selection_name"]
    h_before = state.scene_profile_selection
    held = scene_now()
    state.scene_profile_selection = "a_bad"
    mcp_check(result, "H_refused_first_choice_reads_none",
              h_before == "a_bad" and state.scene_profile_selection == "NONE"
              and scene_now() == held,
              {"before": h_before, "after": state.scene_profile_selection})

    # D
    state.scene_profile_path = scene_file
    state.scene_profile_selection = "good"
    held = scene_now()
    try:
        bpy.ops.zozo_contact_solver.set(key="scene_profile_selection", value="enum")
        d_text = ""
    except RuntimeError as exc:
        d_text = str(exc)
    mcp_check(result, "D_api_set_refused",
              "precond" in d_text and scene_now() == held
              and state.scene_profile_selection == "good",
              {"text": d_text, "held": held, "now": scene_now(),
               "dropdown": state.scene_profile_selection})

    # E
    def colliders_full():
        return [(c.collider_type, r4(c.thickness), c.enable_active_duration, c.active_duration)
                for c in state.invisible_colliders]

    e_rows = {}
    for label in ("panel", "mcp"):
        state.scene_profile_path = ""
        wall = state.invisible_colliders[0]
        wall.thickness = 0.25
        wall.enable_active_duration = True
        wall.active_duration = 7
        held = colliders_full()
        target = os.path.join(work, "saved_%s.toml" % label)
        if label == "panel":
            status, text = run_op(bpy.ops.scene.save_scene_profile, filepath=target,
                                  entry_name="Saved")
            ok = status == ["FINISHED"]
        else:
            reply = call("save_profile", {"kind": "SCENE", "name": "Saved", "path": target})
            ok = reply.get("status") == "success"
        e_rows[label] = {"saved": ok, "held": held, "now": colliders_full(),
                         "bound": state.scene_profile_path == target,
                         "dropdown": state.scene_profile_selection}
    mcp_check(result, "E_save_keeps_the_scene",
              all(row["saved"] and row["now"] == row["held"] and row["bound"]
                  and row["dropdown"] == "Saved" for row in e_rows.values()),
              e_rows)

    # F
    state.scene_profile_path = scene_file
    state.scene_profile_selection = "good"
    state.scene_profile_selection = "vector"
    f_wanted = row_text(state, "scene_profile_selection")
    call("clear_solver")
    mcp_mod.stop_mcp_server()

    def info_log():
        win = bpy.context.window_manager.windows[0]
        area = max(win.screen.areas, key=lambda a: a.width * a.height)
        old = area.type
        area.type = "INFO"
        try:
            region = [rg for rg in area.regions if rg.type == "WINDOW"][0]
            space = area.spaces.active
            for flag in ("show_report_info", "show_report_warning", "show_report_error",
                         "show_report_operator"):
                setattr(space, flag, True)
            bpy.context.window_manager.clipboard = ""
            with bpy.context.temp_override(window=win, screen=win.screen, area=area,
                                           region=region, space_data=space):
                bpy.ops.info.select_all(action="SELECT")
                bpy.ops.info.report_copy()
        finally:
            area.type = old
        return bpy.context.window_manager.clipboard

    if bpy.app.background:
        mcp_check(result, "F_info_log_carries_refusal", True,
                  {"skipped": "headless Blender has no event loop; the refusal is printed"})
    else:
        f_started = time.monotonic()

        def DEFERRED():
            text = info_log()
            found = bool(f_wanted) and f_wanted in text
            if not found and time.monotonic() - f_started < 10.0:
                return 0.2
            mcp_check(result, "F_info_log_carries_refusal", found,
                      {"wanted": f_wanted, "log_tail": text[-600:]})
            return None

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    if result.get("errors"):
        return {"status": "fail", "violations": result["errors"][:4]}
    return r.report_named_checks(result.get("checks", {}))
