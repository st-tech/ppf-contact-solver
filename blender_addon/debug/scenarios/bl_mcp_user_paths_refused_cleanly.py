# File: scenarios/bl_mcp_user_paths_refused_cleanly.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A file path the user names that cannot be used is refused with a reason
# that names it, and the refusal writes nothing: no file, no binding, no
# folder in whatever directory Blender was started in.
#
# Assertions:
#   A. panel_open_unreadable_binds_nothing -- the Open button of each profile
#      kind (scene, material, pin, connection) given a file that is not TOML,
#      or a folder, is CANCELLED with the reason and leaves the row bound to
#      the file it had. It bound the path first and then raised a traceback.
#   B. panel_save_refused_binds_nothing -- the Save buttons (scene, material,
#      connection) into a read-only file or a folder that does not exist are
#      CANCELLED with the reason, bind nothing and leave the file as it was.
#      They raised a traceback.
#   C. mcp_save_missing_folder_named -- save_profile into a folder that does
#      not exist names that folder, not the staging folder made inside it,
#      and creates nothing.
#   D. mcp_tilde_bound_as_the_panel_reads_it -- save_profile to a '~' path
#      binds the expanded path, so the panel's profile row finds the file.
#      The row asked the disk for '~/...' and showed no file.
#   E. console_log_path_must_be_absolute -- set_console_log_path refuses
#      '~/x.log' and 'x.log' and leaves the field, and a relative path a
#      .blend already holds writes no file in Blender's working directory
#      (a '~' path made a folder named '~' there).
#   F. output_path_must_be_absolute -- capture_viewport_image refuses a
#      relative path for being one, before anything else.
#   G. windows_long_folder_saves -- Windows only: a profile saved into a
#      folder whose ordinary path is long enough that the staging folder
#      inside it is not (Blender is not long-path aware) is written, by MCP
#      and by the panel, as writing the file itself would be.
#   H. windows_unwritable_folder_refused -- Windows only: set_console_log_path
#      into a folder the account is denied writing to is refused, as on
#      POSIX. os.access, which only reads the read-only attribute there,
#      called it writable and every line then failed.
#   I. velocity_axis_schema_agrees -- set_velocity_keyframe's angular_axis
#      states the same bounds and names as add_velocity_keyframe's. The
#      bounds table named the tool twice and kept only its index entry.
#   J. old_entry_refused_whole -- load_profile of an entry whose values the
#      properties would refuse (an enum name this build lacks, a string for
#      a number, a vector of another length, a keyframe or collider value of
#      the wrong type) is refused naming each, and writes nothing: the
#      values before the bad one, the schedules and the colliders stay.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# Drives the add-on's MCP server and its operators; never asks the solver to
# step.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os
import stat
import sys
import tempfile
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
        # (status, error text): an operator's ERROR report arrives as the
        # RuntimeError bpy.ops raises, any other exception is a traceback.
        try:
            return sorted(op("EXEC_DEFAULT", **kw)), ""
        except RuntimeError as exc:
            text = str(exc)
            return ["RAISED"], text
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    root = groups.get_addon_data(bpy.context.scene)
    state = root.state

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    plane = bpy.context.active_object
    plane.name = "Sheet"
    plane.vertex_groups.new(name="Edge")
    cloth = call("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": cloth, "object_names": ["Sheet"]})
    group = root.object_group_0

    work = tempfile.mkdtemp(prefix="ppf_user_paths_")
    good = os.path.join(work, "good.toml")
    for kind, extra in (("SCENE", {}), ("MATERIAL", {"group_uuid": cloth}),
                        ("CONNECTION", {})):
        saved = call("save_profile", dict(extra, kind=kind, name="Kept", path=good))
        if saved.get("status") != "success":
            result["errors"].append("setup save %s: %s" % (kind, saved))
    group.pin_profile_path = good
    garbage = os.path.join(work, "garbage.toml")
    with open(garbage, "w", encoding="utf-8") as f:
        f.write("not toml [[[")

    # A
    owners = [
        ("scene", bpy.ops.scene.open_scene_profile, {}, state, "scene_profile_path"),
        ("material", bpy.ops.object.open_material_profile, {"group_index": 0},
         group, "material_profile_path"),
        ("pin", bpy.ops.object.open_pin_profile, {"group_index": 0},
         group, "pin_profile_path"),
        ("connection", bpy.ops.ssh.open_profile, {}, root.ssh_state, "profile_path"),
    ]
    a_rows = {}
    for label, op, kw, owner, prop in owners:
        for bad in (garbage, work):
            status, text = run_op(op, filepath=bad, **kw)
            a_rows["%s %s" % (label, os.path.basename(bad))] = {
                "status": status, "bound": getattr(owner, prop),
                "reason": "cannot read the profile file" in text
                and "Traceback" not in text}
    mcp_check(result, "A_panel_open_unreadable_binds_nothing",
              all(row["bound"] == good and row["reason"] for row in a_rows.values()),
              a_rows)

    # B
    readonly = os.path.join(work, "readonly.toml")
    with open(readonly, "w", encoding="utf-8") as f:
        f.write("[Old]\nfriction = 0.25\n")
    os.chmod(readonly, stat.S_IREAD)
    with open(readonly, "rb") as f:
        readonly_bytes = f.read()
    missing = os.path.join(work, "no such folder", "p.toml")
    savers = [
        ("scene", bpy.ops.scene.save_scene_profile, {}, state, "scene_profile_path",
         lambda: bpy.ops.scene.clear_scene_profile()),
        ("material", bpy.ops.object.save_material_profile, {"group_index": 0},
         group, "material_profile_path",
         lambda: bpy.ops.object.clear_material_profile(group_index=0)),
        ("connection", bpy.ops.ssh.save_profile, {}, root.ssh_state, "profile_path",
         lambda: bpy.ops.ssh.clear_profile()),
    ]
    b_rows = {}
    for label, op, kw, owner, prop, clear in savers:
        clear()
        for bad, why in ((readonly, "read-only"), (missing, "does not exist")):
            status, text = run_op(op, filepath=bad, entry_name="New", **kw)
            b_rows["%s %s" % (label, why)] = {
                "status": status, "bound": getattr(owner, prop),
                "reason": why in text and "Traceback" not in text}
    with open(readonly, "rb") as f:
        readonly_kept = f.read() == readonly_bytes
    mcp_check(result, "B_panel_save_refused_binds_nothing",
              all(row["bound"] == "" and row["reason"] for row in b_rows.values())
              and readonly_kept and not os.path.exists(os.path.dirname(missing)),
              {"rows": b_rows, "readonly_kept": readonly_kept})
    os.chmod(readonly, stat.S_IREAD | stat.S_IWRITE)

    # C
    refused = call("save_profile", {"kind": "SCENE", "name": "x", "path": missing})
    message = refused.get("message", "")
    mcp_check(result, "C_mcp_save_missing_folder_named",
              refused.get("status") == "error"
              and os.path.dirname(missing) in message
              and ".ppf-writing" not in message
              and not os.path.exists(os.path.dirname(missing)),
              {"reply": refused})

    # D: the home folder is pointed at the work folder, so the test writes
    # nothing in the real one.
    home_var = "USERPROFILE" if sys.platform == "win32" else "HOME"
    home_was = os.environ.get(home_var)
    os.environ[home_var] = work
    try:
        tilde = call("save_profile", {"kind": "SCENE", "name": "Home",
                                      "path": "~/home.toml"})
    finally:
        if home_was is None:
            del os.environ[home_var]
        else:
            os.environ[home_var] = home_was
    panels = __import__(pkg + ".ui.dynamics.panels", fromlist=["_profile_path_exists"])
    expanded = os.path.join(work, "home.toml")
    mcp_check(result, "D_mcp_tilde_bound_as_the_panel_reads_it",
              tilde.get("status") == "success"
              and os.path.isfile(expanded)
              and panels._profile_path_exists(state.scene_profile_path)
              and os.path.normcase(state.scene_profile_path)
              == os.path.normcase(expanded),
              {"reply": tilde.get("message"), "bound": state.scene_profile_path})

    # E
    state.log_file_path = ""
    e_replies = {p: call("set_console_log_path", {"log_file_path": p})
                 for p in ("~/ppf-user-paths.log", "ppf-user-paths.log")}
    field_kept = state.log_file_path == ""
    console = __import__(pkg + ".models.console", fromlist=["console"]).console
    cwd = os.getcwd()
    before = set(os.listdir(cwd))
    state.log_file_path = os.path.join("ppf-user-paths-dir", "held.log")
    console.write("a line for a relative log path")
    console.process_messages()
    state.log_file_path = ""
    appeared = sorted(set(os.listdir(cwd)) - before)
    for name in appeared:
        # Only what this check made, by the names it gave: the folder the
        # held path names, and on code that took them the two paths the
        # tool was asked to set.
        made = os.path.join(cwd, name)
        if name in ("ppf-user-paths-dir", "~") and os.path.isdir(made):
            import shutil
            shutil.rmtree(made)
        elif name == "ppf-user-paths.log":
            os.remove(made)
    mcp_check(result, "E_console_log_path_must_be_absolute",
              all(rep.get("status") == "error"
                  and "not absolute" in rep.get("message", "")
                  for rep in e_replies.values())
              and field_kept and appeared == [],
              {"replies": {k: v.get("message") for k, v in e_replies.items()},
               "field_kept": field_kept, "appeared_in_cwd": appeared})

    # F
    capture = call("capture_viewport_image", {"filepath": "ppf-user-paths.png"})
    # Without a window (the headless leg) there is no viewport to capture,
    # which is refused before the path is read; there only the refusal and
    # the absence of a file are asserted.
    windowed = bpy.context.screen is not None and not bpy.app.background
    mcp_check(result, "F_output_path_must_be_absolute",
              capture.get("status") == "error"
              and (not windowed
                   or "not an absolute path" in capture.get("message", ""))
              and not os.path.exists(os.path.join(cwd, "ppf-user-paths.png")),
              {"reply": capture, "windowed": windowed})

    # G
    if sys.platform == "win32":
        # An ordinary folder path of 230 characters, which Windows creates
        # without the extended form; the staging folder inside it would be
        # 252, past the 247 a folder may have.
        base = os.path.abspath(work)
        deep = os.path.join(base, "L" * max(1, 230 - len(base) - 1))
        os.makedirs(deep)
        long_path = os.path.join(deep, "p.toml")
        bpy.ops.scene.clear_scene_profile()
        over_mcp = call("save_profile", {"kind": "SCENE", "name": "Long",
                                         "path": long_path})
        bpy.ops.scene.clear_scene_profile()
        status, text = run_op(bpy.ops.scene.save_scene_profile,
                              filepath=long_path, entry_name="Panel")
        names = []
        if os.path.isfile(long_path):
            import tomllib
            with open(long_path, "rb") as f:
                names = sorted(tomllib.load(f))
        leftovers = [n for n in os.listdir(deep) if n != "p.toml"]
        mcp_check(result, "G_windows_long_folder_saves",
                  over_mcp.get("status") == "success" and status == ["FINISHED"]
                  and names == ["Long", "Panel"] and leftovers == [],
                  {"mcp": over_mcp.get("message"), "panel": [status, text[-300:]],
                   "entries": names, "leftovers": leftovers,
                   "length": len(long_path)})
    else:
        mcp_check(result, "G_windows_long_folder_saves", True,
                  {"skipped": "Windows only: POSIX has no 260-character limit"})

    # H
    if sys.platform == "win32":
        import subprocess
        # A folder this account may not write in, made with a deny entry,
        # which binds an administrator too. os.access on Windows reads only
        # the read-only attribute, which a folder never has.
        shut = os.path.join(work, "shut")
        os.makedirs(shut)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        # The account by its SID: USERDOMAIN\USERNAME names no account on a
        # machine outside a domain (USERDOMAIN reads WORKGROUP there).
        me = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], check=True,
                            capture_output=True, text=True, creationflags=flags)
        account = "*" + me.stdout.strip().split(",")[-1].strip('"')
        assert account.startswith("*S-"), me.stdout
        subprocess.run(["icacls", shut, "/deny", account + ":(W)"], check=True,
                       capture_output=True, creationflags=flags)
        try:
            state.log_file_path = ""
            shut_reply = call("set_console_log_path",
                              {"log_file_path": os.path.join(shut, "x.log")})
            shut_field = state.log_file_path
        finally:
            subprocess.run(["icacls", shut, "/remove:d", account], check=True,
                           capture_output=True, creationflags=flags)
            state.log_file_path = ""
        mcp_check(result, "H_windows_unwritable_folder_refused",
                  shut_reply.get("status") == "error"
                  and "cannot be written" in shut_reply.get("message", "")
                  and shut_field == "" and os.listdir(shut) == [],
                  {"reply": shut_reply, "field": shut_field})
    else:
        mcp_check(result, "H_windows_unwritable_folder_refused", True,
                  {"skipped": "Windows only: POSIX os.access reads the permission bits"})

    # I
    request_ids[0] += 1
    listed, _raw = mcp_call(pkg, url, "tools/list", {}, request_id=request_ids[0])
    axes = {}
    for tool in (listed.get("result") or {}).get("tools", []):
        if tool["name"] in ("add_velocity_keyframe", "set_velocity_keyframe"):
            axes[tool["name"]] = tool["inputSchema"]["properties"].get("angular_axis")
    mcp_check(result, "I_velocity_axis_schema_agrees",
              len(axes) == 2
              and axes["set_velocity_keyframe"].get("anyOf")
              == axes["add_velocity_keyframe"].get("anyOf")
              and "PC1" in str(axes["set_velocity_keyframe"])
              and "maximum" in str(axes["set_velocity_keyframe"]),
              {"angular_axis": axes})

    # J
    bpy.ops.scene.clear_scene_profile()
    state.dyn_params.clear()
    dyn = state.dyn_params.add()
    dyn.param_type = "GRAVITY"
    dyn.keyframes.add().frame = 1
    second = dyn.keyframes.add()
    second.frame = 10
    second.gravity_value = (0.0, 0.0, -4.0)
    state.invisible_colliders.clear()
    wall = state.invisible_colliders.add()
    wall.collider_type = "WALL"
    wall.friction = 0.25

    def scene_now():
        return {"frame_count": state.frame_count, "step_size": round(state.step_size, 6),
                "precond": state.precond,
                "dyn": [(d.param_type, [(k.frame, tuple(round(v, 4) for v in k.gravity_value))
                                        for k in d.keyframes]) for d in state.dyn_params],
                "colliders": [(c.collider_type, round(c.friction, 4))
                              for c in state.invisible_colliders]}
    held_scene = scene_now()
    old_entries = {
        "enum": ('frame_count = 93\nprecond = "NOPE"\n', "precond"),
        "vector": ('step_size = 0.003\ngravity = [0.0, 1.0]\n', "gravity"),
        "string": ('frame_count = 94\nair_friction = "thick"\n', "air_friction"),
        "keyframe": ('frame_count = 95\n[[e.dyn_params]]\nparam_type = "GRAVITY"\n'
                     '[[e.dyn_params.keyframes]]\nframe = 1\n'
                     '[[e.dyn_params.keyframes]]\nframe = 5\n'
                     'use_hold = false\n'
                     'gravity_value = "down"\n', "gravity_value"),
        "collider": ('frame_count = 96\n[[e.colliders]]\ncollider_type = "WALL"\n'
                     'friction = "rough"\n', "friction"),
    }
    j_rows = {}
    for label, (body, key) in old_entries.items():
        old_path = os.path.join(work, "old-%s.toml" % label)
        with open(old_path, "w", encoding="utf-8") as f:
            f.write("[e]\n" + body)
        reply = call("load_profile", {"kind": "SCENE", "name": "e", "path": old_path})
        j_rows[label] = {"status": reply.get("status"),
                         "names_key": key in reply.get("message", ""),
                         "unchanged": scene_now() == held_scene,
                         "message": reply.get("message", "")[:200]}
    mcp_check(result, "J_old_entry_refused_whole",
              all(row["status"] == "error" and row["names_key"] and row["unchanged"]
                  for row in j_rows.values())
              and state.scene_profile_path == "",
              {"rows": j_rows, "held": held_scene, "now": scene_now()})

    call("clear_solver")
    mcp_mod.stop_mcp_server()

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
