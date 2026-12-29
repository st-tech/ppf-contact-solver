# File: scenarios/bl_mcp_panel_actions.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP tools for panel functions that had none, round-tripped against a
# real Blender with no solve and no connection.
#
# ``bl_mcp_operator_coverage`` holds that every operator and API member has a
# route; this one holds that the routes added for the functions that lacked
# one do what their buttons do, report what their panels show, and refuse bad
# input as a tool result (``isError``) rather than a protocol error. Where a
# tool and a button share one function, the check reads the same state the
# button writes. What needs a solve or a live connection is left to the tools'
# own gates, which ``bl_mcp_tool_schema_invariants`` M exercises disconnected.
#
# Assertions:
#   A. ``examples_list_matches_the_panel_catalog`` -- list_examples names the
#      scripts the Examples panel lists, with their titles and build()
#      parameters, and an entry that cannot be populated carries its error.
#   B. ``populate_example_refuses_bad_input`` -- an unknown example, an
#      unknown parameter, a value of the wrong kind and an unknown target are
#      each an isError result naming what was wrong, and none adds a scene.
#   C. ``populate_example_builds_a_new_scene`` -- the PDRD chain example with
#      three links populates a new scene, which becomes the window's scene and
#      holds the static top link and a PDRD group of the other two; the scene
#      this ran in keeps the groups it had, and the new scene is removed again
#      afterwards.
#   D. ``stale_caches_are_reported_and_removed`` -- get_cache_status reports
#      nothing on a fresh scene, names an object carrying a ContactSolverCache
#      modifier in no group, remove_stale_caches takes it off (and reports
#      nothing removed when called again), and migrate_pc2_cache refuses with
#      nothing to migrate. With another scene shown, an object a group of
#      this scene holds is not stale: neither listed nor stripped.
#   E. ``install_status_and_install_refusal`` -- get_install_status reports
#      the three libraries (cbor2 available, since every upload needs it) and
#      no install running; while an install runs, install_cbor2 and
#      install_paramiko refuse and the status reports it running with no
#      result yet. No install is started: pip is never run.
#   F. ``force_terminate_refuses_remote_and_reports_a_local_kill`` -- with a
#      remote server type and no connection it refuses naming the missing
#      connection; with this platform's native type on a port nothing holds
#      it answers with a kill report for that port that found nothing; a kill
#      that could not inspect the port, or left the server running, is an
#      error that says so.
#   G. ``solver_builds_report_this_tree`` -- list_solver_builds for this
#      platform's native type at this tree reports a GPU and a CPU entry, at
#      least one build, no refusal for a device the tree holds and the native
#      refusal for one it lacks; for a remote type with no connection it
#      refuses telling the caller to connect. Neither it nor list_solver_gpus
#      writes the scene, not even a default project name.
#   H. ``device_arguments_refuse_before_writing`` -- the native connect tools
#      and start_remote_server declare ``device``, and an unknown device is
#      refused naming GPU and CPU with the connection settings unchanged.
#   I. ``remote_status_reports_the_panel_state`` -- get_remote_status's body
#      reports crash_kind, violations, exemptions, session_folder and
#      kill_report, typed, beside its existing fields.
#   J. ``velocity_clipboard_round_trip`` -- paste refuses with the clipboard
#      empty; copy from one object and paste onto another replaces its
#      keyframes with the source's; a muted object is refused.
#   K. ``pin_animation_is_one_implementation`` -- set_pin_animation writes a
#      three-frame animation that get_pin_deformation_status reports, refuses
#      a wrong shape and a single frame by name, and Pin.set_animation refuses
#      the same wrong shape with the same message.
#   L. ``debug_render_and_build_refusals`` -- get_render_animation_status
#      reports no render; stop_render_animation refuses; render_animation
#      refuses while a frame file exists at an output path, naming the count,
#      and leaves the file; build_remote_scene and debug_transfer_without_build
#      refuse with no server; run_uuid_migration answers with its summary;
#      get_shell_command_result reports no command run yet.
#   M. ``force_field_reference_is_the_popup_list`` -- get_force_field_settings
#      carries script_reference, the text the Built-in Functions popup lists,
#      with the language lines and every noise argument in it.
#   N. ``fetch_status_names_unexportable_curves`` -- get_fetch_status carries
#      unexportable_curves, a list.
#   O. ``resolve_tools_refuse_during_a_panel_run`` -- while Resolve All
#      Intersections runs from the panel, resolve_intersections and
#      resolve_all_intersections refuse naming that run.
#   P. ``notebook_delete_refuses_with_no_export`` -- delete_jupyter_notebook's
#      body refuses with no notebook exported, and the button's poll agrees.
#   Q. ``material_keyframes_are_what_transfer_samples`` -- the keyframable
#      sliders list_group_material_keyframes names for a SHELL, a SOLID and a
#      PDRD group can each be keyed with set_group_material_keyframe, and the
#      encode Transfer runs accepts every one of those keys; a slider the tool
#      refuses (a SOLID's Young's modulus) the encode refuses too when keyed
#      by hand; remove_group_material_keyframe takes one key off, and refuses
#      a frame with no key.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. It drives the addon's in-process MCP server and never asks the solver to
# step, so nothing in it is backend-specific. A rig run against a CPU build
# passed it, and that run is the evidence this line rests on.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# headless-ok: the popup is a property read back, not a Blender popup (run with PPF_BLENDER_HEADLESS=1 and passes).

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
# Declaring it here rather than returning a pass from run() keeps a
# scenario that never executed from being counted as one that passed.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

REPO_ROOT = "<<REPO_ROOT>>"
WORKSPACE = "<<WORKSPACE>>"


def flat(text):
    return " ".join((text or "").split())


try:
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    result["phases"].append((time.time(), "mcp_started port=%d" % actual_port))
    counter = [100]

    def call(name, arguments=None):
        # (payload, isError, protocol error) of one tools/call.
        counter[0] += 1
        envelope, _resp = mcp_call(pkg, url, "tools/call",
                                   {"name": name, "arguments": arguments or {}},
                                   request_id=counter[0], timeout=60.0)
        res = envelope.get("result") or {}
        return mcp_tool_payload(envelope), res.get("isError"), envelope.get("error")

    def refused(name, arguments, *phrases):
        payload, is_error, protocol = call(name, arguments)
        message = flat((payload or {}).get("message"))
        ok = is_error is True and protocol is None and all(p in message for p in phrases)
        return ok, {"tool": name, "message": message, "is_error": is_error,
                    "protocol_error": protocol, "expected": list(phrases)}

    def ok_call(name, arguments=None):
        payload, is_error, protocol = call(name, arguments)
        if is_error or protocol is not None:
            raise RuntimeError("%s refused: %r %r" % (name, payload, protocol))
        return payload

    env, _resp = mcp_call(pkg, url, "tools/list", request_id=1)
    served = {t["name"]: t for t in (env.get("result") or {}).get("tools") or []}

    models = __import__(pkg + ".models.groups",
                        fromlist=["iterate_active_object_groups", "get_active_group_by_uuid"])
    scene = bpy.context.scene
    root = getattr(scene, "zozo_contact_solver")
    ssh = root.ssh_state
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    # ----- A. the examples catalog ------------------------------------
    examples_ui = __import__(pkg + ".ui.examples", fromlist=["_load_catalog"])
    panel = examples_ui._load_catalog(force=True)
    listed = ok_call("list_examples")
    entries = listed.get("examples") or []
    by_key = {e["key"]: e for e in entries}
    mismatches = []
    for example in panel:
        entry = by_key.get(example.key)
        if entry is None:
            mismatches.append("%s missing" % example.key)
            continue
        if entry["title"] != example.title:
            mismatches.append("%s title" % example.key)
        if [p["name"] for p in entry["parameters"]] != [p.name for p in example.params]:
            mismatches.append("%s parameters" % example.key)
        if bool(entry["error"]) != bool(example.error):
            mismatches.append("%s error" % example.key)
        if entry["error"] and entry["parameters"]:
            mismatches.append("%s error with parameters" % example.key)
    kinds = {p["kind"] for e in entries for p in e["parameters"]}
    mcp_check(
        result, "A_examples_list_matches_the_panel_catalog",
        len(entries) == len(panel) > 0 and not mismatches
        and kinds <= {"INT", "FLOAT", "BOOL", "STR", "VEC3"}
        and listed.get("count") == len(entries) and "pdrd_chain" in by_key,
        {"keys": sorted(by_key), "panel": [e.key for e in panel],
         "mismatches": mismatches, "kinds": sorted(kinds)},
    )

    # ----- B. populate refusals ------------------------------------------
    scenes_before = len(bpy.data.scenes)
    checks = [
        refused("populate_example", {"example": "no_such_example"},
                "No example named", "pdrd_chain"),
        refused("populate_example", {"example": "pdrd_chain", "parameters": {"links": 3}},
                "has no parameter 'links'", "n_links"),
        refused("populate_example", {"example": "pdrd_chain", "parameters": {"n_links": "3"}},
                "parameter 'n_links' takes an integer"),
        refused("populate_example", {"example": "pdrd_chain", "parameters": {"n_links": True}},
                "parameter 'n_links' takes an integer"),
        refused("populate_example", {"example": "pdrd_chain", "target": "ELSEWHERE"},
                "Parameter 'target' must be one of"),
    ]
    mcp_check(
        result, "B_populate_example_refuses_bad_input",
        all(ok for ok, _ in checks) and len(bpy.data.scenes) == scenes_before,
        {"refusals": [d for _, d in checks],
         "scenes_before": scenes_before, "scenes_after": len(bpy.data.scenes)},
    )

    # ----- D. stale caches -----------------------------------------------
    fresh = ok_call("get_cache_status")
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    copy = bpy.context.active_object
    copy.name = "StaleCopy"
    copy.modifiers.new("ContactSolverCache", "MESH_CACHE")
    listed_stale = ok_call("get_cache_status")
    removed = ok_call("remove_stale_caches")
    again = ok_call("remove_stale_caches")
    after = ok_call("get_cache_status")
    migrate_ok, migrate_d = refused("migrate_pc2_cache", {}, "Nothing to migrate")
    mcp_check(
        result, "D_stale_caches_are_reported_and_removed",
        fresh.get("missing_pc2_paths") == [] and fresh.get("migration") is None
        and fresh.get("stale_caches") == []
        and listed_stale.get("stale_caches") == ["StaleCopy"]
        and removed.get("removed") == ["StaleCopy"]
        and copy.modifiers.get("ContactSolverCache") is None
        and again.get("removed") == [] and after.get("stale_caches") == []
        and migrate_ok,
        {"fresh": fresh, "listed": listed_stale, "removed": removed,
         "again": again, "after": after, "migrate": migrate_d},
    )
    bpy.data.objects.remove(copy, do_unlink=True)

    bpy.ops.mesh.primitive_plane_add(size=1.0)
    member = bpy.context.active_object
    member.name = "OtherSceneMember"
    holder = ok_call("create_group", {"type": "SHELL"})["group_uuid"]
    ok_call("add_objects_to_group",
            {"group_uuid": holder, "object_names": [member.name]})
    member.modifiers.new("ContactSolverCache", "MESH_CACHE")
    home = bpy.context.scene
    elsewhere = bpy.data.scenes.new("Elsewhere")
    bpy.context.window.scene = elsewhere
    seen_elsewhere = ok_call("get_cache_status")
    removed_elsewhere = ok_call("remove_stale_caches")
    bpy.context.window.scene = home
    mcp_check(
        result, "D_another_scenes_cache_is_not_stale",
        seen_elsewhere.get("stale_caches") == []
        and removed_elsewhere.get("removed") == []
        and member.modifiers.get("ContactSolverCache") is not None,
        {"seen": seen_elsewhere, "removed": removed_elsewhere},
    )
    bpy.data.scenes.remove(elsewhere)
    ok_call("delete_group", {"group_uuid": holder})
    bpy.data.objects.remove(member, do_unlink=True)

    # ----- E. install status --------------------------------------------
    module = __import__(pkg + ".core.module", fromlist=["is_installing"])
    idle = ok_call("get_install_status")
    installing = module._install_state()
    saved = installing["installing"]
    installing["installing"] = True
    try:
        busy = ok_call("get_install_status")
        cbor_refused = refused("install_cbor2", {}, "another installation in progress")
        paramiko_refused = refused("install_paramiko", {}, "another installation in progress")
    finally:
        installing["installing"] = saved
    mcp_check(
        result, "E_install_status_and_install_refusal",
        sorted((idle.get("available") or {})) == ["cbor2", "docker", "paramiko"]
        and (idle.get("available") or {}).get("cbor2") is True
        and idle.get("installing") is False
        and busy.get("installing") is True and busy.get("last_result") is None
        and cbor_refused[0] and paramiko_refused[0],
        {"idle": idle, "busy": busy, "install_cbor2": cbor_refused[1],
         "install_paramiko": paramiko_refused[1]},
    )

    # ----- F. force terminate --------------------------------------------
    server_type, path_field, backend_type = platform_native()
    saved_conn = (ssh.server_type, ssh.docker_port, getattr(ssh, path_field),
                  ssh.native_device)
    ssh.server_type = "CUSTOM"
    remote_refused = refused("force_terminate_server", {}, "reached through a connection")
    free_port = mcp_alloc_free_port()
    ssh.server_type = server_type
    ssh.docker_port = free_port
    local = ok_call("force_terminate_server")
    report = local.get("kill_report") or {}
    kill_mod = __import__(pkg + ".core.server_kill", fromlist=["KillReport"])
    real_kill = kill_mod.kill_local_server
    failed = []
    try:
        for kwargs, needle in (
            (dict(checked=False, error="rig: lsof is missing"), "rig: lsof is missing"),
            (dict(killed=(11,), survivors=(11,)), "Still running: pid 11"),
        ):
            kill_mod.kill_local_server = (
                lambda port, kwargs=kwargs: kill_mod.KillReport(
                    where="this machine", port=port, **kwargs))
            failed.append(refused("force_terminate_server", {}, needle))
    finally:
        kill_mod.kill_local_server = real_kill
    mcp_check(
        result, "F_force_terminate_refuses_remote_and_reports_a_local_kill",
        remote_refused[0] and local.get("connected") is False
        and all(f[0] for f in failed)
        and report.get("port") == free_port and report.get("checked") is True
        and report.get("nothing_found") is True and report.get("killed") == [],
        {"remote": remote_refused[1], "local": local, "port": free_port,
         "failed": failed},
    )

    # ----- G. solver builds ------------------------------------------------
    setattr(ssh, path_field, REPO_ROOT)
    conn = __import__(pkg + ".core.connection", fromlist=["native_resolvers"])
    resolver = conn.native_resolvers(backend_type)[0]
    held = [d for d in ("GPU", "CPU") if resolver(REPO_ROOT, d) is not None]
    lacked = [d for d in ("GPU", "CPU") if d not in held]
    ssh.native_device = held[0] if held else "GPU"
    # A list_ tool is annotated read-only, so it may not even default an
    # empty project name.
    root.state.project_name = ""
    builds = ok_call("list_solver_builds")
    gpus = ok_call("list_solver_gpus")
    untouched = root.state.project_name == ""
    lacking = None
    if lacked:
        ssh.native_device = lacked[0]
        lacking = ok_call("list_solver_builds")
    ssh.server_type = "CUSTOM"
    remote_builds_refused = refused("list_solver_builds", {}, "connect first")
    ssh.server_type = server_type
    found = builds.get("builds") or {}
    mcp_check(
        result, "G_solver_builds_report_this_tree",
        builds.get("location") == "local" and bool(builds.get("root"))
        and sorted(found) == ["CPU", "GPU"] and bool(held)
        and all(bool(found[d]) == (d in held) for d in ("GPU", "CPU"))
        and builds.get("selection_refused") is None
        and (lacking is None or bool(lacking.get("selection_refused")))
        and remote_builds_refused[0] and untouched and gpus.get("probed") is False,
        {"builds": builds, "lacking": lacking, "held": held,
         "remote": remote_builds_refused[1], "project_name_untouched": untouched},
    )

    # ----- H. device arguments --------------------------------------------
    declared = {
        name: "device" in ((served.get(name) or {}).get("inputSchema") or {}).get("properties", {})
        for name in ("connect_linux_native", "connect_win_native", "connect_mac_native",
                     "start_remote_server")
    }
    connect_tool = "connect_" + backend_type
    before = (ssh.server_type, getattr(ssh, path_field), ssh.native_device, ssh.docker_port)
    device_refused = refused(connect_tool,
                             {"path": "/nowhere/else", "port": 1234, "device": "TPU"},
                             "Parameter 'device' must be one of")
    after_conn = (ssh.server_type, getattr(ssh, path_field), ssh.native_device, ssh.docker_port)
    mcp_check(
        result, "H_device_arguments_refuse_before_writing",
        all(declared.values()) and device_refused[0] and before == after_conn,
        {"declared": declared, "refusal": device_refused[1],
         "before": list(before), "after": list(after_conn)},
    )
    (ssh.server_type, ssh.docker_port, _path, ssh.native_device) = saved_conn
    setattr(ssh, path_field, _path)

    # ----- I. remote status ------------------------------------------------
    connection = __import__(pkg + ".mcp.handlers.connection", fromlist=["get_remote_status"])
    status = connection.get_remote_status._original_func()
    mcp_check(
        result, "I_remote_status_reports_the_panel_state",
        isinstance(status.get("crash_kind"), str)
        and isinstance(status.get("violations"), list)
        and isinstance(status.get("exemptions"), list)
        and "session_folder" in status and "kill_report" in status
        and "current_status" in status and "server_error" in status,
        {"keys": sorted(status), "crash_kind": status.get("crash_kind"),
         "session_folder": status.get("session_folder")},
    )

    # ----- J. velocity clipboard ----------------------------------------------
    created = ok_call("create_group", {"name": "Bodies", "type": "SOLID"})
    solid = created["group_uuid"]
    for name, x in (("CubeA", -1.0), ("CubeB", 1.0), ("CubeC", 3.0)):
        bpy.ops.mesh.primitive_cube_add(size=0.5, location=(x, 0.0, 1.0))
        bpy.context.active_object.name = name
    ok_call("add_objects_to_group", {"group_uuid": solid,
                                     "object_names": ["CubeA", "CubeB", "CubeC"]})
    for frame, speed in ((1, 2.0), (10, 3.5)):
        ok_call("add_velocity_keyframe", {"group_uuid": solid, "object_name": "CubeA",
                                          "frame": frame, "direction": [1, 0, 0],
                                          "speed": speed})
    ok_call("add_velocity_keyframe", {"group_uuid": solid, "object_name": "CubeB",
                                      "frame": 5, "direction": [0, 1, 0], "speed": 9.0})
    wm = bpy.context.window_manager
    wm.velocity_keyframes_clipboard_valid = False
    empty_paste = refused("paste_velocity_keyframes",
                          {"group_uuid": solid, "object_name": "CubeB"},
                          "velocity clipboard is empty", "copy_velocity_keyframes")
    copied = ok_call("copy_velocity_keyframes", {"group_uuid": solid, "object_name": "CubeA"})
    pasted = ok_call("paste_velocity_keyframes", {"group_uuid": solid, "object_name": "CubeB"})
    rows_a = ok_call("list_velocity_keyframes", {"group_uuid": solid, "object_name": "CubeA"})
    rows_b = ok_call("list_velocity_keyframes", {"group_uuid": solid, "object_name": "CubeB"})
    ok_call("set_object_included", {"group_uuid": solid, "object_name": "CubeC",
                                    "included": False})
    muted = refused("paste_velocity_keyframes", {"group_uuid": solid, "object_name": "CubeC"},
                    "excluded from the simulation", "set_object_included")
    mcp_check(
        result, "J_velocity_clipboard_round_trip",
        empty_paste[0] and copied.get("keyframe_count") == 2
        and pasted.get("replaced_keyframe_count") == 1 and pasted.get("frames") == [1, 10]
        and rows_a.get("keyframes") == rows_b.get("keyframes") and muted[0],
        {"empty_paste": empty_paste[1], "copied": copied, "pasted": pasted,
         "a": rows_a.get("keyframes"), "b": rows_b.get("keyframes"), "muted": muted[1]},
    )

    # ----- K. pin animation -------------------------------------------------
    created = ok_call("create_group", {"name": "Cloth", "type": "SHELL"})
    shell = created["group_uuid"]
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 3.0))
    plane = bpy.context.active_object
    plane.name = "PinPlane"
    plane.vertex_groups.new(name="edge").add([0, 1], 1.0, "REPLACE")
    ok_call("add_objects_to_group", {"group_uuid": shell, "object_names": ["PinPlane"]})
    ok_call("add_pin_vertex_group", {"group_uuid": shell,
                                     "vertex_group_identifier": "PinPlane::edge"})
    rest = [list(v.co) for v in plane.data.vertices]
    frames = [[[c[0], c[1], c[2] + 0.1 * k] for c in rest] for k in range(3)]
    pin_id = "PinPlane::edge"
    wrote = ok_call("set_pin_animation", {"group_uuid": shell,
                                          "vertex_group_identifier": pin_id,
                                          "positions": frames})
    status_pin = ok_call("get_pin_deformation_status",
                         {"group_uuid": shell, "vertex_group_identifier": pin_id})
    shape = refused("set_pin_animation", {"group_uuid": shell,
                                          "vertex_group_identifier": pin_id,
                                          "positions": [[[0, 0, 0]], [[0, 0, 0]]]},
                    "positions must be (n_frames, 4, 3)")
    single = refused("set_pin_animation", {"group_uuid": shell,
                                           "vertex_group_identifier": pin_id,
                                           "positions": frames[:1]},
                     "at least two frames")
    api = __import__(pkg + ".ops.api", fromlist=["solver"])
    api_message = None
    try:
        api.solver.get_group(shell).get_pins()[0].set_animation([[[0, 0, 0]], [[0, 0, 0]]])
    except ValueError as exc:
        api_message = str(exc)
    mcp_check(
        result, "K_pin_animation_is_one_implementation",
        wrote.get("frame_count") == 3 and status_pin.get("frame_count") == 3
        and status_pin.get("has_captured_anim_flag") is True
        and shape[0] and single[0] and api_message is not None
        and api_message == shape[1]["message"],
        {"wrote": wrote, "status": status_pin, "shape": shape[1],
         "single": single[1], "api_message": api_message},
    )

    # ----- L. debug render and build ----------------------------------------
    render_idle = ok_call("get_render_animation_status")
    stop_refused = refused("stop_render_animation", {}, "No Debug Render is running")
    scene.render.filepath = os.path.join(WORKSPACE, "render", "frame_")
    debug_ops = __import__(pkg + ".ui.debug_ops", fromlist=["_expected_frame_paths"])
    first = debug_ops._expected_frame_paths(bpy.context)[0]
    os.makedirs(os.path.dirname(first), exist_ok=True)
    with open(first, "wb") as handle:
        handle.write(b"placeholder")
    render_refused = refused("render_animation", {}, "1 frame file(s) already exist",
                             "overwrite")
    build_refused = refused("build_remote_scene", {}, "not connected")
    transfer_refused = refused("debug_transfer_without_build", {},
                               "not connected")
    migration = ok_call("run_uuid_migration")
    shell_result = ok_call("get_shell_command_result")
    mcp_check(
        result, "L_debug_render_and_build_refusals",
        render_idle == {"status": "success", "running": False, "frames_done": 0,
                        "frames_total": 0, "current_frame": 0, "last_run": None}
        and stop_refused[0] and render_refused[0] and os.path.exists(first)
        and not debug_ops.is_render_anim_running()
        and build_refused[0] and transfer_refused[0]
        and bool(migration.get("message"))
        and shell_result.get("exit_code") is None and shell_result.get("stdout") is None
        and shell_result.get("busy") is False,
        {"idle": render_idle, "stop": stop_refused[1], "render": render_refused[1],
         "build": build_refused[1], "transfer": transfer_refused[1],
         "migration": migration, "shell_result": shell_result},
    )

    # ----- M. force field reference -------------------------------------------
    script_api = __import__(pkg + ".core.script_api", fromlist=["reference_text"])
    ff = ok_call("get_force_field_settings")
    text = ff.get("script_reference") or ""
    mcp_check(
        result, "M_force_field_reference_is_the_popup_list",
        text == script_api.reference_text()
        and all(line in text for line in script_api.LANGUAGE)
        and all(("%s:" % arg) in text for arg, _ in script_api.NOISE_ARGUMENTS),
        {"length": len(text), "head": text[:200]},
    )

    # ----- N. fetch status ------------------------------------------------------
    fetch = ok_call("get_fetch_status")
    mcp_check(
        result, "N_fetch_status_names_unexportable_curves",
        fetch.get("unexportable_curves") == [],
        {"fetch": fetch},
    )

    # ----- O. a panel run of Resolve All Intersections ---------------------------
    intersection_ops = __import__(pkg + ".mesh_ops.intersection_ops", fromlist=["set_busy"])
    intersection_ops.set_busy({"stage": "", "iteration": 0, "pairs": 0, "initial": 0,
                               "started": time.monotonic(), "canceling": False,
                               "place": {}, "passes": 1})
    try:
        rigid_refused = refused("resolve_intersections", {},
                                "already running from the Mesh Repair panel")
        shell_refused = refused("resolve_all_intersections", {},
                                "already running from the Mesh Repair panel")
    finally:
        intersection_ops.set_busy(None)
    mcp_check(
        result, "O_resolve_tools_refuse_during_a_panel_run",
        rigid_refused[0] and shell_refused[0],
        {"resolve_intersections": rigid_refused[1],
         "resolve_all_intersections": shell_refused[1]},
    )

    # ----- P. notebook delete with nothing exported -------------------------------
    jupyter = __import__(pkg + ".mcp.handlers.jupyter", fromlist=["delete_jupyter_notebook"])
    jupyter_ops = __import__(pkg + ".ui.jupyter_ops", fromlist=["JUPYTER_OT_Delete"])
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["MCPError"])
    root.state.jupyter_last_export = ""
    delete_message = None
    try:
        jupyter.delete_jupyter_notebook._original_func()
    except decorators.MCPError as exc:
        delete_message = str(exc)
    mcp_check(
        result, "P_notebook_delete_refuses_with_no_export",
        delete_message == "No notebook has been exported"
        and not jupyter_ops.JUPYTER_OT_Delete.poll(bpy.context),
        {"message": delete_message},
    )

    # ----- Q. material keyframes are what Transfer samples ------------------------
    param_anim = __import__(pkg + ".core.encoder.param_anim",
                            fromlist=["encode_param_anim"])
    encoder = __import__(pkg + ".core.encoder",
                         fromlist=["resolve_fps", "resolve_start_frame"])
    created = ok_call("create_group", {"name": "Bodies2", "type": "PDRD"})
    pdrd = created["group_uuid"]
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(0.0, 3.0, 1.0))
    bpy.context.active_object.name = "PdrdBox"
    ok_call("add_objects_to_group", {"group_uuid": pdrd, "object_names": ["PdrdBox"]})
    listed_keys = {}
    keyed = {}
    behind_switch = (
        ("enable_strain_limit", ("strain_limit_percent",)),
        ("enable_inflate", ("inflate_pressure",)),
        ("enable_plasticity", ("plasticity", "plasticity_threshold")),
        ("enable_bend_plasticity", ("bend_plasticity", "bend_plasticity_threshold", "bend_recovery")),
        ("enable_shear_ratio", ("shear_ratio",)),
        ("keep_folds", ("fold_radius",)),
    )
    for label, uuid in (("SHELL", shell), ("SOLID", solid), ("PDRD", pdrd)):
        listed_keys[label] = ok_call("list_group_material_keyframes",
                                     {"group_uuid": uuid}).get("keyframable") or []
        # Shrink last: a Strain Limit row is not keyed beside a keyed shrink.
        for name in sorted(listed_keys[label], key=lambda n: n.startswith("shrink")):
            group = models.get_active_group_by_uuid(scene, uuid)
            current = float(getattr(group, name))
            # A slider behind a switch is keyed while its row is drawn. The
            # switch goes back off, since Strain Limit and Plasticity do not
            # go beside a keyframed shrink.
            switch = next((s for s, fields in behind_switch if name in fields), None)
            if switch is not None:
                setattr(group, switch, True)
            for frame in (1, 10):
                payload, is_error, _p = call("set_group_material_keyframe",
                                             {"group_uuid": uuid, "property_name": name,
                                              "frame": frame, "value": current})
                keyed.setdefault(label, {})[name] = (
                    keyed.get(label, {}).get(name, True) and not is_error)
            if switch is not None:
                setattr(group, switch, False)
    groups_now = list(models.iterate_active_object_groups(scene))
    state = root.state
    encode_error = None
    try:
        param_anim.encode_param_anim(state, groups_now, encoder.resolve_fps(state),
                                     encoder.resolve_start_frame(state), 20)
    except Exception as exc:
        encode_error = "%s: %s" % (type(exc).__name__, exc)
    refused_key = refused("set_group_material_keyframe",
                          {"group_uuid": solid, "property_name": "solid_young_modulus",
                           "frame": 1, "value": 1000.0},
                          "not keyframable on a SOLID group", "friction")
    shell_keys = ok_call("list_group_material_keyframes", {"group_uuid": shell})
    removed_key = ok_call("remove_group_material_keyframe",
                          {"group_uuid": shell, "property_name": "friction", "frame": 10})
    missing_key = refused("remove_group_material_keyframe",
                          {"group_uuid": shell, "property_name": "friction", "frame": 10},
                          "no keyframe at frame 10")
    # The rule the tools follow is the encoder's: a key on a slider they
    # refuse is refused by Transfer's encode as well.
    solid_group = models.get_active_group_by_uuid(scene, solid)
    solid_group.keyframe_insert(data_path="solid_young_modulus", frame=1)
    bypass_error = None
    try:
        param_anim.encode_param_anim(state, list(models.iterate_active_object_groups(scene)),
                                     encoder.resolve_fps(state),
                                     encoder.resolve_start_frame(state), 20)
    except ValueError as exc:
        bypass_error = str(exc)
    if scene.animation_data is not None:
        scene.animation_data_clear()
    mcp_check(
        result, "Q_material_keyframes_are_what_transfer_samples",
        {"shrink_x", "shrink_y", "friction"} <= set(listed_keys["SHELL"])
        and {"shrink", "friction"} <= set(listed_keys["SOLID"])
        and "solid_young_modulus" not in listed_keys["SOLID"]
        and {"pdrd_restitution", "friction"} <= set(listed_keys["PDRD"])
        and all(all(v.values()) for v in keyed.values())
        and encode_error is None and refused_key[0]
        and [k["frame"] for k in shell_keys["keyframes"]["friction"]] == [1.0, 10.0]
        and [k["frame"] for k in removed_key["keyframes"]] == [1.0]
        and missing_key[0] and bypass_error is not None
        and "solid_young_modulus" in bypass_error,
        {"keyframable": listed_keys, "keyed": keyed, "encode_error": encode_error,
         "refused": refused_key[1], "removed": removed_key, "missing": missing_key[1],
         "bypass_error": bypass_error},
    )

    # ----- C. populate, last: it switches the window's scene ----------------------
    window = bpy.context.window_manager.windows[0]
    original = window.scene
    scenes_before = set(bpy.data.scenes.keys())
    def group_kinds(target):
        return sorted((g.object_type, len(g.assigned_objects))
                      for g in models.iterate_active_object_groups(target))

    original_before = group_kinds(original)
    populated = ok_call("populate_example", {"example": "pdrd_chain",
                                             "parameters": {"n_links": 3}})
    made = bpy.data.scenes.get(populated.get("scene") or "")
    groups = group_kinds(made) if made is not None else []
    switched = window.scene is made
    original_after = group_kinds(original)
    window.scene = original
    if made is not None:
        bpy.data.scenes.remove(made)
    mcp_check(
        result, "C_populate_example_builds_a_new_scene",
        made is not None and populated.get("target") == "NEW"
        and populated.get("parameters") == {"n_links": 3}
        and switched and groups == [("PDRD", 2), ("STATIC", 1)]
        and original_after == original_before
        and set(bpy.data.scenes.keys()) == scenes_before,
        {"populated": populated, "groups": groups, "switched": switched,
         "original_before": original_before, "original_after": original_after},
    )

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        ml.MCP_LIB
        + dl.BUILD_FAILURE_LIB
        + "\nimport traceback\n"
        + _DRIVER_BODY
        .replace("<<REPO_ROOT>>", REPO_ROOT_POSIX)
        .replace("<<WORKSPACE>>", ctx.workspace.replace("\\", "/"))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
