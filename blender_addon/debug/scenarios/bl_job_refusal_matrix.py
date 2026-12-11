# File: scenarios/bl_job_refusal_matrix.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every button, MCP tool and scripting call that a running job must refuse
# refuses under it, and every one it must not refuse goes ahead: the add-on
# against the job layer's refusal matrix (_job_matrix.json).
#
# Each job is stood in for by the state it leaves while it runs: the flag of
# a bake, a static or pin capture, Render Animation, an encode or a Resolve
# run, and for the solver's jobs the add-on's state (a fetch downloading, its
# frames waiting to be applied, a Run the server has not yet taken up, a
# Resume starting, a simulation running). The connection is the state of a
# server holding a finished, resumable run, so the solver buttons are open
# when nothing runs. Nothing is solved, rendered, captured or uploaded: the
# MCP and API routes run their own code up to the operator they press, which
# is recorded instead of run.
#
#   A. matrix -- for every job (each of its stand-ins) and every route of
#      every entry point, the route refuses, naming the job, exactly when
#      the model's matrix says so. A poll counts as refused when it is open
#      with no job and closed under it; a tool or call when it fails naming
#      the job.
#   B. idle_open -- with no job, every poll the matrix needs open is open.
#   C. mutants -- each refusal function of the job layer made to refuse
#      nothing is caught by A (at least one pair goes wrong). A mutant A
#      does not catch names a function the matrix does not depend on.
#   E. standins_set_the_jobs_state -- each stand-in changes exactly the
#      signature _job_lib.STANDIN_DELTAS gives its job, and leaves nothing
#      behind; bl_job_matrix_real_jobs holds the real jobs to the same table.
#
# Before the fix (pass 25): Transfer and Update Params were open under
# Render Animation; Run, Resume, Resume From and Fetch All under a Resolve
# run; the mesh edits, Snap and the timeline buttons while a Run waited to be
# taken up; Resolve, the captures, Render Animation and a bake while a run or
# resume was starting; Migrate PC2 Cache under a fetch or a simulation;
# Remove Stale Cache under Render Animation; and clearing a capture was
# refused while a Run started though nothing it deletes is written by it.

from __future__ import annotations

import json
from pathlib import Path

from . import _driver_lib as dl
from . import _job_lib as jl
from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: polls, flags and handlers only; no window, GL or popup.
BACKENDS = ("real",)

MATRIX = Path(__file__).with_name("_job_matrix.json")


_DRIVER_BODY = r"""
import time
import traceback
import numpy as np
from dataclasses import replace

result.setdefault("errors", [])
result.setdefault("checks", {})
proxied = []

try:
    t_start = time.monotonic()
    dh = DriverHelpers(pkg, result)

    def imp(name):
        return __import__(pkg + name, fromlist=["x"])

    reg = imp(".mcp.decorators").get_handler_registry()
    sdo = imp(".ui.dynamics.static_deform_ops")
    pco = imp(".ui.dynamics.pin_capture_ops")
    bko = imp(".ui.dynamics.bake_ops")
    gro = imp(".ui.dynamics.group_ops")
    dbg = imp(".ui.debug_ops")
    enc = imp(".core.encode_progress")
    iso = imp(".mesh_ops.intersection_ops")
    cln = imp(".mesh_ops.cleaning_ops")
    snp = imp(".mesh_ops.snap_ops")
    sol = imp(".ui.solver")
    stm = imp(".core.state")
    fac = imp(".core.facade")
    pc2 = imp(".core.pc2")
    groups = imp(".models.groups")
    engine = fac.engine
    com = imp(".core.client").communicator
    runner = com._runner

    # ---------------------------------------------------------------
    # The scene

    sheet = dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.configure_state(project_name="job_matrix", frame_count=10)
    scene = bpy.context.scene
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(sheet.name)
    cloth.create_pin(sheet.name, "AllPin")
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 3.0, 0.0))
    leaver = bpy.context.active_object
    leaver.name = "Leaver"
    cloth.add(leaver.name)
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, -2.0))
    wall = bpy.context.active_object
    wall.name = "Wall"
    wall.shape_key_add(name="Basis")
    lift = wall.shape_key_add(name="Lift")
    lift.value = 0.0
    lift.keyframe_insert("value", frame=1)
    lift.value = 1.0
    lift.keyframe_insert("value", frame=5)
    walls = dh.api.solver.create_group("Walls", "STATIC")
    walls.add(wall.name)
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(5.0, 0.0, 0.0))
    stray = bpy.context.active_object
    stray.name = "Stray"
    # The pin moves by a deformer: a Hook to an animated empty.
    mover = bpy.data.objects.new("Mover", None)
    scene.collection.objects.link(mover)
    mover.keyframe_insert("location", frame=1)
    mover.location = (0.0, 0.0, 1.0)
    mover.keyframe_insert("location", frame=5)
    hook = sheet.modifiers.new("Hook", "HOOK")
    hook.object = mover
    hook.vertex_group = "AllPin"
    bpy.ops.mesh.primitive_ico_sphere_add(radius=0.3, location=(3.0, 3.0, 0.0))
    ball = bpy.context.active_object
    ball.name = "Ball"
    state = groups.get_addon_data(scene).state
    uuids = imp(".core.uuid_registry")
    state.snap_object_a = uuids.get_or_create_object_uuid(sheet)
    state.snap_object_b = uuids.get_or_create_object_uuid(wall)
    pc2_dir = pc2.get_pc2_dir()
    import os
    os.makedirs(pc2_dir, exist_ok=True)
    walls_slot = groups.get_group_slot_index(scene, walls.uuid)
    cloth_slot = groups.get_group_slot_index(scene, cloth.uuid)

    def member_cache(on):
        # A solved Sheet: a PC2 file and its ContactSolverCache modifier.
        if on and not pc2.has_mesh_cache(sheet):
            key = pc2.object_pc2_key(sheet)
            path = pc2.get_pc2_path(key)
            co = np.array([tuple(v.co) for v in sheet.data.vertices], dtype=np.float32)
            pc2.write_pc2(path, [co, co, co])
            pc2.setup_mesh_cache_modifier(sheet, path, frame_start=1.0)
        elif not on and pc2.has_mesh_cache(sheet):
            pc2.cleanup_mesh_cache(sheet)

    def captured():
        # A recorded deformation of the Wall, as a capture leaves it: the
        # encode needs it, and the clears delete it.
        if not sdo.object_has_deformation_cache(wall):
            co = np.array([tuple(v.co) for v in wall.data.vertices], dtype=np.float32)
            frames = np.stack([co] * 5)
            pc2.write_static_deform_pc2(wall, frames, pc2.capture_record_for(
                wall.matrix_world.copy(), int(scene.frame_start), pc2.CAPTURE_SAMPLED))

    def select_ball():
        for obj in bpy.context.view_layer.objects:
            obj.select_set(obj is ball)
        bpy.context.view_layer.objects.active = ball

    class _Backend:
        backend_type = "linux_native"
        current_directory = ""
        server_port = 0

    def stray_cache():
        if not pc2.has_mesh_cache(stray):
            path = os.path.join(pc2_dir, "stray_copy.pc2")
            co = np.array([tuple(v.co) for v in stray.data.vertices], dtype=np.float32)
            pc2.write_pc2(path, [co, co])
            pc2.setup_mesh_cache_modifier(stray, path, frame_start=1.0)

    made = []

    def fresh_cube(tag):
        bpy.ops.mesh.primitive_cube_add(size=0.4, location=(8.0, 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = "Edit_" + tag
        made.append(obj)
        return obj

    def drop_made():
        while made:
            obj = made.pop()
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)

    # ---------------------------------------------------------------
    # The connection: a server holding a finished, resumable run of this
    # project, its frames not fetched.

    def online(**changes):
        with engine._lock:
            base = dict(phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                        solver=stm.Solver.RESUMABLE, activity=stm.Activity.IDLE,
                        remote_root="/tmp/_rig_job_matrix")
            base.update(changes)
            engine._state = replace(stm.AppState(), **base)

    def response(**fields):
        runner._response_cache.clear()
        runner._response_cache.record({
            "status": "READY", "frame": 5, "saved_states": [3], "data": "READY",
            **fields})

    saved_state = engine.state
    saved_project = runner.project_name
    saved_backend = runner._backend
    runner.project_name = "job_matrix"
    runner._backend = _Backend()

    def connect_idle():
        online()
        response()

    def offline():
        with engine._lock:
            engine._state = saved_state
        runner._response_cache.clear()
        runner.project_name = saved_project
        runner._backend = saved_backend

    # ---------------------------------------------------------------
    # The jobs, each by its stand-ins: (label, on, off)

    def flag(d, key):
        return (lambda: d.__setitem__(key, True), lambda: d.__setitem__(key, False))

    def engine_job(**changes):
        return (lambda: online(**changes), connect_idle)

    def frames_waiting():
        # A frame fetched and not yet applied, in the runner's queue (which
        # com.animation copies).
        with runner._anim_lock:
            runner._anim_frames.append((1, None))

    def frames_drained():
        with runner._anim_lock:
            runner._anim_frames.clear()

    def in_hand(on):
        # The frame pump part way through writing a frame it took from the
        # queue, which is then empty.
        with runner._anim_lock:
            runner._applying = on

    START = dict(solver=stm.Solver.STARTING, starting_poll_guard=1)
    JOBS = {
        "Bake": [("bake",) + flag(bko._bake_job, "active")],
        "StaticCap": [("static_capture",) + flag(sdo._capture_job, "active")],
        "PinCap": [("pin_capture",) + flag(pco._capture_job, "active")],
        "Render": [("render",) + flag(dbg._render_anim_state, "running")],
        "Encode": [("encode", lambda: enc.begin(2, "probe"), enc.end)],
        "Resolve": [("resolve", lambda: iso.set_busy({"canceling": False}),
                     lambda: iso.set_busy(None))],
        "Fetch": [
            ("fetching",) + engine_job(activity=stm.Activity.FETCHING),
            ("applying",) + engine_job(activity=stm.Activity.APPLYING),
        ],
        "Pump": [("frames_waiting", frames_waiting, frames_drained),
                 ("frame_in_hand", lambda: in_hand(True), lambda: in_hand(False))],
        "RunStart": [("run_start",) + engine_job(
            own_start=True, run_clears_record=True, start_drops_buffer=True, **START)],
        "Sim": [
            ("resume_start",) + engine_job(own_resume=True, **START),
            ("taken_up", lambda: (online(solver=stm.Solver.STARTING, own_start=True),
                                  response(status="BUSY")), connect_idle),
            ("running", lambda: (online(solver=stm.Solver.RUNNING),
                                 response(status="BUSY")), connect_idle),
            ("run_ending",) + engine_job(solver=stm.Solver.RUNNING),
        ],
    }
    # Words naming each job in a refusal (lowercase).
    PHRASES = JOB_PHRASES

    # ---------------------------------------------------------------
    # The routes. A job-starting or server operator pressed by a tool or a
    # call is recorded, not run: the matrix is about whether it is let
    # through, and pressing it would start what it starts.

    RECORDED = {
        "solver.transfer", "solver.update_params", "solver.run", "solver.resume",
        "solver.resume_from", "solver.fetch_remote_data", "solver.clear_animation",
        "solver.bake_all_animation", "solver.bake_all_single_frame",
        "solver.recapture_all_deformations", "solver.migrate_pc2_folder",
        "solver.clear_all_deformations",
        "object.bake_animation", "object.bake_single_frame",
        "object.capture_static_deformation", "object.capture_pin_deformation",
        "object.clear_static_deformation", "object.clear_pin_deformation",
        "object.resolve_intersections", "object.resolve_all_intersections",
        "debug.render_animation", "debug.transfer_without_build",
        "solver.delete_remote_data", "debug.build",
    }
    pressed = []

    class _Op:
        def __init__(self, real, idname):
            self._real, self._idname = real, idname

        def __call__(self, *args, **kwargs):
            if self._idname in RECORDED:
                if not self._real.poll():
                    # The real operator raises with its poll message and
                    # runs nothing.
                    return self._real(*args, **kwargs)
                pressed.append(self._idname)
                return {"FINISHED"}
            return self._real(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._real, name)

    class _Cat:
        def __init__(self, real, cat):
            self._real, self._category = real, cat

        def __getattr__(self, name):
            return _Op(getattr(self._real, name), self._category + "." + name)

    class _Ops:
        def __getattr__(self, cat):
            return _Cat(getattr(bpy.ops, cat), cat)

    class _Bpy:
        ops = _Ops()

        def __getattr__(self, name):
            return getattr(bpy, name)

    import sys as _sys
    for modname, mod in list(_sys.modules.items()):
        if (modname.startswith(pkg + ".mcp.handlers.") or modname.startswith(pkg + ".ops.api.")) \
                and getattr(mod, "bpy", None) is bpy:
            mod.bpy = _Bpy()
            proxied.append(mod)

    def mcp(tool, args=None):
        def call():
            reply = reg[tool]["func"](dict(args or {}))
            return reply.get("status") == "error", str(reply.get("message", reply))
        return call

    def api(fn):
        def call():
            try:
                fn()
            except Exception as exc:
                return True, "%s: %s" % (type(exc).__name__, exc)
            return False, ""
        return call

    def poll(idname, **override):
        cat, name = idname.split(".", 1)
        op = getattr(getattr(bpy.ops, cat), name)

        def call():
            if op.poll():
                return False, ""
            try:
                op("EXEC_DEFAULT", **override)
            except RuntimeError as exc:
                return True, str(exc)
            except TypeError as exc:
                return True, str(exc)
            return True, "<poll false but the call ran>"
        return call

    edit_n = [0]

    def resume_from():
        def call():
            reply = reg["list_checkpoint_frames"]["func"]({})
            listed = (reply.get("result") or reply).get("checkpoint_frames") or [0]
            frame = listed[0]
            return mcp("resume_simulation_from", {"frame": frame})()
        return call

    def cleared(fn):
        return fn

    def edited(fn):
        # A route that writes a fresh object of its own each time.
        def call():
            edit_n[0] += 1
            obj = fresh_cube(str(edit_n[0]))
            return fn(obj)()
        return call

    def snap_pair(kind):
        # The Leaver (a SHELL) stitched to the Wall (a STATIC), then put back
        # and its stitch taken off.
        def call():
            home = tuple(leaver.location)
            try:
                if kind == "mcp":
                    return mcp("snap_to_vertices", {"object_a": leaver.name,
                                                    "object_b": wall.name})()
                return api(lambda: dh.api.solver.snap(leaver.name, wall.name))()
            finally:
                leaver.location = home
                dh.api.solver.clear_merge_pairs()
        return call

    def leaver_back():
        members = getattr(groups.get_addon_data(scene), "object_group_%d" % cloth_slot)
        if leaver.name not in [a.name for a in members.assigned_objects]:
            cloth.add(leaver.name)

    def remove_member(kind):
        def call():
            leaver_back()
            if kind == "mcp":
                return mcp("remove_object_from_group",
                           {"group_uuid": cloth.uuid, "object_name": leaver.name})()
            return api(lambda: cloth.remove(leaver.name))()
        return call

    def stale(kind):
        def call():
            stray_cache()
            if kind == "mcp":
                return mcp("remove_stale_caches")()
            return poll("solver.remove_stale_caches")()
        return call

    # (entry, route label, call, member cache wanted: True/False/None)
    ROUTES = [
        ("EBake", "poll solver.bake_all_animation", poll("solver.bake_all_animation"), True),
        ("EBake", "mcp bake_all_animation", mcp("bake_all_animation"), True),
        ("EBake", "mcp bake_group_animation",
         mcp("bake_group_animation", {"group_uuid": cloth.uuid, "object_name": "Sheet"}), True),
        ("EBakeFrame", "poll solver.bake_all_single_frame",
         poll("solver.bake_all_single_frame"), True),
        ("EBakeFrame", "mcp bake_all_single_frame", mcp("bake_all_single_frame"), True),
        ("EStaticCap", "poll object.capture_static_deformation",
         poll("object.capture_static_deformation", group_index=walls_slot), None),
        ("EStaticCap", "mcp capture_static_deformation",
         mcp("capture_static_deformation", {"group_uuid": walls.uuid, "object_name": "Wall"}), None),
        ("EPinCap", "poll object.capture_pin_deformation",
         poll("object.capture_pin_deformation", group_index=cloth_slot), None),
        ("EPinCap", "mcp capture_pin_deformation",
         mcp("capture_pin_deformation", {"group_uuid": cloth.uuid,
                                         "vertex_group_identifier": "Sheet::AllPin"}), None),
        ("ERecapture", "poll solver.recapture_all_deformations",
         poll("solver.recapture_all_deformations"), None),
        ("ERecapture", "mcp recapture_all_deformations", mcp("recapture_all_deformations"), None),
        ("ERecapture", "api recapture_all_deformations",
         api(lambda: dh.api.solver.recapture_all_deformations()), None),
        ("ERender", "poll debug.render_animation", poll("debug.render_animation"), None),
        ("ERender", "mcp render_animation", mcp("render_animation"), None),
        ("EResolve", "poll object.resolve_intersections", poll("object.resolve_intersections"), None),
        ("EResolve", "poll object.resolve_all_intersections",
         poll("object.resolve_all_intersections"), None),
        ("EResolve", "mcp resolve_intersections", mcp("resolve_intersections"), None),
        ("EResolve", "mcp resolve_all_intersections", mcp("resolve_all_intersections"), None),
        ("ETransfer", "poll solver.transfer", poll("solver.transfer"), False),
        ("ETransfer", "poll debug.transfer_without_build", poll("debug.transfer_without_build"), False),
        ("ETransfer", "mcp transfer_data", mcp("transfer_data"), False),
        ("ETransfer", "mcp debug_transfer_without_build", mcp("debug_transfer_without_build"), False),
        ("EUpdateParams", "poll solver.update_params", poll("solver.update_params"), False),
        ("EUpdateParams", "mcp update_params", mcp("update_params"), False),
        ("ERun", "poll solver.run", poll("solver.run"), False),
        ("ERun", "mcp run_simulation", mcp("run_simulation"), False),
        ("EResume", "poll solver.resume", poll("solver.resume"), False),
        ("EResume", "poll solver.resume_from", poll("solver.resume_from"), False),
        ("EResume", "mcp resume_simulation", mcp("resume_simulation"), False),
        ("EResume", "mcp resume_simulation_from", resume_from(), False),
        ("EFetch", "poll solver.fetch_remote_data", poll("solver.fetch_remote_data"), False),
        ("EFetch", "mcp fetch_animation", mcp("fetch_animation"), False),
        ("EDeleteRemote", "poll solver.delete_remote_data", poll("solver.delete_remote_data"), None),
        ("EDeleteRemote", "mcp delete_remote_data", mcp("delete_remote_data"), None),
        ("EBuild", "poll debug.build", poll("debug.build"), None),
        ("EBuild", "mcp build_remote_scene", mcp("build_remote_scene"), None),
        ("EMeshEdit", "poll object.merge_by_distance", poll("object.merge_by_distance"), None),
        ("EMeshEdit", "poll object.symmetric_triangulate", poll("object.symmetric_triangulate"), None),
        ("EMeshEdit", "mcp symmetric_triangulate",
         edited(lambda o: mcp("symmetric_triangulate", {"object_names": [o.name]})), None),
        ("EMeshEdit", "mcp merge_by_distance",
         edited(lambda o: mcp("merge_by_distance", {"object_names": [o.name],
                                                    "acknowledge": True})), None),
        ("EMeshEdit", "api symmetric_triangulate",
         edited(lambda o: api(lambda: dh.api.solver.symmetric_triangulate(o.name))), None),
        ("EMeshEdit", "mcp convert_to_particle_mesh",
         edited(lambda o: mcp("convert_to_particle_mesh",
                              {"object_name": o.name, "grain_radius": 0.04})), None),
        ("ESnap", "poll object.snap_to_vertices", poll("object.snap_to_vertices"), None),
        ("ESnap", "mcp snap_to_vertices", snap_pair("mcp"), None),
        ("ESnap", "api snap", snap_pair("api"), None),
        ("EClearAnim", "poll solver.clear_animation", poll("solver.clear_animation"), True),
        ("EClearAnim", "mcp clear_local_animation", mcp("clear_local_animation"), True),
        ("EClearCapture", "poll solver.clear_all_deformations",
         cleared(poll("solver.clear_all_deformations")), None),
        ("EClearCapture", "mcp clear_all_deformations", cleared(mcp("clear_all_deformations")), None),
        ("EClearCapture", "poll object.clear_static_deformation",
         cleared(poll("object.clear_static_deformation", group_index=walls_slot)), None),
        ("EClearCapture", "mcp clear_static_deformation",
         cleared(mcp("clear_static_deformation",
                     {"group_uuid": walls.uuid, "object_name": "Wall"})), None),
        ("EMigrate", "poll solver.migrate_pc2_folder", poll("solver.migrate_pc2_folder"), None),
        ("EMigrate", "mcp migrate_pc2_cache", mcp("migrate_pc2_cache"), None),
        ("ERemoveMember", "poll object.remove_object_from_group",
         poll("object.remove_object_from_group", group_index=cloth_slot), None),
        ("ERemoveMember", "mcp remove_object_from_group", remove_member("mcp"), None),
        ("ERemoveMember", "api group.remove", remove_member("api"), None),
        ("ERemoveStale", "poll solver.remove_stale_caches", stale("poll"), None),
        ("ERemoveStale", "mcp remove_stale_caches", stale("mcp"), None),
        ("EFrameKey", "poll scene.add_save_checkpoint", poll("scene.add_save_checkpoint"), None),
    ]
    # Let through, clear_solver deletes every group of the fixture: it is
    # tried last, alone (D), and not in the mutant passes (the other routes
    # of the entry catch a mutant of its refusal).

    entries_in_model = set(MATRIX["entries"])
    routed = {e for e, _, _, _ in ROUTES}
    missing = sorted(entries_in_model - routed)

    def reset_jobs():
        for job, setups in JOBS.items():
            for _label, _on, off in setups:
                off()
        bko._reset_job() if bko._bake_job.get("active") else None
        sdo._reset_job() if sdo._capture_job.get("active") else None
        pco._reset_job() if pco._capture_job.get("active") else None
        dbg._render_anim_state["running"] = False
        enc.end()
        iso.set_busy(None)
        frames_drained()
        in_hand(False)
        connect_idle()

    current = [None]

    def fixture_broken():
        names = {g.name for g in groups.iterate_active_object_groups(scene)}
        return not {"Cloth", "Walls"} <= names

    def route_result(call, cache):
        if cache is not None:
            member_cache(cache)
        select_ball()
        captured()
        before = len(pressed)
        try:
            refused, text = call()
        except Exception as exc:
            refused, text = True, "EXCEPTION %s: %s" % (type(exc).__name__, exc)
        finally:
            drop_made()
        if fixture_broken():
            raise RuntimeError("the fixture was broken by %r (%s)" % (current[0], text[:300]))
        leaver_back()
        return refused, text, len(pressed) > before

    def matrix_pass(record_all=False, routes=ROUTES):
        refuses = {j: set(v) for j, v in MATRIX["refuses"].items()}
        bad, open_idle, closed_idle, rows = [], {}, [], []
        reset_jobs()
        # With no job: which polls are open. A tool or a call is not made
        # with no job: it would do what it does.
        for entry, label, call, cache in routes:
            if not label.startswith("poll"):
                continue
            refused, text, _ = route_result(call, cache)
            open_idle[label] = not refused
            if label.startswith("poll") and refused:
                closed_idle.append((label, text[:160]))
            reset_jobs()
        for job, setups in JOBS.items():
            phrases = PHRASES[job]
            for jlabel, on, off in setups:
                for entry, label, call, cache in routes:
                    if cache is not None:
                        member_cache(cache)
                    current[0] = (job, jlabel, label)
                    on()
                    status = com.info.status.value.lower()
                    try:
                        refused, text, ran = route_result(call, cache)
                    finally:
                        off()
                        reset_jobs()
                    low = text.lower()
                    named = any(p in low for p in phrases) or (
                        job in ("Fetch", "RunStart", "Sim") and status in low)
                    if label.startswith("poll"):
                        by_job = refused and (open_idle[label] or named)
                    else:
                        by_job = refused and named
                    want = entry in refuses[job]
                    row = (job, jlabel, entry, label, "refuse" if want else "admit",
                           "refused" if by_job else ("refused-other" if refused else "admitted"),
                           text[:160])
                    if record_all:
                        rows.append(row)
                    # Admitted means done: a tool or a call that fails for
                    # another reason proves nothing about the job.
                    if want != by_job or (not want and refused):
                        bad.append(row)
        return bad, open_idle, closed_idle, rows

    connect_idle()
    member_cache(False)

    # E. Each stand-in changes exactly what _job_lib.STANDIN_DELTAS says,
    # which bl_job_matrix_real_jobs holds each real job to.
    reset_jobs()
    idle_sig = job_signature(pkg)
    standin_wrong, standin_seen = {}, set()
    for job, setups in JOBS.items():
        for jlabel, on, off in setups:
            standin_seen.add(jlabel)
            on()
            try:
                got = job_delta(job_signature(pkg), idle_sig)
            finally:
                off()
                reset_jobs()
            if got != STANDIN_DELTAS.get(jlabel) or STANDIN_JOB.get(jlabel) != job:
                standin_wrong[jlabel] = {"set": got, "expected": STANDIN_DELTAS.get(jlabel),
                                         "job": job}
    after_sig = job_signature(pkg)
    dh.record("E_standins_set_the_jobs_state",
              not standin_wrong and standin_seen == set(STANDIN_DELTAS)
              and after_sig == idle_sig,
              {"wrong": standin_wrong,
               "unused": sorted(set(STANDIN_DELTAS) - standin_seen),
               "unlisted": sorted(standin_seen - set(STANDIN_DELTAS)),
               "left_after": job_delta(after_sig, idle_sig)})

    t0 = time.monotonic()
    bad, open_idle, closed_idle, rows = matrix_pass(record_all=True)
    t_pass = time.monotonic() - t0
    result["timing"] = {"setup": t0 - t_start, "pass": t_pass}
    dh.record("A_matrix", not bad and not missing,
              {"mismatched": bad[:60], "n_mismatched": len(bad),
               "entries_without_route": missing, "pairs": len(rows),
               "seconds": round(t_pass, 2)})
    # Polls that cannot be opened here, each judged by the reason it names.
    IDLE_CLOSED = {
        # It needs a .blend saved under another name than its cache folder's.
        "poll solver.migrate_pc2_folder",
    }
    closed_idle = [c for c in closed_idle if c[0] not in IDLE_CLOSED]
    dh.record("B_idle_open", not closed_idle, {"closed": closed_idle})

    # -----------------------------------------------------------------
    # Mutants: each refusal function made to refuse nothing.

    def nothing(*_a, **_k):
        return ""

    def never(*_a, **_k):
        return True

    MUTANTS = [
        (sdo, "scene_job_refusal", nothing), (sdo, "frame_walk_refusal", nothing),
        (sdo, "capture_refusal", nothing), (sdo, "capture_clear_refusal", nothing),
        (sdo, "_resolve_refusal", nothing),
        (sol, "frame_delivery_refusal", nothing), (sol, "frames_arriving_refusal", nothing),
        (sol, "solver_cache_delete_refusal", nothing), (sol, "solver_writes_refusal", nothing),
        (sol, "starting_refusal", nothing), (sol, "run_start_refusal", nothing),
        (sol, "cache_folder_refusal", nothing),
        (cln, "mesh_edit_refusal", nothing), (gro, "group_removal_refusal", nothing),
        (dbg, "render_start_refusal", nothing), (bko, "_bake_refusal", nothing),
        (snp, "snap_refusal", nothing), (iso, "resolve_start_refusal", nothing),
    ]
    escaped, caught, absent = [], {}, []
    t0 = time.monotonic()
    for mod, name, stub in MUTANTS:
        fn = getattr(mod, name, None)
        if fn is None:
            absent.append(name)
            continue
        code = fn.__code__
        fn.__code__ = stub.__code__
        try:
            mbad, _o, _c, _r = matrix_pass()
        finally:
            fn.__code__ = code
            reset_jobs()
        if mbad:
            caught[name] = len(mbad)
        else:
            escaped.append(name)
    t_mut = time.monotonic() - t0
    result["timing"]["mutants"] = t_mut
    dh.record("C_mutants", not escaped and not absent,
              {"escaped": escaped, "absent": absent, "caught": caught,
               "seconds": round(t_mut, 2)})
    result["rows"] = [list(x) for x in rows]

    # D. clear_solver (and the scripting API's solver.clear(), which it
    # runs) under every job the matrix refuses Clear Local Animation under;
    # the first one let through ends the check, since it empties the scene.
    let_through, refused_text = None, {}
    for job, setups in JOBS.items():
        if "EClearAnim" not in MATRIX["refuses"][job]:
            continue
        for jlabel, on, off in setups:
            member_cache(True)
            on()
            try:
                reply = reg["clear_solver"]["func"]({})
            finally:
                off()
                reset_jobs()
            text = str(reply.get("message", "")).lower()
            if reply.get("status") != "error" or not any(p in text for p in PHRASES[job]):
                let_through = (job, jlabel, str(reply)[:300])
                break
            refused_text[jlabel] = text[:120]
        if let_through:
            break
    dh.record("D_clear_solver", let_through is None,
              {"let_through": let_through, "refused": refused_text})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
finally:
    try:
        for mod in proxied:
            mod.bpy = bpy
        reset_jobs()
        offline()
    except Exception as exc:
        result["errors"].append("cleanup: %s: %s" % (type(exc).__name__, exc))
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    return dl.DRIVER_LIB + jl.JOB_LIB + "\nMATRIX = " + repr(matrix) + "\n" + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
