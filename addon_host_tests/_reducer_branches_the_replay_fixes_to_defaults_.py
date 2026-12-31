# File: _reducer_branches_the_replay_fixes_to_defaults_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The model replay sends the same payloads and the same root on every
# Transfer, UploadOnly, Connected and Resume, so a change to the branch that
# only another value reaches passes it. These tests take those branches.

import dataclasses
import ast
from pathlib import Path

from conftest import load_addon_module

S = load_addon_module("core.state")
P = load_addon_module("core.protocol")
E = load_addon_module("core.events")
T = load_addon_module("core.transitions")


def _online(**kw):
    return S.AppState(
        phase=S.Phase.ONLINE, server=S.Server.RUNNING, solver=S.Solver.READY,
        remote_root="/r", **kw)


def _build(d, p):
    return E.BuildPipelineRequested(
        data=d, param=p, data_hash="dh", param_hash="ph", message="m",
        preserve_output=False, upload_id="u")


def _upload(d, p):
    return E.UploadOnlyRequested(
        data=d, param=p, data_hash="dh", param_hash="ph", message="m",
        upload_id="u")


def test_a_transfer_with_both_payloads_empty_is_refused_and_with_one_taken():
    _, effects = T.transition(_online(), _build(b"", b""))
    assert effects == []
    for d, p in ((b"d", b""), (b"", b"p"), (b"d", b"p")):
        _, effects = T.transition(_online(), _build(d, p))
        assert effects, (d, p)


def test_an_upload_only_with_both_payloads_empty_is_refused_and_with_one_taken():
    _, effects = T.transition(_online(), _upload(b"", b""))
    assert effects == []
    for d, p in ((b"d", b""), (b"", b"p"), (b"d", b"p")):
        _, effects = T.transition(_online(), _upload(d, p))
        assert effects, (d, p)


def test_a_connect_that_names_no_root_keeps_the_root_the_state_had():
    connecting = S.AppState(phase=S.Phase.CONNECTING, remote_root="/kept")
    state, _ = T.transition(connecting, E.Connected(remote_root="", session_id="s"))
    assert state.remote_root == "/kept"
    state, _ = T.transition(connecting, E.Connected(remote_root="/new", session_id="s"))
    assert state.remote_root == "/new"


def test_a_connect_logs_the_reconcile_only_when_the_saved_session_differs():
    connecting = S.AppState(phase=S.Phase.CONNECTING)

    def logs(saved):
        _, effects = T.transition(connecting, E.Connected(
            remote_root="/r", session_id="s", saved_session_id=saved))
        return [e.message for e in effects if type(e).__name__ == "DoLog"
                and "Reconcile" in e.message]

    assert logs("") == []
    assert logs("s") == []
    assert len(logs("other")) == 1


def test_a_resume_from_a_chosen_frame_names_it_in_the_request():
    for ff, want in ((None, None), (0, 0), (7, 7)):
        state = _online()
        state = dataclasses.replace(state, solver=S.Solver.RESUMABLE)
        _, effects = T.transition(state, E.ResumeRequested(from_frame=ff, fetched=()))
        reqs = [e.request for e in effects if type(e).__name__ == "DoQuery"]
        assert reqs and reqs[0]["request"] == "resume", (ff, effects)
        assert reqs[0].get("resume_from") == want, (ff, reqs[0])


def _kinds(effects):
    return [type(e).__name__ for e in effects]


def test_a_transfer_and_an_upload_hand_the_upload_its_own_payloads_and_hashes():
    for event in (_build(b"data", b"param"), _upload(b"data", b"param")):
        _, effects = T.transition(_online(), event)
        up = [e for e in effects if type(e).__name__ == "DoUploadAtomic"]
        assert len(up) == 1, _kinds(effects)
        assert (up[0].project_root, up[0].data, up[0].param) == ("/r", b"data", b"param")
        assert (up[0].data_hash, up[0].param_hash, up[0].upload_id) == ("dh", "ph", "u")


def test_a_connect_request_starts_the_connection_and_a_connected_event_validates():
    state, effects = T.transition(
        S.AppState(), E.ConnectRequested(backend_type="local"))
    assert state.phase == S.Phase.CONNECTING
    assert "DoConnect" in _kinds(effects)
    _, effects = T.transition(state, E.Connected(remote_root="/r", session_id="s"))
    assert "DoValidateRemotePath" in _kinds(effects)
    assert "DoQuery" in _kinds(effects)


def test_the_local_server_sweep_ends_at_the_port_number():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "server_kill.py").read_text(encoding="utf-8")
    line = [l for l in src.splitlines() if '"pkill"' in l]
    assert len(line) == 1 and "--port {port}([^0-9]|$)" in line[0], line


def test_a_refused_start_remote_server_puts_back_every_setting_the_button_writes():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "mcp" / "handlers" / "connection.py").read_text(encoding="utf-8")
    body = src[src.index("_settings_kept_unless_started(\n        props,"):]
    body = body[:body.index("bpy.ops.ssh.start_server()")]
    for name in ("native_device", "native_gpu_backend", "solver_gpu_index", "solver_gpu_uuid"):
        assert f'"{name}"' in body, name


def test_transfer_without_build_sees_a_refused_delete_in_the_servers_error():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "debug_ops.py").read_text(encoding="utf-8")
    lost = src[src.index("def _request_lost"):src.index("def modal")]
    assert "com.server_error != self._server_error_before" in lost
    assert "self._server_error_before = com.server_error" in src
    assert "com.error or com.server_error" in src


def test_a_refused_delete_answer_puts_the_refusal_in_server_error_not_error():
    state = dataclasses.replace(
        _online(), session_id="s1", server_upload_id="u1", remote_root="/data/p")
    state, _ = T.transition(state, E.QueryRequested(
        request={"request": "delete"}, message="d", command_id=5))
    resp = {"status": P.STATUS_READY, "protocol_version": P.PROTOCOL_VERSION,
            "upload_id": "u1", "error": "cannot delete: data in use",
            "root": "/data/p"}
    state, _ = T.transition(state, E.ServerPolled(response=resp, command_id=5))
    assert state.error == ""
    assert "cannot delete" in state.server_error


def test_an_abort_that_ends_a_transfer_at_once_clears_what_it_showed():
    state, _ = T.transition(_online(), E.SendDataRequested(
        remote_path="/r/x", data=b"d", message="Sending x", command_id=3))
    state = dataclasses.replace(state, progress=0.4, traffic="3MB/s")
    assert state.activity != S.Activity.IDLE
    state, _ = T.transition(state, E.AbortRequested())
    assert state.activity == S.Activity.IDLE
    assert (state.message, state.progress, state.traffic) == ("", 0.0, "")


def test_an_error_that_ends_a_job_takes_its_rate_with_it():
    state, _ = T.transition(_online(), _upload(b"d", b"p"))
    state = dataclasses.replace(state, progress=0.4, traffic="3MB/s")
    state, _ = T.transition(state, E.ErrorOccurred(error="lost", source="upload", upload_id=state.upload_req))
    assert state.activity == S.Activity.IDLE
    assert state.traffic == "" and state.progress == 0.0


def test_a_launch_that_found_its_port_taken_does_not_kill_what_holds_it():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "effect_runner.py").read_text(encoding="utf-8")
    assert "class _PortInUseError(ConnectionError):" in src
    assert "raise _PortInUseError(" in src
    handler = src[src.index("except _PortInUseError:"):]
    assert handler.index("raise") < handler.index("self._end_failed_remote_launch(backend, launch_gen, port, in_container)")


def test_the_heal_binds_the_hair_objects_the_undo_released_before_the_groups_pass():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "blender_addon" / "core"
    src = (root / "client.py").read_text(encoding="utf-8")
    heal = src[src.index("def heal_mesh_caches_if_stale"):src.index("# How long one frame-pump tick may spend")]
    # Before the groups' loop, so a pass that raises there cannot leave it undone.
    assert heal.index("_heal_released_hair()") < heal.index("for g in iterate_active_object_groups(scene):")
    released = src[src.index("def _heal_released_hair"):src.index("def _heal_hair_cache")]
    assert released.index("_heal_hair_cache(obj)") < released.index("_hair_released = False")
    assert "name_full" not in released
    pc2 = (root / "pc2.py").read_text(encoding="utf-8")
    release = pc2[pc2.index("def release_hair_playback_before_step"):pc2.index("def request_heal_after_step")]
    assert "note_released_hair()" in release and 'obj.type != "CURVES"' in release


def test_populate_refuses_while_frames_arrive_in_poll_tool_and_function():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "blender_addon"
    ui = (root / "ui" / "examples.py").read_text(encoding="utf-8")
    body = ui[ui.index("def populate_refusal"):ui.index("def build_refusal")]
    assert "mesh_edit_refusal() or frames_arriving_refusal()" in body
    assert ui.count("populate_refusal()") == 3 and "mesh_edit_refusal()" not in ui.replace(body, "")
    tool = (root / "mcp" / "handlers" / "examples.py").read_text(encoding="utf-8")
    assert "populate_refusal()" in tool and "mesh_edit_refusal" not in tool
    solver = (root / "ui" / "solver.py").read_text(encoding="utf-8")
    assert "not (context.screen and context.screen.is_animation_playing):\n            bpy.ops.screen.animation_play()" in solver


def test_the_fetch_watchdog_keys_its_stall_by_fetch():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "facade.py").read_text(encoding="utf-8")
    body = src[src.index("def _watchdog_check"):src.index("def _persistent_tick")]
    assert "key = (s.fetch_id, s.activity, round(s.progress, 3), beats)" in body


def test_a_manifest_error_on_load_still_reports_the_scenes_that_failed_to_migrate():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "__init__.py").read_text(encoding="utf-8")
    body = src[src.index("def _reconcile_manifest_on_load"):src.index("def _request_cache_heal_on_load")]
    assert 'raise RuntimeError("; ".join(failures) + f"; manifest: {exc}") from exc' in body
    assert body.index("reconcile_on_load()") < body.index('raise RuntimeError("; ".join(failures))')


def test_all_frames_applied_is_sent_only_while_a_fetch_is_applying():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "client.py").read_text(encoding="utf-8")
    at = src.index("if last_applied >= last_total:")
    block = src[at:at + 900]
    assert "if engine.state.activity == Activity.APPLYING:" in block
    assert block.index("Activity.APPLYING") < block.index("engine.dispatch(AllFramesApplied())")


def test_recapture_all_ends_the_job_it_started_when_its_modal_cannot_attach():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "solver.py").read_text(encoding="utf-8")
    cls = src[src.index("class SOLVER_OT_RecaptureAllDeformations"):]
    execute = cls[cls.index("def execute"):cls.index("def _start_next")]
    attach = execute.index("self._timer = attach_modal(self, context, 0.01)")
    assert execute[attach - 20:attach].strip() == "try:"
    handler = execute[attach:]
    assert "except BaseException:" in handler and "self._cleanup_active(context)" in handler
    assert handler.index("self._cleanup_active(context)") < handler.index("raise")


def test_max_towards_center_restores_the_frame_when_its_math_raises():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "encoder" / "pin.py").read_text(encoding="utf-8")
    fn = src[src.index("saved_frame = frame_mark(bpy.context.scene)\n    try:"):src.index("return centroid.tolist()")]
    assert fn.index("frame_set(frame)") < fn.index("finally:") < fn.index("restore_mark(")


def test_capture_cleanup_always_resumes_the_caches_and_ends_the_job():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "dynamics"
    for name in ("static_deform_ops.py", "pin_capture_ops.py"):
        src = (root / name).read_text(encoding="utf-8")
        # The frame set can raise; the resume is made before it, and the job reset is in a finally block.
        back = src[src.index("def _restore(context)"):]
        back = back[:back.index("\n\n\n")]
        assert back.index("resume_mesh_cache_display(") < back.index("finally:") < back.index("_restore_frame(context)"), name
        fn = src[src.index("def _cleanup_after_job"):]
        fn = fn[:fn.index("\n\n\n")]
        assert fn.index("_restore(context)") < fn.index("finally:") < fn.index("capture_end.drop(") < fn.rindex("finally:") < fn.index("_reset_job()"), name
        # A raise while suspending resumes the ones already hidden.
        start = src[src.index("    suspended: dict = {}"):]
        start = start[:start.index("_capture_job.update(")]
        assert "except BaseException:" in start and "resume_mesh_cache_display" in start, name


def test_a_scene_handed_a_copy_does_not_keep_the_originals_fetched_record():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "uuid_registry.py").read_text(encoding="utf-8")
    fn = src[src.index("def _hand_over_copies"):]
    fn = fn[:fn.index("\n\n\ndef ")] if "\n\n\ndef " in fn else fn
    given = fn.index("given = {mapping[uid][0] for uid in changed}")
    note = fn.index("state.note_dropped_cache(new)")
    # Noted for the new UUIDs the scene now names, before its pins are looked at.
    assert given < note < fn.index("for group in iterate_object_groups(scene):")
    assert "for new in given:" in fn[given:note]


def test_a_bake_the_unregister_finished_is_not_recorded_as_cut_short():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "dynamics" / "bake_ops.py").read_text(encoding="utf-8")
    cancel = src[src.index("    def cancel(self, context):\n        runner = _bake_job"):]
    cancel = cancel[:cancel.index("    def _teardown")]
    assert 'live = runner is not None or _bake_job["active"]' in cancel
    assert cancel.index("if live:\n            record_canceled(BAKE)") > cancel.index("_abort_job()")
    assert cancel.count("record_canceled(BAKE)") == 1


def test_recapture_all_keeps_the_phases_it_skipped_in_its_outcome():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "solver.py").read_text(encoding="utf-8")
    cls = src[src.index("class SOLVER_OT_RecaptureAllDeformations"):]
    start = cls[cls.index("def _start_next"):cls.index("def modal")]
    assert "self._skipped.append(err)" in start
    finish = cls[cls.index("def _finish"):cls.index("def _end_timer")]
    assert '"WARNING" if skipped else "INFO"' in finish and "not captured: {why}" in finish
    assert "self._skipped = []" in cls[:cls.index("def _start_next")]


def test_a_capture_failure_is_recorded_though_its_own_teardown_raises():
    from pathlib import Path

    ui = Path(__file__).resolve().parents[1] / "blender_addon" / "ui"
    for rel, kind in (("dynamics/static_deform_ops.py", "STATIC_CAPTURE"), ("dynamics/pin_capture_ops.py", "PIN_CAPTURE")):
        src = (ui / rel).read_text(encoding="utf-8")
        handler = src[src.index("except Exception as exc:  # noqa: BLE001"):]
        handler = handler[:handler.index("def cancel")]
        assert "            try:\n                self._teardown(context)\n            finally:" in handler
        assert handler.index("finally:") < handler.index(f"report_outcome(self, {kind}, \"ERROR\"")
    src = (ui / "solver.py").read_text(encoding="utf-8")
    cls = src[src.index("class SOLVER_OT_RecaptureAllDeformations"):]
    cls = cls[:cls.index("@refuse_when_unavailable")]
    assert "phase, self._phase = self._phase, None" in cls
    modal_except = cls[cls.index("except Exception as exc:  # noqa: BLE001"):cls.index("def _cleanup_active")]
    assert modal_except.index("self._cleanup_active(context)") < modal_except.index("finally:") < modal_except.index("report_outcome(")
    assert modal_except.index("report_outcome(") < modal_except.rindex("self._end_timer")
    abort = cls[cls.index("def _abort"):cls.index("def _finish")]
    assert abort.index("finally:") < abort.index("report_outcome(") < abort.index("self._end_timer")
    cancel = cls[cls.index("    def cancel(self, context):"):]
    assert "finally:\n            self._end_timer(context" in cancel


def test_an_apply_abandoned_between_ticks_puts_the_playhead_back():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "client.py").read_text(encoding="utf-8")
    fn = src[src.index("def _apply_animation_steps"):]
    fn = fn[:fn.index("\ndef ", 10)] if "\ndef " in fn[10:] else fn
    handler = fn[fn.index("    except GeneratorExit:"):fn.index("    except Exception as e:")]
    assert "restore_playhead()" in handler
    assert handler.rstrip().endswith("raise")
    assert "except" not in handler.split(":", 1)[1], "a failed restore is seen, not swallowed"


def test_converting_a_second_object_keeps_the_first_ones_particle_node_group():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "dynamics" / "sand_ops.py").read_text(encoding="utf-8")
    group = src[src.index("def _build_particle_mesh_node_group"):src.index("def build_and_commit_particle_mesh")]
    # A group of its own per conversion: nothing removes one another object's modifier uses.
    # Only a group nothing uses is cleared away: removing one in use unlinks it.
    assert group.count("node_groups.remove(") == 1 and "g.users == 0" in group
    assert 'node_groups.new("ParticleMesh"' in group
    fn = src[src.index("def build_and_commit_particle_mesh"):src.index("def _is_convertible_solid_mesh")]
    # Material and group are built before the mesh is swapped, and a failure puts it back.
    assert fn.index("_build_particle_mesh_node_group(") < fn.index("obj.data = nm")
    assert "except BaseException:\n        # Everything this call wrote is taken back" in fn and "        obj.data = old\n" in fn
    assert "previous_group.users == 0" in fn


def test_the_docs_capture_swaps_restore_when_their_redraw_raises():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "capture.py").read_text(encoding="utf-8")
    for name in ("def stub_panel_draw", "def swap_property_value", "def _install_patched_draw", "def swap_operator_label"):
        fn = src[src.index(name):]
        body = fn[:fn.index("        yield")]
        assert "force_redraw(" in body[body.index("try:"):], name


def test_auto_expand_sections_restores_the_sections_when_its_setup_raises():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "capture.py").read_text(encoding="utf-8")
    fn = src[src.index("    def auto_expand_sections"):]
    fn = fn[:fn.index("    def panel_bbox")]
    body = fn[fn.index("restores: list[tuple] = []"):]
    assert body.index("        try:\n") < body.index("walk(root.get(")
    assert body.index("screenshot(self.baseline_png)") < body.index("            yield") < body.index("        finally:")
    assert body.count("        try:\n") == 1


def test_tools_that_fail_after_writing_still_leave_their_undo_step():
    from pathlib import Path

    handlers = Path(__file__).resolve().parents[1] / "blender_addon" / "mcp" / "handlers"

    def text(name):
        return (handlers / name).read_text(encoding="utf-8")

    def before(src, anchor, call="mark_written()"):
        # The call stands within a few lines before the refusal that follows the write.
        at = src.index(anchor)
        assert call in src[max(0, at - 400):at], anchor

    presets = text("presets.py")
    fn = presets[presets.index("def apply_material_preset"):]
    fn = fn[:fn.index("\n@mcp_handler", 10)] if "\n@mcp_handler" in fn[10:] else fn
    assert "except RuntimeError:\n        # The group holds the part of the preset written before it failed.\n        mark_written()" in fn
    before(fn, "        raise MCPError(\n            f\"Preset '{preset_name}' wrote ")
    before(text("group.py"), "        raise MCPError(\n            f\"Pin '{obj_name}::{kept}' was renamed, but")
    sim = text("simulation.py")
    before(sim, "        raise MCPError(\n            f\"Removed the stale cache from {len(removed)} object(s), but ")
    obj = text("object_ops.py")
    fn = obj[obj.index("    bpy.ops.solver.clear_all_deformations()") - 20:]
    assert "except RuntimeError:" in fn[:200] and "mark_written()" in fn[:400]


def test_unregistering_the_examples_clears_the_pending_sync_flag():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "examples.py").read_text(encoding="utf-8")
    fn = src[src.index("def unregister():"):]
    assert "global _LOADED, _SYNC_PENDING" in fn
    assert fn.index("timers.unregister(_sync_params)") < fn.index("_SYNC_PENDING = False")


def test_an_upload_into_a_root_that_is_not_text_is_refused_not_landed_under_an_empty_one():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "crates" / "ppf-cts-server" / "src" / "wire" / "upload.rs").read_text(encoding="utf-8")
    land = src[src.index("async fn land<W>("):]
    land = land[:land.index("    match engine.land_upload_with")]
    assert "let Some(root) = project_root.to_str() else {" in land and 'unwrap_or("")' not in land


def test_more_tools_that_fail_after_writing_leave_their_undo_step():
    from pathlib import Path

    addon = Path(__file__).resolve().parents[1] / "blender_addon"
    scene = (addon / "mcp" / "handlers" / "scene.py").read_text(encoding="utf-8")
    fn = scene[scene.index("def clear_solver"):]
    assert fn.index("solver_api.clear()") < fn.index("mark_written()") < fn.index("raise\n")
    sim = (addon / "mcp" / "handlers" / "simulation.py").read_text(encoding="utf-8")
    fn = sim[sim.index("bpy.ops.solver.remove_stale_caches()"):]
    assert "except Exception:" in fn[:200] and "mark_written()" in fn[:600]
    obj = (addon / "mcp" / "handlers" / "object_ops.py").read_text(encoding="utf-8")
    for refusal in ("object.make_pin_keyframe reported success, but frame {frame}",
                    "object.delete_pin_keyframes reported success, but pin"):
        at = obj.index(refusal)
        assert "mark_written()" in obj[at - 500:at], refusal
    api = (addon / "ops" / "api" / "solver.py").read_text(encoding="utf-8")
    clear = api[api.index("            for obj in bpy.data.objects:\n                # Another scene's group") - 200:]
    assert "        try:\n            for obj in bpy.data.objects:" in clear
    assert clear.index("        finally:") < clear.index("invalidate_overlays()") < clear.index("return self")


def test_a_delete_waits_for_the_launcher_it_spawned_and_ends_it_with_the_solvers():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "crates" / "ppf-cts-server" / "src" / "executor" / "solver.rs").read_text(encoding="utf-8")
    gone = src[src.index("pub(crate) async fn project_solvers_gone"):]
    gone = gone[:gone.index("fn kill_project_solvers")]
    assert "exit_watch::unreaped_launcher(root)" in gone and "launcher.is_none()" in gone
    kill = src[src.index("fn kill_project_solvers"):]
    kill = kill[:kill.index("/// Classify what runs")]
    assert "    terminate_project_run(root);" in kill and "#[cfg(windows)]\n    terminate_project_run" not in kill


def test_stopping_an_owned_native_server_on_windows_ends_the_tree_that_holds_the_port():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "backends.py").read_text(encoding="utf-8")
    stop = src[src.index("    if self._process and self._process.poll() is None:\n        pid = self._process.pid"):]
    stop = stop[:stop.index("    self._process = None")]
    assert stop.index('if os.name == "nt":') < stop.index("kill_local_server(self._port)") < stop.index("else:\n            self._process.terminate()")


def test_a_data_receive_that_ends_short_of_its_header_drops_the_connection():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "crates" / "ppf-cts-server" / "src" / "wire" / "data.rs").read_text(encoding="utf-8")
    fn = src[src.index("let mut file = file.take(size);"):]
    fn = fn[:fn.index("pub(super) async fn handle_bdat")]
    assert "sent += n as u64;" in fn and "if sent < size {" in fn and "UnexpectedEof" in fn


def test_a_project_switch_and_a_solver_clear_drop_the_statistics_and_the_fetch_ending():
    from pathlib import Path

    addon = Path(__file__).resolve().parents[1] / "blender_addon"
    state = (addon / "ui" / "state.py").read_text(encoding="utf-8")
    fn = state[state.index("def switch_scene_project"):]
    fn = fn[:fn.index("def _on_project_name_changed")]
    assert fn.index("state.clear_fetched_frames()") < fn.index("clear_statistics_cache()") < fn.index("clear_outcome(FETCH)")
    api = (addon / "ops" / "api" / "solver.py").read_text(encoding="utf-8")
    clear = api[api.index("_safe_clear(state.clear_fetched_frames)"):]
    assert "clear_statistics_cache()" in clear[:400]


def test_make_pin_keyframe_refuses_a_pin_with_no_vertices_before_it_writes_the_marker():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "dynamics" / "pin_ops.py").read_text(encoding="utf-8")
    fn = src[src.index("class OBJECT_OT_MakePinKeyframe"):]
    fn = fn[:fn.index("class OBJECT_OT_DeletePinKeyframes")]
    assert fn.index("if not pin_indices:") < fn.index("before = AnimationBackup(obj.data)") < fn.index("_ensure_embedded_move_op(pin_item)")


def test_failed_builders_retry_and_a_failed_particle_conversion_takes_back_all_it_wrote():
    from pathlib import Path

    addon = Path(__file__).resolve().parents[1] / "blender_addon"
    overlay = (addon / "ui" / "dynamics" / "overlay.py").read_text(encoding="utf-8")
    at = overlay.index("build_force_field_batches(scene, ff_state, view_distance)")
    assert overlay.index('_overlay_cache["force_field_key"] = ff_key', at) > at
    sand = (addon / "ui" / "dynamics" / "sand_ops.py").read_text(encoding="utf-8")
    fn = sand[sand.index("def build_and_commit_particle_mesh"):]
    fn = fn[:fn.index("def _is_convertible_solid_mesh")]
    assert "obj.modifiers.remove(mod)" in fn and "mod.node_group = previous_group" in fn and fn.index("mod.node_group = previous_group") < fn.index("obj.modifiers.remove(mod)")
    assert "del obj[k]" in fn and "bpy.data.node_groups.remove(ng)" in fn
    state = (addon / "ui" / "state.py").read_text(encoding="utf-8")
    hooks = state[state.index("def _undo_handlers"):state.index("def register")]
    for event in ("load_post", "undo_post", "redo_post"):
        assert f"(handlers.{event}, profile_selection.forget_selection_records)" in hooks


def test_an_export_puts_the_subframe_back_and_an_encode_measures_the_hair_boundary_again():
    from pathlib import Path

    addon = Path(__file__).resolve().parents[1] / "blender_addon"
    export = (addon / "ui" / "dynamics" / "export_ops.py").read_text(encoding="utf-8")
    assert "saved_mark = frame_mark(scene)" in export and "restore_mark(scene, saved_mark)" in export
    assert "saved_current" not in export
    mesh = (addon / "core" / "encoder" / "mesh.py").read_text(encoding="utf-8")
    fn = mesh[mesh.index("def _obj_data_steps"):]
    assert "forget_cache_boundary()" in fn[:2500]


def test_failed_overlay_builders_empty_what_they_fill_and_shutdown_closes_the_listener_first():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    overlay = (root / "blender_addon" / "ui" / "dynamics" / "overlay.py").read_text(encoding="utf-8")
    rebuild = overlay[overlay.index("def _rebuild_cached"):overlay.index("# Per point overlay")]
    assert "on_fail=None" in rebuild and rebuild.index("on_fail()") < rebuild.index("        _overlay_cache[key_name] = key\n        return False")
    for name in ("on_fail=_no_rod", "on_fail=_no_pin", "on_fail=_no_snap"):
        assert name in overlay
    for key in ("violation", "exemption"):
        tail = overlay[overlay.index(f'_overlay_cache["{key}_source"] = '):]
        tail = tail[:tail.index("except Exception:") + 400]
        assert f'_overlay_cache["{key}_batches"] = []' in tail[tail.index("except Exception:"):]
    serve = (root / "crates" / "ppf-cts-server" / "src" / "serve.rs").read_text(encoding="utf-8")
    cancel = serve[serve.index("_ = &mut cancel =>"):]
    assert cancel.index("drop(listener);") < cancel.index("stop_build(&engine).await;")


def test_a_terminate_request_is_written_again_after_the_signal_lands():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "crates" / "ppf-cts-server" / "src" / "executor" / "mod.rs").read_text(encoding="utf-8")
    kill = src[src.index("Effect::DoKillSolver { root } =>"):]
    kill = kill[:kill.index("Effect::", 10)]
    assert kill.index("solver::terminate_project_run(&root)") < kill.index("if let Some((out, p)) = request_path {") < kill.index("SAVE_AND_QUIT")


def test_the_capture_puts_an_array_element_back_as_stored_and_refuses_a_panel_with_no_draw():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "capture.py").read_text(encoding="utf-8")
    assert "        old = arr[idx]\n        arr[idx] = scalar" in src
    assert "old = float(arr[idx])" not in src
    intro = src[src.index('    orig = panel_cls.__dict__.get("draw")\n    if orig is None:'):]
    assert "raise ValueError" in intro[:200]


def test_a_mesh_repair_that_raises_after_it_changed_the_mesh_leaves_its_undo_step():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "mcp" / "handlers" / "mesh_cleaning.py").read_text(encoding="utf-8")
    fn = src[src.index("def _apply("):]
    fn = fn[:fn.index("    changed = []")]
    assert fn.index('status = yield Press(') < fn.index("except RuntimeError:") < fn.index("mark_written()") < fn.index("raise\n")


def test_a_connect_whose_modal_cannot_attach_ends_the_attempt():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "connection_ops.py").read_text(encoding="utf-8")
    at = src.index("self._timer = attach_modal(self, context, get_timer_wait_time())")
    tail = src[at:at + 400]
    assert "except BaseException:" in tail and "com.disconnect()" in tail
    assert tail.index("com.disconnect()") < tail.index("raise")


def test_a_pin_rename_whose_capture_file_cannot_move_is_undone():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "dynamics" / "pin_ops.py").read_text(encoding="utf-8")
    at = src.index("move_pin_anim_pc2(obj, old_vg, new_vg)")
    tail = src[at:at + 900]
    assert "except OSError as e:" in tail
    assert tail.index("rename_pin(obj, new_vg, old_vg)") < tail.index('return {"CANCELLED"}')


def test_an_unregister_takes_every_module_down_even_when_one_raises():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "__init__.py").read_text(encoding="utf-8")
    at = src.index("    first_error = None\n")
    tail = src[at:at + 700]
    assert "for module in (tool_steps, nodes, zozo_contact_solver, console, compat_operators, mesh_ops, examples," in tail
    assert tail.index("module.unregister()") < tail.index("raise first_error")
    assert "\n    zozo_contact_solver.unregister()\n" not in src


def test_a_selected_row_follows_its_row_when_rows_below_it_are_removed():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "blender_addon" / "models" / "collection_utils.py"
    spec = importlib.util.spec_from_file_location("collection_utils_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    after = mod.index_after_removal
    assert after(1, [0], 2) == 0        # [A, B, C] -> [B, C]: B stays selected
    assert after(2, [0, 1], 1) == 0
    assert after(0, [2], 2) == 0        # a row above the selection moves nothing
    assert after(1, [1], 2) == 1        # the selected row went: the next takes its place
    assert after(2, [2], 2) == 1        # the last row went: the new last
    assert after(0, [0], 0) == 0        # nothing left
    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "dynamics" / "utils.py").read_text(encoding="utf-8")
    assert src.count("index_after_removal(") == 5


def test_the_timeline_sync_follows_the_scene_that_owns_the_state():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "state.py").read_text(encoding="utf-8")
    fn = src[src.index("def _sync_scene_timeline_to_sim("):]
    fn = fn[:fn.index("\n\n\n")]
    assert "scene = self.id_data" in fn and "context.scene" not in fn


def test_an_encode_flushes_the_objects_still_in_edit_mode_first():
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "encoder" / "mesh.py").read_text(encoding="utf-8")
    fn = src[src.index("def _obj_data_steps("):]
    assert fn.index("forget_cache_boundary()\n") < fn.index("ob.update_from_editmode()") < fn.index("resolve_assigned")


def test_a_repair_with_nothing_left_takes_down_its_own_refusal_only():
    source = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "geometry_cleanup_ops.py").read_text(encoding="utf-8")
    assert source.count('_clear_refusal("isolated vert")') == 1
    assert source.count('_clear_refusal("no usable rest shape")') == 1
    helper = source[source.index("def _clear_refusal"):]
    helper = helper[:helper.index("# Credit:")]
    assert "if marker in english(com.error).lower():" in helper


def test_a_named_profile_file_is_written_and_a_dialog_keeps_its_group():
    ui = Path(__file__).resolve().parents[1] / "blender_addon" / "ui"
    profiles = (ui / "dynamics" / "profile_ops.py").read_text(encoding="utf-8")
    connection = (ui / "connection_ops.py").read_text(encoding="utf-8")
    assert (profiles + connection).count("if not self.filepath and ") == 4
    assert (profiles + connection).count('subtype="FILE_PATH", options={"SKIP_SAVE"}') == 4
    assert profiles.count('group_uuid: StringProperty(options={"HIDDEN", "SKIP_SAVE"})') == 4
    assert profiles.count("if _dialog_group_gone(self, context):") == 4


def test_an_export_lifts_and_restores_a_selection_lock():
    source = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "dynamics"
              / "export_ops.py").read_text(encoding="utf-8")
    assert "obj.hide_select = hide_select" in source
    assert "_set_shown(obj, False, False, True, False)" in source
    assert "_set_shown(obj, hide_vp, hide_set, show_vp, hide_select)" in source
    assert "if obj.name not in invisible and not obj.select_get()" in source


def test_an_abandoned_apply_and_a_stale_connect_watcher_act_on_their_own():
    addon = Path(__file__).resolve().parents[1] / "blender_addon"
    client = (addon / "core" / "client.py").read_text(encoding="utf-8")
    assert client.count("restore_playhead()") == 3
    assert "if s.session_uid == original_scene" in client
    facade = (addon / "core" / "facade.py").read_text(encoding="utf-8")
    assert "if isinstance(event, ConnectRequested):\n            self.connect_serial += 1" in facade
    operators = (addon / "ui" / "connection_ops.py").read_text(encoding="utf-8")
    assert operators.index("if com.connect_serial != self._attempt:") < operators.index(
        "if time.time() - self._start_time > self.timeout:")


def test_a_dialog_acts_only_on_what_it_was_opened_for():
    """Every operator that asks in a dialog first either refuses a target
    that changed while the dialog was up, or is listed here with why it has
    none. A new dialog must be put in one of the two."""
    addon = Path(__file__).resolve().parents[1] / "blender_addon"
    no_target = {
        "JUPYTER_OT_Export": "writes the current project to the path typed in it",
        "EXAMPLES_OT_Populate": "adds an example to the scene, taking nothing from it",
        "SOLVER_OT_KillOtherSolvers": "stops whatever other solvers there are",
        "SOLVER_OT_DegenerateTessellationDialog": "shows a message",
        "SOLVER_OT_ResumeFrom": "checks its frame against the live checkpoint list",
        "SOLVER_OT_MigratePC2Folder": "moves the caches of the open file",
        "DEBUG_OT_RenderAnimation": "renders the open scene",
        "OBJECT_OT_DeleteAllGroups": "deletes every group",
        "SOLVER_OT_BakeAllAnimation": "bakes every group",
        "SOLVER_OT_BakeAllSingleFrame": "bakes every group",
    }
    guarded = {
        "OBJECT_OT_DeleteGroup", "OBJECT_OT_RenamePinVertexGroup",
        "OBJECT_OT_CreatePinVertexGroup", "OBJECT_OT_BakeAnimation",
        "OBJECT_OT_BakeSingleFrame", "OBJECT_OT_ConvertToParticleMesh", "_RepairBase",
        "OBJECT_OT_TailorRenameSeam", "OBJECT_OT_TailorTrimThread",
    }
    found = {}
    for folder in ("ui", "mesh_ops"):
        for path in (addon / folder).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            for node in ast.walk(ast.parse(source)):
                if not isinstance(node, ast.ClassDef):
                    continue
                body = ast.get_source_segment(source, node)
                if "invoke_props_dialog(" in body or "invoke_confirm(" in body:
                    found[node.name] = body
    assert set(found) == guarded | set(no_target)
    for name in guarded:
        assert "dialog_target_changed(self, " in found[name], name
        assert "self.opened_for = " in found[name], name
    for name, count in (("dynamics/profile_ops.py", 2),):
        source = (addon / "ui" / name).read_text(encoding="utf-8")
        assert source.count("if dialog_target_changed(self, ") == count, name


def test_a_snap_over_a_pair_in_the_other_order_takes_its_own_order():
    source = (Path(__file__).resolve().parents[1] / "blender_addon" / "mesh_ops"
              / "snap_ops.py").read_text(encoding="utf-8")
    found = source.index("pair_index = find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b)")
    block = source[found:source.index("pair_item.cross_stitch_json = stitch_json", found)]
    for line in ("pair_item.object_a_uuid = uuid_a", "pair_item.object_b_uuid = uuid_b"):
        assert "\n        " + line in block, "set only for a new pair"


def test_start_server_checks_the_build_it_attaches_to():
    source = (Path(__file__).resolve().parents[1] / "blender_addon" / "core"
              / "backends.py").read_text(encoding="utf-8")
    for name in ("win_native", "mac_native", "linux_native"):
        assert f'self._refuse_other_build("{name}_server_binary")' in source


def test_an_export_names_the_project_the_connection_works_on():
    source = (Path(__file__).resolve().parents[1] / "blender_addon" / "ui"
              / "jupyter_ops.py").read_text(encoding="utf-8")
    body = source[source.index("def export_notebook"):]
    assert body.index("_check_project_name_sync(context") < body.index("{project_name}\", project_name")
