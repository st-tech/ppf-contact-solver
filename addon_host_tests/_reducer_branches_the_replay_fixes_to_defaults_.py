# File: _reducer_branches_the_replay_fixes_to_defaults_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The model replay sends the same payloads and the same root on every
# Transfer, UploadOnly, Connected and Resume, so a change to the branch that
# only another value reaches passes it. These tests take those branches.

import dataclasses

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
    assert "key = (s.fetch_id, s.activity, round(s.progress, 3))" in body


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
        fn = src[src.index("def _cleanup_after_job"):]
        fn = fn[:fn.index("\n\n\n")]
        # The frame set can raise; the resume and the job reset are in finally blocks.
        assert fn.index("_restore_frame(context)") < fn.index("finally:") < fn.index("resume_mesh_cache_display") < fn.rindex("finally:") < fn.index("_reset_job()"), name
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
