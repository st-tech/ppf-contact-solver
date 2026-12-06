# File: scenarios/bl_jobs_outlive_a_lost_server.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a server found gone, or not yet at work, does to the jobs and requests
# the add-on still has under way.
#
#   A. upload_kept_across_loss: Transfer is clicked; a status poll finds the
#      server dead while the upload is still queued, the server comes back
#      and the upload lands. The loss ended the Transfer, so the build it
#      owes was dropped: the scene sat uploaded and unbuilt, with nothing
#      said. The Transfer now goes on to its build.
#   B. fetch_kept_across_loss: Fetch All is clicked; a status poll finds the
#      server dead while the map is still downloading, and the download then
#      fails. The loss ended the fetch, so its failure was dropped (a fetch
#      that went on would have applied its frames with the add-on idle). The
#      fetch now ends with its own report, and its failure is shown.
#   C. start_fetches_no_earlier_frame: Run is clicked over a project whose
#      last run left frames 1 to 9 on disk. The answer to the start reads
#      frame 0 (the solver replaces the output only once it sets the scene
#      up), and the live fetch it asked for took the newest frame on disk:
#      the earlier run's frame 9 was applied as the new run's and recorded
#      fetched. Nothing is fetched now until the run names a frame.
#   D. build_answer_of_its_request: a Build whose wait ended at once (the
#      server held no data then) leaves its request queued; another upload
#      lands and Build is clicked again. The earlier request's answer was
#      taken as the new one's, and a lost server then ended the new wait with
#      its request still queued. The new build is now waited on until its own
#      answer.
#   E. foreign_upload_clears_record: frames 1 to 3 of upload u1 are applied
#      and recorded fetched; an answer names u2, an upload another client
#      made. Fetch All skips every frame the record lists, so it left the
#      earlier upload's frames in place. The record is cleared now; after
#      this add-on's own upload it is kept.
#   F. dropped_artifacts_drop_the_frame_in_hand: a fetch finds the session
#      artifacts it holds are an earlier upload's and drops them. The frame
#      the pump was part way through writing, drawn against them, was then
#      finished and recorded fetched; the animation epoch now moves on, so it
#      is abandoned, while the fetch that dropped them keeps its frames.
#
# No server, no solver: the real reducer, engine and runner, with a stub
# backend.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import os, shutil, tempfile, threading, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    stm = imp(".core.state")
    events = imp(".core.events")
    proto = imp(".core.protocol")
    backends = imp(".core.backends")
    runner_mod = imp(".core.effect_runner")
    engine_mod = imp(".core.engine")

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    ROOT = tempfile.mkdtemp(prefix="rig_jobs_loss_")
    out = os.path.join(ROOT, "session", "output")
    os.makedirs(out)
    for i in range(10):
        with open(os.path.join(out, "vert_%d.bin" % i), "wb") as f:
            f.write(bytes(12))

    class _Server:
        # A stub backend. `down` refuses every connection. `held` holds the
        # next upload, map download or build request (each its own gate,
        # taken in order) until it is set. `data` is "none", "built" (frame
        # 9, the earlier run's) or "landed" (uploaded, not built).
        backend_type = "linux_native"
        server_port = 9090

        def __init__(self, data="built"):
            self.down = False
            self.data = data
            self.uid = "" if data == "none" else "u1"
            self.held = {"upload": [], "map": [], "build": []}
            self.started = False
            self.building = 0
            self.builds_answered = 0
            self.asked = []

        def hold(self, kind):
            gate = threading.Event()
            self.held[kind].append(gate)
            return gate

        def _wait(self, kind):
            if self.held[kind]:
                self.held[kind].pop(0).wait(5.0)

        def _no_answer(self):
            backends._last_query_unreachable = True
            return ({}, False)

        def query(self, request, project, chunk):
            if self.down:
                return self._no_answer()
            kind = (request or {}).get("request")
            if kind == "build":
                self._wait("build")
                if self.down:
                    return self._no_answer()
                if self.data != "none":
                    self.building = 2
            elif kind == "start":
                self.started = True
            backends._last_query_unreachable = False
            if self.started:
                status, frame = proto.STATUS_BUSY, 0
            elif self.building:
                self.building -= 1
                if not self.building:
                    self.data = "built"
                status, frame = proto.STATUS_BUILDING, 0
            elif self.data == "none":
                status, frame = proto.STATUS_NO_DATA, 0
            elif self.data == "landed":
                status, frame = proto.STATUS_NO_BUILD, 0
            else:
                status, frame = proto.STATUS_READY, 9
            if kind == "build":
                self.builds_answered += 1
            return ({"protocol_version": proto.PROTOCOL_VERSION, "upload_id": self.uid,
                     "status": status, "frame": frame, "root": ROOT}, True)

        def upload_atomic(self, project_root, data, param, project_name, **kw):
            self._wait("upload")
            if self.down:
                raise ConnectionRefusedError("refused")
            self.data, self.uid = "landed", "u2"

        def receive_data(self, path, project_name, **kw):
            self.asked.append(path)
            if path.endswith("map.pickle") and not path.endswith("surface_map.pickle") \
                    and not path.endswith("display_pin_map.pickle"):
                self._wait("map")
            if self.down:
                raise ConnectionRefusedError("refused")
            if os.path.basename(path).startswith("vert_"):
                return bytes(12)
            raise FileNotFoundError(path)

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def make(server, solver="READY"):
        eng = engine_mod.Engine()
        rnr = runner_mod.EffectRunner(eng)
        rnr.project_name = "rig-jobs-loss"
        rnr._backend = server
        with eng._lock:
            eng._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=getattr(stm.Solver, solver), frame=9 if solver == "READY" else 0,
                server_upload_id=server.uid, known_upload_id=server.uid,
                remote_root=ROOT)
        return eng, rnr

    def settle(eng, rnr, cond, limit=3.0):
        # The facade's timer, which paces the polls, serves its own engine.
        end = time.monotonic() + limit
        while time.monotonic() < end:
            eng.dispatch(events.PollTick())
            eng.tick(rnr)
            if cond():
                return True
            time.sleep(0.02)
        eng.tick(rnr)
        return cond()

    def lose(eng, rnr, server):
        # The status poll the worker was on when the server died.
        server.down = True
        rnr._do_query()
        eng.tick(rnr)
        shown = (eng.state.activity.name, eng.state.server.name)
        server.down = False
        return shown

    # A.
    server = _Server()
    gate = server.hold("upload")
    eng, rnr = make(server)
    eng.dispatch(events.BuildPipelineRequested(
        data=b"d", param=b"p", data_hash="dh", param_hash="ph"))
    eng.tick(rnr)
    shown = lose(eng, rnr, server)
    owed = eng.state.pending_build
    gate.set()
    built = settle(eng, rnr, lambda: eng.state.activity == stm.Activity.IDLE
                   and eng.state.solver == stm.Solver.READY)
    check("A_upload_kept_across_loss",
          shown == ("SENDING", "UNKNOWN") and owed and built
          and server.data == "built" and server.uid == "u2",
          {"after_loss": shown, "build_owed": owed, "server_data": server.data,
           "end": (eng.state.activity.name, eng.state.solver.name)})
    rnr.stop()

    # B.
    server = _Server()
    gate = server.hold("map")
    eng, rnr = make(server)
    eng.dispatch(events.FetchRequested(fetch_id=1, fetched=()))
    eng.tick(rnr)
    deadline = time.monotonic() + 3.0
    while not server.asked and time.monotonic() < deadline:
        time.sleep(0.01)
    server.down = True
    rnr._do_query()
    eng.tick(rnr)
    shown = (eng.state.activity.name, eng.state.server.name)
    gate.set()
    ended = settle(eng, rnr, lambda: bool(eng.state.error))
    server.down = False
    check("B_fetch_kept_across_loss",
          shown == ("FETCHING", "UNKNOWN") and ended
          and eng.state.activity == stm.Activity.IDLE
          and "fetch map" in eng.state.error,
          {"after_loss": shown, "error": eng.state.error,
           "end": eng.state.activity.name})
    rnr.stop()

    # C.
    server = _Server()
    eng, rnr = make(server)
    rnr._do_query()
    eng.tick(rnr)
    # The session's map is already in hand, as after an earlier fetch.
    rnr._anim_map = {"cloth": [0]}
    rnr._anim_upload_id = "u1"
    eng.dispatch(events.RunRequested(fetched=()))
    eng.tick(rnr)
    settle(eng, rnr, lambda: False, limit=1.0)
    with rnr._anim_lock:
        fetched = list(rnr._fetched)
        queued = [f[0] for f in rnr._anim_frames]
    frames_asked = [p for p in server.asked if os.path.basename(p).startswith("vert_")]
    check("C_start_fetches_no_earlier_frame",
          eng.state.solver == stm.Solver.STARTING and not fetched and not queued
          and not frames_asked,
          {"solver": eng.state.solver.name, "fetched": fetched, "queued": queued,
           "asked": frames_asked})
    rnr.stop()

    # D.
    server = _Server(data="none")
    first = server.hold("build")
    second = server.hold("build")
    eng, rnr = make(server, solver="NO_DATA")
    eng.dispatch(events.BuildRequested())
    eng.tick(rnr)
    rnr._do_query()
    eng.tick(rnr)
    first_wait = (eng.state.activity.name, bool(eng.state.error))
    server.data, server.uid = "landed", "u2"
    eng.dispatch(events.BuildRequested())
    eng.tick(rnr)
    first.set()
    deadline = time.monotonic() + 3.0
    while server.builds_answered < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)
    eng.tick(rnr)
    shown = lose(eng, rnr, server)
    second.set()
    built = settle(eng, rnr, lambda: eng.state.activity == stm.Activity.IDLE
                   and eng.state.solver == stm.Solver.READY)
    check("D_build_answer_of_its_request",
          first_wait == ("IDLE", True) and shown == ("BUILDING", "UNKNOWN") and built,
          {"first_wait": first_wait, "after_loss": shown,
           "end": (eng.state.activity.name, eng.state.solver.name)})
    rnr.stop()

    # E.
    import bpy
    from_groups = imp(".models.groups")
    record = from_groups.get_addon_data(bpy.context.scene).state

    def recorded(frames):
        record.clear_fetched_frames()
        for n in frames:
            record.add_fetched_frame(n)

    server = _Server()
    eng, rnr = make(server)
    recorded([1, 2, 3])
    server.uid = "u2"
    rnr._do_query()
    eng.tick(rnr)
    after_foreign = record.convert_fetched_frames_to_list()
    server = _Server()
    eng, rnr2 = make(server)
    rnr.stop()
    rnr = rnr2
    recorded([1, 2, 3])
    eng.dispatch(events.UploadOnlyRequested(
        data=b"d", param=b"p", data_hash="dh", param_hash="ph"))
    eng.tick(rnr)
    settle(eng, rnr, lambda: eng.state.server_upload_id == "u2")
    after_own = record.convert_fetched_frames_to_list()
    record.clear_fetched_frames()
    check("E_foreign_upload_clears_record",
          after_foreign == [] and after_own == [1, 2, 3],
          {"after_foreign_upload": after_foreign, "after_own_upload": after_own})
    rnr.stop()

    # F.
    server = _Server()
    eng, rnr = make(server)
    rnr._do_query()
    eng.tick(rnr)
    rnr._anim_upload_id = "u0"
    begun = rnr.animation_epoch
    import inspect
    drop = rnr._drop_stale_session_artifacts
    takes_epoch = len(inspect.signature(drop).parameters) > 0
    held = drop(begun) if takes_epoch else drop()
    moved = rnr.animation_epoch
    check("F_dropped_artifacts_drop_the_frame_in_hand",
          moved != begun and held == moved,
          {"epoch_before": begun, "epoch_after": moved, "job_holds": held})
    rnr.stop()
    backends._last_query_unreachable = False
    shutil.rmtree(ROOT, ignore_errors=True)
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
