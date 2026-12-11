# File: scenarios/_job_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a running job leaves for the add-on's job layer to read, shared by
# bl_job_refusal_matrix (whose jobs are stand-ins: the flag or the state set
# by hand) and bl_job_matrix_real_jobs (whose jobs are real, over a real
# solve). Both measure the same signature and hold it to STANDIN_DELTAS: the
# first that each stand-in sets exactly that, the second that each real job
# does. So a stand-in that sets less or more than its job, or a job that
# comes to set something its stand-in does not, fails one of the two.
#
# The signature is every input of the refusal functions of the job layer
# (static_deform_ops, solver, bake_ops, cleaning_ops, snap_ops, group_ops,
# debug_ops, intersection_ops) and of the solver buttons' polls: the job
# registries, the encode and Resolve flags, the engine state's fields those
# read, the runner's frame queue (with the live fetches on their way to it)
# and the frame in the pump's hand, and the last status the server sent. The
# engine's own bookkeeping of a start (own_start, own_resume,
# start_drops_buffer, the poll guard) is read by neither, so a start is told
# by its solver phase and run_clears_record.

JOB_LIB = r"""
def job_signature(pkg):
    def imp(name):
        return __import__(pkg + name, fromlist=["x"])

    st = imp(".core.facade").engine.state
    com = imp(".core.client").communicator
    runner = com._runner
    response = com.info.response
    with runner._anim_lock:
        queued = bool(runner._anim_frames)
    # A live fetch downloading a run's frames is the queue's too: the run's
    # last one goes on after the engine has moved on from the run.
    queued = queued or runner.live_fetch_pending()
    return {
        "bake": bool(imp(".ui.dynamics.bake_ops")._bake_job.get("active")),
        "static_capture": bool(imp(".ui.dynamics.static_deform_ops")._capture_job.get("active")),
        "pin_capture": bool(imp(".ui.dynamics.pin_capture_ops")._capture_job.get("active")),
        "render": bool(imp(".ui.debug_ops").is_render_anim_running()),
        "encode": bool(imp(".core.encode_progress").is_active()),
        "resolve": imp(".mesh_ops.intersection_ops").get_busy() is not None,
        "phase": st.phase.name,
        "server": st.server.name,
        "solver": st.solver.name,
        "activity": st.activity.name,
        "run_clears_record": bool(st.run_clears_record),
        "pending_build": bool(st.pending_build),
        "version_ok": bool(st.version_ok),
        "busy_elsewhere": bool(st.busy_project),
        "error": bool(st.error),
        "frames_queued": queued,
        "applying": bool(com.applying),
        "response_running": bool(imp(".core.derived").is_server_busy_from_response(response)),
    }


def job_delta(sig, base):
    return {k: v for k, v in sig.items() if base.get(k) != v}


# What each stand-in of bl_job_refusal_matrix, and so each real job, changes
# in the signature from a connection holding a finished run with nothing
# running.
STANDIN_DELTAS = {
    "bake": {"bake": True},
    "static_capture": {"static_capture": True},
    "pin_capture": {"pin_capture": True},
    "render": {"render": True},
    "encode": {"encode": True},
    "resolve": {"resolve": True},
    "fetching": {"activity": "FETCHING"},
    "applying": {"activity": "APPLYING"},
    "frames_waiting": {"frames_queued": True},
    # A frame taken from the queue and part written by the frame pump.
    "frame_in_hand": {"applying": True},
    "run_start": {"solver": "STARTING", "run_clears_record": True},
    "resume_start": {"solver": "STARTING"},
    # A Run the server has taken up (its record cleared, the shapes put
    # back) and the engine not yet moved on from STARTING.
    "taken_up": {"solver": "STARTING", "response_running": True},
    "running": {"solver": "RUNNING", "response_running": True},
    # A run whose last answer says it is over, the engine not yet moved on
    # from RUNNING (it fetches the run's last frames when it does).
    "run_ending": {"solver": "RUNNING"},
}
# The matrix job each stand-in is one of.
STANDIN_JOB = {
    "bake": "Bake", "static_capture": "StaticCap", "pin_capture": "PinCap",
    "render": "Render", "encode": "Encode", "resolve": "Resolve",
    "fetching": "Fetch", "applying": "Fetch", "frames_waiting": "Pump",
    "frame_in_hand": "Pump", "run_start": "RunStart", "resume_start": "Sim",
    "taken_up": "Sim", "running": "Sim", "run_ending": "Sim",
}
# Words naming each job in a refusal (lowercase).
JOB_PHRASES = {
    "Bake": ["bake"],
    "StaticCap": ["static-collider capture", "capture deformation job"],
    "PinCap": ["pin-deformation capture", "capture deformation job"],
    "Render": ["render animation", "debug render is already running"],
    "Encode": ["being encoded"],
    "Resolve": ["resolving intersections", "resolve all intersections is already running"],
    "Fetch": ["fetching or applying"],
    "Pump": ["fetching or applying"],
    "RunStart": ["a run is starting", "simulation is starting"],
    "Sim": ["simulation is starting", "simulation is running"],
}


def job_cover(delta):
    # The stand-ins whose deltas together make up *delta* exactly, or None.
    parts = [label for label, d in STANDIN_DELTAS.items()
             if all(delta.get(k) == v for k, v in d.items())]
    keys = set()
    for label in parts:
        keys |= set(STANDIN_DELTAS[label])
    if not delta or keys != set(delta):
        return None
    # A stand-in contained in a larger one of the same keys (resume_start in
    # run_start) is the larger one.
    return [p for p in parts if not any(
        q != p and set(STANDIN_DELTAS[p]) < set(STANDIN_DELTAS[q]) for q in parts)]
"""
