# File: job_outcomes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How the last bake, deformation capture, Start From This Frame and Fetch All ended. The modal
# operators report it to the status bar after the call that started them has
# returned, so it is kept here as well for get_modal_job_status and
# get_fetch_status. Each is of the file it ran on, and a Fetch All also of
# its connection: a file load drops them all, and the fetch's is not reported
# once another connection is open.
#
# An add-on reload or disable ends the jobs running in Blender too, with no
# call back to the operators. A job it cuts short is recorded as an ERROR, and
# the outcomes are carried across in ``bpy.app.driver_namespace``, as the
# reload hand-off state is, so a client reads the end of a job after the
# reload instead of a job that was never started.

import bpy  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore

BAKE = "bake"
FETCH = "fetch_animation"
STATIC_CAPTURE = "static_deformation_capture"
PIN_CAPTURE = "pin_deformation_capture"
RECAPTURE_ALL = "recapture_all_deformations"

RESOLVE = "resolve_intersections"
START_FRAME = "start_from_frame"

last_outcomes: dict = {}
# The connection the latest Fetch All started on.
_fetch_session = ""
# Whether a Fetch All started and has not ended: no job counter says so.
_fetch_open = False

# Set once the add-on is being unregistered: Blender then cancels the running
# modal operators, which is the reload's doing and not a file load's.
_unregistering = False

_CARRY_KEY = "_ppf_job_outcomes"
# What the last generation carried, held until first used: register() runs
# with Blender's data restricted, so the file it ran on is compared then.
_pending: dict | None = None
CUT_SHORT_BY_RELOAD = (
    "Cut short by an add-on reload or disable before it finished"
)


def start_fetch(session: str) -> None:
    """Forget the last Fetch All's ending, as one starts on *session*."""
    global _fetch_session, _fetch_open
    _apply_pending()
    clear_outcome(FETCH)
    _fetch_session = session
    _fetch_open = True


def outcomes_on(session: str) -> dict:
    """The outcomes to report while *session* is the open connection, ""
    for none: a fetch that lost its connection is still told until the next
    one is made."""
    _apply_pending()
    shown = dict(last_outcomes)
    if session and session != _fetch_session:
        shown.pop(FETCH, None)
    return shown


def clear_outcome(job: str) -> None:
    """Forget *job*'s last ending, as a new one starts."""
    _apply_pending()
    last_outcomes.pop(job, None)


def _ended(job: str) -> None:
    global _fetch_open
    if job == FETCH:
        _fetch_open = False


def record_canceled(job: str) -> None:
    """Keep that Blender canceled *job*, as loading a file or closing its
    window does. Nothing is reported: there is no status bar to report to."""
    _apply_pending()
    _ended(job)
    last_outcomes[job] = {
        "level": "ERROR",
        "message": CUT_SHORT_BY_RELOAD if _unregistering else
        "Canceled by Blender before it finished (a file was loaded "
        "or its window closed)",
    }


def report_outcome(operator, job: str, level: str, message: str) -> None:
    """Report how *job* ended on *operator*, and keep it."""
    _apply_pending()
    _ended(job)
    last_outcomes[job] = {"level": level, "message": message}
    operator.report({level}, message)


def keep_report(job: str, level: str, message: str) -> None:
    """Keep *message* as how *job* runs or ended, without reporting it."""
    _apply_pending()
    last_outcomes[job] = {"level": level, "message": message}


def report_live_refusal(operator, session: str, message: str) -> None:
    """Keep and report that a running solve's frames were refused on
    *session*, as the ending of a fetch."""
    start_fetch(session)
    report_outcome(operator, FETCH, "ERROR", message)


@persistent
def _forget_outcomes_on_load(*_args):
    """load_pre hook: drop the outcomes of the file being left. Blender
    cancels that file's running jobs after this, so those are still kept."""
    global _fetch_open, _pending
    last_outcomes.clear()
    _fetch_open = False
    _pending = None


def _running_jobs() -> list[str]:
    """The jobs running in this module generation right now."""
    from ...mesh_ops.intersection_ops import get_busy, rigid_run
    from .bake_ops import is_bake_running
    from .pin_capture_ops import is_pin_capture_running
    from .static_deform_ops import is_capture_running

    running = []
    if is_bake_running():
        running.append(BAKE)
    if is_capture_running():
        running.append(STATIC_CAPTURE)
    if is_pin_capture_running():
        running.append(PIN_CAPTURE)
    if get_busy() is not None or rigid_run() is not None:
        running.append(RESOLVE)
    if _fetch_open:
        running.append(FETCH)
    return running


def record_cut_short_by_reload() -> None:
    """Record every running job as cut short: the add-on is being unregistered,
    which removes the operators and timers that would end them."""
    global _unregistering
    _unregistering = True
    for job in _running_jobs():
        _ended(job)
        last_outcomes[job] = {"level": "ERROR", "message": CUT_SHORT_BY_RELOAD}


def carry_across_reload() -> None:
    """Keep the outcomes for the next generation of this module."""
    _apply_pending()
    bpy.app.driver_namespace[_CARRY_KEY] = {
        "file": bpy.data.filepath,
        "outcomes": dict(last_outcomes),
        "fetch_session": _fetch_session,
    }


def _restore_after_reload() -> None:
    """Take what ``carry_across_reload`` kept, to be applied on first use."""
    global _pending
    _pending = bpy.app.driver_namespace.pop(_CARRY_KEY, None)


def _apply_pending() -> None:
    """Merge the carried outcomes in when they are of the file still open. A
    carry of another file (one was loaded while the add-on was disabled, so
    no load hook dropped it) is dropped. Outcomes recorded since win."""
    global _pending, _fetch_session
    carried, _pending = _pending, None
    if carried is None or carried["file"] != bpy.data.filepath:
        return
    for job, outcome in carried["outcomes"].items():
        last_outcomes.setdefault(job, outcome)
    if not _fetch_session:
        _fetch_session = carried["fetch_session"]


def register():
    global _unregistering
    _unregistering = False
    unregister()
    _restore_after_reload()
    bpy.app.handlers.load_pre.append(_forget_outcomes_on_load)


def unregister():
    for handler in list(bpy.app.handlers.load_pre):
        if getattr(handler, "__name__", "") == _forget_outcomes_on_load.__name__:
            bpy.app.handlers.load_pre.remove(handler)
