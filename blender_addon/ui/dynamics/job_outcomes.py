# File: job_outcomes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How the last bake, deformation capture and Fetch All ended. The modal
# operators report it to the status bar after the call that started them has
# returned, so it is kept here as well for get_modal_job_status and
# get_fetch_status. Each is of the file it ran on, and a Fetch All also of
# its connection: a file load drops them all, and the fetch's is not reported
# once another connection is open.

import bpy  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore

BAKE = "bake"
FETCH = "fetch_animation"
STATIC_CAPTURE = "static_deformation_capture"
PIN_CAPTURE = "pin_deformation_capture"
RECAPTURE_ALL = "recapture_all_deformations"

last_outcomes: dict = {}
# The connection the latest Fetch All started on.
_fetch_session = ""


def start_fetch(session: str) -> None:
    """Forget the last Fetch All's ending, as one starts on *session*."""
    global _fetch_session
    clear_outcome(FETCH)
    _fetch_session = session


def outcomes_on(session: str) -> dict:
    """The outcomes to report while *session* is the open connection, ""
    for none: a fetch that lost its connection is still told until the next
    one is made."""
    shown = dict(last_outcomes)
    if session and session != _fetch_session:
        shown.pop(FETCH, None)
    return shown


def clear_outcome(job: str) -> None:
    """Forget *job*'s last ending, as a new one starts."""
    last_outcomes.pop(job, None)


def record_canceled(job: str) -> None:
    """Keep that Blender canceled *job*, as loading a file or closing its
    window does. Nothing is reported: there is no status bar to report to."""
    last_outcomes[job] = {
        "level": "ERROR",
        "message": "Canceled by Blender before it finished (a file was loaded "
        "or its window closed)",
    }


def report_outcome(operator, job: str, level: str, message: str) -> None:
    """Report how *job* ended on *operator*, and keep it."""
    last_outcomes[job] = {"level": level, "message": message}
    operator.report({level}, message)


@persistent
def _forget_outcomes_on_load(*_args):
    """load_pre hook: drop the outcomes of the file being left. Blender
    cancels that file's running jobs after this, so those are still kept."""
    last_outcomes.clear()


def register():
    unregister()
    bpy.app.handlers.load_pre.append(_forget_outcomes_on_load)


def unregister():
    for handler in list(bpy.app.handlers.load_pre):
        if getattr(handler, "__name__", "") == _forget_outcomes_on_load.__name__:
            bpy.app.handlers.load_pre.remove(handler)
