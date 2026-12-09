# File: job_outcomes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How the last bake and deformation capture ended. The modal operators report
# it to the status bar after the call that started them has returned, so it
# is kept here as well for get_modal_job_status.

BAKE = "bake"
STATIC_CAPTURE = "static_deformation_capture"
PIN_CAPTURE = "pin_deformation_capture"
RECAPTURE_ALL = "recapture_all_deformations"

last_outcomes: dict = {}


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
