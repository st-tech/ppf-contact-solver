# File: op_reports.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""What an operator reported, for a caller that ran it with ``bpy.ops``.

A WARNING or INFO report is handed to the listener, and so is an ERROR one,
which ``bpy.ops`` raises only while the call is still running: a run that has
gone modal (``core.stepped_op``) would otherwise report it to nobody.

``bpy.ops`` raises on an ERROR report and drops a WARNING or an INFO one: the
panel shows it in the status bar, and the caller gets only the status set. A
tool that answers for a button then states a reason of its own, or nothing.

An operator reports through ``told(self).report(...)``, which hands a WARNING
or INFO report to the listener as well as to Blender, and a caller listens
with :func:`hearing` around the ``bpy.ops`` call. (A class cannot override
``report``: Blender's own function is found first.)
"""

import contextlib

_listening: list = []


class Heard(list):
    """``(levels, text)`` of each report made while listening."""

    def of(self, level: str) -> list[str]:
        """The texts reported at *level*, in order."""
        return [text for levels, text in self if level in levels]

    def refusal(self, lead: str, otherwise: str = "") -> str:
        """*lead* with the reason the operator warned of, else *otherwise*
        (*lead* alone when that is empty)."""
        warnings = self.of("WARNING")
        if warnings:
            return f"{lead}: {' '.join(warnings)}"
        return otherwise or lead


@contextlib.contextmanager
def hearing():
    """Collect the WARNING and INFO reports of the operators run inside."""
    heard = Heard()
    _listening.append(heard)
    try:
        yield heard
    finally:
        _listening.pop()


class _Told:
    def __init__(self, operator):
        self._operator = operator

    def report(self, level, message):
        if level & {"ERROR", "WARNING", "INFO"}:
            for heard in _listening:
                heard.append((frozenset(level), str(message)))
        job = getattr(self._operator, "outcome_job", None)
        if job:
            from ..ui.dynamics.job_outcomes import keep_report

            keep_report(job, next(iter(level)), message)
        self._operator.report(level, message)


def told(operator) -> _Told:
    """*operator* as a reporter whose reports are also heard. One naming an
    ``outcome_job`` (Resolve Intersections) has each kept as how that job runs
    or ended, for get_modal_job_status, the latest standing."""
    return _Told(operator)
