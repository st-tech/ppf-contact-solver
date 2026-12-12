# File: timer_failures.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a repeating Blender timer does with an exception its body raised.
#
# Blender drops a timer function that raises and never calls it again, with
# one traceback on stderr for the whole rest of the session. For the console
# timer that ends every MCP tool call; for the settle timer it ends the
# panel's copy detection. A repeating timer therefore runs each of its steps
# under ``report_timer_failure``: the failure is printed with its traceback,
# written to the console text (which ``get_console_lines`` returns) and kept
# here, and the timer carries on, so a step that cannot run once does not
# take the steps behind it down with it.

from __future__ import annotations

import sys
import time
import traceback

# A step that fails on every tick of a fast timer, with a message that changes
# (one carrying a counter or an id), is shown at most this often.
_SHOW_EVERY_S = 5.0
# The longest message kept and written to the console.
_MAX_MESSAGE = 400

# site -> {"count", "last", "shown", "shown_at", "pending"}.
# A site is the timer step's own name. ``last`` is the latest message,
# ``shown`` the one last written, "" when the step ran well since.
_failures: dict[str, dict] = {}


def report_timer_failure(site: str, exc: BaseException,
                         repeating: bool = True) -> None:
    """Print, write to the console and record that *site* raised *exc*.

    A *repeating* step (a timer step that runs again on the next tick) that
    fails the same way every time is counted, not repeated, and one whose
    message changes every tick is shown at most every few seconds, so
    neither the console nor stderr is buried: the console text is bounded
    and a timer at 100 Hz pays a dictionary lookup per tick. A step that ran
    well in between (:func:`timer_step_ok`) is shown again when it fails
    again. A step that ends with its failure (an operator's modal) passes
    ``repeating=False``: every one of its failures is shown.
    """
    message = f"{type(exc).__name__}: {exc}"
    if len(message) > _MAX_MESSAGE:
        message = message[:_MAX_MESSAGE] + "..."
    entry = _failures.get(site)
    if entry is None:
        entry = _failures[site] = {
            "count": 0, "last": "", "shown": "", "shown_at": None,
            "pending": False}
    entry["count"] += 1
    entry["last"] = message
    if repeating:
        if entry["shown"] == message:
            return
        now = time.monotonic()
        if (entry["shown_at"] is not None
                and now - entry["shown_at"] < _SHOW_EVERY_S):
            entry["pending"] = True
            return
        entry["shown_at"] = now
    entry["pending"] = False
    entry["shown"] = message
    _show(site, message, exc)


def _show(site: str, message: str, exc) -> None:
    print(f"ZOZO's Contact Solver: {site} failed: {message}", file=sys.stderr)
    if exc is not None:
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    from ..models.console import console

    console.write(f"[{site}] failed: {message}")


def timer_step_ok(site: str) -> None:
    """Note that *site* ran well: the same failure is shown again when it
    recurs, and a message held back by the rate limit is shown now."""
    entry = _failures.get(site)
    if entry is None or not (entry["shown"] or entry["pending"]):
        return
    entry["shown"] = ""
    if entry["pending"]:
        entry["pending"] = False
        _show(site, entry["last"], None)


def timer_failures() -> dict[str, dict]:
    """Every site that has failed, with its count and last message."""
    return {site: {"count": entry["count"], "last": entry["last"]}
            for site, entry in _failures.items()}


def forget_timer_failures() -> None:
    _failures.clear()
