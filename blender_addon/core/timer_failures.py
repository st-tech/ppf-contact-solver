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
import traceback

# site -> {"count": int, "last": str}. A site is the timer step's own name.
_failures: dict[str, dict] = {}


def report_timer_failure(site: str, exc: BaseException) -> None:
    """Print, write to the console and record that *site* raised *exc*.

    The traceback goes to stderr every time the message changes; a step that
    fails the same way on every tick (a timer runs several times a second)
    is counted, not repeated, so the console is not buried under it.
    """
    message = f"{type(exc).__name__}: {exc}"
    entry = _failures.get(site)
    if entry is None:
        entry = _failures[site] = {"count": 0, "last": ""}
    entry["count"] += 1
    if entry["last"] == message:
        return
    entry["last"] = message
    print(f"ZOZO's Contact Solver: {site} failed: {message}", file=sys.stderr)
    traceback.print_exception(type(exc), exc, exc.__traceback__)
    from ..models.console import console

    console.write(f"[{site}] failed: {message}")


def timer_failures() -> dict[str, dict]:
    """Every site that has failed, with its count and last message."""
    return {site: dict(entry) for site, entry in _failures.items()}


def forget_timer_failures() -> None:
    _failures.clear()
