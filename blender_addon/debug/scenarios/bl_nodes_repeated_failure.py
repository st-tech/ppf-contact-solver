# File: scenarios/bl_nodes_repeated_failure.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A failure stays on the error line until the next request. A step of Run
# Actions that fails in the same words as an earlier one still fails, though
# the line reads as it did when the step started.

from __future__ import annotations

from . import _nodes_lib as n
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_BODY = r"""
actions = mod("nodes.actions")
events = mod("core.events")
com = mod("core.client").communicator
engine = mod("core.facade").engine
runner = mod("core.facade").runner


def say(*what):
    for event in what:
        engine.dispatch(event)
    engine.tick(runner)


try:
    words = "Terminate was not delivered to the server"
    say(events.ErrorOccurred(error=words, source="terminate"))
    since = actions._errors()
    stale = actions.failure(since, "terminate_simulation")
    record("A_an_earlier_failure_is_not_the_step_s", com.error == words and stale == "",
           {"line": com.error, "failure": stale})
    # An accepted request clears the line, and the step's work fails in turn.
    say(events.ConnectRequested(backend_type="local", config={"path": "/nowhere"}, server_port=1))
    cleared = com.error
    say(events.ErrorOccurred(error=words, source="terminate"))
    again = actions.failure(since, "terminate_simulation")
    record("B_the_same_words_again_fail_the_step", cleared != words and com.error == words and again == words,
           {"cleared_to": cleared, "line": com.error, "failure": again})
    say(events.DisconnectRequested())
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return n.driver(_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return n.verdict(ctx, ["A_an_earlier_failure_is_not_the_step_s", "B_the_same_words_again_fail_the_step"])
