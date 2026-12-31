# File: scenarios/bl_nodes_actions_command_exit.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A step that runs a command on the server fails where the command does, and
# the step after it does not run.
#
# Needs a server. No solve.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_a_command_that_fails_stops_the_run",
    "B_a_command_that_succeeds_goes_on",
)

_DRIVER_BODY = r"""
try:
    dh = DriverHelpers(pkg, result)
    sheets()
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="nodes_command")

    def finish():
        for _ in range(400):
            now = must("get_node_actions_status")
            if now["state"] != "RUNNING":
                return now
            yield 0.25
        return now

    def run_two(name, command):
        graph(name, [node("cmd", "action", {"tool": "execute_shell_command"}, shell_command=command),
                     node("after", "action", {"tool": "refresh_ui"})],
              [("cmd.then", "after.after"), ("after.then", "Setup.actions")])
        must("run_node_actions", name=name)
        done = yield from finish()
        return done

    def session():
        bad = yield from run_two("Bad", "exit 3")
        record("A_a_command_that_fails_stops_the_run",
               bad["state"] == "FAILED" and "code 3" in bad["message"]
               and [s["node"] for s in bad["done"]] == ["cmd"], {"status": bad})
        good = yield from run_two("Good", "true")
        record("B_a_command_that_succeeds_goes_on",
               good["state"] == "FINISHED" and len(good["done"]) == 2, {"status": good})
    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
