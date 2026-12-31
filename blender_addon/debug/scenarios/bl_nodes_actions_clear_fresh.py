# File: scenarios/bl_nodes_actions_clear_fresh.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A chain written to run again clears the fetched animation before the run. On
# its first run, and after a run that failed before it fetched, there is no
# animation: the clear step is already done and the chain goes on. The tool
# called by itself still says there is nothing to clear.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_a_chain_with_nothing_to_clear_runs_on",
    "B_the_tool_by_itself_still_says_so",
)

_DRIVER_BODY = r"""
try:
    graph("Again", [node("clear", "action", {"tool": "clear_local_animation"}),
                    node("after", "action", {"tool": "refresh_ui"})],
          [("clear.then", "after.after"), ("after.then", "Setup.actions")])

    def session():
        must("run_node_actions", name="Again")
        for _ in range(400):
            done = must("get_node_actions_status")
            if done["state"] != "RUNNING":
                break
            yield 0.25
        record("A_a_chain_with_nothing_to_clear_runs_on",
               done["state"] == "FINISHED" and len(done["done"]) == 2, done)
        alone = tool("clear_local_animation")
        record("B_the_tool_by_itself_still_says_so",
               alone.get("status") == "error" and "no solved animation" in alone.get("message", ""), alone)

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
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
