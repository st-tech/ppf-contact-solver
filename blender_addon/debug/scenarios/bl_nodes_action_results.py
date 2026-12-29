# File: scenarios/bl_nodes_action_results.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What an Action node's tool answered is shown once its run ends.
#
#   A. a_message_is_listed: a tool that replies with a message.
#   B. data_is_listed: a tool that replies with values only.
#   C. the_full_replies_can_be_copied: Copy Results holds every reply as JSON.
#
# Pure add-on scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = ("A_a_message_is_listed", "B_data_is_listed", "C_the_full_replies_can_be_copied")

_DRIVER_BODY = r"""
import json
try:
    sheets(1)
    graph("Ask", [node("scan", "action", {"tool": "scan_meshes"}, object_names="Cloth0"),
                  node("list", "action", {"tool": "list_examples"})],
          [("scan.then", "list.after"), ("list.then", "Setup.actions")])
    actions = mod("nodes.actions")

    def session():
        must("run_node_actions", name="Ask")
        waited = 0.0
        while must("get_node_actions_status")["state"] == "RUNNING" and waited < 60.0:
            waited += 0.25
            yield 0.25
        lines = [text for _, text in actions.status_lines("Ask")]
        record("A_a_message_is_listed", any("Scanned 1 mesh object" in t for t in lines), {"lines": lines})
        record("B_data_is_listed", "2. List Examples" in lines and any("key=cards" in t for t in lines),
               {"lines": lines})
        copied = bpy.ops.ppf_nodes.copy_results() if actions.has_results("Ask") else set()
        replies = json.loads(actions.results_text())
        record("C_the_full_replies_can_be_copied",
               copied == {"FINISHED"} and [row["tool"] for row in replies] == ["scan_meshes", "list_examples"]
               and len(replies[1]["result"]["examples"]) > 1, {"copied": sorted(copied)})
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
