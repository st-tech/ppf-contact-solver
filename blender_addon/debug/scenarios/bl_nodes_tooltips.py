# File: scenarios/bl_nodes_tooltips.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Expression node's tooltip names every built-in constant, which a formula
# reads without getting an input for it.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_constants_are_named", "B_constants_are_no_inputs")

_DRIVER_BODY = r"""
try:
    import re

    formula = mod("nodes.formula")
    constants = sorted(set(formula.CONSTANTS) - {"True", "False"})
    text = must("get_node_type", type="expression")["description"]
    missing = [n for n in constants if not re.search(r"\b%s\b" % n, text)]
    record("A_constants_are_named", not missing, {"missing": missing, "text": text})
    inputs = must("get_node_type", type="expression", props={"expression": " + ".join(constants) + " + amp"})["inputs"]
    record("B_constants_are_no_inputs", [s["name"] for s in inputs] == ["amp"], inputs)
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
