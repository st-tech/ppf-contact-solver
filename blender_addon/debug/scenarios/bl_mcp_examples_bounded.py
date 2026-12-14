# File: scenarios/bl_mcp_examples_bounded.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The example scenes keep to what their scripts declare, are described by
# list_examples as they are, and rebuild into the same scene.
#
#   A. list_examples_states_the_limits: every parameter a script bounds with
#      LIMITS carries `minimum` and `maximum` in list_examples, equal to the
#      script's own, and an example with a BUDGET carries `budget` (`what`,
#      `most`, `parameters`). A client could only learn a range by being
#      refused.
#   B. the_lowest_of_each_limit_builds: every parameter at the lowest of its
#      LIMITS, the others at their defaults, builds, and every group the
#      example makes holds an object (yarn at res 0.1 raised "add_spline
#      requires at least 2 points"; pdrd_chain at one link made an empty PDRD
#      group).
#   C. a_build_past_the_budget_is_refused: the worst corner of the box
#      asks for more than the budget (yarn at res 8 had grown past 18 GB
#      of curve points when it was stopped), and is refused by name with no
#      scene made, while yarn at its widest alone is taken.
#   D. a_scale_between_the_defaults_builds: woven at scale 2.02 made an odd
#      number of rings and failed an assert.
#   E. a_second_populate_replaces_the_first: Populate into the current scene
#      twice leaves the same objects and groups (cards and pdrd_chain made
#      numbered copies beside the first run's objects).
#
# No server, no solver, no transfer.

from __future__ import annotations

import re

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import itertools
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import bpy
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    catalog = __import__(pkg + ".core.example_catalog", fromlist=["read_catalog"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def check(name, passed, details):
        result["checks"][name] = {"ok": bool(passed), "details": details}

    def made(reply):
        return bpy.data.scenes.get(str(reply.get("scene")))

    def groups_of(scene):
        return {g.name: len(g.assigned_objects)
                for g in groups_mod.iterate_active_object_groups(scene)}

    catalogue = {e.key: e for e in catalog.read_catalog()}
    listed = {e["key"]: e for e in tool("list_examples")["examples"]}

    # ----- A --------------------------------------------------------
    wrong = []
    for key, example in catalogue.items():
        entry = listed[key]
        params = {p["name"]: p for p in entry["parameters"]}
        for name, lowest, highest in example.limits:
            got = params[name]
            if (got.get("minimum"), got.get("maximum")) != (lowest, highest):
                wrong.append((key, name, got))
        for name, got in params.items():
            if name not in {n for n, _, _ in example.limits} and ("minimum" in got or "maximum" in got):
                wrong.append((key, name, "a bound the script does not declare"))
        budget = example.budget
        if (budget is None) != (entry["budget"] is None):
            wrong.append((key, "budget", entry["budget"]))
        elif budget is not None and entry["budget"] != {
                "what": budget.what, "most": budget.most, "parameters": list(budget.names)}:
            wrong.append((key, "budget", entry["budget"]))
    check("A_list_examples_states_the_limits",
          not wrong and sum(len(e.limits) for e in catalogue.values()) >= 10
          and sum(e.budget is not None for e in catalogue.values()) >= 5,
          {"wrong": wrong})

    # ----- B --------------------------------------------------------
    failed = []
    for key, example in catalogue.items():
        for name, lowest, highest in example.limits:
            reply = tool("populate_example", {"example": key, "target": "NEW",
                                              "parameters": {name: lowest}})
            scene = made(reply)
            empty = [] if scene is None else [g for g, n in groups_of(scene).items() if n == 0]
            if reply.get("status") == "error" or scene is None or empty:
                failed.append((key, name, lowest, reply.get("message"), empty))
    check("B_the_lowest_of_each_limit_builds", not failed, {"failed": failed})

    # ----- C --------------------------------------------------------
    before = len(bpy.data.scenes)
    verdicts = {}
    for key, example in catalogue.items():
        if example.budget is None:
            continue
        # The corner of the box that asks for most: yarn's is the finest offset
        # with the highest res and width, not every parameter at its highest.
        defaults = {p.name: p.default for p in example.params}
        corners = [dict(zip((n for n, lo, hi in example.limits), pick))
                   for pick in itertools.product(*[(lo, hi) for n, lo, hi in example.limits])]
        worst = max(corners, key=lambda c: catalog.budget_cost(example.budget, defaults | c))
        reply = tool("populate_example", {"example": key, "target": "NEW", "parameters": worst})
        verdicts[key] = (reply.get("status"), str(reply.get("message")))
    pairs_refused = [k for k, (s, m) in verdicts.items() if s == "error" and "more than the" in m]
    # yarn alone at its widest range is taken, as its offset and width at their highest.
    alone = tool("populate_example", {"example": "yarn", "target": "NEW",
                                      "parameters": {"width": 4.0}})
    check("C_a_build_past_the_budget_is_refused",
          len(pairs_refused) >= 4 and len(bpy.data.scenes) == before + 1
          and alone.get("status") != "error" and made(alone) is not None
          and all(example.budget.names[0] in verdicts[k][1]
                  for k, example in catalogue.items() if k in pairs_refused),
          {"verdicts": {k: (v[0], v[1][:200]) for k, v in verdicts.items()}, "scenes": [before, len(bpy.data.scenes)], "alone": alone})

    # ----- D --------------------------------------------------------
    odd = tool("populate_example", {"example": "woven", "target": "NEW",
                                    "parameters": {"n": 8, "scale": 2.02}})
    check("D_a_scale_between_the_defaults_builds",
          odd.get("status") != "error" and made(odd) is not None, {"reply": odd})

    # ----- E --------------------------------------------------------
    drift = {}
    small = {"cards": {"n_stack": 2}, "pdrd_chain": {"n_links": 3}, "five-twist": {"n": 8, "n_cylinders": 2},
             "noodle": {"n_grid": 2, "n_segments": 20}, "woven": {"n": 8, "scale": 0.5},
             "yarn": {"res": 0.5}}
    for key, parameters in small.items():
        arguments = {"example": key, "target": "CURRENT", "parameters": parameters}
        first = tool("populate_example", arguments)
        scene = bpy.context.scene
        names, groups = sorted(o.name for o in scene.objects), groups_of(scene)
        second = tool("populate_example", arguments)
        if (second.get("status") == "error" or first.get("status") == "error"
                or sorted(o.name for o in scene.objects) != names
                or groups_of(scene) != groups):
            drift[key] = (names, sorted(o.name for o in scene.objects), groups,
                          groups_of(scene), second.get("message"))
    check("E_a_second_populate_replaces_the_first", not drift and set(small) == set(catalogue),
          {"drift": drift})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


# Registered as 3 scenarios (this one, ``bl_mcp_examples_bounded_part2`` and
# ``_part3``): the first runs A, C, D and E; B builds every example at the
# lowest of each of its limits, and the second does so for yarn alone (its
# finest offset is one build of about ten seconds) and the third for the
# other examples.
SHARDS = (
    (("A", "C", "D", "E"), None),
    (("B",), ("yarn",)),
    (("B",), ("not", "yarn")),
)


def _body(sections: tuple, share: tuple | None) -> str:
    """The driver with only the sections in *sections* (each runs from its
    ``# ----- X`` line to the next one), and subtest B on this share of the
    examples."""
    marks = list(re.finditer(r"^    # ----- ([A-E]) -+\n", _DRIVER_BODY, re.MULTILINE))
    end = _DRIVER_BODY.index("except Exception as exc:")
    out = _DRIVER_BODY[:marks[0].start()]
    for k, m in enumerate(marks):
        stop = marks[k + 1].start() if k + 1 < len(marks) else end
        if m.group(1) in sections:
            out += _DRIVER_BODY[m.start():stop]
    out += _DRIVER_BODY[end:]
    old = "    for key, example in catalogue.items():\n        for name, lowest, highest in example.limits:\n            reply = tool("
    assert (old in out) == ("B" in sections)
    if share is None:
        return out
    wanted = ("yarn",) == share
    return out.replace(old, "    for key, example in catalogue.items():\n"
                       "        if (key == \"yarn\") != %r:\n            continue\n"
                       "        for name, lowest, highest in example.limits:\n            reply = tool(" % wanted)


def build_driver(ctx: r.ScenarioContext, shard: int = 0) -> str:
    return _body(*SHARDS[shard])


# One tick of the main thread builds every example at every corner of its box:
# 54 s alone on a loaded host, 86 s with ten Blenders at once, and past the
# default 90 s with the gate's sixteen (four gate runs timed out at 90.1 to 91.5 s
# and passed alone).
RESULT_TIMEOUT_S = 420.0


def run(ctx: r.ScenarioContext, shard: int = 0) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, RESULT_TIMEOUT_S))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
