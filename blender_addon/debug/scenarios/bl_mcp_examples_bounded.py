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
ON_DEMAND = True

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
             "yarn": {"res": 0.5}, "weight-maps": {"n": 8},
             "fluid-flag": {"res": 0.05}, "fluid-fan": {"res": 0.04}, "fluid-papers": {"res": 0.04, "sheets": 2},
             "tailor-side-seam": {"n": 4}, "tailor-sleeve-cap": {"n": 4}, "tailor-closed-tube": {"n": 4}, "tailor-jacket": {"n": 16}, "tailor-vest": {"n": 18}, "tailor-shirt": {"n": 36},
             "tailor-jeans": {"n": 22}, "tailor-overalls": {"n": 26}, "tailor-trousers": {"n": 18},
             "tailor-skirt": {"n": 12}, "tailor-pencil-skirt": {"n": 18}, "tailor-circle-skirt": {"n": 12}, "tailor-pleated-skirt": {"n": 24, "pleats": 14}, "tailor-dress": {"n": 36},
             "tailor-umbrella": {"n": 12},
             "tailor-apron": {"n": 36}, "tailor-tote": {"n": 16}, "tailor-bucket-bag": {"n": 16}}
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


# Registered as 11 scenarios (this one and ``bl_mcp_examples_bounded_part2`` to
# ``_part11``), because one Populate of a garment takes from 20 s to over 80 s on
# a loaded box and a share has to stay well under the 300 s the rig allows a
# Blender before it looks hung. B builds every example at the lowest of each of
# its limits and E populates each one twice; both are dealt between the shares by
# name. The share that names ``REST`` builds every example no other share
# names, so a new example is covered without being listed. An entry is
# (sections, B's examples, E's examples).
REST = "rest"
SHARDS = (
    (("A", "B", "D", "E"), REST, REST),
    (("B",), ("yarn",), None),
    (("C",), None, None),
    (("B",), ("tailor-overalls", "tailor-pleated-skirt"), None),
    (("B",), ("tailor-jeans", "tailor-apron", "tailor-shirt", "tailor-jacket"), None),
    (("B",), ("tailor-pencil-skirt", "tailor-dress", "tailor-circle-skirt",
              "tailor-skirt", "tailor-vest", "tailor-trousers"), None),
    (("E",), None, ("tailor-overalls",)),
    (("E",), None, ("tailor-jeans", "tailor-shirt")),
    (("E",), None, ("tailor-apron", "tailor-pleated-skirt", "tailor-jacket")),
    (("E",), None, ("tailor-pencil-skirt", "tailor-circle-skirt", "tailor-dress")),
    (("E",), None, ("tailor-skirt", "tailor-vest", "tailor-trousers")),
)

SHARD = (0, 11)


def _named(position: int) -> set:
    """Every example some share names for B (*position* 1) or E (2)."""
    return {key for entry in SHARDS if isinstance(entry[position], tuple)
            for key in entry[position]}


def _body(sections: tuple, b_keys, e_keys) -> str:
    """The driver with only the sections in *sections* (each runs from its
    ``# ----- X`` line to the next one), subtest B on the examples *b_keys* and
    subtest E on the examples *e_keys*."""
    marks = list(re.finditer(r"^    # ----- ([A-E]) -+\n", _DRIVER_BODY, re.MULTILINE))
    end = _DRIVER_BODY.index("except Exception as exc:")
    out = _DRIVER_BODY[:marks[0].start()]
    for k, m in enumerate(marks):
        stop = marks[k + 1].start() if k + 1 < len(marks) else end
        if m.group(1) in sections:
            out += _DRIVER_BODY[m.start():stop]
    out += _DRIVER_BODY[end:]
    for section, position, keys, loop in (
            ("B", 1, b_keys,
             "    for key, example in catalogue.items():\n"
             "        for name, lowest, highest in example.limits:\n"),
            ("E", 2, e_keys, "    for key, parameters in small.items():\n")):
        assert (loop in out) == (section in sections) == (keys is not None)
        if keys is None:
            continue
        named = sorted(_named(position))
        if keys == REST:
            wanted = "key not in %r" % (named,)
        else:
            wanted = "key in %r" % (sorted(keys),)
        head, rest_of = loop.split("\n", 1)
        out = out.replace(loop, head + "\n        if not (" + wanted + "):\n"
                          "            continue\n" + rest_of)
        # A share that names an example the catalogue no longer has would
        # silently build nothing for it.
        if keys != REST:
            out = out.replace(
                head, "    assert set(%r) <= set(catalogue), sorted(catalogue)\n%s"
                % (sorted(keys), head), 1)
    return out


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    assert shard[1] == len(SHARDS)
    return _body(*SHARDS[shard[0]])


# One tick of the main thread does a share's whole work, and unsplit that was
# past the default 90 s on a host with sixteen Blenders (four gate runs timed out
# at 90.1 to 91.5 s and passed alone).
RESULT_TIMEOUT_S = 900.0


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, RESULT_TIMEOUT_S))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
