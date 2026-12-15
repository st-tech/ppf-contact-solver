# File: scenarios/bl_pin_vgroup_enum_ref.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Behavior guard for four UI texts and orders that did not match the add-on.
#
#   A. examples_panel_has_its_order: the Examples panel sets bl_order, after
#      Mesh Repair (no order) and before Visualization, as the tour lists them.
#   B. single_frame_text_is_true: Bake Single Frame says the pose at the current
#      frame becomes the object's shape, not "Frame 1", in its tooltips and
#      catalog.
#   C. bake_refusal_has_no_dead_branch: every state that makes a bake wait is
#      named by the shared refusal; the unreachable "Wait for the solver" text
#      is gone from the code and the catalog.
#   D. quoted_button_names_are_whole: no catalog text quotes a short name that
#      only starts a real button label, such as "Update Params".
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, json, os, re, traceback
from unittest import mock
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    pkg_root = os.path.dirname(__import__(pkg, fromlist=["x"]).__file__)
    catalog = json.load(open(os.path.join(pkg_root, "i18n", "en.json"), encoding="utf-8"))
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["x"])

    examples = bpy.types.EXAMPLES_PT_Examples
    visual = bpy.types.VISUALIZATION_PT_Visualization
    repair = bpy.types.UTILITY_PT_UtilityTools
    order = (getattr(repair, "bl_order", 0), getattr(examples, "bl_order", 0),
             getattr(visual, "bl_order", 0))
    record("A_examples_panel_has_its_order",
           order[0] < order[1] < order[2], {"repair_examples_visualization": order})

    texts = [bpy.ops.object.bake_single_frame.get_rna_type().description,
             bpy.ops.solver.bake_all_single_frame.get_rna_type().description] + [
        k for k in catalog if "Frame 1" in k and "ake" in k]
    record("B_single_frame_text_is_true",
           all(texts[:2]) and not [t for t in texts if "Frame 1" in t], {"texts": texts})

    dead = "Wait for the solver to finish, or stop it, before baking"
    reasons = {}
    com = bake.com
    cases = {
        "busy": [mock.patch.object(com, "busy", lambda: True)],
        "frames": [mock.patch.object(com, "frames_arriving", lambda: True)],
        "running": [mock.patch.object(bake, "is_running", lambda _r: True),
                    mock.patch.object(solver_ui, "is_running", lambda _r: True)],
    }
    for label, patches in cases.items():
        for p in patches:
            p.start()
        try:
            reasons[label] = bake._bake_refusal()
        finally:
            for p in patches:
                p.stop()
    source = open(bake.__file__, encoding="utf-8").read()
    record("C_bake_refusal_has_no_dead_branch",
           all(reasons.values()) and dead not in reasons.values()
           and dead not in source and dead not in catalog,
           {"reasons": reasons, "in_source": dead in source, "in_catalog": dead in catalog})

    def walk(base):
        for sub in base.__subclasses__():
            yield sub
            yield from walk(sub)

    labels = {c.bl_label for base in (bpy.types.Operator, bpy.types.Panel)
              for c in walk(base) if getattr(c, "bl_label", "")}
    quoted = re.compile(r"[\"'*]([A-Z][A-Za-z0-9 ]{3,30}?)[\"'*]")
    bad = []
    for key in catalog:
        for m in quoted.finditer(key):
            name = m.group(1)
            if name not in labels and any(l.startswith(name + " ") for l in labels):
                bad.append((name, key))
    record("D_quoted_button_names_are_whole", not bad, {"bad": bad[:10]})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
