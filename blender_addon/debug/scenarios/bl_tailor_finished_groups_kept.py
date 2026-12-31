# File: scenarios/bl_tailor_finished_groups_kept.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A finished view made again keeps the node groups that would be built the same, for
# Blender takes a second to build them all. No solve is needed.
#
#   A. groups_kept: a second press builds no node group, and after a new look
#      only the small ones it was written to.
#   B. groups_anew: a group changed by hand, and one that reads what has changed
#      since (a material, the UV map, the contact gap, a piece less), is built again.
#      The groups are then those of a first press, also with new stitches.

from __future__ import annotations

from . import _finished_lib as fl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
try:
    # ----- A and B ---------------------------------------------------
    seams.add_seam(scene, a, col_a(4), b, col_b(0), name="ab")
    seams.add_seam(scene, b, col_b(4), c, col_c(0), name="bc")
    stitch_ops = mod("mesh_ops.stitch_ops")
    made, real_nodes = [], ops._Nodes.__init__

    def noted(self, name):
        made.append(name)
        real_nodes(self, name)

    ops._Nodes.__init__ = noted

    def built_groups():
        out = {}
        for m in ops.finished_view(scene).modifiers:
            if m.type == "NODES":
                dents = [tuple(x.default_value) for n in m.node_group.nodes for x in n.inputs if ops._is_dents(x)]
                out[m.name] = repr((ops._contents(m.node_group), dents, m.show_viewport, m.show_render))
        return out

    def remade():
        # The groups built by a press, and which are not those of a first one.
        made.clear()
        ops.add_finished_view(scene)
        names, got = sorted(made), built_groups()
        ops._built.clear()
        ops.add_finished_view(scene)
        fresh = built_groups()
        return names, sorted(k for k in fresh if got.get(k) != fresh[k]) + sorted(set(got) - set(fresh))

    ops.add_finished_view(scene)
    kept = {"same": remade()}
    look = ops.finished_view(scene).ppf_finished
    red = bpy.data.materials.new("Red")
    look.smoothness, look.thickness, look.lining, look.edge, look.wear = 2, 0.004, red, red, 0.5
    kept["look"] = remade()
    ops.finished_view(scene).ppf_finished.lining = None
    kept["look taken back"] = remade()
    kept["again"] = remade()
    large = {"Finished View Sew", "Finished View Smooth"}
    mcp_check(result, "A_groups_kept",
              kept["same"] == ([], []) and kept["again"] == ([], [])
              and all(not large & set(names) and not other for names, other in kept.values()), kept)

    anew_of = {}
    groove = ops.finished_view(scene).modifiers["Seam Groove"].node_group
    node = next(n for n in groove.nodes if n.bl_idname == "ShaderNodeMath")
    node.inputs[1].default_value += 1.0
    anew_of["by hand"] = remade()
    a.data.materials.append(None)
    a.material_slots[0].link = "OBJECT"
    a.material_slots[0].material = red
    anew_of["material"] = remade()
    other = b.data.uv_layers.new(name="Other")
    other.active_render = True
    anew_of["map"] = remade()
    group.contact_gap_rat *= 2.0
    anew_of["gap"] = remade()
    stitch_ops.topstitch(scene, a, runs=[col_a(0)])
    stitched = remade()
    pair = next(p for p in state.merge_pairs if any(x["name"] == "bc" for x in seams.read_seams(p)))
    seams.remove_seam(scene, pair, 0)
    anew_of["a piece less"] = remade()
    ops._Nodes.__init__ = real_nodes
    mcp_check(result, "B_groups_anew",
              all(names and not other for names, other in anew_of.values()) and not stitched[1],
              {**anew_of, "stitches": stitched})
except Exception:
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + fl.FINISHED_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
