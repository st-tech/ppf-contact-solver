# File: scenarios/bl_mcp_trim_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# fasten over MCP on a simulated trimming: a refused call leaves it as it was,
# its stitches are changed where it is, and its contact gap is the one its
# group holds. Judged by what Blender holds afterwards.
#
#   A. refused_replace_keeps_it: a place off the pattern, with and without
#      Simulate turned off, leaves the trimming simulated in its group.
#   B. refused_simulate_keeps_the_place: a sewing point past the edge leaves a
#      fastened trimming where it was.
#   C. refused_call_stays_carried: a carried object stays carried.
#   D. thread_in_place: thread alone and thread_as_placed change the stitches
#      and keep the sewing points, the second piece's too.
#   E. gap_is_the_groups: one group for repeated simulations, with the gap the
#      reply names; a smaller gap is refused.
#   F. a_changed_tack_keeps_the_rest: tack with the name of one that is there
#      changes only what is given.
#   G. the_view_takes_a_name: add_finished_view names the view, and refuses the
#      name of another object.
#   H. a_shown_thread_is_taken_off: topstitch remove does what the second press
#      of Show Thread does.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)
NEEDS_BLENDER = True
# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback

import bmesh
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [900]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def refused(reply, words):
    return reply.get("status") == "error" and words in reply.get("message", "")


try:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene

    def strap(name, x0):
        flat = [(0.005 * i, -0.005 * j) for j in range(21) for i in range(9)]
        faces = [(j * 9 + i, (j + 1) * 9 + i, (j + 1) * 9 + i + 1, j * 9 + i + 1) for j in range(20) for i in range(8)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x0 + x, 0.0, z) for x, z in flat], [], faces)
        of = [loop.vertex_index for loop in mesh.loops]
        mesh.uv_layers.new(name="Pattern").uv.foreach_set("vector", np.array(flat)[of].astype("f4").ravel())
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    def plate(name, x):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=(0.01, 0.01, 0.002), verts=bm.verts)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.location = (x, -0.004, -0.05)
        return obj

    strap("S", 0.0)
    strap("T", 0.1)
    button, other = plate("B", 0.02), plate("C", 0.03)
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    cloth = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": cloth, "object_names": ["S", "T"]})
    mods = {name: __import__(pkg + ".mesh_ops." + name, fromlist=["x"])
            for name in ("trim_ops", "fasten_ops", "carry_ops")}
    groups = __import__(pkg + ".models.groups", fromlist=["x"])
    trims, fast, carry = mods["trim_ops"], mods["fasten_ops"], mods["carry_ops"]

    def trim_groups():
        return [g for g in groups.iterate_active_object_groups(scene) if g.object_type == "PDRD"]

    def state():
        return (button.get(trims.KEY), [a.name for g in trim_groups() for a in g.assigned_objects],
                np.round(np.array(button.matrix_world), 6).tolist())

    def fasten(**args):
        return call("fasten", dict({"object_name": "B", "piece": "S"}, **args))

    made = fasten(at=[0.02, -0.05], simulate=True, thread=0.002,
                  also=[{"piece": "T", "vertices": [0, 1]}])
    before = state()
    off = fasten(at=[5.0, -0.05])
    off_too = fasten(at=[5.0, -0.05], simulate=False)
    mcp_check(result, "A_refused_replace_keeps_it",
              made.get("status") == "success" and refused(off, "not on the pattern")
              and refused(off_too, "not on the pattern") and state() == before and before[1] == ["B"],
              {"made": made, "off": off, "off_too": off_too, "before": before, "after": state()})

    holds = trims.held(button)["holds"]
    shorter = fasten(thread=0.001)
    set_to = (trims.held(button).get("thread"), trims.held(button)["holds"] == holds)
    placed = fasten(thread_as_placed=True)
    both = fasten(thread=0.001, thread_as_placed=True)
    mcp_check(result, "D_thread_in_place",
              shorter.get("status") == "success" and set_to == (0.001, True)
              and placed.get("status") == "success" and trims.held(button).get("thread") is None
              and trims.held(button)["holds"] == holds and len(holds) == 2 and refused(both, "not both"),
              {"shorter": shorter, "set_to": set_to, "placed": placed, "both": both,
               "holds": trims.held(button)["holds"]})

    again = [fasten(simulate=False), fasten(simulate=True), fasten(simulate=False), fasten(simulate=True)]
    low = fasten(simulate=True, gap=0.0004)
    said = again[-1].get("gap")
    held_by = [round(g.contact_gap, 6) for g in trim_groups()]
    mcp_check(result, "E_gap_is_the_groups",
              all(a.get("status") == "success" for a in again) and held_by == [said]
              and refused(low, "gap"),
              {"again": again, "held_by": held_by, "low": low})

    carried = call("fasten", {"object_name": "C", "piece": "B"})
    refused_carried = call("fasten", {"object_name": "C", "piece": "S", "at": [9.0, 9.0]})
    modifier = carry.modifier(other)
    mcp_check(result, "C_refused_call_stays_carried",
              carried.get("status") == "success" and refused(refused_carried, "not on the pattern")
              and modifier is not None and modifier.show_viewport and fast.modifier(other) is None,
              {"carried": carried, "refused": refused_carried})

    fasten(simulate=False)
    fasten(at=[0.02, -0.05])
    at = list(fast.setting(button, "At"))
    edge = fasten(at=[0.0001, -0.05], simulate=True)
    mcp_check(result, "B_refused_simulate_keeps_the_place",
              refused(edge, "past the edge") and list(fast.setting(button, "At")) == at
              and button.get(trims.KEY) is None,
              {"edge": edge, "at": at, "after": list(fast.setting(button, "At"))})

    call("sew_seam", {"object_a": "S", "vertices_a": [8, 17, 26], "object_b": "T", "vertices_b": [0, 9, 18]})
    tacks = groups.get_addon_data(scene).state.tacks
    tack = {"object_a": "S", "vertex_a": 40, "object_b": "T", "vertex_b": 40, "name": "Spot"}
    call("tack", dict(tack, radius=0.007, distance=0.002, strength=9.0))
    call("tack", dict(tack, strength=5.0))
    held = [(t.name, round(t.radius, 5), round(t.distance, 5), round(t.strength, 3)) for t in tacks]
    mcp_check(result, "F_a_changed_tack_keeps_the_rest", held == [("Spot", 0.007, 0.002, 5.0)], {"held": held})

    viewed = call("add_finished_view", {"view_name": "Coat"})
    views = __import__(pkg + ".mesh_ops.finished_ops", fromlist=["x"]).finished_views(scene)
    taken = call("add_finished_view", {"view_name": "C"})
    mcp_check(result, "G_the_view_takes_a_name",
              viewed.get("object") == "Coat" and [v.name for v in views] == ["Coat"]
              and refused(taken, "Another object") and "Coat" in bpy.data.objects,
              {"viewed": viewed, "taken": taken, "views": [v.name for v in views]})

    call("add_stitch_line", {"object_name": "S", "edges": [[40, 41], [41, 42]], "name": "Row"})
    line = [row.name for row in bpy.data.objects["S"].ppf_stitch_lines]
    shown = call("topstitch", {"piece": "S", "stitch_line": line[0]})
    there = shown.get("object") in bpy.data.objects
    wrong = call("topstitch", {"piece": "S", "stitch_line": line[0], "remove": True, "offset": 0.01})
    gone = call("topstitch", {"piece": "S", "stitch_line": line[0], "remove": True})
    empty = call("topstitch", {"piece": "S", "stitch_line": line[0], "remove": True})
    mcp_check(result, "H_a_shown_thread_is_taken_off",
              there and refused(wrong, "only") and gone.get("status") == "success"
              and shown.get("object") not in bpy.data.objects and refused(empty, "No thread"),
              {"shown": shown, "wrong": wrong, "gone": gone, "empty": empty})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
