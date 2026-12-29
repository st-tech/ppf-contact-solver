# File: scenarios/bl_mcp_nozzle.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The air nozzle's MCP tools, judged by the scene. It starts no solve.
#
#   A. a speed or a velocity the panel does not draw is refused and writes
#      nothing; the call that sets the aim may set it.
#   B. a size the shape does not have, and a name the panel could not show, are
#      refused and leave no object.
#   C. aim_air_nozzle refuses an emitter at a world velocity, and a nozzle a
#      constraint holds, leaving the object as it was.
#   D. resize_air_nozzle does what the radius handle does, and refuses 0 and a
#      world-velocity emitter; list_fluid_sims reads the cells across.
#   E. a node graph of the simulator applies with either aim, and refuses a
#      speed beside a world velocity.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}

def imp(m):
    return __import__(pkg + m, fromlist=["x"])

try:
    registry = imp(".mcp.decorators").get_handler_registry()
    nozzle = imp(".models.nozzle")
    scene = bpy.context.scene
    state = imp(".models.groups").get_addon_data(scene).state

    def tool(tool_name, /, **args):
        return registry[tool_name]["func"](args)

    def status(tool_name, /, **args):
        return tool(tool_name, **args)["status"]

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    tool("add_fluid_sim", name="Air")
    air = state.fluid_sims[0]
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(3.0, 0.0, 0.0))
    bpy.context.active_object.name = "Ball"
    tool("set_fluid_emitter", fluid_sim="Air", object_name="Ball", velocity=[1.0, 0.0, 0.0])
    jet = tool("add_air_nozzle", fluid_sim="Air", radius=0.05)["object"]
    ball_row, jet_row = air.emitters[0], air.emitters[1]

    # --- A
    held = ball_row.speed, tuple(jet_row.velocity)
    refused = [status("set_fluid_emitter", fluid_sim="Air", object_name="Ball", speed=9.0),
               status("set_fluid_emitter", fluid_sim="Air", object_name=jet, velocity=[0.0, 0.0, 2.0])]
    unchanged = (ball_row.speed, tuple(jet_row.velocity)) == held
    taken = [status("set_fluid_emitter", fluid_sim="Air", object_name="Ball", speed=held[0],
                    velocity=[1.0, 0.0, 0.0]),
             status("set_fluid_emitter", fluid_sim="Air", object_name="Ball", aim="object", speed=9.0)]
    switched = ball_row.aim, ball_row.speed
    tool("set_fluid_emitter", fluid_sim="Air", object_name="Ball", aim="WORLD")
    check("A_the_hidden_one_is_refused",
          refused == ["error"] * 2 and unchanged and taken == ["success"] * 2 and switched == ("OBJECT", 9.0),
          {"refused": refused, "unchanged": unchanged, "taken": taken, "switched": switched})

    # --- B
    before = len(bpy.data.objects), len(air.emitters)
    refused = [status("add_air_nozzle", fluid_sim="Air", shape="SLOT", radius=0.1),
               status("add_air_nozzle", fluid_sim="Air", width=0.1),
               status("add_air_nozzle", fluid_sim="Air", name="  ")]
    check("B_nothing_is_made", refused == ["error"] * 3 and (len(bpy.data.objects), len(air.emitters)) == before,
          {"refused": refused, "after": [len(bpy.data.objects), len(air.emitters)]})

    # --- C
    def pose(name):
        bpy.context.view_layer.update()
        return [round(v, 4) for row in scene.objects[name].matrix_world for v in row]

    was = pose("Ball")
    world = status("aim_air_nozzle", fluid_sim="Air", object_name="Ball", point=[0.0, 5.0, 0.0])
    world_kept = pose("Ball") == was
    hold = scene.objects[jet].constraints.new("LIMIT_ROTATION")
    hold.use_limit_x = hold.use_limit_y = hold.use_limit_z = True
    was = pose(jet)
    basis = scene.objects[jet].matrix_basis.copy()
    held_status = status("aim_air_nozzle", fluid_sim="Air", object_name=jet, point=[0.0, 5.0, 0.0])
    moved = max(abs(a - b) for x, y in zip(basis, scene.objects[jet].matrix_basis) for a, b in zip(x, y))
    held_kept = pose(jet) == was and moved < 1e-4
    scene.objects[jet].constraints.clear()
    free = status("aim_air_nozzle", fluid_sim="Air", object_name=jet, point=[0.0, 0.0, 5.0])
    axis = nozzle.frame(scene.objects[jet])[2]
    check("C_aim_says_what_it_did",
          world == held_status == "error" and world_kept and held_kept and free == "success" and axis.z > 0.999,
          {"world": world, "held": held_status, "kept": [world_kept, held_kept], "free": free,
           "axis": list(axis)})

    # --- D
    bpy.context.view_layer.update()
    size = nozzle.opening_size(scene.objects[jet])
    refused = [status("resize_air_nozzle", fluid_sim="Air", object_name=jet, radius=0.0),
               status("resize_air_nozzle", fluid_sim="Air", object_name="Ball", radius=0.1)]
    same = nozzle.opening_size(scene.objects[jet]) == size
    done = status("resize_air_nozzle", fluid_sim="Air", object_name=jet, radius=0.2, axis="y")
    wide = nozzle.opening_size(scene.objects[jet])
    rows = {e["object"]: e for e in tool("list_fluid_sims")["fluid_sims"][0]["emitters"]}
    across = rows[jet].get("cells_across")
    check("D_resized_and_read_back",
          refused == ["error"] * 2 and same and done == "success" and abs(wide - 0.4) < 1e-3
          and across is not None and abs(across - wide / air.cell_size) < 1e-3
          and rows["Ball"].get("cells_across", 0) is None,
          {"refused": refused, "done": done, "wide": wide, "rows": rows})

    # --- E
    tool("node_graph_from_scene", name="G")
    applied = tool("apply_node_graph", name="G")
    after = sorted((e.name, e.aim) for e in air.emitters)
    nodes = tool("get_node_graph", name="G")["graph"]["nodes"]
    ball_node = next(n["id"] for n in nodes if n["type"] == "fluid_emitter"
                     and n.get("values", {}).get("aim") != "OBJECT")
    tool("edit_node_graph", name="G", edits=[{"op": "set", "id": ball_node, "values": {"speed": 3.0}}])
    both = tool("apply_node_graph", name="G")
    check("E_the_nodes_follow_the_aim",
          applied["status"] == "success" and after == sorted([("Ball", "WORLD"), (jet, "OBJECT")])
          and both["status"] == "error" and "aim" in str(both),
          {"applied": applied, "after": after, "both": both})
except Exception as e:
    result["errors"].append(f"{type(e).__name__}: {e}")
    result["errors"].append(traceback.format_exc())
check("no_errors", not result["errors"], result["errors"])
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
