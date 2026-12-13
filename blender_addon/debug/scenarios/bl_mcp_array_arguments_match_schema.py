# File: scenarios/bl_mcp_array_arguments_match_schema.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A list argument takes what its schema says of it and the handler refuses
# what the schema excludes.
#
# Background: bl_mcp_contract_audit B sends the values at and past a bound to
# each argument, with placeholders for the rest, so a call to a tool that
# needs a real object is refused for the object and never reaches the list
# check; and it reads a bound off the argument itself, never off the items of
# a list. Three gaps stayed open behind that. The schemas of add_invisible_wall
# (position, normal) and of set_scene_keyframe (vector) named no length, so a
# client validating against them sent [0, 0], which both refuse. A vertex or
# control-point index list (create_vertex_group, get_object_vertices,
# add_pin_vertex_group) stated no minimum on its elements, though a negative
# index is refused. And set_pin_animation's schema did not say that each
# position is three numbers.
#
#   A. the_schema_states_each_list -- the served schema of each argument above
#      carries the length (minItems and maxItems 3 on the list of numbers) or
#      the element minimum 0.
#   B. the_handler_refuses_what_the_schema_excludes -- on real objects, a
#      wrong-length vector or a negative index is refused by the argument's
#      name and writes nothing.
#   C. the_handler_takes_what_the_schema_allows -- the same call with a vector
#      of three or the index 0 is accepted.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})
try:
    dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    sm = __import__(pkg + ".mcp.tool_schemas", fromlist=["get_tools_list"])
    registry = dec.get_handler_registry()
    tools = {t["name"]: t for t in sm.get_tools_list()}

    def call(tool, **args):
        return registry[tool]["func"](args)

    def prop(tool, name):
        return tools[tool]["inputSchema"]["properties"][name]

    def innermost(schema):
        while schema.get("type") == "array" and schema["items"].get("type") == "array":
            schema = schema["items"]
        return schema

    # ----- A. what the schema says --------------------------------------
    said = {}
    for tool, name in (("add_invisible_wall", "position"), ("add_invisible_wall", "normal"),
                       ("set_scene_keyframe", "vector"), ("set_pin_animation", "positions")):
        inner = innermost(prop(tool, name))
        said[tool + "." + name] = [inner.get("minItems"), inner.get("maxItems")]
    low = {}
    for tool, name in (("create_vertex_group", "indices"), ("get_object_vertices", "indices"),
                       ("add_pin_vertex_group", "indices")):
        low[tool + "." + name] = prop(tool, name).get("items", {}).get("minimum")
    result["checks"]["A_the_schema_states_each_list"] = {
        "ok": all(v == [3, 3] for v in said.values()) and all(v == 0 for v in low.values()),
        "details": {"lengths": said, "element_minimum": low}}

    # ----- the fixture ---------------------------------------------------
    mesh = bpy.data.meshes.new("ArrM")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    mesh.update()
    plane = bpy.data.objects.new("ArrPlane", mesh)
    bpy.context.scene.collection.objects.link(plane)
    curve = bpy.data.curves.new("ArrC", "CURVE")
    spline = curve.splines.new("POLY")
    spline.points.add(2)
    for point, xyz in zip(spline.points, ((0, 0, 0, 1), (1, 0, 0, 1), (2, 0, 0, 1))):
        point.co = xyz
    rod = bpy.data.objects.new("ArrRod", curve)
    bpy.context.scene.collection.objects.link(rod)
    shell = call("create_group", name="ArrShell", type="SHELL")["group_uuid"]
    rods = call("create_group", name="ArrRods", type="ROD")["group_uuid"]
    assert call("add_objects_to_group", group_uuid=shell, object_names=["ArrPlane"])["status"] == "success"
    assert call("add_objects_to_group", group_uuid=rods, object_names=["ArrRod"])["status"] == "success"

    assert call("create_vertex_group", object_name="ArrPlane", name="ArrTop", indices=[0, 1])["status"] == "success"
    assert call("add_pin_vertex_group", group_uuid=shell, vertex_group_identifier="ArrPlane::ArrTop")["status"] == "success"

    def counts():
        data = __import__(pkg + ".models.groups", fromlist=["get_addon_data"]).get_addon_data(
            bpy.context.scene)
        return (len(data.state.invisible_colliders), len(plane.vertex_groups),
                sorted(k for k in rod.keys()))

    def refused(name, reply, before):
        return (reply.get("status") == "error" and name in str(reply.get("message"))
                and counts() == before)

    # ----- B. refused: a length or an index the schema excludes -----------
    before = counts()
    refusals = {
        "wall_position_2": refused("position", call("add_invisible_wall", position=[0, 0], normal=[0, 0, 1]), before),
        "wall_position_4": refused("position", call("add_invisible_wall", position=[0, 0, 0, 0], normal=[0, 0, 1]), before),
        "wall_normal_2": refused("normal", call("add_invisible_wall", position=[0, 0, 0], normal=[0, 1]), before),
        "key_vector_2": refused("vector", call("set_scene_keyframe", setting="gravity", frame=5, vector=[0, 0]), before),
        "key_vector_4": refused("vector", call("set_scene_keyframe", setting="gravity", frame=5, vector=[0, 0, 0, 0]), before),
        "vertex_group_negative": refused("indices", call("create_vertex_group", object_name="ArrPlane", name="neg", indices=[-1]), before),
        "read_negative": call("get_object_vertices", object_name="ArrPlane", indices=[-1]).get("status") == "error",
        "curve_pin_negative": refused("-1", call("add_pin_vertex_group", group_uuid=rods, vertex_group_identifier="ArrRod::neg", indices=[-1]), before),
        "animation_position_of_2": refused("positions", call(
            "set_pin_animation", group_uuid=shell, vertex_group_identifier="ArrPlane::ArrTop",
            positions=[[[0, 0]] * 4, [[0, 0]] * 4]), before),
    }
    result["checks"]["B_the_handler_refuses_what_the_schema_excludes"] = {
        "ok": all(refusals.values()), "details": refusals}

    # ----- C. taken: the edge the schema allows ---------------------------
    taken = {
        "wall_3": call("add_invisible_wall", position=[0, 0, 0], normal=[0, 0, 1]).get("status") == "success",
        "key_vector_3": call("set_scene_keyframe", setting="gravity", frame=5, vector=[0, 0, -9.8]).get("status") == "success",
        "vertex_group_zero": call("create_vertex_group", object_name="ArrPlane", name="zero", indices=[0]).get("status") == "success",
        "read_zero": call("get_object_vertices", object_name="ArrPlane", indices=[0]).get("status") == "success",
        "curve_pin_zero": call("add_pin_vertex_group", group_uuid=rods, vertex_group_identifier="ArrRod::zero", indices=[0]).get("status") == "success",
    }
    result["checks"]["C_the_handler_takes_what_the_schema_allows"] = {
        "ok": all(taken.values()), "details": taken}
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
