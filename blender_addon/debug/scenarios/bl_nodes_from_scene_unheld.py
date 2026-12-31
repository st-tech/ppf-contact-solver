# File: scenarios/bl_nodes_from_scene_unheld.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the panel holds and no node takes does not stop Graph from Scene: it
# lists it and reads the rest.
#
#   A. a_sample_with_no_source: the map is listed, the graph is made.
#   B. a_sample_before_the_start_frame: the same.
#   C. samples_of_a_retyped_group: the same.
#   D. a_static_object_out_of_the_scene: the refusal says which object is gone.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_a_sample_with_no_source", "B_a_sample_before_the_start_frame",
           "C_samples_of_a_retyped_group", "D_a_static_object_out_of_the_scene")

_DRIVER_BODY = r"""
def listed(check, graph_name):
    reply = tool("node_graph_from_scene", name=graph_name)
    left = reply.get("not_in_graph") or []
    record(check, reply.get("status") != "error" and any("young-mod weight map" in row for row in left)
           and not changes(graph_name), {"reply": reply.get("message"), "left": left})


try:
    sheets(2)
    shirt = must("create_group", name="Shirt", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=shirt, object_names=["Cloth0"])
    bpy.data.objects["Cloth0"].vertex_groups.new(name="Wet").add([0, 1], 1.0, "REPLACE")
    must("add_material_map", group_uuid=shirt, parameter="young-mod", source_type="VERTEX_GROUP",
         source_name="Wet", target_value=2000.0)
    held = next(iter(mod("models.groups").iterate_active_object_groups(bpy.context.scene))).material_maps[0]

    held.samples.add().frame = 24
    listed("A_a_sample_with_no_source", "Empty")
    held.samples.clear()

    must("add_material_map_sample", group_uuid=shirt, index=0, frame=24, source_name="Wet",
         source_type="VERTEX_GROUP")
    must("set_scene_parameters", use_scene_frame_start=False, frame_start=30)
    listed("B_a_sample_before_the_start_frame", "Late")
    must("set_scene_parameters", frame_start=1)

    must("set_group_type", group_uuid=shirt, type="SOLID")
    listed("C_samples_of_a_retyped_group", "Retyped")

    cols = must("create_group", name="Cols", type="STATIC")["group_uuid"]
    must("add_objects_to_group", group_uuid=cols, object_names=["Floor"])
    floor = bpy.data.objects["Floor"]
    for collection in list(floor.users_collection):
        collection.objects.unlink(floor)
    reply = tool("node_graph_from_scene", name="Unlinked")
    record("D_a_static_object_out_of_the_scene", "no such object: Floor" in str(reply.get("message")),
           {"reply": reply.get("message")})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
