# File: scenarios/bl_mcp_refused_presses.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Calls while a button is refused or running:
#
#   A. fold_lines_refusal_keeps_selection: select_fold_lines that its button
#      refuses leaves the selection and the active object alone.
#   B. stitch_line_refusal_keeps_selection: so does select_stitch_line.
#   C. disconnect_cancels_under_a_button_run: while a button's operation runs
#      in slices, disconnect still cancels a connection attempt, and is refused
#      with no attempt under way.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_fold_lines_refusal_keeps_selection",
    "B_stitch_line_refusal_keeps_selection",
    "C_disconnect_cancels_under_a_button_run",
)

_DRIVER_BODY = r"""
def grid(name, x0):
    mesh = bpy.data.meshes.new(name)
    verts = [(x0 + 0.5 * i, 0.5 * j, 0.0) for j in range(3) for i in range(3)]
    mesh.from_pydata(verts, [], [(j * 3 + i, j * 3 + i + 1, j * 3 + i + 4, j * 3 + i + 3)
                                 for j in range(2) for i in range(2)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def chosen():
    layer = bpy.context.view_layer
    active = layer.objects.active
    return sorted(o.name for o in layer.objects if o.select_get()), active.name if active else ""


def choose(obj):
    for other in bpy.context.view_layer.objects:
        other.select_set(other == obj)
    bpy.context.view_layer.objects.active = obj


try:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    a, b = grid("A", 0.0), grid("B", 1.2)

    # A piece that keeps its fold lines and is no longer cloth.
    shell = must("create_group", type="SHELL", name="Cloth")["group_uuid"]
    must("add_objects_to_group", group_uuid=shell, object_names=["A"])
    must("set_fold_lines", group_uuid=shell, object_name="A", runs=[[3, 4, 5]], angle=120.0)
    must("remove_object_from_group", group_uuid=shell, object_name="A")
    static = must("create_group", type="STATIC", name="Body")["group_uuid"]
    must("add_objects_to_group", group_uuid=static, object_names=["A"])
    choose(b)
    before = chosen()
    got = tool("select_fold_lines", group_uuid=static, object_name="A", angle=120.0)
    record("A_fold_lines_refusal_keeps_selection",
           got.get("status") == "error" and "SHELL" in got["message"] and chosen() == before and a.mode == "OBJECT",
           {"got": got, "before": before, "after": chosen()})

    must("add_stitch_line", object_name="B", edges=[[1, 4], [4, 7]], name="Hem")
    choose(a)
    before = chosen()
    cleaning = mod("mesh_ops.cleaning_ops")
    kept = cleaning.mesh_edit_refusal
    cleaning.mesh_edit_refusal = lambda: "a job runs"
    try:
        got = tool("select_stitch_line", object_name="B", line="Hem")
    finally:
        cleaning.mesh_edit_refusal = kept
    record("B_stitch_line_refusal_keeps_selection",
           got.get("status") == "error" and chosen() == before and b.mode == "OBJECT",
           {"got": got, "before": before, "after": chosen()})

    stepped = mod("core.stepped")
    com = mod("core.client").communicator
    held = "A button is at work"
    kept = stepped.refusal
    stepped.refusal = lambda: held
    try:
        idle = tool("disconnect")
        com.is_connecting = lambda: True
        try:
            attempting = tool("disconnect")
        finally:
            del com.is_connecting
    finally:
        stepped.refusal = kept
    record("C_disconnect_cancels_under_a_button_run",
           held in idle.get("message", "") and attempting.get("status") == "success",
           {"idle": idle, "attempting": attempting})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
