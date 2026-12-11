# File: scenarios/bl_mcp_force_field_object_named_script.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A force field object named "SCRIPT" against the script's own name.
#
# A force field source is named by a string, the object's name or "SCRIPT" for
# the script, and "SCRIPT" was always read as the script. The Force Fields
# box's group buttons drawn for an object named "SCRIPT" therefore narrowed
# the script instead of the object, and set_force_field_targets("SCRIPT")
# could mean either while reporting one.
#
#   A. mcp_refuses_the_ambiguous_name: set_force_field_targets("SCRIPT", ...)
#      is refused while a field object carries that name, and neither source
#      is narrowed.
#   B. object_button_narrows_the_object: the Choose Groups button drawn for
#      the object (is_script off) narrows the object and leaves the script
#      reaching every group.
#   C. script_button_narrows_the_script: the Add Group button drawn for the
#      script (is_script on) narrows the script, not the object.
#   D. renamed_object_frees_the_name: once the object is renamed, "SCRIPT"
#      over MCP is the script again and is accepted.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import bpy
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    models = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    targets = __import__(pkg + ".models.force_field_targets", fromlist=["SCRIPT"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def check(name, passed, details):
        result["checks"][name] = {"ok": bool(passed), "details": details}

    scene = bpy.context.scene
    state = models.get_addon_data(scene).state
    mesh = bpy.data.meshes.new("FFCloth")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                     [(0, 1, 2, 3)])
    cloth = bpy.data.objects.new("FFCloth", mesh)
    scene.collection.objects.link(cloth)
    bpy.ops.object.effector_add(type="FORCE")
    field = [o for o in scene.objects if o.field is not None
             and o.field.type == "FORCE"][-1]
    field.name = "SCRIPT"
    gu = tool("create_group", {"name": "cloth", "type": "SHELL"})["group_uuid"]
    tool("add_objects_to_group", {"group_uuid": gu, "object_names": ["FFCloth"]})
    tool("set_force_field_settings", {"new_script": True})

    def narrowed():
        return {
            "script": targets.target_group_uuids(state, targets.SCRIPT),
            "object": targets.target_group_uuids(state, field),
        }

    # A
    refused = tool("set_force_field_targets",
                   {"source": "SCRIPT", "group_uuids": [gu]})
    check("A_mcp_refuses_the_ambiguous_name",
          refused.get("status") == "error"
          and "rename the object" in str(refused.get("message"))
          and narrowed() == {"script": None, "object": None},
          {"reply": refused, "narrowed": narrowed()})

    # B: the buttons as the box draws them for each source.
    def press(op, **props):
        rna = op.get_rna_type().properties
        if "is_script" not in rna:
            props.pop("is_script", None)
        return op(**props)

    press(bpy.ops.scene.force_field_choose_groups, source="SCRIPT", is_script=False)
    after_b = narrowed()
    check("B_object_button_narrows_the_object",
          after_b["script"] is None and after_b["object"] == [],
          {"narrowed": after_b})

    # C
    state.force_field_script_all = False
    press(bpy.ops.scene.force_field_add_group, source="SCRIPT", is_script=True,
          group=gu)
    after_c = narrowed()
    check("C_script_button_narrows_the_script",
          after_c["script"] == [gu] and after_c["object"] == [],
          {"narrowed": after_c})

    # D
    field.name = "Push"
    accepted = tool("set_force_field_targets", {"source": "SCRIPT"})
    check("D_renamed_object_frees_the_name",
          accepted.get("status") != "error" and narrowed()["script"] is None,
          {"reply": accepted, "narrowed": narrowed()})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
