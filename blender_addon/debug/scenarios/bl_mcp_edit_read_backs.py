# File: scenarios/bl_mcp_edit_read_backs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Three things the panels show, read over MCP: the preset a group's values
# are those of, a mesh that is refined and not baked, and the objects edited
# since the last Transfer, which the Run button warns of.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_material_preset_reads_back",
    "B_a_refined_mesh_says_so",
    "C_edits_since_transfer_are_named",
)

_DRIVER_BODY = r"""
import numpy as np

PROJECT = "edit_read_backs"
FRAMES = 10
try:
    dh = DriverHelpers(pkg, result)
    sheets(1)
    sheet = bpy.data.objects["Cloth0"]
    dh.save_blend(PROBE_DIR, "edit_read_backs.blend")
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES)
    group = must("create_group", name="Cloth", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=group, object_names=["Cloth0"])

    def preset():
        return must("get_group_material_properties", group_uuid=group)["material_preset"]

    fresh = preset()
    name = must("list_material_presets", object_type="SHELL")["presets"][0]["name"]
    must("apply_material_preset", group_uuid=group, preset_name=name)
    applied = preset()
    must("set_group_material_properties", group_uuid=group, properties={"friction": 0.77})
    edited = preset()
    record("A_material_preset_reads_back", fresh is None and applied == name and edited == "Custom",
           {"fresh": fresh, "applied": applied, "wanted": name, "edited": edited})

    def refined():
        return must("get_group_objects", group_uuid=group)["objects"][0]["refined"]

    # A made-up animation, as only the refined mesh is of interest here.
    pc2 = mod("core.pc2")
    state = mod("models.groups").get_addon_data(bpy.context.scene).state
    x = np.empty(3 * len(sheet.data.vertices), dtype=np.float32)
    sheet.data.vertices.foreach_get("co", x)
    x = x.reshape(-1, 3)
    wave = np.zeros_like(x)
    wave[:, 2] = 0.05 * np.sin(9.0 * x[:, 0])
    path = pc2.get_pc2_path(pc2.object_pc2_key(sheet))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, [x + k * wave for k in range(FRAMES)])
    pc2.setup_mesh_cache_modifier(sheet, path)
    for k in range(FRAMES):
        state.add_fetched_frame(k)
    before = refined()
    must("refine_shells", object_names=["Cloth0"], max_increase=2.0)
    during = refined()
    must("restore_original_meshes")
    after = refined()
    record("B_a_refined_mesh_says_so", (before, during, after) == (False, True, False),
           {"before": before, "during": during, "after": after})

    bpy.context.scene.frame_set(1)

    def changed():
        return must("get_remote_status")["changed_since_transfer"]

    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name=PROJECT)
    bpy.ops.solver.transfer("EXEC_DEFAULT", at_once=True)
    waited = 0.0
    while waited < 60.0 and not bpy.ops.solver.run.poll():
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        time.sleep(0.1)
        waited += 0.1
    sent = changed()
    sheet.location.x += 0.5
    bpy.context.view_layer.update()
    moved = changed()
    sheet.location.x -= 0.5
    bpy.context.view_layer.update()
    back = changed()
    record("C_edits_since_transfer_are_named",
           bpy.ops.solver.run.poll() and sent == [] and moved == ["Cloth0"] and back == [],
           {"sent": sent, "moved": moved, "back": back, "run": bpy.ops.solver.run.poll(), "waited": waited})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=120.0)
