# File: scenarios/bl_nodes_scene_revert.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A scene setting an Apply wrote goes back to what it was once the graph leaves
# it out: an unset value, a removed Scene Settings node, a removed Dynamic
# Parameter. A value the graph did not write, or one changed since, stays.
#
#   A. unset_wind_stops: a wind unset on the node is gone, check lists it first.
#   B. hand_value_stays: a value changed since keeps it, and Apply says so.
#   C. node_removed: without the node, the scene is as before it.
#   D. dynamic_wind_stops: the wind of a removed Dynamic Parameter is gone.
#   E. undo_and_reopen: undo gives the record back, and a saved file reverts.
#   F. old_file_reverts_nothing: a record saved without what was replaced
#      gives back nothing and refuses nothing.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_unset_wind_stops", "B_hand_value_stays", "C_node_removed",
           "D_dynamic_wind_stops", "E_undo_and_reopen", "F_old_file_reverts_nothing")

_DRIVER_BODY = r"""
try:
    import json, os

    sheets(1)

    def held(*names):
        have = must("get_scene_parameters")["parameters"]
        return [round(have[n], 4) if isinstance(have[n], float) else have[n] for n in names]

    def said(reply):
        return " | ".join(w["message"] for w in reply["warnings"])

    def edit(*edits):
        must("edit_node_graph", name="G", edits=list(edits))

    def apply():
        return must("apply_node_graph", name="G")

    NAMES = ("wind_strength", "vertex_air_damp", "frame_count", "air_friction")
    must("set_scene_parameters", air_friction=0.4, wind_direction=[1.0, 0.0, 0.0])
    before = held(*NAMES)
    wind = {"wind_strength": 3.0, "vertex_air_damp": 0.1, "frame_count": 30}
    must("create_node_graph", name="G", graph={"nodes": [
        {"id": "Sheet", "type": "objects", "values": {"names": "Cloth0"}},
        {"id": "Fabric", "type": "material"},
        {"id": "Cloth", "type": "group"},
        {"id": "Set", "type": "scene_settings", "values": wind},
        {"id": "Setup", "type": "output"}],
        "links": [["Sheet.objects", "Cloth.objects"], ["Fabric.material", "Cloth.material"],
                  ["Cloth.group", "Setup.groups"], ["Set.scene", "Setup.scene"]]})
    apply()
    edit({"op": "set", "id": "Set", "values": {"wind_strength": None}})
    listed = [c["change"] for c in must("check_node_graph", name="G")["changes"]]
    apply()
    record("A_unset_wind_stops",
           listed == ["restore scene settings: wind_strength 3 to %g" % before[0]]
           and held(*NAMES) == [before[0], 0.1, 30, 0.4] and apply()["change_count"] == 0,
           {"listed": listed, "held": held(*NAMES)})

    edit({"op": "set", "id": "Set", "values": {"wind_strength": 3.0}})
    apply()
    must("set_scene_parameters", wind_strength=7.0)
    edit({"op": "set", "id": "Set", "values": {"wind_strength": None}})
    reply = apply()
    record("B_hand_value_stays",
           held("wind_strength") == [7.0] and "wind_strength was changed" in said(reply)
           and not said(apply()), {"said": said(reply), "held": held("wind_strength")})

    edit({"op": "remove", "id": "Set"})
    apply()
    record("C_node_removed", held(*NAMES) == [7.0, before[1], before[2], 0.4],
           {"held": held(*NAMES), "before": before})

    must("set_scene_parameters", wind_strength=0.0)
    edit({"op": "add", "node": {"id": "Track", "type": "keyframes",
                                "values": {"keys": "1: 4.0, 20: 5.0"}}},
         {"op": "add", "node": {"id": "Gust", "type": "dynamic_parameter",
                                "props": {"param_type": "WIND"}, "values": {"wind_direction": [0.0, 1.0, 0.0]}}},
         {"op": "link", "from": "Track.value", "to": "Gust.wind_strength"},
         {"op": "link", "from": "Gust.scene", "to": "Setup.scene"})
    apply()
    blowing = held("wind_strength", "wind_direction")
    edit({"op": "remove", "id": "Gust"})
    apply()
    keys = must("list_scene_keyframes")
    record("D_dynamic_wind_stops",
           blowing[0] == 4.0 and held("wind_strength", "wind_direction") == [0.0, [1.0, 0.0, 0.0]]
           and keys["keyframes"] == {},
           {"blowing": blowing, "held": held("wind_strength", "wind_direction"), "keys": keys})

    edit({"op": "add", "node": {"id": "Set2", "type": "scene_settings", "values": {"vertex_air_damp": 0.2}}},
         {"op": "link", "from": "Set2.scene", "to": "Setup.scene"})
    apply()
    edit({"op": "remove", "id": "Set2"})
    apply()
    gone = held("vertex_air_damp")
    with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
        bpy.ops.ed.undo()
    back = held("vertex_air_damp")
    path = os.path.join(PROBE_DIR, "nodes_scene_revert.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    apply()
    record("E_undo_and_reopen",
           gone == [before[1]] and back == [0.2] and held("vertex_air_damp") == [before[1]],
           {"gone": gone, "back": back, "held": held("vertex_air_damp")})

    # As the code before wrote it: the record of an Apply held no "value" entry.
    edit({"op": "add", "node": {"id": "Old", "type": "scene_settings", "values": {"vertex_air_damp": 0.25}}},
         {"op": "link", "from": "Old.scene", "to": "Setup.scene"})
    apply()
    store = mod("nodes.tree").scene_nodes()
    old = json.loads(store.record)
    old["scene"] = {k: v for k, v in old["scene"].items() if not k.startswith("value ")}
    store.record = json.dumps(old)
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    edit({"op": "remove", "id": "Old"})
    reply = apply()
    record("F_old_file_reverts_nothing",
           reply["change_count"] == 0 and "vertex_air_damp" not in said(reply) and held("vertex_air_damp") == [0.25],
           {"reply": reply["changes"], "said": said(reply), "held": held("vertex_air_damp")})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
