# File: scenarios/bl_mcp_key_easing.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A keyframe's easing over MCP, as the Graph Editor's Key > Easing sets it.
#
# A key whose interpolation is SINE, QUAD, BACK and the like draws its segment
# by the key's easing (ease in, ease out, both, or Blender's pick). The solve
# follows that curve every frame, and the Graph Editor lets an artist choose
# it, but set_scene_keyframe and set_group_material_keyframe took only the
# interpolation. Both take the easing now, and the key lists report it.
#
#   A. scene_key_takes_each_easing -- every easing of the menu lands on a SINE
#      key (read off the F-curve), the list reports it, and a key left without
#      one keeps Blender's own (AUTO).
#   B. easing_shapes_the_curve -- EASE_IN lies under the straight line between
#      the keys at the middle of the segment and EASE_OUT over it.
#   C. material_key_takes_easing -- a slider's key lands as asked and
#      list_group_material_keyframes reports it.
#   D. idle_easing_refused -- an easing with no interpolation, or with CONSTANT,
#      LINEAR or BEZIER (which ignore it), an unknown name and an empty one are
#      refused through both tools, and nothing is written.
#   E. wind_judged_with_the_easing -- a wind direction key whose curve passes
#      through zero on a sampled frame is refused with a SINE EASE_IN key
#      before it and accepted with EASE_IN_OUT, which crosses between samples;
#      the refused call leaves the keys as they were.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    models = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    ids = iter(range(1, 100000))

    def call(name, args=None):
        envelope, _ = mcp_call(pkg, url, "tools/call",
                               {"name": name, "arguments": args or {}},
                               request_id=next(ids), timeout=60.0)
        if "error" in envelope:
            return {"status": "error", "message": str(envelope["error"])}
        payload = mcp_tool_payload(envelope)
        if (envelope.get("result") or {}).get("isError") and payload.get("status") != "error":
            payload = {"status": "error", "message": str(payload)}
        return payload

    def ok(reply):
        return reply.get("status") != "error"

    scene = bpy.context.scene

    def curves(suffix):
        return [fc for fc in utils.get_id_fcurves(scene)
                if fc.data_path.endswith(suffix)]

    def eases(suffix):
        # {frame: {easings of its points}} read off Blender's curves.
        out = {}
        for fc in curves(suffix):
            for kp in fc.keyframe_points:
                out.setdefault(kp.co[0], set()).add(kp.easing)
        return out

    def snapshot(suffix):
        return sorted((fc.array_index, kp.co[0], kp.co[1], kp.interpolation, kp.easing)
                      for fc in curves(suffix) for kp in fc.keyframe_points)

    menu = [item.identifier for item in
            bpy.types.Keyframe.bl_rna.properties["easing"].enum_items]
    assert set(menu) == {"AUTO", "EASE_IN", "EASE_OUT", "EASE_IN_OUT"}, menu

    # A: each easing on a SINE key, a key without one, the list.
    rows = {}
    good = True
    for frame, kind in enumerate(menu, start=1):
        reply = call("set_scene_keyframe", {
            "setting": "air_density", "frame": frame, "value": 0.002,
            "interpolation": "SINE", "easing": kind.lower()})
        seen = eases(".air_density").get(float(frame))
        rows[kind] = [ok(reply), sorted(seen or [])]
        good = good and ok(reply) and seen == {kind}
    plain = call("set_scene_keyframe", {
        "setting": "air_density", "frame": 20, "value": 0.004,
        "interpolation": "SINE"})
    listed = call("list_scene_keyframes")["keyframes"].get("air_density", [])
    reported = {k["frame"]: k["easing"] for k in listed}
    ml_ok = (reported.get(2.0) == "EASE_IN" and reported.get(3.0) == "EASE_OUT"
             and reported.get(4.0) == "EASE_IN_OUT"
             and reported.get(20.0) == "AUTO")
    mcp_check(result, "A_scene_key_takes_each_easing",
              good and ok(plain) and eases(".air_density").get(20.0) == {"AUTO"}
              and ml_ok, {"rows": rows, "reported": reported})

    # B: the curve between two keys follows the easing.
    call("set_scene_keyframe", {"setting": "air_friction", "frame": 1,
                                "value": 0.0, "interpolation": "SINE",
                                "easing": "EASE_IN"})
    call("set_scene_keyframe", {"setting": "air_friction", "frame": 11,
                                "value": 0.1})
    fc_in = curves(".air_friction")[0]
    mid_in = fc_in.evaluate(6)
    call("set_scene_keyframe", {"setting": "air_friction", "frame": 1,
                                "value": 0.0, "interpolation": "SINE",
                                "easing": "EASE_OUT"})
    mid_out = curves(".air_friction")[0].evaluate(6)
    mcp_check(result, "B_easing_shapes_the_curve",
              mid_in < 0.05 - 1e-4 and mid_out > 0.05 + 1e-4,
              {"ease_in_mid": mid_in, "ease_out_mid": mid_out})

    # C: a material slider.
    mesh = bpy.data.meshes.new("KeyPlane")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("KeyPlane", mesh)
    scene.collection.objects.link(obj)
    gu = call("create_group", {"name": "cloth", "type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": gu, "object_names": ["KeyPlane"]})
    k1 = call("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 5, "value": 0.2,
        "interpolation": "QUAD", "easing": "EASE_OUT"})
    k2 = call("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 9, "value": 0.6})
    lst = call("list_group_material_keyframes", {"group_uuid": gu})
    rep = {k["frame"]: k["easing"] for k in lst["keyframes"].get("friction", [])}
    mcp_check(result, "C_material_key_takes_easing",
              ok(k1) and ok(k2) and rep.get(5.0) == "EASE_OUT"
              and eases(".friction").get(5.0) == {"EASE_OUT"},
              {"replies": [k1, k2], "reported": rep})

    # D: an easing nothing reads, an unknown one and an empty one.
    before_scene = snapshot(".step_size")
    before_mat = snapshot(".friction")
    refused = {}
    for label, args in (
        ("no_interpolation", {"easing": "EASE_IN"}),
        ("constant", {"interpolation": "CONSTANT", "easing": "EASE_IN"}),
        ("linear", {"interpolation": "LINEAR", "easing": "AUTO"}),
        ("bezier", {"interpolation": "BEZIER", "easing": "EASE_OUT"}),
        ("unknown", {"interpolation": "SINE", "easing": "WOBBLE"}),
        ("empty", {"interpolation": "SINE", "easing": ""}),
    ):
        scene_reply = call("set_scene_keyframe", dict(
            args, setting="step_size", frame=3, value=0.002))
        mat_reply = call("set_group_material_keyframe", dict(
            args, group_uuid=gu, property_name="friction", frame=12, value=0.1))
        refused[label] = [not ok(scene_reply), not ok(mat_reply)]
    mcp_check(result, "D_idle_easing_refused",
              all(all(v) for v in refused.values())
              and snapshot(".step_size") == before_scene
              and snapshot(".friction") == before_mat,
              {"refused": refused})

    # E: the wind judged with the key's easing. Keys at 10 and 19 with the
    # direction flipped: ease in crosses zero two thirds of the way, which is
    # frame 16, a frame Transfer samples; ease in-out crosses at 14.5, which
    # no sample reaches.
    call("set_scene_parameters", {"wind_strength": 1.0, "wind_direction": [1.0, 0.0, 0.0]})
    first = call("set_scene_keyframe", {
        "setting": "wind_direction", "frame": 10, "vector": [1.0, 0.0, 0.0],
        "interpolation": "SINE", "easing": "EASE_IN"})
    kept = snapshot(".wind_direction")
    through_zero = call("set_scene_keyframe", {
        "setting": "wind_direction", "frame": 19, "vector": [-1.0, 0.0, 0.0]})
    refused_left = snapshot(".wind_direction") == kept
    middle = call("set_scene_keyframe", {
        "setting": "wind_direction", "frame": 10, "vector": [1.0, 0.0, 0.0],
        "interpolation": "SINE", "easing": "EASE_IN_OUT"})
    between = call("set_scene_keyframe", {
        "setting": "wind_direction", "frame": 19, "vector": [-1.0, 0.0, 0.0]})
    mcp_check(result, "E_wind_judged_with_the_easing",
              ok(first) and not ok(through_zero) and refused_left
              and ok(middle) and ok(between),
              {"replies": [first, through_zero, middle, between],
               "refused_left_keys": refused_left})
    mcp_mod.stop_mcp_server()
except Exception as exc:
    import traceback
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport json\nimport bpy\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
