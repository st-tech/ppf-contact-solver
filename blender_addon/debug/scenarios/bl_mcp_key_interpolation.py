# File: scenarios/bl_mcp_key_interpolation.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A keyframe's interpolation over MCP, as the Graph Editor sets it.
#
# The Dynamic Parameters page tells an artist to select a key in the Graph
# Editor or the Dope Sheet, press T and choose Constant, for a value that
# steps rather than ramps. set_scene_keyframe and set_group_material_keyframe
# inserted the key and gave no way to choose its interpolation, so a client
# could not author a step except by editing the F-curve through a script.
# Both now take the interpolation Blender's menu offers, and the key lists
# report it.
#
#   A. scene_key_takes_each_interpolation -- every interpolation of the menu
#      lands on the key (read off the F-curve), a replaced key takes the new
#      one, and a key left without one keeps what Blender gave it.
#   B. constant_gravity_steps -- gravity keyed CONSTANT at 60 holds its value
#      until the key at 90: the curve evaluates to the held value at 75.
#   C. material_key_takes_interpolation -- a slider's key lands as asked and
#      list_group_material_keyframes reports it.
#   D. wind_judged_with_the_interpolation -- a wind direction key whose
#      curve passes through zero is refused with a LINEAR key before it and
#      accepted with a CONSTANT one, and a refused call leaves the key as it
#      was.
#   E. bad_interpolation_refused -- an unknown name is refused, nothing
#      written.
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
    state = models.get_addon_data(scene).state

    def curves(suffix):
        return [fc for fc in utils.get_id_fcurves(scene)
                if fc.data_path.endswith(suffix)]

    def interps(suffix):
        # {frame: {interpolations of its points}} read off Blender's curves.
        out = {}
        for fc in curves(suffix):
            for kp in fc.keyframe_points:
                out.setdefault(kp.co[0], set()).add(kp.interpolation)
        return out

    def show(table):
        return {str(k): sorted(v) for k, v in table.items()}

    # Blender's own menu of interpolation modes.
    menu = [item.identifier for item in
            bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items]
    assert len(menu) >= 13 and "CONSTANT" in menu and "LINEAR" in menu, menu

    # A: the whole menu on a scalar, a replaced key, and no argument.
    rows = {}
    good = True
    for frame, kind in enumerate(menu, start=1):
        reply = call("set_scene_keyframe", {
            "setting": "air_density", "frame": frame, "value": 0.002,
            "interpolation": kind.lower()})
        seen = interps(".air_density").get(float(frame))
        rows[kind] = [ok(reply), sorted(seen or [])]
        good = good and ok(reply) and seen == {kind}
    again = call("set_scene_keyframe", {
        "setting": "air_density", "frame": 1, "value": 0.003,
        "interpolation": "BEZIER"})
    replaced = interps(".air_density").get(1.0)
    plain = call("set_scene_keyframe", {
        "setting": "air_density", "frame": 20, "value": 0.004})
    listed = call("list_scene_keyframes")["keyframes"].get("air_density", [])
    reported = {k["frame"]: k["interpolation"] for k in listed}
    ml_ok = (reported.get(1.0) == "BEZIER" and reported.get(2.0) == "LINEAR"
             and reported.get(20.0) == next(iter(interps(".air_density")[20.0])))
    mcp_check(result, "A_scene_key_takes_each_interpolation",
                 good and ok(again) and replaced == {"BEZIER"} and ok(plain) and ml_ok,
                 {"rows": rows, "replaced": sorted(replaced or []),
                  "reported": reported})

    # B: gravity steps.
    call("set_scene_keyframe", {"setting": "gravity", "frame": 60,
                                "vector": [0.0, 0.0, -9.8],
                                "interpolation": "CONSTANT"})
    call("set_scene_keyframe", {"setting": "gravity", "frame": 90,
                                "vector": [0.0, 0.0, 9.8]})
    z = [fc for fc in curves(".gravity_3d") if fc.array_index == 2][0]
    mid = z.evaluate(75)
    all_three = all(v == {"CONSTANT"} for f, v in interps(".gravity_3d").items()
                    if f == 60.0)
    mcp_check(result, "B_constant_gravity_steps",
                 abs(mid + 9.8) < 1e-5 and abs(z.evaluate(90) - 9.8) < 1e-5
                 and all_three,
                 {"at_75": mid, "at_90": z.evaluate(90), "keys": show(interps(".gravity_3d"))})

    # C: a material slider.
    mesh = bpy.data.meshes.new("KeyPlane")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("KeyPlane", mesh)
    scene.collection.objects.link(obj)
    gu = call("create_group", {"name": "cloth", "type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": gu, "object_names": ["KeyPlane"]})
    k1 = call("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 5, "value": 0.2,
        "interpolation": "CONSTANT"})
    k2 = call("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 9, "value": 0.6})
    lst = call("list_group_material_keyframes", {"group_uuid": gu})
    rep = {k["frame"]: k["interpolation"] for k in lst["keyframes"].get("friction", [])}
    fr = curves(".friction")[0]
    mcp_check(result, "C_material_key_takes_interpolation",
                 ok(k1) and ok(k2) and rep.get(5.0) == "CONSTANT"
                 and interps(".friction").get(5.0) == {"CONSTANT"}
                 and abs(fr.evaluate(7) - 0.2) < 1e-5,
                 {"replies": [k1, k2], "reported": rep, "at_7": fr.evaluate(7)})

    # D: the wind judged with the key's interpolation.
    call("set_scene_parameters", {"wind_strength": 1.0, "wind_direction": [1.0, 0.0, 0.0]})
    first = call("set_scene_keyframe", {
        "setting": "wind_direction", "frame": 10, "vector": [1.0, 0.0, 0.0],
        "interpolation": "LINEAR"})
    through_zero = call("set_scene_keyframe", {
        "setting": "wind_direction", "frame": 20, "vector": [-1.0, 0.0, 0.0]})
    left = (interps(".wind_direction").get(20.0), sorted(interps(".wind_direction")))
    stepped = call("set_scene_keyframe", {
        "setting": "wind_direction", "frame": 10, "vector": [1.0, 0.0, 0.0],
        "interpolation": "CONSTANT"})
    accepted = call("set_scene_keyframe", {
        "setting": "wind_direction", "frame": 20, "vector": [-1.0, 0.0, 0.0]})
    back = call("set_scene_keyframe", {
        "setting": "wind_direction", "frame": 10, "vector": [1.0, 0.0, 0.0],
        "interpolation": "LINEAR"})
    kept = interps(".wind_direction").get(10.0)
    mcp_check(result, "D_wind_judged_with_the_interpolation",
                 ok(first) and not ok(through_zero) and left == (None, [10.0])
                 and ok(stepped) and ok(accepted) and not ok(back)
                 and kept == {"CONSTANT"},
                 {"replies": [first, through_zero, stepped, accepted, back],
                  "left": [sorted(left[0] or []), left[1]],
                  "kept": sorted(kept or [])})

    # E: an unknown name.
    before = interps(".step_size")
    bad = call("set_scene_keyframe", {
        "setting": "step_size", "frame": 3, "value": 0.002, "interpolation": "WOBBLE"})
    bad_mat = call("set_group_material_keyframe", {
        "group_uuid": gu, "property_name": "friction", "frame": 12, "value": 0.1,
        "interpolation": "WOBBLE"})
    mcp_check(result, "E_bad_interpolation_refused",
                 not ok(bad) and not ok(bad_mat) and interps(".step_size") == before
                 and 12.0 not in interps(".friction"),
                 {"replies": [bad, bad_mat]})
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
