# File: scenarios/bl_hidden_collider_moves.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A collider kept out of sight (Disable in Viewports, or in a collection the
# view layer excludes) still collides, and its animation still plays in a
# render. Blender does not evaluate such an object, so the encoder sent it
# frozen, without a word.
#
#   A_disabled_collider_moves: keyed and parented colliders disabled in
#      viewports ship their motion.
#   B_excluded_collider_moves: the same in an excluded collection.
#   C_state_put_back: disable flags, collections and the frame are as before.
#   E_keyed_disable_moves: a collider whose Disable in Viewports is keyframed
#      to turn on partway ships its whole motion.
#   F_capture_refusal_names_exclusion: a capture of a collider in an excluded
#      collection says so, and one disabled in viewports keeps its message.
#   D_fetched_stays_on_its_path: after a Fetch All with the collection still
#      excluded, the collider shown again follows its animation. Frames written
#      against its stale matrix put it at twice the travel.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import importlib
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    LOCAL_PATH = "<<LOCAL_PATH>>"
    SERVER_PORT = <<SERVER_PORT>>
    mesh_enc = importlib.import_module(pkg + ".core.encoder.mesh")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    dh.configure_state(project_name="hidden_collider_moves", frame_count=10)

    def cube(name, x):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0, 0))
        bpy.context.object.name = name
        return bpy.context.object

    def key_rise(obj):
        obj.keyframe_insert("location", frame=1)
        obj.location.z = 5.0
        obj.keyframe_insert("location", frame=10)

    keyed = cube("Keyed", 0)
    key_rise(keyed)
    carrier = cube("Carrier", 3)
    carried = cube("Carried", 3)
    carried.location = (0, 0, 0)
    carried.parent = carrier
    key_rise(carrier)

    colliders = dh.api.solver.create_group("Colliders", "STATIC")
    colliders.add(keyed.name, carried.name)
    box = bpy.data.collections.new("Proxies")
    scene.collection.children.link(box)
    for obj in (keyed, carrier, carried):
        for held in list(obj.users_collection):
            held.objects.unlink(obj)
        box.objects.link(obj)

    def rise():
        scene.frame_set(1)
        scene.frame_set(5)
        tree = mesh_enc._build_obj_data(bpy.context, persist_topology_hash=False)
        out = {}
        for entry in tree:
            for o in entry["object"]:
                motion = o.get("transform_animation")
                # Solver axes are Y up.
                out[o["name"]] = (None if motion is None
                                  else round(motion["translation"][-1][1], 3))
        return out

    scene.frame_set(1)
    for obj in (keyed, carrier, carried):
        obj.hide_viewport = True
    disabled = rise()
    flags = [o.hide_viewport for o in (keyed, carrier, carried)]
    dh.record("A_disabled_collider_moves",
              disabled == {"Keyed": 5.0, "Carried": 5.0}, disabled)

    for obj in (keyed, carrier, carried):
        obj.hide_viewport = False
    layer = bpy.context.view_layer.layer_collection.children["Proxies"]
    scene.frame_set(1)
    layer.exclude = True
    excluded = rise()
    dh.record("B_excluded_collider_moves",
              excluded == {"Keyed": 5.0, "Carried": 5.0}, excluded)

    state = {"flags": flags, "excluded": layer.exclude,
             "master": [o.name for o in scene.collection.objects],
             "frame": scene.frame_current}
    dh.record("C_state_put_back",
              flags == [True, True, True] and layer.exclude
              and not state["master"] and state["frame"] == 5, state)


    deform = importlib.import_module(pkg + ".ui.dynamics.static_deform_ops")
    def refusal(obj):
        return deform.unevaluated_refusal(
            obj, bpy.context.evaluated_depsgraph_get(), 1)
    refused = refusal(keyed)
    layer.exclude = False
    keyed.hide_viewport = True
    off = refusal(keyed)
    keyed.hide_viewport = False
    layer.exclude = True
    dh.record("F_capture_refusal_names_exclusion",
              "excluded" in refused and "disabled in viewports" in off,
              {"excluded": refused, "disabled": off})

    blinking = keyed.copy()
    blinking.data = keyed.data.copy()
    blinking.name = "Blinking"
    scene.collection.objects.link(blinking)
    blinking.location.x = 30.0
    blinking.animation_data_clear()
    for frame, z in ((1, 0.0), (9, 5.0)):
        blinking.location.z = z
        blinking.keyframe_insert("location", frame=frame)
    for frame, hidden in ((1, False), (4, True)):
        blinking.hide_viewport = hidden
        blinking.keyframe_insert("hide_viewport", frame=frame)
    scene.frame_set(1)
    colliders.add(blinking.name)
    scene.frame_set(5)
    zs = None
    for grp in mesh_enc._build_obj_data(bpy.context, persist_topology_hash=False):
        for info in grp["object"]:
            if info["name"] == "Blinking":
                anim = info.get("transform_animation")
                zs = anim and [round(float(m[1]), 3) for m in anim["translation"]]
    dh.record("E_keyed_disable_moves", bool(zs) and max(zs) - min(zs) > 4.0,
              {"solver_y": zs, "disabled_after": blinking.hide_viewport})
    colliders.remove(blinking.name)
    bpy.data.objects.remove(blinking)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3,
                                    size=1.0, location=(20, 0, 0))
    sheet = bpy.context.object
    dh.api.solver.create_group("Cloth", "SHELL").add(sheet.name)
    scene.frame_set(1)
    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name="hidden_collider_moves")
    dh.build_and_wait(data_bytes, param_bytes, message="hidden:build")
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=9, timeout=20.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    layer.exclude = False
    scene.frame_set(9)
    evaluated = keyed.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    shown = sum((evaluated.matrix_world @ v.co).z for v in mesh.vertices) / len(mesh.vertices)
    evaluated.to_mesh_clear()
    wanted = evaluated.matrix_world.translation.z
    dh.record("D_fetched_stays_on_its_path", abs(shown - wanted) < 0.05,
              {"shown": shown, "animation": wanted})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
