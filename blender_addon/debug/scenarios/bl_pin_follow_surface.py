# File: scenarios/bl_pin_follow_surface.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A cloth strip around a bending tube, its top row pinned with Follow Surface.
#
#   A. needs_the_capture: a tube that deforms and has no capture is refused.
#   B. solved_pins_keep_to_the_skin: in the solved result every pinned vertex
#      keeps its distance to the captured skin on every frame, and starts where
#      the cloth starts.
#   C. same_after_save_and_load: the parameters encode to the same bytes, and
#      a second solve keeps to the skin as well.
#   D. rename_undo_and_stop: a renamed tube is still followed, undo takes the
#      choice back, and stopping gives the pin the settings it had.
#   E. follows_the_new_motion: the pin's motion changes with the capture.
#   F. a_keyed_collider_needs_no_capture: a tube moved by its own keyframes
#      carries the pin exactly.
#   G. refuses_what_cannot_work: by the tool, or at Transfer.
#   H. a_plain_pin_leaves_the_skin: without the feature the check of B fails.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_needs_the_capture",
    "B_solved_pins_keep_to_the_skin",
    "C_same_after_save_and_load",
    "D_rename_undo_and_stop",
    "E_follows_the_new_motion",
    "F_a_keyed_collider_needs_no_capture",
    "G_refuses_what_cannot_work",
    "H_a_plain_pin_leaves_the_skin",
)

_DRIVER_BODY = r"""
import importlib
import math
import traceback

import numpy as np
from mathutils.bvhtree import BVHTree

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
FRAMES = 8
SIDES = 24


def mod(name):
    return importlib.import_module(pkg + "." + name)


def tube(name, radius, low, high, rings, sides=SIDES):
    verts = [(radius * math.cos(2 * math.pi * j / sides), radius * math.sin(2 * math.pi * j / sides),
              low + (high - low) * i / (rings - 1)) for i in range(rings) for j in range(sides)]
    faces = [(i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j)
             for i in range(rings - 1) for j in range(sides)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def bend(obj, degrees):
    # Bends the tube along its length, a different pose at every frame.
    modifier = obj.modifiers.get("Bend") or obj.modifiers.new("Bend", "SIMPLE_DEFORM")
    modifier.deform_method = "BEND"
    modifier.deform_axis = "X"
    modifier.angle = 0.0
    modifier.keyframe_insert("angle", frame=1)
    modifier.angle = math.radians(degrees)
    modifier.keyframe_insert("angle", frame=FRAMES)


def refusal(call):
    try:
        call()
    except Exception as exc:
        return str(exc)
    return ""


def step(name, **args):
    # Opening a file leaves this script without a window, which undo needs.
    with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
        getattr(bpy.ops.ed, name)(**args)


def pin_item():
    return dh.groups.get_addon_data(bpy.context.scene).object_group_0.pin_vertex_groups[0]


def pin_config():
    # What Transfer sends for the band's pin: {vertex: settings}.
    root = dh.groups.get_addon_data(bpy.context.scene)
    return mod("core.encoder.pin")._encode_pin_config(
        bpy.context, [root.object_group_0], root.state)[pin_item().object_uuid]


def track():
    # The motion sent for the pinned vertices, or a standstill where none is.
    config = pin_config()
    still = {"position": np.zeros((FRAMES, 3))}
    return np.stack([config[v].get("pin_anim", {v: still})[v]["position"] for v in range(SIDES)], axis=1)


def distances(points, skin, faces):
    # points (frames, n, 3) to the skin (frames, v, 3), frame by frame.
    out = []
    for p, pose in zip(points, skin):
        tree = BVHTree.FromPolygons(pose.tolist(), faces)
        out.append([tree.find_nearest(q)[3] for q in p.tolist()])
    return np.array(out)


def solved(message):
    # The pinned row in the fetched result, in the solver's axes.
    data, param = dh.encode_payload()
    dh.build_and_wait(data, param, message=message)
    dh.run_and_wait(timeout=90.0)
    dh.fetch_and_drain()
    rows = dh.read_pc2(dh.find_pc2_for(bpy.data.objects["Band"]))[:, :SIDES]
    return np.stack([rows[..., 0], rows[..., 2], -rows[..., 1]], axis=2)


def skin_and_faces(obj):
    return mod("core.pc2").get_static_deform_cache(obj), [tuple(p.vertices) for p in obj.data.polygons]


def keeps(points, skin, faces):
    # Whether each point keeps its distance to the skin, and by how much not.
    n = min(len(points), len(skin))
    d = distances(points[:n], skin[:n], faces)
    drift = float(np.abs(d - d[0]).max())
    return n >= FRAMES and drift < 5e-4, {"frames": n, "drift": drift, "start": float(d[0].mean())}


try:
    dh = DriverHelpers(pkg, result)
    api = mod("ops.api").solver
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    body = tube("Figure", 0.1, 0.0, 1.0, 21)
    band = tube("Band", 0.106, 0.48, 0.60, 4)
    band.vertex_groups.new(name="Top").add(list(range(SIDES)), 1.0, "REPLACE")
    band.modifiers.new("Artist", "SUBSURF").levels = 1
    bend(body, 70.0)
    dh.save_blend(PROBE_DIR, "pin_follow_surface.blend")
    dh.configure_state(project_name="pin_follow_surface", frame_count=FRAMES, frame_rate=24, step_size=0.01)
    cloth = api.create_group("Cloth", "SHELL")
    cloth.add("Band")
    pin = cloth.create_pin("Band", "Top")
    not_yet = refusal(lambda: pin.follow_surface("Figure"))
    figure = api.create_group("Figure", "STATIC")
    figure.add("Figure")

    # -- A ------------------------------------------------------------------
    pin.follow_surface("Figure")
    before = refusal(lambda: dh.encode_payload())
    direct = refusal(pin_config)
    note = [n[2].get("reason", "") for n in mod("ui.dynamics.status_notes").pin_notes(
        dh.groups.get_addon_data(bpy.context.scene).object_group_0, 0, pin_item())]
    api.recapture_all_deformations(wait=True)
    dh.record("A_needs_the_capture",
              "Capture Deformation" in before and "Capture Deformation" in direct
              and any("Capture Deformation" in n for n in note) and refusal(pin_config) == "",
              {"transfer": before, "pin": direct, "note": note})

    # -- B ------------------------------------------------------------------
    skin, faces = skin_and_faces(body)
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="pin_follow_surface")
    points = solved("follow")
    ok, details = keeps(points, skin, faces)
    rest = np.array([v.co[:] for v in band.data.vertices][:SIDES])
    rest = np.column_stack([rest[:, 0], rest[:, 2], -rest[:, 1]])
    details["start_error"] = float(np.abs(points[0] - rest).max())
    details["travel"] = float(np.linalg.norm(points[-1] - points[0], axis=1).max())
    dh.record("B_solved_pins_keep_to_the_skin",
              ok and details["start_error"] < 1e-5 and details["travel"] > 0.05
              and [m.name for m in band.modifiers if m.type == "SUBSURF"] == ["Artist"], details)

    # -- C ------------------------------------------------------------------
    first, sent = track(), dh.encoder_param.encode_param(bpy.context)
    bpy.ops.wm.save_mainfile()
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    body, band = bpy.data.objects["Figure"], bpy.data.objects["Band"]
    same = dh.encoder_param.encode_param(bpy.context) == sent
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="pin_follow_surface")
    ok, details = keeps(solved("after load"), *skin_and_faces(body))
    dh.record("C_same_after_save_and_load",
              ok and same and pin_item().follow_surface == "Figure" and bool(np.array_equal(track(), first)),
              {**details, "same_bytes": same, "follows": pin_item().follow_surface})

    # -- D ------------------------------------------------------------------
    body.name = "Mannequin"
    renamed = (pin_item().follow_surface, bool(np.array_equal(track(), first)))
    func = mod("mcp.decorators").get_handler_registry()["list_pins"]["func"]
    listed = mod("mcp.undo_steps").run_recorded(
        "list_pins", func, {"group_uuid": cloth.uuid})["pins"][0]["follow_surface"]
    body.name = "Figure"
    pin.pull(2.0)
    held = {v: {k: x for k, x in c.items() if k not in ("pin_anim", "embedded_move_index")}
            for v, c in pin_config().items()}
    pin.stop_following()
    stopped = pin_config()
    step("undo_push", message="before")
    pin.follow_surface("Figure")
    step("undo_push", message="follow")
    on = pin_item().follow_surface
    step("undo")
    off = pin_item().follow_surface
    step("redo")
    again = pin_item().follow_surface
    pin_item().use_pull = False
    body, band = bpy.data.objects["Figure"], bpy.data.objects["Band"]
    dh.record("D_rename_undo_and_stop",
              renamed == ("Mannequin", True) and listed == "Mannequin" and stopped == held
              and (on, off, again) == ("Figure", "", "Figure"),
              {"renamed": list(renamed), "listed": listed, "stopped": stopped == held, "undo": [on, off, again]})

    # -- E ------------------------------------------------------------------
    bend(body, 20.0)
    api.recapture_all_deformations(wait=True)
    less = track()
    ok, details = keeps(less, *skin_and_faces(body))
    details["change"] = float(np.abs(less - first).max())
    dh.record("E_follows_the_new_motion",
              ok and details["change"] > 0.05 and bool(np.array_equal(less[0], first[0])), details)

    # -- F ------------------------------------------------------------------
    api.clear_all_deformations()
    body.modifiers.remove(body.modifiers["Bend"])
    body.animation_data_clear()
    still = [k for k in ("pin_anim", "embedded_move_index") if k in pin_config().get(0, {})]
    body.rotation_mode = "XYZ"
    for frame, turn, place in ((1, 0.0, 0.0), (FRAMES, 1.1, 0.4)):
        body.rotation_euler = (0.3 * turn, turn, 0.5 * turn)
        body.location = (place, 0.0, 0.5 * place)
        body.keyframe_insert("rotation_euler", frame=frame)
        body.keyframe_insert("location", frame=frame)
    moved = track()
    bpy.context.scene.frame_set(FRAMES)
    world = np.array(body.matrix_world)
    bpy.context.scene.frame_set(1)
    want = np.array([v.co[:] for v in band.data.vertices][:SIDES]) @ world[:3, :3].T + world[:3, 3]
    want = np.column_stack([want[:, 0], want[:, 2], -want[:, 1]])
    error = float(np.abs(moved[FRAMES - 1] - want).max())
    dh.record("F_a_keyed_collider_needs_no_capture", error < 1e-6 and not still, {"error": error, "still": still})

    # -- G ------------------------------------------------------------------
    item = pin_item()
    said = {
        "not_static": not_yet,
        "unknown": refusal(lambda: pin.follow_surface("Nobody")),
        "itself": refusal(lambda: pin.follow_surface("Band")),
        "operation": refusal(lambda: pin.spin()),
        "animation": refusal(lambda: pin.set_animation([[v.co[:] for v in band.data.vertices]] * 3)),
    }
    kept = item.follow_surface
    pin.stop_following()
    pin.move_by(delta=(0, 0, 1))
    said["has_operation"] = refusal(lambda: pin.follow_surface("Figure"))
    item.follow_surface = "Figure"  # As a script may write it, past the tool.
    said["both"] = refusal(pin_config)
    item.operations.clear()
    body.animation_data_clear()
    bend(body, 20.0)
    api.recapture_all_deformations(wait=True)
    body.data.vertices.add(1)
    said["mesh_changed"] = refusal(pin_config)
    assigned = dh.groups.get_addon_data(bpy.context.scene).object_group_1.assigned_objects[0]
    assigned.included = False
    said["not_included"] = refusal(pin_config)
    assigned.included = True
    bpy.data.objects.remove(body)
    said["deleted"] = refusal(pin_config)
    words = {"not_static": "Static group", "unknown": "Nobody", "itself": "Static group", "operation": "follows a surface",
             "animation": "follows a surface", "has_operation": "already moves", "both": "already moves",
             "mesh_changed": "changed since", "not_included": "Static group", "deleted": "'Figure'"}
    dh.record("G_refuses_what_cannot_work",
              kept == "Figure" and all(words[k] in said[k] for k in words), {**said, "kept": kept})

    # -- H ------------------------------------------------------------------
    ok, details = keeps(np.repeat(points[:1], len(skin), axis=0), skin, faces)
    dh.record("H_a_plain_pin_leaves_the_skin", not ok and details["drift"] > 0.02, details)
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return (dl.DRIVER_LIB + _DRIVER_BODY).replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX).replace(
        "<<SERVER_PORT>>", str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    out = r.report_named_checks(checks)
    if result.get("errors"):
        out["status"] = "fail"
        out.setdefault("violations", []).extend(result["errors"][:2])
    return out
