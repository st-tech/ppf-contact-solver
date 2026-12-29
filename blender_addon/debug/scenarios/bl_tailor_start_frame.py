# Start From This Frame: two small sheets cut from their UV maps and sewn into
# one hang from a corner; the next solve starts where the last frame left them.
# A box beside them rises during the solve and then stands.
#
#   A. refusals: a frame that is not solved, a piece without a Flat Pattern, one
#      that is plastic or bends back to its start, one that was not in the
#      solve, and one a pin moves are refused by name, and change nothing.
#   B. a_body_elsewhere: the box stands at the bottom again; the refusal says
#      so. Left where it ended, an early frame is refused with one that fits.
#      A captured body is judged by its capture, which is what the solve plays.
#   C. takes_the_solvers_points: one piece chosen takes the piece sewn to it
#      along. The start is the solver's frame, whose seam is a contact gap wide,
#      and not the fetched one, whose seam Post Snap closed for the eye.
#   D. the_cut_stays: the rest shape that is sent is the same as before.
#   E. no_jump: the second solve starts at that shape, moves less in its first
#      frame than the first solve did in its last, and the seam stays closed.
#   F. the_first_start_is_kept: starting again from the second solve keeps it,
#      and Back to the First Start puts every point there.
#   G. listed: the group listing and the Python call name the frame.
#   H. transfer_comes_next: the panel's next button is Transfer, and Run warns,
#      until the new start is sent.
#   I. quads_split_as_in_the_solve: Blender splits a quad that folds over along
#      its other diagonal; cloth started so keeps the triangles it was solved with.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
# The emulator has no cloth.
BACKENDS = ("real",)

_CHECKS = (
    "A_refusals",
    "B_a_body_elsewhere",
    "C_takes_the_solvers_points",
    "D_the_cut_stays",
    "E_no_jump",
    "F_the_first_start_is_kept",
    "G_listed",
    "H_transfer_comes_next",
    "I_quads_split_as_in_the_solve",
)

_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH, SERVER_PORT = "<<LOCAL_PATH>>", <<SERVER_PORT>>
NX, NZ, STEP, FRAMES, RISEN = 7, 9, 0.025, 40, 12
RIGHT, LEFT = [k * NX + NX - 1 for k in range(NZ)], [k * NX for k in range(NZ)]


def link(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def sheet(name, x0):
    obj = link(name, [(x0 + i * STEP, 0.0, -k * STEP) for k in range(NZ) for i in range(NX)],
               [(k*NX+i, k*NX+i+1, (k+1)*NX+i+1, (k+1)*NX+i) for k in range(NZ - 1) for i in range(NX - 1)])
    layer = obj.data.uv_layers.new(name="Cut")
    for loop in obj.data.loops:
        k, i = divmod(loop.vertex_index, NX)
        layer.uv[loop.index].vector = (i * STEP, -k * STEP)
    return obj


def points(obj):
    out = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


def gap(a, b):
    return float(np.linalg.norm(a[RIGHT] - b[LEFT], axis=1).max())


try:
    dh = DriverHelpers(pkg, result)
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    seam_ops = __import__(pkg + ".mesh_ops.seam_ops", fromlist=["add_seam"])
    ops = __import__(pkg + ".ui.dynamics.start_frame_ops", fromlist=["prepare"])
    listing = __import__(pkg + ".mcp.handlers.group", fromlist=["get_group_objects"])
    panel = __import__(pkg + ".ui.dynamics.tailor_panel", fromlist=["_solver_step"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["written_capture_record"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    a, b, late = sheet("Front", 0.0), sheet("Back", 0.20), sheet("Late", 1.0)
    # It is turned and moved: the shape is written in its own space.
    b.data.transform(__import__("mathutils").Matrix.Translation((-0.3, 0.0, 0.0)))
    b.location = (0.3, 0.0, 0.0)
    box = link("Box", [(x, y, z) for x in (0.5, 0.6) for y in (-0.05, 0.05) for z in (-0.3, -0.2)],
               [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
    box.keyframe_insert("location", frame=1)
    box.location.z = 0.1
    box.keyframe_insert("location", frame=RISEN)
    a.vertex_groups.new(name="top").add([0, 1], 1.0, "REPLACE")
    dh.save_blend(PROBE_DIR, "start_frame.blend")
    solver = dh.api.solver
    solver.clear()
    root = dh.configure_state(project_name="start_frame", frame_count=FRAMES, frame_rate=60, gravity=(0.0, 0.0, -9.8))
    root.state.air_density = 0.001
    root.state.disable_contact = False
    root.state.post_snap_exactly = True
    cloth, bodies = solver.create_group("Cloth", "SHELL"), solver.create_group("Bodies", "STATIC")
    bodies.add(box.name)
    for obj in (a, b):
        cloth.add(obj.name)
        solver.set_rest_shape_source(group_uuid=cloth.uuid, object_name=obj.name, source="UV_PATTERN", pattern_uv_map="Cut")
    pin = cloth.create_pin(a.name, "top")
    group = next(g for g in dh.groups.iterate_active_object_groups(scene) if g.name == "Cloth")
    row = {x.name: x for x in group.assigned_objects}
    seam_ops.add_seam(scene, a, RIGHT, b, LEFT)
    first = {o.name: points(o) for o in (a, b)}

    def solve(tag):
        scene.frame_set(1)
        data, param, _d, _h = encoder.prepare_upload(bpy.context)
        if tag == "first":
            dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
        dh.build_and_wait(data, param, tag, timeout=120.0)
        dh.run_and_wait(timeout=240.0)
        dh.force_frame_query(expected_frames=FRAMES - 1, timeout=15.0)
        dh.settle_idle(timeout=15.0)
        dh.fetch_and_drain()
        # World points: neither piece is turned, and "Back" stands at 0.3.
        return {o.name: dh.read_pc2(dh.find_pc2_for(o)) + np.array(o.location, dtype=np.float32) for o in (a, b)}

    def press(objects, frame):
        # The button, its timer ticks driven by hand.
        scene.frame_set(frame)
        op = dh.staged_stub(ops.OBJECT_OT_StartFromFrame)
        op.pieces, op.frame = ",".join(ops.get_object_uuid(o) for o in objects), ops._NOWHERE
        if op.execute(bpy.context) == {"RUNNING_MODAL"}:
            end = time.time() + 60.0
            while not op.is_complete():
                dh.facade.tick()
                time.sleep(0.02)
                if time.time() > end:
                    raise RuntimeError("the frame did not arrive in a minute")
            op.on_complete(bpy.context)
        return op.error()

    def rest():
        groups = DriverHelpers.decode_addon_blob(encoder.prepare_upload(bpy.context)[0])
        return {o["name"]: np.asarray(o["rest_vert"]).reshape(-1, 3) for g in groups if isinstance(g, dict)
                for o in g.get("object", []) if o.get("rest_vert") is not None}

    cut = rest()
    run = solve("first")
    end = FRAMES

    # ----- A: refusals --------------------------------------------
    said = {"unsolved": press([a], 1)}
    row["Back"].rest_shape_source = "INITIAL"
    said["no pattern"] = press([a], end)
    row["Back"].rest_shape_source = "UV_PATTERN"
    group.enable_plasticity = True
    said["plastic"] = press([a], end)
    group.enable_plasticity = False
    group.bend_rest_angle_source = "FROM_GEOMETRY"
    said["bent"] = press([a], end)
    group.bend_rest_angle_source = "FLAT"
    pin.move_by(delta=(0.0, 0.0, 0.1), frame_start=1, frame_end=5)
    said["pin"] = press([b], end)
    pin.clear_operations() if hasattr(pin, "clear_operations") else group.pin_vertex_groups[0].operations.clear()
    # The box is where it was at that frame from here on.
    box.animation_data_clear()
    box.location.z = 0.1
    cloth.add(late.name)
    solver.set_rest_shape_source(group_uuid=cloth.uuid, object_name=late.name, source="UV_PATTERN", pattern_uv_map="Cut")
    said["not in it"] = press([late], end)
    cloth.remove(late.name)
    words = {"unsolved": "Nothing is solved", "no pattern": "'Back' has no Flat Pattern", "plastic": "Turn off Plasticity", "bent": "Set Rest Angle",
             "pin": "A pin moves 'Front'", "not in it": "'Late' was not in this solve"}
    dh.record("A_refusals",
              all(words[k] in said[k] for k in words) and all((points(o) == first[o.name]).all() for o in (a, b)),
              {"said": said})

    # ----- B: a body that is not where it was ---------------------
    box.location.z = 0.0
    low = press([a], end)
    box.location.z = 0.1
    early = press([a], 4)
    # Its capture begins at the bottom, in the solver's space: x, z, -y.
    at = points(box) + np.array(box.location, dtype=np.float32) - (0.0, 0.0, 0.1)
    pc2.write_static_deform_pc2(box, np.repeat(np.stack([at[:, 0], at[:, 2], -at[:, 1]], axis=1)[None], 3, axis=0).astype("<f"),
                                pc2.written_capture_record(box))
    captured = press([a], end)
    pc2.remove_static_deform_pc2(box)
    fits = int(early.rsplit("Frame ", 1)[1].split()[0]) if "Frame " in early else None
    dh.record("B_a_body_elsewhere",
              "'Box'" in low and "'Box'" in captured and "'Box'" in early and fits is not None and RISEN - 1 <= fits <= RISEN + 1
              and all((points(o) == first[o.name]).all() for o in (a, b)),
              {"low": low, "captured": captured, "early": early, "risen at": RISEN})

    # ----- C, D: the start ----------------------------------------
    before = panel._solver_step(bpy.context)[0], root.state.validate_mesh_hash(bpy.context)
    fetched = {n: at[end - 1].copy() for n, at in run.items()}
    last_step = max(float(np.linalg.norm(at[end - 1] - at[end - 2], axis=1).max()) for at in run.values())
    wrong = press([a], end)
    begun = {o.name: points(o) + np.array(o.location, dtype=np.float32) for o in (a, b)}
    away = {n: float(np.linalg.norm(begun[n] - fetched[n], axis=1).max()) for n in begun}
    dh.record("C_takes_the_solvers_points",
              not wrong and gap(fetched["Front"], fetched["Back"]) < 1e-6 < 1e-4 < gap(begun["Front"], begun["Back"]) < 1e-3
              and max(away.values()) < 1e-3 and scene.frame_current == 1 and not dh.has_mesh_cache(a),
              {"said": wrong, "gap fetched": gap(fetched["Front"], fetched["Back"]), "gap at the start": gap(begun["Front"], begun["Back"]),
               "off the fetched frame": away, "frame": scene.frame_current})
    again = rest()
    dh.record("D_the_cut_stays",
              set(again) == {"Front", "Back"} and all((again[n] == cut[n]).all() for n in cut),
              {n: float(np.abs(again[n] - cut[n]).max()) for n in cut if n in again})

    # ----- H: what is offered next --------------------------------
    after = panel._solver_step(bpy.context)[0], root.state.validate_mesh_hash(bpy.context)
    # ----- E: the second solve ------------------------------------
    root.state.post_snap_exactly = False
    second = solve("second")
    # What the Transfer button does when its upload is accepted.
    root.state.commit_transfer(root.state.pending_transfer_stamp())
    sent = root.state.validate_mesh_hash(bpy.context)
    dh.record("H_transfer_comes_next",
              before[0] != "solver.transfer" and after[0] == "solver.transfer" and not before[1] and "new start" in after[1] and not sent,
              {"before": before, "after": after, "once sent": sent})
    at_once = {n: float(np.linalg.norm(at[0] - begun[n], axis=1).max()) for n, at in second.items()}
    step = max(float(np.linalg.norm(at[1] - at[0], axis=1).max()) for at in second.values())
    widest = max(gap(second["Front"][k], second["Back"][k]) for k in range(FRAMES))
    dh.record("E_no_jump",
              max(at_once.values()) < 1e-6 and step < last_step and widest < 1e-3,
              {"start off by": at_once, "first step": step, "last step before": last_step, "widest seam": widest})

    # ----- F, G: the first start ----------------------------------
    handler = getattr(listing.get_group_objects, "__wrapped__", listing.get_group_objects)
    listed = {o["name"]: o["start_frame"] for o in handler(group_uuid=cloth.uuid)["objects"]}
    called = solver.list_started_pieces()
    wrong = press([b], 20)
    moved = max(float(np.linalg.norm(points(o) + np.array(o.location, dtype=np.float32) - begun[o.name], axis=1).max()) for o in (a, b))
    then = solver.list_started_pieces()
    back = solver.back_to_first_start("Front")
    try:
        solver.back_to_first_start("Front")
        twice = ""
    except ValueError as exc:
        twice = str(exc)
    dh.record("F_the_first_start_is_kept",
              not wrong and moved > 1e-3 and sorted(back) == ["Back", "Front"] and "first start" in twice
              and all((points(o) == first[o.name]).all() and ops.FIRST not in o.data.attributes for o in (a, b)),
              {"said": wrong, "moved by": moved, "back": back, "twice": twice,
               "off": {o.name: float(np.abs(points(o) - first[o.name]).max()) for o in (a, b)}})
    # ----- I: a quad folded over ----------------------------------
    nmu = __import__(pkg + ".core.numpy_mesh_utils", fromlist=["loop_triangle_indices"])
    before, mesh = nmu.loop_triangle_indices(a.data), a.data
    over = points(a)
    over[1] = 0.3 * over[1] + 0.7 * over[NX]     # its second corner folded across the first diagonal
    ops.start_from(bpy.context, {ops.get_object_uuid(a): over}, 9)
    mesh.calc_loop_triangles()
    plain = np.array([t.vertices[:] for t in mesh.loop_triangles])
    kept, kept_uv = nmu.loop_triangulate_mesh(mesh, "Cut")
    flat = {v: tuple(np.round(c, 5)) for t, uv in zip(kept, kept_uv) for v, c in zip(t, uv)}
    layer = mesh.uv_layers["Cut"].data
    solver.back_to_first_start("Front")
    dh.record("I_quads_split_as_in_the_solve",
              bool((plain != before).any()) and (kept == before).all() and nmu.SPLIT not in mesh.attributes
              and all(np.allclose(flat[l.vertex_index], layer[l.index].uv, atol=1e-4) for l in mesh.loops),
              {"rows Blender splits anew": int((plain != before).any(axis=1).sum()), "rows changed": int((kept != before).any(axis=1).sum())})

    dh.record("G_listed",
              listed == called == {"Front": end, "Back": end} and then == {"Front": 20, "Back": 20}
              and solver.list_started_pieces() == {},
              {"listed": listed, "called": called, "then": then})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        (dl.DRIVER_LIB + _DRIVER_BODY)
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    checks = result.get("checks", {})
    missing = [name for name in _CHECKS if name not in checks]
    if missing:
        return r.failed([f"not reached: {', '.join(missing)}", *result.get("errors", [])])
    return r.report_named_checks(checks)
