# Start From This Frame keeps the folds that the solve has pressed.
#
# Four flat strips are wound on a cylinder, held and let go. "Folded" and "Bare"
# keep folds, "Mapped" also has a rest angle map, and "Plain" keeps none.
#
#   A. rests_as_unbroken: started from the frame where they are let go, the
#      strips come to rest as bent as those of the unbroken solve.
#   B. needs_the_angles: "Bare", whose angles are taken off its start, does not.
#   C. C_once_more: started from the end of the second solve, they stay as bent,
#      so what the second solve was given counts, and counts once.
#   D. twice_is_once: the button pressed again, with no Transfer between, keeps
#      the same angles.
#   E. refusals: cloth that is not as this solve was given it, cloth that kept no
#      folds in it, and plastic cloth are refused by name and change nothing.
#   F. back: Back to the First Start takes the angles off.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
# The emulator has no elasticity.
BACKENDS = ("real",)

_CHECKS = (
    "A_rests_as_unbroken",
    "B_needs_the_angles",
    "C_once_more",
    "D_twice_is_once",
    "E_refusals",
    "F_back",
)

_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH, SERVER_PORT = "<<LOCAL_PATH>>", <<SERVER_PORT>>
# Damped and long enough that the strips are at rest at the end: one still
# swinging is at a different angle on each machine.
FRAMES, CLOSED, LET_GO = 240, 40, 50
# The solver presses a fold only while a point of it is free, so this is the
# first frame that has the folds: nothing has opened yet.
TAKEN = LET_GO + 1
NX, NY, STEP = 5, 29, 0.006
CYLINDER, TURNS = 0.030, 13
CLOTH = dict(shell_density=0.2, shell_young_modulus=5000.0, bend=20.0, bending_damping=0.1, enable_strain_limit=False)
NAMES = ("Folded", "Bare", "Mapped", "Plain")
CREASE, CREASE_ANGLE = 14, 25.0


def strip(name, x):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x + i * STEP, k * STEP, 0.0) for k in range(NY) for i in range(NX)], [],
                     [(k * NX + i, k * NX + i + 1, (k + 1) * NX + i + 1, (k + 1) * NX + i)
                      for k in range(NY - 1) for i in range(NX - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    layer = mesh.uv_layers.new(name="Cut")
    for loop in mesh.loops:
        k, i = divmod(loop.vertex_index, NX)
        layer.uv[loop.index].vector = (i * STEP, k * STEP)
    for k in range(NY):
        obj.vertex_groups.new(name=f"Row {k}").add(list(range(k * NX, (k + 1) * NX)), 1.0, "REPLACE")
    return obj


def wind(group, name):
    # Onto the cylinder a little at a time, hold, and let go.
    def at(y, turn):
        k = turn / CYLINDER
        return np.array([0.0, np.sin(k * y) / k, (1.0 - np.cos(k * y)) / k]) if k else np.array([0.0, y, 0.0])

    pins = []
    for k in range(NY):
        pin = group.create_pin(name, f"Row {k}")
        for q in range(1, TURNS + 1):
            step = at(k * STEP, q / TURNS) - at(k * STEP, (q - 1) / TURNS)
            if np.abs(step).max() > 0.0:
                pin.move_by(tuple(float(v) for v in step), 1 + (q - 1) * (CLOSED - 1) // TURNS, 1 + q * (CLOSED - 1) // TURNS)
        pin.unpin(LET_GO)
        pins.append(pin)
    return pins


def turned(rows):
    # Degrees the strip turns through from one end to the other. Small waves of
    # a strip that still swings cancel out.
    way = np.diff(rows.reshape(-1, NX, 3).mean(axis=1), axis=0)
    angle = np.unwrap(np.arctan2(way[:, 2], way[:, 1]))
    return float(np.degrees(abs(angle[-1] - angle[0])))


def points(obj):
    out = np.empty(3 * len(obj.data.vertices), dtype=np.float32)
    obj.data.vertices.foreach_get("co", out)
    return out


try:
    dh = DriverHelpers(pkg, result)
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    ops = __import__(pkg + ".ui.dynamics.start_frame_ops", fromlist=["prepare"])
    nmu = __import__(pkg + ".core.numpy_mesh_utils", fromlist=["solved_folds"])
    maps = __import__(pkg + ".core.angle_maps", fromlist=["interior_edges"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    dh.save_blend(PROBE_DIR, "start_folds.blend")
    solver = dh.api.solver
    solver.clear()
    root = dh.configure_state(project_name="start_folds", frame_count=FRAMES)
    root.state.gravity_3d = (0.0, 0.0, 0.0)
    strips, pins = {}, []
    keeps, plain = solver.create_group("Keeps", "SHELL"), solver.create_group("None", "SHELL")
    for group in (keeps, plain):
        for key, value in CLOTH.items():
            setattr(group.param, key, value)
    keeps.param.keep_folds = True
    keeps.param.fold_radius = 0.060
    for k, name in enumerate(NAMES):
        strips[name] = strip(name, 0.1 * k)
        group = plain if name == "Plain" else keeps
        group.add(name)
        solver.set_rest_shape_source(group_uuid=group.uuid, object_name=name, source="UV_PATTERN", pattern_uv_map="Cut")
        pins += wind(group, name)
    creased = strips["Mapped"].data.attributes.new("crease", "FLOAT", "EDGE")
    for edge in strips["Mapped"].data.edges:
        if all(v // NX == CREASE for v in edge.vertices):
            creased.data[edge.index].value = CREASE_ANGLE
    row = strips["Mapped"].ppf_angle_maps.add()
    row.name, row.source_type, row.source_name = "Crease", "EDGE_ATTRIBUTE", "crease"
    first = {n: points(o) for n, o in strips.items()}
    groups = {g.name: g for g in dh.groups.iterate_active_object_groups(scene)}

    def solve(tag):
        scene.frame_set(1)
        data, param, _d, _h = encoder.prepare_upload(bpy.context)
        if tag == "first":
            dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
        dh.build_and_wait(data, param, tag, timeout=120.0)
        # What the Transfer button does when its upload is accepted.
        root.state.commit_transfer(root.state.pending_transfer_stamp())
        dh.run_and_wait(timeout=240.0)
        return fetch()

    def fetch():
        dh.force_frame_query(expected_frames=FRAMES - 1, timeout=15.0)
        dh.settle_idle(timeout=15.0)
        dh.fetch_and_drain()
        return {n: dh.read_pc2(dh.find_pc2_for(o)) for n, o in strips.items()}

    def rest(run):
        return {n: float(np.mean([turned(f) for f in at[-15:]])) for n, at in run.items()}

    def press(names, frame):
        # The button, its timer ticks driven by hand.
        scene.frame_set(frame)
        op = dh.staged_stub(ops.OBJECT_OT_StartFromFrame)
        op.pieces, op.frame = ",".join(ops.get_object_uuid(strips[n]) for n in names), ops._NOWHERE
        if op.execute(bpy.context) == {"RUNNING_MODAL"}:
            end = time.time() + 60.0
            while not op.is_complete():
                dh.facade.tick()
                time.sleep(0.02)
                if time.time() > end:
                    raise RuntimeError("the frame did not arrive in a minute")
            op.on_complete(bpy.context)
        return op.error()

    def folds(name):
        mesh = strips[name].data
        return nmu.solved_folds(mesh, maps.interior_edges(nmu.loop_triangle_indices(mesh))[0]).copy()

    run = solve("first")
    whole = rest(run)
    held = {n: turned(at[LET_GO - 3]) for n, at in run.items()}
    # The pins that wound the strips would wind them again.
    for pin in pins:
        pin.delete()

    # ----- E: refusals --------------------------------------------
    said = {}
    groups["None"].keep_folds = True
    said["kept none"] = press(["Plain"], TAKEN)
    groups["None"].keep_folds = False
    groups["Keeps"].enable_plasticity = True
    said["plastic"] = press(["Folded"], TAKEN)
    groups["Keeps"].enable_plasticity = False
    untouched = all((points(o) == first[n]).all() and nmu.SOLVED_FOLDS not in o.data.attributes for n, o in strips.items())

    # ----- A, B ---------------------------------------------------
    wrong = press(NAMES, TAKEN)
    kept = {n: folds(n) for n in NAMES}
    nmu.clear_solved_folds(strips["Bare"].data)
    second = rest(solve("second"))
    folded = ("Folded", "Mapped")
    dh.record("A_rests_as_unbroken",
              not wrong and all(abs(second[n] - whole[n]) < 0.05 * whole[n] and whole[n] > 60.0 for n in folded)
              and abs(whole["Mapped"] - whole["Folded"]) > 5.0 and not kept["Plain"].any(),
              {"said": wrong, "held": held, "unbroken": whole, "started again": second,
               "most degrees kept": {n: float(np.abs(k).max()) for n, k in kept.items()}})
    dh.record("B_needs_the_angles", second["Bare"] < 0.7 * whole["Bare"],
              {"without them": second["Bare"], "unbroken": whole["Bare"]})

    # ----- C, D ---------------------------------------------------
    wrong = press(NAMES, FRAMES)
    once = {n: folds(n) for n in NAMES}
    fetch()
    again = press(NAMES, FRAMES)
    twice = {n: folds(n) for n in NAMES}
    dh.record("D_twice_is_once",
              not wrong and not again and once["Folded"].any() and all((once[n] == twice[n]).all() for n in NAMES),
              {"said": [wrong, again], "off": {n: float(np.abs(once[n] - twice[n]).max()) for n in NAMES}})
    third = rest(solve("third"))
    dh.record("C_once_more", all(abs(third[n] - second[n]) < 0.05 * second[n] for n in folded),
              {"second": second, "third": third})

    # An undo past the Transfer takes the angles off that this solve was given.
    at = points(strips["Folded"])
    names = strips["Folded"].data[nmu.FOLDS_NAME]
    strips["Folded"].data[nmu.FOLDS_NAME] = ""
    said["not as sent"] = press(["Folded"], FRAMES)
    strips["Folded"].data[nmu.FOLDS_NAME] = names
    words = {"kept none": "'Plain' kept no folds", "plastic": "'Folded' keeps its stretch",
             "not as sent": "'Folded' does not start as in this solve"}
    dh.record("E_refusals",
              all(words[k] in said[k] for k in words) and untouched and (points(strips["Folded"]) == at).all(),
              {"said": said, "untouched": untouched})

    # ----- F ------------------------------------------------------
    solver.back_to_first_start(["Folded", "Mapped", "Bare", "Plain"])
    left = {n: [a.name for a in o.data.attributes if "solved" in a.name] + [k for k in o.data.keys() if k == nmu.FOLDS_NAME]
            for n, o in strips.items()}
    dh.record("F_back", not any(left.values()) and all((points(o) == first[n]).all() for n, o in strips.items()), {"left": left})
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    checks = result.get("checks", {})
    missing = [name for name in _CHECKS if name not in checks]
    if missing:
        return r.failed([f"not reached: {', '.join(missing)}", *result.get("errors", [])])
    return r.report_named_checks(checks)
