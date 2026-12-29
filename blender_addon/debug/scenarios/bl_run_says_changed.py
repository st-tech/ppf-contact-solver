# The Run button shows a sign once the scene differs from what the solver has.
#
#   A. as_sent: after a Transfer there is no sign, at another frame neither.
#   B. edits_show: a moved point, a moved object, a moved parent, a shape key's
#      value and an object added or taken out are each named; putting each back
#      takes the sign away, and so does an undo.
#   C. the_solve_is_no_edit: running, fetching, playing the frames and clearing
#      them leaves no sign.
#   D. animation_is_no_edit: an object with keyframes gives no sign at any frame.
#   E. run_agrees: with the sign up, Run's own check refuses the geometry; with
#      it gone, it accepts.
#   F. cheap: a redraw with nothing new reads no points again.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_as_sent",
    "B_edits_show",
    "C_the_solve_is_no_edit",
    "D_animation_is_no_edit",
    "E_run_agrees",
    "F_cheap",
)

_DRIVER_BODY = r"""
FRAMES = 12


def link(name, z, size=0.2):
    bpy.ops.mesh.primitive_grid_add(size=size, x_subdivisions=4, y_subdivisions=4, location=(0, 0, z))
    obj = bpy.context.active_object
    obj.name = name
    return obj


def said():
    bpy.context.view_layer.update()
    return solver_ui.changed_objects(scene)


def run_accepts():
    return solver_ui.compute_data_hash(bpy.context) == dh.facade.engine.state.server_data_hash


def transfer():
    verdict, error = dh.build_verdict("changed:build")
    if verdict == "FAILED":
        raise RuntimeError("the build failed: " + error)
    state.commit_transfer(state.pending_transfer_stamp())


try:
    dh = DriverHelpers(pkg, result)
    solver, scene = dh.api.solver, bpy.context.scene
    solver_ui, edit_record = mod("ui.solver"), mod("core.edit_record")
    dh.save_blend(PROBE_DIR, "changed.blend")
    solver.clear()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    state = scene.zozo_contact_solver.state
    dh.configure_state(project_name="changed", frame_count=FRAMES, frame_rate=24, step_size=0.01, gravity=(0, 0, -9.8))
    cloth, floor, extra = link("Cloth", 0.05), link("Floor", 0.0, 1.0), link("Extra", 0.3)
    swing = link("Swing", 0.6)
    parent = bpy.data.objects.new("Parent", None)
    scene.collection.objects.link(parent)
    cloth.parent = parent
    cloth.shape_key_add(name="Basis")
    bent = cloth.shape_key_add(name="Bent")
    bent.data[0].co.z += 0.01
    bent.value = 0.0
    for frame, x in ((1, 0.0), (FRAMES, 0.1)):
        swing.location.x = x
        swing.keyframe_insert("location", frame=frame)
    shell = solver.create_group("Cloth", "SHELL").add("Cloth", "Extra")
    solver.create_group("Floor", "STATIC").add("Floor", "Swing")
    scene.frame_set(1)
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="changed")
    before = said()
    transfer()
    fresh = said()
    scene.frame_set(7)
    later = said()
    record("A_as_sent", before == fresh == later == [], [before, fresh, later])

    swings = []
    for frame in (1, 5, FRAMES):
        scene.frame_set(frame)
        swings.append(said())
    scene.frame_set(1)
    record("D_animation_is_no_edit", swings == [[], [], []], swings)

    held = cloth.data.vertices[3].co.x

    def point(x):
        # Basis is what the mesh shows; both hold the point.
        for data in (cloth.data.vertices, cloth.data.shape_keys.key_blocks["Basis"].data):
            data[3].co.x = x
        cloth.data.update()

    def key_value(v):
        bent.value = v

    def shift(obj, d):
        obj.location.x += d

    seen, agree = {}, {}
    for name, edit, back, who in (
            ("point", lambda: point(held + 0.02), lambda: point(held), "Cloth"),
            ("object", lambda: shift(floor, 0.5), lambda: shift(floor, -0.5), "Floor"),
            ("parent", lambda: shift(parent, 0.5), lambda: shift(parent, -0.5), "Cloth"),
            ("shape key", lambda: key_value(0.5), lambda: key_value(0.0), "Cloth"),
            ("taken out", lambda: shell.remove("Extra"), lambda: shell.add("Extra"), "Extra")):
        edit()
        up, refuses = said(), not run_accepts()
        back()
        down, accepts = said(), run_accepts()
        seen[name] = [up == [who], down == [], up, down]
        agree[name] = [refuses, accepts]
    bpy.ops.ed.undo_push(message="before")
    shift(floor, 0.5)
    bpy.ops.ed.undo_push(message="moved")
    up = said()
    bpy.ops.ed.undo()
    # An undo makes every data block anew.
    scene = bpy.context.scene
    state = scene.zozo_contact_solver.state
    cloth, floor, bent = bpy.data.objects["Cloth"], bpy.data.objects["Floor"], bpy.data.objects["Cloth"].data.shape_keys.key_blocks["Bent"]
    down = said()
    seen["undo"] = [up == ["Floor"], down == [], up, down]
    record("B_edits_show", all(v[0] and v[1] for v in seen.values()), seen)
    record("E_run_agrees", all(all(v) for v in agree.values()), agree)

    dh.run_and_wait(timeout=600.0)
    ran = said()
    dh.force_frame_query(expected_frames=FRAMES - 1, timeout=30.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    fetched = said()
    scene.frame_set(FRAMES - 2)
    played = said()
    scene.frame_set(1)
    bpy.ops.solver.clear_animation("EXEC_DEFAULT")
    dh.settle_idle(timeout=15.0)
    record("C_the_solve_is_no_edit", ran == fetched == played == said() == [], [ran, fetched, played, said()])

    reads = []
    shape = edit_record._shape
    edit_record._shape = lambda mesh: reads.append(mesh.name) or shape(mesh)
    try:
        said(), said()
        quiet = list(reads)
        shift(floor, 0.5)
        said()
        moved = list(reads)
    finally:
        edit_record._shape = shape
        shift(floor, -0.5)
    record("F_cheap", quiet == [], [quiet, moved])
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=900.0)
