# File: scenarios/bl_tailor_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Tailor panel's own buttons, and what a deleted piece leaves behind.
#
#   A. cloth_in_one_press_and_one_undo: Make Cloth on two selected meshes makes
#      a Shell group with both and the Cotton Poplin preset, and each flat mesh
#      gets the UV map its threads run on; one undo takes it all back.
#   B. same_group_keeps_its_fabric_and_body_moves: a later press adds to the
#      group there is without changing its fabric, and Body takes a piece out
#      of the cloth into a Static group.
#   C. refusals_change_nothing: what the group panel refuses is refused with
#      the same words, and a job greys both buttons.
#   D. deleted_piece_takes_its_row_and_seams: a piece deleted from the scene
#      but still used by another object leaves its group and its seams; undo
#      brings them back.
#   E. nothing_changes_during_a_job: under a job they stay until it has ended.
#   F. greyed_buttons_say_what_to_do: a greyed Transfer or Run names the next step.
#   G. one_button_is_the_next_step: the panel offers the capture of a moving
#      body, then Connect, Start Server, Transfer and Simulate, and nothing
#      while the solver works.
#   H. an_opening_is_no_seam: runs whose ties go through the body are told from
#      the side seams, on a skirt near it and on a wide one; without a body
#      there is no opening. Sew leaves them open.
#   I. ease_that_is_taken_up: a gathered ease and pleats are told from an ease
#      that is spread over the seam.
#   J. tack_gives_way_to_a_button: a press beside the 3D view ends Tack and
#      reaches the button; a press in the view stays with Tack.
#   K. one_piece_without_a_seam: a cloth alone, such as a flag, gets Fasten
#      (gray until a trimming is active) and the way to the simulation, never
#      Finished View, which needs a seam.
#   L. the_row_follows_the_last_frames: the panels are drawn again when the
#      last frames of a run that has ended are there, with no mouse over them.
#   M. a_piece_without_threads_gets_cotton: a cloth with a curved piece and no UV
#      map, or with an empty one, is plain Cotton and no piece is changed; a curved
#      piece added to Cotton Poplin turns it to Cotton, to Wool it changes nothing.
#   N. threads_in_edit_mode: Make Cloth pressed in Edit Mode gives the same maps
#      as in Object Mode, reads a map that is there, and stays in Edit Mode.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Buttons and lists; the solver steps nothing.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def _grid(name, n, y):
    mesh = bpy.data.meshes.new(name)
    verts = [(i / (n - 1), y, k / (n - 1)) for k in range(n) for i in range(n)]
    faces = [(k * n + i, k * n + i + 1, (k + 1) * n + i + 1, (k + 1) * n + i)
             for k in range(n - 1) for i in range(n - 1)]
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def pick(*names):
    bpy.ops.object.select_all(action="DESELECT")
    for name in names:
        bpy.data.objects[name].select_set(True)
        bpy.context.view_layer.objects.active = bpy.data.objects[name]


def groups():
    return [(g.object_type, sorted(a.name for a in g.assigned_objects), g.material_preset_selection)
            for g in models.iterate_active_object_groups(bpy.context.scene)]


def maps(*names):
    return [[layer.name for layer in bpy.data.objects[name].data.uv_layers] for name in names]


def press(name):
    try:
        return sorted(getattr(bpy.ops.object, name)("EXEC_DEFAULT", True)), ""
    except RuntimeError as exc:
        return [], str(exc)


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    models = __import__(pkg + ".models.groups", fromlist=["x"])
    seam_ops = __import__(pkg + ".mesh_ops.seam_ops", fromlist=["x"])
    cleaning = __import__(pkg + ".mesh_ops.cleaning_ops", fromlist=["x"])
    group_ops = __import__(pkg + ".ui.dynamics.group_ops", fromlist=["x"])
    deferred = __import__(pkg + ".core.deferred", fromlist=["x"])
    for name, y in (("Front", 0.0), ("Back", 0.5), ("Pocket", 1.0), ("Figure", 2.0)):
        _grid(name, 5, y)
    bpy.context.view_layer.update()
    pick()
    grey = (bpy.ops.object.tailor_make_cloth.poll(), bpy.ops.object.tailor_make_body.poll())
    bpy.ops.ed.undo_push(message="pieces")

    pick("Front", "Back")
    bpy.ops.ed.undo_push(message="select")
    press("tailor_make_cloth")
    one = groups()
    names = [g.name for g in models.iterate_active_object_groups(bpy.context.scene)]
    threads = maps("Front", "Back", "Pocket")
    bpy.ops.ed.undo()
    undone, undone_threads = groups(), maps("Front", "Back", "Pocket")
    bpy.ops.ed.redo()
    dh.record("A_cloth_in_one_press_and_one_undo",
              grey == (False, False)
              and one == [("SHELL", ["Back", "Front"], "Cotton Poplin")] and names == ["Cloth"]
              and undone == [] and groups() == one
              and threads == [["Cut"], ["Cut"], []] and undone_threads == [[], [], []],
              {"grey_without_selection": grey, "made": one, "names": names, "undone": undone,
               "threads": threads, "undone_threads": undone_threads})

    cloth = next(iter(models.iterate_active_object_groups(bpy.context.scene)))
    cloth.material_preset_selection = "Wool"
    pick("Pocket", "Figure")
    press("tailor_make_cloth")
    more = groups()
    pick("Figure")
    bpy.ops.ed.undo_push(message="select")
    press("tailor_make_body")
    body = groups()
    bpy.ops.ed.undo()
    back = groups()
    bpy.ops.ed.redo()
    dh.record("B_same_group_keeps_its_fabric_and_body_moves",
              more == [("SHELL", ["Back", "Figure", "Front", "Pocket"], "Wool")]
              and body == [("SHELL", ["Back", "Front", "Pocket"], "Wool"), ("STATIC", ["Figure"], "NONE")]
              and back == more and groups() == body,
              {"more": more, "body": body, "undone": back})

    twin = bpy.data.objects.new("Twin", bpy.data.objects["Figure"].data)
    bpy.context.collection.objects.link(twin)
    pick("Twin")
    _, said = press("tailor_make_body")
    real_refusal = cleaning.mesh_edit_refusal
    cleaning.mesh_edit_refusal = lambda: "a job is running"
    try:
        pick("Pocket")
        in_job = (bpy.ops.object.tailor_make_cloth.poll(), bpy.ops.object.tailor_make_body.poll())
    finally:
        cleaning.mesh_edit_refusal = real_refusal
    dh.record("C_refusals_change_nothing",
              "Linked Duplicate" in said and in_job == (False, False) and groups() == body,
              {"said": said, "during_a_job": in_job, "groups": groups()})
    bpy.data.objects.remove(twin)

    scene = bpy.context.scene
    side = [k * 5 for k in range(5)]
    seam_ops.add_seam(scene, bpy.data.objects["Front"], side, bpy.data.objects["Back"], side)
    seam_ops.add_seam(scene, bpy.data.objects["Front"], side, bpy.data.objects["Pocket"], side)
    # Something still names the piece, so deleting it leaves it in the file.
    holder = bpy.data.objects.new("Holder", None)
    bpy.context.collection.objects.link(holder)
    holder["piece"] = bpy.data.objects["Back"]

    def state():
        pairs = models.get_addon_data(bpy.context.scene).state.merge_pairs
        return [(p.object_a, p.object_b) for p in pairs], [g[1] for g in groups()]

    def settle():
        bpy.context.view_layer.update()
        group_ops._apply_cleanup()
        return state()

    before = settle()
    bpy.ops.ed.undo_push(message="sewn")
    pick("Back")
    bpy.ops.ed.undo_push(message="select")
    cleaning.mesh_edit_refusal = lambda: "a job is running"
    try:
        bpy.ops.object.delete("EXEC_DEFAULT", True)
        kept = settle()
        waits = deferred.is_pending(group_ops._cleanup_retry)
    finally:
        cleaning.mesh_edit_refusal = real_refusal
    still_in_file = "Back" in bpy.data.objects
    after = settle()
    bpy.ops.ed.undo()
    again = settle()
    dh.record("D_deleted_piece_takes_its_row_and_seams",
              still_in_file and before == ([("Front", "Back"), ("Front", "Pocket")],
                                           [["Back", "Front", "Pocket"], ["Figure"]])
              and after == ([("Front", "Pocket")], [["Front", "Pocket"], ["Figure"]])
              and again == before,
              {"still_in_file": still_in_file, "before": before, "after": after, "undone": again})
    dh.record("E_nothing_changes_during_a_job", kept == before and waits,
              {"during_the_job": kept, "comes_back_later": waits})

    # The tooltip of a greyed Transfer and Run says the next thing to do.
    def why(op):
        try:
            op("EXEC_DEFAULT")
        except RuntimeError as exc:
            return str(exc)
        return "ran"

    from dataclasses import replace
    engine = __import__(pkg + ".core.facade", fromlist=["x"]).engine
    stm = __import__(pkg + ".core.state", fromlist=["x"])
    kept_state = engine._state

    def both(**fields):
        with engine._lock:
            engine._state = replace(stm.AppState(), **fields)
        return why(bpy.ops.solver.transfer), why(bpy.ops.solver.run)

    ready = dict(phase=stm.Phase.ONLINE, server=stm.Server.RUNNING, activity=stm.Activity.IDLE,
                 remote_root="/tmp/_rig_panel")
    try:
        offline = both()
        no_server = both(phase=stm.Phase.ONLINE, server=stm.Server.UNKNOWN)
        not_sent = both(solver=stm.Solver.NO_DATA, **ready)[1]
        for g in list(models.iterate_active_object_groups(bpy.context.scene)):
            g.active = False
        empty = both(solver=stm.Solver.NO_DATA, **ready)
    finally:
        with engine._lock:
            engine._state = kept_state
    dh.record("F_greyed_buttons_say_what_to_do",
              all("Connect first" in t for t in offline) and all("Start the server first" in t for t in no_server)
              and "Press Transfer first" in not_sent and all("Put a mesh in a group first" in t for t in empty),
              {"offline": offline, "no_server": no_server, "not_sent": not_sent, "no_group": empty})

    # ----- G --------------------------------------------------------
    panel = __import__(pkg + ".ui.dynamics.tailor_panel", fromlist=["x"])
    for g in list(bpy.context.scene.objects):
        bpy.data.objects.remove(g)
    settle()
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(0.0, 0.0, 0.5))
    body_obj = bpy.context.active_object
    body_obj.name = "Ball"
    pick("Ball")
    press("tailor_make_body")

    def step(**fields):
        with engine._lock:
            engine._state = replace(stm.AppState(), **fields)
        found = panel._next_steps(bpy.context)
        return found[0][0] if found else None

    try:
        steps = {
            "offline": step(),
            "connecting": step(phase=stm.Phase.CONNECTING),
            "no_server": step(phase=stm.Phase.ONLINE, server=stm.Server.UNKNOWN),
            "no_data": step(solver=stm.Solver.NO_DATA, **ready),
            "ready": step(solver=stm.Solver.READY, **ready),
            "running": step(solver=stm.Solver.RUNNING, **ready),
        }
        body_obj.shape_key_add(name="Basis")
        key = body_obj.shape_key_add(name="Breathe")
        for frame, value in ((1, 0.0), (10, 1.0)):
            key.value = value
            key.keyframe_insert("value", frame=frame)
        steps["moving_body"] = step(solver=stm.Solver.READY, **ready)
        body_obj.shape_key_clear()
    finally:
        with engine._lock:
            engine._state = kept_state
    dh.record("G_one_button_is_the_next_step", steps == {
        "offline": "ssh.run_command", "connecting": None, "no_server": "ssh.start_server",
        "no_data": "solver.transfer", "ready": "solver.run", "running": None,
        "moving_body": "solver.recapture_all_deformations"}, steps)

    # ----- H --------------------------------------------------------
    for name, y in (("Fore", -0.7), ("Aft", 0.7)):
        _grid(name, 9, y).location.x = -0.5
    pick("Fore", "Aft")
    press("tailor_make_cloth")

    def openings(width):
        for name in ("Fore", "Aft"):
            bpy.data.objects[name].scale.x = width
            bpy.data.objects[name].location.x = -0.5 * width
        bpy.context.view_layer.update()
        rows = []
        for item in seam_ops.suggest_seams(bpy.context.scene):
            pts = [bpy.data.objects[item["object_a"]].matrix_world @ bpy.data.objects[item["object_a"]].data.vertices[v].co
                   for v in item["vertices_a"]]
            level = max(p.z for p in pts) - min(p.z for p in pts) < 1e-6
            rows.append((level, item["through_body"]))
        return sorted(rows)

    body_obj.location.z = 1.0
    body_obj.scale.z = 3.0
    near, wide = openings(1.2), openings(4.0)
    group = next(g for g in models.iterate_active_object_groups(bpy.context.scene) if g.object_type == "STATIC")
    group.assigned_objects[0].included = False
    bare = openings(1.2)
    group.assigned_objects[0].included = True
    openings(1.2)
    pick("Fore", "Aft")
    bpy.ops.object.tailor_find_seams("EXEC_DEFAULT", True, sew=True)
    pair = next(p for p in models.get_addon_data(bpy.context.scene).state.merge_pairs if p.object_a in ("Fore", "Aft"))
    sewn = len(seam_ops.read_seams(pair))
    crossing = [(False, False), (False, False), (True, True), (True, True)]
    dh.record("H_an_opening_is_no_seam",
              near == crossing and wide == crossing and len(bare) == 4 and not any(t for _, t in bare) and sewn == 2,
              {"near": near, "wide": wide, "without_body": bare, "sewn": sewn})

    # ----- I --------------------------------------------------------
    def taken(**changes):
        seam_ops.update_seam(bpy.context.scene, pair, 0, **changes)
        return seam_ops.seam_stats(bpy.context.scene, pair, 0)["ease_taken_up"]

    ease = [taken(ease=mode) for mode in ("uniform", "middle", "start", "end", "uniform")]
    chips = []
    class Layout:
        alert = False
        def row(self, **_):
            chips.append(self.__class__())
            return chips[-1]
        def label(self, icon_value=0, **_):
            self.icon = icon_value
    for level, held in (("ease", False), ("heavy", False), ("heavy", True), ("mismatch", False), ("mismatch", True)):
        panel._ease_chip(Layout(), 8.0, level, held)
    icon = panel.icon_id
    red = [(c.alert, c.icon) for c in chips]
    dh.record("I_ease_that_is_taken_up",
              ease == [False, True, True, True, False]
              and red == [(False, icon("ease_ok")), (True, icon("ease_mismatch")), (False, icon("ease_heavy")),
                          (True, icon("ease_mismatch")), (False, icon("ease_heavy"))],
              {"taken_up": ease, "red_and_icon": red})

    # ----- J --------------------------------------------------------
    from types import SimpleNamespace as NS
    tack = __import__(pkg + ".mesh_ops.tack_ops", fromlist=["x"]).OBJECT_OT_TailorTack
    left = []

    def region(kind, x, width):
        return NS(type=kind, x=x, y=0, width=width, height=100)

    held = NS(_area=NS(x=0, y=0, width=200, height=100, regions=[region("WINDOW", 0, 200), region("UI", 150, 50)]),
              _leave=lambda: left.append(1), _through=lambda *_: None, report=lambda *_: None)
    held._beside = lambda event: tack._beside(held, event)

    def acts(kind, value, x):
        event = NS(type=kind, value=value, mouse_x=x, mouse_y=50, ascii="")
        return sorted(tack.modal(held, bpy.context, event)), len(left)

    j = [acts("LEFTMOUSE", "PRESS", 50), acts("MOUSEMOVE", "NOTHING", 170), acts("LEFTMOUSE", "PRESS", 170)]
    dh.record("J_tack_gives_way_to_a_button", j == [
        (["RUNNING_MODAL"], 0), (["PASS_THROUGH"], 0), (["CANCELLED", "PASS_THROUGH"], 1)], j)

    # ----- K --------------------------------------------------------
    class Rows:
        # A layout that keeps the names of the buttons put on it.
        def __init__(self, names):
            self.names = names

        def operator(self, idname, **_kw):
            self.names.append(idname)
            return NS()

        def panel(self, *_a, **_kw):
            return Rows(self.names), Rows(self.names)

        def __getattr__(self, _name):
            return lambda *_a, **_kw: Rows(self.names)

    connection = __import__(pkg + ".ui.connection_ops", fromlist=["x"])

    def shown():
        names = []
        # As with a solver set up, so that the first step is Connect.
        kept, connection.connect_refusal = connection.connect_refusal, lambda _context: None
        try:
            panel.TAILOR_PT_Tailor.draw(NS(layout=Rows(names)), bpy.context)
        finally:
            connection.connect_refusal = kept
        return [n in names for n in ("object.tailor_fasten", "ssh.run_command", "object.tailor_finished_view")]

    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)
    settle()
    bare = shown()
    _grid("Flag", 5, 0.0)
    _grid("Eyelet", 2, -0.5)
    pick("Flag")
    press("tailor_make_cloth")
    fastens = panel.fasten_ops.can_be_fastened
    alone = [shown(), fastens(bpy.context.scene, bpy.context.active_object)]
    pick("Eyelet")
    trimming = [shown(), fastens(bpy.context.scene, bpy.context.active_object)]
    result_there = panel._solver_step
    panel._solver_step = lambda _context: ("solver.clear_animation", "Start Over", "LOOP_BACK")
    try:
        after = [s_[0] for s_ in panel._next_steps(bpy.context)]
    finally:
        panel._solver_step = result_there
    k = {"no cloth": bare, "cloth active": alone, "trimming active": trimming, "with a result": after}
    dh.record("K_one_piece_without_a_seam", k == {
        "no cloth": [False] * 3, "cloth active": [[True, True, False], False],
        "trimming active": [[True, True, False], True], "with a result": ["solver.clear_animation"]}, k)

    # ----- L --------------------------------------------------------
    main_panel = __import__(pkg + ".ui.main_panel", fromlist=["x"])
    facade = type(main_panel.com)
    watcher, kept = main_panel.GlobalStateWatcher(), facade.frames_arriving
    seen = []
    try:
        for arriving in (False, True, False):
            facade.frames_arriving = lambda self, on=arriving: on
            seen.append(watcher.has_changed() if seen else "")
            watcher.reset()
            seen.append(watcher.has_changed())
    finally:
        facade.frames_arriving = kept
    dh.record("L_the_row_follows_the_last_frames", seen == ["", False, True, False, True, False], seen)

    # ----- M --------------------------------------------------------
    def sheet(name, bent):
        obj = _grid(name, 5, 0.0)
        for v in obj.data.vertices:
            v.co.y = v.co.x ** 2 if bent else 0.0
        return obj

    def dress_anew(*names):
        for group in list(models.iterate_active_object_groups(bpy.context.scene)):
            bpy.ops.object.delete_group(group_index=models.get_group_slot_index(bpy.context.scene, group.uuid))
        pick(*names)
        return press("tailor_make_cloth")

    def fabric():
        return [g[2] for g in groups()]

    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj)
    sheet("Flat", False), sheet("Bent", True), sheet("Late", True)
    sheet("Empty", False).data.uv_layers.new(name="Nothing", do_init=False)
    seen = {"bent": (dress_anew("Bent")[0], fabric(), maps("Bent"))}
    seen["mixed"] = (dress_anew("Flat", "Bent")[0], fabric())
    seen["empty"] = (dress_anew("Empty")[0], fabric(), maps("Empty"))
    seen["flat"] = (dress_anew("Flat")[0], fabric(), maps("Flat"))
    pick("Late")
    seen["late"] = (press("tailor_make_cloth")[0], fabric())
    dress_anew("Flat")
    next(iter(models.iterate_active_object_groups(bpy.context.scene))).material_preset_selection = "Wool"
    pick("Late")
    seen["wool"] = (press("tailor_make_cloth")[0], fabric())
    done = ["FINISHED"]
    dh.record("M_a_piece_without_threads_gets_cotton", seen == {
        "bent": (done, ["Cotton"], [[]]), "mixed": (done, ["Cotton"]),
        "empty": (done, ["Cotton"], [["Nothing"]]), "flat": (done, ["Cotton Poplin"], [["Cut"]]),
        "late": (done, ["Cotton"]), "wool": (done, ["Wool"])}, seen)

    # ----- N --------------------------------------------------------
    def cut(name):
        layer = bpy.data.objects[name].data.uv_layers["Cut"]
        return [round(x, 5) for corner in layer.uv for x in corner.vector]

    sheet("Twin", False), sheet("Second", False)
    dress_anew("Twin")
    pick("Second", "Flat")
    bpy.ops.object.mode_set(mode="EDIT")
    made = press("tailor_make_cloth")[0]
    here = fabric(), sorted(o.name for o in bpy.context.objects_in_mode)
    bpy.ops.object.mode_set(mode="OBJECT")
    kept = cut("Second")
    dh.record("N_threads_in_edit_mode",
              made == done and here == (["Cotton Poplin"], ["Flat", "Second"])
              and kept == cut("Twin") and max(kept) > 0.0 and maps("Flat", "Second") == [["Cut"], ["Cut"]],
              {"made": made, "here": here, "maps": maps("Flat", "Second"), "size": max(kept)})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
