# File: scenarios/bl_tailor_arrange.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Arrange: sewn, flat cut pieces brought from rough places to a start that
# Check Start Pose finds clean, by the button, the tool and the Python API.
#
#   A. a_cut_square_makes_room: two halves of a square sewn along the cut.
#   B. panels_close_round_a_body: a front and a back that go round a cylinder,
#      by the button; a second press finds a clean start and moves nothing.
#   C. the_same_scene_gives_the_same_start, byte for byte.
#   D. a_strap_goes_over_the_shoulder, sewn to a front and a back.
#   E. a_refusal_names_the_place_and_moves_nothing: a pocket laid through the
#      piece under it; with its layers told it is arranged, on its own side.
#   F. stopped_halfway_nothing_is_moved.
#   G. refusals: an unknown name, a piece that is no cloth, a
#      shared mesh, a clearance out of range.
#   U. the_timeline_may_stand_anywhere: called on another frame it arranges the
#      starting pose all the same, and leaves the timeline where it was.
#   H. only_the_named_piece_moves.
#   I. bring_together_goes_round_the_body, both pieces, in one press; without
#      the body in a group it is the straight move it always was.
#   J. a_flat_piece_keeps_its_cut: resting in its start pose, it is cut from
#      the shape it lay in from then on, with its grain, in a UV map of its own;
#      a chosen pattern stays, and stopped or refused nothing is kept.
#   K. too_small_is_told_with_the_cures: Arrange, the start check and the panel's
#      Ease In name the stretch of panels too narrow for the body.
#   V. a_piece_ease_in_draws_in_is_told: the same with Ease In on is no fault, and said.
#   L. a_skirt_too_narrow_at_the_hip_keeps_its_length: its side seams stay as cut.
#   M. quads_are_split_as_blender_splits_them, however the cloth is bent.
#   N. a_flat_piece_gets_its_threads: made, already there, or not flat.
#   O. cloth_goes_over_a_collar_leaf that lies on the figure, not between the two,
#      also where the leaf's faces look the wrong way.
#   Q. stitches_know_where_they_lie: after Arrange and after Bring Together the
#      stored places of the stitches, those of the other seams of a moved piece
#      too, are the present ones, to the digit what Rebuild writes; Undo gives
#      the cloth and the places back together.
#   R. welded_seams_are_one_cloth: panels welded round a body start clean with
#      their edges in one place, and a clean welded start is not taken for crossed.
#   S. a_clean_start_is_never_made_worse: pieces that start clean stay where they
#      are, also where arranging them would end in a crossing.
#   T. too_close_is_said_with_its_place: pieces that end too close, but do not cross.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r
from ._tailor_arrange_lib import PIECES

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_cut_square_makes_room",
    "B_panels_close_round_a_body",
    "C_the_same_scene_gives_the_same_start",
    "D_a_strap_goes_over_the_shoulder",
    "E_a_refusal_names_the_place_and_moves_nothing",
    "F_stopped_halfway_nothing_is_moved",
    "G_refusals",
    "U_the_timeline_may_stand_anywhere",
    "H_only_the_named_piece_moves",
    "I_bring_together_goes_round_the_body",
    "J_a_flat_piece_keeps_its_cut",
    "K_too_small_is_told_with_the_cures",
    "V_a_piece_ease_in_draws_in_is_told",
    "L_a_skirt_too_narrow_at_the_hip_keeps_its_length",
    "M_quads_are_split_as_blender_splits_them",
    "N_a_flat_piece_gets_its_threads",
    "O_cloth_goes_over_a_collar_leaf",
    "Q_stitches_know_where_they_lie",
    "R_welded_seams_are_one_cloth",
    "S_a_clean_start_is_never_made_worse",
    "T_too_close_is_said_with_its_place",
)

_DRIVER_BODY = r"""
def said(call, *words):
    try:
        call()
    except Exception as exc:
        return all(w in str(exc) for w in words)
    return False


try:
    clean()
    left, ls = sheet("Left", 8, 12, lambda u, v: (u - 8 * S, v, 0))
    right, rs = sheet("Right", 8, 12, lambda u, v: (u, v, 0))
    dress([left, right])
    solver.sew_seam("Left", ls["right"], "Right", rs["left"])
    before = found()
    done = must("arrange_on")
    record("A_a_cut_square_makes_room", before["crossing"] > 0 and found() == NOTHING,
           {"before": before, "after": found(), "done": done})

    panels()
    pressed = bpy.ops.object.tailor_arrange()
    first, state_of = places("Front", "Back"), found()
    co = arrange_ops._local(bpy.data.objects["Front"].data)
    closest = float(np.hypot(co[:, 0], co[:, 1]).min())
    again = solver.arrange_on()
    record("B_panels_close_round_a_body",
           pressed == {"FINISHED"} and state_of == NOTHING and closest > 0.12
           and again["rounds"] == 0 and places("Front", "Back") == first,
           {"found": state_of, "closest": closest, "again": again})

    panels()
    solver.arrange_on(["Front", "Back"], collider="Tube")
    record("C_the_same_scene_gives_the_same_start", places("Front", "Back") == first)

    clean()
    r, s = 0.10, 0.015
    shoulder = tube("Shoulder", r, 0.5, turn=(0, math.pi / 2, 0))
    chest = tube("Chest", r, 0.4, at=(0, 0, -0.2))
    m = round(math.pi * (r + 0.006) / s)
    front, fs = sheet("Front", 10, 8, lambda u, v: (u - 0.075, -r - 0.012, v - 0.13), step=s)
    back, bs = sheet("Back", 10, 8, lambda u, v: (u - 0.075, r + 0.012, v - 0.13), True, step=s)
    turn = math.pi / (m * s)
    strap, ss = sheet("Strap", 3, m, lambda u, v: (
        u - 0.0225, -(r + 0.02) * math.cos(v * turn), (r + 0.02) * math.sin(v * turn) - 0.01), step=s)
    dress([front, back, strap], [shoulder, chest])
    solver.sew_seam("Strap", ss["low"], "Front", fs["top"][3:7])
    solver.sew_seam("Strap", ss["top"], "Back", bs["top"][3:7])
    before = found()
    solver.arrange_on()
    record("D_a_strap_goes_over_the_shoulder", before != NOTHING and found() == NOTHING,
           {"before": before, "after": found()})

    clean()
    front, _ = sheet("Front", 12, 12, lambda u, v: (u, v, 0))
    pocket, _ = sheet("Pocket", 5, 5, lambda u, v: (u + 0.07, v + 0.07, 0.03 * (u - 0.05)))
    dress([front, pocket])
    was = places("Front", "Pocket")
    reply = tool("arrange_on")
    stayed = places("Front", "Pocket") == was
    must("arrange_on", layers=["Front", "Pocket"])
    under, over = (arrange_ops._local(obj.data) for obj in (front, pocket))
    near = [np.argmin(np.linalg.norm(under[:, :2] - p[:2], axis=1)) for p in over]
    above = float((over[:, 2] - under[near, 2]).min())
    record("E_a_refusal_names_the_place_and_moves_nothing",
           reply.get("status") == "error" and "Front / Pocket" in reply.get("message", "")
           and stayed and found() == NOTHING and above > 0.0,
           {"reply": reply, "stayed": stayed, "above": above, "found": found()})

    panels()
    was = places("Front", "Back")
    steps = arrange_ops.arrange_scene_steps(bpy.context)
    for _ in range(3):
        next(steps)
    steps.close()
    record("F_stopped_halfway_nothing_is_moved", places("Front", "Back") == was)

    bad = {
        "unknown": said(lambda: solver.arrange_on(["Nobody"]), "Nobody"),
        "no_cloth": said(lambda: solver.arrange_on(["Tube"]), "Tube", "Shell"),
        "no_figure": said(lambda: solver.arrange_on(collider="Back"), "Back", "Static"),
        "clearance": said(lambda: solver.arrange_on(clearance=5.0), "clearance"),
    }
    twin = bpy.data.objects.new("Twin", bpy.data.objects["Back"].data)
    bad["shared"] = said(lambda: solver.arrange_on(), "Back", "single user")
    bpy.data.objects.remove(twin)
    record("G_refusals", all(bad.values()) and places("Front", "Back") == was, bad)

    # The figure walks off after the start, so that another frame has another pose.
    def walks():
        panels()
        tube = bpy.data.objects["Tube"]
        for frame, x in ((1, 0.0), (100, 3.0)):
            tube.location.x = x
            tube.keyframe_insert("location", index=0, frame=frame)
        scene.frame_set(1)

    scene = bpy.context.scene
    walks()
    solver.arrange_on()
    at_start = places("Front", "Back")
    late = {"start": scene.frame_current == 1 and found() == NOTHING}
    stands = lambda: scene.frame_current == 100 and abs(scene.frame_subframe - 0.25) < 1e-6
    for way, press in (("api", solver.arrange_on), ("button", bpy.ops.object.tailor_arrange)):
        walks()
        scene.frame_set(100, subframe=0.25)
        press()
        late[way] = stands() and places("Front", "Back") == at_start
    walks()
    was = places("Front", "Back")
    scene.frame_set(100, subframe=0.25)
    steps = arrange_ops.arrange_scene_steps(bpy.context)
    for _ in range(3):
        next(steps)
    went = scene.frame_current == 1
    steps.close()
    late["canceled"] = went and stands() and places("Front", "Back") == was
    late["raised"] = said(lambda: solver.arrange_on(collider="Back"), "Back", "Static") and stands()
    # What a step of the timeline would take away for good is not taken.
    bpy.data.objects["Tube"].location.x = 1.5
    late["unkeyed"] = said(lambda: solver.arrange_on(), "Tube", "not keyed") and stands() \
        and abs(bpy.data.objects["Tube"].location.x - 1.5) < 1e-6 and places("Front", "Back") == was
    scene.frame_set(1)
    record("U_the_timeline_may_stand_anywhere", all(late.values()), late)

    panels()
    solver.arrange_on()
    for v in bpy.data.objects["Front"].data.vertices:
        v.co.y -= 0.03
    held, was = places("Back"), places("Front")
    done = solver.arrange_on("Front")
    record("H_only_the_named_piece_moves",
           places("Back") == held and places("Front") != was and found() == NOTHING
           and list(done["moved"]) == ["Front"], {"done": done, "found": found()})

    panels()
    pressed = bpy.ops.object.tailor_bring_together(pair_index=0, seam_index=0)
    round_it = found()
    spots = {n: np.array([bpy.data.objects[n].matrix_world @ v.co for v in bpy.data.objects[n].data.vertices])
             for n in ("Front", "Back")}
    closest = min(float(np.hypot(p[:, 0], p[:, 1]).min()) for p in spots.values())
    sides = float(np.median(spots["Front"][:, 1])), float(np.median(spots["Back"][:, 1]))
    widest = max(float(np.hypot(p[:, 0], p[:, 1]).max()) for p in spots.values())
    panels()
    was = places("Front")
    bodies.pop().delete()
    straight = solver.bring_pieces_together("Front", "Back", 0)
    record("I_bring_together_goes_round_the_body",
           pressed == {"FINISHED"} and round_it == NOTHING and closest > 0.12 and widest < 0.15
           and sides[0] < 0.0 < sides[1]
           and straight["arranged"] == [] and places("Front") == was
           and bpy.data.objects["Front"].location.length > 0.1,
           {"found": round_it, "closest": closest, "widest": widest, "sides": sides, "straight": straight})

    def row_of(name):
        groups = mod("models.groups")
        for g in groups.iterate_active_object_groups(bpy.context.scene):
            for item in g.assigned_objects:
                if item.name == name:
                    return g, item

    def bare(name, turned):
        # A piece that rests in its start pose, its grain drawn *turned* degrees round.
        group, item = row_of(name)
        solver.set_rest_shape_source(group_uuid=group.uuid, object_name=name, source="INITIAL")
        mesh = bpy.data.objects[name].data
        mesh.uv_layers.remove(mesh.uv_layers["Pattern"])
        layer = mesh.uv_layers.new(name="UVMap")
        c, s = math.cos(math.radians(turned)), math.sin(math.radians(turned))
        for loop in mesh.loops:
            x, _, z = mesh.vertices[loop.vertex_index].co
            layer.uv[loop.index].vector = 0.5 * (c * x - s * z), 0.5 * (s * x + c * z)

    def kept(name):
        _, item = row_of(name)
        return (item.rest_shape_source, item.pattern_uv_map, [u.name for u in bpy.data.objects[name].data.uv_layers],
                bpy.data.objects[name].data.uv_layers.active.name)

    def edges(name, spots):
        mesh = bpy.data.objects[name].data
        pairs = np.array([e.vertices[:] for e in mesh.edges])
        return spots[pairs[:, 0]] - spots[pairs[:, 1]]

    panels()
    bare("Front", 30.0)
    mesh = bpy.data.objects["Front"].data
    flat = np.array([v.co for v in mesh.vertices])[:, [0, 2]]
    plain = kept("Front")
    halted = arrange_ops.arrange_scene_steps(bpy.context)
    for _ in range(40):
        next(halted)
    halted.close()
    unkept = kept("Front") == plain
    back = kept("Back")
    done = solver.arrange_on()
    cut = np.zeros((len(mesh.vertices), 2))
    for loop in mesh.loops:
        cut[loop.vertex_index] = mesh.uv_layers["Cut"].uv[loop.index].vector
    want, got = edges("Front", flat), edges("Front", cut)
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    turned = np.stack([c * want[:, 0] - s * want[:, 1], s * want[:, 0] + c * want[:, 1]], axis=1)
    grain = min(float(np.abs(got - turned).max()), float(np.abs(got - turned * [-1, 1]).max()))
    again = solver.arrange_on()
    record("J_a_flat_piece_keeps_its_cut",
           unkept and done["patterns"] == ["Front"] and kept("Back") == back
           and kept("Front") == ("UV_PATTERN", "Cut", ["UVMap", "Cut"], "UVMap")
           and grain < 1e-5 and again["patterns"] == [] and found() == NOTHING,
           {"unkept": unkept, "done": done, "front": kept("Front"), "back": kept("Back"), "grain": grain,
            "again": again, "found": found()})

    clean()
    n = round(0.88 * math.pi * 0.124 / S)
    body = tube("Tube", 0.12, 0.5)
    front, fs = sheet("Front", n, 8, lambda u, v: (u - n * S / 2, -0.2, v - 0.08))
    back, bs = sheet("Back", n, 8, lambda u, v: (u - n * S / 2, 0.2, v - 0.08), True)
    dress([front, back], [body])
    solver.sew_seam("Front", fs["right"], "Back", bs["right"])
    solver.sew_seam("Front", fs["left"], "Back", bs["left"])
    bare("Front", 0.0)
    bare("Back", 0.0)
    laid = {name: arrange_ops._local(bpy.data.objects[name].data).copy() for name in ("Front", "Back")}
    done = solver.arrange_on()
    text = arrange_ops.summary(done, bpy.context.scene)
    small = found()
    marks = mod("core.start_marks")
    group, _ = row_of("Front")
    helped = list(marks.easing()) == [group.uuid]
    group.ease_in = True
    eased = found()
    # The same again with Ease In on: no fault, but it is said.
    for name, co in laid.items():
        arrange_ops._put_points(bpy.data.objects[name].data, co)
    again = solver.arrange_on()
    told = arrange_ops.summary(again, bpy.context.scene)
    record("V_a_piece_ease_in_draws_in_is_told",
           again["stretched"] == 0 and again["starts_long"] and max(again["starts_long"].values()) >= 5.0
           and "long, and Ease In draws it in" in told, {"again": again, "told": told})
    record("K_too_small_is_told_with_the_cures",
           sorted(done["patterns"]) == ["Back", "Front"] and done["worst"] in ("Front", "Back")
           and 5.0 < done["worst_percent"] < 50.0 and "Ease In" in text and "wider" in text and done["worst"] in text
           and small["over_strain"] > 0 and helped and eased == NOTHING and not marks.easing(),
           {"done": done, "text": text, "small": small, "helped": helped, "eased": eased})

    # A hip 16 % wider than the skirt is there: nothing may be pressed short to fit it.
    clean()
    rows, ring = 40, 48
    points = [(r * math.cos(2 * math.pi * i / ring), r * math.sin(2 * math.pi * i / ring), z)
              for z, r in ((z, 0.115 + 0.035 * math.exp(-((z + 0.15) / 0.07) ** 2))
                           for z in np.linspace(-0.6, 0.1, rows + 1))
              for i in range(ring)]
    hips = bpy.data.meshes.new("Hips")
    hips.from_pydata(points, [], [(k * ring + i, k * ring + (i + 1) % ring, (k + 1) * ring + (i + 1) % ring,
                                   (k + 1) * ring + i) for k in range(rows) for i in range(ring)])
    hips = bpy.data.objects.new("Hips", hips)
    bpy.context.collection.objects.link(hips)
    wide = lambda u, v: (u - 0.19) * (1.0 + 0.8 * (0.4 - v))
    front, fs = sheet("Front", 19, 20, lambda u, v: (wide(u, v), -0.2, v - 0.4))
    back, bs = sheet("Back", 19, 20, lambda u, v: (wide(u, v), 0.2, v - 0.4), True)
    dress([front, back], [hips])
    solver.sew_seam("Front", fs["right"], "Back", bs["right"])
    solver.sew_seam("Front", fs["left"], "Back", bs["left"])
    bare("Front", 0.0)
    bare("Back", 0.0)

    def seams():
        return [float(np.linalg.norm(np.diff(arrange_ops._local(bpy.data.objects[n].data)[s[k]], axis=0),
                                     axis=1).sum()) for n, s in (("Front", fs), ("Back", bs)) for k in ("left", "right")]
    was = seams()
    done = solver.arrange_on()
    kept_length = [b / a for a, b in zip(was, seams())]
    record("L_a_skirt_too_narrow_at_the_hip_keeps_its_length",
           all(abs(x - 1.0) < 0.02 for x in kept_length) and 5.0 < done["too_small_percent"] < 30.0
           and -0.3 < done["worst_height"] < 0.0,
           {"side seams over cut": kept_length, "done": done,
            "text": arrange_ops.summary(done, bpy.context.scene)})

    # Two flared pieces with room at the hip, of cloth that may stretch 15 % as it moves:
    # that is no leave to start it long.
    round_hips = arrange_ops._local(hips.data), [tuple(f.vertices) for f in hips.data.polygons]
    clean()
    mesh = bpy.data.meshes.new("Hips")
    mesh.from_pydata(round_hips[0].tolist(), [], round_hips[1])
    hips = bpy.data.objects.new("Hips", mesh)
    bpy.context.collection.objects.link(hips)
    half, flare, high = 0.5 * math.pi * 0.123, 0.2, 0.4
    cut = lambda u, v: ((u / 0.2 - 1.0) * (half + flare * (1.0 - v / high)), v - high)
    skirt = []
    for name, y in (("Front", -0.2), ("Back", 0.2)):
        obj, sides = sheet(name, 20, 20, lambda u, v: (cut(u, v)[0], y, cut(u, v)[1] + 0.03), y > 0)
        for loop in obj.data.loops:
            k, i = divmod(loop.vertex_index, 21)
            obj.data.uv_layers["Pattern"].uv[loop.index].vector = cut(i * S, k * S)
        skirt.append((obj, sides))
    dress([obj for obj, _ in skirt], [hips])
    for i in range(8):
        group = getattr(bpy.context.scene.zozo_contact_solver, f"object_group_{i}")
        if group.active and group.object_type == "SHELL":
            group.strain_limit_percent = 15.0
    for side in ("left", "right"):
        solver.sew_seam("Front", skirt[0][1][side], "Back", skirt[1][1][side])
    done = solver.arrange_on()

    def stretch(obj):
        # How much longer than cut each triangle is.
        obj.data.calc_loop_triangles()
        uv = obj.data.uv_layers["Pattern"].uv
        flat = np.array([[uv[k].vector for k in t.loops] for t in obj.data.loop_triangles])
        bent = arrange_ops._local(obj.data)[np.array([t.vertices for t in obj.data.loop_triangles])]
        move = np.linalg.solve(flat[:, 1:] - flat[:, :1], bent[:, 1:] - bent[:, :1])
        return np.linalg.svd(move, compute_uv=False)[:, 0] - 1.0

    def dents(obj):
        # The angle in degrees between each two triangles beside each other, side seams aside.
        co = arrange_ops._local(obj.data)
        tri = np.array([t.vertices for t in obj.data.loop_triangles])
        normal = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        beside = {}
        for k, t in enumerate(tri.tolist()):
            for a, b in zip(t, t[1:] + t[:1]):
                beside.setdefault((min(a, b), max(a, b)), []).append(k)
        inner = np.array([v for (a, b), v in beside.items()
                          if len(v) == 2 and all(2 < q % 21 < 18 for q in (a, b))])
        return np.degrees(np.arccos(np.clip((normal[inner[:, 0]] * normal[inner[:, 1]]).sum(axis=1), -1.0, 1.0)))
    bend = float(np.percentile(np.concatenate([dents(obj) for obj, _ in skirt]), 95))
    long = np.concatenate([stretch(obj) for obj, _ in skirt])
    record("P_a_flared_skirt_starts_as_cut_and_smooth",
           (long > 0.01).sum() < 0.2 * len(long) and (long > 0.05).sum() <= 0.01 * len(long)
           and bend < 15.0 and found() == NOTHING,
           {"triangles": len(long), "over 1 %": int((long > 0.01).sum()), "over 5 %": int((long > 0.05).sum()),
            "longest": float(long.max()), "bend": bend, "done": done})

    # Bent cloth has other triangles than flat cloth, and those are what the solver gets.
    clean()
    obj, _ = sheet("Sheet", 12, 12, lambda u, v: (u, v, 0.0))
    dress([obj])
    state = mod("models.groups").get_addon_data(bpy.context.scene).state
    piece = start_check._pieces(bpy.context, state, [])[0]
    split = arrange_ops._split_as_drawn([piece], [0], piece.tri)
    dice, flat_at = np.random.default_rng(1), arrange_ops._local(obj.data)
    wrong = turned_over = 0
    for size in (0.0, 0.004, 0.01, 0.03):
        arrange_ops._put_points(obj.data, (flat_at + dice.normal(0.0, size, flat_at.shape)).astype(np.float32))
        bpy.context.view_layer.update()
        now = start_check._pieces(bpy.context, state, [])[0]
        wrong += int((np.sort(split(now.points), axis=1) != np.sort(now.tri, axis=1)).any(axis=1).sum())
        turned_over += int((now.tri != piece.tri).any(axis=1).sum())
    record("M_quads_are_split_as_blender_splits_them", wrong == 0 and turned_over > 50,
           {"wrong": wrong, "split the other way": turned_over})

    # The same function serves a cloth that needs threads, with nothing arranged.
    clean()
    obj, _ = sheet("Panel", 6, 4, lambda u, v: (u, 0.0, v))
    dress([obj])
    bare("Panel", 0.0)
    pattern = mod("core.pattern")
    entry = lambda: row_of("Panel")[1]
    had = pattern.keep_flat_cut(obj, entry(), rest=False).state
    while obj.data.uv_layers:
        obj.data.uv_layers.remove(obj.data.uv_layers[0])
    lying = arrange_ops._local(obj.data).copy()
    curved = lying.copy()
    curved[:, 1] = 3.0 * curved[:, 0] ** 2
    arrange_ops._put_points(obj.data, curved)
    bent = pattern.keep_flat_cut(obj, entry(), rest=False)
    none_made = len(obj.data.uv_layers) == 0
    arrange_ops._put_points(obj.data, lying)
    made = pattern.keep_flat_cut(obj, entry(), rest=False)
    threads = np.zeros((len(lying), 2))
    for loop in obj.data.loops:
        threads[loop.vertex_index] = obj.data.uv_layers.active.uv[loop.index].vector
    warp = float(np.abs(threads[:, 0] - (lying[:, 2] - lying[:, 2].min())).max())
    source = entry().rest_shape_source
    made.back()
    record("N_a_flat_piece_gets_its_threads",
           had == "has" and bent.state == "not_flat" and "Panel" in bent.why and none_made
           and made.state == "made" and made.uv_map == "Cut" and warp < 1e-6 and source == "INITIAL"
           and len(obj.data.uv_layers) == 0 and np.array_equal(arrange_ops._local(obj.data), lying),
           {"had": had, "bent": bent.why, "made": made.uv_map, "warp off": warp, "rest": source})

    clean()
    n = round(math.pi * 0.15 / S)
    body = tube("Tube", 0.12, 0.5)
    # A shirt on the tube, and of the same mesh a leaf 1.5 mm thick, nearly on it at
    # the fold and 8 mm off at its edge, its faces looking into it: a turned sheet.
    shirt = [(-0.24, 0.121), (-0.12, 0.121), (0.0, 0.121), (0.12, 0.121), (0.24, 0.121)]
    ring = [(z, rad) for z, rad in ((0.05, 0.122), (0.02, 0.1255), (-0.01, 0.129), (-0.01, 0.1305), (0.02, 0.127), (0.05, 0.1235))]
    m = 48
    leaf = bpy.data.meshes.new("Leaf")
    leaf.from_pydata([(rad * math.cos(2 * math.pi * k / m), rad * math.sin(2 * math.pi * k / m), z)
                      for z, rad in shirt + ring for k in range(m)], [],
                     [(j * m + k, j * m + (k + 1) % m, (j + 1) * m + (k + 1) % m, (j + 1) * m + k)[::1 if j < len(shirt) else -1]
                      for j in range(len(shirt + ring) - 1) if j != len(shirt) - 1 for k in range(m)])
    leaf = bpy.data.objects.new("Leaf", leaf)
    bpy.context.collection.objects.link(leaf)
    front, fs = sheet("Front", n, 8, lambda u, v: (u - n * S / 2, -0.2, v - 0.08))
    back, bs = sheet("Back", n, 8, lambda u, v: (u - n * S / 2, 0.2, v - 0.08), True)
    dress([front, back], [body, leaf])
    solver.sew_seam("Front", fs["right"], "Back", bs["right"])
    solver.sew_seam("Front", fs["left"], "Back", bs["left"])
    solver.arrange_on()
    co = np.concatenate([arrange_ops._local(bpy.data.objects[q].data) for q in ("Front", "Back")])
    beside = (co[:, 2] > -0.01) & (co[:, 2] < 0.05)
    # Off the leaf's outer face at that height.
    over = np.hypot(co[:, 0], co[:, 1])[beside] - (0.1235 + 0.007 * (0.05 - co[beside, 2]) / 0.06) * math.cos(math.pi / m)
    record("O_cloth_goes_over_a_collar_leaf", found() == NOTHING and beside.sum() > 40 and over.min() > 0.0,
           {"found": found(), "beside the leaf": int(beside.sum()), "off it at least": float(over.min())})
    def stored():
        return [json.loads(p.cross_stitch_json) for p in state_now().merge_pairs]

    def state_now():
        return mod("models.groups").get_addon_data(bpy.context.scene).state

    def nudge(name, by=0.012):
        mesh = bpy.data.objects[name].data
        at = np.array([v.co[:] for v in mesh.vertices])
        way = at[:, 1].mean() - np.array([v.co[1] for v in bpy.data.objects["Back"].data.vertices]).mean()
        at[:, 1] += np.sign(way) * by
        mesh.vertices.foreach_set("co", at.ravel())
        mesh.update()

    def off():
        # How far the stored places are from the vertices they name, in the world.
        far = 0.0
        for p, row in zip(state_now().merge_pairs, stored()):
            for uid, key, part in ((row["source_uuid"], "source_points", slice(0, 3)),
                                   (row["target_uuid"], "target_points", slice(3, 6))):
                obj = mod("core.uuid_registry").get_object_by_uuid(uid)
                at = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
                here = [sum(x * at[i] for i, x in zip(ind[part], w[part])) for ind, w in zip(row["ind"], row["w"])]
                far = max(far, float(np.abs(np.array(here) - np.array(row[key])).max()))
        return far

    def rebuilt_alike():
        before = stored()
        for p in state_now().merge_pairs:
            solver.rebuild_seams(p.object_a, p.object_b)
        return stored() == before

    def three():
        # A middle piece sewn to a finer one, so that ties lie between vertices, and to a third.
        clean()
        left, ls = sheet("Left", 8, 12, lambda u, v: (u - 8 * S - 0.03, v, 0))
        mid, ms = sheet("Mid", 12, 18, lambda u, v: (u, v, 0.02), step=S * 12 / 18)
        right, rs = sheet("Right", 8, 12, lambda u, v: (u + 12 * S * 12 / 18 + 0.04, v, 0))
        dress([left, mid, right])
        solver.sew_seam("Mid", ms["left"], "Left", ls["right"])
        solver.sew_seam("Mid", ms["right"], "Right", rs["left"])

    three()
    sewn, was = stored(), places("Left", "Mid", "Right")
    between = any(0.01 < x < 0.99 for row in sewn for w in row["w"] for x in w)
    bpy.ops.ed.undo_push(message="sewn")
    arranged = bpy.ops.object.tailor_arrange()
    bpy.ops.ed.undo_push(message="arranged")
    after = {"off": off(), "moved": places("Left", "Mid", "Right") != was, "written": stored() != sewn,
             "alike": rebuilt_alike()}
    bpy.ops.ed.undo_push(message="rebuilt")
    bpy.ops.ed.undo()
    bpy.ops.ed.undo()
    back = {"cloth": places("Left", "Mid", "Right") == was, "stitches": stored() == sewn}
    three()
    solver.bring_pieces_together("Mid", "Left", 0)
    brought = {"off": off(), "alike": rebuilt_alike()}
    record("Q_stitches_know_where_they_lie",
           between and arranged == {"FINISHED"} and after["moved"] and after["written"] and after["off"] < 1e-6
           and after["alike"] and all(back.values()) and brought["off"] < 1e-6 and brought["alike"],
           {"after": after, "back": back, "brought": brought, "between": between})

    panels()
    pair = state_now().merge_pairs[0]
    for k in range(len(json.loads(pair.seams_json))):
        solver.update_seam(pair.object_a, pair.object_b, k, welded=True)
    solver.arrange_on()
    row = stored()[0]
    apart = float(np.linalg.norm(np.array(row["source_points"]) - np.array(row["target_points"]), axis=1).max())
    first, clean_now = places("Front", "Back"), found()
    again = solver.arrange_on()
    record("R_welded_seams_are_one_cloth",
           len(row["welded_rows"]) == len(row["ind"]) and apart < 1e-6 and clean_now == NOTHING
           and again["rounds"] == 0 and places("Front", "Back") == first,
           {"apart": apart, "found": clean_now, "again": again})

    panels()
    solver.arrange_on()
    # Farther out by more than Arrange itself leaves a seam open.
    nudge("Front")
    laid, clean_now = places("Front", "Back"), found()
    left = solver.arrange_on()
    core = mod("core.arrange")
    whole = core.arrange_steps

    def worse(*x, **y):
        yield 0.5
        out, rep = yield from whole(*x, **y)
        rep.crossing = 1
        return out, rep

    core.arrange_steps = worse
    try:
        guarded = solver.arrange_on(layers=["Back", "Front"])
    finally:
        core.arrange_steps = whole
    record("S_a_clean_start_is_never_made_worse",
           clean_now == NOTHING and left["rounds"] == 0 and guarded["kept"] and places("Front", "Back") == laid,
           {"found": clean_now, "left": left, "guarded": guarded})

    # Two flat sheets left 0.2 mm apart: the refusal says so, and where.
    panels()
    for name, y in (("Front", -0.5), ("Back", -0.5002)):
        mesh = bpy.data.objects[name].data
        for v in mesh.vertices:
            v.co.y = y
        mesh.update()

    for group in solver.get_groups():
        group.param.use_group_bounding_box_diagonal = False
        group.param.contact_offset = 0.001

    def lazy(pieces, *x, **y):
        yield 0.5
        return [np.array(q.points) for q in pieces], core.Report()

    core.arrange_steps = lazy
    try:
        heard = ""
        try:
            solver.arrange_on()
        except Exception as exc:
            heard = str(exc)
        told_close = all(word in heard for word in ("too close", "Front", "Back", "height"))
    finally:
        core.arrange_steps = whole
    record("T_too_close_is_said_with_its_place", told_close, {"found": found(), "said": heard})

except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(PIECES + _DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
