# File: scenarios/bl_tailor_mode_state.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tailor mode and the seam tools against a scene that changes under them. The
# session and the operator's event handling are driven directly, so no window
# and no GPU are needed. Judged by the merge pairs read back from Blender and
# by what the session holds.
#
#   A. writers_refuse_during_a_job: the functions every surface writes seams
#      through refuse during a bake and on a linked scene, writing nothing.
#   B. buttons_grey_during_a_job: every tailoring button that changes seams or
#      pieces, whatever its name, is grey during a bake.
#   C. pieces_follow_the_scene: a moved, renamed, added or deleted piece is
#      picked where and as it is now.
#   D. seams_follow_the_scene: an action names the seam under the cursor after
#      seams were removed elsewhere.
#   E. sewing_sets_the_active_seam: a sewn seam is the one the panel edits, and
#      the same runs sewn again change it instead of adding one.
#   F. changed_mesh_is_refused_and_removable: a seam of a mesh whose vertex
#      count changed is not rebuilt, and each seam can still be removed. The
#      stitch lines leave the view with the last seam.
#   G. events_elsewhere_pass: keys and clicks over the sidebar or outside the
#      3D view are not taken by the mode.
#   H. mode_ends_when_left_behind: a closed or retyped area, another scene and
#      Edit Mode end the mode.
#   I. release_and_undo: unregistering gives back the timer and status text,
#      and after an undo step the session reads the scene again.
#   J. darts_on_one_piece: a second run of the same piece is B, also when the
#      two meet at their tips; a picked run clicked again is let go and a wrong
#      A gives way to B; notches and Shift+Click find their side by the run.
#   K. pleats_from_the_mode: with Pleats on and off, picking two runs draws the
#      ties, and Sew stores a pleated and a plain seam.
#   L. picks_what_is_seen: only pattern edges within 15 pixels are picked, Alt
#      picks a mesh line, and a nearer piece or another object blocks a pick.
#   M. sewing_ends_notch_and_pleats: neither stays on for the next seam.
#   N. undo_and_redo_are_blenders: each action is one step, and the picks, the
#      notches and the seams follow undo and redo. Find shows ghosts, also from
#      the button while the mode runs; pressed where another scene is shown,
#      it is refused.
#   O. sewn_seam_is_edited: a click selects a seam, in the panel too, and the
#      panel's choice comes back; notches, direction, ease, pleats and fold go
#      to that seam at once; the fold arc is dragged and flipped. Fold welds
#      the pair and says so, and gives Weld back as it was.
#   P. sewing_again_replaces: the same runs, also from the other end or as the
#      other side of one piece, replace the seam, which keeps name and fold; a pleated
#      one takes its direction from the band.
#   Q. found_seams_are_kept_or_dropped: a click drops a ghost and takes it
#      back, Enter sews the kept ones, and nothing when none is kept.
#   R. only_usable_tools_in_one_row: the tools of each state, in one row inside
#      the view at every width, clear of the strip.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True
# It picks what a 3D viewport shows, and a background Blender shows nothing.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback
from types import SimpleNamespace as NS

result.setdefault("errors", [])


def _ribbon(name, x0):
    mesh = bpy.data.meshes.new(name + "_mesh")
    pts = [(0.0, 0.0), (0.0, 0.5), (0.0, 1.0)]
    n = len(pts)
    verts = [(x0 + x, y, 0.0) for x, y in pts] + [(x0 + x + 0.2, y, 0.0) for x, y in pts]
    mesh.from_pydata(verts, [], [(i, n + i, n + i + 1, i + 1) for i in range(n - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


try:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    mod = lambda n: __import__(pkg + "." + n, fromlist=["x"])
    groups = mod("models.groups")
    registry = mod("core.uuid_registry")
    ops = mod("mesh_ops.seam_ops")
    tm = mod("ui.dynamics.tailor_mode")
    bake = mod("ui.dynamics.bake_ops")
    scene = bpy.context.scene

    bpy.ops.object.create_group()
    group = next(groups.iterate_active_object_groups(scene))
    group.object_type = "SHELL"

    def assign(obj):
        item = group.assigned_objects.add()
        item.name = obj.name
        item.uuid = registry.get_or_create_object_uuid(obj)

    a, b, c, d = (_ribbon(n, x) for n, x in (("A", 0.0), ("B", 0.3), ("C", 3.0), ("D", 3.3)))
    for obj in (a, b, c, d):
        assign(obj)
    bpy.context.view_layer.update()
    state = groups.get_addon_data(scene).state

    def stored():
        return [(p.object_a, p.object_b, p.seams_json, p.cross_stitch_json) for p in state.merge_pairs]

    def clean():
        state.merge_pairs.clear()
        state.merge_pairs_index = -1

    def refuses(fn):
        try:
            fn()
        except ValueError as exc:
            return str(exc)
        return ""

    run = [0, 1, 2]

    # ----- A, B -----------------------------------------------------
    pair, _ = ops.add_seam(scene, a, run, b, run)
    held = stored()
    where = tuple(a.location)
    finished = __import__(pkg + ".mesh_ops.finished_ops", fromlist=["x"])
    finished.add_finished_view(scene)      # its bin button is live only then
    for obj in scene.objects:
        obj.select_set(obj.name in ("A", "B"))
    bpy.context.view_layer.objects.active = a
    buttons = sorted(n for n in dir(bpy.ops.object) if n.startswith("tailor_"))
    reads = {"tailor_pick_garment", "tailor_mode", "tailor_activate_seam"}
    b.data.uv_layers.new(name="UVMap")
    for loop in b.data.loops:
        b.data.uv_layers[0].uv[loop.index].vector = b.data.vertices[loop.vertex_index].co.xy
    # The buttons of a trimming are live while one is active, in the 3D view.
    trimming = bpy.data.objects.new("Trimming", bpy.data.meshes.new("Trimming"))
    trimming.data.from_pydata([(0, 0, 0), (0.01, 0, 0), (0, 0.01, 0)], [], [(0, 1, 2)])
    scene.collection.objects.link(trimming)
    a.data.uv_layers.new(name="UVMap") if not a.data.uv_layers else None
    for loop in a.data.loops:
        a.data.uv_layers[0].uv[loop.index].vector = a.data.vertices[loop.vertex_index].co.xy
    __import__(pkg + ".mesh_ops.fasten_ops", fromlist=["x"]).fasten(scene, trimming, a, 0)
    __import__(pkg + ".mesh_ops.tack_ops", fromlist=["x"]).add(scene, a, 0, b, 0)
    window = bpy.context.window_manager.windows[0]
    view = next(area for area in window.screen.areas if area.type == "VIEW_3D")

    def live(name):
        bpy.context.view_layer.objects.active = trimming if "fasten" in name else a
        # Fold, Topstitch and Turned Edge are asked where they work, in Edit Mode.
        if name in ("tailor_set_fold_lines", "tailor_topstitch", "tailor_bar_tack", "tailor_buttonhole", "tailor_turn_edge", "tailor_plain_edge"):
            bpy.ops.object.mode_set(mode="EDIT")
        # Its button is of a simulated trimming.
        if name == "tailor_trim_thread":
            trimming["ppf_simulated_trim"] = "{}"
            bpy.context.view_layer.objects.active = trimming
        try:
            with bpy.context.temp_override(window=window, area=view):
                return getattr(bpy.ops.object, name).poll()
        finally:
            trimming.pop("ppf_simulated_trim", None)
            if name in ("tailor_set_fold_lines", "tailor_topstitch", "tailor_bar_tack", "tailor_buttonhole", "tailor_turn_edge", "tailor_plain_edge"):
                bpy.ops.object.mode_set(mode="OBJECT")
            bpy.context.view_layer.objects.active = a

    idle = {n: live(n) for n in buttons if n not in reads}
    bake._bake_job["active"] = True
    try:
        said = [
            refuses(lambda: ops.add_seam(scene, c, run, d, run)),
            refuses(lambda: ops.update_seam(scene, pair, 0, name="During")),
            refuses(lambda: ops.remove_seam(scene, pair, 0)),
            refuses(lambda: ops.bring_pieces_together(scene, pair, 0)),
        ]
        busy = {n: live(n) for n in idle}
    finally:
        bake._bake_job["active"] = False
    finished.remove_finished_view(scene)
    bpy.data.objects.remove(trimming)
    state.tacks.clear()
    linked = NS(is_editable=False, name="Linked")
    said.append(refuses(lambda: ops.add_seam(linked, c, run, d, run)))
    mcp_check(result, "A_writers_refuse_during_a_job",
              all("ake" in s for s in said[:4]) and "linked" in said[4]
              and stored() == held and tuple(a.location) == where,
              {"said": said})
    wrong = [n for n in idle
             if n != "tailor_mode" and ((busy[n]) or (not idle[n] and n != "tailor_add_notch"))]
    mcp_check(result, "B_buttons_grey_during_a_job", len(idle) >= 15 and not wrong,
              {"wrong": wrong, "idle": idle, "busy": busy})

    # ----- C --------------------------------------------------------
    clean()
    session = tm.TailorSession(scene)

    def hit(x):
        got = session.raycast((x + 0.1, 0.25, 5.0), (0.0, 0.0, -1.0))
        return got[0] if got else None

    seen = {}
    b.location.y = 10.0
    bpy.context.view_layer.update()
    session.sync()
    got = session.raycast((0.4, 10.25, 5.0), (0.0, 0.0, -1.0))
    seen["moved"] = [hit(0.3), got[0] if got else None]
    b.location.y = 0.0
    d.name = "Renamed"
    bpy.context.view_layer.update()
    session.sync()
    seen["renamed"] = hit(3.3)
    e = _ribbon("E", 6.0)
    assign(e)
    bpy.context.view_layer.update()
    session.sync()
    seen["added"] = hit(6.0)
    bpy.data.objects.remove(e)
    session.sync()
    seen["deleted"] = hit(6.0)
    d.name = "D"
    session.sync()
    mcp_check(result, "C_pieces_follow_the_scene",
              seen == {"moved": [None, "B"], "renamed": "Renamed", "added": "E", "deleted": None},
              seen)

    # ----- D --------------------------------------------------------
    clean()
    ops.add_seam(scene, a, run, b, run, name="first")
    ops.add_seam(scene, a, [3, 4, 5], b, [3, 4, 5], name="second")
    ops.add_seam(scene, c, run, d, run, name="third")
    session.sync()
    session.hover_seam = 2
    ops.remove_seam(scene, state.merge_pairs[0], 0)  # the panel, meanwhile
    session.sync()
    removed = session.remove_seam()
    left = [s["name"] for p in state.merge_pairs for s in ops.read_seams(p)]
    mcp_check(result, "D_seams_follow_the_scene",
              removed == "third" and left == ["second"], {"removed": removed, "left": left})

    # ----- E --------------------------------------------------------
    clean()
    session = tm.TailorSession(scene)

    def side_run(name):
        # The edge of the side that faces the other piece of the pair.
        return name, session.pieces[name].edge_between(*{"A": (3, 4), "B": (0, 1), "C": (3, 4), "D": (0, 1)}[name])

    def sew(x, y):
        session.click_run(side_run(x.name))
        session.click_run(side_run(y.name))
        return session.sew()

    def active():
        pair = state.merge_pairs[state.merge_pairs_index]
        return pair.object_a, pair.seams_index

    names = [sew(a, b), sew(c, d)]
    first = active()
    names.append(sew(a, b))
    again = active()
    ops.add_seam(scene, c, [0, 1, 2], d, [3, 4, 5], name="panel")
    session.sync()
    seam = ops.read_seams(state.merge_pairs[1])[0]
    session.clear()
    session.side_a = tm._Side("C", seam["a"], False, 1)
    session.side_b = tm._Side("D", seam["b"], False, 1)
    session.update_preview()
    session.sew()
    counts = [len(ops.read_seams(p)) for p in state.merge_pairs]
    mcp_check(result, "E_sewing_sets_the_active_seam",
              names == ["Seam 1"] * 3 and first == ("C", 0) and again == ("A", 0)
              and active() == ("C", 0) and counts == [1, 2],
              {"names": names, "first": first, "again": again, "last": active(), "counts": counts})

    # ----- K --------------------------------------------------------
    clean()
    session = tm.TailorSession(scene)
    k = {}
    for on in (True, False):
        if session.pleated != on:
            session.toggle_pleats()
        for piece in (a, b):
            session.click_run(side_run(piece.name))
        drawn = session.preview is not None and len(session.preview["segments"]) > 0
        session.sew()
        k[on] = [drawn, ["at" in seam for p in state.merge_pairs for seam in ops.read_seams(p)]]
        clean()
        session.sync()
    mcp_check(result, "K_pleats_from_the_mode",
              k == {True: [True, [True]], False: [True, [False]]}, {"k": str(k)})

    # ----- F --------------------------------------------------------
    clean()
    ops.add_seam(scene, a, [1, 2], b, [1, 2], name="one")
    ops.add_seam(scene, a, [4, 5], b, [4, 5], name="two")
    pair = state.merge_pairs[0]
    mesh_copy = a.data.copy()
    bm = bmesh.new()
    bm.from_mesh(a.data)
    bm.verts.ensure_lookup_table()
    bm.verts.new((0.0, 2.0, 0.0))
    bm.to_mesh(a.data)
    bm.free()
    said = refuses(lambda: ops.rebuild_pair(scene, pair))
    problem = ops.seam_problem(scene, pair)
    ops.remove_seam(scene, pair, 0)
    after_one = (len(ops.read_seams(pair)), pair.cross_stitch_json)
    ops.remove_seam(scene, pair, 0)
    # The view is told to draw again when the last seam goes, also from a pair
    # that can be built.
    ops.add_seam(scene, c, run, d, run)
    drawn = state.overlay_version
    ops.remove_seam(scene, state.merge_pairs[1], 0)
    redrawn = state.overlay_version > drawn and state.merge_pairs[1].cross_stitch_json == ""
    mcp_check(result, "F_changed_mesh_is_refused_and_removable",
              "had 6 vertices" in said and "had 6" in (problem or "")
              and after_one == (1, "") and ops.read_seams(pair) == [] and redrawn,
              {"redrawn": redrawn, "said": said, "problem": problem, "after_one": after_one})
    old = a.data
    a.data = mesh_copy
    bpy.data.meshes.remove(old)

    # ----- J --------------------------------------------------------
    clean()
    # A square with a lens cut out: its two sides share both tips, 8 and 11.
    mesh = bpy.data.meshes.new("Dart_mesh")
    mesh.from_pydata(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0), (1, 3, 0), (0, 3, 0), (0, 2, 0), (0, 1, 0),
         (0.5, 0.5, 0), (0.45, 1, 0), (0.45, 2, 0), (0.5, 2.5, 0), (0.55, 2, 0), (0.55, 1, 0)], [],
        [(0, 1, 8), (0, 8, 9, 7), (7, 9, 10, 6), (6, 10, 11, 5), (5, 11, 4),
         (4, 11, 12, 3), (3, 12, 13, 2), (2, 13, 8, 1)])
    dart = bpy.data.objects.new("Dart", mesh)
    dart.location.x = 10.0
    scene.collection.objects.link(dart)
    assign(dart)
    bpy.context.view_layer.update()
    session = tm.TailorSession(scene)

    def click(face, x, y, **kw):
        piece = session.pieces["Dart"]
        at = (10.0 + x, y, 0.0)
        if session.notch_mode:
            return session.click_notch(("Dart", piece.nearest_vertex(face, at)))
        return session.click_run(("Dart", piece.edge_at(face, at)), **kw)

    def picks():
        return [None if q is None else sorted(q.verts) for q in (session.side_a, session.side_b)]

    left, right = [8, 9, 10, 11], [8, 11, 12, 13]
    j = {}
    click(2, 0.45, 1.5)
    j["slot"] = session.slot_for(
        session.run_at("Dart", session.pieces["Dart"].edge_at(6, (10.55, 1.5, 0.0))))
    j["refused"] = click(6, 0.55, 1.5)
    j["both"] = picks()
    j["gap"] = session.preview["gap"] if session.preview else None
    click(2, 0.45, 1.5)      # the wrong A again: B takes its place
    j["promoted"] = picks()
    click(6, 0.55, 1.5)      # and the last one: nothing is picked
    j["empty"] = picks()
    click(2, 0.45, 1.5)
    click(6, 0.55, 1.5)
    session.notch_mode = True
    click(2, 0.45, 1.0)
    j["half"] = [session.pending[k] is not None for k in "AB"]
    click(6, 0.55, 1.0)
    j["notches"] = [(session.side_a.chain()[i], session.side_b.chain()[k]) for i, k in session.notches]
    session.notch_mode = False
    session.sew()
    pair = state.merge_pairs[0]
    seam = ops.read_seams(pair)[0]
    j["sewn"] = [pair.object_a, pair.object_b, sorted(seam["a"]), sorted(seam["b"])]
    session.hover_seam = 0
    session.remove_seam()
    j["removed"] = len(ops.read_seams(pair))
    # Shift+Click: the run the edge continues grows, and not into the other one.
    session.side_a = tm._Side("Dart", [8, 9], False, 1)
    session.side_b = tm._Side("Dart", [13, 12], False, 1)
    click(2, 0.45, 1.5, extend=True)
    click(5, 0.52, 2.3, extend=True)
    j["extended"] = picks()
    session.side_b = tm._Side("Dart", [10, 11], False, 1)
    j["shared"] = click(3, 0.47, 2.25, extend=True)
    mcp_check(result, "J_darts_on_one_piece",
              j == {"slot": "B", "refused": "", "both": [left, right], "gap": "ok",
                    "promoted": [right, None], "empty": [None, None], "half": [True, False],
                    "notches": [(9, 13)], "sewn": ["Dart", "Dart", left, right], "removed": 0,
                    "extended": [[8, 9, 10], [11, 12, 13]],
                    "shared": "That edge does not continue the run"}, j)
    bpy.data.objects.remove(dart)
    clean()

    # ----- G, H -----------------------------------------------------
    clean()
    session = tm.TailorSession(scene)
    region = NS(type="WINDOW", x=0, y=0, width=1000, height=800)
    side = NS(type="UI", x=700, y=0, width=300, height=800)
    area = NS(type="VIEW_3D", x=0, y=0, width=1000, height=800, regions=[region, side], tag_redraw=lambda: None,
              spaces=NS(active=NS(region_3d=None)))
    Fake = type("Fake", (), {
        k: v for k, v in tm.OBJECT_OT_TailorMode.__dict__.items()
        if k in ("_modal", "_inside", "_left_behind", "_finish", "_act", "_KEYS", "_mouse", "_view", "_step", "_write_step", "_bring",
                 "_header", "_drag", "_enters_ghosts", "_over", "_work", "_long", "_find", "_sync")
    })
    said = []
    # A long action of the mode (Find Seams) goes on over timer events where it
    # does not end in its first slice, and none fires while this driver runs.
    stepped = __import__(pkg + ".core.stepped", fromlist=["Runner"])
    stepped.Runner.advance.__defaults__ = (float("inf"),)
    op = Fake()
    op._session, op._area = session, area
    op.report = lambda level, text: said.append(text)

    def ctx(**over):
        got = dict(window=NS(screen=NS(areas=[area]), cursor_set=lambda _c: None),
                   scene=scene, edit_object=None, mode="OBJECT")
        got.update(over)
        return NS(**got)

    def event(kind, x, y):
        return NS(type=kind, value="PRESS", mouse_x=x, mouse_y=y,
                  ctrl=False, shift=False, alt=False, oskey=False)

    took = {
        "key_inside": op._modal(ctx(), event("S", 100, 100)),
        "key_sidebar": op._modal(ctx(), event("F", 800, 100)),
        "key_outside": op._modal(ctx(), event("F", 1500, 100)),
        "click_sidebar": op._modal(ctx(), event("LEFTMOUSE", 800, 100)),
        "right_outside": op._modal(ctx(), event("RIGHTMOUSE", 1500, 100)),
    }
    mcp_check(result, "G_events_elsewhere_pass",
              took.pop("key_inside") == {"RUNNING_MODAL"} and not session.suggestions
              and all(v == {"PASS_THROUGH"} for v in took.values()),
              {k: sorted(v) for k, v in took.items()})

    # ----- L, M -----------------------------------------------------
    # A camera 5 above the pieces, looking down: 80 pixels to the unit at z 0.
    from mathutils import Matrix
    look = Matrix.Translation((-1.0, -0.5, -5.0))
    far, near = 100.0, 0.1
    window_matrix = Matrix(((0.8, 0, 0, 0), (0, 1.0, 0, 0),
                            (0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)),
                            (0, 0, -1, 0)))
    rv3d = NS(view_matrix=look, window_matrix=window_matrix, perspective_matrix=window_matrix @ look,
              is_perspective=True, view_perspective="PERSP")
    area.spaces.active.region_3d = rv3d
    region.data = rv3d

    def at(x, y):
        return 500 + (x - 1.0) * 80, 400 + (y - 0.5) * 80

    def mouse(kind, x, y, dx=0.0, **keys):
        px, py = at(x, y)
        e = event(kind, px + dx, py)
        for key, value in keys.items():
            setattr(e, key, value)
        return op._modal(ctx(), e)

    def lit():
        return None if session.hover is None else [session.hover[0], sorted(session.hover[2].verts)]

    seen = {}
    for name, move in (("on", {}), ("off_14", {"dx": -14.0}), ("off_17", {"dx": -17.0})):
        mouse("MOUSEMOVE", 0.0, 0.25, **move)
        seen[name] = lit()
    mouse("MOUSEMOVE", 0.1, 0.49, alt=True)       # the line across the middle
    seen["alt"] = lit()
    b.location.z = 1.0                              # a piece above A's far side
    bpy.context.view_layer.update()
    mouse("TIMER", 0, 0)
    mouse("MOUSEMOVE", 0.19, 0.25)
    seen["under_cloth"] = session.pick(op._view(), session.mouse)
    b.location.z = 0.0
    cover = _ribbon("Cover", -0.05)
    cover.location.z = 0.5
    bpy.context.view_layer.update()
    mouse("TIMER", 0, 0)
    mouse("MOUSEMOVE", 0.0, 0.25)
    seen["under_other"] = lit()
    cover.location.z = -0.5
    bpy.context.view_layer.update()
    mouse("MOUSEMOVE", 0.0, 0.25)
    seen["over_other"] = lit()
    bpy.data.objects.remove(cover)
    mouse("TIMER", 0, 0)
    left_run = ["A", [0, 1, 2]]
    mcp_check(result, "L_picks_what_is_seen",
              seen.pop("under_cloth") != ("A", session.pieces["A"].edge_between(3, 4))
              and seen == {"on": left_run, "off_14": left_run, "off_17": None, "alt": ["A", [1, 4]],
                           "under_other": None, "over_other": left_run}, seen)

    said.clear()
    mouse("LEFTMOUSE", 0.2, 0.25, dx=-5.0)
    mouse("LEFTMOUSE", 0.3, 0.25, dx=5.0)
    both = session.step()
    mouse("N", 0.6, 0.25)
    mouse("LEFTMOUSE", 0.2, 0.5, dx=-3.0)
    mouse("LEFTMOUSE", 0.3, 0.5, dx=3.0)
    placed = list(session.notches)
    was_on = session.notch_mode
    mouse("RET", 0.6, 0.25)
    after = [session.notch_mode, session.pleated, session.step(), len(session.committed)]
    mouse("LEFTMOUSE", 0.0, 0.25)                   # picks again, and asks for no point
    mcp_check(result, "M_sewing_ends_notch_and_pleats",
              both == 2 and placed == [(1, 1)] and was_on and after == [False, False, 0, 1]
              and session.step() == 1 and not session.message_is_error,
              {"both": both, "placed": placed, "after": after, "said": said, "message": session.message})

    other = bpy.data.scenes.new("Other")
    ends = {}
    for name, over, kind in (
        ("closed", {"window": NS(screen=NS(areas=[]))}, "VIEW_3D"),
        ("retyped", {}, "OUTLINER"),
        ("scene", {"scene": other}, "VIEW_3D"),
        ("edit", {"mode": "EDIT_MESH"}, "VIEW_3D"),
    ):
        area.type = kind
        said.clear()
        ends[name] = (sorted(op._modal(ctx(**over), event("TIMER", 0, 0))), len(said))
    area.type = "VIEW_3D"
    bpy.data.scenes.remove(other)
    mcp_check(result, "H_mode_ends_when_left_behind",
              all(v == (["CANCELLED", "PASS_THROUGH"], 1) for v in ends.values()), ends)

    # ----- O --------------------------------------------------------
    clean()
    session.clear()
    ops.add_seam(scene, a, [3, 4, 5], b, run, name="near")
    ops.add_seam(scene, c, [3, 4, 5], d, run, name="other")
    mouse("TIMER", 0, 0)

    def seam_of(i=0):
        return ops.read_seams(state.merge_pairs[i])[0]

    o = {"none": session.editing}
    mouse("LEFTMOUSE", 0.25, 0.25)
    o["selected"] = [session.selected()["name"], active(), session.side_a.name, session.side_b.name]
    state.merge_pairs_index = 1                 # the panel's list
    mouse("TIMER", 0, 0)
    o["panel"] = [session.selected()["name"], session.side_a.name]
    mouse("LEFTMOUSE", 0.25, 0.25)
    mouse("N", 0.6, 0.25)
    mouse("LEFTMOUSE", 0.2, 0.5, dx=-3.0)
    mouse("LEFTMOUSE", 0.3, 0.5, dx=3.0)
    mouse("N", 0.6, 0.25)
    o["notch"] = [[list(n) for n in seam_of()["notches"]], session.notch_mode, len(ops.read_seams(state.merge_pairs[0]))]
    was = seam_of()["reverse"]
    mouse("R", 0.6, 0.25)
    turned = seam_of()["reverse"]
    mouse("R", 0.6, 0.25)
    o["reverse"] = [turned != was, seam_of()["reverse"] == was]
    mouse("E", 0.6, 0.25)
    o["ease"] = seam_of()["ease"] != "uniform"
    mouse("P", 0.6, 0.25)
    o["pleats"] = ["at" in seam_of()]
    mouse("P", 0.6, 0.25)
    o["pleats"].append("at" in seam_of())

    def folded():
        return [seam_of()["fold_angle"], state.merge_pairs[0].weld, session.message, session.message_icon]

    o["fold"] = []
    for weld in (False, True):
        state.merge_pairs[0].weld = weld
        mouse("TIMER", 0, 0)
        for _ in range(2):
            mouse("D", 0.6, 0.25)
            o["fold"].append(folded())
    mouse("D", 0.6, 0.25)

    def arc_end():
        view = op._view()
        return view.project(session.fold_arc(session.selected(), view)[0][-1])[0][1]

    def turned_to(degrees):
        view = op._view()
        point, away, front, radius = session.selected()["frame"]
        radius = max(radius, tm.FOLD_PIXELS * tm._scale() * view.pixel(point))
        t = np.radians(degrees)
        return view.project([point + radius * (np.sin(t) * front - np.cos(t) * away)])[0][0]

    def pointer(kind, xy, value="PRESS"):
        e = event(kind, *xy)
        e.value = value
        op._modal(ctx(), e)

    end = arc_end()
    pointer("LEFTMOUSE", end)
    pointer("MOUSEMOVE", end + 1.0)             # a click trembles
    pointer("LEFTMOUSE", end, "RELEASE")
    o["flipped"] = seam_of()["fold_angle"]
    mouse("D", 0.6, 0.25)
    mouse("D", 0.6, 0.25)
    pointer("LEFTMOUSE", arc_end())
    pointer("MOUSEMOVE", turned_to(45))
    held_at = [session.fold_drag[1], seam_of()["fold_angle"]]
    pointer("LEFTMOUSE", turned_to(45), "RELEASE")
    o["dragged"] = [*held_at, seam_of()["fold_angle"]]
    pointer("LEFTMOUSE", arc_end())
    pointer("MOUSEMOVE", turned_to(120))
    pointer("ESC", turned_to(120))
    o["let_go"] = [session.fold_drag, seam_of()["fold_angle"], session.selected()["name"]]
    mouse("LEFTMOUSE", 1.8, 0.9)                # beside everything
    o["beside"] = [session.editing, session.side_a]
    mouse("LEFTMOUSE", 0.25, 0.25)
    mouse("X", 0.6, 0.25)
    o["removed"] = sum(len(ops.read_seams(p)) for p in state.merge_pairs)
    mcp_check(result, "O_sewn_seam_is_edited",
              o == {"none": None, "selected": ["near", ("A", 0), "A", "B"], "panel": ["other", "C"],
                    "notch": [[[1, 1]], False, 1], "reverse": [True, True], "ease": True,
                    "pleats": [True, False],
                    "fold": [[90.0, True, "Bends as One is on", "bend_one"],
                             [0.0, False, "Bends as One is off", "bend_one"],
                             [90.0, True, "", None], [0.0, True, "", None]],
                    "flipped": -90.0, "dragged": [45.0, 90.0, 45.0], "let_go": [None, 45.0, "near"],
                    "beside": [None, None], "removed": 1}, o)

    # ----- P --------------------------------------------------------
    clean()
    p = {}
    pair, _ = ops.add_seam(scene, a, [3, 4, 5], b, run, name="kept", fold_angle=60)
    for name, args in (("same", (a, [3, 4, 5], b, run)), ("back", (a, [5, 4, 3], b, run)),
                       ("both", (a, [5, 4, 3], b, run[::-1])), ("swapped", (b, run, a, [3, 4, 5]))):
        ops.add_seam(scene, *args, stride=2)
        s = ops.read_seams(pair)
        # The first vertex of A is tied to the end of B that lies beside it.
        end_b = s[0]["b"][-1 if s[0]["reverse"] else 0]
        beside = abs(a.data.vertices[s[0]["a"][0]].co.y - b.data.vertices[end_b].co.y) < 1e-6
        p[name] = [len(s), s[0]["name"], s[0]["fold_angle"], s[0]["stride"], beside]
    # Pleated over it, from the other end of B: the direction is the band's.
    ops.add_seam(scene, a, [3, 4, 5], b, run[::-1], pleated=True)
    s = ops.read_seams(pair)
    p["pleated"] = [len(s), s[0]["name"], s[0]["fold_angle"], s[0]["b"], s[0]["reverse"], s[0].get("at")]
    clean()
    pair, _ = ops.add_seam(scene, a, [0, 1, 2], a, [3, 4, 5], name="tube")
    ops.add_seam(scene, a, [3, 4, 5], a, [0, 1, 2])
    p["tube"] = [len(ops.read_seams(pair)), ops.read_seams(pair)[0]["name"], ops.read_seams(pair)[0]["a"]]
    mcp_check(result, "P_sewing_again_replaces",
              p == {**dict.fromkeys(("same", "back", "both", "swapped"), [1, "kept", 60.0, 2, True]),
                    "pleated": [1, "kept", 60.0, [2, 1, 0], True, [0.0, 0.5, 1.0]],
                    "tube": [1, "tube", [3, 4, 5]]}, p)

    # ----- Q --------------------------------------------------------
    clean()
    tm._live["session"] = session                   # a run of a mode that was left says nothing
    session.clear()
    mouse("TIMER", 0, 0)
    mouse("F", 0.6, 0.25)
    q = {"found": len(session.suggestions) > 1 and all(g["keep"] for g in session.suggestions)}

    def mark(i):
        ties = session.suggestions[i]["segments"]
        return op._view().project([ties[len(ties) // 2][0]])[0][0]

    n = len(session.suggestions)
    for i in range(n):
        pointer("LEFTMOUSE", mark(i))
    q["dropped"] = sum(g["keep"] for g in session.suggestions)
    said.clear()
    mouse("RET", 0.6, 0.25)
    q["refused"] = [len(state.merge_pairs), len(said), len(session.suggestions) == n]
    pointer("LEFTMOUSE", mark(0))
    wanted = [session.suggestions[0][key] for key in ("object_a", "object_b")]
    # The pointer is still on the sidebar, where Find Seams was pressed: there
    # Enter sews the ghosts, and every other key is the sidebar's.
    beside = [op._modal(ctx(), event(key, 800, 400)) for key in ("F", "RET")]
    q["beside"] = [sorted(done) for done in beside]
    q["sewn"] = [[m.object_a, m.object_b, len(ops.read_seams(m))] for m in state.merge_pairs] == [[*wanted, 1]]
    q["over"] = [len(session.suggestions), session.editing]
    mouse("F", 0.6, 0.25)
    mouse("RIGHTMOUSE", 0.6, 0.25)
    q["let_go"] = len(session.suggestions)
    tm._live["session"] = None
    mcp_check(result, "Q_found_seams_are_kept_or_dropped",
              q == {"found": True, "dropped": 0, "refused": [0, 1, True], "sewn": True, "over": [0, None],
                    "let_go": 0, "beside": [["PASS_THROUGH"], ["RUNNING_MODAL"]]}, q)

    # ----- R --------------------------------------------------------
    clean()
    session.clear()
    session.sync()
    rows, bad = {}, []

    def look_at(name):
        rows[name] = session.tools()
        for width in (1900, 1000, 640, 460):
            for left_inset in (0, 40):
                strip, tools = tm.band_layout(session, width, 1.0, (left_inset, 0, 0, 0))
                row = [t[1:] for t in tools]
                if (len({(t[1], t[3]) for t in row}) != 1
                        or any(p[2] > n[0] + 0.01 for p, n in zip(row, row[1:]))
                        or row[-1][2] > width or row[0][0] < left_inset or strip[2] > width
                        or row[0][0] < strip[2] and row[0][1] < strip[3]):
                    bad.append([name, width, left_inset])

    look_at("idle")
    session.click_run(side_run("A"))
    look_at("one")
    session.click_run(side_run("B"))
    look_at("both")
    session.sew()
    look_at("seam")
    session.find_suggestions()
    look_at("found")
    session.suggestions = []
    session.clear()
    mcp_check(result, "R_only_usable_tools_in_one_row",
              not bad and rows == {
                  "idle": ["find", "leave"], "one": ["clear", "leave"],
                  "both": ["notch", "auto", "reverse", "ease", "pleat", "swap", "clear", "leave"],
                  "seam": ["notch", "auto", "reverse", "ease", "pleat", "fold", "bring", "remove", "leave"],
                  "found": ["clear", "leave"]}, {"rows": rows, "bad": bad})
    clean()

    # ----- I --------------------------------------------------------
    calls = []
    tm._install_draw(session, area)
    tm._live["modal"] = (
        NS(event_timer_remove=lambda _t: calls.append("timer")), None,
        NS(cursor_set=calls.append),
        NS(status_text_set=lambda t: calls.append("status:%s" % t)))
    for handler in list(bpy.app.handlers.undo_post):
        if handler is tm._on_step:
            handler(scene)
    session.clear()
    session.store_picks()
    session.side_a = tm._Side("A", run, False, 1)
    session.sync()
    reread = session.side_a is None and set(session.pieces) == {"A", "B", "C", "D"}
    tm.unregister()
    tm.register()
    mcp_check(result, "I_release_and_undo",
              reread and calls == ["timer", "status:None", "DEFAULT"]
              and tm._live["session"] is None and tm._live["modal"] is None
              and tm._on_step not in bpy.app.handlers.undo_post,
              {"reread": reread, "calls": calls})

    # ----- N --------------------------------------------------------
    # Undo reads the file again: nothing of the scene is held across it.
    clean()
    bpy.ops.ed.undo_push(message="before")
    session = tm.TailorSession(bpy.context.scene)
    op._session = session
    tm._install_draw(session, area)
    op._step(session, "start")

    def now():
        op._modal(ctx(scene=bpy.context.scene), event("TIMER", 0, 0))
        pairs = groups.get_addon_data(bpy.context.scene).state.merge_pairs
        return [session.step(), len(session.notches), sum(len(ops.read_seams(p)) for p in pairs),
                len(session.committed), len(session.suggestions) > 0, session.editing is not None,
                sum(s["fold_angle"] for p in pairs for s in ops.read_seams(p))]

    def act(kind, x, y, **keys):
        px, py = at(x, y)
        e = event(kind, px, py)
        op._modal(ctx(scene=bpy.context.scene), e)
        states.append(now())

    states = [now()]
    act("LEFTMOUSE", 0.18, 0.25)
    act("LEFTMOUSE", 0.32, 0.25)
    act("K", 0.6, 0.25)            # no corners to notch: nothing changes, no step
    states.pop()
    act("RET", 0.6, 0.25)
    act("D", 0.6, 0.25)
    act("F", 0.6, 0.25)
    want = [[0, 0, 0, 0, False, False, 0], [1, 0, 0, 0, False, False, 0], [2, 0, 0, 0, False, False, 0],
            [0, 0, 1, 1, False, True, 0], [0, 0, 1, 1, False, True, 90.0], [0, 0, 1, 1, True, False, 90.0]]
    back, forth = [], []
    for _ in states[1:]:
        bpy.ops.ed.undo()
        back.append(now())
    for _ in states[1:]:
        bpy.ops.ed.redo()
        forth.append(now())
    session.suggestions = []
    tm._live["mode"] = op
    button = NS(find=True, _step=op._step, report=op.report)
    # A second window can show another scene while the mode runs on this one.
    elsewhere = bpy.data.scenes.new("Elsewhere")
    from_elsewhere = tm.OBJECT_OT_TailorMode.invoke(button, NS(scene=elsewhere), None)
    searched_elsewhere = len(session.suggestions)
    bpy.data.scenes.remove(elsewhere)
    from_button = tm.OBJECT_OT_TailorMode.invoke(button, NS(scene=bpy.context.scene), None)
    mcp_check(result, "N_undo_and_redo_are_blenders",
              states == want and back == want[-2::-1] and forth == want[1:]
              and from_button == {"FINISHED"} and len(session.suggestions) > 0
              and from_elsewhere == {"CANCELLED"} and searched_elsewhere == 0,
              {"states": states, "back": back, "forth": forth, "button": sorted(from_button),
               "elsewhere": [sorted(from_elsewhere), searched_elsewhere]})
    tm._remove_draw()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport bmesh\nimport numpy as np\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 90.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
