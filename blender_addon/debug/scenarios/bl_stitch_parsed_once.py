# File: scenarios/bl_stitch_parsed_once.py
# Code: Claude Code
# Review: Ryoichi Ando
# License: GPL-3.0-or-later
#
# A stored stitch is parsed once per stored string, counted: the panel's
# reason line, the row count, the viewport overlay and the post-snap join all
# run on every redraw, object move or fetched frame, and a large stitch takes
# seconds to parse.
#
#   A. a_snap_leaves_nothing_to_parse: after Snap, none of the four parses the
#      string, however often they run, and what the snap kept is what parsing
#      the string gives.
#   B. each_change_of_the_string_is_seen: an edit by a script, a re-snap and
#      (where there is an undo history) undo and redo are each drawn, joined
#      and explained as the string they leave says, parsed once at most.
#   C. a_removed_pair_is_forgotten.
#   D. the_load_check_leaves_nothing_to_parse: the migration check a file load
#      runs keeps what it parsed, and still finds a stitch that names its
#      objects.
#
# The overlay's GPU calls are replaced by a recorder, so this runs headless.
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, json, traceback
import numpy as np
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def module(name):
    return __import__(pkg + "." + name, fromlist=["x"])


def flow():
    api = module("ops.api").solver
    groups_mod = module("models.groups")
    uuids = module("core.uuid_registry")
    pins = module("ui.dynamics.overlay_geometry.pins")
    merge_ops = module("mesh_ops.merge_ops")
    client = module("core.client")
    stitch_cache = module("core.stitch_cache")

    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    def grid(name, location, cuts, size=2.0):
        bpy.ops.mesh.primitive_grid_add(
            x_subdivisions=cuts, y_subdivisions=cuts, location=location,
            size=size)
        ob = bpy.context.active_object
        ob.name = name
        return ob

    cloth = api.create_group("Cloth", "SHELL")
    first = grid("First", (0.0, 0.0, 0.0), 11)
    second = grid("Second", (0.013, 0.021, 0.0015), 8)
    cloth.add(first.name)
    cloth.add(second.name)
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    state = groups_mod.get_addon_data(scene).state
    ua = uuids.get_or_create_object_uuid(first)
    ub = uuids.get_or_create_object_uuid(second)

    stored = set()
    parses = []
    real_loads = json.loads

    def loads(text, *args, **kwargs):
        if text in stored:
            parses.append(len(text))
        return real_loads(text, *args, **kwargs)

    drawn = []
    real_gpu, real_batch = pins.gpu, pins.batch_for_shader

    class Gpu:
        class shader:
            @staticmethod
            def from_builtin(name):
                return name

    def batch(shader, kind, data):
        drawn.append(np.asarray(data["pos"], dtype=np.float32))
        return kind

    def world(ob):
        return np.array(
            [tuple(ob.matrix_world @ v.co) for v in ob.data.vertices])

    def expected_dots(stitch):
        # Source dots then target dots, by a plain loop over the rows.
        a, b = world(first), world(second)
        sources, targets = [], []
        for row, w in zip(stitch["ind"], stitch["w"]):
            if not (0 <= row[0] < len(a) and all(0 <= i < len(b) for i in row[3:6])):
                continue
            sources.append(a[row[0]])
            targets.append(sum(w[k] * b[row[k]] for k in (3, 4, 5)))
        return np.array(sources + targets, dtype=np.float32).reshape(-1, 3)

    def expected_join(stitch, poses):
        out = {uid: arr.copy() for uid, arr in poses.items()}
        for row, w in zip(stitch["ind"], stitch["w"]):
            if row[0] >= len(out[ua]) or any(i >= len(out[ub]) for i in row[3:6]):
                continue
            out[ua][row[0]] = sum(w[k] * poses[ub][row[k]] for k in (3, 4, 5))
        return out

    def use():
        # One redraw and one fetched frame's worth of the four readers, with
        # what each answers.
        pair = state.merge_pairs[0]
        reason = merge_ops.merge_pair_problem(scene, pair)
        rows = merge_ops.pair_stitch_row_count(pair)
        drawn.clear()
        _batches, points = pins._build_snap_batches(
            scene, bpy.context.evaluated_depsgraph_get())
        dots = np.array(
            [tuple(p[0]) for p in points], dtype=np.float32).reshape(-1, 3)
        rng = np.random.default_rng(1)
        poses = {ua: rng.random((len(first.data.vertices), 3)),
                 ub: rng.random((len(second.data.vertices), 3))}
        joined = {uid: arr.copy() for uid, arr in poses.items()}
        client._apply_post_snap_closure(bpy.context, joined)
        return reason, rows, dots, poses, joined

    def answers_match(used):
        reason, rows, dots, poses, joined = used
        stitch = real_loads(state.merge_pairs[0].cross_stitch_json)
        expected = expected_dots(stitch)
        join = expected_join(stitch, poses)
        return (reason is None and rows == len(stitch["ind"])
                and dots.shape == expected.shape
                and np.allclose(dots, expected, atol=1e-5)
                and all(np.allclose(joined[u], join[u], atol=1e-12)
                        for u in join))

    def snap():
        state.snap_object_a, state.snap_object_b = ua, ub
        for ob in bpy.context.view_layer.objects:
            ob.select_set(ob in (first, second))
        return bpy.ops.object.snap_to_vertices("EXEC_DEFAULT")

    def note():
        stored.add(state.merge_pairs[0].cross_stitch_json)

    json.loads = loads
    pins.gpu, pins.batch_for_shader = Gpu, batch
    try:
        stitch_cache.clear()
        returned = snap()
        bpy.context.view_layer.update()
        note()
        parses.clear()
        matched = []
        for turn in range(3):
            first.location.x += 0.001 * turn
            bpy.context.view_layer.update()
            matched.append(bool(answers_match(use())))
        by_snap = len(parses)
        pair = state.merge_pairs[0]
        slot = stitch_cache.slot_of(scene, pair)
        text = pair.cross_stitch_json
        kept = stitch_cache.stitch_of(slot, text)
        stitch_cache.clear()
        read = stitch_cache.stitch_of(slot, text)
        fields = [k for k in vars(read) if not k.startswith("_")]
        same = (all(getattr(kept, k) == getattr(read, k) for k in fields)
                and all(np.array_equal(x, y) and x.dtype == y.dtype
                        for x, y in zip(kept.rows(), read.rows())))
        check("A_a_snap_leaves_nothing_to_parse",
              returned == {"FINISHED"} and by_snap == 0 and all(matched)
              and same and read.row_count > 10,
              {"returned": str(returned), "parses": by_snap,
               "matched": matched, "kept_is_read": same,
               "rows": read.row_count})

        # ----- B -----
        seen = {}

        def look(step):
            note()
            parses.clear()
            ok = bool(answers_match(use())) and bool(answers_match(use()))
            seen[step] = {"ok": ok, "parses": len(parses)}

        history = not bpy.app.background
        if history:
            bpy.ops.ed.undo_push(message="snapped")
        stitch = real_loads(state.merge_pairs[0].cross_stitch_json)
        half = len(stitch["ind"]) // 2
        stitch["ind"], stitch["w"] = stitch["ind"][:half], stitch["w"][:half]
        state.merge_pairs[0].cross_stitch_json = json.dumps(stitch)
        look("script_edit")
        if history:
            bpy.ops.ed.undo_push(message="cut")
            cut = len(state.merge_pairs[0].cross_stitch_json)
            bpy.ops.ed.undo()
            first, second = bpy.data.objects["First"], bpy.data.objects["Second"]
            scene = bpy.context.scene
            state = groups_mod.get_addon_data(scene).state
            look("undo")
            seen["undo"]["ok"] &= len(
                state.merge_pairs[0].cross_stitch_json) > cut
            bpy.ops.ed.redo()
            first, second = bpy.data.objects["First"], bpy.data.objects["Second"]
            scene = bpy.context.scene
            state = groups_mod.get_addon_data(scene).state
            look("redo")
            seen["redo"]["ok"] &= len(
                state.merge_pairs[0].cross_stitch_json) == cut
        second.location.x += 0.4
        bpy.context.view_layer.update()
        snap()
        bpy.context.view_layer.update()
        look("resnap")
        check("B_each_change_of_the_string_is_seen",
              all(v["ok"] and v["parses"] <= 1 for v in seen.values())
              and seen["script_edit"]["parses"] == 1
              and seen["resnap"]["parses"] == 0,
              seen)

        # ----- D -----
        migrate = module("core.compat.scene_identifiers")
        stitch_cache.clear()
        parses.clear()
        note()
        asked = migrate.needs_migration(scene)
        first_parses = len(parses)
        parses.clear()
        matched = bool(answers_match(use()))
        text = state.merge_pairs[0].cross_stitch_json
        named = real_loads(text)
        named["source_name"] = "First"
        state.merge_pairs[0].cross_stitch_json = json.dumps(named)
        legacy = migrate.needs_migration(scene)
        state.merge_pairs[0].cross_stitch_json = text
        check("D_the_load_check_leaves_nothing_to_parse",
              asked == "" and first_parses == 1 and not parses and matched
              and "pairs" in legacy,
              {"asked": asked, "load_parses": first_parses,
               "later_parses": len(parses), "matched": matched,
               "legacy": legacy})

        # A string that cannot be read is explained, not drawn from the last
        # one that could.
        state.merge_pairs[0].cross_stitch_json = "{cut"
        reason = merge_ops.merge_pair_problem(scene, state.merge_pairs[0])
        failures = []
        for call in (
            lambda: merge_ops.pair_stitch_row_count(state.merge_pairs[0]),
            lambda: pins._build_snap_batches(
                scene, bpy.context.evaluated_depsgraph_get()),
        ):
            try:
                call()
                failures.append(None)
            except ValueError as exc:
                failures.append("cannot be read" in str(exc))
        check("B_an_unreadable_string_is_explained",
              bool(reason) and failures == [True, True],
              {"reason": reason, "failures": failures})

        # ----- C -----
        held = len(stitch_cache._entries)
        state.merge_pairs.remove(0)
        pins._build_snap_batches(scene, bpy.context.evaluated_depsgraph_get())
        check("C_a_removed_pair_is_forgotten",
              held == 1 and not stitch_cache._entries,
              {"held": held, "left": len(stitch_cache._entries)})
    finally:
        json.loads = real_loads
        pins.gpu, pins.batch_for_shader = real_gpu, real_batch


try:
    flow()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
