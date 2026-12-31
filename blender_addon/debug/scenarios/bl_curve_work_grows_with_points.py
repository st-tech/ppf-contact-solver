# File: scenarios/bl_curve_work_grows_with_points.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Sending, fetching and clearing a curve simulated as rods costs what its
# points cost, not their square.
#
# With 2000 strands of 10 points a Transfer held the interface for 0.3 s, a
# fetched frame took 0.2 s and a clear 0.2 s: each pin was compared with each
# spline, the splines were counted (which walks them) once per spline and
# frame, and every handle type set had Blender recalculate its whole spline.
# This counts that work rather than timing it. No solver runs.
#
# Subtests:
#   A. samples_as_before: the rod vertices, edges and parameters are, bit for
#      bit, the ones a mathutils sum per vertex gives, over every spline type,
#      cyclic or not, one-point splines and an empty curve included.
#   B. pins_as_before: so are the pinned vertices, and the reason a pin is
#      refused.
#   C. sampling_calls_do_not_follow_the_points: four times the points per
#      spline, the same Python calls.
#   D. pin_comparisons_are_linear: twice the pinned splines, about twice the
#      comparisons.
#   E. a_fetched_frame_counts_the_splines_once.
#   F. nurbs_fit_is_kept: two ticks that apply a frame each solve for the fit
#      matrix of a NURBS spline once, and one of order 4 with an inverse
#      instead of the pseudo-inverse, which takes 2 s at 1000 points: the two agree
#      over cyclic splines, weights, a weight of zero and points past the last arc.
#   G. handles_are_set_in_one_write: the restore of Run, the restore and the
#      clear of a solve, and the ones of a bake set one property of one point
#      a spline.
#   H. restored_as_captured: the points, handles and handle types come back.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Feeds the frames itself.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import random
import sys
import traceback
from math import comb

import numpy as np
from mathutils import Matrix, Vector

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
rod = mod("core.curve_rod")
pc2 = mod("core.pc2")
animation = mod("core.animation")
bake = mod("ui.dynamics.bake_ops")
client = mod("core.client")
registry = mod("core.uuid_registry")


def add_spline(cu, kind, count, rng=None, cyclic=False, order=4):
    sp = cu.splines.new(kind)
    points = sp.bezier_points if kind == "BEZIER" else sp.points
    points.add(count - 1)
    for i, p in enumerate(points):
        at = [rng.uniform(-3, 3) for _ in range(3)] if rng else [i * 0.1, len(cu.splines) * 0.1, 1.0]
        if kind == "BEZIER":
            p.co = at
            p.handle_left_type, p.handle_right_type = (
                (rng.choice(("FREE", "VECTOR", "AUTO")), rng.choice(("FREE", "VECTOR", "AUTO")))
                if rng else ("AUTO", "AUTO"))
        else:
            p.co = (*at, rng.choice((1.0, 0.3, 2.5)) if rng else 1.0)
    if kind == "NURBS":
        sp.order_u = order
    sp.use_cyclic_u = cyclic
    return sp


def new_curve(name):
    cu = bpy.data.curves.new(name=name, type="CURVE")
    cu.dimensions = "3D"
    obj = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def sampled_one_by_one(obj, matrix):
    verts, edges = [], []
    for sp in obj.data.splines:
        meta = rod._spline_param_entries(sp)
        if meta is None:
            continue
        base = len(verts)
        for k, t in meta["params"]:
            if meta["type"] == "BEZIER":
                bps, n, u = sp.bezier_points, meta["n_cp"], 1.0 - t
                point = (u**3 * bps[k].co + 3 * u**2 * t * bps[k].handle_right
                         + 3 * u * t**2 * bps[(k + 1) % n].handle_left + t**3 * bps[(k + 1) % n].co)
            elif meta["type"] == "POLY":
                point = Vector(sp.points[k].co[:3])
            else:
                d = meta["order"] - 1
                point, weight = Vector((0, 0, 0)), 0.0
                for i in range(d + 1):
                    cp = sp.points[(k * d + i) % meta["n_cp"]].co
                    basis = comb(d, i) * (1 - t) ** (d - i) * t**i
                    point += basis * cp[3] * Vector(cp[:3])
                    weight += basis * cp[3]
                point = point / weight
            verts.append(matrix @ point)
        edges += [[i, i + 1] for i in range(base, len(verts) - 1)]
        if meta["cyclic"] and len(verts) > base:
            edges.append([len(verts) - 1, base])
    return np.array(verts, dtype=np.float32), np.array(edges, dtype=np.uint32).reshape(-1, 2)


def pinned_one_by_one(obj, pins):
    out, first_cp, first_vertex = set(), 0, 0
    for sp in obj.data.splines:
        n = len(sp.bezier_points) or len(sp.points)
        meta = rod._spline_param_entries(sp)
        for i in pins:
            if first_cp <= i < first_cp + n:
                local = i - first_cp
                if meta is None:
                    return "is not simulated"
                if meta["type"] == "NURBS":
                    arc, rem = divmod(local, meta["order"] - 1)
                    if rem or 3 * arc >= len(meta["params"]):
                        return "is not a vertex of the simulated rod"
                    local = 3 * arc
                out.add(first_vertex + local)
        first_cp += n
        first_vertex += len(meta["params"]) if meta else 0
    return "does not exist" if any(not 0 <= i < first_cp for i in pins) else sorted(out)


def strands(name, count, points, kind="BEZIER"):
    obj = new_curve(name)
    for _ in range(count):
        add_spline(obj.data, kind, points)
    return obj


def calls(fn):
    seen = []
    sys.setprofile(lambda frame, event, arg: seen.append(1) if event == "call" else None)
    try:
        fn()
    finally:
        sys.setprofile(None)
    return len(seen)


def sampling_calls(obj):
    rod.sample_curve(obj, Matrix.Identity(4))  # what is kept per spline shape
    return calls(lambda: rod.sample_curve(obj, Matrix.Identity(4)))


class Pin(int):
    asked = 0


def _counting(name):
    plain = getattr(int, name)

    def compare(self, other):
        Pin.asked += 1
        return plain(self, other)
    return compare


for name in ("__lt__", "__le__", "__gt__", "__ge__"):
    setattr(Pin, name, _counting(name))


class CountedPoint:
    def __init__(self, real, writes):
        object.__setattr__(self, "real", real)
        object.__setattr__(self, "writes", writes)

    def __getattr__(self, name):
        return getattr(self.real, name)

    def __setattr__(self, name, value):
        self.writes.append(name)
        setattr(self.real, name, value)


class CountedPoints:
    def __init__(self, real, writes):
        self.real, self.writes = real, writes
        self.foreach_get, self.foreach_set = real.foreach_get, real.foreach_set

    def __len__(self):
        return len(self.real)

    def __getitem__(self, i):
        return CountedPoint(self.real[i], self.writes)

    def __iter__(self):
        return (CountedPoint(p, self.writes) for p in self.real)


class CountedCurve:
    # The curve of a real object, with every write to a single point noted.
    def __init__(self, data, writes):
        self.update_tag = data.update_tag
        self.splines = [
            type("Spline", (), {
                "type": s.type,
                "bezier_points": CountedPoints(s.bezier_points, writes),
                "points": CountedPoints(s.points, writes),
            })() for s in data.splines]


class CountedObject:
    type = "CURVE"
    library = None

    def __init__(self, obj, writes):
        self.name = obj.name
        self.data = CountedCurve(obj.data, writes)


def shape(obj):
    return [(tuple(p.co), tuple(p.handle_left), tuple(p.handle_right),
             p.handle_left_type, p.handle_right_type)
            for s in obj.data.splines for p in s.bezier_points] + [
        tuple(p.co) for s in obj.data.splines for p in s.points]


try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "curve_work.blend")

    # ----- A, B: the same vertices, edges and pins -----
    rng = random.Random(5)
    matrix = Matrix.Translation((1, 2, 3)) @ Matrix.Rotation(0.7, 4, "X") @ Matrix.Scale(1.3, 4)
    unlike, pins_unlike, refused = [], [], 0
    for case in range(60):
        obj = new_curve(f"Case{case}")
        for _ in range(case % 5):
            add_spline(obj.data, rng.choice(("BEZIER", "NURBS", "POLY")), rng.choice((1, 2, 3, 4, 7, 10)),
                       rng, rng.random() < 0.4, rng.randint(2, 5))
        verts, edges, params = rod.sample_curve(obj, matrix)
        want, want_edges = sampled_one_by_one(obj, matrix)
        if (verts.tobytes() != want.tobytes() or verts.dtype != np.float32
                or edges.dtype != np.uint32 or not np.array_equal(edges, want_edges)
                or params["n_verts"] != len(want)):
            unlike.append(case)
        total = sum(len(s.bezier_points) or len(s.points) for s in obj.data.splines)
        for share in (0.1, 0.5):
            pins = [i for i in range(total + case % 2) if rng.random() < share]
            rng.shuffle(pins)
            want = pinned_one_by_one(obj, pins)
            try:
                got = rod.map_cp_pins_to_sampled(obj, pins)
                same = got == want
            except ValueError as exc:
                refused += 1
                same = isinstance(want, str)
            if not same:
                pins_unlike.append((case, pins))
        bpy.data.curves.remove(obj.data)
    dh.record("A_samples_as_before", not unlike, {"unlike": unlike})
    dh.record("B_pins_as_before", not pins_unlike and refused > 0,
              {"unlike": pins_unlike[:3], "refused": refused})

    # ----- C, D: counts -----
    grown = {}
    for kind, few, many in (("BEZIER", 10, 40), ("NURBS", 10, 40), ("POLY", 10, 40)):
        grown[kind] = [
            sampling_calls(strands(f"{kind}{n}", 20, n, kind)) for n in (few, many)]
    dh.record("C_sampling_calls_do_not_follow_the_points",
              all(many <= few + 5 for few, many in grown.values()), grown)

    asked = []
    for count in (100, 200):
        obj = strands(f"Pinned{count}", count, 4)
        Pin.asked = 0
        rod.map_cp_pins_to_sampled(obj, [Pin(4 * s) for s in range(count)])
        asked.append(Pin.asked)
    dh.record("D_pin_comparisons_are_linear", 0 < asked[1] < 3 * asked[0], {"comparisons": asked})

    # ----- E, F: a fetched frame -----
    group = dh.api.solver.create_group("Rods", "ROD")
    fetched = strands("Fetched", 30, 7)
    add_spline(fetched.data, "NURBS", 10, random.Random(2))
    group.add(fetched.name)
    before = shape(fetched)
    points = rod.sample_curve(fetched, fetched.matrix_world)[0]
    uid = registry.get_or_create_object_uuid(fetched)
    runner = dh.facade.runner
    walks, solved = [], []
    plain_pinv = np.linalg.pinv

    def counting_len(what):
        if type(what).__name__ == "bpy_prop_collection" or "Splines" in type(what).__name__:
            walks.append(1)
        return len(what)

    def counting_pinv(*args, **kwargs):
        solved.append(1)
        return plain_pinv(*args, **kwargs)

    plain_inv = np.linalg.inv
    inverted = []

    def counting_inv(*args, **kwargs):
        inverted.append(1)
        return plain_inv(*args, **kwargs)

    client.len, np.linalg.pinv, np.linalg.inv = counting_len, counting_pinv, counting_inv
    try:
        for n in (1, 2):
            with runner._anim_lock:
                runner._anim_map = {uid: np.arange(len(points))}
                runner._anim_surface_map = {}
                runner._anim_display_pin_map = {}
                runner._anim_statistics_manifest = None
                runner._anim_frames = [(n, points[:, [0, 2, 1]] * np.float32([1, 1, -1]), [], {})]
                runner._anim_applied = runner._anim_total = 0
            client.apply_animation()
    finally:
        del client.len
        np.linalg.pinv, np.linalg.inv = plain_pinv, plain_inv
    dh.record("E_a_fetched_frame_counts_the_splines_once",
              pc2.has_mesh_cache(fetched) and 0 < len(walks) <= 4, {"counts": len(walks)})
    # Each fit takes a sampled spline back to the points it was sampled from.
    off = {}
    for case, (count, order, cyclic, weights) in enumerate((
            (13, 4, False, (1.0,)), (15, 4, False, (1.0, 0.3, 2.5)), (12, 4, True, (0.5, 2.0)),
            (13, 4, False, (1.0, 1.0, 0.0, 1.0)), (4, 4, True, (0.0, 1.0)), (13, 3, False, (1.0, 2.0)))):
        wt = tuple(weights[i % len(weights)] for i in range(count))
        taken = rod._nurbs_params(count, order, cyclic)
        read, total = np.zeros((len(taken), count)), np.zeros(len(taken))
        for k, (arc, t) in enumerate(taken):
            for i in range(order):
                at = (arc * (order - 1) + i) % count
                read[k, at] += comb(order - 1, i) * (1 - t) ** (order - 1 - i) * t**i * wt[at]
            total[k] = read[k].sum()
        off[case] = float(np.abs(rod._nurbs_fit_matrix(count, order, cyclic, wt)
                                 - plain_pinv(read) * total[None, :]).max())
    dh.record("F_nurbs_fit_is_kept",
              (len(solved), len(inverted)) == (0, 1) and max(off.values()) < 1e-9,
              {"solved": len(solved), "inverted": len(inverted), "off": off})

    # ----- G, H: handle types -----
    bpy.context.scene.frame_set(2)
    animation.clear_animation_data(bpy.context)
    after_clear = shape(fetched)

    writes, per_spline = {}, 31
    snapshot = animation._capture_object_geometry(fetched)
    handles = bake._snapshot_bezier_handles(fetched)
    pose = bake._capture_curve_pose(fetched.data)

    def counted(name, fn):
        writes[name] = []
        fn(CountedObject(fetched, writes[name]))

    counted("free", bake._force_bezier_free)
    counted("bake restore", lambda o: bake._restore_bezier_handles(o, handles))
    counted("pose", lambda o: bake._apply_curve_pose(o.data, pose))
    counted("run restore", lambda o: animation._restore_object_geometry(o, snapshot))
    restored = shape(fetched)
    cached = pc2._read_curve_cvs(fetched)[None]
    pc2._curve_cache["probe"] = cached
    counted("playback", lambda o: pc2._apply_curve_cvs(o, 0, key="probe"))
    counts = {name: len(seen) for name, seen in writes.items()}
    dh.record("G_handles_are_set_in_one_write",
              all(0 < n <= per_spline for n in counts.values()), counts)
    pc2._curve_cache.pop("probe")
    pc2._handles_freed.discard("probe")
    pc2._saved_handle_types.pop("probe", None)
    dh.record("H_restored_as_captured",
              before == after_clear == restored,
              {"clear": before == after_clear, "run": before == restored})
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
