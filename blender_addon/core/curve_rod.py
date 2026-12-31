# File: curve_rod.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Curve-to-Rod encode/decode. Single source of truth for
# curve sampling, parameterization, and least-squares fitting.

import functools
import json
import operator

from bisect import bisect_left
from math import comb

import numpy as np

from .numpy_mesh_utils import points_through


def set_handle_types(spline, types) -> None:
    """Give the points of a BEZIER *spline* the ``(left, right)`` handle types
    *types*, in order; points past its end keep theirs.

    In one block and one recalculation of the handles: Blender recalculates
    the whole spline after each type set by itself, so a point at a time took
    0.7 s for 8000 points, growing with their square.
    """
    points = spline.bezier_points
    count = min(len(points), len(types))
    if not count:
        return
    for side, prop in enumerate(("handle_left_type", "handle_right_type")):
        values = np.empty(len(points), dtype=np.int32)
        points.foreach_get(prop, values)
        number = {item.identifier: item.value
                  for item in points[0].bl_rna.properties[prop].enum_items}
        values[:count] = [number[pair[side]] for pair in types[:count]]
        points.foreach_set(prop, values)
    # A bulk write recalculates nothing and tells nobody.
    points[count - 1].handle_right_type = types[count - 1][1]


def free_handles(spline) -> None:
    """Make every handle of a BEZIER *spline* FREE, where it is."""
    set_handle_types(spline, [("FREE", "FREE")] * len(spline.bezier_points))


def write_points(collection, prop, values) -> None:
    """Write *values* onto *prop* of the first points of *collection*, in one
    block: a write per point has Blender recalculate its spline each time."""
    count = min(len(collection), len(values))
    if not count:
        return
    width = len(values[0])
    held = np.empty(len(collection) * width, dtype=np.float32)
    collection.foreach_get(prop, held)
    held[:count * width] = np.array(values[:count], dtype=np.float32).ravel()
    collection.foreach_set(prop, held)


def store_pin_indices(obj, name, indices) -> None:
    """Store the CURVE pin *name* as the control points *indices*, refusing by
    name an index the curve does not have.

    Control points are numbered across the splines in order, as
    :func:`map_cp_pins_to_sampled` reads them. It drops an index past the last
    point, so a pin naming one would hold less than it says.
    """
    n_points = sum(
        len(s.bezier_points) if s.type == "BEZIER" else len(s.points)
        for s in obj.data.splines
        if s.type in ("BEZIER", "NURBS", "POLY")
    )
    try:
        held = [operator.index(i) for i in indices]
    except TypeError:
        raise ValueError(
            f"Curve '{obj.name}': control-point indices must be integers, got "
            f"{list(indices)}"
        ) from None
    beyond = [i for i in held if not 0 <= i < n_points]
    if beyond:
        raise ValueError(
            f"Curve '{obj.name}' has {n_points} control points, so point "
            f"{beyond[0]} does not exist and cannot be pinned."
        )
    obj[f"_pin_{name}"] = json.dumps(held)


def map_cp_pins_to_sampled(obj, cp_indices):
    """Map control point pin indices to sampled vertex indices.

    ``cp_indices`` carries GLOBAL linear control-point indices across all
    splines, matching the indexing produced by the pin UI op for CURVE
    objects (``ui/dynamics/pin_ops.py``). Sampled vertex indices are
    likewise global across splines, matching ``sample_curve``'s vertex
    concatenation; both walks read ``_spline_param_entries``. A BEZIER or
    POLY point is vertex ``i`` of its spline. A NURBS spline is sampled per
    arc, so only an arc end (local index a multiple of ``order - 1``) is a
    rod vertex; a pin on any other NURBS point, or on a spline too short to
    sample, is refused by name, since no rod vertex sits where it was put.
    """
    # Walked once beside the splines: asked of every pin per spline, a curve of
    # 2000 pinned strands compared 8 million pairs.
    pinned_cp = sorted(set(cp_indices))
    at = bisect_left(pinned_cp, 0)
    pinned_sampled = set()
    per_arc = len(_NURBS_T_VALUES) - 1
    cp_offset = 0
    sampled_offset = 0
    for si, s in enumerate(obj.data.splines):
        if s.type == "BEZIER":
            n_cp = len(s.bezier_points)
        elif s.type in ("NURBS", "POLY"):
            n_cp = len(s.points)
        else:
            continue
        end = bisect_left(pinned_cp, cp_offset + n_cp, at)
        local = [i - cp_offset for i in pinned_cp[at:end]]
        at = end
        meta = _spline_param_entries(s)
        if meta is None:
            if local:
                raise ValueError(
                    f"Curve '{obj.name}': spline {si} has {n_cp} point, so it "
                    "is not simulated and a pin on it holds nothing; unpin it "
                    "or give the spline a second point"
                )
        elif meta["type"] == "NURBS":
            degree = meta["order"] - 1
            n_vert = len(meta["params"])
            for li in local:
                arc, rem = divmod(li, degree)
                if rem or per_arc * arc >= n_vert:
                    raise ValueError(
                        f"Curve '{obj.name}': NURBS spline {si} control point "
                        f"{li} is not a vertex of the simulated rod; pin a "
                        f"point whose index is a multiple of {degree} "
                        "(order - 1), or convert the spline to Bezier or Poly"
                    )
                pinned_sampled.add(sampled_offset + per_arc * arc)
        else:
            pinned_sampled.update(sampled_offset + li for li in local)
        cp_offset += n_cp
        if meta is not None:
            sampled_offset += len(meta["params"])
    beyond = [i for i in pinned_cp if not 0 <= i < cp_offset]
    if beyond:
        raise ValueError(
            f"Curve '{obj.name}': pinned control point {beyond[0]} does not "
            f"exist; the curve has {cp_offset}"
        )
    return sorted(pinned_sampled)


def nurbs_points_off_the_rod(obj):
    """Every NURBS spline of *obj* whose trailing points the rod never samples.

    The rod follows a NURBS spline arc by arc, ``order - 1`` points per arc,
    as the rational Bezier over each run of ``order`` points. Points past the
    last whole arc belong to no arc: they are not simulated, and the fit that
    carries the result back onto the curve has nothing to place them by.
    Returns ``[(spline index, point count, order, unsampled count), ...]``.
    """
    out = []
    for si, s in enumerate(obj.data.splines):
        meta = _spline_param_entries(s)
        if meta is None or meta["type"] != "NURBS":
            continue
        n_cp, degree = meta["n_cp"], meta["order"] - 1
        covered = n_cp if meta["cyclic"] else n_cp - 1
        if covered % degree:
            out.append((si, n_cp, meta["order"], covered % degree))
    return out


@functools.lru_cache(maxsize=None)
def _arc_basis(degree):
    """The Bernstein basis of *degree* at the samples of an arc, a row each."""
    return np.array([
        [comb(degree, d) * (1 - t) ** (degree - d) * t**d
         for d in range(degree + 1)]
        for t in _NURBS_T_VALUES
    ])


def _eval_rational_beziers(cps, ws, basis):
    """``(N, 3)`` float32 points of N rational Beziers, one parameter each.

    *cps* ``(N, d + 1, 3)`` float32, *ws* and *basis* ``(N, d + 1)`` float64.
    Summed as ``mathutils`` vectors are, each scale and each sum rounded to
    float32, so a rod keeps the vertices it had when they were summed one by
    one.
    """
    num = np.zeros((len(cps), 3), dtype=np.float32)
    den = np.zeros(len(cps))
    scale = basis * ws
    for d in range(cps.shape[1]):
        num += scale[:, d, None].astype(np.float32) * cps[:, d]
        den += scale[:, d]
    held = np.abs(den) > 1e-12
    num[held] *= np.float32(1.0) / den[held, None].astype(np.float32)
    return num


# Per-type subdivision. Bezier CPs lie on the curve, so one sample per
# CP (t = 0, 1) is enough resolution: edge length matches CP spacing, the
# simulation evolves CP positions directly, and the round-trip fit
# collapses to identity. NURBS CPs do *not* lie on the curve in general
# (the curve passes through arcs of the rational Bezier basis), so we
# still need interior samples per arc for the simulation to track the
# curve shape; keep t = 0, 1/3, 2/3, 1 there. POLY has one sample per
# point unconditionally.
_NURBS_T_VALUES = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)


def _nurbs_params(n_cp, order, is_cyclic):
    """``[arc, t]`` of every sample of a NURBS spline."""
    step = order - 1
    params = []
    n_arcs = n_cp // step if is_cyclic else max(1, (n_cp - 1) // step)
    for a in range(n_arcs):
        for t in _NURBS_T_VALUES:
            if a > 0 and t == 0.0:
                continue
            if is_cyclic and a == n_arcs - 1 and t == 1.0:
                continue
            params.append([a, t])
    return params


def _spline_param_entries(s):
    """Single source of truth for one spline's sampling topology.

    Yields the per-spline metadata dict (type, n_cp, cyclic, and for
    NURBS order + weights) with its ``params`` list of ``[index, t]``
    entries, defining the t-value lists, n_segs / n_arcs formulas and
    skip rules exactly once. Both :func:`sample_curve` (geometry +
    params) and :func:`compute_params` (params only) consume this so the
    two can never drift out of alignment. Degenerate or unsupported
    splines (< 2 points, non BEZIER/NURBS/POLY) return ``None`` and
    contribute no meta entry, matching the prior ``>= 2`` guards.
    """
    is_cyclic = s.use_cyclic_u

    if s.type == "BEZIER" and len(s.bezier_points) >= 2:
        n_cp = len(s.bezier_points)
        n_segs = n_cp if is_cyclic else n_cp - 1
        # The start of a later segment is the end of the one before it, and the
        # end of the last one of a cyclic spline is the first vertex.
        params = [[0, 0.0]] + [[k, 1.0] for k in range(n_segs - is_cyclic)]
        return {
            "type": "BEZIER",
            "n_cp": n_cp,
            "cyclic": is_cyclic,
            "params": params,
        }

    if s.type == "NURBS" and len(s.points) >= 2:
        n_cp = len(s.points)
        order = s.order_u
        co = np.empty(n_cp * 4, dtype=np.float32)
        s.points.foreach_get("co", co)
        wt = co[3::4].tolist()
        return {
            "type": "NURBS",
            "n_cp": n_cp,
            "cyclic": is_cyclic,
            "order": order,
            "weights": wt,
            "params": _nurbs_params(n_cp, order, is_cyclic),
        }

    if s.type == "POLY" and len(s.points) >= 2:
        return {
            "type": "POLY",
            "n_cp": len(s.points),
            "cyclic": is_cyclic,
            "params": [[i, 0.0] for i in range(len(s.points))],
        }

    return None


def sample_curve(obj, world_matrix):
    """Sample all splines of a curve object into rod vertices + edges.

    Bezier segments sample at t = 0, 1 (one sample per CP — CPs lie on
    the curve so this is sufficient; edge length matches CP spacing,
    keeping the contact-offset rule contact_offset < edge_length/2 easy
    to satisfy). NURBS arcs sample at t = 0, 1/3, 2/3, 1 because NURBS
    CPs are off-curve and the simulation needs interior points per arc
    to track the curve shape. POLY uses its points directly.

    The sampling topology (which [index, t] pairs are emitted per spline)
    comes from :func:`_spline_param_entries`, shared with
    :func:`compute_params`, so geometry and params stay aligned. This
    function only adds the per-vertex world-space evaluation.

    Args:
        obj: Blender curve object
        world_matrix: 4x4 transformation matrix

    Returns:
        verts: np.array of world-space positions (N, 3) float32
        edges: np.array of edge indices (M, 2) uint32
        params_data: dict to store as metadata (for decode)
    """
    splines, splines_meta = [], []
    for s in obj.data.splines:
        meta = _spline_param_entries(s)
        if meta is not None:
            splines.append(s)
            splines_meta.append(meta)
    counts = np.array([len(m["params"]) for m in splines_meta], dtype=np.int64)
    n_verts = int(counts.sum())
    params_data = {"splines": splines_meta, "n_verts": n_verts}
    if not n_verts:
        return (np.zeros(0, dtype=np.float32), np.zeros((0, 2), dtype=np.uint32),
                params_data)
    starts = np.cumsum(counts) - counts

    # Read a spline at a time and computed all at once: a Python step per
    # vertex held the interface for tenths of a second on a large curve.
    local = np.empty((n_verts, 3), dtype=np.float32)
    beziers = []
    nurbs = {}
    for s, meta, start, count in zip(
            splines, splines_meta, starts.tolist(), counts.tolist()):
        n_cp = meta["n_cp"]
        if meta["type"] == "BEZIER":
            points = s.bezier_points
            read = np.empty((3, n_cp * 3), dtype=np.float32)
            for row, name in zip(read, ("co", "handle_left", "handle_right")):
                points.foreach_get(name, row)
            beziers.append((start, read.reshape(3, n_cp, 3)))
            continue
        co = np.empty(n_cp * 4, dtype=np.float32)
        s.points.foreach_get("co", co)
        co = co.reshape(n_cp, 4)
        if meta["type"] == "POLY":
            local[start:start + count] = co[:, :3]
        elif count:
            degree = meta["order"] - 1
            row, corner = _arc_samples(n_cp, meta["order"], meta["cyclic"])
            part = nurbs.setdefault(degree, ([], [], [], []))
            part[0].append(np.arange(start, start + count))
            part[1].append(co[corner, :3])
            part[2].append(co[corner, 3])
            part[3].append(row)
    if beziers:
        # A segment is sampled at its ends, so sample i is point i: it ends the
        # segment from point i - 1, and the first starts the one to point 1.
        # The cubic adds the segment's other three points with no weight, which
        # shows only where one is no number.
        sizes = np.array([read.shape[1] for _, read in beziers])
        co, left, right = np.concatenate([read for _, read in beziers], axis=1)
        first = np.cumsum(sizes) - sizes
        at = np.arange(len(co))
        begin, end = at - 1, at.copy()
        begin[first], end[first] = first, first + 1
        other = begin.copy()
        other[first] = end[first]
        with np.errstate(invalid="ignore"):
            points = co + 0 * co[other] + 0 * right[begin] + 0 * left[end]
        local[at + np.repeat([start for start, _ in beziers] - first, sizes)] = points
    for degree, (at, cps, ws, rows) in nurbs.items():
        local[np.concatenate(at)] = _eval_rational_beziers(
            np.concatenate(cps), np.concatenate(ws).astype(np.float64),
            _arc_basis(degree)[np.concatenate(rows)])
    verts = np.ascontiguousarray(points_through(local, world_matrix).T)

    # Each vertex joins the next one of its spline, and the last one the first
    # where the spline is cyclic.
    edges = np.arange(n_verts, dtype=np.uint32)[:, None] + np.array([0, 1], dtype=np.uint32)
    held = counts > 0
    cyclic = np.array([m["cyclic"] for m in splines_meta], dtype=bool)[held]
    last = (starts + counts - 1)[held]
    edges[last[cyclic], 1] = starts[held][cyclic]
    joins = np.ones(n_verts, dtype=bool)
    joins[last[~cyclic]] = False
    return verts, edges[joins], params_data


@functools.lru_cache(maxsize=64)
def _arc_samples(n_cp, order, cyclic):
    """``(row, corner)`` of each sample of a NURBS spline: which of
    ``_NURBS_T_VALUES`` it is at, and the ``order`` control points of its arc.
    The samples are those :func:`_spline_param_entries` lists."""
    params = _nurbs_params(n_cp, order, cyclic)
    row = np.array([_NURBS_T_VALUES.index(t) for _, t in params], dtype=np.int64)
    arc = np.array([a for a, _ in params], dtype=np.int64)
    corner = (arc[:, None] * (order - 1) + np.arange(order)) % n_cp
    return row, corner


def compute_params(obj):
    """Compute parameterization from the curve's spline structure.

    Per-type t-values match :func:`sample_curve`: Bezier samples each
    segment at t = 0, 1 (one sample per CP, edge length equals CP
    spacing); NURBS samples each arc at t = 0, 1/3, 2/3, 1 because the
    CPs themselves are off-curve and interior samples are needed for
    the sim to track the arc shape. The per-spline param topology comes
    from :func:`_spline_param_entries`, shared with :func:`sample_curve`.
    """
    splines_meta = []
    for s in obj.data.splines:
        meta = _spline_param_entries(s)
        if meta is not None:
            splines_meta.append(meta)
    return {"splines": splines_meta}


# Kept across calls: a fetch applies a frame per tick and builds the fit in
# each, and the matrix of a spline of 2000 points takes 0.2 s.
@functools.lru_cache(maxsize=4)
def _nurbs_fit_matrix(n_cp, order, is_cyclic, wt):
    """``pinv(A) * W`` of a NURBS spline: its control points from its samples."""
    degree = order - 1
    params = _nurbs_params(n_cp, order, is_cyclic)
    A = np.zeros((len(params), n_cp))
    W = np.zeros(len(params))
    for row, (arc_idx, t) in enumerate(params):
        arc_indices = [(arc_idx * degree + d) % n_cp for d in range(degree + 1)]
        s_t = 0.0
        for d, index in enumerate(arc_indices):
            basis = comb(degree, d) * (1 - t) ** (degree - d) * t**d
            bw = basis * wt[index]
            A[row, index] += bw
            s_t += bw
        W[row] = s_t
    # A point no arc reads, or one of weight zero, is placed by nothing: its row stays zero.
    used = np.flatnonzero(A.any(axis=0))
    # An arc of four points has a sample for each of them. Where every weight counts,
    # the plain inverse is then the pseudo-inverse, which takes 2 s at 1000 points.
    fit = np.linalg.inv if order == 4 and all(wt) and len(used) == len(params) else np.linalg.pinv
    # Pre-fold the per-row weight into it so the per-frame call collapses to a
    # single matmul.
    matrix = np.zeros((n_cp, len(params)))
    matrix[used] = fit(A[:, used]) * W[None, :]
    matrix.setflags(write=False)
    return matrix


def build_fit_cache(obj):
    """Precompute per-spline data for the per-frame fit.

    Bezier with t = {0, 1} per segment means sampled vertex i corresponds
    directly to control point i within the spline, so the fit is a
    pass-through (no matrix, no SVD). For NURBS we still solve a
    least-squares fit per arc, so we precompute ``pinv(A) * W`` once and
    reuse it across frames; for identical-shape NURBS splines the entry
    is shared (dedup key includes weights). POLY is also a pass-through.

    Returns a list of per-spline cache entries (one per spline of ``obj``,
    aligned with ``compute_params(obj)["splines"]``) plus the matching
    params dict so callers don't need to call ``compute_params`` again.
    """
    params_data = compute_params(obj)

    nurbs_pinv_cache: dict = {}

    cache = []
    for spline_meta in params_data["splines"]:
        stype = spline_meta["type"]
        params = spline_meta["params"]
        n_verts = len(params)
        if stype == "BEZIER":
            cache.append({
                "type": "BEZIER",
                "n_cp": spline_meta["n_cp"],
                "cyclic": bool(spline_meta["cyclic"]),
                "n_verts": n_verts,
            })
        elif stype == "NURBS":
            n_cp = spline_meta["n_cp"]
            order = spline_meta["order"]
            is_cyclic = bool(spline_meta["cyclic"])
            # The matrix depends on the spline's own weights, so they are part
            # of what splines share it by.
            key = (n_cp, order, is_cyclic, tuple(spline_meta["weights"]))
            pinv_AW = nurbs_pinv_cache.get(key)
            if pinv_AW is None:
                pinv_AW = nurbs_pinv_cache[key] = _nurbs_fit_matrix(*key)
            cache.append({
                "type": "NURBS",
                "n_cp": n_cp,
                "n_verts": n_verts,
                "pinv_AW": pinv_AW,
            })
        elif stype == "POLY":
            cache.append({
                "type": "POLY",
                "n_cp": spline_meta["n_cp"],
                "n_verts": n_verts,
            })
        else:
            cache.append(None)
    return cache, params_data


def _bezier_handles_vectorized(co_result, is_cyclic):
    """Vectorized 1/6-tangent handle construction.

    For interior CPs the handle direction is one-sixth of the tangent
    spanning the two neighbours; endpoints of an open spline borrow a
    one-third tangent of the adjacent neighbour. Cyclic splines treat
    every CP as interior via ``np.roll``.
    """
    n_cp = co_result.shape[0]
    if n_cp == 0:
        z = np.empty((0, 3), dtype=co_result.dtype)
        return z, z
    if is_cyclic:
        prev_co = np.roll(co_result, 1, axis=0)
        next_co = np.roll(co_result, -1, axis=0)
        tangent = (next_co - prev_co) / 6.0
        return co_result - tangent, co_result + tangent
    # Open spline: interior uses 1/6, endpoints use 1/3.
    hl = np.empty_like(co_result)
    hr = np.empty_like(co_result)
    if n_cp >= 3:
        prev_co = co_result[:-2]
        next_co = co_result[2:]
        tangent_interior = (next_co - prev_co) / 6.0
        hl[1:-1] = co_result[1:-1] - tangent_interior
        hr[1:-1] = co_result[1:-1] + tangent_interior
    if n_cp >= 2:
        t0 = (co_result[1] - co_result[0]) / 3.0
        hr[0] = co_result[0] + t0
        hl[0] = co_result[0] - t0
        tn = (co_result[-1] - co_result[-2]) / 3.0
        hr[-1] = co_result[-1] + tn
        hl[-1] = co_result[-1] - tn
    else:
        hl[0] = co_result[0]
        hr[0] = co_result[0]
    return hl, hr


def apply_fit_cached(sim_pos, cache_entry):
    """Per-frame fit using a precomputed entry from :func:`build_fit_cache`.

    Returns a ``(n_cvs, 3)`` array in Blender's modifier-cache layout:
    ``[hl_0, co_0, hr_0, hl_1, co_1, hr_1, ...]`` (3 per CP) for Bezier
    and ``[co_0, co_1, ...]`` (1 per CP) for NURBS / POLY.
    """
    if cache_entry is None:
        return np.empty((0, 3), dtype=np.float32)
    stype = cache_entry["type"]
    n_verts = cache_entry["n_verts"]
    sim_pos = sim_pos[:n_verts]

    if stype == "BEZIER":
        # Sampled vertex i == CP i, so the fit is the identity: the
        # simulated positions are the CP positions. Handles are then
        # rebuilt from the 1/6-tangent rule.
        co_result = np.asarray(sim_pos, dtype=np.float64)
        hl, hr = _bezier_handles_vectorized(co_result, cache_entry["cyclic"])
        n_cp = cache_entry["n_cp"]
        cvs = np.empty((n_cp * 3, 3), dtype=np.float32)
        cvs[0::3] = hl
        cvs[1::3] = co_result
        cvs[2::3] = hr
        return cvs
    if stype == "NURBS":
        return (cache_entry["pinv_AW"] @ sim_pos).astype(np.float32, copy=False)
    if stype == "POLY":
        n = min(cache_entry["n_cp"], n_verts)
        return np.array(sim_pos[:n], dtype=np.float32)
    return np.empty((0, 3), dtype=np.float32)


def get_curve_cv_count(obj):
    """Return the total number of CVs for a curve object in modifier layout.

    Bezier: 3 per control point (handle_left, co, handle_right).
    NURBS/Poly: 1 per control point.
    """
    total = 0
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            total += 3 * len(spline.bezier_points)
        else:
            total += len(spline.points)
    return total


def get_curve_rest_cvs(obj):
    """Return the rest-pose CV positions in Blender modifier layout order."""
    from .pc2 import _read_curve_cvs

    # No point at all reads as the flat empty array it always was.
    cvs = _read_curve_cvs(obj)
    return cvs if len(cvs) else np.zeros(0, dtype=np.float32)
