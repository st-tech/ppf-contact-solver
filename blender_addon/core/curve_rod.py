# File: curve_rod.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Curve-to-Rod encode/decode. Single source of truth for
# curve sampling, parameterization, and least-squares fitting.

import json
import operator

from math import comb

import numpy as np

from mathutils import Vector  # pyright: ignore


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
    pinned_cp = set(cp_indices)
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
        local = sorted(i - cp_offset for i in pinned_cp
                       if cp_offset <= i < cp_offset + n_cp)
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
    beyond = sorted(i for i in pinned_cp if not 0 <= i < cp_offset)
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


def _eval_bezier(p0, h0, h1, p1, t):
    """Evaluate cubic Bezier at parameter t."""
    t1 = 1.0 - t
    return t1**3 * p0 + 3 * t1**2 * t * h0 + 3 * t1 * t**2 * h1 + t**3 * p1


def _eval_rational_bezier(cps, ws, t):
    """Evaluate rational Bezier of arbitrary degree at parameter t."""
    d = len(cps) - 1
    num = Vector((0, 0, 0))
    den = 0.0
    for i in range(d + 1):
        basis = comb(d, i) * (1 - t) ** (d - i) * t**i
        num += basis * ws[i] * cps[i]
        den += basis * ws[i]
    return num / den if abs(den) > 1e-12 else num



# Per-type subdivision. Bezier CPs lie on the curve, so one sample per
# CP (t = 0, 1) is enough resolution: edge length matches CP spacing, the
# simulation evolves CP positions directly, and the round-trip fit
# collapses to identity. NURBS CPs do *not* lie on the curve in general
# (the curve passes through arcs of the rational Bezier basis), so we
# still need interior samples per arc for the simulation to track the
# curve shape; keep t = 0, 1/3, 2/3, 1 there. POLY has one sample per
# point unconditionally.
_BEZIER_T_VALUES = (0.0, 1.0)
_NURBS_T_VALUES = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)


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
    params = []  # (segment_or_arc_index, local_t) per vertex

    if s.type == "BEZIER" and len(s.bezier_points) >= 2:
        n_cp = len(s.bezier_points)
        n_segs = n_cp if is_cyclic else n_cp - 1
        for k in range(n_segs):
            for t in _BEZIER_T_VALUES:
                if k > 0 and t == 0.0:
                    continue  # shared with previous segment's t=1
                if is_cyclic and k == n_segs - 1 and t == 1.0:
                    continue  # shared with first vertex
                params.append([k, t])
        return {
            "type": "BEZIER",
            "n_cp": n_cp,
            "cyclic": is_cyclic,
            "params": params,
        }

    if s.type == "NURBS" and len(s.points) >= 2:
        n_cp = len(s.points)
        order = s.order_u
        degree = order - 1
        step = degree
        wt = [s.points[i].co[3] for i in range(n_cp)]
        n_arcs = n_cp // step if is_cyclic else max(1, (n_cp - 1) // step)
        for a in range(n_arcs):
            for t in _NURBS_T_VALUES:
                if a > 0 and t == 0.0:
                    continue
                if is_cyclic and a == n_arcs - 1 and t == 1.0:
                    continue
                params.append([a, t])
        return {
            "type": "NURBS",
            "n_cp": n_cp,
            "cyclic": is_cyclic,
            "order": order,
            "weights": wt,
            "params": params,
        }

    if s.type == "POLY" and len(s.points) >= 2:
        for i in range(len(s.points)):
            params.append([i, 0.0])
        return {
            "type": "POLY",
            "n_cp": len(s.points),
            "cyclic": is_cyclic,
            "params": params,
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
    mat = world_matrix
    all_verts = []
    all_edges = []
    splines_meta = []

    for s in obj.data.splines:
        meta = _spline_param_entries(s)
        if meta is None:
            continue
        is_cyclic = meta["cyclic"]
        params = meta["params"]
        spline_verts = []

        if meta["type"] == "BEZIER":
            bps = s.bezier_points
            n_cp = meta["n_cp"]
            for k, t in params:
                p0 = bps[k].co
                h0 = bps[k].handle_right
                h1 = bps[(k + 1) % n_cp].handle_left
                p1 = bps[(k + 1) % n_cp].co
                spline_verts.append(mat @ _eval_bezier(p0, h0, h1, p1, t))

        elif meta["type"] == "NURBS":
            pts = s.points
            n_cp = meta["n_cp"]
            degree = meta["order"] - 1
            step = degree
            cp = [Vector((p.co[0], p.co[1], p.co[2])) for p in pts]
            wt = meta["weights"]
            for a, t in params:
                arc_cp = [cp[(a * step + d) % n_cp] for d in range(degree + 1)]
                arc_w = [wt[(a * step + d) % n_cp] for d in range(degree + 1)]
                spline_verts.append(mat @ _eval_rational_bezier(arc_cp, arc_w, t))

        elif meta["type"] == "POLY":
            pts = s.points
            for i, _t in params:
                p = pts[i]
                spline_verts.append(mat @ Vector((p.co[0], p.co[1], p.co[2])))

        splines_meta.append(meta)

        # Build edges
        if len(spline_verts) >= 2:
            base = len(all_verts)
            for j in range(len(spline_verts) - 1):
                all_edges.append([base + j, base + j + 1])
            if is_cyclic:
                all_edges.append([base + len(spline_verts) - 1, base])
            all_verts.extend(spline_verts)

    verts = np.array(all_verts, dtype=np.float32)
    edges = np.array(all_edges, dtype=np.uint32) if all_edges else np.zeros((0, 2), dtype=np.uint32)
    params_data = {"splines": splines_meta, "n_verts": len(all_verts)}
    return verts, edges, params_data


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
            wt = spline_meta["weights"]
            # NURBS A depends on the per-spline weight list; include it
            # in the dedup key so identical-weight splines share.
            key = (n_cp, order, is_cyclic, tuple(wt))
            pinv_AW = nurbs_pinv_cache.get(key)
            if pinv_AW is None:
                degree = order - 1
                step = degree
                A = np.zeros((n_verts, n_cp))
                W = np.zeros(n_verts)
                for row, (arc_idx, t) in enumerate(params):
                    arc_indices = [
                        (arc_idx * step + d) % n_cp for d in range(degree + 1)
                    ]
                    arc_w = [wt[i] for i in arc_indices]
                    s_t = 0.0
                    for d in range(degree + 1):
                        basis = comb(degree, d) * (1 - t) ** (degree - d) * t**d
                        bw = basis * arc_w[d]
                        A[row, arc_indices[d]] += bw
                        s_t += bw
                    W[row] = s_t
                # Pre-fold the per-row weight into the pseudo-inverse so
                # the per-frame call collapses to a single matmul.
                pinv_AW = (np.linalg.pinv(A) * W[None, :]).astype(
                    np.float64, copy=False,
                )
                nurbs_pinv_cache[key] = pinv_AW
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
    cvs = []
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            for bp in spline.bezier_points:
                cvs.append(list(bp.handle_left))
                cvs.append(list(bp.co))
                cvs.append(list(bp.handle_right))
        else:
            for pt in spline.points:
                cvs.append([pt.co[0], pt.co[1], pt.co[2]])
    return np.array(cvs, dtype=np.float32)
