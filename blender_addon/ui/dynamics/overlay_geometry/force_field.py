# File: force_field.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The force field's Visualize overlay: arrows at a sparse PREVIEW grid around
# the simulated objects, for the field at the current frame.
#
# DRAWN FROM THE SOLVER'S OWN LAWS (`core.force_field.evaluate`, through
# `core/field_eval.py`, a copy of the frontend's reference evaluator), in
# the record Transfer sends, so the arrows are what the solver computes at
# those points, not a second reading of the settings. The preview resolution
# is for drawing only: the solver evaluates a field at every vertex exactly.
#
# Arrow length is the local magnitude over the largest one drawn, times one
# preview cell, so the field's SHAPE reads at any strength; the panel does not
# claim a scale for them.
#
# The drawn box covers every simulated object at the DRAWN frame, grown by a
# tenth of its largest extent (`core.force_field.objects_box`).
#
# A FIELD WHOSE SOURCE CANNOT BE READ is left out of the drawing and named in
# the panel (`preview_errors`), and the other fields and the script still
# draw (`core.force_field.evaluate`'s ``errors``). The core keeps each field's
# record under its `field_key`, so a zoom, which changes only the arrow
# thickness, does not read a fluid or an image again; the script's arrows are
# kept here the same way.

import hashlib
import math

import numpy as np

import gpu  # pyright: ignore
from gpu_extras.batch import batch_for_shader  # pyright: ignore
from ....i18n.text import iface_
from .primitives import _arrows

# A preview never draws more arrows than this, whatever the resolution says.
_MAX_ARROWS = 48 * 48 * 48


# Why each field left out of the last drawing was left out, each message
# naming its field.
_preview_errors: list = []
# The script's arrows under the key they were evaluated for: (key, vectors, notes).
_script_memo: list = [None, None, []]
# Microseconds a redraw may spend evaluating the script.
_SCRIPT_BUDGET_US = 2_000_000.0


def preview_errors() -> list:
    """The message of each field the last drawing left out because its
    source could not be read, each naming the field; empty while Visualize
    is off."""
    return list(_preview_errors)


def force_field_key(scene, state):
    """What the drawn arrows depend on, so the overlay rebuilds exactly when
    one of them changes: the settings, every field object's field
    (`core.force_field.field_key`: its transform, settings, texture and
    fluid source) and whether it is refused, the simulated objects, the
    script text, and the frame."""
    from ....core import force_field as ff
    from .. import force_field_status as status

    if not state.force_field_visualize:
        return None
    parts = [
        tuple(state.force_field_preview_resolution),
        scene.frame_current,
    ]
    for obj in ff.field_objects(scene, state):
        # The refusal decides whether a field is drawn at all, and can turn
        # on the scene (a Fluid Flow's baked range against the solve's).
        parts.append((ff.field_key(obj), status.static_refusal(obj)))
    for obj in ff.dynamic_objects(scene):
        parts.append((obj.name, tuple(tuple(r) for r in obj.matrix_world)))
    text = state.force_field_script
    parts.append(hash(text.as_string()) if text is not None else 0)
    return tuple(parts)


def _drawn_time(scene, state) -> float:
    """Seconds into the simulation at the drawn frame, the solver's clock."""
    from ....core.encoder import frame_to_time, resolve_solver_fps, resolve_start_frame

    return frame_to_time(scene.frame_current, resolve_solver_fps(state),
                         resolve_start_frame(state))


def _script_arrows(fn, weight, points, t, name, notes):
    """``fn`` at ``points``, NaN where it is not drawn, or ``None``; why some
    or all are missing is appended to ``notes``."""
    # A costly script is drawn at fewer points, so a redraw stays short.
    stride = max(1, math.ceil(len(points) * weight / _SCRIPT_BUDGET_US))
    if stride > 1:
        notes.append(iface_("Script '{name}': too costly to draw at every point").format(name=name))
    out = np.full_like(points, np.nan)
    undefined = 0
    for i in range(0, len(points), stride):
        p = points[i]
        try:
            v = fn(float(p[0]), float(p[1]), float(p[2]), t)
            out[i] = (v[0], v[1], v[2])
        except (ArithmeticError, ValueError):
            # A division by zero or a domain error. The solver stops the run
            # at such a point.
            undefined += 1
        except (NameError, TypeError):
            notes.append(iface_("Script '{name}': a variable is read before it is assigned, "
                                "or a path returns nothing").format(name=name))
            return None
    if undefined:
        notes.append(iface_("Script '{name}': no value at {count} points").format(name=name, count=undefined))
    return out


def _script_vectors(state, points, t, digest, errors):
    """The exact script at ``points`` at time ``t``, or ``None`` without one.
    Why it is not drawn, or not at every point, is appended to ``errors``.
    ``digest`` names the points, for the memo."""
    from ....core import force_field as ff

    text = state.force_field_script
    if text is None:
        return None
    source = text.as_string()
    key = (source, digest, t)
    if _script_memo[0] == key:
        errors += _script_memo[2]
        return _script_memo[1]
    out, notes = None, []
    try:
        fn, weight = ff.local_script(source)
    except ValueError as e:
        line = getattr(e, "lineno", None)
        where = iface_("Line {line}: ").format(line=line) if line else ""
        notes.append(iface_("Script '{name}': {why}").format(name=text.name, why=f"{where}{e}"))
    else:
        out = _script_arrows(fn, weight, points, t, text.name, notes)
    _script_memo[:] = [key, out, notes]
    errors += notes
    return out


def preview_fields(scene, state):
    """``(points, cell, [(vectors, color), ...])`` the overlay draws, or
    ``None`` when Visualize is off or there is no box to draw in.

    Separate from the batching so a scenario can check WHAT is drawn without
    a GPU context.
    """
    from ....core import force_field as ff
    from .. import force_field_status as status

    if not state.force_field_visualize:
        _preview_errors.clear()
        return None
    objs = [o for o in ff.field_objects(scene, state) if status.static_refusal(o) is None]
    pushed = ff.dynamic_objects(scene)
    if not pushed:
        _preview_errors.clear()
        return None
    # One box over every simulated object, which holds each field's own box.
    lo, hi = ff.objects_box(pushed)
    res = [max(2, int(v)) for v in state.force_field_preview_resolution]
    while res[0] * res[1] * res[2] > _MAX_ARROWS:
        res = [max(2, v // 2) for v in res]
    pts = ff.grid_points(lo, hi, res).reshape(-1, 3)
    cell = float(np.min((hi - lo) / (np.array(res) - 1)))
    fields = []
    time = _drawn_time(scene, state)
    errors: list = []
    if objs:
        acc, air = ff.evaluate(objs, pts, time, errors=errors)
        if len(errors) < len(objs):
            fields.append((acc, ff.COLOR_ACCELERATION))
            fields.append((air, ff.COLOR_AIR))
    digest = hashlib.sha1(np.ascontiguousarray(pts, dtype=np.float64).tobytes()).hexdigest()
    script = _script_vectors(state, pts, time, digest, errors)
    _preview_errors[:] = errors
    if script is not None:
        fields.append((script, ff.COLOR_SCRIPT))
    return pts, cell, fields


def _field_arrows(starts, ends, thickness):
    """Thin arrows from each row of *starts* to the same row of *ends*, each
    head sized by ITS OWN length: a quarter of it, and no wider than a third
    of that, so a weak spot draws a small arrow rather than a full-size head
    on a stub. ``(M, 3)`` triangle corners, arrow by arrow."""
    starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
    ends = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
    diff = ends - starts
    length = np.linalg.norm(diff, axis=1)
    drawn = length >= 1e-9
    starts, ends, diff, length = (
        starts[drawn], ends[drawn], diff[drawn], length[drawn])
    direction = diff / length[:, None]
    head = np.minimum(0.25 * length, 12.0 * thickness)
    radius = np.maximum(head / 3.0, thickness)
    base = ends - direction * head[:, None]
    return _arrows(starts, ends, base, thickness, radius, direction)


def build_force_field_batches(scene, state, view_distance):
    """``[(batch, color), ...]`` for the Visualize overlay, or ``[]``."""
    preview = preview_fields(scene, state)
    if preview is None:
        return []
    pts, cell, fields = preview
    # Thin enough that neighboring arrows never merge: a hundredth of a cell,
    # but not below what stays visible at this zoom.
    thickness = max(cell * 0.01, view_distance * 0.0006)
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batches = []
    for vec, color in fields:
        mag = np.linalg.norm(vec, axis=1)
        finite = np.isfinite(mag)
        if not finite.any():
            continue
        top = float(mag[finite].max())
        if top <= 1e-12:
            continue
        shown = mag[finite] > top * 1e-3
        starts = pts[finite][shown]
        tris = _field_arrows(
            starts, starts + vec[finite][shown] * (0.9 * cell / top), thickness)
        if len(tris):
            batches.append((batch_for_shader(shader, "TRIS", {"pos": tris}), color))
    return batches
