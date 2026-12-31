# File: handlers/seam.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP handlers for tailoring: sew a run of edges of one piece to a run of
# another, edge by edge. Thin adapters over ``mesh_ops.seam_ops``; the
# vertex chains are named in the call, so no edit mode is needed.

import math
from typing import Literal

import bpy  # pyright: ignore

from ...core import edit_sync, seam_joins
from ...core.uuid_registry import object_named
from ._press import press, press_on
from ..decorators import MCPError, group_handler, mcp_handler
from ..deferred import Press
from ..tool_steps import run_steps_over_redraws


def _named(names) -> list:
    """The objects *names* says, a list or comma-separated text."""
    if isinstance(names, str):
        names = [n.strip() for n in names.split(",") if n.strip()]
    return [_object(n) for n in names]


def _joined(names) -> str:
    """*names*, a list or comma-separated text, as an operator takes them."""
    return names if isinstance(names, str) else ",".join(names)


def _object(name: str):
    obj = object_named(name)
    if obj is None:
        raise MCPError(f"Object '{name}' not found in scene")
    if obj.type != "MESH":
        raise MCPError(f"Object '{name}' is not a mesh")
    return obj


# No mesh a seam is drawn on has a run this long, and a range is expanded
# before the mesh can refuse its numbers: "0-2000000000" would fill memory.
MAX_NUMBERS = 1_000_000


def _numbers(value, what: str) -> list[int]:
    """A chain given as a list, or as text such as "0, 1, 2" or "0-5"."""
    if isinstance(value, str):
        out = []
        try:
            for part in value.replace(";", ",").replace("\n", ",").split(","):
                part = part.strip()
                if not part:
                    continue
                low, dash, high = part.partition("-")
                if dash and low.strip():
                    lo, hi = int(low), int(high)
                    if abs(hi - lo) + len(out) >= MAX_NUMBERS:
                        raise MCPError(f"{what} names more than {MAX_NUMBERS} numbers")
                    out += list(range(lo, hi + 1) if lo <= hi else range(lo, hi - 1, -1))
                else:
                    out.append(int(part))
        except ValueError:
            raise MCPError(f"{what} must be vertex numbers such as 0, 1, 2 or 0-5") from None
        return out
    try:
        return [int(v) for v in value]
    except (TypeError, ValueError):
        raise MCPError(f"{what} must be a list of vertex numbers") from None


def _notches(value) -> list[tuple[int, int]]:
    """Notches as pairs, or as text such as "0:0, 5:6"."""
    if value is None:
        return []
    if isinstance(value, str):
        rows = []
        for part in value.replace(";", ",").split(","):
            part = part.strip()
            if part:
                rows.append(part.split(":"))
        value = rows
    try:
        out = [(int(i), int(j)) for i, j in value]
    except (TypeError, ValueError):
        raise MCPError("notches must be pairs of chain positions, such as [[0, 0], [5, 6]] or \"0:0, 5:6\"") from None
    return out


MAX_STRIDE = 100000
MAX_EASE_POWER = 100.0
MAX_EASE_PERCENT = 1000.0
MAX_FOLD = 180.0


def _within(value, what: str, low, high):
    """*value* when it is in [low, high]; a clear refusal otherwise."""
    if not low <= value <= high:
        raise MCPError(f"{what} must be from {low} to {high}; got {value}")
    return value


def _seam_ops():
    from ...mesh_ops import seam_ops
    return seam_ops


def _refuse_during_job() -> None:
    """The seam buttons are greyed while a job walks or reads the frame."""
    from ...mesh_ops.snap_ops import snap_refusal

    refusal = snap_refusal()
    if refusal:
        raise MCPError(refusal)


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise MCPError(str(exc)) from None


def _on_cloth(label, piece, ready_steps, work):
    """Steps that give ``_call(work)`` for *work*, which fastens something to the mesh
    *piece*. What takes long of that goes ahead of it in slices, those of *ready_steps*."""
    def steps(_run, _seconds):
        ready = yield from ready_steps(bpy.context.scene, piece)
        with ready:
            return _call(work)

    return (yield from run_steps_over_redraws(label, steps))


def _stitch_stiffness(value) -> float:
    from .scene import _checked_stitch_stiffness
    return _checked_stitch_stiffness(value)


def _pair(object_a: str, object_b: str):
    from .scene import _resolve_merge_pair
    return _resolve_merge_pair(object_a, object_b)


def _lies(scene, ops, pair, seam) -> dict:
    """How the allowances of *seam* lie, as the tools take it."""
    held = seam.get("allowance")
    if not held:
        return {"allowance": "none"}
    piece = ops.pair_roles(scene, pair)[0 if held["on"] == "a" else 1]
    return {"allowance": held["kind"], "allowance_width": held["width"], "allowance_on": piece.name if piece else ""}


def _laid(allowance, width, on) -> dict:
    """The arguments about the seam allowance that were given."""
    if width is not None:
        _within(width, "allowance_width", 0.0001, 1.0)
    given = {"allowance": allowance, "allowance_width": width, "allowance_on": _object(on) if on else None}
    return {key: value for key, value in given.items() if value is not None}


def _row(ops, scene, pair, index: int, seam, arrays: dict) -> dict:
    row = dict(seam) if isinstance(seam, dict) else {"seam": seam}
    row.update(_lies(scene, ops, pair, row))
    row["index"] = index
    row["pleated"] = row.pop("at", None) is not None
    row["welded"] = bool(row.get("welded"))
    row["weld_when_closed"] = bool(row.pop("joins", False))
    if seam_joins.waits(scene, seam):
        row["weld_problem"] = "Sew First is off, so nothing closes this seam before it is to weld; set sew_first_frames"
    row["notch_pairs"] = [list(n) for n in row.get("notches", [])]
    # A deleted piece or a changed mesh must not hide the other seams.
    problem = ops.seam_issue(scene, pair, seam)
    if problem:
        row["problem"] = problem
    else:
        row.update(_call(ops.seam_stats, scene, pair, index, arrays))
    return row


def _grouped() -> list:
    """The objects of the scene's active groups."""
    from ...models.groups import iterate_active_object_groups
    from ...core.uuid_registry import resolve_assigned

    return [obj for group in iterate_active_object_groups(bpy.context.scene)
            for obj in (resolve_assigned(a) for a in group.assigned_objects) if obj is not None]


def _unwelded(pair, seam) -> str:
    """What to add to a message about a fold that does not act yet."""
    acts = pair.weld or _seam_ops().one_cloth(seam)
    return "" if acts or not seam["fold_angle"] else "; it folds once the pair's weld is on"


# What a tool refuses of its values alone. The node editor's Apply asks these
# before its first write (nodes/refusals.py).


def _check_seam_values(stride=1, ease_power=2.0, fold_angle=None, stitch_stiffness=None):
    """The stiffness as it is stored, or the refusal of sew_seam."""
    _within(stride, "stride", 1, MAX_STRIDE)
    _within(ease_power, "ease_power", 1.0, MAX_EASE_POWER)
    if fold_angle is not None:
        _within(fold_angle, "fold_angle", -MAX_FOLD, MAX_FOLD)
    return None if stitch_stiffness is None else _stitch_stiffness(stitch_stiffness)


def _check_tack_values(vertex_a=None, at_a=None, vertex_b=None, at_b=None, radius=None, distance=None,
                       strength=None):
    """The two places, or the refusal of tack."""
    spots = []
    for side, vertex, at in (("a", vertex_a, at_a), ("b", vertex_b, at_b)):
        if vertex is not None and at is not None:
            raise MCPError(f"Give either vertex_{side} or at_{side}, not both")
        if at is not None and (len(at) != 2 or not all(math.isfinite(x) for x in at)):
            raise MCPError(f"at_{side} must be two finite numbers, u and v")
        spots.append(at if vertex is None else int(vertex))
    if spots[0] is None:
        raise MCPError("Say where on the first piece: vertex_a or at_a")
    for value, what, low, high in ((radius, "radius", 0.0005, 1.0), (distance, "distance", 0.0001, 1.0),
                                   (strength, "strength", 0.0, 1.0e6)):
        if value is not None:
            _within(value, what, low, high)
    return spots


def _check_view_values(lining=None, edge=None, smoothness=None, thickness=None, handmade=None,
                       stitch_dents=None, wear=None, fuzz=None):
    for material in (lining, edge):
        _check_thread_material(material or None)
    for value, what, low, high in (
            (smoothness, "smoothness", 0, 3), (thickness, "thickness", 0.0, 1000.0), (handmade, "handmade", 0.0, 1.0),
            (stitch_dents, "stitch_dents", 0.0, 1.0), (wear, "wear", 0.0, 1.0), (fuzz, "fuzz", 0.0, 1.0)):
        if value is not None:
            _within(value, what, low, high)


def _check_thread_material(material=None):
    if material is not None and material not in bpy.data.materials:
        raise MCPError(f"There is no material '{material}'")


def _check_fasten_values(vertex=None, at=None, lift=None, turn=None):
    if vertex is not None and at is not None:
        raise MCPError("Give either vertex or at, not both")
    if at is not None and (len(at) != 2 or not all(math.isfinite(x) for x in at)):
        raise MCPError("at must be two finite numbers, u and v")
    if lift is not None:
        _within(lift, "lift", -1000.0, 1000.0)
    if turn is not None:
        _within(turn, "turn", -360.0, 360.0)


# [feature] tool:sew_seam
@mcp_handler
def sew_seam(
    object_a: str,
    vertices_a: list[int] | str,
    object_b: str,
    vertices_b: list[int] | str,
    name: str = "",
    reverse: bool | None = None,
    notches: list[list[int]] | str | None = None,
    stride: int = 1,
    ease: str = "uniform",
    ease_power: float = 2.0,
    auto_notches: bool = False,
    fold_angle: float | None = None,
    fold_side: str = "",
    weld: bool | None = None,
    stitch_stiffness: float | None = None,
    pleated: bool = False,
    allowance: str | None = None,
    allowance_width: float | None = None,
    allowance_on: str = "",
    welded: bool | None = None,
    weld_when_closed: bool | None = None,
):
    """Sew a run of edges of object A to a run of edges of object B, like the Sew button.

    Each vertex of A is tied to the point of B at the same fraction of the way along the seam, by arc length.
    A longer side is eased in; ``ease_percent`` reports how much. Notches pin vertex i of A to vertex j of B.
    The pair is made when the two objects have none, and the seam is added to it. A stitch a snap stored on the pair is replaced by the seams'.
    Both are SHELL. The same object twice sews a seam within it, such as a dart. Nothing moves. Sewing the same two runs again changes that seam.
    A run may go round corners; join runs end to end into one list of vertices. Each step of a run follows an edge of the mesh, or it is refused.
    ``ease_level`` grades the ease (matched, ease, heavy, mismatch). ``ease_taken_up`` says whether pleats, an ease gathered at one place or Ease In takes it up. ``gap_status`` says whether the pieces start too close for the solver (too_close; use bring_pieces_together).
    Use get_edge_run to find the vertices of a run, or suggest_seams to find the runs.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_a: Name of the piece whose vertices are tied (the stitch source).
        vertices_a: A's run as vertex numbers in order, a list or text such as "0-5" or "0, 1, 2". Runs may be joined end to end into one list.
        object_b: Name of the piece sewn to.
        vertices_b: Vertex numbers of B's run, in order.
        name: A label for the seam.
        reverse: True when B runs against A. Left out, the better direction is chosen.
        notches: Pairs [i, j] of chain positions (not vertex numbers): position i of A meets position j of B. Text such as "0:0, 5:6" also works.
        stride: Tie every n-th vertex of A (the ends always), 1 to 100000.
        ease: Where the extra length of the longer run is gathered: uniform, middle, start or end.
        ease_power: How sharply it gathers (1 to 100); uniform ignores it.
        auto_notches: Add a notch at each pair of corresponding corners, when both runs have as many.
        fold_angle: The angle in degrees (-180 to 180) the seam rests at while the pair's weld is on or the seam is welded. 0 is flat, 180 lays the pieces on each other. Positive folds toward the front, where the face normals point. Left out, a new seam is flat and one sewn again keeps its fold.
        fold_side: The piece whose front fold_angle is given for. Needed only where the fronts of the two pieces look to opposite sides.
        pleated: A is pleated and runs back and forth along B. Where A lies at B, each vertex ties to the point of B beside it. Laid anywhere else, A ties as it is pressed, from one end of B to the other. B is then the run the whole pressed edge covers. Takes no notches, reverse or ease.
        welded: Join the edges vertex to vertex in the simulation, so they cannot slide. Both must be divided alike and start together. Its fold_angle acts without the pair's weld, where the fronts of both sides agree. Left out, a new seam is stitched.
        weld_when_closed: Sew the seam first and join its edges vertex to vertex once it has closed, from the end of Sew First on. Both must be divided alike but may start apart. Its fold_angle acts once closed, where the fronts of both sides agree. It is no longer welded from the start. get_remote_status tells which points stayed stitched.
        weld: Make the pair's seams bend like the cloth around them, as set_merge_pair_properties. Every seam of the pair then needs stride 1. Left out, the pair keeps its own.
        stitch_stiffness: Stiffness of the pair's stitch, 0 or greater, as set_merge_pair_properties. Left out, the pair keeps its own.
        allowance: How the cloth beyond the seam lies: none, open, to_one_side or felled. The solve makes the strip along the seam as stiff as its layers. It is no flap that hangs or lifts. Left out, a new seam has none and one sewn again keeps its own.
        allowance_width: How far the layers reach from the seam, in meters, 0.0001 to 1. 0.01 for a new one.
        allowance_on: The piece the allowances lie on with to_one_side and felled. object_a for a new one.
    """
    _refuse_during_job()
    # Judged before the seam is made, so a refusal writes nothing.
    stiffness = _check_seam_values(stride, ease_power, fold_angle, stitch_stiffness)
    ops = _seam_ops()
    obj_a, obj_b = _object(object_a), _object(object_b)
    pair, index = _call(
        ops.add_seam, bpy.context.scene, obj_a, _numbers(vertices_a, "vertices_a"),
        obj_b, _numbers(vertices_b, "vertices_b"),
        name=name, reverse=reverse, notches=_notches(notches), stride=int(stride),
        ease=ease, ease_power=float(ease_power), auto_notches=bool(auto_notches),
        fold_angle=fold_angle, fold_side=_object(fold_side) if fold_side else None,
        pleated=bool(pleated), welded=welded, joins=weld_when_closed, **_laid(allowance, allowance_width, allowance_on))
    if weld is not None:
        pair.weld = weld
    if stiffness is not None:
        pair.stitch_stiffness = stiffness
    stats = _call(ops.seam_stats, bpy.context.scene, pair, index)
    seam = ops.read_seams(pair)[index]
    fold = seam["fold_angle"]
    return {
        "message": f"Sewed {obj_a.name} to {obj_b.name}: seam {index}" + _unwelded(pair, seam),
        "pair": [obj_a.name, obj_b.name],
        "seam": index,
        "ties": stats["ties"],
        "ease_percent": stats["ease_percent"],
        "fold_angle": fold,
        **_lies(bpy.context.scene, ops, pair, seam),
        "welded": bool(seam.get("welded")),
        "weld_when_closed": bool(seam.get("joins")),
        **{k: v for k, v in stats.items() if k in (
            "length_a", "length_b", "notches", "ease_level", "ease_taken_up", "gap", "keep_gap", "gap_status", "pleated")},
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_seams
@mcp_handler
def list_seams(object_a: str = "", object_b: str = ""):
    """List the seams of every merge pair, or of the pair of two named objects.

    Each pair names the piece of side A and of side B (``side_a``, ``side_b``).
    Each seam has its ``index`` in the pair, its vertex runs ``a`` and ``b``, its ``notch_pairs``, ``length_a``, ``length_b``, ``ease_percent``, ``ties`` and ``notches``. Its ``fold_angle`` is in degrees, toward the front of ``side_a``.
    ``allowance`` tells how the cloth beyond the seam lies, with its ``allowance_width`` and the piece ``allowance_on`` it lies on.
    A seam that cannot be built, as a piece is gone, has a ``problem`` text instead of the numbers.

    Args:
        object_a: Name of one object in the pair. Empty lists every pair.
        object_b: Name of the other, in either order.
    """
    from ...models.groups import get_addon_data, member_index

    from ...mesh_ops.merge_ops import pair_object_names

    ops = _seam_ops()
    scene = bpy.context.scene
    if bool(object_a) != bool(object_b):
        raise MCPError("Pass both object_a and object_b, or neither")
    pairs = [_pair(object_a, object_b)] if object_a else list(get_addon_data(scene).state.merge_pairs)
    out = []
    arrays = {}  # each piece is read once for every seam of the list
    with member_index():        # both pieces of every seam are asked for their group
        for pair in pairs:
            seams = ops.read_seams(pair)
            if not seams:
                continue
            side_a, side_b = ops.pair_roles(scene, pair)
            # The names the objects have now; the pair stores those they had.
            name_a, name_b, _missing = pair_object_names(pair)
            out.append({
                "object_a": name_a,
                "object_b": name_b,
                "side_a": side_a.name if side_a else name_a,
                "side_b": side_b.name if side_b else name_b,
                "seams": [_row(ops, scene, pair, i, s, arrays) for i, s in enumerate(seams)],
            })
    return {"pairs": out}


# [node] action.remove_seam
# [feature] tool:remove_seam
@mcp_handler
def remove_seam(object_a: str, object_b: str, index: int):
    """Remove one seam of a merge pair and rebuild the pair's stitch from the seams left.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_a: Name of one object in the pair.
        object_b: Name of the other, in either order.
        index: Seam number, as list_seams reports it.
    """
    _refuse_during_job()
    ops = _seam_ops()
    pair = _pair(object_a, object_b)
    from ...mesh_ops.merge_ops import pair_label

    _call(ops.remove_seam, bpy.context.scene, pair, int(index))
    left = len(ops.read_seams(pair))
    message = f"Seam {index} removed from {pair_label(pair)}"
    if left and not pair.cross_stitch_json:
        message += "; the seams left cannot be built, so the pair has no stitch (see list_seams)"
    return {"message": message, "seams_left": left}


# [node] action.select_seam
# [feature] tool:select_seam
@mcp_handler
def select_seam(object_a: str, object_b: str, index: int):
    """Make a seam the one the Tailor panel edits and select its edges on both pieces, as the panel's buttons do.

    The edges show in Edit Mode. Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_a: Name of one object in the pair.
        object_b: Name of the other, in either order.
        index: Seam number, as list_seams reports it.
    """
    from ...core.op_reports import hearing
    from ...models.groups import get_addon_data

    _refuse_during_job()
    ops = _seam_ops()
    pair = _pair(object_a, object_b)
    if not 0 <= index < len(ops.read_seams(pair)):
        raise MCPError(f"The pair has no seam {index}; see list_seams")
    number = list(get_addon_data(bpy.context.scene).state.merge_pairs).index(pair)
    with hearing() as said:
        press(bpy.ops.object.tailor_select_seam, said, "The seam could not be selected",
              pair_index=number, seam_index=index)
        bpy.ops.object.tailor_activate_seam(pair_index=number, seam_index=index)
    return {"message": f"Selected seam {index}", "index": index, "notes": said.of("INFO")}


# [node] seam
# [feature] tool:update_seam
@mcp_handler
def update_seam(
    object_a: str,
    object_b: str,
    index: int,
    name: str | None = None,
    reverse: bool | None = None,
    notches: list[list[int]] | str | None = None,
    stride: int | None = None,
    ease: str | None = None,
    ease_power: float | None = None,
    auto_notch: bool = False,
    corner_degrees: float | None = None,
    fold_angle: float | None = None,
    fold_side: str = "",
    fold_from_start: bool = False,
    pleated: bool | None = None,
    allowance: str | None = None,
    allowance_width: float | None = None,
    allowance_on: str = "",
    welded: bool | None = None,
    weld_when_closed: bool | None = None,
):
    """Change a seam and rebuild its ties. Omitted arguments stay as they are.

    Pass notches as an empty list to clear them. auto_notch replaces the notches by one at each pair of corresponding corners. When neither run has a corner, it puts one at the middle, unless corner_degrees is given.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_a: Name of one object in the pair.
        object_b: Name of the other, in either order.
        index: Seam number, as list_seams reports it.
        name: A new label.
        reverse: True when B runs against A.
        notches: Pairs [i, j] of chain positions, or text such as "0:0, 5:6".
        stride: Tie every n-th vertex of A (the ends always), 1 to 100000.
        ease: Where the extra length is gathered: uniform, middle, start or end.
        ease_power: How sharply it gathers (1 to 100).
        auto_notch: Notch the corresponding corners; refused when the corner counts differ.
        pleated: True ties each vertex of A where the pleats put it, as in sew_seam, clearing notches, reverse and ease. False goes back to ties along the seam.
        welded: True joins the edges vertex to vertex in the simulation (see sew_seam). False stitches them.
        weld_when_closed: True sews the seam and joins its edges once it has closed (see sew_seam). False stitches them.
        corner_degrees: With auto_notch, a vertex where the run turns by at least this angle is a corner (5 to 170). 35 when omitted.
        fold_angle: The angle in degrees (-180 to 180) the seam rests at while the pair's weld is on or the seam is welded. 0 is flat. Positive folds toward the front, where the face normals point.
        fold_side: The piece whose front fold_angle is given for. Needed only where the fronts of the two pieces look to opposite sides.
        fold_from_start: Set the fold to the angle the pieces have along the seam in the start pose. ``fold_range`` in the answer is its least and greatest value along the seam.
        allowance: How the cloth beyond the seam lies, as in sew_seam: none, open, to_one_side or felled.
        allowance_width: How far the layers reach from the seam, in meters, 0.0001 to 1.
        allowance_on: The piece the allowances lie on with to_one_side and felled.
    """
    _refuse_during_job()
    if corner_degrees is not None:
        corner_degrees = float(_within(corner_degrees, "corner_degrees", 5.0, 170.0))
    changes = {}
    if name is not None:
        changes["name"] = name
    if reverse is not None:
        changes["reverse"] = bool(reverse)
    if notches is not None:
        changes["notches"] = _notches(notches)
    if stride is not None:
        changes["stride"] = int(_within(stride, "stride", 1, MAX_STRIDE))
    if ease is not None:
        changes["ease"] = ease
    if ease_power is not None:
        changes["ease_power"] = float(_within(ease_power, "ease_power", 1.0, MAX_EASE_POWER))
    if fold_angle is not None:
        if fold_from_start:
            raise MCPError("Pass fold_angle or fold_from_start, not both")
        changes["fold_angle"] = float(_within(fold_angle, "fold_angle", -MAX_FOLD, MAX_FOLD))
        changes["fold_side"] = _object(fold_side) if fold_side else None
    elif fold_side:
        raise MCPError("fold_side goes with fold_angle")
    if pleated is not None:
        if pleated and auto_notch:
            raise MCPError("A pleated seam takes no notches: pass pleated or auto_notch, not both")
        changes["pleated"] = bool(pleated)
    changes.update(_laid(allowance, allowance_width, allowance_on))
    if welded is not None:
        changes["welded"] = bool(welded)
    if weld_when_closed is not None:
        changes["joins"] = bool(weld_when_closed)
    if not changes and not auto_notch and not fold_from_start:
        raise MCPError("Nothing to set: pass name, reverse, notches, stride, ease, auto_notch, fold_angle, fold_from_start, pleated, welded, weld_when_closed or allowance")
    ops = _seam_ops()
    scene = bpy.context.scene
    pair = _pair(object_a, object_b)
    before = (pair.seams_json, pair.cross_stitch_json)
    if changes:
        _call(ops.update_seam, scene, pair, int(index), **changes)
    if auto_notch and not _call(ops.auto_notch_seam, scene, pair, int(index), corner_degrees):
        # A refused call writes nothing: take back the changes made above.
        pair.seams_json, pair.cross_stitch_json = before
        raise MCPError("The two runs do not have the same corners; nothing was changed")
    message, extra = f"Seam {index} updated", {}
    if fold_from_start:
        try:
            fold, low, high = ops.fold_from_pose(scene, pair, int(index))
        except ValueError as exc:
            pair.seams_json, pair.cross_stitch_json = before
            raise MCPError(str(exc)) from None
        extra["fold_range"] = [low, high]
        if ops.fold_varies(fold, low, high):
            message += f"; its fold is {fold:.0f} degrees, the mean: it goes from {low:.0f} to {high:.0f} along the seam"
    seam = ops.read_seams(pair)[int(index)]
    if fold_angle is not None or fold_from_start:
        message += _unwelded(pair, seam)
    return {"message": message, "seam": _row(ops, scene, pair, int(index), seam, {}), **extra}


# [node] action.rebuild_seams
# [feature] tool:rebuild_seams
@mcp_handler
def rebuild_seams(object_a: str, object_b: str):
    """Rebuild a pair's stitch from its seams, after the meshes or their positions changed.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_a: Name of one object in the pair.
        object_b: Name of the other, in either order.
    """
    _refuse_during_job()
    ops = _seam_ops()
    pair = _pair(object_a, object_b)
    # With no seam, a rebuild empties the stitch a snap stored on the pair.
    if not _call(ops.read_seams, pair):
        raise MCPError("This pair has no seams")
    _call(ops.rebuild_pair, bpy.context.scene, pair)
    from ...mesh_ops.merge_ops import pair_label

    return {"message": f"Seams rebuilt: {pair_label(pair)}",
            "seams": len(ops.read_seams(pair))}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_edge_run
@mcp_handler
def get_edge_run(object_name: str, edges: list[int] | str = "selected", grow: bool = False):
    """Find the runs of connected edges among some edges, as ordered vertex chains for sew_seam.

    A run ends at a vertex shared by three edges. A closed run does not repeat its first vertex.
    ``length`` is in world units.
    With ``grow``, one edge gives the whole run that a click on it picks in Tailor Mode. It goes on along the border, the marked seam or sharp edges, or straight across a grid. It stops at a corner.

    Args:
        object_name: Name of a mesh object.
        edges: Edge numbers as a list or text such as "0-9", or "selected" for the edges selected in Edit Mode.
        grow: Grow the one edge given into the run Tailor Mode picks there.
    """
    import bmesh  # pyright: ignore
    import numpy as np

    from ...core import seam

    obj = _object(object_name)
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    if isinstance(edges, str) and edges.strip().lower() == "selected":
        if obj.mode == "EDIT":
            bm = bmesh.from_edit_mesh(obj.data)
            pairs = [(e.verts[0].index, e.verts[1].index) for e in bm.edges if e.select]
        else:
            pairs = [tuple(e.vertices) for e in obj.data.edges if e.select]
    else:
        wanted = _numbers(edges, "edges")
        count = len(obj.data.edges)
        bad = [i for i in wanted if not 0 <= i < count]
        if bad:
            raise MCPError(f"'{object_name}' has {count} edges; no edge {bad[0]}")
        pairs = [tuple(obj.data.edges[i].vertices) for i in wanted]
    if not pairs:
        raise MCPError("No edges: select edges in Edit Mode, or pass edge numbers")
    matrix = np.array(obj.matrix_world)
    runs = []
    if grow:
        from ...core import seam_pick
        from ...ui.dynamics.tailor_mode import _Piece

        if len(pairs) != 1:
            raise MCPError(f"grow takes one edge; {len(pairs)} given")
        piece = _Piece(bpy.context.scene, obj)
        start = piece.edge_between(*pairs[0])
        found = [seam_pick.grow_run(start, piece.edges, piece.kinds, piece.pos)]
    else:
        found = seam.chains_from_edges(pairs)
    for vertices, closed in found:
        points = np.array([tuple(obj.data.vertices[v].co) for v in vertices])
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        if closed:
            points = np.vstack([points, points[:1]])
        runs.append({"vertices": [int(v) for v in vertices], "closed": bool(closed),
                     "length": float(seam.chain_length(points))})
    return {"object": obj.name, "runs": runs}


# [node] action.suggest_seams
# [feature] tool:suggest_seams
@mcp_handler
def suggest_seams(
    objects: list[str] | str = "",
    min_score: float = 0.6,
    max_ease_percent: float = 10.0,
    accept: list[int] | str = "",
):
    """Find seams: propose matching boundary runs between cloth pieces, best first.

    Each boundary of a piece is cut at its corners into runs. Two runs of different pieces score by their length (the ease), the corners they share and how near their ends are. Each run is used once. A run a seam already uses is left out.
    Every suggestion holds the arguments of sew_seam (object_a, vertices_a, object_b, vertices_b), its ``score`` (0 to 1), its ease in percent and ``reverse``.
    ``through_body`` is true when its ties run through a Static object, as at a waist or a hem: an opening, seldom a seam. "all" leaves those out.
    Pass ``accept`` to sew some or all of them: suggestion numbers such as "0, 2", or "all".
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        objects: Names of the Shell pieces, as a list or comma-separated text. Empty takes every Shell piece.
        min_score: Lowest score to suggest, 0 to 1.
        max_ease_percent: Longest difference between the two runs, in percent (0 to 1000).
        accept: Suggestions to sew, by number, or "all" but the openings. Empty only suggests. One that cannot be sewn is listed in ``failed``.
    """
    _refuse_during_job()
    _within(min_score, "min_score", 0.0, 1.0)
    _within(max_ease_percent, "max_ease_percent", 0.0, MAX_EASE_PERCENT)
    ops = _seam_ops()
    scene = bpy.context.scene
    pieces = _named(objects)
    # The button searches every piece when the selection holds fewer than two,
    # which would here sew pieces the caller did not name.
    for piece in pieces:
        if not ops._is_shell(scene, piece):
            raise MCPError(f"'{piece.name}' is not in a Shell group")
    if pieces and len(set(objects)) < 2:
        raise MCPError("objects must name two or more pieces, or be empty for every Shell piece")
    try:
        found = yield from run_steps_over_redraws("Find Seams", lambda job, _seconds: ops.suggest_seams_steps(
            scene, pieces, min_score=float(min_score), max_ease_percent=float(max_ease_percent), job=job))
    except ValueError as exc:
        raise MCPError(str(exc)) from None
    for k, item in enumerate(found):
        item["index"] = k
    sewn, failed = [], []
    if isinstance(accept, str) and accept.strip().lower() == "all":
        chosen = [k for k, item in enumerate(found) if not item["through_body"]]
    else:
        chosen = _numbers(accept, "accept") if accept else []
    for k in chosen:
        if not 0 <= k < len(found):
            raise MCPError(f"No suggestion {k}; {len(found)} found")
    for k in chosen:
        item = found[k]
        # As the button does: one pair that cannot be sewn (a welded one) is
        # reported and the rest are sewn, so no error leaves seams behind.
        try:
            pair, index = ops.add_seam(
                scene, _object(item["object_a"]), item["vertices_a"],
                _object(item["object_b"]), item["vertices_b"])
        except ValueError as exc:
            failed.append({"suggestion": k, "error": str(exc)})
            continue
        sewn.append({"suggestion": k, "pair": [item["object_a"], item["object_b"]], "seam": index})
    if failed and not sewn:
        raise MCPError("; ".join(row["error"] for row in failed))
    return {"message": f"{len(found)} seams found" + (f", {len(sewn)} sewn" if sewn else "")
                       + (f", {len(failed)} could not be sewn" if failed else ""),
            "suggestions": found, "sewn": sewn, "failed": failed}


# [node] action.bring_pieces_together
# [feature] tool:bring_pieces_together
@mcp_handler
def bring_pieces_together(object_a: str, object_b: str, index: int = -1):
    """Move the pair's piece A so that a seam starts at the solver's safe gap from piece B.

    A seam whose pieces start closer than the contact offsets stops the solver; this is the snap gap rule applied to a seam. The move is a plain translation of the piece, and the stitch is rebuilt.
    Where a STATIC object lies in the way, piece A and all that is sewn to it go round it, as arrange_on does.
    ``arranged`` then names them, and ``translation`` is null.
    Pieces already farther apart are brought in.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_a: Name of one object in the pair.
        object_b: Name of the other, in either order.
        index: Seam number, as list_seams reports it. -1 takes the selected seam.
    """
    _refuse_during_job()
    _within(index, "index", -1, 2**31 - 1)
    from ...models.groups import get_addon_data

    ops = _seam_ops()
    pair = _pair(object_a, object_b)
    pairs = list(get_addon_data(bpy.context.scene).state.merge_pairs)
    seam = int(index) if int(index) >= 0 else pair.seams_index
    if not 0 <= seam < len(ops.read_seams(pair)):
        raise MCPError("No such seam")
    ops.last_brought.clear()
    try:
        yield Press(bpy.ops.object.tailor_bring_together, pair_index=pairs.index(pair), seam_index=seam)
    except RuntimeError:
        if "refused" not in ops.last_brought:
            raise
        raise MCPError(ops.last_brought["refused"]) from None
    done = ops.last_brought["done"]
    return {"message": done["said"], **{k: v for k, v in done.items() if k != "said"}}


# [feature] tool:arrange_on
@mcp_handler
def arrange_on(objects: list[str] | str = "", collider: list[str] | str = "",
               clearance: float = 0.0035, layers: list[str] | str = ""):
    """Bring sewn, flat cut pieces from rough places round the figure to a start the solver accepts.

    The pieces are moved and bent until nothing crosses, the seams are nearly shut and the cloth has its cut size. Lay each piece roughly at its side of the body and sew first.
    It EDITS THE VERTEX COORDINATES of the pieces, for the start frame, and leaves the timeline where it stands. One undo reverts it. When it finds no clean start it is an error that names what still crosses, and every piece is where it was.
    ``stretched`` counts the triangles still over their Strain Limit: turn on Ease In for them.
    ``too_small`` counts those over 10 % longer than cut where no Strain Limit or no flat pattern holds the piece. Cut such a piece larger.
    ``longest_percent`` is the most any piece is stretched, and ``worst`` names the piece to look at first.
    ``too_small_percent`` is how much larger than its cut that piece is there, over a small patch, and ``worst_height`` is the height of the place. ``small_spot`` is true when only a few triangles are too long, so the piece is not too small.
    ``crumpled`` counts, by piece, the triangles too far out of shape for Transfer. ``crumpled_height`` is the height of the worst one.
    ``starts_long`` gives, by piece, how many percent longer than cut a small patch of it starts where Ease In will draw it in.
    ``patterns`` names the flat pieces whose shape is now their flat pattern, in a new UV map "Cut". A pattern that was set stays.
    It takes seconds for a skirt, up to minutes for a jacket.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        objects: Names of the Shell pieces to move, as a list or comma-separated text. Empty moves every one. The others stay and are kept clear of.
        collider: Names of the Static objects to go round, as a list or comma-separated text. Empty takes every one. With none, the pieces are arranged where they lie.
        clearance: How far the cloth starts off the figure, in scene units, 0 to 0.1.
        layers: Names of pieces that lie on each other, the inner one first, as a list or comma-separated text. The others keep the order they start in. Give it when two pieces are said to still cross.
    """
    from ...mesh_ops import arrange_ops

    _refuse_during_job()
    _within(clearance, "clearance", 0.0, arrange_ops.MAX_CLEARANCE)
    arrange_ops.last.clear()
    try:
        yield Press(
            bpy.ops.object.tailor_arrange, objects=_joined(objects), collider=_joined(collider),
            clearance=float(clearance), layers=_joined(layers))
    except RuntimeError:
        if "refused" not in arrange_ops.last:
            raise
        raise MCPError(arrange_ops.last["refused"]) from None
    done = arrange_ops.last["done"]
    return {"message": arrange_ops.summary(done, bpy.context.scene), **done}


# [feature] tool:flatten_to_pattern
@mcp_handler
def flatten_to_pattern(object_name: str, uv_map: str = "UVMap"):
    """Lay a curved piece flat with as little stretch as possible and write it, in meters, to a UV map.

    Then set_rest_shape_source with source UV_PATTERN, that map and pattern_scale 1 cuts the cloth from it.
    ``worst_stretch_percent`` is the most the placed piece is longer or shorter than the flat one anywhere.
    The piece is one part with one outline: a closed surface, a tube or a piece with a hole is refused.
    It is refused too when it cannot lie flat without folding over. The UV map is overwritten; other maps stay.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_name: Name of the mesh.
        uv_map: UV map to write; made when the mesh has none of that name.
    """
    _refuse_during_job()
    from ...mesh_ops.flatten_ops import last_flattened

    obj = _object(object_name)
    last_flattened.clear()
    last_flattened["asked"] = obj.name
    try:
        yield Press(bpy.ops.object.tailor_flatten, uv_map=uv_map)
    except RuntimeError:
        # The operator's own words, not those ``bpy.ops`` puts around them.
        if "error" in last_flattened:
            raise last_flattened.pop("error") from None
        if "refused" not in last_flattened:
            raise
        raise MCPError(last_flattened["refused"]) from None
    finally:
        last_flattened.pop("asked", None)
    worst = last_flattened["worst"]
    return {
        "message": f"Laid {obj.name} flat in UV map {uv_map}: worst stretch {worst:.1f}%",
        "object": obj.name,
        "uv_map": uv_map,
        "worst_stretch_percent": worst,
    }


# [feature] tool:add_finished_view
@mcp_handler
def add_finished_view(
    objects: list[str] | str = "",
    smoothness: int | None = None,
    thickness: float | None = None,
    firm: list[str] | str | None = None,
    seam_lines: bool | None = None,
    lining: str | None = None,
    facing: str | None = None,
    edge: str | None = None,
    plies: dict | None = None,
    handmade: float | None = None,
    stitch_dents: float | None = None,
    wear: float | None = None,
    fuzz: float | None = None,
    view_name: str | None = None,
):
    """Show the pieces as one finished garment: the seams joined, the cloth smooth and with a thickness.

    Adds the object "Finished View". It follows the pieces on every frame, takes no part in the simulation, and is what renders; the pieces are left out of the render. Called again, it replaces the view, for a new look, or for seams or meshes changed since.
    Each garment can have a view of its own, with its own look: naming pieces that no view shows adds one. A piece is in one view. An argument left out keeps what that view has.
    Only sewn seams join cloth. A seam whose run lies on the face of a piece, as a pocket's does, keeps its layers apart and counts in ``layers_kept``. A seam that has not closed on a frame stays open there.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        objects: Names of cloth pieces, as a list or comma-separated text. The view shows them, sewn or not, and all that is sewn to them. A view that shows one of them is made again with all its pieces. Empty makes every view again, and gives each the look told here; the answer is then in ``views``, if there are several. Without a view it takes every sewn piece and the cloth in the groups with them, such as a belt. ``not_shown`` lists the cloth that no seam joins and that is left out, with the reason.
        smoothness: How often each face is divided to smooth the cloth, 0 to 3. The render divides once more. 0 shows the simulated faces. Left out, it stays as it is (1 at first).
        thickness: How thick the cloth is shown, in scene units. 0 shows a single surface. Left out, it stays as it is (0.002 at first).
        firm: Names of pieces, as a list or comma-separated text, whose seams close on their own edge instead of halfway, such as a waistband. Empty text makes none firm. Left out, it stays as it is. A run gathered into a shorter one gives way without this.
        seam_lines: Whether the closed seams are pressed into a shallow groove, in the cloth's own color. Left out, it stays as it is (off at first).
        lining: Name of the material the inside of the cloth shows. Empty text shows the same cloth on both sides. Left out, it stays as it is. It needs a thickness.
        facing: Name of a vertex group of the pieces where the inside keeps the outer cloth, such as a hem. Empty text for none. Left out, it stays as it is.
        edge: Name of the material of the cut edges, as painted leather has. It laps a little onto both faces. Turned edges keep the cloth. Empty text shows the cloth there. Left out, it stays as it is. It needs a thickness.
        plies: Of how many layers of cloth pieces are made, as ``{"Strap": 2}``, 0.1 to 100. A piece is shown that many times as thick, and at a seam the thickness changes over one face. A piece not named has 1. Left out, it stays as it is.
        handmade: How much the stitches and round buttons on the view look sewn by hand, 0 to 1. The stitches get uneven, a row wanders, and buttons are a little turned. Try 0.25; 1 looks clumsy. Left out, it stays as it is (0 at first, a machine's work).
        stitch_dents: How deep rows of stitches draw the cloth in, 0 to 1. It shows on materials that have the node group "Stitch Dents" before their Normal. Left out, it stays as it is (1 at first).
        wear: How worn the cloth looks, 0 to 1, for materials that read the point attribute "ppf_wear". 1 is pale, on ridges of creases, seams and edges; -1 is dark, in valleys. It is measured on the fetched frames, and again after each fetch. ``wear_missing`` in the answer says why there are no creases, as before the first fetch. Left out, it stays as it is (0 at first).
        view_name: Name of the view, the same field as in the panel. Refused if another object has that name, or if there are several views and you give no ``objects``.
        fuzz: How much loose fiber stands off the cloth, 0 to 1, as hair curves in the cloth's own color. It shows in the render only. Use it for stills and keep it 0 in films: the number of fibers follows the camera. Call this again after moving the camera nearer, which decides how many fibers are drawn. ``fuzz_missing`` in the answer says why there are none. Left out, it stays as it is (0 at first).
    """
    from ...mesh_ops import finished_ops

    _refuse_during_job()
    pieces = _named(objects)
    held = None if firm is None else _named(firm)
    scene = bpy.context.scene
    sewn = _call(finished_ops.sewn_garment, scene, [])
    for piece in pieces:
        if piece.name not in sewn and not _seam_ops()._is_shell(scene, piece):
            raise MCPError(f"'{piece.name}' is no cloth of a Shell group")
    for piece in held or ():
        if piece.name not in sewn:
            raise MCPError(f"'{piece.name}' is not sewn to anything")
    _check_view_values(lining, edge, smoothness, thickness, handmade, stitch_dents, wear, fuzz)
    counts = None if plies is None else {}
    for name, count in (plies or {}).items():
        piece = scene.objects.get(name)
        if piece is None:
            raise MCPError(f"There is no object '{name}'")
        _within(count, f"plies of '{name}'", 0.1, 100.0)
        counts[piece] = float(count)
    if facing and not any(facing in o.vertex_groups for o in [*pieces, *(bpy.data.objects[n] for n in sewn)]):
        raise MCPError(f"No sewn piece has a vertex group '{facing}'")
    if view_name is not None:
        views = finished_ops.finished_views(scene)
        ours = [finished_ops.finished_view(scene, piece) for piece in pieces] or (views if len(views) == 1 else [])
        if not view_name.strip():
            raise MCPError("view_name must not be empty")
        if not pieces and len(views) > 1:
            raise MCPError("There are several views; name the pieces of the one to rename")
        other = bpy.data.objects.get(view_name.strip())
        if other is not None and other not in ours:
            raise MCPError(f"Another object is called '{view_name.strip()}'")
    cloth, paint = (bpy.data.materials[one] if one else one for one in (lining, edge))
    try:
        done = yield from run_steps_over_redraws("Finished View", lambda job, _seconds: finished_ops.add_finished_view_steps(
            scene, pieces or None, smoothness, thickness, held, seam_lines, cloth, facing, paint, counts, handmade, stitch_dents,
            wear, fuzz, job=job))
    except ValueError as exc:
        raise MCPError(str(exc)) from None
    if view_name is not None:
        view = scene.objects[done["object"]]
        view.name = view_name.strip()
        done["object"] = view.name
    return {"message": f"Finished view of {len(done['pieces'])} pieces, {done['seams_joined']} seams joined", **done}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_finished_views
@mcp_handler
def list_finished_views():
    """List the finished views, one for each garment, with the look of each as the Tailor panel shows it.

    Each view has its ``name``, the ``pieces`` it shows, the ``firm`` pieces, the ``plies`` other than 1, and the look settings of add_finished_view.
    ``problem`` says why the view no longer shows the garment as it is sewn (the panel's button turns red); add_finished_view makes it again. Else it is null.
    ``wear_missing`` and ``fuzz_missing`` say why there are no creases or fibers.
    ``deleted_view`` says that a view was deleted by hand, so that its pieces do not render; add_finished_view or remove_finished_view repairs that. Else it is null.
    """
    from ...mesh_ops import finished_ops

    scene = bpy.context.scene
    views = [finished_ops.described(scene, view) for view in finished_ops.finished_views(scene)]
    lost = None if views else finished_ops.view_problem(scene) or None
    return {"views": views, "count": len(views), "deleted_view": lost}


# [feature] tool:remove_finished_view
@mcp_handler
def remove_finished_view(view: str = ""):
    """Remove a finished view and show its pieces as they were.

    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        view: Name of the view, or of a piece it shows. Empty removes every finished view.
    """
    from ...mesh_ops import finished_ops

    _refuse_during_job()
    scene, one = bpy.context.scene, None
    if view:
        named = scene.objects.get(view)
        one = named if named in finished_ops.finished_views(scene) else named and finished_ops.finished_view(scene, named)
        if one is None:
            raise MCPError(f"'{view}' is no finished view, and none shows it")
    if not _call(finished_ops.remove_finished_view, scene, one):
        raise MCPError("There is no finished view")
    return {"message": "Removed the finished view"}


# [feature] tool:fasten
@mcp_handler
def fasten(
    object_name: str,
    piece: str,
    vertex: int | None = None,
    at: list[float] | None = None,
    lift: float | None = None,
    turn: float | None = None,
    inside: bool | None = None,
    bend: bool | None = None,
    simulate: bool | None = None,
    grams: float | None = None,
    material: str | None = None,
    tacks: int | None = None,
    points: list[int] | None = None,
    also: list[dict] | None = None,
    stiffness: float | None = None,
    gap: float | None = None,
    keep_place: bool = False,
    thread: float | None = None,
    thread_as_placed: bool = False,
):
    """Fasten a trimming, such as a button or a buckle, to a place on a piece of cloth.

    It sits there on every frame and turns with the cloth around it. It is drawn on the cloth, or on the finished view when there is one, and is never simulated.
    The place is a point of the piece's flat pattern, so it holds when the piece gets a new mesh. The object's Z axis points away from the cloth. A rigid one rests on its back, one that bends has z = 0 on the cloth.
    Call it again to move or change it. Refused for an object that is in a group.
    A simulated trimming can be named as ``piece``: the object then follows it rigidly from where it is, as a buckle's prong does. Give nothing else then.
    One with ``bend`` goes on over a seam onto the piece sewn there, listed in ``across``.
    Points past an edge with no such seam are not drawn; ``off_cloth`` counts those of a mesh.
    After a seam changes, call it again.
    With ``simulate`` it is a rigid body instead, sewn to the piece at a few points.
    It then moves in the simulation, touches every layer and pulls with its weight.
    It needs a closed mesh and a PDRD group, which is made for it.
    ``simulate`` false fastens it as before. A new call with it true places it again.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_name: Name of the trimming: a mesh, curve, surface or text.
        piece: Name of the mesh it sits on. It needs a UV map that lays it flat, or is made flat itself. Its own x and y in meters are then the place.
        vertex: Vertex of the piece to sit at. Give this or ``at``.
        at: Place [u, v] on the piece's UV map. Give this or ``vertex``. Left out for an object already on this piece, it keeps its place. A new one with ``bend`` may leave both out. It is then drawn on the pattern, and its x and y are u and v.
        lift: Height above the cloth, in scene units. Left out, it stays as it is (0 at first).
        turn: Turn about the way the cloth faces, in degrees. At 0 the object's X axis runs along u. Left out, it stays as it is (0 at first).
        inside: Whether it sits on the side towards the body. Left out, it stays as it is (off at first).
        simulate: Whether it takes part in the simulation. Left out, it stays as it is (off at first).
        grams: Its weight when simulated. Left out, ``material`` gives it.
        material: "plastic", "horn", "corozo" or "brass", for the weight by its volume. Left out, "plastic".
        tacks: Number of sewing points when simulated, 4 when left out.
        points: Vertices of the trimming sewn to ``piece``, in place of ``tacks``.
        also: Further cloth it holds when simulated, each {"piece": name, "vertices": [...]}. A buckle prong holds the free end of a belt so.
        stiffness: Pull of each sewing point when simulated, 1 when left out.
        gap: Contact gap of the simulated trimming in meters, 0.001 to 0.01, 0.001 when left out.
        keep_place: With ``simulate``, leave the object where it is, such as a frame round a belt. Each point is sewn to the nearest cloth. Give no ``at`` then.
        thread: Length of each stitch of a simulated trimming, in meters. 0 pulls it as tight as a seam. Left out, the length does not change. A new trimming starts with each stitch as long as its point's distance from the cloth, so it hangs slack. Given alone, it changes only the length, like the Thread button, and the stitches stay where they are.
        thread_as_placed: Undo a length set with ``thread``. Each stitch is again as long as its point's starting distance from the cloth. Do not give both.
        bend: Whether every point of it lies on the cloth, as a print or a row of stitches does. Off, it stays rigid. Left out, it stays as it is (off at first).
    """
    from ...mesh_ops import fasten_ops

    _refuse_during_job()
    obj = bpy.data.objects.get(object_name)
    if obj is None:
        raise MCPError(f"Object '{object_name}' not found in scene")
    _check_fasten_values(vertex, at, lift, turn)
    from ...mesh_ops import carry_ops, trim_ops

    carrier = bpy.data.objects.get(piece)
    if carrier is not None and trim_ops.held(carrier) is not None:
        given = {"vertex": vertex, "at": at, "lift": lift, "turn": turn, "inside": inside, "bend": bend,
                 "simulate": simulate, "grams": grams, "material": material, "tacks": tacks, "points": points,
                 "also": also, "stiffness": stiffness, "gap": gap, "keep_place": keep_place or None,
                 "thread": thread, "thread_as_placed": thread_as_placed or None}
        named = [key for key, value in given.items() if value is not None]
        if named:
            raise MCPError(f"'{piece}' is a simulated trimming, which carries an object where it is: leave out {', '.join(named)}")
        if obj == carrier or trim_ops.held(obj) is not None or any(obj.name == o.name for o in _grouped()):
            raise MCPError(f"'{object_name}' is simulated or in a group, so nothing can carry it")
        places = carry_ops.seen(obj)
        fasten_ops.release(obj)
        carry_ops.release(obj)
        done = _call(carry_ops.carry, obj, carrier, places)
        message = f"'{obj.name}' follows '{carrier.name}'"
        if done["off"] > 2e-4:
            message += f"; it hangs as it was drawn, up to {done['off'] * 1000.0:.1f} mm from where it lay bent"
        return {"message": message, **done}
    def place():
        # What carries it now moves its points, so it is hidden while the object is
        # placed and taken off once nothing was refused.
        carried = carry_ops.modifier(obj)
        if carried is not None:
            carried.show_viewport = False
        try:
            out = _place(obj, piece, vertex, at, lift, turn, inside, bend, simulate, grams, material, tacks, points,
                         also, stiffness, gap, keep_place, thread, thread_as_placed)
        except BaseException:
            if carried is not None:
                carried.show_viewport = True
            raise
        carry_ops.release(obj)
        return out

    if carrier is None or carrier.type != "MESH" or keep_place:
        return place()
    return (yield from _on_cloth("Fasten", carrier, fasten_ops.ready_steps, place))


def _place(obj, piece, vertex, at, lift, turn, inside, bend, simulate, grams, material, tacks, points, also,
           stiffness, gap, keep_place, thread, thread_as_placed) -> dict:
    """``fasten`` once nothing carries the object."""
    from ...core.uuid_registry import get_object_uuid
    from ...mesh_ops import fasten_ops, trim_ops

    record = trim_ops.held(obj)
    if simulate is None:
        simulate = record is not None
    if not simulate and any(v is not None for v in (grams, material, tacks, points, also, stiffness, gap, thread, keep_place or None,
                                                    thread_as_placed or None)):
        raise MCPError("grams, material, tacks, points, also, stiffness, gap and thread are of a simulated trimming: pass simulate")
    if thread is not None and thread_as_placed:
        raise MCPError("Give either thread or thread_as_placed, not both")
    if stiffness is not None:
        _within(stiffness, "stiffness", 1e-3, 1e4)
    if gap is not None:
        _within(gap, "gap", 0.001, 0.01)
    further = []
    for hold in also or []:
        if not isinstance(hold, dict) or set(hold) != {"piece", "vertices"} or not hold["vertices"]:
            raise MCPError('Each entry of also is {"piece": name, "vertices": [numbers]}')
        further.append((_object(hold["piece"]), [int(v) for v in hold["vertices"]]))
    if grams is not None:
        _within(grams, "grams", 1e-3, 1e4)
    if tacks is not None:
        _within(tacks, "tacks", 1, 64)
    spot = at if vertex is None else int(vertex)
    turned = None if turn is None else math.radians(turn)
    others = (spot, lift, turn, inside, bend, grams, material, tacks, points, also, stiffness, gap, keep_place or None)
    if (simulate and record is not None and (thread is not None or thread_as_placed) and all(v is None for v in others)
            and record["holds"][0][0] == get_object_uuid(_object(piece))):
        done = _call(trim_ops.set_thread, bpy.context.scene, obj, thread)
        return {"message": f"'{done['object']}' is sewn to '{done['piece']}' with new stitches", **done}
    if simulate:
        if bend:
            raise MCPError("A simulated trimming is rigid: leave bend out")
        done = _call(trim_ops.start, bpy.context.scene, obj, _object(piece), spot, grams=grams, material=material,
                     tacks=tacks or (len(record["holds"][0][1]) if record else 4), points=points, also=further,
                     strength=stiffness, gap=gap, thread=thread, lift=lift, turn=turned, inside=inside, keep_place=keep_place)
        if thread_as_placed:
            done = _call(trim_ops.set_thread, bpy.context.scene, obj, None)
        return {"message": f"'{done['object']}' is simulated, sewn to '{done['piece']}' at {done['tacks']} points", **done}
    cloth = _object(piece)
    if record is None:
        done = _call(fasten_ops.fasten, bpy.context.scene, obj, cloth, spot, lift, turned, inside, bend)
    else:
        def again():
            return fasten_ops.fasten(bpy.context.scene, obj, cloth, spot, lift, turned, inside, bend, resew=True)

        if record["settings"] is None and spot is None:
            left = _call(trim_ops.stop, bpy.context.scene, obj)
            return {"message": f"'{obj.name}' is no longer simulated", **left}
        done = _call(trim_ops.stop, bpy.context.scene, obj, again)
    message = f"Fastened '{done['object']}' to '{done['piece']}'"
    if done["off_cloth"]:
        message += f"; {done['off_cloth']} points are past an edge with no piece sewn there and are not drawn"
    return {"message": message, **done}


# [feature] tool:topstitch
@mcp_handler
def topstitch(
    piece: str,
    seam: str | None = None,
    runs: list[list[int]] | str | None = None,
    path: list[list[float]] | str | None = None,
    stitch_line: str | None = None,
    offset: float | None = None,
    length: float = 0.003,
    gap: float = 0.0002,
    thread: float = 0.0004,
    name: str = "",
    material: str | None = None,
    inside: bool | None = None,
    lift: float | None = None,
    remove: bool = False,
):
    """Draw a row of topstitching beside a seam or a run of vertices, along a path, or on a stitch line.

    The row is thread one can see, laid on the cloth or on the finished view. It is never simulated and holds nothing. It is drawn on the flat pattern, so it stays an even distance from the seam.
    Along a cut edge it runs inside the cloth, elsewhere to the left. It ends and starts again at each corner. A stitch that would not lie wholly on the piece is left out and counted in off_cloth. Call it twice with two offsets for a double row.
    Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        piece: Name of the piece. It needs a UV map that lays it flat, or is made flat itself.
        seam: Name of a seam of this piece, as list_seams tells it. Give this, ``runs``, ``path`` or ``stitch_line``.
        runs: Vertices in order, each run a list, or text such as "0-5; 10, 22, 34" with ";" between runs. A run that ends where it starts is closed.
        path: Points [u, v] of the flat pattern in order, or text such as "0.1,0.2; 0.3,0.2". The row goes straight from one to the next, across the mesh. A path that ends where it starts is closed.
        stitch_line: Name of a stitch line of this piece, as list_stitch_lines tells it, or "*" for all of them. The row lies on the line that is simulated. When the line was drawn again, add_finished_view draws its row again.
        offset: Distance of the row from there, in meters. Negative is the other side. Left out, 0.002 for a seam or run and 0 for a path or stitch line.
        length: Length of one stitch, in meters. It is fitted a little, so that whole stitches fill the row.
        gap: Space between two stitches, in meters. Left out, the row looks sewn by a machine; 0.001 or more looks sewn by hand.
        thread: Diameter of the thread, in meters.
        name: Name of the row's object. The name of a row that is there makes that one again. Left out, a new row is made.
        material: Name of the thread's material. Left out, a row made again keeps its own.
        inside: Whether it is on the side towards the body.
        lift: Height above the cloth, in meters, as for a row through a layer fastened on top. Left out, 0, or as it was when made again.
        remove: Remove the threads shown on ``stitch_line``, like pressing Show Thread a second time. Give only ``piece`` and ``stitch_line`` with it.
    """
    from ...mesh_ops import stitch_ops

    _refuse_during_job()
    obj = _object(piece)
    if remove:
        others = (seam, runs, path, offset, material, inside, lift, name or None,
                  None if (length, gap, thread) == (0.003, 0.0002, 0.0004) else True)
        if stitch_line is None or any(value is not None for value in others):
            raise MCPError("remove takes piece and stitch_line only")
        item = None
        if stitch_line != "*":
            item = next((line for line in obj.ppf_stitch_lines if line.name == stitch_line), None)
            if item is None:
                raise MCPError(f"'{piece}' has no stitch line '{stitch_line}'")
        refusal = _seam_ops().write_refusal(bpy.context.scene)
        if refusal:
            raise MCPError(refusal)
        names = [one.name for one in stitch_ops.threads_of(bpy.context.scene, obj, item)]
        if not names:
            raise MCPError(f"No thread is shown on '{stitch_line}' of '{piece}'")
        for one in names:
            bpy.data.objects.remove(bpy.data.objects[one])
        return {"message": f"Took the thread of {len(names)} rows off '{piece}'", "removed": names}
    if sum(given is not None for given in (seam, runs, path, stitch_line)) != 1:
        raise MCPError("Give one of seam, runs, path and stitch_line")
    _check_thread_material(material)
    scene = bpy.context.scene
    if path is not None:
        along = {"path": _path(path)}
    elif stitch_line is not None:
        along = {"line": stitch_line}
    elif seam is not None:
        along = {"seam": seam}
    else:
        along = {"runs": _runs(runs)}
    done = yield from _on_cloth("Topstitch", obj, stitch_ops.ready_steps, lambda: stitch_ops.topstitch(
        scene, obj, **along, offset=offset, length=length, gap=gap, thread=thread, name=name,
        material=None if material is None else bpy.data.materials[material], inside=inside, lift=lift))
    return {"message": f"{done['stitches']} stitches on '{done['piece']}'", **done}


def _path(value) -> list:
    """Points ``[u, v]`` given as lists, or as text such as "0.1,0.2; 0.3,0.2"."""
    try:
        if isinstance(value, str):
            value = [part.split(",") for part in value.replace("\n", ";").split(";") if part.strip()]
        points = [[float(v) for v in point] for point in value]
    except (TypeError, ValueError):
        raise MCPError("path must be points [u, v], or text such as \"0.1,0.2; 0.3,0.2\"") from None
    if len(points) > MAX_RUNS:
        raise MCPError(f"path has more than {MAX_RUNS} points")
    return points


def _ends(obj, a, b, vertices) -> list:
    """The two ends on the flat pattern, given as points or as vertices."""
    if vertices is None:
        if a is None or b is None:
            raise MCPError("Give a and b, or vertices")
        return _path([a, b])
    if a is not None or b is not None:
        raise MCPError("Give either vertices or a and b, not both")
    from ...mesh_ops import stitch_ops

    ends = _numbers(vertices, "vertices")
    if len(ends) != 2 or ends[0] == ends[1]:
        raise MCPError("vertices must name two different vertices, the two ends")
    edit_sync.sync(obj)
    outside = [v for v in ends if not 0 <= v < len(obj.data.vertices)]
    if outside:
        raise MCPError(f"'{obj.name}' has no vertex {outside[0]}")
    return _call(stitch_ops.places, bpy.context.scene, obj, ends)


# [feature] tool:bar_tack
@mcp_handler
def bar_tack(
    piece: str,
    a: list[float] | None = None,
    b: list[float] | None = None,
    width: float = 0.002,
    thread: float = 0.0004,
    name: str = "",
    material: str | None = None,
    inside: bool | None = None,
    lift: float | None = None,
    vertices: list[int] | str | None = None,
):
    """Draw a bar tack on a piece of cloth: a short dense zigzag, as at the corners of a pocket or on a belt loop.

    It is thread one can see, laid on the cloth or on the finished view as topstitch lays it. It is never simulated and holds nothing.
    A stitch that would not lie wholly on the piece is left out and counted in off_cloth.
    Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        piece: Name of the piece. It needs a UV map that lays it flat, or is made flat itself.
        a: One end, as the point [u, v] of the flat pattern.
        b: The other end, as the point [u, v] of the flat pattern. A bar tack is usually about 10 mm long.
        width: Width of the zigzag, in meters. It is at least two threads wide.
        thread: Diameter of the thread, in meters.
        name: Name of the bar tack's object. The name of one that is there makes that one again. Left out, a new one is made.
        material: Name of the thread's material. Left out, one made again keeps its own.
        inside: Whether it is on the side towards the body.
        lift: Height above the cloth, in meters, as for a row through a layer fastened on top. Left out, 0, or as it was when made again.
        vertices: Two vertices of the piece, in place of a and b. Each is one end.
    """
    from ...mesh_ops import stitch_ops

    _refuse_during_job()
    obj = _object(piece)
    _check_thread_material(material)
    done = yield from _on_cloth("Bar Tack", obj, stitch_ops.ready_steps, lambda: stitch_ops.bar_tack(
        bpy.context.scene, obj, *_ends(obj, a, b, vertices), width, thread, name,
        None if material is None else bpy.data.materials[material], inside, lift))
    return {"message": f"Bar tack of {done['stitches']} stitches on '{done['piece']}'", **done}


# [feature] tool:buttonhole
@mcp_handler
def buttonhole(
    piece: str,
    a: list[float] | None = None,
    b: list[float] | None = None,
    eye: bool = True,
    width: float = 0.0016,
    thread: float = 0.0004,
    name: str = "",
    material: str | None = None,
    inside: bool | None = None,
    lift: float | None = None,
    vertices: list[int] | str | None = None,
):
    """Draw a worked buttonhole on a piece of cloth: threads side by side round a slit that is a little open and dark.

    It is laid on the cloth or on the finished view as topstitch lays a row. The cloth is not cut, and the buttonhole is never simulated and holds nothing; tack or fasten holds pieces together.
    Refused when a part of it would lie beside the piece.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        piece: Name of the piece. It needs a UV map that lays it flat, or is made flat itself.
        a: Where the button sits, as the point [u, v] of the flat pattern: the middle of the eye.
        b: The other end of the slit, as the point [u, v] of the flat pattern. The slit is usually 2 to 3 mm longer than the button is wide.
        eye: Whether it begins with a round eye, as on a coat or jacket. Without, a bar closes both ends, as on a shirt.
        width: How far the threads reach on each side of the slit, in meters, at least two threads. About 0.001 for a shirt. The slit and the eye grow with it.
        thread: Diameter of the thread, in meters. About 0.00025 for a shirt.
        name: Name of the buttonhole's object. The name of one that is there makes that one again. Left out, a new one is made.
        material: Name of the thread's material. A touch lighter than the cloth looks right. Left out, one made again keeps its own.
        inside: Whether it is on the side towards the body.
        lift: Height above the cloth, in meters, as for one through a layer fastened on top. Left out, 0, or as it was when made again.
        vertices: Two vertices of the piece, in place of a and b. The first is where the button sits.
    """
    from ...mesh_ops import stitch_ops

    _refuse_during_job()
    obj = _object(piece)
    _check_thread_material(material)
    done = yield from _on_cloth("Buttonhole", obj, stitch_ops.ready_steps, lambda: stitch_ops.buttonhole(
        bpy.context.scene, obj, *_ends(obj, a, b, vertices), eye, width, thread, name,
        None if material is None else bpy.data.materials[material], inside, lift))
    return {"message": f"Buttonhole of {1e3 * done['length']:.1f} mm on '{done['piece']}'", **done}


# [feature] tool:turn_edge
@mcp_handler
def turn_edge(object_name: str, runs: list[list[int]] | str | None = None, width: float = 0.025, layers: float = 2.0, turned_over: bool = False, stiffen: bool = False):
    """Turn cut edges of a cloth piece back, as a hem, a neckline, a cuff or the edge of a collar.

    The finished view shows the cloth there thicker, with a round edge the pattern runs round, and a faint step where the turned part ends. The simulation is changed only with stiffen.
    The edges are held on the mesh, so they stay when points are added. The view shows a change at once.
    Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_name: Name of the piece.
        runs: Cut edges as vertices in order, each run a list, or text such as "0-5; 10, 22, 34" with ";" between runs. Left out, every cut edge that no seam joins.
        width: Width of the part turned back, in meters, from 0 to 1: about 0.025 for a hem, 0.005 for the edge of a collar. 0 makes the edges plain again.
        layers: How many times as thick as the cloth it is (1 to 10).
        turned_over: The piece is turned over here and shows its inside, as a collar does. The step is then faint on that side. Where a run turned over meets one that is not, as at the break of a lapel, the edge changes sides evenly over 30 mm.
        stiffen: The solve makes the cloth as stiff there as its layers together are. It is the stiffness of the layers, not a flap that hangs or lifts.
    """
    from ...mesh_ops import turn_edge_ops

    _refuse_during_job()
    obj = _object(object_name)
    scene = bpy.context.scene
    rows = _call(turn_edge_ops.free_edges, scene, obj) if runs is None else _runs(runs)
    count = _call(turn_edge_ops.turn, scene, obj, rows, width, layers, turned_over, stiffen)
    what = f"turned back by {width:g} m" if width else "plain"
    return {"message": f"{count} edges of '{object_name}' are {what}", "object": obj.name, "edges": count,
            "turned": _call(turn_edge_ops.described, obj)}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_turned_edges
@mcp_handler
def list_turned_edges(object_name: str):
    """List the turned edges of a cloth piece, as turn_edge set them.

    Args:
        object_name: Name of the piece.
    """
    from ...mesh_ops import turn_edge_ops

    return {"object": object_name, "turned": _call(turn_edge_ops.described, _object(object_name))}


# [feature] tool:tack
@mcp_handler
def tack(
    object_a: str,
    object_b: str,
    vertex_a: int | None = None,
    at_a: list[float] | None = None,
    vertex_b: int | None = None,
    at_b: list[float] | None = None,
    radius: float | None = None,
    distance: float | None = None,
    strength: float | None = None,
    name: str = "",
):
    """Hold two pieces of cloth together at one spot in the simulation, as a button does.

    The hold is spread over a disc, and the pieces stay a set distance apart. A tack holds pieces that already meet; if it has to pull them, change the cut.
    The places are points of the flat patterns, so they hold when a piece gets a new mesh. Contact stays on between the pieces. Transfer again afterwards, or press Update Params.
    Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_a: Name of the first piece, in a Shell group. It needs a UV map that lays it flat.
        object_b: Name of the second piece.
        vertex_a: Vertex of the first piece. Give this or ``at_a``.
        at_a: Place [u, v] on the first piece's flat pattern. Give this or ``vertex_a``.
        vertex_b: Vertex of the second piece. Left out with ``at_b``, the spot is the one straight under the first.
        at_b: Place [u, v] on the second piece's flat pattern.
        radius: Radius of the disc, in meters. The part beyond the edge of a piece is left out. Left out, an existing tack keeps its value, and a new tack gets 0.010.
        distance: Space held between the pieces, in meters, like the shank of a button. Left out, an existing tack keeps its value, and a new tack gets 0.004.
        strength: Holding strength of the whole disc. Left out, an existing tack keeps its value, and a new tack gets 4.
        name: Its name. The name of a tack that is there changes that one. Empty makes a new one.
    """
    from ...mesh_ops import tack_ops

    _refuse_during_job()
    spots = _check_tack_values(vertex_a, at_a, vertex_b, at_b, radius, distance, strength)
    scene = bpy.context.scene
    read = {}  # the tack moves no piece, so each is read once
    index = _call(tack_ops.add, scene, _object(object_a), spots[0], _object(object_b), spots[1], radius, distance,
                  strength, name, read)
    made = tack_ops.tacks(scene)[index]
    gap = tack_ops.apart(scene, made, read)
    done = tack_ops.described(made)
    return {"message": " ".join(filter(None, (f"Tacked '{done['object_a']}' to '{done['object_b']}'.", tack_ops.pulls(made, gap)))),
            **done, "gap": round(gap, 6)}


# [feature] tool:hold_edge
@mcp_handler
def hold_edge(object_name: str, vertices: list[int] | str, body_name: str = ""):
    """Hold an edge of the cloth on the body, as a waistband holds a skirt: it moves with the body and does not slide.

    The hold is a pin that follows the surface of the body (``follow_surface`` of set_pin_settings). A body that deforms needs its own capture (capture_static_deformation). A vertex that is pinned already keeps its pin. Transfer again afterwards.
    check_start_pose names under ``slides`` the edges that need it.
    Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_name: Name of the piece, in a Shell group.
        vertices: Vertices of the edge, in any order, as a list or text such as "0, 1, 2" or "0-5".
        body_name: Name of the figure, in a Static group. Empty takes the nearest.
    """
    from ...mesh_ops import hold_ops

    _refuse_during_job()
    scene = bpy.context.scene
    body, count = _call(hold_ops.hold, scene, _object(object_name), _numbers(vertices, "vertices"), _object(body_name) if body_name else None)
    return {"message": f"Held {count} vertices of '{object_name}' on '{body.name}'",
            "object": object_name, "body": body.name, "count": count}


# [node] hold_edge
# [feature] tool:release_edge
@mcp_handler
def release_edge(object_name: str, vertices: list[int] | str | None = None):
    """Let go of an edge that hold_edge holds on the body.

    Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_name: Name of the piece.
        vertices: Vertices to let go. Left out, all of the piece.
    """
    from ...mesh_ops import hold_ops

    _refuse_during_job()
    count = _call(hold_ops.release, bpy.context.scene, _object(object_name),
                  None if vertices is None else _numbers(vertices, "vertices"))
    return {"message": f"Let go of {count} vertices of '{object_name}'", "object": object_name, "count": count}


def _meshes_named(object_names) -> list:
    """The pieces *object_names*, each in a Shell group."""
    from ...mesh_ops import seam_ops

    pieces = [_object(name) for name in object_names]
    for obj in pieces:
        if obj.type != "MESH" or not seam_ops._is_shell(bpy.context.scene, obj):
            raise MCPError(f"'{obj.name}' is not in a Shell group")
    return pieces


# [feature] tool:start_from_frame
@mcp_handler
def start_from_frame(object_names: list[str], frame: int | None = None):
    """Start the next solve of some cloth from a solved frame.

    It dresses a figure in the order of life. Solve the shirt, start it from there, put the waistcoat over it, and solve again.

    Takes the pieces and all that is sewn or tacked to them, simulated trimmings too. Those keep their mesh and get a new place. The solver's own points are read, not the fetched ones. The Flat Pattern stays the cut, and groups, seams, pins and settings stay. Speed starts at zero. The first start is kept: back_to_first_start.
    The fetched frames are cleared, and the timeline goes to the starting frame. Transfer again afterwards.

    It continues after this call returns: get_modal_job_status reports the end in `last_outcomes` as ``start_from_frame``. get_group_objects then has `start_frame` for each piece.

    Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.
    Refused without a connection to the solver that has the solve, and at a frame not fetched.
    Cloth that keeps folds keeps those pressed so far.
    Refused for a piece without a Flat Pattern, with enable_plasticity on, that a pin moves, or whose points changed since.
    Refused for a simulated trimming that keyframes or a constraint place.
    Refused where the rest angle comes from the start shape. Taken are a flat one, a reference object, and an own shape key with value 0.
    Refused when a Static object does not stand as it did at that frame. The message names a frame that fits.

    Args:
        object_names: Names of the pieces, in Shell groups.
        frame: Blender frame to start from. Left out, the current one.
    """
    from ...core.uuid_registry import get_object_uuid
    from ...ui.dynamics import start_frame_ops

    refusal = start_frame_ops.start_frame_refusal()
    if refusal:
        raise MCPError(refusal)
    pieces, n = _call(start_frame_ops.prepare, bpy.context, _meshes_named(object_names), frame)
    at = {} if frame is None else {"frame": frame}
    bpy.ops.object.start_from_frame(pieces=",".join(get_object_uuid(o) for o in pieces), **at)
    return {"message": f"Reading solver frame {n} for {len(pieces)} pieces", "objects": [o.name for o in pieces]}


# [feature] tool:back_to_first_start
@mcp_handler
def back_to_first_start(object_names: list[str]):
    """Put cloth that start_from_frame moved back to where it first started, with all that is sewn or tacked to it.

    The fetched frames are cleared, and the timeline goes to the starting frame. Transfer again afterwards.
    Refused when none of it starts from a solved frame.
    Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_names: Names of the pieces, in Shell groups.
    """
    from ...ui.dynamics import start_frame_ops
    from ...ui.solver import solver_cache_delete_refusal

    _refuse_during_job()
    refusal = solver_cache_delete_refusal()
    if refusal:
        raise MCPError(refusal)
    names = [o.name for o in _call(start_frame_ops.back_to_first, bpy.context, _meshes_named(object_names))]
    return {"message": f"{len(names)} pieces are back at their first start", "objects": names}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_held_edges
@mcp_handler
def list_held_edges():
    """List what is held on a body: the piece, the body and the vertices of each hold."""
    from ...mesh_ops import hold_ops

    found = hold_ops.described(bpy.context.scene)
    return {"held": found, "count": len(found)}


# [feature] tool:remove_tack
@mcp_handler
def remove_tack(name: str):
    """Remove a tack, so the two pieces are free there again.

    Refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        name: Name of the tack, as list_tacks gives it.
    """
    from ...mesh_ops import tack_ops

    _refuse_during_job()
    names = [one.name for one in tack_ops.tacks(bpy.context.scene)]
    if name not in names:
        raise MCPError(f"There is no tack '{name}'")
    _call(tack_ops.remove, bpy.context.scene, names.index(name))
    return {"message": f"Removed tack '{name}'"}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_tacks
@mcp_handler
def list_tacks():
    """List the tacks that hold two pieces of cloth together, with the pieces, the places and the settings of each.

    ``problem`` says why a tack cannot be sent to the solver, and is empty for one that can.
    """
    from ...mesh_ops import tack_ops

    scene = bpy.context.scene
    read: dict = {}
    found = [{**tack_ops.described(one), "problem": tack_ops.problem(scene, one, read) or ""}
             for one in tack_ops.tacks(scene)]
    return {"tacks": found, "count": len(found)}


# [feature] tool:unfasten
@mcp_handler
def unfasten(object_name: str):
    """Take a fastened object off the cloth, back to where it was made.

    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_name: Name of the fastened object.
    """
    from ...mesh_ops import fasten_ops

    _refuse_during_job()
    obj = bpy.data.objects.get(object_name)
    if obj is None:
        raise MCPError(f"Object '{object_name}' not found in scene")
    from ...mesh_ops import trim_ops

    from ...mesh_ops import carry_ops

    record = trim_ops.held(obj)
    if record is not None:
        _call(trim_ops.stop, bpy.context.scene, obj)
    if not _call(carry_ops.release, obj) and not _call(fasten_ops.release, obj) and record is None:
        raise MCPError(f"'{object_name}' is not fastened")
    return {"message": f"Took '{object_name}' off the cloth", "object": object_name}


# [feature] tool:sew_trimming
@mcp_handler
def sew_trimming(
    object_name: str,
    piece: str,
    points: list[list[float]],
    also: list[dict] | None = None,
    stiffness: float | None = None,
    gap: float | None = None,
    thread: float | None = None,
    grams: float | None = None,
    material: str | None = None,
    fastened: dict | None = None,
):
    """Sew a simulated trimming, where it is, at exactly the points named.

    It puts back the stitches of a trimming that was simulated, as a node graph
    made from a scene does. To fasten a new one, use ``fasten``.
    The object must be in no group, one is then made, or in a PDRD group.
    Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        object_name: Name of the trimming, a mesh.
        piece: Name of the cloth it is sewn to, in a Shell group.
        points: Sewing points, each [vertex of the trimming, u, v] on the piece's flat pattern.
        also: Further cloth it holds, each {"piece": name, "points": [[vertex, u, v], ...]}.
        stiffness: Pull of each sewing point, 1 when left out.
        gap: Contact gap of the trimming in meters, 0.001 to 0.01, 0.001 when left out.
        thread: Length of each stitch in meters. Left out, it is as long as the point is from the cloth at the start.
        grams: Its weight, for a group that is made for it.
        material: "plastic", "horn", "corozo" or "brass", for the weight by its volume.
        fastened: How it was fastened before, {At: [u, v], Lift, Turn, Inside}, for turning the simulation off.
    """
    from ...mesh_ops import trim_ops

    _refuse_during_job()

    def hold(name, rows):
        if not rows or any(len(row) != 3 or not all(math.isfinite(x) for x in row) for row in rows):
            raise MCPError("points are [vertex, u, v], finite numbers, at least one")
        return _object(name), [[int(row[0]), row[1], row[2]] for row in rows]

    holds = [hold(piece, points)]
    for entry in also or []:
        if not isinstance(entry, dict) or set(entry) != {"piece", "points"}:
            raise MCPError('Each entry of also is {"piece": name, "points": [[vertex, u, v], ...]}')
        holds.append(hold(entry["piece"], entry["points"]))
    if stiffness is not None:
        _within(stiffness, "stiffness", 1e-3, 1e4)
    if gap is not None:
        _within(gap, "gap", 0.001, 0.01)
    if grams is not None:
        _within(grams, "grams", 1e-3, 1e4)
    if fastened is not None and set(fastened) != {"At", "Lift", "Turn", "Inside"}:
        raise MCPError('fastened is {"At": [u, v], "Lift": .., "Turn": .., "Inside": ..}')
    done = _call(trim_ops.sew, bpy.context.scene, _object(object_name), holds, strength=stiffness, gap=gap,
                 thread=thread, grams=grams, material=material, fastened=fastened)
    return {"message": f"'{done['object']}' is sewn to '{done['piece']}' at {done['tacks']} points", **done}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_fastened
@mcp_handler
def list_fastened():
    """List the objects fastened to cloth, with the piece, the place on its pattern and the settings of each.

    An empty ``piece`` means the piece was deleted. A simulated one says ``simulate`` and its weight in ``grams``.
    """
    from ...mesh_ops import carry_ops, fasten_ops, trim_ops

    scene = bpy.context.scene
    found = [fasten_ops.described(obj) for obj, _on in fasten_ops.fastened(scene)]
    found += [trim_ops.described(scene, obj) for obj in trim_ops.simulated(scene)]
    found += [carry_ops.described(obj) for obj in carry_ops.carried(scene)]
    return {"fastened": found, "count": len(found)}


MAX_RUNS = 100_000


def _runs(value) -> list:
    """Vertex runs given as lists, or as text such as "0-5; 10, 22, 34"."""
    if isinstance(value, str):
        value = [part for part in value.replace("\n", ";").split(";") if part.strip()]
    else:
        try:
            value = list(value)
        except TypeError:
            raise MCPError("runs must be lists of vertex numbers, or text such as \"0-5; 10, 22\"") from None
    if len(value) > MAX_RUNS:
        raise MCPError(f"runs names more than {MAX_RUNS} runs")
    return [_numbers(run, "runs") for run in value]


def _check_fold_lines(group, name, runs, angle=170.0, side="front") -> list:
    """The runs of ``set_fold_lines``, or its refusal of them. The node
    editor's Check asks it too."""
    from ...mesh_ops import fold_ops

    if group.object_type != "SHELL":
        raise MCPError(f"'{name}' is in a {group.object_type} group; fold lines apply to SHELL groups")
    _within(angle, "angle", -MAX_FOLD, MAX_FOLD)
    runs = _runs(runs)
    _call(fold_ops.checked_folds, bpy.data.objects.get(name), runs, angle, side)
    return runs


def _fold_lines_of(obj) -> list:
    from ...core import fold_lines
    from ...mesh_ops import fold_ops

    return [{"vertices": run, "angle": angle}
            for run, angle in fold_lines.lines(*_call(fold_ops.read_folds, obj))]


# [feature] tool:set_fold_lines
@group_handler
def set_fold_lines(
    group_uuid: str,
    object_name: str,
    runs: list[list[int]] | str,
    angle: float = 170.0,
    side: Literal["front", "back"] = "front",
    replace: bool = False,
):
    """Let edges inside a cloth piece rest folded, as a pleat, a pressed crease or a turned lapel.

    The edges keep this angle whatever the group's bend_rest_angle_source is; the group's bend says how firmly. The other edges stay as they were.
    The lines are held on the mesh, so they follow its edges when points are added or removed.
    Refused: a run that is no edge of the mesh, and an edge without exactly two faces that point one way. A cut edge folds with sew_seam's fold_angle.
    SHELL only. Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        group_uuid: UUID of the group.
        object_name: Name of the assigned mesh object.
        runs: The lines, each a list of vertex numbers in order, or text such as "0-5; 10, 22, 34" with ";" between lines. An edge is a run of two.
        angle: The angle in degrees (-180 to 180) between flat and folded. 170 lays the cloth nearly on itself, 0 takes the lines off.
        side: "front" folds toward where the face normals point, "back" away from it.
        replace: Take every other fold line of the piece off first. With empty runs this clears them all.
    """
    from ...mesh_ops import fold_ops
    from .object_ops import _resolve_listed

    _refuse_during_job()
    group, _, obj_uuid = _resolve_listed(group_uuid, object_name)
    runs = _check_fold_lines(group, object_name, runs, angle, side)
    if not runs and not replace:
        raise MCPError("runs names no line; pass replace to clear the lines of the piece")
    obj = _object(object_name)
    count = _call(fold_ops.set_fold_lines, bpy.context.scene, obj, runs, angle, side, bool(replace))
    lines = _fold_lines_of(obj)
    return {
        "message": f"{count} edges of '{object_name}' " + (f"fold by {angle:g} degrees to the {side}" if angle else "are flat"),
        "group_uuid": group_uuid,
        "object_name": object_name,
        "object_uuid": obj_uuid,
        "edges": count,
        "line_count": len(lines),
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_fold_lines
@group_handler
def list_fold_lines(group_uuid: str, object_name: str):
    """List the fold lines inside a cloth piece.

    Each line has its ``vertices`` in order and its ``angle`` in degrees, positive toward the front. A closed line ends with its first vertex.
    ``problem`` says why Transfer would refuse them, as after an edit took the cloth off one side of a line; else it is null.

    Args:
        group_uuid: UUID of the group.
        object_name: Name of the assigned mesh object.
    """
    from ...mesh_ops import fold_ops
    from .object_ops import _resolve_assigned

    _resolve_assigned(group_uuid, object_name)
    obj = object_named(object_name)
    problem = fold_ops.fold_issue(obj)
    return {
        "group_uuid": group_uuid,
        "object_name": object_name,
        "lines": _fold_lines_of(obj),
        "problem": problem,
    }


# [node] action.select_fold_lines
# [feature] tool:select_fold_lines
@group_handler
def select_fold_lines(group_uuid: str, object_name: str, angle: float):
    """Select in Edit Mode the edges of the fold lines of a piece that rest at one angle, as the panel's Select button does.

    The Fold button takes that angle.

    The piece becomes the active object and enters Edit Mode.
    SHELL only. Also refused during a deformation capture, bake, Render Animation, Transfer encode, Resolve Intersections run, or pending Run.

    Args:
        group_uuid: UUID of the group.
        object_name: Name of the assigned mesh object.
        angle: Angle of the lines in degrees, as list_fold_lines reports it.
    """
    from ...core.op_reports import hearing
    from .object_ops import _resolve_assigned

    _refuse_during_job()
    group, _, _ = _resolve_assigned(group_uuid, object_name)
    if group.object_type != "SHELL":
        raise MCPError(f"Fold lines are cloth's: '{object_name}' is not in a SHELL group")
    obj = _object(object_name)
    at = next((line["angle"] for line in _fold_lines_of(obj) if abs(line["angle"] - angle) < 1e-3), None)
    if at is None:
        raise MCPError(f"'{object_name}' has no fold line at {angle:g} degrees; see list_fold_lines")
    with hearing() as said:
        press_on(obj, bpy.ops.object.tailor_select_fold_lines, said, "The fold lines could not be selected", angle=at)
    return {"message": f"Selected the fold lines of '{object_name}' at {at:g} degrees"}
