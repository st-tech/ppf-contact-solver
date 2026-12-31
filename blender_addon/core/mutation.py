# File: mutation.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Unified state-mutation surface.  The three user-visible callers
# (Blender UI operators, MCP handlers for LLM clients, Python API for
# Jupyter) all dispatch through these module-level functions instead
# of duplicating validation and side-effect logic in three places.
#
# Each public function:
#   * validates input (raises ``MutationError`` for contract violations)
#   * mutates scene state under a single-writer lock so UI clicks and
#     MCP task-queue drains can't interleave mid-operation
#   * returns a simple result dict so adapters (UI / MCP / API) can
#     translate it into their native error shape
#
# Adapters are thin:
#   UI:   ``mutation.add_merge_pair(a, b); self.report(...)``
#   MCP:  ``try: mutation.add_merge_pair(...) except MutationError: raise MCPError``
#   API:  ``try: mutation.add_merge_pair(...) except MutationError as e: raise ValueError(str(e))``

from __future__ import annotations

import contextlib
import threading
from typing import Any
from ..mcp.deferred import Press, run_inline
from .availability import require_editable_scene


class MutationError(Exception):
    """Raised by the mutation API for contract violations (bad input,
    missing object, unmet precondition).  Adapters translate this to
    their surface-specific error shape."""


# Single-writer lock: MCP handlers run on a worker thread and post
# tasks to a queue drained from a Blender timer; UI operators run
# synchronously on the main thread.  Without this lock, the two can
# race on the same PropertyGroup mutation.  The lock is cheap because
# mutations are short-lived.
_mutation_lock = threading.Lock()


def _resolve_writable(name: str) -> tuple[Any, str]:
    """Look up an object by name and return (obj, uuid).

    Raises ``MutationError`` if the object is missing or library-linked
    (no writable UUID).  Caller is expected to hold ``_mutation_lock``.
    """
    import bpy  # pyright: ignore
    from .uuid_registry import get_or_create_object_uuid

    obj = bpy.data.objects.get(name)
    if obj is None:
        raise MutationError(f"object '{name}' not found in scene")
    uuid = get_or_create_object_uuid(obj)
    if not uuid:
        raise MutationError(f"object '{name}' is library-linked (unwritable)")
    return obj, uuid


# -- merge pairs ---------------------------------------------------------
#
# For each operation:
#   * public function: validates, holds the lock, calls the raw impl
#   * raw impl (``_raw_*``): untyped, unvalidated, touches state
# This keeps both the scripting API (``_Solver``) and the MCP handler
# pointed at the same gate.


def _refuse_self_pair(name: str) -> None:
    """A pair of an object with itself holds the seams sewn within it, which
    only cloth has."""
    import bpy  # pyright: ignore

    from ..mesh_ops.snap_ops import _get_group_type_by_obj

    if _get_group_type_by_obj(bpy.context.scene, bpy.data.objects.get(name)) != "SHELL":
        raise MutationError(
            f"cannot merge '{name}' with itself: only a mesh in a Shell group "
            "has seams within it"
        )


def add_merge_pair(object_a: str, object_b: str) -> dict[str, Any]:
    """Add a merge pair between two named objects in the active scene.

    Validations applied identically on every surface:
    * both names non-empty
    * both refer to existing objects
    * an object with itself only for cloth, whose seams it then holds
    * both of a kind the Snap pulldowns list (a mesh, or the curve of a ROD
      group): a camera, an empty or a light can never carry a stitch, and
      the call must not stamp one with an identity
    * not two group types no snap can stitch (an object in no group yet is
      taken, and Transfer checks the pair once it is)
    """
    require_editable_scene()
    if not object_a or not object_b:
        raise MutationError("object_a and object_b are both required")
    refuse_unsnappable(object_a, "stitched")
    refuse_unsnappable(object_b, "stitched")

    with _mutation_lock:
        # Ahead of the identities, so a refused call gives no object one.
        if object_a == object_b:
            _refuse_self_pair(object_a)
        _, uuid_a = _resolve_writable(object_a)
        _, uuid_b = _resolve_writable(object_b)
        _refuse_unstitchable(uuid_a, uuid_b)
        added = _raw_add_merge_pair(object_a, uuid_a, object_b, uuid_b)
        return {
            "added": added,
            "object_a": object_a,
            "object_b": object_b,
            "object_a_uuid": uuid_a,
            "object_b_uuid": uuid_b,
        }


def _refuse_unstitchable(uuid_a: str, uuid_b: str) -> None:
    """Refuse a pair whose two group types the Snap button refuses."""
    import bpy  # pyright: ignore

    from ..models.groups import (
        iterate_active_object_groups,
        unstitchable_pair_refusal,
    )

    types = {
        assigned.uuid: group.object_type
        for group in iterate_active_object_groups(bpy.context.scene)
        for assigned in group.assigned_objects
    }
    if uuid_a not in types or uuid_b not in types:
        return
    refusal = unstitchable_pair_refusal(types[uuid_a], types[uuid_b])
    if refusal is not None:
        raise MutationError(f"{refusal}, so the pair was not added")


def _deleted_merge_pair(pairs, object_a: str, object_b: str):
    """The (uuid_a, uuid_b) of a pair naming a deleted object, matched by the
    two names in either order, or None.

    A deleted object has no data-block to resolve, so its side goes by the
    name the pair stored and the other side by its present name.
    """
    from .uuid_registry import get_object_by_uuid, object_index

    # One walk of the file finds every pair's objects; each lookup by name
    # walks the object list.
    with object_index():
        for pair in pairs:
            sides = []
            deleted = False
            for stored, uuid in (
                (pair.object_a, pair.object_a_uuid),
                (pair.object_b, pair.object_b_uuid),
            ):
                obj = get_object_by_uuid(uuid) if uuid else None
                deleted = deleted or obj is None
                sides.append((stored if obj is None else obj.name, uuid))
            (name_a, uuid_a), (name_b, uuid_b) = sides
            if not deleted:
                continue
            if (object_a, object_b) == (name_a, name_b):
                return uuid_a, uuid_b
            if (object_a, object_b) == (name_b, name_a):
                return uuid_b, uuid_a
    return None


def remove_merge_pair(object_a: str, object_b: str) -> dict[str, Any]:
    """Remove an existing merge pair.  Raises when no such pair.

    A pair naming a deleted object is removed by the names it lists.
    """
    require_editable_scene()
    import bpy  # pyright: ignore

    if not object_a or not object_b:
        raise MutationError("object_a and object_b are both required")

    with _mutation_lock:
        from ..models.groups import get_addon_data

        state = get_addon_data(bpy.context.scene).state
        deleted = _deleted_merge_pair(state.merge_pairs, object_a, object_b)
        if deleted is None:
            _, uuid_a = _resolve_writable(object_a)
            _, uuid_b = _resolve_writable(object_b)
        else:
            uuid_a, uuid_b = deleted

        # Check existence by UUID, not name; rename-safe.
        from ..models.collection_utils import find_merge_pair_index
        if find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b) < 0:
            raise MutationError(
                f"no merge pair exists between '{object_a}' and '{object_b}'"
            )
        _raw_remove_merge_pair(object_a, uuid_a, object_b, uuid_b)
        return {
            "object_a": object_a,
            "object_b": object_b,
            "object_a_uuid": uuid_a,
            "object_b_uuid": uuid_b,
        }


def clear_merge_pairs() -> dict[str, Any]:
    """Drop every merge pair from the active scene."""
    require_editable_scene()
    with _mutation_lock:
        _raw_clear_merge_pairs()
        return {"cleared": True}


# -- snap ----------------------------------------------------------------


def refuse_unsnappable(name: str, verb: str = "snapped") -> None:
    """Refuse an object the Snap pulldowns can never list, before anything is
    written on it: they list meshes, and the curves of a ROD group. Looked at
    before the object is given a UUID, which a refused call must not leave.
    ``verb`` names what was asked of it in the refusal."""
    import bpy  # pyright: ignore

    from .utils import drawn_only_refusal
    from .uuid_registry import get_object_uuid

    obj = bpy.data.objects.get(name)
    if obj is None:
        raise MutationError(f"object '{name}' not found in scene")
    refusal = drawn_only_refusal(obj)
    if refusal:
        raise MutationError(refusal)
    if obj.type == "MESH":
        return
    if obj.type == "CURVE" and get_object_uuid(obj):
        return
    raise MutationError(
        f"object '{name}' cannot be {verb}: the Snap pulldowns list "
        "meshes, and the curves of a ROD group"
    )


def snap_to_vertices(object_a: str, object_b: str) -> dict[str, Any]:
    """Snap *object_a* to the nearest vertices of *object_b*."""
    return run_inline(snap_to_vertices_steps(object_a, object_b))


def snap_to_vertices_steps(object_a: str, object_b: str):
    """:func:`snap_to_vertices` as a generator that yields the operator's
    ``mcp.deferred.Press``, for a tool that may wait for its run."""
    require_editable_scene()
    if not object_a or not object_b:
        raise MutationError("object_a and object_b are both required")
    if object_a == object_b:
        raise MutationError("cannot snap an object to itself")
    refuse_unsnappable(object_a)
    refuse_unsnappable(object_b)

    # The lock is not held over the operator, which may run across ticks of
    # the event loop.
    with _mutation_lock:
        _, uuid_a = _resolve_writable(object_a)
        _, uuid_b = _resolve_writable(object_b)
    yield from _raw_snap(object_a, uuid_a, object_b, uuid_b)
    return {
        "object_a": object_a,
        "object_b": object_b,
        "object_a_uuid": uuid_a,
        "object_b_uuid": uuid_b,
    }


# -- invisible colliders -------------------------------------------------


def wall_normal_refusal(normal) -> str | None:
    """Why *normal* cannot orient a wall, or None.

    The solver normalizes a wall's normal and refuses a zero one when the run
    starts, long after the call that stored it.
    """
    from .direction_pairs import stored_float32

    # The wall stores single-precision floats: a component below their
    # range is the zero it will read back as.
    if all(stored_float32(c) == 0.0 for c in normal):
        return "normal must not be the zero vector: it names no side of the wall"
    return None


def add_invisible_wall(position, normal) -> dict[str, Any]:
    """Add an infinite-plane invisible collider."""
    require_editable_scene()
    from .utils import check_vec3
    pos = check_vec3("position", position, MutationError)
    nrm = check_vec3("normal", normal, MutationError)
    refusal = wall_normal_refusal(nrm)
    if refusal is not None:
        raise MutationError(refusal)
    with _mutation_lock:
        _raw_add_wall(pos, nrm)
        return {"type": "WALL", "position": pos, "normal": nrm}


def add_invisible_sphere(
    position,
    radius: float,
    invert: bool = False,
    hemisphere: bool = False,
) -> dict[str, Any]:
    """Add a sphere invisible collider.  ``invert=True`` flips the
    contact direction so the sphere acts as a cavity; ``hemisphere=True``
    keeps the lower half plus a cylinder above it."""
    require_editable_scene()
    from .utils import check_vec3
    pos = check_vec3("position", position, MutationError)
    from ..mcp.decorators import number_argument

    r = number_argument("radius", radius, MutationError)
    if r <= 0.0:
        raise MutationError(f"radius must be positive, got {r}")
    with _mutation_lock:
        _raw_add_sphere(pos, r, invert=invert, hemisphere=hemisphere)
        return {
            "type": "SPHERE",
            "position": pos,
            "radius": r,
            "invert": bool(invert),
            "hemisphere": bool(hemisphere),
        }


def remove_invisible_collider(index: int) -> dict[str, Any]:
    """Remove a single invisible collider by its zero-based list index."""
    require_editable_scene()
    import bpy  # pyright: ignore

    try:
        idx = int(index)
    except (TypeError, ValueError):
        raise MutationError(f"index must be an int, got {index!r}")

    with _mutation_lock:
        from ..models.groups import get_addon_data
        state = get_addon_data(bpy.context.scene).state
        n = len(state.invisible_colliders)
        if n == 0 or idx < 0 or idx >= n:
            from ..models.collection_utils import index_range

            raise MutationError(f"collider index {idx} out of range ({index_range(n)})")
        _raw_remove_invisible_collider(idx)
        return {"removed": idx}


def clear_invisible_colliders() -> dict[str, Any]:
    """Drop every invisible collider."""
    require_editable_scene()
    with _mutation_lock:
        _raw_clear_invisible_colliders()
        return {"cleared": True}


# -- pins ----------------------------------------------------------------


def create_pin(group_uuid: str, object_name: str, vertex_group_name: str,
               absent: bool = False) -> dict[str, Any]:
    """Add a vertex group (mesh) or control-point pin set (curve) to a
    dynamics group's pin list.

    Mesh objects must have a vertex group named ``vertex_group_name``.
    Curve objects must have a ``_pin_<vertex_group_name>`` custom
    property holding a JSON-encoded list of control-point indices.
    Hair Curves objects must have a boolean or float point attribute of
    that name, or the name must be ``Roots``, which holds the first segment
    of every curve and needs no attribute.

    *absent* says the caller has looked and the group has no such pin, which
    saves a second search of all its pins.
    """
    require_editable_scene()
    import bpy  # pyright: ignore

    if not group_uuid:
        raise MutationError("group_uuid is required")
    if not object_name or not vertex_group_name:
        raise MutationError("object_name and vertex_group_name are both required")

    with _mutation_lock:
        from ..models.groups import get_group_by_uuid, new_pin_refusal
        group = get_group_by_uuid(bpy.context.scene, group_uuid)
        if group is None:
            raise MutationError(f"group '{group_uuid}' not found")
        refusal = new_pin_refusal(group, bpy.data.objects.get(object_name))
        if refusal is not None:
            raise MutationError(refusal)
        from .pin_rename import pin_name_refusal
        refusal = pin_name_refusal(vertex_group_name)
        if refusal:
            raise MutationError(refusal)
        obj, obj_uuid = _resolve_writable(object_name)
        if obj.type == "MESH":
            if vertex_group_name not in [vg.name for vg in obj.vertex_groups]:
                raise MutationError(
                    f"vertex group '{vertex_group_name}' not found on '{object_name}'"
                )
        elif obj.type == "CURVE":
            if f"_pin_{vertex_group_name}" not in obj:
                raise MutationError(
                    f"curve pin '_pin_{vertex_group_name}' not found on '{object_name}'"
                )
        elif obj.type == "CURVES":
            from .hair_curves import ROOTS_PIN_NAME, pin_exists
            if not pin_exists(obj, vertex_group_name):
                raise MutationError(
                    f"hair pin '{vertex_group_name}' not found on "
                    f"'{object_name}': it has no boolean or float point "
                    f"attribute of that name that can store a pin, and only "
                    f"'{ROOTS_PIN_NAME}' is derived"
                )
        else:
            raise MutationError(
                f"object '{object_name}' is type {obj.type!r}; expected "
                "MESH, CURVE or CURVES (Hair Curves)"
            )
        try:
            _raw_create_pin(group_uuid, object_name, vertex_group_name, absent)
        except ValueError as e:
            raise MutationError(str(e))
        return {
            "group_uuid": group_uuid,
            "object_name": object_name,
            "object_uuid": obj_uuid,
            "vertex_group_name": vertex_group_name,
        }


def _raw_add_merge_pair(object_a: str, uuid_a: str, object_b: str, uuid_b: str) -> bool:
    import bpy  # pyright: ignore
    from ..models.groups import get_addon_data
    from ..models.collection_utils import find_merge_pair_index
    state = get_addon_data(bpy.context.scene).state
    if find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b) >= 0:
        return False
    item = state.merge_pairs.add()
    item.object_a = object_a
    item.object_b = object_b
    item.object_a_uuid = uuid_a
    item.object_b_uuid = uuid_b
    state.merge_pairs_index = len(state.merge_pairs) - 1
    from ..ui.dynamics.overlay import apply_object_overlays
    apply_object_overlays()
    return True


def _raw_remove_merge_pair(object_a: str, uuid_a: str, object_b: str, uuid_b: str) -> None:
    import bpy  # pyright: ignore
    from ..models.groups import get_addon_data
    from ..models.collection_utils import find_merge_pair_index, safe_update_index
    state = get_addon_data(bpy.context.scene).state
    i = find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b)
    if i >= 0:
        state.merge_pairs.remove(i)
        # The row removed is the row selected, as the panel's Remove leaves
        # it; the selection used to stay on whatever row it held, which after
        # an earlier row went was the pair that followed the one it named.
        state.merge_pairs_index = safe_update_index(i, len(state.merge_pairs))
        from ..ui.dynamics.overlay import apply_object_overlays
        apply_object_overlays()


def _raw_clear_merge_pairs() -> None:
    import bpy  # pyright: ignore
    from ..models.groups import get_addon_data
    state = get_addon_data(bpy.context.scene).state
    state.merge_pairs.clear()
    state.merge_pairs_index = -1
    from ..ui.dynamics.overlay import apply_object_overlays
    apply_object_overlays()


def _raw_get_merge_pairs() -> list[tuple[str, str]]:
    """Return existing merge pairs as (name_a, name_b) tuples."""
    import bpy  # pyright: ignore
    from ..models.groups import get_addon_data
    state = get_addon_data(bpy.context.scene).state
    return [(p.object_a, p.object_b) for p in state.merge_pairs]


def _raw_snap(object_a: str, uuid_a: str, object_b: str, uuid_b: str):
    import bpy  # pyright: ignore
    from ..models.groups import get_addon_data
    from ..ui.state import get_snap_objects
    from .selected_row import selected_row
    from .uuid_registry import object_index

    state = get_addon_data(bpy.context.scene).state
    # A snap the operator refuses leaves the two pulldowns as they were.
    with contextlib.ExitStack() as chosen:
        # Each read and each choice of a pulldown lists every object: in one
        # block they share one walk. It ends before the operator runs.
        with object_index():
            listed = {item[0] for item in get_snap_objects(None, bpy.context)}
            for name, uid in ((object_a, uuid_a), (object_b, uuid_b)):
                if uid not in listed:
                    raise MutationError(
                        f"object '{name}' cannot be snapped: the Snap pulldowns list "
                        "meshes, and the curves of a ROD group"
                    )
            chosen.enter_context(selected_row(state, "snap_object_a", uuid_a))
            chosen.enter_context(selected_row(state, "snap_object_b", uuid_b))
        yield Press(bpy.ops.object.snap_to_vertices)


def _raw_add_wall(position, normal) -> None:
    from ..ops.api import _InvisibleWallBuilder
    _InvisibleWallBuilder(position, normal)


def _raw_add_sphere(position, radius, invert: bool = False, hemisphere: bool = False) -> None:
    from ..ops.api import _InvisibleSphereBuilder
    builder = _InvisibleSphereBuilder(position, radius)
    if invert:
        builder.invert()
    if hemisphere:
        builder.hemisphere()


def _raw_remove_invisible_collider(index: int) -> None:
    import bpy  # pyright: ignore
    from ..models.groups import get_addon_data, invalidate_overlays
    from ..models.collection_utils import safe_update_index
    state = get_addon_data(bpy.context.scene).state
    state.invisible_colliders.remove(index)
    # The row removed is the row selected, as the panel's Remove leaves it.
    state.invisible_colliders_index = safe_update_index(
        index, len(state.invisible_colliders)
    )
    invalidate_overlays()


def _raw_clear_invisible_colliders() -> None:
    import bpy  # pyright: ignore
    from ..models.groups import get_addon_data, invalidate_overlays
    state = get_addon_data(bpy.context.scene).state
    state.invisible_colliders.clear()
    state.invisible_colliders_index = -1
    invalidate_overlays()


def _raw_create_pin(group_uuid: str, object_name: str, vertex_group_name: str,
                    absent: bool = False) -> None:
    """Add a pin without validation (caller has validated)."""
    import bpy  # pyright: ignore
    from ..models.groups import (
        encode_vertex_group_identifier,
        get_group_by_uuid,
        invalidate_overlays,
        pin_index_of,
    )
    from .uuid_registry import compute_vg_hash, get_or_create_object_uuid
    group = get_group_by_uuid(bpy.context.scene, group_uuid)
    if group is None:
        raise ValueError(f"group '{group_uuid}' not found")
    obj = bpy.data.objects.get(object_name)
    identifier = encode_vertex_group_identifier(object_name, vertex_group_name)
    uuid_val = get_or_create_object_uuid(obj)
    if not uuid_val:
        raise ValueError(f"object '{object_name}' is not writable (library-linked)")
    vg_hash_val = str(compute_vg_hash(obj, vertex_group_name))
    # Match-by-(UUID, vg_name); rename-safe duplicate detection.
    if not absent and pin_index_of(group, obj, uuid_val, vertex_group_name) >= 0:
        return
    item = group.pin_vertex_groups.add()
    try:
        item.name = identifier
        item.object_uuid = uuid_val
        item.vg_hash = vg_hash_val
        group.pin_vertex_groups_index = len(group.pin_vertex_groups) - 1
    except Exception:
        group.pin_vertex_groups.remove(len(group.pin_vertex_groups) - 1)
        raise
    invalidate_overlays()
