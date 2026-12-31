# File: core/compat/scene_releases.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Settings that a released add-on stored in a form this one no longer reads.

``owner.keys()`` shows the stored values, those of retired properties included,
and each value is dropped only once it has landed.
"""

import bpy  # pyright: ignore

from ...models.groups import get_addon_data, group_data_path, iterate_object_groups
from ..uuid_registry import _OBJ_UUID_KEY, resolve_assigned

_FTETWILD_FIELDS = (
    "edge_length_fac", "epsilon", "stop_energy", "num_opt_iter",
    "optimize", "simplify", "coarsen",
)

# The connection settings only the SSH connection (CUSTOM) shows, so a scene
# that stored one and no Type was set up for SSH while SSH was the default.
_SSH_ONLY_KEYS = ("host", "port", "username", "key_path", "proxy_jump",
                  "ssh_remote_path")

_DOCKER_TYPES = ("DOCKER", "DOCKER_SSH", "DOCKER_SSH_COMMAND")


def carry_default_ssh_type(scene) -> str:
    """The connection Type defaulted to SSH until it became this platform's
    native one, and an untouched dropdown stored nothing."""
    props = get_addon_data(scene).ssh_state
    stored = props.keys()
    if "server_type" in stored or not any(k in stored for k in _SSH_ONLY_KEYS):
        return ""
    props.server_type = "CUSTOM"
    return "connection Type, unsaved by the older default -> SSH"


def note_default_container(scene) -> str:
    """The container name defaulted to ``ppf-dev``; the file cannot say
    whether that is what it meant, so it is told rather than changed."""
    props = get_addon_data(scene).ssh_state
    stored = props.keys()
    if "server_type" not in stored or "container" in stored:
        return ""
    if props.server_type not in _DOCKER_TYPES:
        return ""
    return (
        f"this file stored no container name, so Container reads "
        f"'{props.container}'; older add-ons used 'ppf-dev' by default. Set "
        "Container if yours has that name"
    )


def note_dropped_strain_limit(scene) -> str:
    """``strain_limit``, a fraction, became ``strain_limit_percent``, and the
    releases since have solved such a file at the percentage's default.

    It is told rather than restored: restoring would change what the file
    solves today, and a tighter limit can stop a solve that now finishes.
    """
    told = []
    for group in iterate_object_groups(scene):
        stored = group.keys()
        if "strain_limit" not in stored or "strain_limit_percent" in stored:
            continue
        old = 100.0 * float(group["strain_limit"])
        if group.enable_strain_limit and abs(old - group.strain_limit_percent) > 1e-4:
            told.append(
                f"{group.name}: this file set Strain Limit {old:g}% in an add-on "
                "before June 2026; releases since read "
                f"{group.strain_limit_percent:g}%. Set it if you want {old:g}%")
    return "; ".join(told)


def note_dropped_group_ftetwild(scene) -> str:
    """The fTetWild settings were a group's; each object has its own now, and
    the releases since have tetrahedralized such a file at the defaults.

    It is told rather than restored: restoring would change the tetrahedra of a
    file that solves today.
    """
    told = []
    for group in iterate_object_groups(scene):
        old = [
            f"{field}={group.get(f'ftetwild_{field}', 'default')}"
            for field in _FTETWILD_FIELDS
            if group.get(f"ftetwild_override_{field}") and any(
                f"ftetwild_override_{field}" not in assigned.keys()
                for assigned in group.assigned_objects)
        ]
        if old:
            told.append(
                f"{group.name}: this file set fTetWild {', '.join(old)} on the "
                "group in an add-on before June 2026; each object has its own "
                "setting now and reads the default. Set it on the objects if "
                "you want it")
    return "; ".join(told)


def _mirrored(obj) -> bool:
    """Whether *obj*'s transform turns it inside out. Read from the stored
    transforms: ``matrix_world`` is not evaluated yet while a file loads."""
    sign = 1.0
    while obj is not None:
        sign *= obj.matrix_basis.determinant()
        if obj.parent is not None:
            sign *= obj.matrix_parent_inverse.determinant()
        obj = obj.parent
    return sign < 0.0


def note_mirrored_shells(scene) -> str:
    """A mirrored shell was sent with the winding of its stored vertices, which
    is the inside of the surface Blender shows; it is flipped now.

    It is told rather than restored: the old result is the wrong side.
    """
    told = []
    for group in iterate_object_groups(scene):
        if group.object_type != "SHELL":
            continue
        for assigned in group.assigned_objects:
            obj = resolve_assigned(assigned)
            if obj is not None and obj.type == "MESH" and _mirrored(obj):
                told.append(
                    f"{obj.name}: a mirrored (negative scale) Shell; an older "
                    "add-on applied pressure and fold lines to its inside, so "
                    "a new run can differ from the old one")
    return "; ".join(told)


def _keyless_moving_pin(scene, obj, vertex_group: str) -> bool:
    """True when the pin of *vertex_group* on *obj* says its mesh keys move it
    (the ``EMBEDDED_MOVE`` row) and no pinned vertex has a key.

    Any other state is one the user has since changed: clearing keyframes
    drops the row, a capture moves the pin from its own file, and keys made
    since are the pin's motion now.
    """
    from ...models.groups import decode_vertex_group_identifier
    from ..utils import get_id_fcurves, get_vertices_in_group, parse_vertex_index

    group_of = obj.vertex_groups.get(vertex_group)
    if group_of is None:
        return False
    pinned = set(get_vertices_in_group(obj, group_of))
    if any(parse_vertex_index(f.data_path) in pinned
           for f in get_id_fcurves(obj.data)):
        return False
    return any(
        decode_vertex_group_identifier(pin.name) == (obj.name, vertex_group)
        and not pin.has_captured_anim
        and any(op.op_type == "EMBEDDED_MOVE" for op in pin.operations)
        for group in iterate_object_groups(scene)
        for pin in group.pin_vertex_groups
    )


def _open_surface(mesh) -> bool:
    """Whether *mesh* has an edge its faces do not close: one with a face on a
    single side, as on a sheet or a sewn piece, or with faces wound against
    each other."""
    net = {}
    for polygon in mesh.polygons:
        loop = list(polygon.vertices)
        for a, b in zip(loop, loop[1:] + loop[:1]):
            edge = (a, b) if a < b else (b, a)
            net[edge] = net.get(edge, 0) + (1 if a < b else -1)
    return any(net.values())


def note_open_inflation(scene) -> str:
    """Inflation pressure on a surface with an open edge was a force that grew
    with the distance from the world origin; it is p A n / 3 per vertex now.

    It is told rather than restored: the old result depended on where the
    scene stood. A closed surface is pushed as before.
    """
    from ..utils import get_id_fcurves

    keyed = {f.data_path for f in get_id_fcurves(scene)}
    told = []
    for group in iterate_object_groups(scene):
        if group.object_type != "SHELL" or not group.enable_inflate:
            continue
        if group.inflate_pressure <= 0.0 \
                and f"{group_data_path(group)}.inflate_pressure" not in keyed:
            continue
        for assigned in group.assigned_objects:
            obj = resolve_assigned(assigned)
            if obj is not None and obj.type == "MESH" and _open_surface(obj.data):
                told.append(
                    f"{obj.name}: an inflated Shell with an open or sewn edge; "
                    "an older add-on's pressure on it depended on where it stood "
                    "in the world, so a new run can differ from the old one")
    return "; ".join(told)


def carry_saved_pin_keyframes(scene) -> str:
    """Restore pin keyframes that only the add-on's saved copy still holds.

    An older add-on kept a copy of the pinned vertices' keys and encoded from
    it; this one reads the mesh's own F-curves, so a mesh that lost them would
    open with a still pin.
    """
    from ..utils import get_id_fcurves

    state = get_addon_data(scene).state
    if "saved_pin_keyframes" not in state.keys():
        return ""
    moved = []
    for saved in state["saved_pin_keyframes"]:
        uuid = saved.get("object_uuid", "")
        obj = next(
            (o for o in bpy.data.objects
             if o.type == "MESH" and uuid and o.get(_OBJ_UUID_KEY) == uuid),
            bpy.data.objects.get(saved.get("object_name", "")),
        )
        if obj is None or obj.type != "MESH" or obj.data.library is not None:
            continue
        if not _keyless_moving_pin(scene, obj, saved.get("vertex_group", "")):
            continue
        current = [v.co.copy() for v in obj.data.vertices]
        added = 0
        for curve in saved.get("fcurves", []):
            path = curve.get("data_path", "")
            axis = int(curve.get("array_index", 0))
            if not path.startswith("vertices["):
                continue
            index = int(path[len("vertices["):path.index("]")])
            if index >= len(obj.data.vertices):
                continue
            vertex = obj.data.vertices[index]
            for point in curve.get("points", []):
                vertex.co[axis] = point.get("value", 0.0)
                vertex.keyframe_insert(data_path="co", index=axis,
                                       frame=int(point.get("frame", 0)))
                added += 1
        for vertex, co in zip(obj.data.vertices, current):
            vertex.co = co
        if added:
            vg = saved.get("vertex_group", "")
            moved.append(f"{obj.name} [{vg}]: {added} saved pin key(s) restored")
    del state["saved_pin_keyframes"]
    return "; ".join(moved)
