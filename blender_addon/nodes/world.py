# File: nodes/world.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a graph reads of the Blender scene while it is evaluated. It writes
# nothing.

from __future__ import annotations

import zlib
from contextlib import contextmanager
from types import SimpleNamespace

import bpy  # pyright: ignore
import numpy as np

from ..core.utils import FINISHED_VIEW_MARK, is_fastened
from .formula import sample_image
from .graph import GraphError

GROUPABLE = ("MESH", "CURVE", "CURVES")


# Positions are being read: the timeline and modifiers may be moved and put back,
# which the map on screen must not take for an edit of the scene.
reading = 0


def objects_by_name(scene) -> dict:
    """``{name: object}`` of *scene*, the first of two that share a name, as
    ``scene.objects.get`` gives. That walks the objects, so asking it for each
    of N objects costs N squared."""
    found: dict = {}
    for obj in scene.objects:
        found.setdefault(obj.name, obj)
    return found


def is_field(obj) -> bool:
    """Whether *obj* is a force field object."""
    return obj.field is not None and obj.field.type != "NONE"


def _is_groupable(obj) -> bool:
    """Whether a pattern or a collection means *obj* when it says "every
    object": the finished view of sewn pieces is a picture of them, and what is
    fastened to a piece is drawn on it."""
    return obj.type in GROUPABLE and not obj.get(FINISHED_VIEW_MARK) and not is_fastened(obj)


class World:
    def __init__(self, scene=None, visit=False):
        """*visit* lets a read move the timeline to the starting frame and back,
        which discards what was changed and not keyed yet, so only a write the
        artist asked for gives it. ``parked`` holds ``(starting frame, object)``
        once a read needed that and was refused."""
        self.scene = scene or bpy.context.scene
        self.visit, self.parked = visit, ()
        self._named = None  # objects_by_name, from the first lookup
        self._points: dict = {}
        self._local: dict = {}
        self._images: dict = {}
        self._start = None

    def _find(self, name):
        if self._named is None:
            self._named = objects_by_name(self.scene)
        return self._named.get(name)

    def _object(self, name):
        obj = self._find(name)
        if obj is None:
            raise GraphError(f"the scene has no object '{name}'")
        return obj

    def has_object(self, name) -> bool:
        return self._find(name) is not None

    def has_field(self, name) -> bool:
        obj = self._find(name)
        return obj is not None and is_field(obj)

    def scene_objects(self) -> list:
        return sorted(o.name for o in self.scene.objects if _is_groupable(o))

    def collection_objects(self, name, recursive):
        found = bpy.data.collections.get(name)
        if found is None:
            return None
        rows = found.all_objects if recursive else found.objects
        return sorted(o.name for o in rows if _is_groupable(o) and self.has_object(o.name))

    def name_seed(self, name) -> int:
        return zlib.crc32(name.encode())

    def vertex_count(self, name) -> int:
        """The vertices a value per vertex is read for."""
        obj = self._object(name)
        if obj.type == "MESH":
            return len(obj.data.vertices)
        if obj.type == "CURVES":
            return len(obj.data.points)
        raise _no_own_points(obj)

    def object_info(self, name) -> dict:
        obj = self._object(name)
        count = {"MESH": lambda: len(obj.data.vertices), "CURVES": lambda: len(obj.data.points)}.get(obj.type, int)()
        return {"location": tuple(obj.matrix_world.translation), "dimensions": tuple(obj.dimensions),
                "vertex_count": count}

    def transform(self, name) -> tuple:
        """``(location, (x axis, y axis, z axis))`` of a named object, in world
        space, each axis of length one."""
        if not name:
            raise GraphError("name the object to read")
        matrix = np.array(self._object(name).matrix_world, float)
        axes = matrix[:3, :3].T
        length = np.linalg.norm(axes, axis=1, keepdims=True)
        return matrix[:3, 3].copy(), tuple(np.divide(axes, length, out=np.zeros_like(axes), where=length > 0))

    def time_scale(self, given) -> float:
        """The Time Scale of the solve, a graph's own taken over the scene's."""
        from ..core.encoder import resolve_time_scale
        from ..models.groups import get_addon_data

        state = get_addon_data(self.scene).state
        return resolve_time_scale(SimpleNamespace(time_scale=given.get("time_scale", state.time_scale)))

    def custom_property(self, name, key):
        value = self._object(name).get(key)
        return value.to_list() if hasattr(value, "to_list") else value

    @contextmanager
    def _starting(self, *objects):
        """The timeline on the starting frame while *objects* are read, where
        one of them changes over time, as Transfer reads them."""
        global reading
        from ..core.frame_mark import at_mark, frame_mark

        if self._start is None:
            self.frame_range({})
        scene, mark = self.scene, frame_mark(self.scene)
        move = not at_mark(scene, (self._start, 0.0)) and any(
            # The add-on's own modifiers are not in the pose that is read.
            changes_over_time(o, _display_only(o)) for o in objects)
        if move and not self.visit:
            self.parked = (self._start, objects[0].name)
            raise GraphError(f"go to the starting frame {self._start} to read {objects[0].name}")
        reading += 1
        try:
            if move:
                scene.frame_set(self._start)
            yield
        finally:
            if move:
                scene.frame_set(mark[0], subframe=mark[1])
                self._named = None  # A frame handler may add or remove objects.
            # Flushed here, so no update of this read arrives after it.
            bpy.context.view_layer.update()
            reading -= 1

    def shown_points(self, name) -> np.ndarray:
        """The points of *name* posed on the frame the scene is on."""
        with self._starting():
            return start_pose(self._object(name))

    def local_points(self, name) -> np.ndarray:
        """The vertices of a mesh or Hair Curves in its own space, posed as the
        solver starts from them. Call inside :meth:`_starting`."""
        if name not in self._local:
            self._local[name] = start_pose(self._object(name))
        return self._local[name]

    def vertices(self, name) -> tuple:
        if name not in self._points:
            obj = self._object(name)
            if obj.type not in ("MESH", "CURVES"):
                raise _no_own_points(obj)
            with self._starting(obj):
                points = self.local_points(name)
                matrix = np.array(obj.matrix_world, float)
            normals = _normals(obj.data, points) if obj.type == "MESH" else np.zeros_like(points)
            points = points @ matrix[:3, :3].T + matrix[:3, 3]
            normals = normals @ np.linalg.pinv(matrix[:3, :3])
            length = np.linalg.norm(normals, axis=1, keepdims=True)
            self._points[name] = points, np.divide(normals, length, out=np.zeros_like(normals), where=length > 0)
        return self._points[name]

    def attribute(self, name, attribute):
        obj = self._object(name)
        if obj.type == "MESH" and attribute in obj.vertex_groups:
            from ..core.encoder.material_maps import _weights_from_vertex_group

            return np.asarray(_weights_from_vertex_group(obj, attribute), float)
        data = getattr(obj.data, "attributes", {}).get(attribute)
        if data is None:
            return None
        if data.domain != "POINT" or data.data_type not in ("FLOAT", "INT", "BOOLEAN", "INT8"):
            raise GraphError(f"attribute '{attribute}' of {name} is not one number per vertex")
        _refuse_edit_mode(obj)
        return _read(data.data, "value", 1)

    def _mesh(self, name, what):
        obj = self._object(name)
        if obj.type != "MESH":
            raise GraphError(f"{name} is a {obj.type.lower()}, which has no {what}")
        return obj.data

    def _corners(self, name, uv_map) -> tuple:
        """``(vertex of each face corner, its UV)``."""
        mesh = self._mesh(name, "UV map")
        layer = mesh.uv_layers.get(uv_map) if uv_map else mesh.uv_layers.active
        if layer is None:
            raise GraphError(f"{name} has no UV map" + (f" '{uv_map}'" if uv_map else ""))
        _refuse_edit_mode(self._object(name))
        vertex = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", vertex)
        return vertex, _read(layer.uv, "vector", 2)

    def uv(self, name, uv_map) -> np.ndarray:
        vertex, corner = self._corners(name, uv_map)
        out = np.zeros((len(self._object(name).data.vertices), 2))
        out[vertex[::-1]] = corner[::-1]
        return out

    def image(self, name, image, uv_map, channel, repeat) -> np.ndarray:
        """The mean over each vertex's face corners, so a seam blends its sides."""
        pixels = self._pixels(image)
        values = pixels[:, :, :3] @ (0.2126, 0.7152, 0.0722) if channel == "BRIGHTNESS" \
            else pixels[:, :, ("RED", "GREEN", "BLUE", "ALPHA").index(channel)]
        vertex, corner = self._corners(name, uv_map)
        sampled = sample_image(values, corner, repeat)
        size = len(self._object(name).data.vertices)
        used = np.bincount(vertex, minlength=size)
        return np.bincount(vertex, sampled, size) / np.maximum(used, 1)

    def _pixels(self, name) -> np.ndarray:
        if name not in self._images:
            if not name:
                raise GraphError("name an image of this file")
            found = bpy.data.images.get(name)
            if found is None:
                raise GraphError(f"this file has no image '{name}'")
            width, height = found.size
            if not width or not height or not found.channels:
                raise GraphError(f"the image '{name}' could not be read")
            flat = np.empty(width * height * found.channels, np.float32)
            found.pixels.foreach_get(flat)
            rows = flat.reshape(height, width, found.channels)
            if found.channels < 3:
                rows = np.repeat(rows[:, :, :1], 3, axis=2)
            if rows.shape[2] == 3:
                rows = np.concatenate([rows, np.ones((height, width, 1), np.float32)], axis=2)
            self._images[name] = rows
        return self._images[name]

    def distance(self, name, target, surface) -> np.ndarray:
        points = self.vertices(name)[0]
        if not target:
            raise GraphError("name the object to measure to")
        other = self._object(target)
        if not surface:
            with self._starting(other):
                origin = np.array(other.matrix_world.translation)
            return np.linalg.norm(points - origin, axis=1)
        if other.type != "MESH":
            raise GraphError(f"{target} is a {other.type.lower()}, which has no surface; measure to its origin")
        from mathutils.bvhtree import BVHTree  # pyright: ignore

        # In world space, so a scaled object is measured in meters.
        with self._starting(other):
            corners = self.local_points(target)
            matrix = np.array(other.matrix_world, float)
        corners = corners @ matrix[:3, :3].T + matrix[:3, 3]
        tree = BVHTree.FromPolygons(corners.tolist(), [tuple(p.vertices) for p in other.data.polygons])
        found = [tree.find_nearest(p)[3] for p in points.tolist()]
        if None in found:
            raise GraphError(f"{target} has no faces to measure to")
        return np.array(found)

    def open_edge_distance(self, name) -> np.ndarray:
        from mathutils.kdtree import KDTree  # pyright: ignore

        mesh = self._mesh(name, "open edge")
        edge = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("edge_index", edge)
        ends = np.empty(len(mesh.edges) * 2, np.int32)
        mesh.edges.foreach_get("vertices", ends)
        rim = np.unique(ends.reshape(-1, 2)[np.bincount(edge, minlength=len(mesh.edges)) == 1])
        if not len(rim):
            raise GraphError(f"{name} is closed, so it has no open edge")
        points = self.vertices(name)[0]
        tree = KDTree(len(rim))
        for i, point in enumerate(points[rim].tolist()):
            tree.insert(point, i)
        tree.balance()
        return np.array([tree.find(p)[2] for p in points.tolist()])

    def is_curve(self, name) -> bool:
        return self._object(name).type == "CURVE"

    def has_vertex_group(self, name, group) -> bool:
        obj = self._object(name)
        if obj.type == "MESH":
            return group in obj.vertex_groups
        if obj.type == "CURVES":
            return group == "Roots" or group in obj.data.attributes
        return f"_pin_{group}" in obj

    def has_loose_edges(self, name) -> bool:
        """Whether *name* has the loose edges stitches are made of."""
        from ..ui.dynamics.panels import _mesh_has_loose_edge

        obj = self._object(name)
        return obj.type == "MESH" and _mesh_has_loose_edge(obj.data)

    def mix_animated(self, name) -> bool:
        """Whether the shape-key mix of *name* changes over time."""
        from ..core.utils import shape_key_mix_animated

        obj = self._object(name)
        return obj.type == "MESH" and shape_key_mix_animated(obj)

    def preset(self, name):
        from ..core.material_presets import _SKIP_KEYS, load_material_presets

        found = load_material_presets().get(name)
        if found is None:
            return None
        return found.get("object_type"), {k: v for k, v in found.items() if k not in _SKIP_KEYS}

    def frame_range(self, given) -> tuple:
        """``(start, count, fps)`` of the solve, with the scene settings a graph
        gives taken over the ones the scene holds."""
        from ..core.encoder import resolve_fps, resolve_start_frame
        from ..models.groups import get_addon_data

        state = get_addon_data(self.scene).state
        names = ("frame_start", "frame_count", "frame_rate", "use_scene_fps", "use_scene_frame_start")
        seen = SimpleNamespace(**{n: given.get(n, getattr(state, n)) for n in names})
        self._start = int(resolve_start_frame(seen))
        return self._start, int(seen.frame_count), float(resolve_fps(seen))


# Modifiers whose result moves with the frame by itself.
_TIMED_MODIFIERS = frozenset({
    "BUILD", "CLOTH", "DYNAMIC_PAINT", "EXPLODE", "FLUID", "MESH_CACHE", "MESH_SEQUENCE_CACHE", "OCEAN",
    "PARTICLE_INSTANCE", "SOFT_BODY", "WAVE",
})
# The geometry nodes that build no geometry and read neither time nor other
# data: what Smooth by Angle holds, and plain math and attribute nodes. A
# Geometry Nodes modifier with any other node is taken to move with the frame.
_STILL_NODES = frozenset({
    "FunctionNodeBooleanMath", "FunctionNodeCompare", "FunctionNodeInputBool", "FunctionNodeInputInt",
    "FunctionNodeInputVector", "GeometryNodeInputEdgeSmooth", "GeometryNodeInputIndex",
    "GeometryNodeInputMeshEdgeAngle", "GeometryNodeInputNamedAttribute", "GeometryNodeInputNormal",
    "GeometryNodeInputPosition", "GeometryNodeInputShadeSmooth", "GeometryNodeSetShadeSmooth",
    "GeometryNodeStoreNamedAttribute", "GeometryNodeSwitch", "NodeFrame", "NodeGroupInput", "NodeGroupOutput",
    "NodeReroute", "ShaderNodeClamp", "ShaderNodeCombineXYZ", "ShaderNodeMapRange", "ShaderNodeMath",
    "ShaderNodeSeparateXYZ", "ShaderNodeValue", "ShaderNodeVectorMath",
})

# Constraints that read nothing but the objects they name, and those that name
# none and only limit. Any other kind is taken to move with the frame.
_STILL_CONSTRAINTS = frozenset({
    "ACTION", "ARMATURE", "CHILD_OF", "CLAMP_TO", "COPY_LOCATION", "COPY_ROTATION", "COPY_SCALE",
    "COPY_TRANSFORMS", "DAMPED_TRACK", "FLOOR", "IK", "LIMIT_DISTANCE", "LIMIT_LOCATION", "LIMIT_ROTATION",
    "LIMIT_SCALE", "LOCKED_TRACK", "MAINTAIN_VOLUME", "PIVOT", "SHRINKWRAP", "SPLINE_IK", "STRETCH_TO",
    "TRACK_TO", "TRANSFORM",
})


def _animated(block) -> bool:
    """Whether *block* holds a driver, an NLA strip or an F-curve of its own.
    The add-on's keys that switch its cache on at the starting frame are not
    motion, and neither is animation data with nothing left in it."""
    held = getattr(block, "animation_data", None)
    if held is None:
        return False
    if held.drivers or any(track.strips and not track.mute for track in held.nla_tracks):
        return True
    from ..core.pc2 import _cache_visibility_paths
    from ..core.utils import get_id_fcurves

    return any(curve.data_path not in _cache_visibility_paths() for curve in get_id_fcurves(block))


def _texture_changes(texture) -> bool:
    image = getattr(texture, "image", None)
    return _animated(texture) or getattr(image, "source", "") in ("MOVIE", "SEQUENCE")


def _named_objects(held) -> list:
    """The objects the pointer settings of a modifier or a constraint name,
    those of a collection they name included."""
    found = []
    for prop in held.bl_rna.properties:
        if prop.type != "POINTER":
            continue
        value = getattr(held, prop.identifier)
        if isinstance(value, bpy.types.Object):
            found.append(value)
        elif isinstance(value, bpy.types.Collection):
            found += value.all_objects
    return found


def _group_moves(group) -> bool:
    """Whether a geometry node group, or one inside it, may give another result
    on another frame."""
    waiting, met = [group], set()
    while waiting:
        tree = waiting.pop()
        if tree is None or tree.as_pointer() in met:
            continue
        met.add(tree.as_pointer())
        if _animated(tree):
            return True
        for node in tree.nodes:
            if node.bl_idname == "GeometryNodeGroup":
                waiting.append(node.node_tree)
            elif node.bl_idname not in _STILL_NODES:
                return True
    return False


def _constraint_moves(constraint, seen) -> bool:
    if constraint.mute:
        return False
    if constraint.type not in _STILL_CONSTRAINTS:
        return True
    named = _named_objects(constraint)
    if constraint.type == "ARMATURE":
        named += [row.target for row in constraint.targets]
    return any(changes_over_time(obj, (), seen) for obj in named)


def changes_over_time(obj, hidden=(), seen=None) -> bool:
    """Whether *obj* may stand or be shaped differently on another frame, read
    with the modifiers named in *hidden* left out. What moves it is followed
    into its parents and into the objects its modifiers and constraints name,
    each object once, so a cycle of them ends."""
    seen = set() if seen is None else seen
    if obj is None or obj.as_pointer() in seen:
        return False
    seen.add(obj.as_pointer())
    data = obj.data
    if any(map(_animated, (obj, data, getattr(data, "shape_keys", None)))):
        return True
    constrained = list(obj.constraints)
    if obj.pose is not None:
        constrained += [c for bone in obj.pose.bones for c in bone.constraints]
    if any(_constraint_moves(c, seen) for c in constrained):
        return True
    if obj.rigid_body is not None and obj.rigid_body.type == "ACTIVE":
        return True
    for modifier in obj.modifiers:
        if not modifier.show_viewport or modifier.name in hidden:
            continue
        if modifier.type == "NODES":
            if _group_moves(modifier.node_group):
                return True
        elif modifier.type in _TIMED_MODIFIERS:
            return True
        else:
            if any(changes_over_time(named, (), seen) for named in _named_objects(modifier)):
                return True
            textures = (getattr(modifier, name, None) for name in ("texture", "mask_texture"))
            if any(_texture_changes(t) for t in textures if t is not None):
                return True
    return changes_over_time(obj.parent, (), seen)


def _display_only(obj) -> set:
    from ..core.pc2 import display_only_modifier_names

    return display_only_modifier_names(obj, "ROD") | display_only_modifier_names(obj, "SAND")


def start_pose(obj) -> np.ndarray:
    """What the encoder ships for *obj*: its deform-evaluated pose on the frame
    the scene is on, in base vertex order, or its own points where no pose keeps
    the vertex count. A mesh in Edit Mode reads the points it had on entering."""
    from ..core.utils import eval_deform_local_positions

    if not (obj.type == "MESH" and obj.data.is_editmode):
        posed = eval_deform_local_positions(obj, bpy.context, exclude_modifier_names=_display_only(obj))
        if posed is not None:
            return np.asarray(posed, float).reshape(-1, 3)
    if obj.type == "CURVES":
        return _read(obj.data.points, "position", 3)
    return _read(obj.data.vertices, "co", 3)


def _normals(mesh, points) -> np.ndarray:
    """The vertex normals of *mesh* with its vertices at *points*: each face's
    normal weighted by the angle it has at the vertex, as Blender weighs them.
    A vertex of no face, and an unmoved mesh, keep Blender's own."""
    own = _read(mesh.vertices, "normal", 3)
    if not len(mesh.polygons) or np.array_equal(points, _read(mesh.vertices, "co", 3)):
        return own
    vertex = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", vertex)
    first, size = (np.empty(len(mesh.polygons), np.int32) for _ in range(2))
    mesh.polygons.foreach_get("loop_start", first)
    mesh.polygons.foreach_get("loop_total", size)
    face = np.repeat(np.arange(len(size)), size)
    at = np.arange(len(face)) - first[face]
    here = points[vertex]
    after = points[vertex[first[face] + (at + 1) % size[face]]]
    before = points[vertex[first[face] + (at - 1) % size[face]]]
    normal = np.zeros((len(size), 3))
    np.add.at(normal, face, np.cross(here, after))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    u, v = after - here, before - here
    length = np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-30)
    angle = np.arccos(np.clip(np.sum(u * v, axis=1) / length, -1.0, 1.0))
    out = np.zeros_like(points)
    np.add.at(out, vertex, normal[face] * angle[:, None])
    unused = np.bincount(vertex, minlength=len(points)) == 0
    out[unused] = own[unused]
    return out


def _refuse_edit_mode(obj) -> None:
    """A mesh in Edit Mode, through any object that shares it, has empty UV
    and attribute arrays."""
    if obj.type == "MESH" and obj.data.is_editmode:
        raise GraphError(f"leave Edit Mode on {obj.name} first")


def _no_own_points(obj) -> GraphError:
    return GraphError(f"{obj.name} is a {obj.type.lower()}, whose simulated vertices are not its own points; "
                      "use a mesh or Hair Curves for a value per vertex")


def _read(rows, attribute, width):
    flat = np.empty(len(rows) * width, np.float32)
    rows.foreach_get(attribute, flat)
    return flat.reshape(-1, width).astype(float) if width > 1 else flat.astype(float)
