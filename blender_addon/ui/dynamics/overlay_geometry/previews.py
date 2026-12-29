# File: previews.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import bpy  # pyright: ignore
import gpu  # pyright: ignore
import numpy as np

from gpu_extras.batch import batch_for_shader  # pyright: ignore
from mathutils import Vector  # pyright: ignore

from ...state import iterate_active_object_groups
from ..utils import assigned_resolver

from .primitives import (
    _centroid,
    _compute_pca_axes,
    _local_positions,
    _mean_distance,
    _world_positions,
    _generate_arrow,
    _generate_circle,
    _generate_rotation_arc,
    _generate_sphere_fill,
    _generate_sphere_wireframe,
)

# Shared strength-to-arrow scaling: clamp the physical strength and divide by a
# reference so direction-preview and velocity arrows respond identically.
_ARROW_STRENGTH_CAP = 20.0
_ARROW_STRENGTH_REF = 5.0


def _strength_to_arrow_factor(strength):
    """Return the shared arrow scale factor for a physical strength."""
    return min(strength, _ARROW_STRENGTH_CAP) / _ARROW_STRENGTH_REF


def _evaluated_world_vertices(obj, depsgraph):
    """Return the ``(N, 3)`` world-space vertices after the live modifier
    stack."""
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        return _world_positions(evaluated.matrix_world, _local_positions(mesh))
    finally:
        evaluated.to_mesh_clear()


class DirectionPreviewManager:
    """Manages multiple direction preview visualizations in the viewport."""

    def __init__(self):
        self._entries = {}

    def add(self, key, direction, color, label="", strength=0.0, unit="", raw_direction=None):
        """Add or update a direction preview entry."""
        self._entries[key] = {
            "direction": direction,
            "color": color,
            "label": label,
            "strength": strength,
            "unit": unit,
            "raw_direction": raw_direction or direction,
        }

    def remove(self, key):
        """Remove a direction preview entry."""
        self._entries.pop(key, None)

    def clear(self):
        """Remove all entries."""
        self._entries.clear()

    def build_batches(self, radius=1.0):
        """Build GPU batches for all active entries, spaced along X to avoid overlap.

        Returns list of dicts with batches, colors, label info, and center position.
        """
        if not self._entries:
            return []

        shader = gpu.shader.from_builtin("UNIFORM_COLOR")
        keys = sorted(self._entries.keys())
        n = len(keys)
        spacing = 2.5 * radius
        results = []

        for idx, key in enumerate(keys):
            entry = self._entries[key]
            offset_x = (idx - (n - 1) / 2.0) * spacing
            offset = Vector((offset_x, 0, 0))

            wire_thickness = radius * 0.005
            shaft_thickness = radius * 0.015

            # Filled sphere background translated to offset
            fill_verts = _generate_sphere_fill(radius)
            fill_verts = [v + offset for v in fill_verts]

            # Sphere wireframe (triangle-based for thickness)
            sphere_verts = _generate_sphere_wireframe(radius, thickness=wire_thickness)
            sphere_verts += np.array(offset, dtype=np.float32)

            # Arrow -- length proportional to strength
            strength = entry.get("strength", 1.0)
            arrow_scale = _strength_to_arrow_factor(strength) if strength > 0 else 1.0
            shaft_verts, cone_verts = _generate_arrow(
                entry["direction"],
                shaft_length=1.2 * radius * arrow_scale,
                shaft_thickness=shaft_thickness,
                cone_length=0.15 * radius,
                cone_radius=0.06 * radius,
            )
            shaft_verts = [v + offset for v in shaft_verts]
            cone_verts = [v + offset for v in cone_verts]

            r, g, b = entry["color"]
            # Store sphere center and radius for 2D label projection
            label_pos = Vector(offset)
            results.append(
                {
                    "fill_batch": batch_for_shader(
                        shader, "TRIS", {"pos": fill_verts}
                    ),
                    "sphere_batch": batch_for_shader(
                        shader, "TRIS", {"pos": sphere_verts}
                    ),
                    "shaft_batch": batch_for_shader(
                        shader, "TRIS", {"pos": shaft_verts}
                    ),
                    "cone_batch": batch_for_shader(
                        shader, "TRIS", {"pos": cone_verts}
                    ),
                    "fill_color": (r, g, b, 0.08),
                    "sphere_color": (r, g, b, 0.15),
                    "arrow_color": (r, g, b, 0.8),
                    "label": entry["label"],
                    "strength": entry["strength"],
                    "unit": entry.get("unit", ""),
                    "raw_direction": entry.get("raw_direction", Vector((0, 0, 0))),
                    "label_pos": label_pos,
                    "radius": radius,
                    "label_color": (r, g, b, 0.9),
                }
            )
        return results


def _fill_triangles(mesh, matrix_world):
    """``(3 T, 3)`` world corners of *mesh*'s faces, each face fanned from its
    first corner, face by face."""
    n_polys = len(mesh.polygons)
    starts = np.empty(n_polys, dtype=np.int32)
    totals = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    # The corner attribute is copied whole; the loops collection is walked
    # element by element, which costs a hundred times as much.
    if len(corners):
        mesh.attributes[".corner_vert"].data.foreach_get("value", corners)
    counts = np.maximum(totals - 2, 0)
    first = np.repeat(starts, counts)
    # 1, 2, ... within each face.
    step = np.arange(1, len(first) + 1) - np.repeat(
        np.cumsum(counts) - counts, counts)
    loops = np.stack([first, first + step, first + step + 1], axis=1).ravel()
    return _world_positions(matrix_world, _local_positions(mesh))[corners[loops]]


def _build_velocity_arrow_batches(scene, view_distance):
    """Build arrow + filled mesh overlay for per-object initial velocity visualization.

    Returns (batches, labels) where labels is a list of dicts for 2D text rendering.
    """
    batches = []
    labels = []
    current_frame = bpy.context.scene.frame_current
    scale = view_distance * 0.12
    thickness = scale * 0.008
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    resolve = assigned_resolver()

    for group in iterate_active_object_groups(scene):
        r, g, b = group.color[:3]
        arrow_color = (r, g, b, 0.8)
        fill_color = (r, g, b, 0.15)

        if not group.preview_velocity:
            continue
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            preview_kfs = [kf for kf in assigned.velocity_keyframes if kf.frame == current_frame]
            if not preview_kfs:
                continue
            obj = resolve(assigned)
            if not obj or obj.type != "MESH":
                continue

            for kf in preview_kfs:
                # Spin (angular) preview: a circle + rotation arc about the
                # chosen axis. Principal axes (PC1-3) are previewed from the
                # current mesh so the handedness matches the solver (both
                # canonicalize the eigenvector sign); World X/Y/Z and Custom
                # are fixed world-space directions.
                if kf.enable_angular and kf.angular_speed != 0.0:
                    verts_world = _world_positions(
                        obj.matrix_world, _local_positions(obj.data))
                    if len(verts_world):
                        mode = kf.angular_axis
                        center = _centroid(verts_world)
                        axis = None
                        label = mode
                        if mode in ("PC1", "PC2", "PC3"):
                            pca = _compute_pca_axes(verts_world)
                            if pca is not None:
                                center, eigvecs = pca
                                comp = {"PC1": 0, "PC2": 1, "PC3": 2}[mode]
                                axis = Vector((
                                    float(eigvecs[0, comp]),
                                    float(eigvecs[1, comp]),
                                    float(eigvecs[2, comp]),
                                ))
                        elif mode == "X":
                            axis = Vector((1.0, 0.0, 0.0))
                        elif mode == "Y":
                            axis = Vector((0.0, 1.0, 0.0))
                        elif mode == "Z":
                            axis = Vector((0.0, 0.0, 1.0))
                        elif mode == "CUSTOM":
                            axis = Vector(kf.angular_axis_custom)
                            label = "Custom"
                        if axis is not None and axis.length >= 1e-6:
                            axis = axis.normalized()
                            avg_radius = _mean_distance(verts_world, center, axis)
                            if avg_radius < 1e-4:
                                avg_radius = 0.1
                            spin_thick = max(0.002, avg_radius * 0.01)
                            spin_tris = _generate_circle(
                                center, axis, avg_radius, thickness=spin_thick,
                            ) + _generate_rotation_arc(
                                center, axis, avg_radius, kf.angular_speed,
                                thickness=spin_thick * 2,
                            )
                            if spin_tris:
                                batch = batch_for_shader(shader, "TRIS", {"pos": spin_tris})
                                batches.append((batch, arrow_color))
                            labels.append({
                                "pos_3d": center + axis * avg_radius * 1.05,
                                "text": f"F{kf.frame} ω={kf.angular_speed:.0f}°/s {label}",
                                "color": (r, g, b, 0.9),
                            })

                vel_dir = Vector(kf.direction)
                strength = kf.speed
                if not kf.enable_translational or vel_dir.length < 1e-6 or strength < 1e-6:
                    continue
                vel_dir = vel_dir.normalized()

                mat = obj.matrix_world
                tris = _fill_triangles(obj.data, mat)
                if len(tris):
                    batch = batch_for_shader(shader, "TRIS", {"pos": tris})
                    batches.append((batch, fill_color))

                center = mat.translation.copy()
                arrow_len = scale * _strength_to_arrow_factor(strength)
                shaft_tris, cone_tris = _generate_arrow(
                    vel_dir,
                    shaft_length=arrow_len,
                    shaft_thickness=thickness * 2,
                    cone_length=arrow_len * 0.18,
                    cone_radius=thickness * 5,
                )
                shaft_tris = [v + center for v in shaft_tris]
                cone_tris = [v + center for v in cone_tris]
                if shaft_tris:
                    batch = batch_for_shader(shader, "TRIS", {"pos": shaft_tris})
                    batches.append((batch, arrow_color))
                if cone_tris:
                    batch = batch_for_shader(shader, "TRIS", {"pos": cone_tris})
                    batches.append((batch, arrow_color))

                tip_3d = center + vel_dir * arrow_len * 1.2
                d = vel_dir
                labels.append({
                    "pos_3d": tip_3d,
                    "text": f"F{kf.frame} {strength:.1f} m/s ({d.x:.1f}, {d.y:.1f}, {d.z:.1f})",
                    "color": (r, g, b, 0.9),
                })
    return batches, labels


# The three world axes an all-axes lock glyph is built from. A per-axis lock
# draws the one direction the constraint names; an all-axes lock names none,
# so its glyph covers X, Y and Z equally.
_LOCK_ALL_AXES = (
    Vector((1.0, 0.0, 0.0)),
    Vector((0.0, 1.0, 0.0)),
    Vector((0.0, 0.0, 1.0)),
)


def _lock_preview_geometry(obj, depsgraph):
    """World-space vertices and centroid for one lock-preview object.

    Returns ``(center, vertices)``, or ``(None, None)`` when the object is
    gone from the scene or evaluates to no vertices, in which case the
    caller draws nothing for it. The centroid stands in for the center of
    mass the constraint acts on, as the per-axis arrow and ring branches
    below do.
    """
    if obj is None:
        return None, None
    vertices = _evaluated_world_vertices(obj, depsgraph)
    if not len(vertices):
        return None, None
    return _centroid(vertices), vertices


def _lock_all_translation_tris(center, arrow_len, thickness):
    """Six arrows converging on *center*: the Lock All Translations glyph.

    A per-axis Lock Translation draws a double-headed arrow pointing OUT
    along the one line the center of mass may still slide on. An all-axes
    lock leaves no such line, so the glyph inverts: one arrow per world
    half-axis, every one of them pointing IN at the pinned point. Arrows
    converging from every side read as held rather than free, and the shape
    is neither the outward per-axis pair nor the pin preview's spheres.
    """
    shaft_length = arrow_len
    cone_length = arrow_len * 0.18
    span = shaft_length + cone_length
    tris = []
    for axis in _LOCK_ALL_AXES:
        for direction in (axis, -axis):
            shaft, cone = _generate_arrow(
                -direction,
                shaft_length=shaft_length,
                shaft_thickness=thickness * 2,
                cone_length=cone_length,
                cone_radius=thickness * 5,
            )
            # The arrow is generated at the origin and points inward, so
            # starting it one full span out lands every cone tip on the
            # center.
            start = center + direction * span
            tris.extend(vertex + start for vertex in shaft + cone)
    return tris


def _lock_all_rotation_tris(center, radius, thickness):
    """Three orthogonal rings around *center*: the Lock All Rotations glyph.

    A per-axis Lock Rotation draws one ring plus a full-turn arrow arc on
    the axis the constraint names. An all-axes lock names no axis and
    leaves no turn to arrow, so the glyph is the three world rings and no
    arc at all: a cage rather than a dial, distinct from both the single
    ring and the pin preview's spheres.
    """
    tris = []
    for axis in _LOCK_ALL_AXES:
        tris.extend(_generate_circle(center, axis, radius, thickness=thickness))
    return tris


def _build_translation_lock_batches(scene, view_distance):
    """Build the Lock Translation glyphs: a double-headed world-space axis
    arrow per line-locked object, and the six converging arrows of
    `_lock_all_translation_tris` for an object whose center of mass is
    pinned to a point."""
    resolve = assigned_resolver()
    batches = []
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    arrow_len = view_distance * 0.12
    thickness = max(view_distance * 0.001, 0.001)

    for group in iterate_active_object_groups(scene):
        if not getattr(group, "preview_lock_translation", False):
            continue
        color = (*group.color[:3], 0.9)
        for assigned in group.assigned_objects:
            if not assigned.included or not assigned.lock_translation_enable:
                continue
            # The MODE carries the enable bit, not the axis: an all-axes
            # lock ships no axis at all, so testing the axis here would
            # silently draw nothing for exactly the objects that are most
            # constrained.
            if assigned.lock_translation_all:
                center, _ = _lock_preview_geometry(resolve(assigned), depsgraph)
                if center is None:
                    continue
                triangles = _lock_all_translation_tris(center, arrow_len, thickness)
                if triangles:
                    batches.append(
                        (batch_for_shader(shader, "TRIS", {"pos": triangles}), color)
                    )
                continue
            axis = Vector(assigned.lock_translation_axis)
            if axis.length < 1e-6:
                continue
            obj = resolve(assigned)
            if obj is None:
                continue
            axis.normalize()
            vertices = _evaluated_world_vertices(obj, depsgraph)
            if not len(vertices):
                continue
            center = _centroid(vertices)
            for direction in (axis, -axis):
                shaft, cone = _generate_arrow(
                    direction,
                    shaft_length=arrow_len,
                    shaft_thickness=thickness * 2,
                    cone_length=arrow_len * 0.18,
                    cone_radius=thickness * 5,
                )
                triangles = [vertex + center for vertex in shaft + cone]
                if triangles:
                    batches.append(
                        (batch_for_shader(shader, "TRIS", {"pos": triangles}), color)
                    )
    return batches


def _build_rotation_lock_batches(scene, view_distance):
    """Build a world-axis rotation ring + arc for Lock Rotation, or the
    three rings of `_lock_all_rotation_tris` for an object locked against
    rotation about every axis.

    Mirrors the angular-velocity spin preview and the PDRD hinge gizmo
    (circle + a full-turn directional arc through the object centroid,
    radius set from the object's own extent perpendicular to the axis),
    except the axis here is the caller-authored fixed world-space
    direction rather than a PCA-derived or per-keyframe one. Gated by
    the same ``preview_lock_translation`` eye toggle and object picker
    as ``_build_translation_lock_batches`` above (one box, one picker,
    one eye toggle drives both locks); independent of, and can coexist
    with, that function's arrows.
    """
    resolve = assigned_resolver()
    batches = []
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    depsgraph = bpy.context.evaluated_depsgraph_get()

    for group in iterate_active_object_groups(scene):
        if not getattr(group, "preview_lock_translation", False):
            continue
        color = (*group.color[:3], 0.9)
        for assigned in group.assigned_objects:
            if not assigned.included or not assigned.lock_rotation_enable:
                continue
            # Mode before axis, for the reason given in
            # `_build_translation_lock_batches` above.
            if assigned.lock_rotation_all:
                center, verts_world = _lock_preview_geometry(resolve(assigned), depsgraph)
                if center is None:
                    continue
                # No axis to measure the extent perpendicular to, so the
                # rings take the mean radius of the whole cloud.
                avg_radius = _mean_distance(verts_world, center)
                if avg_radius < 1e-4:
                    avg_radius = 0.1
                triangles = _lock_all_rotation_tris(
                    center, avg_radius, max(0.002, avg_radius * 0.01),
                )
                if triangles:
                    batches.append(
                        (batch_for_shader(shader, "TRIS", {"pos": triangles}), color)
                    )
                continue
            axis = Vector(assigned.lock_rotation_axis)
            if axis.length < 1e-6:
                continue
            obj = resolve(assigned)
            if obj is None:
                continue
            axis.normalize()
            verts_world = _evaluated_world_vertices(obj, depsgraph)
            if not len(verts_world):
                continue
            center = _centroid(verts_world)
            avg_radius = _mean_distance(verts_world, center, axis)
            if avg_radius < 1e-4:
                avg_radius = 0.1
            thickness = max(0.002, avg_radius * 0.01)
            tris = _generate_circle(
                center, axis, avg_radius, thickness=thickness,
            ) + _generate_rotation_arc(
                center, axis, avg_radius, 360.0, thickness=thickness * 2,
            )
            if tris:
                batches.append((batch_for_shader(shader, "TRIS", {"pos": tris}), color))
    return batches
