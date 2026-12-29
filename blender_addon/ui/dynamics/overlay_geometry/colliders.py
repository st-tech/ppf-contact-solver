# File: colliders.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import math

import bpy  # pyright: ignore
import gpu  # pyright: ignore
import numpy as np

from gpu_extras.batch import batch_for_shader  # pyright: ignore
from mathutils import Vector  # pyright: ignore

from ....core.encoder import resolve_start_frame
from ....models.groups import get_addon_data

from .primitives import (
    _generate_arrow,
    _generate_sphere_wireframe,
    _orthonormal_basis,
    _segment_tris,
    _sphere_grid,
    _sphere_wire_lines,
)


def _resolve_scene_dyn_params(state, current_frame):
    """Resolve gravity and wind at the given frame, considering dynamic parameter keyframes.

    The first keyframe of a legacy entry is the scene setting itself, in
    effect at the starting frame (``resolve_start_frame``), whatever frame
    the entry stores; that is simulated time zero, where the encoder places
    it too. Anchoring it at its stored frame instead would draw a ramp from a
    frame the solve never visits.

    Returns (gravity_vec, wind_direction_vec, wind_strength).
    """
    from ....core.encoder import resolve_gravity_3d, resolve_start_frame

    gravity = list(resolve_gravity_3d(state))
    wind_dir = list(state.wind_direction)
    wind_strength = state.wind_strength
    start_frame = resolve_start_frame(state)

    for dyn_item in state.dyn_params:
        if len(dyn_item.keyframes) < 2:
            continue
        # Under Take Gravity from Scene the field's keyframes are not in use.
        if dyn_item.param_type == "GRAVITY" and state.use_scene_gravity:
            continue

        # Build resolved keyframe list
        resolved = []
        for i, kf in enumerate(dyn_item.keyframes):
            if i == 0:
                if dyn_item.param_type == "GRAVITY":
                    resolved.append((start_frame, list(state.gravity_3d), 0.0))
                elif dyn_item.param_type == "WIND":
                    resolved.append((start_frame, list(state.wind_direction), state.wind_strength))
                else:
                    continue
            elif kf.use_hold and resolved:
                prev = resolved[-1]
                resolved.append((kf.frame, list(prev[1]), prev[2]))
            else:
                if dyn_item.param_type == "GRAVITY":
                    resolved.append((kf.frame, list(kf.gravity_value), 0.0))
                elif dyn_item.param_type == "WIND":
                    resolved.append((kf.frame, list(kf.wind_direction_value), kf.wind_strength_value))
                else:
                    continue

        if not resolved:
            continue

        # Interpolate at current_frame
        if current_frame <= resolved[0][0]:
            val, extra = resolved[0][1], resolved[0][2]
        elif current_frame >= resolved[-1][0]:
            val, extra = resolved[-1][1], resolved[-1][2]
        else:
            val, extra = resolved[0][1], resolved[0][2]
            for j in range(len(resolved) - 1):
                f0, v0, e0 = resolved[j]
                f1, v1, e1 = resolved[j + 1]
                if f0 <= current_frame <= f1:
                    dt = f1 - f0
                    w = (current_frame - f0) / dt if dt > 0 else 1.0
                    val = [v0[k] * (1 - w) + v1[k] * w for k in range(3)]
                    extra = e0 * (1 - w) + e1 * w
                    break

        if dyn_item.param_type == "GRAVITY":
            gravity = val
        elif dyn_item.param_type == "WIND":
            wind_dir = val
            wind_strength = extra

    return gravity, wind_dir, wind_strength


def _resolve_collider_state(item, current_frame, start_frame):
    """Resolve collider position and radius at the given frame by interpolating keyframes.

    The initial keyframe (index 0) uses the collider's base properties and sits
    at ``start_frame``, the starting frame, whatever frame it is stored at:
    the encoder ships it as the state at simulated time zero
    (``encoder.dyn._keyframe_times``), so an overlay that placed it at its
    stored frame 1 would draw a different motion than the solver runs whenever
    the simulation starts later. Subsequent keyframes override at their own
    frames. Interpolates linearly between keyframes; hold keyframes repeat the
    previous value.

    Returns (position: Vector, radius: float).
    """
    base_pos = Vector(item.position)
    base_radius = item.radius if item.collider_type == "SPHERE" else 0.0

    if len(item.keyframes) <= 1:
        return base_pos, base_radius

    # Build resolved list: (frame, position, radius)
    resolved = []
    for i, kf in enumerate(item.keyframes):
        if i == 0:
            resolved.append((start_frame, base_pos.copy(), base_radius))
        elif kf.use_hold and resolved:
            prev = resolved[-1]
            resolved.append((kf.frame, prev[1].copy(), prev[2]))
        else:
            resolved.append((kf.frame, Vector(kf.position), kf.radius))

    # Before first keyframe
    if current_frame <= resolved[0][0]:
        return resolved[0][1], resolved[0][2]
    # After last keyframe
    if current_frame >= resolved[-1][0]:
        return resolved[-1][1], resolved[-1][2]

    # Find surrounding keyframes and interpolate
    for i in range(len(resolved) - 1):
        f0, p0, r0 = resolved[i]
        f1, p1, r1 = resolved[i + 1]
        if f0 <= current_frame <= f1:
            dt = f1 - f0
            if dt == 0:
                return p1, r1
            w = (current_frame - f0) / dt
            pos = p0.lerp(p1, w)
            r = r0 * (1 - w) + r1 * w
            return pos, r

    return base_pos, base_radius


def _collider_hue_color(index, collider_type, saturation=0.6, value=0.85, alpha=1.0):
    """Generate a distinct color by rotating hue for each collider index.

    Walls start at blue (hue=0.6), spheres start at green (hue=0.33).
    """
    import colorsys
    base_hue = 0.6 if collider_type == "WALL" else 0.33
    hue = (base_hue + index * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
    return (r, g, b, alpha)


def _build_collider_batches(view_distance, items=None):
    """Build GPU batches for invisible collider previews (walls and spheres).

    All sizes are proportional to view_distance so they appear constant on screen.
    *items* are drawn in place of the scene's colliders.
    """
    batches = []
    try:
        state = get_addon_data(bpy.context.scene).state
    except Exception:
        return batches

    scale = view_distance * 0.15
    thickness = scale * 0.006
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")

    current_frame = bpy.context.scene.frame_current
    start_frame = resolve_start_frame(state)
    wall_idx = 0
    sphere_idx = 0

    for item in state.invisible_colliders if items is None else items:
        if not item.show_preview:
            continue
        # Honor the "Active Until (frame)" cutoff: once the timeline has
        # passed it, the encoder drops this collider from the contact set,
        # so the overlay should hide too.
        if (
            item.enable_active_duration
            and current_frame >= item.active_duration
        ):
            continue

        pos, radius = _resolve_collider_state(item, current_frame, start_frame)
        if item.collider_type == "WALL":
            base_r, base_g, base_b, _ = _collider_hue_color(wall_idx, "WALL")
            wall_idx += 1
        else:
            base_r, base_g, base_b, _ = _collider_hue_color(sphere_idx, "SPHERE")
            sphere_idx += 1

        if item.collider_type == "WALL":
            normal = Vector(item.normal)
            if normal.length < 1e-9:
                continue
            normal = normal.normalized()

            # Orthonormal basis on the plane
            tangent, bitangent = _orthonormal_basis(normal)

            # Core grid on the plane (view-scaled)
            grid_size = scale
            grid_steps = 8
            center = np.array(pos, dtype=np.float64)
            u = np.array(tangent, dtype=np.float64)
            v = np.array(bitangent, dtype=np.float64)
            # Per step, a line along the bitangent, then one along the tangent.
            t = (-grid_size
                 + (2 * grid_size * np.arange(grid_steps + 1) / grid_steps))[:, None]
            tris = _segment_tris(
                np.stack([center + u * t - v * grid_size,
                          center - u * grid_size + v * t], axis=1),
                np.stack([center + u * t + v * grid_size,
                          center + u * grid_size + v * t], axis=1),
                thickness,
            )
            if len(tris):
                batch = batch_for_shader(shader, "TRIS", {"pos": tris})
                batches.append((batch, (base_r, base_g, base_b, 0.3)))

            # Expanding dashed square outlines (infinite plane hint)
            n_rings = 4
            dash_count = 24
            # Four edges of the square, each dashed
            signs = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=np.float64)
            corners = u * signs[:, :1] + v * signs[:, 1:]
            steps = np.arange(dash_count)
            t0 = (steps / dash_count)[:, None]
            t1 = ((steps + 0.5) / dash_count)[:, None]
            for ring in range(1, n_rings + 1):
                ring_size = grid_size * (1 + ring * 0.3)
                alpha = 0.25 / (ring * 0.8)
                edge_start = center + corners * ring_size
                edge = np.roll(edge_start, -1, axis=0) - edge_start
                dash_tris = _segment_tris(
                    edge_start[:, None, :] + edge[:, None, :] * t0,
                    edge_start[:, None, :] + edge[:, None, :] * t1,
                    thickness * 0.7,
                )
                if len(dash_tris):
                    batch = batch_for_shader(shader, "TRIS", {"pos": dash_tris})
                    batches.append((batch, (base_r, base_g, base_b, alpha)))

            # Normal arrow (view-scaled)
            arrow_len = scale * 0.8
            shaft_tris, cone_tris = _generate_arrow(
                normal,
                shaft_length=arrow_len,
                shaft_thickness=thickness * 2,
                cone_length=arrow_len * 0.2,
                cone_radius=thickness * 5,
            )
            shaft_tris = [v + pos for v in shaft_tris]
            cone_tris = [v + pos for v in cone_tris]
            arrow_color = (base_r, base_g, base_b, 0.8)
            if shaft_tris:
                batch = batch_for_shader(shader, "TRIS", {"pos": shaft_tris})
                batches.append((batch, arrow_color))
            if cone_tris:
                batch = batch_for_shader(shader, "TRIS", {"pos": cone_tris})
                batches.append((batch, arrow_color))

        elif item.collider_type == "SPHERE":
            segments = 24
            rings = 16

            if item.hemisphere:
                # Hemisphere = lower half-sphere + cylinder extending upward.
                # The solver projects the center Y to vertex Y for vertices
                # above the equator, creating a cylindrical extension.

                # Lower hemisphere wireframe (only bottom half: rings below equator)
                half_rings = rings // 2
                grid = _sphere_grid(
                    radius=radius, segments=segments, rings=half_rings,
                    theta_min=-math.pi / 2, theta_max=0.0,
                )
                hemi_tris = _sphere_wire_lines(grid, segments, half_rings, thickness)
                hemi_tris += np.array(pos, dtype=np.float32)

                # Cylinder extending upward from equator
                cyl_height = scale * 1.5
                center = np.array(pos, dtype=np.float64)
                phi = 2 * math.pi * np.arange(segments) / segments
                circle = center + radius * np.stack(
                    [np.cos(phi), np.sin(phi), np.zeros(segments)], axis=1)
                up = np.array((0.0, 0.0, cyl_height))
                # Vertical lines, then the bottom and top rings
                starts = np.concatenate([circle, circle, circle + up])
                ends = np.concatenate(
                    [circle + up, np.roll(circle, -1, axis=0),
                     np.roll(circle, -1, axis=0) + up])
                cyl_tris = _segment_tris(starts, ends, thickness)

                all_tris = np.concatenate([hemi_tris, cyl_tris])
                if len(all_tris):
                    batch = batch_for_shader(shader, "TRIS", {"pos": all_tris})
                    batches.append((batch, (base_r, base_g, base_b, 0.4)))
            else:
                # Full sphere wireframe
                wire_tris = _generate_sphere_wireframe(
                    radius=radius, thickness=thickness,
                    segments=segments, rings=rings,
                )
                wire_tris += np.array(pos, dtype=np.float32)
                if len(wire_tris):
                    batch = batch_for_shader(shader, "TRIS", {"pos": wire_tris})
                    batches.append((batch, (base_r, base_g, base_b, 0.4)))

            # Normal arrows at 6 cardinal surface points
            # Direction: outward for normal sphere, inward for inverted
            sign = -1.0 if item.invert else 1.0
            arrow_len = scale * 0.4
            arrow_thick = thickness * 1.5
            normal_color = (base_r, base_g, base_b, 0.7)
            cardinal_dirs = [
                Vector((1, 0, 0)), Vector((-1, 0, 0)),
                Vector((0, 1, 0)), Vector((0, -1, 0)),
                Vector((0, 0, -1)),  # bottom always
            ]
            if not item.hemisphere:
                cardinal_dirs.append(Vector((0, 0, 1)))  # top only for full sphere
            for d in cardinal_dirs:
                surface_pt = pos + d * radius
                arrow_dir = d * sign
                shaft_tris, cone_tris = _generate_arrow(
                    arrow_dir,
                    shaft_length=arrow_len,
                    shaft_thickness=arrow_thick,
                    cone_length=arrow_len * 0.25,
                    cone_radius=arrow_thick * 4,
                )
                shaft_tris = [v + surface_pt for v in shaft_tris]
                cone_tris = [v + surface_pt for v in cone_tris]
                if shaft_tris:
                    batch = batch_for_shader(shader, "TRIS", {"pos": shaft_tris})
                    batches.append((batch, normal_color))
                if cone_tris:
                    batch = batch_for_shader(shader, "TRIS", {"pos": cone_tris})
                    batches.append((batch, normal_color))

    return batches
