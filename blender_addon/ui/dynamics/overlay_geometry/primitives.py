# File: primitives.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import math

import numpy as np

from mathutils import Vector  # pyright: ignore


def _orthonormal_basis(axis):
    """Return two perpendicular unit vectors spanning the plane normal to *axis*.

    Assumes a pre-normalized unit *axis*. Crosses with the world Z up vector
    unless *axis* is nearly aligned with Z (abs(z) >= 0.9), in which case it
    crosses with X to avoid a degenerate (near-zero) cross product.
    """
    if abs(axis.z) < 0.9:
        perp1 = axis.cross(Vector((0, 0, 1))).normalized()
    else:
        perp1 = axis.cross(Vector((1, 0, 0))).normalized()
    perp2 = axis.cross(perp1).normalized()
    return perp1, perp2


def _line_to_tris(v1, v2, thickness):
    """Convert a line segment into two triangles (a thin quad) for guaranteed thickness."""
    d = (v2 - v1)
    if d.length < 1e-9:
        return []
    d_norm = d.normalized()
    perp, perp2 = _orthonormal_basis(d_norm)
    off1 = perp * thickness
    off2 = perp2 * thickness
    # Two quads (4 faces) for cross-shaped thickness visible from any angle
    tris = []
    for off in (off1, off2):
        p1 = v1 + off
        p2 = v1 - off
        p3 = v2 - off
        p4 = v2 + off
        tris.extend([p1, p2, p3, p1, p3, p4])
    return tris


def _sphere_grid(radius=1.0, segments=16, rings=8,
                 theta_min=-math.pi / 2, theta_max=math.pi / 2):
    """Build a UV-sphere latitude/longitude grid as a list of ring rows.

    Each ring row is a list of *segments* Vectors. Latitude sweeps from
    *theta_min* to *theta_max* over *rings* steps (rings + 1 rows). The default
    range covers the full sphere; a partial range yields a spherical cap, e.g.
    theta_max=0.0 gives the lower hemisphere.
    """
    grid = []
    for i in range(rings + 1):
        theta = theta_min + (theta_max - theta_min) * i / rings
        ring_row = []
        for j in range(segments):
            phi = 2 * math.pi * j / segments
            x = radius * math.cos(theta) * math.cos(phi)
            y = radius * math.cos(theta) * math.sin(phi)
            z = radius * math.sin(theta)
            ring_row.append(Vector((x, y, z)))
        grid.append(ring_row)
    return grid


def _sphere_wire_lines(grid, segments, rings, thickness):
    """Thicken a sphere grid's ring (latitude) and meridian (longitude) lines.

    Returns the ``(M, 3)`` TRIS corners of ``_line_to_tris`` of every line:
    the rings row by row, then the meridians. A sphere is some 800 lines, so
    they are built in one array, which also uploads as one buffer (a list of
    ``Vector`` corners took 7 ms to upload per 48,000).
    """
    points = np.array(grid, dtype=np.float64).reshape(rings + 1, segments, 3)
    meridians = points.transpose(1, 0, 2)
    starts = np.concatenate(
        [points.reshape(-1, 3), meridians[:, :-1].reshape(-1, 3)])
    ends = np.concatenate(
        [np.roll(points, -1, axis=1).reshape(-1, 3),
         meridians[:, 1:].reshape(-1, 3)])
    return _segment_tris(starts, ends, thickness)


def _generate_sphere_wireframe(radius=1.0, thickness=0.005, segments=16, rings=8):
    """Generate the ``(M, 3)`` triangle corners of a wireframe UV sphere (TRIS).

    Lines are thickened as ``_line_to_tris`` does, so thickness is guaranteed
    on all platforms.
    """
    grid = _sphere_grid(radius=radius, segments=segments, rings=rings)
    return _sphere_wire_lines(grid, segments, rings, thickness)


def _generate_sphere_fill(radius=1.0, segments=16, rings=8):
    """Generate vertex list for a filled UV sphere (TRIS primitive)."""
    grid = _sphere_grid(radius=radius, segments=segments, rings=rings)
    tris = []
    for i in range(rings):
        for j in range(segments):
            j_next = (j + 1) % segments
            tris.append(grid[i][j])
            tris.append(grid[i + 1][j])
            tris.append(grid[i + 1][j_next])
            tris.append(grid[i][j])
            tris.append(grid[i + 1][j_next])
            tris.append(grid[i][j_next])
    return tris


def _max_towards_selected(vertices, direction, eps=1e-3):
    """Return the vertices furthest towards a direction.

    Normalizes *direction*, projects every row of the ``(N, 3)`` *vertices*
    onto it, and keeps the rows whose projection is within *eps* of the
    maximum, in order. Returns no rows when there are no vertices or
    *direction* is degenerate.
    """
    positions = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if not len(positions) or direction.length < 1e-6:
        return positions[:0]
    projections = positions @ np.array(direction.normalized())
    return positions[projections > projections.max() - eps]


def _max_towards_centroid(vertices, direction, eps=1e-3):
    """Compute centroid of vertices furthest towards a direction."""
    if not len(vertices):
        return Vector((0.0, 0.0, 0.0))
    if direction.length < 1e-6:
        return _centroid(vertices)
    return _centroid(_max_towards_selected(vertices, direction, eps=eps))


def _generate_arrow(direction, shaft_length=1.2, shaft_thickness=0.01,
                     cone_length=0.15, cone_radius=0.06):
    """Generate shaft (TRIS) and cone (TRIS) vertices for a directional arrow."""
    d = direction.normalized()
    origin = Vector((0, 0, 0))
    tip = d * shaft_length
    shaft_tris = _line_to_tris(origin, tip, shaft_thickness)

    # Perpendicular vectors for cone base
    perp1, perp2 = _orthonormal_basis(d)

    apex = d * (shaft_length + cone_length)
    cone_segments = 8
    cone_tris = []
    base_points = []
    for i in range(cone_segments):
        angle = 2 * math.pi * i / cone_segments
        offset = perp1 * (cone_radius * math.cos(angle)) + perp2 * (
            cone_radius * math.sin(angle)
        )
        base_points.append(tip + offset)
    for i in range(cone_segments):
        cone_tris.append(apex)
        cone_tris.append(base_points[i])
        cone_tris.append(base_points[(i + 1) % cone_segments])
    return shaft_tris, cone_tris


def _generate_circle(center, axis, radius, segments=32, thickness=0.005):
    """Generate a 3D circle perpendicular to axis as triangle-based lines."""
    axis_n = axis.normalized()
    perp1, perp2 = _orthonormal_basis(axis_n)

    points = []
    for i in range(segments):
        angle = 2 * math.pi * i / segments
        p = center + perp1 * (radius * math.cos(angle)) + perp2 * (radius * math.sin(angle))
        points.append(p)

    tris = []
    for i in range(segments):
        tris.extend(_line_to_tris(points[i], points[(i + 1) % segments], thickness))
    return tris


def _generate_rotation_arc(center, axis, radius, angular_velocity, thickness=0.008):
    """Generate an arc with arrow head showing rotation direction."""
    axis_n = axis.normalized()
    perp1, perp2 = _orthonormal_basis(axis_n)

    arc_angle = math.radians(270)
    sign = 1 if angular_velocity >= 0 else -1

    segments = 24
    points = []
    for i in range(segments + 1):
        t = sign * arc_angle * i / segments
        p = center + perp1 * (radius * math.cos(t)) + perp2 * (radius * math.sin(t))
        points.append(p)

    tris = []
    for i in range(len(points) - 1):
        tris.extend(_line_to_tris(points[i], points[i + 1], thickness))

    # Arrow cone at the end of the arc
    if len(points) >= 2:
        tangent = (points[-1] - points[-2]).normalized()
        cone_length = radius * 0.15
        cone_radius = radius * 0.06
        apex = points[-1] + tangent * cone_length
        cp1, cp2 = _orthonormal_basis(tangent)
        base_points = []
        for i in range(8):
            angle = 2 * math.pi * i / 8
            offset = cp1 * (cone_radius * math.cos(angle)) + cp2 * (cone_radius * math.sin(angle))
            base_points.append(points[-1] + offset)
        for i in range(8):
            tris.append(apex)
            tris.append(base_points[i])
            tris.append(base_points[(i + 1) % 8])

    return tris


def _generate_vertex_arrow(start, end, thickness=0.003):
    """Generate a small directional arrow from start to end."""
    diff = end - start
    length = diff.length
    if length < 1e-6:
        return []

    direction = diff.normalized()
    cone_length = thickness * 5
    cone_radius = thickness * 3
    shaft_end = end - direction * cone_length
    tris = _line_to_tris(start, shaft_end, thickness)
    cp1, cp2 = _orthonormal_basis(direction)
    base_center = end - direction * cone_length
    base_points = []
    for i in range(6):
        angle = 2 * math.pi * i / 6
        offset = cp1 * (cone_radius * math.cos(angle)) + cp2 * (cone_radius * math.sin(angle))
        base_points.append(base_center + offset)
    for i in range(6):
        tris.append(end)
        tris.append(base_points[i])
        tris.append(base_points[(i + 1) % 6])

    return tris


def _local_positions(mesh):
    """``(N, 3)`` object-local vertex positions of *mesh*."""
    flat = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", flat)
    return flat.reshape(-1, 3)


def _world_positions(matrix_world, local):
    """``matrix_world @ p`` for every row of *local*, bit for bit as mathutils
    computes it: single precision products summed in double."""
    m = np.array(matrix_world, dtype=np.float32)
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    return np.stack(
        [
            (x * m[r, 0]).astype(np.float64) + (y * m[r, 1]) + (z * m[r, 2])
            + np.float64(m[r, 3])
            for r in range(3)
        ],
        axis=1,
    ).astype(np.float32)


def _world_positions_of(matrices, counts, local):
    """:func:`_world_positions` of the rows of *local*, the first
    ``counts[0]`` of them by ``matrices[0]`` and so on, in one product."""
    m = np.array(matrices, dtype=np.float32)
    x, y, z = local[:, 0], local[:, 1], local[:, 2]

    def of(r, c):
        # One coefficient a row at a time: a whole matrix a row is five times
        # the memory of the rows, and slower to read.
        return np.repeat(m[:, r, c], counts)

    return np.stack(
        [
            (x * of(r, 0)).astype(np.float64) + (y * of(r, 1)) + (z * of(r, 2))
            + of(r, 3)
            for r in range(3)
        ],
        axis=1,
    ).astype(np.float32)


def _centroid(points):
    """Mean of the ``(N, 3)`` *points* as a ``Vector``."""
    return Vector(points.mean(axis=0, dtype=np.float64).tolist())


def _mean_distance(points, center, axis=None):
    """Mean distance of the ``(N, 3)`` *points* from *center*, or from the
    line through *center* along the unit vector *axis*."""
    offsets = points.astype(np.float64) - np.array(center)
    if axis is not None:
        along = np.array(axis, dtype=np.float64)
        offsets -= np.outer(offsets @ along, along)
    return float(np.linalg.norm(offsets, axis=1).mean())


def _unit_rows(rows):
    """Each row of the ``(N, 3)`` *rows* scaled to unit length, a zero row
    left as it is."""
    length = np.linalg.norm(rows, axis=1, keepdims=True)
    return rows / np.where(length > 0.0, length, 1.0)


def _orthonormal_bases(axes):
    """``_orthonormal_basis`` of every row of the unit vectors *axes*."""
    x, y, z = axes[:, 0], axes[:, 1], axes[:, 2]
    zero = np.zeros_like(x)
    steep = np.abs(z) >= 0.9
    # axis x (0, 0, 1), or axis x (1, 0, 0) for an axis close to Z.
    perp1 = np.empty_like(axes)
    perp1[:, 0] = np.where(steep, zero, y)
    perp1[:, 1] = np.where(steep, z, -x)
    perp1[:, 2] = np.where(steep, -y, zero)
    perp1 = _unit_rows(perp1)
    perp2 = np.empty_like(axes)
    perp2[:, 0] = y * perp1[:, 2] - z * perp1[:, 1]
    perp2[:, 1] = z * perp1[:, 0] - x * perp1[:, 2]
    perp2[:, 2] = x * perp1[:, 1] - y * perp1[:, 0]
    return perp1, _unit_rows(perp2)


def _write_line_tris(out, starts, ends, thickness):
    """Write ``_line_to_tris`` of every line into the ``(N, 12, 3)`` *out*
    and return which lines have a length (it draws no other)."""
    diff = ends - starts
    drawn = np.linalg.norm(diff, axis=1) >= 1e-9
    perp1, perp2 = _orthonormal_bases(_unit_rows(diff))
    for first, perp in zip((0, 6), (perp1, perp2)):
        off = perp * thickness[:, None]
        for base, row, sign in ((starts, 0, 1), (starts, 1, -1),
                                (ends, 2, -1), (ends, 5, 1)):
            np.add(base, off * sign, out=out[:, first + row],
                   casting="same_kind")
        out[:, first + 3] = out[:, first]
        out[:, first + 4] = out[:, first + 2]
    return drawn


def _lines_to_tris(starts, ends, thickness):
    """``_line_to_tris`` of every line from a row of *starts* to the same row
    of *ends*: ``(N, 12, 3)`` corners, one row per line, and which lines have
    a length (``_line_to_tris`` draws no other). *thickness* is one number or
    one per line."""
    starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
    ends = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
    thickness = np.broadcast_to(
        np.asarray(thickness, dtype=np.float64), (len(starts),))
    out = np.empty((len(starts), 12, 3), dtype=np.float32)
    return out, _write_line_tris(out, starts, ends, thickness)


def _segment_tris(starts, ends, thickness):
    """The ``(M, 3)`` corners of ``_line_to_tris`` of every line from a row of
    *starts* to the same row of *ends*, line by line."""
    tris, has_length = _lines_to_tris(starts, ends, thickness)
    return (tris if has_length.all() else tris[has_length]).reshape(-1, 3)


def _arrows(starts, ends, shaft_end, thickness, radius, direction):
    """A shaft from *starts* to *shaft_end* and six head triangles from
    *ends* to a ring of *radius* around *shaft_end*, arrow by arrow in one
    ``(M, 3)`` array."""
    thickness = np.broadcast_to(thickness, (len(starts),))
    tris = np.empty((len(starts), 30, 3), dtype=np.float32)
    has_shaft = _write_line_tris(tris[:, :12], starts, shaft_end, thickness)
    cp1, cp2 = _orthonormal_bases(direction)
    for i in range(6):
        corner = (
            shaft_end
            + cp1 * (radius * math.cos(2 * math.pi * i / 6))[:, None]
            + cp2 * (radius * math.sin(2 * math.pi * i / 6))[:, None])
        tris[:, 12 + 3 * i] = ends
        tris[:, 12 + 3 * i + 1] = corner
        tris[:, 12 + 3 * ((i - 1) % 6) + 2] = corner
    if has_shaft.all():
        return tris.reshape(-1, 3)
    keep = np.ones(tris.shape[:2], dtype=bool)
    keep[:, :12] = has_shaft[:, None]
    return tris[keep]


def _vertex_arrows(starts, ends, thickness):
    """``_generate_vertex_arrow`` from every row of *starts* to the same row
    of *ends*, arrow by arrow in one ``(M, 3)`` array. *thickness* is one
    number or one per arrow."""
    starts = np.asarray(starts, dtype=np.float64).reshape(-1, 3)
    ends = np.asarray(ends, dtype=np.float64).reshape(-1, 3)
    thickness = np.broadcast_to(
        np.asarray(thickness, dtype=np.float64), (len(starts),))
    diff = ends - starts
    drawn = np.linalg.norm(diff, axis=1) >= 1e-6
    starts, ends, diff, thickness = (
        starts[drawn], ends[drawn], diff[drawn], thickness[drawn])
    direction = _unit_rows(diff)
    shaft_end = ends - direction * (thickness * 5)[:, None]
    return _arrows(starts, ends, shaft_end, thickness, thickness * 3, direction)


def _compute_pca_axes(vertices):
    """Compute PCA eigenvectors from vertex positions, a sequence of
    ``Vector`` or an ``(N, 3)`` array.

    Returns (centroid, eigenvectors) where eigenvectors columns are
    PC1 (major), PC2 (middle), PC3 (minor) in descending eigenvalue order.
    Returns None if fewer than 2 vertices.
    """
    if len(vertices) < 2:
        return None
    coords = np.array(vertices, dtype=np.float64)
    centroid_np = coords.mean(axis=0)
    centered = coords - centroid_np
    cov = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]
    # Canonicalize each eigenvector's sign so a signed angular speed has a
    # well-defined handedness that matches the solver's resolve_principal_axis:
    # the component of largest magnitude is made positive.
    for k in range(eigenvectors.shape[1]):
        col = eigenvectors[:, k]
        j = int(np.argmax(np.abs(col)))
        if col[j] < 0:
            eigenvectors[:, k] = -col
    centroid_vec = Vector((float(centroid_np[0]), float(centroid_np[1]), float(centroid_np[2])))
    return centroid_vec, eigenvectors
