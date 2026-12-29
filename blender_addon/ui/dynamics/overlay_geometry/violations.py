# File: violations.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import gpu  # pyright: ignore

from mathutils import Vector  # pyright: ignore

from ....core.transform import _to_blender

from .primitives import _line_to_tris


def _build_violation_batches(scene, depsgraph, violations):
    """Build GPU batches to highlight validation violations.

    Returns ``(batches, labels)``: a list of
    ``(gpu_batch, primitive_type, color)`` tuples and a list of label
    dicts. Both are empty when ``violations`` is empty. Callers unpack
    the pair, so the empty case must return a 2-tuple too.
    """
    from gpu_extras.batch import batch_for_shader

    batches = []
    if not violations:
        return batches, []

    # POINTS batches must use POINT_UNIFORM_COLOR so the shader writes
    # gl_PointSize: Metal (Blender 5.x macOS) has no fixed-function
    # point size and gpu.state.point_size_set is a no-op.
    tri_shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    point_shader = gpu.shader.from_builtin("POINT_UNIFORM_COLOR")

    # Alpha is a flat 0.5 (50-50 blend) so the highlight tints the
    # offending geometry without obscuring the mesh underneath.
    COLORS = {
        "self_intersection": (1.0, 0.1, 0.1, 0.5),
        "contact_offset": (1.0, 0.5, 0.0, 0.5),
        "wall": (1.0, 0.1, 0.1, 0.5),
        "sphere": (0.8, 0.1, 1.0, 0.5),
        "runtime_intersection": (1.0, 0.05, 0.05, 0.5),
        # Not a violation: what Allow Existing Intersections exempted. A
        # cool color and a lighter tint, so it reads as information about a
        # scene that builds rather than as a refusal.
        "existing_intersection": (0.1, 0.8, 1.0, 0.35),
        # What Check Start Pose found, before anything is sent.
        "start_crossing": (1.0, 0.1, 0.1, 0.6),
        "start_too_close": (1.0, 0.5, 0.0, 0.6),
        "start_off_pattern": (0.7, 0.3, 1.0, 0.6),
        "start_over_strain": (1.0, 0.9, 0.0, 0.6),
        "start_squeezed": (0.1, 0.9, 0.4, 0.6),
        "start_blocked": (1.0, 0.2, 0.6, 0.6),
        "start_refused": (1.0, 0.1, 0.4, 0.6),
        "start_in_the_way": (0.4, 0.7, 1.0, 0.45),
    }
    LABELS = {
        "self_intersection": "Self-Intersections",
        "contact_offset": "Contact-Offset Violations",
        "wall": "Wall Violations",
        "sphere": "Sphere Violations",
        "runtime_intersection": "Runtime Intersection(s)",
        "existing_intersection": "Existing Intersections Allowed",
        "start_crossing": "Crossing",
        "start_too_close": "Too Close",
        "start_off_pattern": "Off Pattern",
        "start_over_strain": "Over Strain Limit",
        "start_squeezed": "Squeezed",
        "start_blocked": "Blocked Stitches",
        "start_refused": "Refused",
        "start_in_the_way": "In a Stitch's Way",
    }
    EDGE_THICKNESS = 0.006

    def _solver_to_blender(pos):
        """Convert solver Y-up position to Blender Z-up."""
        return Vector(_to_blender(pos))

    labels = []

    for violation in violations:
        vtype = violation.get("type", "")
        color = COLORS.get(vtype, (1.0, 0.0, 0.0, 0.5))
        label_text = LABELS.get(vtype, "Violation")
        count = violation.get("count", 0)

        if vtype in ("wall", "sphere"):
            points = []
            for entry in violation.get("vertices", []):
                pos = entry.get("pos")
                if pos:
                    points.append(_solver_to_blender(pos))
            if points:
                batch = batch_for_shader(point_shader, "POINTS", {"pos": points})
                batches.append((batch, "POINTS", color))
                c = points[0]
                labels.append({
                    "pos_3d": c + Vector((0, 0, 0.05)),
                    "text": f"{count} {label_text}",
                    "color": color[:3] + (1.0,),
                })

        elif vtype == "contact_offset":
            tri_verts = []
            centers = []
            for pair in violation.get("pairs", []):
                for key in ("ei", "ej"):
                    etype = pair.get(f"{key}_type", "")
                    pos_list = pair.get(f"{key}_pos", [])
                    if not pos_list:
                        continue
                    bverts = [_solver_to_blender(p) for p in pos_list]
                    if etype == "triangle" and len(bverts) >= 3:
                        tri_verts.extend([bverts[0], bverts[1], bverts[2]])
                        if not centers:
                            centers.append((bverts[0] + bverts[1] + bverts[2]) / 3.0)
                    elif etype == "edge" and len(bverts) >= 2:
                        tri_verts.extend(_line_to_tris(bverts[0], bverts[1], EDGE_THICKNESS))
                        if not centers:
                            centers.append((bverts[0] + bverts[1]) / 2.0)
            if tri_verts:
                batch = batch_for_shader(tri_shader, "TRIS", {"pos": tri_verts})
                batches.append((batch, "TRIS", color))
                if centers:
                    labels.append({
                        "pos_3d": centers[0] + Vector((0, 0, 0.05)),
                        "text": f"{count} {label_text}",
                        "color": color[:3] + (1.0,),
                    })

        elif vtype.startswith("start_"):
            # Triangles, or a rod segment's two ends, already in Blender space.
            tris = []
            for row in violation.get("tris", []):
                corners = [Vector(corner) for corner in row]
                if len(corners) == 2:
                    ribbon = _line_to_tris(corners[0], corners[1], EDGE_THICKNESS)
                    tris.extend(ribbon[k:k + 3] for k in range(0, len(ribbon), 3))
                else:
                    tris.append(corners)
            if tris:
                batch = batch_for_shader(tri_shader, "TRIS",
                                         {"pos": [c for tri in tris for c in tri]})
                batches.append((batch, "TRIS", color))
                labels.append({
                    "pos_3d": (tris[0][0] + tris[0][1] + tris[0][2]) / 3.0 + Vector((0, 0, 0.05)),
                    "text": f"{count} {label_text}",
                    "color": color[:3] + (1.0,),
                    # The kinds often share a spot: one line each, in pixels.
                    "raise": 34 * sum(1 for label in labels if "raise" in label),
                })

        elif vtype == "self_intersection":
            tri_verts = []
            centers = []
            for tri_pair in violation.get("tris", []):
                for tri_pos in tri_pair:
                    if len(tri_pos) >= 3:
                        bv = [_solver_to_blender(p) for p in tri_pos]
                        tri_verts.extend([bv[0], bv[1], bv[2]])
                        if not centers:
                            centers.append((bv[0] + bv[1] + bv[2]) / 3.0)
            if tri_verts:
                batch = batch_for_shader(tri_shader, "TRIS", {"pos": tri_verts})
                batches.append((batch, "TRIS", color))
                if centers:
                    labels.append({
                        "pos_3d": centers[0] + Vector((0, 0, 0.05)),
                        "text": f"{count} {label_text}",
                        "color": color[:3] + (1.0,),
                    })

        elif vtype == "existing_intersection":
            # Each pair is two elements, each a list of positions: three for a
            # triangle, two for a rod edge.
            tri_verts = []
            centers = []
            for pair in violation.get("pairs", []):
                for key in ("a", "b"):
                    pos_list = pair.get(key, [])
                    bv = [_solver_to_blender(p) for p in pos_list]
                    if len(bv) >= 3:
                        tri_verts.extend([bv[0], bv[1], bv[2]])
                        if not centers:
                            centers.append((bv[0] + bv[1] + bv[2]) / 3.0)
                    elif len(bv) == 2:
                        tri_verts.extend(_line_to_tris(bv[0], bv[1], EDGE_THICKNESS))
                        if not centers:
                            centers.append((bv[0] + bv[1]) / 2.0)
            if tri_verts:
                batch = batch_for_shader(tri_shader, "TRIS", {"pos": tri_verts})
                batches.append((batch, "TRIS", color))
                if centers:
                    labels.append({
                        "pos_3d": centers[0] + Vector((0, 0, 0.05)),
                        "text": f"{count} {label_text}",
                        "color": color[:3] + (1.0,),
                    })

        elif vtype == "runtime_intersection":
            tri_verts = []
            centers = []
            for entry in violation.get("entries", []):
                itype = entry.get("itype", "")
                pos0 = entry.get("positions0", [])
                pos1 = entry.get("positions1", [])
                if itype in ("face_edge", "collision_mesh", "collision_edge"):
                    # pos0 = face (3 verts), pos1 = edge (2 verts). The three
                    # differ in which side is the collider's, not in layout.
                    if len(pos0) >= 3:
                        bv = [_solver_to_blender(p) for p in pos0]
                        tri_verts.extend([bv[0], bv[1], bv[2]])
                        if not centers:
                            centers.append((bv[0] + bv[1] + bv[2]) / 3.0)
                    if len(pos1) >= 2:
                        bv = [_solver_to_blender(p) for p in pos1]
                        tri_verts.extend(_line_to_tris(bv[0], bv[1], EDGE_THICKNESS))
                elif itype == "edge_edge":
                    # pos0 = edge0 (2 verts), pos1 = edge1 (2 verts)
                    for edge_pos in (pos0, pos1):
                        if len(edge_pos) >= 2:
                            bv = [_solver_to_blender(p) for p in edge_pos]
                            tri_verts.extend(_line_to_tris(bv[0], bv[1], EDGE_THICKNESS))
                            if not centers:
                                centers.append((bv[0] + bv[1]) / 2.0)
            if tri_verts:
                batch = batch_for_shader(tri_shader, "TRIS", {"pos": tri_verts})
                batches.append((batch, "TRIS", color))
                if centers:
                    labels.append({
                        "pos_3d": centers[0] + Vector((0, 0, 0.05)),
                        "text": f"{count} {label_text}",
                        "color": color[:3] + (1.0,),
                    })

    return batches, labels
