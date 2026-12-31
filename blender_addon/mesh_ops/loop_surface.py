# File: loop_surface.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The smooth surface of the finished view over cloth made of triangles.
#
# Blender's Subdivision Surface is made for quads. Over triangles its surface
# ripples at the size of the cells: on a fold of 15 mm with cells of 10 mm the
# normals waver by about a degree, which draws teeth along every edge of a
# shadow. The surface of Loop is the one made for triangles and wavers by a
# fifth of that. Blender has none, so it is laid here with nodes: one patch of
# the fourth degree over each triangle, given by 15 control points, each a mean
# of vertices near by. The mesh is divided as the modifier divides it, and each
# new point is put on its patch.
#
# An edge of the cloth, or a crease, is a smooth curve of its own (a cubic
# spline) that only its own vertices shape. A crease between 0 and 1 is in
# between. A corner stays where it is.

import functools

import numpy as np

from ..core.stepped import drain


_TURNS = 1.0        # 2 sin(turn / 2) for a turn of 60 degrees, as ``finished.cut_corners`` has it


def surface_nodes(n, uv=""):
    """:func:`surface_steps` run to its end."""
    return drain(surface_steps(n, uv))


def surface_steps(n, uv=""):
    """Steps that fill the empty group *n* (``finished_ops._Nodes``). Quads are halved
    first, all the same way, so that they make a grid of triangles. The node
    "Level" says how often each edge is halved, in the viewport and in a render.

    *uv*: the UV map that goes with the cloth. Where cells are uneven the surface
    moves points along the cloth, and a pattern that did not move with them would
    ripple. So it is laid on the same surface, cut open where the map is."""
    given = n.socket("INPUT").outputs[0]
    whole = n.out("GeometryNodeTriangulate", [
        ("Mesh", given), ("Quad Method", "Fixed")])
    end = n.socket("OUTPUT")

    def add(*values):
        out = values[0]
        for value in values[1:]:
            out = n.vector("ADD", out, value)
        return out

    def mean(*terms):
        """The sum of ``(factor, vector)``."""
        return add(*(n.scaled(value, factor) for factor, value in terms))

    def mix(share, one, two, kind="VECTOR"):
        """*one* where *share* is 0, *two* where it is 1."""
        node = n.group.nodes.new("ShaderNodeMix")
        node.data_type = kind
        live = {s.name: s for s in node.inputs if s.enabled}
        for name, value in (("Factor", share), ("A", one), ("B", two)):
            if hasattr(value, "is_output"):
                n.group.links.new(value, live[name])
            else:
                live[name].default_value = value
        return next(s for s in node.outputs if s.enabled)

    def on(domain, value, kind="FLOAT_VECTOR"):
        return n.out("GeometryNodeFieldOnDomain", [("Value", value)], data_type=kind, domain=domain)

    def at(domain, index, value, kind="FLOAT_VECTOR"):
        return n.out("GeometryNodeFieldAtIndex", [("Value", value), ("Index", index)], data_type=kind, domain=domain)

    def keep(shape, domain, **values):
        """Work the *values* out once. ``(geometry, {name: value})``."""
        node = n.group.nodes.new("GeometryNodeCaptureAttribute")
        node.domain = domain
        n.group.links.new(shape, node.inputs["Geometry"])
        for name, (kind, value) in values.items():
            node.capture_items.new(kind, name)
            n.group.links.new(value, node.inputs[name])
        return node.outputs["Geometry"], {name: node.outputs[name] for name in values}

    position = n.out("GeometryNodeInputPosition")
    index = n.out("GeometryNodeInputIndex")
    faces = n.out("GeometryNodeInputMeshEdgeNeighbors")

    def patches(shape):
        """The 15 control points of each triangle, on its face. ``(geometry, {name: value})``."""
        # Each edge: how sharp it is, and the two vertices across it, added up. The
        # middle of a face is a third of its corners, that of an edge half its ends.
        sharp = n.out("GeometryNodeSwitch", [("Switch", n.compare(faces, 2, "NOT_EQUAL", "INT")),
                                             ("False", n.named("crease_edge", "FLOAT")), ("True", 1.0)], input_type="FLOAT")
        across = mean((6.0, on("FACE", position)), (-4.0, position))
        shape, edge = keep(shape, "EDGE", Sharp=("FLOAT", sharp), Across=("VECTOR", across))

        yield
        # Each vertex: its place on the surface.
        beside = n.add("GeometryNodeInputMeshVertexNeighbors").outputs["Vertex Count"]
        ring = mean((2.0, on("EDGE", position)), (-1.0, position))
        # Loop's weight of the ring: 1 / (3 / (8 b) + count), with b by its count.
        turn = n.math("ADD", 0.375, n.times(0.25, n.math("COSINE", n.math("DIVIDE", 6.283185307, beside))))
        share = n.math("SUBTRACT", 0.625, n.times(turn, turn))          # count times b
        weight = n.math("DIVIDE", 1.0, n.math("ADD", 1.0, n.math("DIVIDE", 0.375, share)))
        smooth = mix(weight, position, ring)
        yield
        # Along a crease it is that of the curve. *lines*: the sharpness of all its
        # edges, added up. *through*: without that of the sharpest, so that a crease
        # ends smoothly, and a half sharp one is half sharp at its points too.
        lines = n.times(on("EDGE", edge["Sharp"], "FLOAT"), beside)
        squares = n.times(on("EDGE", n.times(edge["Sharp"], edge["Sharp"]), "FLOAT"), beside)
        through = n.math("SUBTRACT", lines, n.math("DIVIDE", squares, n.math("MAXIMUM", lines, 1e-6)))
        along = n.scaled(on("EDGE", n.scaled(position, edge["Sharp"])),
                         n.math("DIVIDE", n.times(2.0, beside), n.math("MAXIMUM", lines, 1e-6)))
        yield
        curve = mean((1.0 / 3.0, along), (1.0 / 3.0, position))
        corner = n.math("MAXIMUM", n.named("crease_vert", "FLOAT"), n.math("MAXIMUM", n.ramp(through, 1.0, 2.0), n.number(
            n.compare(beside, 3, "LESS_THAN", "INT"))))
        place = mix(corner, mix(n.math("MINIMUM", through, 1.0), smooth, curve), position)
        yield
        # What the crease's own curve starts at there, however sharp it is, and the
        # point itself where the crease ends.
        carries_on = n.math("MINIMUM", n.math("DIVIDE", through, n.math("MAXIMUM", n.math("SUBTRACT", lines, through), 1e-6)), 1.0)
        start = mix(carries_on, place, mix(corner, curve, position))
        shape, point = keep(shape, "POINT", Place=("VECTOR", place), Start=("VECTOR", start), Round=("VECTOR", smooth),
                            Soft=("FLOAT", n.times(n.math("SUBTRACT", 1.0, n.math("MINIMUM", through, 1.0)), n.math("SUBTRACT", 1.0, corner))))

        yield
        # Each corner stands for the edge from its vertex to the next. *over*: the
        # vertex across that edge. Over a sharp one it is where the cloth would go
        # on to, so that nothing beyond a crease shapes this side.
        def step(value, by):
            return at("CORNER", n.out("GeometryNodeOffsetCornerInFace", [("Corner Index", index), ("Offset", by)]), value)

        yield
        own = on("POINT", position)
        after, before = step(own, 1), step(own, 2)
        line = n.add("GeometryNodeEdgesOfCorner").outputs["Next Edge Index"]
        hard = at("EDGE", line, edge["Sharp"], "FLOAT")
        both = at("EDGE", line, edge["Across"])
        over = mix(hard, n.vector("SUBTRACT", both, before), n.vector("SUBTRACT", add(own, after), before))
        shape, half = keep(shape, "CORNER", Own=("VECTOR", own), Next=("VECTOR", after), Last=("VECTOR", before),
                           Over=("VECTOR", over), Sides=("VECTOR", both), Hard=("FLOAT", hard), Place=("VECTOR", on("POINT", point["Place"])),
                           Start=("VECTOR", on("POINT", point["Start"])))
        shape, wide = keep(shape, "CORNER", After=("VECTOR", step(half["Over"], 1)), Before=("VECTOR", step(half["Over"], 2)))
        yield
        # The same edge in the face beyond runs the other way.
        pair = [n.out("GeometryNodeCornersOfEdge", [("Edge Index", line), ("Sort Index", k)]) for k in (0, 1)]
        beyond = n.out("FunctionNodeIntegerMath", [(0, n.out("FunctionNodeIntegerMath", [(0, pair[0]), (1, pair[1])], operation="ADD")),
                                                   (1, index)], operation="SUBTRACT")
        # On the edge itself both sides count as they are: how sharp it is comes after.
        sides = half["Sides"]
        def toward(near, far, start, outer):
            """The control point a quarter of the way from *near* to *far*."""
            return (mean((0.5, near), (1.0 / 6.0, far), (0.125, sides), (1.0 / 24.0, outer)),
                    mean((0.25, start), (0.5, near), (0.25, far)))

        first = toward(half["Own"], half["Next"], half["Start"], add(wide["Before"], at("CORNER", beyond, wide["After"])))
        third = toward(half["Next"], half["Own"], step(half["Start"], 1), add(wide["After"], at("CORNER", beyond, wide["Before"])))
        yield
        # Round a vertex with six edges these lie in one plane, and the patches meet without
        # a kink. With four or eight they do not, and on a ridge that is a nick in the light.
        # So they are laid into the plane of them all: the smooth ones, before those of a
        # crease are mixed in.
        shape, soft = keep(shape, "CORNER", First=("VECTOR", first[0]), Third=("VECTOR", third[0]),
                           Edge=("VECTOR", first[1]), Far=("VECTOR", third[1]))
        yield
        centre, much = on("POINT", point["Round"]), on("POINT", point["Soft"], "FLOAT")
        up = n.vector("CROSS_PRODUCT", n.vector("SUBTRACT", soft["First"], centre), n.vector("SUBTRACT", step(soft["Third"], 2), centre))
        shape, plane = keep(shape, "CORNER", Up=("VECTOR", up))
        shape, plane = keep(shape, "POINT", Up=("VECTOR", n.vector("NORMALIZE", on("CORNER", plane["Up"]))))

        def laid(value, by):
            """*value* in the plane of the vertex that is *by* corners on."""
            follow = n.out("GeometryNodeOffsetCornerInFace", [("Corner Index", index), ("Offset", by)])
            up, middle = (at("CORNER", follow, x) for x in (on("POINT", plane["Up"]), centre))
            off = n.add("ShaderNodeVectorMath", [(0, n.vector("SUBTRACT", value, middle)), (1, up)], operation="DOT_PRODUCT").outputs["Value"]
            return n.vector("SUBTRACT", value, n.scaled(up, n.times(off, at("CORNER", follow, much, "FLOAT"))))

        yield
        first = mix(half["Hard"], laid(soft["First"], 0), soft["Edge"])
        third = mix(half["Hard"], laid(soft["Third"], 1), soft["Far"])
        ends = add(half["Own"], half["Next"])
        yield
        middle = mix(half["Hard"], mean((1.0 / 3.0, ends), (1.0 / 6.0, sides)), n.scaled(ends, 0.5))
        inner = mean((5.0 / 12.0, half["Own"]), (0.25, add(half["Next"], half["Last"])), (1.0 / 24.0, add(half["Over"], wide["Before"])))
        parts = {"Place": half["Place"], "First": first, "Middle": middle, "Third": third, "Inner": inner}
        shape, held = keep(shape, "CORNER", **{name: ("VECTOR", value) for name, value in parts.items()})

        yield
        # All 15 on their face, which the new faces inherit, and at each corner how
        # near it is to each of the three, which they divide evenly.
        start = n.out("GeometryNodeCornersOfFace", [("Face Index", index)])
        corners = [start] + [n.out("GeometryNodeOffsetCornerInFace", [("Corner Index", start), ("Offset", k)]) for k in (1, 2)]
        shape, patch = keep(shape, "FACE", **{
            f"{name} {k}": ("VECTOR", at("CORNER", corners[k], held[name])) for name in parts for k in range(3)})
        return shape, patch

    names = ("Place", "First", "Middle", "Third", "Inner")
    shape, patch = yield from patches(whole)
    yield
    if uv:
        on_map = yield from _uv_patches(n, whole, uv, patches, index, position)
        yield
        shape, drawn = keep(shape, "FACE", **on_map)
    turn_of = n.add("GeometryNodeFaceOfCorner").outputs["Index in Face"]
    near = n.out("ShaderNodeCombineXYZ", [(k, n.number(n.compare(turn_of, k, "EQUAL", "INT"))) for k in range(3)])
    shape, spot = keep(shape, "CORNER", Near=("VECTOR", near))

    yield
    level = n.add("GeometryNodeSwitch", [("Switch", n.out("GeometryNodeIsViewport"))], input_type="INT")
    level.name = "Level"            # ``update_look`` sets them
    level = next(s for s in level.outputs if s.enabled)
    fine = n.out("GeometryNodeSubdivideMesh", [("Mesh", shape), ("Level", level)])
    # A point is on the patches of all its faces at once: read one of them.
    pick = n.out("GeometryNodeCornersOfVertex", [("Vertex Index", index)])
    fine, seat = keep(fine, "POINT", Corner=("INT", pick))
    face = n.add("GeometryNodeFaceOfCorner", [("Corner Index", seat["Corner"])]).outputs["Face Index"]
    fine, seat = keep(fine, "POINT", Face=("INT", face), Near=("VECTOR", at("CORNER", seat["Corner"], spot["Near"])))

    def on_patch(near, control):
        """The point of a patch *near* its three corners by so much each."""
        share = list(n.add("ShaderNodeSeparateXYZ", [(0, near)]).outputs)
        square = [n.times(x, x) for x in share]
        terms = []
        for k in range(3):
            yield
            a, b, c = k, (k + 1) % 3, (k + 2) % 3
            factors = (n.times(square[a], square[a]), n.times(4.0, n.times(square[a], n.times(share[a], share[b]))),
                       n.times(6.0, n.times(square[a], square[b])), n.times(4.0, n.times(square[b], n.times(share[a], share[b]))),
                       n.times(12.0, n.times(square[a], n.times(share[b], share[c]))))
            terms += [(factor, control(f"{name} {k}")) for name, factor in zip(names, factors)]
        return mean(*terms)

    place = yield from on_patch(seat["Near"], lambda name: at("FACE", seat["Face"], patch[name]))
    fine = n.out("GeometryNodeSetPosition", [("Geometry", fine), ("Position", place)])
    if uv:
        place = yield from on_patch(spot["Near"], lambda name: drawn[name])
        fine = n.store(fine, uv, place, "FLOAT2", "CORNER")
    yield
    # At a corner of a triangle the new face is a kite. A renderer cuts it along its length,
    # and on a tight ridge that is a nick in the light. It is cut across, which is shorter.
    share = n.add("ShaderNodeSeparateXYZ", [(0, spot["Near"])]).outputs
    tip = n.compare(functools.reduce(lambda a, b: n.math("MAXIMUM", a, b), share), 0.999, "GREATER_THAN")
    kite = n.compare(n.out("GeometryNodeFieldOnDomain", [("Value", n.number(tip))], data_type="FLOAT", domain="CORNER"), 0.1, "GREATER_THAN")
    fine = n.out("GeometryNodeTriangulate", [
        ("Mesh", fine), ("Selection", n.logic("AND", kite, n.compare(level, 1, "GREATER_THAN", "INT"))), ("Quad Method", "Fixed Alternate")])
    done = n.out("GeometryNodeSwitch", [("Switch", n.compare(level, 0, "EQUAL", "INT")), ("False", fine), ("True", given)],
                 input_type="GEOMETRY")
    n.group.links.new(done, end.inputs[0])
    return n.group


def _uv_patches(n, whole, uv, patches, index, position):
    """Steps that give the control points of the map *uv* over each face of the mesh *whole*:
    those of a mesh that lies where the map puts it, cut open where the map is."""
    at = lambda corner, value, kind: n.out("GeometryNodeFieldAtIndex", [("Value", value), ("Index", corner)], data_type=kind,
                                           domain="CORNER")
    follow = lambda corner: n.out("GeometryNodeOffsetCornerInFace", [("Corner Index", corner), ("Offset", 1)])
    place = n.named(uv, "FLOAT_VECTOR")
    vertex = n.out("GeometryNodeVertexOfCorner", [("Corner Index", index)])
    one, two = (n.out("GeometryNodeCornersOfEdge", [("Edge Index", index), ("Sort Index", k)]) for k in (0, 1))
    # The two faces of an edge may run along it the same way or against each other.
    alike = n.compare(at(one, vertex, "INT"), at(two, vertex, "INT"), "EQUAL", "INT")
    ends = [n.out("GeometryNodeSwitch", [("Switch", alike), ("False", a), ("True", b)], input_type="INT")
            for a, b in ((follow(two), two), (two, follow(two)))]
    apart = [n.out("ShaderNodeVectorMath", [(0, at(a, place, "FLOAT_VECTOR")), (1, at(b, place, "FLOAT_VECTOR"))],
                   operation="DISTANCE") for a, b in ((one, ends[0]), (follow(one), ends[1]))]
    cut = n.compare(n.math("MAXIMUM", *apart), 1e-6, "GREATER_THAN")
    flat = n.out("GeometryNodeSplitEdges", [("Mesh", whole), ("Selection", cut)])
    flat = n.out("GeometryNodeSetPosition", [("Geometry", flat), ("Position", place)])
    # A corner of the pattern stays one. Where a seam ends at it, the border of the cloth
    # runs straight on, so the mesh does not say so. Along the border the two ways on,
    # one unit long each, add up to nothing on a straight line, and to 2 sin(turn / 2).
    ends = n.add("GeometryNodeInputMeshEdgeVertices").outputs
    here = [ends["Position 1"], ends["Position 2"]]
    yield
    border = n.compare(n.out("GeometryNodeInputMeshEdgeNeighbors"), 1, "EQUAL", "INT")
    rate = n.math("DIVIDE", n.number(border), n.math("MAXIMUM", n.out(
        "ShaderNodeVectorMath", [(0, here[0]), (1, here[1])], operation="DISTANCE"), 1e-9))
    on_point = lambda value, kind: n.out("GeometryNodeFieldOnDomain", [("Value", value)], data_type=kind, domain="EDGE")
    ways = n.vector("SUBTRACT", on_point(n.scaled(n.vector("ADD", *here), rate), "FLOAT_VECTOR"),
                    n.scaled(position, n.times(2.0, on_point(rate, "FLOAT"))))
    ways = n.scaled(ways, n.add("GeometryNodeInputMeshVertexNeighbors").outputs["Vertex Count"])     # the mean, as a sum
    turns = n.compare(n.add("ShaderNodeVectorMath", [(0, ways)], operation="LENGTH").outputs["Value"], _TURNS, "GREATER_THAN")
    flat = n.store(flat, "crease_vert", n.math("MAXIMUM", n.named("crease_vert", "FLOAT"), n.number(turns)), "FLOAT", "POINT")
    yield
    flat, patch = yield from patches(flat)
    return {name: ("VECTOR", n.out("GeometryNodeSampleIndex", [("Geometry", flat), ("Value", value), ("Index", index)],
                                   data_type="FLOAT_VECTOR", domain="FACE")) for name, value in patch.items()}


def suits(pieces) -> bool:
    """Whether the cloth of *pieces* is smoothed as triangles: most of its faces
    are, and the others are quads. A quad is halved the same way on every frame;
    a face of more corners would not be."""
    three = more = 0
    for obj in pieces:
        corners = np.empty(len(obj.data.polygons), dtype=np.int32)
        obj.data.polygons.foreach_get("loop_total", corners)
        three, more = three + int((corners == 3).sum()), more + int((corners > 3).sum())
        if (corners > 4).any():
            return False
    return three > more


def set_level(group, viewport, render):
    """Halve each edge *viewport* times, and *render* times in a render. 0
    leaves the mesh as it is."""
    from . import finished_ops

    for socket in group.nodes["Level"].inputs:
        if socket.enabled and socket.name in ("True", "False"):
            finished_ops.put(socket, default_value=viewport if socket.name == "True" else render)
