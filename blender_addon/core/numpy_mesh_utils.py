# File: numpy_mesh_utils.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import numpy as np


def mesh_vertex_positions(mesh):
    """The mesh's local vertex positions as an ``(N, 3)`` ``float32`` array.

    Blender stores them as 32-bit floats, so the values are copied as they
    are. A mesh with no vertices gives an empty array of shape ``(0,)``, the
    shape the encoder has always shipped for one.
    """
    n = len(mesh.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(n, 3) if n else co


def points_through(co, matrix):
    """Each point of the float32 ``(N, 3)`` array *co* through the 4x4
    *matrix*, as ``matrix @ Vector`` computes it (products in single
    precision, summed in double, rounded once). The result is ``(3, N)``, one
    contiguous row per axis."""
    co = co.reshape(-1, 3)  # a mesh of no vertices reads as a flat array
    matrix = np.array(matrix, dtype=np.float32)
    world = np.empty((3, len(co)), dtype=np.float32)
    for row in range(3):
        total = (co[:, 0] * matrix[row, 0]).astype(np.float64)
        total += co[:, 1] * matrix[row, 1]
        total += co[:, 2] * matrix[row, 2]
        total += float(matrix[row, 3])
        world[row] = total
    return world


def _int_layer(mesh, name, collection, prop, width=1):
    """A topology array of *mesh* as ``int32``, ``width`` values per element
    of *collection*.

    Read from the attribute layer *name*, which is copied as one block; the
    element collection hands the same values out one element at a time. In
    Edit Mode Blender exposes no attribute layers, and the collection holds
    the mesh as it was on entering it.
    """
    out = np.empty(len(collection) * width, dtype=np.int32)
    layer = mesh.attributes.get(name)
    if layer is None:
        collection.foreach_get(prop, out)
    else:
        layer.data.foreach_get("value", out)
    return out


def loop_vertex_indices(mesh):
    """The vertex of every face corner (``mesh.loops[i].vertex_index``)."""
    return _int_layer(mesh, ".corner_vert", mesh.loops, "vertex_index")


def loop_edge_indices(mesh):
    """The edge of every face corner (``mesh.loops[i].edge_index``)."""
    return _int_layer(mesh, ".corner_edge", mesh.loops, "edge_index")


def edge_vertex_indices(mesh):
    """The two vertices of every edge, as an ``(E, 2)`` array."""
    return _int_layer(mesh, ".edge_verts", mesh.edges, "vertices", 2).reshape(-1, 2)


def loop_triangle_indices(mesh):
    """Triangle vertex indices from Blender's loop-triangle tessellation.

    Returns an ``(M, 3)`` ``uint32`` array of mesh-vertex indices: exactly
    the triangulation Blender renders in the viewport
    (``mesh.loop_triangles``). This is the single source of truth for how a
    polygon mesh, including quads and N-gons, is split into triangles for
    the solver, so the geometry the artist sees matches the geometry the
    solver runs on.

    Blender's tessellation is used instead of a naive fan-from-first-vertex
    split because a fan diverges from the viewport on concave or non-planar
    N-gons (it can emit overlapping or back-facing triangles). The triangle
    indices reference the original ``mesh.vertices`` order, so pins, vertex
    groups, and per-vertex caches stay aligned with the buffer the encoder
    ships.

    Cloth that starts from a solved frame keeps the triangles it was solved
    with (:data:`SPLIT`).
    """
    mesh.calc_loop_triangles()
    if SPLIT in mesh.attributes:
        return loop_vertex_indices(mesh)[loop_triangle_loops(mesh)].astype(np.uint32)
    n = len(mesh.loop_triangles)
    tri = np.empty(n * 3, dtype=np.uint32)
    mesh.loop_triangles.foreach_get("vertices", tri)
    return tri.reshape(n, 3)


# A face attribute: whether a quad is split along its second diagonal, whatever
# its shape is now. Blender takes the other diagonal once a quad folds past a
# right angle. The mesh would then be solved with other triangles than before.
SPLIT = ".ppf_first_split"


def loop_triangle_loops(mesh):
    """The face corners of the triangles of :func:`loop_triangle_indices`, an
    ``(M, 3)`` array."""
    mesh.calc_loop_triangles()
    n = len(mesh.loop_triangles)
    loops = np.empty(3 * n, dtype=np.uint32)
    mesh.loop_triangles.foreach_get("loops", loops)
    loops = loops.reshape(n, 3)
    if SPLIT in mesh.attributes:
        rows, first = _quad_rows(mesh)
        second = np.empty(len(mesh.polygons), dtype=bool)
        mesh.attributes[SPLIT].data.foreach_get("value", second)
        second = second[_loop_triangle_faces(mesh)[rows]][:, None]
        loops[rows] = first + np.where(second, [[0, 1, 3]], [[0, 1, 2]])
        loops[rows + 1] = first + np.where(second, [[1, 2, 3]], [[0, 2, 3]])
    return loops


def quads_split_second(mesh):
    """Whether Blender splits each face, a quad, along its second diagonal now."""
    mesh.calc_loop_triangles()
    rows, first = _quad_rows(mesh)
    loops = np.empty(3 * len(mesh.loop_triangles), dtype=np.uint32)
    mesh.loop_triangles.foreach_get("loops", loops)
    out = np.zeros(len(mesh.polygons), dtype=bool)
    out[_loop_triangle_faces(mesh)[rows]] = loops.reshape(-1, 3)[rows, 2] == first[:, 0] + 3
    return out


def _loop_triangle_faces(mesh):
    face = np.empty(len(mesh.loop_triangles), dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", face)
    return face


def _quad_rows(mesh):
    """The first triangle of every quad, and the quad's first corner ``(Q, 1)``."""
    start, total = (np.empty(len(mesh.polygons), dtype=np.int32) for _ in range(2))
    mesh.polygons.foreach_get("loop_start", start)
    mesh.polygons.foreach_get("loop_total", total)
    face = _loop_triangle_faces(mesh)
    rows = np.flatnonzero((total[face] == 4) & np.r_[True, face[1:] != face[:-1]])
    return rows, start[face[rows]][:, None]


# How far each edge has folded for good in the solves before this start, in
# degrees: an edge attribute, and a face attribute for the diagonal that splits
# a quad. The first number is for the next solve, the second is what the solve
# it was read from had been given. The custom property names both.
SOLVED_FOLDS, SOLVED_DIAGONALS = ".ppf_solved_folds", ".ppf_solved_diagonals"
FOLDS_NAME = "ppf_solved_folds"


def _fold_places(mesh, edges):
    """``(edge, face)`` of each vertex pair of *edges*: the mesh edge it is, or
    else the quad it splits. -1 where it is not one."""
    n = len(mesh.vertices)

    def key(pairs):
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        return pairs.min(axis=1) * n + pairs.max(axis=1)

    def find(among, wanted):
        if not len(among):
            return np.full(len(wanted), -1, dtype=np.int64)
        order = np.argsort(among, kind="stable")
        at = order[np.minimum(np.searchsorted(among, wanted, sorter=order), len(among) - 1)]
        return np.where(among[at] == wanted, at, -1)

    pairs = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", pairs)
    wanted = key(edges)
    edge = find(key(pairs), wanted)
    rows, first = _quad_rows(mesh)
    corner = loop_vertex_indices(mesh)[first + np.arange(4)]
    quad = np.tile(_loop_triangle_faces(mesh)[rows], 2)
    split = find(key(np.concatenate([corner[:, [0, 2]], corner[:, [1, 3]]])), wanted)
    return edge, np.where((edge < 0) & (split >= 0), quad[split] if len(quad) else -1, -1)


def solved_folds(mesh, edges):
    """``(K, 2)`` degrees of the vertex pairs *edges*: :data:`SOLVED_FOLDS`."""
    out = np.zeros((len(edges), 2), dtype=np.float32)
    if SOLVED_FOLDS not in mesh.attributes:
        return out
    for name, place in zip((SOLVED_FOLDS, SOLVED_DIAGONALS), _fold_places(mesh, edges)):
        data = mesh.attributes[name].data
        values = np.empty(2 * len(data), dtype=np.float32)
        data.foreach_get("vector", values)
        out[place >= 0] = values.reshape(-1, 2)[place[place >= 0]]
    return out


def write_solved_folds(mesh, edges, folds) -> None:
    """Keep *folds* ``(K, 2)`` of the vertex pairs *edges* on *mesh*."""
    places = _fold_places(mesh, edges)
    for name, domain, place in zip((SOLVED_FOLDS, SOLVED_DIAGONALS), ("EDGE", "FACE"), places):
        if name not in mesh.attributes:
            mesh.attributes.new(name, "FLOAT2", domain)
        data = mesh.attributes[name].data
        values = np.zeros((len(data), 2), dtype=np.float32)
        values[place[place >= 0]] = folds[place >= 0]
        data.foreach_set("vector", values.ravel())


def clear_solved_folds(mesh) -> None:
    for name in (SOLVED_FOLDS, SOLVED_DIAGONALS):
        if name in mesh.attributes:
            mesh.attributes.remove(mesh.attributes[name])
    if FOLDS_NAME in mesh:
        del mesh[FOLDS_NAME]


def folds_names(mesh) -> tuple:
    """The names of the folds *mesh* gives the next solve, and of those the
    solve they were read from had been given. "" is none."""
    now, _, before = mesh.get(FOLDS_NAME, "").partition(" ")
    return now, before


def loop_triangulate_mesh(mesh, uv_map=""):
    """Blender loop-triangle tessellation plus aligned per-triangle UVs.

    Returns ``(tri, uv)`` where:
      * ``tri`` is the ``(M, 3)`` ``uint32`` array from
        :func:`loop_triangle_indices`.
      * ``uv`` is an ``(M, 3, 2)`` ``float32`` array of per-corner UVs taken
        from the UV layer *uv_map* (empty: the active one) through each loop
        triangle's loop indices, or ``[]`` when the mesh has no such layer. Row ``i`` of ``uv``
        corresponds to row ``i`` of ``tri``, so the UV payload lines up with
        the face payload one entry per triangle (the decoder asserts
        ``len(uv) == len(face)``).
    """
    tri = loop_triangle_indices(mesh)

    uv_layer = mesh.uv_layers.get(uv_map) if uv_map else mesh.uv_layers.active
    if uv_layer is None or len(uv_layer.data) == 0:
        return tri, []

    # ``loops`` are 32-bit RNA indices, same width as the ``vertices`` read
    # above; using uint32 keeps the foreach_get fast path and the dtype
    # consistent. They are non-negative loop indices, safe as array indices.
    loops = loop_triangle_loops(mesh)

    n_loops = len(uv_layer.data)
    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uv_flat)
    uv = uv_flat.reshape(n_loops, 2)[loops]

    return tri, np.ascontiguousarray(uv, dtype=np.float32)


def unique_pairs(pairs, **asked):
    """``np.unique(pairs, axis=0, **asked)`` of pairs ``(N, 2)`` of vertex numbers.

    As one number for each pair they take a fifteenth of the time to sort. Rows
    are also compared under the interpreter's lock, which stops the window even
    for the work of another thread."""
    pairs = np.asarray(pairs)
    size = int(pairs.max(initial=0)) + 1
    found = np.unique(pairs[:, 0].astype(np.int64) * size + pairs[:, 1], **asked)
    keys, rest = (found[0], found[1:]) if isinstance(found, tuple) else (found, ())
    each = np.stack([keys // size, keys % size], axis=1).astype(pairs.dtype)
    return (each, *rest) if rest else each
