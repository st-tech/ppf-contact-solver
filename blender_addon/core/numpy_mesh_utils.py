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
    """
    mesh.calc_loop_triangles()
    n = len(mesh.loop_triangles)
    tri = np.empty(n * 3, dtype=np.uint32)
    mesh.loop_triangles.foreach_get("vertices", tri)
    return tri.reshape(n, 3)


def loop_triangulate_mesh(mesh):
    """Blender loop-triangle tessellation plus aligned per-triangle UVs.

    Returns ``(tri, uv)`` where:
      * ``tri`` is the ``(M, 3)`` ``uint32`` array from
        :func:`loop_triangle_indices`.
      * ``uv`` is an ``(M, 3, 2)`` ``float32`` array of per-corner UVs taken
        from the active UV layer through each loop triangle's loop indices,
        or ``[]`` when the mesh has no active UV layer. Row ``i`` of ``uv``
        corresponds to row ``i`` of ``tri``, so the UV payload lines up with
        the face payload one entry per triangle (the decoder asserts
        ``len(uv) == len(face)``).
    """
    tri = loop_triangle_indices(mesh)
    n = len(tri)

    uv_layer = mesh.uv_layers.active
    if uv_layer is None or len(uv_layer.data) == 0:
        return tri, []

    # ``loops`` are 32-bit RNA indices, same width as the ``vertices`` read
    # above; using uint32 keeps the foreach_get fast path and the dtype
    # consistent. They are non-negative loop indices, safe as array indices.
    loops = np.empty(n * 3, dtype=np.uint32)
    mesh.loop_triangles.foreach_get("loops", loops)

    n_loops = len(uv_layer.data)
    uv_flat = np.empty(n_loops * 2, dtype=np.float32)
    uv_layer.data.foreach_get("uv", uv_flat)
    uv = uv_flat.reshape(n_loops, 2)[loops.reshape(n, 3)]

    return tri, np.ascontiguousarray(uv, dtype=np.float32)
