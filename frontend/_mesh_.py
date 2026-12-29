# File: _mesh_.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Thin Python shim around the Rust mesh kernels in
# `crates/ppf-cts-py/src/mesh_py.rs` (validation, primitive-shape
# generation, parameter normalization, cache-path arithmetic, string
# formatting). The methods that stay in Python wrap third-party
# libraries:
#
#   * `trimesh` calls (mesh I/O, decimation, subdivision, torus).
#   * `pytetwild.tetrahedralize` (fTetWild backend; subprocess, Python
#     script gen) and `tetgen.TetGen` (TetGen backend; in-process,
#     surface-preserving).
#   * `triangle.triangulate` (CGAL Python binding).
#   * `frontend._utils_.fetch_asset` for preset downloads, retried with
#     backoff on transient failures.
#   * `hashlib.sha256` for cache-key digesting.
#   * `np.load` / `np.savez` for `.npz` cache I/O (numpy lib).

from . import _disk_
import hashlib
import os
import sys
import time

from typing import Optional

import numpy as np

from . import _rust  # type: ignore[attr-defined]

from ._bvh_ import frame_mapping as _frame_mapping
from ._bvh_ import interpolate_surface as _interpolate_surface

# Shared remediation hint appended to every "no enclosed volume" /
# tetrahedralization failure raise so the user sees consistent guidance
# regardless of which check tripped (zero tets, TetGen exception, or the
# 1-1 surface-preservation checks).
_SHELL_NOT_SOLID_HINT = (
    "Assign thin, open, coplanar, or non-manifold surfaces to a SHELL "
    "group instead of SOLID, or use the fTetWild backend."
)


def _savez_atomic(path: str, **arrays) -> None:
    """``np.savez(path, **arrays)``, published whole or not at all.

    Every cache file here is probed by existence, so a reader in another
    process (a second notebook kernel, or a suite running scenes side by
    side) that finds the file mid-write loads a truncated archive. The
    arrays go to a temporary file named for this process, next to the
    target, which then replaces the target in one step. The final name is
    the one ``np.savez`` gives: ``.npz`` is appended unless already there.

    Windows refuses to replace a file another process holds open, and an
    ``np.load`` holds it open. Every name here is keyed by its content, so
    a copy already in place is the same data, and it is kept.
    """
    final = path if str(path).endswith(".npz") else f"{path}.npz"
    tmp = f"{final}.{os.getpid()}.tmp"
    try:
        with _disk_.open(tmp, "wb") as f:
            _disk_.np_savez(f, **arrays)
        try:
            _disk_.replace(tmp, final)
        except PermissionError:
            if not _disk_.exists(final):
                raise
    finally:
        if _disk_.exists(tmp):
            _disk_.remove(tmp)


def _refuse_ftetwild_where_unshipped():
    """Refuse the fTetWild backend by name where the distribution carries none.

    pytetwild publishes no Windows on ARM wheel, and the Windows ARM64
    distribution does not build fTetWild from source
    (build-win-native/warmup.bat says why), so there `import pytetwild` would
    fail with a bare ModuleNotFoundError that names a package rather than the
    platform. The refusal says what is missing and why, and it does NOT fall back
    to TetGen: the two meshers produce different meshes, so a quiet switch would
    simulate a different scene under the same arguments. Anywhere pytetwild is
    importable, this does nothing, including an ARM64 machine that has built it.
    """
    import importlib.util
    import platform

    if sys.platform != "win32" or platform.machine().upper() != "ARM64":
        return
    if importlib.util.find_spec("pytetwild") is not None:
        return
    raise RuntimeError(
        "Tetrahedralization with backend='ftetwild' is not available on Windows "
        "on ARM: pytetwild publishes no win_arm64 wheel, and this distribution "
        "does not build fTetWild from source. Pass backend='tetgen' to "
        "tetrahedralize with TetGen, which is included. The scene is not switched "
        "to TetGen automatically because the two produce different meshes."
    )

# Empirical target-density factor for triangulate: scales the requested
# triangle count into a per-triangle area budget. Keep the value stable to
# preserve triangulate cache keys (it feeds the cache-path string).
_TRIANGULATE_AREA_SCALE = 1.6

# Minimum |V| below which a tet is treated as numerically degenerate during
# surface extraction. Matches the Rust default in mesh_py.rs and is shared by
# both the fTetWild and TetGen backends so the two cannot drift apart.
_MIN_TET_VOLUME = 1e-15

# The most interior points TetGen may add to one mesh. TetGen inserts points
# until every cell meets the quality bound (min_ratio) and the volume cap
# (max_volume), so a cap far below the mesh's size asks for points without
# end; it runs inside the build worker, where a cancel cannot interrupt the
# C++ call. Measured on a CPU rig box (pyvista tetgen 0.8.4): 100000 added
# points is about 620000 tets, 8 s and 150 MB on a 1280- or 5120-face sphere,
# and 200000 points about twice that. The bound is passed explicitly (``-S``)
# rather than left to the package's default, and a run that reaches it is
# refused rather than handed back coarser than it was asked to be.
MAX_TETGEN_STEINER_POINTS = 100_000


def tetra_cache_kwarg_pairs(kwargs) -> list:
    """The ``(key, value)`` strings a tetrahedralization's cache key is
    composed from, for ``tetrahedralize`` and the build planner alike.

    A TetGen ``max_volume`` was once not applied (TetGen reads it only with
    its fixed-volume switch on), and the mesh built without it was cached
    under the very same arguments. The marker gives a capped TetGen run a key
    of its own, so such a file is never read back as the capped mesh.
    """
    pairs = [(str(k), str(v)) for k, v in kwargs.items()]
    if str(kwargs.get("backend", "")).lower() == "tetgen" and "max_volume" in kwargs:
        pairs.append(("tetgen_volume_cap", "applied"))
    return pairs


class CachePathUnusableError(OSError):
    """A cache path that can be neither read nor shown to be absent.

    Carries the errno, the length of the offending path component, and the
    path itself, since the three together identify the environment fault
    (a directory the process cannot search, a name the filesystem refuses,
    a non-directory in the middle of the path).
    """


def _cache_probe(path: str) -> bool:
    """Report whether *path* names an existing cache file.

    Returns ``True`` for a file that is there and ``False`` only when
    nothing along the path exists, which is the ordinary first-build
    answer and carries no message: a miss names a location the write that
    follows it can create. Every other outcome means the question could
    not be answered: the cache directory is unsearchable, or the name is
    one the filesystem refuses. Those raise
    :class:`CachePathUnusableError`, so an unusable cache location is
    reported once rather than as an endless run of cache misses.

    Measured on Windows Server 2025 with CPython 3.11 and the registry's
    ``LongPathsEnabled`` set to 1, which is the shape the split relies on:

    * a filename component over 255 characters raises ``OSError`` with
      ``winerror`` 123 (``ERROR_INVALID_NAME``), not ``FileNotFoundError``,
      so it reaches the unusable branch below on its own;
    * a total path over ``MAX_PATH`` whose parent directory exists raises
      ``FileNotFoundError`` with ``winerror`` 2, which is the correct
      absent answer, since long-path support resolves it;
    * ``winerror`` 3 (``ERROR_PATH_NOT_FOUND``) means a directory
      component is missing, which is also absent;
    * ``NotADirectoryError`` does not occur; a path routed through a file
      reports ``winerror`` 3 as well.

    So on Windows every genuinely-absent shape arrives as
    ``FileNotFoundError`` and every refused name arrives as a plain
    ``OSError``, and the two branches below need no further discrimination.
    The one configuration not measured is ``LongPathsEnabled`` set to 0,
    where an over-``MAX_PATH`` path may report as absent instead of as
    refused. That would restore the silent re-tetrahedralize this function
    exists to prevent, so it is worth measuring before relying on this
    function to catch a path-length fault on such a host.
    """
    try:
        _disk_.stat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        component = os.path.basename(path)
        raise CachePathUnusableError(
            exc.errno,
            f"cache path is unusable ({exc.strerror}); "
            f"filename component is {len(component)} characters",
            path,
        ) from exc
    return True


def _warn(text: str) -> None:
    """Write ``text`` to stderr, or do nothing if that is not possible.

    Callers run inside cleanup that may execute while an exception is
    propagating, so an exception raised by the write itself would become
    the exception the caller sees and the real failure would be lost.
    ``sys.stderr`` is ``None`` under a GUI-subsystem interpreter
    (``pythonw.exe``, an embedded host with no console) and a harness may
    substitute a stream that is closed, so the stream is resolved rather
    than assumed and every failure mode of the write is absorbed. Warning
    text is diagnostic; the exception on its way past is the record.

    ``build_worker`` carries its own copy: it reports a failure of the
    ``frontend`` import itself, so it holds no import of this package at
    module scope and cannot borrow one from here.
    """
    try:
        stream = sys.stderr
        if stream is None:
            return
        stream.write(text)
    except BaseException:
        pass


def create_mobius(
    length_split: int = 70,
    width_split: int = 15,
    twists: int = 1,
    r: float = 1.0,
    flatness: float = 1.0,
    width: float = 1.0,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a Mobius strip mesh."""
    return _rust.mesh_mobius(
        length_split, width_split, int(twists), float(r), float(flatness), float(width), float(scale)
    )


def _tet_boundary(vert: np.ndarray, tet: np.ndarray) -> np.ndarray:
    """Outward-facing surface triangles of a tetrahedral mesh.

    Every tet contributes its four faces; a face that two tets share is
    interior, so the faces occurring exactly once form the boundary. Multiplicity
    is counted on the sorted vertex triple, which is invariant to winding.

    Orientation is then resolved per face against the geometry: a face is
    flipped when its normal points toward the tet's remaining vertex instead of
    away from it. Deciding it this way, rather than from a fixed table of vertex
    orderings, keeps the result correct even when the input tets are not
    consistently wound.

    Fully vectorized because the meshes this is used on reach millions of
    tetrahedra, where a per-face Python loop dominates the load time.
    """
    # The face opposite vertex k is the tet with column k removed.
    face = np.concatenate(
        [np.delete(tet, k, axis=1) for k in range(4)], axis=0
    )
    opposite = np.concatenate([tet[:, k] for k in range(4)], axis=0)

    _, inverse, counts = np.unique(
        np.sort(face, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    on_boundary = counts[inverse.ravel()] == 1
    face, opposite = face[on_boundary], opposite[on_boundary]

    a, b, c = vert[face[:, 0]], vert[face[:, 1]], vert[face[:, 2]]
    normal = np.cross(b - a, c - a)
    inward = np.einsum("ij,ij->i", normal, a - vert[opposite]) < 0.0
    face[inward] = face[inward][:, ::-1]
    return face


def _fix_skinny_triangles(
    vert: np.ndarray, tri: np.ndarray, min_angle_deg: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Fix skinny triangles by merging vertices of very short edges."""
    vert = np.ascontiguousarray(vert, dtype=np.float64)
    tri = np.ascontiguousarray(tri, dtype=np.int32)
    return _rust.mesh_fix_skinny_triangles(vert, tri, float(min_angle_deg))


# [feature] frontend:MeshManager
class MeshManager:
    """Mesh manager for accessing mesh creation functions.

    Example:
        Reach into the mesh manager via the top-level app object::

            app = App.create("demo")
            V, F = app.mesh.square(res=64)
            V, F = app.mesh.icosphere(r=0.5, subdiv_count=4)
            V, E = app.mesh.line([0, 0, 0], [1, 0, 0], n=32)
    """

    def __init__(self, cache_dir: str):
        cache_dir = _disk_.output(cache_dir)
        self._cache_dir = cache_dir
        self._create = CreateManager(cache_dir)

    # [feature] frontend:MeshManager.create
    @property
    def create(self) -> "CreateManager":
        """Get the mesh creation manager."""
        return self._create

    # [feature] frontend:MeshManager.set_cache_dir
    def set_cache_dir(self, path: str):
        """Redirect the cache directory for both this manager and its
        :class:`CreateManager`. The latter is required because ``create.tri``
        derives the tetra cache path from ``CreateManager._cache_dir``, so
        updating ``self._cache_dir`` alone would leave the tetra cache pointed
        at the original location.
        """
        path = _disk_.output(path)
        self._cache_dir = path
        self._create._cache_dir = path

    # [feature] frontend:MeshManager.export
    def export(self, V: np.ndarray, F: np.ndarray, path: str):
        """Export a mesh given by vertices ``V`` and faces ``F`` to a file."""
        path = _disk_.output(path)
        import trimesh

        mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
        mesh.export(path)

    # [feature] frontend:MeshManager.line
    def line(self, _p0: list[float], _p1: list[float], n: int) -> "Rod":
        """Create a line mesh with the given start and end points and resolution."""
        vert, edge = _rust.scene_line_mesh(
            [float(_p0[0]), float(_p0[1]), float(_p0[2])],
            [float(_p1[0]), float(_p1[1]), float(_p1[2])],
            int(n),
        )
        return self.create.rod(vert, edge)

    # [feature] frontend:MeshManager.helix
    def helix(
        self,
        radius: float = 0.1,
        pitch: float = 0.1,
        turns: float = 5.0,
        n: int = 200,
        center: Optional[list[float]] = None,
        axis: Optional[list[float]] = None,
    ) -> "Rod":
        """Create a helical rod, the centerline of a coil or a spring.

        A sibling of :meth:`line`: ``n`` vertices wind about ``axis`` at
        ``radius``, rising ``pitch`` along it per full turn, joined by
        ``n - 1`` segments. The helix is centered on ``center`` along the
        axis, so :meth:`Object.at` places its midpoint. Pair it with
        :meth:`Object.as_cosserat` to author a coil spring: a helix resists
        axial load mostly through torsion of the wire, which only a Cosserat
        rod has a degree of freedom for.

        Args:
            radius (float, optional): Coil radius. Must be positive.
                Defaults to ``0.1``.
            pitch (float, optional): Rise along the axis per full turn.
                Defaults to ``0.1``.
            turns (float, optional): Number of turns. Must be positive.
                Defaults to ``5.0``.
            n (int, optional): Number of vertices along the strand, at least
                2. Defaults to ``200``.
            center (list[float], optional): Midpoint of the helix. Defaults
                to the origin.
            axis (list[float], optional): Coil axis direction, normalized
                here. Defaults to ``[0, 1, 0]``.

        Returns:
            Rod: The helical rod, unpackable as ``(vertices, edges)``.

        Example:
            Author a hanging Cosserat spring::

                V, E = app.mesh.helix(radius=0.08, pitch=0.35, turns=2.5, n=100)
                app.asset.add.rod("spring", V, E)
                spring = scene.add("spring").as_cosserat()
        """
        n = int(n)
        if n < 2:
            raise ValueError(f"helix needs at least 2 vertices; got n={n}")
        if not (np.isfinite(radius) and radius > 0.0):
            raise ValueError(f"helix radius must be positive and finite; got {radius}")
        if not (np.isfinite(turns) and turns > 0.0):
            raise ValueError(f"helix turns must be positive and finite; got {turns}")
        if not np.isfinite(pitch):
            raise ValueError(f"helix pitch must be finite; got {pitch}")
        center_v = np.array(
            [0.0, 0.0, 0.0] if center is None else center, dtype=np.float64
        ).reshape(3)
        w = np.array(
            [0.0, 1.0, 0.0] if axis is None else axis, dtype=np.float64
        ).reshape(3)
        w_norm = float(np.linalg.norm(w))
        if not (np.isfinite(w_norm) and w_norm > 1e-12):
            raise ValueError(f"helix axis must be a finite non-zero vector; got {axis}")
        w = w / w_norm
        # An orthonormal basis (u, v, w) of the coil. The helper axis is the
        # one of x and y that is farther from parallel to w, so the cross
        # product stays well conditioned.
        helper = (
            np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        )
        u = np.cross(w, helper)
        u = u / np.linalg.norm(u)
        v = np.cross(w, u)
        t = np.linspace(0.0, float(turns), n)
        theta = 2.0 * np.pi * t
        height = float(pitch) * t
        height = height - height.mean()
        pts = (
            center_v
            + float(radius) * (np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * v)
            + height[:, None] * w
        )
        vert = np.ascontiguousarray(pts, dtype=np.float64)
        edge = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1).astype(np.uint32)
        return self.create.rod(vert, edge)

    # [feature] frontend:MeshManager.box
    def box(self, width: float = 1, height: float = 1, depth: float = 1) -> "TriMesh":
        """Create a box mesh."""
        V, F = _rust.scene_box_mesh(float(width), float(height), float(depth))
        return TriMesh.create(V, F, self._cache_dir)

    # [feature] frontend:MeshManager.tet_box
    def tet_box(
        self, width: float = 1, height: float = 1, depth: float = 1
    ) -> "TetMesh":
        """Create a box tetrahedral mesh directly without subdivision."""
        V, F, T = _rust.scene_tet_box_mesh(float(width), float(height), float(depth))
        return TetMesh((V, F, T))

    # [feature] frontend:MeshManager.rectangle
    def rectangle(
        self,
        res_x: int = 32,
        width: float = 2,
        height: float = 1,
        ex: Optional[list[float]] = None,
        ey: Optional[list[float]] = None,
        gen_uv: bool = True,
    ) -> "TriMesh":
        """Create a rectangle mesh in the plane spanned by ``ex`` and ``ey``."""
        if ey is None:
            ey = [0, 1, 0]
        if ex is None:
            ex = [1, 0, 0]
        _ex = np.ascontiguousarray(ex, dtype=np.float64)
        _ey = np.ascontiguousarray(ey, dtype=np.float64)
        verts, tri = _rust.mesh_rectangle_with_uv(
            int(res_x), float(width), float(height), _ex, _ey, bool(gen_uv)
        )
        return TriMesh.create(verts, tri, self._cache_dir)

    # [feature] frontend:MeshManager.square
    def square(
        self,
        res: int = 32,
        size: float = 2,
        ex: Optional[list[float]] = None,
        ey: Optional[list[float]] = None,
        gen_uv: bool = True,
    ) -> "TriMesh":
        """Create a square mesh."""
        if ey is None:
            ey = [0, 1, 0]
        if ex is None:
            ex = [1, 0, 0]
        return self.rectangle(res, size, size, ex, ey, gen_uv)

    # [feature] frontend:MeshManager.circle
    def circle(self, n: int = 32, r: float = 1, ntri: int = 1024) -> "TriMesh":
        """Create a circle mesh."""
        pts = _rust.mesh_circle_points_2d(int(n), float(r))
        return self.create.tri(pts).triangulate(ntri)

    # [feature] frontend:MeshManager.icosphere
    def icosphere(self, r: float = 1, subdiv_count: int = 3) -> "TriMesh":
        """Create an icosphere mesh."""
        verts, faces = _rust.mesh_icosphere(float(r), int(subdiv_count))
        return TriMesh.create(verts, faces, self._cache_dir)

    def _from_trimesh(self, trimesh_mesh) -> "TriMesh":
        """Load a mesh from a ``trimesh`` object."""
        return TriMesh.create(
            np.asarray(trimesh_mesh.vertices),
            np.asarray(trimesh_mesh.faces),
            self._cache_dir,
        )

    # [feature] frontend:MeshManager.cylinder
    def cylinder(self, r: float, min_x: float, max_x: float, n: int) -> "TriMesh":
        """Create a cylinder along the x-axis."""
        dx, ny, dy = _rust.mesh_cylinder_dx_ny_dy(
            float(min_x), float(max_x), int(n), float(r)
        )
        V = _rust.mesh_generate_cylinder_verts(int(n), int(ny), float(min_x), float(dx), float(dy), float(r))
        F = _rust.mesh_generate_cylinder_faces(int(n), int(ny))
        return TriMesh.create(V, F, self._cache_dir)

    # [feature] frontend:MeshManager.cone
    def cone(
        self,
        Nr: int = 16,
        Ny: int = 16,
        Nb: int = 4,
        radius: float = 0.5,
        height: float = 2,
        sharpen: float = 1.0,
    ) -> "TriMesh":
        """Create a cone mesh."""
        V, T = _rust.scene_cone_mesh(
            int(Nr), int(Ny), int(Nb), float(radius), float(height), float(sharpen)
        )
        return TriMesh.create(V, T, self._cache_dir)

    # [feature] frontend:MeshManager.torus
    def torus(self, r: float = 1, R: float = 0.25, n: int = 32) -> "TriMesh":
        """Create a torus mesh."""
        import trimesh.creation

        mesh = trimesh.creation.torus(
            major_radius=r, minor_radius=R, major_sections=n, minor_sections=n
        )
        return self._from_trimesh(mesh)

    # [feature] frontend:MeshManager.mobius
    def mobius(
        self,
        length_split: int = 70,
        width_split: int = 15,
        twists: int = 1,
        r: float = 1,
        flatness: float = 1,
        width: float = 1,
        scale: float = 1,
    ) -> "TriMesh":
        """Create a Mobius strip mesh."""
        V, F = create_mobius(
            length_split, width_split, twists, r, flatness, width, scale
        )
        return TriMesh.create(V, F, self._cache_dir)

    # [feature] frontend:MeshManager.load_tri
    def load_tri(self, path: str) -> "TriMesh":
        """Load a triangle mesh from a file."""
        path = _disk_.user_input(path)
        import trimesh

        mesh = trimesh.load_mesh(path, process=False)
        return self._from_trimesh(mesh)

    # [feature] frontend:MeshManager.load_tet
    def load_tet(self, path: str) -> "TetMesh":
        """Load a tetrahedral mesh from a MEDIT/INRIA ``.mesh`` file.

        Each section of the format is a keyword, a record count, then that many
        whitespace-separated records, ending at ``End``. Every record carries a
        trailing reference tag that is discarded here, and indices are 1-based.
        Sections are read by their declared count off a whitespace token stream,
        so a count may share the keyword's line and records may wrap freely.

        When the file has no ``Triangles`` section the surface is recovered from
        the tetrahedra. A face shared by two tets is interior, so the faces
        appearing exactly once are the boundary; each is then turned to face away
        from its own tet's opposite vertex, which makes the result independent of
        how the input tets happen to be wound.

        Args:
            path (str): Path to the ``.mesh`` file.

        Returns:
            TetMesh: Vertices, surface triangles, and tetrahedra.

        Example:
            Load a tet mesh and register it as a volumetric asset::

                V, F, T = app.mesh.load_tet("bunny.mesh")
                app.asset.add.tet("bunny", V, F, T)
        """
        path = _disk_.user_input(path)
        # Fields per record, EXCLUDING the trailing reference tag.
        widths = {"Vertices": 3, "Edges": 2, "Triangles": 3, "Tetrahedra": 4}

        # `#` runs to end of line, so comments have to go before the stream is
        # flattened; real files use them as section banners.
        with _disk_.open(path) as handle:
            tokens = [
                tok
                for line in handle
                for tok in line.split("#", 1)[0].split()
            ]

        blocks, cursor = {}, 0
        while cursor < len(tokens):
            keyword = tokens[cursor]
            cursor += 1
            if keyword == "End":
                break
            if keyword in ("MeshVersionFormatted", "Dimension"):
                cursor += 1  # single scalar operand, not a counted table
                continue
            if keyword not in widths:
                # An unknown section has no declared width, so it cannot be
                # skipped safely. Stop rather than mis-read everything after it.
                raise ValueError(f"{path}: unsupported MEDIT section {keyword!r}")

            count = int(tokens[cursor])
            cursor += 1
            stride = widths[keyword] + 1
            stop = cursor + count * stride
            if stop > len(tokens):
                raise ValueError(f"{path}: {keyword} section is truncated")
            # Reshape the slab and drop the reference column in one step, rather
            # than accumulating rows.
            slab = np.array(tokens[cursor:stop], dtype=object).reshape(count, stride)
            blocks[keyword] = slab[:, : widths[keyword]]
            cursor = stop

        for required in ("Vertices", "Tetrahedra"):
            if required not in blocks:
                raise ValueError(f"{path}: no {required} section")

        vert = blocks["Vertices"].astype(np.float64)
        tet = blocks["Tetrahedra"].astype(np.int64) - 1

        if "Triangles" in blocks and len(blocks["Triangles"]):
            tri = blocks["Triangles"].astype(np.int64) - 1
        else:
            tri = _tet_boundary(vert, tet)

        for name, block in (("Triangles", tri), ("Tetrahedra", tet)):
            if block.size and (block.min() < 0 or block.max() >= len(vert)):
                raise ValueError(
                    f"{path}: {name} index out of range for {len(vert)} vertices"
                )

        return TetMesh((vert, tri.astype(np.int32), tet.astype(np.int32)))

    # [feature] frontend:MeshManager.make_cache_dir
    def make_cache_dir(self):
        """Create the cache directory if it does not already exist."""
        _rust.make_dir(self._cache_dir)

    # [feature] frontend:MeshManager.preset
    def preset(self, name: str) -> "TriMesh":
        """Load a preset mesh, downloading it from a remote source on first use and caching it locally."""
        import ssl

        import certifi
        import trimesh

        from ._utils_ import fetch_asset

        # Legacy preset cache path: `<cache_dir>/preset__{name}.npz`.
        # Mirrors `mesh_cache_path(cache_dir, "preset", name)`
        # (`<cache_dir>/preset__<name>.npz`).
        cache_name = _rust.mesh_cache_path(self._cache_dir, "preset", name)
        if _cache_probe(cache_name):
            data = _disk_.np_load(cache_name)
            return TriMesh.create(data["vert"], data["tri"], self._cache_dir)

        # Resolve preset filename + URL via Rust (raises ValueError on
        # unknown names with a list of known names).
        stem, url = _rust.mesh_preset_lookup(name)

        # Use downloads subdirectory within cache_dir.
        downloads_dir = os.path.join(self._cache_dir, "downloads")
        _rust.make_dir(downloads_dir)
        temp_path = os.path.join(downloads_dir, f"{stem}.ply")

        ssl_context = ssl.create_default_context(cafile=certifi.where())
        fetch_asset(url, temp_path, ssl_context=ssl_context)

        mesh = trimesh.load_mesh(temp_path, process=False)
        vert = np.asarray(mesh.vertices)
        tri = np.asarray(mesh.faces)

        self.make_cache_dir()
        _savez_atomic(cache_name, vert=vert, tri=tri)

        return TriMesh.create(vert, tri, self._cache_dir)


# [feature] frontend:CreateManager
class CreateManager:
    """A manager that provides mesh creation functions.

    Example:
        Wrap raw numpy arrays into the mesh types expected by the solver::

            V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
            E = np.array([[0, 1], [1, 2]])
            rod = app.mesh.create.rod(V, E)

            pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
            tri_mesh = app.mesh.create.tri(pts).triangulate(1024)
    """

    def __init__(self, cache_dir: str):
        cache_dir = _disk_.output(cache_dir)
        self._cache_dir = cache_dir

    # [feature] frontend:CreateManager.rod
    def rod(self, vert: np.ndarray, edge: np.ndarray) -> "Rod":
        """Create a rod mesh."""
        return Rod((vert, edge))

    # [feature] frontend:CreateManager.tri
    def tri(self, vert: np.ndarray, elm: np.ndarray = None) -> "TriMesh":
        """Create a triangle mesh.

        When ``elm`` is ``None`` or empty, a closed edge loop over all vertices is
        auto-generated instead of triangle faces.
        """
        if elm is None or elm.size == 0:
            elm = _rust.mesh_tri_edge_loop(int(vert.shape[0]))
        return TriMesh((vert, elm)).recompute_hash().set_cache_dir(self._cache_dir)

    # [feature] frontend:CreateManager.tet
    def tet(self, vert: np.ndarray, elm: np.ndarray, tet: np.ndarray) -> "TetMesh":
        """Create a tetrahedral mesh."""
        return TetMesh((vert, elm, tet))


def bbox(vert) -> np.ndarray:
    """Compute the axis-aligned bounding box extents of a mesh."""
    return _rust.mesh_bbox(np.ascontiguousarray(vert, dtype=np.float64))


def normalize(vert: np.ndarray):
    """Normalize a set of vertices."""
    return _rust.mesh_normalize_verts(np.ascontiguousarray(vert, dtype=np.float64))


def scale(
    vert: np.ndarray, scale_x: float, scale_y: float, scale_z: float
) -> np.ndarray:
    """Scale a set of vertices around their centroid."""
    return _rust.mesh_scale_per_axis(
        np.ascontiguousarray(vert, dtype=np.float64),
        float(scale_x),
        float(scale_y),
        float(scale_z),
    )


# [feature] frontend:Rod
class Rod(tuple[np.ndarray, np.ndarray]):
    """A class representing a rod mesh."""

    # [feature] frontend:Rod.normalize
    def normalize(self) -> "Rod":
        """Normalize the rod mesh in place so that the maximum bounding box extent is 1."""
        self[0][:] = normalize(self[0])
        return self

    # [feature] frontend:Rod.scale
    def scale(
        self,
        scale_x: float,
        scale_y: Optional[float] = None,
        scale_z: Optional[float] = None,
    ) -> "Rod":
        """Scale the rod mesh in place with the given scaling factors."""
        if scale_y is None:
            scale_y = scale_x
        if scale_z is None:
            scale_z = scale_x
        self[0][:] = scale(self[0], scale_x, scale_y, scale_z)
        return self


# [feature] frontend:TetMesh
class TetMesh(tuple[np.ndarray, np.ndarray, np.ndarray]):
    """A class representing a tetrahedral mesh."""

    # [feature] frontend:TetMesh.normalize
    def normalize(self) -> "TetMesh":
        """Return ``self`` after invoking :func:`normalize` on the vertex array."""
        self[0][:] = normalize(self[0])
        return self

    # [feature] frontend:TetMesh.scale
    def scale(
        self,
        scale_x: float,
        scale_y: Optional[float] = None,
        scale_z: Optional[float] = None,
    ) -> "TetMesh":
        """Scale the tet mesh with the given scaling factors."""
        if scale_y is None:
            scale_y = scale_x
        if scale_z is None:
            scale_z = scale_x
        self[0][:] = scale(self[0], scale_x, scale_y, scale_z)
        return self

    # [feature] frontend:TetMesh.set_surface_mapping
    def set_surface_mapping(
        self,
        tri_indices: np.ndarray,
        coefs: np.ndarray,
    ) -> "TetMesh":
        """Set the frame-embedding surface mapping used by :meth:`interpolate_surface`."""
        self.surface_map = (tri_indices, coefs)
        return self

    # [feature] frontend:TetMesh.has_surface_mapping
    def has_surface_mapping(self) -> bool:
        """Check if this TetMesh has surface mapping data."""
        return hasattr(self, "surface_map") and self.surface_map is not None

    # [feature] frontend:TetMesh.interpolate_surface
    def interpolate_surface(
        self, deformed_vert: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Reconstruct original-resolution positions from the deformed tet surface."""
        if not self.has_surface_mapping():
            raise ValueError("No surface mapping available.")

        if deformed_vert is None:
            deformed_vert = self[0]

        tri_indices, coefs = self.surface_map
        surf_tri = self[1]

        return _interpolate_surface(deformed_vert, surf_tri, tri_indices, coefs)


def _line_tolerance(points: np.ndarray) -> float:
    """Distance under which two points of a flat shape are one point."""
    return 1e-8 * float(np.ptp(points, axis=0).max())


def _checked_line(line) -> np.ndarray:
    """A drawn polyline as a float array, refused when it has no segment."""
    points = np.ascontiguousarray(line, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("A line is an (N, 2) array of at least two points")
    if np.any(np.all(points[1:] == points[:-1], axis=1)):
        raise ValueError("A line repeats a point, which makes a segment of no length")
    return points


def _with_lines(vertices: np.ndarray, segments: np.ndarray, lines: list):
    """The shape's points and segments with the drawn lines added.

    A line point that sits on a point already there takes its index, because
    the mesher cannot take two points at one place.
    """
    points = [np.asarray(p, dtype=np.float64) for p in vertices]
    edges = [[int(a), int(b)] for a, b in segments]
    tolerance = _line_tolerance(np.asarray(vertices, dtype=np.float64))
    for line in lines:
        ids = []
        for p in line:
            near = np.linalg.norm(np.asarray(points) - p, axis=1)
            i = int(np.argmin(near))
            if near[i] > tolerance:
                i = len(points)
                points.append(p)
            ids.append(i)
        edges.extend([a, b] for a, b in zip(ids, ids[1:]))
    return np.asarray(points), np.asarray(edges, dtype=np.int32)


def _edges_along(vert: np.ndarray, tri: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Vertex indices in order along a drawn line, each step a mesh edge.

    The refinement may split a drawn segment, so the vertices are found by
    where they lie, and the chain they form is checked against the triangles.
    """
    flat = np.asarray(vert, dtype=np.float64)[:, :2]
    tolerance = 100.0 * _line_tolerance(flat)
    edges = {
        (min(a, b), max(a, b))
        for f in np.asarray(tri)
        for a, b in ((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0])))
    }
    chain: list[int] = []
    for p, q in zip(line, line[1:]):
        d = q - p
        length = float(np.linalg.norm(d))
        along = (flat - p) @ d / length
        away = np.linalg.norm(flat - p - np.outer(along / length, d), axis=1)
        found = np.flatnonzero(
            (away <= tolerance) & (along >= -tolerance) & (along <= length + tolerance)
        )
        for i in found[np.argsort(along[found])]:
            i = int(i)
            if chain and chain[-1] == i:
                continue
            if chain and (min(chain[-1], i), max(chain[-1], i)) not in edges:
                raise ValueError(
                    "No mesh edges run along a drawn line. A line must stay "
                    "inside the outline."
                )
            chain.append(i)
    if len(chain) < 2:
        raise ValueError("A drawn line has no mesh edge along it")
    return np.asarray(chain, dtype=np.int64)


# [feature] frontend:TriMesh
class TriMesh(tuple[np.ndarray, np.ndarray]):
    """A class representing a triangle mesh."""

    #: Vertex chains along the lines given to ``triangulate``, one per line.
    stitch_lines: tuple = ()

    # [feature] frontend:TriMesh.create
    @staticmethod
    def create(vert: np.ndarray, elm: np.ndarray, cache_dir: str) -> "TriMesh":
        """Create a triangle mesh, recompute its hash, and bind the given cache directory."""
        cache_dir = _disk_.output(cache_dir)
        return TriMesh((vert, elm)).recompute_hash().set_cache_dir(cache_dir)

    def _make_trimesh(self):
        """Build a ``trimesh.Trimesh`` object from this mesh's vertices and faces."""
        import trimesh

        return trimesh.Trimesh(vertices=self[0], faces=self[1], process=False)

    # [feature] frontend:TriMesh.export
    def export(self, path):
        """Export the mesh to a file using ``trimesh``."""
        path = _disk_.output(path)
        mesh = self._make_trimesh()
        mesh.export(path)

    # [feature] frontend:TriMesh.decimate
    def decimate(self, target_tri: int) -> "TriMesh":
        """Reduce the number of triangles in the mesh to the target count."""
        current_tri = self[1].shape[0]
        if target_tri >= current_tri:
            # Nothing to reduce: the requested count meets or exceeds the
            # current triangle count, so return the mesh unchanged rather
            # than asking trimesh to "decimate" upward.
            return self
        cache_path = self.cache_path(f"decimate__{target_tri}")
        cached = self.load_cache(cache_path)
        if cached is None:
            if self[1].shape[1] != 3:
                raise Exception("Only triangle meshes are supported")
            mesh = self._make_trimesh()
            mesh = mesh.simplify_quadric_decimation(face_count=target_tri)
            vert = np.asarray(mesh.vertices)
            tri = np.asarray(mesh.faces)
            vert, tri = _fix_skinny_triangles(vert, tri)
            return TriMesh.create(
                vert,
                tri,
                self.cache_dir,
            ).save_cache(cache_path)
        else:
            return cached

    # [feature] frontend:TriMesh.subdivide
    def subdivide(self, n: int = 1, method: str = "midpoint"):
        """Subdivide the mesh with the given number of iterations and method."""
        import trimesh.remesh

        cache_path = self.cache_path(f"subdiv__{method}__{n}")
        cached = self.load_cache(cache_path)
        if cached is None:
            if self[1].shape[1] != 3:
                raise Exception("Only triangle meshes are supported")
            if method == "midpoint":
                vertices, faces = self[0], self[1]
                for _ in range(n):
                    vertices, faces = trimesh.remesh.subdivide(vertices, faces)[:2]
            elif method == "loop":
                mesh = self._make_trimesh()
                mesh = mesh.subdivide_loop(iterations=n)
                vertices, faces = mesh.vertices, mesh.faces
            else:
                raise Exception(f"Unknown subdivision method {method}")
            return TriMesh.create(
                np.asarray(vertices),
                np.asarray(faces),
                self.cache_dir,
            ).save_cache(cache_path)
        else:
            return cached

    def _compute_area(self, pts: np.ndarray) -> float:
        """Compute the area of a closed 2D polygon using the shoelace formula."""
        assert pts.shape[1] == 2
        return _rust.mesh_polygon_area_2d(np.ascontiguousarray(pts, dtype=np.float64))

    # [feature] frontend:TriMesh.triangulate
    def triangulate(
        self, target: int = 1024, min_angle: float = 20, lines: Optional[list] = None
    ) -> "TriMesh":
        """Triangulate a closed 2D line shape.

        Args:
            target: Approximate number of triangles.
            min_angle: Smallest angle the refinement aims for, in degrees.
            lines: Polylines drawn inside the shape, each an (N, 2) array of at
                least two points. Mesh edges run along them, and the returned
                mesh's ``stitch_lines`` holds, per polyline, the vertex indices
                in order along it.
        """
        area = _TRIANGULATE_AREA_SCALE * self._compute_area(self[0]) / target
        lines = [_checked_line(line) for line in lines or []]
        tag = f"triangulate__{area}_{min_angle}"
        if lines:
            digest = hashlib.sha256()
            for line in lines:
                digest.update(np.int64(len(line)).tobytes())
                digest.update(line.tobytes())
            tag = f"{tag}_{digest.hexdigest()[:16]}"
        cache_path = self.cache_path(tag)
        mesh = self.load_cache(cache_path)
        if mesh is None:
            from triangle import triangulate

            if self[1].shape[1] != 2:
                raise Exception("Only line meshes are supported")

            args_str = _rust.mesh_format_triangulate_args(float(area), float(min_angle))
            vertices, segments = _with_lines(self[0], self[1], lines)
            t = triangulate({"vertices": vertices, "segments": segments}, args_str)
            mesh = TriMesh.create(
                t["vertices"], t["triangles"], self.cache_dir
            ).save_cache(cache_path)
        if lines:
            mesh.stitch_lines = [_edges_along(mesh[0], mesh[1], line) for line in lines]
        return mesh

    @staticmethod
    def _assert_tetra_cache_key(data, cache_path: str, cache_key: str) -> None:
        """Confirm the opened cache file holds the requested settings.

        The filename carries a digest of *cache_key*, and the file carries
        *cache_key* itself, so this comparison establishes that the two
        agree rather than that the digest merely collided. A file whose
        stored key disagrees was tetrahedralized under other settings, and
        loading it would simulate a mesh nobody asked for.

        A file with no stored key is accepted only for the default,
        argument-free name, which is the one name no digest stands for.
        """
        stored = data["cache_key"] if "cache_key" in data else None
        name = os.path.basename(cache_path)
        if stored is None:
            if cache_key:
                raise ValueError(
                    f"Tetrahedralization cache {name} carries no cache_key, "
                    f"so it cannot be shown to hold the result for "
                    f"{cache_key!r}. Delete it (or clear the project cache) "
                    "and rebuild."
                )
            return
        found = str(stored)
        if found != cache_key:
            raise ValueError(
                f"Tetrahedralization cache {name} holds the result for "
                f"{found!r}, not for {cache_key!r}. Delete it (or clear the "
                "project cache) and rebuild."
            )

    # [feature] frontend:TriMesh.tetrahedralize
    def tetrahedralize(self, *args, **kwargs) -> TetMesh:
        """Tetrahedralize a surface triangle mesh.

        The ``backend`` kwarg selects the mesher:

        * ``"ftetwild"`` (default): fTetWild via :mod:`pytetwild`. Tolerant
          of open, cracked, or non-manifold input, but it resamples the
          surface, so the original vertices survive only through a
          frame-embedding surface map.
        * ``"tetgen"``: TetGen with boundary-preserving switches
          (``nobisect`` / ``-Y``). The input surface is carried through
          unchanged, giving an exact 1-1 map from input vertices to the
          tet surface (asserted in :meth:`_assert_tetgen_surface_unchanged`).
          Requires a clean, closed, manifold input.

        The ``status_interval`` kwarg (default 5.0s) controls how often
        ``status_callback`` emits a progress line; it applies only to the
        fTetWild backend, which runs in a polled subprocess. The TetGen
        backend runs synchronously in-process and emits a single status, so
        ``status_interval`` has no effect there.
        """
        status_callback = kwargs.pop("status_callback", None)
        status_interval = float(kwargs.pop("status_interval", 5.0))
        # fTetWild wall-clock guard (opt-in). Default None -> resolved from
        # PPF_FTETWILD_TIMEOUT / PPF_FTETWILD_RETRIES in the subprocess
        # driver. fTetWild backend only (TetGen runs in-process).
        _ftw_timeout = kwargs.pop("timeout", None)
        _ftw_retries = kwargs.pop("retries", None)
        # Compose the cache key in Rust, which is where the build planner
        # composes it too, so the file this probes is the file the plan
        # counted. ``backend`` (when present) rides in the kwargs, so
        # fTetWild and TetGen results occupy distinct keys. ``cache_key``
        # is the canonical argument string the digested filename stands
        # for; it is stored in the .npz and checked on load.
        arg_strs = [str(a) for a in args]
        kwarg_pairs = tetra_cache_kwarg_pairs(kwargs)
        cache_name, cache_key = _rust.mesh_tetra_cache_key(
            self.hash, arg_strs, kwarg_pairs
        )
        cache_path = self.cache_path(cache_name)
        backend = str(kwargs.pop("backend", "ftetwild")).lower()
        # Source of truth for the surface-map format version. Imported lazily
        # so this module doesn't pull cbor2 at import time. The npz key name
        # ``map_version`` stays unchanged for on-disk back-compat.
        from ._cbor_bridge_ import SURFACE_MAP_VERSION as _SURFACE_MAP_VERSION

        if _cache_probe(cache_path):
            if status_callback is not None:
                status_callback("loading cached tetra mesh")
            data = _disk_.np_load(cache_path)
            self._assert_tetra_cache_key(data, cache_path, cache_key)
            tri = data["tri"] if "tri" in data else self[1]
            tet_mesh = TetMesh((data["vert"], tri, data["tet"]))
            cached_ver = int(data["map_version"]) if "map_version" in data else 0
            if cached_ver == _SURFACE_MAP_VERSION and "map_coefs" in data:
                tet_mesh.set_surface_mapping(
                    data["map_tri_indices"], data["map_coefs"]
                )
            if not tet_mesh.has_surface_mapping():
                # No current-version map was attached above. This covers an
                # older-version cache (map_tri_indices present but a stale
                # map_version) as well as a legacy cache that wrote only
                # vert/tet/tri with no map keys at all. Rebuild the map from
                # scratch and re-save with the current version so later
                # interpolate_surface / decoder surface reconstruction works.
                new_tri_indices, new_coefs = _frame_mapping(
                    self[0], data["vert"], tri
                )
                tet_mesh.set_surface_mapping(new_tri_indices, new_coefs)
                _savez_atomic(
                    cache_path,
                    vert=data["vert"],
                    tet=data["tet"],
                    tri=tri,
                    map_tri_indices=new_tri_indices,
                    map_coefs=new_coefs,
                    map_version=_SURFACE_MAP_VERSION,
                    cache_key=np.array(cache_key),
                )
            return tet_mesh
        else:
            if backend == "tetgen":
                vert, tri, tet = self._tetrahedralize_tetgen(
                    kwargs, status_callback
                )
            elif backend == "ftetwild":
                vert, tri, tet = self._tetrahedralize_ftetwild(
                    kwargs, status_callback, status_interval,
                    timeout=_ftw_timeout, retries=_ftw_retries,
                )
            else:
                raise ValueError(
                    f"Unknown tetrahedralize backend {backend!r}; "
                    "expected 'ftetwild' or 'tetgen'."
                )

            # Both backends can return zero tets (or only-degenerate tets
            # that were filtered during surface extraction) when the input
            # mesh has no enclosed volume, e.g. a single flat plane assigned
            # to a SOLID group. Without this guard the next call would feed
            # an empty surface into ``frame_mapping`` and panic with
            # "index out of bounds: the len is 0 but the index is 0".
            if tet.shape[0] == 0:
                raise ValueError(
                    "Tetrahedralization produced no tetrahedra: the input mesh "
                    "has no enclosed volume (likely flat, coplanar, or "
                    "non-manifold). " + _SHELL_NOT_SOLID_HINT
                )

            tri_indices, coefs = _frame_mapping(self[0], vert, tri)

            _savez_atomic(
                cache_path,
                vert=vert,
                tet=tet,
                tri=tri,
                map_tri_indices=tri_indices,
                map_coefs=coefs,
                map_version=_SURFACE_MAP_VERSION,
                cache_key=np.array(cache_key),
            )
            return TetMesh((vert, tri, tet)).set_surface_mapping(
                tri_indices, coefs
            )

    def _tetrahedralize_ftetwild(
        self, kwargs, status_callback, status_interval,
        timeout=None, retries=None,
    ):
        """Tetrahedralize with fTetWild (pytetwild) in a subprocess.

        Returns ``(vert, tri, tet)`` after degenerate-tet filtering and
        surface extraction. fTetWild resamples the surface, so the input
        vertices are recovered later through the frame-embedding map.

        Cleanup of the temp .npz files and the child process is attempted
        on every exit path, including a failure inside the savez, the poll
        loop (e.g. a raising ``status_callback``), or the result load. A
        step that cannot complete reports to stderr, where there is one,
        and the remaining steps still run, so a cleanup failure never
        replaces the exception being propagated; what it does cost is a
        leaked temp file or a surviving child, neither of which affects
        the build result.
        """
        _refuse_ftetwild_where_unshipped()
        # Run fTetWild in a subprocess to avoid holding the GIL.
        with _disk_.named_temporary_file(suffix=".npz", delete=False) as _in_f:
            input_path = _in_f.name
        output_path = input_path + ".out.npz"

        # Cleared up front so the finally never reaps a child from a prior
        # call; _run_ftetwild_subprocess assigns it once the child spawns.
        self._ftw_proc = None
        try:
            _disk_.np_savez(input_path, vert=self[0], tri=self[1])
            return self._run_ftetwild_subprocess(
                input_path,
                output_path,
                kwargs,
                status_callback,
                status_interval,
                timeout=timeout,
                retries=retries,
            )
        finally:
            # Reap a still-running child (e.g. a status_callback raised
            # mid-poll) so it does not orphan, then remove both temp files
            # exactly once whatever path we leave through.
            #
            # Cleanup runs while an earlier failure may be propagating, and
            # an exception raised here becomes the exception the caller
            # sees, so the real build error would be lost (a temp file the
            # OS still holds open reports WinError 32 from the unlink).
            # Neither a surviving child nor a leftover temp file affects
            # the build result, so each step reports through ``_warn``,
            # which cannot raise, and continues; the guard sits inside the
            # loop so one file's failure does not skip the other's removal.
            proc = self._ftw_proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait()
                except OSError as e:
                    _warn(
                        f"could not reap the fTetWild worker "
                        f"(pid {proc.pid}): {type(e).__name__}: {e}\n"
                    )
            self._ftw_proc = None
            for p in (input_path, output_path):
                try:
                    if _disk_.exists(p):
                        _disk_.unlink(p)
                except OSError as e:
                    _warn(
                        f"could not remove the fTetWild temp file {p}: "
                        f"{type(e).__name__}: {e}\n"
                    )

    def _run_ftetwild_subprocess(
        self, input_path, output_path, kwargs, status_callback,
        status_interval, timeout=None, retries=None,
    ):
        """Spawn the fTetWild subprocess and return the extracted surface.

        Temp-file and child-process cleanup is handled by the caller's
        ``finally`` block; this method only drives the subprocess and loads
        its result.

        ``timeout`` bounds each attempt's wall-clock. fTetWild's C++ call
        cannot be interrupted from Python, so a stalled run (a nondeterministic
        pathological case, seen hanging ~400s on CI) would otherwise burn the
        caller's whole per-scenario budget. On timeout the child is killed and
        the run is retried up to ``retries`` times (a fresh run clears the
        stall in practice); if every attempt times out a clear ``RuntimeError``
        is raised. ``timeout=None`` disables the cap (unbounded historical
        behavior), so nothing changes unless a caller or the env opts in.
        """
        import pytetwild  # noqa: F401
        import subprocess as _sp

        # Resolve the cap + retry budget: explicit arg wins, else the env
        # knobs (so CI can bound a hang without a code change), else no cap /
        # one retry. Retries only apply when a timeout is set (a non-timeout
        # failure raises immediately).
        if timeout is None:
            _env_t = os.environ.get("PPF_FTETWILD_TIMEOUT")
            timeout = float(_env_t) if _env_t else None
        if retries is None:
            _env_r = os.environ.get("PPF_FTETWILD_RETRIES")
            retries = int(_env_r) if _env_r else 1

        # Whitelist + default fTetWild kwargs in Rust to keep the
        # subprocess script stable against stray keys from callers.
        _ftw_pairs_in = [(str(k), repr(v)) for k, v in kwargs.items()]
        ftw_pairs = _rust.mesh_ftetwild_kwargs(_ftw_pairs_in)
        kwargs_literal = ", ".join(f"{k}={v}" for k, v in ftw_pairs)

        tet_script = f"""
import sys, os, numpy as np
data = np.load({input_path!r})
V, F = data["vert"], data["tri"]
import pytetwild
if sys.platform == "win32":
    vert, tet = pytetwild.tetrahedralize(V, F, {kwargs_literal})
else:
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    old1, old2 = os.dup(1), os.dup(2)
    try:
        os.dup2(devnull_fd, 1)
        os.dup2(devnull_fd, 2)
        vert, tet = pytetwild.tetrahedralize(V, F, {kwargs_literal})
    finally:
        os.dup2(old1, 1)
        os.dup2(old2, 2)
        os.close(devnull_fd)
        os.close(old1)
        os.close(old2)
if os.path.exists("__tracked_surface.stl"):
    os.remove("__tracked_surface.stl")
np.savez({output_path!r}, vert=vert, tet=tet)
"""
        # One attempt normally; with a timeout, up to retries+1 tries,
        # re-spawning a fresh child after each stall.
        attempts = (retries + 1) if timeout is not None else 1
        last_timeout_err = None
        for attempt in range(attempts):
            proc = _sp.Popen(
                [sys.executable, "-c", tet_script],
                stdout=_sp.DEVNULL, stderr=_sp.DEVNULL,
            )
            # Expose the child so the caller's finally can reap it if the poll
            # loop below leaves through an exception (e.g. a raising callback).
            self._ftw_proc = proc
            start_time = time.time()
            timed_out = False
            while proc.poll() is None:
                try:
                    proc.wait(timeout=status_interval)
                except _sp.TimeoutExpired:
                    pass
                elapsed = time.time() - start_time
                if (
                    timeout is not None
                    and elapsed > timeout
                    and proc.poll() is None
                ):
                    proc.kill()
                    proc.wait()
                    timed_out = True
                    break
                if proc.poll() is None and status_callback is not None:
                    status_callback(f"running fTetWild ({elapsed:.0f}s elapsed)")

            if timed_out:
                last_timeout_err = RuntimeError(
                    f"fTetWild subprocess timed out after {timeout:.0f}s "
                    f"(attempt {attempt + 1}/{attempts}); killed"
                )
                if status_callback is not None:
                    _more = attempt + 1 < attempts
                    status_callback(
                        f"fTetWild timed out after {timeout:.0f}s; "
                        + ("retrying" if _more else "giving up")
                    )
                continue

            if proc.returncode != 0:
                raise RuntimeError(
                    f"fTetWild subprocess failed (exit code {proc.returncode})"
                )

            # NpzFile keeps the .npz open (a ZipFile handle); on Windows that
            # blocks unlink with WinError 32. Use `with` so the handle is
            # closed before the caller's finally tries to delete the file.
            with _disk_.np_load(output_path) as out_data:
                vert = out_data["vert"]
                tet = out_data["tet"]

            return _rust.mesh_tet_extract_surface(
                np.ascontiguousarray(vert, dtype=np.float64),
                np.ascontiguousarray(tet, dtype=np.int32),
                _MIN_TET_VOLUME,
            )

        # Every attempt hit the wall-clock cap.
        raise last_timeout_err

    def _tetrahedralize_tetgen(self, kwargs, status_callback):
        """Tetrahedralize with TetGen, preserving the input surface 1-1.

        ``nobisect`` (``-Y``) forbids Steiner points on the input
        boundary, so every input vertex survives and the surface stays
        identical; quality refinement only inserts interior points. The
        result is verified to be an exact 1-1 input-to-surface map.

        Returns ``(vert, tri, tet)`` after degenerate-tet filtering and
        surface extraction.
        """
        import tetgen

        if status_callback is not None:
            status_callback("running TetGen")

        V = np.ascontiguousarray(self[0], dtype=np.float64)
        F = np.ascontiguousarray(self[1], dtype=np.int32)
        n_input = len(V)

        tg_kwargs = {
            "order": 1, "nobisect": True, "quality": True,
            "steinerleft": MAX_TETGEN_STEINER_POINTS,
        }
        if "min_ratio" in kwargs:
            tg_kwargs["minratio"] = float(kwargs["min_ratio"])
        if "max_volume" in kwargs:
            # TetGen reads maxvolume only under its fixed-volume switch
            # (``-a``); without it the cap is silently ignored.
            tg_kwargs["maxvolume"] = float(kwargs["max_volume"])
            tg_kwargs["fixedvolume"] = True

        tg = tetgen.TetGen(V, F)
        # tetgen returns (nodes, elems, ...); index rather than unpack so
        # it survives the extra trailing arrays newer versions return.
        try:
            if sys.platform == "win32":
                result = tg.tetrahedralize(**tg_kwargs)
            else:
                # Suppress verbose C++ output from TetGen, matching fTetWild.
                devnull_fd = _disk_.os_open(os.devnull, os.O_WRONLY)
                old1, old2 = os.dup(1), os.dup(2)
                try:
                    os.dup2(devnull_fd, 1)
                    os.dup2(devnull_fd, 2)
                    result = tg.tetrahedralize(**tg_kwargs)
                finally:
                    os.dup2(old1, 1)
                    os.dup2(old2, 2)
                    os.close(devnull_fd)
                    os.close(old1)
                    os.close(old2)
        except Exception as e:
            # TetGen rejects coplanar / open / non-manifold input outright
            # (e.g. "All vertices are coplanar"). Re-raise as ValueError so
            # the decoder prepends the object name and the message matches
            # the fTetWild zero-volume guidance.
            raise ValueError(
                f"TetGen failed to tetrahedralize the input surface "
                f"({type(e).__name__}: {e}). The TetGen backend needs a "
                "clean, closed, manifold mesh with enclosed volume. "
                + _SHELL_NOT_SOLID_HINT
            ) from e
        vert, tet = result[0], result[1]
        if len(vert) - n_input >= MAX_TETGEN_STEINER_POINTS:
            raise ValueError(
                f"TetGen reached its limit of {MAX_TETGEN_STEINER_POINTS} "
                "added interior points before every cell met its Min "
                "Radius-Edge Ratio and Max Tet Volume. Raise either of "
                "them, or tetrahedralize this mesh with fTetWild."
            )

        vert, tri, tet = _rust.mesh_tet_extract_surface(
            np.ascontiguousarray(vert, dtype=np.float64),
            np.ascontiguousarray(tet, dtype=np.int32),
            _MIN_TET_VOLUME,
        )
        self._assert_tetgen_surface_unchanged(vert, tri, V, n_input)
        return vert, tri, tet

    def _assert_tetgen_surface_unchanged(self, vert, tri, input_vert, n_input):
        """Verify TetGen carried the input surface through as an exact 1-1 map.

        The contract the user relies on: every input vertex coincides with
        exactly one tet-surface vertex and the surface has no extra
        vertices, so ``frame_mapping`` reconstructs each input position
        exactly (it lands on a surface-triangle corner). This is
        order-independent: it compares the surface vertex set against the
        input vertex set rather than assuming TetGen kept the input
        ordering.
        """
        surf_used = np.unique(tri)
        if len(surf_used) != n_input:
            raise ValueError(
                "TetGen did not preserve the input surface 1-1: the tet "
                f"surface references {len(surf_used)} vertices but the input "
                f"surface has {n_input}. The TetGen backend needs a clean, "
                "closed, manifold mesh. " + _SHELL_NOT_SOLID_HINT
            )
        surf_vert = vert[surf_used]
        si = np.lexsort((surf_vert[:, 2], surf_vert[:, 1], surf_vert[:, 0]))
        ii = np.lexsort((input_vert[:, 2], input_vert[:, 1], input_vert[:, 0]))
        if not np.allclose(surf_vert[si], input_vert[ii], rtol=0.0, atol=1e-9):
            raise ValueError(
                "TetGen moved input surface vertices, so the map to the input "
                "mesh is not an exact 1-1 correspondence. " + _SHELL_NOT_SOLID_HINT
            )

    # [feature] frontend:TriMesh.recompute_hash
    def recompute_hash(self) -> "TriMesh":
        """Recompute the SHA-256 hash of the mesh from its vertex and element arrays."""
        # hashlib.sha256 stays Python (allowlist; Rust replacement not
        # worth a sha2/hex dep on the core crate).
        self.hash = hashlib.sha256(
            np.concatenate(
                [
                    np.array(self[0].shape),
                    self[0].ravel(),
                    np.array(self[1].shape),
                    self[1].ravel(),
                ]
            ).tobytes()
        ).hexdigest()
        return self

    # [feature] frontend:TriMesh.set_cache_dir
    def set_cache_dir(self, cache_dir: str) -> "TriMesh":
        """Set the cache directory used by this mesh."""
        cache_dir = _disk_.output(cache_dir)
        self.cache_dir = cache_dir
        return self

    # [feature] frontend:TriMesh.cache_path
    def cache_path(self, name: str) -> str:
        """Compute a cache file path derived from the mesh hash and the given tag."""
        return _rust.mesh_cache_path(self.cache_dir, self.hash, name)

    # [feature] frontend:TriMesh.save_cache
    def save_cache(self, path: str) -> "TriMesh":
        """Save the mesh's vertex and triangle arrays to the given ``.npz`` path."""
        path = _disk_.output(path)
        _savez_atomic(
            path,
            vert=self[0],
            tri=self[1],
        )
        return self

    # [feature] frontend:TriMesh.load_cache
    def load_cache(self, path: str) -> Optional["TriMesh"]:
        """Load a cached mesh from the given path, or return ``None`` if it does not exist.

        An unusable cache location raises :class:`CachePathUnusableError`
        rather than reading as a miss, since the write that follows a miss
        goes to the same path and would fail there anyway.
        """
        path = _disk_.user_input(path)
        if _cache_probe(path):
            data = _disk_.np_load(path)
            return TriMesh.create(data["vert"], data["tri"], self.cache_dir)
        else:
            return None

    # [feature] frontend:TriMesh.normalize
    def normalize(self) -> "TriMesh":
        """Return ``self`` after invoking :func:`normalize` on the vertex array."""
        self[0][:] = normalize(self[0])
        return self

    # [feature] frontend:TriMesh.scale
    def scale(
        self,
        scale_x: float,
        scale_y: Optional[float] = None,
        scale_z: Optional[float] = None,
    ) -> "TriMesh":
        """Scale the triangle mesh with the given scaling factors."""
        if scale_y is None:
            scale_y = scale_x
        if scale_z is None:
            scale_z = scale_x
        self[0][:] = scale(self[0], scale_x, scale_y, scale_z)
        return self
