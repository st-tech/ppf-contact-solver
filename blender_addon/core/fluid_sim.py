# File: fluid_sim.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scene's fluid simulators as the PARAM payload carries them:
#
#   {"sims": [{"name", "cell_size", "max_cells", "air_density", "wind",
#              "vorticity", "detail",
#              "surface_cells", "levels", "rebuild_every",
#              "max_iterations", "residual", "residual_speed", "sweeps",
#              "stop_unsolved", "two_way",
#              "objects": [uuid of each influenced object],
#              "strand_diameter": {uuid of each rod among them: meters},
#              "emitters": [{"name", "vert", "face", "transforms", "t0", "dt",
#                            "velocity", "start", "end"}]}]}
#
# Lengths are scene units, axes the solver's (Y up). An emitter's ``vert`` is
# its evaluated mesh at the starting frame in its own space, ``face`` its
# triangles turned outward, and ``transforms`` its (N, 3, 4) object to world
# matrices, one a solve frame, or a single one when nothing can move it.
# ``start`` and ``end`` are seconds from the starting frame; an ``end`` below 0
# never comes. Anything that cannot be sent is refused by name.

from __future__ import annotations

import numpy as np

from ..i18n.text import iface_
from ..models import fluid_sims as model

# The labeled sizes of the emitters the last encode sent, which the upload
# size check of core.force_field names.
_PARTS: list = []


def emitter_parts() -> list:
    """``(label, bytes)`` of each emitter the last encode sent."""
    return list(_PARTS)


def release_parts() -> None:
    _PARTS.clear()


def surface_refusal(vert, face) -> str:
    """Why triangles *face* over *vert* do not enclose a volume, or ""."""
    if not len(face):
        return iface_("it has no faces")
    a = np.concatenate([face[:, 0], face[:, 1], face[:, 2]]).astype(np.int64)
    b = np.concatenate([face[:, 1], face[:, 2], face[:, 0]]).astype(np.int64)
    _, edge = np.unique(np.minimum(a, b) * len(vert) + np.maximum(a, b), return_inverse=True)
    edge = edge.reshape(-1)
    if np.any(np.bincount(edge) % 2):
        return iface_("its mesh is not closed, so it has no inside to blow air from. Fill its "
                      "holes, and use Merge by Distance where parts only touch")
    if np.any(np.bincount(edge, weights=np.where(a < b, 1.0, -1.0))):
        return iface_("its faces do not all point the same way. Use Mesh > Normals > "
                      "Recalculate Outside")
    return ""


def signed_volume(vert, face) -> float:
    """The volume the triangles enclose, negative when they point inward."""
    p = vert.astype(np.float64)
    p = p - p.mean(axis=0)
    a, b, c = p[face[:, 0]], p[face[:, 1]], p[face[:, 2]]
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


def _mesh(obj, depsgraph):
    """The evaluated mesh of *obj* in its own space: vertices and triangles."""
    from .numpy_mesh_utils import loop_triangle_indices

    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        vert = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", vert)
        return vert.reshape(-1, 3), loop_triangle_indices(mesh)
    finally:
        evaluated.to_mesh_clear()


def surface_problem(obj) -> str:
    """Why the evaluated mesh of *obj* does not enclose a volume, or ""."""
    import bpy  # pyright: ignore

    return surface_refusal(*_mesh(obj, bpy.context.evaluated_depsgraph_get()))


def _matrix(obj, depsgraph):
    """Object to world of *obj* at the current frame, in solver axes, 3 x 4."""
    from .transform import zup_to_yup

    world = zup_to_yup() @ obj.evaluated_get(depsgraph).matrix_world
    return np.array([list(row) for row in world][:3], dtype=np.float64)


class _Emitter:
    """One emitter as the walk over the solve frames reads it."""

    def __init__(self, sim, emitter, obj):
        from .force_field import _could_move
        from .utils import _mesh_shape_could_animate

        self.sim, self.emitter, self.obj = sim, emitter, obj
        self.shape_may_change = _mesh_shape_could_animate(obj)
        self.moves = _could_move(obj) or self.shape_may_change
        self.transforms = []

    def refuse(self, why: str):
        raise ValueError(iface_("Fluid simulator '{sim}', emitter '{name}': {why}").format(
            sim=self.sim.name, name=self.obj.name, why=why))

    def read_surface(self, depsgraph):
        self.vert, self.face = _mesh(self.obj, depsgraph)
        why = surface_refusal(self.vert, self.face)
        if why:
            self.refuse(why)
        self.volume = signed_volume(self.vert, self.face)
        self.size = float(np.ptp(self.vert, axis=0).max())
        if not np.isfinite(self.volume) or abs(self.volume) <= 1e-9 * self.size ** 3:
            self.refuse(iface_("its mesh is flat, so it has no inside to blow air from"))

    def read_frame(self, depsgraph, frame: int):
        matrix = _matrix(self.obj, depsgraph)
        linear = matrix[:, :3]
        turn = np.linalg.det(linear)
        if not np.isfinite(turn) or abs(turn) <= 1e-12 * np.linalg.norm(linear) ** 3:
            self.refuse(iface_("its scale is 0 at frame {frame}").format(frame=frame))
        if self.transforms and (turn < 0.0) != self.mirrored:
            self.refuse(iface_("it turns into its mirror image at frame {frame}").format(frame=frame))
        self.mirrored = turn < 0.0
        if self.transforms and self.shape_may_change:
            vert, face = _mesh(self.obj, depsgraph)
            if (vert.shape != self.vert.shape or not np.array_equal(face, self.face)
                    or np.abs(vert - self.vert).max() > 1e-4 * self.size):
                self.refuse(iface_(
                    "its shape changes at frame {frame}. An emitter may move, turn and scale, but "
                    "its mesh has to keep its shape").format(frame=frame))
        self.transforms.append(matrix)

    def entry(self, start_frame: int, fps: float) -> dict:
        from .encoder import check_frame_window, frame_to_time
        from .transform import _swap_axes

        row, start, end = self.emitter, 0.0, -1.0
        if row.use_frame_range:
            check_frame_window(
                iface_("Fluid simulator '{sim}', emitter '{name}'").format(
                    sim=self.sim.name, name=self.obj.name),
                row.frame_start, row.frame_end, start_frame)
            start = frame_to_time(row.frame_start, fps, start_frame)
            end = frame_to_time(row.frame_end, fps, start_frame)
        # Outward in the world: a mirroring matrix turns the faces over, and so
        # does a mesh whose normals all point inward.
        face = self.face
        if (self.volume < 0.0) != self.mirrored:
            face = face[:, ::-1]
        # Along the object's own Z, which the solver turns with the object.
        aimed = ({"velocity": (0.0, 0.0, row.speed), "follow": True} if row.aim == "OBJECT"
                 else {"velocity": _swap_axes(row.velocity)})
        return {
            "name": self.obj.name,
            "vert": self.vert,
            "face": np.ascontiguousarray(face, dtype=np.uint32),
            "transforms": np.array(self.transforms, dtype=np.float32),
            "t0": 0.0,
            "dt": 1.0 / float(fps),
            **aimed,
            "start": start,
            "end": end,
        }


def _triangles(obj, depsgraph) -> np.ndarray:
    """The corners of the triangles of *obj* where it is now, (n, 3, 3), in
    solver axes."""
    vert, face = _mesh(obj, depsgraph)
    matrix = _matrix(obj, depsgraph)
    placed = vert.astype(np.float64) @ matrix[:, :3].T + matrix[:, 3]
    return np.take(placed.astype(np.float32), face, axis=0)


def surface_objects(context, sim, groups):
    """``(influenced, emitters, walls)``: the objects whose triangles
    ``surfaces`` reads. No mesh is read here, so a kept answer can be compared
    against the selection it was made from."""
    from ..core.uuid_registry import get_object_by_uuid, object_index
    from .encoder import resolve_start_frame
    from .force_field import _evaluated_in_view_layer
    from .pc2 import has_static_deform_animation
    from .utils import _may_move
    from ..models.groups import get_addon_data

    start = resolve_start_frame(get_addon_data(context.scene).state)
    objects, still = [], []
    with object_index():
        for g in groups:
            for a in g.assigned_objects if g.fluid_sim_uuid == sim.uuid else ():
                obj = get_object_by_uuid(a.uuid) if a.included else None
                if obj is not None:
                    rests = g.object_type == "STATIC" and not (
                        len(a.static_ops) or has_static_deform_animation(obj) or _may_move(obj))
                    (still if rests else objects).append(obj)
        sources = [model.emitter_object(row) for row in sim.emitters
                   if not model.emitter_problem(context.scene, row)
                   and (not row.use_frame_range or row.frame_start <= start)]
    return tuple(
        [obj for obj in part
         if obj is not None and obj.type == "MESH" and _evaluated_in_view_layer(obj)]
        for part in (objects, sources, still))


def surfaces(context, sim, groups):
    """``(influenced, emitters, walls)``: the triangles of the objects of
    *groups* that *sim* influences, of its emitters that blow from the
    starting frame on, and of the influenced static objects at rest, where they
    are now. A static object that something may move counts as influenced: the
    solver takes it as one that moves."""
    return triangles_of(context, surface_objects(context, sim, groups), {})


def triangles_of(context, parts, read: dict):
    """The triangles of the objects of each of *parts*, one array a part. *read*
    holds those of objects read before by ``session_uid``, which are not read
    again, and is given every one of *parts*, as a piece of the arrays returned."""
    depsgraph = context.evaluated_depsgraph_get()
    out = []
    for part in parts:
        each = [read[obj.session_uid] if obj.session_uid in read else _triangles(obj, depsgraph)
                for obj in part]
        whole = np.concatenate([np.zeros((0, 3, 3), dtype=np.float32)] + each)
        first = 0
        for obj, triangles in zip(part, each):
            read[obj.session_uid] = whole[first:first + len(triangles)]
            first += len(triangles)
        out.append(whole)
    return tuple(out)


def cell_choice(sim, influenced, emitters, walls):
    """The cell size *sim* takes from the triangles (``fluid_grid.Choice``), or
    None when it is a value or there is no triangle."""
    from .fluid_grid import choose_cell

    if sim.cell_from != "TRIANGLE":
        return None
    return choose_cell(influenced, emitters, sim.cells_per_edge, sim.smallest_cell,
                       sim.object_share, sim.max_cells, sim.surface_cells, sim.levels, walls)


def _cell_size(context, sim, groups) -> float:
    if sim.cell_from != "TRIANGLE":
        return float(sim.cell_size)
    choice = cell_choice(sim, *surfaces(context, sim, groups))
    if choice is None:
        raise ValueError(iface_(
            "Fluid simulator '{sim}': its cell size is to come from the smallest triangle, and it "
            "influences no object with one. Pick it in a dynamics group, or set Cell Size From to "
            "Value").format(sim=sim.name))
    print(f"[ppf] fluid simulator '{sim.name}': {describe_choice(choice)}")
    return choice.cell


def describe_choice(choice) -> str:
    """The size and the rule that decided it, for the panel and the log."""
    return {
        "TRIANGLE": iface_("Cell Size {size} m, from the smallest triangle"),
        "SMALLEST_CELL": iface_("Cell Size {size} m, held by Smallest Cell"),
        "MAX_CELLS": iface_("Cell Size {size} m, held by Max Cells"),
    }[choice.rule].format(size=f"{choice.cell:.3g}")


def _influence(groups) -> dict:
    """The objects each simulator influences, by its uuid: their uuids, each
    with the diameter of its strands, or None for one that is no rod."""
    out: dict = {}
    for i, group in enumerate(groups):
        why = model.influence_problem(group)
        if why:
            raise ValueError(iface_("Dynamics group '{group}': {why}").format(
                group=group.name or iface_("Group {index}").format(index=i + 1), why=why))
        if group.fluid_sim_uuid:
            thick = float(group.strand_diameter) if group.object_type == "ROD" else None
            out.setdefault(group.fluid_sim_uuid, {}).update(
                (a.uuid, thick) for a in group.assigned_objects if a.included)
    return out


def check_welds(groups, stitches) -> None:
    """Refuse a weld between objects that are not in the same simulator. They
    are solved as one mesh, and the air would leak through its seam. *stitches*
    are the PARAM payload's ``cross_stitch`` entries."""
    from .uuid_registry import get_object_by_uuid

    group_of = {a.uuid: group for group in groups for a in group.assigned_objects if a.included}
    for entry in stitches:
        pair = [entry["source_uuid"], entry["target_uuid"]]
        if not entry.get("weld") or not all(uid in group_of for uid in pair):
            continue
        a, b = (group_of[uid] for uid in pair)
        if a.fluid_sim_uuid == b.fluid_sim_uuid:
            continue
        name_a, name_b = (get_object_by_uuid(uid).name for uid in pair)
        sim_a, sim_b = (g.fluid_sim or iface_("none") for g in (a, b))
        raise ValueError(iface_(
            "'{a}' and '{b}' are welded into one mesh, but their groups are not influenced by the "
            "same fluid simulator ('{a}': {sim_a}, '{b}': {sim_b}). Pick one simulator for both, or "
            "clear it for both").format(a=name_a, b=name_b, sim_a=sim_a, sim_b=sim_b))


def encode_steps(context, groups, state, start_frame: int, frame_count: int, fps: float):
    """The PARAM payload's ``fluid_sim`` entry, or None without a simulator.

    Generates steps of one frame each; the scene is on *start_frame* on entry
    and is put back there."""
    from .encoder.steps import restore_frame
    from .force_field import _evaluated_in_view_layer

    _PARTS.clear()
    influence = _influence(groups)
    if not len(state.fluid_sims):
        return None
    scene = context.scene
    depsgraph = context.evaluated_depsgraph_get()
    emitters: dict = {}
    facts = model.SceneFacts(scene)
    # While the scene is on the starting frame.
    cell_size = {sim.uuid: _cell_size(context, sim, groups) for sim in state.fluid_sims}
    for sim in state.fluid_sims:
        for row in sim.emitters:
            why = model.emitter_problem(scene, row, facts)
            if why:
                raise ValueError(iface_("Fluid simulator '{sim}', emitter '{name}': {why}").format(
                    sim=sim.name, name=model.emitter_name(row), why=why))
            emitter = _Emitter(sim, row, model.emitter_object(row))
            if not _evaluated_in_view_layer(emitter.obj):
                emitter.refuse(iface_("it is disabled in the viewport or in the view layer, so its "
                                      "motion cannot be read. Enable it"))
            emitter.read_surface(depsgraph)
            emitter.read_frame(depsgraph, start_frame)
            emitters.setdefault(sim.uuid, []).append(emitter)
    yield
    moving = [e for part in emitters.values() for e in part if e.moves]
    if moving:
        current = scene.frame_current, scene.frame_subframe
        try:
            for frame in range(int(start_frame) + 1, int(start_frame) + max(1, int(frame_count))):
                scene.frame_set(frame)
                depsgraph = context.evaluated_depsgraph_get()
                for emitter in moving:
                    emitter.read_frame(depsgraph, frame)
                yield
        finally:
            restore_frame(scene, *current)

    from .transform import _swap_axes

    sims = []
    for sim in state.fluid_sims:
        entries = [e.entry(start_frame, fps) for e in emitters.get(sim.uuid, ())]
        for entry in entries:
            _PARTS.append((
                iface_("Emitter '{name}'").format(name=entry["name"]),
                int(sum(entry[key].nbytes for key in ("vert", "face", "transforms")))))
        sims.append({
            "name": sim.name,
            "cell_size": cell_size[sim.uuid],
            "max_cells": int(sim.max_cells),
            "air_density": float(sim.air_density),
            "wind": _swap_axes(sim.wind),
            "vorticity": float(sim.vorticity),
            "detail": float(sim.detail),
            "surface_cells": int(sim.surface_cells),
            "levels": int(sim.levels),
            "rebuild_every": int(sim.rebuild_every),
            "max_iterations": int(sim.max_iterations),
            # The number typed: the property's nearest one may lie just past the
            # range the solver takes.
            "residual": float(str(np.float32(sim.residual))),
            "residual_speed": float(sim.residual_speed),
            "sweeps": int(sim.sweeps),
            "stop_unsolved": bool(sim.stop_unsolved),
            "two_way": bool(sim.two_way),
            "objects": list(influence.get(sim.uuid, {})),
            "strand_diameter": {
                uid: thick for uid, thick in influence.get(sim.uuid, {}).items()
                if thick is not None},
            "emitters": entries,
        })
    return {"sims": sims}
