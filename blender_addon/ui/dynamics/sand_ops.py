# File: sand_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Convert a closed solid MESH into a "particle mesh": a faceless mesh of
# N loose vertices (grain centers) plus a Geometry-Nodes "Particle Mesh"
# modifier that renders each vertex as a sphere (Mesh to Points). This is
# the SAND group's input representation. The seeding logic (BVH
# closest-surface erosion) mirrors the validated prototype.

import bmesh  # pyright: ignore
import bpy  # pyright: ignore
import numpy as np
from ...i18n.text import iface_
from bpy.types import Operator  # pyright: ignore
from mathutils import Vector  # pyright: ignore
from mathutils.bvhtree import BVHTree  # pyright: ignore
from ...core.availability import refuse_when_unavailable
from ...core.op_reports import told
from ...core.selection import active_object
from ...core.stepped import drain, in_thread
from ...core.stepped_op import SteppedOperator
from .utils import dialog_target_changed, unregister_classes


# Poisson-disk seeding constants. Grains are placed by blue-noise elimination
# with a minimum center-to-center separation of
# 2*radius*(1 + POISSON_MARGIN) + extra_spacing, so two grains never start
# inside each other's contact radius (the solver's barrier is undefined there
# and an overlapping cloud is rejected at init) and the user controls density
# directly via extra_spacing. Candidates come from a jittered grid CAND_PER_CELL
# times finer than the separation along each axis, which gives the elimination
# enough well-distributed candidates to pack the volume fully without the huge
# counts random dart-throwing would need. MAX_CANDIDATES caps the cost.
POISSON_MARGIN = 0.05
CAND_PER_CELL = 2.5
MAX_CANDIDATES = 2_500_000
# The size is refused before any work. A unit cube at the schema minimum radius
# asks for 2.4 million grains and minutes of work; a larger box at that radius
# exhausts memory. The cap is on the estimated grain count (about 1.41 / r_min^3 per
# unit of volume, the densest packing) and on the cells along one axis. The
# largest scene in the repo (the Sand examples and scenarios) holds ten
# thousand grains; the cap sits a hundred times above that and below the
# point where a script waits minutes for one conversion.
MAX_GRAINS = 1_000_000
MAX_AXIS_CELLS = 1_000_000
# Points handled between two yields, and the most in one search tree: balancing
# a tree is a single call that grows with it (30 ms for 100,000 points).
_STEP_POINTS = 1024
_TREE_POINTS = 50_000


class _Neighbors:
    """The candidates within a distance of a point, from search trees over
    slabs of them along the longest axis, each small enough to be balanced
    between two redraws. They find what one tree over all of them finds."""

    def __init__(self, points):
        self._points = points
        self._trees = []  # (lowest, highest coordinate along the axis, tree)
        self._axis = 0

    def build_steps(self):
        from mathutils.kdtree import KDTree

        points = self._points
        if not len(points):
            return
        self._axis = int(np.argmax(np.ptp(points, axis=0)))
        along = points[:, self._axis]
        order = yield from in_thread(lambda: np.argsort(along, kind="stable"), len(points))
        for start in range(0, len(order), _TREE_POINTS):
            slab = order[start:start + _TREE_POINTS]
            ends = along[slab[0]], along[slab[-1]]
            # Balancing takes the square of the count on points in sorted order.
            slab = np.random.default_rng(0).permutation(slab)
            tree = KDTree(len(slab))
            for at in range(0, len(slab), _STEP_POINTS):
                part = slab[at:at + _STEP_POINTS]
                for index, co in zip(part.tolist(), points[part].tolist()):
                    tree.insert(co, index)
                yield
            tree.balance()
            self._trees.append((float(ends[0]), float(ends[1]), tree))
            yield

    def within(self, co, distance):
        """The index of every candidate within *distance* of *co*."""
        # A little past the distance: each tree decides in single precision.
        reach = distance * 1.001
        at = co[self._axis]
        for low, high, tree in self._trees:
            if low - reach <= at <= high + reach:
                for _co, index, _distance in tree.find_range(co, distance):
                    yield index


def seed_inside_eroded(obj, radius, extra_spacing, rng_seed=0):
    """:func:`seed_steps` in one call."""
    return drain(seed_steps(obj, radius, extra_spacing, rng_seed))


def seed_steps(obj, radius, extra_spacing, rng_seed=0, job=None):
    """Fill ``obj`` with non-overlapping grains of ``radius`` at a chosen spacing.

    Grains are placed by Poisson-disk (blue-noise) elimination with a minimum
    center-to-center separation of ``2*radius*(1 + POISSON_MARGIN) +
    extra_spacing``: ``extra_spacing == 0`` packs them as tightly as the
    non-overlap rule allows, larger values give a looser, sparser cloud. There
    is no grid-alignment artifact, and the grain count is simply whatever fills
    the volume at that separation. A BVH closest-surface sign test with an
    erosion margin of ``radius`` keeps every grain sphere inside the surface.
    Returns ``(cloud, stats)`` where ``cloud`` is an (N, 3) float32 array of
    local-space positions.
    """
    dg = bpy.context.evaluated_depsgraph_get()
    # Seed in WORLD space. The solver consumes world-space vertices and a world
    # contact offset, so the non-overlap separation must hold AFTER the object's
    # transform is applied. Seeding in local space lets a non-unit (or
    # non-uniform) object scale shrink the world spacing below 2*radius, so the
    # cloud is rejected at init. Building the BVH and candidate grid from
    # world-space geometry makes r_min and the erosion correct for any scale;
    # the kept points are mapped back to local at the end so the object's
    # matrix_world re-applies to land them exactly where they were seeded.
    world = obj.matrix_world
    bm = bmesh.new()
    bm.from_object(obj, dg)
    bm.transform(world)
    bvh = BVHTree.FromBMesh(bm)
    co = (
        np.array([v.co[:] for v in bm.verts], np.float32)
        if bm.verts
        else np.zeros((0, 3), np.float32)
    )
    bm.free()
    co = co.reshape(-1, 3)
    mn = co.min(0)
    mx = co.max(0)

    # Probe a point far outside the bounding box to learn the surface
    # orientation. If the nearest normal points away from the probe the
    # mesh has inverted normals; the sign flip keeps the inside test valid.
    far = Vector(
        (
            float(mx[0]) + (float(mx[0]) - float(mn[0])) + 1.0,
            (float(mn[1]) + float(mx[1])) * 0.5,
            (float(mn[2]) + float(mx[2])) * 0.5,
        )
    )
    loc, nrm, idx, d = bvh.find_nearest(far)
    sign = -1.0 if (far - loc).dot(nrm) < 0 else 1.0
    fn = bvh.find_nearest

    def inside_steps(pts):
        """BVH sign test + erosion: keep grains whose whole sphere is inside."""
        keep = np.zeros(len(pts), bool)
        for i in range(len(pts)):
            if i % _STEP_POINTS == 0:
                yield
            p = pts[i]
            lc, nr, ix, dd = fn((float(p[0]), float(p[1]), float(p[2])))
            if lc is None:
                continue
            if (
                sign * ((p[0] - lc[0]) * nr[0] + (p[1] - lc[1]) * nr[1] + (p[2] - lc[2]) * nr[2]) < 0
                and dd >= radius
            ):
                keep[i] = True
        return keep

    rng = np.random.default_rng(rng_seed)

    # Minimum grain separation: the non-overlap floor plus the user's extra gap.
    r_min = 2.0 * radius * (1.0 + POISSON_MARGIN) + max(float(extra_spacing), 0.0)

    # Candidate cloud: a jittered grid finer than r_min, so the elimination
    # below has enough well-distributed candidates to pack the volume fully
    # (far fewer than random dart-throwing needs for the same fill).
    g = r_min / CAND_PER_CELL
    axes = [np.arange(mn[i] + 0.5 * g, mx[i], g) for i in range(3)]
    shape = tuple(len(axis) for axis in axes)
    total = shape[0] * shape[1] * shape[2]

    def candidates():
        # The cells are drawn by index and only those drawn are built: a radius
        # small against the box asks for more cells than memory holds, and the
        # cap has to apply before any of them exists.
        picked = (
            rng.choice(total, MAX_CANDIDATES, replace=False)
            if total > MAX_CANDIDATES
            else np.arange(total)
        )
        cells = np.unravel_index(picked, shape) if total else (picked,) * 3
        cand = np.stack(
            [axis[cell] for axis, cell in zip(axes, cells, strict=True)], 1
        ).astype(np.float32)
        cand += (rng.random(cand.shape, np.float32) - 0.5) * g
        return cand, rng.permutation(len(cand))

    yield
    cand, visits = yield from in_thread(candidates, total)

    # Poisson-disk elimination: visit candidates in random order; keep one only
    # if no already-kept candidate lies within r_min, and reject every
    # undecided candidate inside its r_min ball. The kept set is a blue-noise
    # sample with guaranteed minimum separation r_min. mathutils' KD-tree does
    # the neighbor search in C so the Python loop is one pass over the candidates.
    n_cand = len(cand)
    neighbors = _Neighbors(cand)
    yield from neighbors.build_steps()

    state = np.zeros(n_cand, np.int8)  # 0 undecided, 1 kept, -1 rejected
    kept = []
    for start in range(0, n_cand, _STEP_POINTS):
        if job is not None:
            job.progress = 0.9 * start / n_cand
        for i in visits[start:start + _STEP_POINTS].tolist():
            if state[i]:
                continue
            state[i] = 1
            kept.append(i)
            if len(kept) % 64 == 0:
                yield
            for j in neighbors.within(cand[i].tolist(), r_min):
                if state[j] == 0:
                    state[j] = -1
        yield
    pts = cand[kept]

    pts = pts[(yield from inside_steps(pts))]
    # Map the world-space seed points back to local so obj.data stores local
    # vertices; the encoder re-applies obj.matrix_world to recover the exact
    # world positions (with their guaranteed >= r_min world separation).
    winv = np.array(world.inverted())
    local = pts.astype(np.float64) @ winv[:3, :3].T + winv[:3, 3]
    return local.astype(np.float32), dict(
        inverted=sign < 0,
        candidates=n_cand,
        kept=len(kept),
        final=len(local),
        r_min=r_min,
    )


def _build_sand_material():
    """Create (or reuse) the Sand material with per-grain color variation."""
    mat = bpy.data.materials.get("Sand")
    if mat is not None:
        return mat
    mat = bpy.data.materials.new("Sand")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        return mat
    bsdf.inputs["Roughness"].default_value = 0.85

    # Point Info > Random -> Color Ramp -> Base Color drives per-grain
    # color variation so the cloud does not look like a flat blob.
    pinfo = nt.nodes.new("GeometryNodePointInfo") if hasattr(
        bpy.types, "GeometryNodePointInfo"
    ) else None
    if pinfo is None:
        # Point Info is a geometry-node-only node; in the shader graph the
        # equivalent per-instance random is an Object Info > Random output.
        # Fall back to that so the material still varies per grain.
        pinfo = nt.nodes.new("ShaderNodeObjectInfo")
        random_socket = pinfo.outputs.get("Random")
    else:
        random_socket = pinfo.outputs.get("Random")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    el = ramp.color_ramp.elements
    el[0].color = (0.72, 0.55, 0.32, 1.0)
    el[1].color = (0.88, 0.74, 0.46, 1.0)
    if random_socket is not None:
        nt.links.new(random_socket, ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _build_particle_mesh_node_group(grain_radius, material):
    """Create a ParticleMesh geometry node group for one conversion."""
    # A group of its own per conversion: the grain radius is baked into it,
    # and another object's modifier may use the group an earlier conversion
    # made, which removing it would unlink. Only the groups nothing uses (an
    # earlier conversion's object is gone) are cleared away first.
    for old_ng in [g for g in bpy.data.node_groups
                   if g.name.startswith("ParticleMesh") and g.users == 0 and not g.use_fake_user]:
        bpy.data.node_groups.remove(old_ng)
    ng = bpy.data.node_groups.new("ParticleMesh", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nd = ng.nodes
    lk = ng.links
    gi = nd.new("NodeGroupInput")
    go = nd.new("NodeGroupOutput")
    m2p = nd.new("GeometryNodeMeshToPoints")
    sm = nd.new("GeometryNodeSetMaterial")
    for sset in m2p.inputs:
        if sset.name == "Radius" and hasattr(sset, "default_value"):
            sset.default_value = grain_radius
    for sset in sm.inputs:
        if sset.name == "Material":
            sset.default_value = material
    lk.new(gi.outputs[0], m2p.inputs[0])
    lk.new(m2p.outputs[0], sm.inputs[0])
    lk.new(sm.outputs[0], go.inputs[0])
    return ng


def build_and_commit_particle_mesh(obj, radius, extra_spacing=0.0, rng_seed=0):
    """:func:`particle_mesh_steps` in one call."""
    return drain(particle_mesh_steps(obj, radius, extra_spacing, rng_seed))


def particle_mesh_steps(obj, radius, extra_spacing=0.0, rng_seed=0, job=None):
    """Seed grains inside ``obj`` and commit the particle-mesh representation.

    ``radius`` is the user-chosen grain radius and the single
    locked source of truth for both the rendered sphere and the contact skin;
    ``extra_spacing`` is the gap added beyond touching (0 = densest). The grain
    count is whatever fills the volume at that separation. Replaces ``obj.data``
    with a faceless mesh of N loose vertices, adds the "Particle Mesh"
    geometry-nodes modifier, and stamps the ``particle_mesh`` /
    ``seed_count`` / ``grain_radius`` custom properties. Returns N. When no
    grain fits, returns 0 and writes nothing. Everything is written in the
    last step, so a canceled run leaves the object as it was.
    """
    cloud, _stats = yield from seed_steps(obj, radius, extra_spacing, rng_seed, job)
    if not len(cloud):
        return 0
    grain_radius = float(radius)

    nm = bpy.data.meshes.new(obj.name + "_particles")
    n = len(cloud)
    nm.vertices.add(n)
    nm.vertices.foreach_set("co", cloud.ravel())
    nm.update()
    # Built before the object's mesh is replaced: a failure here leaves the
    # object as it was, and one after the swap puts its mesh back.
    try:
        mat = _build_sand_material()
        ng = _build_particle_mesh_node_group(grain_radius, mat)
    except BaseException:
        bpy.data.meshes.remove(nm)
        raise
    from ...core.pc2 import PARTICLE_MESH_MODIFIER_NAME
    old = obj.data
    obj.data = nm
    keys = ("particle_mesh", "seed_count", "grain_radius")
    kept_props = {k: obj[k] for k in keys if k in obj}
    mod = None
    added = False
    previous_group = None
    try:
        mod = obj.modifiers.get(PARTICLE_MESH_MODIFIER_NAME)
        if mod is None or mod.type != "NODES":
            mod = obj.modifiers.new(PARTICLE_MESH_MODIFIER_NAME, "NODES")
            added = True
        previous_group = mod.node_group
        mod.node_group = ng
        obj["particle_mesh"] = 1
        obj["seed_count"] = n
        obj["grain_radius"] = grain_radius
    except BaseException:
        # Everything this call wrote is taken back: the mesh, the modifier it
        # added or the group it set, the properties, the new group.
        obj.data = old
        bpy.data.meshes.remove(nm)
        if mod is not None and not added:
            mod.node_group = previous_group
        if mod is not None and added:
            obj.modifiers.remove(mod)
        for k in keys:
            if k in kept_props:
                obj[k] = kept_props[k]
            elif k in obj:
                del obj[k]
        if ng.users == 0:
            bpy.data.node_groups.remove(ng)
        raise
    if old.users == 0:
        bpy.data.meshes.remove(old)
    # The group this object's own modifier used before, when nothing else does.
    if previous_group is not None and previous_group is not ng and previous_group.users == 0:
        bpy.data.node_groups.remove(previous_group)
    if job is not None:
        job.wrote = True
    return n


def _is_convertible_solid_mesh(obj):
    """True if ``obj`` is a SELECTED closed-ish solid MESH eligible for conversion.

    Requires the object to be selected (not merely the lingering active object),
    a MESH with faces, and not already a particle mesh. ``select_get`` is guarded
    so an object outside the active view layer never raises.
    """
    if obj is None or obj.type != "MESH":
        return False
    try:
        selected = obj.select_get()
    except RuntimeError:
        selected = False
    return (
        selected
        and len(obj.data.polygons) > 0
        and not obj.get("particle_mesh")
    )


def particle_mesh_refusal(obj, grain_radius=None, extra_spacing=0.0):
    """Why the seeding cannot fill ``obj``, or None.

    The button and the conversion tool both look at the mesh's faces, but the
    seeding reads the EVALUATED mesh in world space, so a modifier that leaves
    no face, a zero scale or an open Edit Mode passes that look and has
    nothing to seed. With ``grain_radius`` the answer also refuses a size the
    seeding cannot finish: the estimate is made from the evaluated world-space
    volume and bounding box, before a single grain exists.
    """
    if obj.data.is_editmode:
        return iface_("Leave Edit Mode before converting")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    if not obj.evaluated_get(depsgraph).is_evaluated:
        return iface_(
            "The object is disabled in viewports or excluded from the view "
            "layer, so its shape cannot be read. Enable it first"
        )
    if obj.matrix_world.determinant() == 0.0:
        return iface_("The object's scale is zero, so it encloses no volume")
    bm = bmesh.new()
    bm.from_object(obj, bpy.context.evaluated_depsgraph_get())
    faces = len(bm.faces)
    if faces and grain_radius is not None:
        bm.transform(obj.matrix_world)
        volume = abs(bm.calc_volume(signed=True))
        lows = [min(v.co[i] for v in bm.verts) for i in range(3)]
        highs = [max(v.co[i] for v in bm.verts) for i in range(3)]
    bm.free()
    if not faces:
        return iface_("The modifiers leave no face to fill")
    if grain_radius is None:
        return None
    r_min = 2.0 * grain_radius * (1.0 + POISSON_MARGIN) + max(extra_spacing, 0.0)
    estimate = volume * 1.4143 / r_min**3
    if estimate > MAX_GRAINS:
        return iface_(
            "Too many grains: about {estimate} would fit (at most {cap} are "
            "allowed). Raise the grain radius or the extra spacing"
        ).format(estimate=f"{estimate:.3g}", cap=f"{MAX_GRAINS:,}")
    cells = max((hi - lo) / (r_min / CAND_PER_CELL) for lo, hi in zip(lows, highs))
    if cells > MAX_AXIS_CELLS:
        return iface_(
            "The object is {cells} candidate cells long at this grain size "
            "(at most {cap} are allowed). Raise the grain radius or the "
            "extra spacing"
        ).format(cells=f"{cells:.3g}", cap=f"{MAX_AXIS_CELLS:,}")
    return None


# [node] action.convert_to_particle_mesh
# [feature] op:ppf.convert_to_particle_mesh
@refuse_when_unavailable
class OBJECT_OT_ConvertToParticleMesh(SteppedOperator, Operator):
    """Replace this solid mesh with a faceless cloud of loose vertices
    (grain centers) plus a render-only Particle Mesh modifier. Destructive:
    the original faces are discarded."""

    bl_idname = "ppf.convert_to_particle_mesh"
    bl_label = "Convert To Solid Particle Mesh"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_ConvertToParticleMesh.opened_for
    opened_for: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_ConvertToParticleMesh.grain_radius
    grain_radius: bpy.props.FloatProperty(
        name="Grain Radius",
        description=(
            "Physical grain radius (also the contact skin). Locked after "
            "conversion, since the non-overlapping spacing is derived from it."
        ),
        default=0.05,
        min=1e-5,
        soft_max=1.0,
        precision=5,
        unit="LENGTH",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_ConvertToParticleMesh.extra_spacing
    extra_spacing: bpy.props.FloatProperty(
        name="Extra Spacing",
        description=(
            "Gap added between grains beyond touching. 0 packs them as densely "
            "as non-overlap allows; larger values give a looser, sparser cloud. "
            "The grain count is whatever fills the volume at this spacing."
        ),
        default=0.0,
        min=0.0,
        soft_max=1.0,
        precision=5,
        unit="LENGTH",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_ConvertToParticleMesh.rng
    rng: bpy.props.IntProperty(
        name="Random Seed",
        default=0,
        min=0,
    )  # pyright: ignore

    @classmethod
    def poll(cls, context):
        from ...mesh_ops.cleaning_ops import poll_mesh_edit

        # The conversion discards the faces, which a bake or a capture reading
        # the mesh across timer ticks would record as another topology.
        return _is_convertible_solid_mesh(active_object(context)) and poll_mesh_edit(cls)

    def invoke(self, context, event):
        self._from_ui = True
        self.opened_for = str(active_object(context).session_uid)
        return context.window_manager.invoke_props_dialog(self, width=480)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "grain_radius")
        layout.prop(self, "extra_spacing")
        # [feature] hint:OBJECT_OT_ConvertToParticleMesh.grains_fill_the_volume_at_radius
        layout.label(
            text="Grains fill the volume at radius + spacing (count is the result).",
            icon="INFO",
        )
        layout.prop(self, "rng")
        warn = layout.column()
        warn.alert = True
        # [feature] hint:OBJECT_OT_ConvertToParticleMesh.destructive_original_faces_are_discarded
        warn.label(text="Destructive: original faces are discarded", icon="ERROR")
        # [feature] hint:OBJECT_OT_ConvertToParticleMesh.and_replaced_by_a_loose_vertex
        warn.label(text="and replaced by a loose-vertex particle cloud.")

    def steps(self, context, job):
        obj = active_object(context)
        if dialog_target_changed(self, str(obj.session_uid) if obj else "none"):
            return {"CANCELLED"}
        if not _is_convertible_solid_mesh(obj):
            # [feature] msg:OBJECT_OT_ConvertToParticleMesh.active_object_must_be_a_solid
            self.report({"ERROR"}, iface_("Active object must be a solid mesh with faces"))
            return {"CANCELLED"}
        refusal = particle_mesh_refusal(obj, self.grain_radius, self.extra_spacing)
        if refusal:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}

        n = yield from particle_mesh_steps(
            obj, self.grain_radius, self.extra_spacing, rng_seed=self.rng, job=job
        )
        if n < 1:
            # [feature] msg:OBJECT_OT_ConvertToParticleMesh.no_grains_fit_reduce_the_grain
            told(self).report(
                {"ERROR"},
                iface_("No grains fit; reduce the grain radius or the extra spacing"),
            )
            return {"CANCELLED"}
        # [feature] msg:OBJECT_OT_ConvertToParticleMesh.converted_to_grain_s
        self.report(
            {"INFO"},
            iface_("Converted '{name}' to {count} grain(s)").format(name=obj.name, count=n),
        )
        return {"FINISHED"}


classes = (OBJECT_OT_ConvertToParticleMesh,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    unregister_classes(classes)
