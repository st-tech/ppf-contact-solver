# File: mesh_ops/turn_edge_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Turned edges: a hem, a neckline or the edge of a collar, where the cloth is
# turned back and lies double. The finished view draws them thick and round.
#
# They are held on the mesh of the piece, in edge attributes: how wide the
# turned part is, in meters (0 for a plain cut edge), and how many layers thick
# it is. A third one tells which of them are stiffer in the solve too. Blender
# keeps them with their edges through undo and a subdivision.

import bpy  # pyright: ignore
import numpy as np
from bpy.props import BoolProperty, FloatProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core import finished, fold_lines, selection
from ..core.availability import refuse_when_unavailable
from ..core.linked_data import linked_data_refusal
from ..core.numpy_mesh_utils import edge_vertex_indices
from ..i18n.text import iface_
from . import seam_ops

WIDTH, LAYERS, STIFF = "ppf_turned_width", "ppf_turned_layers", "ppf_turned_stiff"
# The layers are below zero where the piece is turned over and shows its inside.
# A hem of 25 mm, and what two layers of cloth come to.
WIDE, THICK = 0.025, 2.0


def _held(mesh) -> list:
    """The three attributes of *mesh*, or None for one that is not there."""
    held = [mesh.attributes.get(name) for name in (WIDTH, LAYERS, STIFF)]
    for a in held:
        if a is not None and (a.domain != "EDGE" or a.data_type != "FLOAT"):
            raise ValueError(iface_(
                "The attribute '{attribute}' of '{mesh}' is not a value of its edges; rename or remove it"
            ).format(attribute=a.name, mesh=mesh.name))
    return held


def read(obj) -> tuple:
    """``(edges, widths, layers, stiff)`` of the turned edges of mesh *obj*, the
    edges as vertex pairs ``(N, 2)``. The layers are below zero where the piece is
    turned over, and *stiff* is 1 where they count in the solve. Reads what Edit
    Mode shows."""
    seam_ops._sync_edit(obj)
    mesh = obj.data
    held = _held(mesh)
    if None in held[:2]:
        return np.empty((0, 2), dtype=np.int64), np.empty(0), np.empty(0), np.empty(0)
    if obj.mode == "EDIT":
        import bmesh  # pyright: ignore

        bm = bmesh.from_edit_mesh(mesh)
        kinds = [bm.edges.layers.float.get(name) for name in (WIDTH, LAYERS, STIFF)]
        bm.verts.index_update()
        ends = np.array([[v.index for v in e.verts] for e in bm.edges], dtype=np.int64).reshape(-1, 2)
        wide, layers, stiff = np.array([[0.0 if kind is None else e[kind] for kind in kinds]
                                        for e in bm.edges]).reshape(-1, 3).T
    else:
        wide, layers, stiff = (np.zeros(len(mesh.edges), dtype=np.float32) for _ in range(3))
        for a, value in zip(held, (wide, layers, stiff)):
            if a is not None:
                a.data.foreach_get("value", value)
        ends = edge_vertex_indices(mesh)
    on = np.flatnonzero(wide > 0.0)
    return (ends[on].astype(np.int64), *(value[on].astype(np.float64) for value in (wide, layers, stiff)))


def solve_strips(obj) -> list:
    """The turned edges of *obj* that count in the solve, as ``(edges, width,
    layers, held)`` of ``core/seam_layers``: the cloth is folded at the edge."""
    edges, wide, layers, stiff = read(obj)
    on = stiff > 0.5
    kinds = np.stack([wide, np.abs(layers)], axis=1)
    return [(edges[on & (kinds == kind).all(axis=1)], float(kind[0]), float(kind[1]), "FOLD")
            for kind in np.unique(kinds[on], axis=0)]


def free_edges(scene, obj, pairs=None) -> list:
    """The cut edges of *obj* that no seam joins, as runs of two vertices. A
    caller with many pieces reads the seams once and hands them in as *pairs*
    (``finished_ops._sewn_pairs``)."""
    from . import finished_ops

    sewn = set()
    for _pair, seams, source, target in finished_ops._sewn_pairs(scene) if pairs is None else pairs:
        for seam in seams:
            for side, piece in (("a", source), ("b", target)):
                if piece is obj:
                    sewn |= {(min(e), max(e)) for e in zip(seam[side][:-1], seam[side][1:])}
    seam_ops._sync_edit(obj)
    return [list(e) for e in sorted(finished.boundary(*finished_ops._mesh_arrays(obj))[0] - sewn)]


def turn(scene, obj, runs, width=WIDE, layers=THICK, turned_over=False, stiffen=False) -> int:
    """Turn the cut edges along *runs*, lists of vertices of *obj* in order, back
    by *width* meters, *layers* thick. 0 makes them plain again. *turned_over*: the
    piece shows its inside there, as a collar does. *stiffen*: the layers make the
    cloth stiffer in the solve too. Returns how many edges *runs*
    name. Raises ValueError and writes nothing when refused."""
    from . import finished_ops

    seam_ops._require_writable(scene)
    if not 0.0 <= width <= 1.0 or not 1.0 <= layers <= 10.0:
        raise ValueError(iface_("A turned edge is up to 1 m wide, and 1 to 10 layers thick"))
    if obj.type != "MESH":
        raise ValueError(iface_("Turned edges need a mesh"))
    linked = linked_data_refusal([obj])
    if linked:
        raise ValueError(linked)
    seam_ops._sync_edit(obj)
    wanted = {(min(e), max(e)) for e in fold_lines.run_edges(runs)}
    borders = finished.boundary(*finished_ops._mesh_arrays(obj))[0]
    strange = sorted(wanted - borders) if width else ()
    if strange or not wanted:
        if not wanted:
            raise ValueError(iface_("A run is two or more vertices of '{name}' in order").format(name=obj.name))
        raise ValueError(iface_("The edge {a}-{b} of '{object}' is no cut edge, so it cannot be turned").format(
            a=strange[0][0], b=strange[0][1], object=obj.name))
    mesh = obj.data
    held = _held(mesh)
    values = {WIDTH: float(width), LAYERS: float(-layers if turned_over else layers) if width else 0.0}
    if held[2] is not None or stiffen and width:
        values[STIFF] = float(bool(stiffen and width))
    if obj.mode == "EDIT":
        import bmesh  # pyright: ignore

        bm = bmesh.from_edit_mesh(mesh)
        kinds = bm.edges.layers.float
        for name in values:             # a new layer makes the ones held before stale
            if kinds.get(name) is None:
                kinds.new(name)
        bm.verts.index_update()
        bm.edges.ensure_lookup_table()
        for e in bm.edges:
            if tuple(sorted(v.index for v in e.verts)) in wanted:
                for name, value in values.items():
                    e[kinds[name]] = value
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        seam_ops._sync_edit(obj)
    elif width or None not in held[:2]:
        ends = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", ends)
        on = [k for k, e in enumerate(ends.reshape(-1, 2).tolist()) if (min(e), max(e)) in wanted]
        for name, value in values.items():
            data = (mesh.attributes.get(name) or mesh.attributes.new(name, "FLOAT", "EDGE")).data
            for k in on:
                data[k].value = value
        mesh.update_tag()
    finished_ops.update_look(scene)
    return len(wanted)


def described(obj) -> list:
    """The turned edges of *obj* as ``{"vertices", "width", "layers",
    "turned_over", "stiffen"}``, one for each run of connected edges turned alike."""
    edges, *values = read(obj)
    kinds = np.round(np.stack(values, axis=1), 5)
    out = []
    for kind in np.unique(kinds, axis=0):
        some = edges[(kinds == kind).all(axis=1)]
        out += [{"vertices": run, "width": float(kind[0]), "layers": abs(float(kind[1])), "turned_over": bool(kind[1] < 0.0),
                 "stiffen": bool(kind[2] > 0.5)}
                for run, _angle in fold_lines.lines(some, np.zeros(len(some)))]
    return out


class _TurnOperator(Operator):
    """Base of the operators that change the selected cut edges."""

    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        obj = selection.active_object(context)
        if obj is None or obj.type != "MESH" or selection.mode(context) != "EDIT_MESH":
            cls.poll_message_set("In Edit Mode, select the cut edges to turn")
            return False
        return seam_ops._poll(cls)

    def run_on_selection(self, context, width, layers, turned_over=False, stiffen=False) -> set:
        obj = selection.active_object(context)
        runs = [seam_ops.seam_chain(*run) for run in seam_ops.chains_from_selection(obj)]
        if not runs:
            # [feature] msg:_TurnOperator.select_the_cut_edges_to_turn
            self.report({"ERROR"}, iface_("Select the cut edges to turn"))
            return {"CANCELLED"}
        try:
            turn(context.scene, obj, runs, width, layers, turned_over, stiffen)
        except ValueError as exc:
            return seam_ops._fail(self, exc)
        return {"FINISHED"}


# [node] turn_edge, turn_edge.runs, turn_edge.width, turn_edge.layers, turn_edge.turned_over, turn_edge.stiffen
# [feature] op:object.tailor_turn_edge
@refuse_when_unavailable
class OBJECT_OT_TailorTurnEdge(_TurnOperator):
    """Turn the selected cut edges back, as a hem or the edge of a collar. The finished view shows them thick and round"""

    bl_idname = "object.tailor_turn_edge"
    bl_label = "Turned Edge"

    # [feature] prop:OBJECT_OT_TailorTurnEdge.width
    width: FloatProperty(
        name="Width", default=WIDE, min=0.001, soft_max=0.1, max=1.0, unit="LENGTH", precision=3, step=0.1,
        description="How wide the part that is turned back is",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorTurnEdge.layers
    layers: FloatProperty(
        name="Layers", default=THICK, min=1.0, max=10.0, precision=1, step=10,
        description="How many times as thick as the cloth it is",
    )  # pyright: ignore
    # [feature] prop:OBJECT_OT_TailorTurnEdge.turned_over
    turned_over: BoolProperty(
        name="Turned Over", default=False,
        description="The piece is turned over here and shows its inside, as a collar does. The step is then faint on that side",
    )  # pyright: ignore

    # [feature] prop:OBJECT_OT_TailorTurnEdge.stiffen
    stiffen: BoolProperty(
        name="Stiffen in Solve", default=False,
        description=(
            "The simulation makes the cloth as stiff here as its layers together are. "
            "It is the stiffness of the layers, not a flap that hangs or lifts"
        ),
    )  # pyright: ignore

    def execute(self, context):
        return self.run_on_selection(context, self.width, self.layers, self.turned_over, self.stiffen)


# [node] turn_edge.width
# [feature] op:object.tailor_plain_edge
@refuse_when_unavailable
class OBJECT_OT_TailorPlainEdge(_TurnOperator):
    """Make the selected turned edges plain cut edges again"""

    bl_idname = "object.tailor_plain_edge"
    bl_label = "Remove Turned Edge"

    def execute(self, context):
        return self.run_on_selection(context, 0.0, 1.0)


_CLASSES = (OBJECT_OT_TailorTurnEdge, OBJECT_OT_TailorPlainEdge)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    unregister_classes(_CLASSES)
