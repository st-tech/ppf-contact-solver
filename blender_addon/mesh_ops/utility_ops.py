# File: utility_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# General mesh utilities exposed in the "Mesh Repair" panel.
#
# Symmetric triangulate: poke every face (insert a center vertex and fan
# it into triangles). For a quad that is a 4-triangle fan, which is
# mirror-symmetric under both in-plane axes. A single-diagonal
# triangulation is NOT mirror-symmetric, so on a symmetric mesh it makes
# bending / folding develop asymmetrically in the solver (the bending
# hinges inherit the diagonal bias). Poking removes that bias, so a
# symmetric rest shape folds symmetrically.

import bmesh  # pyright: ignore
import bpy  # pyright: ignore
from ..i18n.text import iface_, tip_
from bpy.types import Operator  # pyright: ignore
from ..core.availability import refuse_when_unavailable
from ..core.op_reports import told
from ..core.selection import selected_objects, mode as context_mode
from ..core.stepped_op import SteppedOperator


# [node] action.symmetric_triangulate
# [feature] op:object.symmetric_triangulate
@refuse_when_unavailable
class OBJECT_OT_SymmetricTriangulate(SteppedOperator, Operator):
    """Symmetrically triangulate the selected mesh objects by poking each
    face (insert a center vertex and fan it into triangles). Unlike a
    single-diagonal triangulation this is mirror-symmetric, so a symmetric
    mesh keeps its symmetry under bending in the simulation. Adds one
    vertex per face"""

    bl_idname = "object.symmetric_triangulate"
    bl_label = "Symmetric Triangulate"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        from .cleaning_ops import poll_mesh_edit

        # Poking adds a vertex per face, which a bake or a capture reading the
        # mesh across timer ticks would record as another topology.
        return context_mode(context) == "OBJECT" and any(
            o.type == "MESH" for o in selected_objects(context)
        ) and poll_mesh_edit(cls)

    def steps(self, context, job):
        from .cleaning_ops import edit_mode_refusal

        targets = [o for o in selected_objects(context) if o.type == "MESH"]
        refusal = edit_mode_refusal(targets)
        if refusal:
            told(self).report({"ERROR"}, refusal)
            return {"CANCELLED"}
        seen_data = set()
        for index, obj in enumerate(targets):
            job.progress = index / len(targets)
            me = obj.data
            # Objects sharing one mesh data-block (linked duplicates) would
            # otherwise be poked once per user; poke the data only once. Keyed
            # by the data-block, not its name: a local mesh and one linked
            # from a library can share a name.
            if me in seen_data:
                continue
            seen_data.add(me)
            bm = bmesh.new()
            try:
                bm.from_mesh(me)
                yield
                if bm.faces:
                    # A canceled run leaves each mesh poked or as it was.
                    bmesh.ops.poke(bm, faces=bm.faces[:])
                    yield
                    bm.to_mesh(me)
                    me.update()
                    job.wrote = True
            finally:
                bm.free()
            yield

        if not targets:
            # [feature] msg:OBJECT_OT_SymmetricTriangulate.select_one_or_more_mesh_objects
            self.report({"WARNING"}, iface_("Select one or more mesh objects"))
            return {"CANCELLED"}
        # [feature] msg:OBJECT_OT_SymmetricTriangulate.symmetric_triangulated_object_s_mesh_data
        self.report(
            {"INFO"},
            iface_(
                "Symmetric-triangulated {obj_count} object(s) "
                "({data_count} mesh data-block(s))"
            ).format(obj_count=len(targets), data_count=len(seen_data)),
        )
        return {"FINISHED"}


classes = (OBJECT_OT_SymmetricTriangulate,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    unregister_classes(classes)
