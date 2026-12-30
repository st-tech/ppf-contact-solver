# File: handlers/refine.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP handlers that refine shells once and put their original meshes back: thin
# adapters over ``mesh_ops.refine_ops``. Several passes are run_simulation's.

import bpy  # pyright: ignore

from ...core.op_reports import hearing
from ..decorators import MCPError, _poll_reason, mcp_handler
from ..deferred import Press
from .mesh_cleaning import _resolve_meshes, _selected_exactly


def _objects(object_names):
    """The named meshes, or the shells the passes refine."""
    from ...mesh_ops import refine_ops

    if object_names:
        return _resolve_meshes(object_names)
    found = refine_ops.wanted(bpy.context.scene)
    if not found:
        raise MCPError("No object of an active Shell group has refine_in_passes on")
    return found


# [feature] tool:refine_shells
@mcp_handler
def refine_shells(object_names: list[str] | None = None, max_increase: float = 3.0):
    """Add triangles to shells where their fetched animation shows they need them.

    Needs a fetched animation. Each object gets a new mesh. run_simulation with `passes` does the whole chain. The original vertices keep their numbers. Pins, UV maps, attributes, shape keys, seams and stitches are carried. Pieces sewn to each other are best refined together.
    The fetched animation no longer fits and is cleared. Then transfer_data and run_simulation. restore_original_meshes goes back, until a bake makes the refined mesh final.
    `unresolved` in the reply is the part of the elastic energy, 0 to 1, that the mesh before could not resolve. `warnings` names each finished view that could not be made again.
    Refused, with nothing changed, when an object holds what cannot be carried. That is keyframed vertices, captured pin deformation or a mesh shared by several objects, among others. Refused in Edit Mode, and during a run, fetch, bake, capture, encode, Render Animation or Resolve Intersections run.
    A mesh that is refined already is refined anew from its original mesh, so what was changed on it since is lost.

    Args:
        object_names: Meshes of Shell groups. Omitted, every one with refine_in_passes on (set_object_refine_in_passes).
        max_increase: How many times the triangles of their original meshes these objects may have together. 2 is twice.
    """
    from ...mesh_ops import refine_ops

    objects = _objects(object_names)
    before = refine_ops.triangles(objects)
    with _selected_exactly(objects, "refine_shells"), hearing() as said:
        try:
            status = yield Press(bpy.ops.object.refine_shells, max_increase=max_increase)
        except RuntimeError as exc:
            raise MCPError(_poll_reason(exc) or f"Refining was refused: {exc}") from exc
    if "FINISHED" not in status:
        raise MCPError(f"Refining did not run ({', '.join(sorted(status))})")
    now = refine_ops.triangles(objects)
    return {
        "message": f"Refined {len(objects)} objects: {before} triangles are now {now}",
        "triangles_before": before, "triangles": now, "unresolved": refine_ops.unresolved(objects),
        "objects": [{"name": obj.name, "vertices": len(obj.data.vertices), "triangles": refine_ops.triangles([obj])}
                    for obj in objects],
        "warnings": said.of("WARNING"),
    }


# [feature] tool:restore_original_meshes
@mcp_handler
def restore_original_meshes(object_names: list[str] | None = None):
    """Put back the original mesh of objects refined by refine_shells or by run_simulation with several passes.

    A refined mesh is temporary until baked. A bake makes it final, and then there is nothing to restore. Edits made to the refined mesh are lost. Pins, seams and stitches go back with the mesh. A fetched animation is cleared. `warnings` in the reply names each finished view that could not be made again.
    Refused, with nothing changed, when a pin or a seam was made on what the original mesh does not have. Also refused in Edit Mode, and during a run, fetch, bake, capture, encode, Render Animation or Resolve Intersections run.

    Args:
        object_names: Refined meshes. Omitted, every one in the scene.
    """
    from ...mesh_ops import refine_ops

    objects = refine_ops.refined(
        _resolve_meshes(object_names) if object_names else refine_ops.held(bpy.context.scene))
    if not objects:
        raise MCPError("No object here has a refined mesh")
    with _selected_exactly(objects, "restore_original_meshes"), hearing() as said:
        try:
            status = bpy.ops.object.restore_original_meshes("EXEC_DEFAULT", selected_only=True)
        except RuntimeError as exc:
            raise MCPError(_poll_reason(exc) or f"Restoring was refused: {exc}") from exc
    if "FINISHED" not in status:
        raise MCPError(f"Restoring did not run ({', '.join(sorted(status))})")
    return {"message": f"Restored the original mesh of {', '.join(obj.name for obj in objects)}",
            "objects": [obj.name for obj in objects], "triangles": refine_ops.triangles(objects),
            "warnings": said.of("WARNING")}
