# License: GPL-3.0-or-later
"""``_CurveBuilder``: build a multi-spline Bezier curve object.

See :mod:`blender_addon.ops.api` for the package overview.
"""

import bpy  # pyright: ignore

from .._api_markers import blender_api


def _remove_if_exists(name: str) -> None:
    """Remove the object called *name* if it is a curve no group holds.

    Raises ValueError, naming the object and the other ways, for anything
    else: a mesh or another type that merely shares the name, or a curve a
    simulation group holds, would be destroyed along with its place in the
    group by a call that only meant to start a fresh curve.
    """
    obj = bpy.data.objects.get(name)
    if obj is None:
        return
    if obj.type != "CURVE":
        raise ValueError(
            f"object '{name}' is a {obj.type} object, not a curve, so "
            "clear_existing will not remove it. Rename or delete it first, or "
            "pick another name for the curve."
        )
    from ...core.pc2 import assigned_uuids_in_any_group

    uid = obj.get("_solver_uuid", "")
    if uid and str(uid) in assigned_uuids_in_any_group():
        raise ValueError(
            f"curve '{name}' belongs to a simulation group, so clear_existing "
            "will not remove it. Remove it from its group and delete it "
            "first, or pick another name for the new curve."
        )
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if isinstance(data, bpy.types.Curve) and data.users == 0:
        bpy.data.curves.remove(data)


@blender_api
class _CurveBuilder:
    """Builder for a multi-spline Bezier curve object.

    Created via :meth:`Solver.create_curve`.  Each :meth:`add_spline`
    appends one Bezier spline to the underlying curve datablock;
    :meth:`finalize` links the resulting object into the active scene
    and returns it.

    Pin definition is *not* part of this builder.  Pass the
    control-point indices to :meth:`Group.create_pin` instead, which
    writes the ``_pin_<name>`` custom property and registers the pin
    in one call.

    Example::

        curve = solver.create_curve("WovenCylinder", bevel_depth=3e-3)
        for points, closed in strands:
            curve.add_spline(points, closed=closed)
        obj = curve.finalize()

        rod = solver.create_group("Strands", type="ROD")
        rod.add(obj.name)
        rod.create_pin(obj.name, "left", indices=left_indices)
    """

    def __init__(self, name: str, *, bevel_depth: float = 0.0,
                 bevel_resolution: int = 2, resolution_u: int = 4,
                 dimensions: str = "3D", clear_existing: bool = True):
        # Before anything is removed: a refused call leaves the scene as it was.
        # The name rule is the MCP tool's, which is the panel's: Blender names
        # an unnamed object "Object", which is not the name asked for, and
        # keeps only the start of a name past its length.
        from ...mcp.decorators import (
            ValidationError,
            refuse_long_name,
            refuse_unreadable_name,
        )

        if not name:
            raise ValueError("name cannot be empty")
        try:
            refuse_unreadable_name("name", name)
            refuse_long_name("name", name, "ID")
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc
        from ...mcp.decorators import api_value

        bevel_depth = api_value("bevel_depth", bevel_depth)
        offered = [
            item.identifier
            for item in bpy.types.Curve.bl_rna.properties["dimensions"].enum_items
        ]
        if dimensions not in offered:
            raise ValueError(
                f"dimensions must be one of {', '.join(offered)}, got {dimensions!r}"
            )
        if clear_existing:
            _remove_if_exists(name)
        curve = bpy.data.curves.new(name=name, type="CURVE")
        curve.dimensions = dimensions
        curve.resolution_u = resolution_u
        curve.bevel_depth = bevel_depth
        curve.bevel_resolution = bevel_resolution
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_curve", curve)
        object.__setattr__(self, "_curve_uid", curve.session_uid)
        object.__setattr__(self, "_finalized", False)

    @property
    @blender_api
    def name(self) -> str:
        """Object name this builder will create on :meth:`finalize`."""
        return object.__getattribute__(self, "_name")

    @blender_api
    def add_spline(self, points, *, closed: bool = False) -> int:
        """Append a Bezier spline with AUTO handles.

        Args:
            points: Iterable of ``(x, y, z)`` control-point coordinates
                (a NumPy array of shape ``(n, 3)`` works).
            closed: Set ``True`` to make the spline cyclic.

        Returns:
            Zero-based index of the new spline within this curve.  Use
            it with :meth:`set_material`.

        Raises:
            ValueError: If ``points`` has fewer than two coordinates, a point
                that is not exactly three finite numbers.  Nothing is added.
            RuntimeError: After :meth:`finalize`.
        """
        self._refuse_finalized()
        curve = self._live_curve()
        n = len(points)
        if n < 2:
            raise ValueError(f"a spline needs at least 2 control points; got {n}")
        # Read every point before the spline exists, so a refused call leaves
        # the curve as it was.
        import math

        coords = []
        for index, p in enumerate(points):
            if len(p) != 3:
                raise ValueError(
                    f"points[{index}] must contain exactly 3 coordinates; "
                    f"got {len(p)}")
            xyz = (float(p[0]), float(p[1]), float(p[2]))
            if not all(math.isfinite(c) for c in xyz):
                raise ValueError(f"points[{index}] must be finite; got {xyz!r}")
            coords.append(xyz)
        spline = curve.splines.new(type="BEZIER")
        spline.bezier_points.add(n - 1)
        for bp, xyz in zip(spline.bezier_points, coords):
            bp.co = xyz
            bp.handle_left_type = "AUTO"
            bp.handle_right_type = "AUTO"
        spline.use_cyclic_u = bool(closed)
        return len(curve.splines) - 1

    def _refuse_finalized(self) -> None:
        """Refuse a change once the object exists: the curve is then the
        scene's, not a builder's, as for the MCP tools, whose builder is gone
        after finalize_curve."""
        if object.__getattribute__(self, "_finalized"):
            raise RuntimeError(
                f"curve '{object.__getattribute__(self, '_name')}' has "
                "already been finalized and is the scene's now; create "
                "another curve to add to")

    def _live_curve(self):
        """The builder's curve datablock, found by its session id.

        A file load, an undo or a purge of unused data takes a curve that has
        no object yet, and the pointer the builder kept would then name freed
        memory: so the datablock is looked up, as the MCP tools look up theirs
        (``_require_curve_builder``), and a builder whose curve is gone says
        so instead of reaching into it.
        """
        uid = object.__getattribute__(self, "_curve_uid")
        for curve in bpy.data.curves:
            if curve.session_uid == uid:
                return curve
        raise RuntimeError(
            f"the curve of the builder '{object.__getattribute__(self, '_name')}' "
            "is gone: a file was loaded, an edit undone or redone, or unused "
            "data purged, after it was created; create the curve again")

    def check_spline_index(self, spline_index: int) -> None:
        """Raise IndexError for an index no spline of this curve has."""
        curve = self._live_curve()
        if spline_index < 0 or spline_index >= len(curve.splines):
            raise IndexError(
                f"spline index {spline_index} out of range "
                f"(curve has {len(curve.splines)} splines)"
            )

    @blender_api
    def set_material(self, spline_index: int,
                     material: "bpy.types.Material") -> "_CurveBuilder":
        """Bind a material to a spline by index.

        The material is appended to the curve's slots if it isn't
        already present.  Pre-existing slots are reused so repeated
        calls with the same material don't grow the slot list.

        Args:
            spline_index: Index returned by :meth:`add_spline`.
            material: An existing ``bpy.types.Material``.  Create it
                with ``bpy.data.materials.new(...)`` before calling.

        Returns:
            ``self`` for chaining.

        Raises:
            IndexError: If ``spline_index`` is out of range.
            RuntimeError: After :meth:`finalize`.
        """
        self._refuse_finalized()
        curve = self._live_curve()
        self.check_spline_index(spline_index)
        slot = curve.materials.find(material.name)
        if slot < 0:
            curve.materials.append(material)
            slot = len(curve.materials) - 1
        curve.splines[spline_index].material_index = slot
        return self

    @blender_api
    def finalize(self) -> "bpy.types.Object":
        """Create the ``bpy.types.Object``, link it to the scene, and
        return it.

        Raises:
            RuntimeError: If called more than once on the same builder.
        """
        if object.__getattribute__(self, "_finalized"):
            raise RuntimeError(
                f"curve '{object.__getattribute__(self, '_name')}' "
                "has already been finalized"
            )
        name = object.__getattribute__(self, "_name")
        curve = self._live_curve()
        obj = bpy.data.objects.new(name, curve)
        bpy.context.scene.collection.objects.link(obj)
        object.__setattr__(self, "_finalized", True)
        return obj

    def __repr__(self):
        return f"_CurveBuilder({self._name!r})"
