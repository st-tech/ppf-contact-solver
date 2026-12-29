# License: GPL-3.0-or-later
"""``_Pin`` proxy: a pinned vertex group bound to a dynamics group.

See :mod:`blender_addon.ops.api` for the package overview.
"""

import bpy  # pyright: ignore

from ...models.collection_utils import index_after_removal
from .._api_markers import blender_api
from ...i18n.text import iface_
from ...core.availability import require_editable_scene


# ---------------------------------------------------------------------------
# Pin proxy
# ---------------------------------------------------------------------------

# [feature] api:_Pin
@blender_api
class _Pin:
    """A pinned vertex group bound to a dynamics group.

    Created via ``Group.create_pin(object_name, vertex_group_name)``.
    Mutating methods return ``self``, or raise ``ValueError`` if the pin or group is gone.

    A ``PDRD`` pin takes only :meth:`unpin`, :meth:`delete`, :meth:`move_by` and :meth:`spin` (centroid or vertex).

    Example::

        pin = group.create_pin("Cloth", "hem")
        pin.move_by(delta=(0, 0, 1.0), frame_start=1, frame_end=60)
        pin.unpin(frame=120)
    """

    def __init__(self, group_uuid: str, object_name: str, vertex_group_name: str,
                 object_uuid: str = ""):
        object.__setattr__(self, "_group_uuid", group_uuid)
        object.__setattr__(self, "_object_name", object_name)
        object.__setattr__(self, "_vertex_group_name", vertex_group_name)
        # Resolve UUID at construction so subsequent lookups are
        # rename-safe within the same session. A proxy made from a pin item
        # takes the item's UUID: the name the item stores can be one a
        # rename has since handed to another object.
        if not object_uuid:
            from ...core.uuid_registry import get_or_create_object_uuid
            obj = bpy.data.objects.get(object_name)
            object_uuid = get_or_create_object_uuid(obj) if obj else ""
        object.__setattr__(self, "_object_uuid", object_uuid)

    # [feature] api:_Pin.object_name
    @property
    @blender_api
    def object_name(self) -> str:
        """Name of the object this pin belongs to.

        It follows renames; after deletion it is the original name.

        Example::

            pin = group.create_pin("Cloth", "hem")
            print(pin.object_name)  # "Cloth"
        """
        from ...core.uuid_registry import get_object_by_uuid
        uid = object.__getattribute__(self, "_object_uuid")
        obj = get_object_by_uuid(uid) if uid else None
        if obj is not None:
            return obj.name
        return object.__getattribute__(self, "_object_name")

    # [feature] api:_Pin.vertex_group_name
    @property
    @blender_api
    def vertex_group_name(self) -> str:
        """Name of the vertex group this pin targets.

        Example::

            pin = group.create_pin("Cloth", "hem")
            print(pin.vertex_group_name)  # "hem"
        """
        return object.__getattribute__(self, "_vertex_group_name")

    def _find_pin_item(self):
        """Look up the PinVertexGroupItem for this pin via UUID."""
        from ...models.groups import get_group_by_uuid
        group = get_group_by_uuid(
            bpy.context.scene,
            object.__getattribute__(self, "_group_uuid"),
        )
        if group is None:
            return None, None
        obj_uuid = object.__getattribute__(self, "_object_uuid")
        vg_name = object.__getattribute__(self, "_vertex_group_name")
        for pin_item in group.pin_vertex_groups:
            if pin_item.object_uuid == obj_uuid:
                from ...models.groups import decode_vertex_group_identifier
                _, item_vg = decode_vertex_group_identifier(pin_item.name)
                if item_vg == vg_name:
                    return group, pin_item
        return group, None

    def _require_pin_item(self):
        """The group and pin item this proxy names, or raise saying which is gone.

        A proxy outlives what it names: ``solver.clear()``, deleting the
        group, or removing the pin leaves it pointing at nothing. Every method
        that writes the pin refuses then, as :meth:`delete` does, rather than
        returning ``self`` as though the write landed.
        """
        group, pin_item = self._find_pin_item()
        if group is None:
            raise ValueError(
                f"Group '{object.__getattribute__(self, '_group_uuid')}' not found"
            )
        if pin_item is None:
            raise ValueError(
                f"Pin '{object.__getattribute__(self, '_vertex_group_name')}' on "
                f"'{object.__getattribute__(self, '_object_name')}' not found in "
                "its group"
            )
        # A pin a group kept from before its type became STATIC.
        from ...models.groups import static_pin_refusal
        refusal = static_pin_refusal(group)
        if refusal is not None:
            raise ValueError(refusal)
        return group, pin_item

    @staticmethod
    def _refuse_rigid(group, what: str) -> None:
        """Raise for what a pin of a rigid (PDRD) group cannot be given."""
        from ...models.groups import rigid_pin_refusal

        refusal = rigid_pin_refusal(group, what)
        if refusal is not None:
            raise ValueError(refusal)

    def _add_operation(self, op_type: str, **fields) -> "_Pin":
        """Add an operation by the MCP tool's own body, add_pin_operation.

        The tool owns what a pin may be given: no operation on a pin that
        carries a keyframed animation, no torque beside the other kinds, the
        rigid body's short list, a center the mode reads, a center vertex
        the object has. A refusal is a ValueError and writes nothing.
        """
        from ...mcp.handlers import object_ops
        from ...models.groups import encode_vertex_group_identifier
        from .solver import _handler_result

        self._require_pin_item()
        _handler_result(
            object_ops.add_pin_operation,
            group_uuid=object.__getattribute__(self, "_group_uuid"),
            vertex_group_identifier=encode_vertex_group_identifier(
                self.object_name, self.vertex_group_name),
            op_type=op_type,
            **fields,
        )
        return self

    # [feature] api:_Pin.pull
    @blender_api
    def pull(self, strength: float = 1.0) -> "_Pin":
        """Use a pull force instead of a hard pin.

        Vertices may move but are pulled toward their target.

        Args:
            strength: Pull force strength (default 1.0).

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: For a rigid (PDRD) group's pin, or a non-finite
                ``strength``.

        Example::

            group.create_pin("Cloth", "shoulder").pull(strength=2.5)
        """
        require_editable_scene()
        from ...mcp.decorators import api_value

        strength = api_value("pull_strength", strength)
        group, pin_item = self._require_pin_item()
        self._refuse_rigid(group, iface_("pull force"))
        pin_item.use_pull = True
        pin_item.pull_strength = strength
        return self

    # [feature] api:_Pin.spin
    @blender_api
    def spin(self, axis: tuple[float, float, float] = (1, 0, 0),
             angular_velocity: float = 360.0,
             flip: bool = False,
             center: tuple[float, float, float] | None = None,
             center_mode: str | None = None,
             center_direction: tuple[float, float, float] | None = None,
             center_vertex: int | None = None,
             frame_start: int = 1, frame_end: int = 60,
             transition: str = "LINEAR") -> "_Pin":
        """Add a spin operation to this pin.

        Args:
            axis: Rotation axis vector.
            angular_velocity: Degrees per second.
            flip: Reverse spin direction.
            center: World position of the center (``ABSOLUTE`` mode).
            center_mode: ``"CENTROID"``, ``"ABSOLUTE"``, ``"MAX_TOWARDS"`` or
                ``"VERTEX"``.  ``None`` infers it (no center: ``"CENTROID"``).
            center_direction: Direction for ``MAX_TOWARDS`` mode.
            center_vertex: Vertex index for ``VERTEX`` mode.
            frame_start: Start frame.
            frame_end: End frame.
            transition: ``"LINEAR"`` or ``"SMOOTH"``.  Stored only: a spin turns
                at constant speed.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: Writing nothing, if the pin has a keyframed animation,
                torque would mix with other kinds, or a rigid group disallows it.
                Also if the center mode does not read a given center, or a center vertex
                is out of range, or ``frame_end`` is not after ``frame_start``.
                Frames below 1 are stored as 1.

        Example::

            # Spin about the centroid at 180 deg/s for frames 1-60
            pin.spin(axis=(0, 0, 1), angular_velocity=180.0)
            # Spin about an absolute world-space pivot
            pin.spin(axis=(0, 1, 0), center=(0, 0, 1),
                     frame_start=30, frame_end=90)
        """
        return self._add_operation(
            "SPIN",
            frame_start=max(frame_start, 1), frame_end=max(frame_end, 1),
            transition=transition,
            spin_axis=list(axis), spin_angular_velocity=angular_velocity,
            spin_flip=flip,
            spin_center=None if center is None else list(center),
            spin_center_mode=center_mode,
            spin_center_vertex=center_vertex,
            spin_center_direction=(
                None if center_direction is None else list(center_direction)),
        )

    # [feature] api:_Pin.scale
    @blender_api
    def scale(self, factor: float = 1.0,
              center: tuple[float, float, float] | None = None,
              center_mode: str | None = None,
              center_direction: tuple[float, float, float] | None = None,
              center_vertex: int | None = None,
              frame_start: int = 1, frame_end: int = 60,
              transition: str = "LINEAR") -> "_Pin":
        """Add a scale operation to this pin.

        Args:
            factor: Scale factor.
            center: World position of the center (``ABSOLUTE`` mode).
            center_mode: ``"CENTROID"``, ``"ABSOLUTE"``, ``"MAX_TOWARDS"`` or
                ``"VERTEX"``.  ``None`` infers it (no center: ``"CENTROID"``).
            center_direction: Direction for ``MAX_TOWARDS`` mode.
            center_vertex: Vertex index for ``VERTEX`` mode.
            frame_start: Start frame.
            frame_end: End frame.
            transition: ``"LINEAR"`` or ``"SMOOTH"``.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: Writing nothing, if the pin has a keyframed animation,
                torque would mix with other kinds, or a rigid group disallows it.
                Also if the center mode does not read a given center, or a center vertex
                is out of range, or ``frame_end`` is not after ``frame_start``.
                Frames below 1 are stored as 1, factors below 0.01 as 0.01.

        Example::

            # Shrink to 50% over frames 1-60 about the centroid
            pin.scale(factor=0.5, transition="SMOOTH")
        """
        return self._add_operation(
            "SCALE",
            frame_start=max(frame_start, 1), frame_end=max(frame_end, 1),
            transition=transition,
            # Blender's own clamp, which a script keeps.
            scale_factor=max(factor, 0.01),
            scale_center=None if center is None else list(center),
            scale_center_mode=center_mode,
            scale_center_vertex=center_vertex,
            scale_center_direction=(
                None if center_direction is None else list(center_direction)),
        )

    # [feature] api:_Pin.torque
    @blender_api
    def torque(self, magnitude: float = 1.0,
               axis_component: str = "PC3",
               flip: bool = False,
               frame_start: int = 1, frame_end: int = 60) -> "_Pin":
        """Add a torque about a PCA-computed axis.

        Args:
            magnitude: Torque in N·m.
            axis_component: ``"PC1"`` (major), ``"PC2"`` (middle) or ``"PC3"``
                (minor).
            flip: Reverse torque direction.
            frame_start: Start frame.
            frame_end: End frame.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: Writing nothing, if the pin has a keyframed animation or
                other operation kinds, or the group is rigid.  Also if ``frame_end``
                is not after ``frame_start``.  Frames below 1 are stored as 1.

        Example::

            pin.torque(magnitude=2.0, axis_component="PC1",
                       frame_start=1, frame_end=30)
        """
        return self._add_operation(
            "TORQUE",
            frame_start=max(frame_start, 1), frame_end=max(frame_end, 1),
            torque_magnitude=magnitude, torque_axis_component=axis_component,
            torque_flip=flip,
        )

    # [feature] api:_Pin.move_by
    @blender_api
    def move_by(self, delta: tuple[float, float, float] = (0, 0, 0),
                frame_start: int = 1, frame_end: int = 60,
                transition: str = "LINEAR") -> "_Pin":
        """Ramp a translation of the pinned vertices over a frame range.

        Args:
            delta: ``(dx, dy, dz)`` offset.
            frame_start: Start frame.
            frame_end: End frame.
            transition: ``"LINEAR"`` or ``"SMOOTH"``.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: Writing nothing, if the pin has a keyframed animation or a
                torque, or ``frame_end`` is not after ``frame_start``.  Frames
                below 1 are stored as 1.

        Example::

            # Lift 1.0m along +Z between frames 10 and 90
            pin.move_by(delta=(0, 0, 1.0),
                        frame_start=10, frame_end=90,
                        transition="SMOOTH")
        """
        return self._add_operation(
            "MOVE_BY",
            frame_start=max(frame_start, 1), frame_end=max(frame_end, 1),
            transition=transition, delta=list(delta),
        )

    # [feature] api:_Pin.set_animation
    @blender_api
    def set_animation(self, positions) -> "_Pin":
        """Drive this pin with per-frame mesh vertex positions.

        It writes the cache Capture Deformation would, without a deformer or event loop.
        So it works in scripts and ``--background``.
        Pinned vertices follow; the rest is simulated.
        Row ``k`` is ``k`` frames after the starting frame; row 0 is the current mesh.
        Changing the starting frame or object transform makes Transfer refuse it until reset.

        Args:
            positions: ``(n_frames, n_verts, 3)``, EVERY mesh vertex per frame, in
                mesh coordinates; the object transform is applied.  At least two
                frames.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If the pin or group is gone, or the object is not a mesh.
                Also if the group is STATIC or PDRD, or the pin holds no vertex.
                Also if the pin has a torque or manual vertex keyframes.
                Also if ``positions`` has a bad shape, too few frames or non-finite
                values.  Also while a bake, capture, encode, Render Animation or Resolve
                Intersections runs.

        Example::

            import numpy as np
            pin = group.create_pin("Dancer", "all")
            pin.set_animation(np.stack(frames))  # frames: list of (n_verts, 3)
        """
        from ...core.uuid_registry import get_object_by_uuid
        from ...ui.dynamics.pin_capture_ops import write_pin_animation

        group, pin_item = self._require_pin_item()
        # By the UUID the pin item was found by, not by the name the proxy
        # was made with: after a rename that name is free for another mesh.
        obj = get_object_by_uuid(object.__getattribute__(self, "_object_uuid"))
        write_pin_animation(
            group,
            pin_item,
            obj,
            object.__getattribute__(self, "_vertex_group_name"),
            positions,
            object_name=(
                obj.name if obj is not None
                else object.__getattribute__(self, "_object_name")
            ),
        )
        return self

    # [feature] api:_Pin.follow_surface
    @blender_api
    def follow_surface(self, collider: str) -> "_Pin":
        """Move and turn this pin with the surface of a collider.

        Each pinned vertex keeps its place on the nearest skin of the collider at the
        starting frame.  The motion is read from the collider at every Transfer.
        A collider that deforms needs its own Capture Deformation.

        Args:
            collider: Name of a mesh in an active ``STATIC`` group.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: Writing nothing, if *collider* is not such a mesh, the pin
                has operations, keyframes or a capture, or its group is rigid.

        Example::

            band = group.create_pin("Skirt", "waistband")
            band.follow_surface("Figure")
        """
        if not collider:
            raise ValueError(iface_("Name the collider to follow, or call stop_following()"))
        return self._set_followed(collider)

    # [feature] api:_Pin.stop_following
    @blender_api
    def stop_following(self) -> "_Pin":
        """Stop following a surface.  The pin is then as it was before.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If the pin or group is gone.

        Example::

            band.stop_following()
        """
        return self._set_followed("")

    def _set_followed(self, name: str) -> "_Pin":
        """Write the followed surface by the MCP tool's own body."""
        from ...mcp.handlers import object_ops
        from ...models.groups import encode_vertex_group_identifier
        from .solver import _handler_result

        self._require_pin_item()
        _handler_result(
            object_ops.set_pin_settings,
            group_uuid=object.__getattribute__(self, "_group_uuid"),
            vertex_group_identifier=encode_vertex_group_identifier(
                self.object_name, self.vertex_group_name),
            follow_surface=name,
        )
        return self

    # [feature] api:_Pin.unpin
    @blender_api
    def unpin(self, frame: int) -> "_Pin":
        """Release this pin after the given number of frames.

        Args:
            frame: A frame COUNT from the Starting Frame, not a frame number.
                A whole number; values below 1 are stored as 1.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If *frame* is ``nan``, fractional or not a number.

        Example::

            pin.move_by(delta=(0, 0, 1.0), frame_start=1, frame_end=60)
            pin.unpin(frame=120)  # released 120 frames after the solve starts
        """
        require_editable_scene()
        from ...mcp.decorators import api_integer

        frame = api_integer("frame", frame)
        _, pin_item = self._require_pin_item()
        pin_item.use_pin_duration = True
        pin_item.pin_duration = frame
        return self

    # [feature] api:_Pin.delete
    @blender_api
    def delete(self) -> None:
        """Remove this pin from its group.

        Raises:
            ValueError: If the group or pin no longer exists.

        Example::

            pin = group.create_pin("Cloth", "hem")
            pin.delete()
        """
        require_editable_scene()
        group_uuid = object.__getattribute__(self, "_group_uuid")
        object_uuid = object.__getattribute__(self, "_object_uuid")
        vertex_group_name = object.__getattribute__(self, "_vertex_group_name")

        from ...models.groups import (
            get_group_by_uuid,
            decode_vertex_group_identifier,
            invalidate_overlays,
        )

        group = get_group_by_uuid(bpy.context.scene, group_uuid)
        if group is None:
            raise ValueError(f"Group '{group_uuid}' not found")

        # Match by UUID + vg_name (rename-safe) instead of composite name string
        for i in range(len(group.pin_vertex_groups)):
            pin_item = group.pin_vertex_groups[i]
            if pin_item.object_uuid != object_uuid:
                continue
            _, item_vg = decode_vertex_group_identifier(pin_item.name)
            if item_vg != vertex_group_name:
                continue
            group.pin_vertex_groups.remove(i)
            group.pin_vertex_groups_index = index_after_removal(
                group.pin_vertex_groups_index, [i], len(group.pin_vertex_groups)
            )
            invalidate_overlays()
            return
        raise ValueError(
            f"Pin '{vertex_group_name}' not found in group"
        )

    def __repr__(self):
        return (
            f"Pin({self._object_name!r}, {self._vertex_group_name!r})"
        )
