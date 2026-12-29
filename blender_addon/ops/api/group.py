# License: GPL-3.0-or-later
"""``_ParamProxy`` and ``_Group`` proxies for dynamics groups.

See :mod:`blender_addon.ops.api` for the package overview.
"""

import bpy  # pyright: ignore

from ...models.groups import get_addon_data
from .._api_markers import blender_api
from .pin import _Pin
from ...core.availability import require_editable_scene


# ---------------------------------------------------------------------------
# Group proxy
# ---------------------------------------------------------------------------

_PARAM_PROPS = {
    "solid_model", "shell_model", "rod_model",
    "shell_density", "solid_density", "rod_density",
    "shell_young_modulus", "solid_young_modulus", "rod_young_modulus",
    "shell_poisson_ratio", "solid_poisson_ratio",
    "friction",
    "use_group_bounding_box_diagonal",
    "contact_gap", "contact_gap_rat",
    "contact_offset", "contact_offset_rat",
    "contact_gap_limit_percent",
    "allow_rest_proximity", "rest_proximity_distance",
    "enable_strain_limit", "strain_limit_percent", "shear_limit_degrees", "ease_in",
    "enable_inflate", "inflate_pressure",
    "enable_skin", "skin_young_modulus", "skin_poisson_ratio",
    "enable_skin_strain_limit", "skin_strain_limit_percent",
    "force_field_weight",
    "fluid_sim", "strand_diameter",
    "enable_plasticity", "plasticity", "plasticity_threshold",
    "enable_bend_plasticity", "bend_plasticity", "bend_plasticity_threshold",
    "bend_recovery", "bend_creep_max_speed",
    "keep_folds", "fold_radius", "fold_share", "bend_friction",
    "bend_friction_range",
    "bend_rest_angle_source",
    "bend", "shrink", "shrink_x", "shrink_y", "length_factor",
    "stitch_stiffness", "stitch_weld",
    # Per-group damping and the warp/weft bend split: set_group_material_properties
    # takes them, and so do the panel's fields.
    "deformation_damping", "bending_damping", "young_mod_density_normalized",
    "bend_warp", "bend_weft",
    # Factors on the membrane along the threads and in shear (Shell).
    "warp_scale", "weft_scale", "enable_shear_ratio", "shear_ratio",
    # Intersection allowances: each key and the switch that makes it reach
    # every object of the group (the tool's own names).
    "allow_self_intersection", "allow_self_intersection_all_objects",
    "allow_inter_object_intersection", "allow_inter_object_intersection_all_objects",
    "allow_inter_group_intersection", "allow_inter_group_intersection_all_objects",
    "allow_existing_intersection", "allow_existing_intersection_all_objects",
    # STATIC-specific (used only when the group's object_type is "STATIC").
    "enable_soft_constraint", "soft_constraint_stiffness",
    # PDRD-specific (used only when the group's object_type is "PDRD").
    "pdrd_density", "pdrd_restitution",
    # SAND-specific (used only when the group's object_type is "SAND").
    "sand_grain_radius", "sand_particle_mass", "sand_friction",
}


def _refuse_unwritable(group, group_uuid: str, key: str, value) -> None:
    """Raise ``ValueError`` for a write the group would not keep as asked.

    These are the refusals MCP's set_group_material_properties applies,
    through the same predicates: an enum identifier the property still
    stores but no longer offers (a withdrawn model), a parameter whose
    padlock is closed, and a parameter carrying keyframes. A number past a
    limit is not refused here: Blender stores the nearest limit, as it
    always has for a script. An identifier the property does not carry at
    all is left to the assignment, which raises ``TypeError`` for it.
    """
    from ...mcp.handlers.group import _material_fcurve
    from ...mcp.rna_bindings import offered_enum_identifiers
    from ...models.material_locks import is_locked

    prop = group.bl_rna.properties[key]
    if (
        prop.type == "ENUM"
        and isinstance(value, str)
        and any(item.identifier == value for item in prop.enum_items)
    ):
        options = offered_enum_identifiers(prop)
        if value not in options:
            raise ValueError(
                f"Property '{key}' on a {group.object_type} group accepts "
                f"{', '.join(options)}, and '{value}' is not one of them. The "
                "property still stores that identifier, so a `.blend` holding "
                "it keeps loading, but the transfer refuses a group holding it."
            )
    if key == "fluid_sim" and value:
        from ...models.fluid_sims import INFLUENCED_TYPES, influence_name, no_such_sim, sim_by_name

        if group.object_type not in INFLUENCED_TYPES:
            raise ValueError(
                f"A {group.object_type} group has no surface for a fluid simulator to push on")
        state = get_addon_data(group.id_data).state
        if value != influence_name(group) and sim_by_name(state, value) is None:
            raise ValueError(no_such_sim(value))
    if is_locked(group, key):
        raise ValueError(
            f"Locked on group {group_uuid}: {key}. The padlock guards the "
            "value, as the panel's disabled field does; unlock it first."
        )
    if _material_fcurve(group, key) is not None:
        raise ValueError(
            f"Keyframed on group {group_uuid}: {key}. The solve follows the "
            "keyframes, which replace a static value at the next frame; "
            "change the keyframes instead."
        )


# [feature] api:_ParamProxy
@blender_api
class _ParamProxy:
    """Proxy for material and simulation parameters on a group.

    Accessed via :attr:`Group.param`.
    Unlisted names raise :class:`AttributeError`.

    A write raises :class:`ValueError`, changing nothing, when the padlock is closed or keyframes exist.
    So does a model kept only for old files (``shell_model = "STABLE_NEOHOOKEAN"``).
    Out-of-range numbers are stored as the nearest limit.

    Whitelisted attributes:

    - **Solver model**: ``solid_model`` (``"ARAP"``, ``"STABLE_NEOHOOKEAN"``),
      ``shell_model`` (``"BARAFF_WITKIN"``, ``"ARAP"``), ``rod_model``
      (``"ARAP"``)
    - **Density**: ``solid_density``, ``shell_density``, ``rod_density``
    - **Young's modulus**: ``solid_young_modulus``, ``shell_young_modulus``,
      ``rod_young_modulus``
    - **Poisson ratio**: ``solid_poisson_ratio``, ``shell_poisson_ratio``
    - **Contact**: ``friction``, ``use_group_bounding_box_diagonal``,
      ``contact_gap``, ``contact_gap_rat``, ``contact_offset``,
      ``contact_offset_rat``.  With ``use_group_bounding_box_diagonal``
      ``True`` (default), each object uses the ``_rat`` values times its own
      bounding-box diagonal.  ``False`` applies ``contact_gap`` and
      ``contact_offset`` as absolute values.  ``contact_gap_limit_percent``
      (not Sand; 1 to 50, default 25) caps the gap at that share of the room
      between mesh neighbors.  The room is the smallest nearby triangle
      altitude or rod segment, less twice the contact offset.
    - **Strain limit**: ``enable_strain_limit``, ``strain_limit_percent``,
      ``shear_limit_degrees`` (Shell).
      ``ease_in`` (Shell cut from a flat pattern) lets the cloth start past
      the limit and draw in over the first frames
    - **Inflation**: ``enable_inflate``, ``inflate_pressure``
    - **Skin** (Solid): ``enable_skin``, ``skin_young_modulus`` (Pa, not
      density-normalized), ``skin_poisson_ratio``: surface stretch stiffness.
      ``enable_skin_strain_limit``, ``skin_strain_limit_percent``: an upper
      bound on the skin's stretch. It works with a stiffness of 0.
    - **Force fields**: ``force_field_weight`` (not Static): scales force
      fields and script; 1.0 as authored, 0.0 off
    - **Fluid Simulator**: ``fluid_sim`` (not Sand): name
      of the simulator whose air pushes the group and is pushed by it; ``""``
      for none. See :meth:`Solver.add_fluid_sim`.
      ``strand_diameter`` (Rod, meters): how thick one strand is. A heavier rod
      stands for as many strands as weigh the same; give a rope its own.
    - **Plasticity**: ``enable_plasticity``, ``plasticity``,
      ``plasticity_threshold``
    - **Bend plasticity**: ``enable_bend_plasticity``, ``bend_plasticity``,
      ``bend_plasticity_threshold``, ``bend_recovery`` (1/s),
      ``bend_creep_max_speed`` (rad/s), ``bend_rest_angle_source``
    - **Bend stiffness**: ``bend`` (Shell, Rod)
    - **Rest-shape scale**: ``shrink_x`` / ``shrink_y`` (Shell), ``shrink``
      (Solid), ``length_factor`` (Rod rest length, the panel's **Shrink**)
    - **Stitch**: ``stitch_stiffness`` (Solid and Shell), ``stitch_weld``
      (Shell)
    - **Damping**: ``deformation_damping`` (Solid, Shell, Rod),
      ``bending_damping`` (Shell, Rod) and ``young_mod_density_normalized``
      (``False`` reads Young's modulus as pascals)
    - **Bend split**: ``bend_warp`` and ``bend_weft`` (Shell)
    - **Woven membrane**: ``warp_scale``, ``weft_scale``, and
      ``enable_shear_ratio`` with ``shear_ratio``, shear stiffness over stretch
      stiffness (Shell, Baraff-Witkin)
    - **Folds**: ``keep_folds``, ``fold_radius``, ``fold_share``,
      ``bend_friction``, ``bend_friction_range`` (Shell)
    - **Intersection allowances**: ``allow_self_intersection``,
      ``allow_inter_object_intersection``, ``allow_inter_group_intersection``,
      ``allow_existing_intersection``, each with an ``..._all_objects`` switch
      (``solver.set_intersection_allowance_objects(...)`` narrows it)
    - **Rest proximity** (not Sand): ``allow_rest_proximity``,
      ``rest_proximity_distance``
    - **Static soft constraint**: ``enable_soft_constraint``,
      ``soft_constraint_stiffness`` (Static)
    - **PDRD-specific**: ``pdrd_density`` (kg/m^3) and ``pdrd_restitution``
      (0 to 1, approximate bounce).  Hinges are per object, via
      :meth:`set_hinge`.
    - **Sand-specific**: ``sand_grain_radius`` (meters), ``sand_particle_mass``
      (grams), ``sand_friction``.  A radius set by
      :meth:`Solver.convert_to_particle_mesh` overrides ``sand_grain_radius``.

    Example::

        # Solver model
        group.param.solid_model = "ARAP"
        group.param.shell_model = "ARAP"

        # Density (kg/m^3 solid, kg/m^2 shell, kg/m rod)
        group.param.solid_density = 100.0
        group.param.shell_density = 0.3
        group.param.rod_density = 0.05

        # Young's modulus (Pa) and Poisson ratio
        group.param.solid_young_modulus = 1.0e6
        group.param.shell_young_modulus = 5.0e5
        group.param.rod_young_modulus = 1.0e7
        group.param.solid_poisson_ratio = 0.45
        group.param.shell_poisson_ratio = 0.30

        # Contact (absolute mode)
        group.param.use_group_bounding_box_diagonal = False
        group.param.friction = 0.5
        group.param.contact_gap = 0.001
        group.param.contact_offset = 0.002

        # Contact (ratio mode, the default)
        group.param.use_group_bounding_box_diagonal = True
        group.param.contact_gap_rat = 0.1
        group.param.contact_offset_rat = 0.2
        group.param.contact_gap_limit_percent = 10.0

        # Strain limit (5.0 is 5% stretch)
        group.param.enable_strain_limit = True
        group.param.strain_limit_percent = 5.0

        # Inflation
        group.param.enable_inflate = True
        group.param.inflate_pressure = 100.0

        # Plasticity (shells and tets only)
        group.param.enable_plasticity = True
        group.param.plasticity = 0.3
        group.param.plasticity_threshold = 0.2
        group.param.enable_bend_plasticity = True
        group.param.bend_plasticity = 0.5
        group.param.bend_plasticity_threshold = 0.1
        group.param.bend_rest_angle_source = "FROM_GEOMETRY"

        # Bending, and rest-shape scales (Shell, Solid, Rod)
        group.param.bend = 1.0e-4
        group.param.shrink_x = 0.99
        group.param.shrink_y = 0.97
        group.param.shrink = 0.98
        group.param.length_factor = 0.97

        # Stitch
        group.param.stitch_stiffness = 5.0e4

        # Sand (particle mass in grams)
        group.param.sand_particle_mass = 10.0
        group.param.sand_friction = 0.4
    """

    def __init__(self, group_proxy: "_Group"):
        object.__setattr__(self, "_group_proxy", group_proxy)

    def __setattr__(self, key, value):
        require_editable_scene()
        if key not in _PARAM_PROPS:
            raise AttributeError(f"Unknown material parameter '{key}'")
        gp = object.__getattribute__(self, "_group_proxy")
        group = gp._get_group()
        from ...mcp.decorators import api_value

        value = api_value(key, value)
        _refuse_unwritable(group, gp.uuid, key, value)
        setattr(group, key, value)
        from ...core.utils import redraw_all_windows
        redraw_all_windows()

    def __getattr__(self, key):
        if key not in _PARAM_PROPS:
            raise AttributeError(f"Unknown material parameter '{key}'")
        gp = object.__getattribute__(self, "_group_proxy")
        group = gp._get_group()
        return getattr(group, key)

# [feature] api:_Group
@blender_api
class _Group:
    """A dynamics group proxy.

    Created via :meth:`Solver.create_group`.
    Material parameters are on :attr:`param`.
    Mutating methods return ``self``.

    Example::

        group = solver.create_group("Shirt", type="SHELL")
        group.add("Shirt").set_overlay_color(0.9, 0.2, 0.1)
        group.param.friction = 0.5
        group.param.shell_density = 1.0
    """

    def __init__(self, uuid: str):
        object.__setattr__(self, "_uuid", uuid)
        object.__setattr__(self, "_param", _ParamProxy(self))

    # [feature] api:_Group.uuid
    @property
    @blender_api
    def uuid(self) -> str:
        """The UUID of this group.  Stable across renames.

        Example::

            group = solver.create_group("Shirt", type="SHELL")
            same_group = solver.get_group(group.uuid)
        """
        return object.__getattribute__(self, "_uuid")

    # [feature] api:_Group.name
    @property
    @blender_api
    def name(self) -> str:
        """Display name of this group.

        It is empty for a group never named; the panel then shows ``Group N``.

        Example::

            for g in solver.get_groups():
                if g.name == "WovenStrands":
                    g.delete()
        """
        return self._get_group().name

    # [feature] api:_Group.slot
    @property
    @blender_api
    def slot(self) -> int:
        """The ``object_group_N`` slot index this group occupies.

        Group operators use it.
        It can differ from the display index after groups are deleted.

        Raises:
            ValueError: If no slot holds this group's UUID.

        Example::

            group = solver.create_group("Shirt", type="SHELL")
            print(f"stored in object_group_{group.slot}")
        """
        from ...models.groups import get_group_slot_index

        # Resolve the group first, so this property accepts exactly the
        # handles every other accessor on the proxy accepts:
        # get_group_slot_index answers for any slot carrying the UUID,
        # without consulting the slot's own state.
        self._get_group()
        slot = get_group_slot_index(bpy.context.scene, self._uuid)
        if slot is None:
            raise ValueError(f"Group '{self._uuid}' not found")
        return slot

    # [feature] api:_Group.type
    @property
    @blender_api
    def type(self) -> str:
        """Dynamics type of this group, set at creation.

        One of ``"SOLID"``, ``"SHELL"``, ``"ROD"``, ``"STATIC"``, ``"PDRD"``, ``"SAND"``.

        Example::

            for g in solver.get_groups():
                if g.type == "ROD":
                    g.param.length_factor = 0.97
        """
        return self._get_group().object_type

    # [feature] api:_Group.param
    @property
    @blender_api
    def param(self) -> _ParamProxy:
        """Material and simulation parameter proxy.  See :class:`GroupParam`.

        Example::

            group.param.friction = 0.5
            group.param.shell_density = 1.0
        """
        return object.__getattribute__(self, "_param")

    def _get_group(self):
        from ...models.groups import get_group_by_uuid

        group = get_group_by_uuid(bpy.context.scene, self._uuid)
        if group is None:
            raise ValueError(f"Group '{self._uuid}' not found")
        return group

    # -- Overlay -------------------------------------------------------------

    # [feature] api:_Group.set_overlay_color
    @blender_api
    def set_overlay_color(self, r: float, g: float, b: float, a: float = 1.0) -> "_Group":
        """Set the viewport overlay color for this group and enable it.

        Args:
            r: Red channel in ``[0, 1]``.
            g: Green channel in ``[0, 1]``.
            b: Blue channel in ``[0, 1]``.
            a: Alpha in ``[0, 1]`` (default ``1.0``).

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If a channel is outside ``[0, 1]``.

        Example::

            group.set_overlay_color(0.9, 0.2, 0.1)  # red overlay
        """
        from ...mcp.handlers import group as group_tools
        from .solver import _handler_result

        _handler_result(
            group_tools.set_group_overlay_color,
            group_uuid=self._uuid, r=r, g=g, b=b, a=a,
        )
        return self

    # -- Object assignment ---------------------------------------------------

    # [feature] api:_Group.add
    @blender_api
    def add(self, *object_names: str) -> "_Group":
        """Add objects to this group by name.

        Every group type takes meshes.
        A ROD group also takes curves and Hair Curves objects, simulated as rods.
        Each Hair Curves point is a rod vertex.
        Hair added first sets the rest angle from the groom and a zero contact offset.
        A padlocked offset keeps its value.
        Surface-attached hair gets a ``Roots`` pin holding each curve's first segment.

        Args:
            *object_names: One or more Blender object names.

        Returns:
            ``self`` for chaining.

        Raises:
            RuntimeError: For a missing, unassignable, unselectable or linked
                object, or a call that would add nothing.  Nothing is added then.
                A call naming only objects already in this group is accepted.
                Wrong-type or already-grouped objects are skipped with a warning.

        Example::

            group.add("Shirt", "Skirt", "Sleeve")
        """
        import json

        bpy.ops.zozo_contact_solver.add_objects_to_group(
            group_uuid=self._uuid, object_names=json.dumps(list(object_names))
        )
        return self

    # [feature] api:_Group.remove
    @blender_api
    def remove(self, object_name: str) -> "_Group":
        """Remove an object from this group.

        Its pins, merge pairs, allowance entries and playback cache go too.
        So do its per-object settings, such as Velocity Overwrite, static ops
        and collision windows.
        The cache file is deleted for good, even if the removal is undone.

        Args:
            object_name: Name of the object to remove.

        Returns:
            ``self`` for chaining.

        Raises:
            RuntimeError: For an object not in this group, or while Render
                Animation runs.

        Example::

            group.remove("Sleeve")
        """
        bpy.ops.zozo_contact_solver.remove_object_from_group(
            group_uuid=self._uuid, object_name=object_name,
        )
        return self

    # -- Initial velocity ----------------------------------------------------

    # [feature] api:_Group.set_velocity
    @blender_api
    def set_velocity(self, object_name: str,
                     direction: tuple[float, float, float],
                     speed: float, frame: int = 1,
                     angular_axis: "int | str" = "PC3",
                     angular_speed: float = 0.0,
                     angular_axis_custom: tuple[float, float, float] = (0.0, 0.0, 1.0),
                     enable_translational: bool = True,
                     enable_angular: bool | None = None) -> "_Group":
        """Keyframe a velocity on an object in this group.

        Use ``frame=1`` for the initial velocity, later frames for a schedule.

        Args:
            object_name: An object added with :meth:`add`.
            direction: ``(dx, dy, dz)`` velocity direction; normalized.
            speed: Velocity magnitude in m/s.
            frame: Frame the keyframe takes effect; ``1`` (default) is initial.
            angular_axis: Spin axis (SOLID, SHELL, PDRD only):
                ``"PC1"``/``"PC2"``/``"PC3"`` (principal axes of the simulated
                geometry), ``"X"``/``"Y"``/``"Z"`` (world), or ``"CUSTOM"``.
                ``0``/``1``/``2`` mean ``PC1``/``PC2``/``PC3``.  Ignored when
                ``angular_speed == 0``.
            angular_speed: Signed spin speed in degrees per second.
            angular_axis_custom: World ``(x, y, z)`` axis for ``"CUSTOM"``;
                normalized.
            enable_translational: Overwrite translational velocity at this frame.
            enable_angular: Overwrite angular velocity.  Defaults to ``True``
                only when ``angular_speed`` is non-zero.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If the object is not in this group, the frame already has
                a keyframe or is below 1.  Also if ``speed`` is
                negative, ``angular_axis`` is invalid, or a non-zero ``angular_speed`` has
                ``enable_angular=False``.  Also for a STATIC group, or a spin on
                ROD or SAND.

        Example::

            ball = solver.create_group("Ball", type="SOLID")
            ball.add("Sphere")
            ball.set_velocity("Sphere", direction=(1, 0, 0), speed=2.3)
        """
        # The MCP tool add_velocity_keyframe's body, so the two accept and
        # refuse the same keyframes.
        from ...mcp.handlers import object_ops
        from .solver import _handler_result

        _handler_result(
            object_ops.add_velocity_keyframe,
            group_uuid=self._uuid,
            object_name=object_name,
            frame=frame,
            direction=list(direction),
            speed=speed,
            angular_axis=angular_axis,
            angular_speed=angular_speed,
            # Read only under CUSTOM, and the tool refuses it elsewhere.
            # The identifier is matched in any case, as the tool resolves it.
            angular_axis_custom=(
                list(angular_axis_custom)
                if str(angular_axis).upper() == "CUSTOM" else None
            ),
            enable_translational=enable_translational,
            enable_angular=enable_angular,
        )
        return self

    # [feature] api:_Group.set_hinge
    @blender_api
    def set_hinge(self, object_name: str, pca_axis: int | None = None,
                  enable: bool = True) -> "_Group":
        """Hinge a PDRD body in this group.

        The body's position is locked; it rotates only about one principal axis of its rest shape.
        The setting is per object.

        Args:
            object_name: An object added with :meth:`add`.
            pca_axis: Free axle: ``0`` (largest extent), ``1`` (middle) or ``2``
                (thinnest, usual for gears).  Omit to keep the current one
                (initially ``2``).  A different axle is refused with ``enable=False``.
            enable: ``False`` clears the hinge.

        Returns:
            ``self`` for chaining.

        Raises:
            ValueError: If the group is not PDRD, the object is not in it, or
                ``pca_axis`` is not 0, 1 or 2.

        Example::

            gears = solver.create_group("Gears", type="PDRD")
            gears.add("GearA")
            gears.set_hinge("GearA", pca_axis=2)
        """
        # The MCP tool set_pdrd_hinge's body, so the two refuse alike.
        from ...mcp.handlers import object_ops
        from .solver import _handler_result

        _handler_result(
            object_ops.set_pdrd_hinge,
            group_uuid=self._uuid,
            object_name=object_name,
            enable=enable,
            pca_axis=pca_axis,
        )
        return self

    # -- Pin management ------------------------------------------------------

    # [feature] api:_Group.create_pin
    @blender_api
    def create_pin(self, object_name: str, vertex_group_name: str,
                   indices: list[int] | None = None,
                   weights: list[float] | None = None) -> _Pin:
        """Pin a mesh vertex group, curve control points or Hair Curves points.

        Args:
            object_name: Name of the mesh, curve or Hair Curves object.
            vertex_group_name: Mesh: an existing vertex group.  Curve: a name,
                stored as the ``_pin_<name>`` property.  Hair Curves: a point
                attribute, or ``"Roots"`` (each curve's first segment).  Boolean
                attributes hold marked points; float ones hold weights above zero.
            indices: Curve or Hair Curves point indices.  Writes the property or
                attribute before registering the pin.  Must be ``None`` for
                meshes.
            weights: Hair Curves only, one per index, above 0 and at most 1.  A
                pulling pin (:meth:`Pin.pull`) scales each point's strength by its
                weight.  An exact pin ignores weights.

        Returns:
            A :class:`Pin` proxy.

        Raises:
            ValueError: If the object is missing or of the wrong type, the vertex
                group, property or attribute is missing.  Also if ``indices`` is
                given for a mesh, or ``weights`` comes without Hair Curves
                ``indices``.  Also if an index is out of range, or the pin exists
                and ``indices`` do not rewrite it.

        Example::

            # Mesh: vertex group must already exist.
            pin = group.create_pin("Cloth", "collar")
            pin.move_by(delta=(0, 0, 0.2), frame_start=1, frame_end=60)

            # Curve: define and bind in one call.
            rod_group = solver.create_group("Rods", type="ROD")
            rod_group.add("WovenCylinder", "Hair")
            rod_pin = rod_group.create_pin(
                "WovenCylinder", "left", indices=[0, 7, 14, 21],
            )

            # Hair Curves without a Surface: the roots need no indices.
            # (With a Surface, add() has already made this pin.)
            hair_pin = rod_group.create_pin("Hair", "Roots")

            # Hair Curves: a pull fading toward the tip.
            goal = rod_group.create_pin(
                "Hair", "Goal", indices=[1, 2, 3, 4],
                weights=[1.0, 0.6, 0.3, 0.1],
            )
            goal.pull(strength=5.0)
        """
        # The MCP tool's own body: a pin the group already holds is refused,
        # indices are read as integers, and every refusal comes before the
        # curve or hair points are written.
        from ...mcp.handlers import group as group_tools
        from ...models.groups import encode_vertex_group_identifier
        from .solver import _handler_result

        _handler_result(
            group_tools.add_pin_vertex_group,
            group_uuid=self._uuid,
            vertex_group_identifier=encode_vertex_group_identifier(
                object_name, vertex_group_name),
            indices=None if indices is None else list(indices),
            weights=None if weights is None else list(weights),
        )
        return _Pin(self._uuid, object_name, vertex_group_name)

    # [feature] api:_Group.get_pins
    @blender_api
    def get_pins(self) -> list[_Pin]:
        """Return all pins in this group as :class:`Pin` proxies.

        Example::

            for pin in group.get_pins():
                print(pin.object_name, pin.vertex_group_name)
        """
        from ...models.groups import decode_vertex_group_identifier

        group = self._get_group()
        result = []
        for pin in group.pin_vertex_groups:
            obj_name, vg_name = decode_vertex_group_identifier(pin.name)
            if obj_name and vg_name:
                result.append(
                    _Pin(self._uuid, obj_name, vg_name, pin.object_uuid)
                )
        return result

    # -- Lifecycle -----------------------------------------------------------

    # [feature] api:_Group.delete
    @blender_api
    def delete(self) -> None:
        """Delete this group and every pin it owns.

        Raises:
            RuntimeError: If the group no longer exists.

        Example::

            group.delete()
        """
        bpy.ops.zozo_contact_solver.delete_group(group_uuid=self._uuid)

    def __repr__(self):
        try:
            group = self._get_group()
            name = group.name or "unnamed"
            return f"Group({name!r}, uuid={self._uuid!r})"
        except ValueError:
            return f"Group(deleted, uuid={self._uuid!r})"
