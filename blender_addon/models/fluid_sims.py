# File: fluid_sims.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scene's fluid simulators, the groups they influence and the objects that
# blow air into them, answered in ONE place for the panel, the encoder,
# the MCP tools and the Python API.
#
# A group holds the simulator it picked by UUID, so a rename keeps the link,
# and beside it the name, for the day the simulator is gone. A link whose
# simulator is gone is never dropped by itself: the group's panel marks it and
# Transfer refuses it by name.

from __future__ import annotations

import math
import uuid

from ..i18n.text import iface_

# The group types the air can push: those with a surface, and rods, by the drag
# on their strands. Sand has neither.
INFLUENCED_TYPES = ("SOLID", "SHELL", "ROD", "PDRD", "STATIC")

# What hair and most fibers weigh, in kg/m^3, as the solver has it (hair.rs).
FIBER_DENSITY = 1300.0

DEFAULT_NAME = "Fluid"

# What a profile carries of a simulator beside its name. Its emitters are
# objects of the scene, which another scene does not hold.
SETTINGS = ("cell_from", "cell_size", "cells_per_edge", "smallest_cell", "object_share", "max_cells", "air_density", "wind",
            "vorticity", "detail", "surface_cells", "levels", "rebuild_every",
            "max_iterations", "residual", "residual_speed", "sweeps", "stop_unsolved", "two_way")
EMITTER_SETTINGS = ("aim", "speed", "velocity", "use_frame_range", "frame_start", "frame_end")


# --- the simulators --------------------------------------------------------


def sim_by_uuid(state, uid: str):
    return next((s for s in state.fluid_sims if s.uuid == uid), None) if uid else None


def sim_by_name(state, name: str):
    return next((s for s in state.fluid_sims if s.name == name), None) if name else None


def active_sim(state):
    """The simulator picked in the panel's list, or None."""
    index = state.fluid_sims_index
    return state.fluid_sims[index] if 0 <= index < len(state.fluid_sims) else None


def unique_name(wanted: str, taken) -> str:
    """*wanted*, or *wanted* with the first number that makes it unlike *taken*."""
    name, number = wanted, 2
    while name in taken:
        name, number = f"{wanted} {number}", number + 1
    return name


def add_sim(state, name: str = ""):
    """A new simulator with the default settings, picked in the list."""
    sim = state.fluid_sims.add()
    sim.uuid = str(uuid.uuid4())
    sim.name = name or DEFAULT_NAME  # numbered when another has it
    state.fluid_sims_index = len(state.fluid_sims) - 1
    return sim


def claim_name(state, sim) -> None:
    """Give *sim*, just named, the groups that name it and have no simulator:
    theirs was removed, or their material came from a profile. The picker shows
    them the name, so they mean the simulator that has it."""
    from .groups import iterate_object_groups

    for group in iterate_object_groups(state.id_data):
        if group.fluid_sim_name == sim.name and sim_by_uuid(state, group.fluid_sim_uuid) is None:
            group.fluid_sim_uuid = sim.uuid


def remove_sim(state, index: int) -> None:
    """Remove a simulator. The groups that picked it keep its name, which
    their panel then marks as gone."""
    from .collection_utils import index_after_removal
    from .groups import iterate_object_groups

    sim = state.fluid_sims[index]
    for group in iterate_object_groups(state.id_data):
        if group.fluid_sim_uuid == sim.uuid:
            group.fluid_sim_name = sim.name
    state.fluid_sims.remove(index)
    left = len(state.fluid_sims)
    state.fluid_sims_index = index_after_removal(state.fluid_sims_index, [index], left) if left else -1


# --- which groups a simulator influences -----------------------------------


def _sims_of(group):
    """The state whose simulators *group* picks from, or None for the material
    clipboard, which is on the window manager and holds the name alone."""
    from .groups import get_addon_data, has_addon_data

    owner = group.id_data
    return get_addon_data(owner).state if has_addon_data(owner) else None


def influence_name(group) -> str:
    """The name of the simulator *group* picked: its name now, or the one it
    had when it is gone. Empty for none."""
    state = _sims_of(group) if group.fluid_sim_uuid else None
    sim = sim_by_uuid(state, group.fluid_sim_uuid) if state is not None else None
    return sim.name if sim is not None else group.fluid_sim_name


def set_influence(group, name: str) -> None:
    """Pick the simulator *name* for *group*; an empty name picks none. A name
    no simulator has is kept and marked, as one that is gone is: a material
    loaded from a profile may name one this scene does not have."""
    if name == influence_name(group):
        return
    state = _sims_of(group)
    sim = sim_by_name(state, name) if state is not None else None
    group.fluid_sim_uuid = sim.uuid if sim is not None else ""
    group.fluid_sim_name = name


def no_such_sim(name: str) -> str:
    return iface_("There is no fluid simulator '{name}'").format(name=name)


def picks_missing_sim(group) -> bool:
    """Whether *group* names a simulator the scene does not have."""
    return bool(influence_name(group)) and sim_by_uuid(_sims_of(group), group.fluid_sim_uuid) is None


def influence_problem(group) -> str:
    """Why the simulator *group* picked cannot be used, or ""."""
    name = influence_name(group)
    if not name:
        return ""
    if group.object_type not in INFLUENCED_TYPES:
        return iface_("a Sand group has no surface for the air to push on; "
                      "clear its fluid simulator")
    if picks_missing_sim(group):
        return iface_("its fluid simulator '{name}' is not in the scene; pick another one or "
                      "clear it").format(name=name)
    return ""


def influence_refuses_value(group, prop: str, value) -> bool:
    """Whether a profile load or a paste would give a Sand group a
    fluid simulator, which it is never offered."""
    return prop == "fluid_sim" and bool(value) and group.object_type not in INFLUENCED_TYPES


def strands_of(density: float, diameter: float) -> int:
    """How many strands *diameter* meters thick a rod of *density* kg/m stands
    for in the air: as many as weigh the same, and at least one."""
    return max(1, round(density / (FIBER_DENSITY * 0.25 * math.pi * diameter ** 2)))


def packed_width(density: float) -> float:
    """How thick in meters the strands of a rod of *density* kg/m are as one solid
    round bundle: a density meant for something else shows at once."""
    return math.sqrt(4.0 * density / (math.pi * FIBER_DENSITY))


def influenced_groups(scene, sim) -> list:
    """The active groups that picked *sim* and can use it."""
    from .groups import iterate_active_object_groups

    return [g for g in iterate_active_object_groups(scene)
            if g.fluid_sim_uuid == sim.uuid and g.object_type in INFLUENCED_TYPES]


# --- emitters --------------------------------------------------------------


def emitter_object(emitter):
    from ..core.uuid_registry import get_object_by_uuid

    return get_object_by_uuid(emitter.uuid) if emitter.uuid else None


def emitter_name(emitter) -> str:
    """The object's name now, or the one it had when it is gone."""
    obj = emitter_object(emitter)
    return obj.name if obj is not None else emitter.name


class SceneFacts:
    """What :func:`object_problem` asks of *scene*, read once for many
    objects: asked per object, each answer walks the scene and its groups."""

    def __init__(self, scene):
        from .groups import iterate_active_object_groups

        self.by_name, self.group_of = {}, {}
        for obj in scene.objects:
            self.by_name.setdefault(obj.name, obj)
        for group in iterate_active_object_groups(scene):
            for assigned in group.assigned_objects:
                self.group_of.setdefault(assigned.uuid, group)


def object_problem(scene, obj, facts=None) -> str:
    """Why *obj* cannot blow air, or "". It reads declarations only, so a
    panel may ask while it draws; Transfer also reads the mesh. *facts* is the
    :class:`SceneFacts` of the scene, for a caller that asks about many. One
    that asks within ``object_index`` need not hold them: they are read once
    there."""
    from ..core.uuid_registry import get_object_uuid, index_memo

    if facts is None:
        facts = index_memo(("scene facts", scene.as_pointer()), lambda: SceneFacts(scene))
    if facts.by_name.get(obj.name) != obj:
        return iface_("it is not in this scene")
    if obj.type != "MESH":
        return iface_("it is not a mesh")
    if not len(obj.data.polygons) and not len(obj.modifiers):
        return iface_("it has no faces")
    uid = get_object_uuid(obj)
    group = facts.group_of.get(uid) if uid else None
    if group is not None:
        return iface_("it is in the dynamics group '{group}', whose objects do not blow "
                      "air; use a separate object").format(
                          group=group.name or iface_("Dynamics Group"))
    return ""


def emitter_problem(scene, emitter, facts=None) -> str:
    """Why *emitter* cannot be sent, or "", from declarations only. *facts* is
    as for :func:`object_problem`."""
    obj = emitter_object(emitter)
    if obj is None:
        return iface_("it is no longer in the file")
    return object_problem(scene, obj, facts)


def emitter_is_idle(emitter) -> bool:
    """Whether *emitter* moves no air: it has no velocity of its own, and
    nothing moves its object."""
    from ..core.force_field import _could_move

    obj = emitter_object(emitter)
    blows = emitter.speed > 0.0 if emitter.aim == "OBJECT" else any(emitter.velocity)
    return not (obj is None or blows or _could_move(obj))


def find_emitter(sim, name: str) -> int:
    """The place of the emitter *name* in *sim*, or -1."""
    return next((i for i, e in enumerate(sim.emitters) if emitter_name(e) == name), -1)


def add_emitter(scene, sim, obj, facts=None):
    """Make *obj* blow air into *sim*. Raises ValueError saying why it
    cannot. *facts* is as for :func:`object_problem`."""
    from ..core.encoder import seed_window_at_start
    from ..core.fluid_sim import surface_problem
    from ..core.uuid_registry import get_or_create_object_uuid
    from .groups import get_addon_data

    why = object_problem(scene, obj, facts)
    if why:
        raise ValueError(iface_("'{name}' cannot be an emitter: {why}").format(name=obj.name, why=why))
    uid = get_or_create_object_uuid(obj)
    if not uid:
        raise ValueError(iface_("'{name}' cannot be an emitter: it is linked from another .blend; "
                                "make it local first").format(name=obj.name))
    why = surface_problem(obj)
    if why:
        raise ValueError(iface_("'{name}' cannot be an emitter: {why}").format(name=obj.name, why=why))
    if any(e.uuid == uid for e in sim.emitters):
        raise ValueError(iface_("'{name}' is already an emitter of '{sim}'").format(
            name=obj.name, sim=sim.name))
    state = get_addon_data(scene).state
    emitter = sim.emitters.add()
    emitter.uuid, emitter.name = uid, obj.name
    seed_window_at_start(emitter, state)
    sim.emitters_index = len(sim.emitters) - 1
    return emitter


def remove_emitter(sim, index: int) -> None:
    from .collection_utils import index_after_removal

    sim.emitters.remove(index)
    left = len(sim.emitters)
    sim.emitters_index = index_after_removal(sim.emitters_index, [index], left) if left else -1


# --- profiles --------------------------------------------------------------


def read_profile_rows(state) -> list[dict]:
    """The simulators as a scene profile holds them."""
    from ..core.float_text import decimal_floats

    return [{"name": sim.name,
             **{key: decimal_floats(list(sim.wind) if key == "wind" else getattr(sim, key))
                for key in SETTINGS}}
            for sim in state.fluid_sims]


def profile_refusals(rows) -> list[str]:
    """Why the names of a profile's simulators cannot be used, one per row."""
    from ..core.display_names import name_text_refusal

    out, seen = [], set()
    for row in rows if isinstance(rows, list) else []:
        name = row.get("name", "") if isinstance(row, dict) else ""
        why = name_text_refusal(iface_("The simulator name"), name)
        if why:
            out.append(why)
        elif name in seen:
            out.append(iface_("Two fluid simulators are named '{name}'.").format(name=name))
        seen.add(name if isinstance(name, str) else None)
    return out


def apply_profile_rows(state, rows) -> None:
    """Make the scene's simulators those of a profile. One the scene holds
    under the same name stays the same simulator, its emitters and the groups
    that picked it included."""
    names = [row["name"] for row in rows]
    for index in reversed(range(len(state.fluid_sims))):
        if state.fluid_sims[index].name not in names:
            remove_sim(state, index)
    for row in rows:
        sim = sim_by_name(state, row["name"]) or add_sim(state, row["name"])
        for key in SETTINGS:
            if key in row:
                setattr(sim, key, row[key])
