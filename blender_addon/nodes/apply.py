# File: nodes/apply.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Writes an evaluated setup into the add-on's own data, where the encoder, the
# overlays and the panels read it as they read what the panels wrote.
#
# The setup is cut into sections (one object's velocity keyframes, one pin,
# one collider). The graph's record, kept on its node tree, holds for each
# section a digest of what the graph asked for and of what the scene held once
# it was written. A section whose two digests still match is left alone, so a
# second Apply changes nothing, and an edit made in a panel since then is
# seen and put back. A setting the graph never named is never touched.

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from types import GeneratorType

import bpy  # pyright: ignore
import numpy as np

from ..models.defaults import MAX_COLLISION_WINDOWS
from ..core.compat import seam_runs
from ..core.direction_pairs import Resulting
from ..core.encoder import resolve_start_frame
from ..core.stepped import BUDGET, drain, lent, sliced
from . import refusals
from .graph import GraphError
from .pickers import SCRIPT
from .world import objects_by_name


# What the Flow View node writes: the properties, as `dump` names them.
FLOW_VIEW_FIELDS = ("flow_view_show", "flow_view_kind", "flow_view_quantity", "flow_view_axis",
                    "flow_view_position", "flow_view_density", "flow_view_opacity", "flow_view_auto_range",
                    "flow_view_top", "fluid_grid_show",
                    "flow_tracer_release", "flow_tracer_object", "flow_tracer_steady", "flow_tracer_frame",
                    "flow_tracer_count", "flow_tracer_life", "flow_tracer_trail")


class Step:
    def __init__(self, text: str, run, node: str = "", losing: str = "", removes=None):
        self.text, self.run, self.node, self.losing = text, run, node, losing
        self.removes = removes  # the group an object leaves, or that is deleted

    def report(self) -> dict:
        row = {"node": self.node, "change": self.text}
        if self.losing:
            row["loses"] = self.losing
        return row


class Gone(GraphError):
    """What a section wrote is no longer in the scene."""


def held_digest(current):
    """The digest of what the scene holds of a section, or None where it is gone."""
    try:
        return digest(current())
    except Gone:
        return None


def call(tool: str, **args) -> dict:
    """One tool's body, with its own checks and refusals."""
    from ..mcp.decorators import get_handler_registry

    result = get_handler_registry()[tool]["func"](args)
    if result.get("status") == "error":
        raise GraphError(result["message"])
    return result


def settable(tool: str) -> list:
    """The properties *tool* writes."""
    from ..mcp.decorators import get_handler_registry
    from ..mcp.rna_bindings import tool_bindings

    func = get_handler_registry()[tool]["func"]
    return [p.identifier for p in tool_bindings(tool, getattr(func, "_original_func", func)).values()]


def digest(data) -> str:
    def encode(value):
        if isinstance(value, np.ndarray):
            return hashlib.blake2b(np.ascontiguousarray(value).tobytes(), digest_size=12).hexdigest()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))

    text = json.dumps(data, sort_keys=True, default=encode)
    return hashlib.blake2b(text.encode(), digest_size=12).hexdigest()


# Stored, but not settings: list cursors, eyes and what Blender derives.
_NOT_SETTINGS = ("rna_type", "show_overlay", "preview", "show_preview", "vg_hash", "full_pin_checked",
                 "full_pin_cached", "operations_index", "keyframes_index", "samples_index",
                 "show_vertex_spin", "show_max_towards_spin", "show_vertex_scale", "show_max_towards_scale")


# Set on a velocity keyframe, a static or pin operation and a collision window an
# Apply wrote. One without it was added by hand, and Apply leaves it there.
MARK = "from_graph"


def dump(item, names=None, marks=False):
    """A PropertyGroup's stored values, nested collections included. *marks*
    keeps :data:`MARK`, for a copy that is written back."""
    out = {}
    for prop in item.bl_rna.properties:
        name = prop.identifier
        if name in _NOT_SETTINGS or (names is not None and name not in names) or (name == MARK and not marks):
            continue
        value = getattr(item, name)
        if prop.type == "COLLECTION":
            out[name] = [dump(row, marks=marks) for row in value]
        elif prop.type == "POINTER":
            out[name] = value.name if value is not None and hasattr(value, "name") else None
        else:
            out[name] = list(value) if getattr(prop, "array_length", 0) else value
    return out


@contextmanager
def _kept(held, names=None):
    """Put back what *held* gives, a list of items or one item's *names*, when
    the write inside is refused after it has cleared it."""
    item = held()
    before = dump(item, names) if names is not None else [dump(row, marks=True) for row in item]
    try:
        yield
    except GraphError:
        if names is None:
            rows = held()
            rows.clear()
            for row in before:
                _restore(rows.add(), row)
        else:
            _restore(held(), before)
        raise


def _restore(item, values: dict) -> None:
    """Write what :func:`dump` read of *item* back. A pointer stays as it is."""
    for name, value in values.items():
        prop = item.bl_rna.properties[name]
        if prop.type == "COLLECTION":
            rows = getattr(item, name)
            rows.clear()
            for row in value:
                _restore(rows.add(), row)
        elif prop.type != "POINTER" and not prop.is_readonly:
            setattr(item, name, value)


def curve_keys(owner_path: str, scene) -> list:
    from ..core.utils import get_id_fcurves

    return [[c.array_index, [[*p.co, p.interpolation] for p in c.keyframe_points]]
            for c in get_id_fcurves(scene) if c.data_path == owner_path]


def write_curve(scene, path: str, keys: list, first) -> None:
    """Replace the keys at *path* by *keys*, joined by straight lines. *first*
    inserts one key through its tool, whose checks then stand for all."""
    from ..core.utils import get_id_fcurves

    for curve in [c for c in get_id_fcurves(scene) if c.data_path == path]:
        for frame in [p.co[0] for p in curve.keyframe_points]:
            scene.keyframe_delete(data_path=path, frame=frame, index=curve.array_index if curve.array_index else -1)
    if len(keys) == 0:
        return
    first(int(keys[0][0]), keys[0][1])
    for curve in [c for c in get_id_fcurves(scene) if c.data_path == path]:
        points = curve.keyframe_points
        points.add(len(keys) - len(points))
        flat = []
        for frame, value in keys:
            flat += [float(frame), float(value[curve.array_index] if isinstance(value, (list, tuple)) else value)]
        points.foreach_set("co", flat)
        for point in points:
            point.interpolation = "LINEAR"
        curve.update()
    # The field shows the value of the frame the timeline is on.
    owner_path, _, name = path.rpartition(".")
    owner = scene.path_resolve(owner_path)
    current = [c for c in get_id_fcurves(scene) if c.data_path == path]
    for curve in current:
        value = curve.evaluate(scene.frame_current)
        if isinstance(keys[0][1], (list, tuple)):
            getattr(owner, name)[curve.array_index] = value
        else:
            setattr(owner, name, value)


def _map_wanted(item, named) -> list:
    """What a weight map asks for, with each object under *named* of its name."""
    # The value weight 0 stands for is part of it: a map read from a scene may
    # run the other way, so that moving it alone must write the map anew too.
    return [item["low"], item["target"], [[w["frame"], {named(n): a.astype(np.float32) for n, a in w["objects"].items()}]
                                          for w in item["weights"]]]


def vertex_group_name(name: str) -> str:
    """A pin's vertex group, within the 63 bytes Blender keeps."""
    if len(name.encode()) <= 63:
        return name
    tail = hashlib.blake2b(name.encode(), digest_size=5).hexdigest()
    return name.encode()[:52].decode(errors="ignore") + " " + tail


def _dynamic_settings(kind: str) -> list:
    """The scene settings, as the tools call them, that the dynamic parameter
    *kind* drives."""
    from ..core.scene_schedule import param_props

    return ["gravity" if prop == "gravity_3d" else prop for prop in param_props(kind)]


def _map_source(parameter: str, at: int) -> str:
    """The attribute that holds sample *at* of the map the graph writes."""
    return f"ppf {parameter}" + (f" {at}" if at else "")


def _prop(name: str) -> str:
    """The property of the scene setting the tools call *name*."""
    return "gravity_3d" if name == "gravity" else name


def _by_hand(operation) -> bool:
    """Whether a pin operation was added outside Apply. One that follows the
    pin's keyframes or capture belongs to those."""
    return operation.op_type != "EMBEDDED_MOVE" and not operation.from_graph


def _same_place(kind: str, entry, values: dict) -> bool:
    """Whether writing *values* takes *entry*'s place: an object holds one
    velocity keyframe per frame, and a window twice is the same window."""
    if kind == "velocity":
        return entry.frame == values.get("frame")
    if kind == "collision_window":
        return (entry.frame_start, entry.frame_end) == (values.get("frame_start"), values.get("frame_end"))
    return False


class Planner:
    """The steps from what the scene holds to what a setup asks for."""

    def __init__(self, setup, record: dict, scene=None, adopting: bool = False):
        # Adopting records what the scene holds as what the graph wrote.
        self.adopting = adopting
        from ..models.groups import get_addon_data

        self.setup, self.scene = setup, scene or bpy.context.scene
        # No step adds, removes or renames an object.
        self.objects = objects_by_name(self.scene)
        self.root = get_addon_data(self.scene)
        self.state = self.root.state
        self.record = json.loads(json.dumps(record or {}))
        for key in ("groups", "scene", "colliders", "merges", "names", "seams", "tacks", "trims", "tailor", "fluid_sims", "made"):
            self.record.setdefault(key, {})
        self._key_by_uuid()
        self._key_targets_by_uuid()
        self.steps: list = []
        self.errors: list = []
        self.notes: list = []  # what Apply leaves as it is, to be told
        self.uuid_of: dict = {}   # setup group key -> uuid, once it exists
        self.leaving: set = set()  # UUIDs of objects a step takes out of a group
        self.unpaired: set = set()  # record keys of pairs a step removes
        self._fields: dict = {}   # prefixes -> the assigned object fields they name

    # -- Renamed objects ---------------------------------------------------------

    def _note_names(self, names):
        """Remember which object each of *names* is, by its UUID."""
        for name in names:
            if uuid := self._uuid(name):
                self.record["names"][uuid] = name

    def _follow_renames(self):
        """The record files what it wrote by UUID, but what a section asked for
        may name objects. Find what a renamed object was called, so the rename
        alone writes nothing."""
        self.renamed_from = {}
        for uuid, name in list(self.record["names"].items()):
            held = self._name(uuid)
            if not held:
                del self.record["names"][uuid]
            elif held != name:
                self.renamed_from[held] = name
                self.record["names"][uuid] = held

    def _old(self, name) -> str:
        """The name an object had when the record was written."""
        return self.renamed_from.get(name, name)

    def _key_by_uuid(self) -> None:
        """A record of before objects were keyed by UUID holds their names.
        One that names no object of the scene has nothing left to clear."""
        if self.record.get("object_keys") == "uuid":
            return
        self.record["object_keys"] = "uuid"

        noted = {name: uuid for uuid, name in self.record["names"].items()}

        def uuid(name):
            return noted.get(name) or self._uuid(name)

        for group in self.record["groups"].values():
            book = group["sections"]
            for key in [k for k in book if "|" in k]:
                held = book.pop(key)
                kind, _, rest = key.partition("|")
                if kind == "pin":
                    group_name, _, name = rest.rpartition("|")
                    if found := uuid(name):
                        book[f"pin|{found}|{group_name}"] = held
                elif found := uuid(rest):
                    book[f"{kind}|{found}"] = held
        merges = self.record["merges"]
        for key in list(merges):
            held = merges.pop(key)
            found = [uuid(n) for n in key.split("|", 1)]
            if all(found):
                merges["|".join(sorted(found))] = held

    def _key_targets_by_uuid(self) -> None:
        """A record of before force field targets were keyed by UUID holds the
        field's name. One that names no object of the scene has nothing left
        to clear."""
        if self.record.get("target_keys") == "uuid":
            return
        self.record["target_keys"] = "uuid"
        book = self.record["scene"]
        for key in [k for k in book if k.startswith("target ")]:
            held, name = book.pop(key), key[7:]
            if found := self._source_key(name):
                book[f"target {found}"] = held

    def _source_key(self, source) -> str:
        """What the record files a force field source under."""
        return source if source == SCRIPT else self._uuid(source)

    def _uuid(self, name) -> str:
        """The object's UUID, or "" before anything has given it one."""
        from ..core.uuid_registry import get_object_uuid

        obj = self.objects.get(name)
        return (get_object_uuid(obj) or "") if obj is not None else ""

    def _name(self, uuid) -> str:
        from ..core.uuid_registry import get_object_by_uuid

        obj = get_object_by_uuid(uuid)
        return obj.name if obj is not None else ""

    # -- Sections ---------------------------------------------------------------

    def section(self, book: dict, key: str, wanted, current, write, text: str, node: str, clear=None,
                before=None, stale=False, adopt=None):
        """One step when *wanted* or what the scene holds differs from the record.

        *wanted* empty means the graph does not name it: *clear* undoes what an
        earlier Apply wrote, and nothing is touched where none did. *before* is
        *wanted* as it read before an object it names was renamed. *stale* says
        an earlier step of this plan undoes what the section holds now.

        *key* is text, or gives it when asked: a new object has its UUID only
        once a step before this one has added it."""
        named = key if callable(key) else lambda: key
        key = named()
        held = book.get(key)
        if not wanted:
            if held is None:
                return
            if clear is None:
                book.pop(key)
                return

            def undo():
                clear()
                book.pop(named(), None)
            self.steps.append(Step(f"clear {text}", undo, node))
            return
        want = digest(wanted)
        if self.adopting and adopt is not None and held_digest(current) is not None:
            adopt()
        if held is not None and before is not None and held[0] == digest(before):
            held[0] = want

        now = held_digest(current)
        if self.adopting and now is not None:
            book[key] = [want, now]
            return

        def run():
            yield from _parts(write())
            book[named()] = [want, digest(current())]
        if not stale and held is not None and now is not None and held == [want, now]:
            return
        self.steps.append(Step(f"set {text}", run, node))

    # -- Everything --------------------------------------------------------------

    def plan(self) -> list:
        return drain(self.plan_steps(seconds=None))

    def plan_steps(self, seconds: "float | None" = BUDGET):
        """:meth:`plan` in slices of *seconds* (in one when None)."""
        from ..core.uuid_registry import object_index

        # A plan writes nothing, so one walk of the file finds every UUID the
        # record names, in each slice. The tools it reads with are its run's
        # own, so they are not refused for that run.
        @contextmanager
        def reading():
            with object_index(), lent():
                yield
        return (yield from sliced(self._plan(), reading, seconds))

    def _plan(self):
        busy = self._busy() or self._linked()
        if busy:
            self.errors.append(GraphError(busy).report())
            return []
        self._follow_renames()
        self._note_names(r["name"] for g in self.setup.groups for r in g["objects"])
        self._note_names(item[end] for part in ("merges", "seams", "tacks", "trims")
                         for item in self.setup.scene.get(part, []) for end in ("a", "b"))
        self._note_names(n for item in self.setup.scene.get("tailor", []) for n in item["objects"])
        self._note_names(e["object"] for s in self.setup.scene.get("fluid_sims", []) for e in s["emitters"])
        # The scene's own settings first: a value over time is checked against
        # the frame range, and a type may need one.
        if "connection" in self.setup.scene:
            values = self.setup.scene["connection"]
            self.section(self.record["scene"], "connection", values,
                         lambda: dump(self.root.ssh_state, values),
                         lambda: call("set_connection_settings", settings=values), "connection settings", "")
        self._match_groups()
        groups = self.setup.groups
        # Groups take their slots in the setup's order. A pin that follows a
        # surface waits: the collider has to be in its Static group first.
        following = []
        self.books: dict = {}  # setup group key -> its record sections
        sims = self.setup.scene.get("fluid_sims", [])
        self._fluid_sims(sims)  # before the groups, whose materials pick one
        #: How far the plan is, for a progress bar.
        self.progress = 0.0
        total = sum(len(g["objects"]) + len(g["pins"]) for g in groups) or 1
        done = 0
        for group in groups:
            yield
            late = any(p["settings"].get("follow_surface") for p in group["pins"])
            if late:
                following.append(group)
            for _ in self._group(group, pins=not late):
                done += 1
                self.progress = min(1.0, done / total)
                yield
        for group in following:
            for _ in self._pins(group, self.books[group["key"]]):
                done += 1
                self.progress = min(1.0, done / total)
                yield
        self._drop_fluid_sims({s["name"] for s in sims})
        self._scene()
        self._unread_data()
        self._refused_steps()
        return self.steps

    def _refused_steps(self):
        """What a tool refuses whatever the graph says, asked before the first
        write so an Apply is not left half done."""
        from ..mcp.handlers.connection import _connection_setting_lock
        from ..ui.dynamics.group_ops import group_removal_refusal
        from ..ui.dynamics.utils import group_key_refusal

        removals = [step for step in self.steps if step.removes]
        if removals and (refusal := group_removal_refusal()):
            self.errors.append(GraphError(f"cannot {removals[0].text}: {refusal}", removals[0].node).report())
        for step in removals:
            group, deleted = step.removes
            if deleted and (refusal := group_key_refusal(self.scene, [group])):
                self.errors.append(GraphError(f"cannot {step.text}: {refusal}", step.node).report())
        if any(step.text == "set connection settings" for step in self.steps):
            from ..mcp.rna_bindings import stored_equal

            ssh_state = self.root.ssh_state
            for name, value in self.setup.scene["connection"].items():
                if name in ssh_state.bl_rna.properties and not stored_equal(ssh_state, name, value) \
                        and (reason := _connection_setting_lock(name)):
                    self.errors.append(GraphError(f"cannot change {name}: {reason}").report())

    def _busy(self) -> str:
        editing = [o.name for g in self.setup.groups for r in g["objects"]
                   if (o := self.objects.get(r["name"])) is not None and o.mode == "EDIT"]
        return f"leave Edit Mode on {', '.join(editing)} first" if editing else ""

    def _linked(self) -> str:
        """Why a weight map or a selected pin cannot be written: both go into
        the object's own data."""
        from ..core.linked_data import linked_data_refusal

        names = {n for g in self.setup.groups for m in g["maps"] for w in m["weights"] for n in w["objects"]}
        names |= {p["object"] for g in self.setup.groups for p in g["pins"] if p["indices"] is not None}
        return linked_data_refusal([self.objects[n] for n in sorted(names)])

    # -- Groups --------------------------------------------------------------------

    def _match_groups(self):
        """Pair the setup's groups with the ones an earlier Apply made."""
        from ..core.uuid_registry import get_object_uuid
        from ..models.groups import N_MAX_GROUPS, get_active_group_by_uuid, iterate_active_object_groups

        record = self.record["groups"]
        for uuid in list(record):
            if get_active_group_by_uuid(self.scene, uuid) is None:
                del record[uuid]
        held = {}
        for uuid in record:
            group = get_active_group_by_uuid(self.scene, uuid)
            held[uuid] = {a.uuid for a in group.assigned_objects}
        wanted = {}
        for group in self.setup.groups:
            wanted[group["key"]] = {
                get_object_uuid(self.objects[r["name"]]) for r in group["objects"]} - {None, ""}
        # The most shared objects first, so a split keeps the larger part's group.
        pairs = sorted(
            ((len(wanted[g["key"]] & held[u]), g["key"], u) for g in self.setup.groups for u in held
             if record[u]["node"] == g["node"]),
            key=lambda row: (-row[0], row[1], row[2]))
        taken = set()
        for _, key, uuid in pairs:
            if key not in self.uuid_of and uuid not in taken:
                self.uuid_of[key] = uuid
                taken.add(uuid)
        # A node renamed, or made anew, over the same objects keeps their group.
        for _, key, uuid, node in sorted(
                ((-len(wanted[g["key"]] & held[u]), g["key"], u, g["node"]) for g in self.setup.groups for u in held
                 if wanted[g["key"]] & held[u])):
            if key not in self.uuid_of and uuid not in taken:
                self.uuid_of[key] = uuid
                taken.add(uuid)
                record[uuid]["node"] = node
        for uuid in [u for u in held if u not in taken]:
            self.leaving |= held[uuid]
            group = get_active_group_by_uuid(self.scene, uuid)
            self.steps.append(Step(
                f"delete group '{group.name}'", lambda u=uuid: (call("delete_group", group_uuid=u), record.pop(u, None)),
                record[uuid]["node"], self._caches(group, held[uuid]), removes=(group, True)))
        # An object may move between two of the graph's groups: it leaves first.
        for group in self.setup.groups:
            uuid = self.uuid_of.get(group["key"])
            if uuid is None:
                continue
            live = get_active_group_by_uuid(self.scene, uuid)
            for assigned in live.assigned_objects:
                if assigned.uuid in wanted[group["key"]]:
                    continue
                from ..mcp.handlers.group import assigned_object_name

                name = assigned_object_name(assigned)
                self.leaving.add(assigned.uuid)
                self.steps.append(Step(
                    f"remove {name} from group '{live.name}'",
                    lambda u=uuid, n=name, o=assigned.uuid: self._remove_object(u, n, o), group["node"],
                    self._caches(live, {assigned.uuid}), removes=(live, False)))
        others = [g for g in iterate_active_object_groups(self.scene) if g.uuid not in record]
        by_hand = {a.uuid: g for g in others for a in g.assigned_objects}
        for group in self.setup.groups:
            for row in group["objects"]:
                owner = by_hand.get(get_object_uuid(self.objects[row["name"]]) or "-")
                if owner is not None:
                    self.errors.append(GraphError(
                        f"object '{row['name']}' is in group '{owner.name or 'unnamed'}', which this graph did not "
                        "make; remove it there, or turn the scene into a graph with Graph from Scene",
                        group["node"], "objects").report())
        if len(others) + len(self.setup.groups) > N_MAX_GROUPS:
            self.errors.append(GraphError(
                f"the setup needs {len(self.setup.groups)} groups and {len(others)} others exist; a scene holds "
                f"{N_MAX_GROUPS}. Values that differ per object make a group each").report())

    def _caches(self, group, uuids) -> str:
        from ..core.uuid_registry import get_object_by_uuid

        names = [o.name for u in uuids if u and (o := get_object_by_uuid(u)) is not None
                 and any(m.type == "MESH_CACHE" for m in o.modifiers)]
        return f"the fetched animation of {', '.join(sorted(names))}" if names else ""

    def _remove_object(self, uuid, name, object_uuid):
        call("remove_object_from_group", group_uuid=uuid, object_name=name)
        sections = self.record["groups"][uuid]["sections"]
        for key in [k for k in sections if "|" in k and k.split("|")[1] == object_uuid]:
            del sections[key]

    def _live(self, key):
        from ..models.groups import get_active_group_by_uuid

        group = get_active_group_by_uuid(self.scene, self.uuid_of.get(key, "-"))
        if group is None:
            raise Gone("the group is gone")
        return group

    def _group(self, want, pins=True):
        key, node = want["key"], want["node"]
        label = f"group '{want['name']}'"
        exists = key in self.uuid_of
        if exists:
            book = self.record["groups"][self.uuid_of[key]]["sections"]
            live = self._live(key)
            if live.object_type != want["type"]:
                was = live.object_type

                def retype():
                    call("set_group_type", group_uuid=self.uuid_of[key], type=want["type"])
                    if was == "ROD":
                        self._drop_rod_values(self._live(key))
                self.steps.append(Step(f"change {label} to {want['type']}", retype, node))
                if was == "SHELL":
                    self._left_on_the_mesh(want, book)
            if live.name != want["name"]:
                self.steps.append(Step(f"rename group '{live.name}' to '{want['name']}'", lambda: call(
                    "rename_group", group_uuid=self.uuid_of[key], name=want["name"]), node))
        else:
            book = {}

            def create():
                uuid = call("create_group", name=want["name"], type=want["type"])["group_uuid"]
                self.uuid_of[key] = uuid
                self.record["groups"][uuid] = {"node": node, "sections": book}
            self.steps.append(Step(f"create {want['type']} {label}", create, node))
        self.books[key] = book
        held = set()
        if exists:
            from ..core.uuid_registry import get_object_by_uuid

            held = {o.name for a in self._live(key).assigned_objects
                    if a.uuid and (o := get_object_by_uuid(a.uuid)) is not None}
        new = [r["name"] for r in want["objects"] if r["name"] not in held]
        for refusal in refusals.members(self.scene, [self.objects[n] for n in new], refusals.Group(want["type"])):
            if refusal:
                self.errors.append(GraphError(refusal, node, "objects").report())
        if new:
            def add():
                added = call("add_objects_to_group", group_uuid=self.uuid_of[key], object_names=new)
                if len(added["added_objects"]) < len(set(new)):
                    raise GraphError("; ".join(added["warnings"]))
                self._note_names(new)
            self.steps.append(Step(f"add {', '.join(new)} to {label}", add, node))
        self._look(want, book, label)
        self._material(want, book, label)
        for row in want["objects"]:
            self._object(want, book, row)
            yield
        self._allowances(want, book, label)
        if pins:
            yield from self._pins(want, book)
        self._maps(want, book, label)
        self._keys(want, book, label)

    def _left_on_the_mesh(self, want, book):
        """Warn of what only a SHELL group reads and no node of this graph has
        made: it stays on the object and does nothing there. What a node made
        is refused or cleared where it is planned."""
        reads = (("fold_lines", "fold lines", lambda name: call(
                      "list_fold_lines", group_uuid=self.uuid_of[want["key"]], object_name=name)["lines"]),
                 ("stitch_line", "stitch lines", lambda name: call("list_stitch_lines", object_name=name)["lines"]),
                 ("rest_angle_map", "rest angle maps",
                  lambda name: call("list_rest_angle_maps", object_name=name)["maps"]))
        there = {a.uuid for a in self._live(want["key"]).assigned_objects}
        for row in want["objects"]:
            name = row["name"]
            if self.objects[name].type != "MESH" or self._uuid(name) not in there:
                continue
            named = {s["kind"] for s in row["settings"]}
            left = [text for kind, text, read in reads
                    if kind not in named and f"{kind}|{self._uuid(name)}" not in book and read(name)]
            if left:
                found = GraphError(f"{name} keeps its {', '.join(left)}, which act only in a SHELL group",
                                   want["node"], "objects").report()
                if found not in self.setup.warnings:
                    self.setup.warnings.append(found)

    def _look(self, want, book, label):
        look, key = want["look"], want["key"]
        color = {k: look[k] for k in ("color", "alpha", "show_color") if k in look}

        def paint():
            group = self._live(key)
            rgba = [*look.get("color", list(group.color)[:3]), look.get("alpha", group.color[3])]
            call("set_group_overlay_color", group_uuid=group.uuid, r=rgba[0], g=rgba[1], b=rgba[2], a=rgba[3],
                 show=look.get("show_color", True))
        self.section(book, "color", color, lambda: dump(self._live(key), ("color", "show_overlay_color")),
                     paint, f"the color of {label}", want["node"])
        if "pin_size" in look:
            self.section(book, "pin_size", {"size": look["pin_size"]},
                         lambda: self._live(key).pin_overlay_size,
                         lambda: call("set_viewport_preview", group_uuid=self.uuid_of[key], pin_size=look["pin_size"]),
                         f"the pin size of {label}", want["node"])
        windows = look.get("collision_windows")
        if windows is None and any(s["kind"] == "collision_window" for r in want["objects"] for s in r["settings"]):
            windows = True
        self.section(book, "use_windows", [] if windows is None else [windows],
                     lambda: self._live(key).use_collision_windows,
                     lambda: call("set_use_collision_windows", group_uuid=self.uuid_of[key], enable=windows),
                     f"collision windows of {label}", want["node"],
                     clear=lambda: call("set_use_collision_windows", group_uuid=self.uuid_of[key], enable=False))

    def _reset(self, group, name):
        """Give *name* back what a new group of its type holds."""
        from ..mcp.rna_bindings import stored_equal
        from .facts import catalog

        # That may be another value than the property's default (a ROD's is).
        row = catalog().facts.material(group.object_type).get(name)
        group.property_unset(name)
        if row is not None and not stored_equal(group, name, row["default"]):
            setattr(group, name, row["default"])

    def _drop_rod_values(self, group):
        """Becoming a ROD writes a rod's values, and leaving it keeps them, so
        the same graph would hold other values than it does on a new group."""
        from ..models.material_locks import unlocked_values
        from ..ui.object_group import _ROD_SWITCH_VALUES

        names = dict.fromkeys((*_ROD_SWITCH_VALUES, "use_group_bounding_box_diagonal"))
        for name in unlocked_values(names, group):
            self._reset(group, name)

    def _material(self, want, book, label):
        from ..mcp.handlers.group import _check_material_value, _CONTACT_MODE_SWITCH
        from ..mcp.rna_bindings import stored_equal
        from ..models.intersection_allowances import allowance_by_key
        from ..models.material_locks import is_locked, lock_name

        key, values = want["key"], dict(want["material"])
        kinds = {n.endswith("_rat") for n in values if n.startswith(("contact_gap", "contact_offset"))
                 and n != "contact_gap_limit_percent"}
        if _CONTACT_MODE_SWITCH not in values and len(kinds) == 1 and want["type"] not in ("ROD", "SAND"):
            values[_CONTACT_MODE_SWITCH] = kinds.pop()
        elif len(kinds) == 2 and _CONTACT_MODE_SWITCH not in values:
            self.errors.append(GraphError(
                f"both the absolute and the relative contact distances are set; set {_CONTACT_MODE_SWITCH} to choose",
                want["node"], "material").report())
        exists = key in self.uuid_of
        # An allowance an Allow Intersection node narrows keeps its All Objects
        # switch off, whether or not the material still names it.
        narrowed = {allowance_by_key(s["allowance"]).all_objects_prop
                    for r in want["objects"] for s in r["settings"] if s["kind"] == "allow_intersection"}
        dropped = [n for n in book.get("material_names", []) if n not in values and n not in narrowed]
        if exists:
            # A padlock of the graph's own holds no value it takes off; one set
            # by hand does.
            dropped = [n for n in dropped
                       if n in book.get("locked", []) or not is_locked(self._live(key), n)]
        live = self._live(key) if exists and self._live(key).object_type == want["type"] else None
        # A keyframed value shows whatever the timeline is on, so its keys are
        # compared instead (see _keys).
        changed = {n: v for n, v in values.items()
                   if n not in want["keys"] and (live is None or not stored_equal(live, n, v))}
        if exists:
            # A padlock the graph did not set guards its value from it too.
            ours = {*want["locks"], *book.get("locked", [])}
            group = self._live(key)
            guarded = sorted(n for n, v in values.items()
                             if n not in ours and n not in want["keys"] and is_locked(group, n)
                             and not stored_equal(group, n, v))
            if guarded:
                self.errors.append(GraphError(
                    f"{', '.join(guarded)} is padlocked on {label} and the graph sets another value; unlock it "
                    "in the panel, or name it in a Lock Material Values node to let the graph set it",
                    want["node"], "material").report())
        if changed or dropped:
            def write():
                group = self._live(key)
                for name, value in changed.items():
                    _check_material_value(group, name, value)
                for name in dropped:
                    if name in group.bl_rna.properties:
                        self._reset(group, name)
                for name, value in changed.items():
                    setattr(group, name, value)
                book["material_names"] = sorted(values)
                from ..models.groups import invalidate_overlays

                invalidate_overlays()
            shown = ", ".join(
                f"{n} {_rounded(getattr(live, n))} to {_rounded(v)}" if live is not None else f"{n} {_rounded(v)}"
                for n, v in sorted(changed.items()))
            if dropped:
                shown = "; ".join(filter(None, [shown, f"{', '.join(dropped)} back to default"]))
            self.steps.append(Step(f"set material of {label}: {shown}", write, want["node"]))
        elif exists and book.get("material_names", []) != sorted(values):
            book["material_names"] = sorted(values)
        locks = want["locks"]
        names = [lock_name(n) for n in locks]

        def lock():
            group = self._live(key)
            for name in book.get("locked", []):
                setattr(group, lock_name(name), False)
            for name in names:
                setattr(group, name, True)
            book["locked"] = list(locks)
        planned = len(self.steps)
        self.section(book, "locks", locks, lambda: dump(self._live(key), names), lock,
                     f"padlocks of {label}", want["node"],
                     clear=lambda: ([setattr(self._live(key), lock_name(n), False) for n in book.pop("locked", [])]))
        if locks and len(self.steps) == planned:
            # The scene holds them already, as under Graph from Scene, so they
            # are the graph's to take off.
            book["locked"] = list(locks)

    # -- Objects of a group ------------------------------------------------------------

    def _assigned(self, key, name):
        from ..core.uuid_registry import get_object_uuid

        uuid = get_object_uuid(self.objects[name])
        for assigned in self._live(key).assigned_objects:
            if assigned.uuid == uuid:
                return assigned
        raise Gone(f"{name} is not in the group")

    def _object(self, want, book, row):
        key, name = want["key"], row["name"]
        by_kind: dict = {}
        for setting in row["settings"]:
            by_kind.setdefault(setting["kind"], []).append(setting)

        def ids():
            return {"group_uuid": self.uuid_of[key], "object_name": name}

        def of(kind):
            return lambda: f"{kind}|{self._uuid(name)}"

        def rows(kind, attribute, remove, add, text):
            wanted = by_kind.get(kind, [])

            def entries():
                return getattr(self._assigned(key, name), attribute)

            def graphs(entry):
                """Whether *entry* is the graph's to replace: one it wrote, or one
                where it now writes."""
                return entry.from_graph or any(_same_place(kind, entry, w["values"]) for w in wanted)

            def drop():
                """Take the graph's entries off; returns how many added by hand
                stood above the first of them."""
                gone = [at for at, entry in enumerate(entries()) if graphs(entry)]
                for at in reversed(gone):
                    which = {"frame": entries()[at].frame} if kind == "velocity" else {"index": at}
                    call(remove, **ids(), **which)
                return gone[0] if gone else 0

            def write():
                with _kept(entries):
                    above = drop()
                    hand = len(entries())
                    for item in wanted:
                        extra = {"op_type": item["op_type"]} if "op_type" in item else {}
                        call(add, **ids(), **extra, **item["values"])
                    made = entries()
                    if kind == "velocity":
                        for entry in made:
                            entry.from_graph = graphs(entry)
                    elif kind == "static_operation":
                        # A new operation goes on top.
                        for at in range(len(made) - hand):
                            made[at].from_graph = True
                        for at in range(above):
                            made.move(len(made) - hand + at, at)
                    else:
                        for at in range(hand, len(made)):
                            made[at].from_graph = True

            def adopt():
                for entry in entries():
                    entry.from_graph = True
            planned = len(self.steps)
            self.section(book, of(kind), [[w.get("op_type"), w["values"]] for w in wanted],
                         lambda: [dump(i) for i in entries() if i.from_graph],
                         write, f"{text} of {name}", wanted[0]["node"] if wanted else want["node"],
                         clear=drop, adopt=adopt if wanted else None)
            if len(self.steps) > planned:
                self._refused(want, name, kind, wanted)
                # A group or an object this plan adds holds nothing yet.
                there = held_digest(lambda: len(entries())) is not None
                hand = sum(not graphs(entry) for entry in entries()) if there else 0
                if hand:
                    self.notes.append(f"{text} of {name}: keeps {hand} added by hand")
                    if kind == "collision_window" and hand + len(wanted) > MAX_COLLISION_WINDOWS:
                        self.errors.append(GraphError(
                            f"{name} holds {hand} collision window(s) added by hand, and an object takes "
                            f"{MAX_COLLISION_WINDOWS} in all", wanted[0]["node"] if wanted else want["node"]).report())

        rows("velocity", "velocity_keyframes", "remove_velocity_keyframe", "add_velocity_keyframe", "velocity")
        if want["type"] == "STATIC":
            rows("static_operation", "static_ops", "remove_static_op", "add_static_op", "static operations")
        elif "static_operation" in by_kind:
            self.errors.append(GraphError("only a STATIC group takes static operations",
                                          by_kind["static_operation"][0]["node"]).report())
        rows("collision_window", "collision_windows", "remove_collision_window", "add_collision_window",
             "collision windows")

        def values(kind, tool, prefixes, text, write=None):
            wanted = by_kind.get(kind, [])
            merged: dict = {}
            for item in wanted:
                merged.update(item["values"])
            names = self._assigned_fields(prefixes)

            def reset():
                assigned = self._assigned(key, name)
                for prop in names:
                    assigned.property_unset(prop)

            def put():
                with _kept(lambda: self._assigned(key, name), names):
                    reset()
                    if kind in refusals.MAY_SAY_NOTHING and not merged:
                        return
                    (write or (lambda item: call(tool, **ids(), **merged)))(wanted[-1])
            planned = len(self.steps)
            self.section(book, of(kind), [[{k: v for k, v in w.items() if k not in ("node", "kind")}] for w in wanted],
                         lambda: dump(self._assigned(key, name), names), put,
                         f"{text} of {name}", wanted[-1]["node"] if wanted else want["node"], clear=reset)
            if len(self.steps) > planned:
                self._refused(want, name, kind, wanted)

        values("object_locks", "set_object_locks", ("lock_",), "locks")
        values("hinge", "set_pdrd_hinge", ("pdrd_hinge_",), "hinge")
        values("tetrahedralizer", "set_object_tet_settings", ("tet_backend", "ftetwild_", "tetgen_"), "tetrahedralizer")
        values("rest_shape", "set_rest_shape_source", ("rest_shape_source", "pattern_"), "rest shape")
        values("grainline", "set_grain_angle", ("grain_angle",), "grainline")

        self._turned_edges(want, book, name, of("turn_edge"), by_kind.get("turn_edge", []))
        self._fold_lines(want, book, name, ids, of("fold_lines"), by_kind.get("fold_lines", []))
        self._stitch_lines(want, book, name, ids, of, by_kind.get("stitch_line", []))
        self._rest_angle_maps(want, book, name, of("rest_angle_map"), by_kind.get("rest_angle_map", []))

        def bend(item):
            source = item["source"]
            if source == "SHAPE_KEY_MIX":
                call("set_bend_reference_shape_key_mix", **ids())
            elif source == "SHAPE_KEY":
                call("set_bend_reference_shape_key", **ids(), shape_key_name=item["values"]["name"])
            else:
                call("set_bend_reference", **ids(), reference_object_name=item["values"]["name"])
        planned = len(self.steps)
        values("bend_reference", "", ("bend_ref_",), "bend reference", bend)
        if by_kind.get("bend_reference") and len(self.steps) > planned:
            self._reads_reference(want, by_kind["bend_reference"][-1]["node"])
        values("include", "", ("included",), "inclusion",
               lambda item: call("set_object_included", **ids(), included=item["values"]["included"]))
        values("refine_in_passes", "", ("refine_in_passes",), "refinement in passes",
               lambda item: call("set_object_refine_in_passes", **ids(), refine_in_passes=item["values"]["refine_in_passes"]))

    def _turned_edges(self, want, book, name, key, wanted):
        """The turned edges of a piece, all of its nodes together."""
        def held():
            self._assigned(want["key"], name)  # Gone, before a step adds it.
            return call("list_turned_edges", object_name=name)["turned"]

        def plain():
            runs = [row["vertices"] for row in held()]
            if runs:
                call("turn_edge", object_name=name, runs=runs, width=0.0)

        def write():
            before = held()
            try:
                plain()
                for item in wanted:
                    call("turn_edge", object_name=name, **item["values"])
            except GraphError:
                plain()
                for row in before:
                    call("turn_edge", object_name=name, runs=[row["vertices"]],
                         **{k: row[k] for k in ("width", "layers", "turned_over", "stiffen")})
                raise
        self.section(book, key, [w["values"] for w in wanted], held, write, f"turned edges of {name}",
                     wanted[-1]["node"] if wanted else want["node"], clear=plain)

    def _fold_lines(self, want, book, name, ids, key, wanted):
        """The fold lines of a piece, all of its nodes together."""
        def held():
            self._assigned(want["key"], name)  # Gone, before a step adds it.
            return call("list_fold_lines", **ids())["lines"]

        def write():
            before = held()
            try:
                call("set_fold_lines", **ids(), runs=[], replace=True)
                for item in wanted:
                    call("set_fold_lines", **ids(), **item["values"])
            except GraphError:
                call("set_fold_lines", **ids(), runs=[], replace=True)
                for line in before:
                    call("set_fold_lines", **ids(), runs=[line["vertices"]], angle=line["angle"])
                raise
        planned = len(self.steps)
        self.section(book, key, [w["values"] for w in wanted], held, write, f"fold lines of {name}",
                     wanted[-1]["node"] if wanted else want["node"],
                     clear=lambda: call("set_fold_lines", **ids(), runs=[], replace=True))
        if len(self.steps) > planned or want["type"] != "SHELL":
            self._refused(want, name, "fold_lines", wanted)

    def _named_apart(self, wanted, what, piece):
        """*wanted* with a name on each item: its own, or its node's id, which
        stays the same from one Apply to the next."""
        out, taken = [], set()
        for item in wanted:
            title = item["values"].get("name", "").strip() or item["node"]
            if title in taken:
                self.errors.append(GraphError(
                    f"{piece} has two {what} named '{title}'; give each a name of its own", item["node"], "name").report())
            taken.add(title)
            out.append({**item, "values": {**item["values"], "name": title}})
        return out

    def _stitch_lines(self, want, book, name, ids, of, wanted):
        """The stitch lines of a piece, all of its nodes together."""
        from ..mesh_ops import stitch_line_ops

        wanted = self._named_apart(wanted, "stitch lines", name)

        def held():
            rows = call("list_stitch_lines", object_name=name)["lines"]
            return [{k: v for k, v in row.items() if k != "length"} for row in rows]

        def curve(values):
            # A curve that was reshaped or moved asks for its line again.
            obj = bpy.data.objects.get(values.get("curve_name") or "")
            if obj is None or obj.type != "CURVE":
                return ""  # _refused says so.
            try:
                return stitch_line_ops.curve_key(obj)
            except ValueError as exc:
                self.errors.append(GraphError(str(exc), wanted[-1]["node"], "curve_name").report())
                return ""

        def folds():
            return digest(call("list_fold_lines", **ids())["lines"])

        def replace_with(items):
            before = folds()
            with stitch_line_ops.all_or_none(self.objects[name]):
                for item in items:
                    call("add_stitch_line", object_name=name, **item["values"])
                names = {item["values"]["name"] for item in items}
                for row in held():
                    if row["name"] not in names:
                        call("remove_stitch_line", object_name=name, line=row["name"])
            # A line across a fold splits its edges; the fold is still the one
            # its nodes wrote, unless it was another before.
            record = book.get(section_key("fold_lines"))
            if record is not None and record[1] == before:
                record[1] = folds()
        key = of("stitch_line")

        def section_key(kind):
            found = of(kind)
            return found() if callable(found) else found
        planned = len(self.steps)
        self.section(book, key, [[w["values"], curve(w["values"])] for w in wanted], held,
                     lambda: replace_with(wanted), f"stitch lines of {name}",
                     wanted[-1]["node"] if wanted else want["node"], clear=lambda: replace_with([]))
        if len(self.steps) > planned or want["type"] != "SHELL":
            self._refused(want, name, "stitch_line", wanted)

    def _rest_angle_maps(self, want, book, name, key, wanted):
        """The rest angle maps of a piece, all of its nodes together."""
        wanted = [{**w, "values": {**w["values"], "source_type": w["source_type"]}}
                  for w in self._named_apart(wanted, "rest angle maps", name)]

        def held():
            return call("list_rest_angle_maps", object_name=name)["maps"]

        def replace_with(items):
            from ..mcp.handlers.angle_maps import check_rest_angle_map, check_rest_angle_map_removal

            names = {item["values"]["name"] for item in items}
            gone = [row["name"] for row in held() if row["name"] not in names]
            if gone and (refusal := refusals.refusal(lambda: check_rest_angle_map_removal(name))):
                raise GraphError(refusal, want["node"])
            # Each is judged first, so that none is written without the others.
            for item in items:
                if refusal := refusals.refusal(lambda item=item: check_rest_angle_map(name, **item["values"])):
                    raise GraphError(refusal, item["node"])
            for item in items:
                call("add_rest_angle_map", object_name=name, **item["values"])
            for title in gone:
                call("remove_rest_angle_map", object_name=name, map_name=title)
        planned = len(self.steps)
        self.section(book, key, [w["values"] for w in wanted], held, lambda: replace_with(wanted),
                     f"rest angle maps of {name}", wanted[-1]["node"] if wanted else want["node"],
                     clear=lambda: replace_with([]))
        if len(self.steps) > planned or want["type"] != "SHELL":
            self._refused(want, name, "rest_angle_map", wanted)

    def _reads_reference(self, want, node):
        """The tool that writes a bend reference refuses a group that would not
        read it, so say that before anything is written."""
        if want["type"] not in ("SHELL", "ROD"):
            return  # _refused says so.
        source = want["material"].get("bend_rest_angle_source")
        if source is None:
            from ..ui.object_group import ObjectGroup

            source = self._live(want["key"]).bend_rest_angle_source if want["key"] in self.uuid_of \
                else ObjectGroup.bl_rna.properties["bend_rest_angle_source"].default
        if source != "FROM_REFERENCE":
            self.errors.append(GraphError(
                "set bend_rest_angle_source to FROM_REFERENCE in the material for this to act",
                node, "where").report())

    def _refused(self, want, name, kind, wanted):
        """Say now what writing *wanted* would be refused for."""
        if wanted and (found := refusals.setting(self.state, want["type"], want["name"], name, kind, wanted)):
            self.errors.append(GraphError(found[1], found[0]).report())

    def _assigned_rna(self):
        from ..ui.state_types import AssignedObject

        return AssignedObject.bl_rna.properties

    def _assigned_fields(self, prefixes) -> list:
        """The properties of an assigned object whose names start with one of
        *prefixes*, found once: a plan asks for the same five lists per object."""
        if prefixes not in self._fields:
            self._fields[prefixes] = [
                p.identifier for p in self._assigned_rna() if p.identifier.startswith(prefixes)]
        return self._fields[prefixes]

    def _allowances(self, want, book, label):
        from ..models.intersection_allowances import allowance_by_key, allowance_objects

        chosen: dict = {}
        for row in want["objects"]:
            for item in row["settings"]:
                if item["kind"] == "allow_intersection":
                    chosen.setdefault(item["allowance"], []).append(row["name"])
        for kind in ("self", "inter_object", "inter_group", "existing"):
            names, spec, key = chosen.get(kind, []), allowance_by_key(kind), want["key"]
            if names and not want["material"].get(spec.enable_prop):
                self.errors.append(GraphError(
                    f"turn {spec.enable_prop} on in the material for this to act", want["node"], "settings").report())
            if names and want["material"].get(spec.all_objects_prop):
                self.errors.append(GraphError(
                    f"{spec.all_objects_prop} is on in the material, which lets every object in; turn it off or "
                    "remove the Allow Intersection node", want["node"], "material").report())

            def clear(s=spec):
                group = self._live(key)
                allowance_objects(group, s).clear()
                # "All objects" as the graph names it: its default would let
                # every object in where the graph says none.
                named = want["material"].get(s.all_objects_prop)
                if named is None:
                    group.property_unset(s.all_objects_prop)
                else:
                    setattr(group, s.all_objects_prop, named)
            self.section(
                book, f"allow {kind}", names,
                lambda s=spec: [getattr(self._live(key), s.all_objects_prop),
                                [dump(i) for i in allowance_objects(self._live(key), s)]],
                lambda k=kind, n=names: call("set_intersection_allowance_objects", group_uuid=self.uuid_of[key],
                                             allowance=k, object_names=n),
                f"objects the {kind} allowance reaches in {label}", want["node"],
                before=[self._old(n) for n in names],
                clear=clear)

    # -- Pins ------------------------------------------------------------------------------

    def _pin_item(self, key, object_name, group_name):
        from ..core.uuid_registry import get_object_uuid
        from ..models.groups import pin_index_of

        obj, group = self.objects[object_name], self._live(key)
        at = pin_index_of(group, obj, get_object_uuid(obj), group_name)
        return None if at < 0 else group.pin_vertex_groups[at]

    def _pins(self, want, book):
        from ..core.pin_rename import pin_name_refusal
        from ..models.groups import decode_vertex_group_identifier, pin_identifier, static_pin_refusal

        key, order = want["key"], []
        seen = set()
        for pin in want["pins"]:
            name, group_name = pin["object"], vertex_group_name(pin["vertex_group"])
            refusal = static_pin_refusal(_TypeOnly(want["type"])) or pin_name_refusal(group_name)
            if refusal:
                self.errors.append(GraphError(refusal, pin["node"]).report())
                return
            if (name, group_name) in seen:
                self.errors.append(GraphError(
                    f"vertex group '{group_name}' of {name} is pinned twice in this group", pin["node"]).report())
                continue
            seen.add((name, group_name))
            order.append((name, group_name))
            self._pin(want, book, pin, name, group_name, pin_identifier(name, group_name))
            yield
        pinned = {(self._uuid(n), g) for n, g in seen}
        members = {self._uuid(r["name"]) for r in want["objects"]} - {""}
        for section in [k for k in book if k.startswith("pin|")]:
            _, uuid, group_name = section.split("|", 2)
            name = self._name(uuid)
            if (uuid, group_name) in pinned:
                continue

            def drop(section=section, name=name, group_name=group_name):
                item = self._pin_item(key, name, group_name) if name in self.scene.objects else None
                if item is not None:
                    ids = {"group_uuid": self.uuid_of[key], "vertex_group_identifier": pin_identifier(name, group_name)}
                    if any(_by_hand(o) for o in item.operations):
                        for at in reversed([at for at, o in enumerate(item.operations) if o.from_graph]):
                            call("remove_pin_operation", **ids, index=at)
                    else:
                        call("remove_pin_vertex_group", **ids)
                book.pop(section, None)
            if uuid in members:
                item = self._pin_item(key, name, group_name) if key in self.uuid_of else None
                if item is not None and any(_by_hand(o) for o in item.operations):
                    text = f"take the graph's operations off pin '{group_name}' of {name}"
                    self.notes.append(f"pin '{group_name}' of {name} stays, with the operations added to it by hand")
                else:
                    text = f"remove pin '{group_name}' of {name}"
                self.steps.append(Step(text, drop, want["node"]))
        if len(order) > 1:
            # The later pin wins a vertex two pins hold, so their order counts.
            def ordered():
                """Whether each object's pins are all there, in this order.
                Pins of different objects share no vertex."""
                rows: dict = {}
                for at, item in enumerate(self._live(key).pin_vertex_groups):
                    rows.setdefault((item.object_uuid, decode_vertex_group_identifier(item.name)[1]), at)
                last: dict = {}
                for n, g in order:
                    at = rows.get((self._uuid(n), g))
                    if at is None or at < last.get(n, -1):
                        return False
                    last[n] = at
                return True

            def sort():
                rows = self._live(key).pin_vertex_groups
                # Where each pin is, kept up with the moves: asked of the rows
                # again for every pin, it grew with the square of their number.
                def told_apart(item):
                    # A row's address is its place, not the pin that is in it.
                    return item.object_uuid, item.name
                held = [told_apart(self._pin_item(key, n, g)) for n, g in order]
                places = [told_apart(i) for i in rows]
                for at, pin in enumerate(held):
                    was = places.index(pin, at)
                    if was != at:
                        rows.move(was, at)
                        places.insert(at, places.pop(was))
            if key not in self.uuid_of or not ordered():
                self.steps.append(Step("order the pins", sort, want["node"]))

    def _pin(self, want, book, pin, name, group_name, identifier):
        from ..core.utils import pin_covers_all_vertices
        from ..mcp.handlers._helpers import holds

        key, node = want["key"], pin["node"]
        obj = self.objects[name]
        on_mesh, indices = obj.type == "MESH", pin["indices"]
        if want["type"] == "PDRD" and any(o["op_type"] not in ("MOVE_BY", "SPIN") for o in pin["operations"]):
            self.errors.append(GraphError("a PDRD pin only moves and spins", node, "operations").report())
        ids = {"vertex_group_identifier": identifier}
        names = settable("set_pin_settings")

        def members():
            if not on_mesh or group_name not in obj.vertex_groups:
                return None
            index = obj.vertex_groups[group_name].index
            return digest([v.index for v in obj.data.vertices if any(g.group == index for g in v.groups)])

        def current():
            item = self._pin_item(key, name, group_name)
            if item is None:
                raise Gone("the pin is gone")
            return [dump(item, names), [dump(o) for o in item.operations
                                        if o.op_type != "EMBEDDED_MOVE" and o.from_graph],
                    members() if indices is not None else None]

        def adopt():
            item = self._pin_item(key, name, group_name)
            for operation in item.operations if item is not None else ():
                operation.from_graph = operation.op_type != "EMBEDDED_MOVE"

        def fill():
            uuid = self.uuid_of[key]
            if indices is not None and on_mesh:
                new = group_name not in obj.vertex_groups
                call("create_vertex_group", object_name=name, name=group_name, indices=indices.tolist(),
                     replace=not new)
                made = f"vg|{self._uuid(name)}|{group_name}"
                if new or made in self.record["made"]:
                    self.record["made"][made] = members()
            extra = {"indices": indices.tolist()} if indices is not None and not on_mesh else {}
            item = self._pin_item(key, name, group_name)
            stashed = []
            if item is not None and extra:
                stashed = [dump(o, marks=True) for o in item.operations if _by_hand(o)]
                call("remove_pin_vertex_group", group_uuid=uuid, **ids)
                item = None
            if item is None:
                call("add_pin_vertex_group", group_uuid=uuid, **ids, **extra)
                item = self._pin_item(key, name, group_name)
                for operation in stashed:
                    _restore(item.operations.add(), operation)
            for setting in names:
                item.property_unset(setting)
            item.follow_surface = ""  # Computed, so there is nothing to unset.
            # A value the pin holds already asks for no write, and a call of
            # nothing else is refused.
            settings = {k: v for k, v in pin["settings"].items() if not holds(item, k, v)}
            # The graph's own operations go before the settings: a pin that has
            # any follows no surface. One added by hand stays, and so does one
            # that follows the pin's keyframes or capture.
            mine = [at for at, o in enumerate(item.operations) if o.from_graph]
            above = sum(_by_hand(o) for o in list(item.operations)[:mine[0]]) if mine else 0
            for at in reversed(mine):
                call("remove_pin_operation", group_uuid=uuid, **ids, index=at)
            if settings:
                call("set_pin_settings", group_uuid=uuid, **ids, **settings)
            for operation in pin["operations"]:
                call("add_pin_operation", group_uuid=uuid, **ids, **operation)
            # A new operation goes on top.
            item = self._pin_item(key, name, group_name)
            added = len(pin["operations"])
            for at in range(added):
                item.operations[at].from_graph = True
            for at in range(above):
                item.operations.move(added + at, at)

        def write():
            """A refused write leaves the pin as it was: fill() clears it first."""
            item = self._pin_item(key, name, group_name)
            before = None if item is None else dump(item, marks=True)
            try:
                fill()
            except GraphError:
                item = self._pin_item(key, name, group_name)
                if before is None:
                    if item is not None:
                        call("remove_pin_vertex_group", group_uuid=self.uuid_of[key], **ids)
                else:
                    _restore(self._live(key).pin_vertex_groups.add() if item is None else item, before)
                raise
        planned = len(self.steps)
        self.section(book, lambda: f"pin|{self._uuid(name)}|{group_name}",
                     [pin["settings"], pin["operations"], None if indices is None else digest(indices)],
                     current, write, f"pin '{group_name}' of {name}", node, adopt=adopt)
        if len(self.steps) > planned:
            item = self._pin_item(key, name, group_name) if key in self.uuid_of else None
            if item is not None and (hand := sum(_by_hand(o) for o in item.operations)):
                self.notes.append(f"pin '{group_name}' of {name}: keeps {hand} operation(s) added by hand")
        def trackable():
            item = self._pin_item(key, name, group_name) if key in self.uuid_of else None
            if not on_mesh:
                full = False
            elif indices is not None:
                full = 0 < len(obj.data.vertices) == len(set(indices.tolist()))
            else:
                full = pin_covers_all_vertices(obj, group_name)
            return full, item is not None and item.has_captured_anim

        def following(group, chosen):
            from ..core.pin_follow import not_a_collider, pin_refusal

            kept = self._kept_operations(key, name, group_name, on_mesh or indices is None)
            why = pin_refusal(group, obj.type, bool(kept))
            return why or ("" if chosen in self._collider_names() else not_a_collider(chosen))
        if len(self.steps) > planned and (found := refusals.pin_settings(
                want["type"], want["name"], name, group_name, pin["settings"], trackable, following)):
            self.errors.append(GraphError(found, node, "settings").report())
        if len(self.steps) > planned and (found := refusals.pin_operations(
                self.state, want["type"], identifier, group_name,
                self._kept_operations(key, name, group_name, on_mesh or indices is None), pin["operations"])):
            self.errors.append(GraphError(found, node, "operations").report())

    def _collider_names(self) -> set:
        """The meshes the Static groups hold once the plan has run."""
        from ..core.uuid_registry import get_object_by_uuid
        from ..models.groups import iterate_active_object_groups

        names = {r["name"] for g in self.setup.groups if g["type"] == "STATIC" for r in g["objects"]
                 if self.objects[r["name"]].type == "MESH"
                 and not any(s["kind"] == "include" and s["values"].get("included") is False for s in r["settings"])}
        for group in iterate_active_object_groups(self.scene):
            if group.object_type != "STATIC" or group.uuid in self.record["groups"]:
                continue
            found = (get_object_by_uuid(a.uuid) for a in group.assigned_objects if a.included and a.uuid)
            names |= {o.name for o in found if o is not None and o.type == "MESH"}
        return names

    def _kept_operations(self, key, name, group_name, pin_stays) -> set:
        """The types of the operations a write leaves on a pin: those added by
        hand, and those that follow its keyframes or capture, which go only with
        the pin itself."""
        item = self._pin_item(key, name, group_name) if key in self.uuid_of else None
        return set() if item is None else {o.op_type for o in item.operations
                                          if _by_hand(o) or (pin_stays and o.op_type == "EMBEDDED_MOVE")}

    # -- Values by vertex and by frame -------------------------------------------------------

    def _maps(self, want, book, label):
        key, wanted = want["key"], {m["parameter"]: m for m in (*want["maps"], *want["painted"])}
        for parameter in sorted({*wanted, *(k[4:] for k in book if k.startswith("map "))}):
            item = wanted.get(parameter)

            # A map that is off is the panels' own, unless the graph wrote it.
            def mine(entry, parameter=parameter):
                return entry.parameter == parameter and (entry.enabled or entry.source_name == f"ppf {parameter}")

            def entries(mine=mine):
                return [m for m in self._live(key).material_maps if mine(m)]

            def remove(mine=mine):
                maps = self._live(key).material_maps
                for at in reversed(range(len(maps))):
                    if mine(maps[at]):
                        call("remove_material_map", group_uuid=self.uuid_of[key], index=at)

            if item is None:
                self.section(book, f"map {parameter}", [], None, None, f"weight map {parameter} of {label}",
                             want["node"], clear=remove)
                continue
            if "weights" not in item:
                self._painted_map(want, book, label, item, entries, remove)
                continue
            sources = [_map_source(parameter, at) for at in range(len(item["weights"]))]

            def write(item=item, sources=sources, remove=remove):
                for source, sample in zip(sources, item["weights"]):
                    for name, weights in sample["objects"].items():
                        _write_attribute(self.objects[name], source, weights)
                        self.record["made"][f"attr|{self._uuid(name)}|{source}"] = True
                remove()
                call("add_material_map", group_uuid=self.uuid_of[key], parameter=item["parameter"],
                     source_type="ATTRIBUTE", source_name=sources[0], target_value=item["target"])
                at = len(self._live(key).material_maps) - 1
                for source, sample in zip(sources[1:], item["weights"][1:]):
                    call("add_material_map_sample", group_uuid=self.uuid_of[key], index=at,
                         frame=sample["frame"], source_name=source, source_type="ATTRIBUTE")

            def current(item=item, sources=sources, entries=entries):
                return [[dump(e) for e in entries()],
                        [[_attribute_digest(self.objects[n], s) for n in sample["objects"]]
                         for s, sample in zip(sources, item["weights"])]]
            self.section(book, f"map {parameter}",
                         _map_wanted(item, str), current, write, f"weight map {parameter} of {label}", item["node"],
                         before=_map_wanted(item, self._old))

    def _painted_map(self, want, book, label, item, entries, remove):
        """A map of weights the meshes hold, with its later samples."""
        from ..mcp.handlers.material_maps import _check_source

        rows = [[None, item["source_name"], item["source_type"]], *item["samples"]]
        for _, name, kind in rows:
            if found := refusals.refusal(lambda: _check_source(kind, name)):
                self.errors.append(GraphError(found, item["node"], "source_name").report())
                return
        key, parameter = want["key"], item["parameter"]

        def write():
            remove()
            call("add_material_map", group_uuid=self.uuid_of[key], parameter=parameter,
                 source_type=item["source_type"], source_name=item["source_name"], target_value=item["target"])
            at = len(self._live(key).material_maps) - 1
            for frame, name, kind in item["samples"]:
                call("add_material_map_sample", group_uuid=self.uuid_of[key], index=at,
                     frame=frame, source_name=name, source_type=kind)

        self.section(book, f"map {parameter}", [item["target"], rows], lambda: [dump(e) for e in entries()],
                     write, f"weight map {parameter} of {label}", item["node"])

    def _unread_data(self):
        """Take off the meshes the vertex groups and weights this graph made
        there and no longer asks for: a pin node or a map node was removed."""
        made = self.record["made"]
        wanted = set()
        for group in self.setup.groups:
            wanted |= {f"vg|{self._uuid(p['object'])}|{vertex_group_name(p['vertex_group'])}"
                       for p in group["pins"]}
            wanted |= {f"attr|{self._uuid(name)}|{_map_source(item['parameter'], at)}"
                       for item in group["maps"] for at, sample in enumerate(item["weights"])
                       for name in sample["objects"]}
        for key in sorted(set(made) - wanted):
            kind, uuid, data = key.split("|", 2)
            name = self._name(uuid)
            obj = self.objects.get(name)
            if obj is None or obj.mode == "EDIT" or data in self.setup.read:
                continue

            def drop(key=key, kind=kind, uuid=uuid, data=data, obj=obj):
                written = made.pop(key)
                if self._data_in_use(obj, uuid, data):
                    return
                if kind == "attr":
                    if (held := obj.data.attributes.get(data)) is not None:
                        obj.data.attributes.remove(held)
                elif (held := obj.vertex_groups.get(data)) is not None and written == digest(
                        [v.index for v in obj.data.vertices if any(g.group == held.index for g in v.groups)]):
                    obj.vertex_groups.remove(held)  # One painted since is the artist's.
            what = "vertex group" if kind == "vg" else "weights"
            self.steps.append(Step(f"remove {what} '{data}' from {name}", drop))

    def _data_in_use(self, obj, uuid, data) -> bool:
        """Whether a pin or a map of the scene still reads *data* of *obj*."""
        from ..models.groups import decode_vertex_group_identifier, iterate_active_object_groups

        if any(data in (m.source_name, m.mask) for m in obj.ppf_angle_maps):
            return True
        for group in iterate_active_object_groups(self.scene):
            if not any(a.uuid == uuid for a in group.assigned_objects):
                continue
            if any(p.object_uuid == uuid and decode_vertex_group_identifier(p.name)[1] == data
                   for p in group.pin_vertex_groups):
                return True
            if any(data in (m.source_name, *(s.source_name for s in m.samples)) for m in group.material_maps):
                return True
        return False

    def _keys(self, want, book, label):
        from ..models.groups import get_group_slot_index

        key, keyed = want["key"], want["keys"]

        def path(prop):
            return f"zozo_contact_solver.object_group_{get_group_slot_index(self.scene, self._live(key).uuid)}.{prop}"

        for prop in sorted({*keyed, *(k[5:] for k in book if k.startswith("keys "))}):
            keys = keyed.get(prop, [])
            rows = keys if len(keys) != 2 or keys[0][1] != keys[1][1] else keys[:1]

            def first(frame, value, prop=prop):
                call("set_group_material_keyframe", group_uuid=self.uuid_of[key], property_name=prop,
                     frame=frame, value=value, interpolation="LINEAR")
            self.section(book, f"keys {prop}", rows, lambda p=prop: curve_keys(path(p), self.scene),
                         lambda p=prop, r=rows, f=first: write_curve(self.scene, path(p), r, f),
                         f"{f'{len(rows)} ' if rows else ''}keyframes of {prop} on {label}", want["node"],
                         clear=lambda p=prop: write_curve(self.scene, path(p), [], None))

    # -- Scene --------------------------------------------------------------------------------

    def _scene(self):
        want, book = self.setup.scene, self.record["scene"]
        # A schedule the graph drops goes first: the settings written next are
        # refused while it keys them.
        dropped = self._drop_dynamic(want.get("dynamic", {}), book)
        self._parameters(want, book, dropped)
        self._dynamic(want.get("dynamic", {}), book)
        self._colliders(want.get("colliders", []))
        self._merges(want.get("merges", []))
        self._seams(want.get("seams", []))
        self._tacks(want.get("tacks", []))
        self._trims(want.get("trims", []))
        self._tailor(want.get("tailor", []))
        self.section(book, "checkpoints", sorted(set(want.get("checkpoints", []))),
                     lambda: [i.frame for i in self.state.save_checkpoint_frames],
                     lambda: call("set_save_checkpoint_frames", frames=sorted(set(want["checkpoints"]))),
                     "checkpoint frames", "", clear=lambda: call("clear_save_checkpoint_frames"))
        force = want.get("force_script")
        if force:
            self._force_script(force, book)
        # With Force Script nodes the script is theirs.
        fields = ("force_field_collection", "force_field_visualize", "force_field_preview_resolution",
                  *(() if force else ("force_field_script",)))

        def script():
            text = None if force else self.state.force_field_script
            return [dump(self.state, fields), text.as_string() if text is not None else None]
        planned = len(self.steps)
        self.section(book, "force_field", want.get("force_field"), script,
                     lambda: call("set_force_field_settings", **want["force_field"]), "force field settings", "")
        if len(self.steps) > planned and want.get("force_field") and (
                found := refusals.force_field(self.state, want["force_field"])):
            self.errors.append(GraphError(found, "").report())
        self._targets(want.get("targets", {}), book)
        if not force:  # after the targets, which need the script they narrow
            self._force_script(None, book)
        shown = want.get("visualization")
        self.section(book, "visualization", shown, lambda: dump(self.state, shown),
                     lambda: call("set_visualization_settings", **shown), "visualization", "")
        flow = want.get("flow_view")
        planned = len(self.steps)
        self.section(book, "flow_view", flow, lambda: dump(self.state, FLOW_VIEW_FIELDS),
                     lambda: call("set_flow_view_settings", **flow), "flow view", "")
        if len(self.steps) > planned and flow and (found := refusals.flow_view(self.state, flow)):
            self.errors.append(GraphError(found, "").report())

    def _targets(self, wanted, book):
        """Which groups each force field source acts on, filed by the field's UUID."""
        from ..models import force_field_targets as targets
        from .world import is_field

        def key(source):
            # A field has its UUID only once a write has given it one.
            return lambda: f"target {self._source_key(source) or source}"

        def current(source):
            if source != SCRIPT:
                obj = self.objects.get(source)
                if obj is None or not is_field(obj):
                    raise Gone("the force field is gone")
                source = obj
            return targets.target_group_uuids(self.state, source)

        def reset(found):
            # A field that is gone, or is no field now, has no groups to give back.
            name = found if found == SCRIPT else self._name(found)
            obj = self.objects.get(name)
            if name == SCRIPT or obj is not None and is_field(obj):
                call("set_force_field_targets", source=name)

        kept = {key(source)() for source in wanted}
        for stale in [k for k in book if k.startswith("target ") and k not in kept]:
            found = stale[7:]
            name = found if found == SCRIPT else self._name(found) or "a deleted object"
            self.section(book, stale, [], None, None, f"groups {name} acts on", "",
                         clear=lambda f=found: reset(f))
        for source, keys in sorted(wanted.items()):
            self.section(book, key(source), keys, lambda s=source: current(s),
                         lambda s=source, k=keys: call("set_force_field_targets", source=s,
                                                       group_uuids=[self.uuid_of[i] for i in k]),
                         f"groups {source} acts on", "",
                         clear=lambda s=source: reset(self._source_key(s) or s))

    def _force_script(self, source, book):
        """The Text the Force Script nodes write. It is the graph's own, so a
        script written by hand is kept, and is chosen again once they are gone."""
        own = self.record.setdefault("force_text", {})

        def chosen():
            text = self.state.force_field_script
            return text.name if text is not None else ""

        def held():
            text = self.state.force_field_script
            return [chosen(), text.as_string() if text is not None else None]

        def write():
            if own.get("name", "") not in bpy.data.texts:
                own["name"] = bpy.data.texts.new("Node Force.py").name
            if chosen() != own["name"]:
                own["before"] = chosen()
            call("set_force_field_settings", script_text=own["name"], script_source=source)

        def clear():
            before = own.get("before", "")
            if chosen() == own.get("name"):
                call("set_force_field_settings", script_text=before if before in bpy.data.texts else "")
        self.section(book, "force_script", source, held, write, "force script", "", clear=clear)

    def _parameters(self, want, book, dropped: set):
        from ..mcp.handlers.remote import _parameter_report

        values, keyed = want.get("parameters", {}), want.get("parameter_keys", {})
        held = _parameter_report(self.state)
        # A setting a schedule of the graph drives is written with its keys
        # (_dynamic): alone it is refused once they are on the timeline.
        driven = {n for kind in want.get("dynamic", {}) for n in _dynamic_settings(kind)}
        values = {n: v for n, v in values.items() if n not in driven}
        # A setting whose schedule goes holds its starting value afterwards, not
        # the one the slider shows now.
        changed = {n: v for n, v in values.items()
                   if _prop(n) in dropped or not _alike(held.get(n), v)}

        def path(name):
            return "zozo_contact_solver.state." + ("gravity_3d" if name == "gravity" else name)

        def animated(n):
            return f"value {n}" in book and book[f"value {n}"][0] is None
        # A setting the graph animated and now holds still is written, to be on
        # record as this Apply's.
        changed.update({n: v for n, v in values.items() if animated(n) and f"keys {n}" in book})
        kept = self._release_keys(values, keyed, book, path)
        cleared = dropped | {_prop(k[5:]) for k in book if k.startswith("keys ") and k[5:] not in keyed}
        for name in sorted({k[5:] for k in book if k.startswith("keys ")} - set(keyed)):
            self.section(book, f"keys {name}", [], None, None, f"keyframes of {name}", "",
                         clear=lambda n=name: write_curve(self.scene, path(n), [], None))
        self._restore(values, keyed, kept, book, path)
        if found := refusals.wind(self.state, changed, []):
            self.errors.append(GraphError(found, "").report())
        if changed and (found := refusals.scene_settings(
                self.scene, self.state, changed, self._has_shell(), cleared)):
            self.errors.append(GraphError(found, "").report())
        if changed:
            shown = ", ".join(f"{n} {_rounded(held.get(n))} to {_rounded(v)}" for n, v in sorted(changed.items()))
            def write():
                before = {n: self._static(n) for n in changed}
                call("set_scene_parameters", **changed)
                for n, was in before.items():
                    # [wrote, before the graph first wrote it]. A value changed
                    # since the last write is what stood before this one.
                    entry = book.get(f"value {n}")
                    if entry and (entry[0] is None or _alike(entry[0], was)):
                        was = entry[1]
                    book[f"value {n}"] = [self._static(n), was]
            self.steps.append(Step(f"set scene settings: {shown}", write))
        for name, keys in sorted(keyed.items()):
            def first(frame, value, name=name):
                extra = {"vector": value} if isinstance(value, list) else {"value": value}
                call("set_scene_keyframe", setting=name, frame=frame, interpolation="LINEAR", **extra)
            def animate(n=name, k=keys, f=first):
                book.setdefault(f"value {n}", [None, self._static(n)])
                write_curve(self.scene, path(n), k, f)
            planned = len(self.steps)
            self.section(book, f"keys {name}", keys, lambda n=name: curve_keys(path(n), self.scene),
                         animate, f"{len(keys)} keyframes of {name}", "")
            if len(self.steps) > planned and (found := refusals.scene_keys(
                    self.state, name, keys, self._switched(values))):
                self.errors.append(GraphError(found, "").report())

    def _static(self, name: str):
        """What the scene setting *name* holds, as the record keeps it."""
        value = getattr(self.state, _prop(name))
        return value if isinstance(value, (bool, int, float, str)) else list(value)

    def _release_keys(self, values, keyed, book, path) -> set:
        """Keyframes the graph no longer names and that were edited since it
        wrote them are the user's now. Returns their settings."""
        kept: set = set()
        for name in sorted({k[5:] for k in book if k.startswith("keys ")} - set(keyed) - set(values)):
            if held_digest(lambda: curve_keys(path(name), self.scene)) == book[f"keys {name}"][1]:
                continue
            if curve_keys(path(name), self.scene):
                self.notes.append(f"the keyframes of {name} were changed since the graph set them, "
                                  "so they stay")
                kept.add(name)
            book.pop(f"keys {name}")
            book.pop(f"value {name}", None)
        return kept

    def _restore(self, values, keyed, kept, book, path) -> None:
        """Give back what an earlier Apply replaced, for the scene settings the
        graph no longer names. A setting changed since keeps its value. A record
        with no "value" entry, as of a file saved before there were any, gives
        back nothing."""
        driven = {n for kind in self.setup.scene.get("dynamic", {}) for n in _dynamic_settings(kind)}
        dynamic = {n for k in book if k.startswith("dynamic ") for n in _dynamic_settings(k[8:])}
        back = {}
        for key in sorted(k for k in book if k.startswith("value ")):
            name = key[6:]
            if name in values or name in keyed or name in kept or name in driven:
                continue
            wrote, before = book[key]
            if _prop(name) not in self.state.bl_rna.properties:
                book.pop(key)
                continue
            held = self._static(name)
            # A setting the graph animated holds whatever frame the timeline is
            # on; its curve was compared already.
            animated = f"keys {name}" in book or name in dynamic
            if not animated and (wrote is None or not _alike(held, wrote)):
                book.pop(key)
                if wrote is not None and not _alike(held, before):
                    self.notes.append(f"{name} was changed since the graph set it, so it keeps "
                                      f"{_rounded(held)}")
                continue
            if not animated and curve_keys(path(name), self.scene):
                book.pop(key)
                self.notes.append(f"{name} has keyframes now, so it keeps them")
                continue
            if not animated and _alike(held, before):
                book.pop(key)
                continue
            back[name] = (held, before)
        for name in self._held_switches(back, values, keyed):
            back.pop(name)
            self.notes.append(f"{name} stays as it is, since the graph sets what it would take over")
        if not back:
            return

        def restore():
            for name, (_, before) in back.items():
                setattr(self.state, _prop(name), before)
                book.pop(f"value {name}", None)
        shown = ", ".join(f"{n} {_rounded(h)} to {_rounded(b)}" for n, (h, b) in back.items())
        self.steps.append(Step(f"restore scene settings: {shown}", restore))

    def _held_switches(self, back, values, keyed) -> list:
        """The settings of *back* that must not be given back, because giving
        one back would grey out a setting the graph names, have it refused or
        leave it unused. The graph was accepted before this Apply restored
        anything, so it stays accepted."""
        from ..mcp.handlers.remote import _SWITCHED_SCENE_FIELDS

        named = {_prop(name) for name in (*values, *keyed)}
        named.update(_prop(name) for kind in self.setup.scene.get("dynamic", {})
                     for name in _dynamic_settings(kind))
        held = [
            switch for field, switch, offered_at, _ in _SWITCHED_SCENE_FIELDS
            if field in named and switch in back and bool(back[switch][1]) != offered_at
        ]
        if "schwarz_levels" in named and "precond" in back and back["precond"][1] != "SCHWARZ":
            held.append("precond")
        return sorted(set(held))

    def _schedule(self, kind: str) -> list:
        """What the scene holds of the dynamic parameter *kind*: the curves
        on the timeline, and a list an older file left."""
        from ..core.scene_schedule import param_props

        curves = [curve_keys("zozo_contact_solver.state." + prop, self.scene) for prop in param_props(kind)]
        return [curves, [dump(i) for i in self.state.dyn_params if i.param_type == kind]]

    def _remove_dynamic(self, kind: str) -> None:
        if any(self._schedule(kind)[0]) or any(i.param_type == kind for i in self.state.dyn_params):
            call("remove_dynamic_param", param_type=kind)

    def _drop_dynamic(self, want, book) -> set:
        """Clear the dynamic parameters the graph no longer names, and give the
        settings they keyed."""
        from ..core.scene_schedule import param_props

        dropped: set = set()
        for kind in sorted(k[8:] for k in book if k.startswith("dynamic ") and not want.get(k[8:])):
            dropped.update(param_props(kind))
            self.section(book, f"dynamic {kind}", [], None, None, f"dynamic parameter {kind}", "",
                         clear=lambda k=kind: self._remove_dynamic(k))
        return dropped

    def _whole_wind(self, keys, book) -> list:
        """The wind keys with the part the graph leaves out as the scene holds
        it: what the graph's Scene Settings give, else what stood before the
        graph keyed the wind."""
        given = self.setup.scene.get("parameters", {})
        own = {}
        for name in _dynamic_settings("WIND"):
            held = book.get(f"value {name}") if "dynamic WIND" in book else None
            own[name] = given[name] if name in given else held[1] if held else self._static(name)
        return [{**own, **row} for row in keys]

    def _dynamic(self, want, book):
        for kind in sorted(want):
            keys = self._whole_wind(want[kind], book) if kind == "WIND" else want[kind]

            def write(kind=kind, keys=keys):
                for name in _dynamic_settings(kind):
                    book.setdefault(f"value {name}", [None, self._static(name)])
                self._remove_dynamic(kind)
                first = {k: v for k, v in keys[0].items() if k != "frame"}
                # The first key is the scene's own setting at the starting frame.
                if "value" in first:
                    first = {kind.lower(): first["value"]}
                call("set_scene_parameters", **first)
                call("add_dynamic_param", param_type=kind)
                # A step for each: one costs as much as a small group.
                for row in keys[1:]:
                    yield
                    call("add_dynamic_param_keyframe", param_type=kind, **row)

            planned = len(self.steps)
            self.section(book, f"dynamic {kind}", keys, lambda k=kind: self._schedule(k), write,
                         f"dynamic parameter {kind}", "")
            if keys and len(self.steps) > planned:
                values = self.setup.scene.get("parameters", {})
                start = resolve_start_frame(Resulting(self.state, {
                    n: values.get(n) for n in ("frame_start", "use_scene_frame_start")}))
                for found in (refusals.wind(self.state, {}, keys) if kind == "WIND" else "",
                              refusals.dynamic(self.state, kind, keys, start, self._switched(values))):
                    if found:
                        self.errors.append(GraphError(found, "").report())

    def _switched(self, values: dict):
        """Take Gravity from Scene and Real Air, by name, as the scene settings
        leave them."""
        return lambda name: values.get(name, getattr(self.state, name))

    def _has_shell(self) -> bool:
        """Whether there is a SHELL group once the graph is applied."""
        from ..models.groups import iterate_active_object_groups

        return any(g["type"] == "SHELL" for g in self.setup.groups) or any(
            g.object_type == "SHELL" and g.uuid not in self.record["groups"]
            for g in iterate_active_object_groups(self.scene))

    def _colliders(self, want):
        book = self.record["colliders"]
        names: dict = {}
        for item in want:
            name = item["values"]["name"]
            if name in names:
                self.errors.append(GraphError(f"two colliders are named '{name}'", item["node"], "name").report())
            names[name] = item

        def find(name):
            return next((i for i, c in enumerate(self.state.invisible_colliders) if c.name == name), None)

        def remove(name):
            at = find(name)
            if at is not None:
                call("remove_invisible_collider", index=at)

        for name in [n for n in book if n not in names]:
            self.section(book, name, [], None, None, f"collider '{name}'", "", clear=lambda n=name: remove(n))
        for name, item in names.items():
            if name not in book and find(name) is not None:
                self.errors.append(GraphError(
                    f"a collider named '{name}' exists that this graph did not make", item["node"], "name").report())
                continue

            def current(name=name):
                at = find(name)
                if at is None:
                    raise Gone("the collider is gone")
                return dump(self.state.invisible_colliders[at])

            def write(name=name, item=item):
                values = dict(item["values"])
                remove(name)
                if item["type"] == "WALL":
                    call("add_invisible_wall", position=values["position"], normal=values["normal"])
                else:
                    call("add_invisible_sphere", position=values["position"], radius=values["radius"])
                at = len(self.state.invisible_colliders) - 1
                # Named first: a later refusal must leave it findable.
                call("set_collider_properties", index=at, name=name)
                book[name] = ["", ""]
                call("set_collider_properties", index=at, **values)
                for row in item["keys"]:
                    if row["frame"] > item["keys"][0]["frame"]:
                        call("add_collider_keyframe", index=at, **row)
            planned = len(self.steps)
            self.section(book, name, [item["type"], item["values"], item["keys"]], current, write,
                         f"{item['type'].lower()} '{name}'", item["node"])
            if len(self.steps) > planned and (found := refusals.collider(item["type"], item["values"])):
                self.errors.append(GraphError(found, item["node"]).report())

    def _grouped_names(self) -> set:
        """The objects in a group once the graph is applied: those of the
        setup, and those of groups the graph did not make."""
        from ..core.uuid_registry import get_object_by_uuid
        from ..models.groups import iterate_active_object_groups

        names = {r["name"] for g in self.setup.groups for r in g["objects"]}
        for group in iterate_active_object_groups(self.scene):
            if group.uuid not in self.record["groups"]:
                names.update(o.name for a in group.assigned_objects
                             if a.uuid and (o := get_object_by_uuid(a.uuid)) is not None)
        return names

    def _merges(self, want):
        from ..core.uuid_registry import get_or_create_object_uuid

        book = self.record["merges"]
        # The settings the graph gives each pair, to tell one it takes off.
        given = self.record.setdefault("merge_names", {})

        def ident(name):
            return get_or_create_object_uuid(self.objects[name])

        wanted = {}
        for item in want:
            # Only an Apply writes identifiers; a dry run compares by name.
            wanted.setdefault("|".join(sorted((item["a"], item["b"]))), item)

        def pair(a, b):
            ids = {ident(a), ident(b)}
            return next((p for p in self.state.merge_pairs if {p.object_a_uuid, p.object_b_uuid} == ids), None)

        def keyed(a, b):
            return lambda: "|".join(sorted((self._uuid(a), self._uuid(b))))

        held = {keyed(item["a"], item["b"])() for item in wanted.values()}
        for key in [k for k in book if k not in held]:
            a, b = (self._name(u) for u in key.split("|", 1))

            def drop(a=a, b=b):
                if a in self.scene.objects and b in self.scene.objects and pair(a, b) is not None:
                    call("remove_merge_pair", object_a=a, object_b=b)
            # Its seams go with the pair, so the graph's are sewn again.
            self.unpaired.add(key)
            self.section(book, key, [], None, None, f"merge of {a or 'a deleted object'} and {b or 'a deleted object'}",
                         "", clear=drop)
        grouped = self._grouped_names()
        for item in wanted.values():
            a, b = item["a"], item["b"]
            # A stitch needs both in a group, and leaving one removes the pair.
            for end in ("a", "b"):
                if item[end] not in grouped:
                    self.errors.append(GraphError(
                        f"'{item[end]}' is in no group, so it cannot be merged; add it to a group's Objects "
                        "or remove this Merge node", item["node"], end).report())

            def current(a=a, b=b, snap=item["snap"]):
                found = pair(a, b)
                if found is None:
                    raise Gone("the pair is gone")
                # The stitch is the merge's own only when it snaps; seams write it otherwise.
                return [dump(found, ("stitch_stiffness", "show_stitch", "weld")), snap and bool(found.cross_stitch_json)]

            def write(a=a, b=b, item=item):
                found = pair(a, b)
                key = keyed(a, b)()
                if found is not None and key in book:
                    for name in given.get(key, []):
                        if name not in item["values"]:
                            found.property_unset(name)
                    from ..models.groups import invalidate_overlays

                    invalidate_overlays()
                given[key] = sorted(item["values"])
                # A snap closes the seam of a pair that is welded by then.
                welds = bool(item["values"].get("weld")) and not (found is not None and found.weld)
                snap = item["snap"] and (welds or not (found is not None and found.cross_stitch_json))
                if found is None and snap and not welds:
                    call("snap_to_vertices", object_a=a, object_b=b)
                    snap = False
                elif found is None:
                    call("add_merge_pair", object_a=a, object_b=b)
                if welds:
                    call("set_merge_pair_properties", object_a=a, object_b=b, weld=True)
                if snap:
                    call("resnap_merge_pair", object_a=a, object_b=b)
                values = dict(item["values"])
                if values.get("weld") and "stitch_stiffness" in values:
                    # Only a sewn pair has both, and its seams are written after
                    # this, so the stiffness goes in before the weld.
                    call("set_merge_pair_properties", object_a=a, object_b=b, weld=False,
                         stitch_stiffness=values.pop("stitch_stiffness"))
                if values:
                    call("set_merge_pair_properties", object_a=a, object_b=b, **values)
            planned = len(self.steps)
            self.section(book, keyed(a, b), [a, b, item["snap"], item["values"]], current, write, f"merge of {a} and {b}", item["node"],
                         before=[self._old(a), self._old(b), item["snap"], item["values"]],
                         stale=not self.leaving.isdisjoint((self._uuid(a), self._uuid(b))))
            if len(self.steps) == planned:
                given[keyed(a, b)()] = sorted(item["values"])

    def _seams(self, want):
        """The seams of each pair: written again when any of them changes."""
        book = self.record["seams"]

        def has_pair(a, b):
            names = {a, b}
            return any({p["object_a"], p["object_b"]} == names for p in call("list_merge_pairs")["pairs"])

        def keyed(a, b):
            return lambda: "|".join(sorted((self._uuid(a), self._uuid(b))))

        def unsew(a, b):
            for p in call("list_seams", object_a=a, object_b=b)["pairs"] if has_pair(a, b) else []:
                for index in reversed(range(len(p["seams"]))):
                    call("remove_seam", object_a=a, object_b=b, index=index)

        # A record of before pairs were keyed by UUID holds their names.
        for key in list(book):
            parts = key.split("|", 1)
            if not all(map(self._name, parts)) and all(map(self._uuid, parts)):
                book["|".join(sorted(map(self._uuid, parts)))] = book.pop(key)
        wanted: dict = {}
        for item in want:
            wanted.setdefault("|".join(sorted((item["a"], item["b"]))), []).append(item)
        held = {keyed(items[0]["a"], items[0]["b"])() for items in wanted.values()}
        merges = self.setup.scene.get("merges", [])
        merged = [{item["a"], item["b"]} for item in merges]
        snapped = [{item["a"], item["b"]} for item in merges if item["snap"]]
        for key in [k for k in book if k not in held]:
            a, b = (self._name(u) for u in (key.split("|", 1) + [""])[:2])

            def drop(a=a, b=b):
                if not (a in self.scene.objects and b in self.scene.objects and has_pair(a, b)):
                    return
                unsew(a, b)
                # The seams replaced the stitch a snapping Merge made.
                if {a, b} in snapped:
                    call("resnap_merge_pair", object_a=a, object_b=b)
                # A pair left with no stitch refuses Transfer; the seams made
                # it what it was, so it goes with them unless a Merge holds it.
                if {a, b} not in merged and any(
                        {p["object_a"], p["object_b"]} == {a, b} and not p["stitch_row_count"]
                        for p in call("list_merge_pairs")["pairs"]):
                    call("remove_merge_pair", object_a=a, object_b=b)
            self.section(book, key, [], None, None,
                         f"seams of {a or 'a deleted object'} and {b or 'a deleted object'}", "", clear=drop)
        for items in wanted.values():
            a, b = items[0]["a"], items[0]["b"]

            def current(a=a, b=b):
                if not has_pair(a, b):
                    raise Gone("the pair is gone")
                rows = call("list_seams", object_a=a, object_b=b)["pairs"]
                # Every stored setting, so one changed on the panel is written
                # back; a seam that cannot be built has no figures.
                return [[s.get(k) for k in ("name", "a", "b", "reverse", "notch_pairs", "stride", "ease",
                                            "ease_power", "fold_angle", "ties", "length_a", "length_b", "problem", "pleated",
                                            "allowance", "allowance_width", "allowance_on")]
                        for p in rows for s in p["seams"]]

            def write(a=a, b=b, items=items):
                paired = has_pair(a, b)
                before = [(p, s) for p in call("list_seams", object_a=a, object_b=b)["pairs"]
                          for s in p["seams"]] if paired else []
                unsew(a, b)
                # A seam the pair held may be one a new seam would be refused as.
                with seam_runs.sewing_again([seam for _, seam in before]):
                    try:
                        for item in items:
                            # Each node's runs belong to its own A and B.
                            call("sew_seam", object_a=item["a"], object_b=item["b"], **item["values"])
                    except GraphError:
                        unsew(a, b)
                        for pair, seam in before:
                            call("sew_seam", **_sewn_again(pair, seam))
                        if not paired and has_pair(a, b):
                            call("remove_merge_pair", object_a=a, object_b=b)
                        raise
            planned = len(self.steps)
            self.section(book, keyed(a, b), [[i["a"], i["b"], i["values"]] for i in items], current, write,
                         f"seams of {a} and {b}", items[0]["node"],
                         before=[[self._old(i["a"]), self._old(i["b"]), i["values"]] for i in items],
                         stale=(keyed(a, b)() in self.unpaired
                                or not self.leaving.isdisjoint((self._uuid(a), self._uuid(b)))))
            if len(self.steps) > planned:
                self._refused_values("sew_seam", items)

    def _tacks(self, want):
        """The tacks, each under its name."""
        book = self.record["tacks"]

        def held(name):
            return next((t for t in call("list_tacks")["tacks"] if t["name"] == name), None)

        wanted = {}
        for item in want:
            name = item["values"]["name"]
            if name in wanted:
                self.errors.append(GraphError(f"two Tack nodes are named '{name}'", item["node"], "name").report())
            wanted[name] = item
        for name in [k for k in book if k not in wanted]:
            def drop(name=name):
                if held(name) is not None:
                    call("remove_tack", name=name)
            self.section(book, name, [], None, None, f"tack {name}", "", clear=drop)
        for name, item in wanted.items():
            a, b = item["a"], item["b"]

            def current(name=name):
                found = held(name)
                if found is None:
                    raise Gone("the tack is gone")
                return found

            def write(item=item):
                call("tack", object_a=item["a"], object_b=item["b"], **item["values"])
            planned = len(self.steps)
            self.section(book, name, [a, b, item["values"]], current, write, f"tack {name}", item["node"],
                         before=[self._old(a), self._old(b), item["values"]],
                         stale=not self.leaving.isdisjoint((self._uuid(a), self._uuid(b))))
            if len(self.steps) > planned:
                self._refused_values("tack", [item])

    def _refused_values(self, tool, items):
        """Refuse before the first write what *tool* would of the *items*' values."""
        for item in items:
            if found := refusals.tailoring(tool, item["values"]):
                self.errors.append(GraphError(found, item["node"]).report())

    def _fluid_sims(self, want):
        """The fluid simulators the graph makes, each under its name."""
        from ..core.direction_pairs import rna_defaults
        from ..core.uuid_registry import get_object_by_uuid
        from ..models import fluid_sims as model
        from ..ui.state_types import FluidSimItem

        defaults = {k: v for k, v in rna_defaults(FluidSimItem.bl_rna).items() if k in model.SETTINGS}
        seen = set()
        for item in want:
            name = item["name"]
            if why := (refusals.fluid_sim(self.scene, item, self._group_members(), self.leaving)
                       or refusals.fluid_settings(model.sim_by_name(self.state, name), defaults, item["values"])):
                self.errors.append(GraphError(why, item["node"]).report())
            if name in seen:
                self.errors.append(GraphError(f"two Fluid Simulator nodes are named '{name}'",
                                              item["node"], "name").report())
            seen.add(name)

            def current(name=name):
                sim = model.sim_by_name(self.state, name)
                if sim is None:
                    raise Gone("the fluid simulator is gone")
                return [dump(sim, model.SETTINGS),
                        [[e.uuid, get_object_by_uuid(e.uuid) is not None,
                          dump(e, model.EMITTER_SETTINGS)] for e in sim.emitters]]

            def write(item=item, name=name):
                from ..mcp.handlers.fluid_sim import hidden_settings

                if model.sim_by_name(self.state, name) is None:
                    call("add_fluid_sim", name=name)
                # A hidden setting the node does not say stays as it is.
                values = {**defaults, **item["values"]}
                unread = set(hidden_settings(values["cell_from"])) - item["values"].keys()
                call("set_fluid_sim", name=name, **{
                    k: list(v) if isinstance(v, tuple) else v for k, v in values.items() if k not in unread})
                model.sim_by_name(self.state, name).emitters.clear()
                for row in item["emitters"]:
                    call("set_fluid_emitter", fluid_sim=name, object_name=row["object"], **row["values"])

            def wanted(named, item=item):
                return [item["values"], [[named(e["object"]), e["values"]] for e in item["emitters"]]]
            self.section(self.record["fluid_sims"], name, wanted(str), current, write,
                         f"fluid simulator {name}", item["node"], before=wanted(self._old))
        left = {s.name for s in self.state.fluid_sims} - {k for k in self.record["fluid_sims"] if k not in seen}
        for group in self.setup.groups:
            picked = group["material"].get("fluid_sim")
            if picked and picked not in seen | left:
                self.errors.append(GraphError(
                    f"there is no fluid simulator '{picked}'; add a Fluid Simulator node of that name",
                    group["node"], "material").report())

    def _group_members(self) -> set:
        return {r["name"] for g in self.setup.groups for r in g["objects"]}

    def _drop_fluid_sims(self, kept):
        """Take out the simulators an earlier Apply made and the graph dropped."""
        from ..models.fluid_sims import sim_by_name

        book = self.record["fluid_sims"]
        for name in [k for k in book if k not in kept]:
            def drop(name=name):
                if sim_by_name(self.state, name) is not None:
                    call("remove_fluid_sim", name=name)
            self.section(book, name, [], None, None, f"fluid simulator {name}", "", clear=drop)

    def _trims(self, want):
        """The simulated trimmings, each under the object it is."""
        from ..mesh_ops import trim_ops

        book = self.record["trims"]

        def held(name):
            obj = self.objects.get(name)
            return obj if obj is not None and trim_ops.held(obj) is not None else None

        wanted = {}
        for item in want:
            if item["a"] in wanted:
                self.errors.append(GraphError(f"two nodes sew '{item['a']}'", item["node"], "a").report())
            wanted[item["a"]] = item
        for name in [k for k in book if k not in wanted]:
            def drop(name=name):
                if held(name) is not None:
                    call("unfasten", object_name=name)
            self.section(book, name, [], None, None, f"sewing of {name}", "", clear=drop)
        for name, item in wanted.items():
            piece = item["b"]

            def current(name=name):
                found = held(name)
                if found is None:
                    raise Gone("the trimming is not sewn")
                return trim_ops.recorded(found)

            def write(item=item):
                call("sew_trimming", object_name=item["a"], piece=item["b"], **item["values"])
            self.section(book, name, [piece, item["values"]], current, write, f"sewing of {name}", item["node"],
                         before=[self._old(piece), item["values"]],
                         stale=not self.leaving.isdisjoint((self._uuid(name), self._uuid(piece))))


    # -- Tailoring that stays on the file ------------------------------------------------

    def _tailor(self, want):
        """Fastened trimmings, stitched rows, held edges and finished views, each
        under what it is on. The finished views last: they show all the rest."""
        from ..core.uuid_registry import get_object_by_uuid

        book = self.record["tailor"]
        wanted: dict = {}
        for item in want:
            kind, objects, values = item["kind"], item["objects"], item["values"]
            if kind == "fasten":
                key = f"fasten|{objects[0]}"
            elif kind == "hold_edge":
                key = f"hold_edge|{objects[0]}"
            elif kind == "finished_view":
                key = f"finished_view|{'+'.join(sorted(objects)) or '*'}"
            else:
                key = f"stitching|{values['name']}"
            held = wanted.setdefault(key, [])
            if held and kind != "hold_edge":
                self.errors.append(GraphError(f"two nodes make {key.split('|', 1)[1]}", item["node"]).report())
            held.append(item)
        for key in [k for k in book if k not in wanted]:
            self.section(book, key, [], None, None, key.replace("|", " of "), "",
                         clear=lambda key=key: self._drop_tailor(*key.split("|", 1)))
        for key, items in sorted(wanted.items(), key=lambda row: row[1][0]["kind"] == "finished_view"):
            kind, objects = items[0]["kind"], items[0]["objects"]
            planned = len(self.steps)
            {"fasten": self._fasten, "hold_edge": self._hold_edge,
             "finished_view": self._finished_view}.get(kind, self._stitching)(book, key, objects, items)
            if len(self.steps) > planned:
                self._refused_values("add_finished_view" if kind == "finished_view" else kind, items)

    def _tailored(self, book, key, objects, items, wanted, current, write, text, stale=False):
        self.section(book, key, wanted, current, write, text, items[0]["node"],
                     before=[self._old(n) for n in objects] + wanted[len(objects):],
                     stale=stale or not self.leaving.isdisjoint(self._uuid(n) for n in objects))

    def _drop_tailor(self, kind, name):
        from ..mesh_ops import finished_ops, stitch_ops

        obj = self.scene.objects.get(name)
        if kind == "stitching":
            if obj is not None and stitch_ops.told(obj):
                mesh = obj.data
                bpy.data.objects.remove(obj)
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
        elif kind == "fasten":
            if any(row["object"] == name for row in call("list_fastened")["fastened"]):
                call("unfasten", object_name=name)
        elif kind == "hold_edge":
            if vertices := [v for row in self._holds(name) for v in row["vertices"]]:
                call("release_edge", object_name=name, vertices=vertices)
        else:
            pieces = [] if name == "*" else name.split("+")
            views = finished_ops.finished_views(self.scene)
            view = next((v for v in views if not pieces or finished_ops.finished_view(
                self.scene, self.scene.objects.get(pieces[0])) == v), None)
            if view is not None:
                call("remove_finished_view", view=view.name)

    def _stitching(self, book, key, objects, items):
        from ..mesh_ops import fasten_ops, stitch_ops

        item, (piece,) = items[0], objects
        kind, values = item["kind"], item["values"]
        name = values["name"]

        def current():
            obj = self.scene.objects.get(name)
            if obj is None or not stitch_ops.told(obj) or fasten_ops.modifier(obj) is None:
                raise Gone("the stitches are gone")
            on = fasten_ops.setting(obj, "Piece")
            return [on.name if on is not None else "", stitch_ops.told(obj), len(obj.data.vertices)]

        def write():
            call(kind, piece=piece, **values)
        self._tailored(book, key, objects, items, [piece, kind, values], current, write, f"{kind} {name}")

    def _fasten(self, book, key, objects, items):
        trimming, piece = objects
        values = items[0]["values"]

        def current():
            found = next((r for r in call("list_fastened")["fastened"] if r["object"] == trimming), None)
            if found is None:
                raise Gone("the trimming is not fastened")
            return found

        def write():
            call("fasten", object_name=trimming, piece=piece, **values)
        self._tailored(book, key, objects, items, [trimming, piece, values], current, write, f"fastening of {trimming}")

    def _holds(self, piece) -> list:
        """The holds Hold Edge makes on *piece*: its pins named Hold."""
        return [row for row in call("list_held_edges")["held"]
                if row["object"] == piece and row["pin"].partition(".")[0] == "Hold"]

    def _hold_edge(self, book, key, objects, items):
        (piece,) = objects

        def current():
            return self._holds(piece)

        def release():
            if vertices := [v for row in current() for v in row["vertices"]]:
                call("release_edge", object_name=piece, vertices=vertices)

        def write():
            before = current()
            release()
            try:
                for item in items:
                    call("hold_edge", object_name=piece, **item["values"])
            except GraphError:
                release()
                for row in before:
                    call("hold_edge", object_name=piece, vertices=row["vertices"], body_name=row["body"])
                raise
        self._tailored(book, key, objects, items, [piece, *(i["values"] for i in items)], current, write,
                       f"held edges of {piece}")

    def _finished_view(self, book, key, objects, items):
        from ..mesh_ops import finished_ops

        values = items[0]["values"]

        def view():
            if not objects:
                return next(iter(finished_ops.finished_views(self.scene)), None)
            piece = self.scene.objects.get(objects[0])
            return finished_ops.finished_view(self.scene, piece) if piece is not None else None

        def current():
            found = view()
            if found is None:
                raise Gone("there is no finished view")
            return finished_ops.settings_of(self.scene, found)

        def write():
            call("add_finished_view", objects=list(objects), **values)
        found = view()
        self._tailored(book, key, objects, items, [*objects, values], current, write, "finished view",
                       stale=found is not None and bool(finished_ops.view_problem(self.scene, found)))


def _sewn_again(pair: dict, seam: dict) -> dict:
    """The sew_seam call that makes a seam of list_seams again."""
    out = {"object_a": pair["side_a"], "object_b": pair["side_b"], "vertices_a": seam["a"], "vertices_b": seam["b"],
           # A pleated seam reads its direction from where the pieces lie.
           "reverse": None if seam["pleated"] else seam["reverse"], "notches": seam["notch_pairs"],
           **{k: seam[k] for k in ("name", "stride", "ease", "ease_power", "pleated", "welded", "weld_when_closed")},
           "fold_angle": seam["fold_angle"], "fold_side": pair["side_a"]}
    if seam["allowance"] != "none":
        out.update({k: seam[k] for k in ("allowance", "allowance_width", "allowance_on")})
    return out


class _TypeOnly:
    """A group about to be made, for a rule that asks its type."""

    def __init__(self, object_type):
        self.object_type = object_type


def _rounded(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)) or hasattr(value, "to_list") or type(value).__name__ in ("Vector", "Color"):
        return "(" + ", ".join(_rounded(v) for v in value) + ")"
    return str(value)


def _alike(held, wanted) -> bool:
    if isinstance(wanted, (list, tuple)):
        return held is not None and len(held) == len(wanted) and all(map(_alike, held, wanted))
    if isinstance(wanted, float) and isinstance(held, (int, float)):
        return np.float32(held) == np.float32(wanted)
    return held == wanted


def _write_attribute(obj, name, weights):
    attributes = obj.data.attributes
    held = attributes.get(name)
    if held is not None and (held.domain != "POINT" or held.data_type != "FLOAT"):
        attributes.remove(held)
        held = None
    if held is None:
        held = attributes.new(name, "FLOAT", "POINT")
    held.data.foreach_set("value", np.asarray(weights, np.float32))
    obj.data.update_tag()


def _attribute_digest(obj, name):
    held = obj.data.attributes.get(name)
    if held is None:
        return None
    values = np.empty(len(held.data), np.float32)
    held.data.foreach_get("value", values)
    return digest(values)


def _parts(ran):
    """Go through the rest of a write that is a generator, one that may be
    left between two of its parts; any other has already been done."""
    if isinstance(ran, GeneratorType):
        yield from ran


def run_steps(planner: Planner) -> list:
    """Run a plan's steps in order and return what each did. A step that fails
    raises GraphError naming its node; what ran before it stays, and the record
    holds it."""
    return drain(step_through(planner))


def step_through(planner: Planner):
    """:func:`run_steps`, yielding after each step."""
    done = []
    for step in planner.steps:
        try:
            yield from _parts(step.run())
        except GraphError as exc:
            written = "; ".join(row["change"] for row in done[:8])
            if len(done) > 8:
                written += f"; and {len(done) - 8} more"
            raise GraphError(f"could not {step.text}: {exc.message}"
                             + (f". Applied before it, and kept: {written}" if done else ". No other change was applied"),
                             exc.node or step.node) from None
        done.append(step.report())
        planner.progress = len(done) / len(planner.steps)
        yield
    return done
