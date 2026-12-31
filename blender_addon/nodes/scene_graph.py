# File: nodes/scene_graph.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A graph that describes the setup a scene holds. The list tools report each
# setting under the argument that writes it, so a report fills the node that
# wraps the writing tool. The new graph is then planned against the scene it
# was read from: what that plan would still change is what the graph could
# not say, and is reported.

from __future__ import annotations

import json
from contextlib import contextmanager

import bpy  # pyright: ignore

from ..core.encoder import resolve_start_frame
from ..core.encoder.scene_anim import REPLACEABLE_SETTINGS, setting_not_in_use
from ..core.fold_lines import runs_text
from ..core.seam import chains_from_edges
from ..core.stepped import BUDGET, drain, lent, sliced
from ..core.uuid_registry import index_memo, object_index, settled
from ..models.fluid_sims import EMITTER_SETTINGS, SETTINGS
from .apply import Planner, call
from .evaluate import map_sample_rows, painted_map_property, simplified
from .facts import catalog
from .graph import GraphError, normalized, split_end
from .tree import MAX_ID_BYTES, TREE_ID, mark_applied, reports, scene_nodes, states, write_graph
from .world import objects_by_name

# The tool whose arguments a node's inputs are.
_TOOLS = {
    "velocity": "add_velocity_keyframe", "static_operation": "add_static_op", "pin_operation": "add_pin_operation",
    "pin": "set_pin_settings", "object_locks": "set_object_locks", "tetrahedralizer": "set_object_tet_settings",
    "wall": "set_collider_properties", "sphere": "set_collider_properties", "merge": "set_merge_pair_properties",
}
_CENTERS = {"center": "ABSOLUTE", "center_vertex": "VERTEX", "center_direction": "MAX_TOWARDS"}


def _hidden(values: dict) -> set:
    """Fields that hold a value the panel does not show, as another one is.
    Nothing reads them, and the tools refuse them."""
    out = set()

    def behind(switch, *names):
        if switch in values and not values[switch]:
            out.update(names)
    behind("enable_angular", "angular_speed", "angular_axis", "angular_axis_custom")
    if values.get("angular_axis") != "CUSTOM":
        out.add("angular_axis_custom")
    for kind in ("spin", "scale"):
        out.update(f"{kind}_{field}" for field, mode in _CENTERS.items()
                   if values.get(f"{kind}_center_mode", mode) != mode)
    for kind in ("translation", "rotation"):
        rest = (f"lock_{kind}_axis", "lock_rotation_prohibit_axis" if kind == "rotation" else "")
        behind(f"lock_{kind}_enable", f"lock_{kind}_all", *rest)
        if values.get(f"lock_{kind}_all"):
            out.update(rest)
    behind("use_pin_duration", "pin_duration")
    behind("use_pull", "pull_strength")
    behind("enable_active_duration", "active_duration")
    behind("visualize", "preview_resolution")
    return out


def _close(a, b) -> bool:
    return all(abs(x - y) < 1e-5 for x, y in zip(a, b, strict=True))


class _Builder:
    def __init__(self, scene):
        self.holds: set = set()     # (object, pin) of the holds Hold Edge nodes make
        from ..models.groups import get_addon_data

        self.scene, self.state = scene, get_addon_data(scene).state
        self.nodes, self.links, self.left = [], [], []
        # What was recorded onto the scene, which no node holds: listed apart,
        # as it is no setting the graph failed to say.
        self.recorded: list = []
        self.ids: set = set()
        self.materials: dict = {}  # what a material says -> (its node, its nodes' ids, its groups)
        self.matches: dict = {}    # some object names -> the node that says an object is one of them
        self.names: dict = {}      # node id -> the name it was made for, as written
        self.grouped: set = set()  # objects of the groups in the graph

    def objects(self) -> dict:
        """``{name: object}`` of the scene, read once in a slice (:func:`_reading`)."""
        return index_memo("scene objects by name", lambda: objects_by_name(self.scene))

    def add(self, name, kind, props=None, /, **values) -> str:
        """A node called *name*, holding those of *values* its inputs take
        and that say something."""
        node_id = self.free_id(name or kind)
        self.ids.add(node_id)
        row = {"id": node_id, "type": kind, "props": props or {}, "values": _said(kind, props, values)}
        self.title(row, name or kind)
        self.nodes.append(row)
        return node_id

    def free_id(self, name) -> str:
        name = _plain_id(name)
        node_id, at = name, 2
        while node_id in self.ids:
            node_id, at = f"{name} {at}", at + 1
        return node_id

    def title(self, row, name):
        """Head the node with *name*, where that says more than its type does.
        An id cannot hold every character of a name, so the title is not the
        id. There is one output node, whose type says what it is."""
        self.names[row["id"]] = name
        row.pop("label", None)
        taken = {n.get("label") for n in self.nodes if n is not row}
        title, at = name, 2
        while title in taken:
            title, at = f"{name} {at}", at + 1
        if row["type"] != "output" and title != catalog().get(row["type"]).label:
            row["label"] = title

    def link(self, source, target):
        self.links.append([source, target])

    # -- Values over time ----------------------------------------------------------

    def keyed(self, target, keys, name):
        """Wire keys (``[frame, value]``, straight between them) into *target*."""
        vector = isinstance(keys[0][1], (list, tuple))
        text = ", ".join(f"{f:g}: " + (" ".join(repr(float(c)) for c in v) if vector else repr(float(v)))
                         for f, v in keys)
        node = self.add(name, "keyframes", {"kind": "VECTOR"} if vector else {}, keys=text)
        self.link(f"{node}.value", target)

    def curve(self, path, size):
        """An animated property at every frame of the solve, as few keys as say it."""
        from ..core.encoder import resolve_start_frame
        from ..core.float_text import decimal_floats
        from ..core.utils import get_id_fcurves

        curves = {c.array_index: c for c in get_id_fcurves(self.scene) if c.data_path == path}
        if not curves:
            return None
        owner = self.scene.path_resolve(path)
        start = resolve_start_frame(self.state)

        def at(frame, axis):
            return curves[axis].evaluate(frame) if axis in curves else owner[axis]
        keys = [[f, [at(f, a) for a in range(size)] if size > 1 else curves[0].evaluate(f)]
                for f in range(start, start + self.state.frame_count)]
        return [[f, decimal_floats(v)] for f, v in simplified(keys)]

    def strength_keys(self, obj, k):
        """The keyed strength of rest angle map *k* of *obj* over the solve."""
        from ..core.encoder import resolve_start_frame
        from ..core.float_text import decimal_floats
        from ..mesh_ops.angle_map_ops import strength_curve

        curve, start = strength_curve(obj, k), resolve_start_frame(self.state)
        keys = [[f, curve.evaluate(f)] for f in range(start, start + self.state.frame_count)]
        return [[f, decimal_floats(v)] for f, v in simplified(keys)]

    # -- Groups ----------------------------------------------------------------------

    def groups(self):
        """Yields after each object and pin read, and returns {group UUID: node}."""
        from ..models.groups import iterate_active_object_groups

        made = {}
        for group in list(iterate_active_object_groups(self.scene)):
            node = yield from self.group(group)
            if node is not None:
                made[group.uuid] = node
            yield
        return made

    def group(self, group):
        from ..models.groups import OBJECT_GROUP_DEFAULTS, get_object_type

        name, kind = group.name or "Group", group.object_type
        objects = [o for o in call("get_group_objects", group_uuid=group.uuid)["objects"] if not o["missing"]]
        if not objects:
            self.left.append(f"group '{name}' has no objects")
            return None
        color = call("get_group", group_uuid=group.uuid)["group"]
        # A look a new group of this type has anyway is not written.
        plain = get_object_type(kind)
        look = {
            "color": None if _close(color["color"][:3], plain[:3]) else color["color"][:3],
            "alpha": None if _close(color["color"][3:], plain[3:]) else color["color"][3],
            "show_color": None if color["show_overlay_color"] else False,
            "pin_size": _decimal(group.pin_overlay_size) if len(group.pin_vertex_groups)
            and not _close([group.pin_overlay_size], [OBJECT_GROUP_DEFAULTS["pin_overlay_size"]]) else None,
        }
        node = self.add(name, "group", {"object_type": kind}, name=name,
                        **{k: v for k, v in look.items() if v is not None},
                        collision_windows=color["use_collision_windows"] or None)
        names = [o["name"] for o in objects]
        self.grouped.update(names)
        self.link(f"{self.add(f'{name} objects', 'objects', names=names)}.objects", f"{node}.objects")
        made = len(self.nodes), len(self.links)
        material = self.shared_material(self.material(group, name), name, *made)
        self.link(f"{material}.material", f"{node}.material")
        if kind == "STATIC":
            self.captures(group, names)
        yield from self.settings(group, node, objects)
        yield from self.pins(group, node, objects)
        return node

    def captures(self, group, names):
        """List the deformation captures, which no node holds."""
        from ..ui.dynamics.static_deform_ops import object_has_deformation_cache

        for name in names:
            # A member may be unlinked from the scene.
            if object_has_deformation_cache(bpy.data.objects[name]):
                self.recorded.append(f"the captured deformation of {name} in STATIC group '{group.name}'")

    def material(self, group, name) -> str:
        from ..core.uuid_registry import get_object_by_uuid
        from ..mcp.rna_bindings import stored_equal
        from ..models.groups import get_group_slot_index
        from ..models.material_locks import is_locked

        kind = group.object_type
        facts = catalog().facts.material(kind)
        sockets = catalog().inputs("material", catalog().props("material", {"object_type": kind}))
        values = {n: _decimal(getattr(group, n)) for n, row in facts.items()
                  if n in sockets and not stored_equal(group, n, row["default"])}
        if values.get("stitch_weld"):
            values.pop("stitch_stiffness", None)  # greyed out, and the tool refuses it
        node = self.add(f"{name} material", "material", {"object_type": kind}, **values)
        held = self.nodes[-1]["values"]
        slot = get_group_slot_index(self.scene, group.uuid)
        keyed = {}
        for prop, row in facts.items():
            keys = self.curve(f"zozo_contact_solver.object_group_{slot}.{prop}", 1) if row["animatable"] else None
            if keys is not None:
                keyed[prop] = keys
        # The encoder sends only a map that is on and names its weights. Each
        # is read as a Weight Map node, which keeps the meshes' own source, so
        # repainting it still changes what is sent.
        maps = {}
        for held_map in group.material_maps:
            why = ""
            if not held_map.enabled:
                why = "which is off"
            elif not held_map.source_name:
                why = "with no source"
            else:
                why = self.map_refusal(group.object_type, held_map)
            if why:
                self.left.append(f"a {held_map.parameter} weight map of group '{name}', {why}")
            else:
                maps[held_map.parameter] = held_map
        painted = []
        for prop, row in facts.items():
            entry = maps.pop(row["map"], None) if row["map"] else None
            if prop in keyed:
                held.pop(prop, None)
                self.keyed(f"{node}.{prop}", keyed[prop], f"{name} {prop}")
            if entry is not None:
                painted.append(entry)
        for left in maps:
            self.left.append(f"the {left} weight map of group '{name}'")
        end = node
        for entry in painted:
            samples = [[s.frame, s.source_name, s.source_type] for s in entry.samples]
            made = self.add(f"{name} {entry.parameter} map", "weight_map", parameter=entry.parameter,
                            source_type=entry.source_type, source_name=entry.source_name,
                            target_value=_decimal(entry.target_value),
                            **({"samples": json.dumps(samples)} if samples else {}))
            self.link(f"{end}.material", f"{made}.material")
            end = made
        # A padlock of a type the group had before stays on it, unused.
        locks = [n for n in catalog().facts.lockable() if n in facts and is_locked(group, n)]
        if locks:
            lock = self.add(f"{name} padlocks", "lock_material", parameters=locks)
            self.link(f"{end}.material", f"{lock}.material")
            return lock
        return end

    def map_refusal(self, kind, held_map) -> str:
        """Why a Weight Map node would not take *held_map*, or "". The panel
        holds a sample before its source is picked, and keeps the samples of a
        map through a change of the group's type or of the starting frame."""
        try:
            item = {"node": "", "parameter": held_map.parameter, "target": _decimal(held_map.target_value),
                    "samples": map_sample_rows(
                        [[s.frame, s.source_name, s.source_type] for s in held_map.samples],
                        held_map.source_type, "")}
            painted_map_property(catalog(), kind, item, resolve_start_frame(self.state))
        except GraphError as exc:
            return f"which no node takes: {exc.message}"
        return ""

    def shared_material(self, end, group, first_node, first_link) -> str:
        """*end*, the material just made for *group* from the nodes and links
        added since *first_node* and *first_link*, or the node of an earlier
        group whose material says all the same: values, weight maps, keys and
        padlocks. The new one is then dropped."""
        rows = {n["id"]: n for n in self.nodes[first_node:]}

        def said(node_id):
            row = rows[node_id]
            feeds = sorted((split_end(target)[1], split_end(source)[1], said(split_end(source)[0]))
                           for source, target in self.links[first_link:] if split_end(target)[0] == node_id)
            return json.dumps([row["type"], row["props"], row["values"], feeds], sort_keys=True)
        key = said(end)
        if key not in self.materials:
            self.materials[key] = [end, list(rows), [group], group]
            return end
        del self.nodes[first_node:], self.links[first_link:]
        self.ids.difference_update(rows)
        entry = self.materials[key]
        groups = entry[2]
        groups.append(group)
        title = ", ".join(groups) if len(groups) == 2 else f"{groups[0]} and {len(groups) - 1} more"
        new = {i: self.retitle(i, entry[3], title) for i in entry[1] if i.startswith(f"{_plain_id(entry[3])} ")}
        entry[0] = new.get(entry[0], entry[0])
        entry[1] = [new.get(i, i) for i in entry[1]]
        entry[3] = title
        return entry[0]

    def retitle(self, node_id, old, new) -> str:
        """Give *node_id*, named after *old*, the same name after *new*."""
        row = next(n for n in self.nodes if n["id"] == node_id)
        self.ids.discard(node_id)
        name = new + self.names[node_id][len(old):]
        row["id"] = self.free_id(name)
        self.ids.add(row["id"])
        self.title(row, name)

        def moved(end):
            node, socket = split_end(end)
            return f"{row['id']}.{socket}" if node == node_id else end
        self.links = [[moved(a), moved(b)] for a, b in self.links]
        return row["id"]

    def share(self, chains, objects, made) -> None:
        """Make the nodes of *chains* (an object -> its items in order), one
        node for all objects that have the same item. ``made(item, name)``
        makes one; its object names are matched by Where unless it is for all
        of the group's *objects*. Each object keeps its own order."""
        shared: list = []   # [key, item, the objects it is for]
        for name, items in chains.items():
            at = 0
            for item in items:
                key = json.dumps(item, sort_keys=True, default=str)
                found = next((i for i in range(at, len(shared)) if shared[i][0] == key), None)
                if found is None:
                    found = at
                    shared.insert(at, [key, item, []])
                shared[found][2].append(name)
                at = found + 1
        for _, item, names in shared:
            node = made(item, names[0] if len(names) == 1 else "")
            if len(names) < len(objects):
                self.only(node, names)

    def only(self, target, names):
        """Limit *target*'s node to some of a group's objects. Its rows hold the
        objects themselves, so a rename does not empty the limit."""
        key = tuple(names)
        node = self.matches.get(key)
        if node is None:
            title = names[0] + (f" and {len(names) - 1} more" if len(names) > 1 else "")
            chosen = self.add(f"{title} objects", "objects", names=names)
            node = self.matches[key] = self.add(f"is {title}", "in_objects")
            self.link(f"{chosen}.objects", f"{node}.objects")
        self.link(f"{node}.result", f"{target}.where")

    def settings(self, group, node, objects):
        chains = {}
        for row in objects:
            chains[row["name"]] = [[kind, label, props, _said(kind, props, values), values.get("strength_keys")]
                                   for kind, label, props, values in self.object_settings(group, row)]
            yield

        def made(item, name):
            kind, label, props, values, keys = item
            title = f"{name or group.name} {label}"
            out = self.add(title, kind, props, **values)
            if keys:
                self.keyed(f"{out}.strength", keys, f"{title} strength")
            self.link(f"{out}.setting", f"{node}.settings")
            return out
        self.share(chains, objects, made)

    def object_settings(self, group, row):
        """``(node type, label, props, values)`` of each setting of an object."""
        from ..models.groups import DYNAMIC_OBJECT_TYPES, unsent_spin_refusal
        from ..models.intersection_allowances import allowance_by_key, allowance_enabled

        kind_of = group.object_type
        ids = {"group_uuid": group.uuid, "object_name": row["name"]}

        def unused(what):
            # A group keeps what it held as another type, or behind a switch
            # now off. The tool that writes it would refuse, so no node does.
            self.left.append(f"{what} of {row['name']}, which {kind_of} group '{group.name}' does not use")

        keys = call("list_velocity_keyframes", **ids)["keyframes"]
        spins = any(k["enable_angular"] or k["angular_speed"] for k in keys)
        if keys and (kind_of == "STATIC" or (spins and unsent_spin_refusal(group))):
            unused("the velocity keyframes")
            keys = []
        for key in keys:
            yield "velocity", "velocity", {}, key
        if group.object_type == "STATIC":
            # A new operation goes on top, so the last one down was first.
            for op in reversed(call("list_static_ops", **ids)["static_ops"]):
                yield "static_operation", op["op_type"].lower(), {"op_type": op["op_type"]}, op
        windows = call("list_collision_windows", **ids)["windows"]
        if windows and (kind_of == "STATIC" or not group.use_collision_windows):
            unused("the collision windows")
            windows = []
        for window in windows:
            yield "collision_window", "collides", {}, window
        locks = row.get("locks") or {}
        if locks.get("lock_translation_enable") or locks.get("lock_rotation_enable"):
            if kind_of not in DYNAMIC_OBJECT_TYPES:
                unused("the locks")
            else:
                yield "object_locks", "locks", {}, locks
        hinge = row.get("pdrd_hinge") or {}
        if hinge.get("enabled"):
            if kind_of != "PDRD":
                unused("the hinge")
            else:
                yield "hinge", "hinge", {}, {"enable": True, "pca_axis": hinge["pca_axis"]}
        tet = row.get("tet") or {}
        if group.object_type == "SOLID" and (tet.get("overrides") or tet.get("backend") != "FTETWILD"):
            yield "tetrahedralizer", "tetrahedra", {}, {"tet_backend": tet["backend"], **tet["overrides"]}
        if row.get("rest_shape_source", "INITIAL") != "INITIAL":
            if kind_of not in ("SHELL", "SOLID"):
                unused("the rest shape")
            else:
                pattern = {k: row[k] for k in ("pattern_uv_map", "pattern_scale")
                           if row["rest_shape_source"] == "UV_PATTERN"}
                yield "rest_shape", "rest shape", {}, {"source": row["rest_shape_source"], **pattern}
        if row.get("grain_angle"):
            if kind_of != "SHELL":
                unused("the grain")
            else:
                yield "grainline", "grain", {}, {"angle": row["grain_angle"]}
        turned: dict = {}
        for edge in call("list_turned_edges", object_name=row["name"])["turned"] if row["type"] == "MESH" else []:
            alike = tuple(edge[k] for k in ("width", "layers", "turned_over", "stiffen"))
            turned.setdefault(alike, []).append(edge["vertices"])
        for (width, layers, turned_over, stiffen), runs in turned.items():
            yield "turn_edge", "turned edge", {}, {"runs": runs_text(runs), "width": width, "layers": layers,
                                                   "turned_over": turned_over, "stiffen": stiffen}
        folds: dict = {}
        for line in call("list_fold_lines", **ids)["lines"] if row["type"] == "MESH" else []:
            folds.setdefault(line["angle"], []).append(line["vertices"])
        if folds and kind_of != "SHELL":
            unused("the fold lines")
            folds = {}
        for angle, runs in folds.items():
            yield "fold_lines", "fold", {}, {"runs": runs_text(runs), "angle": abs(angle),
                                             "side": "front" if angle > 0.0 else "back"}
        lines = call("list_stitch_lines", object_name=row["name"])["lines"] if row["type"] == "MESH" else []
        if lines and kind_of != "SHELL":
            unused("the stitch lines")
            lines = []
        for line in lines:
            runs = [[*run, run[0]] if closed else run for run, closed in chains_from_edges(line["edges"])]
            yield "stitch_line", line["name"], {}, {
                "edges": runs_text(runs), **{k: line[k] for k in ("name", "stretch", "bend", "shorten", "color")}}
        maps = call("list_rest_angle_maps", object_name=row["name"])["maps"] if row["type"] == "MESH" else []
        if maps and kind_of != "SHELL":
            unused("the rest angle maps")
            maps = []
        for k, values in enumerate(maps):
            if values["strength_keys"]:
                values["strength_keys"] = self.strength_keys(self.objects()[row["name"]], k)
            # A size left out is chosen from the mesh, so every map says its own.
            plain = {"elongation": 1.0, "direction": 0.0, "mask": "", "keep_folds": True, "enabled": True}
            values = {f: v for f, v in values.items() if f not in plain or v != plain[f]}
            yield "rest_angle_map", values["name"], {"source_type": values["source_type"]}, values
        bend = row.get("bend_reference") or {}
        source = bend.get("source", "OBJECT")
        target = bend.get("object_name") if source == "OBJECT" else bend.get("shape_key_name")
        if source == "SHAPE_KEY_MIX" or target:
            if kind_of not in ("SHELL", "ROD") or group.bend_rest_angle_source != "FROM_REFERENCE":
                unused("the bend reference")
            else:
                yield "bend_reference", "bend reference", {"source": source}, {"name": target}
        if not row["included"]:
            yield "include", "left out", {}, {"included": False}
        if not row["refine_in_passes"]:
            if kind_of != "SHELL":
                unused("Refine in Passes")
            else:
                yield "refine_in_passes", "keeps its mesh", {}, {"refine_in_passes": False}
        for kind, held in (row.get("intersection_allowances") or {}).items():
            if held["scope"] != "all_objects" and held["allowed"] and allowance_enabled(group, allowance_by_key(kind)):
                yield "allow_intersection", f"{kind} allowed", {"allowance": kind}, {}

    def pins(self, group, node, objects):
        from ..models.groups import RIGID_PIN_OP_TYPES, RIGID_PIN_SPIN_CENTERS, static_pin_refusal

        # The later pin wins a shared vertex, and links keep the order.
        chains: dict = {row["name"]: [] for row in objects}
        for pin in call("list_pins", group_uuid=group.uuid)["pins"]:
            name, vertices = pin["object_name"], pin["vertex_group_name"]
            if name not in chains:
                self.left.append(f"a pin of {name}, which is not in group '{group.name}'")
                continue
            if static_pin_refusal(group):
                self.left.append(f"the pin '{vertices}' of {name}, which STATIC group '{group.name}' does not use")
                continue
            obj = self.objects()[name]
            if obj.type == "MESH" and vertices not in obj.vertex_groups:
                self.left.append(f"the pin '{vertices}' of {name}, whose vertex group is gone")
                continue
            operations = call("list_pin_operations", group_uuid=group.uuid,
                              vertex_group_identifier=pin["vertex_group_identifier"])["operations"]
            steps = [[op["op_type"], _said("pin_operation", {"op_type": op["op_type"]}, op)]
                     for op in reversed(operations) if op["op_type"] != "EMBEDDED_MOVE"]
            if any(op["op_type"] == "EMBEDDED_MOVE" for op in operations):
                # Positions per frame, which no node holds, and Clear All takes them.
                self.recorded.append(f"the recorded motion (vertex keyframes or a captured deformation) "
                                 f"of the pin '{vertices}' of {name}")
            if group.object_type == "PDRD" and (pin.get("use_pull") or any(
                    op["op_type"] not in RIGID_PIN_OP_TYPES
                    or (op["op_type"] == "SPIN" and op.get("spin_center_mode") not in RIGID_PIN_SPIN_CENTERS)
                    for op in operations if op["op_type"] != "EMBEDDED_MOVE")):
                self.left.append(f"the pin '{vertices}' of {name}, which holds what a PDRD pin cannot")
                continue
            said = _said("pin", {}, {**pin, "vertex_group": vertices})
            if vertices.partition(".")[0] == "Hold" and not steps and set(said) == {"vertex_group", "follow_surface"}:
                self.holds.add((name, vertices))    # As Hold Edge makes it: a node of its own.
                continue
            chains[name].append([said, steps])
            yield

        def made(item, name):
            values, steps = item
            title = f"{name or group.name} {values['vertex_group']}"
            out = self.add(f"{title} pin", "pin", **values)
            self.link(f"{out}.pin", f"{node}.pins")
            for kind, given in steps:
                step = self.add(f"{title} {kind.lower()}", "pin_operation", {"op_type": kind}, **given)
                self.link(f"{step}.operation", f"{out}.operations")
            return out
        self.share(chains, objects, made)

    # -- Scene -----------------------------------------------------------------------------

    def scene_nodes(self, groups, backend) -> list:
        from ..mcp.handlers.remote import _parameter_report
        from ..mcp.handlers.remote import _SWITCHED_SCENE_FIELDS
        from ..mcp.handlers.fluid_sim import hidden_settings as fluid_hidden
        from ..models.groups import get_addon_data, iterate_active_object_groups

        out = []
        held = _parameter_report(self.state)
        defaults = catalog().facts.scene_defaults()
        names = catalog().inputs("scene_settings", {})
        # What the panel greys out keeps a value nothing reads. Writing it into
        # a scene that does not hold it already is refused, so no node says it.
        greyed = {"gravity" if field == "gravity_3d" else field
                  for field, switch, offered_at, _ in _SWITCHED_SCENE_FIELDS
                  if bool(held[switch]) != offered_at}
        if held["precond"] != "SCHWARZ":
            greyed.add("schwarz_levels")
        if not any(g.object_type == "SHELL" for g in iterate_active_object_groups(self.scene) if g.uuid in groups):
            greyed |= {"inactive_momentum_frames", "sew_first_frames"}
        settings = self.add("Scene Settings", "scene_settings", **{
            n: _decimal(held[n]) for n in names if n in held and (_decimal(held[n]) != defaults.get(n)
                                                       or n in ("frame_count", "frame_start"))
            and (backend or n != "project_name") and n not in greyed})
        out.append(settings)
        for name in catalog().facts.scene_animatable():
            argument = "gravity" if name == "gravity_3d" else name
            size = 3 if argument in ("gravity", "wind_direction") else 1
            keys = self.curve("zozo_contact_solver.state." + ("gravity_3d" if argument == "gravity" else name), size)
            if keys is not None and (why := setting_not_in_use(
                    REPLACEABLE_SETTINGS.get(argument, ""),
                    lambda switch: getattr(self.state, switch))):
                self.left.append(f"the keyframes of {argument}: {why}")
            elif keys is not None:
                next(n for n in self.nodes if n["id"] == settings)["values"].pop(argument, None)
                self.keyed(f"{settings}.{argument}", keys, argument)
        # A dynamic parameter is the keys of a scene setting, which the loop
        # above reads. A list an older file holds is not.
        self.left += [f"the older keyframe list of {row['param_type']}"
                      for row in call("list_dynamic_params")["dynamic_params"] if row.get("unconverted")]
        out += self.colliders()
        sewn = {(p["object_a"], p["object_b"]): True for p in call("list_seams")["pairs"]}
        for pair in call("list_merge_pairs")["pairs"]:
            if pair["missing"]:
                self.left.append("a merge pair whose object is gone")
                continue
            if outside := [pair[k] for k in ("object_a", "object_b") if pair[k] not in self.grouped]:
                self.left.append(f"the merge pair of {pair['object_a']} and {pair['object_b']}, "
                                 f"as {outside[0]} is in no group")
                continue
            merge = self.add(f"{pair['object_a']} to {pair['object_b']}", "merge", snap=pair["stitch_row_count"] > 0 and not sewn.get((pair["object_a"], pair["object_b"])),
                             stitch_stiffness=(None if pair["weld"] and not sewn.get((pair["object_a"], pair["object_b"]))
                                               else pair["stitch_stiffness"]),
                             show_stitch=pair["show_stitch"], weld=pair["weld"] or None)
            for side in ("a", "b"):
                objects = self.add(pair[f"object_{side}"], "objects", names=[pair[f"object_{side}"]])
                self.link(f"{objects}.objects", f"{merge}.{side}")
            out.append(merge)
        for sewn in call("list_seams")["pairs"]:
            for row in sewn["seams"]:
                sewing = self.add(row["name"] or f"{sewn['side_a']} to {sewn['side_b']}", "seam",
                                  vertices_a=", ".join(map(str, row["a"])),
                                  vertices_b=", ".join(map(str, row["b"])),
                                  name=row["name"],
                                  # A pleated seam reads its direction from where the pieces lie.
                                  reverse=False if row["pleated"] else row["reverse"],
                                  pleated=row["pleated"],
                                  notches=", ".join(f"{i}:{j}" for i, j in row["notch_pairs"]),
                                  stride=row["stride"], ease=row["ease"],
                                  ease_power=row["ease_power"],
                                  fold_angle=row["fold_angle"] or None,
                                  fold_side=sewn["side_a"] if row["fold_angle"] else None,
                                  **{k: True for k in ("welded", "weld_when_closed") if row[k]},
                                  **({k: row[k] for k in ("allowance", "allowance_width", "allowance_on")}
                                     if row["allowance"] != "none" else {}))
                for side in ("a", "b"):
                    objects = self.add(sewn[f"side_{side}"], "objects", names=json.dumps([sewn[f"side_{side}"]]))
                    self.link(f"{objects}.objects", f"{sewing}.{side}")
                out.append(sewing)
        for row in call("list_tacks")["tacks"]:
            if row["problem"]:
                self.left.append(f"the tack {row['name']}: {row['problem']}")
                continue
            tack = self.add(row["name"], "tack", **{k: row[k] for k in ("at_a", "at_b", "radius", "distance", "strength", "name")})
            for side in ("a", "b"):
                objects = self.add(row[f"object_{side}"], "objects", names=json.dumps([row[f"object_{side}"]]))
                self.link(f"{objects}.objects", f"{tack}.{side}")
            out.append(tack)
        out += self.trims()
        out += self.tailoring()
        for row in call("list_fluid_sims")["fluid_sims"]:
            unread = fluid_hidden(row["cell_from"])
            sim = self.add(row["name"], "fluid_sim", name=row["name"],
                           **{k: row[k] for k in SETTINGS if k not in unread})
            for held in row["emitters"]:
                if held["problem"]:
                    self.left.append(f"the air emitter {held['object']} of {row['name']}: {held['problem']}")
                    continue
                unread = {"velocity" if held["aim"] == "OBJECT" else "speed"}
                if not held["use_frame_range"]:
                    unread |= {"frame_start", "frame_end"}
                emitter = self.add(f"{held['object']} air", "fluid_emitter", **{
                    k: held[k] for k in EMITTER_SETTINGS if k not in unread})
                objects = self.add(held["object"], "objects", names=json.dumps([held["object"]]))
                self.link(f"{objects}.objects", f"{emitter}.objects")
                self.link(f"{emitter}.emitter", f"{sim}.emitters")
            out.append(sim)
        frames = [i.frame for i in self.state.save_checkpoint_frames]
        if frames:
            out.append(self.add("Checkpoints", "checkpoints", frames=", ".join(map(str, sorted(frames)))))
        fields = call("get_force_field_settings")["settings"]
        if fields["collection"] or fields["script_text"] or fields["visualize"]:
            out.append(self.add("Force Fields", "force_field", **{
                k: v for k, v in fields.items() if k != "script_source"}))
        out += self.targets(groups)
        shown = {k: v for k, v in call("get_visualization_settings")["settings"].items() if v}
        if shown:
            out.append(self.add("Visualization", "visualization", **shown))
        flow = self.flow_view()
        if flow:
            out.append(self.add("Flow View", "flow_view", **flow))
        ssh = get_addon_data(self.scene).ssh_state
        reach = {n: _plain(getattr(ssh, n)) for n, row in catalog().facts.connection().items()
                 if _plain(getattr(ssh, n)) != row["default"]}
        if reach and backend:
            out.append(self.add("Connection", "connection", **reach))
        return out

    def flow_view(self) -> dict:
        """The Flow View settings that are not at their defaults."""
        from ..mcp.handlers.flow_view import _SETTINGS, hidden_settings

        rows = self.state.bl_rna.properties
        values = {name: getattr(self.state, prop) for name, prop in _SETTINGS.items()
                  if getattr(self.state, prop) != rows[prop].default}
        unread = hidden_settings(self.state, {})
        if self.state.flow_view_auto_range:
            unread.add("largest_value")
        return {k: v for k, v in values.items() if k not in unread}

    def trims(self) -> list:
        """A node for each simulated trimming, which sews it again."""
        from ..mesh_ops import trim_ops

        out = []
        for obj in trim_ops.simulated(self.scene):
            if why := trim_ops.problem(self.scene, obj):
                self.left.append(f"the sewing of {obj.name}: {why}")
                continue
            values = trim_ops.recorded(obj)
            piece = values.pop("piece")
            if outside := [n for n in [obj.name, piece, *(e["piece"] for e in values.get("also", []))]
                           if n not in self.grouped]:
                self.left.append(f"the sewing of {obj.name}, as {outside[0]} is in no group")
                continue
            trim = self.add(f"{obj.name} sewn", "trim", **values)
            for side, name in (("a", obj.name), ("b", piece)):
                objects = self.add(name, "objects", names=json.dumps([name]))
                self.link(f"{objects}.objects", f"{trim}.{side}")
            out.append(trim)
        return out

    def _on(self, node, side, names):
        objects = self.add(", ".join(names), "objects", names=json.dumps(names))
        self.link(f"{objects}.objects", f"{node}.{side}")

    def tailoring(self) -> list:
        """A node for each stitched row, fastened trimming, held piece and
        finished view. Simulated trimmings are Sewn Trimming nodes."""
        from ..mesh_ops import carry_ops, fasten_ops, finished_ops, stitch_ops, trim_ops

        out = []
        for obj, piece in fasten_ops.fastened(self.scene):
            if stitch_ops.MARK not in obj and stitch_ops.HOLE not in obj:
                continue
            told = stitch_ops.told(obj)
            if not told or piece is None:
                self.left.append(f"the stitches {obj.name}, " + (
                    "made by an older version" if piece is not None else "whose piece is gone"))
                continue
            kind = told.pop("kind")
            if not told["material"]:
                del told["material"]
            if "runs" in told:
                told["runs"] = runs_text(told["runs"])
            if "path" in told:
                told["path"] = "; ".join(f"{u:.9g},{v:.9g}" for u, v in told["path"])
            node = self.add(obj.name, kind, name=obj.name, **told)
            self._on(node, "objects", [piece.name])
            out.append(node)
        plain = [obj for obj, _ in fasten_ops.fastened(self.scene)
                 if stitch_ops.MARK not in obj and stitch_ops.HOLE not in obj and trim_ops.held(obj) is None]
        for obj in [*plain, *carry_ops.carried(self.scene)]:
            held = carry_ops.described(obj) if obj not in plain else fasten_ops.described(obj)
            if not held["piece"]:
                self.left.append(f"the fastening of {obj.name}, whose piece is gone")
                continue
            values = {} if obj not in plain else {
                "at": held["at"], "lift": held["lift"], "turn": held["turn"], "bend": held["bend"],
                "inside": fasten_ops.inside(self.scene, obj)}
            node = self.add(f"{obj.name} fastened", "fasten", **values)
            self._on(node, "a", [obj.name])
            self._on(node, "b", [held["piece"]])
            out.append(node)
        for row in call("list_held_edges")["held"]:
            if (row["object"], row["pin"]) not in self.holds:
                continue
            node = self.add(f"{row['object']} hold", "hold_edge", body_name=row["body"],
                            vertices=", ".join(map(str, row["vertices"])))
            self._on(node, "objects", [row["object"]])
            out.append(node)
        for view in finished_ops.finished_views(self.scene):
            values = finished_ops.settings_of(self.scene, view)
            objects = values.pop("objects")
            if not values["plies"]:
                del values["plies"]
            node = self.add(view.name, "finished_view", **values)
            if not finished_ops.shows_all(view):
                self._on(node, "objects", objects)
            out.append(node)
        return out

    def targets(self, groups) -> list:
        from ..core.uuid_registry import get_object_by_uuid
        from ..models import force_field_targets as targets

        out = []
        names = []
        for held in self.state.force_field_targets:
            # The entry's name is of when it was made; its UUID is the object.
            obj = get_object_by_uuid(held.source_uuid) if held.source_uuid else None
            if name := obj.name if obj is not None else held.source_name:
                names.append(name)
        names.append("SCRIPT")
        for source in names:
            try:
                chosen = targets.target_group_uuids(self.state, targets.resolve_source(self.state, source))
            except ValueError as exc:
                self.left.append(f"the groups force field '{source}' acts on ({exc})")
                continue
            if chosen is None:
                continue
            node = self.add(f"{source} target", "force_field_target", source=source)
            for uuid in chosen:
                if uuid in groups:
                    self.link(f"{groups[uuid]}.group", f"{node}.groups")
            out.append(node)
        return out

    def straight(self, rows, field) -> list:
        """Keys with holds, as keys with straight lines between them. The
        first is at the starting frame, whatever it is stored as."""
        from ..core.encoder import resolve_start_frame

        out: list = []
        for at, row in enumerate(rows):
            frame = resolve_start_frame(self.state) if at == 0 else row["frame"]
            if out and frame <= out[-1][0]:
                continue
            value = out[-1][1] if row.get("use_hold") and out else _decimal(row[field])
            out.append([frame, value])
        return out

    def colliders(self) -> list:
        out, seen = [], set()
        for row in call("list_invisible_colliders")["colliders"]:
            if row["name"] in seen:
                self.left.append(f"a second collider named '{row['name']}'")
                continue
            seen.add(row["name"])
            node = self.add(row["name"], row["type"].lower(), **{k: _decimal(v) for k, v in row.items()})
            keys = call("list_collider_keyframes", index=row["index"])["keyframes"]
            if len(keys) > 1:
                held = self.nodes[-1]["values"]
                for field in ("position", "radius"):
                    if field in keys[0] and field in held:
                        track = self.straight(keys, field)
                        if any(v != track[0][1] for _, v in track):
                            del held[field]
                            self.keyed(f"{node}.{field}", track, f"{node} {field}")
            out.append(node)
        return out


def _plain_id(name) -> str:
    """*name* as a node id can hold it: no socket separator, and not too long."""
    return name.replace(".", "_").replace("/", "_").encode()[:MAX_ID_BYTES - 8].decode(errors="ignore")


def _said(kind, props, values) -> dict:
    """Those of *values* that a *kind* node takes and that say something."""
    inputs = catalog().inputs(kind, catalog().props(kind, props or {}))
    unsaid = _hidden(values)
    if kind in _TOOLS:
        # An operation's window is always said: a tool given no frame moves the
        # default one to the starting frame.
        window = ("frame_start", "frame_end") if kind.endswith("_operation") else ()
        unsaid |= {n for n, v in _defaults(_TOOLS[kind]).items()
                                    if n in inputs and inputs[n].optional and n not in window and values.get(n) == v}
    return {k: v for k, v in values.items() if k in inputs and k not in unsaid and v is not None}


def _defaults(tool: str) -> dict:
    """What each argument of *tool* is on an item just made."""
    from ..mcp.decorators import get_handler_registry
    from ..mcp.rna_bindings import tool_bindings
    from .facts import _default_of

    func = get_handler_registry()[tool]["func"]
    return {name: _default_of(prop) for name, prop in tool_bindings(tool, getattr(func, "_original_func", func)).items()}


def _plain(value):
    return value.to_list() if hasattr(value, "to_list") else list(value) if type(value).__name__ in (
        "Vector", "Color", "bpy_prop_array") else value


def _decimal(value):
    from ..core.float_text import decimal_floats

    return decimal_floats(_plain(value))


# It reads the scene through one tool call per group and object, and adds,
# removes, renames or copies no object.
def graph_from_scene(name: str, backend: bool = True, recorded: bool = True) -> tuple:
    """``(tree, what is not in it)``. The tree becomes the scene's graph.

    Without *backend* it leaves the connection and the project name to the
    panels, unmentioned. Without *recorded* the list names settings only, not
    the motion and captures recorded onto the scene."""
    return drain(graph_from_scene_steps(name, backend, seconds=None, recorded=recorded))


@contextmanager
def _reading():
    """The scene is read through the tools: one copy pass and one UUID index
    for the whole of a slice, and the tools not refused for the run they are
    part of."""
    with settled(), object_index(), lent():
        yield


def graph_from_scene_steps(name: str, backend: bool = True, job=None, seconds: "float | None" = BUDGET,
                           recorded: bool = True):
    """:func:`graph_from_scene` in slices of *seconds* (in one when None).
    Closed between two of them, it removes the tree it has made."""
    return (yield from sliced(_describe_steps(name, backend, job, seconds, recorded), _reading, seconds))


def _at(job, progress: float) -> None:
    if job is not None:
        job.progress = min(1.0, progress)


def _describe_steps(name, backend, job, seconds, recorded):
    from ..models.groups import iterate_active_object_groups
    from .service import evaluated

    scene = bpy.context.scene
    builder = _Builder(scene)
    output = builder.add("Setup", "output")
    # One read for each group, and each of its objects and pins.
    total = sum(1 + len(g.assigned_objects) + len(g.pin_vertex_groups)
                for g in iterate_active_object_groups(scene)) or 1
    reading, done = builder.groups(), 0
    while True:
        try:
            next(reading)
        except StopIteration as stop:
            groups = stop.value
            break
        done += 1
        _at(job, 0.6 * done / total)
        yield
    # A target's group goes in through the target as well as to the output.
    for node in groups.values():
        builder.link(f"{node}.group", f"{output}.groups")
    for node in builder.scene_nodes(groups, backend):
        builder.link(f"{node}.scene", f"{output}.scene")
    yield
    doc = normalized(catalog(), {"nodes": builder.nodes, "links": builder.links})
    tree = bpy.data.node_groups.new(name, TREE_ID)
    tree.use_fake_user = True
    uid = tree.session_uid
    try:
        write_graph(tree, doc)
        _at(job, 0.7)
        yield
        setup = evaluated(tree, scene)
        if setup.errors:
            first = setup.errors[0]
            raise GraphError(first["message"], first["node"], first["socket"])
        record = {"groups": {uuid: {"node": node, "sections": {}} for uuid, node in groups.items()},
                  "colliders": {g["values"]["name"]: ["", ""] for g in setup.scene.get("colliders", ())}}
        # What an earlier graph wrote over stays on record, for the settings
        # this one names: leaving one out later gives it back.
        named = {*setup.scene.get("parameters", {}), *setup.scene.get("parameter_keys", {})}
        earlier = json.loads(scene_nodes(scene).record).get("scene", {})
        record["scene"] = {k: v for k, v in earlier.items() if k.startswith("value ") and k[6:] in named}
        yield
        planner = Planner(setup, record, scene, adopting=True)
        _at(job, 0.8)
        planning = planner.plan_steps(seconds)
        while True:
            try:
                next(planning)
            except StopIteration as stop:
                left = stop.value
                break
            _at(job, 0.8 + 0.2 * planner.progress)
            yield
        if planner.errors:
            first = planner.errors[0]
            raise GraphError(first["message"], first["node"], first["socket"])
    except BaseException:
        # An undo or a file load took the tree with everything else.
        if job is None or not job.stale:
            reports.pop(uid, None)
            bpy.data.node_groups.remove(tree)
        raise
    store = scene_nodes(scene)
    store.tree, store.record = tree, json.dumps(planner.record, sort_keys=True)
    # Writing the nodes counted as edits. The scene is what they were made
    # from, so the graph is edited only where an Apply would still change it.
    states.pop(tree.session_uid, None)
    if not left:
        mark_applied(tree, scene)
    return tree, [*dict.fromkeys(builder.left + (builder.recorded if recorded else [])),
                  *(f"Apply would {s.text}" for s in left)]
