# File: nodes/catalog.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The node types of the solver's node editor, as data. No bpy here.
#
# Every place that needs to know a node (the evaluator, the Blender node
# classes, the MCP catalog, the graph writer) reads it from this module, so
# they cannot disagree about a socket.
#
# A settings node (a material, a pin operation, a scene setting) takes its
# sockets from the MCP tool that writes the same settings, through a ``facts``
# object: ``nodes/facts.py`` answers it inside Blender from the live tool
# schemas and property limits. A setting added to a tool is a socket here
# without an edit. Its sockets are optional: one that is absent leaves the
# setting at the add-on's default.
#
# Each setting and button of the panels names its node in a `# [node]` comment,
# and a node or input the panels have no part of says so here in a
# `# [panel] none:` comment. debug/node_markers.py holds the two together.

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

from . import formula

# The tools the Add menu offers as an Action node, by menu. Every `action.<tool>`
# marker names one of them (debug/node_markers.py).
ACTION_MENU = (
    ("Connection and Server", (
        "connect", "disconnect", "start_remote_server", "stop_remote_server", "force_terminate_server",
        "update_remote_status", "refresh_solver_gpus", "set_solver_gpu", "abort_operation",
        "install_paramiko", "install_docker", "install_cbor2"
    )),
    ("Simulation", (
        "check_start_pose", "transfer_data", "update_params", "run_simulation", "resume_simulation",
        "resume_simulation_from", "start_from_frame", "back_to_first_start", "list_checkpoint_frames",
        "save_and_quit_simulation", "terminate_simulation", "kill_other_solvers", "fetch_animation",
        "clear_local_animation", "delete_remote_data", "clear_solver", "set_current_frame"
    )),
    ("Bake and Export", (
        "bake_all_animation", "bake_all_single_frame", "bake_group_animation", "bake_group_single_frame",
        "abort_bake", "restore_original_meshes", "export_usd", "export_alembic", "remove_stale_caches",
        "migrate_pc2_cache", "run_uuid_migration", "render_animation", "stop_render_animation"
    )),
    ("Captured Deformation", (
        "capture_static_deformation", "capture_pin_deformation", "recapture_all_deformations",
        "abort_static_deformation_capture", "abort_pin_deformation_capture", "clear_static_deformation",
        "clear_pin_deformation", "clear_all_deformations"
    )),
    ("Mesh Cleaning", (
        "scan_meshes", "merge_by_distance", "remove_loose_vertices", "delete_duplicate_faces",
        "dissolve_degenerate_faces", "recalculate_normals_outside", "triangulate_degenerate_faces",
        "triangulate_for_solver", "symmetric_triangulate", "convert_to_particle_mesh",
        "resolve_intersections", "resolve_all_intersections", "abort_resolve_intersections",
        "detect_isolated_static_vertices", "remove_isolated_static_vertices", "refine_shells"
    )),
    ("Tailoring", (
        "flatten_to_pattern", "arrange_on", "bring_pieces_together", "suggest_seams", "rebuild_seams",
        "remove_seam", "remove_stitch_line", "topstitch", "bar_tack", "buttonhole", "turn_edge",
        "remove_tack", "fasten", "unfasten", "add_finished_view", "remove_finished_view", "select_seam",
        "select_fold_lines", "select_stitch_line", "make_cloth", "make_body"
    )),
    ("Fluid Simulator", (
        "add_air_nozzle", "aim_air_nozzle", "resize_air_nozzle"
    )),
    ("Pins and Objects", (
        "select_pin_vertices", "create_vertex_group", "rename_pin_vertex_group", "move_pin_vertex_group",
        "add_pin_keyframe", "delete_pin_keyframes", "set_pin_animation", "refresh_full_pin_state",
        "rename_group_object", "resnap_merge_pair", "remove_rest_angle_map",
        "dismiss_removed_pins_note"
    )),
    ("Copy, Paste and Profiles", (
        "copy_material_parameters", "paste_material_parameters", "copy_pin_operations",
        "paste_pin_operations", "copy_velocity_keyframes", "paste_velocity_keyframes", "save_profile",
        "load_profile", "clear_profile_path"
    )),
    ("Statistics, Console and Views", (
        "get_object_statistics", "export_statistics_csv", "save_flow_pictures", "look_at_flow_slice",
        "set_viewport_preview", "set_force_field_settings", "check_force_field_script", "show_console",
        "set_console_max_lines", "set_console_log_path", "capture_viewport_image", "refresh_ui"
    )),
    ("Examples and Notebooks", (
        "list_examples", "populate_example", "export_jupyter_notebook", "delete_jupyter_notebook"
    )),
    ("Curves", (
        "create_curve", "add_curve_spline", "set_curve_material", "finalize_curve"
    )),
    ("Developer", (
        "run_python_script", "execute_shell_command", "execute_server_command", "debug_data_send",
        "debug_data_receive", "debug_transfer_without_build", "build_remote_scene", "compile_project",
        "git_pull_local", "git_pull_remote", "delete_log_file"
    )),
)

GROUP_TYPES = ("SHELL", "SOLID", "ROD", "STATIC", "PDRD", "SAND")

# Kinds a value can take. The rest of KINDS is structure: parts of the setup.
VALUE_KINDS = ("FLOAT", "INT", "BOOL", "VECTOR", "STRING", "ANY")
STRUCTURE_KINDS = (
    "OBJECTS", "MATERIAL", "SETTING", "PIN", "PIN_OP", "GROUP", "SCENE", "EMITTER", "FLOW",
)
KINDS = VALUE_KINDS + STRUCTURE_KINDS

# What a value can vary over.
OBJECT, FRAME, VERTEX = "object", "frame", "vertex"
# A point and a time the solver chooses as it runs. Only a force reads it.
FIELD = "field"


@dataclass(frozen=True)
class Socket:
    name: str
    kind: str
    default: Any = None
    label: str = ""
    description: str = ""
    optional: bool = False   # present only once it is set or linked
    multi: bool = False      # takes any number of links, in order
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple = ()
    choice_names: tuple = ()  # (choice, the name the panels show it by)
    animatable: bool = False  # may vary by frame
    mappable: str = ""        # material-map parameter it drives by vertex
    subtype: str = ""         # ANGLE, PERCENTAGE or COLOR: how it is shown
    unit: str = ""            # what its number is counted in
    precision: int = 0        # decimals shown, where four are too few
    section: str = ""         # the heading Add Setting lists it under
    labels: tuple = ()        # names of the whole numbers 0, 1, ... it takes
    shown: bool = False       # a node added in the editor starts with it
    names: bool = False       # a list of names, held as a list or as text
    # What the text names, so that a rename follows: a datablock ("object",
    # "field", "collection", "image", "text", "material"), a list of objects
    # ("objects"), a dynamics group ("group", "groups"), a fluid simulator
    # ("sim") or a pin ("pin").
    picks: str = ""
    start: Any = None         # what the add-on's property holds, for a tool that has no default
    numbers: str = ""         # "INT" or "FLOAT": a list of them, typed as "20, 21" or as JSON
    empty_is_list: bool = False  # left blank it gives the empty list, which says "none"

    @property
    def title(self) -> str:
        return self.label or self.name.replace("_", " ").title()

    @property
    def starting(self) -> Any:
        """What a new input holds: the tool's default, or what the add-on
        starts the same setting at. None where there is neither, and the input
        then gives nothing until it is given."""
        for value in (self.default, self.start):
            if value is not None:
                return list(value) if self.kind == "VECTOR" else value
        if self.kind == "STRING" and self.choices:
            return self.choices[0]
        return None


@dataclass(frozen=True)
class Prop:
    """A choice stored on the node itself. It can change the node's sockets."""

    name: str
    default: Any
    choices: tuple = ()
    description: str = ""


@dataclass(frozen=True)
class NodeType:
    id: str
    label: str
    category: str
    description: str
    props: tuple = ()
    inputs: tuple | Callable = ()
    outputs: tuple | Callable = ()
    reads: tuple = ()         # what its result varies over by itself
    width: int = 200
    # False where the sockets are read from more than the node's properties,
    # so they are built at every read.
    fixed: bool = True


@dataclass
class Catalog:
    facts: Any
    types: dict = field(default_factory=dict)
    # (type, side, property values) -> {name: Socket}. A node editor redraw
    # asks for each socket's row, and building the rows of one node type reads
    # a tool's whole schema.
    built: dict = field(default_factory=dict)

    def get(self, type_id: str) -> NodeType:
        try:
            return self.types[type_id]
        except KeyError:
            raise KeyError(
                f"no node type '{type_id}'; list_node_types names them") from None

    def props(self, type_id: str, given: dict) -> dict:
        return {p.name: given.get(p.name, p.default) for p in self.get(type_id).props}

    def inputs(self, type_id: str, props: dict) -> dict:
        return self._sockets(type_id, "inputs", props)

    def outputs(self, type_id: str, props: dict) -> dict:
        return self._sockets(type_id, "outputs", props)

    def _sockets(self, type_id, side, props):
        node_type = self.get(type_id)
        rows = getattr(node_type, side)
        if not callable(rows):
            return {s.name: s for s in rows}
        given = self.props(type_id, props)
        if not node_type.fixed:
            return {s.name: s for s in rows(self.facts, given)}
        key = (type_id, side, tuple(given.values()))
        found = self.built.get(key)
        if found is None:
            found = self.built[key] = {s.name: s for s in rows(self.facts, given)}
        return dict(found)


# ---------------------------------------------------------------------------
# Sockets read from a tool's arguments
# ---------------------------------------------------------------------------

_JSON_KINDS = {"number": "FLOAT", "integer": "INT", "boolean": "BOOL", "string": "STRING"}
_UNBOUNDED = 3.4e38


def socket_from_schema(name: str, schema: dict, **over) -> Socket:
    """The socket for a tool argument with this JSON schema."""
    if "anyOf" in schema:
        text = next((s for s in schema["anyOf"] if s.get("type") == "string"), None)
        schema = {**schema, **(text or {"type": "any"})}
    items = schema.get("items", {}).get("type") if schema.get("type") == "array" else None
    numbers = {"integer": "INT", "number": "FLOAT"}.get(items, "")
    kind = _JSON_KINDS.get(schema.get("type"), "ANY")
    bounds = schema
    if (schema.get("type") == "array" and schema.get("minItems") == 3
            and schema.get("maxItems") == 3
            and schema.get("items", {}).get("type") == "number"):
        kind, bounds, numbers = "VECTOR", schema["items"], ""
    names = schema.get("type") == "array" and schema.get("items", {}).get("type") == "string"
    if names:
        kind = "STRING"
    shown = schema.get("ui", {})
    low, high = bounds.get("minimum"), bounds.get("maximum")
    if low is not None and low <= -_UNBOUNDED:
        low = None
    if high is not None and high >= _UNBOUNDED:
        high = None
    start = shown.get("start")
    fits = {"FLOAT": (int, float), "INT": int, "BOOL": bool, "VECTOR": list}
    if not isinstance(start, fits.get(kind, ())) or kind == "VECTOR" and len(start) != 3:
        start = None
    return replace(Socket(
        name=name, start=start, numbers=numbers, kind=kind, default=schema.get("default"),
        description=schema.get("description", ""), minimum=low, maximum=high,
        choices=tuple(schema.get("enum", ())), choice_names=tuple(shown.get("choice_names", ())),
        label=shown.get("label", ""), subtype=shown.get("subtype", ""),
        unit=shown.get("unit", ""), precision=shown.get("precision", 0), names=names,
    ), **over)


def tool_sockets(facts, tool: str, skip=(), only=None, optional=True) -> list:
    schema = facts.tool(tool)["inputSchema"]
    required = schema.get("required", ())
    return [
        _argument(socket_from_schema(name, arg, optional=optional and name not in required), tool)
        for name, arg in schema["properties"].items()
        if name not in skip and (only is None or name in only)
    ]


# ---------------------------------------------------------------------------
# Dynamic socket lists
# ---------------------------------------------------------------------------


def _material_inputs(facts, props):
    return [Socket("base", "MATERIAL", description="Material these values are set on top of.")] + [
        socket_from_schema(
            name, info["schema"], optional=True, default=info["default"],
            animatable=info["animatable"], mappable=info["map"], section=info.get("section", ""),
        )
        for name, info in facts.material(props["object_type"]).items()
    ]


# The arguments each kind of pin operation reads.
_OP_PREFIX = {"MOVE_BY": ("delta",), "SPIN": ("spin_",), "SCALE": ("scale_",), "TORQUE": ("torque_",)}

# The inputs a new operation node shows, with the values the add-on starts an
# operation at. The frames are moved to the starting frame when the node is made.
_OP_SHOWN = {
    "frame_start": 1, "frame_end": 60, "delta": (0.0, 0.0, 0.0), "spin_axis": (1.0, 0.0, 0.0),
    "spin_angular_velocity": 360.0, "spin_center_mode": "CENTROID", "scale_factor": 1.0,
    "scale_center_mode": "CENTROID", "torque_axis_component": "PC3", "torque_magnitude": 1.0,
}

# What an operation holds where a center input is added and not yet given, as
# the panel's operation does: toward -Z, and no vertex.
_OP_DEFAULTS = {
    "spin_center_direction": (0.0, 0.0, -1.0), "scale_center_direction": (0.0, 0.0, -1.0),
    "spin_center_vertex": -1, "scale_center_vertex": -1,
}

# The input each center mode of a spin or a scale reads, by suffix.
CENTER_MODES = {"center": "ABSOLUTE", "center_direction": "MAX_TOWARDS", "center_vertex": "VERTEX"}


def _op_inputs(tool, ids):
    def build(facts, props):
        prefixes = _OP_PREFIX[props["op_type"]]
        timed = ("frame_start", "frame_end") + (
            () if props["op_type"] == "TORQUE" else ("transition",))
        rows = [s for s in tool_sockets(facts, tool, skip=(*ids, "op_type"))
                if s.name.startswith(prefixes) or s.name in timed]
        rows = [replace(s, default=_OP_DEFAULTS[s.name]) if s.name in _OP_DEFAULTS else s for s in rows]
        return [replace(s, default=_OP_SHOWN[s.name], shown=True) if s.name in _OP_SHOWN else s
                for s in rows]
    return build


def _collider_inputs(kind):
    other = {"WALL": ("radius", "invert", "hemisphere"), "SPHERE": ("normal",)}[kind]
    moving = {"WALL": ("position",), "SPHERE": ("position", "radius")}[kind]

    def build(facts, props):
        rows = tool_sockets(facts, "set_collider_properties", skip=("index", *other))
        needed = {"position": (0.0, 0.0, 0.0), "normal": (0.0, 0.0, 1.0), "radius": 1.0}
        return [
            replace(s, optional=s.name not in needed, default=needed.get(s.name),
                    animatable=s.name in moving)
            for s in rows
        ]
    return build


def _window_inputs(facts, props):
    # A new window is one the add-on takes: its frames are not the same one.
    rows = tool_sockets(facts, "add_collision_window", skip=_GROUP_IDS)
    return [WHERE, *(replace(s, default=_OP_SHOWN[s.name]) for s in rows)]


def _hinge_inputs(facts, props):
    rows = tool_sockets(facts, "set_pdrd_hinge", skip=_GROUP_IDS)
    axes = ("Principal Axis 1", "Principal Axis 2", "Principal Axis 3")
    return [WHERE, *(replace(s, label="Axle", labels=axes, default=2) if s.name == "pca_axis" else s for s in rows)]


def _scene_inputs(facts, props):
    keyable = facts.scene_animatable()
    defaults = facts.scene_defaults()
    return [replace(s, animatable=s.name in keyable, default=defaults.get(s.name))
            for s in tool_sockets(facts, "set_scene_parameters")]


# The connection settings each server type reads, beside those all of them do.
_SSH = ("host", "port", "username", "key_path", "proxy_jump")
# docker_port is the server port of every connection type, whatever its name.
_CONNECTION_COMMON = ("server_type", "docker_port", "server_idle_timeout", "ping_interval", "native_device", "native_gpu_backend")
CONNECTION_READS = {
    "CUSTOM": (*_SSH, "ssh_remote_path"),
    "COMMAND": ("command", "ssh_remote_path"),
    "DOCKER": ("container", "docker_path"),
    "DOCKER_SSH": (*_SSH, "container", "docker_path"),
    "DOCKER_SSH_COMMAND": ("command", "container", "docker_path"),
    "WIN_NATIVE": ("win_native_path",),
    "MAC_NATIVE": ("mac_native_path",),
    "LINUX_NATIVE": ("linux_native_path",),
}


def connection_offers(server_type: str, name: str) -> bool:
    """Whether a Connection node of *server_type* offers the setting *name*.
    A type the table does not know offers everything."""
    reads = CONNECTION_READS.get(server_type.strip().upper())
    return reads is None or name in _CONNECTION_COMMON or name in reads


def _connection_inputs(facts, props):
    return [socket_from_schema(name, info["schema"], optional=True, default=info["default"])
            for name, info in facts.connection().items()]


def _dyn_inputs(facts, props):
    kind = props["param_type"]
    names = {"GRAVITY": ("gravity",), "WIND": ("wind_direction", "wind_strength")}.get(kind, ("value",))
    sockets = tool_sockets(facts, "add_dynamic_param_keyframe", only=names)
    if kind == "WIND":
        # Either part may be left out: it is then the scene's own, as a
        # keyframe added without it.
        return [replace(s, optional=True, shown=True, animatable=True, default=None) for s in sockets]
    return [replace(s, optional=False, animatable=True,
                    default=s.default if s.default is not None
                    else ((0.0, 0.0, 0.0) if s.kind == "VECTOR" else 0.0))
            for s in sockets]


FLOW_IN = Socket("after", "FLOW", multi=True, description="Actions that must finish first.")


# Tool arguments that name one thing of the file, so the input holds it and
# follows a rename.
_OBJECT_ARGUMENTS = ("object_name", "object_a", "object_b", "reference_object_name",
                     "tracer_object", "piece", "curve_name", "body_name")
_OBJECT_LIST_ARGUMENTS = ("object_names", "objects", "collider", "layers", "firm")
_PICKS = {"group_uuid": "group", "vertex_group_identifier": "pin", "fluid_sim": "sim",
          "lining": "material", "edge": "material", "material_name": "material",
          "collection": "collection", "script_text": "text"}
# The same for an argument whose name says it only beside its tool.
_TOOL_PICKS = {("set_fluid_sim", "name"): "sim", ("remove_fluid_sim", "name"): "sim",
               ("get_fluid_grid", "name"): "sim",
               ("topstitch", "material"): "material", ("bar_tack", "material"): "material",
               ("buttonhole", "material"): "material"}
_GROUP_ARGUMENTS = {"group_uuid": "Group name, or its UUID.", "group_uuids": "Group names or UUIDs."}


def _argument(socket, tool):
    """The input of a tool argument, holding what it names."""
    if socket.name in _GROUP_ARGUMENTS:
        socket = replace(socket, description=_GROUP_ARGUMENTS[socket.name])
        if socket.name == "group_uuids":
            return replace(socket, picks="groups")
    if socket.kind != "STRING":
        return socket
    if socket.name in _OBJECT_LIST_ARGUMENTS:
        # An empty "firm" makes no piece firm, where one left out stays as it is.
        return replace(socket, names=True, picks="objects", empty_is_list=socket.name == "firm")
    if socket.name in _OBJECT_ARGUMENTS:
        return replace(socket, picks="object")
    picks = _TOOL_PICKS.get((tool, socket.name), _PICKS.get(socket.name, ""))
    return replace(socket, picks=picks) if picks else socket


# What a step of these tools starts from, where the tool's own default is a
# size or a direction it computes: a new input has to hold a value the tool takes.
_ARGUMENT_STARTS = {
    "add_air_nozzle": {"radius": 0.05, "width": 0.1, "height": 0.02, "length": 0.12,
                       "direction": (1.0, 0.0, 0.0)},
    "resize_air_nozzle": {"radius": 0.05},
}
_ARGUMENT_CHOICES = {"add_air_nozzle": {"shape": ("ROUND", "SLOT")}}


def _action_argument(socket, tool):
    if socket.name in _ARGUMENT_STARTS.get(tool, {}):
        socket = replace(socket, default=_ARGUMENT_STARTS[tool][socket.name])
    if socket.name in _ARGUMENT_CHOICES.get(tool, {}):
        socket = replace(socket, choices=_ARGUMENT_CHOICES[tool][socket.name])
    return socket


def _action_inputs(facts, props):
    if not props["tool"]:
        return [FLOW_IN]
    # A step also takes a group by its name (actions._group_uuid), which an
    # agent building a graph knows before the group has a UUID.
    return [FLOW_IN] + [_action_argument(s, props["tool"]) for s in tool_sockets(facts, props["tool"])]


_BINARY = ("ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "POWER", "MODULO", "MINIMUM", "MAXIMUM", "ATAN2")
_UNARY = ("SINE", "COSINE", "TANGENT", "SQRT", "EXP", "LOG", "ABSOLUTE", "FLOOR", "CEIL", "ROUND",
          "SIGN", "NEGATE", "RADIANS", "DEGREES")
_VECTOR_OPS = ("ADD", "SUBTRACT", "MULTIPLY", "DIVIDE", "CROSS", "DOT", "SCALE", "LENGTH", "DISTANCE", "NORMALIZE")
_COMPARE = ("LESS", "LESS_EQUAL", "GREATER", "GREATER_EQUAL", "EQUAL", "NOT_EQUAL")


def _math_inputs(facts, props):
    row = [Socket("a", "FLOAT", 0.0)]
    return row if props["operation"] in _UNARY else [*row, Socket("b", "FLOAT", 0.0)]


def _vector_math_inputs(facts, props):
    op, zero = props["operation"], (0.0, 0.0, 0.0)
    row = [Socket("a", "VECTOR", zero)]
    if op == "SCALE":
        row.append(Socket("scale", "FLOAT", 1.0))
    elif op not in ("LENGTH", "NORMALIZE"):
        row.append(Socket("b", "VECTOR", zero))
    return row


def _vector_math_outputs(facts, props):
    scalar = props["operation"] in ("DOT", "LENGTH", "DISTANCE")
    return [Socket("value", "FLOAT") if scalar else Socket("vector", "VECTOR")]


_ZERO = {"FLOAT": 0.0, "INT": 0, "BOOL": False, "VECTOR": (0.0, 0.0, 0.0), "STRING": "", "ANY": None}
_KIND_PROP = Prop("kind", "FLOAT", KINDS[:-1], "What passes through.")


def _switch_inputs(facts, props):
    kind = props["kind"]
    zero = _ZERO.get(kind)
    return [Socket("switch", "BOOL", False), Socket("off", kind, zero), Socket("on", kind, zero)]


def _typed_output(name):
    return lambda facts, props: [Socket(name, props["kind"])]


def _expression_inputs(facts, props):
    # One socket per name listed or read, so an expression reads what is wired to it.
    return [Socket(n, "FLOAT", 0.0) for n in formula.input_names(props["expression"], props["variables"])]


_FIELD_NOISE = (
    Socket("position", "VECTOR", (0.0, 0.0, 0.0), optional=True, description="Where to read it. Left out, the vertex itself."),
    Socket("scale", "FLOAT", 1.0, description="Swirls per meter, about."),
    Socket("speed", "FLOAT", 0.0, description="How often it changes per second. 0 keeps it still."),
    Socket("octaves", "INT", 1, minimum=1, maximum=8, description="Layers of finer detail."),
    Socket("seed", "INT", 0, description="Picks another pattern."),
)


def _interface_inputs(facts, props):
    kind = props["kind"]
    return [Socket("value", kind, _ZERO.get(kind), multi=False)]


def _subgraph_side(side):
    return lambda facts, props: facts.subgraph(props["graph"])[side]


OBJECTS_OUT = (Socket("objects", "OBJECTS"),)
WHERE = Socket("where", "BOOL", True, description="Objects it applies to. It may differ per object.")
_GROUP_IDS = ("group_uuid", "object_name")
# What each source of a rest angle map does not read.
_UNREAD_BY = {"RANDOM": ("source_name",), "VERTEX_GROUP": ("size", "seed", "elongation", "direction"),
              "EDGE_ATTRIBUTE": ("height", "size", "seed", "elongation", "direction")}
_PIN_IDS = ("group_uuid", "vertex_group_identifier")


def _setting(id, label, tool, description, skip=_GROUP_IDS):
    return NodeType(
        id, label, "Object Settings", description,
        inputs=lambda facts, props: [WHERE, *tool_sockets(facts, tool, skip=skip)],
        outputs=(Socket("setting", "SETTING"),),
    )


def _value(id, kind, label):
    return NodeType(id, label, "Value", f"A constant {label.lower()}.",
                    inputs=(Socket("value", kind, _ZERO[kind]),), outputs=(Socket("value", kind),))


_SNAP = ("Move A to B and build the stitch when the pair has none. "
         "Off registers the pair only, and Transfer refuses it until it is snapped")


def _types() -> list:
    return [
        # -- Output --------------------------------------------------------
        # [feature] node:output
        NodeType(
            "output", "Solver Output", "Output",
            "What Apply writes to the scene. A graph has exactly one.",
            inputs=(Socket("groups", "GROUP", multi=True), Socket("scene", "SCENE", multi=True),
                    Socket("actions", "FLOW", multi=True)),
        ),
        # -- Objects -------------------------------------------------------
        # [feature] node:objects
        NodeType("objects", "Objects", "Objects", "Objects by name.",
                 inputs=(Socket("names", "STRING", "", names=True,
                                description="Object names. A list, or text separated by commas or lines."),),
                 outputs=OBJECTS_OUT, width=240),
        # [feature] node:collection_objects
        NodeType("collection_objects", "Collection Objects", "Objects",
                 "The objects of a collection that a group can take.",
                 inputs=(Socket("collection", "STRING", "", picks="collection"), Socket("recursive", "BOOL", True)),
                 outputs=OBJECTS_OUT, width=240),
        # [feature] node:find_objects
        NodeType("find_objects", "Find Objects", "Objects",
                 "The scene's objects whose name matches a pattern such as Shirt*.",
                 inputs=(Socket("pattern", "STRING", "*"),), outputs=OBJECTS_OUT),
        # [feature] node:filter_objects
        NodeType("filter_objects", "Filter Objects", "Objects",
                 "Keeps the objects for which Keep is true. Keep may differ per object.",
                 inputs=(Socket("objects", "OBJECTS"), Socket("keep", "BOOL", True)), outputs=OBJECTS_OUT),
        # [feature] node:combine_objects
        NodeType("combine_objects", "Combine Objects", "Objects", "Set operation on two object lists.",
                 props=(Prop("operation", "UNION", ("UNION", "INTERSECT", "SUBTRACT")),),
                 inputs=(Socket("a", "OBJECTS"), Socket("b", "OBJECTS")), outputs=OBJECTS_OUT),
        # [feature] node:in_objects
        NodeType("in_objects", "Is In Objects", "Objects",
                 "True for an object that is one of Objects. It limits a setting or a pin through Where.",
                 inputs=(Socket("objects", "OBJECTS"),), outputs=(Socket("result", "BOOL"),), reads=(OBJECT,)),
        # -- Group ---------------------------------------------------------
        # [feature] node:group
        NodeType(
            "group", "Dynamics Group", "Group",
            "Simulates objects as one type. Values that differ per object split it into several groups.",
            props=(Prop("object_type", "SHELL", GROUP_TYPES),),
            inputs=(
                Socket("name", "STRING", ""), Socket("objects", "OBJECTS"), Socket("material", "MATERIAL"),
                Socket("settings", "SETTING", multi=True), Socket("pins", "PIN", multi=True),
                Socket("color", "VECTOR", optional=True, minimum=0.0, maximum=1.0, subtype="COLOR",
                       description="Overlay color in the viewport."),
                Socket("alpha", "FLOAT", optional=True, minimum=0.0, maximum=1.0),
                Socket("show_color", "BOOL", optional=True),
                Socket("pin_size", "FLOAT", optional=True, minimum=4.0, maximum=32.0,
                       description="Size of the pin overlay circles."),
                Socket("collision_windows", "BOOL", optional=True,
                       description="Limit contact to the collision windows. On by itself once a window is wired in."),
            ),
            outputs=(Socket("group", "GROUP"),),
        ),
        # [feature] node:material
        NodeType("material", "Material", "Group",
                 "Material and contact settings. A value may vary by object, by frame or by vertex.",
                 props=(Prop("object_type", "SHELL", GROUP_TYPES),
                        Prop("map_samples", 16, description="Weight maps written over time for a value that varies by "
                             "both vertex and frame.")),
                 inputs=_material_inputs, outputs=(Socket("material", "MATERIAL"),), width=260),
        # [feature] node:material_preset
        NodeType("material_preset", "Material Preset", "Group", "A bundled material preset.",
                 inputs=(Socket("preset", "STRING", ""),), outputs=(Socket("material", "MATERIAL"),)),
        # [feature] node:weight_map
        NodeType("weight_map", "Weight Map", "Group",
                 "A material map of weights the meshes hold, as the panel's Material Maps make one, with "
                 "later samples.",
                 inputs=lambda facts, props: [Socket("material", "MATERIAL")] + tool_sockets(
                     facts, "add_material_map", skip=("group_uuid", "enabled")) + [
                         Socket("samples", "STRING", "",
                                description="Later weights of a SHELL map, as [frame, name] or "
                                "[frame, name, source type] rows, such as [[24, \"Wet\"]].")],
                 outputs=(Socket("material", "MATERIAL"),), width=280),
        # [feature] node:lock_material
        NodeType("lock_material", "Lock Material Values", "Group",
                 "Padlocks parameters, so presets and paste leave them alone.",
                 inputs=(Socket("material", "MATERIAL"),
                         Socket("parameters", "STRING", "", names=True,
                                description="Parameter names. A list, or text separated by commas.")),
                 outputs=(Socket("material", "MATERIAL"),), width=280),
        # -- Pins ----------------------------------------------------------
        # [feature] node:pin
        # [panel] none: source: a map may select the pinned vertices, where a panel names a vertex group
        NodeType(
            "pin", "Pin", "Pins",
            "Pins vertices, by vertex group or by a selection that is true at each vertex to pin.",
            props=(Prop("source", "VERTEX_GROUP", ("VERTEX_GROUP", "SELECTION")),),
            inputs=lambda facts, props: [
                WHERE,
                Socket("vertex_group", "STRING", "") if props["source"] == "VERTEX_GROUP"
                else Socket("selection", "BOOL", False, mappable="selection"),
                Socket("operations", "PIN_OP", multi=True),
                *(replace(s, picks="object") if s.name == "follow_surface" else s
                  for s in tool_sockets(facts, "set_pin_settings", skip=_PIN_IDS)),
            ],
            outputs=(Socket("pin", "PIN"),),
            width=260,
        ),
        # [feature] node:pin_operation
        NodeType("pin_operation", "Pin Operation", "Pins", "Moves, spins, scales or twists a pin.",
                 props=(Prop("op_type", "MOVE_BY", tuple(_OP_PREFIX)),),
                 inputs=_op_inputs("add_pin_operation", _PIN_IDS), outputs=(Socket("operation", "PIN_OP"),),
                 width=250),
        # -- Object settings -----------------------------------------------
        # [feature] node:velocity
        _setting("velocity", "Velocity", "add_velocity_keyframe",
                 "Overwrites an object's velocity at a frame."),
        # [feature] node:static_operation
        NodeType("static_operation", "Static Operation", "Object Settings", "Moves, spins or scales a static collider.",
                 props=(Prop("op_type", "MOVE_BY", ("MOVE_BY", "SPIN", "SCALE")),),
                 inputs=lambda f, p: [WHERE, *_op_inputs("add_static_op", _GROUP_IDS)(f, p)],
                 outputs=(Socket("setting", "SETTING"),)),
        # [feature] node:collision_window
        NodeType("collision_window", "Collision Window", "Object Settings", "Frames during which the object collides.",
                 inputs=_window_inputs, outputs=(Socket("setting", "SETTING"),)),
        # [feature] node:object_locks
        _setting("object_locks", "Object Locks", "set_object_locks", "Restricts translation and rotation."),
        # [feature] node:hinge
        NodeType("hinge", "Rigid Hinge", "Object Settings", "Hinges a PDRD body about one principal axis.",
                 inputs=_hinge_inputs, outputs=(Socket("setting", "SETTING"),)),
        # [feature] node:tetrahedralizer
        _setting("tetrahedralizer", "Tetrahedralizer", "set_object_tet_settings",
                 "How a SOLID object is filled with tetrahedra.", skip=(*_GROUP_IDS, "clear_overrides")),
        # [feature] node:rest_shape
        _setting("rest_shape", "Rest Shape", "set_rest_shape_source", "Where the rest shape comes from."),
        # [feature] node:grainline
        _setting("grainline", "Grainline", "set_grain_angle",
                 "Which way the warp threads of a SHELL piece run on its UV map."),
        # [feature] node:turn_edge
        _setting("turn_edge", "Turned Edge", "turn_edge",
                 "Cut edges of a SHELL piece turned back, as a hem. Runs left out takes every cut edge no seam joins.",
                 skip=("object_name",)),
        # [feature] node:fold_lines
        # [panel] none: runs: the panels fold the edges selected in Edit Mode
        _setting("fold_lines", "Fold Lines", "set_fold_lines",
                 "Edges inside a SHELL piece that rest folded. Several nodes add up.", skip=(*_GROUP_IDS, "replace")),
        # [feature] node:stitch_line
        NodeType("stitch_line", "Stitch Line", "Object Settings",
                 "A line of thread on a SHELL piece, along points, a curve or edges. Edges are made to follow it.",
                 inputs=lambda facts, props: [WHERE] + [
                     replace(s, picks="object") if s.name == "curve_name" else s
                     for s in tool_sockets(facts, "add_stitch_line", skip=_GROUP_IDS)],
                 outputs=(Socket("setting", "SETTING"),)),
        # [feature] node:rest_angle_map
        NodeType("rest_angle_map", "Rest Angle Map", "Object Settings",
                 "Lets a SHELL piece start wrinkled. Several nodes add up; the strength may change with time.",
                 props=(Prop("source_type", "RANDOM", ("RANDOM", "VERTEX_GROUP", "EDGE_ATTRIBUTE")),),
                 inputs=lambda facts, props: [WHERE] + [
                     replace(s, animatable=s.name == "strength")
                     for s in tool_sockets(facts, "add_rest_angle_map", skip=(
                         *_GROUP_IDS, "source_type", "strength_keys", *_UNREAD_BY[props["source_type"]]))],
                 outputs=(Socket("setting", "SETTING"),)),
        # [feature] node:bend_reference
        NodeType("bend_reference", "Bend Reference", "Object Settings",
                 "Rest angles taken from another object, a shape key or the shape-key mix.",
                 props=(Prop("source", "OBJECT", ("OBJECT", "SHAPE_KEY", "SHAPE_KEY_MIX")),),
                 inputs=lambda f, p: [WHERE] + ([] if p["source"] == "SHAPE_KEY_MIX" else [
                     Socket("name", "STRING", "", picks="object" if p["source"] == "OBJECT" else "")]),
                 outputs=(Socket("setting", "SETTING"),)),
        # [feature] node:include
        NodeType("include", "Include in Simulation", "Object Settings",
                 "Keeps an object in its group but out of the solve.",
                 inputs=(WHERE, Socket("included", "BOOL", False)), outputs=(Socket("setting", "SETTING"),)),
        # [feature] node:refine_in_passes
        NodeType("refine_in_passes", "Refine in Passes", "Object Settings",
                 "Whether a cloth gets more triangles between the passes of a run.",
                 inputs=(WHERE, Socket("refine_in_passes", "BOOL", False)), outputs=(Socket("setting", "SETTING"),)),
        # [feature] node:allow_intersection
        NodeType("allow_intersection", "Allow Intersection", "Object Settings",
                 "Limits an intersection allowance of the material to the objects chosen by Where.",
                 props=(Prop("allowance", "self", ("self", "inter_object", "inter_group", "existing")),),
                 inputs=(WHERE,), outputs=(Socket("setting", "SETTING"),)),
        # -- Scene ---------------------------------------------------------
        # [feature] node:scene_settings
        NodeType("scene_settings", "Scene Settings", "Scene",
                 "Solver settings of the scene. A setting left out keeps what the scene holds; "
                 "one Apply set and that is left out now goes back to what it was before.",
                 inputs=_scene_inputs, outputs=(Socket("scene", "SCENE"),), width=260),
        # [feature] node:dynamic_parameter
        NodeType("dynamic_parameter", "Dynamic Parameter", "Scene",
                 "Gravity, wind, air or step size over time, written to the add-on's keyframe list.",
                 props=(Prop("param_type", "GRAVITY",
                             ("GRAVITY", "WIND", "AIR_DENSITY", "AIR_FRICTION", "VERTEX_AIR_DAMP",
                              "STEP_SIZE")),),
                 inputs=_dyn_inputs, outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:wall
        NodeType("wall", "Invisible Wall", "Scene", "An infinite plane. Its position may vary by frame.",
                 inputs=_collider_inputs("WALL"), outputs=(Socket("scene", "SCENE"),), width=230),
        # [feature] node:sphere
        NodeType("sphere", "Invisible Sphere", "Scene", "A sphere. Its position and radius may vary by frame.",
                 inputs=_collider_inputs("SPHERE"), outputs=(Socket("scene", "SCENE"),), width=230),
        # [feature] node:merge
        NodeType("merge", "Merge Objects", "Scene", "Stitches each object of A to each object of B.",
                 inputs=lambda f, p: [Socket("a", "OBJECTS"), Socket("b", "OBJECTS"),
                                      Socket("snap", "BOOL", True, description=_SNAP),
                                      *tool_sockets(f, "set_merge_pair_properties", skip=("object_a", "object_b"))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:seam
        # [panel] none: vertices_a: the panels pick the run by clicking or selecting edges
        # [panel] none: vertices_b: the panels pick the run by clicking or selecting edges
        # [panel] none: weld_when_closed: the row of buttons that sets welded sets it
        NodeType("seam", "Sew Seam", "Scene",
                 "Sews a run of edges of A to a run of edges of B, edge by edge. Both are SHELL.",
                 inputs=lambda f, p: [Socket("a", "OBJECTS"), Socket("b", "OBJECTS"),
                                      # weld and stitch_stiffness are the pair's, set by Merge Objects.
                                      *tool_sockets(f, "sew_seam", skip=("object_a", "object_b",
                                                                         "weld", "stitch_stiffness"))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:tack
        # [panel] none: vertex_a: the panels pick the spot by a click
        # [panel] none: name: the list of tacks takes a name by a double-click
        # [panel] none: vertex_b: the panels pick the spot by a click
        NodeType("tack", "Tack", "Scene",
                 "Holds A and B together at one spot, as a button does. Both are SHELL and already meet there.",
                 inputs=lambda f, p: [Socket("a", "OBJECTS"), Socket("b", "OBJECTS"),
                                      *tool_sockets(f, "tack", skip=("object_a", "object_b"))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:trim
        # [panel] none: the panel's Simulate button makes the sewing this puts back
        # [panel] none: points: the Simulate button chooses them
        # [panel] none: also: the Simulate button holds one piece
        # [panel] none: stiffness: the panel has no control for a trimming's stitches
        # [panel] none: gap: the panel has no control for a trimming's gap
        # [panel] none: grams: the panel takes the default weight
        # [panel] none: material: the panel takes the default weight
        # [panel] none: fastened: what turning Simulate off reads
        NodeType("trim", "Sewn Trimming", "Scene",
                 "Sews a simulated trimming, A, to the cloth B at the points it was sewn at.",
                 inputs=lambda f, p: [Socket("a", "OBJECTS"), Socket("b", "OBJECTS"),
                                      *tool_sockets(f, "sew_trimming", skip=("object_name", "piece"))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:topstitch
        # [panel] none: seam: the panels pick the edges of a seam
        # [panel] none: path: the panels take the ends from the selected vertices
        # [panel] none: name: the panels draw a new one or make the selected one again
        # [panel] none: material: the thread's material is set on the object
        # [panel] none: inside: the panels take the side the view shows
        # [panel] none: lift: the panels change it on the fastened object
        NodeType("topstitch", "Topstitch", "Scene",
                 "A row of stitches drawn on a piece, along one of a seam, vertex runs, a path or a stitch line. "
                 "It is never simulated.",
                 inputs=lambda f, p: [Socket("objects", "OBJECTS"), *tool_sockets(f, "topstitch", skip=("piece", "remove"))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:bar_tack
        # [panel] none: name: the panels draw a new one or make the selected one again
        # [panel] none: a: the panels take the ends from the selected vertices
        # [panel] none: b: the panels take the ends from the selected vertices
        # [panel] none: material: the thread's material is set on the object
        # [panel] none: inside: the panels take the side the view shows
        # [panel] none: lift: the panels change it on the fastened object
        NodeType("bar_tack", "Bar Tack", "Scene", "A short dense zigzag from A to B on a piece's flat pattern.",
                 inputs=lambda f, p: [Socket("objects", "OBJECTS"), *tool_sockets(f, "bar_tack", skip=("piece",))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:buttonhole
        # [panel] none: name: the panels draw a new one or make the selected one again
        # [panel] none: a: the panels take the ends from the selected vertices
        # [panel] none: b: the panels take the ends from the selected vertices
        # [panel] none: material: the thread's material is set on the object
        # [panel] none: inside: the panels take the side the view shows
        # [panel] none: lift: the panels change it on the fastened object
        NodeType("buttonhole", "Buttonhole", "Scene", "A worked buttonhole from A, where the button sits, to B.",
                 inputs=lambda f, p: [Socket("objects", "OBJECTS"), *tool_sockets(f, "buttonhole", skip=("piece",))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:fasten
        # [panel] none: grams: the panel takes the default
        # [panel] none: points: the panel takes the default
        # [panel] none: also: the panel takes the default
        # [panel] none: stiffness: the panel takes the default
        # [panel] none: gap: the panel takes the default
        NodeType("fasten", "Fasten Trimming", "Scene",
                 "Fastens a trimming, A, such as a button, to a place on the cloth B.",
                 inputs=lambda f, p: [Socket("a", "OBJECTS"), Socket("b", "OBJECTS"),
                                      *tool_sockets(f, "fasten", skip=("object_name", "piece"))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:hold_edge
        # [panel] none: body_name: the button takes the nearest body
        NodeType("hold_edge", "Hold Edge", "Scene",
                 "Holds an edge of a SHELL piece on a body, as a waistband. Body Name left out takes the nearest.",
                 inputs=lambda f, p: [Socket("objects", "OBJECTS"),
                                      *(replace(s, picks="object") if s.name == "body_name" else s
                                        for s in tool_sockets(f, "hold_edge", skip=("object_name",)))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:finished_view
        # [panel] none: objects: the button takes the selected pieces
        NodeType("finished_view", "Finished View", "Scene",
                 "The pieces shown as one finished garment. Objects left empty takes every sewn piece.",
                 inputs=lambda f, p: [Socket("objects", "OBJECTS"),
                                      *tool_sockets(f, "add_finished_view", skip=("objects",))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:checkpoints
        NodeType("checkpoints", "Save Checkpoints", "Scene", "Frames at which a resumable state is saved.",
                 inputs=(Socket("frames", "STRING", "", description="Frames and ranges, such as 30, 60-120:10."),),
                 outputs=(Socket("scene", "SCENE"),), width=230),
        # [feature] node:fluid_sim
        NodeType("fluid_sim", "Fluid Simulator", "Scene",
                 "Air. A material that names it in its Fluid Simulator input lets its objects "
                 "push the air and be pushed by it.",
                 inputs=lambda f, p: [Socket("name", "STRING", "Fluid", description="Its name, which the materials pick it by."),
                                      *tool_sockets(f, "set_fluid_sim", skip=("name", "new_name")),
                                      Socket("emitters", "EMITTER", multi=True)],
                 outputs=(Socket("scene", "SCENE"),), width=230),
        # [feature] node:fluid_emitter
        NodeType("fluid_emitter", "Air Emitter", "Scene",
                 "Closed meshes that blow air into a Fluid Simulator. They belong to no group.",
                 inputs=lambda f, p: [Socket("objects", "OBJECTS"),
                                      *tool_sockets(f, "set_fluid_emitter", skip=("fluid_sim", "object_name"))],
                 outputs=(Socket("emitter", "EMITTER"),), width=230),
        # [feature] node:force_field
        # [panel] none: script_source: the text of the script, which the panels leave to the Text Editor
        NodeType("force_field", "Force Fields", "Scene", "Which force fields and script act on the solve.",
                 inputs=lambda f, p: [
                     replace(s, picks={"collection": "collection", "script_text": "text"}.get(s.name, ""))
                     for s in tool_sockets(f, "set_force_field_settings", skip=("new_script",))],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:force_field_target
        NodeType("force_field_target", "Force Field Target", "Scene",
                 "Limits one force field, or the script, to the groups wired in.",
                 inputs=(Socket("source", "STRING", "SCRIPT", picks="field",
                                description="A force field object, or SCRIPT."),
                         Socket("groups", "GROUP", multi=True)),
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:visualization
        NodeType("visualization", "Visualization", "Scene", "What the viewport overlay draws.",
                 inputs=lambda f, p: tool_sockets(f, "set_visualization_settings"),
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:flow_view
        NodeType("flow_view", "Flow View", "Scene", "How the viewport draws the air of the Fluid Simulator.",
                 inputs=lambda f, p: [replace(s, picks="object") if s.name == "tracer_object" else s
                                      for s in tool_sockets(f, "set_flow_view_settings")],
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:connection
        NodeType("connection", "Connection", "Scene", "How to reach the solver host.",
                 inputs=_connection_inputs, outputs=(Socket("scene", "SCENE"),)),
        # -- Forces --------------------------------------------------------
        # [feature] node:force_script
        NodeType("force_script", "Force Script", "Force",
                 "Pushes the simulated vertices. The graph becomes a force field script, which the solver runs at every "
                 "vertex. Several of them add up.",
                 inputs=(Socket("acceleration", "VECTOR", (0.0, 0.0, 0.0), description="In m/s^2, along Blender's axes."),),
                 outputs=(Socket("scene", "SCENE"),)),
        # [feature] node:field_position
        NodeType("field_position", "Field Position", "Force",
                 "The point a force acts at: each vertex's world position as the solve goes.",
                 outputs=(Socket("position", "VECTOR"),), reads=(FIELD,)),
        # [feature] node:field_time
        NodeType("field_time", "Field Time", "Force", "Simulated seconds since the start, for a force.",
                 outputs=(Socket("seconds", "FLOAT"),), reads=(FIELD,)),
        # [feature] node:field_noise
        NodeType("field_noise", "Field Noise", "Force", "Smooth random numbers from about -1 to 1, for a force.",
                 inputs=_FIELD_NOISE, outputs=(Socket("value", "FLOAT"),), reads=(FIELD,)),
        # [feature] node:field_curl_noise
        NodeType("field_curl_noise", "Field Curl Noise", "Force", "Smooth random swirls, for a force.",
                 inputs=_FIELD_NOISE, outputs=(Socket("vector", "VECTOR"),), reads=(FIELD,)),
        # -- Values --------------------------------------------------------
        # [feature] node:integer
        # [feature] node:float
        _value("float", "FLOAT", "Number"), _value("integer", "INT", "Integer"),
        # [feature] node:vector
        # [feature] node:boolean
        _value("boolean", "BOOL", "Boolean"), _value("vector", "VECTOR", "Vector"),
        # [feature] node:text
        _value("text", "STRING", "Text"),
        # [feature] node:object_info
        NodeType("object_info", "Object Info", "Input", "The object being evaluated.",
                 outputs=(Socket("name", "STRING"), Socket("index", "INT"), Socket("count", "INT"),
                          Socket("location", "VECTOR"), Socket("dimensions", "VECTOR"),
                          Socket("vertex_count", "INT")), reads=(OBJECT,)),
        # [feature] node:object_property
        NodeType("object_property", "Object Property", "Input", "A custom property of the object being evaluated.",
                 props=(Prop("kind", "FLOAT", ("FLOAT", "INT", "BOOL", "VECTOR", "STRING")),),
                 inputs=lambda f, p: [Socket("name", "STRING", ""), Socket("missing", p["kind"], _ZERO[p["kind"]])],
                 outputs=_typed_output("value"), reads=(OBJECT,)),
        # [feature] node:vertex_info
        NodeType("vertex_info", "Vertex Info", "Maps", "The vertex being evaluated, in world space.",
                 outputs=(Socket("position", "VECTOR"), Socket("normal", "VECTOR"), Socket("index", "INT"),
                          Socket("count", "INT"), Socket("bounds", "VECTOR", description="Position from 0 to 1 in the object's bounding box.")),
                 reads=(OBJECT, VERTEX)),
        # [feature] node:vertex_attribute
        NodeType("vertex_attribute", "Vertex Group / Attribute", "Maps", "A vertex group's weight or a float attribute.",
                 inputs=(Socket("name", "STRING", ""), Socket("missing", "FLOAT", 0.0)),
                 outputs=(Socket("value", "FLOAT"),), reads=(OBJECT, VERTEX)),
        # [feature] node:image_texture
        NodeType("image_texture", "Image Texture", "Maps",
                 "An image's value at each vertex, read over a UV map. Numbers are as the image stores them, from 0 to 1.",
                 props=(Prop("channel", "BRIGHTNESS", ("BRIGHTNESS", "RED", "GREEN", "BLUE", "ALPHA")),
                        Prop("outside", "REPEAT", ("REPEAT", "EXTEND"), "What a UV outside the image reads.")),
                 inputs=(Socket("image", "STRING", "", picks="image", description="Name of an image of this file."),
                         Socket("uv_map", "STRING", "", "UV Map", description="UV map name. Empty for the active one.")),
                 outputs=(Socket("value", "FLOAT"),), reads=(OBJECT, VERTEX), width=220),
        # [feature] node:uv
        NodeType("uv", "UV", "Maps", "The UV of each vertex. At a seam it is that of one side.",
                 inputs=(Socket("uv_map", "STRING", "", "UV Map", description="UV map name. Empty for the active one."),),
                 outputs=(Socket("u", "FLOAT"), Socket("v", "FLOAT")), reads=(OBJECT, VERTEX), width=220),
        # [feature] node:distance
        NodeType("distance", "Distance to Object", "Maps",
                 "Meters from each vertex to another object, both posed as at the starting frame.",
                 props=(Prop("to", "SURFACE", ("SURFACE", "ORIGIN")),),
                 inputs=(Socket("object", "STRING", "", picks="object", description="Object name."),),
                 outputs=(Socket("distance", "FLOAT"),), reads=(OBJECT, VERTEX)),
        # [feature] node:open_edge_distance
        NodeType("open_edge_distance", "Distance to Open Edge", "Maps",
                 "Meters from each vertex to the nearest vertex on the mesh's open edge.",
                 outputs=(Socket("distance", "FLOAT"),), reads=(OBJECT, VERTEX)),
        # [feature] node:object_transform
        # [panel] none: reads a named object for a value or a force, which the panels have no place to wire
        NodeType("object_transform", "Object Transform", "Input",
                 "Where a named object is and where its axes point, at the current frame, read when the graph is applied.",
                 inputs=(Socket("object", "STRING", "", description="Object name.", picks="object"),),
                 outputs=(Socket("location", "VECTOR"), Socket("x_axis", "VECTOR"), Socket("y_axis", "VECTOR"),
                          Socket("z_axis", "VECTOR"))),
        # [feature] node:time
        NodeType("time", "Time", "Input", "The frame being evaluated, and the seconds since the start.",
                 outputs=(Socket("frame", "FLOAT"), Socket("seconds", "FLOAT"), Socket("progress", "FLOAT")),
                 reads=(FRAME,)),
        # [feature] node:scene_info
        NodeType("scene_info", "Scene Info", "Input", "The simulation's frame range and rate.",
                 outputs=(Socket("frame_start", "INT"), Socket("frame_count", "INT"), Socket("fps", "FLOAT"))),
        # [feature] node:keyframes
        NodeType("keyframes", "Keyframes", "Input", "A value keyed by frame.",
                 props=(Prop("kind", "FLOAT", ("FLOAT", "VECTOR")),
                        Prop("interpolation", "LINEAR", ("LINEAR", "SMOOTH", "HOLD"))),
                 inputs=lambda f, p: [Socket(
                     "keys", "STRING", "1: 0, 60: 1" if p["kind"] == "FLOAT" else "1: 0 0 0, 60: 0 0 1",
                     description="Frame and value pairs, such as 1: 0, 60: 1. A vector is three numbers, as in 60: 0 0 1.")],
                 outputs=_typed_output("value"), reads=(FRAME,)),
        # -- Math ----------------------------------------------------------
        # [feature] node:math
        NodeType("math", "Math", "Math", "Arithmetic on numbers.",
                 props=(Prop("operation", "ADD", _BINARY + _UNARY),),
                 inputs=_math_inputs, outputs=(Socket("value", "FLOAT"),)),
        # [feature] node:vector_math
        NodeType("vector_math", "Vector Math", "Math", "Arithmetic on vectors.",
                 props=(Prop("operation", "ADD", _VECTOR_OPS),),
                 inputs=_vector_math_inputs, outputs=_vector_math_outputs),
        # [feature] node:expression
        NodeType("expression", "Expression", "Math",
                 "A formula. It may use frame, seconds, x, y, z, u, v, w (position in the bounding box), "
                 "nx, ny, nz, i (vertex), index and count (object), pi, tau and e. Any other name it reads becomes an input.",
                 props=(Prop("expression", "0", description="Python arithmetic with sin, cos, tan, sqrt, exp, log, abs, "
                             "floor, ceil, min, max, clamp, lerp, smoothstep, where, noise, rand."),
                        Prop("variables", "", description="Inputs that take the place of a built-in name, such as x. "
                             "Separated by commas. Other names need no listing.")),
                 inputs=_expression_inputs, outputs=(Socket("value", "FLOAT"),), width=340),
        # [feature] node:combine_xyz
        NodeType("combine_xyz", "Combine XYZ", "Math", "A vector from three numbers.",
                 inputs=tuple(Socket(c, "FLOAT", 0.0) for c in "xyz"), outputs=(Socket("vector", "VECTOR"),)),
        # [feature] node:separate_xyz
        NodeType("separate_xyz", "Separate XYZ", "Math", "The three numbers of a vector.",
                 inputs=(Socket("vector", "VECTOR", (0.0, 0.0, 0.0)),),
                 outputs=tuple(Socket(c, "FLOAT") for c in "xyz")),
        # [feature] node:map_range
        NodeType("map_range", "Map Range", "Math", "Maps a number from one range to another.",
                 props=(Prop("interpolation", "LINEAR", ("LINEAR", "SMOOTH")), Prop("clamp", True)),
                 inputs=(Socket("value", "FLOAT", 0.0), Socket("from_min", "FLOAT", 0.0), Socket("from_max", "FLOAT", 1.0),
                         Socket("to_min", "FLOAT", 0.0), Socket("to_max", "FLOAT", 1.0)),
                 outputs=(Socket("value", "FLOAT"),)),
        # [feature] node:compare
        NodeType("compare", "Compare", "Math", "Compares two numbers.",
                 props=(Prop("operation", "GREATER", _COMPARE),),
                 inputs=(Socket("a", "FLOAT", 0.0), Socket("b", "FLOAT", 0.0)), outputs=(Socket("result", "BOOL"),)),
        # [feature] node:match_text
        NodeType("match_text", "Match Text", "Math", "Whether a text matches one of the patterns, such as Shirt*, Pants.",
                 inputs=(Socket("text", "STRING", ""), Socket("pattern", "STRING", "*")), outputs=(Socket("result", "BOOL"),)),
        # [feature] node:boolean_math
        NodeType("boolean_math", "Boolean Math", "Math", "Combines two booleans.",
                 props=(Prop("operation", "AND", ("AND", "OR", "XOR", "NOT")),),
                 inputs=lambda f, p: [Socket("a", "BOOL", False)] + ([] if p["operation"] == "NOT" else [Socket("b", "BOOL", False)]),
                 outputs=(Socket("result", "BOOL"),)),
        # [feature] node:switch
        NodeType("switch", "Switch", "Math", "Passes On while Switch is true, else Off.",
                 props=(_KIND_PROP,), inputs=_switch_inputs, outputs=_typed_output("result")),
        # [feature] node:random
        NodeType("random", "Random Value", "Math", "A repeatable random number for each object, or each vertex.",
                 props=(Prop("domain", "OBJECT", ("OBJECT", "VERTEX")),),
                 inputs=(Socket("minimum", "FLOAT", 0.0), Socket("maximum", "FLOAT", 1.0), Socket("seed", "INT", 0)),
                 outputs=(Socket("value", "FLOAT"),), reads=(OBJECT,)),
        # [feature] node:format_text
        NodeType("format_text", "Format Text", "Math", "Text with {a}, {b}, {name} and {index} filled in.",
                 inputs=(Socket("text", "STRING", "{name}"), Socket("a", "FLOAT", 0.0), Socket("b", "FLOAT", 0.0)),
                 outputs=(Socket("text", "STRING"),), reads=(OBJECT,)),
        # -- Graphs in graphs ----------------------------------------------
        # [feature] node:subgraph
        NodeType("subgraph", "Subgraph", "Graph", "Another node graph used as one node.",
                 props=(Prop("graph", ""),), inputs=_subgraph_side("inputs"), outputs=_subgraph_side("outputs"),
                 fixed=False),
        # [feature] node:graph_input
        NodeType("graph_input", "Graph Input", "Graph", "An input of this graph when it is used as a subgraph.",
                 props=(Prop("name", "Input"), _KIND_PROP), inputs=_interface_inputs, outputs=_typed_output("value")),
        # [feature] node:graph_output
        NodeType("graph_output", "Graph Output", "Graph", "An output of this graph when it is used as a subgraph.",
                 props=(Prop("name", "Output"), _KIND_PROP), inputs=_interface_inputs),
        # -- Actions -------------------------------------------------------
        # [feature] node:action
        NodeType("action", "Action", "Actions",
                 "Runs one of the add-on's tools, such as transfer_data. It runs only when you press Run Actions.",
                 props=(Prop("tool", "", description="Tool name."),),
                 inputs=_action_inputs, outputs=(Socket("then", "FLOW"),), width=240),
        # [feature] node:apply_action
        NodeType("apply_action", "Apply Graph", "Actions", "Applies this graph as a step of the actions.",
                 inputs=(FLOW_IN,), outputs=(Socket("then", "FLOW"),)),
        # [feature] node:wait_action
        NodeType("wait_action", "Wait", "Actions", "Waits for running jobs and the solver, or for some seconds.",
                 props=(Prop("until", "IDLE", ("IDLE", "RUN_FINISHED", "SECONDS")),),
                 inputs=lambda f, p: [FLOW_IN] + ([Socket("seconds", "FLOAT", 1.0, minimum=0.0)] if p["until"] == "SECONDS"
                                                  else [Socket("timeout", "FLOAT", 0.0, minimum=0.0,
                                                               description="Seconds after which the actions stop. "
                                                               "0 waits without a limit.")]),
                 outputs=(Socket("then", "FLOW"),)),
    ]


def build(facts) -> Catalog:
    catalog = Catalog(facts)
    for node_type in _types():
        catalog.types[node_type.id] = node_type
    return catalog


def categories(catalog: Catalog) -> dict:
    out: dict[str, list] = {}
    for node_type in catalog.types.values():
        out.setdefault(node_type.category, []).append(node_type)
    return out
