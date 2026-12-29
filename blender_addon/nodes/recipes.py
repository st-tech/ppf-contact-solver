# File: nodes/recipes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Ready-made nodes for common weight maps and forces, as data. No bpy here.
#
# The map button of an input and the Map Recipes menu add them, and so does the
# `recipe` edit of edit_node_graph. Each ends in one output, which goes into a
# diamond input of a Material node or a Pin node's Selection. A force ends in a
# Force Script node, which goes into Solver Output. A chain of actions ends in
# its last Action node, which goes into Solver Output's Actions input.

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    id: str
    label: str
    description: str
    nodes: tuple
    links: tuple
    result: str      # "node.output" to wire into the setting
    moves: bool = False  # changes with time
    force: bool = False  # a force, which goes into Solver Output
    actions: bool = False  # a chain of actions, which goes into Solver Output


def _node(id, type, props=None, /, label="", **values):
    """A node of a recipe. The *label* is what the node's header reads, where its
    type's name does not say what it is for."""
    return {"id": id, "type": type, "props": props or {}, "label": label, "values": values}


# Stand for the ends of the map, which :func:`expanded` fills in.
LOW, HIGH = "LOW", "HIGH"


def _range(low=LOW, high=HIGH, **values):
    return _node("Range", "map_range", {"interpolation": "SMOOTH"}, to_min=low, to_max=high, **values)


RECIPES = (
    # [feature] recipe:gradient
    Recipe("gradient", "Gradient by Height", "From one value at the object's bottom to another at its top.",
           (_node("Vertex", "vertex_info"), _node("Axes", "separate_xyz"), _range()),
           (("Vertex.bounds", "Axes.vector"), ("Axes.z", "Range.value")), "Range.value"),
    # [feature] recipe:painted
    Recipe("painted", "Painted Weights", "From a vertex group: one value at weight 0 and another at weight 1.",
           (_node("Weight", "vertex_attribute", name="Group"), _range()),
           (("Weight.value", "Range.value"),), "Range.value"),
    # [feature] recipe:image
    Recipe("image", "Image", "From an image over the UV map: one value at black and another at white.",
           (_node("Image", "image_texture"), _range()),
           (("Image.value", "Range.value"),), "Range.value"),
    # [feature] recipe:noise
    Recipe("noise", "Noise Patches", "Smooth random patches. Scale sets how many there are per meter.",
           (_node("Noise", "expression", {"expression": "0.5 + 0.5 * noise(x * scale, y * scale, z * scale)",
                                          "variables": "scale"}, label="Noise Patches", scale=5.0), _range()),
           (("Noise.value", "Range.value"),), "Range.value"),
    # [feature] recipe:hem
    Recipe("hem", "Hem", "One value along the open edge of the cloth and another away from it.",
           (_node("Edge", "open_edge_distance"),
            _range(HIGH, LOW, from_max=0.05)),
           (("Edge.distance", "Range.value"),), "Range.value"),
    # [feature] recipe:near
    Recipe("near", "Near an Object", "One value at another object's surface and another away from it.",
           (_node("Distance", "distance", {"to": "SURFACE"}),
            _range(HIGH, LOW, from_max=0.5)),
           (("Distance.distance", "Range.value"),), "Range.value"),
    # [feature] recipe:per_object
    Recipe("per_object", "A Map per Object", "One map for the objects a name pattern matches and another for the rest.",
           (_node("Object", "object_info"), _node("Match", "match_text", pattern="Shirt*"),
            _node("Vertex", "vertex_info"), _node("Axes", "separate_xyz"),
            _node("First", "map_range", label="Matching Objects", to_min=LOW, to_max=HIGH),
            _node("Second", "map_range", label="Other Objects", to_min=LOW, to_max=HIGH), _node("Pick", "switch")),
           (("Object.name", "Match.text"), ("Match.result", "Pick.switch"), ("Vertex.bounds", "Axes.vector"),
            ("Axes.z", "First.value"), ("Axes.x", "Second.value"), ("First.value", "Pick.on"),
            ("Second.value", "Pick.off")), "Pick.result"),
    # [feature] recipe:sweep
    Recipe("sweep", "Sweep over Time", "A band that moves across the object from the first frame to the last.",
           (_node("Time", "time"), _node("Band", "expression", {
               "expression": "exp(-((u - progress) / width) ** 2)", "variables": "progress, width"}, label="Moving Band", width=0.2),
            _range()),
           (("Time.progress", "Band.progress"), ("Band.value", "Range.value")), "Range.value", moves=True),
)


_POINT = (_node("Position", "field_position"), _node("Axes", "separate_xyz"))
_FORCE = _node("Force", "force_script")

FORCE_RECIPES = (
    # [feature] recipe:tornado
    Recipe("tornado", "Tornado", "Swirls around a vertical axis through Center, pulls in and lifts, with turbulence.",
           (_node("Position", "field_position"), _node("Center", "vector", label="Center", value=[0.0, 0.0, 0.0]),
            _node("Offset", "vector_math", {"operation": "SUBTRACT"}, label="From Center"), _node("Axes", "separate_xyz"),
            _node("Swirl", "float", label="Swirl", value=15.0), _node("Pull", "float", label="Pull", value=10.0),
            _node("Along X", "expression", {"expression": "(-y * swirl - x * pull) / sqrt(x * x + y * y + 0.01)",
                                            "variables": "x, y, swirl, pull"}, label="Push Along X"),
            _node("Along Y", "expression", {"expression": "(x * swirl - y * pull) / sqrt(x * x + y * y + 0.01)",
                                            "variables": "x, y, swirl, pull"}, label="Push Along Y"),
            _node("Lift", "float", label="Lift", value=12.0), _node("Push", "combine_xyz"),
            _node("Turbulence", "field_curl_noise", speed=1.0),
            _node("Stir", "float", label="Turbulence", value=3.0),
            _node("Amount", "vector_math", {"operation": "SCALE"}, label="Scale Turbulence"),
            _node("Sum", "vector_math", {"operation": "ADD"}), _FORCE),
           (("Position.position", "Offset.a"), ("Center.value", "Offset.b"), ("Offset.vector", "Axes.vector"),
            *((f"Axes.{c}", f"Along {to}.{c}") for to in "XY" for c in "xy"),
            *((f"{n}.value", f"Along {to}.{n.lower()}") for to in "XY" for n in ("Swirl", "Pull")),
            ("Along X.value", "Push.x"), ("Along Y.value", "Push.y"), ("Lift.value", "Push.z"),
            ("Turbulence.vector", "Amount.a"), ("Stir.value", "Amount.scale"),
            ("Push.vector", "Sum.a"), ("Amount.vector", "Sum.b"), ("Sum.vector", "Force.acceleration")),
           "Force.scene", force=True),
    # [feature] recipe:gust
    Recipe("gust", "Gust Front", "A push along X that arrives as a moving front, then flutters.",
           (*_POINT, _node("Time", "field_time"), _node("Flutter", "field_noise", label="Flutter", speed=2.0),
            _node("Front", "expression", {
                "expression": "strength * smoothstep(0, width, start + speed * seconds - x) * (1 + 0.5 * flutter)",
                "variables": "x, seconds"},
                label="Gust Front", strength=8.0, start=-2.0, speed=4.0, width=1.0),
            _node("Push", "combine_xyz"), _FORCE),
           (("Position.position", "Axes.vector"), ("Axes.x", "Front.x"), ("Time.seconds", "Front.seconds"),
            ("Flutter.value", "Front.flutter"), ("Front.value", "Push.x"), ("Push.vector", "Force.acceleration")),
           "Force.scene", force=True),
    # [feature] recipe:fan
    Recipe("fan", "Fan", "A cone of push from a point, weaker away from its axis and with distance.",
           (_node("Position", "field_position"), _node("Location", "vector", label="Location", value=[0.0, -2.0, 1.0]),
            _node("Direction", "vector", label="Direction", value=[0.0, 1.0, 0.0]),
            _node("Aim", "vector_math", {"operation": "NORMALIZE"}, label="Aim"),
            _node("Offset", "vector_math", {"operation": "SUBTRACT"}, label="From Location"),
            _node("Along", "vector_math", {"operation": "DOT"}, label="Distance Along Axis"),
            _node("Far", "vector_math", {"operation": "LENGTH"}, label="Distance"),
            _node("Cone", "expression", {
                "expression": "where(along > 0, strength * clamp(1 - along / reach) * (1 - smoothstep(0, "
                              "radius + spread * along, sqrt(max(0, far * far - along * along)))), 0)",
                "variables": "along, far, strength, reach, radius, spread"},
                label="Cone", strength=15.0, reach=5.0, radius=0.3, spread=0.3),
            _node("Push", "vector_math", {"operation": "SCALE"}, label="Push"), _FORCE),
           (("Position.position", "Offset.a"), ("Location.value", "Offset.b"), ("Direction.value", "Aim.a"),
            ("Offset.vector", "Along.a"), ("Aim.vector", "Along.b"), ("Offset.vector", "Far.a"),
            ("Along.value", "Cone.along"), ("Far.value", "Cone.far"), ("Aim.vector", "Push.a"),
            ("Cone.value", "Push.scale"), ("Push.vector", "Force.acceleration")),
           "Force.scene", force=True),
)

ACTION_RECIPES = (
    # [feature] recipe:transfer_run_fetch
    Recipe("transfer_run_fetch", "Transfer, Run, Fetch", "Sends the scene, runs the simulation and fetches the result.",
           (_node("Transfer", "action", {"tool": "transfer_data"}), _node("Run", "action", {"tool": "run_simulation"}),
            _node("Fetch", "action", {"tool": "fetch_animation"})),
           (("Transfer.then", "Run.after"), ("Run.then", "Fetch.after")), "Fetch.then", actions=True),
)

ALL_RECIPES = (*RECIPES, *FORCE_RECIPES, *ACTION_RECIPES)


def named(recipe_id: str) -> Recipe | None:
    return next((r for r in ALL_RECIPES if r.id == recipe_id), None)


def expanded(recipe: Recipe, taken, low: float, high: float, choose: bool = False) -> tuple:
    """``(nodes, links, result)`` of *recipe* from *low* to *high*, with ids no
    node of *taken* has. With *choose* it ends in a yes or no, true in the upper half."""
    rows, links, result = list(recipe.nodes), list(recipe.links), recipe.result
    if choose:
        rows.append(_node("Above", "compare", {"operation": "GREATER"}, b=0.5 * (low + high)))
        links.append((result, "Above.a"))
        result = "Above.result"
    taken, ids = set(taken), {}
    for row in rows:
        name, count = row["id"], 1
        while name in taken:
            count += 1
            name = f"{row['id']} {count}"
        taken.add(name)
        ids[row["id"]] = name

    def end(text):
        node, _, socket = text.partition(".")
        return f"{ids[node]}.{socket}"

    def held(value):
        return low if value == LOW else high if value == HIGH else value

    nodes = [{**row, "id": ids[row["id"]], "props": dict(row["props"]),
              "values": {k: held(v) for k, v in row["values"].items()}} for row in rows]
    return nodes, [(end(a), end(b)) for a, b in links], end(result)


def span(socket, value) -> tuple:
    """The ends a recipe starts from on *socket*, which holds *value*: that
    value, and ten times it, inside the limits the input has."""
    if socket.kind == "BOOL":
        return 0.0, 1.0
    low = float(socket.starting if value is None else value) if socket.kind in ("FLOAT", "INT") else 1.0
    high = 10.0 * low if low > 0 else low + 1.0
    if socket.maximum is not None and high > socket.maximum:
        high = float(socket.maximum)
        if low >= high:
            low = 0.1 * high if socket.minimum is None else max(float(socket.minimum), 0.1 * high)
    return low, high
