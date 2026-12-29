# File: weight-maps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Launch inside Blender (Scripting workspace, or
# `blender --python examples/blender/weight-maps.py`) to drape four equal
# cloths over four equal balls. They differ only in their weight maps, and
# every map comes from a node graph:
#
#   Gradient: soft on one side and stiff on the other.
#   Image:    stiff where a checker image is white.
#   Hem:      a stiff border along the open edge.
#   Near:     stiff close to the ball.
#
# Open a Contact Solver Nodes editor to see the graph, and click the eye beside
# a setting to color the cloth by its map. Transfer and Run as usual.

import json

import bpy
import numpy as np

CLOTHS = ("Gradient", "Image", "Hem", "Near")
GRAPH = "Weight maps"
IMAGE = "Weight maps checker"
BALLS = "Ball "


def _resolve_solver():
    # Look up the addon under whichever extension repo Blender installed
    # it into (`user_default` for Install-from-Disk, or the remote repo
    # id when installed from a hosted repository).
    import addon_utils
    import importlib
    name = next(
        (m.__name__ for m in addon_utils.modules()
         if m.__name__.endswith(".ppf_contact_solver")),
        None,
    )
    if name is None:
        raise ImportError(
            "ZOZO's Contact Solver addon not found; enable it in "
            "Preferences > Add-ons first."
        )
    return importlib.import_module(f"{name}.ops.api").solver


def _remove_example_data() -> None:
    """Delete what an earlier run made, by its own names, in every scene."""
    names = [*CLOTHS, *(BALLS + c for c in CLOTHS)]
    for name in names:
        if name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
        if name in bpy.data.meshes:
            bpy.data.meshes.remove(bpy.data.meshes[name])
    if GRAPH in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups[GRAPH])
    if IMAGE in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[IMAGE])


def _object(name, verts, faces, location):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _square_sheet(name, n, location):
    """A square of 1 m with a UV map, in ``n`` by ``n`` quads."""
    ticks = np.linspace(0.0, 1.0, n + 1)
    verts = [(x - 0.5, y - 0.5, 0.0) for y in ticks for x in ticks]
    faces = [(j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1, (j + 1) * (n + 1) + i)
             for j in range(n) for i in range(n)]
    obj = _object(name, verts, faces, location)
    layer = obj.data.uv_layers.new(name="UVMap")
    for loop in obj.data.loops:
        x, y, _ = verts[loop.vertex_index]
        layer.uv[loop.index].vector = (x + 0.5, y + 0.5)
    return obj


def _ball(name, radius, location):
    import bmesh

    obj = _object(name, [], [], location)
    shape = bmesh.new()
    bmesh.ops.create_icosphere(shape, subdivisions=3, radius=radius)
    shape.to_mesh(obj.data)
    shape.free()
    return obj


def _checker(squares, size=64):
    image = bpy.data.images.new(IMAGE, size, size, alpha=False)
    cell = np.arange(size) * squares // size
    white = (cell[:, None] + cell[None, :]) % 2
    pixels = np.ones((size, size, 4), np.float32)
    pixels[:, :, :3] = white[:, :, None]
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    return image


# The most a panel field or an MCP call may ask of a size-driving parameter:
# {name: (lowest, highest)}. A value outside is refused before anything is built.
LIMITS = {"n": (4, 200)}


def build(n: int = 48, soft: float = 1.0, stiff: float = 20000.0, frame_count: int = 60):
    """Weight maps from nodes.

    Four cloths that differ only in a bending map made by nodes: a gradient,
    an image, a stiff hem and the distance to the ball.
    """
    solver = _resolve_solver()
    solver.clear()
    _remove_example_data()

    for i, name in enumerate(CLOTHS):
        x, y = 1.4 * (i % 2), -1.4 * (i // 2)
        _square_sheet(name, n, (x, y, 0.5))
        _ball(BALLS + name, 0.2, (x, y, 0.25))
    _checker(4)

    def node(id, type, props=None, **values):
        return {"id": id, "type": type, "props": props or {}, "values": values}

    # The four maps. Each ends in a Map Range from soft to stiff.
    nodes = [
        node("Setup", "output"),
        node("UV", "uv"),
        node("Checker", "image_texture", image=IMAGE),
        node("Open Edge", "open_edge_distance"),
        node("To Ball", "distance", {"to": "SURFACE"}, object=BALLS + "Near"),
        node("Gradient Range", "map_range", {"interpolation": "SMOOTH"}, to_min=soft, to_max=stiff),
        node("Image Range", "map_range", to_min=soft, to_max=stiff),
        node("Hem Range", "map_range", {"interpolation": "SMOOTH"}, from_max=0.12, to_min=stiff, to_max=soft),
        node("Near Range", "map_range", {"interpolation": "SMOOTH"}, from_min=0.05, from_max=0.3,
             to_min=stiff, to_max=soft),
        node("Balls", "find_objects", pattern=BALLS + "*"),
        node("Ball Group", "group", {"object_type": "STATIC"}, name="Balls"),
        node("Scene", "scene_settings", frame_count=frame_count),
    ]
    links = [
        ("UV.u", "Gradient Range.value"), ("Checker.value", "Image Range.value"),
        ("Open Edge.distance", "Hem Range.value"), ("To Ball.distance", "Near Range.value"),
        ("Balls.objects", "Ball Group.objects"), ("Ball Group.group", "Setup.groups"),
        ("Scene.scene", "Setup.scene"),
    ]
    for name in CLOTHS:
        nodes += [node(name, "objects", names=name), node(f"{name} Cloth", "material"),
                  node(f"{name} Group", "group", name=name)]
        links += [(f"{name} Range.value", f"{name} Cloth.bend"), (f"{name}.objects", f"{name} Group.objects"),
                  (f"{name} Cloth.material", f"{name} Group.material"), (f"{name} Group.group", "Setup.groups")]
    solver.create_node_graph(name=GRAPH, graph=json.dumps({"nodes": nodes, "links": [list(k) for k in links]}))
    solver.apply_node_graph(name=GRAPH)
    return [bpy.data.objects[name] for name in CLOTHS]


if __name__ == "__main__":
    build()
