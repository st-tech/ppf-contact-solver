# File: scenarios/bl_encode_pins_linear.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An encode resolves each pin a fixed number of times, however many objects
# the group holds.
#
# Resolving a pin looks its object up by name, so walking every pin of a group
# for every object in it grew with the square of the object count: 500 pinned
# objects took six seconds of a Transfer. This counts the resolutions at two
# sizes rather than timing them.
#
# Subtests:
#   A. resolutions_grow_with_pins: doubling the pinned objects at most doubles
#      the resolutions of an upload, plus the fixed overhead.
#   B. every_pin_reaches_the_solver: each object's pin is in the data, with the
#      vertices its group holds.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Encodes only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    registry = __import__(pkg + ".core.uuid_registry", fromlist=["resolve_pin"])
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    mesh_mod = __import__(pkg + ".core.encoder.mesh",
                          fromlist=["_build_obj_data"])

    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "encode_pins_linear.blend")
    dh.configure_state(project_name="encode_pins_linear", frame_count=4)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    objects = []

    def add(count):
        for _ in range(count):
            i = len(objects)
            bpy.ops.mesh.primitive_grid_add(
                x_subdivisions=3, y_subdivisions=3, size=0.5,
                location=(float(i), 0.0, 0.0))
            obj = bpy.context.active_object
            obj.name = f"Patch{i:02d}"
            cloth.add(obj.name)
            obj.vertex_groups.new(name="Hold").add([0, 1 + i % 3], 1.0, "REPLACE")
            cloth.create_pin(obj.name, "Hold")
            objects.append(obj)

    calls = []
    real_resolve = registry.resolve_pin

    def counting_resolve(item):
        calls.append(1)
        return real_resolve(item)

    counts = {}
    for size in (8, 16):
        add(size - len(objects))
        registry.resolve_pin = counting_resolve
        calls.clear()
        encoder.prepare_upload(bpy.context)
        registry.resolve_pin = real_resolve
        counts[size] = len(calls)
    dh.record(
        "A_resolutions_grow_with_pins",
        0 < counts[16] <= 2 * counts[8] + 8,
        {"resolutions": counts},
    )

    tree = mesh_mod._build_obj_data(bpy.context, persist_topology_hash=False)
    shipped = {info["name"]: sorted(info.get("pin", []))
               for group in tree for info in group["object"]}
    want = {obj.name: sorted([0, 1 + i % 3]) for i, obj in enumerate(objects)}
    dh.record("B_every_pin_reaches_the_solver", shipped == want,
              {"shipped": shipped, "want": want})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
