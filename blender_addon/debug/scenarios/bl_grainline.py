# File: scenarios/bl_grainline.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Grain (core/grain.py) and the thread factors of a woven shell.
#
#   A. tool_sets_and_reports: set_grain_angle stores the angle, the group
#      listing reports it in degrees.
#   B. bad_grain_refused: past 180 degrees, a SOLID group and an object without
#      a UV map are refused, and store nothing; Transfer refuses the last too.
#   C. map_is_turned: at 90 degrees the sent map has V along its X, and a
#      mirrored map sends the same threads as the plain one.
#   D. factors_are_sent: a Shear Ratio of 0.05 at Poisson's ratio 0.4 is sent as
#      the factor 0.0125, a plain group sends 1, and ARAP is refused.
#   E. bending_follows_the_grain: strips held at one end, stiff along the warp.
#      At grain 0 (warp along the strip) the tip sags least, at 90 most, and a
#      stiff weft at 90 sags like a stiff warp at 0.
#   F. bias_gives_most: strips hung by the top edge with Woven Shear on. The
#      one at 45 degrees gets longer than those at 0 and 90.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The solve is real: the emulator has no elasticity.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

FRAME_COUNT = 150
NX, NY, STEP = 5, 21, 0.02


def strip(name, x, upright, mirrored=False, unwrapped=True):
    # Column i, row k; row 0 is held. U runs along the strip.
    at = (lambda i, k: (x + i * STEP, 0.0, -k * STEP)) if upright else (lambda i, k: (x + i * STEP, k * STEP, 0.0))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([at(i, k) for k in range(NY) for i in range(NX)], [],
                     [(k * NX + i, k * NX + i + 1, (k + 1) * NX + i + 1, (k + 1) * NX + i)
                      for k in range(NY - 1) for i in range(NX - 1)])
    if unwrapped:
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            k, i = divmod(loop.vertex_index, NX)
            layer.uv[loop.index].vector = (k * STEP, (i if mirrored else -i) * STEP)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.vertex_groups.new(name="Held").add(list(range(2 * NX)), 1.0, "REPLACE")
    return obj


def refusal(call):
    try:
        call()
    except Exception as exc:
        return str(exc)
    return ""


try:
    dh = DriverHelpers(pkg, result)
    uuid_of = __import__(pkg + ".core.uuid_registry", fromlist=["x"]).get_or_create_object_uuid
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    tools = __import__(pkg + ".mcp.handlers.object_ops", fromlist=["x"]).set_grain_angle
    listing = __import__(pkg + ".mcp.handlers.group", fromlist=["x"]).get_group_objects
    set_grain = getattr(tools, "__wrapped__", tools)
    listed = getattr(listing, "__wrapped__", listing)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    dh.save_blend(PROBE_DIR, "grainline.blend")
    root = dh.configure_state(project_name="grainline", frame_count=FRAME_COUNT)
    root.state.gravity_3d = (0.0, 0.0, -9.8)
    solver = dh.api.solver

    def shell(name, objs, **values):
        group = solver.create_group(name, "SHELL")
        group.param.enable_strain_limit = False
        for key, value in values.items():
            setattr(group.param, key, value)
        for obj in objs:
            group.add(obj.name)
            group.create_pin(obj.name, "Held")
        return group

    grains = {"Along": 0.0, "Across": 90.0, "Bias": 45.0}
    beams = {n: strip("Beam " + n, 0.3 * k, False) for k, n in enumerate(grains)}
    swap = strip("Beam Swap", 0.9, False)
    hung = {n: strip("Hung " + n, 0.3 * k, True, mirrored=n == "Along") for k, n in enumerate(grains)}
    for obj in hung.values():
        obj.location.y = 2.0
    stiff = dict(shell_density=0.2, shell_young_modulus=5000.0, bend=1000.0, bending_damping=0.1)
    warp = shell("Stiff Warp", beams.values(), bend_warp=50000.0, **stiff)
    weft = shell("Stiff Weft", [swap], bend_weft=50000.0, **stiff)
    woven = shell("Woven", hung.values(), shell_density=1.0, shell_young_modulus=400.0,
                  shell_poisson_ratio=0.4, enable_shear_ratio=True, shear_ratio=0.05)

    def stored(group, name):
        return next(o for o in listed(group_uuid=group.uuid)["objects"] if o["name"] == name)["grain_angle"]

    # ----- B first: what is refused stores nothing ----------------
    bare = strip("Bare", 5.0, False, unwrapped=False)
    plain = solver.create_group("Plain", "SHELL")
    plain.add(bare.name)
    block = strip("Block", 6.0, False)
    solid = solver.create_group("Blocks", "SOLID")
    solid.add(block.name)
    said = {"range": refusal(lambda: set_grain(warp.uuid, beams["Along"].name, 181.0)),
            "solid": refusal(lambda: set_grain(solid.uuid, block.name, 10.0)),
            "bare": refusal(lambda: set_grain(plain.uuid, bare.name, 10.0))}
    kept = stored(warp, beams["Along"].name) == 0.0 and stored(plain, bare.name) == 0.0
    solid.delete()
    raw = lambda name: next(g for g in dh.groups.iterate_active_object_groups(scene) if g.name == name)
    raw("Plain").assigned_objects[0].grain_angle = 0.5
    said["transfer"] = refusal(lambda: encoder.prepare_upload(bpy.context))
    plain.delete()
    dh.record("B_bad_grain_refused",
              kept and "180" in said["range"] and "SHELL" in said["solid"] and "no UV map" in said["bare"]
              and bare.name in said["transfer"], {"said": said})

    # ----- A ------------------------------------------------------
    for n, angle in grains.items():
        set_grain(warp.uuid, beams[n].name, angle)
        set_grain(woven.uuid, hung[n].name, angle)
    set_grain(weft.uuid, swap.name, 90.0)
    seen = {n: stored(warp, beams[n].name) for n in grains}
    dh.record("A_tool_sets_and_reports", all(abs(seen[n] - grains[n]) < 1e-3 for n in grains), seen)

    # ----- C, D: what is sent -------------------------------------
    def sent():
        data, param = encoder.prepare_upload(bpy.context)[:2]
        groups = DriverHelpers.decode_addon_blob(data)
        objects = {o["uuid"]: o for g in groups if isinstance(g, dict) for o in g.get("object", [])}
        return objects, DriverHelpers.decode_addon_blob(param)["group"]

    objects, params = sent()

    def threads(obj):
        # Direction in space of the warp on each face, from the map as sent.
        entry = objects[uuid_of(obj)]
        tri = np.asarray(entry["face"]).reshape(-1, 3)
        uv = np.asarray(entry["uv"], dtype=float).reshape(-1, 3, 2)
        at = np.array([v.co for v in obj.data.vertices])[tri]
        spread = lambda a: np.stack([a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]], axis=-1)
        return (spread(at) @ np.linalg.inv(spread(uv)))[:, :, 0]

    ways = {n: threads(beams[n]) for n in grains}
    along, across = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    down = threads(hung["Along"])
    dh.record("C_map_is_turned",
              np.allclose(ways["Along"], along, atol=1e-4) and np.allclose(np.abs(ways["Across"]), across, atol=1e-4)
              and np.allclose(np.abs(ways["Bias"] @ (along + across)), 2 ** 0.5, atol=1e-3)
              | np.allclose(np.abs(ways["Bias"] @ (along - across)), 2 ** 0.5, atol=1e-3)
              and np.allclose(np.abs(down), (0.0, 0.0, 1.0), atol=1e-4),
              {**{n: w[0].tolist() for n, w in ways.items()}, "mirrored": down[0].tolist()})

    keys = ("warp-scale", "weft-scale", "shear-scale")

    def factors(objs):
        values = next(p for p, _names, uuids in params if uuid_of(objs[0]) in uuids)
        return {k: round(float(values[k]), 6) for k in keys}

    of_woven, of_plain = factors(list(hung.values())), factors(list(beams.values()))
    raw("Woven").shell_model = "ARAP"
    under_arap = refusal(sent)
    raw("Woven").shell_model = "BARAFF_WITKIN"
    dh.record("D_factors_are_sent",
              of_woven == {"warp-scale": 1.0, "weft-scale": 1.0, "shear-scale": 0.0125}
              and set(of_plain.values()) == {1.0} and "Woven" in under_arap,
              {"woven": of_woven, "plain": of_plain, "arap": under_arap})

    # ----- E, F: one real solve -----------------------------------
    data_bytes, param_bytes, _d, _h = encoder.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "grainline:build", timeout=120.0)
    dh.run_and_wait(timeout=240.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    def tip(obj):
        # Mean height of the free end over the last frames, against its start.
        moved = dh.read_pc2(dh.find_pc2_for(obj))
        return float(moved[-15:, -NX:, 2].mean() - moved[0, -NX:, 2].mean())

    sag = {n: -tip(o) for n, o in {**beams, "Swap": swap}.items()}
    dh.record("E_bending_follows_the_grain",
              sag["Along"] < 0.9 * sag["Bias"] and sag["Bias"] < 0.97 * sag["Across"]
              and abs(sag["Swap"] - sag["Along"]) < 0.05 * sag["Along"], {"sag": sag})
    longer = {n: -tip(o) for n, o in hung.items()}
    dh.record("F_bias_gives_most",
              longer["Bias"] > 1.2 * max(longer["Along"], longer["Across"])
              and abs(longer["Along"] - longer["Across"]) < 0.1 * longer["Along"],
              {"longer": longer, "solver": dh.facade.engine.state.solver.name})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 400.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
