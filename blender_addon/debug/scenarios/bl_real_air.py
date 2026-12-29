# Real Air: a light and a heavy sheet fall flat, side by side.
#
#   A. off_is_as_before: a new scene has it off, and what is sent then names no
#      drag coefficient and the density of Air Drag.
#   B. on_sends_real_units: 1.2 kg/m3, 1.2 and an Air Friction of 0.03 are sent,
#      and the keyframes of Air Drag and Air Friction are not. Off again, both and
#      their keyframes are sent as they were.
#   C. heavy_falls_faster: four times the weight falls about twice as fast, each at the
#      speed at which the air carries its weight.
#   D. off_falls_as_the_slider_says: without it the speed goes with the weight.
#   E. unused_settings_are_refused: over MCP, Air Drag, Air Friction and their
#      keyframes while it is on, and its own four fields while it is off.
#   F. panel_shows_one_of_them: Air Drag and its friction, or its own values,
#      which are folded away at first.
#   G. each_keeps_its_friction: a value set in one mode is not the other's.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
# The emulator has no air.
BACKENDS = ("real",)

_CHECKS = (
    "A_off_is_as_before",
    "B_on_sends_real_units",
    "C_heavy_falls_faster",
    "D_off_falls_as_the_slider_says",
    "E_unused_settings_are_refused",
    "F_panel_shows_one_of_them",
    "G_each_keeps_its_friction",
)

_DRIVER_BODY = r"""
import numpy as np

N, STEP, FPS, FRAMES, G = 4, 0.04, 50, 80, 9.8
WEIGHTS = {"Light": 0.2, "Heavy": 0.8}
SLIDER = 0.01


def sheet(name, x0):
    at = lambda i, k: i * (N + 1) + k
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x0 + k * STEP, i * STEP, 0.0) for i in range(N + 1) for k in range(N + 1)], [],
                     [(at(i, k), at(i, k + 1), at(i + 1, k + 1), at(i + 1, k)) for i in range(N) for k in range(N)])
    bpy.context.scene.collection.objects.link(bpy.data.objects.new(name, mesh))


def sent():
    params = dh.decode_addon_blob(dh.encode_payload()[1])
    scene_part = params["scene"]
    return {"density": round(float(scene_part["air-density"]), 5),
            "coefficient": round(float(scene_part["air-drag-coefficient"]), 5) if "air-drag-coefficient" in scene_part else None,
            "low speed": round(float(scene_part["air-drag-low-speed"]), 5) if "air-drag-low-speed" in scene_part else None,
            "friction": round(float(scene_part["air-friction"]), 5),
            "keyed": sorted(k for k in params.get("dyn_param") or {} if k.startswith("air-"))}


def falling():
    # How fast each sheet falls over the last frames, in m/s.
    dh.build_and_wait(*dh.encode_payload(), message="realair:build", timeout=120.0)
    dh.run_and_wait(timeout=600.0)
    dh.force_frame_query(expected_frames=FRAMES - 1, timeout=30.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    out = {}
    for name in WEIGHTS:
        z = dh.read_pc2(dh.find_pc2_for(bpy.data.objects[name]))[:, :, 2].mean(axis=1)
        out[name] = round(float(z[-6] - z[-1]) / 5 * FPS, 3)
    bpy.context.scene.frame_set(1)
    bpy.ops.solver.clear_animation("EXEC_DEFAULT")
    dh.settle_idle(timeout=15.0)
    return out


def close(speeds, law):
    return all(abs(speeds[name] - law(weight)) < 0.03 * law(weight) for name, weight in WEIGHTS.items())


def linear(weight):
    # Slowly up to the speed at which the air carries the weight.
    end = weight * G / (100.0 * SLIDER)
    return end * (1.0 - np.exp(-(FRAMES - 3.5) / FPS * G / end))


class Layout:
    def __init__(self, drawn):
        self.drawn = drawn

    def prop(self, _owner, name, **_):
        self.drawn.append(name)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *_a, **_k: Layout(self.drawn)


def shown():
    drawn = []
    panels.draw_air(Layout(drawn), state)
    return drawn


def refused(name, **arguments):
    answer = tool(name, **arguments)
    return answer.get("status") == "error" and answer.get("message", "")


try:
    dh = DriverHelpers(pkg, result)
    solver, scene = dh.api.solver, bpy.context.scene
    panels = mod("ui.dynamics.panels")
    dh.save_blend(PROBE_DIR, "realair.blend")
    solver.clear()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    state = scene.zozo_contact_solver.state
    fresh = state.real_air
    dh.configure_state(project_name="realair", frame_count=FRAMES, frame_rate=FPS, step_size=0.01, gravity=(0, 0, -G))
    for k, (name, weight) in enumerate(WEIGHTS.items()):
        sheet(name, k * 1.0)
        cloth = solver.create_group(name, "SHELL").add(name)
        cloth.param.shell_density = weight
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="realair")

    state.air_density = SLIDER
    off = sent()
    record("A_off_is_as_before", not fresh and off == {"density": SLIDER, "coefficient": None, "low speed": None, "friction": 0.2, "keyed": []}, off)
    slow = falling()
    record("D_off_falls_as_the_slider_says", close(slow, linear), slow)

    without = shown()
    early = [refused("set_scene_parameters", real_air_density=1.0), refused("set_scene_parameters", real_air_drag=1.1),
             refused("set_scene_parameters", real_air_friction=0.05), refused("set_scene_parameters", real_air_low_speed=0.5)]
    must("set_scene_keyframe", setting="air_density", frame=1, value=0.002)
    must("set_scene_keyframe", setting="air_density", frame=20, value=0.008)
    must("set_scene_keyframe", setting="air_friction", frame=1, value=0.2)
    must("set_scene_keyframe", setting="air_friction", frame=20, value=0.6)
    keyed = sent()
    must("set_scene_parameters", real_air=True)
    on = sent()
    late = [refused("set_scene_keyframe", setting="air_density", frame=30, value=0.004),
            refused("set_scene_keyframe", setting="air_friction", frame=30, value=0.4)]
    folded = shown()
    state.show_real_air = True
    record("F_panel_shows_one_of_them", without == ["real_air", "air_density", "air_friction"]
           and folded == ["real_air", "show_real_air"]
           and shown() == [*folded, "real_air_density", "real_air_drag", "real_air_low_speed", "real_air_friction"],
           [without, folded, shown()])
    state.real_air = False
    back = sent()
    record("B_on_sends_real_units", keyed["keyed"] == ["air-density", "air-friction"] and keyed["coefficient"] is None and back == keyed
           and on == {"density": 1.2, "coefficient": 1.2, "low speed": 0.65, "friction": 0.03, "keyed": []}, [keyed, on, back])

    for name in ("air_density", "air_friction"):
        for frame in (1, 20):
            must("remove_scene_keyframe", setting=name, frame=frame)
    state.air_friction = 0.4
    state.real_air = True
    state.real_air_friction = 0.05
    real = sent()["friction"]
    state.real_air = False
    plain = sent()["friction"]
    state.real_air = True
    record("G_each_keeps_its_friction", (real, plain, sent()["friction"]) == (0.05, 0.4, 0.05), [real, plain])
    state.property_unset("real_air_friction")
    late += [refused("set_scene_parameters", air_density=0.005), refused("set_scene_parameters", air_friction=0.3)]
    record("E_unused_settings_are_refused", all(m and "real_air" in m for m in early + late), early + late)

    fast = falling()
    # Where 0.72 v^2 + 0.65 v carries the weight.
    record("C_heavy_falls_faster",
           close(fast, lambda w: (((0.65 ** 2 + 4.0 * 0.72 * w * G) ** 0.5) - 0.65) / 1.44)
           and fast["Heavy"] > 1.9 * fast["Light"], fast)
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=900.0)
